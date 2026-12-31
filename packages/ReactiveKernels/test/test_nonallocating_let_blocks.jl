# A `let` block, and a kernel called in a loop, whose statements are spliced in as one:
# `prepare_nonallocating` runs them over the buffers of the loop around them.
using ReactiveKernels, DifferentiationInterface, MutatingFunctions, Test
import Enzyme
using ReactiveKernels.Procedures: Call, Procedure, Repeat

@kernel lb_half(q::Vector{Float64}) = begin
    z = 0.5 .* q
    y = z .+ 0.1
end
@kernel lb_scaled(q::Vector{Float64}, s::Float64) = begin
    z::Vector{Float64} = tanh.(q)
    y = z .* (z .+ s)
end
@kernel lb_total(q::Vector{Float64}, s::Float64) = begin
    y::Float64 = s * sum(tanh.(q))
end
@kernel lb_same(q::Vector{Float64}) = begin
    y = q
end
@kernel lb_filled(q::Vector{Float64}) = begin
    y = begin
        r = copy(q)
        for i in 2:length(r)
            r[i] = 0.5 * r[i-1] + r[i]
        end
        r
    end
end
lb_half_julia(q) = 0.5 .* q .+ 0.1
lb_scaled_julia(q, s) = tanh.(q) .* (tanh.(q) .+ s)
lb_total_julia(q, s) = s * sum(tanh.(q))
lb_filled_julia(q) = (r = copy(q); for i in 2:length(r); r[i] = 0.5 * r[i-1] + r[i]; end; r)

# A block as the whole statement, with a name of the kernel bound again.
@kernel lb_block(q::Vector{Float64}, n::Int) = begin
    out = let q = 2 .* q, t = 0.0
        for i in 1:n
            q = let p = q .+ t
                t += p[1]
                p .* 0.5
            end
        end
        q .+ t
    end
end
lb_block_julia(q, n) = (q = 2 .* q; t = 0.0; for i in 1:n; p = q .+ t; t += p[1]; q = p .* 0.5; end; q .+ t)
# Kernels called in a loop: assigned, added up and stored.
@kernel lb_calls(q::Vector{Float64}, n::Int) = begin
    out = begin
        r = copy(q)
        t = 0.0
        for i in 1:n
            r = lb_scaled(lb_half(r), t)
            t += 0.5 * lb_total(r, 2.0)
            r[1] = lb_total(r, 0.1) + i
        end
        r .+ t
    end
end
function lb_calls_julia(q, n)
    r, t = copy(q), 0.0
    for i in 1:n
        r = lb_scaled_julia(lb_half_julia(r), t)
        t += 0.5 * lb_total_julia(r, 2.0)
        r[1] = lb_total_julia(r, 0.1) + i
    end
    r .+ t
end
# The array of an earlier pass is still read, by its own name and through a kernel
# that hands its input back.
@kernel lb_earlier(q::Vector{Float64}, n::Int) = begin
    out = begin
        r = copy(q)
        kept = q
        for i in 1:n
            i == 2 && (kept = lb_same(r))
            r = lb_filled(r)
        end
        kept .+ r
    end
end
function lb_earlier_julia(q, n)
    r, kept = copy(q), q
    for i in 1:n
        i == 2 && (kept = r)
        r = lb_filled_julia(r)
    end
    kept .+ r
end
# Rows of another length in every pass, and a block inside an operand. What stands
# before the block is read before the block writes.
@kernel lb_rows(q::Vector{Float64}, n::Int) = begin
    out = begin
        out = zeros(n)
        for i in 1:n
            m = mod(i, length(q)) + 1
            out[i] = lb_total(q[1:m], 1.0)
            out[i] += out[1] + let
                out[1] = out[1] / 2
                lb_total(q, out[1])
            end
        end
        out
    end
end
function lb_rows_julia(q, n)
    out = zeros(n)
    for i in 1:n
        m = mod(i, length(q)) + 1
        out[i] = lb_total_julia(q[1:m], 1.0)
        here, first = out[i], out[1]
        out[1] = out[1] / 2
        out[i] = here + (first + lb_total_julia(q, out[1]))
    end
    out
end
# A name that a block hides has its own value again after it.
@kernel lb_hidden(q::Vector{Float64}, n::Int) = begin
    out = begin
        r = copy(q)
        for i in 1:n
            let r = 2 .* r, i = 3
                r[1] = i
            end
            r = r .+ i
        end
        r
    end
end
lb_hidden_julia(q, n) = q .+ sum(1:n)
# Kernels in a condition and in the range of a loop.
@kernel lb_asked(q::Vector{Float64}, n::Int) = begin
    out = begin
        r = copy(q)
        for i in 1:n
            if lb_total(r, 1.0) > 0.5
                r = lb_half(r)
            elseif lb_total(r .+ i, 1.0) > 0.4
                r = r .+ lb_same(q)[1]
            end
            for j in 1:round(Int, abs(lb_total(r, 1.0)))
                r[1] += j
            end
        end
        r
    end
end
function lb_asked_julia(q, n)
    r = copy(q)
    for i in 1:n
        if lb_total_julia(r, 1.0) > 0.5
            r = lb_half_julia(r)
        elseif lb_total_julia(r .+ i, 1.0) > 0.4
            r = r .+ q[1]
        end
        for j in 1:round(Int, abs(lb_total_julia(r, 1.0)))
            r[1] += j
        end
    end
    r
end
const lb_method = KernelSpec(Procedure(:lb_method; inputs = [:q => Vector{Float64}, :n => Int], outputs = :q,
    body = [Repeat(:n, [Call(:q, KernelCallee(lb_filled), (:q,)), Call(:q, KernelCallee(lb_half), (:q,))])]))
lb_method_julia(q, n) = (for _ in 1:n; q = lb_half_julia(lb_filled_julia(q)); end; q)

# A block writes what the store around it reads. Julia takes the index and, for `+=`, the old
# value before it runs the block; for `=` it takes the index after it.
const LB_STORES = Tuple{Any,Any}[]
macro lb_store(name, statement)
    plain = Symbol(name, :_julia)
    body = quote
        r = copy(q)
        k = ones(Int, 2)
        for i in 1:n
            s = 0.5 .* r
            $statement
            r[3] += s[1]
        end
        r .+ k[1]
    end
    esc(quote
        @kernel $name(q::Vector{Float64}, n::Int) = begin
            out = $body
        end
        $plain(q, n) = $body
        push!(LB_STORES, ($name, $plain))
    end)
end
@lb_store lb_index_update r[k[1]] += let; k[1] = 3 - k[1]; s[2] + 1.0; end
@lb_store lb_index_value r[k[1]] = let; k[1] = 3 - k[1]; s[2] + 1.0; end
@lb_store lb_index_sum r[k[1]+1] -= let; k[1] = 3 - k[1]; s[2] + 1.0; end
@lb_store lb_index_filled r[k[1]:4] .= let; k[1] = 3 - k[1]; s[2]; end
@lb_store lb_index_added r[k[1]:end] .+= let; k[1] = 3 - k[1]; s[2]; end
@lb_store lb_entries_added r[1:2] .+= let; r[1] = 5.0; s[2]; end
@lb_store lb_array_added r .+= let; r[1] = 5.0; s[2]; end
@lb_store lb_index_name (j = 1; r[j] += let; j = 2; s[2]; end; r[4] += j)
# The value of `a` assigns the `x` around the block, whose own `x` comes after it.
@lb_store lb_header (x = 1.0; t = x .+ let a = (x = 2.0; 0.5 .* r), x = 3.0; a .* x; end; r[1] = t[2] + x)

lb_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))
const LB_Q = [0.4, -0.3, 0.8, 0.1, -0.6]

@testset "blocks and kernels in a loop" begin
    for (k, julia) in ((lb_block, lb_block_julia), (lb_calls, lb_calls_julia), (lb_earlier, lb_earlier_julia),
                       (lb_rows, lb_rows_julia), (lb_hidden, lb_hidden_julia), (lb_asked, lb_asked_julia),
                       (lb_method, lb_method_julia))
        plain, kept = prepare(k), prepare_nonallocating(k)
        for q in (LB_Q, 2 .* LB_Q, LB_Q), n in (5, 0, 1, 5)
            given = copy(q)
            want = julia(q, n)
            @test kept(given, n) ≈ want rtol = 1e-13
            @test plain(q, n) ≈ want rtol = 1e-13
            @test given == q
        end
        # The result given back as the input of the next call.
        k === lb_rows && continue
        q, want = copy(LB_Q), copy(LB_Q)
        for _ in 1:4
            q, want = kept(q, 5), julia(want, 5)
            @test q ≈ want rtol = 1e-13
        end
    end
    # At least 100 arrays are made by the program that keeps none.
    for k in (lb_block, lb_calls, lb_rows, lb_hidden, lb_asked, lb_method)
        @test lb_bytes(prepare(k), LB_Q, 50) > 100 * sizeof(LB_Q)
        @test lb_bytes(prepare_nonallocating(k), LB_Q, 50) <= 64
    end
end

@testset "a block that writes what the store around it reads" begin
    for (k, julia) in LB_STORES
        plain, kept = prepare(k), prepare_nonallocating(k)
        for n in (0, 1, 2, 5)
            @test plain(LB_Q, n) ≈ julia(LB_Q, n) rtol = 1e-13
            @test kept(LB_Q, n) ≈ julia(LB_Q, n) rtol = 1e-13
        end
    end
    @test length(LB_STORES) == 9
end

@kernel lb_energy(q::Vector{Float64}, n::Int) = begin
    energy = begin
        r = copy(q)
        t = 0.0
        for i in 1:n
            r = lb_scaled(lb_half(r), t)
            t += 0.5 * lb_total(r, 2.0)
        end
        sum(abs2, r) + t
    end
end
function lb_energy_julia(q, n)
    r, t = copy(q), 0.0
    for i in 1:n
        r = lb_scaled_julia(lb_half_julia(r), t)
        t += 0.5 * lb_total_julia(r, 2.0)
    end
    sum(abs2, r) + t
end

@testset "a gradient through kernels in a loop" begin
    prepared = prepare_ad(prepare_nonallocating(lb_energy), AutoEnzyme(), LB_Q, 4; active = :q)
    for q in (LB_Q, 0.5 .* LB_Q), n in (4, 1, 6)
        value, gradient = ad_value_and_gradient(prepared, q, n)
        @test value ≈ lb_energy_julia(q, n) rtol = 1e-13
        differences = map(eachindex(q)) do i
            h = 1e-5
            up, down = copy(q), copy(q)
            up[i] += h
            down[i] -= h
            (lb_energy_julia(up, n) - lb_energy_julia(down, n)) / 2h
        end
        @test gradient ≈ differences rtol = 1e-6
    end
end

# A dotted call in the loop of a block makes its array in every pass of the source. Over
# reused buffers it allocates nothing, unless something keeps the array of a pass.
const LB_SUMS = :(let s = 0.0
    for i in 1:3
        y = x .* i
        s += isempty(y) ? 1.0 : y[1] * y[end]
    end
    s
end)
const LB_HANDED_ON = :(let r = x
    for i in 1:3
        r = r .* i .+ 1.0
    end
    r
end)
const LB_LISTED = :(let l = Vector{Float64}[]
    for i in 1:3
        y = x .* i
        push!(l, y)
    end
    l
end)
for (name, T, source) in ((:lb_dotted_sum, Float64, LB_SUMS), (:lb_dotted_next, Vector{Float64}, LB_HANDED_ON),
                          (:lb_dotted_kept, Vector{Vector{Float64}}, LB_LISTED))
    @eval @kernel $name(x::Vector{Float64}) = begin
        total::$T = $source
    end
    @eval $(Symbol(name, :_julia))(x) = $source
end
@testset "a dotted call in the loop of a block: $name" for (name, reused) in
        ((:lb_dotted_sum, true), (:lb_dotted_next, true), (:lb_dotted_kept, false))
    kernel, julia = getglobal(@__MODULE__, name), getglobal(@__MODULE__, Symbol(name, :_julia))
    kept = prepare_nonallocating(kernel)
    # Another length at the next call, and an empty vector between two others.
    for n in (100, 7, 0, 100, 1)
        x = [sin(3i) + 1.5 for i in 1:n]
        given = copy(x)
        @test isequal(kept(x), prepare(kernel)(x))
        @test isequal(kept(x), julia(x))
        @test x == given
    end
    x = [sin(3i) + 1.5 for i in 1:100]
    reused && @test lb_bytes(prepare_nonallocating(kernel), x) == 0
    # The result of a call that comes back as the input.
    name === :lb_dotted_next && @test isequal(kept(kept(x)), julia(julia(x)))
    if name === :lb_dotted_kept
        first_call = kept(x)
        @test allunique(objectid, first_call)
        kept(-x)
        @test isequal(first_call, julia(x))
    end
end
