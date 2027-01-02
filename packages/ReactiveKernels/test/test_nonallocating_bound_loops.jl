# A `for` loop over bound data in a kernel that reuses its arrays (`prepare_nonallocating`):
# the numbers and the errors of the ordinary kernel, no memory in a call, and the slopes.
# See test_bound_loops.jl for the step that takes the data's terms out of the loop.
module NonallocatingBoundLoopTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

const V = Vector{Float64}
@kernel by_loop(y::V, m::Float64, s::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += -((log(y[i]) - m) / s)^2 / 2 - log(y[i]) - log(s)
        end
        t
    end
end
@kernel in_arms(y::V, m::Float64) = begin
    lp::Float64 = if m > 0
        t = 0.0
        for i in eachindex(y)
            t += y[i] > 1 ? m * log(y[i]) / sum(y) : m
        end
        t
    else
        m
    end
end
# The loop reads an array that the kernel makes in each call, and one of the data.
@kernel by_group(y::V, g::Vector{Int}, b::V) = begin
    shifted = 2.0 .* b
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t -= (log(y[i]) - shifted[g[i]])^2 / 2
        end
        t
    end
end
# A step with two results, which a kernel that reuses its arrays divides into single ones.
@kernel two_results(y::V, a::Float64) = begin
    (s, q) = begin
        n = length(y)
        t = 0.0
        for k in 1:n
            t += log(y[k]) * a
        end
        (t, a^2)
    end
    lp::Float64 = s + q
end
# One call: its number with its type, or its error with what it names.
function outcome(f, x...)
    try
        value = f(x...)
        (:number, typeof(value), value)
    catch err
        (:error, typeof(err), err isa DomainError ? err.val : nothing)
    end
end
# The bytes of 100 calls. Each stays a call and its result is kept: Julia can leave out
# the memory of a result that nobody reads, and the count would be too low.
@noinline once(f::F, x) where {F} = f(x...)
@noinline repeated(f::F, x, n) where {F} = (for _ in 1:n; Base.donotdelete(once(f, x)); end; nothing)
bytes(f::F, x::Vararg{Any,N}) where {F,N} = (repeated(f, x, 2); @allocated repeated(f, x, 100))
@testset "the count sees the memory of a result" begin
    @test bytes(x -> Ref(x), 1.0) >= 1600
    @test bytes(x -> 2x, 1.0) == 0
end

# A prepared loop passes each table separately. Splatting a tuple in the measured
# call would test the caller's splat as well as the check of the table lengths.
@noinline @generated function checked_rows(tables::NTuple{N,V}) where {N}
    args = [:(getfield(tables, $i)) for i in 1:N]
    :(ReactiveKernels._loop_rows(Base.OneTo(7), $(args...)))
end
@testset "a loop with $n tables checks even the last one without allocating" for n in (18, 40)
    tables = ntuple(_ -> ones(7), n)
    @test checked_rows(tables) === Base.OneTo(7)
    @test bytes(checked_rows, tables) == 0
    pop!(last(tables))
    @test_throws DimensionMismatch checked_rows(tables)
    push!(last(tables), 1.0)
    @test checked_rows(tables) === Base.OneTo(7)
    @test bytes(checked_rows, tables) == 0
end

# The arrays that a kernel keeps beside the data themselves.
kept(f, data...) = filter(c -> c isa AbstractArray && !any(d -> d === c, data), collect(Any, f.constants))
const G = [1, 2, 1, 2]
const CASES = (
    ("a loop", by_loop, (;), ((0.3, 1.2), (-0.4, 0.7))),
    ("a loop in an arm", in_arms, (;), ((0.7,), (-0.7,), (1.9,))),
    ("a loop in a step with two results", two_results, (;), ((0.7,), (-0.4,))),
    ("a loop beside an array of the call", by_group, (; g = G), (([0.3, -0.2],), ([1.0, 0.5],))))

@testset "$name: the ordinary kernel's numbers, without memory" for (name, kernel, data, points) in CASES
    y = [0.5, 1.5, 2.5, 4.0]
    f = prepare(kernel; want = :lp, bound = (; y, data...))
    k = prepare_nonallocating(f, first(points)...)
    # The loop can be a function of its own here, which `code_expr` does not print.
    @test occursin("_loop_read(", string(code_expr(f)))
    @test !isempty(kept(f, y, G)) && isequal(kept(k, y, G), kept(f, y, G))
    for x in points
        @test k(x...) === f(x...)
        @test bytes(k, x...) == 0
    end
end
const calls = Ref(0)
counted_log(x) = (calls[] += 1; log(x))
@kernel counted(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m * counted_log(y[i]) + counted_log(y[i])
        end
        t
    end
end
@testset "the data's term is computed when the data are bound, and in no call" begin
    y = [0.5, 1.5, 2.5]
    calls[] = 0
    f = prepare(counted; want = :lp, bound = (; y))
    at_binding = calls[]
    k = prepare_nonallocating(f, 0.7)
    numbers = k(0.7), k(0.8)
    @test at_binding == length(y) && calls[] == at_binding
    @test numbers[1] ≈ 1.7 * sum(log, y) && numbers[2] ≈ 1.8 * sum(log, y)
end
@testset "$name: the ordinary kernel's errors" for (name, kernel, data, points) in CASES
    f = prepare(kernel; want = :lp, bound = (; y = [0.5, 1.5, -2.5, 4.0], data...))
    k = prepare_nonallocating(f, last(points)...)
    for x in points
        first_call = outcome(k, x...)
        @test isequal(first_call, outcome(f, x...))
        # The loop in an arm asks for `y[i] > 1` before it takes the logarithm.
        kernel === in_arms ? (@test first_call[2] === Float64) : (@test first_call == (:error, DomainError, -2.5))
    end
    # Rows that the caller adds after `prepare`.
    y = [0.5, 1.5, 2.5, 4.0]
    k = prepare_nonallocating(prepare(kernel; want = :lp, bound = (; y, data...)), first(points)...)
    push!(y, 3.0)
    @test outcome(k, first(points)...) == (:error, DimensionMismatch, nothing)
end
# Bindings of one kernel share its program, and each has to read the terms of its own data:
# after data that a term refuses, and with another number of rows.
const ROWS = ([0.5, 1.5, 2.5, 4.0], [0.5, 1.5, -2.5, 4.0], [3.5, 0.7, 1.2, 0.9], [2.5, 0.6, 1.1])
alike(a, b) = a[1] === b[1] === :number ? isapprox(a[3], b[3]; rtol = 1e-13) : isequal(a, b)
@testset "$name: other data, bound after the first" for (name, kernel, data, points) in CASES
    unbound = prepare(kernel; want = :lp)
    bindings = map(ROWS) do y
        f = prepare(kernel; want = :lp, bound = (; y, data...))
        f, prepare_nonallocating(f, first(points)...)
    end
    # Without this the numbers below would say nothing about a shared program. The second
    # binding has a term that stays in its loop, and may have a program of its own.
    for other in (3, 4), i in 1:2
        @test getfield(bindings[other][i], :ast) === getfield(bindings[1][i], :ast)
    end
    # All are bound before the first is called.
    for (y, (f, k)) in zip(ROWS, bindings), x in points
        right = outcome(unbound, y, data..., x...)
        @test alike(outcome(f, x...), right)
        @test alike(outcome(k, x...), right)
    end
end
@testset "slopes" begin
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    # Two bindings, and both are made before the first is called.
    made = map((ROWS[1], ROWS[4])) do y
        k = prepare_nonallocating(prepare(by_group; want = :lp, bound = (; y, g = G)), [0.3, -0.2])
        y, k, prepare_ad(k, backend, [0.3, -0.2]; active = :b, type_stability = :error)
    end
    slopes = zeros(2)
    for (y, k, ad) in made, b in ([0.3, -0.2], [1.0, 0.5])
        value, _ = ad_value_and_gradient!(ad, slopes, b)
        @test value === k(b)
        @test slopes ≈ [2 * sum(log(y[i]) - 2b[j] for i in eachindex(y) if G[i] == j) for j in 1:2] rtol = 1e-13
        @test bytes(ad_value_and_gradient!, ad, slopes, b) == 0
    end
end
# One array given twice: bound to both ports, and bound as `y` while the call gives it as `x`.
@kernel two_ports(x::V, y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m * log(y[i]) * x[i] + log(x[i])
        end
        t
    end
end
@testset "one array given twice: the numbers and slopes of two separate copies" begin
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    a = [0.5, 1.5, 2.5, 4.0]
    before = copy(a)
    right = sum(0.7 * log(v) * v + log(v) for v in a)
    slope_m = sum(log(v) * v for v in a)
    # `y` is data here, so the slope in `x` leaves out `0.7 * x / y`.
    slopes_x = [0.7 * log(v) + 1 / v for v in a]

    same = prepare(two_ports; want = :lp, bound = (; x = a, y = a))
    apart = prepare(two_ports; want = :lp, bound = (; x = copy(a), y = copy(a)))
    @test log.(a) in kept(same, a)
    for (f, g) in ((same, apart), (prepare_nonallocating(same, 0.7), prepare_nonallocating(apart, 0.7)))
        @test f(0.7) === g(0.7)
        @test f(0.7) ≈ right rtol = 1e-14
        @test ad_gradient(prepare_ad(f, backend, 0.7; active = :m), 0.7) ≈ slope_m rtol = 1e-14
    end
    @test bytes(prepare_nonallocating(same, 0.7), 0.7) == 0

    fixed = prepare(two_ports; want = :lp, bound = (; y = a))
    @test log.(a) in kept(fixed, a)
    for f in (fixed, prepare_nonallocating(fixed, a, 0.7))
        @test f(a, 0.7) === f(copy(a), 0.7)
        @test f(a, 0.7) ≈ right rtol = 1e-14
        ad = prepare_ad(f, backend, a, 0.7; active = :x)
        slopes = zeros(length(a))
        for x in (a, copy(a))
            value, _ = ad_value_and_gradient!(ad, slopes, x, 0.7)
            @test value ≈ right rtol = 1e-14
            @test slopes ≈ slopes_x rtol = 1e-14
        end
    end
    @test bytes(prepare_nonallocating(fixed, a, 0.7), a, 0.7) == 0
    @test a == before
end
end
