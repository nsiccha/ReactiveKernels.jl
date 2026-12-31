# A number that a scan's step reads from its sequence, beside `vec(m)` or
# `permutedims(v)` in one dotted call. The step then reads the matrix or vector
# itself: a header made in every step allocated 144 to 160 bytes per step of the
# gradient (snag a-scalar-scan-el-7861fbd4). Runs only through
# `test/run_nonallocating_integration.jl`, which provides MutatingFunctions.
module NonallocatingScanElements
using ReactiveKernels, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
using LogExpFunctions: logsumexp
import Enzyme

const RK = ReactiveKernels
const backend = AutoEnzyme(mode = Enzyme.Reverse)

nodes(x, f) = x isa Expr ? f(x) + sum(y -> nodes(y, f), x.args; init = 0) : 0
calls(k, f) = nodes(code_expr(k), x -> Meta.isexpr(x, :call) && first(x.args) == GlobalRef(RK, f))
in_place(k) = calls(k, :_LinearColumn) + calls(k, :_matrix_reader)
headers(k) = calls(k, :_array_header!)

@kernel columns(x::Vector{Float64}, z::Matrix{Float64}, u::Vector{Float64}) = begin
    history::Vector{Float64} = scan(u; init = x) do carry, t
        M = carry .+ z
        state = vec(logsumexp(M; dims = 1)) .+ t
        (state, logsumexp(state))
    end
    total = sum(history)
end

@kernel rows(x::Vector{Float64}, u::Vector{Float64}) = begin
    history::Vector{Float64} = scan(u; init = x) do carry, t
        v = 0.5 .* carry
        entries = permutedims(v) .+ t
        state = carry .+ t
        (state, sum(entries))
    end
    total = sum(history)
end

# The number is computed from the element.
@kernel shifted_rows(x::Vector{Float64}, u::Vector{Float64}) = begin
    history::Vector{Float64} = scan(u; init = x) do carry, t
        s = 2 * t + 1
        v = 0.5 .* carry
        entries = permutedims(v) .+ s
        state = carry .+ s
        (state, sum(entries))
    end
    total = sum(history)
end

lse(y) = log(sum(exp, y))
# With z[i, j] = a[i] + b[j], every new column is one number plus b[j]. Only the
# first of these numbers depends on x.
function columns_reference(x, a, b, u)
    n = length(u)
    value = n * lse(x + a) + sum(cumsum(u); init = 0.0) + n * lse(b) + n * (n - 1) / 2 * lse(a + b)
    value, n .* exp.(x + a) ./ sum(exp, x + a)
end
function rows_reference(x, u)
    state, value = copy(x), 0.0
    for t in u
        value += 0.5 * sum(state) + length(x) * t
        state .+= t
    end
    value, fill(0.5 * length(u), length(x))
end

value_bytes(k::K, args::A) where {K,A} = @allocated k(args...)
gradient_bytes(ad::A, g, args::T) where {A,T} = @allocated ad_value_and_gradient!(ad, g, args...)

# Registered Enzyme (0.13.243 and 0.13.244, Julia 1.10.14) allocates the caches of its reverse
# pass in every call of these gradients. With `z` constant beside the active carry it stops at
# `carry .+ z` with an EnzymeRuntimeActivityError. It does both also where every step makes its
# headers. Only this error at a known call counts as a broken check. Enzyme's repair line
# `dogfood` with its own native library has to give every gradient, in 0 bytes.
const ENZYME_REPAIRED = isdefined(Enzyme, :dogfood_libenzyme) && Enzyme.dogfood_libenzyme().matches
function is_given(ad, g, args; known)
    try
        ad_value_and_gradient!(ad, g, args...)
    catch e
        known && !ENZYME_REPAIRED && e isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
        return false
    end
    true
end

function check(k, ad, args, (expected, slope); known = false)
    before, g = deepcopy(args), similar(first(args))
    given = is_given(ad, g, args; known)
    for _ in 1:3
        @test k(args...) ≈ expected
        given || continue
        fill!(g, NaN)
        value, dest = ad_value_and_gradient!(ad, g, args...)
        @test value ≈ expected
        @test dest === g && g ≈ slope
    end
    @test value_bytes(k, args) == 0
    @test args == before
    given || return @test_broken false
    @test gradient_bytes(ad, g, args) == 0 skip = !ENZYME_REPAIRED
    @test g ≈ slope && args == before
end

@testset "a scan element beside a column or a row leaves no header" begin
    a, b = [0.25, 0.5, -0.5], [-0.5, 0.3, 0.1]
    z = a .+ transpose(b)
    x, u = [0.2, -0.3, 0.6], [0.125, -0.25, 0.5]
    c = prepare_nonallocating(columns, x, z, u; have = (:x, :z, :u), want = :total)
    r = prepare_nonallocating(rows, x, u; have = (:x, :u), want = :total)
    s = prepare_nonallocating(shifted_rows, x, u; have = (:x, :u), want = :total)
    for k in (c, r, s)
        @test in_place(k) > 0
        @test headers(k) == 0
    end
    # A gradient is prepared for the lengths of its inputs.
    for steps in (u[1:1], u[1:2], u, repeat(u, 3)[1:7])
        cad = prepare_ad(c, backend, x, z, steps; active = :x)
        rad = prepare_ad(r, backend, x, steps; active = :x)
        sad = prepare_ad(s, backend, x, steps; active = :x)
        for y in (x, -x)
            check(c, cad, (y, z, steps), columns_reference(y, a, b, steps); known = true)
            check(r, rad, (y, steps), rows_reference(y, steps))
            check(s, sad, (y, steps), rows_reference(y, 2 .* steps .+ 1))
        end
    end
    wide = repeat(x, 11)
    wad = prepare_ad(r, backend, wide, u; active = :x)
    check(r, wad, (wide, u), rows_reference(wide, u))
    @test c(x, z, Float64[]) == r(x, Float64[]) == s(x, Float64[]) == 0
    # The program does not grow with the sequence.
    size_of(n) = nodes(code_expr(prepare_nonallocating(rows, x; have = (:x, :u), want = :total,
                                                       bound = (; u = repeat(u, n)))), _ -> 1)
    @test size_of(1) == size_of(20)
end

# A sequence with a `getindex` of its own is read by it, once in each step.
struct Halves <: AbstractVector{Float64}
    x::Vector{Float64}
    reads::Base.RefValue{Int}
end
Base.size(h::Halves) = size(h.x)
Base.getindex(h::Halves, i::Int) = (h.reads[] += 1; h.x[i] / 2)

# One whose entries are numbers of its own, with a broadcast that could look at
# the array beside them.
struct Mark <: Real
    x::Float64
end
struct Marks <: AbstractVector{Mark}
    x::Vector{Float64}
end
Base.size(m::Marks) = size(m.x)
Base.getindex(m::Marks, i::Int) = Mark(m.x[i])
const beside = DataType[]
Base.Broadcast.broadcasted(::typeof(+), A::AbstractArray, m::Mark) =
    (push!(beside, typeof(A)); Base.Broadcast.broadcasted(+, A, m.x))

@kernel given_rows(x::Vector{Float64}, u) = begin
    history::Vector{Float64} = scan(u; init = x) do carry, t
        v = 0.5 .* carry
        entries = permutedims(v) .+ t
        (0.5 .* carry, sum(entries))
    end
    total = sum(history)
end

# A declaration converts the element.
@kernel rounded_rows(x::Vector{Float64}, u::Vector{Float64}) = begin
    history::Vector{Float64} = scan(u; init = x) do carry, t
        s::Float32 = t
        v = 0.5 .* carry
        entries = permutedims(v) .+ s
        (0.5 .* carry, sum(entries))
    end
    total = sum(history)
end

halving_reference(x, u) = sum(0.5^i * sum(x) + length(x) * u[i] for i in eachindex(u))

@testset "indexing and conversions of the user's keep their meaning" begin
    x, u = [0.2, -0.3, 0.6], [0.1, -0.25, 0.7]
    reads = Ref(0)
    h = Halves(u, reads)
    k = prepare_nonallocating(given_rows, x, h; have = (:x, :u), want = :total)
    for _ in 1:2
        reads[] = 0
        @test k(x, h) ≈ halving_reference(x, u ./ 2)
        @test reads[] == length(u)
    end
    m = Marks(u)
    k = prepare_nonallocating(given_rows, x, m; have = (:x, :u), want = :total)
    @test in_place(k) == 0
    empty!(beside)
    @test k(x, m) ≈ halving_reference(x, u)
    @test all(==(Matrix{Float64}), beside) && !isempty(beside)
    k = prepare_nonallocating(rounded_rows, x, u; have = (:x, :u), want = :total)
    @test k(x, u) ≈ halving_reference(x, Float64.(Float32.(u)))
    @test k(x, u) != halving_reference(x, u)
end

# The row or matrix that such a step reads in place is read in one pass over the
# vector where every operand has the result's axes. Base's loop, which starts again
# in every column, stays for the rest.
fill_bytes(dest, step, bc) = (MutatingFunctions.apply!!(dest, step, bc); @allocated MutatingFunctions.apply!!(dest, step, bc))
@testset "a vector read as a matrix is read by its places alone" begin
    BC, step = Base.Broadcast, RK._MaterializeStep()
    direct(dest, bc) = RK._direct_broadcast(dest, BC.instantiate(bc))
    linear(dest, bc) = RK._direct_indices(dest, BC.instantiate(bc)) isa AbstractUnitRange
    v = [0.5, -0.0, NaN, 3.0, -Inf, 1.0e-300, 7.0, -2.5, 0.1, 4.0, 5.0, -6.0]
    m = reshape(collect(1.0:12.0), 3, 4)
    row, matrix = RK._matrix_reader(v, 1, Colon()), RK._matrix_reader(v, 3, 4)
    one_pass = Any[
        (row, BC.broadcasted(+, row, 0.25)),
        (row, BC.broadcasted(*, 2.0, BC.broadcasted(-, row, transpose(v)))),
        (matrix, BC.broadcasted(+, matrix, 0.25)),
        (matrix, BC.broadcasted(muladd, matrix, m, fill(0.5))),
        (matrix, BC.broadcasted(-, view(m, :, :), BC.broadcasted(abs, matrix))),
        (matrix, BC.broadcasted(Base.literal_pow, RK._BroadcastConstant(^), matrix, RK._BroadcastConstant(Val(2)))),
    ]
    empty_row = RK._matrix_reader(Float64[], 1, Colon())
    push!(one_pass, (empty_row, BC.broadcasted(+, empty_row, 1.0)))
    single = RK._matrix_reader(Float32[1, 2, 3], 1, Colon())
    push!(one_pass, (single, BC.broadcasted(+, single, 0.5f0)))
    for (reader, bc) in one_pass
        ready = BC.instantiate(bc)
        expected = copyto!(similar(ready, eltype(reader)), ready)   # Base's loop
        dest = similar(expected)
        @test direct(dest, bc) && linear(dest, bc)
        @test MutatingFunctions.apply!!(dest, step, bc) === dest
        @test isequal(dest, expected)
        @test fill_bytes(dest, step, bc) == 0
    end
    # An operand without linear indices, read in one loop at the result's own index.
    turned = BC.broadcasted(+, matrix, transpose(reshape(collect(1.0:12.0), 4, 3)))
    dest = zeros(3, 4)
    @test direct(dest, turned) && !linear(dest, turned)
    @test isequal(MutatingFunctions.apply!!(dest, step, turned), reshape(v, 3, 4) .+ transpose(reshape(1.0:12.0, 4, 3)))
    # A stretched row keeps Base's loop, and so does one that is read while it is written.
    wide = BC.broadcasted(+, RK._matrix_reader([1.0, 2.0, 3.0, 4.0], 1, Colon()), m)
    @test !direct(zeros(3, 4), wide)
    @test MutatingFunctions.apply!!(zeros(3, 4), step, wide) == [1.0 2.0 3.0 4.0] .+ m
    data = collect(1.0:6.0)
    shared = BC.broadcasted(+, RK._matrix_reader(data, 2, 3), 1.0)
    @test !direct(reshape(data, 2, 3), shared)
    @test MutatingFunctions.apply!!(reshape(data, 2, 3), step, shared) == reshape(2.0:7.0, 2, 3)
    # Without such a reader nothing changes.
    @test !direct(zeros(3, 4), BC.broadcasted(+, m, 1.0))
end

@testset "a name has a type when all its assignments agree" begin
    type(body, name; types = Dict{Symbol,Any}(:u => Vector{Float64}, :n => Int, :w => Vector{Int})) =
        RK._nonalloc_static_type(name, types, RK._nonalloc_all_definitions(body), (), ())
    call(f, xs...) = Expr(:call, GlobalRef(Base, f), xs...)
    read(a, i) = RK._inbounds_value(Expr(:ref, a, i))
    assign(x, y) = Expr(:(=), x, y)
    loop(i, range, body...) = Expr(:for, assign(i, range), Expr(:block, body...))
    range = call(:OneTo, :n)
    element = read(:u, :i)
    # The peeled first step and the loop over the others.
    scan = Expr(:block, assign(:i, 1), assign(:t, element), loop(:i, range, assign(:t, element)))
    @test type(scan, :t) === Float64
    @test type(scan, :i) === Int
    # A loop's variable is an element of the range, not the range.
    one = Expr(:block, loop(:i, range, assign(:t, element)))
    @test type(one, :i) === Int
    @test type(one, :t) === Float64
    @test !haskey(RK._nonalloc_table_definitions(one), :i)
    pairs_ = Expr(:block, Expr(:for, Expr(:(=), Expr(:tuple, :i, :t), call(:enumerate, :u)), Expr(:block)))
    @test type(pairs_, :t) === nothing
    # Values of two types, one that is hidden, a conversion and a value of itself.
    @test type(Expr(:block, scan, assign(:t, read(:w, 1))), :t) === nothing
    @test type(Expr(:block, scan, Expr(:(+=), :t, 1)), :t) === nothing
    @test type(Expr(:block, Expr(:local, Expr(:(::), :t, Float32)), scan), :t) === nothing
    @test type(Expr(:block, scan, assign(:t, call(:+, :t, 1.0))), :t) === nothing
    # An assignment of several names gives each its own value.
    both = Expr(:block, scan, assign(Expr(:tuple, :t, :s), Expr(:tuple, 0.5, :n)))
    @test type(both, :t) === Float64
    @test type(both, :s) === Int
    @test type(Expr(:block, scan, assign(Expr(:tuple, :t, :s), :w)), :t) === nothing
end
end
