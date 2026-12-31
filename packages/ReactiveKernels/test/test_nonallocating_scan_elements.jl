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

function check(k, ad, args, (expected, slope))
    before, g = deepcopy(args), similar(first(args))
    for _ in 1:3
        @test k(args...) ≈ expected
        fill!(g, NaN)
        value, dest = ad_value_and_gradient!(ad, g, args...)
        @test value ≈ expected
        @test dest === g && g ≈ slope
    end
    @test value_bytes(k, args) == 0
    @test gradient_bytes(ad, g, args) == 0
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
            check(c, cad, (y, z, steps), columns_reference(y, a, b, steps))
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
