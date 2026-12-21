using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
using LinearAlgebra
import Enzyme

# A plate cell that scales its row by a number (`a * row`, `row / a`), or
# broadcasts a callable the kernel receives (`f.(row)`), returns an array like
# any broadcast cell. Each such cell keeps a buffer, whatever its row length.
module ScalarProductFixture
using ReactiveKernels
function total_cells(cells)
    total = 0.0
    for cell in cells, x in cell
        total += x
    end
    total
end
@kernel left(u, rows) = begin
    cells = plate(rows) do row
        u[1] * row
    end
    total = total_cells(cells)
end
@kernel right(u, rows) = begin
    cells = plate(rows) do row
        row * u[1]
    end
    total = total_cells(cells)
end
@kernel quotient(u, rows) = begin
    cells = plate(rows) do row
        row / u[1]
    end
    total = total_cells(cells)
end
@kernel left_quotient(u, rows) = begin
    cells = plate(rows) do row
        u[1] \ row
    end
    total = total_cells(cells)
end
# The scaled operand is itself a broadcast: one loop and one buffer.
@kernel scaled_broadcast(u, rows) = begin
    cells = plate(rows) do row
        u[1] * (row .+ u[2])
    end
    total = total_cells(cells)
end
@kernel scaled_call(u, rows) = begin
    cells = plate(rows) do row
        u[1] * cos.(row)
    end
    total = total_cells(cells)
end
# The product is an operand of a broadcast.
@kernel inside(u, rows) = begin
    cells = plate(rows) do row
        exp.(u[1] * row) .- u[2]
    end
    total = total_cells(cells)
end
@kernel callable(u, rows, f) = begin
    cells = plate(rows) do row
        u[2] .+ u[1] * f.(row)
    end
    total = total_cells(cells)
end
@kernel mapped(u, rows, f) = begin
    cells = plate(rows) do row
        f.(row .+ u[2])
    end
    total = total_cells(cells)
end
@kernel dotted_scale(u, rows, f) = begin
    cells = plate(rows) do row
        u[1] .* f.(row)
    end
    total = total_cells(cells)
end
@kernel normalized(u, rows) = begin
    cells = plate(rows) do row
        u[2] .+ u[1] * (row ./ sum(row))
    end
    total = total_cells(cells)
end
@kernel expanded(a, row, other) = begin
    y = other .+ exp.(a * sqrt.(row))
end
@kernel top(u, x) = begin
    y = u[1] * x
    total = sum(y) + u[2]
end
@kernel ranged(u, n) = begin
    y = u[1] * (1:n)
    total = sum(y) + u[2]
end
@kernel row_scaled(u, x) = begin
    y = u[1] * x'
    total = sum(y) + u[2]
end
end

struct Softsign
    width::Float64
end
(f::Softsign)(x) = x / (f.width + abs(x))

const SP_EXT = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
const SP_BACKEND = AutoEnzyme(mode=Enzyme.Reverse)
sp_rows(lengths) = [collect(range(0.2; step=0.1, length=n)) for n in lengths]
sp_nested(k) = only(c[] for c in k.caches if c isa Base.RefValue &&
    c[] isa SP_EXT._NestedPlateCache)
sp_slots(cache) = count(!isnothing, getfield(cache.kernel, :caches))
function sp_bytes(k, args)
    for _ in 1:2
        k(args...)
    end
    @allocated k(args...)
end
function sp_gradient_bytes(ad, g, args)
    for _ in 1:2
        ad_value_and_gradient!(ad, g, args...)
    end
    @allocated ad_value_and_gradient!(ad, g, args...)
end

const SP_CASES = (
    (:left, ScalarProductFixture.left, ()),
    (:right, ScalarProductFixture.right, ()),
    (:quotient, ScalarProductFixture.quotient, ()),
    (:left_quotient, ScalarProductFixture.left_quotient, ()),
    (:scaled_broadcast, ScalarProductFixture.scaled_broadcast, ()),
    (:scaled_call, ScalarProductFixture.scaled_call, ()),
    (:inside, ScalarProductFixture.inside, ()),
    (:callable, ScalarProductFixture.callable, (Softsign(1.5),)),
    (:mapped, ScalarProductFixture.mapped, (Softsign(1.5),)),
    (:dotted_scale, ScalarProductFixture.dotted_scale, (Softsign(1.5),)),
    (:normalized, ScalarProductFixture.normalized, ()),
)

@testset "ragged scaled cells keep a buffer" begin
    u = [0.7, -0.3]
    points = (u, [1.3, 0.4], u .+ 0.2)
    rows = sp_rows([3, 0, 5, 3, 0, 4])
    changed = sp_rows([4, 0, 1, 4, 5, 0])
    for (name, kern, extra) in SP_CASES
        names = (:u, :rows, (:f for _ in extra)...)
        ordinary = prepare(kern; have=names, want=:total)
        k = prepare_nonallocating(kern, u, rows, extra...; have=names, want=:total)
        cache = sp_nested(k)
        # Before, these cells ran as one opaque call with no slot, and the
        # plate kept each cell's fresh array (`:keep`).
        @test sp_slots(cache) == 1
        @test typeof(cache).parameters[1] === :copy
        if name === :normalized
            @test any(op -> op isa ReactiveKernels._KernelSplit, cache.kernel.callables)
        end
        copy_k = deepcopy(k)
        for data in (rows, changed, rows), point in points
            args = (point, data, extra...)
            @test k(args...) == ordinary(args...)
            @test copy_k(args...) == ordinary(args...)
        end
        @test sp_bytes(k, (u, rows, extra...)) == 0
        @test sp_bytes(k, (u, changed, extra...)) == 0
    end
end

# A measurement wrapper forwarding a Function must specialize on its type.
function sp_port_bytes(k, u, rows, f::F) where {F}
    k(u, rows, f)
    k(u, rows, f)
    @allocated k(u, rows, f)
end

@testset "a Base function passed into a cell keeps a buffer" begin
    u = [0.7, -0.3]
    few = sp_rows([3, 0])
    many = sp_rows([3, 0, 5, 3, 0, 4, 2, 0, 6, 1])
    ordinary = prepare(ScalarProductFixture.callable; have=(:u, :rows, :f), want=:total)
    k = prepare_nonallocating(ScalarProductFixture.callable, u, many, cos;
        have=(:u, :rows, :f), want=:total)
    cache = sp_nested(k)
    @test sp_slots(cache) == 1
    @test typeof(cache).parameters[1] === :copy
    for data in (few, many, few)
        @test k(u, data, cos) == ordinary(u, data, cos)
    end
    @test sp_port_bytes(k, u, many, cos) == 0
    @test sp_port_bytes(k, u, few, cos) == 0
end

@testset "a product keeps its own axes inside a larger broadcast" begin
    spec = ScalarProductFixture.expanded
    have = (:a, :row, :other)
    k = prepare_nonallocating(spec, 2.0, [1.0], Float64[]; have, want=:y)
    plain = prepare(spec; have, want=:y)
    for other in (Float64[], [3.0, 4.0], Float64[])
        @test k(2.0, [1.0], other) == plain(2.0, [1.0], other)
    end
    # The inner sqrt is eager because * is undotted. An empty outer result
    # cannot suppress its exception.
    @test_throws DomainError plain(2.0, [-1.0], Float64[])
    @test_throws DomainError k(2.0, [-1.0], Float64[])
end

# Count destination lookups for the single leaf of a nested product. Trying
# each product twice at preparation would visit the leaf 2^depth times.
mutable struct SPVisits
    count::Int
end
function ReactiveKernels._nonalloc_destination(visits::SPVisits, ::typeof(copy), T, types)
    visits.count += 1
    true
end
@testset "preparing nested products visits each leaf once" begin
    visits = SPVisits(0)
    ctx = ReactiveKernels._FusedDecomposition(@__MODULE__, Dict{Symbol,Any}(:a=>:a, :x=>:x),
        Dict{Symbol,Any}(:a=>Float64, :x=>Vector{Float64}), Any[], Any[], Any[], 0, visits)
    d = ReactiveKernels._decompose(ctx, :(a * (a * (a * copy(x)))), false)
    @test d[2] === Vector{Float64}
    @test visits.count == 1
end

# The quotient's cell reached MutatingFunctions' `/`, whose destination must
# already have the result's size: a ragged plate threw a DimensionMismatch.
@testset "a ragged quotient cell evaluates" begin
    u = [0.7, -0.3]
    rows = sp_rows([3, 0, 5])
    k = prepare_nonallocating(ScalarProductFixture.quotient, u, rows;
        have=(:u, :rows), want=:total)
    @test k(u, rows) ≈ sum(sum, rows) / u[1]
end

@testset "differentiated scaled cells" begin
    u = [0.7, -0.3]
    rows = sp_rows([3, 0, 5, 3, 0, 4])
    changed = sp_rows([4, 0, 1, 4, 5, 0])
    for (name, kern, extra) in SP_CASES
        name in (:left, :quotient, :scaled_broadcast, :callable, :normalized) || continue
        names = (:u, :rows, (:f for _ in extra)...)
        ordinary = prepare(kern; have=names, want=:total)
        k = prepare_nonallocating(kern, u, rows, extra...; have=names, want=:total)
        ad = prepare_ad(k, SP_BACKEND, u, rows, extra...; active=:u)
        g = similar(u)
        for data in (rows, changed, rows), point in (u, [1.3, 0.4])
            args = (point, data, extra...)
            value, gradient = ad_value_and_gradient!(ad, g, args...)
            expected = Enzyme.gradient(Enzyme.Reverse,
                x -> ordinary(x, data, extra...), point)[1]
            @test gradient === g
            @test value == ordinary(args...)
            # A dotted cell sums the scale's adjoint in its own order.
            @test isapprox(g, expected; rtol=1e-12)
        end
        @test sp_gradient_bytes(ad, g, (u, rows, extra...)) == 0
    end
end

@testset "a cell gradient reuses new broadcast lengths" begin
    u = [0.8, -0.5]
    rows = sp_rows([4, 2, 0, 9, 0, 5])
    k = prepare_nonallocating(ScalarProductFixture.callable, u, rows, cos;
        have=(:u, :rows, :f), want=:total)
    ad = prepare_ad(k, SP_BACKEND, u, rows, cos; active=:u)
    g = similar(u)
    plate = only(s[] for s in last(ad.external_values).data if
        s isa Base.RefValue && s[] isa SP_EXT._NestedPlateCache)
    step = only(findall(op -> op isa ReactiveKernels._MaterializeStep, plate.kernel.callables))
    for data in (rows, sp_rows(zeros(Int, 6)), sp_rows([1, 2, 5, 0, 4, 0]), rows)
        seeded = [(a, length(a)) for t in plate.tables for a in (t.caches[step][],)
                  if a !== nothing]
        args = (u, data, cos)
        @test sp_gradient_bytes(ad, g, args) == 0
        # A previous destination may still have a shadow of its original size.
        @test all(length(a) == n for (a, n) in seeded)
        @test all(length(t.caches[step][]) == length(row) for (t, row) in zip(plate.tables, data))
        value, _ = ad_value_and_gradient!(ad, g, args...)
        @test value == k(args...)
        @test g ≈ [sum(row -> sum(cos, row; init=0.0), data), sum(length, data)]
    end
end

@testset "a scaled array outside a plate" begin
    u = [0.7, -0.3]
    x = collect(0.1:0.1:1.0)
    ordinary = prepare(ScalarProductFixture.top; have=(:u, :x), want=:total)
    k = prepare_nonallocating(ScalarProductFixture.top, u, x; have=(:u, :x), want=:total)
    @test k(u, x) == ordinary(u, x)
    @test any(op -> op isa ReactiveKernels._MaterializeStep, k.callables)
    @test sp_bytes(k, (u, x)) == 0
end

# Only Base's generic method is this broadcast; a diagonal matrix keeps its own
# product. The broadcast of a range or an adjoint vector is no `Array`, so a
# step leaves it to the call.
@testset "the scalar product is Base's broadcast only" begin
    op = ReactiveKernels._scalar_array_op
    @test op(*, Any[Float64, Vector{Float64}]) === (*)
    @test op(ReactiveKernels._native_mul, Any[Vector{Float64}, Float64]) === (*)
    @test op(/, Any[Matrix{Float64}, Float64]) === (/)
    @test op(\, Any[Float64, Vector{Float64}]) === (\)
    @test op(/, Any[Float64, Vector{Float64}]) === nothing
    @test op(\, Any[Vector{Float64}, Float64]) === nothing
    @test op(*, Any[Float64, Diagonal{Float64,Vector{Float64}}]) === nothing
    @test op(*, Any[Float64, Array{Float64,0}]) === nothing
    @test op(*, Any[Float64, Float64]) === nothing
    @test op(*, Any[Vector{Float64}, Matrix{Float64}]) === nothing
end

@testset "a scaled range or adjoint keeps its own type" begin
    u = [0.7, -0.3]
    n = 4
    x = collect(0.1:0.1:0.4)
    ranged = prepare_nonallocating(ScalarProductFixture.ranged, u, n; have=(:u, :n), want=:total)
    @test ranged(u, n) == prepare(ScalarProductFixture.ranged; have=(:u, :n), want=:total)(u, n)
    row = prepare_nonallocating(ScalarProductFixture.row_scaled, u, x; have=(:u, :x), want=:total)
    @test row(u, x) == prepare(ScalarProductFixture.row_scaled; have=(:u, :x), want=:total)(u, x)
end
