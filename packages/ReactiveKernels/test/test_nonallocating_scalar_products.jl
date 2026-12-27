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
@kernel scale(u, rows) = begin
    scale = u[1]
    cells = plate(rows) do row
        y = scale .* row
        y
    end
    total = sum(sum, cells)
end
@kernel gather(u, rows) = begin
    cells = plate(rows) do indices
        u[indices]
    end
    total = sum(sum, cells)
end
@kernel loop(u, rows) = begin
    cells = plate(rows) do row
        plate(row) do x
            u[1] * x
        end
    end
    total = sum(sum, cells)
end
@kernel selected(u, rows) = begin
    cells = plate(rows) do row
        a = u[1] .* row
        sum(a) > 0 ? a : row
    end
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
sp_broadcast(cache) = only(findall(op -> op isa ReactiveKernels._MaterializeStep,
    cache.kernel.callables))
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
        # Only the terminal step has a slot. Its destination is the result row.
        @test sp_slots(cache) == 1
        @test typeof(cache).parameters[1] === sp_broadcast(cache)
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
    @test typeof(cache).parameters[1] === sp_broadcast(cache)
    for data in (few, many, few)
        @test k(u, data, cos) == ordinary(u, data, cos)
    end
    @test sp_port_bytes(k, u, many, cos) == 0
    @test sp_port_bytes(k, u, few, cos) == 0
end

@testset "terminal rows have independent reusable destinations" begin
    u = [3., -2.]
    rows = [[1., 4.], Float64[], [7., 5., 1.], [2., 8.]]
    indices = [[2, 1], Int[], [1, 2, 2], [1, 1]]
    have = (:u, :rows)
    for (spec, data) in ((ScalarProductFixture.scale, rows),
                         (ScalarProductFixture.gather, indices),
                         (ScalarProductFixture.loop, rows))
        plain = prepare(spec; have, want=:cells)
        k = prepare_nonallocating(spec, u, data; have, want=:cells, type_stability=:error)
        step = typeof(sp_nested(k)).parameters[1]
        @test step isa Int
        initial = copy(k(u, data))
        @test initial == plain(u, data)
        @test initial[1] !== initial[4]
        @test all(dest !== src for dest in initial for src in data)
        changed = k(-u, data)
        @test changed == plain(-u, data)
        @test all(a === b for (a, b) in zip(initial, changed))
        for xs in (reverse(data), data[1:0], data[1:3], data)
            @test k(u, xs) == plain(u, xs)
            @test sp_bytes(k, (u, xs)) == 0
            @test isnothing(sp_nested(k).kernel.caches[step][])
            @test isempty(sp_nested(k).tables)
        end
        # A caller-installed row is never a destination, even when it fits.
        foreign = [1.0, 2.0]
        k(u, data)[1] = foreign
        @test k(u, data) == plain(u, data)
        @test foreign == [1.0, 2.0]
        if spec === ScalarProductFixture.gather
            @test_throws BoundsError k(u, [[1, 2], Int[], [1, 2, 3], [2, 2]])
            @test k(u, data) == plain(u, data)
            source = first(k(u, data))
            original = copy(source)
            @test k(source, data) == plain(original, data)
            @test source == original
        else
            # The first result is read *after* another cell could overwrite it.
            for permute in (identity, reverse)
                inputs = permute(k(u, data))
                original = deepcopy(inputs)
                @test k(u, inputs) == plain(u, original)
                @test inputs == original
            end
            empty_inputs = copy(k(u, [Float64[]]))
            @test only(k(u, empty_inputs)) !== only(empty_inputs)
        end

        total = prepare(spec; have, want=:total)
        buffered = prepare_nonallocating(total, u, data)
        ad = prepare_ad(buffered, SP_BACKEND, u, data; active=:u)
        g = similar(u)
        for xs in (data, reverse(data), data), point in (u, -u)
            value, grad = ad_value_and_gradient!(ad, g, point, xs)
            @test value == total(point, xs)
            @test grad == Enzyme.gradient(Enzyme.Reverse, x -> total(x, xs), point)[1]
            @test sp_gradient_bytes(ad, g, (point, xs)) == 0
        end
    end

    # An additional reader and a branch can return either the intermediate
    # or the input. The plate still needs its own copy.
    spec = ScalarProductFixture.selected
    k = prepare_nonallocating(spec, u, rows; have, want=:cells)
    @test typeof(sp_nested(k)).parameters[1] === :copy
    for point in (u, -u)
        @test k(point, rows) == prepare(spec; have, want=:cells)(point, rows)
    end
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
    step = sp_broadcast(plate)
    for data in (rows, sp_rows(zeros(Int, 6)), sp_rows([1, 2, 5, 0, 4, 0]), rows)
        seeded = [(a, length(a)) for a in plate.result]
        args = (u, data, cos)
        @test sp_gradient_bytes(ad, g, args) == 0
        # A previous destination may still have a shadow of its original size.
        @test all(length(a) == n for (a, n) in seeded)
        @test length.(plate.result) == length.(data)
        @test isnothing(plate.kernel.caches[step][])
        @test isempty(plate.tables)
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
