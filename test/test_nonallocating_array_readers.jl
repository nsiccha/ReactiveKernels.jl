module NonallocatingArrayReaders

using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

@kernel selection(q::Vector{Float64}, x::Vector{Vector{Float64}}, ids::Vector{Vector{Int}}) = begin
    cells = plate(x, ids) do row, I
        y = q[1] .+ q[2] .* row
        selected = y[I]
        2.0 .* selected
    end
    total = sum(sum, cells; init = 0.0)
end

# The two reads belong to one broadcast, so both can read through I.
@kernel shared_selection(q::Vector{Float64}, x::Vector{Vector{Float64}},
                         ids::Vector{Vector{Int}}) = begin
    cells = plate(x, ids) do row, I
        y = q[1] .+ q[2] .* row
        selected = y[I]
        selected .* selected
    end
    total = sum(sum, cells; init = 0.0)
end

# Separate consumers keep a buffer. Its length can change without
# changing the number of cells in the plate.
@kernel stored_selection(q::Vector{Float64}, x::Vector{Vector{Float64}},
                         ids::Vector{Vector{Int}}) = begin
    cells = plate(x, ids) do row, I
        y = q[1] .+ q[2] .* row
        selected = y[I]
        squares = selected .* selected
        squares .+ selected
    end
    total = sum(sum, cells; init = 0.0)
end

@kernel slices(q::Vector{Float64}, grid::Matrix{Int}, ids::Vector{Int}) = begin
    products = q .* transpose(q)
    a = products[grid]
    b = products[ids]
    shifted = a .+ 0.1
    centered = b .- 0.1
    total = sum(abs2, shifted) + sum(centered)
end

@kernel slice_rows(q::Vector{Float64}, ids::Vector{Int}) = begin
    products = q .* transpose(q)
    a = products[ids, :]
    b = products[ids]
    shifted = a .+ 0.1
    centered = b .- 0.1
    total = sum(abs2, shifted) + sum(centered)
end

@kernel differences(q::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    cells = plate(rows) do row
        row .* (q[2:4] .- q[1:3])
    end
    total = sum(sum, cells; init = 0.0)
end

@kernel weights(q::Vector{Float64}, w::Vector{Float64}, n::Int) = begin
    squares = q .* q
    a = reshape(squares, n, :)
    weighted = a .* w
    entries = vec(weighted)
    total = sum(abs2, entries)
end

@kernel flatten(q::Vector{Float64}, rows::Vector{Vector{Int}}) = begin
    cells = plate(rows) do row
        q[1] .* row
    end
    flat = reduce(vcat, cells)
    total = sum(abs2, flat)
end

const backend = AutoEnzyme(mode = Enzyme.Reverse)
const audit = (; type_stability = :error, type_stability_level = :all)

# A derivative call has its own buffers. Exercise changed data and returning
# to the original sizes with the same preparation, including primal calls
# between gradients. Check the first result at each size as well as steady use.
function check_calls(native, cached, ordinary, buffered, args)
    saved = deepcopy(args)
    q = first(args)
    g, ref = similar(q), similar(q)
    expected = native(args...)
    @test first(ad_value_and_gradient!(ordinary, ref, args...)) ≈ expected
    for rep in 1:4
        value = cached(args...)
        y, dest = ad_value_and_gradient!(buffered, g, args...)
        rep in (1, 4) || continue
        @test value ≈ expected
        @test dest === g
        @test y ≈ expected
        @test g ≈ ref
    end
    @test (@allocated cached(args...)) == 0
    @test (@allocated ad_value_and_gradient!(buffered, g, args...)) == 0
    @test g ≈ ref
    @test args == saved
end

nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 0
function check_bound(ad, ordinary, args)
    q = first(args)
    g, ref = similar(q), similar(q)
    expected = first(ad_value_and_gradient!(ordinary, ref, args...))
    @test first(ad_value_and_gradient!(ad, g, q)) ≈ expected
    @test g ≈ ref
    @test (@allocated ad_value_and_gradient!(ad, g, q)) == 0
    @test g ≈ ref
end

function check(spec, have, examples)
    args = first(examples)
    native = prepare(spec; have, want = :total, audit...)
    cached = prepare_nonallocating(spec, args...; have, want = :total, audit...)
    ordinary = prepare_ad(native, backend, args...; active = :q, audit...)
    buffered = prepare_ad(cached, backend, args...; active = :q, audit...)
    for values in examples
        check_calls(native, cached, ordinary, buffered, values)
    end
    check_calls(native, cached, ordinary, buffered, args)

    # Bound sizes can change independently of the emitted body.
    function at(values)
        bound = NamedTuple{Base.tail(have)}(Base.tail(values))
        prepare_nonallocating(spec, first(values); have, want = :total, bound, audit...)
    end
    small, large = at(args), at(last(examples))
    @test nodes(code_expr(small)) == nodes(code_expr(large))
    @test small(first(args)) ≈ native(args...)
    @test large(first(last(examples))) ≈ native(last(examples)...)
    ad = prepare_ad(small, backend, first(args); active = :q, audit...)
    check_bound(ad, ordinary, args)
end

@testset "selections, nested broadcasts, reshape readers and ragged concatenation" begin
    q = [0.61, -0.23, 1.2, 2.4]
    x = collect(0.3:0.1:0.8)
    ids = [[1, 4], [5, 4, 1], Int[], [1, 2, 3, 2]]
    changed = [[4, 1, 1], Int[], [4, 5, 4, 6], [1]]
    rows = [x[1:3], x[2:4], x[3:5]]
    for spec in (selection, shared_selection, stored_selection)
        check(spec, (:q, :x, :ids),
              [(q, fill(x, 4), ids), (-q, fill(reverse(x), 4), changed),
               (q, Vector{Float64}[], Vector{Int}[]),
               (q, fill(x, 32), repeat(ids, 8))])
    end
    grid = [1 3; 3 4]
    check(slices, (:q, :grid, :ids),
          [(q, grid, [1, 1, 2]), (x, zeros(Int, 2, 0), Int[]),
           (x, repeat(grid, 4, 3), repeat([3, 1], 9))])
    check(slice_rows, (:q, :ids), [(q, [1, 1, 3]), (q, Int[]), (repeat(q, 2), [2, 2, 4, 7])])
    check(differences, (:q, :rows),
          [(q, rows), (x, Vector{Float64}[]), (-q, repeat(rows, 10))])
    check(weights, (:q, :w, :n),
          [(q, x[1:2], 2), (x, q[1:3], 3), (Float64[], q, 4), (repeat(x, 20), q, 4)])
    check(flatten, (:q, :rows),
          [(q, ids), (-q, changed), (x, [Int[], Int[]]), (q, repeat(ids, 8))])
end

const RK = ReactiveKernels
const BC = Base.Broadcast

@kernel returned(q::Vector{Float64}, x::Vector{Vector{Float64}}, ids::Vector{Vector{Int}}) = begin
    cells = plate(x, ids) do row, I
        y = q[1] .+ q[2] .* row
        y[I]
    end
end

@testset "readers preserve ownership, bounds and escaping headers" begin
    q = [0.61, -0.23, 1.2, 2.4]
    x = [[0.1, 0.3], [0.5, 0.6]]
    ids = [[2, 1], [1, 1]]
    rows = prepare_nonallocating(returned, q, x, ids; have = (:q, :x, :ids), want = :cells)
    first_rows = rows(q, x, ids)
    @test !Base.mightalias(first_rows[1], first_rows[2])
    @test first_rows == [q[1] .+ q[2] .* v[I] for (v, I) in zip(x, ids)]
    # An earlier result may be a later input, even in a different cell.
    input = reverse(first_rows)
    saved = deepcopy(input)
    next_rows = rows(q, input, ids)
    @test next_rows == [q[1] .+ q[2] .* v[I] for (v, I) in zip(saved, ids)]
    @test input == saved
    @test_throws BoundsError rows(q, input, [[3], Int[]])

    grid = [1 3; 3 4]
    picks = prepare_nonallocating(slices; have = (:q, :grid, :ids), want = (:a, :b))
    a, b = picks(q, grid, [1, 2])
    @test a == (q .* transpose(q))[grid] && b == (q .* transpose(q))[[1, 2]]
    @test !Base.mightalias(a, b) && !Base.mightalias(a, q) && !Base.mightalias(b, q)
    @test_throws BoundsError picks(q, fill(17, 1, 2), [1])
    @test_throws BoundsError picks(q, grid, [0])

    # The gather reads the destination at shifted positions. Base must
    # snapshot those entries before the first write.
    src = copy(q)
    dst = view(src, 2:4)
    bc = BC.broadcasted(-, RK._IndexGather(src, 1:3), RK._IndexGather(src, 2:4))
    @test !RK._direct_broadcast(dst, BC.instantiate(bc))
    @test MutatingFunctions.apply!!(dst, RK._MaterializeStep(), bc) == q[1:3] - q[2:4]

    # Equal lengths alone do not make an input row a valid destination.
    row = copy(q)
    op = RK._ConcatenateStep(reduce)
    result = MutatingFunctions.apply!!(row, op, vcat, [Float64[], row])
    @test result == q && !Base.mightalias(row, result)
    @test row == q

    escaped = prepare_nonallocating(weights; have = (:q, :w, :n),
                                     want = (:squares, :a, :weighted, :entries))
    squares, m, w, v = escaped(q, q[1:2], 2)
    @test m isa Matrix && v isa Vector
    @test Base.mightalias(squares, m) && Base.mightalias(w, v)
    @test !Base.mightalias(w, m)
    scalar = prepare_nonallocating(weights; have = (:q, :w, :n), want = :total)
    @test_throws DimensionMismatch scalar(q, q, 3)
    @test_throws DimensionMismatch scalar(q, q, 2)
end

@kernel guarded(q::Vector{Float64}, x::Vector{Vector{Float64}}, ids::Vector{Vector{Int}},
                enabled::Bool) = begin
    total = enabled ? selection(q, x, ids) : q[1]
end

@testset "an inactive selection does not read invalid indices" begin
    q = [0.61, -0.23]
    x = [[0.1, 0.3], [0.5]]
    ids = [[2, 1], [1]]
    have = (:q, :x, :ids, :enabled)
    k = prepare_nonallocating(guarded, q, x, ids, true; have, want = :total, audit...)
    ad = prepare_ad(k, backend, q, x, ids, true; active = :q, audit...)
    g = similar(q)
    bad = [[3], [1]]
    @test k(q, x, bad, false) == q[1]
    @test first(ad_value_and_gradient!(ad, g, q, x, bad, false)) == q[1]
    @test g == [1, 0]
    @test_throws BoundsError k(q, x, bad, true)
    @test first(ad_value_and_gradient!(ad, g, q, x, ids, true)) ≈ 6q[1] + 1.8q[2]
    @test g ≈ [6, 1.8]
end

end
