module ADPullbackAliasTests
# Pullback inputs that share memory with what the call reads or writes. A
# NonAllocatingKernel pullback returns borrowed values from storage its
# preparation owns; feeding such a value back (as the seed, the active point,
# an argument or the cotangent destination) must give the mathematical result
# for the inputs' contents at call time. References are closed forms.
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme
const RK = ReactiveKernels
const REV = AutoEnzyme(; mode = Enzyme.Reverse)

@kernel pullback_alias_exp(x::Vector{Float64}) = begin
    y::Vector{Float64} = exp.(x)
    return y
end
# Writing the product into storage that holds `x` would overwrite an input the
# product still reads.
@kernel pullback_alias_matvec(A::Matrix{Float64}, x::Vector{Float64}) = begin
    y::Vector{Float64} = A * x
    return y
end
@kernel pullback_alias_pair(x::Vector{Float64}, z::Vector{Float64}) = begin
    y::Vector{Float64} = exp.(x) .* z
    return y
end
@kernel pullback_ragged(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    f = plate(rows) do row
        x[1] .* row
    end
    h = plate(rows) do row
        x[1] .* row .+ row
    end
    return f, h
end

na(spec, args...; want) = prepare_nonallocating(prepare(spec; want), args...)
function disjoint_bytes(p, dx, s, args::Vararg{Any,N}) where {N}
    ad_value_and_pullback!(p, dx, s, args...)
    @allocated ad_value_and_pullback!(p, dx, s, args...)
end

function check_point(point)
    RK._ad_separate_shared_leaves(point)
    @allocated RK._ad_separate_shared_leaves(point)
end

const n = 16
const x0 = sin.(1.0:n) ./ 2
const x1 = cos.(1.0:n) ./ 3
const s0 = collect(range(0.5, 1.5; length = n))

@testset "unassigned slots do not hide later aliases" begin
    slots = Matrix{Vector{Float64}}(undef, 2, 2)
    row = ones(4)
    slots[2, 2] = row
    ids = Dict{UInt,Nothing}()
    for a in (slots, view(slots, :, 2:2))
        @test RK._ad_shares_memory(a, a, ids)
        @test RK._ad_shares_memory(view(row, 2:3), a, ids)
        @test RK._ad_shares_memory(a, view(row, 2:3), ids)
        @test RK._ad_shares_memory([view(row, 2:3)], a, ids)
        @test !RK._ad_shares_memory([copy(row)], a, ids)
        @test !RK._ad_shares_memory(copy(row), a, ids)
        @test !RK._ad_shares_memory(a, copy(row), ids)
    end
end

@testset "repeated pullbacks of ragged plate outputs" begin
    rows = [collect(1.0:m) for m in (2, 4, 1, 0)]
    seed = ntuple(_ -> ones.(length.(rows)), 2)
    x = fill(0.3, 4)
    dx = similar(x)
    p = prepare_ad_pullback(na(pullback_ragged, x, rows; want = (:f, :h)),
                            REV, seed, x, rows; active = :x)
    for a in (0.3, -0.5, 0.3)
        x[1] = a
        (f, h), g = ad_value_and_pullback!(p, dx, seed, x, rows)
        @test g === dx
        @test g ≈ [28.0, 0, 0, 0]
        @test f == [a .* row for row in rows]
        @test h == [a .* row .+ row for row in rows]
    end
    # One row is empty. All empty arrays share one empty memory from Julia 1.11 on,
    # which is no reason to copy the inputs.
    @test disjoint_bytes(p, dx, seed, x, rows) == 0

    # A fresh outer array can still borrow one of the preparation's rows.
    (f, _), _ = ad_value_and_pullback!(p, dx, seed, x, rows)
    borrowed = copy(seed[1])
    borrowed[2] = f[2]
    expected = 28.0 - sum(rows[2]) + x[1] * sum(abs2, rows[2])
    x[1] = -0.5
    (updated, h), _ = ad_value_and_pullback!(p, dx, (borrowed, seed[2]), x, rows)
    @test updated[2] === borrowed[2]
    @test dx ≈ [expected, 0, 0, 0]
    destination = h[2]
    (_, value), g = ad_value_and_pullback!(p, destination, seed, x, rows)
    @test g === destination
    @test g ≈ [28.0, 0, 0, 0]
    @test value[2] == 0.5 .* rows[2]
end

# The first coordinate scales each cell. The remaining coordinates form
# matrices packed by columns, with a different number of rows per cell.
@kernel pullback_matrix(x, blocks, dims, rows, indices) = begin
    a = x[1]
    z = plate(blocks, dims) do block, shape
        reshape(view(x, block), shape)
    end
    cross2 = plate(z) do cell
        a .* cell[:, 1]
    end
    cross3 = plate(z) do cell
        a .* cell[:, 2] .+ cell[:, 1]
    end
    f = plate(indices) do i
        a .* rows[i]
    end
    h = plate(indices) do i
        a .* rows[i] .+ rows[i]
    end
    return cross2, cross3, f, h
end

function ragged_cost(q, p, dx, seed, x)
    q(x)
    ad_value_and_pullback!(p, dx, seed, x)
    (@allocated(q(x)),
     @allocated(ad_value_and_pullback!(p, dx, seed, x)),
     @allocations(ad_value_and_pullback!(p, dx, seed, x)))
end

@testset "ragged pullbacks of matrix columns and independent rows" begin
    ns = [2, 4, 1]
    dims = [(m, 3) for m in ns]
    rows = [collect(1.0:m) for m in ns]
    offsets = cumsum([1; prod.(dims)])
    blocks = [(offsets[i] + 1):offsets[i + 1] for i in eachindex(ns)]
    bound = (; blocks, dims, rows, indices = collect(eachindex(rows)))
    x = fill(0.3, last(offsets))
    dx = similar(x)
    unit = ntuple(_ -> ones.(ns), 2)
    signed = (copy.(rows), [-row ./ 2 for row in rows])
    # Older Enzyme builds allocate caches of Julia references on each
    # reverse pass even when the per-cell arrays are reused.
    pooled = isdefined(Enzyme, :has_dogfood_repair) &&
             Enzyme.has_dogfood_repair(:tracked_tape_pool)
    @testset "$want" for want in ((:cross2, :cross3), (:f, :h))
        cross = want == (:cross2, :cross3)
        q = prepare_nonallocating(prepare(pullback_matrix; want, bound), x)
        p = prepare_ad_pullback(q, REV, unit, x; active = :x)
        out, _ = ad_value_and_pullback!(p, dx, unit, x)
        saved = map(copy, out)
        for (u, seed) in ((x, unit), (sin.(eachindex(x)), signed), (x, unit))
            original = deepcopy((u, seed))
            (f, h), g = ad_value_and_pullback!(p, dx, seed, u)
            @test (u, seed) == original
            @test g === dx
            @test f === out[1] && h === out[2]
            @test all(f .=== saved[1]) && all(h .=== saved[2])
            expected = zero(u)
            for i in eachindex(ns)
                z = reshape(u[blocks[i]], dims[i])
                v, w = cross ? (z[:, 1], z[:, 2]) : (rows[i], rows[i])
                @test f[i] ≈ u[1] .* v
                @test h[i] ≈ u[1] .* w .+ v
                s, t = seed[1][i], seed[2][i]
                expected[1] += sum(v .* s) + sum(w .* t)
                if cross
                    # Both outputs read the first column. Neither reads the third.
                    dz = reshape(view(expected, blocks[i]), dims[i])
                    dz[:, 1] .= u[1] .* s .+ t
                    dz[:, 2] .= u[1] .* t
                end
            end
            @test g ≈ expected
            primal, bytes, count = ragged_cost(q, p, dx, seed, u)
            @test primal == 0
            if pooled
                @test (bytes, count) == (0, 0)
            end
        end
    end
end

@testset "borrowed NonAllocatingKernel pullback values fed back" begin
    p = prepare_ad_pullback(na(pullback_alias_exp, x0; want = :y), REV, s0, x0;
                            active = :x)
    y, _ = ad_value_and_pullback(p, s0, x0)
    y2, _ = ad_value_and_pullback(p, s0, x1)
    @test y2 === y             # one borrowed buffer, overwritten by each call
    @test y2 ≈ exp.(x1)
    for (xa, xb) in ((x0, x1), (x1, x0), (x0, x0), (x1, x1))
        y, _ = ad_value_and_pullback(p, s0, xa); yc = copy(y)
        @test ad_pullback(p, y, xb) ≈ yc .* exp.(xb)
        y, _ = ad_value_and_pullback(p, s0, xa); yc = copy(y)
        value, cotangent = ad_value_and_pullback(p, y, xb)
        @test value ≈ exp.(xb) && cotangent ≈ yc .* exp.(xb)
        y, _ = ad_value_and_pullback(p, s0, xa)
        value, cotangent = ad_value_and_pullback!(p, y, s0, xb)
        @test cotangent === y
        @test cotangent ≈ s0 .* exp.(xb) && value ≈ exp.(xb)
        y, _ = ad_value_and_pullback(p, s0, xa); yc = copy(y)
        value, cotangent = ad_value_and_pullback(p, s0, y)
        @test value ≈ exp.(yc) && cotangent ≈ s0 .* exp.(yc)
        y, _ = ad_value_and_pullback(p, s0, xa); yc = copy(y)
        dx = zero(x0)
        value, cotangent = ad_value_and_pullback!(p, dx, y, y)
        @test cotangent === dx && dx ≈ yc .* exp.(yc) && value ≈ exp.(yc)
    end

    # Caller-owned overlaps: the seed or the point as the destination.
    s = copy(s0)
    value, cotangent = ad_value_and_pullback!(p, s, s, x1)
    @test cotangent === s && s ≈ s0 .* exp.(x1) && value ≈ exp.(x1)
    x = copy(x1)
    value, cotangent = ad_value_and_pullback!(p, x, s0, x)
    @test cotangent === x && x ≈ s0 .* exp.(x1) && value ≈ exp.(x1)
    x = copy(x0)
    @test ad_pullback(p, x, x) ≈ x0 .* exp.(x0)

    # A value from before a change of length, fed back after it.
    y, _ = ad_value_and_pullback(p, s0, x0); yc = copy(y)
    longer = vcat(x1, [0.25, -0.5]); longer_seed = vcat(s0, [1.0, 2.0])
    value, cotangent = ad_value_and_pullback(p, longer_seed, longer)
    @test value ≈ exp.(longer) && cotangent ≈ longer_seed .* exp.(longer)
    @test ad_pullback(p, y, x1) ≈ yc .* exp.(x1)

    # Disjoint inputs take no copy.
    dx = zero(x0)
    @test disjoint_bytes(p, dx, s0, x0) == 0
    @test dx ≈ s0 .* exp.(x0)
end

@testset "a borrowed value as a seed view" begin
    seed_view = view(copy(s0), 1:n)
    p = prepare_ad_pullback(na(pullback_alias_exp, x0; want = :y), REV,
                            seed_view, x0; active = :x)
    y, _ = ad_value_and_pullback(p, view(s0, 1:n), x0); yc = copy(y)
    @test ad_pullback(p, view(y, 1:n), x1) ≈ yc .* exp.(x1)
end

@testset "an input the product still reads, fed back" begin
    A = [1.0 / (i + j) + (i == j) for i in 1:n, j in 1:n]
    p = prepare_ad_pullback(na(pullback_alias_matvec, A, x0; want = :y), REV,
                            s0, A, x0; active = :x)
    for x in (x0, x1)
        y, _ = ad_value_and_pullback(p, s0, A, x); yc = copy(y)
        value, cotangent = ad_value_and_pullback(p, s0, A, y)
        @test value ≈ A * yc && cotangent ≈ transpose(A) * s0
        y, _ = ad_value_and_pullback(p, s0, A, x); yc = copy(y)
        value, cotangent = ad_value_and_pullback!(p, y, y, A, x)
        @test cotangent === y && y ≈ transpose(A) * yc && value ≈ A * x
    end
    dx = zero(x0)
    @test disjoint_bytes(p, dx, s0, A, x0) == 0
    @test dx ≈ transpose(A) * s0
end

@testset "tuple selector with a borrowed destination component" begin
    z0 = 1 .+ x1 .^ 2
    p = prepare_ad_pullback(na(pullback_alias_pair, x0, z0; want = :y), REV,
                            s0, x0, z0; active = (:x, :z))
    y, _ = ad_value_and_pullback(p, s0, x0, z0)
    dz = zero(z0)
    value, (cx, cz) = ad_value_and_pullback!(p, (y, dz), s0, x1, z0)
    @test cx === y && cz === dz
    @test cx ≈ s0 .* exp.(x1) .* z0 && cz ≈ s0 .* exp.(x1)
    @test value ≈ exp.(x1) .* z0
    y, _ = ad_value_and_pullback(p, s0, x0, z0); yc = copy(y)
    value, (cx, cz) = ad_value_and_pullback(p, y, x1, z0)
    @test cx ≈ yc .* exp.(x1) .* z0 && cz ≈ yc .* exp.(x1)
end

# Bound data with hundreds of fields of mixed kinds, as a model's layout
# constants and data are. The checks unroll over the fields that can hold
# storage: a recursion through the tuple allocated and dispatched at each of
# them, quadratic in their number.
@kernel pullback_wide_bound(x::Vector{Float64}, data) = begin
    y::Vector{Float64} = exp.(x) .* data.scale
    return y
end
function check_bytes(x, held, ids)
    RK._ad_shares_memory(x, held, ids)
    @allocated RK._ad_shares_memory(x, held, ids)
end

@testset "bound data with hundreds of fields" begin
    leaf(i) = (i, Float64(i), fill(Float64(i), 3), collect(1:(i % 5)), isodd(i),
               [Symbol(:s, j) for j in 1:4], nothing)[mod1(i, 7)]
    m = 390
    data = NamedTuple{(ntuple(i -> Symbol(:f, i), m)..., :scale, :late)}(
        (map(leaf, 1:m)..., 2.0, zeros(n)))
    q = prepare_nonallocating(prepare(pullback_wide_bound; want = :y,
                                      bound = (; data)), x0)
    p = prepare_ad_pullback(q, REV, s0, x0; active = :x)
    dx = zero(x0)
    @test disjoint_bytes(p, dx, s0, x0) == 0
    @test dx ≈ 2 .* s0 .* exp.(x0)
    # A destination in the last bound field is found and still written.
    value, cotangent = ad_value_and_pullback!(p, data.late, s0, x1)
    @test cotangent === data.late && cotangent ≈ 2 .* s0 .* exp.(x1)
    @test value ≈ 2 .* exp.(x1)

    nothings = ntuple(_ -> nothing, m)
    for (x, held, shared) in ((view(data.late, 2:3), data, true),
                              (copy(data.late), data, false),
                              (x0, (nothings, data), false),
                              ((1, :a, nothing, view(data.late, 1:2)), data, true),
                              ([view(data.late, 1:2)], (nothings, data), true))
        ids = Dict{UInt,Nothing}()
        @test (@inferred RK._ad_shares_memory(x, held, ids)) == shared
        @test check_bytes(x, held, ids) == 0
    end
end

# One array, or two views that overlap, given for two active inputs: the point's
# shadow would alias too, and both partial derivatives would be their sum.
@kernel shared_inputs(x::AbstractVector{Float64}, y::AbstractVector{Float64}) = begin
    total::Float64 = sum(x .* x .* y)
    return total
end
@kernel shared_fields(r) = begin
    total = sum(r.a .* r.a .* r.b)
    return total
end
@testset "active inputs that share memory" begin
    d, active, want = collect(0.1:0.1:0.4), (:x, :y), :total
    partials(x, y) = (2 .* x .* y, x .* x)
    for (x, y) in ((x0, x0), (view(d, 1:3), view(d, 2:4)), (view(d, 1:2), view(d, 3:4)), (x0, x1))
        known, near = partials(x, y), ≈
        same(g) = all(map(near, values(g), known))
        @test same(ad_gradient(shared_inputs, REV, x, y; active, want))
        # Prepared with inputs that share nothing, and with these.
        for (a, b) in ((deepcopy(x), deepcopy(y)), (x, y))
            p = prepare_ad(shared_inputs, REV, a, b; active, want)
            @test same(ad_gradient(p, x, y))
            @test same(last(ad_value_and_gradient(p, x, y)))
            into = (zeros(length(x)), zeros(length(y)))
            x isa Array && @test same(last(ad_value_and_gradient!(p, into, x, y)))
        end
        q = prepare_ad_pullback(shared_inputs, REV, 1.0, x, y; active, want)
        value, cotangents = ad_value_and_pullback(q, 2.0, x, y)
        @test value ≈ sum(x .* x .* y)
        @test all(map((c, k) -> c ≈ 2 .* k, cotangents, known))
    end
    # The second derivatives, in one direction for each input.
    second = DifferentiationInterface.SecondOrder(REV, AutoEnzyme(; mode = Enzyme.Forward))
    u, v = s0, x1
    h = prepare_ad_hvp(shared_inputs, second, ((u, v),), copy(x0), copy(x0); active, want)
    curved, linear = only(ad_hvp(h, ((u, v),), x0, x0))
    @test curved ≈ 2 .* x0 .* (u .+ v) && linear ≈ 2 .* x0 .* u
    @test d == collect(0.1:0.1:0.4)
    r = (; a = x0, b = x0)
    g = ad_gradient(shared_fields, REV, r; active = :r, want)
    @test g.a ≈ 2 .* x0 .* x0 && g.b ≈ x0 .* x0
    # Inputs that share nothing are not copied.
    point = (x0, view(d, 1:2), Ref(1.0), (; x1, n))
    @test all(map(===, RK._ad_separate_shared_leaves(point), point))
    @test check_point(point) == 0
end

@testset "dataflow pullbacks own no storage and take no copy" begin
    p = prepare_ad_pullback(pullback_alias_exp, REV, s0, x0; active = :x,
                            want = :y)
    @test RK._ad_owned_storage(p) === ()
    y, _ = ad_value_and_pullback(p, s0, x0); yc = copy(y)
    value, cotangent = ad_value_and_pullback(p, y, x1)
    @test value ≈ exp.(x1) && cotangent ≈ yc .* exp.(x1)
end

end
