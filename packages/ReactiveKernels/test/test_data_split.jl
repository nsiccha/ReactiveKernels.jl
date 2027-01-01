module DataSplitTests
# `data_split` (src/data_split.jl): the data-versus-varying split of a kernel
# that reads Julia's own code and needs no back end. `test_cpp_data_split.jl`
# tests the search it shares with `cpp_data_split`. Here each value a split
# prepares, or leaves, is one the judge must tell apart.
using ReactiveKernels, LinearAlgebra, Test
using ReactiveKernels: data_split, DataSplit
using DifferentiationInterface: AutoEnzyme
import Enzyme

tupled(x) = x isa Tuple ? x : (x,)
inputs_of(spec) = [v.name for v in plan(spec).have]
# Both halves of a split together, on the inputs of the whole kernel.
function natively(split, inputs, data)
    prepared = split.data === nothing ? () : tupled(prepare(split.data)(data...))
    prepare(split.varying)(inputs..., prepared...)
end

@kernel dn_smooth(x::Vector{Float64}, m::Int64, beta, scale) = begin
    half = 1.5 * maximum(abs, x)
    rates = [(3.0 * j / (2.0 * half))^2 for j in 1:m]
    omega2 = [rates[j] * k for j in 1:m, k in 1:1]
    PHI = [sin(sqrt(rates[j]) * (v + half)) / sqrt(half) for v in x, j in 1:m]
    d = size(omega2, 2)
    weights = [scale^d * exp(-0.5 * scale^2 * omega2[j, 1]) for j in axes(omega2, 1)]
    value = PHI * (weights .* beta)
    return value
end
@kernel dn_model(q::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}, m::Int64) = begin
    scale = exp(q[1])
    beta = q[2:(m + 1)]
    f = dn_smooth(x, m, beta, scale)
    total = sum(abs2, y)
    width = x[end] - x[1]
    n = length(y)
    literal = [0.5, 0.25]
    lp = sum(y .* f) - 0.5 * total * scale + width * scale + n * q[1] + sum(literal) * q[2]
end
const DN_TYPES = (; q = Vector{Float64}, x = Vector{Float64}, y = Vector{Float64}, m = Int64)

@testset "arrays of a called kernel and reductions over data are prepared" begin
    split = data_split(dn_model; data = (:x, :y, :m), want = :lp, types = DN_TYPES)
    @test split isa DataSplit
    # `size(omega2, 2)`, `axes(omega2, 1)`, `n` and `width` are cheap: they stay.
    @test split.prepared == [Symbol("f.omega2"), :total, Symbol("f.PHI_index"), Symbol("f.PHI_compact")]
    @test inputs_of(split.varying) == [:q, :x, :y, :m, split.prepared...]
    @test inputs_of(split.data) == [:x, :y, :m]
    @test split.types == merge(DN_TYPES, NamedTuple{Tuple(split.prepared)}((Matrix{Float64}, Float64, Vector{Int}, Matrix{Float64})))
    @test sprint(show, split) == "DataSplit(prepared = (f.omega2, total, f.PHI_index, f.PHI_compact))"
    x = [-1.0, 0.0, -0.0, 1.0, 0.0]
    _, _, index, table = prepare(split.data)(x, ones(5), 3)
    @test index == [1, 2, 3, 4, 2] && size(table) == (4, 3)
    for (x, y, m) in (([-1.0, 0.0, 1.0], [1.0, -0.5, 2.0], 2), (collect(range(-2.0, 0.5; length = 7)), ones(7), 4))
        q = collect(range(0.4, -0.3; length = m + 1))
        @test natively(split, (q, x, y, m), (x, y, m)) ≈ prepare(dn_model; want = :lp)(q, x, y, m) rtol = 1e-14
    end
    @test data_split(dn_model; data = (:x, :y, :m), want = :lp, types = Tuple(DN_TYPES)).prepared == split.prepared
    kept = data_split(dn_model; data = (:x, :y, :m), want = :lp, types = DN_TYPES, keep = (:width, :total))
    @test kept.prepared[1:2] == [:width, :total] && length(kept.prepared) == 5
end

# What borrows an input: a check returning it, in the statement or behind a call
# Julia does not inline, a view, a field of a record.
function dn_checked(x, n)
    length(x) == n || throw(DimensionMismatch("no row for $(n) entries"))
    return x
end
@noinline dn_checked_apart(x, n) = dn_checked(x, n)
@kernel dn_pass(q::Float64, x::Vector{Float64}, n::Int64, d::@NamedTuple{w::Vector{Float64}}) = begin
    checked = dn_checked(x, n)
    again = dn_checked_apart(checked, n)
    tail = view(x, 2:n)
    picked = view(x, [2, 1])
    held = d.w
    lp = sum(again .* q) + sum(tail .* q) + sum(picked .* q) + sum(held .* q)
end
# What starts from an input and ends in storage of its own: a variable a closure
# reassigns, a field another call replaces, a reshaped array that grows.
function dn_boxed(x::Vector{Float64})
    foreach(i -> (x = x .+ i), 1:3)
    return x::Vector{Float64}
end
@noinline dn_replace!(r) = (r[] = r[] .+ 1.0; nothing)
dn_replaced(x) = (r = Ref(x); dn_replace!(r); r[])
dn_grown(x) = (v = vec(x); push!(v, 1.0); v)
@kernel dn_changed(q::Float64, x::Vector{Float64}, m::Matrix{Float64}) = begin
    boxed = dn_boxed(x)
    replaced = dn_replaced(x)
    grown = dn_grown(copy(m))
    lp = sum(boxed .* q) + sum(replaced .* q) + sum(grown .* q)
end
# One path returns the input, the other a new array.
@kernel dn_centred(q::Float64, x::Vector{Float64}, on::Bool) = begin
    used = on ? x .- x[1] : x
    lp = sum(used .* q)
end
# One statement with several results is computed once, whatever each result is.
dn_modes(x) = (x .* 2.0, x[1], sum(x))
@kernel dn_multi(q::Float64, x::Vector{Float64}) = begin
    (modes, centre, width) = dn_modes(x)
    lp = sum(modes .* q) + centre * q + width
end
# Scalars: a search and a recursion run loops, an error message's text does not count.
function dn_positive(n)
    n > 0 || throw(ArgumentError("expected a positive count, got $(n)"))
    return n
end
dn_depth(n) = n <= 1 ? 0 : 1 + dn_depth(n ÷ 2)
@kernel dn_scalars(q::Float64, x::Vector{Float64}, n::Int64) = begin
    count = dn_positive(n)
    first_above = searchsortedfirst(x, 0.5)
    depth = dn_depth(n)
    latest = Base.invokelatest(sum, x)::Float64
    corner = min(x[1], x[n])
    lp = q * count + q * first_above + q * depth + q * latest + q * corner
end
@kernel dn_kinds(q::Float64, x::Vector{Float64}, k::Vector{Int64}) = begin
    above = x .> 0.0
    ordered = sort(x)
    stats = (total = sum(x), n = length(x))
    positions = 1:length(x)
    gram = Symmetric(x * x')
    lp = q * sum(above) + q * ordered[1] + stats.total * q + stats.n +
        sum(i -> x[i] * q, positions) + q * gram[1, 2] + sum(x[k] .* q)
end

@testset "what is prepared" begin
    x = [0.25, 0.5, 3.0]
    agrees(split, spec, inputs, data) = natively(split, inputs, data) ≈ prepare(spec; want = :lp)(inputs...)
    pass = data_split(dn_pass; data = (:x, :n, :d), want = :lp)
    @test isempty(pass.prepared) && pass.data === nothing
    @test agrees(pass, dn_pass, (0.3, x, 3, (; w = x)), (x, 3, (; w = x)))
    changed = data_split(dn_changed; data = (:x, :m), want = :lp)
    @test changed.prepared == [:boxed, :replaced, :grown]
    @test agrees(changed, dn_changed, (0.3, x, [1.0 2.0; 3.0 4.0]), (x, [1.0 2.0; 3.0 4.0]))
    centred = data_split(dn_centred; data = (:x, :on), want = :lp)
    @test centred.prepared == [:used]
    @test all(on -> agrees(centred, dn_centred, (0.3, x, on), (x, on)), (true, false))
    multi = data_split(dn_multi; data = :x, want = :lp)
    @test multi.prepared == [:modes, :centre, :width]
    @test agrees(multi, dn_multi, (0.3, x), (x,))
    scalars = data_split(dn_scalars; data = (:x, :n), want = :lp)
    @test scalars.prepared == [:first_above, :depth, :latest]
    @test agrees(scalars, dn_scalars, (0.3, x, 3), (x, 3))
    kinds = data_split(dn_kinds; data = (:x, :k), want = :lp)
    @test Set(kinds.prepared) == Set([:above, :ordered, :stats, :gram])
    # A `BitVector` arrives as C++ and JAX hold it.
    @test kinds.types.above == Vector{Bool} && kinds.types.gram == Symmetric{Float64,Matrix{Float64}}
    @test kinds.types.stats == @NamedTuple{total::Float64, n::Int64}
    @test agrees(kinds, dn_kinds, (0.3, x, [2, 2, 1]), (x, [2, 2, 1]))
end

# Destructuring is positional, including when a called kernel packed its
# results into one named tuple. Losing the field types used to stop reflection
# on the broadcast or silently leave the plate's matrix in the varying cut.
@kernel dn_unpack(x, basis, z) = begin
    (modes, centre, width) = basis
    design = (x .- centre[1]) .* transpose(modes .* width)
    value = design * z
end
@kernel dn_basis(indices, offset, scale) = begin
    return (indices, offset, scale)
end
@kernel dn_nested(x, indices, offset, scale, z) = begin
    basis = dn_basis(indices, offset, scale)
    (modes, centre, width) = basis
    rows = plate(x) do t
        (t - centre[1]) .* (modes .* width)
    end
    design = isempty(rows) ? zeros(0, length(indices)) : stack(rows; dims = 1)
    value = design * z
end

@testset "data matrices from destructured records" begin
    basis = (indices = [2, 1], offset = [0.1], scale = [1.5, 0.5])
    z = [0.2, -0.3]
    for (spec, args) in ((dn_unpack, (; basis)), (dn_unpack, (; basis = Tuple(basis))),
                         (dn_unpack, (; basis = (; basis..., extra = 1))), (dn_nested, basis))
        data = (:x, keys(args)...)
        split = data_split(spec; data, types = map(typeof, (; x = Float64[], args..., z)))
        @test split.prepared == [:design]
        @test split.types.design == Matrix{Float64}
        for x in ([0.1, 0.2, 0.3], Float64[])
            @test natively(split, (x, args..., z), (x, args...)) == prepare(spec)(x, args..., z)
        end
    end
    # A container can itself be concrete while leaving the element types unknown.
    # The generated broadcast still runs, even if the split cannot inspect it.
    x, opaque = [0.1, 0.2], Any[basis...]
    split = data_split(dn_unpack; data = (:x, :basis), types = map(typeof, (x, opaque, z)))
    @test natively(split, (x, opaque, z), (x, opaque)) == prepare(dn_unpack)(x, opaque, z)
end

# An array that only passes a prepared one on is computed from it.
@kernel dn_cos_basis(t::Vector{Float64}, m::Int64) = begin
    table = [cos(v * j) for v in t, j in 1:m]
end
@kernel dn_noise(basis::Matrix{Float64}, b::Vector{Float64}) = begin
    noise = basis * b
end
@kernel dn_basis_model(b::Vector{Float64}, basis::AbstractMatrix{Float64}, t::Vector{Float64}, m::Int64) = begin
    @recipe basis = dn_cos_basis(t, m)
    eta = dn_noise(basis, b)
    lp = sum(eta) + sum(basis * b)
end
@kernel dn_checked_twice(q::Float64, x::Vector{Float64}, n::Int64) = begin
    doubled = x .* 2.0
    checked = dn_checked(doubled, n)
    lp = sum(doubled .* q) + sum(checked .* q)
end

@testset "an array passing a prepared one on is not prepared again" begin
    t, m, b = collect(range(0.1, 1.0; length = 4)), 3, [0.5, -0.25, 1.0]
    for keep in ((), :basis)
        split = data_split(dn_basis_model; data = (:t, :m), have = (:b, :t, :m), want = :lp, keep,
            types = (; b = Vector{Float64}, t = Vector{Float64}, m = Int64))
        @test split.prepared == [:basis] && split.types.basis == Matrix{Float64}
        @test natively(split, (b, t, m), (t, m)) ≈ prepare(dn_basis_model; have = (:b, :t, :m), want = :lp)(b, t, m)
    end
    @test data_split(dn_checked_twice; data = (:x, :n), want = :lp).prepared == [:doubled]
end

# The table that lists the rows of each label of a partitioned plate, and a
# decomposition of data.
@kernel dn_rows(q::Vector{Float64}, y::Vector{Float64}, unit::Vector{Int}) = begin
    fit = plate(y, unit) do v, u
        -(v - q[u])^2
    end
end
const dn_unit = plate_partition(dn_rows, :fit; by = :unit, index = :label, name = :total)
@kernel dn_decomposed(q::Vector{Float64}, x::Matrix{Float64}) = begin
    parts = svd(x)
    lp = sum(parts.V * q) + parts.S[1]
end
@testset "partition tables and decompositions are prepared" begin
    split = data_split(dn_decomposed; data = :x, want = :lp)
    @test split.prepared == [:parts] && split.types.parts <: SVD
    x, q = [2.0 0.5; 0.0 1.0; 1.0 1.0], [0.3, -0.1]
    @test natively(split, (q, x), (x,)) ≈ prepare(dn_decomposed; want = :lp)(q, x)
    y, unit = [1.0, 2.0, 3.0, 4.0], [2, 1, 2, 1]
    rows = data_split(dn_unit; data = (:y, :unit), have = (:q, :y, :unit, :label), want = :total, types = (; label = Int))
    @test length(rows.prepared) == 1 && rows.types[only(rows.prepared)] == Tuple{Vector{Int},Vector{Int}}
    varying, table = prepare(rows.varying), prepare(rows.data)(y, unit)
    for label in 1:2
        @test varying(q, y, unit, label, table) ≈ -sum(abs2, y[unit .== label] .- q[label])
    end
end

@testset "errors name `data_split`" begin
    message(; kwargs...) = try
        data_split(dn_model; want = :lp, types = DN_TYPES, kwargs...)
        "no error"
    catch err
        sprint(showerror, err)
    end
    @test occursin("data_split: `data` names no input", message(; data = ()))
    @test occursin("data_split: `data` names `total`, which is not an input of this cut", message(; data = :total))
    @test occursin("data_split: `keep` names `scale`, which the data inputs do not determine", message(; data = :x, keep = :scale))
end

@kernel dn_powers(x::Vector{Float64}, m::Int) = begin
    centre = sum(x) / length(x)
    table = [(v - centre)^k for v in x, k in 1:m]
    return table
end
@kernel dn_trend(x::Vector{Float64}, w::Vector{Float64}) = begin
    design = dn_powers(x, 2)
    result = design * w
    return result
end

@testset "a typed call still checks and centres its original arguments" begin
    s = data_split(dn_trend; data = :x, want = :result)
    @test :design_compact in s.prepared
    @test any(c -> c.f isa ReactiveKernels._AuthoredCallCheck, plan(s.data).checks)
    x, w = [1.0, 3.0, 1.0], [2.0, 0.5]
    @test natively(s, (x, w), (x,)) ≈ prepare(dn_trend)(x, w)
    @test prepare(dn_trend; bound = (; x))(w) ≈ prepare(dn_trend)(x, w)
end

# Two rows can use the same group, and one row can occur in several groups.
# The matrix is also available by its original name for an observation query.
@kernel row_basis(x::Matrix{Float64}, m::Int, groups::Vector{Int},
                  w::Vector{Float64}, weights::Matrix{Float64}) = begin
    rows = plate(1:size(x, 1)) do i
        values = plate(1:m) do j
            factors = plate(1:size(x, 2)) do k
                return cos(x[i, k] * j)
            end
            return prod(factors)
        end
        return values
    end
    basis = isempty(rows) ? zeros(0, m) : stack(rows; dims = 1)
    shared = basis * w
    selected = weights[groups, :]
    grouped = vec(sum(basis .* selected; dims = 2))
    inline = vec(sum(basis .* weights[groups, :]; dims = 2))
    projected = shared .- sum(shared) / length(shared)
    score = sum(abs2, shared) + sum(abs2, grouped)
    return (shared, grouped)
end

@kernel positioned(x::Vector{Float64}, w::Vector{Float64}) = begin
    rows = plate(1:length(x)) do i
        return [x[i] + i]
    end
    basis = stack(rows; dims = 1)
    result = basis * w
end

@testset "one data table for shared and grouped predictions" begin
    data, want = (:x, :m, :groups), (:shared, :grouped)
    split = data_split(row_basis; data, want)
    @test :basis_compact in split.prepared && !(:basis in split.prepared)
    @test count(==(Matrix{Float64}), values(split.types)) == 1
    make, predict = prepare(split.data), prepare(split.varying)
    one = prepare(extract(split.varying; want = :grouped))
    @test inputs_of(split.varying) == [:x, :m, :groups, :w, :weights, split.prepared...]
    @test :basis_compact in inputs_of(extract(split.varying; want = :shared))
    @test :basis_compact in [v.name for v in plan(split.data).want]
    x = [0.1 0.3; 0.2 0.4; 0.1 0.3; 0.1 0.5; 0.2 0.4; 0.1 0.3]
    for (a, m, g, ng) in ((x, 3, [1, 2, 1, 2, 1, 2], 7),       # sparse, one pair repeats
                           (x[[1, 2, 1, 2], :], 4, [1, 1, 2, 2], 2),  # complete grid
                           (x[1:2, :], 1, [1, 1], 1),           # unique
                           (x[1:0, :], 2, Int[], 2))            # empty
        w = collect(1.0:m)
        weights = reshape(collect(1.0:(ng * m)), ng, m)
        full = [prod(cos.(a[i, :] .* j)) for i in axes(a, 1), j in 1:m]
        prepared = make(a, m, g)
        fields = NamedTuple{Tuple(split.prepared)}(prepared)
        @test fields.basis_compact[fields.basis_index, :] ≈ full
        @test size(fields.basis_compact) == (size(unique(a; dims = 1), 1), m)
        @test length(fields.grouped_rows) == length(unique(zip(fields.basis_index, g)))
        @test fields.grouped_groups[fields.grouped_index] == g
        expected = vec(sum(full .* weights[g, :]; dims = 2))
        args = (a, m, g, w, weights, prepared...)
        shared, grouped = predict(args...)
        @test shared ≈ full * w && grouped ≈ expected
        @test one(args...) ≈ expected
        @test one(a, m, g, w, 2 .* weights, prepared...) ≈ 2 .* expected
    end
    g, m = [1, 2, 1, 2, 1, 2], 3
    w, weights = [0.2, 0.4, -0.5], [0.1 0.2 0.3; -0.4 0.9 -0.8]
    full = prepare(row_basis; want = :basis)(x, m, g, w, weights)
    expected = vec(sum(full .* weights[g, :]; dims = 2))
    bound = prepare(row_basis; want, bound = (; x, m, groups = g))
    @test all(isapprox.(bound(w, weights), (full * w, expected)))
    # A changing row input or a changing number of columns stays live.
    @test !(:basis_compact in data_split(row_basis; data = (:m, :groups), want).prepared)
    @test !(:basis_compact in data_split(row_basis; data = (:x, :groups), want).prepared)
    @test :basis in data_split(row_basis; data, want, keep = :basis).prepared
    @test :basis in data_split(row_basis; data, want = (:basis, :shared)).prepared
    @test :basis in data_split(row_basis; data, want, compact_rows = false).prepared
    more = data_split(row_basis; data, want = (:projected, :inline))
    projected, inline = natively(more, (x, m, g, w, weights), (x, m, g))
    @test projected ≈ full * w .- sum(full * w) / length(g)
    @test inline ≈ expected
    @test :basis_compact in more.prepared && !(:basis in more.prepared)
    @test data_split(positioned; data = :x, want = :result).prepared == [:basis]
    runwith(g, W) = predict(x, m, g, w, W, make(x, m, g)...)[2]
    @test_throws BoundsError runwith(fill(3, length(g)), weights)
    @test_throws DimensionMismatch runwith([1, 2], weights)
    @test_throws DimensionMismatch runwith(g, weights[:, 1:2])
    @test runwith([2], weights) ≈ full * weights[2, :]
    @test runwith(g, weights[:, 1:1]) ≈ vec(sum(full .* weights[g, 1:1]; dims = 2))
end

# A row can read data columns of different types.
@kernel mixed_columns(x::Vector{Float64}, A::Matrix{Float64}, k::Vector{Int}, m::Int, w::Vector{Float64}) = begin
    rows = plate(1:length(x)) do i
        values = plate(1:m) do j
            return x[i] * A[i, j] + k[i]
        end
        return values
    end
    table = isempty(rows) ? zeros(0, m) : stack(rows; dims = 1)
    result = table * w
end

@testset "rows that read columns of different types are type stable" begin
    split = data_split(mixed_columns; data = (:x, :A, :k, :m), want = :result)
    make = prepare(split.data; type_stability = :error)
    x, A, k, w = [1.0, 2.0, 1.0, 1.0], [1.0 2.0; 3.0 4.0; 1.0 2.0; 1.0 2.0], [1, 1, 1, 2], [0.5, -1.0]
    prepared = make(x, A, k, 2)
    fields = NamedTuple{Tuple(split.prepared)}(prepared)
    @test fields.table_index == [1, 2, 1, 3] && size(fields.table_compact) == (3, 2)
    @test prepare(split.varying)(x, A, k, 2, w, prepared...) ≈ (x .* A .+ k) * w
end

# Steps between a table and its product that compute each row from the same
# row: with data for all rows (`a`, `c`, `s`), with data of the row's own (`k`,
# `x`, `g`), under a branch, and without a plate. `spread` reads all rows.
@kernel stepped_rows(x::Vector{Float64}, m::Int, a::Matrix{Float64}, c::Vector{Float64}, k::Vector{Float64},
                     s::Vector{Float64}, C::Matrix{Float64}, g::Vector{Int}, t::Float64, w::Vector{Float64}) = begin
    rows = plate(1:length(x)) do i
        values = plate(1:m) do j
            return sin(x[i] * j)
        end
        return values
    end
    table = isempty(rows) ? zeros(0, m) : stack(rows; dims = 1)
    shifted = table .- a
    masked = k .* (table .- transpose(c))
    centred = table .- transpose(c)
    axis = x .- c[1]
    sloped = t > 0 ? centred .- axis .* transpose(s) : centred
    levelled = table .- transpose(C[:, g])
    keep = k .> 0
    chosen = ifelse.(keep, shifted, 0.0)
    harmonics = Float64.(1:m)
    angles = x .* transpose(harmonics)
    waves = hcat(cos.(angles), sin.(angles))
    spread = table .- sum(table) / length(table)
    by_shifted = shifted * w
    by_masked = masked * w
    by_sloped = sloped * w
    by_levelled = levelled * w
    by_chosen = chosen * w
    both = vcat(w, w)
    by_waves = waves * both
    by_spread = spread * w
end
@kernel stepped_regression(x::Vector{Float64}, v::Vector{Float64}, y::Vector{Float64},
                           b::Vector{Float64}, sigma::Float64) = begin
    angles = x .* transpose(v)
    X = sin.(angles)
    mu = X * b
    return sum(plate(y, mu) do yi, mi
        return -log(sigma) - 0.5 * ((yi - mi) / sigma)^2
    end)
end
const STEPPED = (:shifted, :masked, :sloped, :levelled, :chosen, :waves)

@testset "row-wise steps after a table keep repeated rows together" begin
    data = (:x, :m, :a, :c, :k, :s, :C, :g, :t)
    want = Tuple(Symbol(:by_, name) for name in STEPPED)
    split = data_split(stepped_rows; data, want)
    make, predict = prepare(split.data; type_stability = :error), prepare(split.varying; type_stability = :error)
    whole = prepare(stepped_rows; want)
    full = prepare(stepped_rows; want = STEPPED)
    for name in STEPPED
        @test Symbol(name, :_compact) in split.prepared && name ∉ split.prepared
    end
    m, w = 2, [0.3, -0.8]
    x = repeat([0.1, 0.4, 0.7]; outer = 4)
    a, c, s = [0.5 0.25], [0.5, 0.25], [0.1, 0.2]
    C, one = [0.5 0.1; 0.25 0.3], ones(Int, 12)
    values(x, a, k, g, t) = (x, m, a, c, k, s, C, g, t)
    function check(args; sizes = nothing)
        prepared = make(args...)
        fields = NamedTuple{Tuple(split.prepared)}(prepared)
        for (i, (name, table)) in enumerate(zip(STEPPED, full(args..., w)))
            compact, index = fields[Symbol(name, :_compact)], fields[Symbol(name, :_index)]
            @test compact[index, :] == table
            sizes === nothing || @test size(compact, 1) == sizes[i]
        end
        @test all(predict(args..., w, prepared...) .≈ whole(args..., w))
        @test all(prepare(stepped_rows; want, bound = NamedTuple{data}(args))(w) .≈ whole(args..., w))
    end
    # A mask that follows `x` adds no row; one that does not splits its rows.
    check(values(x, a, Float64.(x .> 0.2), one, 1.0); sizes = (3, 3, 3, 3, 3, 3))
    check(values(x, a, repeat([1.0, 0.0]; inner = 6), one, 1.0); sizes = (3, 6, 3, 3, 6, 3))
    check(values(x, a, [1.0; zeros(11)], repeat([1, 2]; inner = 6), -1.0); sizes = (3, 4, 3, 6, 4, 3))
    # The operand's shape is known only here: one entry, one per row, or all.
    check(values(x, fill(0.5, 1, 1), ones(12), one, 1.0); sizes = (3, 3, 3, 3, 3, 3))
    check(values(x, repeat([1.0, 2.0]; inner = 6)[:, :], ones(12), one, 1.0); sizes = (6, 3, 3, 3, 6, 3))
    check(values(x, [i / j for i in 1:12, j in 1:2], [0.5], [1], 1.0); sizes = (12, 3, 3, 3, 12, 3))
    # Signed zeros stay apart, as for the table itself. `chosen` reads `k .> 0`.
    check(values(x, a, repeat([0.0, -0.0]; inner = 6), one, 1.0); sizes = (3, 6, 3, 3, 3, 3))
    check(values(collect(1.0:12.0), a, ones(12), one, 1.0); sizes = fill(12, 6))
    # One row that a step repeats has more rows than `x`. No row, and one.
    check(values([0.4], a, [1.0, 0.0, 1.0], [1, 2, 1, 2], 1.0))
    check(values([0.4], [i / j for i in 1:3, j in 1:2], ones(3), [1], -1.0))
    check(values([0.4], a, [1.0], [1], 1.0); sizes = ones(Int, 6))
    check(values([0.4], a, Float64[], Int[], 1.0))
    check(values(Float64[], a, Float64[], Int[], 1.0); sizes = zeros(Int, 6))
    check(values(Float64[], a, [1.0], [1], 1.0); sizes = zeros(Int, 6))
    # Operands that do not fit are refused as in the whole kernel.
    for args in (values(x, ones(5, 2), ones(12), one, 1.0), values(x, a, ones(5), one, 1.0),
                 values(x, a, ones(12), ones(Int, 5), 1.0), values(x, ones(1, 3), ones(12), one, 1.0))
        @test_throws DimensionMismatch whole(args..., w)
        @test_throws DimensionMismatch make(args...)
    end
    @test_throws BoundsError make(values(x, a, ones(12), fill(3, 12), 1.0)...)
    # A step that reads every row runs on every row.
    @test :spread in data_split(stepped_rows; data, want = :by_spread).prepared
    # So does one with an operand that varies, which is then no data.
    @test :table in data_split(stepped_rows; data = (:x, :m), want = :by_shifted).prepared
    @test :shifted in data_split(stepped_rows; data, want = :by_shifted, compact_rows = false).prepared
    # A binding keeps the full matrix, so it can still store a regression's fit.
    y, sigma = sin.(1.0:40.0), 0.9
    bound = (; x = collect(1.0:40.0) ./ 7, v = [1.0, 2.0], y)
    regression = prepare(stepped_regression; bound)
    @test count(r -> r.op isa ReactiveKernels._LSRegion, regression.plan.recipes) == 1
    @test regression(w, sigma) ≈ prepare(stepped_regression)(bound.x, bound.v, y, w, sigma)
    @test :X_compact in data_split(stepped_regression; data = (:x, :v, :y)).prepared
    # The table itself can still be requested; the step reads its own rows.
    kept = data_split(stepped_rows; data, want = (:table, :by_shifted)).prepared
    @test :table in kept && :shifted_compact in kept && :shifted ∉ kept
end

# The child unpacks a single settings record and the caller unpacks the
# varying weights. The type of each field matters on both sides of the cut.
@kernel axis_table(x, settings) = begin
    width, powers, origin = settings
    m = length(powers)
    rows = plate(1:size(x, 1)) do i
        values = plate(1:m) do j
            return ((x[i, 1] - origin[1]) / width[1])^powers[j]
        end
        return values
    end
    basis = isempty(rows) ? zeros(0, m) : stack(rows; dims = 1)
end
@kernel axis_terms(x::Vector{Float64},
                   settings::@NamedTuple{width::Vector{Float64}, powers::Vector{Int}, origin::Vector{Float64}},
                   groups::Vector{Int}, params::Tuple{Vector{Float64},Matrix{Float64}}) = begin
    coefficients, by_group = params
    design = axis_table(x, settings)
    shared = design * coefficients
    rows = by_group[groups, :]
    grouped = vec(sum(design .* rows; dims = 2))
    return (shared, grouped)
end

@testset "destructured row settings and weights in a composed kernel" begin
    settings = (; width = [2.0], powers = [1, 2], origin = [-1.0])
    params = ([2.0, 3.0], [1.0 2.0; 3.0 4.0])
    split = data_split(axis_terms; data = (:x, :settings, :groups))
    @test :design_compact in split.prepared && !(:design in split.prepared)
    @test :grouped_index in split.prepared
    make = prepare(split.data; type_stability = :error)
    predict = prepare(split.varying; type_stability = :error)
    for x in ([1.0, 3.0, 1.0], [1.0, 3.0, 5.0])
        groups = [1, 2, 1]
        prepared = make(x, settings, groups)
        fields = NamedTuple{Tuple(split.prepared)}(prepared)
        @test size(fields.design_compact) == (length(unique(x)), 2)
        expected = prepare(axis_terms)(x, settings, groups, params)
        @test predict(x, settings, groups, params, prepared...) == expected
        bound = prepare(axis_terms; bound = (; x, settings, groups))
        @test bound(params) == expected
        @test any(a -> a isa Matrix && size(a) == size(fields.design_compact), bound.constants)
    end
end

@kernel typed_stack(x::Vector{Float64}, w::Vector{Float64}) = begin
    rows = plate(1:length(x)) do i
        return [x[i] / 3, x[i]^2 / 7]
    end
    basis::Matrix{Float32} = stack(rows; dims = 1)
    result = basis * w
end

@kernel typed_rows(x::Vector{Float64}, w::Vector{Float64}) = begin
    rows::Vector{Vector{Float32}} = plate(1:length(x)) do i
        return [x[i] / 3, x[i]^2 / 7]
    end
    basis = stack(rows; dims = 1)
    result = basis * w
end

@testset "a compact table keeps conversions of its rows and of the stack" begin
    x, w = [1.0, 3.0, 1.0, 5.0], [2.0, 0.5]
    expected = Float32.(hcat(x ./ 3, x .^ 2 ./ 7)) * w
    for spec in (typed_stack, typed_rows)
        @test prepare(spec)(x, w) == expected
        @test prepare(spec; bound = (; x))(w) == expected
        split = data_split(spec; data = :x)
        prepared = prepare(split.data)(x)
        fields = NamedTuple{Tuple(split.prepared)}(prepared)
        @test split.types.basis_compact === Matrix{Float32}
        @test fields.basis_compact isa Matrix{Float32}
        @test size(fields.basis_compact) == (3, 2)
        @test prepare(split.varying)(x, w, prepared...) == expected
    end
end

# The steps run in called kernels with typed arguments, one of which takes the
# table, and return with another value.
@kernel masked_table(table::Matrix{Float32}, mask::Vector{Float64}) = begin
    masked = mask .* table
    return masked
end
@kernel anchored_table(x::Vector{Float64}, m::Int, anchor::Vector{Float64}, mask::Vector{Float64}) = begin
    raw = [v^j for v in x, j in 1:m]
    shifted::Matrix{Float32} = raw .- transpose(anchor)
    table = masked_table(shifted, mask)
    scales = Float64.(1:m)
    return (table, scales)
end
@kernel anchored_terms(x::Vector{Float64}, m::Int, anchor::Vector{Float64}, mask::Vector{Float64},
                       w::Vector{Float64}, groups::Vector{Int}, weights::Matrix{Float64}) = begin
    basis, scales = anchored_table(x, m, anchor, mask)
    shared = basis * (scales .* w)
    grouped = vec(sum(basis .* weights[groups, :]; dims = 2))
    return (shared, grouped)
end

@testset "steps in a called kernel, with a converted value between them" begin
    data = (:x, :m, :anchor, :mask, :groups)
    split = data_split(anchored_terms; data)
    @test :basis_compact in split.prepared && :basis ∉ split.prepared
    # The check of `masked_table` reads the short table, so no full one is made.
    @test !any(v.name in (:raw, :shifted) || endswith(string(v.name), ".shifted")
               for r in prepare(split.data).plan.recipes for v in r.outputs)
    x, m, anchor, mask = [1.0, 3.0, 1.0, 5.0, 3.0], 2, [0.1, 0.7], [1.0, 1.0, 1.0, 0.0, 1.0]
    w, groups, weights = [2.0, 0.5], [1, 2, 1, 2, 1], [1.0 2.0; 3.0 4.0]
    prepared = prepare(split.data)(x, m, anchor, mask, groups)
    fields = NamedTuple{Tuple(split.prepared)}(prepared)
    expected = mask .* Float32.([x x .^ 2] .- [0.1 0.7])
    @test size(fields.basis_compact) == (3, 2) && fields.basis_compact[fields.basis_index, :] == expected
    args = (x, m, anchor, mask, w, groups, weights)
    @test all(prepare(split.varying)(args..., prepared...) .≈ prepare(anchored_terms)(args...))
    @test all(prepare(anchored_terms; bound = (; x, m, anchor, mask, groups))(w, weights) .≈
              prepare(anchored_terms)(args...))
end

# Called kernels that check their table: one takes the table of a product, one
# the table before a step.
split_width(X, n) = size(X, 2) == n ? nothing : throw(DimensionMismatch("the table must have n columns"))
@kernel checked_product(X::Matrix{Float64}, w::Vector{Float64}, n::Int) = begin
    out = X * w
    return out
end
ReactiveKernels.input_check!(checked_product, :X, split_width, :X, :n)
@kernel checked_step(X::Matrix{Float64}, a::Matrix{Float64}, n::Int) = begin
    out = X .- a
    return out
end
ReactiveKernels.input_check!(checked_step, :X, split_width, :X, :n)
@kernel checked_tables(x::Vector{Float64}, m::Int, a::Matrix{Float64}, n::Int, w::Vector{Float64}) = begin
    table = [sin(v * j) for v in x, j in 1:m]
    shifted = table .- a
    direct = checked_product(table, w, n)
    after = checked_product(shifted, w, n)
    basis = checked_step(table, a, n)
    before = basis * w
end

@testset "a called kernel's check of a table with repeated rows runs" begin
    x, a, w = repeat([0.1, 0.4], 3), [0.5 0.25], [0.3, -0.8]
    for want in (:direct, :after, :before)
        whole = prepare(checked_tables; want)
        split = data_split(checked_tables; data = (:x, :m, :a, :n), want)
        run(n) = (data = (x, 2, a, n); prepare(split.varying)(data..., w, tupled(prepare(split.data)(data...))...))
        bound(n) = prepare(checked_tables; want, bound = (; x, m = 2, a, n))(w)
        @test run(2) ≈ bound(2) ≈ whole(x, 2, a, 2, w)
        for f in (n -> whole(x, 2, a, n, w), run, bound)
            @test_throws DimensionMismatch f(3)
        end
    end
end

# A method added to a Julia function can change an input even when the
# function's name has no bang. The first and third entries start equal,
# but only the first entry changes before the row reads it.
struct RowMark end
@traceable Base.sum(::RowMark, x, y) = (x[1] += 1; y)

@kernel marked_rows(x::Vector{Float64}, w::Vector{Float64}) = begin
    rows = plate(1:length(x)) do i
        return [sum(RowMark(), x, 2.0) + x[i], x[i]]
    end
    basis = stack(rows; dims = 1)
    result = basis * w
end

@kernel separate_entries(x::Vector{Float64}, w::Vector{Float64}) = begin
    rows = plate(1:length(x)) do i
        return [sum(RowMark(), x, 2.0), x[i]]
    end
    basis = stack(rows; dims = 1)
    result = basis * w
end

@kernel marked_groups(x::Vector{Float64}, w::Matrix{Float64}, groups::Vector{Int}) = begin
    rows = plate(1:length(x)) do i
        return [sum(RowMark(), x, 2.0) + x[i], x[i]]
    end
    basis = stack(rows; dims = 1)
    result = vec(sum(basis .* w[groups, :]; dims = 2))
end

@testset "a write through a row argument keeps every row" begin
    x, w = [1.0, 3.0, 1.0, 5.0], [2.0, 0.5]
    for (spec, third) in ((marked_rows, 6.5), (separate_entries, 4.5))
        expected = prepare(spec)(copy(x), w)
        @test expected[3] == third
        @test prepare(spec; bound = (; x = copy(x)))(w) == expected
        for compact_rows in (true, false)
            split = data_split(spec; data = :x, compact_rows)
            @test :basis_compact ∉ split.prepared
            input = copy(x)
            @test natively(split, (input, w), (input,)) == expected
        end
    end
    weights, groups = [2.0 0.5; 1.0 0.5], [1, 2, 1, 2]
    expected = prepare(marked_groups)(copy(x), weights, groups)
    @test expected[3] == 6.5
    @test prepare(marked_groups; bound = (; x = copy(x), groups))(weights) == expected
    split = data_split(marked_groups; data = (:x, :groups))
    @test :basis_compact ∉ split.prepared
    input = copy(x)
    @test natively(split, (input, weights, groups), (input, groups)) == expected
end

@testset "reverse through the shared and grouped products" begin
    s = data_split(row_basis; data = (:x, :m, :groups), want = :score)
    make, score = prepare(s.data), prepare(s.varying)
    m, w = 3, [0.2, 0.4, -0.5]
    x = [0.1 0.3; 0.2 0.4; 0.1 0.3; 0.2 0.4; 0.1 0.3]
    full = [prod(cos.(x[i, :] .* j)) for i in axes(x, 1), j in 1:m]
    # The last pair repeats, so both products must accumulate its derivative.
    for (g, n) in (([1, 1, 2, 2, 1], 2), ([1, 1, 2, 3, 1], 3))
        weights = reshape(collect(1.0:(n * m)), n, m)
        args = (x, m, g, w, weights, make(x, m, g)...)
        ad = prepare_ad(score, AutoEnzyme(; mode = Enzyme.Reverse), args...; active = (:w, :weights))
        value, (dw, dweights) = ad_value_and_gradient(ad, args...)
        a, b = full * w, vec(sum(full .* weights[g, :]; dims = 2))
        @test value ≈ sum(abs2, a) + sum(abs2, b)
        @test dw ≈ 2 .* (full' * a)
        expected = zeros(n, m)
        for i in eachindex(g)
            expected[g[i], :] .+= 2 .* b[i] .* full[i, :]
        end
        @test dweights ≈ expected
    end
end

end
