module DataSplitTests
# `data_split` (src/data_split.jl): the data-versus-varying split of a kernel
# that reads Julia's own code and needs no back end. `test_cpp_data_split.jl`
# tests the search it shares with `cpp_data_split`. Here each value a split
# prepares, or leaves, is one the judge must tell apart.
using ReactiveKernels, LinearAlgebra, Test
using ReactiveKernels: data_split, DataSplit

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
    @test split.prepared == [Symbol("f.omega2"), Symbol("f.PHI"), :total]
    @test inputs_of(split.varying) == [:q, :x, :y, :m, split.prepared...]
    @test inputs_of(split.data) == [:x, :y, :m]
    @test split.types == merge(DN_TYPES, NamedTuple{Tuple(split.prepared)}((Matrix{Float64}, Matrix{Float64}, Float64)))
    @test sprint(show, split) == "DataSplit(prepared = (f.omega2, f.PHI, total))"
    for (x, y, m) in (([-1.0, 0.0, 1.0], [1.0, -0.5, 2.0], 2), (collect(range(-2.0, 0.5; length = 7)), ones(7), 4))
        q = collect(range(0.4, -0.3; length = m + 1))
        @test natively(split, (q, x, y, m), (x, y, m)) ≈ prepare(dn_model; want = :lp)(q, x, y, m) rtol = 1e-14
    end
    @test data_split(dn_model; data = (:x, :y, :m), want = :lp, types = Tuple(DN_TYPES)).prepared == split.prepared
    kept = data_split(dn_model; data = (:x, :y, :m), want = :lp, types = DN_TYPES, keep = (:width, :total))
    @test kept.prepared[1:2] == [:width, :total] && length(kept.prepared) == 4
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

end
