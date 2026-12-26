module JAXPreparedMaskTests
# What data alone decide is computed once, in `prepare_data`: the positions a mask
# selects, which the functions searched for at every call, and whole arrays of literal
# powers, `x .^ 2`, which `prepare_data` computed one entry at a time.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const Mask = Vector{Bool}
const M = Matrix{Float64}
const CASES = NamedTuple[]
case(name, kernel, args; have, data, want = :total, grad = true) =
    push!(CASES, (; name, kernel, args, have, data, want, grad))

@kernel selected(z::V, y::V, observed::Mask) = begin
    mu = exp.(z)
    total = sum(abs2, y .- mu[observed])
    return total
end
@kernel both_parts(z::V, w::V, observed::Mask) = begin
    seen = z[observed]
    rest = z[.!observed]
    total = sum(seen .* w[observed]) - 2 * sum(rest) + length(seen)
    return total
end
@traceable function written(z, observed)
    a = zeros(length(z))
    a[observed] .= 2 .* z[observed]
    a[.!observed] .= -1.0
    a[observed] .+= 1.0
    a
end
@kernel stores(z::V, observed::Mask) = begin
    total = sum(written(z, observed) .^ 3)
    return total
end
@kernel masked_rows(z::V, S::M, observed::Mask) = begin
    B = z .* S
    part = B[observed, :]
    total = sum(part .* part) + size(part, 1) - 2 * sum(B[observed, 1])
    return total
end
@kernel in_cells(z::V, groups::Vector{Int}, observed::Mask) = begin
    cells = plate(groups, Ref(z), Ref(observed)) do g, z, observed
        sum(z[observed]) * z[g]
    end
    total = sum(cells)
    return total
end
@kernel in_ragged_cells(z::V, rows::Vector{V}, masks::Vector{Mask}) = begin
    cells = plate(rows, masks, Ref(z)) do r, m, z
        sum(r[m]) * z[1]
    end
    total = sum(cells)
    return total
end

const Z = [0.3, -0.2, 0.9, 1.4]
for (label, m) in ("some" => [true, false, true, true], "none" => falses(4), "all" => trues(4))
    mask = Mask(m)
    case("selected, $label", selected, (Z, ones(count(mask)), mask); have = (:z, :y, :observed), data = (:y, :observed))
    case("both parts, $label", both_parts, (Z, [1.0, 2.0, 3.0, 4.0], mask); have = (:z, :w, :observed), data = (:w, :observed))
    case("stores, $label", stores, (Z, mask); have = (:z, :observed), data = (:observed,))
    case("rows, $label", masked_rows, (Z, [1.0 2.0; 0.5 1.0; -1.0 0.3; 2.0 0.1], mask); have = (:z, :S, :observed), data = (:S, :observed))
    case("in cells, $label", in_cells, (Z, [2, 4], mask); have = (:z, :groups, :observed), data = (:groups, :observed))
    # The same mask as an input of the functions.
    case("selected, $label, no data", selected, (Z, ones(count(mask)), mask); have = (:z, :y, :observed), data = ())
end
case("a longer mask", selected, (Z, ones(3), Mask([1, 0, 1, 1, 0])); have = (:z, :y, :observed), data = (:y, :observed))
case("a shorter mask", selected, (Z, ones(2), Mask([1, 0, 1])); have = (:z, :y, :observed), data = (:y, :observed))
case("another number of values", selected, (Z, ones(2), Mask([1, 0, 1, 1])); have = (:z, :y, :observed), data = (:y, :observed))
case("ragged cells", in_ragged_cells, (Z, [[1.0, 2.0], [3.0], V()], [Mask([1, 0]), Mask([1]), Mask()]);
     have = (:z, :rows, :masks), data = (:rows, :masks))

const NAMES = Symbol[]
for (k, (f, n)) in enumerate(Iterators.product(("x", "k"), (-5, -3, -2, -1, 1, 2, 3, 4, 7)))
    name = Symbol(:power_, k)
    kernel = @eval @kernel $name(s::Float64, x::V, k::Vector{Int}) = begin
        q = $(Meta.parse("$f .^ $n"))
        total = s * sum(q)
        return total
    end
    push!(NAMES, name)
    case("$f .^ $n", kernel, (2.0, [0.1, -0.7, 1.3, 1 / 3], [3, -2, 1, 7]); have = (:s, :x, :k), data = (:x, :k))
end

@testset "prepared masks and powers give Julia's results" begin
    rk_jax_test_cases(CASES)
end
@testset "a mask that is data is searched once" begin
    for (k, have, data) in ((selected, (:z, :y, :observed), (:y, :observed)),
                            (both_parts, (:z, :w, :observed), (:w, :observed)), (stores, (:z, :observed), (:observed,)),
                            (masked_rows, (:z, :S, :observed), (:S, :observed)))
        text = jax_source(k; have, want = :total, data).text
        @test !occursin("jnp.nonzero(", text)
        # Nor does the index that comes from it need a check at every call.
        @test !occursin(r"^ *_rk_check\("m, split(text, "def kernel(")[2])
    end
end
@testset "literal powers are computed on whole arrays" begin
    for name in NAMES
        text = jax_source(getglobal(@__MODULE__, name); have = (:s, :x, :k), want = :total, data = (:x, :k)).text
        @test !occursin("np.vectorize(", text) && !occursin("no host translation", text)
    end
end
# A cube is `x * x * x`, which rounds twice.
@kernel cubes(s::Float64, x::V) = begin
    q = x .^ 3
    total = s * q[1]
    return total
end
@testset "a prepared cube is Julia's to the last digit" begin
    if rk_jax_available()
        src = jax_source(cubes; have = (:s, :x), want = :total, data = (:x,))
        xs = [v for v in 0.1:0.1:9.0 if v * v * v != Float64(big(v)^3)][1:5]
        got = rk_jax_evaluate_cases([(; src, args = (1.0, [v]), grad = false, prepare = true) for v in xs])
        @test [g.value for g in got] == xs .^ 3
    end
end

end
