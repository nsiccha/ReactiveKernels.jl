module GatheredAssignmentOrderTests
using Test, Random, Distributions, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme, value_and_gradient

const BACKEND = AutoEnzyme(; mode=Enzyme.Reverse)

# Ordinary module calls retain materialized arrays, as downstream model
# helpers do. The independent density below spells out their arithmetic.
field_values(z, s) = z .* s
edge_values(v, left, right) = (v[left] .- v[right]).^2

# The overlay adds another reader of the field. The temporary introduced for
# vcat belongs to `padded`, even though the overlay appends `differences` after
# it. Materializing that temporary early changes reverse accumulation order.
# The small case differs at four of the five points without the ordering fix.
@rkppl law(n, picks, location0, scale0) = begin
    scale ~ HalfNormal(scale0)
    field[1:n] .~ Normal.(location0, scale0)
    padded = (vcat(field, location0))[picks]
    return scale .* padded
end

@rkppl direct(n, picks, left, right, location0, scale0) = begin
    scale ~ HalfNormal(scale0)
    z[1:n] .~ Normal.(location0, scale0)
    field = field_values(z, scale0)
    differences = edge_values(field, left, right)
    packed = vcat(differences, location0)
    padded = (vcat(field, location0))[picks]
    return scale .* padded
end

const model = @rkppl begin
    f ~ law(n, picks, location0, scale0)
    intercept ~ Normal(location0, scale0)
    mu = intercept .+ f
    y .~ Normal.(mu, scale0)
end
const authored = @rkppl begin
    f ~ direct(n, picks, left, right, location0, scale0)
    intercept ~ Normal(location0, scale0)
    mu = intercept .+ f
    y .~ Normal.(mu, scale0)
    t .~ Normal.(f.packed, scale0)
end
const overlay = quote
    f.z[1:n] .~ Normal.(location0, scale0)
    f.field = field_values(f.z, scale0)
    f.differences = edge_values(f.field, left, right)
    f.packed = vcat(f.differences, location0)
    t .~ Normal.(f.packed, scale0)
end

function native(u, d)
    scale, intercept = exp(u[1]), u[2]
    z = view(u, 3:length(u))
    field = z .* d.scale0
    differences = (field[d.left] .- field[d.right]).^2
    packed = vcat(differences, d.location0)
    padded = vcat(field, d.location0)[d.picks]
    mu = intercept .+ scale .* padded
    return log(2) + logpdf(Normal(0, d.scale0), scale) + u[1] +
        logpdf(Normal(d.location0, d.scale0), intercept) +
        sum(logpdf.(Normal(d.location0, d.scale0), z)) +
        sum(logpdf.(Normal.(mu, d.scale0), d.y)) +
        sum(logpdf.(Normal.(packed, d.scale0), d.t))
end

function check(data)
    saved_data = deepcopy(data)
    plans = map((merge(model, overlay), authored)) do m
        bind_data(lower_rkppl(m, data; conditioned=(:y, :t)), data)
    end
    builds = map(build_kernel, plans)
    names = [Symbol("f.scale"), :intercept,
        (Symbol("f.z.", i) for i in 1:data.n)...]
    @test all(b -> coordinate_names(b.layout) == names, builds)
    samplers = map((b, p) -> prepare_sampler(b, p, zeros(b.layout.total);
        backend=BACKEND), builds, plans)
    rng = Xoshiro(7)
    for _ in 1:5
        u = 0.4 .* randn(rng, length(names))
        saved = copy(u)
        results = map(s -> sampler_value_and_gradient!(s, similar(u), u), samplers)
        @test isequal(results[1], results[2])
        expected = value_and_gradient(v -> native(v, data), BACKEND, u)
        @test results[1][1] ≈ expected[1] rtol=1e-12
        @test results[1][2] ≈ expected[2] rtol=1e-12 atol=1e-12
        @test u == saved
    end
    @test data == saved_data
    return builds
end

@testset "a scoped overlay preserves gathered-field reverse accumulation" begin
    original = deepcopy(model.ast)
    small = (; n=4, picks=[1, 2, 3, 4, 5, 1, 3], left=[1, 2, 3, 1],
        right=[2, 3, 4, 4], location0=0.0, scale0=1.0,
        y=[0.2, -0.4, 0.7, -0.1, 0.3, 0.2, -0.9], t=[0.5, -0.4, 0.3, -0.2, 0.1])
    # Unequal occurrence counts and repeated edges accumulate into the same
    # field elements. Extents and numerical settings remain data.
    large = (; n=12, picks=vcat(repeat(1:12, 3), [13, 1, 7]),
        left=repeat(collect(1:11), 2), right=repeat(collect(2:12), 2),
        location0=0.2, scale0=1.3, y=sin.(1:39), t=cos.(1:23))
    builds = map(d -> Base.invokelatest(check, d), (small, large))
    structure(b) = [(r.kind, r.depth) for r in recipe_inventory(b.spec)]
    @test structure(builds[1][1]) == structure(builds[2][1])
    Base.invokelatest(check, (; n=0, picks=Int[], left=Int[], right=Int[],
        location0=0.0, scale0=1.0, y=Float64[], t=[0.1]))
    @test model.ast == original
end

@testset "an inactive gathered value keeps its guard" begin
    guarded = @rkppl begin
        z[1:n] .~ Normal.(location0, scale0)
        selected = active ? (vcat(z, location0))[picks] : copy(z)
        y .~ Normal.(selected, scale0)
    end
    for active in (false, true)
        data = (; n=4, location0=0.0, scale0=1.2, active,
            picks=active ? [4, 3, 2, 1] : [100, 100, 100, 100], y=[0.2, -0.1, 0.3, -0.4])
        plan = bind_data(lower_rkppl(guarded, data; conditioned=(:y,)), data)
        built = build_kernel(plan)
        u = [0.2, -0.3, 0.4, -0.1]
        sampler = prepare_sampler(built, plan, u; backend=BACKEND)
        actual = sampler_value_and_gradient!(sampler, similar(u), u)
        target(v) = sum(logpdf.(Normal(data.location0, data.scale0), v)) +
            sum(logpdf.(Normal.(active ? vcat(v, data.location0)[data.picks] : copy(v),
                data.scale0), data.y))
        expected = value_and_gradient(target, BACKEND, u)
        @test actual[1] ≈ expected[1] rtol=1e-12
        @test actual[2] ≈ expected[2] rtol=1e-12 atol=1e-12
    end
end
end
