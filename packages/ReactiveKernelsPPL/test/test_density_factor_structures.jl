using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
import Distributions

const _STRUCTURE_FACTOR_REVERSE = ReactiveKernels.DifferentiationInterface.AutoEnzyme(; mode = Enzyme.Reverse)

struct DensityStructureReads <: AbstractVector{Float64}
    values::Vector{Float64}
    reads::Vector{Int}
end
Base.size(v::DensityStructureReads) = size(v.values)
Base.IndexStyle(::Type{DensityStructureReads}) = IndexLinear()
Base.getindex(v::DensityStructureReads, i::Int) = (push!(v.reads, i); v.values[i])

function _check_density_structure(built, plan, selected, u, support, reference)
    @test factor_support(selected; u0 = u) == support
    for event in selected
        @test factor_support(selected.catalogue, event; u0 = u) ⊆ support
    end
    q = prepare_query(built, plan, selected; u0 = u)
    recording = DensityStructureReads(u, Int[])
    @test q(recording) ≈ reference(u)
    @test sort(unique(recording.reads)) == support
    ad = prepare_query_ad(prepare_ad, built, plan, selected,
        _STRUCTURE_FACTOR_REVERSE, u; coordinates = :support)
    for shift in (0.0, 0.1)
        active = u[support] .+ shift
        point = copy(u)
        point[support] = active
        value, gradient = ad_value_and_gradient(ad, u, active)
        @test value ≈ reference(point)
        h = 1e-5
        expected = map(support) do index
            plus, minus = copy(point), copy(point)
            plus[index] += h
            minus[index] -= h
            (reference(plus) - reference(minus)) / (2h)
        end
        @test gradient ≈ expected rtol = 1e-6 atol = 1e-8
    end
    (; query = q, ad)
end

_density_structure_nodes(x::Expr) = 1 + sum(_density_structure_nodes, x.args; init = 0)
_density_structure_nodes(x) = 0

@testset "unselected scalar Jacobians read no coordinates" begin
    model = RKPPLModel(quote
        sd ~ Exponential(1.0)
        a ~ Normal(0.0, 1.0)
        tau ~ Exponential(1.0)
        loc = a .+ x
        r[1:R] .~ Normal.(loc, sd)
        z[1:n] .~ Normal.(0.4, tau)
    end, @__MODULE__)
    types = Tuple{DataType,DataType}[]
    sizes = Tuple{Int,Int}[]
    for R in (1, 4, 103)
        x = [0.1i for i in 1:R]
        plan = bind_data(model(; R, x, n = 2R))
        built = build_kernel(plan)
        u = [0.2sin(i) for i in 1:built.layout.total]
        catalogue = density_factors(built, plan)
        entry(name) = only(e for e in built.layout.entries if e.name === name)
        at(name, i = 1) = entry(name).offset + i - 1
        i = min(R, 2)
        r = select_factors(catalogue; kind = :prior, site = :r, entries = i)
        z = select_factors(catalogue; kind = :prior, site = :z, entries = i)
        # A query retains every catalogue plate, including the unselected
        # one-cell Jacobian of the other positive scalar. Its empty partition
        # must read nothing, just as an empty partition of a longer plate does.
        rq = _check_density_structure(built, plan, r, u,
            sort([at(:sd), at(:a), at(:r, i)]), point ->
                Distributions.logpdf(Distributions.Normal(point[at(:a)] + x[i],
                    exp(point[at(:sd)])), point[at(:r, i)]))
        zq = _check_density_structure(built, plan, z, u,
            sort([at(:tau), at(:z, i)]), point ->
                Distributions.logpdf(Distributions.Normal(0.4, exp(point[at(:tau)])),
                    point[at(:z, i)]))
        @test typeof(rq.query) === typeof(zq.query)
        @test typeof(rq.ad) === typeof(zq.ad)
        push!(types, (typeof(rq.query), typeof(rq.ad)))
        push!(sizes, (_density_structure_nodes(code_expr(rq.query)),
            _density_structure_nodes(code_expr(rq.ad.prepared.kernel))))
        if R == 4
            for (selection, ordinary) in ((r, rq.ad), (z, zq.ad))
                recording = DensityStructureReads(u, Int[])
                # The public query normalizes its exemplar to a Vector. Type
                # the same plan on a recorder at the operator-preparation seam
                # so the ordinary reverse call can expose any base reads.
                function recorded_prepare(kernel, backend, base, active, context...; kwargs...)
                    args = (recording, active, context...)
                    typed = prepare(kernel.plan; exemplars = args)
                    prepare_ad(typed, backend, args...; kwargs...)
                end
                recorded = prepare_query_ad(recorded_prepare, built, plan, selection,
                    _STRUCTURE_FACTOR_REVERSE, u; coordinates = :support)
                active = u[recorded.coordinates]
                expected_value, expected_gradient = ad_value_and_gradient(ordinary, u, active)
                empty!(recording.reads)
                value, gradient = ad_value_and_gradient(recorded, recording, active)
                @test value ≈ expected_value
                @test gradient ≈ expected_gradient
                @test isempty(recording.reads)
            end
        end
    end
    @test all(==(first(types)), types)
    @test all(==(first(sizes)), sizes)
end

@testset "independent multivariate draws retain local whole-event evaluation" begin
    for orientation in (:rows, :cols), J in (3, 103)
        dims = orientation === :rows ? :(1:J, 1:2) : :(1:2, 1:J)
        slices = orientation === :rows ? :eachrow : :eachcol
        model = RKPPLModel(quote
            M[$(dims.args...)] .~ Normal.(0.3, 1.7)
            $slices(B[$(dims.args...)]) .~ MvNormalCholesky.($slices(M), Ref(F))
        end, @__MODULE__)
        F = [1.2 0.0; 0.3 0.8]
        plan = bind_data(model(; J, F))
        built = build_kernel(plan)
        u = [0.2sin(i) for i in 1:built.layout.total]
        catalogue = density_factors(built, plan)
        @test length(select_factors(catalogue; site = :B)) == J
        selected = select_factors(catalogue; site = :B, entries = 2)
        support = sort!(reduce(vcat, map((:M, :B)) do name
            e = only(e for e in built.layout.entries if e.name === name)
            orientation === :rows ? e.offset .+ [1, J + 1] : e.offset .+ [2, 3]
        end))
        e = only(e for e in built.layout.entries if e.name === :B)
        owned = orientation === :rows ? e.offset .+ [1, J + 1] : e.offset .+ [2, 3]
        @test factor_coordinates(selected) == owned
        reference = point -> begin
            nt = constrain(built.layout, point)
            means = orientation === :rows ? nt.M[2, :] : nt.M[:, 2]
            values = orientation === :rows ? nt.B[2, :] : nt.B[:, 2]
            Distributions.logpdf(Distributions.MvNormal(means, F * F'), values)
        end
        _check_density_structure(built, plan, selected, u, support, reference)
    end
end

# Snag rkppl-plate-part-f3c55765: the elementwise densities of a two-axis array
# keep its axes, as BRM's group blocks (`z[levels(g), 1:K]`) have, and every
# selection reads each plate site of its catalogue by cells. Their catalogue
# plate had the array's two-dimensional domain, so every query of such a model
# threw `plate_partition: a partition runs over a one-dimensional plate domain`.
# The events run at their linear positions. A query computes such a site's
# densities a whole row at a time (RK computes a captured value at its
# first-axis rows), so a selection reads, and is supported by, the rows its
# events lie in: a unit that owns whole rows, as a BRM level owns its row of the
# group block, reads exactly its own coordinates, and one element is supported
# by its row. A per-element argument computed from a parameter and a row
# argument read only the rows they need.
@testset "a two-axis array's elementwise events run at their linear positions" begin
    model = RKPPLModel(quote
        sd ~ Exponential(1.0)
        a ~ Normal(0.0, 1.0)
        loc = a .+ X
        r[1:R, 1:K] .~ Normal.(loc, sd)
        w[1:R, 1:K] .~ Normal.(row, 1.3)
        z[1:n] .~ Normal.(0.4, sd)
    end, @__MODULE__)
    for (R, K) in ((6, 1), (4, 3))
        X = [0.1i - 0.2j for i in 1:R, j in 1:K]
        row = reshape([0.3j - 0.4 for j in 1:K], 1, K)
        n = 2R
        plan = bind_data(model(; R, K, X, row, n))
        built = build_kernel(plan)
        u = [0.2sin(i) for i in 1:built.layout.total]
        catalogue = density_factors(built, plan)
        @test length(select_factors(catalogue; site = :r)) == R * K
        entry(name) = only(e for e in built.layout.entries if e.name === name)
        at(name) = entry(name).offset .+ (1:entry(name).size) .- 1
        scalar(name) = only(at(name))
        normal(x, m, s) = -0.5log(2pi) - log(s) - 0.5 * ((x - m) / s)^2
        for i in (1, R)
            # Row `i` of `r` and of `w` and the unit's own two elements of `z`,
            # as a BRM unit owns its level's row and its authored coefficients.
            linear = [i + R * (k - 1) for k in 1:K]
            selected = select_factors(catalogue, vcat(
                collect(select_factors(catalogue; kind = :prior, site = :r, entries = linear)),
                collect(select_factors(catalogue; kind = :prior, site = :w, entries = linear)),
                collect(select_factors(catalogue; kind = :prior, site = :z,
                    entries = (2i - 1):2i))))
            support = sort!(vcat(scalar(:sd), scalar(:a), at(:r)[linear],
                at(:w)[linear], at(:z)[(2i - 1):2i]))
            reference = point -> begin
                nt = constrain(built.layout, point)
                sum(normal(nt.r[i, k], nt.a + X[i, k], nt.sd) +
                    normal(nt.w[i, k], row[k], 1.3) for k in 1:K) +
                    sum(normal(nt.z[j], 0.4, nt.sd) for j in (2i - 1):2i)
            end
            _check_density_structure(built, plan, selected, u, support, reference)
        end
        # One element, the last column's entry of the second row: its value
        # and gradient are its own, and its support is its row.
        selected = select_factors(catalogue; kind = :prior, site = :r,
            entries = 2 + R * (K - 1))
        reference = point -> begin
            nt = constrain(built.layout, point)
            normal(nt.r[2, K], nt.a + X[2, K], nt.sd)
        end
        _check_density_structure(built, plan, selected, u,
            sort!(vcat(scalar(:sd), scalar(:a), at(:r)[[2 + R * (k - 1) for k in 1:K]])),
            reference)
        # Every event sums to the model's density (it observes nothing).
        @test prepare_query(built, plan, select_factors(catalogue); u0 = u)(u) ≈
            prepare_query(built, plan, :sampler)(u)
    end
end

@testset "independent coupled transforms retain local whole-event evaluation" begin
    model = RKPPLModel(quote
        unrelated ~ Normal(0.0, 1.0)
        eachrow(P[1:J, 1:3]) .~ Dirichlet([1.0, 2.0, 3.0])
    end, @__MODULE__)
    for J in (3, 103)
        plan = bind_data(model(; J))
        built = build_kernel(plan)
        u = [0.2sin(i) for i in 1:built.layout.total]
        catalogue = density_factors(built, plan)
        @test length(select_factors(catalogue; kind = :prior, site = :P)) == J
        @test length(select_factors(catalogue; kind = :log_jacobian, site = :P)) == J
        selected = select_factors(catalogue; site = :P, entries = 2)
        e = only(e for e in built.layout.entries if e.name === :P)
        support = e.offset .+ [1, J + 1]
        @test factor_coordinates(selected) == support
        @test all(event -> factor_coordinates(catalogue, event) == support, selected)
        reference = point -> begin
            values = simplex_constrain(point[support])
            Distributions.logpdf(Distributions.Dirichlet([1.0, 2.0, 3.0]), values) +
                simplex_logjac(point[support])
        end
        _check_density_structure(built, plan, selected, u, support, reference)
    end
end

# Snag factor-support-r-2b8c2968: a vector simplex or ordered entry read its
# packed block inside the transform call, so its prior and Jacobian reported
# every packed coordinate as support. Each event reads only its own block,
# plus a sampled hyperparent.
@testset "vector simplex and ordered events read only their own block" begin
    simplex = RKPPLModel(quote
        sigma ~ Exponential(1)
        z[1:J] .~ Normal(0.0, 1.0)
        s ~ Dirichlet([1.0, 2.0, 1.5])
        @plate for i in eachindex(y)
            y[i] ~ Normal(z[g[i]] + s[1], sigma)
        end
    end, @__MODULE__)
    ordered = RKPPLModel(quote
        scale ~ Exponential(1)
        z[1:J] .~ Normal(0.0, 1.0)
        c ~ Ordered(Normal(0.0, 2scale), 4)
        @plate for i in eachindex(y)
            y[i] ~ Normal(z[g[i]] + c[1], 1.0)
        end
    end, @__MODULE__)
    for J in (3, 103)
        observed = (; y = [0.1sin(i) for i in 1:J])
        plan = simplex(; J, g = collect(1:J)) | observed
        built = build_kernel(plan)
        u = [0.2sin(i) for i in 1:built.layout.total]
        catalogue = density_factors(built, plan)
        e = only(e for e in built.layout.entries if e.name === :s)
        block = collect(e.offset:e.offset + e.size - 1)
        prior = select_factors(catalogue; kind = :prior, site = :s)
        jacobian = select_factors(catalogue; kind = :log_jacobian, site = :s)
        @test factor_coordinates(prior) == factor_coordinates(jacobian) == block
        _check_density_structure(built, plan, prior, u, block, point ->
            Distributions.logpdf(Distributions.Dirichlet([1.0, 2.0, 1.5]),
                simplex_constrain(point[block])))
        _check_density_structure(built, plan, jacobian, u, block,
            point -> simplex_logjac(point[block]))

        plan = ordered(; J, g = collect(1:J)) | observed
        built = build_kernel(plan)
        u = [0.2sin(i) for i in 1:built.layout.total]
        catalogue = density_factors(built, plan)
        e = only(e for e in built.layout.entries if e.name === :c)
        block = collect(e.offset:e.offset + e.size - 1)
        scale = only(e.offset for e in built.layout.entries if e.name === :scale)
        prior = select_factors(catalogue; kind = :prior, site = :c)
        jacobian = select_factors(catalogue; kind = :log_jacobian, site = :c)
        @test factor_coordinates(prior) == factor_coordinates(jacobian) == block
        _check_density_structure(built, plan, prior, u, sort([scale; block]), point ->
            sum(Distributions.logpdf.(Distributions.Normal(0.0, 2exp(point[scale])),
                ordered_constrain(point[block]))))
        # The ordering Jacobian reads all but the first coordinate.
        _check_density_structure(built, plan, jacobian, u, block[2:end],
            point -> ordered_logjac(point[block]))
    end
end

@rkppl _density_named_child(m) = begin
    b ~ Normal(m, 1.7)
    return b
end

@testset "factor identities preserve authored submodel paths" begin
    model = @rkppl begin
        m ~ Normal(0.3, 1.2)
        child ~ _density_named_child(m)
        var"child.b" ~ Normal(0.0, 2.0)
    end
    plan = bind_data(model())
    built = build_kernel(plan)
    u = [0.2sin(i) for i in 1:built.layout.total]
    catalogue = density_factors(built, plan)
    @test Set(f.site for f in catalogue) == Set([:m, Symbol("child.b"), Symbol("var\"child.b\"")])
    selected = select_factors(catalogue; site = Symbol("child.b"))
    names = coordinate_names(built.layout)
    support = sort!([findfirst(==(:m), names), findfirst(==(Symbol("child.b")), names)])
    reference = point -> begin
        nt = constrain(built.layout, point)
        Distributions.logpdf(Distributions.Normal(nt.m, 1.7), nt.child.b)
    end
    _check_density_structure(built, plan, selected, u, support, reference)
end
