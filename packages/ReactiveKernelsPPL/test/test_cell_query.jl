using ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme, Test
using DifferentiationInterface: AutoEnzyme
@isdefined(_static_enzyme) || include("static_enzyme.jl")

# One cell of an observation plate: one iteration of an `@plate for` loop
# (one group's observations), or one entry of an elementwise observation
# (snag `rkppl-per-subjec-a3d6e6d8`, user decision `06z2prg`, option 1a).

# Grouped exponential-decay curves: per-group predictors with a correlated
# non-centred group block, one loop iteration per group observing that group's
# series (ragged, one group empty).
const _CQ_GROUPED = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    bw ~ Normal(0, 1)
    v0 ~ Normal(0, 1)
    sd[1:2] .~ Exponential.(1)
    L ~ LKJCholesky(2, 2.0)
    Z[levels(group), 1:2] .~ Normal.(0, 1)
    F = sd .* L
    R = Z * F'
    log_k = a .+ bw .* w .+ R[group, 1]
    log_v = v0 .+ R[group, 2]
    @plate for i in eachindex(y)
        k = exp(log_k[i])
        v = exp(log_v[i])
        y[i] .~ Normal.(amount[i] / v .* exp.(-k .* t[i]), sigma)
    end
end

function _cq_grouped_data()
    t = [[0.5, 1.0, 2.0], [0.5, 3.0], Float64[], [1.0, 2.0, 4.0, 8.0], [0.25]]
    y = [[1.8, 1.5, 1.1], [2.0, 0.8], Float64[], [1.6, 1.2, 0.7, 0.3], [2.4]]
    (; group = ["g1", "g2", "g3", "g4", "g5"], w = [0.1, -0.2, 0.3, 0.0, 0.5],
       amount = [10.0, 8.0, 12.0, 9.0, 11.0], t, y)
end

function _cq_bound(ast, data, conditioned)
    plan = lower_rkppl(ast, data; conditioned, mod = @__MODULE__)
    bound = bind_data(plan, data)
    bound, build_kernel(bound)
end

_cq_central(f, u, j; h = 1e-6) =
    (f(setindex!(copy(u), u[j] + h, j)) - f(setindex!(copy(u), u[j] - h, j))) / (2h)

# Every sampler here is differentiated by ordinary static Reverse; the compact
# ones run under `_static_enzyme` (static_enzyme.jl).
const _CQ_REVERSE = AutoEnzyme(; mode = Enzyme.Reverse)

@testset "cell query: one group of an @plate for loop" begin
    data = _cq_grouped_data()
    bound, built = _cq_bound(_CQ_GROUPED, data, (:y,))
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
    likelihood = Base.invokelatest(prepare_query(built, bound, :likelihood), u)
    q = prepare_cell_query(built, bound, :y)
    @test q isa CellQuery
    cells = [q(u, i) for i in eachindex(data.y)]
    @test cells ≈ [sum(x; init = 0.0) for x in pointwise.y]
    @test q(u, 3) == 0.0
    @test sum(cells) ≈ likelihood
    @test_throws BoundsError q(u, length(data.y) + 1)

    # The gradient of one group's density is the full likelihood gradient on
    # that group's block, and zero on every other group's block.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    s = prepare_cell_sampler(built, bound, :y, u; backend)
    full = prepare_ad(prepare_query(built, bound, :likelihood), backend, u;
        active = :unconstrained)
    _, gfull = Base.invokelatest(ad_value_and_gradient, full, u)
    names = coordinate_names(built.layout)
    block(i) = findall(n -> startswith(String(n), "Z.$i."), names)
    for i in (1, 4)
        g = similar(u)
        value, _ = cell_value_and_gradient!(s, g, u, i)
        @test value ≈ cells[i]
        @test g[block(i)] ≈ gfull[block(i)]
        @test all(iszero, g[block(j)] for j in eachindex(data.y) if j != i)
        for j in (2, first(block(i)))
            @test g[j] ≈ _cq_central(x -> q(x, i), u, j) rtol = 1e-5
        end
    end
    _static_enzyme() do
        compact = prepare_compact_cell_sampler(built, bound, :y, u,
            sort!([2; block(1)]); backend = _CQ_REVERSE)
        for i in (1, 4)
            indices = sort!([2; block(i)])
            base = copy(u)
            active = u[indices]
            active[1] += 0.1
            overlaid = copy(u)
            overlaid[indices] = active
            compact_gradient = similar(active)
            compact_value, returned = cell_value_and_gradient!(
                compact, compact_gradient, base, active, indices, i)
            full_gradient = similar(u)
            full_value, _ = cell_value_and_gradient!(s, full_gradient, overlaid, i)
            @test compact_value ≈ full_value ≈ q(overlaid, i)
            @test returned === compact_gradient
            @test compact_gradient ≈ full_gradient[indices]
            @test base == u
            @test active == overlaid[indices]
        end
        @test_throws ReactiveKernelsPPL.ContractValidationError cell_value_and_gradient!(
            compact, zeros(2), u, zeros(2), [2, 2], 1)
        # The sampler maps the previous call's selection; a caller that changes its
        # `indices` in place between calls gets the new selection, and a refused
        # selection leaves the previous one in force.
        let indices = sort!([2; block(1)]), base = copy(u)
            function expected(indices, cell = 1)
                overlaid = copy(base)
                overlaid[indices] .+= 0.1
                g = similar(u)
                value, _ = cell_value_and_gradient!(s, g, overlaid, cell)
                value, g[indices]
            end
            compact_gradient = zeros(length(indices))
            # The loop above last selected group 4's block; the refusal kept it.
            previous = sort!([2; block(4)])
            value, _ = cell_value_and_gradient!(compact, compact_gradient, base,
                base[previous] .+ 0.1, previous, 4)
            @test value ≈ expected(previous, 4)[1]
            @test compact_gradient ≈ expected(previous, 4)[2]
            value, _ = cell_value_and_gradient!(compact, compact_gradient, base,
                base[indices] .+ 0.1, indices, 1)
            @test value ≈ expected(indices)[1]
            @test compact_gradient ≈ expected(indices)[2]
            indices[1] = 1
            value, _ = cell_value_and_gradient!(compact, compact_gradient, base,
                base[indices] .+ 0.1, indices, 1)
            @test value ≈ expected(indices)[1]
            @test compact_gradient ≈ expected(indices)[2]
            indices[1] = 2
            value, _ = cell_value_and_gradient!(compact, compact_gradient, base,
                base[indices] .+ 0.1, indices, 1)
            @test value ≈ expected(indices)[1]
            @test compact_gradient ≈ expected(indices)[2]
        end
    end
    # Gradients leave the bound per-group arrays and later values unchanged.
    @test data == _cq_grouped_data()
    @test [q(u, i) for i in eachindex(data.y)] ≈ cells
end

@testset "cell query: a group's cost does not grow with the number of groups" begin
    # The predictors `log_k`, `log_v` and the group block `R` are computed at the
    # queried group only (increment 1b), so a cell allocates the same at 10
    # groups as at 2,000.
    function data(n)
        (; group = ["g$j" for j in 1:n], w = collect(range(-0.3, 0.3; length = n)),
           amount = fill(10.0, n), t = [[0.5, 1.0, 2.0] for _ in 1:n],
           y = [[1.8, 1.5, 1.1] for _ in 1:n])
    end
    measured = map((10, 2_000)) do n
        bound, built = _cq_bound(_CQ_GROUPED, data(n), (:y,))
        q = prepare_cell_query(built, bound, :y)
        u = collect(range(-0.4, 0.5; length = built.layout.total))
        uview = view(u, :)
        pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
        q(u, 2); q(uview, 2)
        names = coordinate_names(built.layout)
        indices = sort!([2; findall(name -> startswith(String(name), "Z.2."), names)])
        active = u[indices]
        compact = _static_enzyme() do
            sampler = prepare_compact_cell_sampler(built, bound, :y, u, indices;
                backend = _CQ_REVERSE)
            compact_gradient = similar(active)
            compact_value, _ = cell_value_and_gradient!(
                sampler, compact_gradient, u, active, indices, 2)
            (; compact_value, compact_bytes = (@allocated cell_value_and_gradient!(
                sampler, compact_gradient, u, active, indices, 2)))
        end
        (; value = q(u, 2), viewed = q(uview, 2),
           reference = sum(pointwise.y[2]), compact,
           bytes = (@allocated q(u, 2)), view_bytes = (@allocated q(uview, 2)))
    end
    @test all(m -> m.value ≈ m.reference, measured)
    @test all(m -> m.viewed ≈ m.reference, measured)
    @test measured[1].bytes == measured[2].bytes
    @test measured[1].view_bytes == measured[2].view_bytes
    if all(m -> !isnothing(m.compact), measured)
        @test all(m -> m.compact.compact_value ≈ m.reference, measured)
        @test measured[2].compact.compact_bytes <= measured[1].compact.compact_bytes + 1024
        # The group row of `R = Z * F'` reads `Z` through the compact overlay, which
        # is not strided; RK's native product computes it with its own loop, where
        # LinearAlgebra's generic `mul!` allocated 88 KB per gradient on
        # Julia 1.10 (snag `compact-cell-gra-ebf0a114`).
        @test all(m -> m.compact.compact_bytes < 8_192, measured)
    end
end

# BRM's NLME emission for a caller-provided scalar law: a kernel plate writes
# each subject's prediction, and the observation plate reads it per subject
# through `LogDensity` (snag `brm-s-nlme-subje-f6f0efd3`). A subject's cell
# runs the kernel plate, and the predictors it reads, at that subject only, as
# the same program observed by `Normal` does.
ReactiveKernels.@kernel _cq_scalar_law(value, location, scale) = begin
    residual = (value - location) / scale
    density = -0.5 * log(2 * pi) - log(scale) - 0.5 * residual * residual
    return density
end
_cq_flatten_cells(cells) = reduce(vcat, cells; init = Float64[])

_cq_kernel_plate(observation) = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    s1 ~ Exponential(1)
    s2 ~ Exponential(1)
    z1[levels(subject)] .~ Normal.(0, 1)
    z2[levels(subject)] .~ Normal.(0, 1)
    log_CL = a .+ s1 .* z1[subject]
    log_V = b .+ s2 .* z2[subject]
    @plate for i = eachindex(log_CL)
        CL = exp(log_CL[i])
        Vc = exp(log_V[i])
        pred_cell = (dose[i] / Vc) .* exp.(-(CL / Vc) .* t[i])
        pred_cells[i] = pred_cell
        pred_argument_dv_1[i] = pred_cell
    end
    pred = _cq_flatten_cells(pred_cells)
    @plate for i = eachindex(dv)
        $observation
    end
end

function _cq_pk_data(n)
    t = [[0.5, 1.0, 2.0, 4.0][1:mod1(j, 4)] for j in 1:n]
    (; subject = ["s$j" for j in 1:n], dose = fill(100.0, n), t,
       dv = [5 .* exp.(-0.15 .* tj) .* (1 .+ 0.05 .* sin.(j .+ tj))
             for (j, tj) in enumerate(t)])
end

@testset "cell query: a caller-owned law reads a kernel plate's row" begin
    law = :(dv[i] .~ LogDensity.(_cq_scalar_law, pred_argument_dv_1[i], sigma))
    normal = :(dv[i] .~ Normal.(pred_argument_dv_1[i], sigma))
    data = _cq_pk_data(5)
    bound, built = _cq_bound(_cq_kernel_plate(law), data, (:dv,))
    nbound, nbuilt = _cq_bound(_cq_kernel_plate(normal), data, (:dv,))
    @test coordinate_names(built.layout) == coordinate_names(nbuilt.layout)
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
    q = prepare_cell_query(built, bound, :dv)
    nq = prepare_cell_query(nbuilt, nbound, :dv)
    cells = [q(u, i) for i in eachindex(data.dv)]
    @test cells ≈ [sum(x; init = 0.0) for x in pointwise.dv]
    @test cells ≈ [nq(u, i) for i in eachindex(data.dv)]
    @test_throws BoundsError q(u, length(data.dv) + 1)

    names = coordinate_names(built.layout)
    block(i) = findall(n -> n in (Symbol("z1.$i"), Symbol("z2.$i")), names)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    s = prepare_cell_sampler(built, bound, :dv, u; backend)
    full = prepare_ad(prepare_query(built, bound, :likelihood), backend, u;
        active = :unconstrained)
    _, gfull = Base.invokelatest(ad_value_and_gradient, full, u)
    gradients = map((1, 4)) do i
        g = similar(u)
        value, _ = cell_value_and_gradient!(s, g, u, i)
        @test value ≈ cells[i]
        @test g[block(i)] ≈ gfull[block(i)]
        @test all(iszero, g[block(j)] for j in eachindex(data.dv) if j != i)
        for j in (1, 2, first(block(i)))
            @test g[j] ≈ _cq_central(x -> q(x, i), u, j) rtol = 1e-5
        end
        (i, value, g)
    end
    _static_enzyme() do
        compact = prepare_compact_cell_sampler(built, bound, :dv, u,
            sort!([1:5; block(1)]); backend = _CQ_REVERSE)
        for (i, value, g) in gradients
            indices = sort!([1:5; block(i)])
            active = u[indices]
            compact_gradient = similar(active)
            compact_value, _ = cell_value_and_gradient!(
                compact, compact_gradient, u, active, indices, i)
            @test compact_value ≈ value
            @test compact_gradient ≈ g[indices]
        end
    end
    @test data == _cq_pk_data(5)

    # One subject's cell allocates the same at 10 subjects as at 2,000.
    measured = map((10, 2_000)) do n
        data = _cq_pk_data(n)
        bound, built = _cq_bound(_cq_kernel_plate(law), data, (:dv,))
        u = collect(range(-0.4, 0.5; length = built.layout.total))
        q = prepare_cell_query(built, bound, :dv)
        names = coordinate_names(built.layout)
        indices = sort!([1:5; findall(n -> n in (Symbol("z1.2"), Symbol("z2.2")), names)])
        active = u[indices]
        compact_bytes = _static_enzyme() do
            compact = prepare_compact_cell_sampler(built, bound, :dv, u, indices;
                backend = _CQ_REVERSE)
            compact_gradient = similar(active)
            cell_value_and_gradient!(compact, compact_gradient, u, active, indices, 2)
            @allocated cell_value_and_gradient!(
                compact, compact_gradient, u, active, indices, 2)
        end
        q(u, 2)
        (; bytes = (@allocated q(u, 2)), compact_bytes)
    end
    @test measured[1].bytes == measured[2].bytes
    if all(m -> !isnothing(m.compact_bytes), measured)
        @test measured[1].compact_bytes == measured[2].compact_bytes
    end
end

@testset "cell query: elementwise and scalar-cell observations" begin
    x = [0.2, -0.4, 1.1, 0.7]
    y = [0.5, -0.1, 1.8, 1.0]
    ast = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        s ~ Exponential(1)
        y .~ Normal.(a .+ b .* x, s)
    end
    bound, built = _cq_bound(ast, (; x, y), (:y,))
    u = [0.3, -0.2, 0.1]
    pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
    q = prepare_cell_query(built, bound, (:y,))
    @test [q(u, i) for i in eachindex(y)] ≈ pointwise.y

    looped = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(a * x[i], s)
            z[i] ~ Normal(a + x[i], 2s)
        end
    end
    z = [0.1, 0.4, -0.6, 0.9]
    bound, built = _cq_bound(looped, (; x, y, z), (:y, :z))
    u = [0.4, -0.3]
    pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
    both = prepare_cell_query(built, bound, (:y, :z))
    @test [both(u, i) for i in eachindex(y)] ≈ pointwise.y .+ pointwise.z
    only_z = prepare_cell_query(built, bound, :z)
    @test [only_z(u, i) for i in eachindex(z)] ≈ pointwise.z
end

# An observation in an `@plate for` cell whose argument the cell computes
# (`m = f(w[i], la[i])`) reads that argument's plate at the cell's own index,
# so a cell query composes the plate and calls `f` once per observation (snag
# `prepare-cell-que-30f4f1bf`: the plate iterated the resolved
# `Base.eachindex(y1)`, the response range kept `eachindex(y1)`, and a whole
# gather between them ran the plate at every index).
const _CQ_CALLS = Ref(0)
_cq_scaled(w, rate) = (_CQ_CALLS[] += 1; w * exp(rate))

@testset "cell query: an in-cell observation's computed argument runs at that cell" begin
    n = 9
    w = collect(range(0.3, 1.1; length = n))
    x = collect(range(-0.4, 0.6; length = n))
    data = (; w, x, y1 = w .+ 0.1, y2 = 2 .* w)
    u = [0.2, 0.1]
    m = w .* exp.(u[1] .+ x)
    s = exp(u[2])
    one_observation(iterator) = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1.0)
        la = a .+ x
        @plate for i in $iterator
            m = _cq_scaled(w[i], la[i])
            y1[i] ~ Normal(m, s)
        end
        y2 .~ Normal.(2 .* w, s)
    end
    two_observations = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1.0)
        la = a .+ x
        @plate for i in eachindex(y1)
            m = _cq_scaled(w[i], la[i])
            y1[i] ~ Normal(m, s)
            y2[i] ~ Normal(2 * m, s)
        end
    end
    y1_density(i) = logpdf(Normal(m[i], s), data.y1[i])
    y2_density(i) = logpdf(Normal(2 * m[i], s), data.y2[i])
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for (ast, observations, calls, density) in (
            (one_observation(:(eachindex(y1))), (:y1,), 1, y1_density),
            (one_observation(:(axes(y1, 1))), (:y1,), 1, y1_density),
            (two_observations, (:y1,), 1, y1_density),
            # Both observations read one value of the cell: one call.
            (two_observations, (:y1, :y2), 1, i -> y1_density(i) + y2_density(i)))
        bound, built = _cq_bound(ast, data, (:y1, :y2))
        pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
        q = prepare_cell_query(built, bound, observations)
        cells = [q(u, i) for i in 1:n]
        @test cells ≈ [density(i) for i in 1:n] rtol = 1e-12
        @test cells ≈ sum(vec(getfield(pointwise, o)) for o in observations) rtol = 1e-12
        for i in (1, 5, 9)
            _CQ_CALLS[] = 0
            q(u, i)
            @test _CQ_CALLS[] == calls
        end
        sampler = prepare_cell_sampler(built, bound, observations, u; backend)
        for i in (2, 7)
            g = similar(u)
            value, _ = cell_value_and_gradient!(sampler, g, u, i)
            @test value ≈ cells[i] rtol = 1e-12
            @test g ≈ [_cq_central(v -> q(v, i), u, j) for j in eachindex(u)] rtol = 1e-6
        end
    end
    @test data.w == collect(range(0.3, 1.1; length = n))
    @test data.y1 == data.w .+ 0.1
end

@testset "cell query: computed scale and missing observation cells" begin
    n = 9
    w = collect(range(0.3, 1.1; length = n))
    x = collect(range(-0.4, 0.6; length = n))
    u = [0.2]
    scale_model = quote
        a ~ Normal(0, 1)
        la = a .+ x
        @plate for i in eachindex(y)
            s = _cq_scaled(w[i], la[i])
            y[i] ~ Normal(x[i], s)
        end
    end
    complete = (; w, x, y = w .+ 0.1)
    bound, built = _cq_bound(scale_model, complete, (:y,))
    q = prepare_cell_query(built, bound, :y)
    for i in (1, 5, 9)
        _CQ_CALLS[] = 0
        @test q(u, i) ≈ logpdf(Normal(x[i], w[i] * exp(u[1] + x[i])), complete.y[i])
        @test _CQ_CALLS[] == 1
    end
    sampler = prepare_cell_sampler(built, bound, :y, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    g = similar(u)
    value, _ = cell_value_and_gradient!(sampler, g, u, 5)
    @test value ≈ q(u, 5)
    @test g[1] ≈ _cq_central(v -> q(v, 5), u, 1) rtol = 1e-6

    missing_y = Union{Missing,Float64}[complete.y...]
    missing_y[3] = missing
    incomplete = (; w, x, y = missing_y)
    location_model = quote
        a ~ Normal(0, 1)
        la = a .+ x
        @plate for i in eachindex(y)
            m = _cq_scaled(w[i], la[i])
            y[i] ~ Normal(m, 1.3)
        end
    end
    bound, built = _cq_bound(location_model, incomplete, (:y,))
    q = prepare_cell_query(built, bound, :y)
    for i in (1, 3, 5, 9)
        _CQ_CALLS[] = 0
        expected = ismissing(incomplete.y[i]) ? 0.0 :
            logpdf(Normal(w[i] * exp(u[1] + x[i]), 1.3), incomplete.y[i])
        @test q(u, i) ≈ expected
        @test _CQ_CALLS[] == (ismissing(incomplete.y[i]) ? 0 : 1)
    end
    # The whole program computes the argument at the observed rows only: the
    # local `m` is computed inside its argument's missing-data guard.
    pointwise = prepare_query(built, bound, :pointwise)
    Base.invokelatest(pointwise, u)
    _CQ_CALLS[] = 0
    whole = Base.invokelatest(pointwise, u).y
    @test _CQ_CALLS[] == count(!ismissing, missing_y)
    @test whole ≈ [q(u, i) for i in eachindex(missing_y)]
    sampler = prepare_cell_sampler(built, bound, :y, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    for i in (3, 5)
        g = similar(u)
        value, _ = cell_value_and_gradient!(sampler, g, u, i)
        @test value ≈ q(u, i)
        @test g[1] ≈ _cq_central(v -> q(v, i), u, 1) atol = 1e-10 rtol = 1e-6
    end
    @test ismissing(incomplete.y[3])
end

# A cell local computed from data alone keeps a column of its own even when a
# single live value reads it: binding computes it once, and no evaluation
# repeats it.
const _CQ_DATA_CALLS = Ref(0)
_cq_doubled(x) = (_CQ_DATA_CALLS[] += 1; 2x)

@testset "cell query: a data-only cell local is computed once, at preparation" begin
    n = 9
    x = collect(range(-0.4, 0.6; length = n))
    data = (; x, y = x .+ 0.1)
    u = [0.2]
    model = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            d = _cq_doubled(x[i])
            m = a + d
            y[i] ~ Normal(m, 1.3)
        end
    end
    bound, built = _cq_bound(model, data, (:y,))
    pointwise = prepare_query(built, bound, :pointwise)
    Base.invokelatest(pointwise, u)
    _CQ_DATA_CALLS[] = 0
    values = Base.invokelatest(pointwise, u).y
    @test _CQ_DATA_CALLS[] == 0
    @test values ≈ [logpdf(Normal(u[1] + 2x[i], 1.3), data.y[i]) for i in 1:n]
end

@testset "cell query: refusals" begin
    data = _cq_grouped_data()
    bound, built = _cq_bound(_CQ_GROUPED, data, (:y,))
    @test_throws ContractValidationError prepare_cell_query(built, bound, :amount)
    @test_throws ContractValidationError prepare_cell_query(built, bound, ())
    scalar = quote
        theta ~ Beta(1, 1)
        k ~ Binomial(n, theta)
    end
    plan = lower_rkppl(scalar, (; n = 5, k = 2); conditioned = (:k,), mod = @__MODULE__)
    sbound = bind_data(plan, (; n = 5, k = 2))
    @test_throws ContractValidationError prepare_cell_query(build_kernel(sbound), sbound, :k)
end

# The cell groups of a regional panel (snag `compact-cell-sam-d85d96ae`): a
# total reads its rows of a predictor whose design has a computed column, and
# an observation reads a mean with a per-row stratified effect. Each cell costs
# its own rows, however many rows the model has.
const _CQ_TOTALS = quote
    sigma_t ~ Exponential(1)
    beta[1:3] .~ Normal.(0, 1)
    tau ~ Exponential(1)
    u[levels(g)] .~ Normal.(0, 1)
    c0 ~ Normal(4, 1)
    c = lx .- c0
    X = hcat(one, c, year)
    log_w = X * beta .+ tau .* u[g]
    @plate for k in eachindex(total)
        total[k] ~ Normal(sum(exp.(log_w[rows[k]])), sigma_t * total[k])
    end
end

const _CQ_STRATA = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    ts[levels(s), 1:1] .~ Exponential.(1)
    zg[levels(g), 1:1] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        b[i, 1:1] = ts[s[i], :] .* zg[g[i], :]
    end
    mu = a .+ b[:, 1]
    xo .~ Normal.(mu[obs], sigma)
end

function _cq_panel_data(n; size = 4)
    rows = [collect(j:min(j + size - 1, n)) for j in 1:size:n]
    (; lx = 4.0 .+ 0.1 .* sin.(1:n), one = ones(n),
       year = collect(range(-1.0, 1.0; length = n)),
       g = [string("g", 1 + (j - 1) ÷ 2) for j in 1:n], rows,
       total = [10.0 + k for k in eachindex(rows)],
       s = [isodd(j) ? "a" : "b" for j in 1:n], obs = collect(1:2:n),
       xo = [0.1 * j for j in 1:2:n])
end

# The totals' design as a data matrix: the cell gradient, compact and dense.
const _CQ_TOTALS_DATA = quote
    sigma_t ~ Exponential(1)
    beta[1:3] .~ Normal.(0, 1)
    tau ~ Exponential(1)
    u[levels(g)] .~ Normal.(0, 1)
    log_w = X * beta .+ tau .* u[g]
    @plate for k in eachindex(total)
        total[k] ~ Normal(sum(exp.(log_w[rows[k]])), sigma_t * total[k])
    end
end

_cq_panel_data_matrix(n) = let d = _cq_panel_data(n)
    (; X = hcat(d.one, d.lx, d.year), d.g, d.rows, d.total)
end

@testset "cell query: totals over rows and stratified effects cost their own rows" begin
    backend = _CQ_REVERSE
    function measure(ast, data, obs; gradients)
        map((40, 4_000)) do n
            bound, built = _cq_bound(ast, data(n), (obs,))
            q = prepare_cell_query(built, bound, obs)
            u = collect(range(-0.4, 0.5; length = built.layout.total))
            pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
            q(u, 2)
            measured = (; value = q(u, 2), reference = getproperty(pointwise, obs)[2],
                bytes = (@allocated q(u, 2)))
            gradients || return measured
            dense = prepare_cell_sampler(built, bound, obs, u; backend)
            dense_value, dense_gradient = cell_value_and_gradient!(dense, similar(u), u, 2)
            indices = collect(1:6)
            active = u[indices]
            compact = _static_enzyme() do
                sampler = prepare_compact_cell_sampler(built, bound, obs, u, indices; backend)
                compact_gradient = similar(active)
                compact_value, _ = cell_value_and_gradient!(
                    sampler, compact_gradient, u, active, indices, 2)
                (; compact_value, parity = compact_gradient ≈ dense_gradient[indices],
                   compact_bytes = (@allocated cell_value_and_gradient!(
                       sampler, compact_gradient, u, active, indices, 2)))
            end
            (; measured..., dense_value, compact)
        end
    end
    for (ast, data, obs, gradients) in (
            (_CQ_TOTALS, _cq_panel_data, :total, false),
            (_CQ_TOTALS_DATA, _cq_panel_data_matrix, :total, true),
            (_CQ_STRATA, _cq_panel_data, :xo, true))
        measured = measure(ast, data, obs; gradients)
        @test all(m -> m.value ≈ m.reference, measured)
        @test measured[1].bytes == measured[2].bytes
        gradients || continue
        @test all(m -> m.value ≈ m.dense_value, measured)
        all(m -> !isnothing(m.compact), measured) || continue
        @test all(m -> m.dense_value ≈ m.compact.compact_value, measured)
        @test all(m -> m.compact.parity, measured)
        @test measured[1].compact.compact_bytes == measured[2].compact.compact_bytes
    end
end

# Each preparation used to generate the whole program twice: once to check that
# the binding generates the program the graph was built from, once to find the
# observation's plate. On a 224k-coordinate BRM program that was about 45 s per
# preparation of any one cell (snag `brm-s-nlme-cell-d70abd20`). A binding is
# now checked against a build once, and the plates are read from the program
# the build recorded.
@testset "cell query: another preparation does not generate the program again" begin
    data = _cq_grouped_data()
    plan = lower_rkppl(_CQ_GROUPED, data; conditioned = (:y,), mod = @__MODULE__)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
    check() = @allocated ReactiveKernelsPPL._check_built_program(built, bound)
    # `prepare_query` above checked this binding: no check generates it again.
    q = prepare_cell_query(built, bound, :y)
    hit, again = check(), check()
    @test hit < 10_000
    @test again < 10_000
    @test [q(u, i) for i in eachindex(data.y)] ≈ [sum(x; init = 0.0) for x in pointwise.y]

    # Another binding of the same program (its own column table) is checked
    # once, on its first preparation.
    rebound = bind_data(plan, data)
    generate = @allocated ReactiveKernelsPPL._check_built_program(built, rebound)
    @test generate > 100 * hit
    @test (@allocated ReactiveKernelsPPL._check_built_program(built, rebound)) < 10_000

    # One group fewer is the same program: level counts may change under one
    # build (rkppl-use §14, "Rebinding"), and the binding's own layout sizes
    # `Z`. Its queries through this build equal those through its own build.
    fewer = map(x -> x isa AbstractVector ? x[1:4] : x, data)
    smaller = bind_data(plan, fewer)
    alone = build_kernel(smaller)
    v = collect(range(-0.4, 0.5; length = alone.layout.total))
    @test [prepare_cell_query(built, smaller, :y)(v, i) for i in eachindex(fewer.y)] ==
        [prepare_cell_query(alone, smaller, :y)(v, i) for i in eachindex(fewer.y)]
    # A binding of another program (single-precision `w`, another data type)
    # is refused on every preparation, before and after the first one.
    other = bind_data(plan, merge(data, (; w = Float32.(data.w))))
    for _ in 1:2
        @test_throws ContractValidationError prepare_cell_query(built, other, :y)
        @test_throws ContractValidationError prepare_query(built, other, :pointwise)
    end
    # A binding checked against one build is checked against another.
    own = build_kernel(other)
    @test prepare_cell_query(own, other, :y) isa CellQuery
    @test_throws ContractValidationError prepare_cell_query(own, bound, :y)

    # A graph made outside `build_kernel` records no program: the plates are
    # found in the program the binding generates, as before.
    unrecorded = prepare_cell_query((; built.spec, built.layout), bound, :y)
    @test [unrecorded(u, i) for i in eachindex(data.y)] == [q(u, i) for i in eachindex(data.y)]

    # The record holds neither the binding's column table nor the program.
    record = ReactiveKernelsPPL._structural_cache(bound).entries[
        ReactiveKernelsPPL._checked_program_key(bound)]
    @test record.columns isa WeakRef && record.columns.value === bound.columns
    @test all(ref -> ref isa WeakRef, record.programs)
    @test any(ref -> ref.value === built.program, record.programs)
end

# Values a cell reads through gathers of model-level vectors (snag
# `on-arbeitsplatza-6065a1ef`): a group-effect predictor `a .+ b .* x .+ z[g]`
# (its coefficients as a typed coordinate view), a covariate completed from
# drawn entries `vcat(free, grouped)` and gathered onto the rows that read it,
# and a NegativeBinomial2 location gathered from a sum of that predictor at
# two row indices (one gathered value, two index vectors; RKPPL reads the
# location through a typed alias), as BRM emits mixture intensities. Each cell
# computes them at its own rows.
const _CQ_GATHERED = quote
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    s ~ Exponential(1)
    phi ~ Exponential(1)
    z[levels(g)] .~ Normal.(0, 1)
    zf[axes(free_rows, 1)] .~ Normal.(0, 1)
    zs[axes(share_rows, 1)] .~ Normal.(0, 1)
    yf = exp.(mf .+ s .* zf)
    ys = exp.(0.5 .* zs)
    completed = observed .+ mask .* vcat(yf, ys)[lookup]
    c = log.(completed) .- 0.5
    eta = a .+ b .* x .+ z[g] .+ c[pos]
    y .~ Poisson.(exp.(eta))
    lam = exp.(eta[r1]) .+ exp.(eta[r2])
    log_m = log.(lam) .+ a
    m2 = exp.(log_m[r3])
    w .~ NegativeBinomial2.(m2, phi)
end

function _cq_gathered_data(n)
    # A covariate of `rows` entries, some missing: the first `nfree` missing
    # entries are free draws, the others grouped ones. An observed entry looks
    # up drawn entry 1 and masks it out, as BRM's completions do.
    rows = max(4, n ÷ 2)
    nfree = nshare = max(1, rows ÷ 8)
    missing_rows = collect(range(1; step = 3, length = nfree + nshare))
    lookup, mask = ones(Int, rows), zeros(rows)
    for (k, row) in enumerate(missing_rows)
        lookup[row], mask[row] = k, 1.0
    end
    observed = (1 .- mask) .* collect(range(0.5, 3.0; length = rows))
    (; x = collect(range(-1, 1; length = n)), g = ["g$(mod1(7j, max(2, n ÷ 10)))" for j in 1:n],
       free_rows = collect(1:nfree), share_rows = collect(1:nshare),
       mf = collect(range(-0.2, 0.2; length = nfree)), observed, mask, lookup,
       pos = [mod1(5j, rows) for j in 1:n], y = [j % 4 for j in 1:n],
       r1 = [mod1(3j, n) for j in 1:n], r2 = [mod1(11j + 1, n) for j in 1:n],
       r3 = [mod1(j + 2, n) for j in 1:n], w = [j % 3 for j in 1:n])
end

@testset "cell query: gathered model-level values and their completions cost their own rows" begin
    backend = _CQ_REVERSE
    for obs in (:y, :w)
        measured = map((40, 4_000)) do n
            data = _cq_gathered_data(n)
            bound, built = _cq_bound(_CQ_GATHERED, data, (:y, :w))
            q = prepare_cell_query(built, bound, obs)
            u = collect(range(-0.4, 0.5; length = built.layout.total))
            pointwise = getproperty(
                Base.invokelatest(prepare_query(built, bound, :pointwise), u), obs)
            values = [q(u, i) for i in (1, 2, n)]
            q(u, 2)
            dense = prepare_cell_sampler(built, bound, obs, u; backend)
            dense_value, dense_gradient = cell_value_and_gradient!(dense, similar(u), u, 2)
            support = findall(!iszero, dense_gradient)
            indices = sort!(union(support, 1:4))
            compact = _static_enzyme() do
                sampler = prepare_compact_cell_sampler(built, bound, obs, u, indices; backend)
                compact_gradient = similar(u[indices])
                compact_value, _ = cell_value_and_gradient!(
                    sampler, compact_gradient, u, u[indices], indices, 2)
                (; compact_value, parity = compact_gradient ≈ dense_gradient[indices])
            end
            j = last(support)
            (; values, reference = pointwise[[1, 2, n]], bytes = (@allocated q(u, 2)),
               dense_value, compact, support = length(support),
               central = isapprox(dense_gradient[j], _cq_central(v -> q(v, 2), u, j);
                   rtol = 1e-5))
        end
        @test all(m -> m.values ≈ m.reference, measured)
        @test measured[1].bytes == measured[2].bytes
        @test all(m -> m.values[2] ≈ m.dense_value, measured)
        @test all(m -> m.central, measured)
        if all(m -> !isnothing(m.compact), measured)
            @test all(m -> m.dense_value ≈ m.compact.compact_value, measured)
            @test all(m -> m.compact.parity, measured)
        end
        # The gradient's support is the cell's own rows: the coefficients,
        # one group effect and one drawn entry per row read (and its scale).
        @test all(m -> m.support <= 11, measured)
    end
end

const _CQ_NUMBER_READERS = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    z[levels(g)] .~ Normal.(0, 1)
    # A number the cell computes, read by two predictors the cell computes at
    # its rows (snag `cell-take-rows-s-e48675d0`).
    s = exp.(b)
    l1 = s .* x
    l2 = s .+ w
    mu = a .+ l1 .+ l2 .+ z[g]
    y .~ Normal.(mu, sigma)
end

@testset "cell query: a number read by two predictors of a cell" begin
    backend = _CQ_REVERSE
    measured = map((30, 3_000)) do n
        data = (; y = cos.(1:n), x = sin.(1:n), w = collect(range(0.1, 1.0; length = n)),
            g = [mod1(j, 5) for j in 1:n])
        bound, built = _cq_bound(_CQ_NUMBER_READERS, data, (:y,))
        q = prepare_cell_query(built, bound, :y)
        u = collect(range(-0.4, 0.5; length = built.layout.total))
        pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u).y
        values = [q(u, i) for i in (1, 2, n)]
        q(u, 2)
        dense = prepare_cell_sampler(built, bound, :y, u; backend)
        value, gradient = cell_value_and_gradient!(dense, similar(u), u, 2)
        support = findall(!iszero, gradient)
        compact = _static_enzyme() do
            sampler = prepare_compact_cell_sampler(built, bound, :y, u, support; backend)
            compact_gradient = similar(u[support])
            compact_value, _ = cell_value_and_gradient!(
                sampler, compact_gradient, u, u[support], support, 2)
            (; compact_value, parity = compact_gradient ≈ gradient[support])
        end
        (; values, reference = pointwise[[1, 2, n]], bytes = (@allocated q(u, 2)), value,
           compact, central = all(j -> isapprox(gradient[j], _cq_central(v -> q(v, 2), u, j);
               rtol = 1e-5), support))
    end
    @test all(m -> m.values ≈ m.reference, measured)
    @test measured[1].bytes == measured[2].bytes
    @test all(m -> m.values[2] ≈ m.value, measured)
    @test all(m -> m.central, measured)
    if all(m -> !isnothing(m.compact), measured)
        @test all(m -> m.value ≈ m.compact.compact_value, measured)
        @test all(m -> m.compact.parity, measured)
    end
end

# A covariate completed by a kernel that gathers straight from an inline
# `vcat` of its observed and drawn entries, as BRM emits it, and the same
# completion as a definition, which RKPPL reads through a read-only gather
# (snag `inline-vcat-gath-bb73ae09`): each subject's cell computes the
# completion at its own row, so an observed subject reads no drawn entry and a
# missing one reads only its own, as with `stacked = vcat(...)` and
# `stacked[order]`.
ReactiveKernels.@kernel _cq_completed_covariate(observed, drawn, order) = begin
    completed = (vcat(observed, drawn))[order]
    return completed
end

const _CQ_INLINE_COMPLETION = quote
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    z_mis[axes(missing_rows, 1)] .~ Normal.(0, 1)
    y_mis = 0 .+ 1 .* z_mis
    w = _cq_completed_covariate(w_observed, y_mis, w_order)
    y .~ Normal.(a .+ w, sigma)
end

const _CQ_INLINE_DEFINITION = quote
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    z_mis[axes(missing_rows, 1)] .~ Normal.(0, 1)
    y_mis = 0 .+ 1 .* z_mis
    w = vcat(w_observed, y_mis)[w_order]
    y .~ Normal.(a .+ w, sigma)
end

# Even subjects observe the covariate; `w_order` is each subject's position in
# `vcat(w_observed, y_mis)`.
function _cq_inline_completion_data(n)
    seen = [iseven(j) for j in 1:n]
    nobs = count(seen)
    order, o, m = zeros(Int, n), 0, 0
    for j in 1:n
        order[j] = seen[j] ? (o += 1) : nobs + (m += 1)
    end
    (; w_observed = collect(range(0.2, 1.4; length = nobs)),
       missing_rows = collect(1:(n - nobs)), w_order = order,
       y = [0.3 * sin(j) for j in 1:n])
end

@testset "cell query: a gather from an inline vcat costs the cell's own rows" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    @testset "$label" for (label, ast) in (("kernel", _CQ_INLINE_COMPLETION),
                                          ("definition", _CQ_INLINE_DEFINITION))
        measured = map((20, 2_000)) do n
            data = _cq_inline_completion_data(n)
            bound, built = _cq_bound(ast, data, (:y,))
            q = prepare_cell_query(built, bound, :y)
            u = collect(range(-0.4, 0.5; length = built.layout.total))
            pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u).y
            values = [q(u, i) for i in (1, 2, n)]
            q(u, 3)
            s = prepare_cell_sampler(built, bound, :y, u; backend)
            names = coordinate_names(built.layout)
            cells = map((2, 3)) do i
                g = similar(u)
                value, _ = cell_value_and_gradient!(s, g, u, i)
                j = last(findall(!iszero, g))
                (; value, drawn = filter(x -> startswith(String(x), "z_mis"), names[findall(!iszero, g)]),
                   central = isapprox(g[j], _cq_central(v -> q(v, i), u, j); rtol = 1e-5))
            end
            (; values, reference = pointwise[[1, 2, n]], bytes = (@allocated q(u, 3)), cells,
               cell_values = [q(u, i) for i in (2, 3)])
        end
        @test all(m -> m.values ≈ m.reference, measured)
        @test measured[1].bytes == measured[2].bytes
        for m in measured
            @test [c.value for c in m.cells] ≈ m.cell_values
            @test all(c -> c.central, m.cells)
            # Subject 2 observes its covariate; subject 3 is the second missing one.
            @test isempty(m.cells[1].drawn)
            @test m.cells[2].drawn == [Symbol("z_mis.2")]
        end
    end
end

# A number among a `vcat`'s operands is that number: `0` has no input's position
# and `1` holds the first's, against the density computed by hand (snag
# `cell-vcat-litera-04f008d6`).
@testset "cell query: an integer literal among a vcat's operands" begin
    data = (; row = [1, 3, 2, 3, 1, 2], y = [0.3, 0.1, -0.2, 0.4, 0.2, -0.1])
    @testset "vcat(frac, $literal)" for literal in (0, 1, 2, 0.0, 1.0)
        ast = quote
            frac[1:2] .~ Normal.(0, 1)
            padded = vcat(frac, $literal)
            @plate for i in eachindex(y)
                y[i] ~ Normal(padded[row[i]], 1)
            end
        end
        bound, built = _cq_bound(ast, data, (:y,))
        q = prepare_cell_query(built, bound, :y)
        u = [0.7, 0.2]
        @test [q(u, i) for i in eachindex(data.y)] ≈
              logpdf.(Normal.(vcat(u, literal)[data.row], 1), data.y)
    end
end

# A joint population effect for several responses, as BRM emits it (snag
# `column-read-lowe-24508269`): a design with a gathered computed column, a
# submodel returning `X * beta` and one definition per response column. RKPPL
# reads each column `P[:, j]` of the per-observation product in place, through
# `view(P, :, j)`; a cell of one response computes the product, the design and
# the gathered column at its own row, so its cost does not grow with the
# observations.
@rkppl _cq_joint(X, K, T) = begin
    beta[1:K, 1:T] .~ Normal.(0.0, 1.0)
    return X * beta
end

const _CQ_JOINT_COLUMNS = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    z[levels(g)] .~ Normal.(0, 1)
    c = z[g]
    X = hcat(ones(length(x)), x, c)
    P ~ _cq_joint(X, 3, 3)
    m1 = P[:, 1]
    eta1 = m1 .+ a
    y1 .~ Normal.(eta1, sigma)
    y2 .~ Normal.(P[:, 2] .+ P[:, 3], sigma)
end

_cq_joint_columns_data(n) = (; x = collect(range(0.5, 1.5; length = n)),
    g = [mod1(3j, 5) for j in 1:n],
    y1 = [0.3 * sin(j) for j in 1:n], y2 = [0.2 * cos(j) for j in 1:n])

@testset "cell query: column views of a joint product cost the cell's own row" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    measured = map((20, 2_000)) do n
        data = _cq_joint_columns_data(n)
        bound, built = _cq_bound(_CQ_JOINT_COLUMNS, data, (:y1, :y2))
        @test occursin("Base.view(P", string(kernel_expr(bound, built.layout)))
        q = prepare_cell_query(built, bound, :y1)
        u = collect(range(-0.4, 0.5; length = built.layout.total))
        pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u).y1
        values = [q(u, i) for i in (1, 2, n)]
        q(u, 3)
        s = prepare_cell_sampler(built, bound, :y1, u; backend)
        cells = map((2, 3)) do i
            g = similar(u)
            value, _ = cell_value_and_gradient!(s, g, u, i)
            (; value, central = all(j -> isapprox(g[j], _cq_central(v -> q(v, i), u, j);
                rtol = 1e-5, atol = 1e-8), eachindex(u)))
        end
        (; values, reference = pointwise[[1, 2, n]], bytes = (@allocated q(u, 3)), cells,
           cell_values = [q(u, i) for i in (2, 3)])
    end
    @test all(m -> m.values ≈ m.reference, measured)
    @test measured[1].bytes == measured[2].bytes
    for m in measured
        @test [c.value for c in m.cells] ≈ m.cell_values
        @test all(c -> c.central, m.cells)
    end
end

# Values whose producers compute them row by row but that the cell computed
# whole (snag `form-value-compu-c1e0965c`, the shapes of a BRM NLME program):
# `c`, read at the loop index by two statements of one `@plate for` loop (each
# output a plate over a domain of its own, so the cell reads `c` through two
# domains); dotted sums of gathers that read a computed vector `e` and an
# alias `f` of a drawn vector at literal positions (`e[1]`, `f[2]`); and a
# mixture `mix` with literal reads of a computed vector, read through a gather.
ReactiveKernels.@kernel _cq_form_law(value, a1, a2, a3) = begin
    density = -0.5 * (value - a1 - a2 - a3)^2
    return density
end

const _CQ_FORM_VALUES = quote
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    lz ~ Normal(0, 1)
    sigma ~ Exponential(1)
    lr[1:3] .~ Normal.(0, 1)
    z[levels(g)] .~ Normal.(0, 1)
    c = logistic.(a .+ z[g])
    xi = exp.(b .+ z[g])
    lp = b .+ x
    @plate for i in eachindex(y1)
        arg1[i] = x[i]
        arg2[i] = log(c[i]) - log(xi[i])
        arg3[i] = (1 - c[i]) * sum(exp.(lp[rows[i]]))
    end
    y1 .~ LogDensity.(_cq_form_law, arg1, arg2, arg3)
    e = logistic.(lz) .* exp.(lr)
    f = lr
    w = c[rep] .* e[1] .+ c[rep2] .* f[2]
    y2 .~ Normal.(w, sigma)
    cover = b .+ lr
    mix = c .* exp.(cover[1]) .+ (1 .- c) .* exp.(cover[2])
    y3 .~ Normal.(mix[k], sigma)
end

_cq_form_data(n) = (; y1 = sin.(1:n), y2 = cos.(1:n), y3 = sin.(2 .* (1:n)),
    x = collect(range(-1, 1; length = n)), g = ["g$(mod1(3j, max(2, n ÷ 10)))" for j in 1:n],
    rows = [[mod1(j, n), mod1(j + 3, n)] for j in 1:n], rep = [mod1(j + 1, n) for j in 1:n],
    rep2 = [mod1(j + 5, n) for j in 1:n], k = [mod1(7j, n) for j in 1:n])

@testset "cell query: values read by two loop statements, and literal reads of computed vectors" begin
    backend = _CQ_REVERSE
    for obs in (:y1, :y2, :y3)
        measured = map((40, 4_000)) do n
            data = _cq_form_data(n)
            bound, built = _cq_bound(_CQ_FORM_VALUES, data, (:y1, :y2, :y3))
            q = prepare_cell_query(built, bound, obs)
            u = collect(range(-0.4, 0.5; length = built.layout.total))
            pointwise = getproperty(
                Base.invokelatest(prepare_query(built, bound, :pointwise), u), obs)
            values = [q(u, i) for i in (1, 2, n)]
            q(u, 2)
            dense = prepare_cell_sampler(built, bound, obs, u; backend)
            dense_value, dense_gradient = cell_value_and_gradient!(dense, similar(u), u, 2)
            support = findall(!iszero, dense_gradient)
            compact = _static_enzyme() do
                sampler = prepare_compact_cell_sampler(built, bound, obs, u, support; backend)
                compact_gradient = similar(u[support])
                compact_value, _ = cell_value_and_gradient!(
                    sampler, compact_gradient, u, u[support], support, 2)
                (; compact_value, parity = compact_gradient ≈ dense_gradient[support])
            end
            (; values, reference = [sum(x; init = 0.0) for x in pointwise[[1, 2, n]]],
               bytes = (@allocated q(u, 2)), dense_value, compact,
               central = all(j -> isapprox(dense_gradient[j],
                   _cq_central(v -> q(v, 2), u, j); rtol = 1e-5), support))
        end
        @test all(m -> m.values ≈ m.reference, measured)
        @test measured[1].bytes == measured[2].bytes
        @test all(m -> m.values[2] ≈ m.dense_value, measured)
        @test all(m -> m.central, measured)
        if all(m -> !isnothing(m.compact), measured)
            @test all(m -> m.dense_value ≈ m.compact.compact_value, measured)
            @test all(m -> m.compact.parity, measured)
        end
    end
end

# Values of one `@plate for` loop that share cell work, as BRM's cell loop
# computes several observations' arguments from shared group totals (snag
# `sibling-only-pla-2b3df69e`). They run as one shared cell; a cell of one
# observation computes only what that observation's arguments read, so it does
# not compute the values only its sibling observations read.
const _CQ_SIBLINGS = quote
    sigma ~ Exponential(1)
    c[1:3] .~ Normal.(0, 1)
    la = c[1] .+ 0.1 .* x
    lb = c[2] .+ 0.2 .* x
    lr = c[3] .- 0.1 .* x
    @plate for i in eachindex(y1)
        s1 = sum(exp.(la[r1[i]]))
        s2 = sum(exp.(lb[r2[i]]))
        m1[i] = s1
        m2[i] = s2
        m3[i] = s1 + s2 + sum(exp.(lr[r3[i]]))
    end
    y1 .~ Normal.(m1, sigma)
    y2 .~ Normal.(m2, sigma)
    y3 .~ Normal.(m3, sigma)
end
_cq_sibling_data(n) = (; x = collect(range(-1, 1; length = n)),
    r1 = [[1, 2], [n - 1, n], [3]], r2 = [[2], [n], [1, 4]], r3 = [[n], [5, 6], [1]],
    y1 = [2.0, 2.1, 1.2], y2 = [1.0, 0.9, 2.0], y3 = [4.0, 4.5, 3.9])

@testset "cell query: an observation's cell computes nothing only its sibling observations read" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for (obs, own) in ((:y1, [:la]), (:y2, [:lb]), (:y3, [:la, :lb, :lr]))
        measured = map((40, 4_000)) do n
            bound, built = _cq_bound(_CQ_SIBLINGS, _cq_sibling_data(n), (:y1, :y2, :y3))
            q = prepare_cell_query(built, bound, obs; locality = :error)
            names = Set(e.value for e in ReactiveKernels.partition_locality(q.kernel))
            u = collect(range(-0.4, 0.5; length = built.layout.total))
            pointwise = getproperty(
                Base.invokelatest(prepare_query(built, bound, :pointwise), u), obs)
            q(u, 2)
            sampler = prepare_cell_sampler(built, bound, obs, u; backend)
            g = similar(u)
            value, _ = cell_value_and_gradient!(sampler, g, u, 2)
            (; values = [q(u, i) for i in 1:3], reference = vec(pointwise), names,
               bytes = (@allocated q(u, 2)), value,
               central = g ≈ [_cq_central(v -> q(v, 2), u, j) for j in eachindex(u)])
        end
        @test all(m -> m.values ≈ m.reference, measured)
        @test all(m -> issubset(own, m.names), measured)
        @test all(m -> isdisjoint(setdiff([:la, :lb, :lr], own), m.names), measured)
        @test measured[1].bytes == measured[2].bytes
        @test all(m -> m.value ≈ m.values[2] && m.central, measured)
    end
end

# A model value an ordinary function computes, read at a cell's rows, is
# computed whole in every cell. `locality = :error` refuses the query naming
# the statement (RK `plate_cell`, decision
# `ReactiveKernels:snag.partition-graph-6306f756/decisions/2026-10-30T11-52-01-648-08uci2h`,
# option 1); the packed blocks of an ordinary model are read at the cell's
# rows and pass.
_cq_opaque_shares(v) = v ./ sum(v)
const _CQ_OPAQUE = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    v[1:3] .~ Exponential.(1)
    shares = _cq_opaque_shares(v)
    mu = a .+ shares[g]
    y .~ Normal.(mu, sigma)
end

@testset "cell query: locality" begin
    data = _cq_grouped_data()
    bound, built = _cq_bound(_CQ_GROUPED, data, (:y,))
    q = prepare_cell_query(built, bound, :y; locality = :error)
    report = ReactiveKernels.partition_locality(q.kernel)
    @test all(e.status !== :whole for e in report)
    status(name) = only(e.status for e in report if e.value === name)
    @test status(:Z) === :rows && status(:R) === :rows && status(:log_k) === :rows
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    @test q(u, 1) ≈ prepare_cell_query(built, bound, :y)(u, 1)

    odata = (; g = [1, 2, 3, 1, 2], y = [0.1, 0.4, 0.2, 0.3, 0.5])
    obound, obuilt = _cq_bound(_CQ_OPAQUE, odata, (:y,))
    # refused: every cell would read every entry of `shares` (decision `08uci2h`, option 1)
    err = try
        prepare_cell_query(obuilt, obound, :y; locality = :error)
        nothing
    catch e
        e
    end
    @test err isa ReactiveKernels.PartitionLocalityError
    @test [v.value for v in err.violations] == [:shares]
    @test occursin("_cq_opaque_shares(v)", sprint(showerror, err))
    u0 = zeros(obuilt.layout.total)
    @test_throws ReactiveKernels.PartitionLocalityError prepare_cell_sampler(
        obuilt, obound, :y, u0; backend = AutoEnzyme(; mode = Enzyme.Reverse), locality = :error)
    @test_throws ReactiveKernels.PartitionLocalityError prepare_compact_cell_sampler(
        obuilt, obound, :y, u0, [1, 2];
        backend = AutoEnzyme(; mode = Enzyme.Reverse),
        locality = :error)
    @test_throws ContractValidationError prepare_cell_query(obuilt, obound, :y; locality = :loud)
    qo = prepare_cell_query(obuilt, obound, :y; locality = :ignore)
    @test sum(qo(u0, i) for i in 1:5) ≈
        Base.invokelatest(prepare_query(obuilt, obound, :likelihood), u0)
end

# One partition of the observations: all cells whose key equals a label, as
# one compiled pass (RK `plate_partition`, decision `08uci2h` option 1). The
# group effect is gathered by name: written inline in the predictor
# (`a .+ 0.5 .* x .+ z[group]`) it is a factor term, which the affine lowering
# turns into a one-hot design block times every level's coefficient, so every
# partition reads every group's effect (todo
# `ReactiveKernels:refactor.plate-partition/todos/2026-10-30T15-18-11-394-0mtcwfj`).
const _CQ_ROWS = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    sd ~ Exponential(1)
    z[levels(group)] .~ Normal.(0, sd)
    eta = z[group]
    mu = a .+ 0.5 .* x .+ eta
    y .~ Normal.(mu, sigma)
end
function _cq_rows_data(per_subject)
    subject = Int[s for (s, n) in enumerate(per_subject) for _ in 1:n]
    n = length(subject)
    group = String["g$(2(s - 1) + 1 + i % 2)" for (s, n) in enumerate(per_subject) for i in 1:n]
    (; subject, group, x = [sin(i / 3) for i in 1:n], y = [0.5 + cos(i / 4) for i in 1:n])
end

const _CQ_SUBJECT = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    z[levels(subject)] .~ Normal.(0, 1)
    eta = z[subject]
    mu = a .+ eta
    y .~ Normal.(mu, sigma)
end

@testset "partition query: one subject's cells as one pass" begin
    # An elementwise observation partitioned by a per-row subject column.
    data = _cq_rows_data((3, 5, 4))
    bound, built = _cq_bound(_CQ_ROWS, data, (:y,))
    q = prepare_partition(built, bound, :y; by = :subject)
    @test q isa PartitionQuery
    @test partition_labels(q) == [1, 2, 3]
    u = collect(range(-0.3, 0.4; length = built.layout.total))
    pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
    likelihood = Base.invokelatest(prepare_query(built, bound, :likelihood), u)
    cell = prepare_cell_query(built, bound, :y)
    for s in 1:3
        rows = findall(==(s), data.subject)
        @test q(u, s) ≈ sum(pointwise.y[rows])
        @test q(u, s) ≈ sum(cell(u, i) for i in rows)
    end
    @test sum(q(u, s) for s in 1:3) ≈ likelihood
    @test_throws ArgumentError q(u, 4)
    # Labels may have different concrete types in one key column. The plan
    # guard must preserve one plan type and dictionary key equality.
    labels = Any[1, "two", :three]
    mixed = (; data..., subject = Any[labels[i] for i in data.subject])
    mbound, mbuilt = _cq_bound(_CQ_ROWS, mixed, (:y,))
    mq = prepare_partition(mbuilt, mbound, :y; by = :subject)
    @test partition_labels(mq) == labels
    @test [mq(u, label) for label in labels] ≈ [q(u, s) for s in 1:3]
    @test mq(u, 1.0) ≈ mq(u, 1)
    # The partition's cost does not grow with the other subjects' rows.
    allocated(sizes) = let d = _cq_rows_data(sizes), (b, k) = _cq_bound(_CQ_ROWS, d, (:y,)),
            p = prepare_partition(k, b, :y; by = :subject), v = zeros(k.layout.total)
        p(v, 1)
        @allocated p(v, 1)
    end
    @test allocated((6, 6, 6)) == allocated((6, 600, 600))
    # Every value is at the partition's rows, shared, or an input.
    report = ReactiveKernels.partition_locality(q.kernel)
    @test all(e.status !== :whole for e in report)
    # The level gather `eta = z[group]` and the location `mu` fuse into the
    # observation cells, so neither is a vector of the partition's rows; the
    # gathered parameter is read at those rows.
    @test !any(e.value in (:eta, :_ppl_offset_mu, :mu) for e in report)
    @test only(e.status for e in report if e.value === :z) === :rows
    # The gradient of one subject's density is the full likelihood gradient
    # on the coordinates it reads and zero elsewhere.
    # Ordinary Reverse is required for both dense and compact samplers.
    # Enzyme's plan-field activity repair is on dogfood from 1280e6ee
    # (RK `test_plate_partition.jl`, "a plan per label").
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    s = prepare_partition_sampler(built, bound, :y, u; by = :subject, backend, compact = false)
    @test s isa PartitionSampler
    full = prepare_ad(prepare_query(built, bound, :likelihood), backend, u;
        active = :unconstrained)
    _, gfull = Base.invokelatest(ad_value_and_gradient, full, u)
    names = coordinate_names(built.layout)
    levels = sort(unique(data.group))
    # The coordinates a subject may read: every shared one, and its own
    # groups' rows of `z` (named by level index).
    own_of(label) = findall(names) do n
        !startswith(String(n), "z.") || any(unique(data.group[data.subject .== label])) do gi
            String(n) == "z.$(findfirst(==(gi), levels))"
        end
    end
    g = similar(u)
    for label in 1:3
        value, _ = partition_value_and_gradient!(s, g, u, label)
        @test value ≈ q(u, label)
        @test findall(!iszero, g) ⊆ own_of(label)
    end
    gsum = zero(u)
    for label in 1:3
        partition_value_and_gradient!(s, g, u, label)
        gsum .+= g
    end
    @test gsum ≈ gfull
    # Keys must be supplied data columns, one per observation.
    @test_throws ContractValidationError prepare_partition(built, bound, :y; by = :nope)
    @test_throws ContractValidationError prepare_partition(built, bound, :y; by = (; z = :subject))

    # A grouped loop partitioned by a per-iteration key: several groups per site.
    gdata = (; _cq_grouped_data()..., site = ["s1", "s1", "s2", "s2", "s2"])
    gbound, gbuilt = _cq_bound(_CQ_GROUPED, gdata, (:y,))
    gq = prepare_partition(gbuilt, gbound, :y; by = :site)
    @test partition_labels(gq) == ["s1", "s2"]
    gu = collect(range(-0.4, 0.5; length = gbuilt.layout.total))
    gcell = prepare_cell_query(gbuilt, gbound, :y)
    @test gq(gu, "s1") ≈ gcell(gu, 1) + gcell(gu, 2)
    @test gq(gu, "s2") ≈ sum(gcell(gu, i) for i in 3:5)
    @test gq(gu, "s1") + gq(gu, "s2") ≈
        Base.invokelatest(prepare_query(gbuilt, gbound, :likelihood), gu)
    @test all(e.status !== :whole for e in ReactiveKernels.partition_locality(gq.kernel))
    # Its compact sampler, the loop body holding a nested plate and the effects
    # coming through an LKJ factor (`R = Z * (sd .* L)'`): a site's footprint
    # holds the shared coordinates and its own groups' rows of `Z` only, and
    # its gradient is the dense one there.
    # On Julia 1.10 this needs the second constant-field repair, Enzyme
    # dogfood a6458e9c (`static-reverse-g-173719b3`), beyond 1280e6ee.
    grouped_backend = AutoEnzyme(; mode = Enzyme.Reverse)
    gs = prepare_partition_sampler(gbuilt, gbound, :y, gu; by = :site, backend = grouped_backend,
                                   compact = true)
    gdense = prepare_partition_sampler(gbuilt, gbound, :y, gu; by = :site, backend = grouped_backend,
                                       compact = false)
    gnames = String.(coordinate_names(gbuilt.layout))
    zrow(n) = (m = match(r"^Z\.(\d+)", n); m === nothing ? nothing : parse(Int, m[1]))
    glevels = sort(unique(gdata.group))
    gg = similar(gu)
    gunion = Set{Int}()
    for (site, groups) in (("s1", ["g1", "g2"]), ("s2", ["g3", "g4", "g5"]))
        footprint = partition_footprint(gs, site)
        own = Set(findfirst(==(g), glevels) for g in groups)
        @test all(n -> zrow(n) === nothing || zrow(n) in own, gnames[footprint])
        @test any(n -> startswith(n, "L."), gnames[footprint])
        gc = zeros(length(footprint))
        value, _ = partition_value_and_gradient!(gs, gc, gu, site)
        @test value ≈ gq(gu, site)
        partition_value_and_gradient!(gdense, gg, gu, site)
        @test gc ≈ gg[footprint]
        @test all(iszero, gg[setdiff(eachindex(gu), footprint)])
        union!(gunion, footprint)
    end
    gwhole = prepare_ad(prepare_query(gbuilt, gbound, :likelihood), grouped_backend, gu; active = :unconstrained)
    _, ggrad = Base.invokelatest(ad_value_and_gradient, gwhole, gu)
    @test findall(!iszero, ggrad) ⊆ sort!(collect(gunion))

    # The compact sampler: the gradient over each partition's footprint, the
    # packed coordinates it reads, equal to the dense one there; the
    # footprints' union over the labels is the full likelihood gradient.
    level_subject = [data.subject[findfirst(==(l), data.group)] for l in levels]
    compact = prepare_partition_sampler(built, bound, :y, u; by = :subject, backend,
                                        compact = true, partitioned = (:z => level_subject,))
    @test partition_labels(compact) == [1, 2, 3]
    gsum = zero(u)
    for label in 1:3
        footprint = partition_footprint(compact, label)
        @test issorted(footprint) && allunique(footprint)
        # `sd` is read by the prior only, never by the likelihood's cells.
        own = unique(data.group[data.subject .== label])
        @test Set(String.(names[footprint])) == Set(["sigma", "a", ("z.$(findfirst(==(gi), levels))" for gi in own)...])
        gc = zeros(length(footprint))
        value, _ = partition_value_and_gradient!(compact, gc, u, label)
        @test value ≈ q(u, label)
        partition_value_and_gradient!(s, g, u, label)
        @test gc ≈ g[footprint]
        @test all(iszero, g[setdiff(eachindex(u), footprint)])
        gsum[footprint] .+= gc
    end
    @test gsum ≈ gfull
    @test_throws ContractValidationError partition_value_and_gradient!(compact, zeros(2), u, 1)
    @test_throws ContractValidationError partition_footprint(compact, 4)
    # The separability rule refuses a group shared between subjects by name.
    shared = (; data..., group = [i == 4 ? "g1" : gi for (i, gi) in enumerate(data.group)])
    sbound, sbuilt = _cq_bound(_CQ_ROWS, shared, (:y,))
    slevels = sort(unique(shared.group))
    slevel_subject = [shared.subject[findfirst(==(l), shared.group)] for l in slevels]
    @test_throws ReactiveKernels.PartitionSeparabilityError prepare_partition_sampler(
        sbuilt, sbound, :y, u; by = :subject, backend,
        partitioned = (:z => slevel_subject,))
    @test_throws ContractValidationError prepare_partition_sampler(built, bound, :y, u;
        by = :subject, backend, partitioned = (:z,))        # z's axis is group, not subject
    @test_throws ContractValidationError prepare_partition_sampler(built, bound, :y, u;
        by = :subject, backend, partitioned = (:nope,))
    # A parameter indexed by the key column itself is named bare.
    sdata = (; data..., subject = data.subject)
    kbound, kbuilt = _cq_bound(_CQ_SUBJECT, sdata, (:y,))
    ku = collect(range(-0.3, 0.4; length = kbuilt.layout.total))
    ks = prepare_partition_sampler(kbuilt, kbound, :y, ku; by = :subject, backend,
                                   partitioned = (:z,))
    knames = coordinate_names(kbuilt.layout)
    for label in 1:3
        @test Set(String.(knames[partition_footprint(ks, label)])) == Set(["sigma", "a", "z.$label"])
    end

    # The strict locality default refuses an ordinary function's value by name.
    odata = (; g = [1, 2, 3, 1, 2], y = [0.1, 0.4, 0.2, 0.3, 0.5], subject = [1, 1, 2, 2, 2])
    obound, obuilt = _cq_bound(_CQ_OPAQUE, odata, (:y,))
    @test_throws ReactiveKernels.PartitionLocalityError prepare_partition(
        obuilt, obound, :y; by = :subject)
    oq = prepare_partition(obuilt, obound, :y; by = :subject, locality = :ignore)
    ou = zeros(obuilt.layout.total)
    @test oq(ou, 1) + oq(ou, 2) ≈ Base.invokelatest(prepare_query(obuilt, obound, :likelihood), ou)
end

# One `@plate` cell per subject (a key holding each subject once): the partition
# runs that cell at one row (RK `plate_partition(…; single = true)`), and the
# subject's predictor, read by the cell at its row, is computed as one number
# (todo `ReactiveKernels/todos/2026-10-29T15-55-57-327-1yggoad`).
const _CQ_ONE_CELL = quote
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    beta[axes(X, 2)] .~ Normal.(0, 1)
    tau[1:2] .~ Exponential.(1)
    L ~ LKJCholesky(2, 2.0)
    z[levels(subject), 1:2] .~ Normal.(0, 1)
    F = tau .* transpose(L)
    b = z * F
    log_k = a .+ X * beta .+ b[:, 1]
    log_v = 3.0 .+ b[:, 2]
    @plate for i in eachindex(dv)
        k = exp(log_k[i])
        v = exp(log_v[i])
        dv[i] .~ Normal.(dose[i] / v .* exp.(-k .* t[i]), sigma)
    end
end

@testset "partition query: one cell per subject runs at one row" begin
    n = 4
    t = [collect(range(0.5, 6.0; length = 2 + j % 3)) for j in 1:n]
    data = (; subject = ["s$j" for j in 1:n], X = [sin(i + 2j) for i in 1:n, j in 1:2],
            dose = [80.0, 100.0, 120.0, 90.0], t,
            dv = [3 .* exp.(-0.2 .* tj) .+ 0.1 .* cos.(tj) for tj in t])
    bound, built = _cq_bound(_CQ_ONE_CELL, data, (:dv,))
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    s = prepare_partition_sampler(built, bound, :dv, u; by = :subject, backend,
                                  partitioned = (:z,), locality = :error)
    labels = partition_labels(s)
    @test labels == data.subject
    # The local kernel runs one row, and its predictor is a number there.
    kernel = ReactiveKernelsPPL._partition_ad(s.prefix.local_state.ad, first(labels)).kernel
    planner = Base.invokelatest(ReactiveKernels.partition_plan_kernel, kernel)
    @test occursin("_partition_row(", string(code_expr(planner)))
    @test occursin("_cell_scalar_operand(", string(code_expr(kernel)))
    # Values: the partitions sum to the likelihood. Gradients: each subject's
    # local gradient is the likelihood's on its own coordinates, and its full
    # gradient is the dense partition sampler's.
    likelihood = Base.invokelatest(prepare_query(built, bound, :likelihood), u)
    full = prepare_ad(prepare_query(built, bound, :likelihood), backend, u; active = :unconstrained)
    _, gfull = Base.invokelatest(ad_value_and_gradient, full, u)
    dense = prepare_partition_sampler(built, bound, :dv, u; by = :subject, backend,
                                      partitioned = (:z,), compact = false)
    total = 0.0
    for label in labels
        footprint = partition_footprint(s, label; shared = false)
        g = zeros(length(footprint))
        value, _ = partition_value_and_gradient!(s, g, u, label; shared = false)
        total += value
        @test g ≈ gfull[footprint] rtol = 1e-10
        fp = partition_footprint(s, label)
        gc, gd = zeros(length(fp)), zeros(length(u))
        @test first(partition_value_and_gradient!(s, gc, u, label)) ≈ value
        partition_value_and_gradient!(dense, gd, u, label)
        @test gc ≈ gd[fp] rtol = 1e-10
    end
    @test total ≈ likelihood
end
