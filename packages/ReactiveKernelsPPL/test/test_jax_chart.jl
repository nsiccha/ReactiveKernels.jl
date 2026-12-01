# The in-graph partial-centering chart in emitted JAX (todo 1ysve2w):
# `jax_source(built, plan; cells)`'s module functions against the native
# charted program (chart_oracle.jl, whose oracle test_chart.jl checks), one
# jit trace across chart values, `CELLS`, the measured sharing of the
# compiled gradient's matrix products (brief if3cfb), and the module without
# `cells` unchanged. jax_chart.py evaluates the modules.
module JAXChartTests

using Test, ReactiveKernels, ReactiveKernelsPPL
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")
include("chart_oracle.jl")

# The grouped regression of the measurement in brief if3cfb.
const GROUPED = @rkppl begin
    beta[1:K] .~ Normal.(0, 1)
    log_tau ~ Normal(0, 1)
    sigma ~ Exponential(1)
    z[1:J] .~ Normal.(0, 1)
    z_location = X * beta
    z_log_scale = log_tau
    effect = z_location .+ exp(log_tau) .* z
    y .~ Normal.(effect[g], sigma)
end

# A nested two-level hierarchy, declared in the reverse of its level order.
const NESTED = @rkppl begin
    mu ~ Normal(0, mu_sd)
    tau_g ~ Exponential(tau_g_scale)
    tau_u ~ Exponential(tau_u_scale)
    z_u[1:U] .~ Normal.(0, 1)
    z_g[1:G] .~ Normal.(0, 1)
    unit_location = mu .+ tau_g .* z_g[group]
    log_tau_g = log(tau_g)
    log_tau_u = log(tau_u)
    theta = unit_location .+ tau_u .* z_u
    y .~ Normal.(theta, sigma)
end

# A matrix-shaped latent with matrix-shaped endpoints.
const MATRIX = @rkppl begin
    mu ~ Normal(0, mu_sd)
    log_s ~ Normal(0, 0.5)
    z[1:M, 1:N] .~ Normal.(0, 1)
    location = mu .+ offsets
    log_scale = log_s .+ log.(scales)
    total = location .+ exp.(log_scale) .* z
    y .~ Normal.(total, se)
end

# A scalar cell `a` that the generator would read through coordinate views
# (a shared scalar prior, an affine predictor) beside a centred `z`.
const AFFINE = @rkppl begin
    mu ~ Normal(0, 1)
    log_tau ~ Normal(0, 1)
    a ~ Normal(0, 2)
    b ~ Normal(0, 2)
    z[1:K] .~ Normal.(mu, exp(log_tau))
    eta = X * z
    y .~ Normal.(eta .+ a .+ b, 0.5)
end

affine_plan(K = 3, N = 5) = AFFINE(; K, X = [sin(i + 2j) for i in 1:N, j in 1:K]) |
    (; y = collect(range(-0.4, 0.6; length = N)))

function grouped_plan(J = 40, K = 4, N = 300)
    X = [sin(i + 2j) for i in 1:J, j in 1:K]
    g = [mod1(7i, J) for i in 1:N]
    GROUPED(; J, K, X, g) | (; y = collect(range(-0.6, 0.9; length = N)))
end

function nested_plan(G = 3, per = 2)
    group = repeat(1:G; inner = per)
    U = length(group)
    NESTED(; G, U, group, mu_sd = 2.0, tau_g_scale = 1.0, tau_u_scale = 0.5, sigma = 0.3) |
        (; y = collect(range(-0.5, 0.7; length = U)))
end

matrix_plan() = MATRIX(; M = 2, N = 3, offsets = [0.1 0.3 0.5; 0.2 0.4 0.6],
    scales = [0.7 1.1 1.5; 0.9 1.3 1.7], mu_sd = 2.0, se = 0.8) |
    (; y = [0.3 -0.1 0.2; 0.0 0.4 -0.3])

# Each case: its plan, cells, chart values, and the expected `CELLS` (level,
# then packed-coordinate order).
const JAX_CHART_CASES = (
    grouped = () -> (grouped_plan(),
        (z = (location = :z_location, log_scale = :z_log_scale, target = 0.0),),
        [(z = c,) for c in (0.0, 0.3, 1.0)],
        [("z", 0.0, 1)]),
    nested = () -> (nested_plan(),
        (z_u = (location = :unit_location, log_scale = :log_tau_u, target = 1.0),
         z_g = (location = :mu, log_scale = :log_tau_g, target = 0.0)),
        [(z_g = 0.3, z_u = 0.0), (z_g = 1.0, z_u = 0.3), (z_g = 0.0, z_u = 1.0)],
        [("z_g", 0.0, 1), ("z_u", 1.0, 2)]),
    matrix = () -> (matrix_plan(),
        (z = (location = :location, log_scale = :log_scale, target = 1.0),),
        [(z = c,) for c in (0.0, 0.3, 1.0)],
        [("z", 1.0, 1)]),
    affine = () -> (affine_plan(),
        (z = (location = :mu, log_scale = :log_tau, target = 1.0),
         a = (location = 0.0, log_scale = log(2.0), target = 0.0)),
        [(z = 0.3, a = 1.0), (z = 1.0, a = 0.0), (z = 0.0, a = 0.3)],
        [("a", 0.0, 1), ("z", 1.0, 1)]),
)

# Python's nested `(shape, values)` arrays back as Julia arrays.
from_py(x::NamedTuple{(:shape, :values)}) = reshape(x.values, x.shape...)
from_py(x::AbstractDict) = Dict(k => from_py(v) for (k, v) in x)
from_py(x::AbstractVector) = map(from_py, x)
from_py(x) = x

# A chart value: a Python float, or a float array of the cell's shape.
_py_chart_value(v::Real) = _rk_py(Float64(v))
_py_chart_value(v::AbstractArray{<:Real}) = _rk_py_input(Float64.(v))
_py_dict(chart) = "{" * join((repr(String(k)) * ": " * _py_chart_value(v) for (k, v) in pairs(chart)), ", ") * "}"

"""
    rk_jax_chart(src, model_src, plan, points, charts; dots = false) -> NamedTuple

Run jax_chart.py on the charted module `src` and the model-coordinate module
`model_src` of the bound `plan`, at every chart coordinate vector in `points`
and chart value in `charts`.
"""
function rk_jax_chart(src, model_src, plan, points, charts; dots = false)
    dir = mktempdir()
    paths = Dict(name => joinpath(dir, name) for name in
        ("charted.py", "charted_args.py", "model.py", "model_args.py", "points.py", "stderr.txt"))
    write(paths["charted.py"], src)
    write(paths["model.py"], model_src)
    write(paths["charted_args.py"], _rk_jax_args(Any[jax_raw_data(plan, src)...], src))
    write(paths["model_args.py"], _rk_jax_args(Any[jax_raw_data(plan, model_src)...], model_src))
    write(paths["points.py"], "POINTS = [" * join(map(_rk_py_input, points), ", ") * "]\n" *
        "CHARTS = [" * join(map(_py_dict, charts), ", ") * "]\n")
    driver = joinpath(@__DIR__, "jax_chart.py")
    cmd = `$RK_JAX_PYTHON $driver $(paths["charted.py"]) $(paths["charted_args.py"]) $(paths["model.py"]) $(paths["model_args.py"]) $(paths["points.py"]) $(dots ? "dots" : "nodots")`
    output = try
        read(pipeline(cmd; stderr = paths["stderr.txt"]), String)
    catch e
        e isa ProcessFailedException || rethrow()
        error("jax_chart.py failed (modules in ", dir, "):\n",
              join(last(readlines(paths["stderr.txt"]), 15), "\n"))
    end
    r = Base.eval(Module(), Meta.parse(output))
    merge(r, (; results = [Dict(k => from_py(v) for (k, v) in row) for row in r.results]))
end

# The native charted values every module function is compared with.
function native_reference(n, q, chart)
    value, gradient = native_chart_gradient(n, q, chart)
    (; value, gradient, (name => native_chart_value(n, name, q, chart) for name in
        (:log_prior, :log_likelihood, :log_jacobian, :to_model, :endpoints))...)
end

const RK_JAX_CHART_FUNCTIONS = ["prepare_data", "log_density", "log_prior", "log_likelihood",
    "log_jacobian", "constrain", "bind_gradient", "dimension", "parameters"]

relative(a, b) = abs(a - b) / max(abs(b), floatmin())

# Per-element chart values (one per element of each cell, in the cell's
# shape), compared with the oracle: the native program takes one chart value
# per cell. Gradients are against the oracle's central differences.
function oracle_reference(o, q, chart)
    r = oracle_chart(o, q, chart)
    (; value = r.log_density, gradient = chart_fd_gradient(oracle_density(o, chart), q),
       r.log_prior, r.log_likelihood, r.log_jacobian, to_model = r.u, r.endpoints)
end

function element_charts(layout, cells)
    entries = Dict(e.name => e for e in layout.entries)
    shape(n) = Tuple(entries[n].dims)
    # A scalar cell's one value is a float.
    as_cell(n, v) = isempty(shape(n)) ? only(v) : reshape(v, shape(n))
    spread(n) = as_cell(n, entries[n].size == 1 ? [0.7] :
        collect(range(0.0, 1.0; length = entries[n].size)))
    wave(n) = as_cell(n, 0.5 .+ 0.4 .* sin.(1:entries[n].size))
    [NamedTuple{keys(cells)}(map(spread, keys(cells))),
     NamedTuple{keys(cells)}(map(wave, keys(cells)))]
end

"""
    test_jax_chart_parity(r, reference, layout, cells, qs, charts, expected_cells;
                          dots, from_model, gradient_tolerance = 1e-8)

The checks of one case's jax_chart.py output `r` at the points `qs` and
chart values `charts` against `reference(q, chart)`, a NamedTuple of `value`,
`gradient` and each module function's value (`native_reference`, or
`oracle_reference` for per-element charts). `from_model` says whether the
module emits `from_model` (single-level cells).
"""
function test_jax_chart_parity(r, reference, layout, cells, qs, charts, expected_cells; dots,
                               from_model, gradient_tolerance = 1e-8)
    k = 0
    for q in qs, chart in charts
        row = r.results[k += 1]
        native = reference(q, chart)
        @test relative(row["value"], native.value) < 1e-12
        @test relative(row["value_0d"], native.value) < 1e-12
        @test chart_gradient_error(row["grad"], native.gradient) < gradient_tolerance
        # `from_model(to_model(q, c), c) == q`.
        @test haskey(row, "from_model_gap") == from_model
        from_model && @test row["from_model_gap"] < 1e-12
        for part in ("log_prior", "log_likelihood")
            @test relative(row[part], getfield(native, Symbol(part))) < 1e-12
        end
        @test abs(row["log_jacobian"] - native.log_jacobian) <=
            1e-12 * max(1, abs(native.log_jacobian))
        @test row["to_model"] ≈ native.to_model rtol = 1e-12
        # `constrain` is the model's at the mapped point.
        @test row["constrain_gap"] < 1e-12
        for cell in keys(cells), role in (:location, :log_scale)
            py = row["endpoints"][String(cell)][String(role)]
            expected = native_endpoint(native.endpoints, cell, role)
            # Scalars or latent-shaped arrays, as authored.
            @test size(py) == size(expected)
            @test py ≈ expected rtol = 1e-12
        end
    end
    # One trace of the value and gradient serves every chart value.
    @test r.traces == 1
    @test [(c["name"], c["target"], c["level"]) for c in r.cells] == expected_cells
    # Packed positions: the model's layout, from `parameters(prepared)`.
    entries = Dict(e.name => e for e in layout.entries)
    for (cell, _, _) in expected_cells
        entry = entries[Symbol(cell)]
        @test r.parameters[cell]["start"] == entry.offset - 1
        @test r.parameters[cell]["stop"] == entry.offset - 1 + entry.size
    end
    @test r.parameters == r.model_parameters
    if dots
        # The measured sharing (brief if3cfb): the charted gradient computes
        # the matrix products of `X * beta` as the model's does.
        @test r.model_dots > 0
        @test r.charted_dots == r.model_dots
    end
end

chart_points(layout) = [0.1 .* sin.(1:layout.total), 0.2 .* cos.(1:layout.total)]

@testset "jax_source with cells: $name" for name in keys(JAX_CHART_CASES)
    plan, cells, charts, expected_cells = JAX_CHART_CASES[name]()
    built = build_kernel(plan)
    layout = assign_layout(plan)
    model_src = jax_source(built, plan)
    # Without `cells` the module is the model-coordinate module, byte for byte.
    @test string(jax_source(built, plan; cells = nothing)) == string(model_src)
    @test [f.name for f in model_src.functions] == RK_JAX_CHART_FUNCTIONS
    @test !occursin("CELLS", model_src.text)
    src = jax_source(built, plan; cells)
    names = [f.name for f in src.functions]
    @test issubset(["prepare_data", "log_density", "log_prior", "log_likelihood",
        "log_jacobian", "constrain", "to_model", "endpoints"], names)
    # `from_model` only when no cell's endpoints read another charted latent.
    single = all(c -> c[3] == 1, expected_cells)
    @test ("from_model" in names) == single
    @test occursin("CELLS = ", src.text)
    # The chart is never data.
    prepare = only(f for f in src.functions if f.name == "prepare_data")
    @test first.(prepare.inputs) ==
        first.(only(f for f in model_src.functions if f.name == "prepare_data").inputs)
    if !rk_jax_available()
        @info "RK_JAX_PYTHON is not set: JAX chart parity for $name skipped"
        @test_skip false
    else
        n = native_chart(built, plan, cells)
        qs = chart_points(layout)
        dots = name === :grouped
        r = rk_jax_chart(src, model_src, plan, qs, charts; dots)
        test_jax_chart_parity(r, (q, chart) -> native_reference(n, q, chart), layout, cells,
            qs, charts, expected_cells; dots, from_model = single)
        # One chart value per element: one trace serves every such chart.
        o = chart_oracle(built, plan, cells)
        elements = element_charts(layout, cells)
        r = rk_jax_chart(src, model_src, plan, qs, elements)
        test_jax_chart_parity(r, (q, chart) -> oracle_reference(o, q, chart), layout, cells,
            qs, elements, expected_cells; dots = false, from_model = single,
            gradient_tolerance = 1e-6)
    end
end


# A cell on a latent whose support transform acts elementwise (decision
# 103ymqi): its location and log-scale are on the packed scale. The model
# written on that scale (`log_level` normal, `level = exp.(log_level)`) has the
# same packed coordinates and density, so the two charted modules agree.
const POSITIVE = @rkppl begin
    mu ~ Normal(0, 1)
    sd ~ HalfNormal(1)
    level[1:J] .~ LogNormal.(mu, sd)
    w ~ Gamma(2, 1)
    s ~ HalfNormal(1)
    log_sd = log(sd)
    y .~ Normal.(level[g] .* x .+ w, s)
end
const POSITIVE_LOG_SCALE = @rkppl begin
    mu ~ Normal(0, 1)
    sd ~ HalfNormal(1)
    log_level[1:J] .~ Normal.(mu, sd)
    level = exp.(log_level)
    w ~ Gamma(2, 1)
    s ~ HalfNormal(1)
    log_sd = log(sd)
    y .~ Normal.(level[g] .* x .+ w, s)
end

@testset "jax_source with a cell on a positive latent equals its log-scale rewrite" begin
    data, obs = (; J = 4, g = [mod1(3i, 4) for i in 1:25], x = cos.(1:25)), (; y = sin.(1:25))
    pa, pb = POSITIVE(; data...) | obs, POSITIVE_LOG_SCALE(; data...) | obs
    ba, bb = build_kernel(pa), build_kernel(pb)
    @test [e.transform for e in ba.layout.entries if e.name === :level] == [:exp]
    @test [(e.offset, e.size) for e in ba.layout.entries] == [(e.offset, e.size) for e in bb.layout.entries]
    ca = (level = (location = :mu, log_scale = :log_sd, target = 1.0),)
    cb = (log_level = (location = :mu, log_scale = :log_sd, target = 1.0),)
    qs = chart_points(ba.layout)
    charts = [0.0, 0.3, 1.0]
    na, nb = native_chart(ba, pa, ca), native_chart(bb, pb, cb)
    for q in qs, c in charts
        @test native_chart_value(na, :log_density, q, (level = c,)) ≈
            native_chart_value(nb, :log_density, q, (log_level = c,)) rtol = 1e-12
        @test native_chart_value(na, :to_model, q, (level = c,)) ≈
            native_chart_value(nb, :to_model, q, (log_level = c,)) rtol = 1e-12
    end
    if !rk_jax_available()
        @test_skip false
    else
        ra = rk_jax_chart(jax_source(ba, pa; cells = ca), jax_source(ba, pa), pa, qs, [(level = c,) for c in charts])
        rb = rk_jax_chart(jax_source(bb, pb; cells = cb), jax_source(bb, pb), pb, qs, [(log_level = c,) for c in charts])
        for (a, b) in zip(ra.results, rb.results)
            @test relative(a["value"], b["value"]) < 1e-12
            @test a["grad"] ≈ b["grad"] rtol = 1e-10
            @test a["to_model"] ≈ b["to_model"] rtol = 1e-12
            @test a["from_model_gap"] < 1e-12
            for role in ("location", "log_scale")
                @test a["endpoints"]["level"][role] ≈ b["endpoints"]["log_level"][role] rtol = 1e-12
            end
        end
        @test ra.traces == 1
    end
end

end
