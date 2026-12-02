# The structure read-out of a JAX module (todo 0okub65, decision 103ymqi):
# `jax_source(built, plan; structure = true)`'s `STRUCTURE`,
# `observation_reads(prepared)` and `structure_values`. The reads are checked
# against the Jacobian of each role value in the packed coordinates (its
# nonzero pattern is what each observation reads, and its entries are the data
# weights), the values against the native program, and the module without
# `structure` is left unchanged. jax_structure.py evaluates the modules.
module JAXStructureTests

using Test, ReactiveKernels, ReactiveKernelsPPL
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

# Two crossed groupings.
const CROSSED = @rkppl begin
    mu_a ~ Normal(0, 1)
    mu_b ~ Normal(0, 1)
    sigma_a ~ HalfNormal(1)
    sigma_b ~ HalfNormal(1)
    sigma_y ~ HalfNormal(1)
    a[1:A] .~ Normal.(10 * mu_a, sigma_a)
    b[1:B] .~ Normal.(10 * mu_b, sigma_b)
    y_hat = a[ga] .+ b[gb]
    y .~ Normal.(y_hat, sigma_y)
end
crossed(n = 20) = CROSSED(; A = 4, B = 3, ga = [mod1(3i, 4) for i in 1:n], gb = [mod1(i, 3) for i in 1:n]) |
    (; y = sin.(1:n))

# An effect written noncentered, and a covariate.
const NONCENTERED = @rkppl begin
    z[1:J] .~ Normal.(0, 1)
    beta ~ Normal(0, 10)
    mu_a ~ Normal(0, 10)
    sigma_a ~ HalfNormal(1)
    sigma_y ~ HalfNormal(1)
    a = mu_a .+ sigma_a .* z
    mu = a[g] .+ x .* beta
    y .~ Normal.(mu, sigma_y)
end
noncentered(n = 30) = NONCENTERED(; J = 5, g = [mod1(2i, 5) for i in 1:n], x = cos.(1:n)) |
    (; y = sin.(1:n))

# Elements of one coefficient array, each beside its covariate.
const ELEMENTS = @rkppl begin
    mu_a ~ Normal(0, 10)
    sigma_a ~ HalfNormal(1)
    sigma_y ~ HalfNormal(1)
    a[1:J] .~ Normal.(mu_a, sigma_a)
    beta[1:2] .~ Normal.(0, 10)
    mu = a[g] .+ beta[1] .* x1 .+ beta[2] .* x2
    y .~ Normal.(mu, sigma_y)
end
elements(n = 30) = ELEMENTS(; J = 5, g = [mod1(3i, 5) for i in 1:n], x1 = cos.(1:n), x2 = sin.(2:n+1)) |
    (; y = sin.(1:n))

# An effect of the observations' own length with a data scale.
const OWN_LENGTH = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    theta[axes(y, 1)] .~ Normal.(mu, tau)
    y .~ Normal.(theta, se)
end
own_length(n = 8) = OWN_LENGTH(; se = 0.5 .+ 0.1 .* (1:n)) | (; y = sin.(1:n))

# A binomial logit predictor with an effect centred about its mean.
const MEAN_CENTERED = @rkppl begin
    alpha0 ~ Normal(0, 1)
    alpha1 ~ Normal(0, 1)
    alpha12 ~ Normal(0, 1)
    alpha2 ~ Normal(0, 1)
    sigma ~ HalfCauchy(1)
    c[axes(k, 1)] .~ Normal.(0, sigma)
    b = c .- sum(c) ./ length(c)
    eta = alpha0 .+ alpha1 .* x1 .+ alpha2 .* x2 .+ alpha12 .* (x1 .* x2) .+ b
    k .~ BinomialLogit.(trials, eta)
end
mean_centered(n = 6) = MEAN_CENTERED(; trials = fill(10, n), x1 = cos.(1:n), x2 = sin.(1:n)) |
    (; k = [mod(3i, 11) for i in 1:n])

# An intercept and a slope per unit.
const SLOPES = @rkppl begin
    mu_alpha ~ Normal(0, 100)
    mu_beta ~ Normal(0, 100)
    sigma_y ~ HalfNormal(1)
    sigma_alpha ~ HalfNormal(1)
    sigma_beta ~ HalfNormal(1)
    alpha[1:U] .~ Normal.(mu_alpha, sigma_alpha)
    beta[1:U] .~ Normal.(mu_beta, sigma_beta)
    mu = alpha[unit] .+ beta[unit] .* (x .- xbar)
    y .~ Normal.(mu, sigma_y)
end
slopes(n = 12) = SLOPES(; U = 3, unit = [mod1(i, 3) for i in 1:n], x = cos.(1:n), xbar = 0.3) |
    (; y = sin.(1:n))

# Two observed statements: a count with a log rate, and a second statement
# observing the per-observation effects.
const TWO_STATEMENTS = @rkppl begin
    alpha ~ Uniform(-20, 20)
    beta1 ~ Uniform(-10, 10)
    sigma ~ Uniform(0, 5)
    eps[axes(counts, 1)] .~ Flat()
    log_lambda = alpha .+ beta1 .* t .+ eps
    counts .~ Poisson.(exp.(log_lambda))
    zeros_obs .~ Normal.(eps, sigma)
end
two_statements(n = 7) = TWO_STATEMENTS(; t = cos.(1:n)) | (; counts = [mod(i, 4) for i in 1:n], zeros_obs = zeros(n))

# A saturating curve of two parameters times a positive effect per group, and
# a noise scale computed from a parameter and a data column.
const CURVE = @rkppl begin
    shape ~ LogNormal(0, 0.5)
    rate ~ LogNormal(0, 0.5)
    mu_level ~ Normal(0, 0.5)
    sd_level ~ LogNormal(0, 0.5)
    level[1:G] .~ LogNormal.(mu_level, sd_level)
    noise ~ LogNormal(0, 0.7)
    t = times[t_index]
    curve = 1 .- exp.(-((t ./ rate) .^ shape))
    mean_y = level[g] .* exposure[g] .* curve
    y .~ Normal.(mean_y, noise .* exposure[g])
end
curve(n = 9) = CURVE(; G = 3, g = [mod1(i, 3) for i in 1:n], t_index = [mod1(cld(i, 3), 3) for i in 1:n],
    times = [0.5, 1.0, 1.5], exposure = [1.0, 2.0, 3.0]) | (; y = 0.1 .* (1:n))

# A level per subject gathered per visit, beside an effect per visit.
const TWO_LEVEL = @rkppl begin
    a0 ~ Normal(0, 100)
    alpha_base ~ Normal(0, 100)
    alpha_visit ~ Normal(0, 100)
    var_s ~ InverseGamma(2, 1)
    var_v ~ InverseGamma(2, 1)
    sd_s = sqrt(var_s)
    sd_v = sqrt(var_v)
    b_s[1:S] .~ Normal.(0, sd_s)
    b_v[1:V] .~ Normal.(0, sd_v)
    level = a0 .+ alpha_base .* base .+ b_s
    eta = level[subject] .+ alpha_visit .* indicator[visit] .+ b_v
    y .~ PoissonLog.(eta)
end
two_level(S = 3) = TWO_LEVEL(; S, V = 4S, base = cos.(1:S), indicator = [0.0, 0.0, 0.0, 1.0],
    subject = repeat(1:S; inner = 4), visit = repeat(1:4, S)) | (; y = [mod(i, 5) for i in 1:4S])

# A design matrix.
const DESIGN = @rkppl begin
    beta[1:K] .~ Normal.(0, 1)
    sigma ~ HalfNormal(1)
    mu = X * beta
    y .~ Normal.(mu, sigma)
end
design(n = 10) = DESIGN(; K = 3, X = [sin(i + 2j) for i in 1:n, j in 1:3]) | (; y = cos.(1:n))

# Each case: its plan builder and, per (statement, role, array), the forms of
# its read terms, with each `index` term's weight kind.
const CASES = (
    crossed = (crossed, Dict(("y", "location", "a") => ["index data"],
                             ("y", "location", "b") => ["index data"],
                             ("y", "scale", "sigma_y") => ["shared"])),
    noncentered = (noncentered, Dict(("y", "location", "z") => ["index none"],
                                     ("y", "location", "mu_a") => ["shared"],
                                     ("y", "location", "sigma_a") => ["shared"],
                                     ("y", "location", "beta") => ["shared"])),
    elements = (elements, Dict(("y", "location", "a") => ["index data"],
                               ("y", "location", "beta") => ["index data", "index data"])),
    own_length = (own_length, Dict(("y", "location", "theta") => ["index data"])),
    mean_centered = (mean_centered, Dict(("k", "location", "c") => ["index data", "shared"],
                                         ("k", "location", "alpha0") => ["shared"])),
    slopes = (slopes, Dict(("y", "location", "alpha") => ["index data"],
                           ("y", "location", "beta") => ["index data"])),
    two_statements = (two_statements, Dict(("counts", "location", "eps") => ["index data"],
                                           ("zeros_obs", "location", "eps") => ["index data"],
                                           ("zeros_obs", "scale", "sigma") => ["shared"])),
    curve = (curve, Dict(("y", "location", "level") => ["index none"],
                         ("y", "location", "rate") => ["shared"],
                         ("y", "scale", "noise") => ["shared"])),
    two_level = (two_level, Dict(("y", "location", "b_s") => ["index data"],
                                 ("y", "location", "b_v") => ["index data"],
                                 ("y", "location", "alpha_visit") => ["shared"])),
    design = (design, Dict(("y", "location", "beta") => ["matrix"])),
)

term_kind(t) = t["form"] == "index" ? "index " * t["weight"] : t["form"]

# The packed positions each observation reads, as the read-out states them
# (`P`), and the weights it states for identity-transformed arrays (`W`, NaN
# where it states none).
function predicted_reads(reads, parameters, n, D)
    P = falses(n, D)
    W = fill(NaN, n, D)
    add!(i, j, w) = (W[i, j] = isnan(W[i, j]) ? w : W[i, j] + w)
    exact = true
    for (array, terms) in reads
        p = parameters[array]
        cols = (p["start"] + 1):p["stop"]
        identity = p["transform"] == "identity"
        for t in terms
            if t["form"] == "index"
                index = Int.(from_py(t["index"]))
                for (i, j) in enumerate(index)
                    P[i, cols[j]] = true
                    identity && t["weight"] !== nothing && add!(i, cols[j], from_py(t["weight"])[i])
                end
            elseif t["form"] == "shared"
                P[:, cols] .= true
                if identity && haskey(t, "rows") && haskey(t, "columns")
                    r, c = from_py(t["rows"]), from_py(t["columns"])
                    for i in 1:n, (jj, j) in enumerate(cols)
                        add!(i, j, r[i] * c[jj])
                    end
                end
            elseif t["form"] == "matrix"
                P[:, cols] .= true
                M = from_py(t["matrix"])
                identity && for i in 1:n, (jj, j) in enumerate(cols)
                    add!(i, j, M[i, jj])
                end
            else
                P[:, cols] .= true
                exact = false
            end
        end
    end
    P, W, exact
end

from_py(x::NamedTuple{(:shape, :values)}) = reshape(x.values, x.shape...)
from_py(x) = x

function rk_jax_structure(src, plain_src, plan, points; charts = nothing)
    dir = mktempdir()
    paths = Dict(name => joinpath(dir, name) for name in
        ("module.py", "args.py", "plain.py", "plain_args.py", "points.py", "stderr.txt"))
    write(paths["module.py"], src)
    write(paths["plain.py"], plain_src)
    write(paths["args.py"], _rk_jax_args(Any[jax_raw_data(plan, src)...], src))
    write(paths["plain_args.py"], _rk_jax_args(Any[jax_raw_data(plan, plain_src)...], plain_src))
    chart(c) = "{" * join((repr(String(k)) * ": " * _rk_py(Float64(v)) for (k, v) in pairs(c)), ", ") * "}"
    write(paths["points.py"], "POINTS = [" * join(map(_rk_py_input, points), ", ") * "]\n" *
        "CHARTS = " * (charts === nothing ? "None" : "[" * join(map(chart, charts), ", ") * "]") * "\n")
    driver = joinpath(@__DIR__, "jax_structure.py")
    cmd = `$RK_JAX_PYTHON $driver $(paths["module.py"]) $(paths["args.py"]) $(paths["plain.py"]) $(paths["plain_args.py"]) $(paths["points.py"])`
    output = try
        read(pipeline(cmd; stderr = paths["stderr.txt"]), String)
    catch e
        e isa ProcessFailedException || rethrow()
        error("jax_structure.py failed (modules in ", dir, "):\n",
              join(last(readlines(paths["stderr.txt"]), 15), "\n"))
    end
    Base.eval(Module(), Meta.parse(output))
end

points(layout) = [0.3 .* sin.(1:layout.total), 0.4 .* cos.(2:layout.total+1)]

@testset "jax_source with structure: $name" for name in keys(CASES)
    builder, expected = CASES[name]
    plan = builder()
    built = build_kernel(plan)
    plain = jax_source(built, plan)
    src = jax_source(built, plan; structure = true)
    # Without `structure` the module has none of it.
    @test !occursin("STRUCTURE", plain.text)
    @test !any(f -> f.name in ("observation_reads", "structure_values"), plain.functions)
    @test string(jax_source(built, plan; structure = false)) == string(plain)
    names = [f.name for f in src.functions]
    @test "observation_reads" in names && "structure_values" in names
    @test issubset([f.name for f in plain.functions], names)
    # The read tables are data: `prepare_data` takes the same inputs.
    prepare(s) = first.(only(f for f in s.functions if f.name == "prepare_data").inputs)
    @test prepare(src) == prepare(plain)
    if !rk_jax_available()
        @info "RK_JAX_PYTHON is not set: JAX structure checks for $name skipped"
        @test_skip false
        continue
    end
    layout = built.layout
    qs = points(layout)
    r = rk_jax_structure(src, plain, plan, qs)
    statements = r.structure["statements"]
    # The forms of the read terms.
    for ((stmt, role, array), kinds) in expected
        info = statements[stmt]["roles"][role]
        @test map(term_kind, info["arrays"][array]) == kinds
    end
    for (k, q) in enumerate(qs)
        row = r.results[k]
        # The read-out leaves the density as it is; sharing a data gather with
        # its tables may round the last place differently.
        @test row["log_density"] ≈ row["plain_log_density"] rtol = 1e-14
        for (stmt, roles) in row["jacobians"], (role, J) in roles
            J = from_py(J)
            obs = statements[stmt]["observations"]
            n = length(plan.columns[Symbol(obs)])
            size(J, 1) == 1 && n > 1 && (J = repeat(J, n, 1))
            P, W, exact = predicted_reads(get(r.reads[stmt], role, Dict()), r.parameters, n, layout.total)
            nonzero = J .!= 0
            # Every read the program makes is stated...
            @test !any(nonzero .& .!P)
            # ...and every stated read is one, unless its weight is a zero of the data.
            zero_weight = .!isnan.(W) .& (W .== 0)
            exact && @test !any(P .& .!nonzero .& .!zero_weight)
            known = .!isnan.(W)
            @test all(J[known] .== W[known])
        end
    end
    # The role values and linear values against the native program.
    for (k, q) in enumerate(qs)
        values = r.results[k]["values"]
        for (vname, v) in values["values"]
            native = Base.invokelatest(prepare_query(built, plan, (Symbol(vname),)), q)
            native = native isa Tuple ? only(native) : native
            @test from_py(v) ≈ native rtol = 1e-12
        end
    end
end

@testset "one module serves every data size" begin
    for builder in (crossed, noncentered, elements, slopes, curve, two_level, design)
        small, large = builder(), builder === two_level ? builder(5) : builder(40)
        text(p) = jax_source(build_kernel(p), p; structure = true).text
        plaintext(p) = jax_source(build_kernel(p), p).text
        # Where the module without the read-out serves both sizes, so does
        # the module with it.
        plaintext(small) == plaintext(large) && @test text(small) == text(large)
    end
end

# With `cells`, the values at chart coordinates are those at the model point.
@testset "structure with cells" begin
    model = Base.merge(NONCENTERED, quote
        log_sigma_a = log(sigma_a)
    end)
    plan = model(; J = 5, g = [mod1(2i, 5) for i in 1:30], x = cos.(1:30)) | (; y = sin.(1:30))
    built = build_kernel(plan)
    cells = (z = (location = :mu_a, log_scale = :log_sigma_a, target = 0.0),)
    charted = jax_source(built, plan; cells, structure = true)
    plain = jax_source(built, plan; structure = true)
    @test occursin("CELLS = ", charted.text) && occursin("STRUCTURE = ", charted.text)
    if rk_jax_available()
        qs = points(built.layout)
        charts = [(z = 0.4,), (z = 1.0,)]
        r = rk_jax_structure(charted, jax_source(built, plan), plan, qs; charts)
        model_points = [from_py(row["model_point"]) for row in r.results]
        p = rk_jax_structure(plain, jax_source(built, plan), plan, model_points)
        for k in eachindex(qs)
            @test model_points[k] != qs[k]
            for (stmt, roles) in r.results[k]["values"]["statements"], (role, v) in roles
                @test from_py(v) ≈ from_py(p.results[k]["values"]["statements"][stmt][role]) rtol = 1e-12
            end
        end
    else
        @test_skip false
    end
end

end
