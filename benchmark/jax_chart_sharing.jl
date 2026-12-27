# The partial-centering chart of `jax_source(built, plan; cells)` on a toy
# grouped regression (RK todo 1ysve2w, brief if3cfb). For J = 200 and
# J = 2000 groups this writes two JAX modules of one model: in model
# coordinates, with the chart's endpoints as `values` so that a chart can be
# composed around it in JAX, and with the chart in the RK graph. Then
# jax_chart_sharing.py checks both and compares their compiled gradients:
#
#     julia --project=ENV benchmark/jax_chart_sharing.jl OUTPUT_DIRECTORY
#     kb-jax-python -I benchmark/jax_chart_sharing.py OUTPUT_DIRECTORY
#
# ENV holds this RK checkout and its nested RKPPL. Each OUTPUT_DIRECTORY/J<J>/
# receives model_coords.py, charted.py, data.json (the bound data) and
# native.json (the native sampler density at 0.1 sin(1:n)). The data are
# synthetic, from Xoshiro(1), with 20 observations per group.
import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsPPL, Random

const MODEL = @rkppl begin
    beta[1:K] .~ Normal.(0, 1)
    log_tau ~ Normal(0, 1)
    sigma ~ Exponential(1)
    z[1:J] .~ Normal.(0, 1)
    z_location = X * beta
    z_log_scale = log_tau
    effect = z_location .+ exp(log_tau) .* z
    y .~ Normal.(effect[g], sigma)
end
const CELLS = (z = (location = :z_location, log_scale = :z_log_scale, target = 0.0),)
const K = 6
const GROUPS = (200, 2000)
const OBSERVATIONS_PER_GROUP = 20

function charted_source(built, plan)
    try
        return jax_source(built, plan; cells = CELLS)
    catch err
        # A ReactiveKernelsPPL without the chart refuses the keyword itself;
        # any other failure is the feature's and propagates.
        (err isa MethodError && err.f === Core.kwcall && err.args[1] isa NamedTuple &&
         haskey(err.args[1], :cells)) || rethrow()
        println(stderr, "ReactiveKernelsPPL ", pkgversion(ReactiveKernelsPPL), " (", pathof(ReactiveKernelsPPL),
                ") has no `jax_source(built, plan; cells)`. The charted module needs the in-graph ",
                "partial-centering chart (RK todo 1ysve2w); run this script in an environment that has it.")
        exit(1)
    end
end

json_array(v) = "[" * join(v, ",") * "]"

length(ARGS) == 1 || error("usage: julia benchmark/jax_chart_sharing.jl OUTPUT_DIRECTORY")
const OUT = abspath(only(ARGS))
sources = Tuple{String,String}[]
for J in GROUPS
    N = OBSERVATIONS_PER_GROUP * J
    rng = Xoshiro(1)
    X = randn(rng, J, K)
    g = rand(rng, 1:J, N)
    y = randn(rng, N)
    plan = MODEL(; J, K, X, g) | (; y)
    built = build_kernel(plan)
    charted = charted_source(built, plan)
    model = jax_source(built, plan; values = (:z_location, :z_log_scale))
    directory = joinpath(OUT, "J$J")
    mkpath(directory)
    write(joinpath(directory, "model_coords.py"), model)
    write(joinpath(directory, "charted.py"), charted)
    open(joinpath(directory, "data.json"), "w") do io
        rows = json_array(json_array(X[i, :]) for i in 1:J)
        print(io, "{\"J\":$J,\"K\":$K,\"X\":$rows,\"g\":$(json_array(g)),\"y\":$(json_array(y))}")
    end
    u = 0.1 .* sin.(1:built.layout.total)
    value = Base.invokelatest(prepare_query(built, plan, :sampler), u)
    write(joinpath(directory, "native.json"), "{\"log_density_at_sin\":$(repr(value))}")
    push!(sources, (model.text, charted.text))
    println((; J, N, dimension = built.layout.total, native_log_density_at_sin = value,
             model_bytes = ncodeunits(model.text), charted_bytes = ncodeunits(charted.text)))
end
# The modules state no binding's sizes, so both bindings should emit the same text.
println("emitted source identical across J: model = ", allequal(first.(sources)),
        ", charted = ", allequal(last.(sources)))
println("RK ", pkgversion(ReactiveKernels), ", RKPPL ", pkgversion(ReactiveKernelsPPL), "; wrote ", OUT)
