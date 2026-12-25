# Are the gradients right for the example models that `gradient_kernel` takes?
#
#   julia --project=<env> check_examples.jl --output=<file.tsv> [--only=rate_1,rate_2]
#
# `<env>` has what `Project.toml` in this directory lists, and
# ReactiveKernelsPPLExamples and PosteriorDB. The data are those of
# `benchmark/all80_registry.jl`. No times are taken.
#
# Every model is checked at three points against Enzyme (1e-10) and against
# differences (1e-6), as the scoreboard does. The parameter vector has the least
# length that the density takes without an error. The two gradients are compared at
# the same point, so a length that is not the author's would still be a fair check.
#
# A model that is taken and cannot be checked is listed with the reason.

include("scoreboard.jl")
include("example_models.jl")

# The registry takes the examples as they are loaded here, which may be without their package.
include_string(@__MODULE__, replace(read(joinpath(@__DIR__, "../../../benchmark/all80_registry.jl"), String),
    r"^using ReactiveKernelsPPLExamples$"m => "using ..ReactiveKernelsPPLExamples"), "all80_registry.jl")
const PDB = Base.require(Base.PkgId(Base.UUID("1c4bc282-d2f5-44f9-b6d1-8c4424a23ad4"), "PosteriorDB"))

point(n, k) = [0.4 * cos(1.7k + 2.3i) for i in 1:n]
"The least length of the parameter vector for which the density is a finite number."
function least_length(f, data; most = 3000)
    for n in 1:most
        value = result_of(() -> Base.invokelatest(f, point(n, 1), data...))
        value isa Exception || !isfinite(value) || return n
    end
    error("no length up to $most gives a finite density")
end

# The model's inputs after the parameters, by name, from the data of the registry.
function data_of(label, names)
    build = Symbol("build_", label, "_graph")
    keys_of = sort!([k for (k, e) in All80Registry.REGISTRY if e.build === build])
    isempty(keys_of) && error("not in the registry")
    set = PDB.dataset(PDB.posterior(PDB.database(), first(keys_of)))
    bound = Base.invokelatest(All80Registry.REGISTRY[first(keys_of)].bind, PDB.load(set))
    Any[haskey(bound, k) ? bound[k] : error("the registry has no `$k`") for k in names]
end

"One row for each point, with the keys of the scoreboard, or the reason why there is none."
function check(m)
    active = only(m.active)
    gradient = gradient_kernel(m.kernel; active, want = m.want)
    inputs = Tuple(gradient.have_names)
    first(inputs) === active || error("the parameters are not the first input")
    data = data_of(m.name, inputs[2:end])
    density = prepare(m.kernel; have = inputs, want = m.want)
    ours = prepare(gradient)
    n = least_length(density, data)
    map(1:3) do k
        args = (point(n, k), data...)
        row = Dict{String,Any}("generated" => "accepted", "length" => n)
        value, slopes = Float64(Base.invokelatest(density, args...)), Base.invokelatest(by_differences, density, args)
        v, slope = outcome_of(ours, args)
        row["generated_same_value"] = same_value(v, value, 1)
        row["generated_error_to_differences"], _ = largest_error(slope, slopes)
        theirs = result_of(() -> outcome_of(InPlace(prepare_ad(density, REVERSE, args...; active), similar(args[1])), args))
        if theirs isa Exception
            row["enzyme"] = "failed: " * short(theirs)
        else
            row["enzyme"] = "ok"
            row["enzyme_same_value"] = same_value(theirs[1], value, 1)
            row["enzyme_error_to_differences"], _ = largest_error(theirs[2], slopes)
            row["generated_error_to_enzyme"], _ = largest_error(slope, theirs[2])
        end
        row
    end
end

function check_examples(; output = nothing, only_models = String[])
    models, not_built = example_models()
    chosen = filter(m -> m.group == "ReactiveKernelsPPLExamples" && !isempty(m.active) &&
        (isempty(only_models) || m.name in only_models), models)
    taken = filter(m -> !(result_of(() -> gradient_kernel(m.kernel; active = only(m.active), want = m.want)) isa Exception), chosen)
    println(length(taken), " of ", length(chosen), " example models are taken")
    lines = map(taken) do m
        rows = result_of(() -> Base.invokelatest(check, m))
        rows isa Exception && return (m.name, "not checked: " * short(rows), "-", "-", "-", "-")
        said = unique(verdict(r, "generated") for r in rows)
        worst(k) = maximum(r -> get(r, k, NaN), rows)
        (m.name, join(said, " / "), first(rows)["length"], @sprintf("%.1e", worst("generated_error_to_enzyme")),
            @sprintf("%.1e", worst("generated_error_to_differences")), join(unique(r["enzyme"] for r in rows), " / "))
    end
    columns = ("model", "gradient", "parameters", "error_to_enzyme", "error_to_differences", "enzyme")
    top = ["# $k: $v" for (k, v) in ("reactivekernels" => version_of(ReactiveKernels), "derivatives" => version_of(ReactiveKernelsDerivatives),
        "enzyme" => version_of(Enzyme), "examples" => examples_commit(), "script" => commit_at(@__DIR__))]
    foreach(println, top)
    foreach(l -> println(join(l, " | ")), [columns; lines])
    output === nothing || open(output, "w") do io
        foreach(l -> println(io, l), top)
        foreach(l -> println(io, join(l, '\t')), [columns; lines])
    end
    lines
end

if abspath(PROGRAM_FILE) == @__FILE__
    Base.invokelatest(check_examples; output = option("output"), only_models = list("only"))
end
