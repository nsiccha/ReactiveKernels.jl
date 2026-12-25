# Are the gradients right for the example models that `gradient_kernel` takes?
#
#   julia --project=<env> check_examples.jl --output=<file.tsv> [--only=rate_1,rate_2]
#
# `<env>` has what `Project.toml` in this directory lists, and
# ReactiveKernelsPPLExamples and PosteriorDB. The data are those of
# `benchmark/all80_registry.jl`. No times are taken.
#
# Every model is checked at three points, near zero and farther out, against
# Enzyme (1e-10) and against differences (1e-6), as the scoreboard does. A point
# at which the density is not finite is left out; two must remain. The parameter
# vector has the least length that the density takes without an error. The two
# gradients are compared at the same point, so a length that is not the author's
# would still be a fair check.
#
# A model that is taken and cannot be checked is listed with the reason, and so is
# one that could not be built. The script ends with an error if a gradient is not
# right, or if there was no model to look at.

include("scoreboard.jl")
include("example_models.jl")

# The registry takes the examples as they are loaded here, which may be without their package.
include_string(@__MODULE__, replace(read(joinpath(@__DIR__, "../../../benchmark/all80_registry.jl"), String),
    r"^using ReactiveKernelsPPLExamples$"m => "using ..ReactiveKernelsPPLExamples"), "all80_registry.jl")
const PDB = Base.require(Base.PkgId(Base.UUID("1c4bc282-d2f5-44f9-b6d1-8c4424a23ad4"), "PosteriorDB"))

const SCALES = (0.4, 1.0, 2.5)
# Generated loops read without checking the bounds. Behind the end of this vector
# its own memory holds NaN, so a density that reads too far is not finite. Not
# noticed are a read more than `behind` entries too far, one before the start, and
# a value that is read and not used.
function point(n, k; behind = 4096)
    q = [i <= n ? SCALES[k] * cos(1.7k + 2.3i) : NaN for i in 1:n+behind]
    resize!(q, n)
end
"The least length of the parameter vector for which the density is a finite number."
function least_length(f, data; most = 3000)
    last_one = nothing
    for n in 1:most
        last_one = result_of(() -> Base.invokelatest(f, point(n, 1), data...))
        last_one isa Exception || !isfinite(last_one) || return n
    end
    error("no length up to $most gives a finite density; the last gave ", last_one isa Exception ? short(last_one) : last_one)
end

"The points at which the density and its differences are finite: inputs, value and differences."
function usable_points(density, n, data)
    tried = map(eachindex(SCALES)) do k
        args = (point(n, k), data...)
        result_of(() -> (args, Float64(Base.invokelatest(density, args...)), Base.invokelatest(by_differences, density, args)))
    end
    usable = filter(t -> !(t isa Exception) && isfinite(t[2]) && all(isfinite, t[3]), tried)
    length(usable) >= 2 || error("the density is finite at only $(length(usable)) of $(length(SCALES)) points")
    usable
end

# The model's inputs after the parameters, by name, from the data of the registry.
function data_of(label, names)
    build = Symbol("build_", label, "_graph")
    keys_of = sort!([k for (k, e) in All80Registry.REGISTRY if e.build === build])
    isempty(keys_of) && error("not in the registry")
    set = PDB.dataset(PDB.posterior(PDB.database(), first(keys_of)))
    bound = Base.invokelatest(All80Registry.REGISTRY[first(keys_of)].bind, PDB.load(set))
    # The registry has truth values as a `BitVector`, which a kernel with a `Vector{Bool}` does not take.
    Any[haskey(bound, k) ? (bound[k] isa BitArray ? Array(bound[k]) : bound[k]) : error("the registry has no `$k`") for k in names]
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
    map(usable_points(density, n, data)) do (args, value, slopes)
        row = Dict{String,Any}("generated" => "accepted", "length" => n)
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

"The line of one model in the table."
function checked(m)
    rows = result_of(() -> Base.invokelatest(check, m))
    rows isa Exception && return (m.name, "not checked: " * short(rows), "-", "-", "-", "-", "-", "-")
    said = unique(verdict(r, "generated") for r in rows)
    worst(k) = maximum(r -> get(r, k, NaN), rows)
    (m.name, all(r -> is_right(r, "generated"), rows) ? join(said, " / ") : "NOT RIGHT: " * join(said, " / "),
        first(rows)["length"], length(rows), @sprintf("%.1e", worst("generated_error_to_enzyme")),
        @sprintf("%.1e", worst("generated_error_to_differences")), join(unique(r["enzyme"] for r in rows), " / "),
        join(unique(verdict(r, "enzyme") for r in rows), " / "))
end

function check_examples(; output = nothing, only_models = String[])
    models, not_built = example_models()
    examples = filter(m -> m.group == "ReactiveKernelsPPLExamples" && (isempty(only_models) || m.name in only_models), models)
    chosen = filter(m -> !isempty(m.active), examples)
    taken = filter(m -> !(result_of(() -> gradient_kernel(m.kernel; active = only(m.active), want = m.want)) isa Exception), chosen)
    lost = filter(((name, _),) -> isempty(only_models) || name in only_models, not_built)
    foreach(((name, why),) -> println("not built: ", name, ": ", why), lost)
    isempty(chosen) && error("no example model to check; ", length(lost), " could not be built")
    println(length(taken), " of ", length(chosen), " example models are taken, ", length(lost), " more could not be built, ",
        length(examples) - length(chosen), " have no input to take a gradient in")
    lines = map(taken) do m
        line = checked(m)
        println(stderr, join(line, " | "))
        line
    end
    columns = ("model", "gradient", "parameters", "points", "error_to_enzyme", "error_to_differences", "enzyme", "enzyme_gradient")
    top = ["# $k: $v" for (k, v) in ("reactivekernels" => version_of(ReactiveKernels), "derivatives" => version_of(ReactiveKernelsDerivatives),
        "enzyme" => version_of(Enzyme), "enzyme_library" => native_library(Enzyme), "examples" => examples_commit(), "script" => commit_at(@__DIR__),
        "check_bounds" => ("as written", "always", "never")[Base.JLOptions().check_bounds + 1])]
    foreach(println, top)
    foreach(l -> println(join(l, " | ")), [columns; lines])
    output === nothing || open(output, "w") do io
        foreach(l -> println(io, l), top)
        foreach(((name, why),) -> println(io, "# not built: ", name, ": ", replace(why, r"\s+" => " ")), lost)
        foreach(l -> println(io, join(l, '\t')), [columns; lines])
    end
    conclude(lines)
end

"The counts, and an error if any gradient is not right."
function conclude(lines)
    unchecked, wrong = count(l -> startswith(l[2], "not checked"), lines), [l[1] for l in lines if startswith(l[2], "NOT RIGHT")]
    println("of ", length(lines), " taken: ", length(lines) - unchecked - length(wrong), " right, ", length(wrong), " not right, ", unchecked, " not checked")
    isempty(wrong) || error("the gradient is not right for ", join(wrong, ", "))
    lines
end

if abspath(PROGRAM_FILE) == @__FILE__
    Base.invokelatest(check_examples; output = option("output"), only_models = list("only"))
end
