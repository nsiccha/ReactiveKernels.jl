# Which kernels `gradient_kernel` takes, and what stands in the way of the rest.
# It computes nothing, times nothing and needs no Enzyme.
#
#   julia --project=<env> census.jl [--output=<file.tsv>] [--plates=<file.tsv>]
#
# `--plates` also prepares every model with a plate and writes which of its plates
# the core's own generated reverse takes, and why not the others.
#
# `<env>` has ReactiveKernels, ReactiveKernelsDerivatives,
# ReactiveKernelsDistributionKernels and ReactiveKernelsPPLExamples.
#
# `gradient_kernel` stops at the first thing it cannot do. To say what else a
# kernel needs, `obstacles` goes on after a refusal as if that recipe had been
# taken, and looks into the bodies of plates and scans. That second part reads
# the package's own steps, so it changes with them; the outcome does not.

using ReactiveKernels, ReactiveKernelsDerivatives
const RK, RKD = ReactiveKernels, ReactiveKernelsDerivatives

include("causes.jl")
include("example_models.jl")
include("versions.jl")

# --- all obstacles of one kernel --------------------------------------------------------

# The census follows a type here that the package does not follow yet; its call failed, not the package's.
const COULD_NOT_FOLLOW = "the census could not follow: "
const UNMATCHED = Ref(0)     # bodies whose inputs are not those of their plate or scan

struct Obstacle
    place::String        # "" for the kernel itself, "plate" or "scan" for a body, "plate/plate" …
    cause::String
    message::String
    guessed::Bool        # A type before it is a guess, so it may not be there.
end

# A type for a value whose type is not declared; the second value says whether it is a guess.
function stand_in(T::Type)
    isconcretetype(T) && return T, false
    for typical in (Float64, Vector{Float64}, Matrix{Float64})
        T !== Any && typical <: T && return typical, true
    end
    Vector{Float64}, true
end

# The types of what a recipe computes, as Julia's inference has them.
function result_types(r::Recipe, types)
    declared = Type[RK.valtype(v) for v in r.outputs]
    all(isconcretetype, declared) && return declared, false
    T = Base.promote_op(r.op, types...)
    length(declared) == 1 && isconcretetype(T) && return Type[T], false
    T isa DataType && T <: Tuple && isconcretetype(T) && fieldcount(T) == length(declared) &&
        return Type[fieldtypes(T)...], false
    # Of a plate, inference may give only `Vector`: its cell says the element type.
    if length(declared) == 1 && recipe_kind(r) === :plate && T isa UnionAll && T <: Array
        cell, axes = Base.promote_op(r.op.kernel, body_types(r, types)...), Base.unwrap_unionall(T).parameters[2]
        isconcretetype(cell) && axes isa Int && return Type[Array{cell,axes}], false
    end
    guesses = map(stand_in, declared)
    Type[first(g) for g in guesses], any(last, guesses)
end

# The types a plate's or a scan's body takes its inputs by. The operation's second
# parameter lists the arguments that the body gets whole; a scan's first one is
# the state it carries, and its history comes last.
function body_types(r::Recipe, types)
    whole = typeof(r.op).parameters[2]
    keeps(k) = k in whole || !RKD.is_array(types[k]) ||
        recipe_kind(r) === :scan && (k == 1 || k == length(types) && typeof(r.op).parameters[4])
    Type[keeps(k) ? types[k] : eltype(types[k]) for k in eachindex(types)]
end

# The names that a step reads and could give a gradient to. A check that a value waits
# for gets none.
read_by(s::RKD.Statement) = s.f === RKD.after ? s.args[1:1] : s.args
read_by(s::RKD.Choice) = Any[x for block in (s.yes, s.no) for x in Any[block.results; reduce(vcat, map(read_by, block.steps); init = Any[])]]
read_by(s::RKD.Known) = Any[x for (x, d) in zip(s.args, s.partials) if d !== nothing]
read_by(_) = Any[]

function obstacles(p::Plan, active::Vector{Bool}, types::Vector{Type}, place = "", guessed = false)
    found = Obstacle[]
    note(message) = push!(found, Obstacle(place, cause(message), message, guessed))
    note(e::Exception) = note(e isa GradientError ? e.message : COULD_NOT_FOLLOW * first(sprint(showerror, e), 200))
    mods = unique!(Module[s.module_ for s in map(RKD.recipe_statement, p.recipes) if s !== nothing])
    b = RKD.Builder(length(mods) == 1 ? only(mods) : RKD)
    values = Dict{Any,Any}()
    reached = Set{Symbol}()
    # What a cell of a plate reads of an array has the array's name.
    reach!(names) = foreach(x -> RKD.is_active(b, x) && push!(reached, x isa Symbol ? x : x.name), names)
    # A factorization carries the gradient too, once somebody writes its reverse.
    follow!(n, T, flows) = flows && !RKD.is_discrete(T) && push!(b.active, n)
    for (v, flows, T) in zip(p.have, active, types)
        n = values[canon_id(p.graph, v.id)] = RKD.fresh!(b, v.name)
        b.types[n] = T
        follow!(n, T, flows)
    end
    for r in p.recipes
        inputs = Any[values[canon_id(p.graph, v.id)] for v in r.inputs]
        flows = Bool[RKD.is_active(b, a) for a in inputs]
        before = length(b.steps)
        try
            RKD.recipe!(b, p, values, r)
            continue
        catch e
            note(e)
        end
        # Behind a refusal nobody knows what the gradient would reach, so all of it counts.
        reach!(inputs)
        foreach(s -> s isa RKD.Statement && s.f === RKD.after || reach!(RKD.results_of(s)), b.steps[before+1:end])
        input_types = Type[RKD.atom_type(b, a) for a in inputs]
        output_types, guess = result_types(r, input_types)
        guess |= any(flows) && any(T -> !RKD.carries(T) && !RKD.is_discrete(T), output_types)
        if recipe_kind(r) !== :ordinary
            kind = recipe_kind(r)
            body = kind === :plate ? plate_body(r) : scan_body(r)
            matched = length(body.have) == length(inputs)
            matched || (UNMATCHED[] += 1)
            inner = matched ? copy(flows) : fill(true, length(body.have))
            kind === :scan && any(flows) && (inner[1] = true)
            inner_types = matched ? body_types(r, input_types) : Type[first(stand_in(RK.valtype(v))) for v in body.have]
            append!(found, obstacles(body, inner, inner_types,
                isempty(place) ? string(kind) : string(place, "/", kind), guessed || !matched))
        end
        guessed |= guess
        for (v, T) in zip(r.outputs, output_types)
            n = values[canon_id(p.graph, v.id)] = RKD.fresh!(b, v.name)
            b.types[n] = T
            follow!(n, T, any(flows))
        end
    end
    # Each step on its own, backwards, if the gradient reaches it. A value with known
    # derivatives hands it on past the steps that made the value.
    reach!(Any[values[canon_id(p.graph, v.id)] for v in p.want])
    b.forward = false
    for s in reverse(b.steps)
        s isa RKD.Known && s.name in reached && (delete!(reached, s.name); reach!(read_by(s)))
        s isa Union{RKD.Statement,RKD.Choice} && any(in(reached), RKD.results_of(s)) || continue
        w = RKD.Sweep(b)
        seeds = map(collect(RKD.results_of(s))) do n
            c = RKD.fresh!(b, :seed)
            b.types[c] = b.types[n]
            n => c
        end
        try
            if s isa RKD.Choice
                foreach(((n, c),) -> n in reached && RKD.give!(w, n, c), seeds)
                RKD.hand_back!(w, s)
            else
                RKD.hand_back!(w, s, last(only(seeds)))
            end
            reach!(keys(w.whole)); reach!(keys(w.entries))
        catch e
            note(e)
            reach!(read_by(s))
        end
    end
    found
end

function obstacles(m::Model)
    p = plan(m.kernel; want = (m.want,))
    names = collect(m.kernel.have_names)
    given = [haskey(m.types, n) ? (m.types[n], false) : stand_in(RK.valtype(v)) for (n, v) in zip(names, p.have)]
    obstacles(p, Bool[n in m.active for n in names], Type[first(g) for g in given], "", any(last, given))
end

# --- the census ----------------------------------------------------------------------------

function outcome(m::Model)
    m.want === Symbol("") && return "not examined", "several results, none of them a density by name: " * join(m.kernel.want_names, ", ")
    isempty(m.active) && return "not examined", "no input is a floating-point number or array by its declared type"
    try
        gradient_kernel(m.kernel; active = m.active, want = m.want, types = m.types)
        "accepted", ""
    catch e
        e isa GradientError || return "crashed", first(sprint(showerror, e), 300)
        # What this script got wrong in the call says nothing about the reverse mode.
        startswith(cause(e.message), "census call") ? "not examined" : "refused", e.message
    end
end

const NOT_FURTHER = "the census could not look further"
function all_obstacles(m::Model)
    try
        obstacles(m)
    catch e
        [Obstacle("", NOT_FURTHER, first(sprint(showerror, e), 300), true)]
    end
end

# How far the list of obstacles can be trusted. It must be empty for a kernel that
# is taken, and must hold the first refusal of one that is not.
function report_trust(io, rows)
    refused, accepted = filter(r -> r.result == "refused", rows), filter(r -> r.result == "accepted", rows)
    faults = [(r.name, o.message) for r in rows for o in r.found if o.cause == NOT_FURTHER]
    invented = filter(r -> !isempty(r.found), accepted)
    missed = filter(r -> !any(o -> o.cause == r.first, r.found), refused)
    println(io, "control of the list of obstacles")
    println(io, lpad(UNMATCHED[], 5), "  plate or scan bodies whose inputs could not be matched, so that their types are guessed")
    println(io, lpad(length(faults), 5), "  models whose obstacles could not be listed")
    foreach(((k, n),) -> println(io, lpad(n, 9), "  ", k), count_by(last, faults))
    println(io, lpad(length(invented), 5), " of ", length(accepted), " accepted models with an obstacle that is not there")
    foreach(r -> println(io, "         ", r.name, ": ", r.structure), invented)
    println(io, lpad(length(missed), 5), " of ", length(refused), " refused models whose first refusal is not in the list")
    foreach(r -> println(io, "         ", r.name, ": ", r.first), missed)
    # Where the dotted spelling is taken, a plate's body has nothing that is refused.
    for r in refused
        endswith(r.name, " (rows)") || continue
        any(a -> a.name == replace(r.name, "(rows)" => "(arrays)"), accepted) || continue
        inside = filter(o -> !isempty(o.place), r.found)
        println(io, "         ", r.name, ", taken as arrays: ", isempty(inside) ? "nothing refused in its body" :
            join(unique(o.cause for o in inside), "; "))
    end
    !isempty(refused) && length(faults) >= length(refused) &&
        error("the census listed the obstacles of no model: ", last(first(faults)))
end

# What makes two models the same for the reverse mode: the same obstacles in the
# same places, whatever the number of predictors.
structure(found) = join(sort!(unique(string(o.place, ":", o.cause) for o in found)), " | ")

count_by(f, xs) = (d = Dict{String,Int}(); foreach(x -> (k = f(x); d[k] = get(d, k, 0) + 1), xs);
    sort!(collect(d); by = p -> (-p.second, p.first)))

function census(models, not_built; io = stdout)
    UNMATCHED[] = 0
    foreach(((k, v),) -> println(io, k, ": ", v), examined())
    chosen = filter(m -> !isempty(m.active) && !(only(m.active) in USUAL_NAMES), models)
    isempty(chosen) || println(io, "active input chosen by its type: ", join((string(m.name, " ", only(m.active)) for m in chosen), ", "))
    rows = map(models) do m
        result, message = Base.invokelatest(outcome, m)
        found = result == "not examined" ? Obstacle[] : Base.invokelatest(all_obstacles, m)
        (; m.group, m.name, result, first = result == "refused" ? cause(message) : message, message, found,
           structure = isempty(found) ? result : structure(found))
    end
    report_trust(io, rows)
    for group in unique(r.group for r in rows)
        mine = filter(r -> r.group == group, rows)
        println(io, "\n== ", group, ": ", length(mine), " models, ", length(unique(r.structure for r in mine)), " distinct sets of obstacles")
        foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(r -> r.result, mine))
        left_out = filter(r -> r.result == "not examined", mine)
        foreach(r -> println(io, "         not examined: ", r.name, ": ", r.message), left_out)
        refused = filter(r -> r.result in ("refused", "crashed"), mine)
        isempty(refused) && continue
        println(io, "  first refusal:")
        foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(r -> r.first, refused))
        println(io, "  models with this obstacle anywhere (the place, then the cause):")
        each = [(r.name, string(isempty(o.place) ? "kernel" : o.place, ": ", o.cause)) for r in refused for o in r.found]
        foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(last, unique(each)))
        println(io, "  models in which no other obstacle was found (at most these would be taken if only this were done):")
        kinds(r) = unique(isempty(o.place) ? o.cause : "in a body: " * o.cause for o in r.found)
        single = filter(r -> length(kinds(r)) == 1 && !any(o -> o.guessed, r.found), refused)
        foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(r -> only(kinds(r)), single))
    end
    isempty(not_built) || println(io, "\n== could not be built: ", length(not_built))
    foreach(((n, why),) -> println(io, "       ", n, ": ", why), not_built)
    rows
end

examined() = ["reactivekernels" => version_of(ReactiveKernels), "derivatives" => version_of(ReactiveKernelsDerivatives),
    "examples" => examples_commit(), "script" => commit_at(@__DIR__), "julia" => string(VERSION)]
function write_rows(path, rows, not_built)
    clean(x) = replace(string(x), r"[\t\n]+" => " ")
    open(path, "w") do io
        foreach(((k, v),) -> println(io, "# ", k, ": ", v), examined())
        println(io, "group\tmodel\toutcome\tfirst_cause\tall_obstacles\tmessage")
        for r in sort(rows; by = r -> (r.group, r.name))
            println(io, join(clean.((r.group, r.name, r.result, r.first, r.structure, r.message)), '\t'))
        end
        foreach(((n, why),) -> println(io, join(clean.(("not built", n, "not built", "", "", why)), '\t')), not_built)
    end
end

"For each plate of each model: \"rule\" where the core generates its reverse, else why not."
function core_plates(models; io = stdout, path = nothing)
    lines = NTuple{3,String}[]
    for m in models
        any(r -> recipe_kind(r) === :plate, plan(m.kernel; want = (m.want,)).recipes) || continue
        said = try
            kernel = prepare(m.kernel; have = Tuple(m.kernel.have_names), want = m.want)
            plate_reverse_report(kernel, findfirst(==(only(m.active)), m.kernel.have_names))
        catch e
            e isa InterruptException && rethrow()
            [:none => "this script could not prepare it: " * first(sprint(showerror, e), 200)]
        end
        # A plate that is fused away is in no report.
        isempty(said) && (said = [:none => "no plate is left after preparation"])
        append!(lines, [(m.name, string(k), replace(v, r"\s+" => " ")) for (k, v) in said])
    end
    println(io, "\n== plates and the core's generated reverse: ", length(lines), " plates of ", length(unique(first.(lines))), " models")
    foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(last, lines))
    path === nothing || open(path, "w") do file
        foreach(((k, v),) -> println(file, "# ", k, ": ", v), examined())
        println(file, "model\tplate\tcore_reverse")
        foreach(l -> println(file, join(l, '\t')), sort(lines))
    end
    lines
end

if !isempty(ARGS) || abspath(PROGRAM_FILE) == @__FILE__
    models, not_built = Base.invokelatest(example_models)
    rows = census(models, not_built)
    at = findfirst(startswith("--output="), ARGS)
    at === nothing || write_rows(ARGS[at][10:end], rows, not_built)
    at = findfirst(startswith("--plates="), ARGS)
    at === nothing || Base.invokelatest(core_plates, models; path = ARGS[at][10:end])
end
