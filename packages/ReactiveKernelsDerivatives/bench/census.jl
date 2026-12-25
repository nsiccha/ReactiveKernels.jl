# Which kernels `gradient_kernel` takes, and what stands in the way of the rest.
# It computes nothing, times nothing and needs no Enzyme.
#
#   julia --project=<env> census.jl [--output=<file.tsv>]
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

# --- all obstacles of one kernel --------------------------------------------------------

struct Obstacle
    place::String        # "" for the kernel itself, "plate" or "scan" for a body, "plate/plate" …
    cause::String
    message::String
end

# A type that stands for a value whose type is not declared.
stand_in(T::Type) = isconcretetype(T) ? T : T === Any ? Vector{Float64} :
    something(findfirst_type(T), Vector{Float64})
findfirst_type(T) = (for typical in (Float64, Vector{Float64}, Matrix{Float64}); typical <: T && return typical; end; nothing)

function obstacles(p::Plan, active::Vector{Bool}, types::Vector{Type}, place = "")
    found = Obstacle[]
    note(message) = push!(found, Obstacle(place, cause(message), message))
    mods = unique!(Module[s.module_ for s in map(RKD.recipe_statement, p.recipes) if s !== nothing])
    b = RKD.Builder(length(mods) == 1 ? only(mods) : RKD)
    values = Dict{Any,Any}()
    for (v, flows, T) in zip(p.have, active, types)
        n = RKD.fresh!(b, v.name)
        b.types[n] = T
        values[canon_id(p.graph, v.id)] = n
        flows && RKD.carries(T) && push!(b.active, n)
    end
    for r in p.recipes
        inputs = Any[values[canon_id(p.graph, v.id)] for v in r.inputs]
        flows = Bool[RKD.is_active(b, a) for a in inputs]
        try
            RKD.recipe!(b, p, values, r)
            continue
        catch e
            e isa GradientError ? note(e.message) : note("CRASH: " * first(sprint(showerror, e), 200))
        end
        for v in r.outputs
            n = RKD.fresh!(b, v.name)
            T = b.types[n] = stand_in(RK.valtype(v))
            any(flows) && RKD.carries(T) && push!(b.active, n)
            values[canon_id(p.graph, v.id)] = n
        end
        kind = recipe_kind(r)
        kind === :ordinary && continue
        body = kind === :plate ? plate_body(r) : scan_body(r)
        # The body's inputs are the plate's, in order; a scan's begin with the carry.
        matched = length(body.have) == length(inputs)
        inner = Bool[matched ? flows[k] : true for k in eachindex(body.have)]
        kind === :scan && any(flows) && matched && (inner[1] = true)
        inner_types = Type[RK.valtype(v) === Any && matched && RKD.is_array(RKD.atom_type(b, inputs[k])) ?
                eltype(RKD.atom_type(b, inputs[k])) : RK.valtype(v) === Any ? Float64 : stand_in(RK.valtype(v))
            for (k, v) in enumerate(body.have)]
        append!(found, obstacles(body, inner, inner_types, isempty(place) ? string(kind) : string(place, "/", kind)))
    end
    # Each step on its own, backwards.
    b.forward = false
    for s in copy(b.steps)
        s isa RKD.Statement && RKD.is_active(b, s.name) || continue
        w, c = RKD.Sweep(b), RKD.fresh!(b, :seed)
        b.types[c] = b.types[s.name]
        try
            RKD.hand_back!(w, s, c)
        catch e
            e isa GradientError ? note(e.message) : note("CRASH: " * first(sprint(showerror, e), 200))
        end
    end
    found
end

function obstacles(m::Model)
    p = plan(m.kernel; want = (m.want,))
    names = collect(m.kernel.have_names)
    types = Type[haskey(m.types, n) ? m.types[n] : stand_in(RK.valtype(v)) for (n, v) in zip(names, p.have)]
    obstacles(p, Bool[n in m.active for n in names], types)
end

# --- the census ----------------------------------------------------------------------------

function outcome(m::Model)
    try
        gradient_kernel(m.kernel; active = m.active, want = m.want, types = m.types)
        "accepted", ""
    catch e
        e isa GradientError ? ("refused", e.message) : ("crashed", first(sprint(showerror, e), 300))
    end
end

const NOT_FURTHER = "the census could not look further"
function all_obstacles(m::Model)
    try
        obstacles(m)
    catch e
        [Obstacle("", NOT_FURTHER, first(sprint(showerror, e), 300))]
    end
end

# A fault of the census itself must not pass for a result.
function report_faults(io, rows)
    faults = [(r.name, o.message) for r in rows for o in r.found if o.cause == NOT_FURTHER]
    looked = count(r -> r.result != "accepted", rows)
    println(io, "models whose obstacles could not be listed: ", length(faults), " of ", looked)
    foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(last, faults))
    looked > 0 && length(faults) == looked && error("the census listed the obstacles of no model: ", last(first(faults)))
end

# What makes two models the same for the reverse mode: the same obstacles in the
# same places, whatever the number of predictors.
structure(found) = join(sort!(unique(string(o.place, ":", o.cause) for o in found)), " | ")

count_by(f, xs) = (d = Dict{String,Int}(); foreach(x -> (k = f(x); d[k] = get(d, k, 0) + 1), xs);
    sort!(collect(d); by = p -> (-p.second, p.first)))

function census(models, not_built; io = stdout)
    rows = map(models) do m
        result, message = Base.invokelatest(outcome, m)
        found = result == "accepted" ? Obstacle[] : Base.invokelatest(all_obstacles, m)
        (; m.group, m.name, result, first = result == "refused" ? cause(message) : message, message, found,
           structure = result == "accepted" ? "accepted" : structure(found))
    end
    report_faults(io, rows)
    for group in unique(r.group for r in rows)
        mine = filter(r -> r.group == group, rows)
        println(io, "\n== ", group, ": ", length(mine), " models, ", length(unique(r.structure for r in mine)), " distinct sets of obstacles")
        foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(r -> r.result, mine))
        refused = filter(r -> r.result != "accepted", mine)
        isempty(refused) && continue
        println(io, "  first refusal:")
        foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(r -> r.first, refused))
        println(io, "  models with this obstacle anywhere (the place, then the cause):")
        each = [(r.name, string(isempty(o.place) ? "kernel" : o.place, ": ", o.cause)) for r in refused for o in r.found]
        foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(last, unique(each)))
        println(io, "  models that would be taken if only this were done:")
        kinds(r) = unique(isempty(o.place) ? o.cause : "in a body: " * o.cause for o in r.found)
        single = filter(r -> length(kinds(r)) == 1, refused)
        foreach(((k, n),) -> println(io, lpad(n, 5), "  ", k), count_by(r -> only(kinds(r)), single))
    end
    isempty(not_built) || println(io, "\n== could not be built: ", length(not_built))
    foreach(((n, why),) -> println(io, "       ", n, ": ", why), not_built)
    rows
end

function write_rows(path, rows, not_built)
    clean(x) = replace(string(x), r"[\t\n]+" => " ")
    open(path, "w") do io
        println(io, "group\tmodel\toutcome\tfirst_cause\tall_obstacles\tmessage")
        for r in sort(rows; by = r -> (r.group, r.name))
            println(io, join(clean.((r.group, r.name, r.result, r.first, r.structure, r.message)), '\t'))
        end
        foreach(((n, why),) -> println(io, join(clean.(("not built", n, "not built", "", "", why)), '\t')), not_built)
    end
end

if !isempty(ARGS) || abspath(PROGRAM_FILE) == @__FILE__
    models, not_built = Base.invokelatest(example_models)
    rows = census(models, not_built)
    at = findfirst(startswith("--output="), ARGS)
    at === nothing || write_rows(ARGS[at][10:end], rows, not_built)
end
