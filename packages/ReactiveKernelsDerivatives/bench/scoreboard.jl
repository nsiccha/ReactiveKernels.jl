# The generated gradient against Enzyme on the models of `written_models.jl`.
#
#   julia --project=<env> scoreboard.jl --output=<file.toml> [--only=normal,ar1]
#         [--sizes=10,100] [--first=normal,ar1]
#   julia --project=<env> scoreboard.jl --tables=<file.toml>
#
# `<env>` has what `Project.toml` in this directory lists.
#
# With both Enzymes, as `benchmark/ENZYME_VARIANTS.md` asks:
#
#   RK_ENZYME_DOGFOOD_REVISION=<sha> julia benchmark/enzyme_variants.jl \
#       --project=packages/ReactiveKernelsDerivatives/bench \
#       packages/ReactiveKernelsDerivatives/bench/scoreboard.jl --output=<file.toml>
#
# That runner keeps only the TOML files; `--tables` writes the two tables from one.
#
# It writes three files, anew after every model: `<file>.toml` with everything, `<file>.stable.tsv` with
# what does not depend on the machine (taken or refused and why, agreement, bytes
# per call), to be compared between two commits with `diff`, and
# `<file>.times.tsv` with the times.
#
# Rules of the comparison:
# - Every way to take a gradient runs without allocation where it can: a prepared
#   kernel that owns its memory, and for Enzyme a gradient array that is reused.
#   Where that cannot be prepared, the allocating way is taken and its bytes shown.
# - One model has several spellings. The fastest spelling counts, for Enzyme and
#   for the generated gradient. Spellings that differ in value or gradient would
#   be different functions, so such a model gets no ratio. Nor does a generated
#   gradient that is not right.
# - All ways are timed in turn, round after round, and the best round counts:
#   whatever else the machine does only adds time.
# - Plain reverse mode for Enzyme. If it fails on a model, that is its result.
#   A spelling with a plate is also prepared with the core's own reverse for
#   plates, in both its settings (`with_plate_reverse`), which is off by default
#   and so has columns of its own. The fastest way that is right counts; one that
#   is wrong is shown as wrong and not timed.
# - A generated gradient that allocates counts with its mean over all rounds, as
#   the garbage collector almost never runs in the best one. Enzyme always counts
#   with its best round.
# - The differences are wrong by more than 1e-6 where the density has a kink in its
#   second derivative within a step, as `robust` can have at many points.
# - `--first` measures the time to the first gradient, each in a process of its
#   own in which the tools are compiled (by another model) and this model is not.

using LinearAlgebra: BLAS
BLAS.set_num_threads(1)
using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions
using DifferentiationInterface: AutoEnzyme
import Enzyme, TOML
using Printf

include("written_models.jl")
include("causes.jl")
include("versions.jl")

const REVERSE = AutoEnzyme(; mode = Enzyme.Reverse)
@kernel warm_up(q::V, y::V) = begin
    lp::Float64 = -sum(abs2, y .- q[1]) / 2 - q[2]^2
end

# --- the ways ---------------------------------------------------------------------------

struct InPlace{P,G}
    prepared::P
    gradient::G
end
(f::InPlace)(args...) = ad_value_and_gradient!(f.prepared, f.gradient, args...)

# Each way without allocation first, then with it.
density(kernel, args) = (() -> prepare_nonallocating(kernel, args...; want = :lp), () -> prepare(kernel; want = :lp))
# The density is prepared under the same setting as its gradient, as the core asks.
const PLATE_REVERSE = Dict{String,Union{Bool,Symbol}}("enzyme" => false, "enzyme_plates" => true, "enzyme_vector" => :vector)
const ENZYME_WAYS = ("enzyme", "enzyme_plates", "enzyme_vector")
enzyme_ways(kernel) = any(r -> recipe_kind(r) === :plate, plan(kernel; want = (:lp,)).recipes) ?
    collect(ENZYME_WAYS) : ["enzyme"]
enzyme(kernel, args, way = "enzyme") = map(density(kernel, args)) do prepared
    () -> with_plate_reverse(PLATE_REVERSE[way]) do
        InPlace(prepare_ad(prepared(), REVERSE, args...; active = :q), similar(args[1]))
    end
end
function generated(kernel, args)
    gradient = gradient_kernel(kernel; active = :q, want = :lp)
    (() -> prepare_nonallocating(gradient, args...), () -> prepare(gradient))
end
"""
The first of these that can be made and called: the callable, what it returned,
and why the one before it failed (empty if none did).
"""
function first_that_works(makes, args, call)
    before = ""
    for make in makes
        done = result_of(() -> (f = Base.invokelatest(make); (f, call(f, args))))
        done isa Exception || return done..., before
        isempty(before) || error(before, "; and with allocation: ", short(done))
        before = short(done)
    end
end

# The value and a copy of the gradient: both ways write into memory they use again.
outcome_of(f, args) = (r = Base.invokelatest(f, args...); (r[1], copy(r[2])))
used(r::Tuple) = @inbounds r[1] + r[2][1]
used(r::Number) = r

# --- is it right --------------------------------------------------------------------------

"""
The largest difference of one entry, measured against that entry, and where it is.
An entry that is small beside the largest one comes out of a difference of large
numbers, so no entry counts as smaller than a thousandth of the largest.
"""
function largest_error(got, reference)
    length(got) == length(reference) || return Inf, 0
    all(isfinite, got) == all(isfinite, reference) || return Inf, something(findfirst(!isfinite, got), 0)
    least = 1e-3 * maximum(abs, reference; init = 0.0)
    errors = [a == b ? 0.0 : abs(a - b) / max(abs(b), least) for (a, b) in zip(got, reference)]
    isempty(errors) ? (0.0, 0) : findmax(errors)
end

"Differences of the density at four points per entry; exact up to about 1e-9."
function by_differences(f, args)
    q = args[1]
    at(i, d) = (p = copy(q); p[i] += d; Float64(f(p, args[2:end]...)))
    map(eachindex(q)) do i
        h = 1e-3 * max(1, abs(q[i]))
        (8 * (at(i, h) - at(i, -h)) - (at(i, 2h) - at(i, -2h))) / 12h
    end
end

# --- how fast ---------------------------------------------------------------------------------

const SINK = Ref(0.0)
@noinline function block(f::F, args::A, calls) where {F,A}
    t = time_ns()
    for _ in 1:calls
        SINK[] += used(f(args...))
    end
    (time_ns() - t) / calls
end
bytes(f::F, args::A) where {F,A} = (f(args...); f(args...); @allocated f(args...))
function in_turn(fs, args; seconds = 0.6)
    foreach(f -> block(f, args, 1), fs)
    # The best of several, as one bad estimate would give blocks that are too short.
    calls = [clamp(round(Int, 2e4 / max(minimum(_ -> block(f, args, 3), 1:5), 1.0)), 1, 2000) for f in fs]
    best, total = fill(Inf, length(fs)), zeros(length(fs))
    stop, rounds = time() + seconds, 0
    while rounds < 20 || time() < stop && rounds < 400
        for (i, f) in enumerate(fs)
            t = block(f, args, calls[i])
            best[i] = min(best[i], t)
            total[i] += t
        end
        rounds += 1
        rounds >= 5 && time() > stop + 5 && break
    end
    best, total ./ rounds, calls
end

# --- one model at one size -----------------------------------------------------------------------

short(e) = first(replace(sprint(showerror, e), r"\s+" => " "), 300)
# A failure is a result, but a stop from outside is not.
result_of(f) = try
    f()
catch e
    e isa InterruptException && rethrow()
    e
end

# The value may come out of a sum of `n` terms that cancel.
same_value(a, b, n) = isequal(a, b) || abs(a - b) <= 1e-12 * max(abs(a), abs(b), n)

function measure(m, n)
    args = (m.q(n), m.data(n)...)
    rows = Dict{String,Dict{String,Any}}()
    ways, fs = Tuple{String,String}[], Any[]
    found = Dict{String,Any}()               # the value and the gradient of each spelling
    for (name, kernel) in pairs(m.spellings)
        spelling = string(name)
        row = rows[spelling] = Dict{String,Any}("density" => "ok", "enzyme" => "not run")
        # Taken or refused does not depend on what follows.
        taken = result_of(() -> gradient_kernel(kernel; active = :q, want = :lp))
        row["generated"] = !(taken isa Exception) ? "accepted" :
            taken isa GradientError ? "refused: " * cause(taken.message) : "crashed: " * short(taken)
        done = result_of(() -> first_that_works(density(kernel, args), args, (f, a) -> Float64(Base.invokelatest(f, a...))))
        done isa Exception && (row["density"] = "failed: " * short(done); continue)
        f, value, why = done
        isempty(why) || (row["density"] = "allocates: " * why)
        push!(ways, (spelling, "density")); push!(fs, f)
        slopes = result_of(() -> Base.invokelatest(by_differences, f, args))
        slopes isa Exception && (row["differences"] = "failed: " * short(slopes); slopes = nothing)
        slopes === nothing || (found[spelling] = (value, slopes, 1e-6))
        # What the other gradients are compared with: the first of Enzyme's that is right, plain Enzyme if it is.
        reference = nothing
        for way in [enzyme_ways(kernel); row["generated"] == "accepted" ? ["generated"] : []]
            got = result_of() do
                first_that_works(way == "generated" ? generated(kernel, args) : enzyme(kernel, args, way), args, outcome_of)
            end
            if got isa Exception
                row[way] = (way == "generated" ? "taken, but fails when it runs: " : "failed: ") * short(got)
                continue
            end
            g, (v, slope), why = got
            way == "generated" || (row[way] = "ok")
            isempty(why) || (row[way * "_without_allocation"] = "failed: " * why)
            row[way * "_same_value"] = same_value(v, value, n)
            slopes === nothing || ((row[way * "_error_to_differences"], _) = largest_error(slope, slopes))
            reference === nothing || ((row[way * "_error_to_enzyme"], row[way * "_error_at_entry"]) = largest_error(slope, reference))
            # Only a gradient that is not wrong is timed.
            startswith(verdict(row, way), "WRONG") || (push!(ways, (spelling, way)); push!(fs, g))
            if way != "generated" && reference === nothing && is_right(row, way)
                reference = slope
                found[spelling] = (value, slope, 1e-10)
            end
        end
    end
    # Is it one function in all spellings?
    if !isempty(found)
        first_one = first(string(s) for s in keys(m.spellings) if haskey(found, string(s)))
        value, slope, exact = found[first_one]
        for (spelling, (v, g, e)) in found
            rows[spelling]["same_as_other_spellings"] =
                same_value(v, value, n) && first(largest_error(g, slope)) <= max(e, exact)
        end
    end
    isempty(fs) && return rows
    best, mean, calls = Base.invokelatest(in_turn, fs, args)
    for ((spelling, way), f, ns, all_rounds, n_calls) in zip(ways, fs, best, mean, calls)
        rows[spelling][way * "_ns"] = round(ns; sigdigits = 4)
        rows[spelling][way * "_calls_per_block"] = n_calls
        b = rows[spelling][way * "_bytes"] = Base.invokelatest(bytes, f, args)
        # The garbage collector almost never runs in the best round.
        b == 0 || (rows[spelling][way * "_mean_ns"] = round(all_rounds; sigdigits = 4))
    end
    rows
end

"What the checks say about one way to take the gradient of one spelling."
function verdict(row, way)
    get(row, way, "-") in ("ok", "accepted") || return "-"
    haskey(row, way * "_same_value") || return "not checked"
    row[way * "_same_value"] || return "WRONG VALUE"
    by_differences = haskey(row, way * "_error_to_differences") ? row[way * "_error_to_differences"] <= 1e-6 : nothing
    by_enzyme = haskey(row, way * "_error_to_enzyme") ? row[way * "_error_to_enzyme"] <= 1e-10 : nothing
    by_enzyme === nothing && by_differences === nothing && return "not checked"
    by_enzyme === nothing && return by_differences ? "right by differences" : "WRONG by differences"
    by_differences === nothing && return by_enzyme ? "right by Enzyme, no differences" : "WRONG"
    by_enzyme && by_differences ? "right" : by_enzyme ? "agrees with Enzyme, off from differences" :
        by_differences ? "off from Enzyme, right by differences" : "WRONG"
end
is_right(row, way) = verdict(row, way) in ("right", "right by differences", "right by Enzyme, no differences",
    "off from Enzyme, right by differences")

# --- output ------------------------------------------------------------------------------------------

header() = Dict{String,Any}(
    "reactivekernels" => version_of(ReactiveKernels), "derivatives" => version_of(ReactiveKernelsDerivatives),
    "enzyme" => version_of(Enzyme), "script" => commit_at(@__DIR__),
    "julia" => string(VERSION), "host" => gethostname(), "cpu" => Sys.cpu_info()[1].model,
    "blas" => "one thread", "load_at_start" => collect(Sys.loadavg()))

points_of(key) = parse(Int, key[length("points_")+1:end])
function write_tables(stem, head, results)
    lines = sort!([(m, s, points_of(k)) for (m, by_size) in results for (k, rows) in by_size for s in keys(rows)])
    row(m, s, n) = results[m]["points_$n"][s]
    top = ["# " * k * ": " * string(head[k]) for k in ("reactivekernels", "derivatives", "enzyme", "script", "julia") if haskey(head, k)]
    open(stem * ".stable.tsv", "w") do io
        foreach(l -> println(io, l), top)
        println(io, "model\tspelling\tpoints\tgenerated\tgradient\tgenerated_bytes\t", join((string(w, "\t", w, "_gradient\t", w, "_bytes") for w in ENZYME_WAYS), '\t'), "\tsame_as_other_spellings\tdensity")
        for (m, s, n) in lines
            r = row(m, s, n)
            println(io, join((m, s, n, r["generated"], verdict(r, "generated"), get(r, "generated_bytes", "-"),
                Iterators.flatten((get(r, w, "-"), verdict(r, w), get(r, w * "_bytes", "-")) for w in ENZYME_WAYS)..., get(r, "same_as_other_spellings", "-"), r["density"]), '\t'))
        end
    end
    open(stem * ".times.tsv", "w") do io
        foreach(l -> println(io, l), [top; "# host: $(head["host"]), $(head["cpu"])"; "# ns per call, best round, and the mean where a call allocates; load $(head["load_at_start"])"])
        println(io, "model\tspelling\tpoints\tdensity_ns\tenzyme_ns\tenzyme_plates_ns\tenzyme_vector_ns\tgenerated_ns\tenzyme_mean_ns\tgenerated_mean_ns")
        for (m, s, n) in lines
            r = row(m, s, n)
            println(io, join((m, s, n, (get(r, k, "-") for k in
                ("density_ns", "enzyme_ns", "enzyme_plates_ns", "enzyme_vector_ns", "generated_ns", "enzyme_mean_ns", "generated_mean_ns"))...), '\t'))
        end
    end
end
function write_files(output, head, results, seconds)
    mkpath(dirname(abspath(output)))
    open(io -> TOML.print(io, Dict("header" => head, "results" => results, "first_gradient" => seconds); sorted = true), output, "w")
    write_tables(splitext(output)[1], head, results)
end

const WAY_NAMES = Dict("enzyme" => "", "enzyme_plates" => " with plate reverse", "enzyme_vector" => " with vector plate reverse", "generated" => "")
"The fastest of these ways over all spellings, of those that are right: its time, name and bytes per call, or `nothing`."
function fastest(rows, ways)
    time(r, w) = w == "generated" ? get(r, w * "_mean_ns", r[w * "_ns"]) : r[w * "_ns"]
    timed = [(time(r, w), s * WAY_NAMES[w], r[w * "_bytes"]) for (s, r) in rows for w in ways if haskey(r, w * "_ns") && is_right(r, w)]
    isempty(timed) ? nothing : minimum(timed)
end
function print_summary(results, order)
    println("\nmodel              points  Enzyme's best                                generated's best               ratio  gradient, and spellings not taken")
    for (m, n) in order
        rows = results[m]["points_$n"]
        e, g = fastest(rows, ENZYME_WAYS), fastest(rows, ("generated",))
        cell(x) = x === nothing ? "-" : string(@sprintf("%.4g ns, %s", x[1], x[2]), x[3] == 0 ? "" : ", $(x[3]) B")
        one = all(get(r, "same_as_other_spellings", true) for r in values(rows))
        notes = unique(sort!([verdict(r, "generated") for r in values(rows) if verdict(r, "generated") != "-"]))
        one || pushfirst!(notes, "SPELLINGS DIFFER")
        for (s, r) in sort!(collect(rows); by = first)
            startswith(r["density"], "failed") && push!(notes, string(s, " density ", r["density"]))
            r["generated"] == "accepted" || push!(notes, string(s, " ", r["generated"]))
            for w in ENZYME_WAYS
                startswith(get(r, w, "-"), "failed") && push!(notes, string(s, " Enzyme", WAY_NAMES[w], " failed"))
                is_right(r, w) || verdict(r, w) == "-" || push!(notes, string(s, " Enzyme", WAY_NAMES[w], ": ", verdict(r, w)))
            end
        end
        println(rpad(m, 19), rpad(n, 8), rpad(cell(e), 45), rpad(cell(g), 31),
            rpad(e === nothing || g === nothing || !one ? "-" : @sprintf("%.2f", g[1] / e[1]), 7), join(notes, "; "))
    end
end

# --- the time to the first gradient ---------------------------------------------------------------------

function first_gradient(name, spelling, way)
    make(kernel, args) = way == "generated" ? generated(kernel, args) : enzyme(kernel, args, way)
    gradient(kernel, args) = first_that_works(make(kernel, args), args, outcome_of)
    small = ([0.3, -0.2], toy(3, 0.7))
    gradient(warm_up, small)
    m = only(filter(m -> m.name == name, WRITTEN))
    kernel, args = m.spellings[Symbol(spelling)], (m.q(10), m.data(10)...)
    @elapsed gradient(kernel, args)
end
function first_gradients(names)
    found = Dict{String,Any}()
    for m in WRITTEN, spelling in keys(m.spellings), way in [enzyme_ways(m.spellings[spelling]); "generated"]
        m.name in names || continue
        command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(@__FILE__) --first-of=$(m.name),$spelling,$way`
        out, err = IOBuffer(), IOBuffer()
        child = run(pipeline(ignorestatus(command); stdout = out, stderr = err))
        entry = get!(Dict{String,Any}, get!(Dict{String,Any}, found, m.name), string(spelling))
        printed = split(String(take!(out)), '\n'; keepempty = false)
        said = success(child) && !isempty(printed) ? tryparse(Float64, last(printed)) : nothing
        if said === nothing
            why = filter(l -> occursin("Error", l), split(String(take!(err)), '\n'))
            entry[way * "_first"] = "failed with exit code $(child.exitcode): " * (isempty(why) ? "" : String(first(why)))
        else
            entry[way * "_first_seconds"] = said
        end
        println(rpad(m.name, 19), rpad(spelling, 14), rpad(way, 15), said === nothing ? entry[way * "_first"] :
            @sprintf("%.2f s to the first gradient", said))
    end
    found
end

# --- main ---------------------------------------------------------------------------------------------------

option(name) = (at = findfirst(startswith("--$name="), ARGS); at === nothing ? nothing : String(split(ARGS[at], '='; limit = 2)[2]))
list(name) = (x = option(name); x === nothing ? String[] : String.(split(x, ',')))

function scoreboard(; output = nothing, only_models = String[], sizes = Int[], first_of = String[])
    head = header()
    results, order, seconds = Dict{String,Any}(), Tuple{String,Int}[], Dict{String,Any}()
    measure((; q = n -> [0.3, -0.2], data = n -> (toy(n, 0.7),), spellings = (arrays = warm_up,)), 3)
    for m in WRITTEN, n in m.sizes
        (isempty(only_models) || m.name in only_models) && (isempty(sizes) || n in sizes) || continue
        rows = result_of(() -> measure(m, n))
        if rows isa Exception
            println(stderr, m.name, " at ", n, ": THIS SCRIPT FAILED: ", short(rows))
            get!(Dict{String,Any}, head, "failures_of_this_script")["$(m.name) at $n"] = short(rows)
            continue
        end
        get!(Dict{String,Any}, results, m.name)["points_$n"] = rows
        push!(order, (m.name, n))
        println(stderr, m.name, " at ", n, ": ", join((string(s, " ", r["generated"], ", ", verdict(r, "generated"), join((string(", Enzyme", WAY_NAMES[w], " ", verdict(r, w)) for w in ENZYME_WAYS[2:3] if haskey(r, w)))) for (s, r) in rows), "; "))
        output === nothing || write_files(output, head, results, seconds)
    end
    head["load_at_end"] = collect(Sys.loadavg())
    foreach(k -> println(k, ": ", head[k]), sort!(collect(keys(head))))
    print_summary(results, order)
    output === nothing || write_files(output, head, results, seconds)
    merge!(seconds, first_gradients(first_of))
    output === nothing || write_files(output, head, results, seconds)
    results
end

if abspath(PROGRAM_FILE) == @__FILE__
    if option("first-of") !== nothing
        println(first_gradient(list("first-of")...))
    elseif option("tables") !== nothing
        read_back = TOML.parsefile(option("tables"))
        write_tables(splitext(option("tables"))[1], read_back["header"], read_back["results"])
    else
        scoreboard(; output = option("output"), only_models = list("only"), sizes = parse.(Int, list("sizes")), first_of = list("first"))
    end
end
