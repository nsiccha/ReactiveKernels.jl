# The generated gradient against Enzyme on the models of `written_models.jl`.
#
#   julia --project=<env> scoreboard.jl --output=<file.toml> [--only=normal,ar1]
#         [--sizes=10,100] [--repeat=3] [--first=normal,ar1]
#   julia --project=<env> scoreboard.jl --tables=<file.toml>
#   julia --project=<env> scoreboard.jl --claims=<registered.toml>,<dogfood.toml>
#         [--dogfood=<sha>] [--shown=<other.toml>] [--output=<file.tsv>]
#
# `<env>` has what `Project.toml` in this directory lists.
#
# With both Enzymes, as `benchmark/ENZYME_VARIANTS.md` asks:
#
#   RK_ENZYME_DOGFOOD_REVISION=<sha> julia benchmark/enzyme_variants.jl \
#       --project=packages/ReactiveKernelsDerivatives/bench \
#       packages/ReactiveKernelsDerivatives/bench/scoreboard.jl --output=<file.toml>
#
# That runner keeps only the TOML files; `--tables` writes the tables from one, and
# `--claims` says from both on which models the generated gradient is ahead of Enzyme:
# where it is ahead in at least three runs with each version. A file under `--shown`
# only adds its columns. `--dogfood` names the revision that the claim is about, and
# another one is refused. If a gradient is not right, the command ends with an error.
#
# It writes four files, anew after every model:
# - `<file>.toml` with everything;
# - `<file>.stable.tsv` with what does not depend on the machine (taken or refused
#   and why, agreement, bytes per call), to be compared between two commits with `diff`;
# - `<file>.ratios.tsv` with the ratio of the generated gradient's time to
#   Enzyme's for every model and size: median, lowest and highest of the runs;
# - `<file>.times.tsv` with the times.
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
# - On a busy machine the ratio of two such times still moves between runs, so
#   `--repeat=3` measures the whole table three times, each time prepared anew. A
#   model is "ahead" or "behind" only if it is in every run. One run is for
#   work in progress.
# - Plain reverse mode for Enzyme. If it fails on a model, that is its result.
#   A spelling with a plate is also prepared with the core's own reverse for
#   plates, in both its settings (`with_plate_reverse`), which is off by default
#   and so has columns of its own. The core may say "rule" for a plate and still
#   leave the rule out of the finished gradient; the TOML file has the number of
#   rules that are in it. Without a rule, the setting `:vector` is plain Enzyme, so
#   it is shown as "no rule" and not timed again. The setting `true` still prepares
#   the density differently, so it stays a way of its own.
# - The fastest way that is right counts; one that is wrong is shown and not timed.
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
using Statistics: median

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
# How many generated plate rules a finished gradient contains, wherever they are stored.
function rules_in(x, seen = Base.IdSet{Any}())
    (x in seen || x isa Union{Module,Type,Symbol,Number,String,Array{<:Number}}) && return 0
    push!(seen, x)
    x isa Union{ReactiveKernels._PlateSumRule,ReactiveKernels._PlateSumRuleOnePass} && return 1
    x isa Vector && return sum(i -> isassigned(x, i) ? rules_in(x[i], seen) : 0, eachindex(x); init = 0)
    # The body of a generated function is in none of its fields.
    n = x isa ReactiveKernels.RuntimeGeneratedFunctions.RuntimeGeneratedFunction ?
        rules_in(ReactiveKernels._program_expression(x), seen) : 0
    n + sum(i -> isdefined(x, i) ? rules_in(getfield(x, i), seen) : 0, 1:nfields(x); init = 0)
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
    times = [Float64[] for _ in fs]
    stop, rounds = time() + seconds, 0
    while rounds < 20 || time() < stop && rounds < 400
        for (i, f) in enumerate(fs)
            push!(times[i], block(f, args, calls[i]))
        end
        rounds += 1
        rounds >= 5 && time() > stop + 5 && break
    end
    times, calls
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
            if way in ("enzyme_plates", "enzyme_vector")
                row[way * "_rules"] = rules_in(g.prepared)
                way == "enzyme_vector" && row[way * "_rules"] == 0 && (row[way] = "no rule"; continue)
            end
            isempty(why) || (row[way * "_without_allocation"] = "failed: " * why)
            row[way * "_same_value"], row[way * "_value_difference"] = same_value(v, value, n), Float64(abs(v - value))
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
    times, calls = Base.invokelatest(in_turn, fs, args)
    for ((spelling, way), f, rounds, n_calls) in zip(ways, fs, times, calls)
        rows[spelling][way * "_ns"] = round(minimum(rounds); sigdigits = 4)
        rows[spelling][way * "_median_ns"] = round(median(rounds); sigdigits = 4)
        rows[spelling][way * "_calls_per_block"] = n_calls
        b = rows[spelling][way * "_bytes"] = Base.invokelatest(bytes, f, args)
        # The garbage collector almost never runs in the best round.
        b == 0 || (rows[spelling][way * "_mean_ns"] = round(sum(rounds) / length(rounds); sigdigits = 4))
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
    # A small error against differences alone does not show that a gradient is wrong: they are off at a kink.
    by_enzyme === nothing && return by_differences ? "right by differences" :
        row[way * "_error_to_differences"] <= 1e-3 ? "off from differences" : "WRONG"
    by_differences === nothing && return by_enzyme ? "right by Enzyme, no differences" : "WRONG"
    by_enzyme && by_differences ? "right" : by_enzyme ? "agrees with Enzyme, off from differences" :
        by_differences ? "off from Enzyme, right by differences" : "WRONG"
end
is_right(row, way) = verdict(row, way) in ("right", "right by differences", "right by Enzyme, no differences",
    "off from Enzyme, right by differences")

# --- output ------------------------------------------------------------------------------------------

header() = Dict{String,Any}(
    "reactivekernels" => version_of(ReactiveKernels), "derivatives" => version_of(ReactiveKernelsDerivatives),
    "enzyme" => version_of(Enzyme), "enzyme_library" => native_library(Enzyme), "script" => commit_at(@__DIR__),
    "julia" => string(VERSION), "host" => gethostname(), "cpu" => Sys.cpu_info()[1].model,
    "blas" => "one thread")

points_of(key) = parse(Int, key[length("points_")+1:end])
way_name(row, way) = way == "enzyme_plates" ?
        (get(row, "enzyme_plates_rules", 1) == 0 ? ", plates prepared for the reverse, no rule taken" : " with plate reverse") :
    way == "enzyme_vector" ? " with vector plate reverse" : ""

"The fastest of these ways over all spellings, of those that are right: its time, name and bytes per call, or `nothing`."
function fastest(rows, ways)
    time(r, w) = w == "generated" ? get(r, w * "_mean_ns", r[w * "_ns"]) : r[w * "_ns"]
    timed = [(time(r, w), s * way_name(r, w), r[w * "_bytes"]) for (s, r) in rows for w in ways if haskey(r, w * "_ns") && is_right(r, w)]
    isempty(timed) ? nothing : minimum(timed)
end
one_function(rows) = all(get(r, "same_as_other_spellings", true) for r in values(rows))

"One model at one size over all runs: the fastest ways, the ratios and what they allow to say."
function compared(rows_of_runs)
    each = map(rows_of_runs) do rows
        e, d, g = fastest(rows, ENZYME_WAYS), fastest(rows, ("enzyme",)), fastest(rows, ("generated",))
        ratio(x) = x === nothing || g === nothing || !one_function(rows) ? nothing : g[1] / x[1]
        (; enzyme = e, default = d, generated = g, ratio = ratio(e), to_default = ratio(d))
    end
    ratios = [x.ratio for x in each]
    any(isnothing, ratios) && return (; each, middle = first(each), ratios = Float64[], to_default = nothing, says = "-")
    says = all(<(1), ratios) ? "ahead" : all(>(1), ratios) ? "behind" : "unclear"
    # The times shown are those of the run with the median ratio.
    middle = each[sortperm(ratios)[(length(ratios) + 1) ÷ 2]]
    to_default = any(x -> x.to_default === nothing, each) ? nothing : median([x.to_default for x in each])
    (; each, middle, ratios = Float64.(ratios), to_default, says)
end

"All models and sizes of a file, in the order of `written_models.jl`, with their rows in every run."
function measured(runs)
    names = [m.name for m in WRITTEN]
    keys_of = unique((m, points_of(k)) for r in values(runs) for (m, by_size) in r for k in keys(by_size))
    sort!(keys_of; by = ((m, n),) -> (something(findfirst(==(m), names), length(names) + 1), m, n))
    [(m, n, [runs[r][m]["points_$n"] for r in sort!(collect(keys(runs))) if haskey(runs[r], m) && haskey(runs[r][m], "points_$n")])
     for (m, n) in keys_of]
end

function write_tables(stem, head, runs)
    lines = measured(runs)
    top = ["# " * k * ": " * string(head[k]) for k in ("reactivekernels", "derivatives", "enzyme", "enzyme_library", "script", "julia") if haskey(head, k)]
    machine = [top; ["# " * k * ": " * string(head[k]) for k in sort!(collect(keys(head))) if k in ("host", "cpu") || startswith(k, "load")]]
    write_rows(name, comments, columns, rows) = open(stem * name, "w") do io
        foreach(l -> println(io, l), comments)
        println(io, join(columns, '\t'))
        for r in rows
            length(r) == length(columns) || error("$name: a row of $(length(r)) cells for $(length(columns)) columns")
            println(io, join(r, '\t'))
        end
    end
    # What should not differ between runs is written once, or as `a / b` if it does.
    stable(rows_of_runs, s) = map(unique(map(rows_of_runs) do rows
        r = rows[s]
        Any[r["generated"], verdict(r, "generated"), get(r, "generated_bytes", "-"),
            (x for w in ENZYME_WAYS for x in (get(r, w, "-"), verdict(r, w), get(r, w * "_bytes", "-")))...,
            get(r, "same_as_other_spellings", "-"), r["density"]]
    end) |> all_runs -> zip(all_runs...)) do cell
        join(unique(cell), " / ")
    end
    write_rows(".stable.tsv", top,
        ["model"; "spelling"; "points"; "generated"; "gradient"; "generated_bytes";
         [w * x for w in ENZYME_WAYS for x in ("", "_gradient", "_bytes")]; "same_as_other_spellings"; "density"],
        [Any[m, s, n, stable(rs, s)...] for (m, n, rs) in lines for s in sort!(collect(keys(first(rs))))])
    show_ratio(x) = x === nothing ? "-" : @sprintf("%.3f", x)
    write_rows(".ratios.tsv", machine,
        ["model", "points", "says", "median_ratio", "lowest", "highest", "runs", "enzyme_ns", "enzyme_way", "generated_ns", "generated_way", "median_ratio_to_default_enzyme"],
        [begin
            c = compared(rs)
            part(x, i) = x === nothing ? "-" : x[i]
            r = c.ratios
            Any[m, n, c.says, (isempty(r) ? ("-", "-", "-") : show_ratio.((median(r), minimum(r), maximum(r))))..., length(rs),
                part(c.middle.enzyme, 1), part(c.middle.enzyme, 2), part(c.middle.generated, 1), part(c.middle.generated, 2), show_ratio(c.to_default)]
        end for (m, n, rs) in lines])
    write_rows(".times.tsv", machine,
        ["model", "spelling", "points", "way", "run", "best_round_ns", "median_round_ns", "mean_ns_if_it_allocates", "bytes"],
        [Any[m, s, n, w, i, r[s][w * "_ns"], get(r[s], w * "_median_ns", "-"), get(r[s], w * "_mean_ns", "-"), r[s][w * "_bytes"]]
         for (m, n, rs) in lines for s in sort!(collect(keys(first(rs)))) for w in ("density", ENZYME_WAYS..., "generated")
         for (i, r) in enumerate(rs) if haskey(r[s], w * "_ns")])
end
# The spellings that were taken and whose gradient failed or was not found right in some
# run, and those on which `gradient_kernel` crashed instead of refusing.
not_right(rows_of_runs) = unique(string(s, ": ", r["generated"] == "accepted" ? verdict(r, "generated") : r["generated"])
    for rows in rows_of_runs for (s, r) in rows
    if startswith(r["generated"], r"taken|crashed") || r["generated"] == "accepted" && !is_right(r, "generated"))

"""
What the results with registered Enzyme and with `dogfood` allow to say together: the
lines of a table with one row for each model and size, and the gradients that are not
right. "ahead" needs both to say so from at least `runs_needed` runs. The results in
`shown` get columns and a mark where they say something else, and decide nothing.
"""
function claims(deciding, shown = []; runs_needed = 3, dogfood = nothing)
    tables = [deciding; shown]
    heads = [t["header"] for t in tables]
    asked(h, k) = string(get(h, k, "unknown"))
    kinds = [first(split(asked(h, "enzyme_library"), ',')) for h in heads]
    for (h, kind) in zip(heads, kinds)
        kind in ("registered", "matches") || error("Enzyme ", h["enzyme"], ": its native library ", asked(h, "enzyme_library"))
    end
    sort(kinds[eachindex(deciding)]) == ["matches", "registered"] ||
        error("a claim needs one file of registered Enzyme and one of `dogfood`, not ", join(kinds[eachindex(deciding)], " and "))
    for (h, kind) in zip(heads, kinds[eachindex(deciding)])
        kind == "registered" || dogfood === nothing || occursin(dogfood, h["enzyme"]) ||
            error("the claim is about `dogfood` ", dogfood, ", and the file is of Enzyme ", h["enzyme"])
    end
    for k in ("reactivekernels", "derivatives", "script", "host", "julia", "repeat")
        allequal(asked(h, k) for h in heads) || error("the files differ in `$k`: ", join((asked(h, k) for h in heads), " / "))
    end
    allunique(h["enzyme"] for h in heads) || error("two files are of the same Enzyme: ", join((h["enzyme"] for h in heads), " / "))
    by_version = [Dict((m, n) => rs for (m, n, rs) in measured(t["results"])) for t in tables]
    wrong = String[]
    rows = map(unique((m, n) for t in tables for (m, n, _) in measured(t["results"]))) do key
        cells = map(by_version) do t
            haskey(t, key) || return ("not measured", "-", "-", 0)
            c = compared(t[key])
            (c.says == "-" ? "not compared" : c.says, (isempty(c.ratios) ? ("-", "-") : (@sprintf("%.3f", x) for x in (median(c.ratios), maximum(c.ratios))))..., length(t[key]))
        end
        said, runs = first.(cells[eachindex(deciding)]), last.(cells[eachindex(deciding)])
        bad = [string(key[1], " at ", key[2], " with Enzyme ", i, ": ", w) for (i, t) in enumerate(by_version) if haskey(t, key) for w in not_right(t[key])]
        append!(wrong, bad)
        together = !isempty(bad) ? "NOT RIGHT" : any(in(("not compared", "not measured")), said) ? "not compared" : any(<(runs_needed), runs) ? "too few runs" :
            all(==("ahead"), said) ? "ahead" : any(==("behind"), said) ? "behind" : "unclear"
        others = first.(cells[length(deciding)+1:end])
        Any[key..., together, (x for c in cells for x in c)..., isempty(others) ? "-" : all(==(together), others) ? "same" : "OTHER"]
    end
    columns = ["model"; "points"; "together"; [x * string(i) for i in eachindex(heads) for x in ("says_", "median_ratio_", "highest_ratio_", "runs_")]; "shown_say"]
    top = [["# $k: " * asked(first(heads), k) for k in ("reactivekernels", "derivatives", "script", "host", "julia")];
        ["# enzyme_$i$(i > length(deciding) ? " (shown, decides nothing)" : ""): $(h["enzyme"]), native library: $(asked(h, "enzyme_library"))" for (i, h) in enumerate(heads)]]
    (; lines = [top; join(columns, '\t'); [join(r, '\t') for r in rows]], not_right = wrong)
end
function write_files(output, head, runs, seconds)
    mkpath(dirname(abspath(output)))
    open(io -> TOML.print(io, Dict("header" => head, "results" => runs, "first_gradient" => seconds); sorted = true), output, "w")
    write_tables(splitext(output)[1], head, runs)
end

function print_summary(runs)
    println("\nmodel              points  Enzyme's best                                                     generated's best               ratio (range)       says     gradient, and spellings not taken")
    count = Dict{String,Int}()
    for (m, n, rs) in measured(runs)
        c = compared(rs)
        count[c.says] = get(count, c.says, 0) + 1
        cell(x) = x === nothing ? "-" : string(@sprintf("%.4g ns, %s", x[1], x[2]), x[3] == 0 ? "" : ", $(x[3]) B")
        notes = String[]
        for rows in rs
            append!(notes, sort!(unique(verdict(r, "generated") for r in values(rows) if verdict(r, "generated") != "-")))
            one_function(rows) || pushfirst!(notes, "SPELLINGS DIFFER")
            for (s, r) in sort!(collect(rows); by = first)
                startswith(r["density"], "failed") && push!(notes, string(s, " density ", r["density"]))
                r["generated"] == "accepted" || push!(notes, string(s, " ", r["generated"]))
                for w in ENZYME_WAYS
                    startswith(get(r, w, "-"), "failed") && push!(notes, string(s, " Enzyme", way_name(r, w), " failed"))
                    is_right(r, w) || verdict(r, w) == "-" || push!(notes, string(s, " Enzyme", way_name(r, w), ": ", verdict(r, w)))
                end
            end
        end
        ratio = isempty(c.ratios) ? "-" : length(c.ratios) == 1 ? @sprintf("%.2f", only(c.ratios)) :
            @sprintf("%.2f (%.2f to %.2f)", median(c.ratios), extrema(c.ratios)...)
        println(rpad(m, 19), rpad(n, 8), rpad(cell(c.middle.enzyme), 66), rpad(cell(c.middle.generated), 31), rpad(ratio, 20), rpad(c.says, 9), join(unique(notes), "; "))
    end
    println("\nof ", sum(values(count); init = 0), ": ", join((string(get(count, k, 0), " ", what) for (k, what) in
        ("ahead" => "ahead", "behind" => "behind", "unclear" => "unclear", "-" => "not compared")), ", "), ", in ", length(runs), " run(s)")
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

function scoreboard(; output = nothing, only_models = String[], sizes = Int[], first_of = String[], repeat = 1)
    runs, seconds = Dict{String,Any}(), Dict{String,Any}()
    measure((; q = n -> [0.3, -0.2], data = n -> (toy(n, 0.7),), spellings = (arrays = warm_up,)), 3)
    head = header()               # after the first use of Enzyme, so that its library is loaded
    head["repeat"] = repeat
    save() = output === nothing || write_files(output, head, runs, seconds)
    for i in 1:repeat
        results = runs["run_$i"] = Dict{String,Any}()
        head["load_run_$(i)_start"] = collect(Sys.loadavg())
        for m in WRITTEN, n in m.sizes
            (isempty(only_models) || m.name in only_models) && (isempty(sizes) || n in sizes) || continue
            rows = result_of(() -> measure(m, n))
            if rows isa Exception
                println(stderr, m.name, " at ", n, ": THIS SCRIPT FAILED: ", short(rows))
                get!(Dict{String,Any}, head, "failures_of_this_script")["run $i: $(m.name) at $n"] = short(rows)
                continue
            end
            get!(Dict{String,Any}, results, m.name)["points_$n"] = rows
            println(stderr, "run ", i, ": ", m.name, " at ", n, ": ", join((string(s, " ", r["generated"], ", ", verdict(r, "generated"),
                join(string(", Enzyme", way_name(r, w), " ", r[w] == "ok" ? verdict(r, w) : r[w]) for w in ENZYME_WAYS[2:3] if haskey(r, w))) for (s, r) in rows), "; "))
            save()
        end
        head["load_run_$(i)_end"] = collect(Sys.loadavg())
    end
    foreach(k -> println(k, ": ", head[k]), sort!(collect(keys(head))))
    print_summary(runs)
    save()
    merge!(seconds, first_gradients(first_of))
    save()
    runs
end

if abspath(PROGRAM_FILE) == @__FILE__
    if option("first-of") !== nothing
        println(first_gradient(list("first-of")...))
    elseif option("tables") !== nothing
        read_back = TOML.parsefile(option("tables"))
        write_tables(splitext(option("tables"))[1], read_back["header"], read_back["results"])
    elseif option("claims") !== nothing
        said = claims(TOML.parsefile.(list("claims")), TOML.parsefile.(list("shown")); dogfood = option("dogfood"))
        foreach(println, said.lines)
        option("output") === nothing || write(option("output"), join(said.lines, '\n'), '\n')
        isempty(said.not_right) || error("not right: ", join(said.not_right, "; "))
    else
        scoreboard(; output = option("output"), only_models = list("only"), sizes = parse.(Int, list("sizes")), first_of = list("first"), repeat = parse(Int, something(option("repeat"), "1")))
    end
end
