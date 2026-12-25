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
# - One model has several spellings. The fastest spelling counts, for Enzyme and
#   for the generated gradient. Spellings that differ in value or gradient would
#   be different functions, so such a model gets no ratio.
# - All ways are timed in turn, round after round, and the best round counts:
#   whatever else the machine does only adds time.
# - Plain reverse mode for Enzyme. If it fails on a model, that is its result.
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

density(kernel, args) = prepare_nonallocating(kernel, args...; want = :lp)
enzyme(kernel, args) = InPlace(prepare_ad(density(kernel, args), REVERSE, args...; active = :q), similar(args[1]))
generated(kernel, args) = prepare_nonallocating(gradient_kernel(kernel; active = :q, want = :lp), args...)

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
    calls = [clamp(round(Int, 2e4 / max(block(f, args, 3), 1.0)), 1, 2000) for f in fs]
    best = fill(Inf, length(fs))
    stop, rounds = time() + seconds, 0
    while rounds < 20 || time() < stop && rounds < 400
        for (i, f) in enumerate(fs)
            best[i] = min(best[i], block(f, args, calls[i]))
        end
        rounds += 1
        rounds >= 5 && time() > stop + 5 && break
    end
    best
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
        row = rows[spelling] = Dict{String,Any}("density" => "ok", "enzyme" => "not run", "generated" => "not run")
        f = result_of(() -> (f = Base.invokelatest(density, kernel, args); Base.invokelatest(f, args...); f))
        f isa Exception && (row["density"] = "failed: " * short(f); continue)
        push!(ways, (spelling, "density")); push!(fs, f)
        value, slopes = Float64(Base.invokelatest(f, args...)), Base.invokelatest(by_differences, f, args)
        found[spelling] = (value, slopes, 1e-6)
        theirs = result_of() do
            g = Base.invokelatest(enzyme, kernel, args)
            r = outcome_of(g, args)
            push!(ways, (spelling, "enzyme")); push!(fs, g)
            r
        end
        if theirs isa Exception
            row["enzyme"] = "failed: " * short(theirs)
        else
            row["enzyme"] = "ok"
            row["enzyme_error_to_differences"], _ = largest_error(theirs[2], slopes)
            row["enzyme_error_to_differences"] <= 1e-6 && (found[spelling] = (value, theirs[2], 1e-10))
        end
        ours = result_of() do
            g = Base.invokelatest(generated, kernel, args)
            r = outcome_of(g, args)
            push!(ways, (spelling, "generated")); push!(fs, g)
            r
        end
        if ours isa Exception
            row["generated"] = ours isa GradientError ? "refused: " * cause(ours.message) : "crashed: " * short(ours)
            continue
        end
        row["generated"] = "accepted"
        row["same_value"] = same_value(ours[1], value, n)
        row["error_to_differences"], _ = largest_error(ours[2], slopes)
        theirs isa Exception || ((row["error_to_enzyme"], row["error_at_entry"]) = largest_error(ours[2], theirs[2]))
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
    best = Base.invokelatest(in_turn, fs, args)
    for ((spelling, way), f, ns) in zip(ways, fs, best)
        rows[spelling][way * "_ns"] = round(ns; sigdigits = 4)
        rows[spelling][way * "_bytes"] = Base.invokelatest(bytes, f, args)
    end
    rows
end

"What the checks say about the generated gradient of one spelling."
function verdict(row)
    row["generated"] == "accepted" || return "-"
    row["same_value"] || return "WRONG VALUE"
    by_differences = row["error_to_differences"] <= 1e-6
    haskey(row, "error_to_enzyme") || return by_differences ? "right by differences, no Enzyme" : "WRONG"
    by_enzyme = row["error_to_enzyme"] <= 1e-10
    by_enzyme && by_differences ? "right" : by_enzyme ? "agrees with Enzyme, off from differences" :
        by_differences ? "off from Enzyme, right by differences" : "WRONG"
end
enzyme_verdict(row) = !haskey(row, "enzyme_error_to_differences") ? "-" :
    row["enzyme_error_to_differences"] <= 1e-6 ? "right" : "off from differences"

# --- output ------------------------------------------------------------------------------------------

function commit_of(pkg)
    dir = pkgdir(pkg)
    try
        head = readchomp(pipeline(`git -C $dir rev-parse HEAD`; stderr = devnull))
        isempty(readchomp(`git -C $dir status --porcelain -- $dir`)) ? head : head * " with changes"
    catch
        "no git checkout"
    end
end
header() = Dict{String,Any}(
    "reactivekernels" => string(pkgversion(ReactiveKernels), " ", commit_of(ReactiveKernels)),
    "derivatives" => string(pkgversion(ReactiveKernelsDerivatives), " ", commit_of(ReactiveKernelsDerivatives)),
    "enzyme" => string(pkgversion(Enzyme), " ", commit_of(Enzyme)),
    "julia" => string(VERSION), "host" => gethostname(), "cpu" => Sys.cpu_info()[1].model,
    "blas" => "one thread", "load_at_start" => collect(Sys.loadavg()))

points_of(key) = parse(Int, key[length("points_")+1:end])
function write_tables(stem, head, results)
    lines = sort!([(m, s, points_of(k)) for (m, by_size) in results for (k, rows) in by_size for s in keys(rows)])
    row(m, s, n) = results[m]["points_$n"][s]
    top = ["# " * k * ": " * string(head[k]) for k in ("reactivekernels", "derivatives", "enzyme", "julia")]
    open(stem * ".stable.tsv", "w") do io
        foreach(l -> println(io, l), top)
        println(io, "model\tspelling\tpoints\tgenerated\tgradient\tgenerated_bytes\tenzyme\tenzyme_gradient\tenzyme_bytes\tsame_as_other_spellings\tdensity")
        for (m, s, n) in lines
            r = row(m, s, n)
            println(io, join((m, s, n, r["generated"], verdict(r), get(r, "generated_bytes", "-"), r["enzyme"], enzyme_verdict(r),
                get(r, "enzyme_bytes", "-"), get(r, "same_as_other_spellings", "-"), r["density"]), '\t'))
        end
    end
    open(stem * ".times.tsv", "w") do io
        foreach(l -> println(io, l), [top; "# host: $(head["host"]), $(head["cpu"])"; "# ns per call, best round; load $(head["load_at_start"])"])
        println(io, "model\tspelling\tpoints\tdensity_ns\tenzyme_ns\tgenerated_ns")
        for (m, s, n) in lines
            r = row(m, s, n)
            println(io, join((m, s, n, get(r, "density_ns", "-"), get(r, "enzyme_ns", "-"), get(r, "generated_ns", "-")), '\t'))
        end
    end
end
function write_files(output, head, results, seconds)
    mkpath(dirname(abspath(output)))
    open(io -> TOML.print(io, Dict("header" => head, "results" => results, "first_gradient" => seconds); sorted = true), output, "w")
    write_tables(splitext(output)[1], head, results)
end

"The fastest spelling of one way: its time, name and bytes per call, or `nothing`."
function fastest(rows, way)
    timed = [(r[way * "_ns"], s, r[way * "_bytes"]) for (s, r) in rows if haskey(r, way * "_ns")]
    isempty(timed) ? nothing : minimum(timed)
end
function print_summary(results, order)
    println("\nmodel              points  Enzyme's best                  generated's best               ratio  gradient, and spellings not taken")
    for (m, n) in order
        rows = results[m]["points_$n"]
        e, g = fastest(rows, "enzyme"), fastest(rows, "generated")
        cell(x) = x === nothing ? "-" : string(@sprintf("%.4g ns, %s", x[1], x[2]), x[3] == 0 ? "" : ", $(x[3]) B")
        one = all(get(r, "same_as_other_spellings", true) for r in values(rows))
        notes = unique(sort!([verdict(r) for r in values(rows) if verdict(r) != "-"]))
        one || pushfirst!(notes, "SPELLINGS DIFFER")
        for (s, r) in sort!(collect(rows); by = first)
            r["density"] == "ok" || push!(notes, string(s, " density ", r["density"]))
            r["generated"] in ("accepted", "not run") || push!(notes, string(s, " ", r["generated"]))
            startswith(r["enzyme"], "failed") && push!(notes, string(s, " Enzyme failed"))
        end
        println(rpad(m, 19), rpad(n, 8), rpad(cell(e), 31), rpad(cell(g), 31),
            rpad(e === nothing || g === nothing || !one ? "-" : @sprintf("%.2f", g[1] / e[1]), 7), join(notes, "; "))
    end
end

# --- the time to the first gradient ---------------------------------------------------------------------

function first_gradient(name, spelling, way)
    make = way == "enzyme" ? enzyme : generated
    small = ([0.3, -0.2], toy(3, 0.7))
    outcome_of(make(warm_up, small), small)
    m = only(filter(m -> m.name == name, WRITTEN))
    kernel, args = m.spellings[Symbol(spelling)], (m.q(10), m.data(10)...)
    @elapsed outcome_of(Base.invokelatest(make, kernel, args), args)
end
function first_gradients(names)
    found = Dict{String,Any}()
    for m in WRITTEN, spelling in keys(m.spellings), way in ("enzyme", "generated")
        m.name in names || continue
        command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(@__FILE__) --first-of=$(m.name),$spelling,$way`
        out, err = IOBuffer(), IOBuffer()
        child = run(pipeline(ignorestatus(command); stdout = out, stderr = err))
        entry = get!(Dict{String,Any}, get!(Dict{String,Any}, found, m.name), string(spelling))
        said = success(child) ? tryparse(Float64, last(split(String(take!(out)), '\n'; keepempty = false))) : nothing
        if said === nothing
            why = filter(l -> occursin("Error", l), split(String(take!(err)), '\n'))
            entry[way * "_first"] = "failed with exit code $(child.exitcode): " * (isempty(why) ? "" : String(first(why)))
        else
            entry[way * "_first_seconds"] = said
        end
        println(rpad(m.name, 19), rpad(spelling, 14), rpad(way, 10), said === nothing ? entry[way * "_first"] :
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
        println(stderr, m.name, " at ", n, ": ", join((string(s, " ", r["generated"], ", ", verdict(r)) for (s, r) in rows), "; "))
        output === nothing || write_files(output, head, results, seconds)
    end
    merge!(seconds, first_gradients(first_of))
    head["load_at_end"] = collect(Sys.loadavg())
    foreach(k -> println(k, ": ", head[k]), sort!(collect(keys(head))))
    print_summary(results, order)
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
