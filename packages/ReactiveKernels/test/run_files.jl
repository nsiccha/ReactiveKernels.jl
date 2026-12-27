# Chooses and runs test files, for every runner of this repository: the core
# suite (`runtests.jl`), the non-allocating one (`run_nonallocating_integration.jl`)
# and those of the packages. A runner lists its files and passes its arguments on:
#
#     test_cholesky  test_cholesky.jl   one file
#     test_nonallocating_ad.jl:vcat     the modules and test sets of a file whose
#                                       name contains `vcat`, in any case
#     'test_jax_*'                      the listed files of that name
#     --shard=2/8                       every 8th of the chosen files, from the 2nd on
#     --stop                            stop at the first file that fails
#
# Without arguments every listed file runs. A part is for work in progress: a
# change that lands runs its files whole.
#
# Most of a file that only checks emitted text or small values is compile time.
# While you work on one, `julia --compile=min -O0 … packages/ReactiveKernels/test/runtests.jl <file>`
# interprets it instead, about twice as fast for `test_flatppl_source.jl`.
module RunFiles
using Test

# One chosen file: `words` choose its parts, none chooses all of it.
struct Chosen
    path::String
    words::Vector{String}
end
# What chooses `c` again on another process's command line.
arguments(c::Chosen) = isempty(c.words) ? [basename(c.path)] : [basename(c.path) * ":" * word for word in c.words]
label(c::Chosen) = isempty(c.words) ? basename(c.path) : basename(c.path) * ":" * join(c.words, "|")

const _HOLDERS = (:if, :elseif, :for, :while, :let, :block, :toplevel)
is_testset(ex) = Meta.isexpr(ex, :macrocall) &&
    ex.args[1] in (Symbol("@testset"), Expr(:., :Test, QuoteNode(Symbol("@testset"))))
holds_testset(ex) = ex isa Expr && (is_testset(ex) || any(holds_testset, ex.args))

# The name of a test set as written, `$n` for an interpolated value.
function testset_name(ex)
    i = findfirst(a -> a isa String || Meta.isexpr(a, :string), ex.args)
    i === nothing && return ""
    ex.args[i] isa String ? ex.args[i] : join(a isa String ? a : "\$" * string(a) for a in ex.args[i].args)
end

# The names of the modules with test sets and of the test sets in `ex`.
function part_names!(names, ex)
    ex isa Expr || return names
    is_testset(ex) && push!(names, testset_name(ex))
    Meta.isexpr(ex, :module) && holds_testset(ex) && push!(names, string(ex.args[2]))
    foreach(a -> part_names!(names, a), ex.args)
    names
end
matches(words, name) = any(word -> occursin(lowercase(word), lowercase(name)), words)

# `ex`, top-level code of a test file, without the modules and test sets that
# `words` does not choose. Code that defines something stays, for the chosen
# parts may use it. A test set stays whole if it or one inside it is chosen.
function chosen_part(words, ex)
    holds_testset(ex) || return ex
    if is_testset(ex)
        return any(name -> matches(words, name), part_names!(String[], ex)) ? ex : nothing
    elseif Meta.isexpr(ex, :module)
        matches(words, string(ex.args[2])) && return ex
        any(name -> matches(words, name), part_names!(String[], ex)) || return nothing
        return Expr(:module, ex.args[1:2]..., Expr(:block, map(a -> chosen_part(words, a), ex.args[3].args)...))
    elseif ex.head in _HOLDERS
        return any(name -> matches(words, name), part_names!(String[], ex)) ? ex : nothing
    end
    ex      # a function that opens a test set, or a documented definition
end

function part_names(path)
    names = String[]
    foreach(ex -> part_names!(names, ex), Meta.parseall(read(path, String); filename = path).args)
    names
end

"""
    choose(arguments, files; dir, groups = [], others = String[]) -> Vector{Chosen}

The files that `arguments` name, in the order of `files`, which are paths
relative to `dir`. `groups` pairs further names with lists of files. A file of
`others` can be named too, and runs after the listed ones.
"""
function choose(arguments, files; dir, groups = [], others = String[])
    known = unique([collect(String, files); others])
    named(name) = (i = findfirst(path -> basename(path) == name, known); i === nothing ? nothing : known[i])
    words, unknown = Dict{String,Vector{String}}(), String[]
    for argument in arguments
        startswith(argument, "--") && continue
        name, part = (split(argument, ':'; limit = 2)..., "")
        file = endswith(name, ".jl") ? String(name) : name * ".jl"
        group = findfirst(pair -> first(pair) == argument, groups)
        if group !== nothing
            foreach(path -> words[path] = String[], last(groups[group]))
        elseif occursin('*', name)
            isempty(part) || throw(ArgumentError("$argument: a pattern chooses whole files; name one file to choose a part"))
            pattern = Regex("^" * join(("\\Q$piece\\E" for piece in split(file, '*')), ".*") * "\$")
            found = filter(path -> occursin(pattern, basename(path)), collect(String, files))
            isempty(found) && push!(unknown, argument)
            foreach(path -> words[path] = String[], found)
        elseif named(file) === nothing
            push!(unknown, argument)
        elseif isempty(part)
            words[named(file)] = String[]
        else
            path = named(file)
            names = part_names(joinpath(dir, path))
            any(name -> matches([part], name), names) || throw(ArgumentError(
                "no module or test set of $file has a name with $(repr(String(part))). It has:\n  " * join(names, "\n  ")))
            # A file that is already chosen whole stays whole.
            haskey(words, path) && isempty(words[path]) || push!(get!(words, path, String[]), part)
        end
    end
    isempty(unknown) || throw(ArgumentError(
        "unknown test selector(s): $(join(repr.(sort!(unique!(unknown))), ", ")). " *
        "Known groups: $(join(first.(groups), ", ")). " *
        "Known files: $(join(basename.(files), ", "))"))
    all(startswith("--"), arguments) && return [Chosen(normpath(joinpath(dir, path)), String[]) for path in files]
    [Chosen(normpath(joinpath(dir, path)), words[path]) for path in known if haskey(words, path)]
end

# The options among the arguments: `(; shard = (2, 8), stop = false)`.
function options(arguments)
    shard, stop = (1, 1), false
    for argument in filter(startswith("--"), arguments)
        m = match(r"^--shard=(\d+)/(\d+)$", argument)
        if argument == "--stop"
            stop = true
        elseif m !== nothing && 1 <= parse(Int, m[1]) <= parse(Int, m[2])
            shard = (parse(Int, m[1]), parse(Int, m[2]))
        else
            throw(ArgumentError("unknown option $argument: use --shard=i/n with 1 <= i <= n, or --stop"))
        end
    end
    (; shard, stop)
end
shard(chosen, (i, n)) = i <= length(chosen) ? chosen[i:n:end] : throw(ArgumentError(
    "--shard=$i/$n holds no file: only $(length(chosen)) are chosen"))

# Load a file into `mod`, or the chosen parts of it.
load(mod, c::Chosen) = isempty(c.words) ? Base.include(mod, c.path) :
    Base.include(ex -> chosen_part(c.words, ex), mod, c.path)

failed(result) = result isa Union{Test.Fail,Test.Error} ||
    result isa Test.AbstractTestSet && hasproperty(result, :results) && any(failed, result.results)
# Whether a test ran in one of the test sets inside `result`. A file's own tests
# outside them run whatever part of it is chosen.
part_tested(result) = any(r -> r isa Test.AbstractTestSet && tested(r), result.results)
# A test set only counts the tests that passed.
function tested(result)
    result isa Test.AbstractTestSet && hasproperty(result, :results) || return true
    any(tested, result.results) && return true
    order = Base.isfieldatomic(typeof(result), :n_passed) ? :monotonic : :not_atomic
    getfield(result, :n_passed, order) > 0
end

# One line per event of a file, for people and for the tools that follow a run:
# `TEST_FILE passed packages/ReactiveKernels/test/test_cholesky.jl 12.3 s`. Written in one piece,
# since several processes can share a log. The line before a time says what it covers,
# `TEST_FILE scope packages/ReactiveKernels/test/test_cholesky.jl full`, or `partial` for chosen
# parts of the file, so that no tool takes the time of a part for that of the file.
const REPOSITORY = normpath(joinpath(@__DIR__, "..", "..", ".."))
function report(event, c::Chosen, seconds = nothing)
    path = replace(relpath(c.path, REPOSITORY), '\\' => '/')
    scope = seconds === nothing ? "" : string("TEST_FILE scope ", path, isempty(c.words) ? " full\n" : " partial\n")
    time = seconds === nothing ? "" : string(" ", round(seconds; digits = 1), " s")
    print(stdout, string(scope, "TEST_FILE ", event, " ", path, time, "\n"))
    flush(stdout)
end
report(event, chosen) = foreach(c -> report(event, c), chosen)

"""
    run(name, chosen; into = Main, stop = false)

Run each chosen file in a test set of its own, inside one named `name`. A file
that fails, or throws while it loads, does not end the run. The failed files
are named at the end. `into` is the module the files run in, or a function
that makes one for a file.

A runner calls `report("queued", chosen)` before it loads its packages.
"""
function run(name, chosen; into = Main, stop = false)
    bad = String[]
    @testset verbose = true "$name" begin
        for (i, c) in enumerate(chosen)
            report("start", c)
            started = time()
            mod = into isa Module ? into : into(c)
            result = @testset "$(label(c))" begin
                load(mod, c)
            end
            # A chosen part without a test would pass whatever it is.
            empty_part = !isempty(c.words) && !part_tested(result)
            empty_part && @testset "$(label(c)) runs a test" begin
                @test !empty_part
            end
            ok = !failed(result) && !empty_part
            report(ok ? "passed" : "failed", c, time() - started)
            ok || push!(bad, label(c))
            if !ok && stop
                report("skipped", chosen[i+1:end])
                break
            end
        end
        isempty(bad) || println("$name tests, failed files: ", join(bad, ", "))
    end
end

# Run the files `chosen` in the new process `command(arguments)`, which passes
# its arguments on to `run`, and return the names of those that failed. If a file
# ends the process, the files after it run in another one.
function failures(command, chosen; stop = false)
    bad = String[]
    while !isempty(chosen)
        output = Pipe()
        process = Base.run(pipeline(ignorestatus(command([reduce(vcat, arguments.(chosen)); stop ? ["--stop"] : String[]]));
                                    stdout = output, stderr = output); wait = false)
        close(output.in)
        begun, running, started, failing = 0, false, time(), length(bad)
        for line in eachline(output)
            println(line)
            # A test may leave its own output without a final newline before this.
            event = match(r"TEST_FILE (start|passed|failed) \S+\.jl(?: [\d.]+ s)?$", line)
            event === nothing && continue
            running = event[1] == "start"
            running && (begun += 1; started = time())
            event[1] == "failed" && push!(bad, label(chosen[begun]))
        end
        wait(process)
        if begun == 0
            report("skipped", chosen)
            return [bad; "$(join(label.(chosen), ", ")) (the process did not start)"]
        elseif running
            report("failed", chosen[begun], time() - started)
            push!(bad, "$(label(chosen[begun])) (it ended its process)")
        elseif !success(process) && length(bad) == failing
            push!(bad, "$(join(label.(chosen[1:begun]), ", ")) (their process failed after them)")
        elseif stop && length(bad) > failing
            return bad      # the process named the files it skipped
        end
        chosen = chosen[begun+1:end]
        if stop && !isempty(bad)
            report("skipped", chosen)
            return bad
        end
    end
    bad
end

# A module of its own for a file, so that several files share a process
# without sharing names.
own_module(c::Chosen) =
    Core.eval(Main, Expr(:module, true, Symbol(:Run_, first(splitext(basename(c.path)))), Expr(:block)))
end
