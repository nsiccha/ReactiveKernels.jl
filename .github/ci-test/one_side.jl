# one_side.jl RUNNER FILES...: runs test files of the core with one of its two runners in this process and this environment, inside an outer test
# set, as in the suite. At the end it prints for each file which Enzyme was loaded and with which C++ library, writes every test set with its counts to ENV["SETS"] and prints those whose name
# contains one of the words of ENV["SHOW"] (separated by |). Ends red if a check failed.
using Test
const runner, files = abspath(ARGS[1]), ARGS[2:end]
const environment = joinpath(dirname(Base.active_project()), "Manifest.toml")
const resolved = read(environment, String)
function walk(io, set, above)
    path = [above; set.description]; count(T) = Base.count(r -> r isa T, set.results)
    line = string(join(path[2:end], " / "), " | passed ", set.n_passed, " failed ", count(Test.Fail), " error ", count(Test.Error), " broken ", count(Test.Broken))
    println(io, line)
    bad = count(Test.Fail) + count(Test.Error); n = 1
    for r in set.results
        r isa Test.DefaultTestSet || continue
        (x, y) = walk(io, r, path); bad += x; n += y
    end
    for word in split(get(ENV, "SHOW", ""), '|'; keepempty = false); occursin(word, set.description) && println("SET ", line); end
    (bad, n)
end
loaded_as(name) = [m for (id, m) in Base.loaded_modules if id.name == name]
# The folders of Enzyme say nothing about this: `dogfood` can run with the library of the registry.
function library()
    jll, enzyme = loaded_as("Enzyme_jll"), loaded_as("Enzyme"); isempty(jll) && return "none"
    says = isempty(enzyme) || !isdefined(only(enzyme), :dogfood_libenzyme) ? "this Enzyme declares none" : replace(string(Base.invokelatest(only(enzyme).dogfood_libenzyme)), r"\s+" => " ")
    string(only(jll).libEnzyme_path, " | dogfood_libenzyme(): ", says)
end
function report_results(outer)
    loaded = String[]
    for name in ("Enzyme", "EnzymeCore", "ReactiveKernels")
        m = [m for (id, m) in Base.loaded_modules if id.name == name]
        push!(loaded, isempty(m) ? "no $name" : "$name v$(pkgversion(only(m))) from $(pkgdir(only(m)))")
    end
    # One process loads a package once, so this holds for each of its files.
    foreach(f -> endswith(f, ".jl") && println("LOADED ", f, ": ", join(loaded, ", ")), files)
    of_enzyme = library(); foreach(f -> endswith(f, ".jl") && println("LIBRARY ", f, ": ", of_enzyme), files)
    (bad, n) = open(io -> walk(io, outer, String[]), ENV["SETS"], "w")
    unchanged = read(environment, String) == resolved
    println("SETS end: ", n, " test sets, ", bad, " checks failed; environment ", unchanged ? "unchanged" : "CHANGED")
    flush(stdout)
    bad == 0 && unchanged || exit(1)
end
empty!(ARGS)
if basename(runner) in ("runtests.jl", "plain_runner.jl")
    append!(ARGS, files)
else
    foreach(f -> println("TEST_FILE queued packages/ReactiveKernels/test/", f), files)
    append!(ARGS, ["--here"; files])
end
@testset "outer" begin
    # Keep the set even if finishing it throws or the --here runner calls exit().
    outer = Test.get_testset()
    atexit(() -> report_results(outer))
    include(runner)
end
