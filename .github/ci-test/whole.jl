# Recorded run on the merged commit, one part of it: `julia merged.jl PART PARTS LIST`.
# LIST names test files, one per line, relative to the checkout. Each runs in a
# module of its own, so a failure in one file does not hide the next.
const PART, PARTS = parse.(Int, ARGS[1:2])
files = readlines(ARGS[3])
println("commit ", readchomp(`git rev-parse HEAD`), ", Julia ", VERSION, ", host ", gethostname(), ", load ", Sys.loadavg(), ", part ", PART, " of ", PARTS)
sort!(files; by = f -> (-filesize(f), f))            # large files spread over the parts
mine = files[PART:PARTS:end]
println(length(files), " files, ", length(mine), " here")
results = Tuple{String,Bool,Float64}[]
# Files an earlier process of this part started: one that crashed it must not hide the rest.
const STARTED = get(ENV, "STARTED", "")
started = isfile(STARTED) ? readlines(STARTED) : String[]
for file in mine
    file in started && continue
    isempty(STARTED) || open(io -> println(io, file), STARTED, "a")
    println("\n##### ", file); flush(stdout)
    ok = true
    t = @elapsed try
        m = Module(Symbol(:Run_, replace(basename(file), r"\W" => "_")))
        Core.eval(m, :(eval(x) = Core.eval($m, x); include(f) = Base.include($m, f)))
        Core.eval(m, :(using ReactiveKernels, Test))     # some files expect their neighbours' names
        haskey(ENV, "PREAMBLE") && Base.include(m, ENV["PREAMBLE"])  # names of the package's runtests.jl
        # The tests of the example packages use the names that their runtests.jl loads.
        beside = joinpath(dirname(abspath(file)), "runtests.jl")
        occursin("Examples/test/", file) &&
            foreach(ex -> Meta.isexpr(ex, (:using, :import)) && Core.eval(m, ex), Meta.parseall(read(beside, String)).args)
        # An outer testset, so that a failing testset does not end the file.
        Core.eval(m, :(using Test; Test.@testset "file" begin Base.include($m, $(abspath(file))) end))
    catch e
        ok = false
        println(first(sprint(showerror, e), 1500))
    end
    push!(results, (file, ok, t))
    println("##### ", file, ok ? " passed" : " FAILED", ": ", round(t; digits = 1), " s"); flush(stdout)
end
for pkg in (:Enzyme, :MutatingFunctions), (id, m) in Base.loaded_modules
    id.name == String(pkg) && println(pkg, " ", pkgversion(m))
end
failed = [f for (f, ok, _) in results if !ok]
haskey(ENV, "FAILED") && open(io -> foreach(f -> println(io, f), failed), ENV["FAILED"], "a")
println("\nfailed files: ", isempty(failed) ? "none" : join(failed, ", "))
exit(isempty(failed) ? 0 : 1)
