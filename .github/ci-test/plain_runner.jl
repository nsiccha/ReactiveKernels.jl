# plain_runner.jl PACKAGE FILE, from a checkout, under one_side.jl: runs one test file of a package whose own runner takes no names, after the `using`
# lines of that runner, and reports it as the other runners do.
const package, name = ARGS
include(joinpath(pwd(), "packages", "ReactiveKernels", "test", "run_files.jl"))
let dir = joinpath(pwd(), "packages", package, "test"), chosen = RunFiles.choose([name], [name]; dir)
    isfile(only(chosen).path) || error("$package has no test file $name")
    RunFiles.report("queued", chosen)
    for ex in Meta.parseall(read(joinpath(dir, "runtests.jl"), String)).args
        Meta.isexpr(ex, (:using, :import)) && Core.eval(Main, ex)
    end
    RunFiles.run(package, chosen)
end
