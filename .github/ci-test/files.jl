# files.jl FILE...: each test file in a module of its own, all run even if one fails.
using ReactiveKernels, Test
println("commit ", readchomp(`git rev-parse HEAD`), ", Julia ", VERSION)
failed = String[]
for file in ARGS
    println("\n##### ", file); flush(stdout)
    t = time()
    try
        m = Module(Symbol(:Run_, replace(basename(file), r"\W" => "_")))
        Core.eval(m, :(eval(x) = Core.eval($m, x); include(f) = Base.include($m, f)))
        Core.eval(m, :(using ReactiveKernels, Test))   # by itself: a macro expands before its expression runs
        Core.eval(m, :(@testset $file begin Base.include($m, $(abspath(file))) end))
    catch e
        push!(failed, file); println(first(sprint(showerror, e), 3000))
    end
    println("##### ", file, file in failed ? " FAILED" : " passed", ": ", round(time() - t; digits = 1), " s"); flush(stdout)
end
println("\nfailed files: ", isempty(failed) ? "none" : join(failed, ", "))
exit(isempty(failed) ? 0 : 1)
