# files12.jl NAME...: `own_ways` of the package's tests, or `try_*` beside this one.
using Test, ReactiveKernels, ReactiveKernelsDerivatives
const TESTS = joinpath(pkgdir(ReactiveKernelsDerivatives), "test")
println("##### commit ", readchomp(`git -C $TESTS rev-parse HEAD`), ", Julia ", VERSION, ", loaded: ", pathof(ReactiveKernelsDerivatives), ", ", pathof(ReactiveKernels)); flush(stdout)
failed = String[]
for name in ARGS
    seconds = @elapsed try
        @testset verbose = true "$name" begin Base.include(Main, joinpath(startswith(name, "try_") ? @__DIR__() : TESTS, name * ".jl")) end
    catch e
        push!(failed, name)
        e isa Test.TestSetException || println(first(sprint(showerror, e, catch_backtrace()), 3000))
    end
    println("##### ", name, name in failed ? " FAILED" : " passed", " in ", round(Int, seconds), " s"); flush(stdout)
end
exit(isempty(failed) ? 0 : 1)
