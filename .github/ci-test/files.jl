# files.jl NAME...: test files of ReactiveKernelsDerivatives, or `try_*` beside this one, each in a module and a test set of its own
using Test, InteractiveUtils, ReactiveKernels, ReactiveKernelsDerivatives, ReactiveKernelsJS, ReactiveKernelsWGSL, ReactiveKernelsCpp, ReactiveKernelsJAX, Enzyme
const TESTS = joinpath(pkgdir(ReactiveKernelsDerivatives), "test")
module Chrome
    using ReactiveKernels, ReactiveKernelsWGSL
    include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
    device() = try rk_wgsl_available("export const prepare = 0;") catch e; first(sprint(showerror, e), 300) end
end
println("##### commit ", readchomp(`git -C $TESTS rev-parse HEAD`), ", Julia ", VERSION, ", CPU ", Sys.CPU_NAME, ", Enzyme ", pkgversion(Enzyme),
        ", Node ", something(ReactiveKernelsJS.default_node(), "none"), ", WebGPU ", Base.invokelatest(Chrome.device))
println("##### loaded: ", pathof(ReactiveKernelsDerivatives), ", ", pathof(ReactiveKernels), ", ", pathof(ReactiveKernelsJS)); flush(stdout)
println("##### Enzyme at ", pkgdir(Enzyme), isdefined(Enzyme, :dogfood_libenzyme) ? string(", dogfood ", Enzyme.dogfood_libenzyme()) : ", registered"); flush(stdout)
failed = String[]
for name in ARGS
    m = Module(Symbol(:Run_, name))
    Core.eval(m, :(using Base; eval(x) = Core.eval($m, x); include(p) = Base.include($m, isabspath(p) ? p : joinpath($TESTS, p))))
    seconds = @elapsed try
        @testset verbose = true "$name" begin Base.include(m, joinpath(startswith(name, "try_") ? @__DIR__() : TESTS, name * ".jl")) end
    catch e
        push!(failed, name)
        e isa Test.TestSetException || println(first(sprint(showerror, e, catch_backtrace()), 3000))
    end
    println("##### ", name, name in failed ? " FAILED" : " passed", " in ", round(Int, seconds), " s"); flush(stdout)
end
exit(isempty(failed) ? 0 : 1)
