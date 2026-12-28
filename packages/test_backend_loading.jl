module TestBackendLoading

using Test

# What the back ends are packages of their own for: loading one drops no
# compiled code of ReactiveKernels or of a package that asks it for source, and
# brings in no other back end. Each case is a process of its own, which loads
# the core alone, compiles a caller, then loads one back end and counts what
# that dropped.
# The back ends whose files have moved out of the core.
const BACK_ENDS = (
    "ReactiveKernelsJAX" => :jax,
    "ReactiveKernelsCpp" => :cpp,
    "ReactiveKernelsFlatPPL" => :flatppl,
    "ReactiveKernelsJS" => :js,
    "ReactiveKernelsWGSL" => :wgsl,
)

const PROBE = raw"""
using ReactiveKernels
const RK = ReactiveKernels
package, target = Symbol(ARGS[1]), Symbol(ARGS[2])
@kernel doubled(x::Float64) = begin
    y = 2.0 * x
end
request(::Val{:jax}, k) = jax_source(k).text
request(::Val{:cpp}, k) = cpp_source(k)
request(::Val{:js}, k) = RK.js_source(k)
request(::Val{:flatppl}, k) = RK.flatppl_source(k, (; x = 1.0)).text
request(::Val{:wgsl}, k) = wgsl_source(k, 1.0).shader
# `target` is known only at run time, so the request is compiled by its types.
compiled = precompile(request, (Val{target}, typeof(doubled)))
guard(x::Int) = x > 0
guards(xs) = count(guard, xs)
guards(Any[1, 2])
owned(mi) = mi isa Core.MethodInstance && mi.def isa Method && Base.moduleroot(mi.def.module) in (RK, Main)
# A dropped caller is followed by its depth in the log; the callee whose method
# table changed is not (`packages/ReactiveKernels/test/test_image_invalidation.jl`).
dropped(log) = unique(log[i] for i in 1:length(log)-1 if log[i+1] isa Integer && owned(log[i]))
function logged(expression)
    log = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
    try
        Core.eval(Main, expression)
    finally
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
    end
    dropped(log)
end
others() = join(sort!([id.name for id in keys(Base.loaded_modules)
                       if id.name in ("ReactiveKernelsJAX", "ReactiveKernelsCpp",
                                      "ReactiveKernelsJS", "ReactiveKernelsFlatPPL", "ReactiveKernelsWGSL")]), ",")
println("COMPILED\t", compiled)
println("BEFORE\t", RK.Emission.has_target(target), "\t", others())
lost = logged(:(using $package))
foreach(mi -> println(stderr, "dropped: ", mi), first(lost, 10))
println("LOADED\t", length(lost), "\t", others())
println("ANSWER\t", length(request(Val(target), doubled)) > 0)
# Positive control: a method that does change what a caller above calls.
println("CONTROL\t", length(logged(:(guard(::String) = false))))
"""

# This reads the Julia 1.10 log of dropped method instances, as the core's
# invalidation tests do.
if VERSION < v"1.11-"
@testset "loading $package drops no compiled code" for (package, target) in BACK_ENDS
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
               -e $PROBE $package $target`
    seen = Dict{String,Vector{SubString{String}}}()
    for line in eachline(pipeline(command; stderr = stderr))
        fields = split(line, '\t')
        first(fields) in ("COMPILED", "BEFORE", "LOADED", "ANSWER", "CONTROL") && (seen[first(fields)] = fields[2:end])
    end
    @test get(seen, "COMPILED", nothing) == ["true"]
    @test get(seen, "LOADED", nothing) == ["0", package]
    @test get(seen, "ANSWER", nothing) == ["true"]
    @test parse(Int, get(seen, "CONTROL", ["0"])[1]) > 0
    # The core has no back end of its own.
    @test get(seen, "BEFORE", nothing) == ["false", ""]
end
end

end
