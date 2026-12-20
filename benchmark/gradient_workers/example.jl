using LinearAlgebra, ReactiveKernels, MutatingFunctions
using DifferentiationInterface: AutoEnzyme
import Enzyme

include("GradientWorkers.jl")

@kernel energy(x::Vector{Float64}) = begin
    total = sum(abs2, x)
end

function toy(worker, n, extra_copy)
    a = fill(Float64(worker), n)
    b = fill(-Float64(worker + 1), n)
    kernel = prepare_nonallocating(energy, a; have=(:x,))
    prepared = prepare_ad(kernel, AutoEnzyme(mode=Enzyme.Reverse), a;
                          active=:x, ad_allocations=:error)
    @assert kernel isa NonAllocatingKernel && prepared.kernel isa NonAllocatingKernel
    g = similar(a)
    dst = extra_copy ? similar(g) : nothing
    calls(kernel, prepared, a, b, g, dst)
end

# Keep the real in-place call in both variants. Return the original result
# and make the optional copy observable to the separate correctness check.
function calls(kernel, prepared, a, b, g, dst)
    input(i) = isodd(i) ? a : b
    function call(i)
        result = ad_value_and_gradient!(prepared, g, input(i))
        isnothing(dst) || copyto!(dst, g)
        result
    end
    function check((y, dx), i)
        x = input(i)
        dx === g && y == sum(abs2, x) && dx == 2 .* x && (isnothing(dst) || dst == g)
    end
    extra = isnothing(dst) ? 0 : sizeof(dst)
    (; kernel, prepared, call, check, a, b, g, dst,
       copy_cost=(; retained_bytes=extra, read_per_call=extra, written_per_call=extra))
end

function pools()
    c = Enzyme.Compiler
    (; native=isdefined(c, :tape_pool_stats) ? c.tape_pool_stats() : missing,
       tracked=isdefined(c, :tracked_tape_pool_stats) ? c.tracked_tape_pool_stats() : missing)
end

function setup()
    BLAS.set_num_threads(1)
    Enzyme.require_dogfood_repairs(:concurrent_gc_safepoints; requester="gradient workers")
    @assert Enzyme.dogfood_libenzyme().matches
    @assert !isnothing(Base.get_extension(ReactiveKernels, :ReactiveKernelsEnzymeExt))
    @assert !isnothing(Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt))
    println((; julia=VERSION, build=Base.GIT_VERSION_INFO.commit_short,
             rk=pkgversion(ReactiveKernels), mf=pkgversion(MutatingFunctions),
             enzyme=pkgversion(Enzyme), lib=Enzyme.dogfood_libenzyme().declared))
end

function report(result)
    println((; result.threads, result.blas_threads))
    for (i, a) in enumerate(result.audit)
        println("worker $i ", nameof(a.kernel), " / ", nameof(a.ad_kernel), " ", a.allocation)
    end
    println("clean ", result.clean)
    println("sampled ", result.profile.result)
    println("buffer full=", result.profile.full, " other samples=", result.profile.other)
    println("samples by (statement, memory flag, callee, leaf)")
    for (i, r) in enumerate(result.profile.coverage)
        println("worker $i in loop=", r.total, " excluded=", r.excluded, " sleeping=", r.sleeping)
        for (key, n) in sort!(collect(r.counts); by=last, rev=true)
            println("  ", n, " ", repr(key))
        end
    end
    println("perf ", result.counters)
end

if abspath(PROGRAM_FILE) == @__FILE__
    setup()
    for nworkers in unique([1, Threads.nthreads(:default)]), extra_copy in (false, true)
        workers = [toy(i, 32768, extra_copy) for i in 1:nworkers]
        println((; nworkers, extra_copy, per_worker=first(workers).copy_cost))
        report(GradientWorkers.measure(workers; snapshot=pools, perf="--perf" in ARGS))
    end
end
