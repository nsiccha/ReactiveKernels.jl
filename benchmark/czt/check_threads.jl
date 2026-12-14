# Run with JULIA_NUM_THREADS=2 (or more). This tests concurrent ownership;
# it is not a multicore speed measurement.
using ReactiveKernels, FourierTools, Test
include("check_integration.jl")
using .CZTIntegrationChecks: reusable, direct_sum

@test Threads.nthreads() >= 2
@testset "Concurrent retained Fourier preparation" begin
    c=complex.(sin.(Float64.(1:127)),cos.(Float64.(1:127)))
    template=zeros(ComplexF64,length(c))
    bound=(;template,phase=0.7,step=-0.43,n=257)
    plan=plan_czt(template,(1.0,),(1,),(257,);a=cis(-bound.phase),w=cis(bound.step),src_center=(1,),dst_center=(1,))
    apply=prepare(reusable;want=:y,bound)
    reference=direct_sum(c,bound.phase,bound.step,bound.n)
    retained=plan*c
    factors=(copy(plan.aw),copy(plan.fft_fv),copy(plan.wd))
    outputs=Vector{Vector{ComplexF64}}(undef,2Threads.nthreads())
    threads=zeros(Int,Threads.nthreads())
    ready=Threads.Atomic{Int}(0)
    Threads.@threads :static for worker in 1:Threads.nthreads()
        threads[worker]=Threads.threadid()
        Threads.atomic_add!(ready,1)
        while ready[] < Threads.nthreads()
            yield()
        end
        for repeat in 1:32
            outputs[2worker-1]=plan*(worker*c)
            outputs[2worker]=apply(worker*c)
        end
    end
    @test length(unique(threads)) == Threads.nthreads()
    for worker in 1:Threads.nthreads()
        @test outputs[2worker-1] ≈ worker*reference
        @test outputs[2worker] ≈ worker*reference
        @test outputs[2worker-1] !== retained
    end
    @test retained ≈ reference
    @test (plan.aw,plan.fft_fv,plan.wd) == factors
    @test template == zeros(ComplexF64,length(c))
end
