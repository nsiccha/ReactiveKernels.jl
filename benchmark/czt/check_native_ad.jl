# Ordinary native reverse of the CZT, against the direct sum. Needs Enzyme's
# dogfood repairs `fftw_complex_transforms` and `complex_power_derivatives`.
# No activity annotations or consumer rules.
module CZTNativeADChecks
using ReactiveKernels, FourierTools, Enzyme, Test
include("check_integration.jl")

function reference(x, xi, phase, step, n)
    c = complex.(x,xi)
    y = zeros(ComplexF64,n)
    da = zeros(ComplexF64,n)
    for j in 1:n, k in eachindex(c)
        term = c[k]*cis((k-1)*(phase+(j-1)*step))
        y[j] += term
        da[j] += im*(k-1)*term
    end
    dc = zeros(ComplexF64,length(c))
    for k in eachindex(c), j in 1:n
        dc[k] += 2cis(-(k-1)*(phase+(j-1)*step))*y[j]
    end
    phase_gradient = sum(2real(conj(y[j])*da[j]) for j in 1:n; init=0.0)
    step_gradient = sum(2real(conj(y[j])*da[j])*(j-1) for j in 1:n; init=0.0)
    sum(abs2,y), (real.(dc),imag.(dc),phase_gradient,step_gradient)
end

function loss(x, xi, phase, step, n)
    y = czt(complex.(x,xi),(1.0,),(1,),(n,);
        a=cis(-phase),w=cis(step),src_center=(1,),dst_center=(1,))
    sum(abs2,y)
end

function check()
    prepared = Dict(n => prepare(CZTIntegrationChecks.transform;want=:loss,bound=(;n))
                    for n in (0,1,5,13))
    @testset "Ordinary native CZT first derivatives" begin
        for m in (0,1,7), n in (0,1,5,13), phase in (0.0,0.7,-9.6), step in (0.0,-0.43,7.3)
            x,xi = sin.(Float64.(1:m)),cos.(Float64.(1:m))
            saved = (copy(x),copy(xi))
            value, expected = reference(x,xi,phase,step,n)
            f = (x,xi,a,h) -> loss(x,xi,a,h,n)
            for evaluate in (f,prepared[n])
                @test evaluate(x,xi,phase,step) ≈ value atol=1e-10 rtol=1e-10
                actual = Enzyme.gradient(Enzyme.Reverse,evaluate,x,xi,phase,step)
                for (observed,wanted) in zip(actual,expected)
                    @test observed ≈ wanted atol=2e-8 rtol=2e-8
                end
            end
            @test (x,xi) == saved
        end
    end
    @testset "Ordinary native reverse reuses a retained CZT plan" begin
        for m in (1,7), n in (1,13), step in (0.0,-0.43,7.3)
            x,xi = sin.(Float64.(1:m)),cos.(Float64.(1:m))
            p = plan_czt(zeros(ComplexF64,m),(1.0,),(1,),(n,);
                a=cis(-0.7),w=cis(step),src_center=(1,),dst_center=(1,))
            factors = (copy(p.aw),copy(p.fft_fv),copy(p.wd))
            f = (x,xi) -> sum(abs2,p*complex.(x,xi))
            apply = prepare(CZTIntegrationChecks.reusable;want=:y,
                bound=(;template=zeros(ComplexF64,m),phase=0.7,step,n))
            frozen = (x,xi) -> sum(abs2,apply(complex.(x,xi)))
            for scale in (1.0,2.0)
                _,expected = reference(scale*x,scale*xi,0.7,step,n)
                for evaluate in (f,frozen)
                    dx,dxi = Enzyme.gradient(Enzyme.Reverse,evaluate,scale*x,scale*xi)
                    @test dx ≈ expected[1] atol=2e-8 rtol=2e-8
                    @test dxi ≈ expected[2] atol=2e-8 rtol=2e-8
                end
                @test (p.aw,p.fft_fv,p.wd) == factors
            end
        end
    end
end
end
