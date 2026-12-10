# Ordinary Enzyme/FFTA versus generated native Fourier adapters.
# Run with the root test dependencies; see README.md.
using ReactiveKernels, AbstractFFTs, FFTA, Enzyme, DifferentiationInterface, LinearAlgebra, Statistics, Test, SHA
const source_path = joinpath(@__DIR__, "bluestein.jl")
source = read(source_path, String)
println("source_sha256=", bytes2hex(sha256(read(source_path))))
source = replace(source, "using ADTypes: AutoEnzyme" => "using DifferentiationInterface: AutoEnzyme")
module FFTBaseline end
module FFTCandidate end
baseline = "raw_fft(x) = AbstractFFTs.fft(x)\nraw_bfft(x) = AbstractFFTs.bfft(x)\n" * replace(source, "AbstractFFTs.fft(" => "raw_fft(", "AbstractFFTs.bfft(" => "raw_bfft(")
Base.include_string(FFTBaseline, baseline, source_path)
Base.include_string(FFTCandidate, source, source_path)
function blocktime(f; blocks=9, repetitions=30)
    samples = Float64[]
    for _ in 1:blocks
        push!(samples, @elapsed(for _ in 1:repetitions; f(); end) / repetitions)
    end
    median(samples)
end
const backend = AutoEnzyme(;mode=Enzyme.Reverse)
for (n,M) in ((46,45),(200,200),(800,800),(3200,3200))
    c = [sin(0.37k)/(1+0.02k) for k in 1:M]
    tw = [cos(0.19t) for t in 1:n]
    plan = FFTCandidate.gp_bluestein_plan(true,0,M,8.039532,0.0,n)
    expected = transpose(FFTCandidate.ref_basis(0,M,8.039532,0.0,n))*tw
    args=(true,0,M,n,plan,c,tw)
    prepared=Any[]
    for mod in (FFTBaseline,FFTCandidate)
        t=@elapsed p=prepare_ad(mod.bluestein_loss,backend,args...;active=:c,want=:loss)
        g=ad_gradient(p,args...)
        @test g ≈ expected rtol=1e-8 atol=1e-8
        report=ad_derivative_report(p,args...)
        fallbacks=count(pair->last(pair).kind===:enzyme_runtime_fallback,report.unstable)
        println((n=n,M=M,variant=string(mod),prepare_seconds=t,error=maximum(abs.(g-expected)./(1 .+ abs.(expected))),unstable=length(report.unstable),runtime_fallbacks=fallbacks))
        push!(prepared,p)
    end
    gradients=[zeros(M),zeros(M)]
    for pass in 1:3
        for i in (isodd(pass) ? (1,2) : (2,1))
            p=prepared[i];g=gradients[i]
            f=()->ad_value_and_gradient!(p,g,args...)
            f()
            println((n=n,M=M,pass=pass,variant=i==1 ? "ordinary" : "rule",seconds=blocktime(f),bytes=@allocated(f()),load1=Sys.loadavg()[1]))
        end
    end
end
