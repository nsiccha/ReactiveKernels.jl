module CppNegativeBinomialTests

using Test, Libdl, ReactiveKernels, ReactiveKernelsCpp
import SpecialFunctions
using ReactiveKernelsDistributionKernels: DistributionKernelSources
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    negative_binomial2, dirichlet_multinomial_logdensity

@kernel scalar_density(observed::Int64, mu::Float64, phi::Float64) = begin
    result = negative_binomial2(mu,phi).logpdf(observed)
end
@kernel total_density(observed::Vector{Int64}, mu::Float64, phi::Float64) = begin
    terms = plate(observed) do y
        negative_binomial2(mu,phi).logpdf(y)
    end
    result = sum(terms)
end

@testset "Owned NB2 C++ emission and shared algorithm thresholds" begin
    # The DK caller must read the same recorded Stirling threshold as RK.
    @test DistributionKernelSources._logrising_stirling_min === ReactiveKernels._logrising_stirling_min
    dm = prepare(dirichlet_multinomial_logdensity)
    # The independent BigFloat oracle must retain high precision, rather than
    # call the model's owned Float64-returning derivative wrapper.
    lg = SpecialFunctions.loggamma
    for alpha in ([0.2,0.5,0.3],[255.0,256.0,257.0],[1e12,2e12,3e12])
        counts = [1,2,3]; n = sum(counts)
        reference = setprecision(BigFloat,256) do
            a = BigFloat.(alpha)
            Float64(lg(BigFloat(n+1))+lg(sum(a))-lg(sum(a)+n)+
                sum(lg(a[i]+counts[i])-lg(a[i])-lg(BigFloat(counts[i]+1)) for i in eachindex(a)))
        end
        @test dm(counts,n,alpha) ≈ reference rtol=2e-12 atol=2e-12
    end
    compiler=Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        scalar=prepare(scalar_density; want=:result)
        total=prepare(total_density; want=:result)
        for runtime in (:exceptions,:portable)
            source=cpp_source(scalar_density; want=:result,name=:nb2_scalar,runtime) *
                cpp_source(total_density; want=:result,name=:nb2_total,runtime)
            @test occursin("for (",source)
            mktempdir() do dir
                file=joinpath(dir,"nb2.cpp");library=joinpath(dir,"nb2." * Libdl.dlext)
                write(file,source)
                flags=runtime===:portable ? ["-fno-exceptions"] : String[]
                # The source includes Boost's digamma; a host without Boost on
                # its include path names a copy, as RK's C++ tests read it.
                boost=get(ENV,"RK_CPP_BOOST_INCLUDE","")
                isempty(boost) || append!(flags,["-isystem",boost])
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle=Libdl.dlopen(library)
                try
                    fn=Libdl.dlsym(handle,:nb2_scalar)
                    out=Ref(0.0)
                    for y in (0,1,16,17,32,33,48,49,64,65,250), phi in (0.125,1.5,240.0,256.0,1e12)
                        actual=if runtime===:portable
                            @test ccall(fn,Cint,(Int64,Cdouble,Cdouble,Ref{Cdouble}),y,5.0,phi,out)==0
                            out[]
                        else
                            ccall(fn,Cdouble,(Int64,Cdouble,Cdouble),y,5.0,phi)
                        end
                        @test actual ≈ scalar(y,5.0,phi) rtol=5e-13 atol=5e-12
                    end
                    for (y,mu,phi) in ((-1,2.5,1.5),(2,-1.0,1.5),(2,2.5,0.0),
                            (2,2.5,-1.0),(3,0.0,1.5),(0,0.0,2.0),(2,Inf,1.5))
                        actual=if runtime===:portable
                            @test ccall(fn,Cint,(Int64,Cdouble,Cdouble,Ref{Cdouble}),y,mu,phi,out)==0
                            out[]
                        else
                            ccall(fn,Cdouble,(Int64,Cdouble,Cdouble),y,mu,phi)
                        end
                        @test isequal(actual,scalar(y,mu,phi))
                    end
                    fn=Libdl.dlsym(handle,:nb2_total)
                    for n in (0,1,3,30), phi in (1.5,1e12)
                        counts=Int64[mod(17i,71) for i in 1:n];saved=copy(counts)
                        actual=if runtime===:portable
                            @test ccall(fn,Cint,(Ptr{Int64},Int64,Cdouble,Cdouble,Ref{Cdouble}),counts,n,5.0,phi,out)==0
                            out[]
                        else
                            ccall(fn,Cdouble,(Ptr{Int64},Int64,Cdouble,Cdouble),counts,n,5.0,phi)
                        end
                        @test actual ≈ total(counts,5.0,phi) rtol=5e-13 atol=1e-11
                        @test counts == saved
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
