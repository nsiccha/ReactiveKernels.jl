module CppDigammaTests
using ReactiveKernels, ReactiveKernelsCpp, SpecialFunctions, Test, Libdl
include("../../../test/cpp_test_helpers.jl")

@kernel digamma_probe(x::Float64) = begin
    y = digamma(x)
end

@testset "C++ digamma through Boost.Math" begin
    compiler = Sys.which("c++")
    header = "boost/math/special_functions/digamma.hpp"
    boost_flags, boost = cpp_boost(header; compiler)
    values = [-1000000.5, -100.25, -2.5, -1.25, -0.5, -0.1, -1e-5,
              1e-10, 0.1, 1.0, 1.4616321449683623, 2.0, 8.0, 1e10, 1e300,
              -3.0, -2.0, -1.0, -0.0, 0.0, Inf, NaN]
    for runtime in (:exceptions, :portable)
        source = cpp_source(digamma_probe; want=:y, name=:digamma_probe, runtime)
        @test occursin("boost/math/special_functions/digamma.hpp", source)
        @test occursin("RK_CPP_THIRD_PARTY_NOTICE", source)
        @test occursin("Copyright John Maddock 2006.", source)
        if compiler === nothing
            @test_skip "C++17 compiler unavailable"
            continue
        end
        if !boost
            @test_skip cpp_boost_skip(header)
            continue
        end
        mktempdir() do dir
            file, library = joinpath(dir,"probe.cpp"), joinpath(dir,"probe."*Libdl.dlext)
            write(file,source)
            flags = copy(boost_flags)
            runtime === :portable && push!(flags,"-fno-exceptions")
            run(`$compiler -std=c++17 -O2 -fPIC -shared $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                f = Libdl.dlsym(handle,:digamma_probe)
                for x in values
                    expected = digamma(x)
                    actual = if runtime === :portable
                        out = Ref(NaN)
                        @test ccall(f,Cint,(Cdouble,Ref{Cdouble}),x,out)==0
                        out[]
                    else
                        ccall(f,Cdouble,(Cdouble,),x)
                    end
                    if isfinite(expected)
                        @test actual ≈ expected rtol=2e-13 atol=2e-14
                    else
                        @test isequal(actual,expected)
                    end
                end
                if runtime === :portable
                    out=Ref(NaN)
                    @test ccall(f,Cint,(Cdouble,Ref{Cdouble}),-Inf,out)==4
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
end
