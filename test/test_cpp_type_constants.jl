module CppTypeConstantsTests

using ReactiveKernels, Test, Libdl

@kernel properties64(x::Float64) = begin
    result = [zero(x), one(x), floatmax(x), inv(x)]
end
@kernel properties32(x::Float32) = begin
    result = [zero(Float32), one(x), floatmax(Float32), inv(x)]
end
@kernel reciprocal_integer(x::Int64) = begin result = inv(x) end
@kernel tuple_ends(x::Float64) = begin
    result = begin
        pair = (x, one(x))
        first(pair) + last(pair) + pair[1]
    end
end
@traceable algorithm_threshold() = 64
@kernel owned_threshold(x::Float64) = begin
    result = x < algorithm_threshold() ? x : 0.0
end
const MODEL_CONFIGURATION = 3.5
@traceable configured_helper(x) = x + MODEL_CONFIGURATION
@kernel captured_configuration(x::Float64) = begin result = configured_helper(x) end

@testset "C++ scalar type properties and recorded algorithm literals" begin
    @test ReactiveKernels._LOGRISING_PRODUCT_MAX == ReactiveKernels._logrising_product_max() == 64
    @test ReactiveKernels._LOGRISING_SHAPE_MAX == ReactiveKernels._logrising_shape_max() == 1073741824.0
    @test ReactiveKernels._LOGRISING_FLOAT32_MAX === ReactiveKernels._logrising_float32_max() === floatmax(Float32)
    @test ReactiveKernels._LOGRISING_STIRLING_MIN == ReactiveKernels._logrising_stirling_min() == 256
    @test ReactiveKernels._LOGRISING_SHORT_MAX == ReactiveKernels._logrising_short_max() == 32
    @test ReactiveKernels._LOGRISING_LARGE64 === ReactiveKernels._logrising_large64() ===
        2 * ReactiveKernels._logrising_product_max() / cbrt(eps(Float64))
    @test ReactiveKernels._LOGRISING_LARGE32 ===
        2 * ReactiveKernels._logrising_product_max() / cbrt(eps(Float32))
    # The recorded literal is the Float32 threshold as a Float64.
    @test ReactiveKernels._logrising_large32() === Float64(ReactiveKernels._LOGRISING_LARGE32)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            @test_throws CppEmissionError cpp_source(captured_configuration; want = :result, runtime)
            @test_throws CppEmissionError cpp_source(prepare(properties64; want = :result, bound = (x = 2.0,)).plan; runtime)
            sources = [cpp_source(spec; want = :result, name, runtime) for (spec,name) in
                ((properties64,:properties64),(properties32,:properties32),
                 (reciprocal_integer,:reciprocal_integer),(tuple_ends,:tuple_ends),
                 (owned_threshold,:owned_threshold))]
            mktempdir() do dir
                source = joinpath(dir,"properties.cpp")
                library = joinpath(dir,"properties." * Libdl.dlext)
                write(source,join(sources,"\n"))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
                handle = Libdl.dlopen(library)
                try
                    f64,f32 = Libdl.dlsym(handle,:properties64),Libdl.dlsym(handle,:properties32)
                    count=Ref{Int64}(0)
                    for x in (-Inf,-0.0,0.0,3.0,Inf,NaN)
                        out=zeros(4)
                        n=if runtime === :portable
                            @test ccall(f64,Cint,(Cdouble,Ptr{Cdouble},Int64,Ref{Int64}),x,out,4,count)==0
                            count[]
                        else
                            ccall(f64,Int64,(Cdouble,Ptr{Cdouble},Int64),x,out,4)
                        end
                        @test n==4
                        @test isequal(out,prepare(properties64; want=:result)(x))
                        y=Float32(x);out32=zeros(Float32,4)
                        n=if runtime === :portable
                            @test ccall(f32,Cint,(Cfloat,Ptr{Cfloat},Int64,Ref{Int64}),y,out32,4,count)==0
                            count[]
                        else
                            ccall(f32,Int64,(Cfloat,Ptr{Cfloat},Int64),y,out32,4)
                        end
                        @test n==4
                        @test isequal(out32,prepare(properties32; want=:result)(y))
                    end
                    reciprocal=Libdl.dlsym(handle,:reciprocal_integer)
                    result=Ref(0.0)
                    for x in (Int64(-3),Int64(0),Int64(2),typemax(Int64))
                        actual=if runtime === :portable
                            @test ccall(reciprocal,Cint,(Int64,Ref{Cdouble}),x,result)==0
                            result[]
                        else
                            ccall(reciprocal,Cdouble,(Int64,),x)
                        end
                        @test isequal(actual,inv(x))
                    end
                    for (name,kernel) in ((:tuple_ends,tuple_ends),(:owned_threshold,owned_threshold)), x in (-2.0,63.0,64.0,100.0)
                        fn=Libdl.dlsym(handle,name)
                        actual=if runtime === :portable
                            @test ccall(fn,Cint,(Cdouble,Ref{Cdouble}),x,result)==0
                            result[]
                        else
                            ccall(fn,Cdouble,(Cdouble,),x)
                        end
                        @test actual==prepare(kernel; want=:result)(x)
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
