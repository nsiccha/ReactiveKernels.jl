module CppComplexABITests
using ReactiveKernels, Test, Libdl

@kernel complex_parts(z, x) = begin
    result = (z, copy(x), nothing)
end
@kernel complex_write(x::Vector{ComplexF64}) = begin
    result = begin
        x[1] = complex(1.0, 0.0)
        x
    end
end
@kernel range_checkpoint(a::Int, b::Int) = begin
    checkpoint = (a:b, nothing)
    total = begin
        acc = 0
        for i in checkpoint[1]
            acc += i
        end
        acc
    end
end

struct InVector{T}
    data::Ptr{T}
    length::Int64
end
struct OutVector{T}
    data::Ptr{T}
    capacity::Int64
    length::Int64
end
struct ComplexInput{T}
    re::T
    im::T
    xre::InVector{T}
    xim::InVector{T}
end
struct ComplexOutput{T}
    re::T
    im::T
    xre::OutVector{T}
    xim::OutVector{T}
    unused::UInt8
end
struct RangeInput
    first::Int64
    last::Int64
    unused::UInt8
end

function roundtrip(handle, ::Type{T}, symbol) where T
    f = Libdl.dlsym(handle,symbol)
    @testset "$T complex C records" begin
        for n in (0,1,7,127)
            x, xi = T.(sin.(1:n)), T.(cos.(1:n))
            y, yi = fill(T(-123),n), fill(T(-456),n)
            saved = (copy(x),copy(xi))
            GC.@preserve x xi y yi begin
                input = Ref(ComplexInput(T(Inf),T(-0.0),InVector(pointer(x),n),InVector(pointer(xi),n)))
                output = Ref(ComplexOutput(T(0),T(0),OutVector(pointer(y),n,-1),OutVector(pointer(yi),n,-1),0x00))
                @test ccall(f,Cint,(Ptr{Cvoid},Ptr{Cvoid}),input,output) == 0
                @test isequal(output[].re,T(Inf)) && isequal(output[].im,T(-0.0))
                @test output[].xre.length == output[].xim.length == n
                @test y == x && yi == xi && (x,xi) == saved
                input[] = ComplexInput(T(1),T(2),InVector(pointer(x),n),InVector(pointer(xi),n+1))
                before = output[]
                @test ccall(f,Cint,(Ptr{Cvoid},Ptr{Cvoid}),input,output) == 1
                @test output[] === before && y == x && yi == xi
            end
        end
    end
end

@testset "Complex and range checkpoint C ABI" begin
    @test_throws CppEmissionError cpp_source(complex_write;want=:result,runtime=:portable)
    sources = [cpp_source(complex_parts;types=(Complex{T},Vector{Complex{T}}),
        want=:result,name=Symbol(:complex_,tag),runtime=:portable) for (T,tag) in ((Float32,:f32),(Float64,:f64))]
    push!(sources,cpp_source(range_checkpoint;have=:checkpoint,want=:total,
        types=(Tuple{UnitRange{Int},Nothing},),name=:range_resume,runtime=:portable))
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "C++ compiler is needed for complex C ABI checks"
    else
        mktempdir() do dir
            file, library = joinpath(dir,"kernel.cpp"), joinpath(dir,"kernel."*Libdl.dlext)
            write(file,join(sources,"\n"))
            run(`$compiler -std=c++17 -O1 -fno-exceptions -shared -fPIC $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                roundtrip(handle,Float32,:complex_f32)
                roundtrip(handle,Float64,:complex_f64)
                f = Libdl.dlsym(handle,:range_resume)
                for r in (1:0,3:3,-5:7,1:127)
                    input = Ref(RangeInput(first(r),last(r),0x00))
                    output = Ref(Int64(-1))
                    @test ccall(f,Cint,(Ptr{Cvoid},Ptr{Cvoid}),input,output) == 0
                    @test output[] == sum(r)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
end
