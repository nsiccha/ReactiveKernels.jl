module CppComplexABITests
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

@kernel complex_parts(z, x) = begin
    result = (z, copy(x), nothing)
end
# A kernel refuses a statement that writes into an input; a function whose name
# does not say that it writes is found by the translation.
@traceable function written_in_complex_write(x)
    x[1] = complex(1.0, 0.0)
    x
end
@kernel complex_write(x::Vector{ComplexF64}) = begin
    result = written_in_complex_write(x)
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

@kernel range_total(r) = result = 2.0 * sum(r)
@kernel range_second(r) = result = Float64(r[2])
@kernel range_pass(r) = result = (r, 1.0)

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

struct Endpoints{E}
    first::E
    last::E
end
struct RangePass{E}
    range::Endpoints{E}
    unit::Float64
end

# A range of `E` crosses as two `E` endpoints in both directions, and C++ holds
# them as `int64_t`. Clang refuses a narrowing initializer that GCC accepts, so
# the kernels are built with each compiler present.
function check_ranges(handle, ::Type{E}) where E
    call(name, r, output) = ccall(Libdl.dlsym(handle, Symbol(name, :_, E)), Cint, (Ptr{Cvoid}, Ptr{Cvoid}),
                                  Ref(Endpoints{E}(first(r), last(r))), output)
    top = E(min(widen(typemax(E)), typemax(Int64)))
    ranges = [E(2):E(5), E(5):E(4), E(0):E(1), top-E(2):top]
    E <: Signed && push!(ranges, E(-3):E(4), typemin(E):typemin(E)+E(1))
    for r in ranges
        total, second, passed = Ref(NaN), Ref(NaN), Ref(RangePass(Endpoints(E(7), E(7)), NaN))
        @test call(:range_total, r, total) == 0
        @test total[] == 2.0 * sum(r)
        @test call(:range_second, r, second) == (isempty(r) ? 3 : 0)
        @test isequal(second[], isempty(r) ? NaN : Float64(r[2]))
        @test call(:range_pass, r, passed) == 0
        @test passed[] === RangePass(Endpoints(first(r), last(r)), 1.0)
    end
    # An endpoint that no `int64_t` holds is an inexact conversion (status 7).
    E === UInt64 || return
    over = UInt64(typemax(Int64)) + 1
    for r in (UInt64(1):over, over:over+2, typemax(UInt64)-1:typemax(UInt64))
        for (name, output) in ((:range_total, Ref(0.5)), (:range_second, Ref(0.5)),
                               (:range_pass, Ref(RangePass(Endpoints(E(7), E(7)), 0.5))))
            before = output[]
            @test call(name, r, output) == 7
            @test output[] === before
        end
    end
end

@testset "Unit ranges of each integer type cross the C ABI" begin
    types = (Int64, Int32, UInt32, UInt64)
    sources = [cpp_source(kernel; types=(UnitRange{E},), want=:result, name=Symbol(name, :_, E), runtime=:portable)
               for E in types for (name, kernel) in pairs((; range_total, range_second, range_pass))]
    compilers = cpp_compilers()
    isempty(compilers) && @test_skip "C++ compiler is needed for range C ABI checks"
    for compiler in compilers
        mktempdir() do dir
            file, library = joinpath(dir,"ranges.cpp"), joinpath(dir,"ranges."*Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fno-exceptions -shared -fPIC $file -o $library`)
            Libdl.dlopen(handle -> foreach(E -> check_ranges(handle, E), types), library)
        end
    end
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
