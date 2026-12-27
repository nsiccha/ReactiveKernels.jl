module CppPositionsTests
# `any`, `all`, `argmin`, `argmax`, `findmin` and `findmax` along a dimension in
# C++: each kernel of the shared fixture compiled and compared with its native
# `prepare`.
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError
include("../../ReactiveKernels/test/fixtures/reductions_along_dimension.jl")

@kernel along_position(x::Matrix{Float64}, i::Int64) = begin
    at = argmin(x; dims = 2)[i]
    out = [x[at] + at[2]]
end
@kernel along_axis_given(x::Matrix{Float64}, d::Int64) = begin
    out = vec(maximum(getindex.(argmin(x; dims = d), 1); dims = 1)) .* 1.0
end

struct VectorIn; data::Ptr{Float64}; length::Int64; end
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct VectorOut; data::Ptr{Float64}; capacity::Int64; length::Int64; end
given_in(x::Vector{Float64}) = VectorIn(pointer(x), length(x))
given_in(x::Matrix{Float64}) = MatrixIn(pointer(x), size(x)...)
given_in(x::Number) = x

function called(fn, args)
    buffer = fill(NaN, 64)
    GC.@preserve buffer args begin
        out = Ref((VectorOut(pointer(buffer), 64, -1),))
        status = ccall(fn, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), Ref(map(given_in, args)), out)
        status, status == 0 ? buffer[1:out[][1].length] : nothing
    end
end

# A kernel of vectors only takes each one's pointer and length.
function called(fn, (x,)::Tuple{Vector{Float64}})
    buffer, n = fill(NaN, 64), Ref{Int64}(-1)
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Int64}), x, length(x), buffer, 64, n)
    status, status == 0 ? buffer[1:n[]] : nothing
end

@testset "reductions along a dimension in C++" begin
    @test_throws CppEmissionError cpp_source(along_axis_given; want = :out, name = :given, runtime = :portable)
    kernels = Dict{Symbol,Any}(name => kernel for (name, kernel, _) in ALONG_CASES)
    kernels[:along_position] = along_position
    for (name, kernel) in kernels
        @test occursin(string(name), cpp_source(kernel; want = :out, name, runtime = :portable))
    end
    # The runtime with exceptions takes vectors only.
    @test occursin("along_vector", cpp_source(along_vector; want = :out, name = :along_vector, runtime = :exceptions))
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join((cpp_source(kernel; want = :out, name, runtime = :portable) for (name, kernel) in kernels), "\n"))
        run(`c++ -std=c++17 -O1 -fPIC -shared -fno-exceptions -Wall -Werror $file -o $library`)
        handle = Libdl.dlopen(library)
        symbol(name) = Libdl.dlsym(handle, name)
        for (name, kernel, args) in ALONG_CASES
            @test isequal(called(symbol(name), args), (0, prepare(kernel; want = :out)(args...)))
        end
        @test called(symbol(:along_position), ([3.0 1.0; 2.0 5.0], 2)) == (0, [3.0])
        # A row or vector without entries has no smallest one: an error in Julia too.
        @test called(symbol(:along_positions), (zeros(3, 0),))[1] == 1
        @test called(symbol(:along_vector), (Float64[],))[1] == 1
        @test called(symbol(:along_positions), (zeros(0, 0),)) == (0, Float64[])
        @test called(symbol(:along_truth), (zeros(2, 0), 1.0)) == (0, [0.0, 0, 1, 1, 0, 0])
        Libdl.dlclose(handle)
    end
end
end
