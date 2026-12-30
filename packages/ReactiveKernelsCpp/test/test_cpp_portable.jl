module CppPortableTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source

@traceable portable_alias(a) = a

@kernel aliases(n::Int64, theta::Float64) = begin
    result = begin
        a = zeros(n)
        b = portable_alias(a)
        if n > 0
            b[1] = theta
        end
        c = copy(a)
        if n > 0
            c[1] += 1.0
        end
        sum(a) + sum(c)
    end
end

@kernel guarded(x::Vector{Float64}, active::Bool, index::Int64, theta::Float64) = begin
    result = active ? x[index] + sqrt(theta) : 0.0
end

@kernel tuple_error(x::Vector{Float64}, theta::Float64) = begin
    result = begin
        a, b = (x[1], log(theta))
        a + b
    end
end

@kernel mutable_scan(x::Vector{Float64}) = begin
    initial = zeros(1)
    ys = scan(x; init = initial) do carry, item
        updated = begin
            next = copy(carry)
            next[1] += item
            next
        end
        (updated, updated[1])
    end
    total = sum(ys)
end

@kernel trajectory(x::Vector{Float64}, a::Float64) = begin
    ys = scan(x; init = 0.0) do carry, item
        next = a * carry + item
        (next, next)
    end
end

@kernel input_vector(x::Vector{Float64}) = begin
    y = x
end

@kernel range_history(n::Int64, a::Float64) = begin
    indices = 2:n
    ys = scan(indices; init = 0.0, history = [a]) do carry, i, earlier
        (carry, earlier[i - 1] + a)
    end
    total = sum(ys)
end

@kernel included_scan(n::Int64) = begin
    ys = scan(1:n; init = 0.0, include_init = true) do carry, i
        (carry, carry)
    end
    total = sum(ys)
end

@traceable integer_generator_sum(x) = sum(item for item in x)
@kernel generator_sum(x::Vector{Int64}) = begin
    total = integer_generator_sum(x)
end

@kernel unseeded_sum(x::Vector{Float64}) = begin
    total = sum(x[i] for i in eachindex(x))
end

@kernel filtered_sum(x::Vector{Float64}, first::Int64) = begin
    total = sum(sqrt(x[i]) for i in eachindex(x) if i >= first)
end

@kernel filtered_identity(n::Int64, first::Int64) = begin
    total = sum(i for i in 1:n if i >= first)
end

@kernel guarded_sum(s::Float64, x::Vector{Float64}) = begin
    result = s <= 0.0 ? 0.0 : sum(s * x[i] for i in eachindex(x))
end

@kernel sum_in_loop(s::Float64, x::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for k in 1:length(x)
            total += guarded_sum(s * k, x)
        end
        total
    end
end

@kernel broadcast_int_cmp(x::Vector{Float64}) = begin
    pos = x .> 0
    total = Float64(sum(pos)) + (1.0, 2.5, 4.0)[end] + (1.0, 2.5, 4.0)[begin]
end

@testset "Portable C++ status and call-owned storage" begin
    sources = [
        cpp_source(aliases; want = :result, name = :portable_aliases, runtime = :portable),
        cpp_source(guarded; want = :result, name = :portable_guarded, runtime = :portable),
        cpp_source(tuple_error; want = :result, name = :portable_tuple, runtime = :portable),
        cpp_source(mutable_scan; want = :total, name = :portable_mutable_scan, runtime = :portable),
        cpp_source(trajectory; want = :ys, name = :portable_trajectory, runtime = :portable),
        cpp_source(input_vector; want = :y, name = :portable_input, runtime = :portable),
        cpp_source(range_history; want = :total, name = :portable_range_history, runtime = :portable),
        cpp_source(range_history; want = :indices, name = :portable_range, runtime = :portable),
        cpp_source(included_scan; want = :total, name = :portable_included_scan, runtime = :portable),
        cpp_source(generator_sum; want = :total, name = :portable_generator_sum, runtime = :portable),
        cpp_source(unseeded_sum; want = :total, name = :portable_unseeded_sum, runtime = :portable),
        cpp_source(filtered_sum; want = :total, name = :portable_filtered_sum, runtime = :portable),
        cpp_source(filtered_identity; want = :total, name = :portable_filtered_identity, runtime = :portable),
        cpp_source(sum_in_loop; want = :result, name = :portable_sum_in_loop, runtime = :portable),
    ]
    @test all(s -> !occursin("throw ", s) && !occursin("std::vector", s), sources)
    @test all(s -> !occursin("__RK_CPP_ERROR_RETURN__", s), sources)
    @test occursin("rk_context.error", sources[2])
    @test occursin("for (int64_t", sources[4])
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for portable ABI checks"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "portable.cpp"), joinpath(dir, "portable." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                aliasptr = Libdl.dlsym(handle, :portable_aliases)
                guardptr = Libdl.dlsym(handle, :portable_guarded)
                tupleptr = Libdl.dlsym(handle, :portable_tuple)
                scanptr = Libdl.dlsym(handle, :portable_mutable_scan)
                trajectoryptr = Libdl.dlsym(handle, :portable_trajectory)
                inputptr = Libdl.dlsym(handle, :portable_input)
                rangehistptr = Libdl.dlsym(handle, :portable_range_history)
                rangeptr = Libdl.dlsym(handle, :portable_range)
                includedptr = Libdl.dlsym(handle, :portable_included_scan)
                generatorptr = Libdl.dlsym(handle, :portable_generator_sum)
                unseededptr = Libdl.dlsym(handle, :portable_unseeded_sum)
                filteredptr = Libdl.dlsym(handle, :portable_filtered_sum)
                identityptr = Libdl.dlsym(handle, :portable_filtered_identity)
                nestedptr = Libdl.dlsym(handle, :portable_sum_in_loop)
                output = Ref(-99.0)
                for n in (0, 1, 7), theta in (-1.0, 0.0, 2.0)
                    @test ccall(aliasptr, Cint, (Int64, Cdouble, Ref{Cdouble}), n, theta, output) == 0
                    @test output[] == prepare(aliases; want = :result)(n, theta)
                end
                for (x, active, index, theta, status) in (
                    (Float64[], false, 1, -1.0, 0),
                    (Float64[], true, 1, -1.0, 3),
                    ([2.0], true, 1, -1.0, 4),
                    ([2.0], true, 1, 4.0, 0))
                    output[] = -99.0
                    @test ccall(guardptr, Cint, (Ptr{Cdouble}, Int64, Bool, Int64, Cdouble, Ref{Cdouble}),
                        x, length(x), active, index, theta, output) == status
                    @test output[] == (status == 0 ? prepare(guarded; want = :result)(x, active, index, theta) : -99.0)
                end
                @test ccall(tupleptr, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                    Float64[], 0, -1.0, output) == 3
                for n in (0, 1, 7, 31)
                    x = collect(1.0:n)
                    before = copy(x)
                    @test ccall(scanptr, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), x, n, output) == 0
                    @test output[] ≈ prepare(mutable_scan; want = :total)(x)
                    count = Ref(Int64(-1))
                    @test ccall(trajectoryptr, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                        x, n, 0.7, C_NULL, 0, count) == 0
                    @test count[] == n
                    result = zeros(n)
                    @test ccall(trajectoryptr, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                        x, n, 0.7, result, n, count) == 0
                    @test result ≈ prepare(trajectory; want = :ys)(x, 0.7)
                    @test ccall(inputptr, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        x, n, result, n, count) == 0
                    @test result == x
                    @test x == before
                    if n > 0
                        @test ccall(trajectoryptr, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                            x, n, 0.7, result, n - 1, count) == 6
                    end
                end
                @test ccall(aliasptr, Cint, (Int64, Cdouble, Ref{Cdouble}), -1, 1.0, output) == 2
                output[] = -99.0
                @test ccall(includedptr, Cint, (Int64, Ref{Cdouble}), typemax(Int64), output) == 8
                @test output[] == -99.0
                integers = Int64[typemax(Int64), 1]
                integer_result = Ref(Int64(0))
                @test ccall(generatorptr, Cint, (Ptr{Int64}, Int64, Ref{Int64}),
                    integers, length(integers), integer_result) == 0
                @test integer_result[] == typemin(Int64)
                @test ccall(generatorptr, Cint, (Ptr{Int64}, Int64, Ref{Int64}),
                    Int64[], 0, integer_result) == 0
                @test integer_result[] === Int64(0)
                for (n, start) in ((0, 1), (3, 5), (5, 2))
                    @test ccall(identityptr, Cint, (Int64, Int64, Ref{Int64}),
                        n, start, integer_result) == 0
                    @test integer_result[] === sum(i for i in 1:n if i >= start)
                end
                for x in ([-0.0], [1.5, 0.25], collect(1.0:32.0))
                    @test ccall(unseededptr, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        x, length(x), output) == 0
                    @test output[] === sum(x[i] for i in eachindex(x))
                    for s in (-0.5, 0.75)
                        @test ccall(nestedptr, Cint, (Cdouble, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                            s, x, length(x), output) == 0
                        @test output[] == max(0.0, s) * sum(eachindex(x)) * sum(x)
                    end
                end
                # The invalid square root is never reached when its index is rejected.
                x = [-1.0, -0.0, 4.0]
                @test ccall(filteredptr, Cint, (Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}),
                    x, length(x), 2, output) == 0
                @test output[] === 2.0
                output[] = -99.0
                @test ccall(unseededptr, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}),
                    Float64[], 0, output) == 10
                @test output[] == -99.0
                @test ccall(filteredptr, Cint, (Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}),
                    x, length(x), 4, output) == 10
                @test output[] == -99.0
                for n in (0, 1, 7)
                    @test ccall(rangehistptr, Cint, (Int64, Cdouble, Ref{Cdouble}), n, 0.5, output) == 0
                    @test output[] == prepare(range_history; want = :total)(n, 0.5)
                    result = zeros(Int64, max(0, n - 1))
                    count = Ref(Int64(-1))
                    @test ccall(rangeptr, Cint, (Int64, Cdouble, Ptr{Int64}, Int64, Ref{Int64}),
                        n, 0.5, result, length(result), count) == 0
                    @test result == collect(2:n)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
    cmp_src = cpp_source(broadcast_int_cmp; want = :total, name = :portable_cmp, runtime = :portable)
    @test !occursin("integer_float_compare", cmp_src)
    if compiler !== nothing
        mktempdir() do dir
            file, library = joinpath(dir, "cmp.cpp"), joinpath(dir, "cmp." * Libdl.dlext)
            write(file, cmp_src)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                ptr = Libdl.dlsym(handle, :portable_cmp)
                x = [-1.5, 0.0, 2.0, 3.5]
                out = Ref(-99.0)
                @test ccall(ptr, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), x, length(x), out) == 0
                @test out[] == prepare(broadcast_int_cmp; want = :total)(x)
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# Declared for any storage, so that a view fits too; the exported program takes a dense array.
@kernel open_storage(w::AbstractVector{Float64}, X::AbstractMatrix{Float64}) = begin
    value = sum(X * w) + w[1]
    return value
end
@kernel open_vector(w::AbstractVector{Float64}) = begin value = sum(w) + w[1] end
@kernel open_number(x::Real) = begin value = 2 * x end
@kernel open_elements(x::AbstractVector) = begin value = sum(x) end
@kernel open_real_elements(x::AbstractVector{Real}) = begin value = sum(x) end
const DENSE_STORAGE = (; w = Vector{Float64}, X = Matrix{Float64})

@testset "an input declared for any storage is taken as a dense array" begin
    for runtime in (:exceptions, :portable)
        # The plain form takes no matrix.
        have = runtime === :portable ? (; kernel = open_storage, types = DENSE_STORAGE) :
            (; kernel = open_vector, types = (; w = Vector{Float64}))
        @test cpp_source(have.kernel; runtime) == cpp_source(have.kernel; have.types, runtime)
        # What the caller names counts, also where the kernel does not take it.
        @test_throws "its C++ operand represents Vector{Float32}" cpp_source(have.kernel; runtime, types = (; w = Vector{Float32}))
        for kernel in (open_number, open_elements, open_real_elements)
            @test_throws CppEmissionError cpp_source(kernel; runtime)
        end
        @test_throws CppEmissionError cpp_source(have.kernel; runtime, types = (; w = AbstractVector{Float64}))
    end
end

end
