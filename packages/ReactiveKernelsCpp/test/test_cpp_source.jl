module CppSourceTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError

@kernel recurrence(x::Vector{Float64}, a::Float64) = begin
    trajectory = begin
        out = zeros(length(x))
        carry = 0.0
        for i in eachindex(x)
            carry = a * carry + x[i]
            out[i] = carry
        end
        out
    end
    total = sum(trajectory)
end

@kernel scanned(x::Vector{Float64}, a::Float64) = begin
    ys = scan(x; init = 0.0) do carry, item
        next = a * carry + item
        (next, next)
    end
    total = sum(ys)
end

@kernel history(x::Vector{Float64}, seeds::Vector{Float64}, a::Float64) = begin
    ys = scan(eachindex(x); init = 0.0, history = seeds) do carry, t, earlier
        next = a * earlier[t] + x[t] + earlier[t + length(seeds)]
        (carry, next)
    end
    total = sum(ys)
end

@kernel plated(x::Vector{Float64}, a::Float64) = begin
    ys = plate(x, Ref(a)) do item, a
        item > 0.0 ? a * log(item) : 0.0
    end
    total = sum(ys)
end

# Ragged row lengths and empty rows remain data inside two runtime loops.
@kernel ragged(x::Vector{Float64}, offsets::Vector{Int64}, a::Float64) = begin
    total = begin
        answer = 0.0
        for row in 1:(length(offsets) - 1)
            carry = 0.0
            for j in offsets[row]:(offsets[row + 1] - 1)
                carry = a * carry + x[j]
            end
            answer += carry
        end
        answer
    end
end

@kernel lazy(x::Vector{Float64}, active::Bool) = begin
    y = active ? log(x[1]) : 0.0
end

@kernel halved(x::Float64) = begin
    y = begin
        s = x
        while s > 1.0
            s /= 2.0
        end
        s
    end
end

@kernel bool_storage(n::Int64) = begin
    total = begin
        a = zeros(Bool, n)
        a[1] = true
        snapshot = a[1]
        a[1] = false
        sum(a) + (snapshot ? 1 : 0)
    end
end

@kernel owned_alias(n::Int64) = begin
    y = begin
        x = zeros(n)
        alias = x
        alias[1] = 2.0
        sum(x)
    end
end

# A kernel refuses a statement that writes into an input; a function whose name
# does not say that it writes is found by the translation.
@traceable function written_in_borrowed_write(x)
    x[1] = 2.0
    sum(x)
end
@kernel borrowed_write(x::Vector{Float64}) = begin
    y = written_in_borrowed_write(x)
end

@testset "C++ source retains runtime numerical structure" begin
    sources = [
        cpp_source(recurrence; want = :total, name = :cpp_recurrence),
        cpp_source(recurrence; want = :trajectory, name = :cpp_trajectory),
        cpp_source(scanned; want = :total, name = :cpp_scan),
        cpp_source(history; want = :total, name = :cpp_history),
        cpp_source(plated; want = :total, name = :cpp_plate),
        cpp_source(ragged; want = :total, name = :cpp_ragged),
        cpp_source(lazy; want = :y, name = :cpp_lazy),
        cpp_source(halved; want = :y, name = :cpp_halved),
        cpp_source(bool_storage; want = :total, name = :cpp_bool_storage),
        cpp_source(owned_alias; want = :y, name = :cpp_owned_alias),
    ]
    @test occursin("rk_x_size", sources[1])
    @test occursin("for (", sources[1])
    @test occursin("for (int64_t", sources[3])
    @test occursin("while", cpp_source(halved; want = :y))
    @test_throws CppEmissionError cpp_source(borrowed_write; want = :y)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        mktempdir() do dir
            source = joinpath(dir, "kernels.cpp")
            library = joinpath(dir, "kernels." * Libdl.dlext)
            write(source, join(sources, "\n") * raw"""
            extern "C" int cpp_checked_lazy(const double* x, int64_t n, bool active, double* result) {
              try { *result = cpp_lazy(x, n, active); return 0; }
              catch (const std::out_of_range&) { return 1; }
              catch (const std::domain_error&) { return 2; }
            }
            """)
            run(`$compiler -std=c++17 -O1 -fPIC -shared $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                recptr = Libdl.dlsym(handle, :cpp_recurrence)
                scanptr = Libdl.dlsym(handle, :cpp_scan)
                histptr = Libdl.dlsym(handle, :cpp_history)
                plateptr = Libdl.dlsym(handle, :cpp_plate)
                ragptr = Libdl.dlsym(handle, :cpp_ragged)
                lazyptr = Libdl.dlsym(handle, :cpp_checked_lazy)
                outptr = Libdl.dlsym(handle, :cpp_trajectory)
                halfptr = Libdl.dlsym(handle, :cpp_halved)
                @test ccall(halfptr, Cdouble, (Cdouble,), 8.0) == 1.0
                boolptr = Libdl.dlsym(handle, :cpp_bool_storage)
                @test ccall(boolptr, Int64, (Int64,), 3) == 1
                # A write through the second name of an array is read through the first.
                @test ccall(Libdl.dlsym(handle, :cpp_owned_alias), Cdouble, (Int64,), 3) == prepare(owned_alias)(3) == 2.0
                native = prepare(recurrence; want = :total)
                native_history = prepare(history; want = :total)
                native_plate = prepare(plated; want = :total)
                for n in (0, 1, 3, 31), a in (0.0, 0.7, -0.4)
                    x = collect(range(0.5; step = 0.25, length = n))
                    before = copy(x)
                    expected = native(x, a)
                    @test ccall(recptr, Cdouble, (Ptr{Cdouble}, Int64, Cdouble), x, n, a) ≈ expected
                    @test ccall(scanptr, Cdouble, (Ptr{Cdouble}, Int64, Cdouble), x, n, a) ≈ expected
                    @test ccall(plateptr, Cdouble, (Ptr{Cdouble}, Int64, Cdouble), x, n, a) ≈ native_plate(x, a)
                    seeds = [2.0, 3.0]
                    @test ccall(histptr, Cdouble, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble),
                        x, n, seeds, length(seeds), a) ≈ native_history(x, seeds, a)
                    @test ccall(outptr, Int64, (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64),
                        x, n, a, C_NULL, 0) == n
                    output = zeros(n)
                    @test ccall(outptr, Int64, (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64),
                        x, n, a, output, n) == n
                    @test output ≈ prepare(recurrence; want = :trajectory)(x, a)
                    @test x == before
                end
                for (x, offsets) in ((Float64[], Int64[1]), (Float64[], Int64[1, 1, 1]),
                                     ([1., 2., 3.], Int64[1, 1, 3, 4]))
                    @test ccall(ragptr, Cdouble, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Cdouble),
                        x, length(x), offsets, length(offsets), 0.6) ≈ prepare(ragged; want = :total)(x, offsets, 0.6)
                end
                result = Ref(0.0)
                @test ccall(lazyptr, Cint, (Ptr{Cdouble}, Int64, Bool, Ref{Cdouble}), Float64[], 0, false, result) == 0
                @test result[] == 0.0
                @test ccall(lazyptr, Cint, (Ptr{Cdouble}, Int64, Bool, Ref{Cdouble}), Float64[], 0, true, result) == 1
                @test ccall(lazyptr, Cint, (Ptr{Cdouble}, Int64, Bool, Ref{Cdouble}), [-1.0], 1, false, result) == 0
                @test ccall(lazyptr, Cint, (Ptr{Cdouble}, Int64, Bool, Ref{Cdouble}), [-1.0], 1, true, result) == 2
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
