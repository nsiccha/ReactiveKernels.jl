module CppViewTests

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source

# `view(v, a:b)` of a vector in C++ (snag `rkppl-portable-c-480e6ade`): a
# declared array `b[1:K]` of ReactiveKernelsPPL reads its packed block so.

@kernel window_sum(x::Vector{Float64}, a::Int64, b::Int64) = begin
    y = sum(view(x, a:b))
end

@kernel window_scaled(x::Vector{Float64}, a::Int64, b::Int64, s::Float64) = begin
    z = s .* view(x, a:b)
end

@kernel window_write(x::Vector{Float64}) = begin
    y = begin
        w = view(x, 1:2)
        w[1] = 0.0
        sum(w)
    end
end

# A package's input check that has a C++ translation runs as one; a check with
# none refuses the plan (`test_cpp_declarations.jl`).
@kernel checked_total(x::Vector{Float64}) = begin
    y = sum(x)
end
function require_nonempty(x)
    isempty(x) && throw(ArgumentError("an empty vector"))
    nothing
end
ReactiveKernels.input_check!(checked_total, :x, require_nonempty, :x)
function ReactiveKernels._cpp_external_call(ctx, ::typeof(require_nonempty), args)
    x = ReactiveKernels._cpp_value(ctx, only(args))
    ReactiveKernels._cpp_guard!(ctx, "rk_cpp::length($(x.code)) == 0", 1,
        "std::invalid_argument(\"an empty vector\")")
    ReactiveKernels._CppValue("", Nothing)
end

@testset "C++ view of a vector and translated input checks" begin
    @test_throws CppEmissionError cpp_source(window_write; want=:y, runtime=:portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted functions"
    else
        unit = join((cpp_source(window_sum; want=:y, name=:window_sum, runtime=:portable),
                     cpp_source(window_scaled; want=:z, name=:window_scaled, runtime=:portable),
                     cpp_source(checked_total; want=:y, name=:checked_total, runtime=:portable)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "view.cpp"), joinpath(dir, "view." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                x = [0.5, -1.25, 2.0, 3.5, 4.0]
                window, scaled, checked =
                    (Libdl.dlsym(handle, s) for s in (:window_sum, :window_scaled, :checked_total))
                total(a, b, out) = ccall(window, Cint, (Ptr{Cdouble}, Int64, Int64, Int64, Ref{Cdouble}),
                    x, length(x), a, b, out)
                out = Ref(NaN)
                for (a, b) in ((1, 5), (2, 4), (3, 3), (4, 3), (6, 5))
                    @test total(a, b, out) == 0
                    @test out[] == sum(view(x, a:b))
                end
                # Outside the vector: the bounds error, where `view` throws.
                for (a, b) in ((0, 2), (4, 6))
                    @test_throws BoundsError view(x, a:b)
                    out[] = 7.0
                    @test total(a, b, out) == 3
                    @test out[] == 7.0
                end
                z, n = zeros(3), Ref{Int64}(0)
                @test ccall(scaled, Cint, (Ptr{Cdouble}, Int64, Int64, Int64, Cdouble, Ptr{Cdouble},
                    Int64, Ref{Int64}), x, length(x), 2, 4, 2.0, z, length(z), n) == 0
                @test n[] == 3 && z == 2.0 .* view(x, 2:4)
                @test ccall(checked, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), x, length(x), out) == 0
                @test out[] == sum(x)
                out[] = 7.0
                @test_throws ArgumentError prepare(checked_total; want=:y)(Float64[])
                @test ccall(checked, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), x, 0, out) == 1
                @test out[] == 7.0
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
