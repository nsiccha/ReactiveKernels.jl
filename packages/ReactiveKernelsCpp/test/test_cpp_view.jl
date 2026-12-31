module CppViewTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source

# `view(v, a:b)` of a vector in C++ (snag `rkppl-portable-c-480e6ade`): a
# declared array `b[1:K]` of ReactiveKernelsPPL reads its packed block so.

@kernel window_sum(x::Vector{Float64}, a::Int64, b::Int64) = begin
    y = sum(view(x, a:b))
end

@kernel window_scaled(x::Vector{Float64}, a::Int64, b::Int64, s::Float64) = begin
    z = s .* view(x, a:b)
end

# A kernel refuses a statement that writes into an input; a function whose name
# does not say that it writes is found by the translation.
@traceable function written_in_window_write(x)
    w = view(x, 1:2)
    w[1] = 0.0
    sum(w)
end
@kernel window_write(x::Vector{Float64}) = begin
    y = written_in_window_write(x)
end

@kernel changed_range(values::Vector{Float64}) = begin
    result = begin
        parent = values .* 1.0
        window = view(parent, 1:2)
        parent[1] = 100.0
        sum(window)
    end
end

@kernel changed_indices(values::Vector{Float64}, positions::Vector{Int64}) = begin
    result = begin
        parent = values .* 1.0
        window = view(parent, positions)
        parent[1] = 100.0
        sum(window)
    end
end

@kernel growing_parent(values::Vector{Float64}) = begin
    result = begin
        parent = copy(values)
        window = view(parent, 1:2)
        push!(parent, 1.0)
        parent[1] = 100.0
        sum(window)
    end
end

@traceable function local_window(values)
    parent = values .* 2.0
    return view(parent, 2:length(parent))
end

@kernel escaped_window(values::Vector{Float64}) = begin
    result = sum(local_window(values))
end

@testset "C++ views read the current parent" begin
    for runtime in (:portable, :exceptions)
        @test_throws "push!" cpp_source(growing_parent; want=:result, runtime)
        compiler = Sys.which("c++")
        if compiler === nothing
            @test_skip "a C++17 compiler is needed to call the emitted functions"
            continue
        end
        kernels = (; changed_range, changed_indices, escaped_window)
        unit = join((cpp_source(kernel; want=:result, name, runtime) for (name, kernel) in pairs(kernels)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "live.cpp"), joinpath(dir, "live." * Libdl.dlext)
            write(file, unit)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for values in ([1.0, 2.0, 3.0], [0.5, -2.5, 5.5, 1.0])
                    for name in (:changed_range, :escaped_window)
                        entry = Libdl.dlsym(handle, name)
                        expected = prepare(kernels[name]; want=:result)(values)
                        if runtime === :portable
                            result = Ref(NaN)
                            @test ccall(entry, Cint, (Ptr{Float64}, Int64, Ref{Float64}),
                                values, length(values), result) == 0
                            @test result[] == expected
                        else
                            @test ccall(entry, Float64, (Ptr{Float64}, Int64), values, length(values)) == expected
                        end
                    end
                    entry = Libdl.dlsym(handle, :changed_indices)
                    for positions in ([1, 2], [3, 1, 1], Int64[])
                        expected = prepare(changed_indices; want=:result)(values, positions)
                        if runtime === :portable
                            result = Ref(NaN)
                            @test ccall(entry, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Ref{Float64}),
                                values, length(values), positions, length(positions), result) == 0
                            @test result[] == expected
                        else
                            @test ccall(entry, Float64, (Ptr{Float64}, Int64, Ptr{Int64}, Int64),
                                values, length(values), positions, length(positions)) == expected
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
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
function ReactiveKernelsCpp._cpp_external_call(ctx, ::typeof(require_nonempty), args)
    x = ReactiveKernelsCpp._cpp_value(ctx, only(args))
    ReactiveKernelsCpp._cpp_guard!(ctx, "rk_cpp::length($(x.code)) == 0", 1,
        "std::invalid_argument(\"an empty vector\")")
    ReactiveKernelsCpp._CppValue("", Nothing)
end

# `x[idx]` at a vector of integer positions (snag `rkppl-cpp-source-b9316b01`):
# RKPPL reads a parameter's entries picked by data, `b[rows]`, through
# `_readonly_gather`, a view natively.
@kernel gather_sum(x::Vector{Float64}, idx::Vector{Int64}) = begin
    y = sum(x[idx])
end

@kernel gather_scaled(x::Vector{Float64}, idx::Vector{Int64}) = begin
    z = 2.0 .* ReactiveKernels._readonly_gather(x, idx)
end

@kernel gather_view_sum(x::Vector{Float64}, idx::Vector{Int64}) = begin
    y = sum(view(x, idx))
end

@kernel gather_copy_write(x::Vector{Float64}, idx::Vector{Int64}) = begin
    y = begin
        w = x[idx]
        w[1] = 0.0
        sum(w)
    end
end

@traceable function written_in_gather_view_write(x, idx)
    w = view(x, idx)
    w[1] = 0.0
    sum(w)
end
@kernel gather_view_write(x::Vector{Float64}, idx::Vector{Int64}) = begin
    y = written_in_gather_view_write(x, idx)
end

# `all` and `any` of a Boolean vector, as RKPPL's Dirichlet prior checks its
# concentration.
@kernel all_positive(x::Vector{Float64}) = begin
    y = all(x .> 0.0)
end

@kernel any_negative(x::Vector{Float64}) = begin
    y = any(x .< 0.0)
end

# Several outputs use the record ABI; a range among them crosses as the vector
# of its elements.
@kernel range_and_total(n::Int64, x::Vector{Float64}) = begin
    r = 1:n
    t = sum(x)
end

struct RangeTotalInputs
    n::Int64
    x::Ptr{Cdouble}
    x_length::Int64
end
struct RangeTotalOutputs
    r::Ptr{Int64}
    r_capacity::Int64
    r_length::Int64
    t::Cdouble
end

@testset "C++ gather of a vector at integer positions, all/any, and a range output" begin
    # A write through a read-only gather would write `x` natively: refused.
    @test_throws CppEmissionError cpp_source(gather_view_write; want=:y, runtime=:portable)
    header = cpp_header(range_and_total; want=(:r, :t), name=:range_total, runtime=:portable)
    @test occursin("int64_t* data;", header) && !occursin("range", replace(header, "range_total" => ""))
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted functions"
    else
        unit = join((cpp_source(gather_sum; want=:y, name=:gather_sum, runtime=:portable),
                     cpp_source(gather_scaled; want=:z, name=:gather_scaled, runtime=:portable),
                     cpp_source(gather_view_sum; want=:y, name=:gather_view_sum, runtime=:portable),
                     cpp_source(gather_copy_write; want=:y, name=:gather_copy_write, runtime=:portable),
                     cpp_source(range_and_total; want=(:r, :t), name=:range_total, runtime=:portable),
                     cpp_source(all_positive; want=:y, name=:all_positive, runtime=:portable),
                     cpp_source(any_negative; want=:y, name=:any_negative, runtime=:portable)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "gather.cpp"), joinpath(dir, "gather." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                x = [0.5, -1.25, 2.0, 3.5, 4.0]
                saved = copy(x)
                total, scaled, viewed, written = (Libdl.dlsym(handle, s) for s in
                    (:gather_sum, :gather_scaled, :gather_view_sum, :gather_copy_write))
                call(f, idx, out) = ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ref{Cdouble}),
                    x, length(x), idx, length(idx), out)
                out = Ref(NaN)
                # Repeated, unordered and no positions.
                for idx in ([3, 1, 3, 5], [5], Int64[])
                    # Writing into a fresh copy is allowed; its first entry
                    # exists only for a nonempty gather.
                    for (f, kernel) in ((total, gather_sum), (viewed, gather_view_sum),
                                        (written, gather_copy_write))
                        f === written && isempty(idx) && continue
                        @test call(f, idx, out) == 0
                        @test out[] == prepare(kernel; want=:y)(x, idx)
                    end
                    z, n = zeros(4), Ref{Int64}(-1)
                    @test ccall(scaled, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Cdouble},
                        Int64, Ref{Int64}), x, length(x), idx, length(idx), z, length(z), n) == 0
                    @test n[] == length(idx) && z[1:n[]] == 2.0 .* x[idx]
                end
                @test x == saved
                # A position outside `x`: the bounds error, where Julia throws.
                for idx in ([2, 6], [0], [1, -1])
                    @test_throws BoundsError prepare(gather_sum; want=:y)(x, idx)
                    for f in (total, viewed, written)
                        out[] = 7.0
                        @test call(f, idx, out) == 3
                        @test out[] == 7.0
                    end
                end
                for (f, kernel) in ((Libdl.dlsym(handle, :all_positive), all_positive),
                                    (Libdl.dlsym(handle, :any_negative), any_negative))
                    for v in ([0.5, 2.0], [0.5, -1.0, 2.0], [-1.0, -2.0], Float64[])
                        truth = Ref(false)
                        @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Ref{Bool}), v, length(v), truth) == 0
                        @test truth[] === prepare(kernel; want=:y)(v)
                    end
                end
                range_total = Libdl.dlsym(handle, :range_total)
                for n in (0, 1, 4)
                    r = fill(Int64(-1), 4)
                    inputs = Ref(RangeTotalInputs(n, pointer(x), length(x)))
                    outputs = Ref(RangeTotalOutputs(pointer(r), length(r), -1, NaN))
                    status = GC.@preserve x r ccall(range_total, Cint,
                        (Ref{RangeTotalInputs}, Ref{RangeTotalOutputs}), inputs, outputs)
                    @test status == 0
                    @test outputs[].r_length == n && r[1:n] == collect(1:n)
                    @test outputs[].t == sum(x)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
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

# `view(v, :)`, the whole vector (snag `cpp-source-of-vi-4c2db64f`), of an input
# and of an array the kernel computes.
@kernel whole_sum(x::Vector{Float64}) = begin
    y = sum(view(x, :))
end

@kernel whole_computed(x::Vector{Float64}) = begin
    y = sum(abs2, view(x .- 1.0, :)) + sum(view(view(x, :), 1:min(2, length(x))))
end

# The view reads its parent in place, so it sees the later write.
@kernel whole_parent_written(x::Vector{Float64}) = begin
    y = begin
        a = x .* 1.0
        w = view(a, :)
        for i in eachindex(a)
            a[i] = a[i] + 100.0
        end
        sum(w)
    end
end

@traceable function written_in_whole_write(x)
    w = view(x, :)
    w[1] = 0.0
    sum(w)
end
@kernel whole_write(x::Vector{Float64}) = begin
    y = written_in_whole_write(x)
end

@testset "C++ view of a whole vector" begin
    for runtime in (:portable, :exceptions)
        @test_throws r"writing a borrowed input is not permitted" cpp_source(whole_write; want=:y, runtime)
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted functions"
        return
    end
    kernels = (:whole_sum => whole_sum, :whole_computed => whole_computed, :whole_parent_written => whole_parent_written)
    @testset "$runtime" for runtime in (:portable, :exceptions)
        portable = runtime === :portable
        mktempdir() do dir
            file, library = joinpath(dir, "whole.cpp"), joinpath(dir, "whole." * Libdl.dlext)
            write(file, join((cpp_source(kernel; want=:y, name, runtime) for (name, kernel) in kernels), "\n"))
            flags = portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O1 -Wall -Wextra -Werror -fPIC -shared $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (name, kernel) in kernels, n in (0, 1, 2, 5, 300)
                    x = collect(range(-1.25; step=0.5, length=n))
                    saved, f, out = copy(x), Libdl.dlsym(handle, name), Ref(NaN)
                    if portable
                        @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), x, n, out) == 0
                    else
                        out[] = ccall(f, Cdouble, (Ptr{Cdouble}, Int64), x, n)
                    end
                    @test out[] ≈ prepare(kernel; want=:y)(x)
                    @test x == saved
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# A called kernel checks what each call gives it, in the cells of a plate or the steps of
# a scan too.
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "fixtures", "called_input_checks.jl"))
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(CalledInputChecks.called_length), args)
    X, n = args
    C = ReactiveKernelsCpp
    same = C.call(ctx, ==, Any[C.call(ctx, length, Any[X]), n])
    error = C.call(ctx, DimensionMismatch, Any[C.literal(ctx, "X must have n entries")])
    C.call(ctx, ReactiveKernels._runtime_check, Any[same, error])
end
@testset "C++ runs the input checks of every called kernel" begin
    (; X, n, ts) = CalledInputChecks.data
    sources = [cpp_source(spec; want = :y, name, runtime = :portable)
               for (name, (spec, _)) in pairs(CalledInputChecks.kernels)]
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted functions"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "called.cpp"), joinpath(dir, "called." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (name, (_, expected)) in pairs(CalledInputChecks.kernels)
                    y, count = fill(7.0, 2), Ref{Int64}(-1)
                    status(X, n, ts) = ccall(Libdl.dlsym(handle, name), Cint,
                        (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        X, length(X), n, ts, length(ts), y, length(y), count)
                    @testset "$name" begin
                        @test status(X, n + 6, ts) == status([X; 4.0], n, ts) == 1
                        @test y == [7.0, 7.0]
                        @test status(X, n, ts) == 0 && count[] == 2 && y ≈ expected
                        name === :straight || @test status(X, n + 6, Float64[]) == 0 && count[] == 0
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
