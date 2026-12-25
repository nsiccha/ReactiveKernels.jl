module CppTypeTestsVcatTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source

# A branch that the operand types decide, and `vcat` of numerical scalars and
# vectors, in C++ (snag `cpp-source-lacks-460333ca`): an operator taking a
# scalar or a vector, and a history prepended to a series.

# Julia folds a type test of concrete operand types; the arm it does not run
# need not translate (`sum` of a scalar, `2.0 * x` of a vector giving a vector).
@kernel picked(x) = begin
    y = typeof(x) <: Number ? 2.0 * x : sum(x)
end

# `isa`, `!`, `&&` around a test, and a runtime condition beside a decided one.
@kernel negated(x) = begin
    y = !(x isa Number) && length(x) > 1 ? x[2] : (x isa Number ? x : 0.0)
end

# The statement form: the taken arm's locals are defined after it, as Julia's
# conditional opens no scope; `===` of two types and `>:` decide it too.
@kernel stated(x) = begin
    y = begin
        if eltype(x) === Int64
            s = 2 * sum(x)
        elseif Integer >: eltype(x)
            s = sum(x)
        else
            t = sum(x)
            s = t / 2
        end
        s + 1.0
    end
end

@kernel joined(a, b) = begin
    v = vcat(a, b)
    s = sum(v[i] for i in 1:length(v); init = 0.0)
end

# A scalar operand, integers promoted beside floats, and the bracket form.
@kernel prepended(h::Vector{Int64}, x::Float64, b::Vector{Float64}) = begin
    v = vcat(h, x, b)
end
@kernel bracketed(x::Float64, b::Vector{Float64}) = begin
    v = [x; b; 2.0 * x]
end
@kernel ranged(n::Int64, b::Vector{Float64}) = begin
    v = vcat(1:n, b)
end
# A negative signed integer beside an unsigned one: Julia's InexactError.
@kernel signs(a::Vector{Int64}, b::Vector{UInt64}) = begin
    v = vcat(a, b)
end
# `vcat` in a recorded helper, Stan's `at_day` prepending a history.
@traceable at_day(history, x) = vcat(history, x)
@kernel history_total(history::Vector{Float64}, x::Vector{Float64}) = begin
    s = sum(at_day(history, x))
end

@kernel joined_columns(a::Matrix{Float64}, b::Matrix{Float64}) = begin
    result = hcat(a, b)
end
@traceable columns(x, y) = [x y 1:length(x)]
@kernel column_total(x::Vector{Float64}, y::Vector{Int64}, take::Bool) = begin
    result = take ? sum(columns(x, y)) : 7.0
end
@kernel variable_widths(widths::Vector{Int64}, x::Float64) = begin
    result = begin
        total = 0.0
        for n in widths
            total += sum(hcat(fill(x, 1, n), n))
        end
        total
    end
end

function compiled(f, sources, runtime)
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        flags = runtime === :portable ? ["-fno-exceptions"] : String[]
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(handle)
        finally
            Libdl.dlclose(handle)
        end
    end
end

# A scalar result: the portable runtime's status and value, or the exception
# runtime's value (status 0). `ccall` takes its argument types literally.
function scalar_call(handle, name, runtime, args, argtypes)
    f = Libdl.dlsym(handle, name)
    if runtime === :portable
        out = Ref(NaN)
        status = @eval ccall($f, Cint, ($(argtypes...), Ref{Cdouble}), $(args...), $out)
        return status, out[]
    end
    0, @eval ccall($f, Cdouble, ($(argtypes...),), $(args...))
end
# A vector result of element type `T`.
function vector_call(handle, name, runtime, ::Type{T}, args, argtypes) where {T}
    f = Libdl.dlsym(handle, name)
    out, count = fill(typemax(T), 16), Ref{Int64}(-1)
    if runtime === :portable
        status = @eval ccall($f, Cint, ($(argtypes...), Ptr{$T}, Int64, Ref{Int64}),
                             $(args...), $out, $(length(out)), $count)
        return status, out[1:max(count[], 0)]
    end
    n = @eval ccall($f, Int64, ($(argtypes...), Ptr{$T}, Int64), $(args...), $out, $(length(out)))
    0, out[1:n]
end

const VEC = (Ptr{Cdouble}, Int64)

# Matrix records from cpp_header, including the dimensions of empty results.
const MatrixInput = Tuple{Ptr{Cdouble},Int64,Int64}
const MatrixOutput = Tuple{Ptr{Cdouble},Int64,Int64,Int64}
function call_columns(f, a, b, out; widths = (size(a, 2), size(b, 2)))
    GC.@preserve a b out begin
        inputs = ((pointer(a), size(a, 1), widths[1]), (pointer(b), size(b, 1), widths[2]))
        data = out === nothing ? Ptr{Cdouble}(C_NULL) : pointer(out)
        result = Ref{MatrixOutput}((data, out === nothing ? 0 : length(out), -1, -2))
        status = ccall(f, Cint, (Ref{Tuple{MatrixInput,MatrixInput}}, Ref{MatrixOutput}), inputs, result)
        status, (result[][3], result[][4])
    end
end

@testset "C++ horizontal concatenation at runtime dimensions" begin
    entry = cpp_entry(joined_columns; want = :result, name = :joined_columns)
    @test count(r"for \(int64_t rk_hcat_index", entry.source) == 2
    @test count(r"auto rk_hcat = rk_cpp::filled_matrix", entry.source) == 1
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed to call the emitted functions"
    else
        native = prepare(joined_columns; want = :result)
        compiled([entry.source], :portable) do handle
            f = Libdl.dlsym(handle, :joined_columns)
            for (m, n, p) in ((0, 3, 5), (2, 0, 4), (3, 2, 0), (4, 0, 0), (1, 2, 3),
                              (4, 2, 2), (37, 5, 11))
                a = reshape(collect(1.0:m*n), m, n)
                b = reshape(collect(-1.0:-1:-m*p), m, p)
                expected = hcat(a, b)
                @test expected == native(a, b)
                @test call_columns(f, a, b, nothing) == (0, size(expected))
                out = fill(NaN, size(expected))
                @test call_columns(f, a, b, out) == (0, size(expected))
                @test out == expected
                @test hcat(a, b) == expected
            end
            out = fill(-99.0, 8)
            @test call_columns(f, ones(2, 2), ones(1, 2), out) == (1, (-1, -2))
            @test call_columns(f, ones(0, 2), ones(3, 0), out) == (1, (-1, -2))
            @test call_columns(f, ones(2, 2), ones(2, 3), out) == (6, (-1, -2))
            empty = zeros(0, 0)
            @test call_columns(f, empty, empty, out; widths = (typemax(Int64), 1)) == (8, (-1, -2))
            @test all(==(-99.0), out)
        end
        for runtime in (:exceptions, :portable)
            sources = [cpp_source(column_total; want = :result, name = :column_total, runtime),
                       cpp_source(variable_widths; want = :result, name = :variable_widths, runtime)]
            compiled(sources, runtime) do handle
                for (x, y, take) in (([0.5, 2.5], Int64[4, -7], true), (Float64[], Int64[], true),
                                     ([0.5], Int64[1, 2], false))
                    args = (x, length(x), y, length(y), take)
                    types = (VEC..., Ptr{Int64}, Int64, Bool)
                    @test scalar_call(handle, :column_total, runtime, args, types) ==
                        (0, take ? sum([x y 1:length(x)]) : 7.0)
                end
                for widths in (Int64[], Int64[2, 0, 5], Int64[31, 9, 0, 1])
                    args = (widths, length(widths), 2.5)
                    types = (Ptr{Int64}, Int64, Cdouble)
                    @test scalar_call(handle, :variable_widths, runtime, args, types) ==
                        (0, 3.5 * sum(widths))
                end
            end
        end
    end
end

@testset "C++ branches decided by operand types, and vcat of scalars and vectors" begin
    xs = ([0.5, -1.25, 2.0], [4.0], Float64[])
    runtimes = Sys.which("c++") === nothing ? () : (:exceptions, :portable)
    isempty(runtimes) && @test_skip "a C++17 compiler is needed to call the emitted functions"
    for runtime in runtimes
        sources = [
            cpp_source(picked; types = (Float64,), want = :y, name = :picked_scalar, runtime),
            cpp_source(picked; types = (Vector{Float64},), want = :y, name = :picked_vector, runtime),
            cpp_source(negated; types = (Float64,), want = :y, name = :negated_scalar, runtime),
            cpp_source(negated; types = (Vector{Float64},), want = :y, name = :negated_vector, runtime),
            cpp_source(stated; types = (Vector{Float64},), want = :y, name = :stated_float, runtime),
            cpp_source(stated; types = (Vector{Int64},), want = :y, name = :stated_integer, runtime),
            cpp_source(joined; types = (Vector{Float64}, Vector{Float64}), want = :s, name = :joined, runtime),
            cpp_source(prepended; want = :v, name = :prepended, runtime),
            cpp_source(bracketed; want = :v, name = :bracketed, runtime),
            cpp_source(ranged; want = :v, name = :ranged, runtime),
            cpp_source(history_total; want = :s, name = :history_total, runtime),
        ]
        # The scalar arm alone: `sum` of a scalar is not in the source.
        @test !occursin("rk_cpp::sum<", sources[1]) && occursin("rk_cpp::sum<", sources[2])
        # Status 7 needs the portable runtime: an exception cannot cross C linkage.
        runtime === :portable && push!(sources, cpp_source(signs; want = :v, name = :signs, runtime))
        compiled(sources, runtime) do handle
            for x in (-1.5, 0.0, 3.25)
                @test scalar_call(handle, :picked_scalar, runtime, (x,), (Cdouble,)) ==
                    (0, prepare(picked; want = :y)(x))
                @test scalar_call(handle, :negated_scalar, runtime, (x,), (Cdouble,)) ==
                    (0, prepare(negated; want = :y)(x))
            end
            for x in xs
                for (name, kernel) in ((:picked_vector, picked), (:negated_vector, negated), (:stated_float, stated))
                    @test scalar_call(handle, name, runtime, (x, length(x)), VEC) ==
                        (0, prepare(kernel; want = :y)(x))
                end
                for b in xs
                    @test scalar_call(handle, :joined, runtime, (x, length(x), b, length(b)), (VEC..., VEC...)) ==
                        (0, prepare(joined; want = :s)(x, b))
                    @test scalar_call(handle, :history_total, runtime, (x, length(x), b, length(b)), (VEC..., VEC...)) ==
                        (0, prepare(history_total; want = :s)(x, b))
                    @test vector_call(handle, :bracketed, runtime, Float64, (2.5, b, length(b)), (Cdouble, VEC...)) ==
                        (0, prepare(bracketed; want = :v)(2.5, b))
                end
                for h in (Int64[3, -7], Int64[])
                    expected = prepare(prepended; want = :v)(h, 0.25, x)
                    @test vector_call(handle, :prepended, runtime, Float64, (h, length(h), 0.25, x, length(x)),
                                      (Ptr{Int64}, Int64, Cdouble, VEC...)) == (0, expected)
                    @test eltype(expected) === Float64
                end
                for n in (0, 2)
                    @test vector_call(handle, :ranged, runtime, Float64, (n, x, length(x)), (Int64, VEC...)) ==
                        (0, prepare(ranged; want = :v)(n, x))
                end
            end
            for x in (Int64[2, -5, 9], Int64[])
                @test scalar_call(handle, :stated_integer, runtime, (x, length(x)), (Ptr{Int64}, Int64)) ==
                    (0, prepare(stated; want = :y)(x))
            end
            runtime === :portable || return
            b = UInt64[1, 2]
            @test vector_call(handle, :signs, runtime, UInt64, (Int64[4], 1, b, 2), (Ptr{Int64}, Int64, Ptr{UInt64}, Int64)) ==
                (0, prepare(signs; want = :v)(Int64[4], b))
            # Status 7, the inexact conversion, where Julia throws InexactError.
            @test_throws InexactError prepare(signs; want = :v)(Int64[-4], b)
            @test first(vector_call(handle, :signs, runtime, UInt64, (Int64[-4], 1, b, 2),
                                    (Ptr{Int64}, Int64, Ptr{UInt64}, Int64))) == 7
        end
    end
end

end
