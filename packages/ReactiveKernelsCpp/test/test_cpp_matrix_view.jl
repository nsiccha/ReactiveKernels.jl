module CppMatrixViewTests

# `view(A, :, j)` and `view(A, a:b, j)` of a matrix in `cpp_source`, both
# runtimes (src/cpp_arrays.jl): a column or a run of one, read in place in the
# portable runtime and as a copy in the exception runtime, as `view(v, a:b)`
# of a vector is (test_cpp_view.jl). ReactiveKernelsPPL reads a column gather
# `A[idx, k]` through `_ppl_column_A_k = Base.view(A, :, k)`, and
# BayesianRegressionModels' grouped reads in a given row order emit it;
# `cpp_source` refused it ("a view of 2 indices is not translated yet"). Each
# compiled entry is compared with the native kernel on the same inputs, bounds
# errors included: Julia's BoundsError is status 3 (`std::out_of_range` in the
# exception runtime).

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source

# A column of a matrix the kernel shapes from its input, as the result.
@kernel mv_column(x::Vector{Float64}, r::Int64, c::Int64, j::Int64) = begin
    y = 2.0 .* view(reshape(x, r, c), :, j)
end
# A run of one column, summed.
@kernel mv_run(x::Vector{Float64}, r::Int64, c::Int64, a::Int64, b::Int64, j::Int64) = begin
    total = sum(view(reshape(x, r, c), a:b, j))
end
# The column of a matrix the kernel computes, read at positions as RKPPL reads
# `A[idx, k]`, and whole.
@kernel mv_gathered(x::Vector{Float64}, r::Int64, c::Int64, j::Int64, idx::Vector{Int64}) = begin
    total = begin
        B = reshape(x, r, c) .+ 1.0
        column = view(B, :, j)
        sum(ReactiveKernels._readonly_gather(column, idx)) + 10.0 * sum(column)
    end
end
# A run that ends at the matrix's own extents.
@kernel mv_extents(x::Vector{Float64}, r::Int64, c::Int64) = begin
    total = begin
        B = reshape(x, r, c)
        sum(view(B, 2:size(B, 1), size(B, 2)))
    end
end

# Refused: a write through the view, which Julia makes to its parent; a view
# across columns, which has no contiguous storage to read in place; a
# zero-dimensional view at two integers; and, in the exception runtime, a view
# of a Boolean matrix, whose entries it stores as bits.
@kernel mv_write(x::Vector{Float64}, r::Int64, c::Int64) = begin
    total = begin
        B = reshape(x, r, c) .+ 1.0
        w = view(B, :, 1)
        w[1] = 0.0
        sum(w)
    end
end
@kernel mv_row(x::Vector{Float64}, r::Int64, c::Int64, i::Int64) = begin
    total = sum(view(reshape(x, r, c), i, :))
end
@kernel mv_block(x::Vector{Float64}, r::Int64, c::Int64) = begin
    total = sum(view(reshape(x, r, c), 1:2, 1:2))
end
@kernel mv_positions(x::Vector{Float64}, r::Int64, c::Int64, idx::Vector{Int64}) = begin
    total = sum(view(reshape(x, r, c), idx, 1))
end
@kernel mv_entry(x::Vector{Float64}, r::Int64, c::Int64) = begin
    total = view(reshape(x, r, c), 1, 1)[]
end
@kernel mv_bool(x::Vector{Float64}, r::Int64, c::Int64) = begin
    total = sum(view(reshape(x, r, c) .> 0.0, :, 1))
end

# (kernel, C name, input types, output type).
const ENTRIES = (
    (mv_column, :mv_column, (Vector{Float64}, Int64, Int64, Int64), Vector{Float64}),
    (mv_run, :mv_run, (Vector{Float64}, Int64, Int64, Int64, Int64, Int64), Float64),
    (mv_gathered, :mv_gathered, (Vector{Float64}, Int64, Int64, Int64, Vector{Int64}), Float64),
    (mv_extents, :mv_extents, (Vector{Float64}, Int64, Int64), Float64),
)
want(T) = T <: Vector ? :y : :total
ctype(T) = T === Float64 ? "double" : lowercase(string(T)) * "_t"

# The exception runtime's errors as statuses, so that both runtimes report one.
const CHECKED_RUNTIME = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (...) { return 99; }
}
"""
function checked_wrapper(name, inputs, output)
    params, args = String[], String[]
    for (k, T) in enumerate(inputs)
        if T <: Vector
            append!(params, ["const $(ctype(eltype(T)))* x$k", "int64_t n$k"])
            append!(args, ["x$k", "n$k"])
        else
            push!(params, "$(ctype(T)) x$k"); push!(args, "x$k")
        end
    end
    if output <: Vector
        E = ctype(eltype(output))
        append!(params, ["$E* out", "int64_t capacity", "int64_t* count"])
        call = "*count = $name($(join([args; "out"; "capacity"], ", ")));"
    else
        push!(params, "$(ctype(output))* out")
        call = "*out = $name($(join(args, ", ")));"
    end
    "extern \"C\" int checked_$name($(join(params, ", "))) {\n  return rk_checked([&] { $call });\n}\n"
end

# `call(Val(name), fn, args...)` gives `(status, value)`: the value is
# `nothing` unless the status is 0. ccall's types must be literal, so each
# signature gets its own method.
for (_, name, inputs, output) in ENTRIES
    params = [Symbol(:x, k) for k in eachindex(inputs)]
    types, args = Any[], Any[]
    for (x, T) in zip(params, inputs)
        if T <: Vector
            append!(types, [:(Ptr{$(eltype(T))}), :Int64]); append!(args, [x, :(length($x))])
        else
            push!(types, T); push!(args, x)
        end
    end
    body = if output <: Vector
        E = eltype(output)
        quote
            out, count = Vector{$E}(undef, 64), Ref(Int64(-1))
            status = ccall(fn, Cint, ($(types...), Ptr{$E}, Int64, Ref{Int64}), $(args...), out, 64, count)
            status, status == 0 ? out[1:count[]] : nothing
        end
    else
        quote
            out = Ref{$output}(NaN)
            status = ccall(fn, Cint, ($(types...), Ref{$output}), $(args...), out)
            status, status == 0 ? out[] : nothing
        end
    end
    @eval call(::Val{$(QuoteNode(name))}, fn, $(params...)) = $body
end

const PREPARED = IdDict{Any,Any}()
native(spec, out, args...) = get!(() -> prepare(spec; want = out), PREPARED, spec)(args...)
function expected_of(spec, out, args...)
    try
        native(spec, out, args...)
    catch err
        err isa BoundsError || rethrow()
        err
    end
end
agrees(a, b) = b isa AbstractFloat ? isapprox(a, b; rtol = 1e-14) :
    b isa AbstractVector ? (typeof(a) === typeof(b) && a == b) : isequal(a, b)

function check(fn, spec, name, output, args...)
    expected = expected_of(spec, want(output), args...)
    status, value = call(Val(name), fn, args...)
    ok = expected isa BoundsError ? status == 3 : status == 0 && agrees(value, expected)
    ok || @info "C++ and native differ" name args expected status value
    @test ok
end

const SHAPES = ((3, 2), (1, 4), (0, 2), (3, 0), (4, 4))
values_of(r, c) = collect(range(-1.0; step = 0.31, length = r * c))

@testset "cpp_source: view(A, :, j) and view(A, a:b, j) of a matrix" begin
    for runtime in (:exceptions, :portable)
        @test_throws r"writing a borrowed input is not permitted" cpp_source(
            mv_write; want = :total, runtime)
        for spec in (mv_row, mv_block, mv_positions)
            @test_throws r"a column or a run of one, `view\(A, :, j\)` or `view\(A, a:b, j\)`, is" cpp_source(
                spec; want = :total, runtime)
        end
        @test_throws r"a view of a matrix at Any\[Int64, Int64\] is not translated yet" cpp_source(
            mv_entry; want = :total, runtime)
    end
    @test_throws r"a view of a Boolean matrix is not translated yet in the exception runtime" cpp_source(
        mv_bool; want = :total, runtime = :exceptions)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    for runtime in (:exceptions, :portable)
        sources = [cpp_source(spec; want = want(output), name, runtime) for (spec, name, _, output) in ENTRIES]
        runtime === :exceptions &&
            push!(sources, CHECKED_RUNTIME, (checked_wrapper(name, inputs, output) for (_, name, inputs, output) in ENTRIES)...)
        mktempdir() do dir
            source, library = joinpath(dir, "matrix_view.cpp"), joinpath(dir, "matrix_view." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            log = joinpath(dir, "warnings.txt")
            run(pipeline(`$compiler -std=c++17 -O1 -Wall -Wextra -fPIC -shared $flags $source -o $library`;
                         stderr = log))
            @test read(log, String) == ""
            handle = Libdl.dlopen(library)
            try
                fn(name) = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:checked_, name))
                @testset "$runtime" begin
                    for (r, c) in SHAPES
                        x = values_of(r, c)
                        check(fn(:mv_extents), mv_extents, :mv_extents, Float64, x, r, c)
                        # A column outside the matrix is the bounds error, also
                        # where the run is empty.
                        for j in -1:c + 1
                            check(fn(:mv_column), mv_column, :mv_column, Vector{Float64}, x, r, c, j)
                            for (a, b) in ((1, r), (2, r), (r, r), (2, 1), (r + 1, r), (0, r), (1, r + 1), (0, -1))
                                check(fn(:mv_run), mv_run, :mv_run, Float64, x, r, c, a, b, j)
                            end
                            for idx in (Int64[], [1], [r, 1, r], [0], [r + 1])
                                check(fn(:mv_gathered), mv_gathered, :mv_gathered, Float64, x, r, c, j, idx)
                            end
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# The portable runtime's record ABI (`cpp_header`): a matrix input crosses as
# its column-major storage and extents, read in place by the view.
struct MatrixIn{T}; data::Ptr{T}; rows::Int64; cols::Int64; end
struct Record1{A}; a::A; end
struct Record3{A,B,C}; a::A; b::B; c::C; end

@kernel mv_input(A::Matrix{Float64}, a::Int64, j::Int64) = begin
    total = sum(abs2, view(A, a:size(A, 1), j))
end

@testset "cpp_source: a column view of a matrix input" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    entry = prepare(mv_input; want = :total)
    mktempdir() do dir
        source, library = joinpath(dir, "input.cpp"), joinpath(dir, "input." * Libdl.dlext)
        write(source, cpp_source(mv_input; want = :total, name = :mv_input, runtime = :portable))
        run(`$compiler -std=c++17 -O1 -Wall -Wextra -Werror -fno-exceptions -fPIC -shared $source -o $library`)
        handle = Libdl.dlopen(library)
        try
            fn = Libdl.dlsym(handle, :mv_input)
            for (r, c) in SHAPES
                A = reshape(values_of(r, c), r, c)
                for j in -1:c + 1, a in (1, 2, r + 1, 0)
                    expected = try
                        entry(A, a, j)
                    catch err
                        err isa BoundsError || rethrow()
                        err
                    end
                    out = Ref(Record1(NaN))
                    status = GC.@preserve A ccall(fn, Cint, (Ref{Record3{MatrixIn{Float64},Int64,Int64}},
                        Ref{Record1{Float64}}), Record3(MatrixIn(pointer(A), r, c), a, j), out)
                    ok = expected isa BoundsError ? status == 3 && isnan(out[].a) :
                        status == 0 && isapprox(out[].a, expected; rtol = 1e-14)
                    ok || @info "C++ and native differ" r c a j expected status out[].a
                    @test ok
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
