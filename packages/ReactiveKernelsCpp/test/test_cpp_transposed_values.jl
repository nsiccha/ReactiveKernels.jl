module CppTransposedValueTests

# A transposed vector or matrix as a value of its own in emitted C++
# (`src/cpp_transposed.jl`, snag `cpp-named-transp-9d91c72e`): named by a
# statement or a local, passed to a kernel, a recorded helper or a function,
# measured, indexed and reduced. Naming an expression changes nothing about
# what it computes, so each emitted kernel is compiled and compared with the
# native `prepare` of the same kernel, its errors with Julia's.

using ReactiveKernels, ReactiveKernelsCpp, LinearAlgebra, Test, Libdl

# Every kernel takes a vector `x` of `2n` numbers, `n` and the positions
# `1:2n`, and returns a vector. `BOTH` runtimes translate the first list; the
# second needs the portable runtime, whose arrays share their storage.
const BOTH = Pair{Symbol,Any}[]
const PORTABLE = Pair{Symbol,Any}[]
const REFUSED = Pair{Symbol,Any}[]
macro form(list, name, body)
    # The definition is built by hand: a quoted `f(x) = $body` nests `body` in
    # another block, whose statements would not be the kernel's own.
    definition = Expr(:(=), :($name(x::Vector{Float64}, n::Int64, k::Vector{Int64})), body)
    esc(quote
        @kernel $definition
        push!($list, $(QuoteNode(name)) => $name)
    end)
end

# Kernels and helpers that receive a transposed array.
@kernel centred(A::Matrix{Float64}, row) = begin out = A .- row end
@kernel row_totals(A) = begin
    totals = plate(1:size(A, 1)) do i
        sum(A[i, j] * j for j in 1:size(A, 2); init = 0.0)
    end
end
@kernel typed_first(A::AbstractMatrix{Float64}) = begin value = A[1, 1] * size(A, 2) end
@traceable function entries_of(A::AbstractMatrix, scale)
    out = zeros(size(A, 1) * size(A, 2))
    for j in axes(A, 2), i in axes(A, 1)
        out[(j - 1) * size(A, 1) + i] = A[i, j] * scale
    end
    return out
end
@traceable kind(A::Transpose) = 1.0
@traceable kind(A::Adjoint) = 2.0
@traceable kind(A::Matrix) = 3.0
@traceable flipped(v) = transpose(v)
@traceable function flipped_copy(v)
    doubled = v .* 2.0
    return transpose(doubled)
end

# Named by a kernel's statement.
@form BOTH named_row begin
    row = transpose(x)
    result = vec(sum(x .* row; dims = 1))
end
@form BOTH named_adjoint begin
    row = x'
    total = row * x
    result = vec(row) .* total
end
@form BOTH named_twice begin
    doubled = x .* 2.0
    row = transpose(doubled)
    again = transpose(row)
    copied = copy(vec(row))
    result = copied .+ again .+ vec(row)
end
@form BOTH named_matrix begin
    M = reshape(x, 2, n)
    P = transpose(M)
    result = P * [1.0, -2.0]
end
@form BOTH named_product begin
    M = reshape(x, 2, n)
    row = transpose([0.5, 2.0]) * M
    result = vec(row) .+ vec(row)
end

# Passed to a kernel, a helper or a function.
@form BOTH passed_row begin
    M = permutedims(reshape(x, 2, n))
    out = centred(M, transpose([1.0, 10.0]))
    result = row_totals(out)
end
@form BOTH passed_matrix begin
    M = reshape(x, 2, n)
    result = row_totals(transpose(M))
end
@form BOTH passed_typed begin
    value = typed_first(x')
    result = x .* value
end
@form BOTH passed_helper begin
    row = transpose(x)
    M = reshape(x, 2, n)
    result = entries_of(row, 2.0) .+ entries_of(M', 3.0)
end
@form BOTH passed_kinds begin
    row = transpose(x)
    M = reshape(x, 2, n)
    result = [kind(row), kind(x'), kind(M'), kind(transpose(row')), kind(M)]
end
@form BOTH returned begin
    row = flipped(x)
    other = flipped_copy(x)
    result = [row[1, j] + other[1, j] * row[j] for j in k]
end
@form BOTH captured begin
    row = transpose(x)
    M = reshape(x, 2, n)
    P = M'
    result = begin
        f = j -> row[1, j] * 2.0
        g = i -> P[i, 2] - P[i, 1]
        [f(j) + g(div(j + 1, 2)) for j in k]
    end
end

# Locals of a source body.
@form BOTH local_row begin
    result = begin
        row = transpose(x)
        total = row * x
        vec(row) .* total
    end
end
@form BOTH local_loop begin
    result = begin
        row = x'
        out = zeros(2n)
        for j in 1:size(row, 2)
            out[j] = row[1, j] + row[j] + size(row, 1) + length(row)
        end
        out
    end
end
@form BOTH local_in_loop begin
    result = begin
        out = zeros(2n)
        for i in 1:n
            row = transpose(x .* i)
            out[i] = row * x
        end
        out
    end
end
@form BOTH local_in_arm begin
    result = begin
        if n > 1
            row = transpose(x)
            s = row * x
        else
            s = 0.5
        end
        if n > 2
            column = transpose(x)
            s += column[1, 2]
        end
        x .* s
    end
end
@form BOTH local_block begin
    result = begin
        row = let shift = 2.0 * n
            transpose(x .+ shift)
        end
        vec(row) .- x
    end
end

# Measured, indexed and reduced.
@form BOTH measured begin
    row = transpose(x)
    P = transpose(reshape(x, 2, n))
    result = begin
        (a, b) = size(row)
        (c, d) = size(P)
        (u, v) = axes(P)
        1.0 .* [a, b, c, d, length(row), length(P), size(row, 1), size(row, 2), size(row, 3), size(P, 1),
                size(P, 2), size(P, n + 1), length(axes(row, 1)), length(axes(row, 2)), length(axes(P, 1)),
                length(u), length(v), lastindex(row), firstindex(P), length(eachindex(row))]
    end
end
@form BOTH emptiness begin
    row = transpose(x)
    P = transpose(reshape(x, 2, n))
    result = [isempty(row) ? 1.0 : 0.0, isempty(P) ? 1.0 : 0.0, zero(eltype(row))]
end
@form BOTH typed begin
    row = transpose(x)
    result = [row isa AbstractMatrix ? 1.0 : 0.0, row isa AbstractVector ? 1.0 : 0.0,
              row isa Adjoint ? 1.0 : 0.0, row === nothing ? 1.0 : 0.0]
end
@form BOTH row_slices begin
    row = transpose(x)
    result = begin
        part = row[:, 2:end]
        whole = row[:, :]
        [row[1, :]; row[2:end]; row[:]; row[:, 1]; vec(part); vec(whole); row[1, 2:end]; row[end]; row[1, end]; row[1, 1, 1]]
    end
end
@form BOTH matrix_slices begin
    P = transpose(reshape(x, 2, n))
    result = [P[1, :]; P[:, 2]; P[2:end, 1]; vec(P[1:n, 1:2]); vec(P[:, :]); P[:]; P[end, end]; P[end]; P[1, 2, 1]]
end
@form BOTH linear_entries begin
    P = transpose(reshape(x, 2, n))
    result = [P[i] for i in 1:length(P)]
end
@form BOTH reduced begin
    row = transpose(x)
    P = transpose(reshape(x, 2, n))
    result = [sum(row), sum(P), sum(abs2, row), sum(v -> 2.0 * v, P; ), maximum(row), minimum(P), maximum(abs, P),
              all(isfinite, P) ? 1.0 : 0.0, any(v -> v > 1.0, row) ? 1.0 : 0.0, maximum(P; init = -5.0)]
end
@form BOTH reduced_dims begin
    P = transpose(reshape(x, 2, n))
    result = [vec(sum(P; dims = 1)); vec(sum(P; dims = 2))]
end
@form BOTH copied begin
    row = transpose(x)
    P = transpose(reshape(x, 2, n))
    result = [vec(copy(row)); vec(copy(P)); vec(collect(P)); vec(Matrix(row)); vec(permutedims(row)); vec(Matrix(P))]
end

# Joined to other arrays, into a matrix, or a longer row where Julia keeps one.
@traceable under(M, row) = vcat(M, transpose(row))
@form BOTH joined_under begin
    M = permutedims(reshape(x, 2, n))
    result = vec(under(M, [0.5, -2.0]))
end
@form BOTH joined_over begin
    row = [0.5, -2.0]'
    M = permutedims(reshape(x, 2, n))
    result = vec([row; M; row])
end
@form BOTH joined_rows begin
    result = vec(vcat(transpose(x), x', transpose(x .* 2.0)))
end
@form BOTH joined_alone begin
    result = vec(vcat(transpose(x)))
end
@form BOTH joined_column begin
    result = vec(vcat(transpose([0.5]), 2.0, x))
end
@form BOTH joined_dotted begin
    result = vec(vcat(transpose([0.5]), x .* 2.0))
end
# Transposed matrices, over one another and side by side.
@form BOTH joined_transposes begin
    M = reshape(x, 2, n)
    result = vec(vcat(transpose(M), [1.0 2.0], M'))
end
@form BOTH joined_transposes_across begin
    M = reshape(x, 2, n)
    P = permutedims(M)
    result = vec(hcat(transpose(M), P, M', 1:n))
end
# Integer entries beside floats, in a row and in a matrix.
@form BOTH joined_promoted begin
    result = vec(vcat(transpose(x), transpose(k), transpose(1:(2n))))
end
@form BOTH joined_row_wide begin
    row = hcat(transpose(x), 1, transpose(k))
    result = [row * vcat(x, 1.0, x); vec(row); size(row, 1); row isa Transpose ? 1.0 : 0.0]
end
@form BOTH joined_row_adjoint begin
    row = [x' 0.5]
    result = [vec(row); row isa Adjoint ? 1.0 : 0.0]
end
# A row of both wrappers, or beside a matrix, is a dense matrix.
@form BOTH joined_row_mixed begin
    A = hcat(x', transpose(x))
    B = hcat(transpose(x), permutedims(x), [3.0])
    result = [vec(copy(A)); vec(copy(B)); A isa Matrix ? 1.0 : 0.0; B isa Matrix ? 1.0 : 0.0]
end
# A Stan-like generator: a column of zeros, then a last row.
@traceable widened(G, r) = vcat(hcat(G, zeros(size(G, 1))), transpose([r; 0.0]))
@form BOTH joined_generator begin
    G = [0.5, -1.0] .* transpose([2.0, 3.0]) .+ sum(x)
    result = vec(widened(G, [0.25, -0.5]))
end
# Extents that differ, which Julia refuses when the kernel runs.
@form BOTH bad_join_under begin
    M = permutedims(reshape(x, 2, n))
    result = vec(vcat(M, transpose([1.0, 2.0, 3.0])))
end
@form BOTH bad_join_rows begin
    result = vec(vcat(transpose(x), transpose([x; 1.0])))
end
@form BOTH bad_join_across begin
    result = vec(hcat(transpose(x), [1.0, 2.0]))
end
@form BOTH bad_join_transposes begin
    M = reshape(x, 2, n)
    result = vec(hcat(transpose(M), ones(n + 1)))
end

# Indices out of range, which Julia refuses when the kernel runs.
@form BOTH bad_row begin
    row = transpose(x)
    result = [row[2, 1]]
end
@form BOTH bad_column begin
    row = transpose(x)
    result = [row[1, 2n + 1]]
end
@form BOTH bad_trailing begin
    row = transpose(x)
    result = [row[1, 1, 2]]
end
@form BOTH bad_position begin
    row = transpose(x)
    result = [row[0]]
end
@form BOTH bad_slice begin
    row = transpose(x)
    result = row[1, 2:(2n + 1)]
end
@form BOTH bad_dimension begin
    row = transpose(x)
    result = [1.0 * size(row, n - n)]
end
@form BOTH bad_matrix_row begin
    P = transpose(reshape(x, 2, n))
    result = [P[n + 1, 1]]
end
@form BOTH bad_matrix_column begin
    P = transpose(reshape(x, 2, n))
    result = [P[1, 3]]
end
@form BOTH bad_matrix_position begin
    P = transpose(reshape(x, 2, n))
    result = [P[2n + 1]]
end
@form BOTH bad_matrix_zero begin
    P = transpose(reshape(x, 2, n))
    result = [P[0]]
end

# A transposed local shares the array its parent names where it is bound:
# writes of the elements are seen through it, a new array of the parent's name
# is not. `copy` of its last read is a copy while the local is read again.
@form PORTABLE shared_written begin
    result = begin
        w = copy(x)
        row = transpose(w)
        for i in 1:2n
            w[i] = 5.0 * i
        end
        vec(row) .+ x
    end
end
@form PORTABLE shared_rebound begin
    result = begin
        w = x .* 2.0
        row = transpose(w)
        w = w .+ 1.0
        vec(row) .- w .* vec(row)
    end
end
@form PORTABLE shared_input_rebound begin
    result = begin
        w = x
        row = transpose(w)
        for i in 1:2
            w = w .+ row[1, 1]
        end
        vec(row) .- w
    end
end
@form PORTABLE shared_last_read begin
    result = begin
        w = x .* 2.0
        row = transpose(w)
        v = copy(vec(row))
        for i in 1:2n
            v[i] = -1.0
        end
        vec(row) .+ v
    end
end
@form PORTABLE shared_vec_written begin
    result = begin
        w = copy(x)
        row = transpose(w)
        v = vec(row)
        for i in 1:n
            v[i] = 7.0
        end
        w .+ vec(row)
    end
end

# A basis read through `size(X, 1)` and `X[i, j]` inside nested plates, as a
# smooth evaluates its basis at one point given as a row.
@kernel wave_basis(X, modes, center, width) = begin
    rows = plate(1:size(X, 1)) do i
        values = plate(1:length(modes)) do j
            return sin(modes[j] * (X[i, j] - center[j] + width[j])) / sqrt(width[j])
        end
        return values
    end
    PHI = stack(rows; dims = 1)
end
@form PORTABLE nested_plates begin
    basis = wave_basis(transpose(x), k, x .* 0.5, abs.(x) .+ 1.0)
    result = vec(basis)
end
@form PORTABLE nested_plates_matrix begin
    M = reshape(x, 2, n)
    basis = wave_basis(transpose(M), [1, 2], [0.5, 0.25], [1.5, 2.5])
    result = vec(basis)
end
@form PORTABLE scanned begin
    row = transpose(x)
    result = ReactiveKernels.scan(k, Ref(row); init = 0.0) do s, j, r
        (s + r[1, j], s * r[1, j])
    end
end

# A dotted operand that reads the vector of the statement before it, beside a
# matrix or a row of one column: the result is a matrix.
@form PORTABLE joined_step_under begin
    M = permutedims(x)
    c = permutedims(M)
    w = x .* 2.0
    z = vcat(c, w .+ 1.0)
    result = vec(z) .* size(z, 2)
end
@form PORTABLE joined_step_row begin
    row = transpose([0.5])
    w = x .* 2.0
    z = vcat(row, w .+ 1.0)
    result = vec(z) .* size(z, 2)
end

# A transposed array has no storage of its own.
@form REFUSED no_output begin result = transpose(x) end
@form REFUSED no_joined_output begin result = hcat(transpose(x), 1.0) end
@form REFUSED no_tuple begin
    row = transpose(x)
    result = begin
        pair = (row, 1.0)
        vec(pair[1]) .* pair[2]
    end
end
@form REFUSED no_write begin
    result = begin
        w = copy(x)
        row = transpose(w)
        row[1, 1] = 2.0
        w
    end
end
@form REFUSED no_choice begin
    result = vec(n > 1 ? transpose(x) : transpose(x .* 2.0))
end
@form REFUSED no_second_array begin
    result = begin
        row = transpose(x)
        row = transpose(x .* 2.0)
        vec(row)
    end
end
@form REFUSED no_read_after_arms begin
    result = begin
        if n > 1
            row = transpose(x)
        else
            row = transpose(x .* 2.0)
        end
        vec(row)
    end
end
@form REFUSED no_row_range begin
    row = transpose(x)
    result = vec(row[1:1, 1:n])
end

status_of(::BoundsError) = 3
status_of(::DimensionMismatch) = 1
# The empty extremum is Julia's MethodError or ArgumentError by version; the
# other ArgumentError here is `stack`'s of no rows.
status_of(::MethodError) = 10
status_of(err::ArgumentError) = occursin("stack", err.msg) ? 1 : 10
status_of(err) = throw(err)

# The exception runtime's errors as the portable runtime's statuses.
const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::runtime_error&) { return 10; }
  catch (...) { return 99; }
}
"""
checked(name) = """
extern "C" int checked_$name(const double* x, int64_t nx, int64_t n, const int64_t* k, int64_t nk,
                             double* out, int64_t capacity, int64_t* length) {
  return rk_checked([&] { *length = $name(x, nx, n, k, nk, out, capacity); });
}
"""

function compiled(f, sources; flags = String[])
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "transposed.cpp"), joinpath(dir, "transposed." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -DRK_CPP_MATVEC_LOOP -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(name -> Libdl.dlsym(handle, name))
        finally
            Libdl.dlclose(handle)
        end
    end
end
function entry(fn, x, n, k)
    out, len = fill(-99.0, 256), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 256, len)
    status, status == 0 ? out[1:len[]] : nothing
end

struct VectorIn{T}; data::Ptr{T}; length::Int64; end
VectorIn(x::Vector) = VectorIn(pointer(x), length(x))
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct MatrixOut; data::Ptr{Float64}; capacity::Int64; rows::Int64; cols::Int64; end

# The basis is evaluated at data alone, so a split prepares it once.
@kernel anchored(q::Vector{Float64}, anchor::Vector{Float64}, modes::Vector{Int64}, center::Vector{Float64},
                 width::Vector{Float64}) = begin
    at_anchor = wave_basis(transpose(anchor), modes, center, width)
    shifted = transpose(center)
    lp = sum(vec(at_anchor) .* q) + shifted * q
end

@traceable stacked_row(G, a) = vcat(G, transpose([0.0, a, -a]))
@kernel stacked(G::Matrix{Float64}, a::Float64) = begin
    M::Matrix{Float64} = stacked_row(G, a)
    return M
end

@testset "C++ transposed values" begin
    @testset "what has no C++ value" begin
        for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
            @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
        end
        # The exception runtime's arrays each hold their own storage.
        for name in (:shared_written, :shared_rebound, :shared_last_read, :shared_vec_written)
            @test_throws CppEmissionError cpp_source(Dict(PORTABLE)[name]; want = :result, name, runtime = :exceptions)
        end
        message = try cpp_source(Dict(REFUSED)[:no_output]; want = :result, runtime = :portable); "" catch err; sprint(showerror, err) end
        @test occursin("permutedims(x)", message)
    end

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for (runtime, forms) in
            ((:portable, [BOTH; PORTABLE]), (:exceptions, BOTH))
        portable = runtime === :portable
        sources = String[]
        translated = Pair{Symbol,Any}[]
        for (name, spec) in forms
            source = try cpp_source(spec; want = :result, name, runtime) catch err
                err isa CppEmissionError || rethrow()
                @info "not translated" runtime name err
                nothing
            end
            @test source isa String
            source === nothing && continue
            push!(sources, source)
            push!(translated, name => spec)
        end
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in translated)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-pedantic", "-Werror"] : String[]) do symbol
            for (name, spec) in translated
                native = prepare(spec; want = :result)
                fn = symbol(portable ? name : Symbol(:checked_, name))
                for n in (0, 1, 3, 5)
                    x, k = collect(range(-1.3; step = 0.7, length = 2n)), collect(1:2n)
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) :
                        status == 0 && length(value) == length(expected) && value ≈ expected
                    same || @info "C++ and native differ" runtime name n expected status value
                    @test same
                end
            end
        end
    end

    # The report's kernel, whose result is a matrix port.
    @testset "a row under a matrix as an output" begin
        source = cpp_entry(stacked; name = :stacked).source
        # The row is read where it lies: one array for the literal, one for the result.
        @test count("filled_matrix<double>(", source) == 1
        @test !occursin("rk_cpp::reshaped", source)
        compiled([source]; flags = ["-fno-exceptions"]) do symbol
            for (m, n) in ((2, 3), (0, 3), (5, 3), (2, 2))
                G = reshape(collect(1.0:m*n), m, n)
                expected = try prepare(stacked)(G, 0.5) catch err; err end
                buffer = fill(-99.0, 3 * (m + 1))
                GC.@preserve G buffer begin
                    inputs = Ref((MatrixIn(pointer(G), m, n), 0.5))
                    out = Ref(MatrixOut(pointer(buffer), length(buffer), -1, -1))
                    status = ccall(symbol(:stacked), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, out)
                    if expected isa Exception
                        @test status == status_of(expected) == 1
                    else
                        @test status == 0 && (out[].rows, out[].cols) == size(expected) == (m + 1, 3)
                        @test reshape(buffer, m + 1, 3) == expected
                    end
                end
            end
        end
    end

    @testset "a basis at a transposed data point is prepared" begin
        data = (:anchor, :modes, :center, :width)
        split = cpp_data_split(anchored; data, want = :lp)
        @test length(split.prepared) == 1
        @test only(values(split.types[split.prepared])) == Matrix{Float64}
        q, anchor, modes = [1.0, 2.0, -0.5], [0.3, 0.4, 0.1], [1, 2, 3]
        center, width = [0.1, 0.2, 0.3], [1.5, 2.5, 3.5]
        expected = prepare(anchored; want = :lp)(q, anchor, modes, center, width)
        basis = prepare(split.data)(anchor, modes, center, width)
        @test prepare(split.varying)(q, anchor, modes, center, width, basis) ≈ expected
        sources = [cpp_entry(anchored; want = :lp, name = :whole).source,
                   cpp_entry(split.data; types = split.types, name = :data).source,
                   cpp_entry(split.varying; types = split.types, name = :varying).source]
        compiled(sources; flags = ["-fno-exceptions"]) do symbol
            buffer, value = fill(-99.0, 1, 3), Ref(NaN)
            GC.@preserve q anchor modes center width buffer begin
                points = (VectorIn(anchor), VectorIn(modes), VectorIn(center), VectorIn(width))
                out = Ref((MatrixOut(pointer(buffer), 3, -1, -1),))
                @test ccall(symbol(:data), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), Ref(points), out) == 0
                @test (out[][1].rows, out[][1].cols) == (1, 3) && buffer ≈ basis
                inputs = Ref((VectorIn(q), points..., MatrixIn(pointer(buffer), 1, 3)))
                @test ccall(symbol(:varying), Cint, (Ptr{Cvoid}, Ref{Float64}), inputs, value) == 0
                @test value[] ≈ expected
                value[] = NaN
                @test ccall(symbol(:whole), Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Int64}, Int64,
                        Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Float64}),
                    q, 3, anchor, 3, modes, 3, center, 3, width, 3, value) == 0
                @test value[] ≈ expected
            end
        end
    end
end

end
