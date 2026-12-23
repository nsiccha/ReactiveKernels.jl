module CppCollectionOperationsTests

# Base operations on arrays that `cpp_source` refused until 0.2.81: reads at
# vectors of positions and at masks, `clamp`, `first`/`last`, array
# constructors, `vcat` with a matrix and `reduce(vcat, rows)`. Each emitted kernel is compiled and compared with the
# native `prepare` of the same kernel, its errors with Julia's. Static Enzyme
# gradients run when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin
# (with clang++-21 and opt-21).

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source, cpp_entry, CppEmissionError

# Every kernel takes a vector `x` of `2n` numbers, `n` and positions `k`, and
# gives a vector of numbers.
const BOTH = Pair{Symbol,Any}[]
const NESTED = Pair{Symbol,Any}[]
macro form(list, name, body)
    esc(quote
        @kernel $name(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
            result = begin
                $body
            end
        end
        push!($list, $(QuoteNode(name)) => $name)
    end)
end
# A matrix as its extents and its entries.
@traceable flat(M) = vcat(size(M, 1), size(M, 2), [1.0 * M[i] for i in 1:length(M)])

# Reads at vectors of positions, in any order and repeated.
@form BOTH column_at reshape(x, n, 2)[k, 2]
@form BOTH row_at reshape(x, n, 2)[1, k]
@form BOTH rows_at flat(reshape(x, n, 2)[k, :])
@form BOTH columns_at flat(reshape(x, n, 2)[:, k])
@form BOTH block_at flat(reshape(x, n, 2)[k, 1:1])
@form BOTH both_at flat(reshape(x, n, 2)[k, k])
@form BOTH linear_at reshape(x, n, 2)[k]
@form BOTH trailing_at reshape(x, n, 2)[k, 2, 1]
@form BOTH vector_rows_at x[k, 1]
# An axis past the array's rank has one entry, which no element read checks.
@form BOTH vector_trailing_at x[1, k]
@form BOTH matrix_trailing_at reshape(x, n, 2)[1, 2, k]
@form BOTH computed_at reshape(x, n, 2)[k .- 1, 1]
# Julia checks every index, also where no entry is read.
@form BOTH no_columns_at flat(reshape(x, n, 2)[k, 1:0])
@form BOTH beyond_columns_at reshape(x, n, 2)[k, 3]

# Reads at masks, which must be as long as their axis.
@form BOTH masked x[x .> 0.5]
@form BOTH masked_by_comprehension x[[i != 2 for i in 1:2n]]
@form BOTH masked_rows flat(reshape(x, n, 2)[[i > 1 for i in 1:n], :])
@form BOTH masked_column reshape(x, n, 2)[[i > 1 for i in 1:n], 2]
@form BOTH masked_both flat(reshape(x, n, 2)[[i > 1 for i in 1:n], [j > 1 for j in 1:2]])
@form BOTH masked_positions 1.0 .* k[k .> 1]
@form BOTH mask_length x[k .> 1]
@form BOTH mask_rows_length reshape(x, n, 2)[k .> 1, 2]

# The same reads of a transposed matrix, which reads its parent with the axes
# exchanged: a result that keeps both axes has them in the transposed order.
@form BOTH transposed_row_at (reshape(x, n, 2)')[2, k]
@form BOTH transposed_column_at (reshape(x, n, 2)')[k, 1]
@form BOTH transposed_columns_at flat((reshape(x, n, 2)')[:, k])
@form BOTH transposed_rows_at flat((reshape(x, n, 2)')[k, :])
@form BOTH transposed_rows_in flat((reshape(x, n, 2)')[k, 1:n])
@form BOTH transposed_both_at flat((reshape(x, n, 2)')[k, k])
@form BOTH transposed_trailing_at flat((reshape(x, n, 2)')[:, k, 1])
@form BOTH transposed_linear_at (reshape(x, n, 2)')[k]
@form BOTH transposed_integers_at flat((reshape(1:2n, n, 2)')[:, k])
@form BOTH transposed_masked_columns flat((reshape(x, n, 2)')[:, [i > 1 for i in 1:n]])
@form BOTH transposed_masked_both flat((reshape(x, n, 2)')[[j > 1 for j in 1:2], [i > 1 for i in 1:n]])
@form BOTH transposed_mask_and_rows flat((reshape(x, n, 2)')[k, [i > 1 for i in 1:n]])
@form BOTH transposed_mask_length flat((reshape(x, n, 2)')[k .> 1, :])
@form BOTH transposed_named begin
    T = transpose(reshape(x, n, 2))
    flat(T[[false, true], :])
end
@form BOTH transposed_row_sums vec(sum((reshape(x, n, 2)')[k, :]; dims = 2))
@form BOTH transposed_product_sums vec(sum((reshape(x, n, 2)')[:, k] .* (reshape(x, n, 2)')[:, k]; dims = 2))
@form BOTH transposed_stacked flat(vcat((reshape(x, n, 2)')[:, k], (reshape(x, n, 2)')[:, k]))
@form BOTH transposed_clamped flat(clamp.(reshape(x, n, 2)', -0.5, 1.0))

# `maximum` and `minimum` over one dimension of a matrix, refused until 0.2.278
# (snag cpp-source-has-n-08da5313): a NaN wins, -0.0 is below 0.0, a reduced
# dimension without entries is Julia's ArgumentError unless `init` or the
# zero of `maximum` of `abs` or `abs2` stands for it, and a kept one without
# entries gives none.
@form BOTH lowest_rows vec(minimum(reshape(x, n, 2); dims = 2))
@form BOTH highest_rows vec(maximum(reshape(x, n, 2); dims = 2))
@form BOTH lowest_columns flat(minimum(reshape(x, n, 2); dims = 1))
@form BOTH highest_columns flat(maximum(reshape(x, n, 2); dims = 1))
@form BOTH lowest_at_rows flat(minimum(reshape(x, n, 2)[k, :]; dims = 1))
@form BOTH lowest_at_columns flat(minimum(reshape(x, n, 2)[:, k]; dims = 2))
@form BOTH highest_no_columns flat(maximum(reshape(x, n, 2)[:, 1:0]; dims = 1))
@form BOTH extrema_zeros begin
    A = reshape(x, n, 2) .* 0.0
    [vec(minimum(A; dims = 2)); vec(maximum(A; dims = 2)); vec(maximum(A[:, k]; dims = 1))]
end
@form BOTH extrema_nan begin
    A = reshape([v > 0.9 ? 0.0 / 0.0 : v for v in x], n, 2)
    [vec(minimum(A; dims = 2)); vec(maximum(A; dims = 2))]
end
# The rows' lowest entries among the columns a mask keeps.
@form BOTH lowest_masked vec(minimum(ifelse.(reshape([j > 1 for j in 1:2], 1, 2), reshape(x, n, 2), 1.0e300); dims = 2))
@form BOTH highest_integers 1.0 .* vec(maximum(reshape(k, 1, length(k)); dims = 2))
@form BOTH lowest_narrow 1.0 .* vec(minimum(Float32.(reshape(x, n, 2)); dims = 2))
@form BOTH highest_transposed flat(maximum(reshape(x, n, 2)'; dims = 1))
@form BOTH highest_magnitudes [vec(maximum(abs, reshape(x, n, 2); dims = 2)); vec(maximum(abs2, reshape(x, n, 2); dims = 2))]
@form BOTH highest_magnitude_at flat(maximum(abs, reshape(x, n, 2)[k, :]; dims = 1))
@form BOTH lowest_magnitude_at flat(minimum(abs, reshape(x, n, 2)[k, :]; dims = 1))
@form BOTH highest_signs [v ? 1.0 : 0.0 for v in vec(maximum(signbit, reshape(x, n, 2); dims = 2))]
@form BOTH lowest_init flat(minimum(reshape(x, n, 2)[k, :]; dims = 1, init = 0.5))
@form BOTH highest_init flat(maximum(abs, reshape(x, n, 2)[:, k]; init = 1.0, dims = 2))
@form BOTH highest_init_wider flat(maximum(Float32.(reshape(x, n, 2)); dims = 2, init = 0.6))
@form BOTH extrema_in_loop begin
    A = reshape(x, n, 2)
    total = 0.0
    for j in 1:3
        B = A .* j .- minimum(A; dims = 1)
        total += sum(maximum(B; dims = 2)) + minimum(maximum(B; dims = 1))
    end
    [total]
end

# Fresh arrays of one loop iteration, whose storage the portable runtime reuses.
@form BOTH read_in_loop begin
    A = reshape(x, n, 2)
    total = 0.0
    for j in 1:2
        kept = A[A[:, j] .> 0.0, j]
        total = clamp(total + sum(A[k, j]) + sum(kept) + sum(vcat(A, A)[:, j]), -50.0, 50.0)
    end
    [total]
end

@form BOTH clamped [clamp(v, -0.5, 1.0) for v in x]
@form BOTH clamped_broadcast clamp.(x, -0.5, 1.0)
@form BOTH clamped_integers [1.0 * clamp(i, 2, 3) for i in k]
@form BOTH clamped_mixed [clamp(i, 1.5, 3) for i in k]
@form BOTH clamped_disordered [clamp(v, 1.0, -0.5) for v in x]
@form BOTH clamped_nan [clamp(v / 0.0 - v / 0.0, -0.5, 1.0) for v in x]
@form BOTH clamped_zero [clamp(-0.0 * abs(v), 0.0, 1.0) for v in x]

@form BOTH ends [first(x), last(x)]
@form BOTH matrix_ends [first(reshape(x, n, 2)), last(reshape(x, n, 2))]
@form BOTH integer_ends [1.0 * first(k), 1.0 * last(k .+ 1)]
@form BOTH range_ends [1.0 * first(2:n), 1.0 * last(2:n), 1.0 * last(7:n)]

@form BOTH vector_of Vector(x)
@form BOTH vector_of_range 1.0 .* Vector(2:n)
@form BOTH vector_of_integers Vector{Float64}(k)
@form BOTH vector_of_numbers 1.0 .* Vector{Int64}(x)
@form BOTH array_of Array(x)
@form BOTH array_of_integers Array{Float64}(k)
@form BOTH matrix_of flat(Matrix(reshape(x, n, 2)))
@form BOTH matrix_of_integers flat(Matrix{Float64}(reshape(1:2n, n, 2)))
@form BOTH matrix_of_transposed flat(Matrix(reshape(x, n, 2)'))
@form BOTH matrix_of_transposed_integers flat(Matrix{Float64}(reshape(1:2n, n, 2)'))
@form BOTH integers_of_transposed flat(Matrix{Int64}(reshape(x, n, 2)'))
# The constructor's array is a copy: writing it leaves `x` alone.
@form BOTH vector_written begin
    w = Vector(x)
    for i in 1:n
        w[i] = 9.0
    end
    w .- x
end

@form BOTH stacked flat(vcat(reshape(x, n, 2), reshape(x .+ 1.0, n, 2)))
@form BOTH stacked_literal begin
    A = reshape(x, n, 2)
    flat([A; zeros(1, 2); A])
end
@form BOTH stacked_promoted flat(vcat(reshape(1:2n, n, 2), reshape(x, n, 2)))
# A vector is one column, and a number one entry.
@form BOTH stacked_column flat(vcat(reshape(x, 2n, 1), x, 7))
@form BOTH stacked_column_after flat(vcat(x, reshape(x, 2n, 1)))
@form BOTH stacked_widths flat(vcat(reshape(x, n, 2), zeros(1, 3)))
@form BOTH stacked_vector flat(vcat(reshape(x, n, 2), x))

# Rows of any length, which only the portable runtime holds.
@form NESTED concatenated reduce(vcat, [x[1:i] for i in k])
@form NESTED concatenated_integers 1.0 .* reduce(vcat, [k[1:i] for i in 1:length(k)])
@form NESTED last_row last([x[1:i] for i in k])

const REFUSED = Pair{Symbol,Any}[]
@form REFUSED gather_write begin
    A = zeros(n, 2)
    A[k, :] = reshape(x, n, 2)
    A[:, 1]
end
@form REFUSED mask_matrix begin
    A = reshape(x, n, 2)
    A[A .> 0.5]
end
# A gathered copy is no view: it would keep the entries `w` had before a write.
@form REFUSED masked_view begin
    w = copy(x)
    p = view(w, w .> 0.5)
    w[1] = 5.0
    [sum(p)]
end
@form REFUSED masked_readonly ReactiveKernels._readonly_gather(x, x .> 0.5)
@form REFUSED masked_copy ReactiveKernels._gather_copy(x, x .> 0.5)
@form REFUSED lowest_runtime_dimension vec(minimum(reshape(x, n, 2); dims = n))
@form REFUSED lowest_vector minimum(x; dims = 1)
# Julia stores each step into the type of `init`, an InexactError for most floats.
@form REFUSED highest_integer_init vec(maximum(reshape(x, n, 2); dims = 2, init = 0))
@form REFUSED vector_of_matrix Vector(reshape(x, n, 2))
@form REFUSED reduced_numbers reduce(vcat, x)

const X = [-1.25, 0.25, 0.75, 2.0, 1.0, -0.5]
const CASES = [(X, 3, [3, 1, 1]), (X, 3, [2, 1]), (X, 3, Int64[]), (X, 3, [4]), (X, 3, [1, 0]), (X, 3, [-1]),
               (X, 3, [7]), (X, 3, [1, 2, 3, 1, 2, 3]), ([1.0, 2.0], 1, [1]), ([1.0, 2.0], 1, [2, 1]),
               (Float64[], 0, Int64[]), (Float64[], 0, [1])]

# The reported kernels, with a matrix and nested vectors as inputs.
@kernel pick(B::Matrix{Float64}, r::Vector{Int64}) = begin
    y = B[r, 2]
end
@kernel stack_matrices(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    y = vcat(A, B)
end
@kernel join_rows(rows::Vector{Vector{Float64}}) = begin
    y = reduce(vcat, rows)
end

# One loss reading `x` through every operation, and `c` weighing its entries.
@kernel reads_loss(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = begin
        A = reshape(x, n, 2)
        picked = sum(abs2, A[k, 2]) + 2.0 * sum(A[k, :]) + sum(abs2, A'[:, k] .* [1.0, 2.0])
        kept = sum(abs2, x[x .> 0.5])
        clamped = sum([clamp(v, -0.75, 1.5)^2 for v in x])
        S = vcat(A, 3.0 .* A)
        joined = reduce(vcat, [x[1:i] for i in k])
        picked + kept + clamped + sum(abs2, S) + sum(abs2, joined) + first(x) * last(x) + sum(abs2, Vector(x))
    end
end

# A loss of the lowest and highest entries of rows and columns, whose gradient
# reaches the chosen entries alone.
@kernel extrema_loss(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = begin
        A = reshape(x, n, 2)
        low, high = vec(minimum(A; dims = 2)), vec(maximum(A[k, :]; dims = 1))
        sum(low .* low) + 3.0 * sum(high .* high) + sum(maximum(abs2, A; dims = 2)) +
            sum(minimum(A; dims = 1)) + sum(maximum(A; dims = 2, init = 0.9))
    end
end

status_of(::Union{DimensionMismatch,ArgumentError}) = 1
status_of(::BoundsError) = 3
status_of(::InexactError) = 7
status_of(err) = throw(err)

const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::domain_error&) { return 7; }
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
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(name -> Libdl.dlsym(handle, name))
        finally
            Libdl.dlclose(handle)
        end
    end
end

function entry(fn, x, n, k)
    out, len = fill(-99.0, 64), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 64, len)
    status, status == 0 ? out[1:len[]] : nothing
end

struct VectorIn{T}; data::Ptr{T}; length::Int64; end
struct MatrixIn{T}; data::Ptr{T}; rows::Int64; cols::Int64; end
struct VectorOut{T}; data::Ptr{T}; capacity::Int64; length::Int64; end
struct MatrixOut{T}; data::Ptr{T}; capacity::Int64; rows::Int64; cols::Int64; end

@testset "C++ collection operations" begin
    for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
    end

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for (runtime, forms) in ((:portable, [BOTH; NESTED]), (:exceptions, BOTH))
        portable = runtime === :portable
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in forms]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in forms)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : String[]) do symbol
            @testset "$name" for (name, spec) in forms
                native, fn = prepare(spec; want = :result), symbol(portable ? name : Symbol(:checked_, name))
                for (x, n, k) in CASES
                    # Julia has no value for a reduction over no rows; its error differs by version.
                    if name in (:concatenated, :concatenated_integers) && isempty(k)
                        @test_throws Exception native(x, n, k)
                        @test first(entry(fn, x, n, k)) == 10
                        continue
                    end
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) : status == 0 && isequal(value, expected)
                    same || @info "C++ and native differ" runtime name n k expected status value
                    @test same
                end
            end
        end
    end

    @testset "matrix and nested inputs" begin
        sources = [cpp_source(spec; want = :y, name, runtime = :portable) for (name, spec) in
                   pairs((; pick, stack_matrices, join_rows))]
        compiled(sources; flags = ["-fno-exceptions", "-Wall", "-Werror"]) do symbol
            buffer = fill(NaN, 64)
            B, C, r = [1.0 2; 3 4; 5 6], [7.0 8], [3, 1, 1]
            rows = [[1.0, 2.0], Float64[], [3.0]]
            descriptors = [VectorIn(pointer(v), length(v)) for v in rows]
            GC.@preserve B C r rows descriptors buffer begin
                out = Ref((VectorOut(pointer(buffer), 64, -1),))
                @test ccall(symbol(:pick), Cint, (Ptr{Cvoid}, Ptr{Cvoid}),
                            Ref((MatrixIn(pointer(B), 3, 2), VectorIn(pointer(r), 3))), out) == 0
                @test buffer[1:out[][1].length] == prepare(pick)(B, r) == [6.0, 2.0, 2.0]
                matrix = Ref((MatrixOut(pointer(buffer), 64, -1, -1),))
                @test ccall(symbol(:stack_matrices), Cint, (Ptr{Cvoid}, Ptr{Cvoid}),
                            Ref((MatrixIn(pointer(B), 3, 2), MatrixIn(pointer(C), 1, 2))), matrix) == 0
                @test reshape(buffer[1:8], matrix[][1].rows, matrix[][1].cols) == prepare(stack_matrices)(B, C) == [B; C]
                @test ccall(symbol(:join_rows), Cint, (Ptr{Cvoid}, Ptr{Cvoid}),
                            Ref((VectorIn(pointer(descriptors), 3),)), out) == 0
                @test buffer[1:out[][1].length] == prepare(join_rows)(rows) == [1.0, 2.0, 3.0]
            end
        end
    end

    @testset "static Enzyme gradients" begin
        plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
        if !isfile(plugin) || clang === nothing || opt === nothing
            @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        else
            mktempdir() do dir
                unit, primal, reverse, library =
                    (joinpath(dir, f) for f in ("unit.cpp", "unit.ll", "unit.bc", "unit." * Libdl.dlext))
                losses = pairs((; reads_loss, extrema_loss))
                write(unit, join(cpp_source(spec; want = :result, name, runtime = :portable, gradient = :x)
                                 for (name, spec) in losses))
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $unit -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse`)
                run(`$clang -O2 -shared -fPIC $reverse -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (name, spec) in losses, (x, n, k) in ((X, 3, [3, 1, 1]), (X, 3, [2]), ([1.0, 2.0], 1, [1, 1]))
                        native, expected = prepare(spec; want = :result), zero(x)
                        Enzyme.autodiff(Reverse, Const(native), Active, Duplicated(copy(x), expected), Const(n), Const(k))
                        value, slopes = Ref(NaN), fill(NaN, length(x))
                        status = ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                                       (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ref{Float64}, Ptr{Float64}),
                                       x, length(x), n, k, length(k), value, slopes)
                        @test status == 0 && value[] ≈ native(x, n, k)
                        @test slopes ≈ expected
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
