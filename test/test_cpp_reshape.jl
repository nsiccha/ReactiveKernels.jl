module CppReshapeTests

# `reshape(x, dims...)`, `vec(A)` and `permutedims(A)` in emitted C++
# (`_cpp_reshape`, `_cpp_reshaped` and `_cpp_permutedims` in src/cpp_calls.jl).
# Each emitted kernel is compiled and compared with the native `prepare` of the
# same kernel, its errors with Julia's. Julia's `reshape` and `vec` share their
# argument's storage: the portable runtime shares it too, and the exception
# runtime, which cannot, refuses wherever a write could tell the difference.
# Static Enzyme gradients run when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21
# Enzyme plugin (with clang++-21 and opt-21).

using ReactiveKernels, Test, Libdl, Enzyme

# Every kernel takes a vector `x` of `2n` numbers, `n` and the positions `1:2n`.
const BOTH = Pair{Symbol,Any}[]
const SHARED = Pair{Symbol,Any}[]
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

# Translated by both runtimes: the array reshaped is an input or a temporary.
@form BOTH rs_input vec(permutedims(reshape(x, 2, n)))
@form BOTH rs_colon_last vec(permutedims(reshape(x, 2, :)))
@form BOTH rs_colon_first vec(permutedims(reshape(x, :, 2)))
@form BOTH rs_three_axes vec(reshape(x, 1, 2, n))
@form BOTH rs_colon_only reshape(permutedims(reshape(x, 2, n)), :)
@form BOTH rs_one_extent reshape(permutedims(reshape(x, 2, n)), 2n)
@form BOTH rs_vector reshape(x, 2n) .* 2.0
@form BOTH rs_tuple vec(permutedims(reshape(x, (n, 2))))
@form BOTH rs_tuple_colon vec(permutedims(reshape(x, (2, :))))
@form BOTH rs_tuple_local begin
    shape = (2, n)
    vec(permutedims(reshape(x, shape)))
end
@form BOTH rs_size begin
    M = permutedims(reshape(x, 2, n))
    vec(permutedims(reshape(x, size(M))))
end
@form BOTH rs_temporary vec(permutedims(reshape(x .* 2.0, 2, n)))
@form BOTH rs_slice vec(permutedims(reshape(x[1:end], 2, n)))
@form BOTH rs_view vec(permutedims(reshape(view(x, 1:2n), 2, n)))
@form BOTH rs_view_whole vec(permutedims(reshape(view(x, :), 2, n)))
# A vector as one row, as ReactiveKernelsPPL's `_row_of` gives a multivariate
# slice prior's shared mean (snag `cpp-source-of-vi-4c2db64f`).
row_of(v) = reshape(view(v, :), 1, length(v))
@form BOTH rs_row_helper vec(reshape(1:n, n, 1) .* row_of(x))
@form BOTH rs_row_temporary vec(row_of(x .* 2.0))
@form BOTH rs_conditional vec(permutedims(n > 1 ? reshape(x, 2, n) : reshape(x, n, 2)))
@form BOTH rs_loop begin
    w = zeros(2n)
    for i in 1:n
        M = reshape(x .* i, 2, n)
        w[i] = M[2, i]
    end
    w
end
@form BOTH rs_indices begin
    M = reshape(k, 2, n)
    [x[M[2, j]] for j in 1:n]
end
@form BOTH rs_bools begin
    M = reshape(x .> 0.0, 2, n)
    [M[1, j] ? x[j] : 0.5 for j in 1:n]
end
@form BOTH rs_range begin
    M = reshape(1:2n, 2, n)
    [1.0 * M[1, j] + M[2, j] for j in 1:n]
end
@form BOTH rs_row vec(reshape(x, 2, n) .* reshape(1:n, 1, n))
@form BOTH rs_broadcast_row vec(reshape(x, 2, n) .* permutedims(k[1:n]))
@form BOTH pd_vector begin
    M = permutedims(x)
    [M[1, j] * size(M, 1) for j in 1:size(M, 2)]
end
@form BOTH pd_range begin
    M = permutedims(1:n)
    [1.0 * M[1, j] for j in 1:n]
end
@form BOTH pd_row begin
    M = permutedims(transpose(x))
    [M[i, 1] * size(M, 2) for i in 1:size(M, 1)]
end
@form BOTH pd_transposed begin
    M = reshape(x, 2, n)
    vec(permutedims(transpose(M)))
end
@form BOTH pd_written begin
    M = permutedims(reshape(x, 2, n))
    for j in 1:2, i in 1:n
        M[i, j] += 10.0 * i + j
    end
    [M[i, 2] for i in 1:n]
end

# Sizes that do not fit, which Julia refuses when the kernel runs.
@form BOTH bad_extents vec(reshape(x, 2, n + 1))
@form BOTH bad_negative vec(reshape(x, -2, -n - 1))
@form BOTH bad_vector reshape(x, 2n + 1)
@form BOTH bad_colon vec(reshape(x, 2n + 1, :))
@form BOTH bad_colon_negative vec(reshape(x, -1, :))

# Kernels that hold a writable array under two names.
@form SHARED alias_read begin
    w = x .* 2.0
    M = reshape(w, 2, n)
    w .+ sum(M)
end
@form SHARED alias_parent_written begin
    w = copy(x)
    M = reshape(w, 2, n)
    for i in 1:2n
        w[i] = 5.0 * i
    end
    vec(permutedims(M))
end
@form SHARED alias_written begin
    w = copy(x)
    M = reshape(w, 2, n)
    for j in 1:n
        M[2, j] = 5.0 * j
    end
    w
end
@form SHARED alias_both_written begin
    w = copy(x)
    v = vec(reshape(w, 2, n))
    for i in 1:n
        v[i] = 4.0 * i
        w[i + n] = v[i] + 1.0
    end
    v .- w .+ w
end
@form SHARED alias_vec begin
    M = permutedims(reshape(x, 2, n))
    v = vec(M)
    for i in 1:n
        v[i] = 7.0
    end
    vec(permutedims(M))
end
@form SHARED alias_filled begin
    w = zeros(2n)
    for i in 1:2n
        w[i] = x[i] + i
    end
    vec(permutedims(reshape(w, 2, n)))
end
# `w` is read here for the last time, and `M` still holds its storage.
@form SHARED alias_last_read begin
    w = x .* 2.0
    M = reshape(w, 2, n)
    v = copy(w)
    for i in 1:2n
        v[i] = -1.0
    end
    vec(permutedims(M)) .+ v
end
# The array a conditional picks is an existing one, not a temporary.
@form SHARED alias_conditional begin
    w = copy(x)
    v = x .* 2.0
    r = vec(permutedims(reshape(n > 1 ? w : v, 2, n)))
    r .+ w .+ v
end

# Forms neither runtime translates.
const REFUSED = Pair{Symbol,Any}[]
@form REFUSED no_colons vec(reshape(x, :, :))
@form REFUSED no_four_axes vec(reshape(x, 1, 1, 2, n))
@form REFUSED no_narrow_extent vec(reshape(x, Int32(2), n))
@form REFUSED no_permutation vec(permutedims(reshape(x, 2, n), (2, 1)))
@form REFUSED no_transposed vec(reshape(transpose(reshape(x, 2, n)), 2, n))
# A kernel refuses a statement that writes into an input; a function whose name
# does not say that it writes is found by the translation.
@traceable function written_in_no_input_write(x, n)
    M = reshape(x, 2, n)
    M[1, 1] = 1.0
    vec(M)
end
@form REFUSED no_input_write written_in_no_input_write(x, n)

# With a `:` beside an extent of 0, Julia through 1.11 raises a `DivideError`;
# from 1.12 the `:` of an empty array is 0 and any other length is refused.
@kernel colon_zero(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = vec(reshape(x, 0, :))
end

# Extents whose product wraps to 0: from 1.12 on Julia refuses them for an
# empty array as well.
@kernel wrapped_extents(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
    result = vec(reshape(x, 4611686018427387904, 4))
end

# Matrix ports and results, of the portable runtime.
@kernel mat_permuted(A::Matrix{Float64}) = begin result = permutedims(A) end
@kernel mat_reshaped(A::Matrix{Float64}) = begin result = reshape(A, size(A, 2), :) end
@kernel mat_both(A::Matrix{Float64}) = begin
    flat = vec(permutedims(A))
    result = permutedims(reshape(flat, size(A, 2), size(A, 1)))
end
@kernel mat_float32(A::Matrix{Float32}) = begin result = permutedims(A) end
@kernel mat_integer(A::Matrix{Int64}) = begin result = permutedims(A) end

# A renewal of several series, with a history per series: the scan reads the
# past step by step (series by series within a step) and its result returns
# series by series, as BRM's EpiRenewal example writes it.
@kernel series_renewal(weights::Vector{Float64}, R::Vector{Float64}, past::Vector{Float64}, H::Int64) = begin
    history = reshape(past, H, :)
    P = size(history, 2)
    T = div(length(R), P)
    seeds = vec(permutedims(history))
    path = ReactiveKernels.scan(1:(T * P); init = 0, history = seeds) do S, cell, earlier
        t = div(cell - 1, P) + 1
        g = cell - (t - 1) * P
        force = sum(weights[s] * earlier[(H + t - s - 1) * P + g] for s in 1:min(length(weights), H + t - 1); init = 0.0)
        (S, R[(g - 1) * T + t] * force)
    end
    result = vec(permutedims(reshape(path[(H * P + 1):end], P, T)))
    return result
end
@kernel series_loss(weights::Vector{Float64}, R::Vector{Float64}, past::Vector{Float64}, H::Int64) = begin
    result = sum(abs2, series_renewal(weights, R, past, H))
end

# Derivatives through the shared storage and through a transposed copy.
@kernel grad_copy(x::Vector{Float64}, c::Vector{Float64}, n::Int64) = begin
    result = sum(vec(permutedims(reshape(x .* x, 2, n))) .* c)
end
@kernel grad_shared(x::Vector{Float64}, c::Vector{Float64}, n::Int64) = begin
    result = begin
        w = copy(x)
        M = reshape(w, 2, n)
        for j in 2:n
            M[1, j] = M[1, j] * M[2, j - 1]
            w[2j] = w[2j] + M[1, j]^2
        end
        sum(vec(M) .* c)
    end
end

@kernel grad_row(x::Vector{Float64}, c::Vector{Float64}, n::Int64) = begin
    result = sum(vec(row_of(x)) .* view(x .* c, :))
end

status_of(::Union{DimensionMismatch,ArgumentError}) = 1
status_of(::BoundsError) = 3
status_of(err) = throw(err)

# Each entry writes a vector of at most `capacity` numbers; `checked_` entries
# turn the exception runtime's errors into the portable runtime's statuses.
const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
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
        file, library = joinpath(dir, "reshape.cpp"), joinpath(dir, "reshape." * Libdl.dlext)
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

struct MatrixIn{T}; data::Ptr{T}; rows::Int64; cols::Int64; end
struct MatrixOut{T}; data::Ptr{T}; capacity::Int64; rows::Int64; cols::Int64; end
function matrix_entry(fn, A::Matrix{T}) where {T}
    buffer = fill(T(-99), 64)
    GC.@preserve A buffer begin
        out = Ref((MatrixOut(pointer(buffer), 64, -1, -1),))
        status = ccall(fn, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), Ref((MatrixIn(pointer(A), size(A)...),)), out)
        r = out[][1]
        status, reshape(buffer[1:(r.rows * r.cols)], r.rows, r.cols)
    end
end

@testset "C++ reshape, vec and permutedims" begin
    for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
    end
    for (name, spec) in SHARED
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime = :exceptions)
    end

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for (runtime, forms) in
            ((:portable, [BOTH; SHARED]), (:exceptions, BOTH))
        portable = runtime === :portable
        all_forms = [forms; :colon_zero => colon_zero; :wrapped_extents => wrapped_extents]
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in all_forms]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in all_forms)...)
        compiled(sources; flags = portable ? ["-fno-exceptions"] : String[]) do symbol
            fn(name) = symbol(portable ? name : Symbol(:checked_, name))
            for (name, spec) in forms
                native = prepare(spec; want = :result)
                for n in (0, 1, 3, 5)
                    x, k = collect(range(-1.3; step = 0.7, length = 2n)), collect(1:2n)
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn(name), x, n, k)
                    same = expected isa Exception ? status == status_of(expected) : status == 0 && value == expected
                    same || @info "C++ and native differ" runtime name n expected status value
                    @test same
                end
            end
            @test entry(fn(:colon_zero), Float64[], 0, Int64[]) == (0, Float64[])
            @test first(entry(fn(:colon_zero), [1.0], 0, Int64[])) == 1
            @test all(x -> first(entry(fn(:wrapped_extents), x, 0, Int64[])) == 1, (Float64[], [1.0]))
        end
    end

    @testset "matrix ports" begin
        specs = (; mat_permuted, mat_reshaped, mat_both, mat_float32, mat_integer)
        sources = [cpp_source(spec; want = :result, name, runtime = :portable) for (name, spec) in pairs(specs)]
        compiled(sources; flags = ["-fno-exceptions"]) do symbol
            for (name, spec) in pairs(specs), (rows, cols) in ((1, 1), (2, 3), (3, 2), (1, 5), (0, 3), (3, 0), (0, 0))
                T = name === :mat_float32 ? Float32 : name === :mat_integer ? Int64 : Float64
                A = T.(reshape(1:(rows * cols), rows, cols))
                # `reshape(A, 0, :)`, which Julia through 1.11 refuses.
                expected = name === :mat_reshaped && cols == 0 ? zeros(0, 0) : prepare(spec; want = :result)(A)
                @test matrix_entry(symbol(name), A) == (0, expected)
            end
        end
    end

    @testset "several series" begin
        source = cpp_source(series_renewal; want = :result, name = :series_renewal, runtime = :portable)
        compiled([source]; flags = ["-fno-exceptions"]) do symbol
            native = prepare(series_renewal; want = :result)
            for (H, P, T) in ((3, 2, 5), (1, 1, 4), (4, 3, 2))
                weights, R = [0.5, 0.3, 0.2], collect(range(0.8; step = 0.05, length = T * P))
                past, out, len = collect(range(1.0; step = 0.4, length = H * P)), fill(-99.0, 64), Ref(Int64(-1))
                status = ccall(symbol(:series_renewal), Cint,
                    (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                    weights, 3, R, length(R), past, length(past), H, out, 64, len)
                @test status == 0 && out[1:len[]] == native(weights, R, past, H)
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
                unit, primal, reverse_bc, library =
                    (joinpath(dir, f) for f in ("unit.cpp", "unit.ll", "unit.bc", "unit." * Libdl.dlext))
                write(unit, join((cpp_source(grad_copy; want = :result, name = :grad_copy, runtime = :portable, gradient = :x),
                                  cpp_source(grad_shared; want = :result, name = :grad_shared, runtime = :portable, gradient = :x),
                                  cpp_source(grad_row; want = :result, name = :grad_row, runtime = :portable, gradient = :x),
                                  cpp_source(series_loss; want = :result, name = :series_loss, runtime = :portable,
                                             gradient = (:R, :past))), "\n"))
                run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $unit -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse_bc`)
                run(`$clang -O2 -shared -fPIC $reverse_bc -o $library`)
                handle = Libdl.dlopen(library)
                for (name, spec) in (:grad_copy => grad_copy, :grad_shared => grad_shared, :grad_row => grad_row),
                        n in (1, 3, 6)
                    x, c = collect(range(-1.3; step = 0.31, length = 2n)), collect(range(0.4; step = 0.17, length = 2n))
                    native, expected = prepare(spec; want = :result), zeros(2n)
                    autodiff(Reverse, Const(native), Active, Duplicated(copy(x), expected), Const(c), Const(n))
                    value, dx = Ref(NaN), fill(NaN, 2n)
                    status = ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                        (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                        x, 2n, c, 2n, n, value, dx)
                    @test status == 0 && value[] ≈ native(x, c, n) && isapprox(dx, expected; rtol = 1e-12)
                end
                for (H, P, T) in ((3, 2, 5), (1, 1, 4))
                    weights, R = [0.5, 0.3, 0.2], collect(range(0.8; step = 0.05, length = T * P))
                    past = collect(range(1.0; step = 0.4, length = H * P))
                    native = prepare(series_loss; want = :result)
                    expected = zero(R), zero(past)
                    autodiff(Reverse, Const(native), Active, Const(weights), Duplicated(copy(R), expected[1]),
                             Duplicated(copy(past), expected[2]), Const(H))
                    value, dR, dpast = Ref(NaN), fill(NaN, length(R)), fill(NaN, length(past))
                    status = ccall(Libdl.dlsym(handle, :series_loss_gradient), Cint,
                        (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Int64,
                         Ref{Float64}, Ptr{Float64}, Ptr{Float64}),
                        weights, 3, R, length(R), past, length(past), H, value, dR, dpast)
                    @test status == 0 && value[] ≈ native(weights, R, past, H) &&
                          isapprox(dR, expected[1]; rtol = 1e-12) && isapprox(dpast, expected[2]; rtol = 1e-12)
                end
                Libdl.dlclose(handle)
            end
        end
    end
end

end
