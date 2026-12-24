module CppSliceWritesTests
# Array forms `cpp_source` translates with Julia's semantics (snag
# cpp-guide-cites-cc0db8b5): a transposed vector or matrix as a broadcast
# operand, `maximum`/`minimum` with `init`, and `=`, `.=` and `.op=` into a
# slice of an owned vector or matrix (a colon or unit range among the
# indices). Each compiled entry, in both runtimes, is compared with the native
# kernel on the same inputs: its value, or its error by status (portable).
using ReactiveKernels, Test, Libdl
import Enzyme
using ReactiveKernels: cpp_source

# Entries weighted by position, so a misplaced entry changes the value.
@traceable wsum(P::AbstractMatrix) = sum([P[i, j] * (i + 7 * j) for i in 1:size(P, 1), j in 1:size(P, 2)])
@traceable wsum(w::AbstractVector) = sum(w .* (1:length(w)))

# A transposed vector or matrix broadcast against arrays of other shapes.
@traceable function s_transpose(v, n)
    c = [Float64(j) for j in 1:n]
    A = [Float64(i + 2 * j) for i in 1:length(v), j in 1:n]
    B = [Float64(i - j) for i in 1:n, j in 1:length(v)]
    wsum(exp.(-2 .* (transpose(c) .+ v))) + wsum(A .* c') + wsum(A .+ transpose(B)) + wsum(v .- B')
end
# `v'` against a matrix whose second axis is not `length(v)`: a DimensionMismatch.
@traceable s_transpose_mismatch(v, n) = wsum(zeros(length(v), n) .+ v')

@traceable function s_init(v, n)
    ints = [i - 2 for i in 1:n]
    M = [v[k] * j for k in 1:length(v), j in 1:2]
    maximum(v; init = 0) + 10 * minimum(v; init = Inf) + 100 * maximum(abs, v; init = -1.0) +
        maximum(ints; init = 0) + minimum(ints; init = n) + maximum(M; init = -Inf) + minimum(abs2, M; init = 5.0)
end

# `init` folds whose Julia result type does not depend on the data, so native
# Enzyme can give the reference gradient (`maximum(ints; init = 0)` above is
# an `Int64` or a `Float64` in Julia).
@traceable function s_init_stable(v, n)
    M = [v[k] * j for k in 1:length(v), j in 1:2]
    maximum(v; init = 0.0) + 10 * minimum(v; init = Inf) + 100 * maximum(abs, v; init = -1.0) +
        n * maximum(M; init = -Inf) + minimum(abs2, M; init = 5.0)
end

# `=` into slices: columns, rows, ranges, linear ranges of a matrix and blocks.
@traceable function s_columns(v, n)
    P = zeros(length(v), n)
    for t in 1:n
        P[:, t] = v .* t
    end
    R = zeros(n, length(v))
    for i in 1:n
        R[i, :] = v .+ i
    end
    wsum(P) + wsum(R)
end
@traceable function s_ranges(v, n)
    w = zeros(length(v) + n)
    w[n+1:end] = v
    w[begin:n] = [Float64(i) for i in 1:n]
    M = zeros(2, n + 1)
    k = min(length(v), 2 * n + 1)
    M[2:k+1] = v[1:k]
    B = zeros(3, n + 1)
    B[2:3, 2:end] = [Float64(i * j) for i in 1:2, j in 1:n]
    # Julia matches the shapes but for axes of extent 1: a 1 × 6 matrix fills 2 × 3.
    C = zeros(2, 3)
    C[1:2, 1:3] = [Float64(j) for i in 1:1, j in 1:6]
    wsum(w) + wsum(M) + wsum(B) + wsum(C)
end
# A right-hand side that shares the destination's storage reads its old entries.
@traceable function s_alias(v, n)
    w = copy(v)
    if length(w) > 1
        w[2:end] = view(w, 1:length(w)-1)
    end
    u = copy(v)
    if length(u) > 1
        u[2:end] .= view(u, 1:length(u)-1) .* 2
    end
    wsum(w) + 10 * wsum(u) + n
end
# `=` of an array whose shape is not the slice's: a DimensionMismatch.
@traceable function s_mismatch(v, n)
    P = zeros(n, 2)
    P[:, 1] = v
    C = zeros(2, 3)
    C[1:2, 1:3] = [Float64(i) for i in 1:n, j in 1:1]
    wsum(P) + wsum(C)
end
# `=` of a number into a slice: Julia's ArgumentError, even into no entries.
@traceable function s_scalar(v, n)
    w = zeros(n)
    w[1:n] = 2.0
    wsum(w) + sum(v)
end
@traceable function s_bounds(v, n)
    w = zeros(3)
    w[n:n+1] = [1.0, 2.0]
    P = zeros(2, 2)
    P[:, n] .= 1.0
    wsum(w) + wsum(P) + sum(v)
end
# Each entry is converted as it is stored: an InexactError for a fraction.
@traceable function s_inexact(v, n)
    w = zeros(Int64, length(v))
    w[1:end] = v
    u = zeros(Int64, length(v), 1)
    u[:, 1] .= v .* n
    Float64(sum(w) + sum(u))
end

# `.=` and `.op=` into slices: numbers, vectors along columns, reads of the
# destination itself.
@traceable function s_broadcast(v, n)
    P = ones(length(v), n)
    for t in 1:n
        P[:, t] .= v .* t .+ P[:, max(t - 1, 1)]
    end
    if n > 0
        P[1:min(1, length(v)), :] .= 0.5
        P[:, n] .*= 3
    end
    M = zeros(3, n)
    M[1:2, :] .= [1.0, 2.0]
    M[3, :] .= [Float64(j) for j in 1:n]
    M[:, 1:min(1, n)] .+= 10
    Q = ones(length(v), 2)
    Q[:, 2] .+= v
    Q[:, 1] .-= v .* v
    w = copy(v)
    w[1:min(2, length(w))] .= 0.0
    wsum(P) + wsum(M) + wsum(Q) + wsum(w)
end
# `.=` into a whole vector of an array and of a dotted call over one, which
# 0.1.650 and 0.1.651 emitted with an undeclared loop index.
@traceable function s_whole(v, n)
    w = zeros(length(v))
    w .= v
    u = zeros(length(v))
    u .= 2 .* v .+ n
    wsum(w) + 10 * wsum(u)
end
@traceable function s_broadcast_mismatch(v, n)
    P = zeros(n, 2)
    P[:, 1] .= v
    wsum(P)
end

const NAMES = (:s_transpose, :s_transpose_mismatch, :s_init, :s_columns, :s_ranges, :s_alias,
               :s_mismatch, :s_scalar, :s_bounds, :s_inexact, :s_broadcast, :s_broadcast_mismatch, :s_whole)
for name in (NAMES..., :s_init_stable)
    k = Symbol(:k_, name)
    @eval @kernel $k(v::Vector{Float64}, n::Int64) = y = $name(v, n)
end

const VECTORS = ([1.0, -2.5, 3.0], [2.0], Float64[], [0.5, NaN, -7.0, 4.0], [3.0, 1.0],
                 [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
const COUNTS = (0, 1, 2, 3)

native(f, v, n) = try f(v, n) catch err; err end
same(a, b) = a === b || (a isa Real && b isa Real && (a == b || (isnan(a) && isnan(b)) ||
                                                      isapprox(a, b; rtol = 1e-13)))
# An ArgumentError or DimensionMismatch is status 1, a BoundsError 3, an
# InexactError 7.
status(err) = err isa Union{ArgumentError,DimensionMismatch} ? 1 : err isa BoundsError ? 3 :
    err isa InexactError ? 7 : -1

@testset "cpp_source: transposed operands, init reductions and slice writes" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    seen = Set{Tuple{Symbol,Int}}()
    for runtime in (:exceptions, :portable)
        sources = [cpp_source(getfield(@__MODULE__, Symbol(:k_, name)); want = :y, name, runtime) for name in NAMES]
        mktempdir() do dir
            source, library = joinpath(dir, "slices.cpp"), joinpath(dir, "slices." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            log = joinpath(dir, "warnings.txt")
            run(pipeline(`$compiler -std=c++17 -O1 -Wall -Wextra -fPIC -shared $flags $source -o $library`;
                         stderr = log))
            @test read(log, String) == ""
            handle = Libdl.dlopen(library)
            try
                result = Ref(NaN)
                for name in NAMES
                    f = prepare(getfield(@__MODULE__, Symbol(:k_, name)); want = :y)
                    entry = Libdl.dlsym(handle, name)
                    for v in VECTORS, n in COUNTS
                        expected = native(f, v, n)
                        label = (name, repr(v), n)
                        if expected isa Exception
                            push!(seen, (name, status(expected)))
                            @test (label, status(expected)) != (label, -1)
                            runtime === :portable || continue
                            code = ccall(entry, Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}),
                                         v, length(v), n, result)
                            @test (label, code) == (label, status(expected))
                        else
                            push!(seen, (name, 0))
                            actual = if runtime === :portable
                                code = ccall(entry, Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}),
                                             v, length(v), n, result)
                                @test (label, code) == (label, 0)
                                result[]
                            else
                                ccall(entry, Float64, (Ptr{Float64}, Int64, Int64), v, length(v), n)
                            end
                            @test (label, same(actual, expected)) == (label, true)
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
    # Every case ran, and the error cases raised the error they exist for.
    @test all(name -> (name, 0) in seen, (:s_transpose, :s_init, :s_columns, :s_ranges, :s_alias,
                                          :s_broadcast, :s_bounds, :s_inexact,
                                          :s_transpose_mismatch, :s_broadcast_mismatch, :s_whole))
    @test all(in(seen), ((:s_transpose_mismatch, 1), (:s_mismatch, 1), (:s_scalar, 1), (:s_bounds, 3),
                         (:s_inexact, 7), (:s_broadcast_mismatch, 1)))
end

# The reverse gradient of the compiled entries, from the plugin's static
# Enzyme pass, is native Enzyme's: the slice stores, the transposed reads and
# the `init` reductions differentiate as the stores and reads Julia makes.
const GRADIENT_NAMES = (:s_transpose, :s_init_stable, :s_columns, :s_ranges, :s_alias, :s_broadcast)

@testset "cpp_source: static Enzyme reverse through slice writes" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        return
    end
    source = join([cpp_source(getfield(@__MODULE__, Symbol(:k_, name)); want = :y, name, runtime = :portable)
                   for name in GRADIENT_NAMES], "\n")
    driver = """
    extern "C" { extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...); }
    """ * join(["""
    extern "C" double $(name)_objective(double* v, int64_t length, int64_t n) {
      double y = 0.0;
      return $name(v, length, n, &y) == 0 ? y : -99.0;
    }
    extern "C" void $(name)_reverse(double* v, double* dv, int64_t length, int64_t n) {
      __enzyme_autodiff((void*)$(name)_objective, enzyme_dup, v, dv, enzyme_const, length, enzyme_const, n);
    }
    """ for name in GRADIENT_NAMES])
    mktempdir() do dir
        file, library = joinpath(dir, "slices.cpp"), joinpath(dir, "slices." * Libdl.dlext)
        primal, reverse = joinpath(dir, "primal.ll"), joinpath(dir, "reverse.bc")
        write(file, source * driver)
        run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
        run(`$clang -O2 -shared -fPIC $reverse -o $library`)
        handle = Libdl.dlopen(library)
        try
            for name in GRADIENT_NAMES
                f = prepare(getfield(@__MODULE__, Symbol(:k_, name)); want = :y)
                entry = Libdl.dlsym(handle, Symbol(name, :_reverse))
                for v in ([1.0, -2.5, 3.0], [2.0], [0.5, 1.5, -7.0, 4.0]), n in 1:3
                    expected = zero(v)
                    Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Duplicated(copy(v), expected),
                                    Enzyme.Const(n))
                    before, dv = copy(v), zero(v)
                    ccall(entry, Cvoid, (Ptr{Float64}, Ptr{Float64}, Int64, Int64), v, dv, length(v), n)
                    @test ((name, v, n), dv ≈ expected) == ((name, v, n), true)
                    @test v == before
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

# Writes that keep a stated refusal: an input is read-only, and `.=` into one
# indexed entry (a zero-dimensional view) is not translated.
@traceable r_input(v) = (v[1:2] = [1.0, 2.0]; sum(v))
@traceable r_entry(v) = (w = copy(v); w[1] .= 2.0; sum(w))
@kernel k_r_input(v::Vector{Float64}) = y = r_input(v)
@kernel k_r_entry(v::Vector{Float64}) = y = r_entry(v)

@testset "cpp_source: slice write refusals" begin
    @test_throws r"writing a borrowed input is not permitted" cpp_source(k_r_input; want = :y, runtime = :portable)
    @test_throws r"a broadcast into one indexed entry" cpp_source(k_r_entry; want = :y, runtime = :portable)
end

# An array on the right is computed once, not again for each check and entry.
@kernel stored_array(x::Vector{Float64}, j::Int64) = y = begin
    M = zeros(length(x), 3)
    M[:, j] .= cumsum(x)
    sum(M)
end
@kernel added_array(x::Vector{Float64}, j::Int64) = y = begin
    M = zeros(length(x), 3)
    M[:, j] .+= cumsum(x)
    sum(M)
end
@testset "cpp_source: an array stored into a slice is computed once" begin
    for spec in (stored_array, added_array), runtime in (:exceptions, :portable)
        @test count("cumsum_length = ", cpp_source(spec; want = :y, runtime)) == 1
    end
end
end
