module CppLibraryCallsTests

# Base, LinearAlgebra and LogExpFunctions calls that `cpp_source` translates
# with Julia's semantics (src/cpp_calls.jl): each emitted kernel is compiled
# and compared with the native `prepare` of the same kernel, in both runtimes
# where the exception runtime's ABI supports the types.

using ReactiveKernels, Test, Libdl, Enzyme
using LinearAlgebra: dot
import LogExpFunctions

@kernel lib_dot(x::Vector{Float64}, y::Vector{Float64}) = begin result = dot(x, y) end
@kernel lib_row_dot(x::Vector{Float64}, y::Vector{Float64}) = begin result = transpose(x) * y end
@kernel lib_shift_one(depth::Int64) = begin result = 1 << depth end
@kernel lib_shl(x::Int64, n::Int64) = begin result = x << n end
@kernel lib_shr(x::Int64, n::Int64) = begin result = x >> n end
@kernel lib_shl32(x::Int32, n::Int64) = begin result = x << n end
@kernel lib_oftype(x::Float64) = begin result = oftype(x, -Inf) end
@kernel lib_oftype_int(n::Int64, y::Float64) = begin result = oftype(n, y) end
@kernel lib_div(a::Int64, b::Int64) = begin result = div(a, b) end
@kernel lib_isodd(n::Int64) = begin result = isodd(n) end
@kernel lib_iseven(n::Int64) = begin result = iseven(n) end
@kernel lib_logaddexp(a::Float64, b::Float64) = begin result = LogExpFunctions.logaddexp(a, b) end
@kernel lib_logaddexp32(a::Float32, b::Float32) = begin result = LogExpFunctions.logaddexp(a, b) end
@kernel lib_log1pexp(x::Float64) = begin result = LogExpFunctions.log1pexp(x) end
@kernel lib_log1pexp32(x::Float32) = begin result = LogExpFunctions.log1pexp(x) end
@kernel lib_affine(x::Vector{Float64}, y::Vector{Float64}, a::Float64) = begin
    result = x + a * y - y / a + y * a
end
@kernel lib_negate(x::Vector{Float64}) = begin result = -x end
@kernel lib_row_matrix(m::Matrix{Float64}, p::Vector{Float64}) = begin result = vec(transpose(p) * m) end
@kernel lib_matrix_vector(m::Matrix{Float64}, p::Vector{Float64}) = begin result = m * p end
@kernel lib_matrix_product(m::Matrix{Float64}) = begin result = m * m end
@kernel lib_matrix_transpose(m::Matrix{Float64}) = begin result = transpose(m) end

# Scalar objectives for ordinary reverse: each product reaches the result
# through a `dot` with fixed weights.
@kernel ad_affine_loss(x::Vector{Float64}, y::Vector{Float64}, a::Float64, w::Vector{Float64}) = begin
    result = dot(x + a * y - y / a + y * a, w)
end
@kernel ad_row_matrix_loss(m::Matrix{Float64}, p::Vector{Float64}, w::Vector{Float64}) = begin
    result = dot(vec(transpose(p) * m), w)
end
@kernel ad_matrix_vector_loss(m::Matrix{Float64}, q::Vector{Float64}, w::Vector{Float64}) = begin
    result = dot(m * q, w)
end

const SCALAR_KERNELS = (
    (lib_dot, :lib_dot), (lib_row_dot, :lib_row_dot), (lib_shift_one, :lib_shift_one),
    (lib_shl, :lib_shl), (lib_shr, :lib_shr), (lib_shl32, :lib_shl32),
    (lib_oftype, :lib_oftype), (lib_oftype_int, :lib_oftype_int), (lib_div, :lib_div),
    (lib_isodd, :lib_isodd), (lib_iseven, :lib_iseven), (lib_logaddexp, :lib_logaddexp),
    (lib_logaddexp32, :lib_logaddexp32), (lib_log1pexp, :lib_log1pexp),
    (lib_log1pexp32, :lib_log1pexp32), (lib_affine, :lib_affine), (lib_negate, :lib_negate))
const MATRIX_KERNELS = ((lib_row_matrix, :lib_row_matrix), (lib_matrix_vector, :lib_matrix_vector))

const PREPARED = IdDict{Any,Any}()
native(spec, args...) = get!(() -> prepare(spec; want = :result), PREPARED, spec)(args...)

# The C library and Julia's own `exp`/`log1p` round independently.
agrees(actual, expected) = isfinite(expected) && !iszero(expected) ?
    isapprox(actual, expected; rtol = 4eps(typeof(expected))) : isequal(actual, expected)

const COUNTS = Int64[typemin(Int64), -200, -65, -64, -63, -1, 0, 1, 3, 31, 32, 62, 63, 64, 65, 200,
                     typemax(Int64)]
const INTEGERS = Int64[typemin(Int64), -7, -6, -1, 0, 1, 5, 6, typemax(Int64)]

function float_operands(T)
    special = T[-Inf, -800, -40, -1, -zero(T), zero(T), 1, 20, 40, Inf, NaN]
    # Each branch boundary of `log1pexp`, and its neighbours.
    for t in (T(-745.1332191019412), T(-36.7368005696771), T(18.021826694558577), T(33.23111882352963),
              -103.97208f0, -16.635532f0, 7.9711924f0, 13.993f0)
        append!(special, (prevfloat(T(t)), T(t), nextfloat(T(t))))
    end
    special
end

# Records of the portable aggregate ABI for a matrix and a vector input and a
# vector WANT (`cpp_header` of `lib_row_matrix`).
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct VectorIn; data::Ptr{Float64}; length::Int64; end
struct ProductInputs; m::MatrixIn; p::VectorIn; end
struct VectorOut; data::Ptr{Float64}; capacity::Int64; length::Int64; end
struct ProductOutputs; result::VectorOut; end

function call_product(fn, m, p, capacity)
    out = fill(-99.0, capacity)
    GC.@preserve m p out begin
        inputs = Ref(ProductInputs(MatrixIn(pointer(m), size(m)...), VectorIn(pointer(p), length(p))))
        outputs = Ref(ProductOutputs(VectorOut(capacity == 0 ? C_NULL : pointer(out), capacity, -1)))
        status = ccall(fn, Cint, (Ref{ProductInputs}, Ref{ProductOutputs}), inputs, outputs)
    end
    status, out[1:max(0, outputs[].result.length)]
end

# The exception runtime's errors as statuses, so that both runtimes share one check.
const CHECKED_WRAPPERS = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::domain_error&) { return 4; }
  catch (...) { return 99; }
}
extern "C" int checked_lib_dot(const double* x, int64_t nx, const double* y, int64_t ny, double* out) {
  return rk_checked([&] { *out = lib_dot(x, nx, y, ny); });
}
extern "C" int checked_lib_affine(const double* x, int64_t nx, const double* y, int64_t ny, double a,
                                  double* out, int64_t capacity, int64_t* length) {
  return rk_checked([&] { *length = lib_affine(x, nx, y, ny, a, out, capacity); });
}
extern "C" int checked_lib_div(int64_t a, int64_t b, int64_t* out) {
  return rk_checked([&] { *out = lib_div(a, b); });
}
extern "C" int checked_lib_oftype_int(int64_t n, double y, int64_t* out) {
  return rk_checked([&] { *out = lib_oftype_int(n, y); });
}
"""

# Portable status calls and the exception runtime's checked wrappers share
# these signatures; other exception-runtime kernels return their value.
status_dot(fn, x, y, out) = ccall(fn, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Float64}),
                                  x, length(x), y, length(y), out)
status_affine(fn, x, y, a, out, count) = ccall(fn, Cint,
    (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Float64, Ptr{Float64}, Int64, Ref{Int64}),
    x, length(x), y, length(y), a, out, length(out), count)
status_div(fn, a, b, out) = ccall(fn, Cint, (Int64, Int64, Ref{Int64}), a, b, out)
status_oftype_int(fn, n, y, out) = ccall(fn, Cint, (Int64, Float64, Ref{Int64}), n, y, out)

# ccall's types must be literal, and a static parameter cannot name them, so
# each scalar signature (result type, argument types) gets its own method.
for (T, As) in ((Int64, (Int64,)), (Int64, (Int64, Int64)), (Int32, (Int32, Int64)), (Bool, (Int64,)),
                (Float64, (Float64,)), (Float64, (Float64, Float64)), (Float32, (Float32,)),
                (Float32, (Float32, Float32)))
    args = [:(args[$i]) for i in eachindex(As)]
    @eval function scalar(fn, runtime, ::Type{$T}, args::Tuple{$(As...)})
        runtime === :exceptions && return ccall(fn, $T, ($(As...),), $(args...))
        out = Ref{$T}()
        ccall(fn, Cint, ($(As...), Ref{$T}), $(args...), out) == 0 || return :failed
        out[]
    end
end
function negate(fn, runtime, x)
    out = fill(-99.0, length(x))
    if runtime === :exceptions
        count = ccall(fn, Int64, (Ptr{Float64}, Int64, Ptr{Float64}, Int64), x, length(x), out, length(out))
    else
        n = Ref(Int64(-1))
        @test ccall(fn, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                    x, length(x), out, length(out), n) == 0
        count = n[]
    end
    out[1:count]
end

@testset "C++ translations of Base, LinearAlgebra and LogExpFunctions calls" begin
    # `m * m` and `transpose(m)` of a matrix are not translated: emitting the
    # call would apply a C++ operator the runtime does not define, so the
    # emitter names the unsupported call instead of producing source that
    # fails to compile.
    @test_throws CppEmissionError cpp_source(lib_matrix_product; want = :result, runtime = :portable)
    @test_throws CppEmissionError cpp_source(lib_matrix_transpose; want = :result, runtime = :portable)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            kernels = runtime === :portable ? (SCALAR_KERNELS..., MATRIX_KERNELS...) : SCALAR_KERNELS
            sources = [cpp_source(spec; want = :result, name, runtime) for (spec, name) in kernels]
            mktempdir() do dir
                source = joinpath(dir, "library_calls.cpp")
                library = joinpath(dir, "library_calls." * Libdl.dlext)
                write(source, join(sources, "\n") * (runtime === :portable ? "" : CHECKED_WRAPPERS))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
                handle = Libdl.dlopen(library)
                checked(name) = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:checked_, name))
                symbol(name) = Libdl.dlsym(handle, name)
                try
                    @testset "dot and transposed-vector products ($runtime)" begin
                        out = Ref(-99.0)
                        for n in (0, 1, 7, 33)
                            x, y = collect(0.5:1.0:n), collect(range(-2.0; step = 0.37, length = n))
                            @test status_dot(checked(:lib_dot), x, y, out) == 0
                            @test agrees(out[], native(lib_dot, x, y))
                            row = if runtime === :portable
                                @test status_dot(symbol(:lib_row_dot), x, y, out) == 0
                                out[]
                            else
                                ccall(symbol(:lib_row_dot), Float64, (Ptr{Float64}, Int64, Ptr{Float64}, Int64),
                                      x, length(x), y, length(y))
                            end
                            @test agrees(row, native(lib_row_dot, x, y))
                        end
                        # A length mismatch is LinearAlgebra's DimensionMismatch: status 1.
                        @test_throws DimensionMismatch native(lib_dot, [1.0, 2.0], [1.0])
                        out[] = -99.0
                        @test status_dot(checked(:lib_dot), [1.0, 2.0], [1.0], out) == 1
                        @test out[] == -99.0
                    end

                    @testset "integer shifts, div, parity and oftype ($runtime)" begin
                        for n in COUNTS
                            @test scalar(symbol(:lib_shift_one), runtime, Int64, (n,)) === native(lib_shift_one, n)
                            for x in INTEGERS
                                @test scalar(symbol(:lib_shl), runtime, Int64, (x, n)) === native(lib_shl, x, n)
                                @test scalar(symbol(:lib_shr), runtime, Int64, (x, n)) === native(lib_shr, x, n)
                                x32 = x % Int32
                                @test scalar(symbol(:lib_shl32), runtime, Int32, (x32, n)) === native(lib_shl32, x32, n)
                            end
                        end
                        out = Ref(Int64(-99))
                        for a in INTEGERS, b in INTEGERS
                            expected = try
                                native(lib_div, a, b)
                            catch err
                                err isa DivideError || rethrow()
                                :divide_error
                            end
                            out[] = -99
                            status = status_div(checked(:lib_div), a, b, out)
                            if expected === :divide_error
                                # A zero divisor and typemin ÷ -1 are Julia's DivideError: status 4.
                                @test (status, out[]) == (4, -99)
                            else
                                @test (status, out[]) == (0, expected)
                            end
                        end
                        for n in INTEGERS
                            @test scalar(symbol(:lib_isodd), runtime, Bool, (n,)) === native(lib_isodd, n)
                            @test scalar(symbol(:lib_iseven), runtime, Bool, (n,)) === native(lib_iseven, n)
                        end
                        @test scalar(symbol(:lib_oftype), runtime, Float64, (2.5,)) === native(lib_oftype, 2.5) === -Inf
                        @test (status_oftype_int(checked(:lib_oftype_int), 1, 3.0, out), out[]) == (0, 3)
                        # `oftype(1, 2.5)` is Julia's InexactError: status 7 in the
                        # portable runtime, a domain_error in the exception runtime.
                        @test_throws InexactError native(lib_oftype_int, 1, 2.5)
                        out[] = -99
                        @test (status_oftype_int(checked(:lib_oftype_int), 1, 2.5, out), out[]) ==
                              (runtime === :portable ? 7 : 4, -99)
                    end

                    @testset "logaddexp and log1pexp ($runtime)" begin
                        for (T, pair, single) in ((Float64, :lib_logaddexp, :lib_log1pexp),
                                                  (Float32, :lib_logaddexp32, :lib_log1pexp32))
                            spec2 = T === Float64 ? lib_logaddexp : lib_logaddexp32
                            spec1 = T === Float64 ? lib_log1pexp : lib_log1pexp32
                            operands = float_operands(T)
                            for x in operands
                                @test agrees(scalar(symbol(single), runtime, T, (x,)), native(spec1, x))
                                for y in (operands..., zero(T), x)
                                    @test agrees(scalar(symbol(pair), runtime, T, (x, y)), native(spec2, x, y))
                                end
                            end
                            # Ties, infinite ones included, and the empty log-sum-exp.
                            @test scalar(symbol(pair), runtime, T, (T(-Inf), T(-Inf))) === T(-Inf)
                            @test scalar(symbol(pair), runtime, T, (T(Inf), T(Inf))) === T(Inf)
                            @test scalar(symbol(pair), runtime, T, (one(T), one(T))) ≈ 1 + log(T(2))
                            @test isnan(scalar(symbol(pair), runtime, T, (T(NaN), one(T))))
                        end
                    end

                    @testset "vector arithmetic ($runtime)" begin
                        for n in (0, 1, 7)
                            x, y = collect(1.0:n), collect(range(-1.0; step = 0.43, length = n))
                            out, count = fill(-99.0, n), Ref(Int64(-1))
                            @test status_affine(checked(:lib_affine), x, y, 0.5, out, count) == 0
                            @test count[] == n
                            @test out ≈ native(lib_affine, x, y, 0.5)
                            @test negate(symbol(:lib_negate), runtime, x) == native(lib_negate, x)
                        end
                        # Vectors of different lengths are a DimensionMismatch: status 1.
                        @test_throws DimensionMismatch native(lib_affine, [1.0, 2.0], [1.0], 0.5)
                        out, count = fill(-99.0, 2), Ref(Int64(-1))
                        @test status_affine(checked(:lib_affine), [1.0, 2.0], [1.0], 0.5, out, count) == 1
                        @test out == [-99.0, -99.0]
                    end

                    if runtime === :portable
                        @testset "matrix products through aggregate records" begin
                            for (rows, cols) in ((3, 2), (1, 4), (0, 2), (3, 0), (5, 5), (4, 11))
                                m = reshape(collect(range(-1.0; step = 0.31, length = rows * cols)), rows, cols)
                                p = collect(range(0.25; step = 0.6, length = rows))
                                status, values = call_product(symbol(:lib_row_matrix), m, p, cols)
                                @test status == 0
                                @test values ≈ native(lib_row_matrix, m, p)
                                q = collect(range(0.25; step = 0.6, length = cols))
                                status, values = call_product(symbol(:lib_matrix_vector), m, q, rows)
                                @test status == 0
                                @test values ≈ native(lib_matrix_vector, m, q)
                                # Each entry adds its terms column by column from zero, as
                                # LinearAlgebra's generic method does (docs/src/cpp-translations.md),
                                # also in `rk_cpp::matrix_vector`'s passes of four columns and two
                                # rows; (4, 11) has a remainder column and (5, 5) a remainder row.
                                generic = zeros(rows)
                                for j in 1:cols, i in 1:rows
                                    generic[i] += m[i, j] * q[j]
                                end
                                @test values == generic
                            end
                            # The vector's length must match the matrix: DimensionMismatch, status 1.
                            m = ones(3, 2)
                            @test_throws DimensionMismatch native(lib_row_matrix, m, ones(2))
                            @test call_product(symbol(:lib_row_matrix), m, ones(2), 2) == (1, Float64[])
                            @test_throws DimensionMismatch native(lib_matrix_vector, m, ones(3))
                            @test call_product(symbol(:lib_matrix_vector), m, ones(3), 3) == (1, Float64[])
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end


@testset "Ordinary reverse through the emitted calls" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    # Points in every `log1pexp` branch, a finite tie and an empty
    # log-sum-exp side.
    pairs = [(0.3, -1.2), (1.0, 1.0), (-50.0, 0.0), (0.0, -800.0), (25.0, 0.0), (-Inf, 0.5)]
    singles = [-800.0, -40.0, -1.0, 10.0, 25.0, 40.0]
    shapes = [(3, 2), (1, 4), (0, 2), (3, 0), (5, 5)]
    matrix(rows, cols) = reshape(collect(range(-1.0; step = 0.31, length = rows * cols)), rows, cols)
    weights(n) = collect(range(0.5; step = -0.27, length = n))
    reverse_scalar(spec, x...) = Enzyme.autodiff(Enzyme.Reverse, prepare(spec; want = :result),
                                                 Enzyme.Active, map(Enzyme.Active, x)...)[1]
    function reverse_arrays(spec, arrays, constants)
        shadows = map(zero, arrays)
        Enzyme.autodiff(Enzyme.Reverse, prepare(spec; want = :result), Enzyme.Active,
                        map(Enzyme.Duplicated, arrays, shadows)..., map(Enzyme.Const, constants)...)
        shadows
    end
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        sources = [cpp_source(spec; want = :result, name, runtime = :portable) for (spec, name) in (
            (lib_dot, :lib_dot), (lib_logaddexp, :lib_logaddexp), (lib_log1pexp, :lib_log1pexp),
            (ad_affine_loss, :ad_affine_loss), (ad_row_matrix_loss, :ad_row_matrix_loss),
            (ad_matrix_vector_loss, :ad_matrix_vector_loss))]
        driver = raw"""
        extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
        static double dot_loss(const double* x, const double* y, int64_t n) {
          double result = 0.0; return lib_dot(x, n, y, n, &result) ? 1e300 : result;
        }
        static double logaddexp_loss(double a, double b) {
          double result = 0.0; return lib_logaddexp(a, b, &result) ? 1e300 : result;
        }
        static double log1pexp_loss(double x) {
          double result = 0.0; return lib_log1pexp(x, &result) ? 1e300 : result;
        }
        static double affine_loss(const double* x, const double* y, int64_t n, double a, const double* w) {
          double result = 0.0; return ad_affine_loss(x, n, y, n, a, w, n, &result) ? 1e300 : result;
        }
        static double row_matrix_loss(const double* m, int64_t rows, int64_t cols, const double* p, const double* w) {
          ad_row_matrix_loss_inputs in = {{m, rows, cols}, {p, rows}, {w, cols}};
          ad_row_matrix_loss_outputs out = {};
          return ad_row_matrix_loss(&in, &out) ? 1e300 : out.rk_result;
        }
        static double matrix_vector_loss(const double* m, int64_t rows, int64_t cols, const double* q, const double* w) {
          ad_matrix_vector_loss_inputs in = {{m, rows, cols}, {q, cols}, {w, rows}};
          ad_matrix_vector_loss_outputs out = {};
          return ad_matrix_vector_loss(&in, &out) ? 1e300 : out.rk_result;
        }
        extern "C" void dot_reverse(const double* x, double* dx, const double* y, double* dy, int64_t n) {
          __enzyme_autodiff((void*)dot_loss, enzyme_dup, x, dx, enzyme_dup, y, dy, enzyme_const, n);
        }
        extern "C" double logaddexp_reverse_a(double a, double b) {
          return __enzyme_autodiff((void*)logaddexp_loss, a, enzyme_const, b);
        }
        extern "C" double logaddexp_reverse_b(double a, double b) {
          return __enzyme_autodiff((void*)logaddexp_loss, enzyme_const, a, b);
        }
        extern "C" double log1pexp_reverse(double x) {
          return __enzyme_autodiff((void*)log1pexp_loss, x);
        }
        extern "C" void affine_reverse(const double* x, double* dx, const double* y, double* dy, int64_t n,
                                       double a, const double* w) {
          __enzyme_autodiff((void*)affine_loss, enzyme_dup, x, dx, enzyme_dup, y, dy, enzyme_const, n,
                            enzyme_const, a, enzyme_const, w);
        }
        extern "C" void row_matrix_reverse(const double* m, double* dm, int64_t rows, int64_t cols,
                                           const double* p, double* dp, const double* w) {
          __enzyme_autodiff((void*)row_matrix_loss, enzyme_dup, m, dm, enzyme_const, rows, enzyme_const, cols,
                            enzyme_dup, p, dp, enzyme_const, w);
        }
        extern "C" void matrix_vector_reverse(const double* m, double* dm, int64_t rows, int64_t cols,
                                              const double* q, double* dq, const double* w) {
          __enzyme_autodiff((void*)matrix_vector_loss, enzyme_dup, m, dm, enzyme_const, rows, enzyme_const, cols,
                            enzyme_dup, q, dq, enzyme_const, w);
        }
        """
        mktempdir() do dir
            file, primal, reverse, library = (joinpath(dir, name) for name in
                ("driver.cpp", "primal.ll", "reverse.bc", "reverse." * Libdl.dlext))
            write(file, join(sources, "\n") * "\n" * driver)
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            symbol(name) = Libdl.dlsym(handle, name)
            try
                for n in (0, 1, 7)
                    x, y, w = collect(0.5:1.0:n), collect(range(-2.0; step = 0.37, length = n)), weights(n)
                    expected_x, expected_y = reverse_arrays(lib_dot, (x, y), ())
                    dx, dy = zero(x), zero(y)
                    ccall(symbol(:dot_reverse), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Int64),
                          x, dx, y, dy, n)
                    @test (dx, dy) == (expected_x, expected_y) == (y, x)
                    expected_x, expected_y = reverse_arrays(ad_affine_loss, (x, y), (0.5, w))
                    dx, dy = zero(x), zero(y)
                    ccall(symbol(:affine_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Int64, Float64, Ptr{Float64}),
                          x, dx, y, dy, n, 0.5, w)
                    @test dx ≈ expected_x
                    @test dy ≈ expected_y
                end
                for (a, b) in pairs
                    da, db = reverse_scalar(lib_logaddexp, a, b)
                    ca = ccall(symbol(:logaddexp_reverse_a), Float64, (Float64, Float64), a, b)
                    cb = ccall(symbol(:logaddexp_reverse_b), Float64, (Float64, Float64), a, b)
                    if a == b && isfinite(a)
                        # A finite tie: the emitted form is LogExpFunctions'
                        # dogfood one, (1/2, 1/2). Registered releases through
                        # 1.0.6 give (1, 0) natively (RK issue #41).
                        @test (ca, cb) == (0.5, 0.5)
                        @test (da, db) in ((0.5, 0.5), (1.0, 0.0))
                    else
                        @test agrees(ca, da)
                        @test agrees(cb, db)
                    end
                end
                for x in singles
                    @test agrees(ccall(symbol(:log1pexp_reverse), Float64, (Float64,), x),
                                 only(reverse_scalar(lib_log1pexp, x)))
                end
                for (rows, cols) in shapes
                    m, p, q = matrix(rows, cols), weights(rows), weights(cols)
                    expected_m, expected_p = reverse_arrays(ad_row_matrix_loss, (m, p), (q,))
                    dm, dp = zero(m), zero(p)
                    ccall(symbol(:row_matrix_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Int64, Int64, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                          m, dm, rows, cols, p, dp, q)
                    @test dm ≈ expected_m ≈ p * transpose(q)
                    @test dp ≈ expected_p
                    expected_m, expected_q = reverse_arrays(ad_matrix_vector_loss, (m, q), (p,))
                    dm, dq = zero(m), zero(q)
                    ccall(symbol(:matrix_vector_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Int64, Int64, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                          m, dm, rows, cols, q, dq, p)
                    @test dm ≈ expected_m ≈ p * transpose(q)
                    @test dq ≈ expected_q
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
