# One-dimensional discrete Fourier transforms in emitted C++, in both
# runtimes, through pocketfft (https://github.com/mreineck/pocketfft, the
# header-only C++ branch), which `src/pocketfft/` vendors unchanged. A source
# that transforms carries the header inline, behind its license notice, so it
# compiles with no include path; a source that does not is unchanged. The
# inline header's portability changes are listed in `_CPP_POCKETFFT_CHANGES`
# and in its emitted third-party notice (`_cpp_fft_notice`).
#
# The AbstractFFTs extension translates `rfft(x)`, `irfft(X, d)`,
# `brfft(X, d)`, `fft(z)`, `ifft(z)` and `bfft(z)` of a vector of Float64 or
# Float32 (complex or real for the last three) to `_cpp_fft`. Results are
# AbstractFFTs': `rfft` gives the `n ÷ 2 + 1` nonnegative frequencies, the
# inverses scale by `1 / n` and the `b` forms do not. pocketfft is O(n log n)
# for every length, primes included (Bluestein's algorithm). The checks are
# the native ones with FFTA, in its order: an empty input is status 1
# (DimensionMismatch); for `irfft`/`brfft` a length of `X` other than
# `d >> 1 + 1` is status 10 (AbstractFFTs' AssertionError), then `d < 1`
# status 1. Like FFTA and FFTW, `irfft` reads only the real part of the zero
# frequency and, for even `d`, of the last one.
#
# pocketfft allocates its plan and working storage itself. In the portable
# runtime it is built without exceptions, so a failed allocation there ends
# the process (pocketfft's `handle_fatal_error`) instead of returning status 5,
# as Eigen's does (`cpp_linalg.jl`). The multi-dimensional `dims` arguments,
# real-to-real transforms and plans (`plan_rfft`) are not translated.
#
# pocketfft's own handler prints the error to `stderr` and calls `abort()`. R's
# `checking compiled code` refuses a package whose object refers to either,
# and with `POCKETFFT_NO_EXCEPTIONS` every source that transforms did, on
# Linux, macOS and Windows alike, whether or not it was compiled with
# exceptions (snag vendored-src-rk-19820afd). The emitted handler executes a
# trap instruction instead (`__builtin_trap`; `std::terminate` on a compiler
# without it), which ends the process as `abort()` did, without a message and
# without a reference to any library symbol. RK refuses the zero length
# pocketfft would, and a length past its size search's limit cannot be held in
# memory, so only a failed allocation reaches the handler.
#
# pocketfft's plan computes the angle step of its twiddle factors as
# `Thigh(0.25L*pi/n)`: a division in `long double`, although `Thigh`, the
# precision of the factors, is `double` for the Float64 and Float32 transforms.
# On x86_64 `long double` is the x87 80-bit format, which the maintainer C
# exporter refuses, since C has no type with that format on every platform
# (snag cpp-fft-cbe-long-312f9ae7). The emitted header divides in `Thigh`.
# Where `long double` is `double` (Apple Silicon, MSVC) that is the angle
# pocketfft computes; elsewhere it can differ from pocketfft's in its last bit.
#
# A gradient through a transform is its Fourier rule's (the AbstractFFTs
# extension): `cpp_source` translates the transform as a call of the rule,
# whose generated reverse runs the adjoint transform, so static Enzyme
# differentiates none of pocketfft's code. The rules' graphs call the plain
# transforms below. `_fourier_weight` (../../ReactiveKernels/src/fourier.jl) weighs a half spectrum in
# the adjoints of `rfft` and `brfft`.

const _POCKETFFT_HEADER_PATH = joinpath(@__DIR__, "pocketfft", "pocketfft_hdronly.h")
Base.include_dependency(_POCKETFFT_HEADER_PATH)
const _POCKETFFT_HEADER = read(_POCKETFFT_HEADER_PATH, String)
# The upstream commit `src/pocketfft/pocketfft_hdronly.h` is.
const _POCKETFFT_COMMIT = "2b80f5e8f323e5c5f5aa8f4f579265d9c364728d"

# pocketfft's fatal-error handler under `POCKETFFT_NO_EXCEPTIONS`, as the
# vendored header defines it, and the one emitted in its place (above).
const _POCKETFFT_FATAL_ERROR = raw"""
  [[noreturn]] inline void handle_fatal_error(const std::exception & e)
    {
    std::fprintf(stderr, "pocketfft: %s\n", e.what());
    std::abort();
    }
"""
const _CPP_POCKETFFT_FATAL_ERROR = raw"""
  // ReactiveKernels: a trap, where pocketfft prints to stderr and calls abort().
  [[noreturn]] inline void handle_fatal_error()
    {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_trap();
#else
    std::terminate();
#endif
    }
"""
# The twiddle angle of `sincos_2pibyn`'s constructor, as the vendored header
# computes it, and as emitted (above).
const _POCKETFFT_TWIDDLE_ANGLE = raw"""
      constexpr auto pi = 3.141592653589793238462643383279502884197L;
      Thigh ang = Thigh(0.25L*pi/n);
"""
const _CPP_POCKETFFT_TWIDDLE_ANGLE = raw"""
      // ReactiveKernels: the angle in Thigh, where pocketfft divides in long double.
      constexpr Thigh pi = Thigh(3.141592653589793238462643383279502884197L);
      Thigh ang = Thigh(0.25)*pi/Thigh(n);
"""
# Without exceptions pocketfft passes the exception it would throw to its
# handler, so every failure path constructs one: `std::runtime_error`'s
# constructor is a C++ runtime symbol (todo 0aiokqj). The emitted macro calls
# the handler without evaluating its argument.
const _POCKETFFT_THROW = raw"""
#  define POCKETFFT_THROW(exception) POCKETFFT_NAMESPACE::detail::handle_fatal_error(exception)
"""
const _CPP_POCKETFFT_THROW = raw"""
#  define POCKETFFT_THROW(exception) POCKETFFT_NAMESPACE::detail::handle_fatal_error()
"""
# pocketfft keeps a plan's factors in a `std::vector` and allocates its plans
# with `new`; both refer to the C++ runtime (`operator new` and `delete`, and
# libstdc++'s `std::__throw_length_error`, which libc++ does not export). The
# emitted plans keep their factors in place, at most one per bit of a `size_t`
# length, and, without exceptions, allocate themselves through malloc and free,
# trapping as the handler does where malloc fails. With exceptions the plans
# keep the global `operator new`, whose `std::bad_alloc` the entry reports.
const _CPP_POCKETFFT_PLAN_STORAGE = raw"""
// ReactiveKernels: a plan's factors in place, where pocketfft keeps them in a
// std::vector, and its allocation through malloc without exceptions.
template<typename T> struct rk_factor_list
  {
  T data[8*sizeof(size_t)];
  size_t n = 0;
  void push_back(const T &f)
    {
    if (n == 8*sizeof(size_t)) POCKETFFT_THROW(std::runtime_error("too many factors"));
    data[n++] = f;
    }
  size_t size() const { return n; }
  T &operator[](size_t i) { return data[i]; }
  const T &operator[](size_t i) const { return data[i]; }
  T &back() { return data[n-1]; }
  };
#ifdef POCKETFFT_NO_EXCEPTIONS
#  define RK_POCKETFFT_PLAN_ALLOCATION \
  public: \
    static void *operator new(size_t size) \
      { \
      void *p = malloc(size); \
      if (!p) POCKETFFT_THROW(std::bad_alloc()); \
      return p; \
      } \
    static void operator delete(void *p) noexcept { free(p); }
#else
#  define RK_POCKETFFT_PLAN_ALLOCATION
#endif

"""
_pocketfft_plan_class(name, tw) = (
    "template<typename T0> class $name
  {
  private:
    struct fctdata
      {
" *
    "      size_t fct;
      $tw *tw, *tws;
      };

    size_t length;
" *
    "    arr<$tw> mem;
    std::vector<fctdata> fact;
")
_cpp_pocketfft_plan_class(name, tw) = (
    "template<typename T0> class $name
  {
  RK_POCKETFFT_PLAN_ALLOCATION
  private:
" *
    "    struct fctdata
      {
      size_t fct;
      $tw *tw, *tws;
      };

" *
    "    size_t length;
    arr<$tw> mem;
    rk_factor_list<fctdata> fact;
")
const _POCKETFFT_FFTBLUE = "template<typename T0> class fftblue
  {
  private:
"
const _CPP_POCKETFFT_FFTBLUE = "template<typename T0> class fftblue
  {
  RK_POCKETFFT_PLAN_ALLOCATION
  private:
"
# Bluestein pads its convolution with zero, independently of the signal.
# Reading akf[0] to manufacture that zero leaves a potentially uninitialized
# load in exported C when GCC cannot prove the plan's length is positive.
# The emitted header disables SIMD vectors, so T is the scalar precision.
const _POCKETFFT_BLUESTEIN_ZERO = "      auto zero = akf[0]*T0(0);"
const _CPP_POCKETFFT_BLUESTEIN_ZERO = "      cmplx<T> zero(T(0), T(0));"
# Each change of the emitted header: the vendored text it replaces, named.
const _CPP_POCKETFFT_CHANGES = (
    "handle_fatal_error" => (_POCKETFFT_FATAL_ERROR => _CPP_POCKETFFT_FATAL_ERROR),
    "POCKETFFT_THROW" => (_POCKETFFT_THROW => _CPP_POCKETFFT_THROW),
    "sincos_2pibyn's angle" => (_POCKETFFT_TWIDDLE_ANGLE => _CPP_POCKETFFT_TWIDDLE_ANGLE),
    "cfftp's storage" => (_pocketfft_plan_class("cfftp", "cmplx<T0>") =>
                          _CPP_POCKETFFT_PLAN_STORAGE * _cpp_pocketfft_plan_class("cfftp", "cmplx<T0>")),
    "rfftp's storage" => (_pocketfft_plan_class("rfftp", "T0") => _cpp_pocketfft_plan_class("rfftp", "T0")),
    "fftblue's storage" => (_POCKETFFT_FFTBLUE => _CPP_POCKETFFT_FFTBLUE),
    "fftblue's zero padding" => (_POCKETFFT_BLUESTEIN_ZERO => _CPP_POCKETFFT_BLUESTEIN_ZERO))

# The header as emitted: the vendored one with each change applied.
function _cpp_pocketfft_header()
    for (name, (vendored, _)) in _CPP_POCKETFFT_CHANGES
        count(vendored, _POCKETFFT_HEADER) == 1 ||
            error("the vendored pocketfft header no longer has ", name,
                  " as `_CPP_POCKETFFT_CHANGES` quotes it")
    end
    replace(_POCKETFFT_HEADER, map(last, _CPP_POCKETFFT_CHANGES)...)
end

# Retained by the maintainer C exporter as well as in emitted C++: the
# header's own copyright and license text, read from its leading comment.
function _cpp_fft_notice()
    license = match(r"\A/\*\n(.*?)\*/"s, _POCKETFFT_HEADER)
    license === nothing && error("the vendored pocketfft header lost its leading license comment")
    "/* RK_CPP_THIRD_PARTY_NOTICE\nThe Fourier transforms of this source are pocketfft's " *
    "(https://github.com/mreineck/pocketfft,\nbranch cpp, commit $(_POCKETFFT_COMMIT)), " *
    "whose header pocketfft_hdronly.h\nfollows with five changes. Its handle_fatal_error, " *
    "which pocketfft built without\nexceptions calls on a failure, executes a trap " *
    "instruction instead of printing to\nstderr and calling abort(). POCKETFFT_THROW " *
    "calls it without constructing the\nexception it names. Its sincos_2pibyn " *
    "computes the angle of its twiddle\nfactors in their own precision (double for " *
    "float and double transforms) instead\nof long double. Its plans keep their " *
    "factors in place instead of in a std::vector,\nand, built without exceptions, " *
    "allocate themselves with malloc and free,\ntrapping where malloc fails. " *
    "Its Bluestein transform constructs its zero\npadding directly instead " *
    "of multiplying its first work element by zero.\n\n" *
    license.captures[1] * "*/\n"
end

# The runtime with exceptions lets pocketfft throw; the portable one has none.
_cpp_fft_runtime(portable::Bool) = "#ifndef REACTIVEKERNELS_CPP_FFT_HPP\n#define REACTIVEKERNELS_CPP_FFT_HPP\n" *
    _cpp_fft_notice() *
    "#ifndef POCKETFFT_NO_MULTITHREADING\n#define POCKETFFT_NO_MULTITHREADING\n#endif\n" *
    "#ifndef POCKETFFT_NO_VECTORS\n#define POCKETFFT_NO_VECTORS\n#endif\n" *
    (portable ? "#ifndef POCKETFFT_NO_EXCEPTIONS\n#define POCKETFFT_NO_EXCEPTIONS\n#endif\n" : "") *
    _cpp_pocketfft_header() * "\n" * raw"""
namespace rk_cpp {
// Each transform takes a length n >= 1, which the caller checks, and writes
// storage of its own. `fft_r2c` writes the n / 2 + 1 nonnegative frequencies
// of the real x; pocketfft's packed result is computed in y's storage, one
// number in, and the imaginary parts of the zero and, for even n, last
// frequency are zero. The real transforms name pocketfft's FORWARD and
// BACKWARD: a source that defines them and reads neither draws Clang's
// -Wunused-const-variable (in -Wall), since the header is inline here.
template<class T> RK_CPP_NOINLINE void fft_r2c(const T* x, int64_t n, std::complex<T>* y) {
  if (n < 1) return;
  T* packed = reinterpret_cast<T*>(y);
  for (int64_t j = 0; j < n; ++j) packed[j + 1] = x[j];
  pocketfft::detail::pocketfft_r<T>(static_cast<size_t>(n)).exec(packed + 1, T(1), pocketfft::detail::FORWARD);
  packed[0] = packed[1];
  packed[1] = T(0);
  if (n % 2 == 0) packed[n + 1] = T(0);
}
// The real x of length n whose nonnegative frequencies are y (n / 2 + 1 of
// them), times `scale`: the imaginary parts of the zero and, for even n, last
// frequency are not read.
template<class T> RK_CPP_NOINLINE void fft_c2r(const std::complex<T>* y, int64_t n, T* x, T scale) {
  if (n < 1) return;
  x[0] = y[0].real();
  for (int64_t k = 1; 2 * k - 1 < n; ++k) {
    x[2 * k - 1] = y[k].real();
    if (2 * k < n) x[2 * k] = y[k].imag();
  }
  pocketfft::detail::pocketfft_r<T>(static_cast<size_t>(n)).exec(x, scale, pocketfft::detail::BACKWARD);
}
// The forward (e^{-2 pi i jk / n}) or backward transform of z, times `scale`.
template<class T> RK_CPP_NOINLINE void fft_c2c(const std::complex<T>* z, int64_t n, std::complex<T>* out,
                                               bool forward, T scale) {
  if (n < 1) return;
  for (int64_t j = 0; j < n; ++j) out[j] = z[j];
  pocketfft::detail::pocketfft_c<T>(static_cast<size_t>(n))
      .exec(reinterpret_cast<pocketfft::detail::cmplx<T>*>(out), scale, forward);
}
template<class T> RK_CPP_NOINLINE void fft_c2c(const T* x, int64_t n, std::complex<T>* out,
                                               bool forward, T scale) {
  if (n < 1) return;
  for (int64_t j = 0; j < n; ++j) out[j] = std::complex<T>(x[j], T(0));
  pocketfft::detail::pocketfft_c<T>(static_cast<size_t>(n))
      .exec(reinterpret_cast<pocketfft::detail::cmplx<T>*>(out), scale, forward);
}
// Julia's `d >> 1 + 1` for a signed d: the length of `irfft(X, d)`'s X.
RK_CPP_ALWAYS_INLINE int64_t fft_half_length(int64_t d) { return (d - (d & 1)) / 2 + 1; }
}
#endif
"""

# `kind` names the AbstractFFTs function; `args` are its translated operands.
function _cpp_fft(ctx, kind::Symbol, args)
    kind in Emission.FOURIER_KINDS || _cpp_error(ctx, "no C++ Fourier transform `", kind, "`")
    real_output = kind in (:irfft, :brfft)
    length(args) == (real_output ? 2 : 1) || _cpp_error(ctx, "`", kind, "` with ", length(args),
        " operands is not translated yet; ", real_output ? "`$kind(X, d)` of a vector is" :
        "`$kind(x)` of a vector is (a `dims` argument is not translated)")
    x = first(args)
    x isa _CppValue && x.T <: AbstractVector || _cpp_error(ctx, "`", kind, "` of a ",
        x isa _CppValue ? x.T : typeof(x), " is not translated yet; `", kind, "` of a vector is")
    E = eltype(x.T)
    R = real(E)
    R in (Float64, Float32) && (kind === :rfft ? E === R : real_output ? E === Complex{R} : true) ||
        _cpp_error(ctx, "`", kind, "` of a vector of ", E, " is not translated yet; ",
            kind === :rfft ? "of Float64 or Float32 is" : real_output ?
            "of ComplexF64 or ComplexF32 is" : "of Float64, Float32, ComplexF64 or ComplexF32 is")
    C = _cpp_complex_type!(ctx, Complex{R})
    push!(ctx.features, :fft)
    portable = _cpp_is_portable(ctx)
    child = _cpp_subcontext(ctx)
    input, n, out = _cpp_name!(ctx, :fft_input), _cpp_name!(ctx, :fft_length), _cpp_name!(ctx, :fft_output)
    _cpp_line!(child, "const auto& $input = $(x.code);")
    real_type, complex_type = _cpp_type(R), _cpp_type(C)
    if real_output
        d = args[2]
        d isa _CppValue && d.T in (Int64, Int32) || _cpp_error(ctx, "the length `d` of `", kind,
            "` must be a signed integer; it is a ", d isa _CppValue ? d.T : typeof(d))
        _cpp_line!(child, "const int64_t $n = static_cast<int64_t>($(d.code));")
        _cpp_guard!(child, "rk_cpp::length($input) != rk_cpp::fft_half_length($n)", 10,
                    "std::runtime_error(\"AssertionError: sz[d1] == d >> 1 + 1\")")
    else
        _cpp_line!(child, "const int64_t $n = rk_cpp::length($input);")
    end
    _cpp_guard!(child, "$n < 1", 1,
                "std::invalid_argument(\"DimensionMismatch: Array length must be strictly positive\")")
    T = real_output ? R : C
    element = real_output ? real_type : complex_type
    m = kind === :rfft ? "$n / 2 + 1" : n
    _cpp_line!(child, "auto $out = rk_cpp::filled<$element>($m, $element{});")
    output = portable ? "$out.data" : "$out.data()"
    data = "rk_cpp::data_of($input)"
    # AbstractFFTs scales by `one(R) / n`, computed in R.
    scale = kind in (:irfft, :ifft) ? "$real_type(1) / static_cast<$real_type>($n)" : "$real_type(1)"
    call = kind === :rfft ? "rk_cpp::fft_r2c($data, $n, $output);" :
        real_output ? "rk_cpp::fft_c2r($data, $n, $output, $scale);" :
        "rk_cpp::fft_c2c($data, $n, $output, $(kind === :fft), $scale);"
    _cpp_line!(child, call)
    _cpp_line!(child, "return $out;")
    _cpp_built(ctx, child.lines, Vector{T})
end

function _cpp_fourier_weight(ctx, args)
    length(args) == 4 || _cpp_error(ctx, "_fourier_weight takes four operands")
    X, d, edge, interior = (_cpp_operand(ctx, a) for a in args)
    X.T <: AbstractVector && eltype(X.T) in (Float64, Float32, ComplexF64, ComplexF32) ||
        _cpp_error(ctx, "_fourier_weight of a ", X.T, " is not translated")
    E = eltype(X.T)
    _cpp_is_complex(E) && _cpp_complex_type!(ctx, E)
    e, r = _cpp_type(E), _cpp_type(real(E))
    child = _cpp_subcontext(ctx)
    input, n, out = _cpp_name!(ctx, :weight_input), _cpp_name!(ctx, :weight_length), _cpp_name!(ctx, :weight_output)
    _cpp_line!(child, "const auto& $input = $(X.code);")
    _cpp_line!(child, "const int64_t $n = rk_cpp::length($input);")
    _cpp_line!(child, "const int64_t rk_d = static_cast<int64_t>($(d.code));")
    _cpp_line!(child, "const $r rk_edge = static_cast<$r>($(edge.code)), rk_interior = static_cast<$r>($(interior.code));")
    _cpp_line!(child, "auto $out = rk_cpp::filled<$e>($n, $e{});")
    data = _cpp_is_portable(ctx) ? "$out.data" : "$out.data()"
    _cpp_line!(child, "for (int64_t rk_k = 0; rk_k < $n; ++rk_k) $data[rk_k] = rk_cpp::data_of($input)[rk_k] * " *
                      "(rk_k == 0 || 2 * rk_k == rk_d ? rk_edge : rk_interior);")
    _cpp_line!(child, "return $out;")
    _cpp_built(ctx, child.lines, Vector{E})
end
_cpp_external_call(ctx, ::typeof(_fourier_weight), args) = _cpp_fourier_weight(ctx, args)

# The rule for a transform's operands, or `nothing` where `_cpp_fft` refuses
# them (a `dims` argument, an element type it does not take), so that it
# reports them.
function _cpp_fourier_rule(kind::Symbol, args)
    x = first(args)
    x isa _CppValue && x.T <: Vector || return nothing
    E = eltype(x.T)
    real_input = E in (Float64, Float32)
    real_input || E in (ComplexF64, ComplexF32) || return nothing
    if kind in (:irfft, :brfft)
        length(args) == 2 && !real_input || return nothing
        d = args[2]
        d isa _CppValue && d.T in (Int64, Int32) || return nothing
    else
        length(args) == 1 && (kind !== :rfft || real_input) || return nothing
    end
    _fourier_rule(kind, real_input)
end

function _cpp_fourier_call(ctx, kind::Symbol, args)
    rule = _cpp_fourier_rule(kind, args)
    rule === nothing ? _cpp_fft(ctx, kind, args) : _cpp_derivative_rule_call(ctx, rule, args)
end
