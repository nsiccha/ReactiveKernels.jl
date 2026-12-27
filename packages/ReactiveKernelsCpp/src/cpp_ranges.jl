# Stepped integer ranges, `a:s:b`.
#
# Both runtimes hold one as its first value, its step and its last value, all
# read while the program runs: `length(x):-1:1` and `1:k:n` are one C++ loop
# whatever the values are. The last value is the one the range reaches, as
# Julia's `StepRange` stores it, and one division gives it with the number of
# steps to it. A loop takes that many steps, so it never steps past the last
# value, where the sum could overflow.
#
# The type of a stepped range that the program computes. A `StepRange` that is an
# input keeps its own type and crosses as the vector of its elements.
struct _CppStepRange <: AbstractRange{Int64} end

function _cpp_stepped_range(ctx, args)
    values = [_cpp_value(ctx, a) for a in args]
    all(v -> v.T === Int64, values) || _cpp_error(ctx, "the stepped range `a:s:b` is translated for Int64 ",
        "ends and step, got ", Any[_cpp_operand_type(v) for v in values])
    push!(ctx.features, :step_range)
    _CppValue("rk_cpp::stepped({" * join((v.code for v in values), ", ") * "})", _CppStepRange)
end
# The first or last value, or the step, of a stepped range, also of an empty one.
function _cpp_step_range_field(ctx, value, field)
    r = _cpp_name!(ctx, :range_operand)
    _cpp_line!(ctx, "const rk_cpp::step_range $r = $(value.code);")
    _CppValue("$r.$field", Int64)
end

_cpp_step_range_runtime(portable) = replace(raw"""
#ifndef REACTIVEKERNELS_CPP_@KIND@_STEP_RANGE
#define REACTIVEKERNELS_CPP_@KIND@_STEP_RANGE
namespace rk_cpp {
struct step_bounds { int64_t first, step, stop; };
struct step_range {
  int64_t first, step, last;
  uint64_t steps;
  // It counts the steps left, so a compiler sees how often a loop runs.
  struct iterator {
    int64_t value, step;
    uint64_t left;
    bool done;
    int64_t operator*() const { return value; }
    void operator++() { if (left == 0) done = true; else { value += step; --left; } }
    bool operator!=(const iterator& other) const { return done != other.done; }
  };
  bool empty() const { return first != last && (step > 0) != (last > first); }
  // Whether it has an entry `i`, also where its length does not fit int64_t.
  bool has(int64_t i) const { return i >= 1 && static_cast<uint64_t>(i) - 1 <= steps && !empty(); }
  iterator begin() const { return {first, step, steps, empty()}; }
  iterator end() const { return {0, 0, 0, true}; }
};
// The distance between two integers and the size of a step, which int64_t may
// not hold.
@INLINE@ uint64_t step_distance(int64_t a, int64_t b) {
  return a < b ? static_cast<uint64_t>(b) - static_cast<uint64_t>(a) : static_cast<uint64_t>(a) - static_cast<uint64_t>(b);
}
@INLINE@ uint64_t step_size(int64_t step) {
  return step < 0 ? uint64_t(0) - static_cast<uint64_t>(step) : static_cast<uint64_t>(step);
}
@INLINE@ step_range stepped(@CONTEXT@step_bounds b) {
  @ZERO@
  if (b.stop == b.first) return {b.first, b.step, b.first, 0};
  if ((b.step > 0) != (b.stop > b.first))
    return {b.first, b.step, b.step > 0 ? b.first - 1 : b.first + 1, 0};
  const uint64_t distance = step_distance(b.first, b.stop), size = step_size(b.step);
  const uint64_t steps = distance / size;
  const int64_t rest = static_cast<int64_t>(distance - steps * size);
  return {b.first, b.step, b.step > 0 ? b.stop - rest : b.stop + rest, steps};
}
@INLINE@ int64_t length(@CONTEXT@const step_range& a) {
  @SKIP@
  if (a.empty()) return 0;
  if (a.steps >= static_cast<uint64_t>(INT64_MAX)) @LONG@
  return static_cast<int64_t>(a.steps) + 1;
}
// The entry at a position within `1:length(a)`. Unsigned arithmetic wraps to
// it where the product alone does not fit.
@INLINE@ int64_t in_range_get(const step_range& a, int64_t i) {
  return static_cast<int64_t>(static_cast<uint64_t>(a.first) + static_cast<uint64_t>(i - 1) * static_cast<uint64_t>(a.step));
}
@INLINE@ int64_t @AT@(@CONTEXT@const step_range& a, int64_t i) {
  @BOUNDS@
  return in_range_get(a, i);
}
@PORTABLE@}
#endif
""", (portable ? (
        "@KIND@" => "PORTABLE", "@INLINE@" => "RK_CPP_ALWAYS_INLINE", "@CONTEXT@" => "context& ctx, ",
        "@ZERO@" => "if (RK_CPP_UNLIKELY(ctx.error)) return {1, 1, 0, 0};\n  if (RK_CPP_UNLIKELY(b.step == 0)) { ctx.error = 1; return {1, 1, 0, 0}; }",
        "@SKIP@" => "if (RK_CPP_UNLIKELY(ctx.error)) return 0;", "@LONG@" => "{ ctx.error = 8; return 0; }", "@AT@" => "get",
        "@BOUNDS@" => "if (RK_CPP_UNLIKELY(ctx.error)) return 0;\n  if (RK_CPP_UNLIKELY(!a.has(i))) { ctx.error = 3; return 0; }",
        "@PORTABLE@" => """
            // Every entry lies between the ends.
            RK_CPP_ALWAYS_INLINE index_interval index_span(const step_range& a) {
              return {std::min(a.first, a.last), std::max(a.first, a.last), !a.empty()};
            }
            RK_CPP_ALWAYS_INLINE int64_t broadcast_get(const step_range& a, int64_t i) { return a.first == a.last ? a.first : in_range_get(a, i); }
            """) : (
        "@KIND@" => "EXCEPTIONS", "@INLINE@" => "inline", "@CONTEXT@" => "",
        "@ZERO@" => "if (b.step == 0) throw std::invalid_argument(\"RK range step is zero\");",
        "@SKIP@\n  " => "", "@LONG@" => "throw std::overflow_error(\"RK range length\");", "@AT@" => "at",
        "@BOUNDS@" => "if (!a.has(i)) throw std::out_of_range(\"RK range index\");", "@PORTABLE@" => ""))...)
