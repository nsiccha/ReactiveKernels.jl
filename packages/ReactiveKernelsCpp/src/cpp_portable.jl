# The portable mode makes escaping errors explicit before differentiation.
# All storage belongs to one call; numerical array handles are shallow aliases.
const _CPP_MODE_KEY = gensym(:cpp_runtime)
_cpp_is_portable(ctx) = get(ctx.locals, _CPP_MODE_KEY, :exceptions) === :portable
function _cpp_backend_type(ctx, T)
    _cpp_is_portable(ctx) || return _cpp_type(T)
    _cpp_exception_info(T) === nothing || return "int"
    replace(_cpp_type(T), "std::vector<" => "rk_cpp::array<", "std::string" => "std::string_view")
end
# Portable storage follows the value's structure: a tuple keeps per-field
# ownership, owned arrays are call storage and borrowed arrays are views.
function _cpp_portable_type(T, owned)
    _cpp_exception_info(T) === nothing || return "int"
    _cpp_label(T) && return _cpp_portable_type(_cpp_label_level(T), owned)
    _cpp_textual(T) && return "std::string_view"
    _cpp_is_table(T) && return "rk_cpp::dict<" * _cpp_portable_type(_cpp_table_key(T), false) * ", " *
        _cpp_portable_type(_cpp_table_value(T), false) * ">"
    _cpp_is_record(T) && return "std::tuple<" * join(
        (_cpp_record_type(T, i) === Nothing ? "std::nullptr_t" :
         _cpp_portable_type(_cpp_record_type(T, i), _cpp_field_owned(owned, i)) for i in eachindex(_cpp_record_types(T))), ", ") * ">"
    if (T <: AbstractArray && !_cpp_lazy_range(T)) || _cpp_is_qr_q(T)
        kind = T <: AbstractMatrix || _cpp_is_qr_q(T) ? (owned ? "matrix" : "matrix_view") :
            _cpp_is_cube(T) ? (owned ? "cube" : "cube_view") : (owned ? "array" : "view")
        return "rk_cpp::$kind<$(_cpp_portable_type(eltype(T), false))>"
    end
    _cpp_type(T)
end
_cpp_result_type(ctx, T, owned) = _cpp_is_portable(ctx) && T !== Union{} ?
    _cpp_portable_type(T, owned) : _cpp_backend_type(ctx, T)
# Elements have one representation regardless of which iteration produced
# them. Nested array handles are read-only views of call storage; records
# preserve this recursively. The runtime constructs elements in place. Only a
# write into an element that its nested array alone holds writes through one
# (`_cpp_element_target`).
_cpp_element_needs_alias(T) = _cpp_lazy_range(T) ? false :
    _stored_array(T) || _cpp_is_qr_q(T) ||
    (_cpp_is_record(T) && any(_cpp_element_needs_alias, _cpp_record_types(T)))
function _cpp_array_element(ctx, T)
    _cpp_int128_contained(T) && _cpp_int128_element(Vector{T})
    _cpp_is_complex(T) && return _cpp_type(_cpp_complex_type!(ctx, T))
    if !_cpp_is_portable(ctx)
        # std::vector copies its elements: storing an array would sever the
        # alias Julia keeps (e.g. ys = [y]; y[1] = 2; ys[1][1]).
        _cpp_element_needs_alias(T) && _cpp_error(ctx, "nested arrays require reference-preserving portable storage")
        return _cpp_type(T)
    end
    if _cpp_label(T)
        _cpp_array_element(ctx, _cpp_label_level(T))
    elseif _cpp_is_record(T)
        _each(S -> _cpp_array_element(ctx, S), _cpp_record_types(T))
    elseif T <: Union{AbstractVector,AbstractMatrix}
        T <: AbstractMatrix && push!(ctx.features, :matrix)
        _cpp_array_element(ctx, eltype(T))
    elseif !(T <: Union{AbstractFloat,Integer,Bool,String,Symbol})
        _cpp_error(ctx, "array element representation for ", T, " is not translated yet")
    end
    _cpp_portable_type(T, false)
end

# `returned`: the exception runtime's C++ type of a body whose returns differ in theirs.
function _cpp_wrap(ctx, lines, T; owned = true, returned = nothing)
    body = join("  " .* lines, "\n")
    if _cpp_is_portable(ctx)
        type = _cpp_result_type(ctx, T, owned)
        returned = type == "void" ? "" : type * "{}"
        body = replace(body, "__RK_CPP_ERROR_RETURN__" => returned)
        return "([&]() RK_CPP_INLINE_LAMBDA -> $type {\n  " * _cpp_error_check(returned) * "\n" * body * "\n}())"
    end
    "([&]() RK_CPP_INLINE_LAMBDA " * (returned === nothing ? "" : "-> $returned ") * "{\n" * body * "\n}())"
end

_cpp_portable_runtime() = _cpp_inline_hint() * raw"""
#ifndef REACTIVEKERNELS_CPP_PORTABLE_RUNTIME_HPP
#define REACTIVEKERNELS_CPP_PORTABLE_RUNTIME_HPP
// The header of every standard facility the runtime or emitted code names:
// libc++ declares each in its own header only, where libstdc++ also brings
// `std::max` in through `<cmath>`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <string_view>
#include <limits>
#include <tuple>
#include <type_traits>
#include <initializer_list>
#include <new>
// A caller's workspace (`rk_cpp_workspace` in the C ABI): the blocks the calls
// given it have freed, kept for its next calls in one list per power-of-two
// size class from 16 bytes up, so a repeated call takes its arrays from these
// lists instead of `malloc`. One workspace serves one call at a time. A gradient entry also
// keeps Enzyme's pool for its derivative's own memory here (`derivative_pool`),
// made at its first call and destroyed with the workspace through
// `derivative_pool_destroy`; a source without a gradient entry leaves both
// null, so it needs no Enzyme symbol. `derivative_error` is the first error of
// a derivative rule's own passes in the running gradient call, which its entry
// returns (`rule_failed`). An entry called without a workspace
// has one of its own for that error alone: `unkept` says that its blocks come
// from `malloc` and go back to `free`, as for a null workspace. `held` lists
// the blocks of the result that `name_hold` keeps for `name_take`, linked as the
// blocks of a size class are. These words take the place of the lists of the
// four smallest classes, which no block has: files of other ReactiveKernels
// versions in one program share this layout.
struct rk_cpp_workspace {
  int derivative_error; int unkept; void* held;
  void* unused[3 - 2 * sizeof(int) / sizeof(void*)];
  void* blocks[60]; void* derivative_pool; void (*derivative_pool_destroy)(void*);
};
namespace rk_cpp {
// Small accessors are RK_CPP_ALWAYS_INLINE: an entry inlines its closures into
// one large function, where GCC would otherwise leave each access a call.
// Each array the call allocates is one block: this owner header, padded to the
// strictest fundamental alignment, then the elements (`data`). One allocation
// and one free per array; the owners link the call's blocks newest first.
// `ws` is the caller's workspace the blocks come from, or null for `malloc`
// and `free`.
using workspace = ::rk_cpp_workspace;
struct owner { owner* next; size_t bytes; };
// The linker keeps one of several equal templates (`linalg_matvec`), whichever
// file it comes from. The name in this namespace changes with what a context's
// workspace means, so that each file's templates take that file's contexts.
inline namespace context_2 {
struct context { int error; owner* first; workspace* ws; };
}
constexpr size_t owner_header = (sizeof(owner) + alignof(std::max_align_t) - 1)
                                / alignof(std::max_align_t) * alignof(std::max_align_t);
inline const void* owner_data(const owner* block) {
  return reinterpret_cast<const unsigned char*>(block) + owner_header;
}
// A workspace block starts with two words, its size class and, while it is
// listed, the next block of its list, padded as the owner header is. Static
// Enzyme reads these functions' bodies: one word read both as an integer and
// as a pointer would stop its type analysis. They are kept out of line, so
// Enzyme sees the calls the registrations below describe, and are internal to
// each translation unit, so a library exports none of them and two exported
// files that both define them link together.
constexpr size_t workspace_header = (sizeof(size_t) + sizeof(void*) + alignof(std::max_align_t) - 1)
                                    / alignof(std::max_align_t) * alignof(std::max_align_t);
RK_CPP_NOINLINE static inline void* workspace_take(workspace* ws, size_t bytes) {
  if (!ws || ws->unkept) return std::malloc(bytes);
  if (bytes > (SIZE_MAX >> 1) - workspace_header) return nullptr;
  size_t need = bytes + workspace_header;
  // The size class: the least c >= 4 with 2^c >= need.
#if defined(__GNUC__) || defined(__clang__)
  unsigned c = need <= 16 ? 4u : unsigned(64 - __builtin_clzll(static_cast<unsigned long long>(need - 1)));
#else
  unsigned c = 4;
  while ((size_t(1) << c) < need) ++c;
#endif
  unsigned char* block = static_cast<unsigned char*>(ws->blocks[c - 4]);
  if (block) ws->blocks[c - 4] = *reinterpret_cast<void**>(block + sizeof(size_t));
  else if (!(block = static_cast<unsigned char*>(std::malloc(size_t(1) << c)))) return nullptr;
  *reinterpret_cast<size_t*>(block) = c;
  return block + workspace_header;
}
RK_CPP_NOINLINE static inline void workspace_give(void* p, workspace* ws) {
  if (!ws || ws->unkept) { std::free(p); return; }
  if (!p) return;
  unsigned char* block = static_cast<unsigned char*>(p) - workspace_header;
  size_t c = *reinterpret_cast<size_t*>(block);
  *reinterpret_cast<void**>(block + sizeof(size_t)) = ws->blocks[c - 4];
  ws->blocks[c - 4] = block;
}
static inline void workspace_free_list(void*& head) {
  while (head) {
    unsigned char* block = static_cast<unsigned char*>(head);
    head = *reinterpret_cast<void**>(block + sizeof(size_t));
    std::free(block);
  }
}
// Frees every block a workspace keeps, a held result and Enzyme's pool
// included; it stays usable.
static inline void workspace_clear(workspace* ws) {
  if (!ws) return;
  if (ws->derivative_pool_destroy) ws->derivative_pool_destroy(ws->derivative_pool);
  ws->derivative_pool = nullptr;
  ws->derivative_pool_destroy = nullptr;
  for (void*& head : ws->blocks) workspace_free_list(head);
  workspace_free_list(ws->held);
}
static inline workspace* workspace_new() { return static_cast<workspace*>(std::calloc(1, sizeof(workspace))); }
static inline void workspace_free(workspace* ws) {
  if (!ws) return;
  workspace_clear(ws);
  std::free(ws);
}
RK_CPP_ALWAYS_INLINE int64_t checked_size_add(context& ctx, int64_t a, int64_t b) {
  if (RK_CPP_UNLIKELY(ctx.error)) return 0;
  if (RK_CPP_UNLIKELY(a < 0 || b < 0 || a > INT64_MAX - b)) { ctx.error = 8; return 0; }
  return a + b;
}
inline void release(context& ctx) {
  owner* current = ctx.first;
  while (current) {
    owner* next = current->next;
    workspace_give(current, ctx.ws); current = next;
  }
  ctx.first = nullptr;
}
// Every portable numerical allocation belongs to this context. A rule must
// snapshot such storage: later code can mutate it or release a loop temporary
// before the reverse. Other numerical storage belongs to the entry's caller;
// entries neither mutate it nor outlive it, so a rule may reread it. Check the
// whole allocation, including a view starting inside it, not just its base.
inline bool rule_borrowable(const context& ctx, const void* p) {
  const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(p);
  for (const owner* block = ctx.first; block; block = block->next) {
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(owner_data(block));
    if (address >= base && address - base < block->bytes) return false;
  }
  return true;
}
// Whether a value reaches the allocation at `p`: an array or matrix handle,
// an interior view, a nested array's elements, or a record's fields.
template<class T> struct array;
template<class T> struct view;
template<class T> struct matrix;
template<class T> struct matrix_view;
template<class T> struct has_storage : std::false_type {};
template<class T> struct has_storage<array<T>> : std::true_type {};
template<class T> struct has_storage<view<T>> : std::true_type {};
template<class T> struct has_storage<matrix<T>> : std::true_type {};
template<class T> struct has_storage<matrix_view<T>> : std::true_type {};
template<class... T> struct has_storage<std::tuple<T...>>
    : std::integral_constant<bool, (has_storage<T>::value || ...)> {};
template<class T> bool holds(const T& value, const void* p, size_t bytes);
template<class T> auto holds_storage(const T& a, const void* p, size_t bytes, int)
    -> decltype(static_cast<const void*>(a.data), bool()) {
  const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(a.data);
  const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(p);
  if (address >= base && address - base < bytes) return true;
  using element = typename std::remove_cv<typename std::remove_reference<decltype(*a.data)>::type>::type;
  if constexpr (has_storage<element>::value)
    for (const auto& value : a) if (holds(value, p, bytes)) return true;
  return false;
}
template<class... T> bool holds_storage(const std::tuple<T...>& t, const void* p, size_t bytes, int) {
  return std::apply([p, bytes](const auto&... x) RK_CPP_INLINE_LAMBDA { return (holds(x, p, bytes) || ...); }, t);
}
template<class T> bool holds_storage(const T&, const void*, size_t, long) { return false; }
template<class T> bool holds(const T& value, const void* p, size_t bytes) { return holds_storage(value, p, bytes, 0); }
// Frees what the call allocated after `mark` (the newest owners), except the
// storage one of `roots` holds: a loop iteration's temporaries, while the
// locals the loop carries keep their values. Owners stay in allocation order.
template<class... R> void release_to(context& ctx, owner* mark, const R&... roots) {
  owner** link = &ctx.first;
  while (*link != mark) {
    owner* current = *link;
    if ((holds(roots, owner_data(current), current->bytes) || ...)) { link = &current->next; continue; }
    *link = current->next;
    workspace_give(current, ctx.ws);
  }
}
// A generated rule publishes copies of its result and retained temporaries.
// Its scratch allocations belong to that rule invocation, not to the caller's
// differentiated allocation history. Release them on every return, including
// a failed stage, once the result and tape have their own storage.
struct rule_scope {
  context& ctx;
  owner* mark;
  ~rule_scope() { release_to(ctx, mark); }
};
// Reports the error of a rule's augmented forward or reverse pass, in the
// workspace as well: nothing may read the caller's context any more. The primal's
// status was taken from it before a reverse ran, and after a rule whose primal
// cannot fail the compiler drops the check of it.
RK_CPP_ALWAYS_INLINE void rule_failed(context& caller, int error) {
  if (RK_CPP_UNLIKELY(error)) {
    if (caller.error == 0) caller.error = error;
    if (caller.ws && caller.ws->derivative_error == 0) caller.ws->derivative_error = error;
  }
}
// Does so on every return of an augmented forward.
struct rule_forward {
  context& ctx;
  ~rule_forward() { rule_failed(ctx, ctx.error); }
};
template<class T> struct array;
template<class T> struct view {
  const T* data; int64_t n;
  view() : data(nullptr), n(0) {}
  view(const T* p, int64_t size) : data(p), n(size) {}
  view(const array<T>& a);
  const T* begin() const { return data; }
  const T* end() const { return n == 0 ? data : data + n; }
};
template<class T> struct array {
  T* data; int64_t n;
  T* begin() const { return data; }
  T* end() const { return n == 0 ? data : data + n; }
};
template<class T> view<T>::view(const array<T>& a) : data(a.data), n(a.n) {}
// A handle that writes the entries of `a`, an element of a nested array whose
// elements the call allocated and that alone holds them, as translation
// proves (`_cpp_element_target`). Elements are stored as read-only views; the
// storage itself is the call's own, which it may write.
template<class T> RK_CPP_ALWAYS_INLINE array<T> writable(const view<T>& a) {
  return {const_cast<T*>(a.data), a.n};
}
template<class T> RK_CPP_ALWAYS_INLINE const T* data_of(const view<T>& a) { return a.data; }
template<class T> RK_CPP_ALWAYS_INLINE const T* data_of(const array<T>& a) { return a.data; }
struct range {
  int64_t first, last;
  struct iterator {
    int64_t value, last; bool done;
    int64_t operator*() const { return value; }
    void operator++() { if (value == last) done = true; else ++value; }
    bool operator!=(const iterator& other) const { return done != other.done; }
  };
  iterator begin() const { return {first, last, last < first}; }
  iterator end() const { return {0, 0, true}; }
};
template<class T> RK_CPP_ALWAYS_INLINE int64_t length(context&, const view<T>& a) { return a.n; }
template<class T> RK_CPP_ALWAYS_INLINE int64_t length(context&, const array<T>& a) { return a.n; }
RK_CPP_ALWAYS_INLINE int64_t length(context& ctx, const range& a) {
  if (ctx.error || a.last < a.first) return 0;
  uint64_t d = static_cast<uint64_t>(a.last) - static_cast<uint64_t>(a.first);
  if (RK_CPP_UNLIKELY(d >= static_cast<uint64_t>(INT64_MAX))) { ctx.error = 8; return 0; }
  return static_cast<int64_t>(d) + 1;
}
// A vector's length, or -1 for a range too long to have one, with no error.
template<class T> RK_CPP_ALWAYS_INLINE int64_t quiet_length(const view<T>& a) { return a.n; }
template<class T> RK_CPP_ALWAYS_INLINE int64_t quiet_length(const array<T>& a) { return a.n; }
RK_CPP_ALWAYS_INLINE int64_t quiet_length(const range& a) {
  if (a.last < a.first) return 0;
  uint64_t d = static_cast<uint64_t>(a.last) - static_cast<uint64_t>(a.first);
  return d >= static_cast<uint64_t>(INT64_MAX) ? -1 : static_cast<int64_t>(d) + 1;
}
RK_CPP_ALWAYS_INLINE int64_t broadcast_length(context& ctx, int64_t a, int64_t b) {
  if (RK_CPP_UNLIKELY(ctx.error)) return 0;
  if (a == b || b == 1) return a;
  if (a == 1) return b;
  ctx.error = 1; return 0;
}
template<class T> RK_CPP_ALWAYS_INLINE T get(context& ctx, const view<T>& a, int64_t i) {
  if (RK_CPP_UNLIKELY(ctx.error)) return T{};
  if (RK_CPP_UNLIKELY(i < 1 || i > a.n)) { ctx.error = 3; return T{}; }
  return a.data[i-1];
}
template<class T> RK_CPP_ALWAYS_INLINE T get(context& ctx, const array<T>& a, int64_t i) {
  return get(ctx, view<T>{a.data, a.n}, i);
}
RK_CPP_ALWAYS_INLINE int64_t get(context& ctx, const range& a, int64_t i) {
  int64_t n = length(ctx, a);
  if (RK_CPP_UNLIKELY(ctx.error)) return 0;
  if (RK_CPP_UNLIKELY(i < 1 || i > n)) { ctx.error = 3; return 0; }
  return a.first + (i - 1);
}
template<class T, class U> RK_CPP_ALWAYS_INLINE void store(context& ctx, const array<T>& a, int64_t i, U value) {
  if (RK_CPP_UNLIKELY(ctx.error)) return;
  if (RK_CPP_UNLIKELY(i < 1 || i > a.n)) { ctx.error = 3; return; }
  a.data[i-1] = value;
}
// Conservative index intervals. Overflow abandons a proof; it never changes
// Julia's wrapping integer arithmetic in the actual loop or raises an error.
struct index_interval { int64_t lo, hi; bool valid; };
RK_CPP_ALWAYS_INLINE index_interval index_point(int64_t x) { return {x, x, true}; }
RK_CPP_ALWAYS_INLINE bool index_add_exact(int64_t a, int64_t b, int64_t& out) {
  if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return false;
  out = a + b; return true;
}
RK_CPP_ALWAYS_INLINE bool index_sub_exact(int64_t a, int64_t b, int64_t& out) {
  if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return false;
  out = a - b; return true;
}
RK_CPP_ALWAYS_INLINE bool index_mul_exact(int64_t a, int64_t b, int64_t& out) {
  if (a > 0 ? (b > 0 ? a > INT64_MAX / b : b < INT64_MIN / a) :
      a < 0 ? (b > 0 ? a < INT64_MIN / b : b < 0 && a < INT64_MAX / b) : false) return false;
  out = a * b; return true;
}
RK_CPP_ALWAYS_INLINE index_interval index_add(index_interval a, index_interval b) {
  int64_t lo, hi;
  if (!a.valid || !b.valid || !index_add_exact(a.lo, b.lo, lo) ||
      !index_add_exact(a.hi, b.hi, hi)) return {0, 0, false};
  return {lo, hi, true};
}
RK_CPP_ALWAYS_INLINE index_interval index_sub(index_interval a, index_interval b) {
  int64_t lo, hi;
  if (!a.valid || !b.valid || !index_sub_exact(a.lo, b.hi, lo) ||
      !index_sub_exact(a.hi, b.lo, hi)) return {0, 0, false};
  return {lo, hi, true};
}
RK_CPP_ALWAYS_INLINE index_interval index_mul(index_interval a, index_interval b) {
  int64_t x, y, z, w;
  if (!a.valid || !b.valid || !index_mul_exact(a.lo, b.lo, x) ||
      !index_mul_exact(a.lo, b.hi, y) || !index_mul_exact(a.hi, b.lo, z) ||
      !index_mul_exact(a.hi, b.hi, w)) return {0, 0, false};
  return {std::min(std::min(x, y), std::min(z, w)),
          std::max(std::max(x, y), std::max(z, w)), true};
}
RK_CPP_ALWAYS_INLINE index_interval index_min(index_interval a, index_interval b) {
  return {std::min(a.lo, b.lo), std::min(a.hi, b.hi), a.valid && b.valid};
}
RK_CPP_ALWAYS_INLINE index_interval index_max(index_interval a, index_interval b) {
  return {std::max(a.lo, b.lo), std::max(a.hi, b.hi), a.valid && b.valid};
}
RK_CPP_ALWAYS_INLINE bool index_fits(index_interval a, int64_t n) {
  return a.valid && a.lo >= 1 && a.hi <= n;
}
template<class A> RK_CPP_ALWAYS_INLINE auto bounded_get(context& ctx, const A& a, int64_t i, bool proved)
    -> typename std::remove_cv<typename std::remove_reference<decltype(a.data[0])>::type>::type {
  if (!proved) return get(ctx, a, i);
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  return a.data[i-1];
}
template<class T, class U> RK_CPP_ALWAYS_INLINE void bounded_store(context& ctx, const array<T>& a, int64_t i, U value, bool proved) {
  if (!proved) { store(ctx, a, i, value); return; }
  if (!ctx.error) a.data[i-1] = value;
}
// Accesses at a position their caller keeps within `1:length(a)`, as the loops
// RK writes over an array's own extent do. They compare no bound and record no
// error, so a loop of them carries no error state, which a derivative would
// otherwise store for each entry. `broadcast_get` repeats the first entry of
// an operand of extent 1, as a broadcast does.
template<class T> RK_CPP_ALWAYS_INLINE T in_range_get(const view<T>& a, int64_t i) { return a.data[i-1]; }
template<class T> RK_CPP_ALWAYS_INLINE T in_range_get(const array<T>& a, int64_t i) { return a.data[i-1]; }
RK_CPP_ALWAYS_INLINE int64_t in_range_get(const range& a, int64_t i) { return a.first + (i - 1); }
template<class T> RK_CPP_ALWAYS_INLINE T broadcast_get(const view<T>& a, int64_t i) { return a.data[a.n == 1 ? 0 : i - 1]; }
template<class T> RK_CPP_ALWAYS_INLINE T broadcast_get(const array<T>& a, int64_t i) { return a.data[a.n == 1 ? 0 : i - 1]; }
RK_CPP_ALWAYS_INLINE int64_t broadcast_get(const range& a, int64_t i) { return a.first == a.last ? a.first : a.first + (i - 1); }
// The same where `spans` says that no operand of the loop repeats its entry.
template<class A> RK_CPP_ALWAYS_INLINE auto broadcast_get(const A& a, int64_t i, bool spans) { return spans ? in_range_get(a, i) : broadcast_get(a, i); }
template<class T, class U> RK_CPP_ALWAYS_INLINE void in_range_store(const array<T>& a, int64_t i, U value) { a.data[i-1] = value; }
// Storage for `n` entries on the call's owner list, not yet constructed.
template<class T> RK_CPP_ALWAYS_INLINE array<T> call_storage(context& ctx, int64_t n) {
  static_assert(std::is_trivially_destructible<T>::value, "call storage requires trivial destruction");
  static_assert(alignof(T) <= alignof(std::max_align_t), "call storage element alignment");
  if (RK_CPP_UNLIKELY(ctx.error)) return {nullptr, 0};
  if (RK_CPP_UNLIKELY(n < 0 || static_cast<uint64_t>(n) > SIZE_MAX / sizeof(T))) {
    ctx.error = 2; return {nullptr, 0};
  }
  if (n == 0) return {nullptr, 0};
  size_t bytes = static_cast<size_t>(n) * sizeof(T);
  if (RK_CPP_UNLIKELY(bytes > SIZE_MAX - owner_header)) { ctx.error = 2; return {nullptr, 0}; }
  unsigned char* block = static_cast<unsigned char*>(workspace_take(ctx.ws, owner_header + bytes));
  if (RK_CPP_UNLIKELY(!block)) { ctx.error = 5; return {nullptr, 0}; }
  owner* slot = reinterpret_cast<owner*>(block);
  slot->next = ctx.first; slot->bytes = bytes; ctx.first = slot;
  return {reinterpret_cast<T*>(block + owner_header), n};
}
template<class T> array<T> filled(context& ctx, int64_t n, T value) {
  auto result = call_storage<T>(ctx, n);
  for (int64_t i = 0; i < result.n; ++i) ::new (static_cast<void*>(result.data + i)) T(value);
  return result;
}
// An array whose every entry the caller stores before it reads any: a loop
// that writes each position fills it (a broadcast's result, vcat's, cumsum's).
// Default initialization leaves a number without a value, so that loop's are
// its only stores.
template<class T> array<T> uninitialized(context& ctx, int64_t n) {
  auto result = call_storage<T>(ctx, n);
  for (int64_t i = 0; i < result.n; ++i) ::new (static_cast<void*>(result.data + i)) T;
  return result;
}
template<class T> array<T> array_values(context& ctx, std::initializer_list<T> values) {
  auto result = filled<T>(ctx, static_cast<int64_t>(values.size()), T{});
  if (RK_CPP_UNLIKELY(ctx.error)) return result;
  int64_t i = 0; for (T value : values) result.data[i++] = value;
  return result;
}
template<class T> array<T> copy(context& ctx, const view<T>& a) {
  auto result = uninitialized<T>(ctx, a.n);
  if (!ctx.error) for (int64_t i = 0; i < a.n; ++i) result.data[i] = a.data[i];
  return result;
}
template<class T> array<T> copy(context& ctx, const array<T>& a) {
  return copy(ctx, view<T>{a.data, a.n});
}
template<class T> RK_CPP_ALWAYS_INLINE view<T> prefix(context& ctx, const array<T>& a, int64_t n) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {nullptr, 0};
  if (RK_CPP_UNLIKELY(n < 0 || n > a.n)) { ctx.error = 3; return {nullptr, 0}; }
  return {a.data, n};
}
template<class T, class A, class B> RK_CPP_ALWAYS_INLINE T add(A a, B b) {
  using U = typename std::make_unsigned<T>::type;
  return static_cast<T>(static_cast<U>(a) + static_cast<U>(b));
}
template<class T, class A, class B> RK_CPP_ALWAYS_INLINE T subtract(A a, B b) {
  using U = typename std::make_unsigned<T>::type;
  return static_cast<T>(static_cast<U>(a) - static_cast<U>(b));
}
template<class T, class A, class B> RK_CPP_ALWAYS_INLINE T multiply(A a, B b) {
  if constexpr (std::is_same<T, bool>::value) return a && b;
  else {
    using U = typename std::make_unsigned<T>::type;
    return static_cast<T>(static_cast<U>(a) * static_cast<U>(b));
  }
}
template<class T> RK_CPP_ALWAYS_INLINE T absolute(T x) {
  if constexpr (std::is_same<T, bool>::value) return x;
  else return x < 0 ? subtract<T>(0, x) : x;
}
""" * _cpp_sum_runtime() * raw"""
template<class T, class A> T sum(const A& a) {
  if constexpr (std::is_floating_point<T>::value && std::is_pointer<decltype(a.begin())>::value)
    return sum_floats<T>(a.begin(), static_cast<int64_t>(a.end() - a.begin()));
  T result = 0;
  for (auto x : a) {
    if constexpr (std::is_integral<T>::value) result = add<T>(result, x);
    else result += x;
  }
  return result;
}
template<class T, class A> T prod(const A& a) {
  T result = 1;
  for (auto x : a) {
    if constexpr (std::is_integral<T>::value) result = multiply<T>(result, x);
    else result *= x;
  }
  return result;
}
template<class T> RK_CPP_ALWAYS_INLINE T min(std::initializer_list<T> args) {
  auto it = args.begin(); T value = *it++;
  for (; it != args.end(); ++it) {
    if constexpr (std::is_floating_point<T>::value) {
      if (std::isnan(value)) return value;
      if (std::isnan(*it)) return *it;
      if (*it == value && *it == 0 && std::signbit(*it)) value = *it;
    }
    if (*it < value) value = *it;
  }
  return value;
}
template<class T> RK_CPP_ALWAYS_INLINE T max(std::initializer_list<T> args) {
  auto it = args.begin(); T value = *it++;
  for (; it != args.end(); ++it) {
    if constexpr (std::is_floating_point<T>::value) {
      if (std::isnan(value)) return value;
      if (std::isnan(*it)) return *it;
      if (*it == value && *it == 0 && !std::signbit(*it)) value = *it;
    }
    if (*it > value) value = *it;
  }
  return value;
}
// Whether the integer x is a value of the integer type T, compared by value
// whatever the signedness of either type.
template<class T, class U> RK_CPP_ALWAYS_INLINE bool integer_fits(U x) {
  if constexpr (std::is_signed<U>::value) {
    if (x < 0) return std::is_signed<T>::value &&
      static_cast<intmax_t>(x) >= static_cast<intmax_t>(std::numeric_limits<T>::min());
  }
  return static_cast<uintmax_t>(x) <= static_cast<uintmax_t>(std::numeric_limits<T>::max());
}
template<class T, class U> RK_CPP_ALWAYS_INLINE T convert_integer(context& ctx, U x) {
  if (RK_CPP_UNLIKELY(ctx.error)) return T{};
  if constexpr (std::is_integral<U>::value) {
    if (RK_CPP_UNLIKELY(!integer_fits<T>(x))) { ctx.error = 7; return T{}; }
  } else {
    // T's bounds are 0, 2 or powers of two, exact in U, so no wider type is
    // needed: the upper bound is twice the power of two that half of T's
    // maximum rounds up to (2 for bool, 2^63 for int64_t, 2^64 for uint64_t).
    const U lower = static_cast<U>(std::numeric_limits<T>::min());
    const U upper = static_cast<U>(std::numeric_limits<T>::max() / 2 + 1) * U(2);
    if (RK_CPP_UNLIKELY(!std::isfinite(x) || std::trunc(x) != x || x < lower || x >= upper)) {
      ctx.error = 7; return T{};
    }
  }
  return static_cast<T>(x);
}
""" * _cpp_bool_runtime() * _cpp_power_runtime(true) * raw"""
template<class T> RK_CPP_ALWAYS_INLINE auto log(context& ctx, T x) {
  using R = decltype(std::log(x));
  if (RK_CPP_UNLIKELY(ctx.error)) return R{};
  if (RK_CPP_UNLIKELY(x < 0)) { ctx.error = 4; return R{}; }
  return std::log(x);
}
template<class T> RK_CPP_ALWAYS_INLINE auto log1p(context& ctx, T x) {
  using R = decltype(std::log1p(x));
  if (RK_CPP_UNLIKELY(ctx.error)) return R{};
  if (RK_CPP_UNLIKELY(x < -1)) { ctx.error = 4; return R{}; }
  return std::log1p(x);
}
template<class T> RK_CPP_ALWAYS_INLINE auto sqrt(context& ctx, T x) {
  using R = decltype(std::sqrt(x));
  if (RK_CPP_UNLIKELY(ctx.error)) return R{};
  if (RK_CPP_UNLIKELY(x < 0)) { ctx.error = 4; return R{}; }
  return std::sqrt(x);
}
template<class T> RK_CPP_ALWAYS_INLINE auto atanh(context& ctx, T x) {
  using R = decltype(std::atanh(x));
  if (RK_CPP_UNLIKELY(ctx.error)) return R{};
  if (RK_CPP_UNLIKELY(x < -1.0 || x > 1.0)) { ctx.error = 4; return R{}; }
  return std::atanh(x);
}
template<class T> RK_CPP_ALWAYS_INLINE auto sin(context& ctx, T x) {
  using R = decltype(std::sin(x));
  if (RK_CPP_UNLIKELY(ctx.error)) return R{};
  if (RK_CPP_UNLIKELY(std::isinf(x))) { ctx.error = 4; return R{}; }
  return std::sin(x);
}
template<class T> RK_CPP_ALWAYS_INLINE auto cos(context& ctx, T x) {
  using R = decltype(std::cos(x));
  if (RK_CPP_UNLIKELY(ctx.error)) return R{};
  if (RK_CPP_UNLIKELY(std::isinf(x))) { ctx.error = 4; return R{}; }
  return std::cos(x);
}
template<class T> RK_CPP_ALWAYS_INLINE auto tan(context& ctx, T x) {
  using R = decltype(std::tan(x));
  if (RK_CPP_UNLIKELY(ctx.error)) return R{};
  if (RK_CPP_UNLIKELY(std::isinf(x))) { ctx.error = 4; return R{}; }
  return std::tan(x);
}
template<class T> RK_CPP_ALWAYS_INLINE auto loggamma(context& ctx, T x) {
  using R = decltype(std::lgamma(x));
  if (RK_CPP_UNLIKELY(ctx.error)) return R{};
  if (RK_CPP_UNLIKELY(x < 0 && std::floor(x) != x && std::signbit(std::tgamma(x)))) { ctx.error = 4; return R{}; }
  return std::lgamma(x);
}
}
// What the workspace functions are, for static Enzyme, which then takes a
// derivative's shadow of a block from the same workspace and gives it back
// there, and defers or repeats the program's own frees as it does `free`'s:
// `workspace_take` allocates its argument 1 bytes, and `workspace_give` is its
// deallocator, whose arguments are the block (-1) and the allocating call's
// argument 0 ("-1,0"). Enzyme then treats each call of `workspace_give` as a
// free, in Reverse, Forward and a callee's augmented forward pass, and reads
// neither body (libEnzyme `f413cd6f` or later; before it, this registration
// alone finds no derivative of the frees).
#if defined(__clang__)
static void* __enzyme_allocation_like_rk_cpp_workspace_take[4] __attribute__((used)) =
    {(void*)&rk_cpp::workspace_take, (void*)1, (void*)"-1,0", (void*)&rk_cpp::workspace_give};
#endif
#endif
"""

# A guard leaves with its own status; its condition is checked after it only
# where evaluating the condition may set another.
function _cpp_guard!(ctx, condition, status, exception)
    condition = _cpp_statement_condition(condition)
    if _cpp_is_portable(ctx)
        push!(ctx.lines, "if (RK_CPP_UNLIKELY($condition)) { rk_context.error = $status; return __RK_CPP_ERROR_RETURN__; }")
        _cpp_may_set_error(condition) && push!(ctx.lines, _cpp_error_check())
    else
        _cpp_line!(ctx, "if ($condition) throw $exception;")
    end
end

# A portable loop frees each iteration's temporaries as the next begins: what
# the call allocated after the loop's mark and no carried local holds
# (`rk_cpp::release_to`). Peak storage then follows the values one iteration
# keeps live, not the number of iterations. The exception runtime's
# `std::vector` frees a value when nothing holds it.
#
# Only a loop whose lowered code (`code`, strings or vectors of lines) names
# a runtime function that allocates call storage gets a mark: a loop of
# scalars keeps its code. Helper bodies are inlined text, and generated rule
# adapters own their context. A name missing from this list would only keep
# that loop's storage until the call returns.
const _CPP_ALLOCATING_CALLS = ("rk_cpp::filled", "rk_cpp::uninitialized", "rk_cpp::copy", "rk_cpp::array_values", "rk_cpp::ode_rk45",
                                "rk_cpp::matrix_vector", "rk_cpp::linalg_", "rk_cpp::push(", "rk_cpp::dict_insert(",
                                "rk_cpp::dict_set(", "rk_cpp::dict_get_set(", "rk_cpp::dict_sorted_")
# A call of a source body's function (`_cpp_function_call`) allocates where
# that function's body may.
_cpp_may_allocate(ctx, code::AbstractString) = any(f -> occursin(f, code), _CPP_ALLOCATING_CALLS) ||
    (!isempty(ctx.helpers.allocating) &&
     any(m -> m.match in ctx.helpers.allocating, eachmatch(r"\brk_\w+(?=\()", code)))
_cpp_may_allocate(ctx, code) = any(c -> _cpp_may_allocate(ctx, c), code)
function _cpp_loop_mark!(ctx, code...)
    _cpp_is_portable(ctx) && _cpp_may_allocate(ctx, code) || return nothing
    mark = _cpp_name!(ctx, :loop_mark)
    push!(ctx.lines, _cpp_loop_mark_line(mark))
    mark
end
_cpp_loop_mark_line(mark) = "rk_cpp::owner* $mark = rk_context.first;"
_cpp_loop_release(mark, roots = String[]) =
    "rk_cpp::release_to(" * join(["rk_context"; mark; roots], ", ") * ");"
# The C++ storage of the locals of `ctx` holding arrays that the loop `ex`
# may assign, at any depth: the values an iteration carries to the next one
# and past the loop. A name `ex` merely shadows only keeps storage longer.
function _cpp_loop_roots(ctx, ex)
    roots = String[]
    for (name, v) in ctx.locals
        name isa Symbol && v isa _CppValue && (_cpp_has_array(v.T) && !_cpp_lazy_range(v.T) &&
            _cpp_assigns(ex, name) || _cpp_is_table(v.T) && _cpp_changes_table(ex, name)) &&
            !(v.code in roots) && push!(roots, v.code)
    end
    sort!(roots)
end
# Ahead of lowering the body `ex` of a loop, a generator or a comprehension:
# its roots (`_cpp_loop_roots`), whose identity (`===`) a later iteration no
# longer knows. A comparison can precede the assignment whose result it reads
# on the next iteration.
function _cpp_carried_roots!(ctx, ex)
    roots = _cpp_loop_roots(ctx, ex)
    for code in roots
        delete!(ctx.ownership.views.origins, code)
    end
    roots
end
_cpp_assigns(ex, name) = ex isa Expr &&
    ((ex.head in (:(=), :(+=), :(-=), :(*=), :(/=)) && name in _cpp_local_names(ex.args[1])) ||
     _cpp_is_push(ex, name) ||
     any(x -> _cpp_assigns(x, name), ex.args))

# `in_range`: `index` stays within `array`, a vector the emitter's own loop
# fills over its extent, so the store compares no bound.
function _cpp_store!(ctx, array, index, value; proof = nothing, in_range = false)
    _cpp_wrote!(ctx, array)
    _cpp_line!(ctx, _cpp_is_portable(ctx) ?
        (in_range ? "rk_cpp::in_range_store($array, $index, $value);" :
         proof === nothing ? "rk_cpp::store(rk_context, $array, $index, $value);" :
         "rk_cpp::bounded_store(rk_context, $array, $index, $value, $proof);") :
        in_range ? "rk_cpp::in_range_store($array, $index, $value);" : "rk_cpp::at($array, $index) = $value;")
end

# Helpers requiring an error channel receive the context. This is a source
# lowering pass over emitter-owned names, before the source leaves RK.
const _CPP_CONTEXT_HELPERS = ("at", "length", "filled", "uninitialized", "copy", "prefix", "broadcast_length",
    "log", "log1p", "sqrt", "atanh", "power", "convert_integer", "convert_int128", "sin", "cos", "tan", "loggamma", "checked_size_add",
    "size", "filled_matrix", "filled_cube", "ode_rk45", "dict_insert", "dict_set", "dict_get_set", "dict_get",
    "dict_sorted_keys", "dict_sorted_values", "stepped")
function _cpp_portable_body(body)
    for name in _CPP_CONTEXT_HELPERS
        replacement = name == "at" ? "get" : name
        pattern = Regex("rk_cpp::" * name * "(<[^\\n]*?>)?\\(")
        body = replace(body, pattern => function(m)
            prefix = replace(m, "rk_cpp::$name" => "rk_cpp::$replacement"; count = 1)
            prefix * "rk_context, "
        end)
    end
    replace(body, "std::vector<" => "rk_cpp::array<")
end
# Whether C++ code may set `rk_context.error`: only code that reaches the
# context can. It names the context (a store, a guard, a generated function's
# call), runs a lambda that captures it, or calls a runtime helper that
# `_cpp_portable_body` hands it to.
const _CPP_CONTEXT_HELPER_CALL = Regex("rk_cpp::(?:" * join(_CPP_CONTEXT_HELPERS, "|") * ")(?:<[^\\n]*?>)?\\(")
_cpp_may_set_error(code) = occursin("rk_context", code) || occursin("[&]", code) ||
    occursin(_CPP_CONTEXT_HELPER_CALL, code)

function _cpp_portable_export(ctx, inputs, result, name, want, ports = (); labels = Symbol[])
    _cpp_line!(ctx, "return $(result.code);")
    value = _cpp_portable_body(_cpp_finished(ctx, _cpp_wrap(ctx, ctx.lines, result.T; owned = result.owned)))
    scalar = result.T <: Union{AbstractFloat,Integer,Bool}
    vector = result.T <: AbstractVector && eltype(result.T) <: Union{AbstractFloat,Integer,Bool}
    scalar || vector || _cpp_error(ctx, "portable output must be one numerical scalar or vector")
    output = _cpp_name!(ctx, :result_data)
    capacity, count = _cpp_name!(ctx, :result_capacity), _cpp_name!(ctx, :result_length)
    result_names = (output, capacity, count)
    if scalar
        lines = ["if ($output == nullptr) return 1;", "rk_cpp::context rk_context{0, nullptr, rk_workspace};",
                 "auto rk_result_value = $value;", "if (!rk_context.error) {", "  *$output = rk_result_value;", "}",
                 "rk_cpp::release(rk_context);", "return rk_context.error;"]
        functions, hold_prototypes, hold_definitions = "", String[], ""
    else
        publish = ["const int64_t n = rk_cpp::length(rk_context, rk_result_value);",
            "if (rk_context.error) return;",
            "if ($output == nullptr && $capacity == 0) { *$count = n; return; }",
            "if (RK_CPP_UNLIKELY($capacity < n || $output == nullptr)) { rk_context.error = 6; return; }",
            "for (int64_t i = 0; i < n; ++i) $output[i] = rk_cpp::in_range_get(rk_result_value, i + 1);", "*$count = n;"]
        input_params = _cpp_entry_params(inputs)
        outs = ["$(_cpp_type(eltype(result.T)))* $output", "int64_t $capacity", "int64_t* $count"]
        (; functions, call, hold_prototypes, hold_definitions) = _cpp_array_entry(name,
            _cpp_portable_body(_cpp_result_type(ctx, result.T, result.owned)), value, publish;
            inputs = input_params, arguments = _cpp_param_names(input_params), outs,
            hold_inputs = input_params, hold_outs = [last(outs)], hold_published = ["nullptr", "0", count],
            checks = ["if ($count == nullptr) return 1;"], take_checks = ["if ($count == nullptr) return 1;"])
        lines = ["if ($count == nullptr) return 1;"; call]
    end
    # The header's prototypes and the definitions are rendered from the one
    # layout: the body is `name_ws`, which takes the caller's workspace
    # (`cpp_entry.jl`), and `name` passes it none.
    params = _cpp_entry_signature(inputs, result.T, result_names)
    prototype = _cpp_ws_prototype(name, params)
    prototypes = join([_cpp_entry_prototype(name, inputs, result.T, result_names); prototype;
                       _cpp_workspace_prototypes(name); hold_prototypes], ";\n")
    entry = ""
    derivatives = Pair{Symbol,String}[]
    if !isempty(ports)
        _cpp_gradient_nested_check(ctx)
        derivatives, gradient_prototype, entry = _cpp_gradient_entry(ctx, name, inputs, ports, result.T, output)
        prototypes *= ";\n" * gradient_prototype
        _cpp_enzyme_digamma!(ctx)
    end
    header = _cpp_c_header("", prototypes, name)
    source = "// Generated by ReactiveKernels.cpp_source(runtime=:portable).\n" * _cpp_header_source(header) *
        _cpp_separately_rounded(_cpp_portable_runtime() * _cpp_feature_runtime(ctx) * (scalar ? "" : _cpp_hold_runtime()) *
        _cpp_portable_body(_cpp_helper_text(ctx, functions, lines..., entry)) * "\n" * functions *
        "extern \"C\" " * prototype * " {\n" * join("  " .* _cpp_with_rule_slots(lines), "\n") * "\n}\n" *
        _cpp_forward_definition(name, params) * _cpp_workspace_definitions(name) * hold_definitions * entry)
    CppEntry(Symbol(name), source, inputs, want, result.T, result_names, derivatives, nothing, labels)
end
