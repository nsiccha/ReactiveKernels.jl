# `Dict` and `Set` in generated C++: a hash table of the call (`rk_cpp::dict`),
# whose keys and values are numbers, strings or tuples of them. A `Set{T}` is a
# table of `T` to `bool`.
#
# Keys compare as Julia's `isequal` does: all NaNs are one key, -0.0 is not
# 0.0, and strings are equal when their bytes are. Julia iterates a Dict in
# the order of its own hash function, which the generated code does not
# reproduce, so a table's keys or values are read only sorted
# (`sort!(collect(keys(d)))`, `sort(collect(values(d)))`); any other iteration
# is a `CppEmissionError`.
#
# Like a growing vector (`cpp_growth.jl`), a table is held by one name: a
# second name, or a function the table is passed to, would hold a handle that
# misses later insertions. So a table is filled only in the body that made it,
# no other name may share it, and a callee only reads it.

_cpp_is_table(T) = T isa DataType && (T <: Dict || T <: Set)
_cpp_table_key(T) = T <: Dict ? keytype(T) : eltype(T)
_cpp_table_value(T) = T <: Dict ? Base.valtype(T) : Bool
# A string is its UTF-8 bytes: a `std::string` in the exception runtime, and in
# the portable one a view of an input's label or a literal, which outlive the call.
_cpp_table_part(T) = T in _CPP_SCALAR_TYPES || T === String ||
    T <: Tuple && T isa DataType && !isempty(fieldtypes(T)) && all(_cpp_table_part, fieldtypes(T))
_cpp_table_type(T) = "rk_cpp::dict<" * _cpp_type(_cpp_table_key(T)) * ", " * _cpp_type(_cpp_table_value(T)) * ">"

function _cpp_table_runtime!(ctx)
    get!(ctx.helpers.cache, (:table_runtime, _cpp_is_portable(ctx))) do
        push!(ctx.helpers.definitions, _cpp_table_runtime(_cpp_is_portable(ctx)))
        true
    end
end
function _cpp_check_table_type(ctx, T)
    any(_cpp_int128_contained, (_cpp_table_key(T), _cpp_table_value(T))) && _cpp_int128_element(T)
    _cpp_table_part(_cpp_table_key(T)) && _cpp_table_part(_cpp_table_value(T)) || _cpp_error(ctx, "a `", T,
        "` is not translated yet; a Dict or Set of numbers, strings and tuples of them is")
    _cpp_table_runtime!(ctx)
    T
end

# An empty table, as new storage of its own.
function _cpp_new_table(ctx, T)
    _cpp_check_table_type(ctx, T)
    code = (_cpp_is_portable(ctx) ? _cpp_portable_type(T, true) : _cpp_table_type(T)) * "{}"
    push!(ctx.ownership.fresh, code)
    _CppValue(code, T, true)
end

# A string the portable runtime computes (`"c$(i)"`, `a * b`) is an error
# message that keeps its authored text, not the computed one, so it cannot be
# a table's key or value.
_cpp_holds_message(T) = T === _CppMessageTemplate ||
    T isa DataType && T <: Tuple && any(_cpp_holds_message, fieldtypes(T))
function _cpp_table_operand(ctx, table, x)
    x = _cpp_value(ctx, x)
    _cpp_holds_message(x.T) && _cpp_error(ctx, "a string computed by the portable runtime is an error message ",
        "only, so it cannot be a key or value of a `", table.T, "`; pass the label as input or use a string literal")
    x
end

# A key as the table holds it: of the key type itself, as Julia's lookup by
# `isequal` and `hash` finds a key of another type only where both agree.
function _cpp_table_key_operand(ctx, table, key)
    K = _cpp_table_key(table.T)
    key = _cpp_table_operand(ctx, table, key)
    key.T === K || _cpp_error(ctx, "a key of type `", key.T, "` for a `", table.T, "` is not translated yet; ",
                              "convert it to `", K, "` first")
    key
end
# A value converted to the table's value type, as Julia's `setindex!` does.
function _cpp_table_value_operand(ctx, table, value)
    V = _cpp_table_value(table.T)
    value = _cpp_table_operand(ctx, table, value)
    value.T === V ? value : _cpp_converted_entry(ctx, V, value)
end

# A table filled in place: held by a name of the body that made it.
function _cpp_written_table(ctx, table)
    table.owned === true && _cpp_is_local_name(ctx, table.code) || _cpp_error(ctx,
        "a `", table.T, "` is filled only by the body that made it; a function it is passed to only reads it")
    table
end

# A table from the entries of a vector, as `Dict(pairs)` or `Set(values)`
# build it: a later entry with an `isequal` key replaces an earlier one.
function _cpp_table_from(ctx, F, x)
    x = _cpp_value(ctx, x)
    _cpp_is_vector(x) || x.T <: AbstractUnitRange || _cpp_error(ctx, "`", F, "` of a ", x.T,
        " is not translated yet; of a vector it is")
    E = eltype(x.T)
    if F === Dict || F isa DataType && F <: Dict
        E <: Tuple && fieldcount(E) == 2 || _cpp_error(ctx, "`Dict` of a vector of ", E, " is not translated yet; ",
            "of key-value pairs (`k => v`, a two-field tuple or `zip(keys, values)`) it is")
        T = F isa DataType && !isempty(F.parameters) && !any(p -> p isa TypeVar, F.parameters) ? F :
            Dict{fieldtype(E, 1),fieldtype(E, 2)}
    else
        T = F isa DataType && !isempty(F.parameters) && !any(p -> p isa TypeVar, F.parameters) ? F : Set{E}
    end
    table = _cpp_new_table(ctx, T)
    child = _cpp_subcontext(ctx)
    name, entries = _cpp_name!(ctx, :table), _cpp_name!(ctx, :table_entries)
    _cpp_line!(child, "const auto& $entries = $(x.code);")
    _cpp_line!(child, "auto $name = $(table.code);")
    entry = _cpp_name!(ctx, :table_entry)
    _cpp_line!(child, "for (const auto& $entry : $entries) {")
    held = _CppValue(name, T, true)
    if T <: Dict
        key = _cpp_table_key_operand(child, held, _CppValue("std::get<0>($entry)", fieldtype(E, 1)))
        value = _cpp_table_value_operand(child, held, _CppValue("std::get<1>($entry)", fieldtype(E, 2)))
        _cpp_line!(child, "  rk_cpp::dict_set($name, $(key.code), $(value.code));")
    else
        key = _cpp_table_key_operand(child, held, _CppValue(entry, E))
        _cpp_line!(child, "  rk_cpp::dict_insert($name, $(key.code));")
    end
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $name;")
    code = _cpp_wrap(ctx, child.lines, T)
    push!(ctx.ownership.fresh, code)
    _CppValue(code, T, true)
end

# `Dict(k => v for …)` and `Set(x for …)`: the generator's entries as a vector
# (`k => v` as the tuple `(k, v)`), then the table of them.
function _cpp_table_generator(ctx, F, generator)
    body = generator.args[1]
    if F === Dict || F isa DataType && F <: Dict
        Meta.isexpr(body, :call, 3) && _cpp_callee_is(ctx, body.args[1], Pair) || _cpp_error(ctx,
            "`Dict` of a generator whose entries are not `key => value` is not translated yet")
        body = Expr(:tuple, body.args[2], body.args[3])
    end
    entries = _cpp_expr(ctx, Expr(:comprehension, Expr(:generator, body, generator.args[2:end]...)))
    _cpp_is_bottom(entries) && return _cpp_bottom!(ctx, entries)
    _cpp_table_from(ctx, F, entries)
end
_cpp_table_constructor(f) = f === Dict || f === Set || f isa DataType && (f <: Dict || f <: Set)

# Base calls of a table, or `nothing` where no operand is one.
function _cpp_table_call(ctx, f, args)
    if _cpp_table_constructor(f)
        isempty(args) && f isa DataType && !isempty(f.parameters) && !any(p -> p isa TypeVar, f.parameters) &&
            return _cpp_new_table(ctx, f)
        isempty(args) && _cpp_error(ctx, "an empty `", f, "` has no key type; write `", f,
                                    f === Dict ? "{K,V}" : "{T}", "()`")
        length(args) == 1 && return _cpp_table_from(ctx, f, only(args))
        return nothing
    end
    any(a -> a isa _CppValue && _cpp_is_table(a.T), args) || return nothing
    if f === getindex && length(args) == 2 && args[1].T <: Dict
        table = args[1]
        key = _cpp_table_key_operand(ctx, table, args[2])
        return _CppValue("rk_cpp::dict_get($(table.code), $(key.code))", _cpp_table_value(table.T))
    elseif f === get && length(args) == 3 && args[1].T <: Dict
        table = args[1]
        key = _cpp_table_key_operand(ctx, table, args[2])
        default = _cpp_value(ctx, args[3])
        V = _cpp_table_value(table.T)
        default.T === V || _cpp_error(ctx, "`get` of a `", table.T, "` with a default of type `", default.T,
            "` has a result of two types, which no C++ value holds; give the values and the default one type")
        return _CppValue("rk_cpp::dict_get_or($(table.code), $(key.code), $(default.code))", V)
    elseif f === get! && length(args) == 3 && args[1].T <: Dict
        table = _cpp_written_table(ctx, args[1])
        key = _cpp_table_key_operand(ctx, table, args[2])
        default = _cpp_table_value_operand(ctx, table, args[3])
        return _CppValue("rk_cpp::dict_get_set($(table.code), $(key.code), $(default.code))", _cpp_table_value(table.T))
    elseif f === haskey && length(args) == 2 && args[1].T <: Dict
        table = args[1]
        key = _cpp_table_key_operand(ctx, table, args[2])
        return _CppValue("rk_cpp::dict_has($(table.code), $(key.code))", Bool)
    elseif f === in && length(args) == 2 && args[2] isa _CppValue && args[2].T <: Set
        table = args[2]
        key = _cpp_table_key_operand(ctx, table, args[1])
        return _CppValue("rk_cpp::dict_has($(table.code), $(key.code))", Bool)
    elseif f in (length, isempty) && length(args) == 1
        count = "rk_cpp::dict_length($(args[1].code))"
        return f === length ? _CppValue(count, Int64) : _CppValue("($count == 0)", Bool)
    elseif f === setindex! && length(args) == 3 && args[1].T <: Dict
        return _cpp_table_set!(ctx, args[1], args[3], args[2])
    elseif f === push! && length(args) == 2 && args[1].T <: Set
        return _cpp_table_push!(ctx, args[1], args[2])
    elseif f in (keys, values, pairs, collect, iterate, first, last)
        table = first(a for a in args if a isa _CppValue && _cpp_is_table(a.T))
        _cpp_error(ctx, "`", f, "` of a `", table.T, "` follows Julia's hash order, which the generated code ",
                   "does not reproduce; read its keys or values sorted, as `sort!(collect(keys(d)))` or ",
                   "`sort(collect(values(d)))`")
    end
    nothing
end
function _cpp_table_set!(ctx, table, key, value)
    _cpp_written_table(ctx, table)
    key = _cpp_table_key_operand(ctx, table, key)
    value = _cpp_table_value_operand(ctx, table, value)
    _cpp_line!(ctx, "rk_cpp::dict_set($(table.code), $(key.code), $(value.code));")
    value
end
function _cpp_table_push!(ctx, table, key)
    _cpp_written_table(ctx, table)
    key = _cpp_table_key_operand(ctx, table, key)
    _cpp_line!(ctx, "rk_cpp::dict_insert($(table.code), $(key.code));")
    table
end

# `sort(collect(keys(d)))`, `sort!(collect(values(d)))`, `sort(collect(s))`:
# the one reading of a table's entries whose order does not depend on Julia's
# hash order. `ex` is the operand of `sort` or `sort!`; `nothing` where it
# is no such reading.
function _cpp_sorted_table(ctx, ex)
    Meta.isexpr(ex, :call, 2) && _cpp_callee_is(ctx, ex.args[1], collect) || return nothing
    inner = ex.args[2]
    part = :keys
    if Meta.isexpr(inner, :call, 2) && (_cpp_callee_is(ctx, inner.args[1], keys) ||
                                       _cpp_callee_is(ctx, inner.args[1], values))
        part = _cpp_callee_is(ctx, inner.args[1], keys) ? :keys : :values
        inner = inner.args[2]
    end
    # Only a local is read here, so nothing is translated twice.
    inner isa Symbol && haskey(ctx.locals, inner) || return nothing
    table = ctx.locals[inner]
    table isa _CppValue && _cpp_is_table(table.T) || return nothing
    table.T <: Dict && inner === ex.args[2] && _cpp_error(ctx, "`collect` of a `", table.T, "` gives pairs, ",
        "which are not translated yet; sort its keys (`sort!(collect(keys(d)))`) or its values")
    T = part === :keys ? _cpp_table_key(table.T) : _cpp_table_value(table.T)
    _cpp_order_runtime!(ctx)
    less = _cpp_order_less(ctx, T, T)
    code = "rk_cpp::dict_sorted_$part($(table.code), $less)"
    push!(ctx.ownership.fresh, code)
    _CppValue(code, Vector{T}, true)
end

# Whether the loop or body `ex` may change the table `name`: a write of an
# entry (`d[k] = v`, `d[k] += v`), or `push!`, `get!`, `setindex!` or
# `empty!` on it, however the body spells the function.
_cpp_changes_table(ex, name) = ex isa Expr && (
    ex.head in (:(=), :(+=), :(-=), :(*=), :(/=)) && Meta.isexpr(ex.args[1], :ref) &&
        ex.args[1].args[1] === name ||
    ex.head === :call && length(ex.args) >= 2 && ex.args[2] === name &&
        any(f -> _cpp_names_call(ex.args[1], f), (:push!, :get!, :setindex!, :empty!)) ||
    any(x -> _cpp_changes_table(x, name), ex.args))

# The table runtime. Both runtimes open-address one block of slots, doubling it
# when an insertion would fill more than three quarters. The portable one
# keeps the blocks in the call's storage, as `rk_cpp::push` does, and reports a
# missing key as status 3; the exception one throws `std::out_of_range`.
function _cpp_table_runtime(portable::Bool)
    common = raw"""
// Julia's isequal of keys: all NaNs are one key, -0.0 is not 0.0, and strings
// are equal when their bytes are.
template<class T> bool key_equal(const T& a, const T& b) {
  if constexpr (std::is_floating_point<T>::value)
    return std::isnan(a) ? std::isnan(b) : a == b && std::signbit(a) == std::signbit(b);
  else return a == b;
}
template<class... T, size_t... I>
bool key_equal_fields(const std::tuple<T...>& a, const std::tuple<T...>& b, std::index_sequence<I...>) {
  return (key_equal(std::get<I>(a), std::get<I>(b)) && ...);
}
template<class... T> bool key_equal(const std::tuple<T...>& a, const std::tuple<T...>& b) {
  return key_equal_fields(a, b, std::index_sequence_for<T...>{});
}
inline uint64_t key_mix(uint64_t x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
  return x;
}
template<class T> uint64_t key_hash(const T& a) {
  if constexpr (std::is_floating_point<T>::value) {
    if (std::isnan(a)) return key_mix(0x7ff8000000000000ULL);
    const double d = static_cast<double>(a);
    uint64_t bits;
    std::memcpy(&bits, &d, sizeof bits);
    return key_mix(bits);
  } else if constexpr (std::is_convertible<const T&, std::string_view>::value) {
    // FNV-1a of the bytes, then mixed like a number.
    const std::string_view s(a);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const char c : s) { h ^= static_cast<unsigned char>(c); h *= 0x100000001b3ULL; }
    return key_mix(h ^ static_cast<uint64_t>(s.size()));
  } else {
    return key_mix(static_cast<uint64_t>(a));
  }
}
template<class... T> uint64_t key_hash(const std::tuple<T...>& a) {
  uint64_t h = 0x9e3779b97f4a7c15ULL;
  std::apply([&h](const auto&... x) RK_CPP_INLINE_LAMBDA { ((h = key_mix(h ^ key_hash(x))), ...); }, a);
  return h;
}
"""
    if portable
        return raw"""
#ifndef REACTIVEKERNELS_CPP_TABLE_HPP
#define REACTIVEKERNELS_CPP_TABLE_HPP
#include <cstring>
#include <string_view>
#include <utility>
namespace rk_cpp {
""" * common * raw"""
template<class K, class V> struct dict {
  array<K> keys; array<V> vals; array<unsigned char> used; int64_t count;
};
template<class K, class V> struct has_storage<dict<K, V>> : std::true_type {};
template<class K, class V> bool holds_storage(const dict<K, V>& d, const void* p, size_t bytes, int) {
  return holds(d.keys, p, bytes) || holds(d.vals, p, bytes) || holds(d.used, p, bytes);
}
template<class K, class V> int64_t dict_slot(const dict<K, V>& d, const K& key) {
  const uint64_t mask = static_cast<uint64_t>(d.used.n) - 1;
  uint64_t i = key_hash(key) & mask;
  while (d.used.data[i] && !key_equal(d.keys.data[i], key)) i = (i + 1) & mask;
  return static_cast<int64_t>(i);
}
template<class K, class V> int64_t dict_find(const dict<K, V>& d, const K& key) {
  if (d.used.n == 0) return -1;
  const int64_t i = dict_slot(d, key);
  return d.used.data[i] ? i : -1;
}
// The slot of `key`, made if it is new.
template<class K, class V> int64_t dict_insert(context& ctx, dict<K, V>& d, const K& key) {
  if (RK_CPP_UNLIKELY(ctx.error)) return -1;
  int64_t i = d.used.n == 0 ? -1 : dict_slot(d, key);
  if (i >= 0 && d.used.data[i]) return i;
  if (4 * (d.count + 1) > 3 * d.used.n) {
    if (RK_CPP_UNLIKELY(d.used.n > INT64_MAX / 4)) { ctx.error = 5; return -1; }
    const int64_t n = d.used.n == 0 ? 16 : 2 * d.used.n;
    dict<K, V> larger{filled<K>(ctx, n, K{}), filled<V>(ctx, n, V{}), filled<unsigned char>(ctx, n, 0), d.count};
    if (RK_CPP_UNLIKELY(ctx.error)) return -1;
    for (int64_t j = 0; j < d.used.n; ++j) {
      if (!d.used.data[j]) continue;
      const int64_t k = dict_slot(larger, d.keys.data[j]);
      larger.used.data[k] = 1; larger.keys.data[k] = d.keys.data[j]; larger.vals.data[k] = d.vals.data[j];
    }
    d = larger;
    i = dict_slot(d, key);
  }
  d.used.data[i] = 1; d.keys.data[i] = key; ++d.count;
  return i;
}
template<class K, class V, class U> void dict_set(context& ctx, dict<K, V>& d, const K& key, U value) {
  const int64_t i = dict_insert(ctx, d, key);
  if (i < 0) return;
  d.keys.data[i] = key; d.vals.data[i] = static_cast<V>(value);
}
template<class K, class V, class U> V dict_get_set(context& ctx, dict<K, V>& d, const K& key, U fallback) {
  const bool found = dict_find(d, key) >= 0;
  const int64_t i = dict_insert(ctx, d, key);
  if (i < 0) return V{};
  if (!found) d.vals.data[i] = static_cast<V>(fallback);
  return d.vals.data[i];
}
template<class K, class V> V dict_get(context& ctx, const dict<K, V>& d, const K& key) {
  if (RK_CPP_UNLIKELY(ctx.error)) return V{};
  const int64_t i = dict_find(d, key);
  if (RK_CPP_UNLIKELY(i < 0)) { ctx.error = 3; return V{}; }
  return d.vals.data[i];
}
template<class K, class V> V dict_get_or(const dict<K, V>& d, const K& key, V fallback) {
  const int64_t i = dict_find(d, key);
  return i < 0 ? fallback : d.vals.data[i];
}
template<class K, class V> bool dict_has(const dict<K, V>& d, const K& key) { return dict_find(d, key) >= 0; }
template<class K, class V> int64_t dict_length(const dict<K, V>& d) { return d.count; }
// Distinct keys have no ties in Julia's isless, so the order is Julia's.
template<class K, class V, class Less> array<K> dict_sorted_keys(context& ctx, const dict<K, V>& d, Less less) {
  auto out = filled<K>(ctx, d.count, K{});
  if (RK_CPP_UNLIKELY(ctx.error)) return out;
  int64_t k = 0;
  for (int64_t j = 0; j < d.used.n; ++j) if (d.used.data[j]) out.data[k++] = d.keys.data[j];
  std::sort(out.begin(), out.end(), less);
  return out;
}
template<class K, class V, class Less> array<V> dict_sorted_values(context& ctx, const dict<K, V>& d, Less less) {
  auto out = filled<V>(ctx, d.count, V{});
  if (RK_CPP_UNLIKELY(ctx.error)) return out;
  int64_t k = 0;
  for (int64_t j = 0; j < d.used.n; ++j) if (d.used.data[j]) out.data[k++] = d.vals.data[j];
  std::stable_sort(out.begin(), out.end(), less);
  return out;
}
}
#endif
"""
    end
    raw"""
#ifndef REACTIVEKERNELS_CPP_TABLE_HPP
#define REACTIVEKERNELS_CPP_TABLE_HPP
#include <cstring>
#include <string_view>
#include <utility>
namespace rk_cpp {
""" * common * raw"""
template<class K, class V> struct dict {
  std::vector<K> keys; std::vector<V> vals; std::vector<unsigned char> used; int64_t count = 0;
};
template<class K, class V> int64_t dict_slot(const dict<K, V>& d, const K& key) {
  const uint64_t mask = static_cast<uint64_t>(d.used.size()) - 1;
  uint64_t i = key_hash(key) & mask;
  while (d.used[i] && !key_equal(d.keys[i], key)) i = (i + 1) & mask;
  return static_cast<int64_t>(i);
}
template<class K, class V> int64_t dict_find(const dict<K, V>& d, const K& key) {
  if (d.used.empty()) return -1;
  const int64_t i = dict_slot(d, key);
  return d.used[i] ? i : -1;
}
// The slot of `key`, made if it is new.
template<class K, class V> int64_t dict_insert(dict<K, V>& d, const K& key) {
  int64_t i = d.used.empty() ? -1 : dict_slot(d, key);
  if (i >= 0 && d.used[i]) return i;
  const int64_t slots = static_cast<int64_t>(d.used.size());
  if (4 * (d.count + 1) > 3 * slots) {
    const size_t n = slots == 0 ? 16 : 2 * d.used.size();
    dict<K, V> larger{std::vector<K>(n), std::vector<V>(n), std::vector<unsigned char>(n, 0), d.count};
    for (size_t j = 0; j < d.used.size(); ++j) {
      if (!d.used[j]) continue;
      const int64_t k = dict_slot(larger, d.keys[j]);
      larger.used[k] = 1; larger.keys[k] = d.keys[j]; larger.vals[k] = d.vals[j];
    }
    d = std::move(larger);
    i = dict_slot(d, key);
  }
  d.used[i] = 1; d.keys[i] = key; ++d.count;
  return i;
}
template<class K, class V, class U> void dict_set(dict<K, V>& d, const K& key, U value) {
  const int64_t i = dict_insert(d, key);
  d.keys[i] = key; d.vals[i] = static_cast<V>(value);
}
template<class K, class V, class U> V dict_get_set(dict<K, V>& d, const K& key, U fallback) {
  const bool found = dict_find(d, key) >= 0;
  const int64_t i = dict_insert(d, key);
  if (!found) d.vals[i] = static_cast<V>(fallback);
  return d.vals[i];
}
template<class K, class V> V dict_get(const dict<K, V>& d, const K& key) {
  const int64_t i = dict_find(d, key);
  if (i < 0) throw std::out_of_range("RK key not found");
  return d.vals[i];
}
template<class K, class V> V dict_get_or(const dict<K, V>& d, const K& key, V fallback) {
  const int64_t i = dict_find(d, key);
  return i < 0 ? fallback : d.vals[i];
}
template<class K, class V> bool dict_has(const dict<K, V>& d, const K& key) { return dict_find(d, key) >= 0; }
template<class K, class V> int64_t dict_length(const dict<K, V>& d) { return d.count; }
// Distinct keys have no ties in Julia's isless, so the order is Julia's.
template<class K, class V, class Less> std::vector<K> dict_sorted_keys(const dict<K, V>& d, Less less) {
  std::vector<K> out;
  out.reserve(static_cast<size_t>(d.count));
  for (size_t j = 0; j < d.used.size(); ++j) if (d.used[j]) out.push_back(d.keys[j]);
  std::sort(out.begin(), out.end(), less);
  return out;
}
template<class K, class V, class Less> std::vector<V> dict_sorted_values(const dict<K, V>& d, Less less) {
  std::vector<V> out;
  out.reserve(static_cast<size_t>(d.count));
  for (size_t j = 0; j < d.used.size(); ++j) if (d.used[j]) out.push_back(d.vals[j]);
  std::stable_sort(out.begin(), out.end(), less);
  return out;
}
}
#endif
"""
end

# Whether the callee `ex`, a name, is the function `f`. Resolving a name emits
# no code.
_cpp_callee_is(ctx, ex, f) = (ex isa Symbol || ex isa GlobalRef || ex === f ||
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode) && _cpp_expr(ctx, ex) === f
