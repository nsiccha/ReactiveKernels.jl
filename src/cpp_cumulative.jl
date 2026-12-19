# Base.cumsum of a numerical vector. Floating-point addition follows Julia's
# pairwise prefix accumulation; integer addition widens and wraps as add_sum.
# Each entry is read before it is written, so the sums of an array that nothing
# else holds and nothing reads again replace its entries.
function _cpp_cumsum(ctx, args, kw)
    length(args) == 1 && (isempty(kw) || length(kw) == 1 && first(only(kw)) === :dims) ||
        _cpp_error(ctx, "cumsum expects one vector and an optional dims keyword")
    a = _cpp_value(ctx, only(args))
    a.T <: AbstractMatrix && eltype(a.T) in _CPP_SCALAR_TYPES && return _cpp_cumsum_matrix(ctx, a, kw)
    a.T <: AbstractVector && eltype(a.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "cumsum of ", a.T, " is not translated yet; of a numerical vector or matrix is")
    d = isempty(kw) ? _cpp_literal(ctx, Int64(1)) : last(only(kw))
    d isa _CppValue && d.T <: Integer || _cpp_error(ctx, "cumsum dims must be an integer")
    T = Base.promote_op(Base.add_sum, eltype(a.T), eltype(a.T))
    type = _cpp_array_element(ctx, T)
    push!(ctx.features, :cumulative)
    child = _cpp_subcontext(ctx)
    input, dim, n, out = (_cpp_name!(ctx, s) for s in
        (:cumsum_input, :cumsum_dim, :cumsum_length, :cumsum_output))
    in_place = a.T === Vector{T} && a.owned === true &&
        (a.code in ctx.ownership.temporaries || _cpp_holds_alone(ctx, a))
    if in_place
        moved = a.code in ctx.ownership.temporaries ? "std::move($(a.code))" : a.code
        _cpp_line!(child, "auto $out = $moved;")
        _cpp_end_expiry!(ctx, a)
        input = out
    else
        _cpp_line!(child, "const auto& $input = $(a.code);")
    end
    _cpp_line!(child, "const auto $dim = $(d.code);")
    _cpp_guard!(child, "$dim < 1", 1, "std::invalid_argument(\"RK cumsum dimension\")")
    if !in_place
        _cpp_line!(child, "const int64_t $n = rk_cpp::length($input);")
        # `cumsum_into` writes each of its entries.
        _cpp_line!(child, "auto $out = rk_cpp::uninitialized<$type>($n);")
    end
    context = _cpp_is_portable(ctx) ? "rk_context, " : ""
    _cpp_line!(child, "rk_cpp::cumsum_into($context$out, $input, $dim == 1);")
    _cpp_line!(child, "return $out;")
    code = _cpp_wrap(ctx, child.lines, Vector{T})
    push!(ctx.ownership.fresh, code)
    _CppValue(code, Vector{T}, true)
end

# A portable `cumsum` of a numerical vector that a lazy `vcat` operand's
# broadcast reads directly (`_cpp_deferrable!`), or `nothing`. Its result is
# a name of the input's length with no storage yet: `_cpp_give_deferred!`
# gives it storage once the broadcast's destination exists, in the operand's
# part of `vcat`'s block, and `cumsum_into` writes its entries there before
# the loop reads each one where it later stores. Nothing
# observable runs in between: Julia's sums run first, then the operands'
# reads. An input that only its name holds is written over (`_cpp_cumsum`).
function _cpp_cumsum_deferred(ctx, args)
    length(args) == 1 || return nothing
    # A step vector's sums run in its reader's loop (`cpp_steps.jl`).
    only(args) isa _CppLazyArray && return _CppRunningSum(only(args))
    a = _cpp_value(ctx, only(args))
    a.T <: AbstractVector && eltype(a.T) in _CPP_SCALAR_TYPES || return nothing
    T = Base.promote_op(Base.add_sum, eltype(a.T), eltype(a.T))
    a.T === Vector{T} && a.owned === true &&
        (a.code in ctx.ownership.temporaries || _cpp_holds_alone(ctx, a)) && return nothing
    type = _cpp_array_element(ctx, T)
    push!(ctx.features, :cumulative)
    name = _cpp_name!(ctx, :cumsum_output)
    _cpp_line!(ctx, "rk_cpp::array<$type> $name{nullptr, rk_cpp::length($(a.code))};")
    ctx.ownership.deferred[name] = (; name, input = a.code, type)
    _CppValue(name, Vector{T}, false)
end
# Storage for each deferred `cumsum` result among a broadcast's `arrays`, and
# its sums. The first takes the end of the loop's part of `block`, the
# `extent` entries after `before`: the axis check leaves the sum the loop's
# length or 1 wherever the loop runs, and a sum of 1 entry, which the loop
# reads at every index, is then the last, which the loop stores only after
# that read. Where the loop does not run, nothing reads the sum. A sum of
# another element type than the block's `element` (`cumsum` of `Float32` or
# integer entries under a `Float64` `vcat`), and any other deferred sum, has an
# array of its own. Their records end here.
function _cpp_give_deferred!(ctx, arrays, extent, block = nothing, before = nothing,
                             element = nothing)
    records = unique([ctx.ownership.deferred[a.code] for a in arrays
                      if a isa _CppValue && haskey(ctx.ownership.deferred, a.code)])
    for record in records
        name, type = record.name, record.type
        if block !== nothing && type == element
            _cpp_line!(ctx, "if ($extent > 0) {")
            _cpp_line!(ctx, "$name = rk_cpp::array<$type>{$block.data + $before + ($extent - $name.n), $name.n};")
            _cpp_line!(ctx, "rk_cpp::cumsum_into(rk_context, $name, $(record.input), true);")
            _cpp_line!(ctx, "}")
            block = nothing
        else
            _cpp_line!(ctx, "$name = rk_cpp::uninitialized<$type>($name.n);")
            _cpp_line!(ctx, "rk_cpp::cumsum_into(rk_context, $name, $(record.input), true);")
        end
        filter!(kv -> kv.second !== record, ctx.ownership.deferred)
    end
end

# `cumsum(A; dims = d)` of a numerical matrix. Julia's `_accumulate!` adds the
# entries of each column (`d = 1`) or row (`d = 2`) one after another, not
# pairwise as for a vector, and copies `A` for a larger `d`. Its first entry is
# converted to the sum's type, as `reduce_first` converts it, and integers wrap.
function _cpp_cumsum_matrix(ctx, a, kw)
    isempty(kw) && _cpp_error(ctx, "cumsum of a matrix requires `dims`, as Julia's does")
    d = last(only(kw))
    d isa _CppValue && d.T <: Integer || _cpp_error(ctx, "cumsum dims must be an integer")
    T = Base.promote_op(Base.add_sum, eltype(a.T), eltype(a.T))
    type = _cpp_array_element(ctx, T)
    push!(ctx.features, :matrix)
    child = _cpp_subcontext(ctx)
    input, dim, rows, cols, out, i, j, entry = (_cpp_name!(ctx, s) for s in
        (:cumsum_input, :cumsum_dim, :cumsum_rows, :cumsum_cols, :cumsum_output, :cumsum_row,
         :cumsum_column, :cumsum_entry))
    _cpp_line!(child, "const auto& $input = $(a.code);")
    _cpp_line!(child, "const int64_t $dim = $(d.code);")
    _cpp_guard!(child, "$dim < 1", 1, "std::invalid_argument(\"RK cumsum dimension\")")
    source = _CppValue(input, a.T)
    _cpp_line!(child, "const int64_t $rows = $(_cpp_array_extent(source, 1));")
    _cpp_line!(child, "const int64_t $cols = $(_cpp_array_extent(source, 2));")
    _cpp_line!(child, "auto $out = rk_cpp::filled_matrix<$type>($rows, $cols, $type{});")
    # Columns outermost, so a row's previous entry is written before it is read.
    _cpp_line!(child, "for (int64_t $j = 1; $j <= $cols; ++$j) {")
    _cpp_line!(child, "for (int64_t $i = 1; $i <= $rows; ++$i) {")
    _cpp_line!(child, "const $type $entry = static_cast<$type>($(_cpp_broadcast_read(source, (i, j)).code));")
    previous = "rk_cpp::at($out, $dim == 1 ? $i - 1 : $i, $dim == 1 ? $j : $j - 1)"
    sum = T <: Integer ? "rk_cpp::add<$type>($previous, $entry)" : "$previous + $entry"
    _cpp_store!(child, out, "$i, $j", "(($dim == 1 && $i > 1) || ($dim == 2 && $j > 1)) ? $sum : $entry")
    _cpp_line!(child, "}")
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    code = _cpp_wrap(ctx, child.lines, Matrix{T})
    push!(ctx.ownership.fresh, code)
    _CppValue(code, Matrix{T}, true)
end

# The notice of the adapted accumulation, retained by the maintainer C exporter.
_cpp_cumulative_notice() = raw"""
/* RK_CPP_THIRD_PARTY_NOTICE
The pairwise prefix accumulation adapts Julia's base/accumulate.jl.

MIT License
Copyright (c) 2009-2023: Jeff Bezanson, Stefan Karpinski, Viral B. Shah,
and other contributors: https://github.com/JuliaLang/julia/contributors

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/
"""

# One accumulation serves both runtimes. The exception runtime's accessors throw
# at a position out of range. The portable runtime checks once that `out` has
# an entry for each of `x`'s; its loops then read and write in range
# (`in_range_get`), so they carry no error state, which a derivative would
# otherwise store for each entry.
#
# The pairwise recursion past 128 entries is a call the compiler cannot inline.
# It has internal linkage, and in the portable runtime it takes no context and
# takes `out` and `x` by value, so the compiler can see that it reads `x` and
# writes `out`'s entries and nothing else. As an opaque call that may capture
# the context, it made Enzyme grow a cache on every gradient call for a later
# loop over the result whose trip count it could no longer bound, even where
# the recursion never runs (a step vector's fallback, `cpp_steps.jl`).
const _CPP_CUMSUM_BLOCK_SIZE = 128

function _cpp_cumulative_runtime(portable::Bool)
    context = portable ? "ctx, " : ""
    output = portable ? "context& ctx, const array<T>& out" : "std::vector<T>& out"
    block = portable ? "array<T> out, X x" : "std::vector<T>& out, const X& x"
    failed = portable ? "  if (RK_CPP_UNLIKELY(ctx.error)) return;\n" : ""
    sized = portable ? "  if (RK_CPP_UNLIKELY(out.n < n)) { ctx.error = 3; return; }\n" : ""
    read(i) = portable ? "in_range_get(x, $i)" : "at(x, $i)"
    write(i, value) = portable ? "in_range_store(out, $i, $value);" : "at(out, $i) = $value;"
    _cpp_cumulative_notice() * """
#ifndef REACTIVEKERNELS_CPP_CUMULATIVE_HPP
#define REACTIVEKERNELS_CPP_CUMULATIVE_HPP
namespace rk_cpp {
template<class T, class X>
static T cumsum_pairwise($block, T prefix, int64_t first, int64_t count) {
  if (count < $_CPP_CUMSUM_BLOCK_SIZE) {
    T partial = static_cast<T>($(read("first")));
    $(write("first", "prefix + partial"))
    for (int64_t i = first + 1; i < first + count; ++i) {
      partial += static_cast<T>($(read("i")));
      $(write("i", "prefix + partial"))
    }
    return partial;
  }
  const int64_t half = count >> 1;
  T left = cumsum_pairwise(out, x, prefix, first, half);
  T right = cumsum_pairwise(out, x, prefix + left, first + half, count - half);
  return left + right;
}
// A vector of up to $_CPP_CUMSUM_BLOCK_SIZE entries is one block of the pairwise sum. Its loop
// stands outside the recursion, whose derivative keeps each call's values in
// storage of its own.
template<class T, class X>
RK_CPP_ALWAYS_INLINE void cumsum_into($output, const X& x, bool accumulate) {
$failed  const int64_t n = length($(context)x);
$sized  if (!accumulate) {
    for (int64_t i = 1; i <= n; ++i) $(write("i", "static_cast<T>($(read("i")))"))
    return;
  }
  if (n == 0) return;
  T value = static_cast<T>($(read("1")));
  $(write("1", "value"))
  if constexpr (std::is_floating_point<T>::value) {
    if (n > $_CPP_CUMSUM_BLOCK_SIZE) {
      cumsum_pairwise(out, x, value, int64_t(2), n - 1);
    } else if (n > 1) {
      T partial = static_cast<T>($(read("2")));
      $(write("2", "value + partial"))
      for (int64_t i = 3; i <= n; ++i) {
        partial += static_cast<T>($(read("i")));
        $(write("i", "value + partial"))
      }
    }
  } else {
    for (int64_t i = 2; i <= n; ++i) {
      value = add<T>(value, static_cast<T>($(read("i"))));
      $(write("i", "value"))
    }
  }
}
}
#endif
"""
end
