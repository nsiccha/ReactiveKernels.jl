# Base.cumsum of a numerical vector. Floating-point addition follows Julia's
# pairwise prefix accumulation; integer addition widens and wraps as add_sum.
function _cpp_cumsum(ctx, args, kw)
    length(args) == 1 && (isempty(kw) || length(kw) == 1 && first(only(kw)) === :dims) ||
        _cpp_error(ctx, "cumsum expects one vector and an optional dims keyword")
    a = _cpp_value(ctx, only(args))
    _cpp_is_portable(ctx) && a.T <: AbstractVector && eltype(a.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "cumsum is translated for portable numerical vectors")
    d = isempty(kw) ? _cpp_literal(ctx, Int64(1)) : last(only(kw))
    d isa _CppValue && d.T <: Integer || _cpp_error(ctx, "cumsum dims must be an integer")
    T = Base.promote_op(Base.add_sum, eltype(a.T), eltype(a.T))
    type = _cpp_array_element(ctx, T)
    push!(ctx.features, :cumulative)
    child = _cpp_subcontext(ctx)
    input, dim, n, out = (_cpp_name!(ctx, s) for s in
        (:cumsum_input, :cumsum_dim, :cumsum_length, :cumsum_output))
    _cpp_line!(child, "const auto& $input = $(a.code);")
    _cpp_line!(child, "const auto $dim = $(d.code);")
    _cpp_guard!(child, "$dim < 1", 1, "")
    _cpp_line!(child, "const int64_t $n = rk_cpp::length($input);")
    _cpp_line!(child, "auto $out = rk_cpp::filled<$type>($n, $type{});")
    _cpp_line!(child, "rk_cpp::cumsum_into(rk_context, $out, $input, $dim == 1);")
    _cpp_line!(child, "return $out;")
    code = _cpp_wrap(ctx, child.lines, Vector{T})
    push!(ctx.ownership.fresh, code)
    _CppValue(code, Vector{T}, true)
end

_cpp_cumulative_runtime() = raw"""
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
#ifndef REACTIVEKERNELS_CPP_CUMULATIVE_HPP
#define REACTIVEKERNELS_CPP_CUMULATIVE_HPP
namespace rk_cpp {
template<class T, class X>
T cumsum_pairwise(context& ctx, const array<T>& out, const X& x,
                  T prefix, int64_t first, int64_t count) {
  if (count < 128) {
    T partial = static_cast<T>(get(ctx, x, first));
    store(ctx, out, first, prefix + partial);
    for (int64_t i = first + 1; i < first + count; ++i) {
      partial += static_cast<T>(get(ctx, x, i));
      store(ctx, out, i, prefix + partial);
    }
    return partial;
  }
  const int64_t half = count >> 1;
  T left = cumsum_pairwise(ctx, out, x, prefix, first, half);
  T right = cumsum_pairwise(ctx, out, x, prefix + left, first + half, count - half);
  return left + right;
}
template<class T, class X>
void cumsum_into(context& ctx, const array<T>& out, const X& x, bool accumulate) {
  if (ctx.error) return;
  const int64_t n = length(ctx, x);
  if (!accumulate) {
    for (int64_t i = 1; i <= n; ++i) store(ctx, out, i, static_cast<T>(get(ctx, x, i)));
    return;
  }
  if (n == 0) return;
  T value = static_cast<T>(get(ctx, x, 1));
  store(ctx, out, 1, value);
  if constexpr (std::is_floating_point<T>::value) {
    if (n > 1) cumsum_pairwise(ctx, out, x, value, int64_t(2), n - 1);
  } else {
    for (int64_t i = 2; i <= n; ++i) {
      value = add<T>(value, static_cast<T>(get(ctx, x, i)));
      store(ctx, out, i, value);
    }
  }
}
}
#endif
"""
