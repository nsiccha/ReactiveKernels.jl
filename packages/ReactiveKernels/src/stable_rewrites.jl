# Stable algebraic rewrites of a lowered program (snag `rk-stable-algebr-e6eb8f42`;
# user decision `ReactiveKernels:snag.rk-stable-algebr-e6eb8f42/decisions/2026-11-08T04-13-58-283-17d8927`,
# option 1: on in every preparation, `simplify = false` opts out).
#
# A composition such as `log(exp(u))` is `u` only while `exp(u)` is
# representable (-745 < u < 709): outside, the value is `-Inf` or `Inf`, and
# the ordinary reverse `(1 / exp(u)) * exp(u)` is `0 * Inf = NaN` even where the
# density downstream stays finite. A positive parameter enters a model as
# `exp(u)` (RKPPL's positive transform, BRM's exp link) and is read back on the
# log scale (a law's `log(scale)`, an author's `-log(rate)`), so this is the
# natural spelling of many models. This pass computes such a composition in its
# stable form before the program is compiled; Enzyme then differentiates the
# stable form with its ordinary reverse mode. No derivative is authored.
#
# Admission rule. A rewrite of a subexpression `E` into `E'` is admitted only if
# - `E'` equals `E` as a real function wherever `E` is defined;
# - wherever `E`'s floating-point value is finite, `E'` agrees with it, and with
#   its ordinary-reverse derivative, to within `E`'s own rounding;
# - `E'` may be finite where `E` overflows, underflows or forms `0 * Inf`;
# - `E'` raises every error `E` raises (`exp(log(x))` is `x` only where `x` is
#   proven non-negative by its producer);
# - no lazy branch is evaluated eagerly and no guard moves: a rewrite reads only
#   values its site already reads or that a dominating statement computed.
#
# How. The pass walks the generated body (`_prepare_plan_body`'s AST, plate
# loops still inline; `_prepare`'s otherwise). It recognises a call by the
# *resolved identity* of its callee, never by a name: a `GlobalRef` or a
# qualified or bare name bound to a constant, a recipe's inlined source (`let`
# over its arguments), a call through the callables table read from its
# recipe's source or raw function (a law's hoisted `log(scale)`), and a call
# of one leaf arm of a cell's lazy branch read from that arm's expression
# (`observed ? log(p) : log1p(-p)`, rewritten arm by arm). An argument that is a name
# reads that name's definition when the name is assigned once and the
# definition dominates the site (the same or an enclosing block, earlier).
# The rewritten call then reads the definition's operands at the site: names
# it can read, a name the program assigns more than once as long as no
# statement between them assigns or mutates it (a plate output's buffer and
# its narrowed array, `_rw_drop_stale!`), and sums, differences and products
# of those and of gathers from them (an inline linear predictor such as
# `a .+ g[pos]`, computed again there). A write in place that another name for
# the array may see ends every definition made before it but those of numbers
# (`stable_writes.jl`).
# A matched composition becomes a call of one of the `_rk_*_of` helpers below,
# whose methods decide by dispatch: the stable form for `Real` operands, the
# literal composition for every other type (a matrix exponential, a custom
# number). Reading through an index also needs evidence that the two arrays
# index alike (`_rw_log_index`). A statement of a pure inner call that nothing
# reads any more is removed: kept, its reverse could still form `0 * Inf`.
# Dotted calls (`log.(exp.(u))`) are rewritten elementwise.
#
# Scope. This covers the programs `prepare` and `prepare_nonallocating` compile
# (and so `prepare_ad`, the RKPPL queries and samplers), inside plate cells
# included; the batched lowering of `plate(spec; batched)` and the position
# drivers of `vectorize`, where a value hoisted out of the loop stays computed
# once (`hoisted`, `_replicated_part_ast`); each recipe of a compiled reactive
# state (`stateful.jl`), whose values are slots a rewrite never reads past;
# and `jax_source` and `cpp_source`, which rewrite each recipe they translate
# with the same rule catalogue, reading the definitions of its producers
# (`stable_recipes.jl`). Opaque native functions are never visible to it.
#
# Kernels of a log-magnitude (snag `measured-the-rem-97a93f3f`). A positive
# parameter's prior evaluates a law's standardized log kernel at `exp(u)`: a
# half-Student or half-Cauchy prior on a scale computes `exp(u)`, divides,
# squares and takes logarithms of what `u` already is. A function whose value
# depends on its last argument only through `log|z|` declares that form
# (`_rk_log_abs_form`); the pass then computes `f(args..., exp(x))` and
# `f(args..., (exp(x) - c) / s)` with `c == 0` from `x` directly. In a plate
# cell the declared parameter-only part (`log(nu)`, the scale's logarithm) runs
# once before the cells (`_rw_loop_part`), as a shared reciprocal does; a call
# the program repeats whose part cannot run once keeps the literal, which is
# cheaper there. A cell reads a value a lazy cell array computes as `f(y[i])`
# through that array (`_rw_read_view`); a materialized array is computed either
# way, so its reads stay.

# --- the setting -------------------------------------------------------------

# `simplify` (`_simplify`, `_with_simplify` and the project preference) is
# defined in `simplify_setting.jl`: the summed-plate pass reads it too, inside
# lowerings that run while this module loads.

# --- the stable forms --------------------------------------------------------
#
# Each helper takes the inner callable as its first argument and computes the
# composition as written unless its operands select a stable method. The
# fallbacks spell exactly the authored composition, so a type without a stable
# method (a matrix, an interval, a custom number) runs the literal program.

const _RwExp = Union{typeof(exp),typeof(_native_exp),typeof(_native_scalar_exp),
    typeof(_plate_invariant_exp)}
const _RwNonNegative = Union{_RwExp,typeof(abs),typeof(abs2),
                             typeof(LogExpFunctions.logistic)}

# The float type the authored arithmetic over these operands produces. For the exponent of
# `exp(x)` and `logistic(x)` the operand is `float(x)`: `exp(2)` is a `Float64` before it meets
# a literal `1f0`.
_rw_float(xs...) = float(promote_type(map(typeof, xs)...))

# The inner callable of a dotted helper call, `_rk_log_of.(exp, x)`. Base
# broadcasts a function as a mutable `RefValue`, which a consumer that is not
# inlined, such as a non-allocating step's `apply!!`, allocates on every call;
# this immutable `Ref` is the same zero-dimensional operand.
struct _RwFn{F} <: Ref{F}
    f::F
end
Base.getindex(x::_RwFn) = x.f
# A dotted helper call passes its inner callable through `_RwFn{F}` so its
# scalar argument type is `F`; `_cell_broadcast_composable` checks the helper's
# concrete effects (or the total built-in real methods below whose bodies call
# `log1pexp`/`loglogistic`/`log1mlogistic`/`expm1`).
_cell_broadcast_ref_eltype(::Type{_RwFn{F}}) where {F} = F
_cell_array_plain_operand(::_RwFn) = true

# `log(f(x))`.
@_record_source @inline _rk_log_of(f::F, x) where {F} = log(f(x))
@_record_source @inline _rk_log_of(::_RwExp, x::Real) = float(x)
@_record_source @inline _rk_log_of(::typeof(LogExpFunctions.logistic), x::Real) =
    LogExpFunctions.loglogistic(x)

# A dotted logistic may return another function, or the same function on
# different operands. The outer log can have its own method too. Ask both
# before fusing and read the operand from the call they actually returned.
# The style of an array type, such as a static array's, does not change the entries.
const _RwUnaryStyle = Union{Broadcast.DefaultArrayStyle,Broadcast.Style{Tuple}}
@inline _rw_default_unary(bc, f) = false
@inline _rw_default_unary(bc::Broadcast.Broadcasted{S,Nothing}, f) where {S<:Broadcast.BroadcastStyle} =
    bc.f === f && length(bc.args) == 1
@inline function _native_broadcasted(helper::typeof(_rk_log_of),
                                    f::_RwFn{typeof(LogExpFunctions.logistic)}, x)
    outer = Base.broadcasted(log, Base.broadcasted(f[], x))
    _rw_default_unary(outer, log) || return outer
    inner = only(outer.args)
    _rw_default_unary(inner, f[]) || return outer
    Broadcast.Broadcasted(outer.style, helper, (f, only(inner.args)), nothing)
end

# After p = logistic.(x), log sees the materialized p. A method for the
# lazy logistic belongs only to a nested call. Ordinary inputs still use
# x directly, even where p has underflowed to zero.
struct _RwStoredLogistic{X,P}
    x::X
    p::P
end
# Stable evaluation is useful even for a range whose materialization
# was kept. The check for dropping that materialization is stricter.
@inline _rw_log_input(x) = _rw_plain_entries(x)
@inline _rw_log_input(::Union{BitArray,Base.OneTo{<:Base.BitInteger},
    UnitRange{<:_NativeBroadcastReal},StepRange{<:_NativeBroadcastReal,<:_NativeBroadcastReal},
    Base.StepRangeLen{<:_NativeBroadcastReal},LinRange{<:_NativeBroadcastReal}}) = true
@inline _rw_log_input(x::Union{Transpose,Adjoint}) = _rw_log_input(parent(x))
# `x[I]`, which `prepare_nonallocating` reads through `I` where it is used.
@inline _rw_log_input(g::Union{_IndexGather,_GatheredRows}) = _rw_log_input(g.x)
# A vector that a plate's cell names, as `eta = a .+ s .* x`. It reads Julia's own arrays only.
@inline _rw_log_input(::_CellArray) = true
@inline _rw_log_input(x::Union{Base.ReshapedArray,PermutedDimsArray}) = _rw_log_input(parent(x))
# The operands of a sum or product have fixed positions in the call,
# as in _native_broadcast_operands. Only their types matter here.
@inline @generated function _rw_log_arguments(args::Tuple)
    foldr((i, rest) -> :(_rw_log_input(getfield(args, $i)) && $rest),
          1:fieldcount(args); init=true)
end
# Even a product of ordinary numbers can have its own broadcast style.
# Its logistic constructor may have returned a different operation.
@inline _rw_log_input(::Broadcast.Broadcasted) = false
@inline _rw_log_input(b::Broadcast.Broadcasted{S,Nothing}) where {S<:_RwUnaryStyle} = _rw_log_call(b)
@inline function _rw_log_call(b)
    a = b.args
    valid = b.f === (+) || b.f === (*) || b.f === _native_mul ||
            length(a) == 1 && _rw_never_throws(b.f, a[1]) ||
            length(a) == 2 && _rw_never_throws(b.f, a[1], a[2])
    valid && _rw_log_arguments(a)
end
@inline function _native_broadcasted(helper::typeof(_rk_log_of),
                                    f::_RwFn{typeof(LogExpFunctions.logistic)}, a::_RwStoredLogistic)
    _rw_log_input(a.x) ? Base.broadcasted(helper, f, a.x) : Base.broadcasted(log, a.p)
end

# `log(c * f(x))` with `c` a literal one: RKPPL's `Float64` port of a law's
# argument (`_float64_port`, `1.0 * s` for `s = exp(a)`), which converts the
# value without changing it. The stable methods convert as the product would.
@_record_source @inline _rk_log_unit_of(c, f::F, x) where {F} = log(c * f(x))
@_record_source @inline _rk_log_unit_of(c::Real, ::_RwExp, x::Real) = convert(_rw_float(c, float(x)), x)
@_record_source @inline _rk_log_unit_of(c::Real, ::typeof(LogExpFunctions.logistic), x::Real) =
    convert(_rw_float(c, float(x)), LogExpFunctions.loglogistic(x))

# `log1p(f(x))`.
@_record_source @inline _rk_log1p_of(f::F, x) where {F} = log1p(f(x))
@_record_source @inline _rk_log1p_of(::_RwExp, x::Real) = LogExpFunctions.log1pexp(float(x))

# `log1p(-f(x))`.
@_record_source @inline _rk_log1p_neg_of(f::F, x) where {F} = log1p(-f(x))
@_record_source @inline _rk_log1p_neg_of(::typeof(LogExpFunctions.logistic), x::Real) =
    LogExpFunctions.log1mlogistic(x)
@_record_source @inline _rk_log1p_neg_of(::_RwExp, x::Real) = LogExpFunctions.log1mexp(float(x))

# `log(c - f(x))` with `c` a literal one.
@_record_source @inline _rk_log_one_minus_of(c, f::F, x) where {F} = log(c - f(x))
@_record_source @inline _rk_log_one_minus_of(c::Real, ::typeof(LogExpFunctions.logistic), x::Real) =
    convert(_rw_float(c, float(x)), LogExpFunctions.log1mlogistic(x))
@_record_source @inline _rk_log_one_minus_of(c::Real, ::_RwExp, x::Real) =
    LogExpFunctions.log1mexp(convert(_rw_float(c, float(x)), x))

# `c - f(x)` with `c` a literal one: the complement of a probability (the second
# shape of a mean-precision Beta, `(1 - logistic(eta)) * kappa`) and of an
# exponential (the cloglog link's `1 - exp(-exp(eta))`). `1 - logistic(x)` is
# `logistic(-x)`, in the one exponential that cannot overflow: LogExpFunctions'
# `logistic` computes `exp(x)` before it branches, so under an Enzyme release
# without its rule its ordinary reverse is `0 * Inf = NaN` above x = 709
# (`reactivekernels-use` §7ac), where this form's derivative stays finite.
# `exp(-log1pexp(x))` says the same, 3.6 times slower and with 13 times the
# rounding error.
@_record_source @inline _rk_one_minus_of(c, f::F, x) where {F} = c - f(x)
@_record_source @inline _rk_one_minus_of(c::Real, ::typeof(LogExpFunctions.logistic), x::Real) =
    _rk_logistic_complement(convert(_rw_float(c, float(x)), x))
@_record_source @inline function _rk_logistic_complement(x)
    upper = x >= 0
    odds = exp(ifelse(upper, -x, x))
    ifelse(upper, odds, one(odds)) / (one(odds) + odds)
end
@_record_source @inline _rk_one_minus_of(c::Real, ::_RwExp, x::Real) =
    -expm1(convert(_rw_float(c, float(x)), x))

# `log(c + y)` with `c` a literal one.
@_record_source @inline _rk_log_one_plus(c, y) = log(c + y)
@_record_source @inline _rk_log_one_plus(c::Real, y::Real) = log1p(convert(_rw_float(c, y), y))

# `log(c + f(x))` with `c` a literal one.
@_record_source @inline _rk_log_one_plus_of(c, f::F, x) where {F} = log(c + f(x))
@_record_source @inline _rk_log_one_plus_of(c::Real, ::_RwExp, x::Real) =
    LogExpFunctions.log1pexp(convert(_rw_float(c, float(x)), x))

# `log(f(a) + g(b))`. The stable form is `_tie_exact_logaddexp`, whose
# derivative at a tie is the literal one, (1/2, 1/2).
@_record_source @inline _rk_log_add_of(f::F, a, g::G, b) where {F,G} = log(f(a) + g(b))
@_record_source @inline function _rk_log_add_of(::_RwExp, a::Real, ::_RwExp, b::Real)
    T = _rw_float(float(a), float(b))
    _tie_exact_logaddexp(convert(T, a), convert(T, b))
end

# `log(sum(f.(x)))`, the broadcast materialized as the native lowering does.
@_record_source @inline _rk_log_sum_of(f::F, x) where {F} =
    log(sum(_native_broadcast_materialize(_native_broadcasted(f, x))))
@_record_source @inline _rk_log_sum_of(::_RwExp, x::AbstractArray{<:Real}) = _rk_logsumexp(x)

# The log-sum-exp of the entries of `x`, shifted by their maximum. Its value is
# `log(sum(exp.(x)))` to within rounding, `-Inf` for no entries and the
# maximum when that is not finite, as the literal gives. Its derivative is the
# softmax whichever entry `maximum` returns at a tie: the shift's two terms
# cancel exactly.
function _rk_logsumexp(x::AbstractArray{<:Real})
    T = float(eltype(x))
    isempty(x) && return T(-Inf)
    m = convert(T, maximum(x))
    isfinite(m) || return m
    s = zero(T)
    @inbounds for v in x
        s += exp(v - m)
    end
    m + log(s)
end

# `logit(f(x))`.
@_record_source @inline _rk_logit_of(f::F, x) where {F} = LogExpFunctions.logit(f(x))
@_record_source @inline _rk_logit_of(::typeof(LogExpFunctions.logistic), x::Real) = float(x)

# `log(p) - log1p(-p)` with `p = f(x)`.
@_record_source @inline _rk_log_odds_of(f::F, x) where {F} = (p = f(x); log(p) - log1p(-p))
@_record_source @inline _rk_log_odds_of(::typeof(LogExpFunctions.logistic), x::Real) = float(x)

# `exp(log(p))` where `p`'s producer is `f`: `p` itself when `f` gives a
# non-negative value.
@_record_source @inline _rk_exp_log_of(::F, p) where {F} = exp(log(p))
@_record_source @inline _rk_exp_log_of(::_RwNonNegative, p::Real) = float(p)

# `f(x) - c` with `c` a literal one.
@_record_source @inline _rk_minus_one_of(f::F, x, c) where {F} = f(x) - c
@_record_source @inline _rk_minus_one_of(::_RwExp, x::Real, c::Real) = expm1(convert(_rw_float(c, float(x)), x))

# `inv(f(x))`.
@_record_source @inline _rk_inv_of(f::F, x) where {F} = inv(f(x))
@_record_source @inline _rk_inv_of(::_RwExp, x::Real) = exp(-float(x))

# Factoring a summed plate turns `y / s` into a shared `inv(s)`. For
# `s = 1.0 * exp(x)`, differentiating that reciprocal literally can overflow
# before the chain rule multiplies by exp(x). Keep the unit's promotion and,
# for operands without a stable method, the order of the original product.
@_record_source @inline _rk_inv_of(f::F, x, c, unit_first::Bool) where {F} =
    inv(unit_first ? c * f(x) : f(x) * c)
# exp(::Int) gives a Float64 even for a Float32 unit.
@_record_source @inline _rk_inv_of(::_RwExp, x::Real, c::Real, unit_first::Bool) =
    exp(-convert(_rw_float(c, float(x)), x))

# `y * exp(t)` with the exponential applied as two equal factors. `exp(t)`
# alone overflows from t = 709.78 on (Float64), where `exp(-t)` is still a
# nonzero subnormal down to t = 745: the one product then gives `0 * Inf`, NaN,
# for a zero `y` whose written quotient `y / exp(-t)` is 0, and Inf for a small
# `y` whose quotient is finite. Each factor here is finite up to t = 1419, so
# the result is the quotient wherever that is finite, and reverse mode never
# multiplies an infinite partial by a zero adjoint. Choosing between the two
# forms in each cell (`ifelse` on `t`) cost a plate with one scale per cell 30%
# of its value's time.
@_record_source @inline function _rk_times_exp(y::Real, t::Real)
    half = exp(t / 2)
    y * half * half
end

# `y / f(x)`.
@_record_source @inline _rk_div_by_of(y, f::F, x) where {F} = y / f(x)
@_record_source @inline _rk_div_by_of(y::Real, ::_RwExp, x::Real) = _rk_times_exp(y, -float(x))

# The same denominator behind a literal unit product (a declared Float64
# port). Keep the product's promotion, and the literal operation for other
# types, as `_rk_log_unit_of` does.
@_record_source @inline _rk_div_by_unit_of(y, c, f::F, x) where {F} = y / (c * f(x))
@_record_source @inline _rk_div_by_unit_of(y::Real, c::Real, ::_RwExp, x::Real) =
    _rk_times_exp(y, -convert(_rw_float(c, float(x)), x)) / c

# The numbers whose exponential is a built-in float's: `exp(2)` is `exp(2.0)`.
const _RwPlainNumber = Union{Base.IEEEFloat,Base.BitInteger}
# The parameter-only part of a rewritten division can run before a loop.
# Only built-in floats and integers have a pure, total reciprocal exponential: the generic
# method does no work, so a matrix or a user number keeps the original helper
# at its original call site (including its exceptions and dispatch).
# The lowering keeps this work inside the nonempty-plate guard. A cell reads
# the reciprocal only in the copy of its plate where that is finite
# (`_rk_div_by_finite_scale`, `_rk_div_by_unit_scale`, below): a zero times an
# overflowed one is NaN, in a cell's value, and in reverse mode for an arm no
# cell takes (a lazy denominator's, or a law's guard on its parameters).
@_record_source @inline _rk_div_by_scale(f, x) = nothing
@_record_source @inline _rk_div_by_scale(f::_RwExp, x::_RwPlainNumber) = _rk_inv_of(f, x)
@_record_source @inline _rk_div_by_of(y, f, x, scale) = _rk_div_by_of(y, f, x)
@_record_source @inline _rk_div_by_of(y::Real, ::_RwExp, x::_RwPlainNumber,
                                    scale::Base.IEEEFloat) = y * scale

# A dotted division by one number's exponential (`y ./ exp(x)`) takes the two
# equal factors of `_rk_times_exp` once for all entries. Each entry multiplies
# by them as it would by its own, so its value is the same, and no copy of the
# broadcast is needed for an overflowed reciprocal. Built-in numbers only: for
# any other `x` the part is `nothing` and the helper runs as it does without it.
@_record_source @inline _rk_half_scale(f, x) = nothing
@_record_source @inline _rk_half_scale(::_RwExp, x::_RwPlainNumber) = exp(-float(x) / 2)
@_record_source @inline _rk_div_by_half_of(y, f, x, half) = _rk_div_by_of(y, f, x)
@_record_source @inline _rk_div_by_half_of(y::Real, ::_RwExp, x::_RwPlainNumber,
                                         half::Base.IEEEFloat) = y * half * half
@_record_source @inline _rk_unit_half_scale(c, f, x) = nothing
@_record_source @inline _rk_unit_half_scale(c::Real, ::_RwExp, x::_RwPlainNumber) =
    exp(-convert(_rw_float(c, float(x)), x) / 2)
@_record_source @inline _rk_div_by_unit_half_of(y, c, f, x, half) = _rk_div_by_unit_of(y, c, f, x)
@_record_source @inline _rk_div_by_unit_half_of(y::Real, c::Real, ::_RwExp, x::_RwPlainNumber,
                                              half::Base.IEEEFloat) = y * half * half / c
# The same factor for a division in a branch inside a marked plain loop (`_rw_arm_half`).
# It is computed before the loop also when no step takes the branch, so it is finite
# in any case: reverse mode would multiply the zero adjoint of an infinite one by
# an infinite slope, NaN where the slope is 0. Where the factor is not finite, -1
# stands for it, which no exponential is, and a step that takes the branch computes
# what it does without one. A number, not a pair as `_rk_finite_exp` gives: `js_source`
# reads the program of a loop, and has no translation for a constant pair.
@_record_source @inline _rk_finite_half_scale(f, x) = nothing
@_record_source @inline _rk_finite_half_scale(::_RwExp, x::_RwPlainNumber) = _rk_exp_or_minus_one(-float(x) / 2)
@_record_source @inline _rk_exp_or_minus_one(t::Base.IEEEFloat) = t < log(floatmax(t)) ? exp(t) : -one(t)
@_record_source @inline _rk_div_by_finite_half_of(y, f, x, half) = _rk_div_by_of(y, f, x)
@_record_source @inline _rk_div_by_finite_half_of(y::Real, f::_RwExp, x::_RwPlainNumber, half::Base.IEEEFloat) =
    half < 0 ? _rk_div_by_of(y, f, x) : y * half * half
@_record_source @inline _rk_unit_finite_half_scale(c, f, x) = nothing
@_record_source @inline _rk_unit_finite_half_scale(c::Real, ::_RwExp, x::_RwPlainNumber) =
    _rk_exp_or_minus_one(-convert(_rw_float(c, float(x)), x) / 2)
@_record_source @inline _rk_div_by_unit_finite_half_of(y, c, f, x, half) = _rk_div_by_unit_of(y, c, f, x)
@_record_source @inline _rk_div_by_unit_finite_half_of(y::Real, c::Real, f::_RwExp, x::_RwPlainNumber,
                                                     half::Base.IEEEFloat) =
    half < 0 ? _rk_div_by_unit_of(y, c, f, x) : y * half * half / c

# A unit-scaled reciprocal `1 / (c * exp(x))` runs before a plate's cells
# only where it is finite (`ok`). The plate then runs in two copies
# (`_rw_versioned_loop`): where `ok`, each cell multiplies by `scale`;
# elsewhere each cell applies its own exponential in two factors
# (`_rk_times_exp`). In a lazy denominator's arm (`_rw_div_conditional`), or a
# cell's branch arm, only the cells that select the arm read it, so when none
# does, reverse mode
# multiplies a zero adjoint by a finite number, never by an overflowed
# exponential. `1 / exp(x)` in such an arm is moved the same way
# (`_rk_div_by_finite_scale`). No cell branches on `ok`: that branch, on a value the loop
# never changes but inside the lazy denominator's own per-cell choice, made
# Enzyme's reverse of a 62-row Normal plate take 214 ns against 25 ns for the
# two copies, with the same primal time (Enzyme 0.13.221; todo 1l11ff9, snag
# `enzyme-reverse-n-4cdd4852`). The two copies are RK's plate policy for a
# condition the loop never changes (`_plate_shared_branch`). Built-in floats
# only.
@_record_source @inline _rk_div_by_unit_scale(c, f, x) = nothing
@_record_source @inline _rk_div_by_unit_scale(c::Real, ::_RwExp, x::_RwPlainNumber) =
    _rk_finite_exp(-convert(_rw_float(c, float(x)), x))
@_record_source @inline _rk_div_by_finite_scale(f, x) = nothing
@_record_source @inline _rk_div_by_finite_scale(::_RwExp, x::_RwPlainNumber) = _rk_finite_exp(-float(x))
# `exp(t)` where it is finite: `log(floatmax)` itself may round up, so the
# bound is strict, and a NaN `t` is not below it.
@_record_source @inline _rk_finite_exp(t::Base.IEEEFloat) =
    t < log(floatmax(t)) ? (ok = true, scale = exp(t)) : (ok = false, scale = zero(t))
# The reciprocal the cells of that copy read, for a unit division as
# `_rk_div_by_scale` is for `_rk_div_by_of` (`_rw_part_value`).
@_record_source @inline _rk_div_by_unit_inv(c, f, x) = nothing
@_record_source @inline _rk_div_by_unit_inv(c::Real, ::_RwExp, x::_RwPlainNumber) =
    exp(-convert(_rw_float(c, float(x)), x))
# Whether such a part selects the copy whose cells read it, and what they read.
@_record_source @inline _rk_part_ok(part) = false
@_record_source @inline _rk_part_ok(part::NamedTuple{(:ok, :scale)}) = part.ok
@_record_source @inline _rk_part_scale(part) = nothing
@_record_source @inline _rk_part_scale(part::NamedTuple{(:ok, :scale)}) = part.scale
# A cell of the copy that reads the scale, and (`nothing`) of the other.
@_record_source @inline _rk_div_by_unit_of(y, c, f, x, scale) = _rk_div_by_unit_of(y, c, f, x)
@_record_source @inline _rk_div_by_unit_of(y::Real, c::Real, ::_RwExp, x::Real,
                                         scale::Base.IEEEFloat) = y * scale / c

# `f(x)^k`: a literal integer power as Julia lowers it (`literal_pow`), any
# other power as a call of `^`.
@_record_source @inline _rk_pow_of(f::F, x, ::Val{k}) where {F,k} = Base.literal_pow(^, f(x), Val(k))
@_record_source @inline _rk_pow_of(::_RwExp, x::Real, ::Val{k}) where {k} = exp(k * float(x))
@_record_source @inline _rk_pow_of(f::F, x, k) where {F} = f(x)^k
@_record_source @inline _rk_pow_of(::_RwExp, x::Real, k::Real) = exp(k * float(x))

# `sqrt(f(x))`.
@_record_source @inline _rk_sqrt_of(f::F, x) where {F} = sqrt(f(x))
@_record_source @inline _rk_sqrt_of(::_RwExp, x::Real) = exp(float(x) / 2)

# The logistic function spelled out, `c1 / (c2 + f(-u))` with literal ones (an
# RKPPL unit transform's `1 / (1 + exp(-u))`): `log` of it, and `log1p` of its
# negation.
@_record_source @inline _rk_log_sigmoid(c1, c2, f::F, u) where {F} = log(c1 / (c2 + f(-u)))
@_record_source @inline _rk_log_sigmoid(c1::Real, c2::Real, ::_RwExp, u::Real) =
    convert(_rw_float(c1, c2, u), LogExpFunctions.loglogistic(u))
@_record_source @inline _rk_log1m_sigmoid(c1, c2, f::F, u) where {F} = log1p(-(c1 / (c2 + f(-u))))
@_record_source @inline _rk_log1m_sigmoid(c1::Real, c2::Real, ::_RwExp, u::Real) =
    convert(_rw_float(c1, c2, u), LogExpFunctions.log1mlogistic(u))
# The exponent is `-u` in the type of `u`: for a whole number it may wrap, as
# `-UInt8(1)` does, for a rational of them it throws, and it becomes a float only then.
# The pass writes `u = -w` for an authored `exp(w)`, and `-(-w)` is `w` again in every
# such type (`_rw_minus` for a rational). The exponential is a `Float64` then, also beside
# a literal `1f0`.
@_record_source @inline _rk_log_sigmoid(c1::Real, c2::Real, ::_RwExp, u::Union{Integer,Rational}) =
    convert(_rw_float(c1, c2, float(u)), LogExpFunctions.loglogistic(-float(-u)))
@_record_source @inline _rk_log1m_sigmoid(c1::Real, c2::Real, ::_RwExp, u::Union{Integer,Rational}) =
    convert(_rw_float(c1, c2, float(u)), LogExpFunctions.log1mlogistic(-float(-u)))

# Total built-in real methods of stable helpers whose bodies call `log1pexp`,
# `loglogistic`, `log1mlogistic`, `expm1`, or `_tie_exact_logaddexp`, which
# Julia's effect analyzer cannot prove nothrow.
_cell_known_total_return(::Type{typeof(_rk_one_minus_of)}, args::Vector{Any}) =
    length(args) == 3 && _cell_real_type(args[1]) && _cell_real_type(args[3]) &&
        (args[2] === typeof(LogExpFunctions.logistic) || args[2] <: _RwExp) ?
        float(promote_type(args[1], float(args[3]))) : nothing
_cell_known_total_return(::Type{typeof(_rk_minus_one_of)}, args::Vector{Any}) =
    length(args) == 3 && args[1] <: _RwExp &&
        _cell_real_type(args[2]) && _cell_real_type(args[3]) ?
        float(promote_type(float(args[2]), args[3])) : nothing
_cell_known_total_return(::Type{typeof(_rk_log_of)}, args::Vector{Any}) =
    length(args) == 2 && args[1] === typeof(LogExpFunctions.logistic) &&
        _cell_real_type(args[2]) ? float(args[2]) : nothing
_cell_known_total_return(::Type{typeof(_rk_log_unit_of)}, args::Vector{Any}) =
    length(args) == 3 && _cell_real_type(args[1]) &&
        args[2] === typeof(LogExpFunctions.logistic) && _cell_real_type(args[3]) ?
        float(promote_type(args[1], float(args[3]))) : nothing
_cell_known_total_return(::Type{typeof(_rk_log1p_of)}, args::Vector{Any}) =
    length(args) == 2 && args[1] <: _RwExp && _cell_real_type(args[2]) ?
        float(args[2]) : nothing
_cell_known_total_return(::Type{typeof(_rk_log_one_plus_of)}, args::Vector{Any}) =
    length(args) == 3 && _cell_real_type(args[1]) && args[2] <: _RwExp &&
        _cell_real_type(args[3]) ? float(promote_type(args[1], float(args[3]))) : nothing
_cell_known_total_return(::Type{typeof(_rk_log1p_neg_of)}, args::Vector{Any}) =
    length(args) == 2 && args[1] === typeof(LogExpFunctions.logistic) &&
        _cell_real_type(args[2]) ? float(args[2]) : nothing
_cell_known_total_return(::Type{typeof(_rk_log_one_minus_of)}, args::Vector{Any}) =
    length(args) == 3 && _cell_real_type(args[1]) &&
        args[2] === typeof(LogExpFunctions.logistic) && _cell_real_type(args[3]) ?
        float(promote_type(args[1], float(args[3]))) : nothing
_cell_known_total_return(::Type{typeof(_rk_log_add_of)}, args::Vector{Any}) =
    length(args) == 4 && args[1] <: _RwExp && _cell_real_type(args[2]) &&
        args[3] <: _RwExp && _cell_real_type(args[4]) ?
        float(promote_type(float(args[2]), float(args[4]))) : nothing
_cell_known_total_return(::Type{<:Union{typeof(_rk_log_sigmoid),typeof(_rk_log1m_sigmoid)}},
                         args::Vector{Any}) =
    length(args) == 4 && _cell_real_type(args[1]) && _cell_real_type(args[2]) &&
        args[3] <: _RwExp && _cell_real_type(args[4]) ?
        float(promote_type(args[1], args[2], float(args[4]))) : nothing

# --- kernels of a log-magnitude --------------------------------------------------
#
# A function `f(args..., z)` whose value depends on its last argument only
# through `l = log|z|` (a symmetric law's standardized log kernel) declares:
#
#     ReactiveKernels._rk_log_abs_form(::typeof(f)) = g
#
# `g(l, args...)` is `f(args..., z)` as a real function wherever `l = log|z|`
# is finite, its limit as `l → -Inf` is `f(args..., 0)`, and it raises every
# error `f(args..., z)` raises; it records its source, so `jax_source`
# translates it. The same package splits `g` for a loop:
#
#     ReactiveKernels._rk_log_abs_prepare(::typeof(f), ok, shift, args...) -> p::NamedTuple
#     ReactiveKernels._rk_log_abs_apply(::typeof(f), p, x)   # g(x + shift, args...)
#
# `prepare` holds the parameter-only work, runs before a plate's cells and
# never raises: `p.ok` is `ok` where `g` reproduces `f`, and false where `f`
# raises or the form does not apply, so each cell runs `f` itself there.
_rk_log_abs_form(f) = nothing
function _rk_log_abs_prepare end
function _rk_log_abs_apply end

# `x - log|s|`, in the float type `(exp(x) - c) / s` has.
@inline _rw_log_abs_ratio(x, c, s) =
    (T = _rw_float(x, c, s); convert(T, x) - log(abs(convert(T, s))))

# `f(args..., e(x))` and `f(args..., (e(x) - c) / s)`, at one call.
@_record_source @inline _rk_at_exp1(f::F, e::E, x, args...) where {F,E} = f(args..., e(x))
@_record_source @inline _rk_at_exp1(f::F, ::_RwExp, x::Real, args::Real...) where {F} =
    _rk_log_abs_form(f)(float(x), args...)
@_record_source @inline _rk_at_exp_std1(f::F, e::E, x, c, s, args...) where {F,E} =
    f(args..., (e(x) - c) / s)
@_record_source @inline _rk_at_exp_std1(f::F, e::_RwExp, x::Real, c::Real, s::Real,
                                        args::Real...) where {F} =
    iszero(c) ? _rk_log_abs_form(f)(_rw_log_abs_ratio(x, c, s), args...) :
        f(args..., (e(x) - c) / s)

# Their parameter-only parts, computed once: `nothing` (the literal at each
# call) unless every operand is a real number.
@inline _rk_at_exp_part(f, e, args...) = nothing
@inline _rk_at_exp_part(f::F, ::_RwExp, args::Real...) where {F} =
    _rk_log_abs_prepare(f, true, false, args...)
@inline _rk_at_exp_std_part(f, e, c, s, args...) = nothing
@inline _rk_at_exp_std_part(f::F, ::_RwExp, c::Real, s::Real, args::Real...) where {F} =
    _rk_log_abs_prepare(f, iszero(c), -log(abs(float(s))), args...)

# The same calls given their part `p`.
@_record_source @inline _rk_at_exp(f::F, e::E, x, p, args...) where {F,E} = f(args..., e(x))
@_record_source @inline _rk_at_exp(f::F, e::_RwExp, x::Real, p::NamedTuple,
                                   args::Real...) where {F} =
    p.ok ? _rk_log_abs_apply(f, p, x) : f(args..., e(x))
@_record_source @inline _rk_at_exp_std(f::F, e::E, x, c, s, p, args...) where {F,E} =
    f(args..., (e(x) - c) / s)
@_record_source @inline _rk_at_exp_std(f::F, e::_RwExp, x::Real, c::Real, s::Real,
                                       p::NamedTuple, args::Real...) where {F} =
    p.ok ? _rk_log_abs_apply(f, p, x) : f(args..., (e(x) - c) / s)

# --- the part of a call that every cell of a plate shares ------------------------
#
# A function whose work divides into a part that reads only some of its
# arguments, and the rest, declares that part:
#
#     ReactiveKernels._rk_shared_part(::typeof(f)) =
#         (part = g, positions = (i, …), arity = n)
#
# `g(args[positions]...)` is the work a call `f(args...)` of `n` arguments does
# on those arguments alone, and `f` has a method that takes its result as one
# more, last argument: `f(args..., g(args[positions]...))` is `f(args...)` as a
# real function, with the same value wherever that is finite and the same
# ordinary-reverse derivatives to rounding. `g` reads nothing else and returns
# a finite value for every argument without raising, with a zero derivative
# wherever `f` does not read it: it runs before the cells, also where no cell
# uses its result.
#
# In a plate loop whose cells all pass the same operands at `positions` (names
# the loop never assigns, or literals), the pass computes the part once before
# the cells and each cell calls the longer method (`_rw_rule_shared_part`). A
# call whose operands at `positions` differ by cell, one inside a lazy branch
# of the cell and one outside any plate stay as written. So a function decides
# nothing about where it is called: the same law costs one evaluation of its
# shared part per call when its parameter is one value for every row, and one
# per row when the rows differ.
#
# Where the call is one of its arguments times the part, the declaration can
# say so, with the condition on the shared arguments under which it holds:
#
#         (part = g, positions = (i, …), arity = n,
#          product = (condition = c, cell = k))
#
# states that `f(args...) == args[k] * g(args[positions]...)` wherever
# `c(args[positions]...)` is true, to the last bit. A summed plate then reads
# the call as that product and decides the condition once per call
# (`_spf_product_term`, `summed_plate_factors.jl`): its factored cells
# multiply, with no branch, and the part can leave the sum as any shared
# factor does. A law's standardization by a log scale declares its reciprocal
# scale this way (`DistributionKernelSources._scaled_residual`).
_rk_shared_part(f) = nothing
# The `positions` of such a declaration. Its type is unknown to inference: the
# hook is called at run time (`_runtime_call`).
function _shared_part_positions(form)
    positions = Int[]
    for i in form.positions
        push!(positions, i::Int)
    end
    positions
end

# Every helper the pass emits, by identity, for code that reads a rewritten
# program: the generated plate reverse expands each call into the method its
# operands select (`_pr_expand_stable_helper`, `src/plate_reverse.jl`).
# LOCKSTEP: each `_rw_emit(…, :_rk_…)` helper name below.
# The helpers record their sources (`@_record_source`), so `jax_source`
# translates the same stable forms native execution runs.
const _RK_STABLE_HELPERS = (_rk_log_of, _rk_log_unit_of, _rk_log1p_of, _rk_log1p_neg_of, _rk_log_one_minus_of,
    _rk_one_minus_of, _rk_logistic_complement, _rk_log_one_plus, _rk_log_one_plus_of, _rk_log_add_of, _rk_log_sum_of, _rk_logit_of,
    _rk_log_odds_of, _rk_exp_log_of, _rk_minus_one_of, _rk_inv_of, _rk_div_by_of, _rk_div_by_unit_of,
    _rk_times_exp, _rk_div_by_scale, _rk_div_by_unit_inv, _rk_half_scale, _rk_div_by_half_of,
    _rk_unit_half_scale, _rk_div_by_unit_half_of, _rk_finite_half_scale,
    _rk_div_by_finite_half_of, _rk_unit_finite_half_scale, _rk_div_by_unit_finite_half_of, _rk_pow_of,
    _rk_sqrt_of, _rk_log_sigmoid, _rk_log1m_sigmoid, _rk_at_exp1, _rk_at_exp_std1, _rk_at_exp,
    _rk_at_exp_std, _rk_gamma_increment)

# --- recognising calls --------------------------------------------------------

# A call as the pass reads it: the callee's function object, its argument
# expressions, and whether it is a dotted call.
struct _RwView
    f::Any
    args::Vector{Any}
    broadcast::Bool
end

struct _RwLoop
    available::Set{Symbol}
    scales::Dict{Any,Symbol}
    prelude::Vector{Any}
    hoist::Bool                 # a plate loop, whose prelude runs before its cells
    versions::Vector{Pair{Symbol,Symbol}}  # cell operand => its prelude part (`_rw_loop_version`)
    # A branch arm inside a loop: the plate whose copy where a part is finite the
    # arm's cells may read it (`_rw_arm_version`), or the plain `for` before which
    # the factors of the arm's divisions are computed (`_rw_arm_half`), or `nothing`.
    plate::Union{Nothing,_RwLoop}
    # A plain `for`, as a scan's steps run in: only the two factors of a
    # division by an exponential may be computed before it (`_rw_loop_half`).
    halves::Bool
    # Of a plain `for` that carries a mark for the compiler (`_rw_marked_loop`): the
    # names that stand for the same value in every step, also an array whose entries a
    # step writes. Only a number may be read through them. `nothing` for any other loop,
    # whose branch arms take no factor from before it.
    steady::Union{Nothing,Set{Symbol}}
end

struct _RwContext
    recipes::Tuple
    counts::Dict{Symbol,Int}    # assignments of each name in the program
    params::Set{Symbol}         # parameters the body never assigns
    reads::Base.RefValue{Int}   # fresh stable read/scale temporaries emitted
    hoisted::Bool               # a loop never reads a definition from outside it
    loops::Vector{_RwLoop}      # the plate loops around the site; a barrier for any other
    parts::Bool                 # a kernel's parameter part may be computed once (native)
    vectorize_cells::Bool       # native preparation, after stable cell rewrites
    named::Vector{Any}          # definitions whose operands were given names (`_RwNamed`)
    program::Any                # the whole body's assignment and read counts and its
                                # `local` declarations, before rewriting; those that
                                # can round their value (`rounding`), those that keep
                                # it (`plain`, once asked for), the names
                                # defined as such a local so far (`rounded`), whether
                                # the program asks for matrices, or the types of its
                                # names (`asks`), and the parameters to which it gives
                                # one other value (`reassigned`), how many factors stand
                                # before plain loops (`halves`, `_rw_arm_half`), and the
                                # parameters whose names are other variables in the scope
                                # being read (`own`)
end

# A loop or branch the walk is inside, where nothing can be computed once
# before the cells: a plate loop's `available` names are readable before it.
_rw_barrier(plate = nothing) =
    _RwLoop(Set{Symbol}(), Dict{Any,Symbol}(), Any[], false, Pair{Symbol,Symbol}[], plate, false, nothing)
# The plain `for` loop `ex`, whose steps may read what is defined before it and the loop
# does not assign.
_rw_plain_loop(ex, assigned, ctx, scope) =
    _RwLoop(_rw_steady(assigned, ctx, scope),
            Dict{Any,Symbol}(), Any[], false, Pair{Symbol,Symbol}[], nothing, true,
            _rw_marked_loop(ex) ? _rw_unassigned(assigned, ctx, scope) : nothing)
# Whether the loop `ex` carries a mark for the compiler, as `@simd` leaves one. The loops of
# a generated gradient do, except one that writes at positions it checks in every step. A
# loop an author writes does not: there `@simd` is still a macro call. Without the mark the
# exponential stays in the branch. Enzyme's reverse computes it once a step for all divisions
# of the step anyway, and adding every step's slopes to one factor before the loop made that
# reverse up to 17% slower (three divisions, 10,000 steps, Julia 1.12.7).
_rw_marked_loop(ex) = Meta.isexpr(ex.args[2], :block) && _any_of(a -> Meta.isexpr(a, :loopinfo), ex.args[2].args)
# A mark that says only that the loop is generated, for one that `@simd` does not fit. It
# means nothing to the compiler.
const _GENERATED_LOOP = Expr(:loopinfo, Symbol("ReactiveKernels.generated"))
# The plain loop `loop` for a scope in which some of its `steady` names are other variables.
_rw_without_steady(loop::_RwLoop) = _RwLoop(loop.available, loop.scales, loop.prelude, loop.hoist,
    loop.versions, loop.plate, loop.halves, nothing)
# The names that hold the same value in every pass of a loop that writes `assigned`.
function _rw_steady(assigned, ctx, scope)
    since = _rw_since(scope.writes, assigned)
    since == 0 && return Set{Symbol}()
    names = _rw_unassigned(assigned, ctx, scope)
    since == typemax(Int) ? names : filter!(name -> _rw_made_before(scope.writes, name, since), names)
end
# The names with a value before a loop that the loop, which writes `assigned`, does not
# assign. A name that only a branch before the loop gives a value has no definition here,
# and a parameter's name that the scope declares again (`local a`) has one once it is given.
_rw_unassigned(assigned, ctx, scope) =
    setdiff!(setdiff!(union(setdiff(ctx.params, ctx.program.own::Set{Symbol}), keys(scope.defs)), assigned),
             scope.writes.unsteady)
# The loop around a branch arm entered from `loops`: the innermost loop if it is a
# plate or a marked plain `for`, or the one around the arm it is.
_rw_arm_plate(loops) = isempty(loops) ? nothing : (l = last(loops); l.hoist || l.steady !== nothing ? l : l.plate)
# Keep the Symbol check next to each lookup, here and in `_rw_arm_operand`.
# Otherwise a new `isequal(::T, ::Symbol)` can invalidate both on Julia 1.10.
_rw_is_steady(loop, name) =
    loop !== nothing && loop.steady !== nothing && _symbol_in(name, loop.steady)

# A name defined outside the loop being rewritten, under `hoisted`: readable
# there, but its definition is not, so no rewrite moves the work that computed
# it into the loop.
struct _RwOuter end

# A typed local that can round what is assigned to it (`v::Float32 = exp(a)`,
# `_rounding_local`): `raw` names the value before the assignment, `rhs`
# computes it. No rule reads `rhs` through `v` unless it is told the local left
# the value as it was, which `typeof(raw) <: T` says once the types are known
# (`_rw_unrounded`).
struct _RwRounding
    type::Any
    raw::Symbol
    rhs::Any
end

# The constant a callee expression names, or `nothing`. A binding that is not
# constant can change between preparation and a call, so it never matches.
_rw_binding(m::Module, name::Symbol) =
    isdefined(m, name) && isconst(m, name) ? getglobal(m, name) : nothing
function _rw_resolve(f, mod::Module)
    f isa GlobalRef && return _rw_binding(f.mod, f.name)
    f isa Symbol && return _rw_binding(mod, f)
    f isa Function && return f
    if f isa Expr && f.head === :. && length(f.args) == 2 && f.args[2] isa QuoteNode
        m = f.args[1] isa Module ? f.args[1] : _rw_resolve(f.args[1], mod)
        name = f.args[2].value
        m isa Module && name isa Symbol && return _rw_binding(m, name)
    end
    nothing
end

# The functions whose identity the rules match, and the references the
# rewritten program calls them by.
function _rw_ref(f)
    f === exp && return GlobalRef(Base, :exp)
    f === _native_exp && return GlobalRef(@__MODULE__, :_native_exp)
    f === _native_scalar_exp && return GlobalRef(@__MODULE__, :_native_scalar_exp)
    f === _plate_invariant_exp && return GlobalRef(@__MODULE__, :_plate_invariant_exp)
    _rw_logistic(f) && return GlobalRef(LogExpFunctions, :logistic)
    f === abs && return GlobalRef(Base, :abs)
    f === abs2 && return GlobalRef(Base, :abs2)
    nothing
end
# Every name a native program calls the exponential by, the same set as
# `_RwExp`. The plate lowering renames a plate invariant's `exp` to
# `_plate_invariant_exp` before this pass reads the body
# (`_plate_invariant_exp_calls!`), so a cell's `log(scale)` of a shared
# `scale = exp(t)` is found only through that name (todo 0oxwj1g).
_rw_is_exp(f) = f === exp || f === _native_exp || f === _native_scalar_exp ||
    f === _plate_invariant_exp
_rw_helper(name::Symbol) = GlobalRef(@__MODULE__, name)

# A literal one, as authored source spells it.
_rw_one(x) = x isa Union{Int,Float64,Float32,Float16} && isone(x)

# A value the site can read: a literal, a parameter the body never assigns, a
# name assigned once by a statement that dominates the site, or a plate cell's
# read of its argument (`_rw_read_parts`) over such names.
_rw_available(x, ctx::_RwContext, env) =
    x isa Number || (x isa Symbol && (haskey(env, x) || x in ctx.params)) ||
    _rw_pure_read(x, ctx, env)

# A plate cell reads its argument in place, as one expression per use:
#
#     begin
#         $(Expr(:inbounds, true))
#         local v = Base.Broadcast._broadcast_getindex(prepared, index)
#         $(Expr(:inbounds, :pop))
#         v
#     end
#
# Its local and its call, or `nothing` for any other expression.
function _rw_read_parts(x)
    x isa Expr && x.head === :block || return nothing
    statements = Any[s for s in x.args if !(s isa LineNumberNode)]
    length(statements) == 4 || return nothing
    statements[1] == Expr(:inbounds, true) && statements[3] == Expr(:inbounds, :pop) ||
        return nothing
    declaration = statements[2]
    declaration isa Expr && declaration.head === :local && length(declaration.args) == 1 ||
        return nothing
    assignment = declaration.args[1]
    assignment isa Expr && assignment.head === :(=) && assignment.args[1] isa Symbol ||
        return nothing
    statements[4] === assignment.args[1] || return nothing
    call = assignment.args[2]
    call isa Expr && call.head === :call && !isempty(call.args) || return nothing
    (assignment.args[1], call)
end
# A pure read: of an array and an index the site can read.
function _rw_pure_read(x, ctx::_RwContext, env)
    parts = _rw_read_parts(x)
    parts === nothing && return false
    call = parts[2]
    _identical_in(_rw_resolve(call.args[1], @__MODULE__), (Base.Broadcast._broadcast_getindex, _plate_read)) &&
        _all_of(a -> _rw_read_operand(a, ctx, env), call.args[2:end])
end
# An operand of such a read: a literal, a name the site can read, or the
# broadcastable form of one (`_rw_read_view`'s read of a lazy array's
# operand), also as Base's broadcast prepares it (`preprocess(nothing, ·)`).
_rw_read_operand(a, ctx::_RwContext, env) = a isa Number ||
    (a isa Symbol && (haskey(env, a) || a in ctx.params)) ||
    (a isa Expr && a.head === :call && length(a.args) == 2 && a.args[2] isa Symbol &&
     _rw_resolve(a.args[1], @__MODULE__) === Base.broadcastable &&
     _rw_read_operand(a.args[2], ctx, env)) ||
    (a isa Expr && a.head === :call && length(a.args) == 3 && a.args[2] === nothing &&
     _rw_resolve(a.args[1], @__MODULE__) === Base.Broadcast.preprocess &&
     a.args[3] isa Expr && _rw_read_operand(a.args[3], ctx, env))
# An operand as the rewritten call spells it: a read moved out of its statement
# declares a local of its own, never one its statement still declares. The
# local is numbered in the walk's order, never minted with `gensym`, so one
# plan keeps one program (`inline_sources.jl`, `_inline_local_name`).
function _rw_fresh(ctx::_RwContext, x)
    parts = _rw_read_parts(x)
    parts === nothing && return x
    name = Symbol("#stable_read#", ctx.reads[] += 1)
    Expr(:block, Expr(:inbounds, true), Expr(:local, Expr(:(=), name, parts[2])),
         Expr(:inbounds, :pop), name)
end

# `ex` with the names of `subst` replaced.
function _rw_substitute(ex, subst::Dict{Symbol,Any})
    ex isa Symbol && return get(subst, ex, ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :meta) && return ex
    Expr(ex.head, Any[_rw_substitute(a, subst) for a in ex.args]...)
end

# An inlined source, `let <param> = <arg>, … ; <call> end`, as the call over the
# arguments, when every argument is available here and the body is one call.
# A plate assigns its output twice (buffer, then finished result). As for the
# same call without a let, the binding can read that name while the definition
# is live. A later assignment to it invalidates the definition.
_rw_peel_let(ex::Expr, ctx::_RwContext, env) =
    _rw_peel_let(ex, x -> _rw_readable(x, ctx, env))
function _rw_peel_let(ex::Expr, available)
    length(ex.args) == 2 || return nothing
    bindings, body = ex.args
    pairs = bindings isa Expr && bindings.head === :block ? bindings.args : Any[bindings]
    subst = Dict{Symbol,Any}()
    for b in pairs
        b isa LineNumberNode && continue
        b isa Expr && b.head === :(=) && length(b.args) == 2 && b.args[1] isa Symbol ||
            return nothing
        available(b.args[2]) || return nothing
        subst[b.args[1]] = _rw_substitute(b.args[2], subst)
    end
    statements = body isa Expr && body.head === :block ?
        Any[s for s in body.args if !(s isa LineNumberNode)] : Any[body]
    length(statements) == 1 || return nothing
    _rw_substitute(only(statements), subst)
end

# A call through the callables table, `(__callables__[k])(args...)`, read from
# recipe `k`'s source when that source is one call of its parameters in order,
# with no captures (a law's hoisted `log_scale = log(scale)`).
function _rw_table_view(ctx::_RwContext, k::Int, args::Vector{Any})
    1 <= k <= length(ctx.recipes) || return nothing
    r = ctx.recipes[k]
    r isa Recipe || return nothing
    op = r.op
    # An exact bare call keeps the function itself in the table (a law's
    # `log_scale = log(scale)`): the table call is that function's call.
    op isa Function && !(op isa _KernelSource) && length(args) == length(r.inputs) &&
        return _RwView(op, args, false)
    op isa _KernelSourceOp || return nothing
    getfield(op, :form) === :fused || return nothing
    f = getfield(op, :f)
    f isa _KernelSource || return nothing
    isempty(_source_captures(f)) && _source_native(f) === nothing || return nothing
    mod = getfield(op, :mod)
    mod isa Module || return nothing
    source = r.source
    source isa Expr && source.head === :call || return nothing
    length(args) == length(r.inputs) == length(source.args) - 1 || return nothing
    names = _recipe_source_names(r)
    length(names) == length(args) || return nothing
    _all_of(i -> source.args[i+1] === names[i], eachindex(names)) || return nothing
    g = _rw_resolve(source.args[1], mod)
    g === nothing ? nothing : _RwView(g, args, false)
end

# `ex` with each bare callee bound to a constant of `mod` replaced by its
# object, so a source's names read as they resolve where it was authored.
function _rw_qualify(ex, mod::Module)
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :meta) && return ex
    args = Any[_rw_qualify(a, mod) for a in ex.args]
    if ex.head === :call && !isempty(args) && args[1] isa Symbol
        f = _rw_binding(mod, args[1])
        f === nothing || (args[1] = f)
    end
    Expr(ex.head, args...)
end

# One leaf arm of a lazy branch in a plate cell, called through the table as
# `(getfield(__callables__[k], :then_arm))(args...)`: recipe `k`'s
# `_KernelBranch` records the recipe arguments each arm reads (its `TI`/`EI`
# positions), and the arm is the closure of that arm's expression over them.
# The arm's call over the table call's arguments, or `nothing`.
function _rw_arm_view(ctx::_RwContext, callee, args::Vector{Any}, env)
    callee isa Expr && callee.head === :call && length(callee.args) == 3 || return nothing
    _rw_resolve(callee.args[1], @__MODULE__) === getfield || return nothing
    k = _callable_slot(callee.args[2])
    k === nothing && return nothing
    which = callee.args[3]
    which isa QuoteNode && _symbol_in(which.value, (:then_arm, :else_arm)) || return nothing
    1 <= k <= length(ctx.recipes) || return nothing
    r = ctx.recipes[k]
    r isa Recipe && r.op isa _KernelSourceOp || return nothing
    op = r.op
    branch = getfield(op, :f)
    branch isa _KernelBranch || return nothing
    mod = getfield(op, :mod)
    mod isa Module || return nothing
    source = r.source
    source isa Expr && source.head === :if && length(source.args) == 3 || return nothing
    arm = source.args[which.value === :then_arm ? 2 : 3]
    if arm isa Expr && arm.head === :block
        statements = Any[s for s in arm.args if !(s isa LineNumberNode)]
        length(statements) == 1 || return nothing
        arm = only(statements)
    end
    arm isa Expr && arm.head === :call || return nothing
    positions = (typeof(branch)::DataType).parameters[which.value === :then_arm ? 2 : 3]
    positions isa Tuple && _all_of(p -> p isa Int, positions) || return nothing
    names = _recipe_source_names(r)
    length(names) == length(r.inputs) && length(positions) == length(args) &&
        _all_of(p -> 1 <= p <= length(names), positions) || return nothing
    subst = _dict_from(Dict{Symbol,Any}, (names[p] => args[i] for (i, p) in enumerate(positions)))
    _rw_view(_rw_substitute(_rw_qualify(arm, mod), subst), ctx, env)
end

# A dotted call as the native lowering and the non-allocating decomposition spell it.
_rw_is_broadcasted(f) = f === _native_broadcasted || f === Base.Broadcast.broadcasted
# `__cache_apply__(__caches__[j], __callables__[j], bc)` whose step `j` only
# materializes `bc` (`_step_call`, `_MaterializeStep`).
function _rw_materialize_step(ex::Expr, ctx::_RwContext)
    ex.head === :call && length(ex.args) == 4 && ex.args[1] === _CACHE_APPLY_ARG || return false
    k = _callable_slot(ex.args[3])
    k !== nothing && 1 <= k <= length(ctx.recipes) && ctx.recipes[k] isa _MaterializeStep
end

# A plate cell's read of an argument that is a lazy cell array of one function
# of one operand, `w = f.(y)` (`_cell_array_broadcast`): `f` of the operand's
# read at the same coordinate. Every entry of `w` is `f(y[i])`, and the
# plate's axes are `w`'s, which are `y`'s. A materialized array keeps its
# reads: its buffer is computed whether or not a cell reads it, and a cell
# computing `f(y[i])` again would only add work.
# A plate that keeps Base's broadcast read of its arguments
# (`_broadcast_getindex` of `Broadcast.preprocess(nothing, broadcastable(w))`,
# where `_plate_direct_read_loop` does not read them directly) reads the
# operand the same way: `y` has `w`'s axes, so it extrudes as `w` would.
function _rw_read_view(call::Expr, ctx::_RwContext, env)
    length(call.args) == 3 || return nothing
    reader = _rw_resolve(call.args[1], @__MODULE__)
    arg, index = call.args[2], call.args[3]
    arg isa Symbol && index isa Symbol || return nothing
    extruded = reader === Base.Broadcast._broadcast_getindex
    if extruded
        pre = get(env, arg, nothing)
        pre isa Expr && pre.head === :call && length(pre.args) == 3 &&
            _rw_resolve(pre.args[1], @__MODULE__) === Base.Broadcast.preprocess &&
            pre.args[2] === nothing && pre.args[3] isa Symbol || return nothing
        arg = pre.args[3]
    else
        reader === _plate_read || return nothing
    end
    prepared = get(env, arg, nothing)
    prepared isa Expr && prepared.head === :call && length(prepared.args) == 2 &&
        _rw_resolve(prepared.args[1], @__MODULE__) === Base.broadcastable || return nothing
    lazy = _rw_lazy_broadcast(prepared.args[2], env)
    lazy === nothing && return nothing
    inner = _rw_view(lazy, ctx, env)
    inner !== nothing && inner.broadcast && length(inner.args) == 1 || return nothing
    y = only(inner.args)
    y isa Symbol && _rw_available(y, ctx, env) || return nothing
    # A placeholder local: an emitted read declares a fresh one (`_rw_fresh`).
    name = Symbol("#stable_read#")
    operand = Expr(:call, GlobalRef(Base, :broadcastable), y)
    entry = extruded ?
        Expr(:call, GlobalRef(Base.Broadcast, :_broadcast_getindex),
             Expr(:call, GlobalRef(Base.Broadcast, :preprocess), nothing, operand), index) :
        Expr(:call, GlobalRef(@__MODULE__, :_plate_read), operand, index)
    read = Expr(:block, Expr(:inbounds, true), Expr(:local, Expr(:(=), name, entry)),
        Expr(:inbounds, :pop), name)
    _RwView(inner.f, Any[read], false)
end

# The lazy cell array a name is defined as, under a declaration that keeps its
# elements, else `nothing`.
function _rw_lazy_broadcast(x, env)
    for _ in 1:64
        x isa Symbol || break
        x = get(env, x, nothing)
    end
    x isa Expr && x.head === :call && !isempty(x.args) || return nothing
    f = _rw_resolve(x.args[1], @__MODULE__)
    f === _cell_array_as && length(x.args) == 3 && _rw_keeps_elements(x.args[2]) &&
        return _rw_lazy_broadcast(x.args[3], env)
    f === _cell_array_broadcast && length(x.args) == 2 ? x : nothing
end

# A declared array type (`_cell_array_as`) whose conversion keeps every
# element as it is: one of `Float64` entries, or one that leaves the element
# type free (RKPPL's `mu::AbstractVector`, `Vector`), whose conversion returns
# an array it already is and copies any other with its own element type
# (snag `rk-0-1-409-logis-00ccd623`).
_rw_keeps_elements(T) = T isa Type && T <: AbstractArray &&
    (eltype(T) === Float64 || (T isa UnionAll && eltype(T) === Any))

# Only a name gives us the original without replaying it. Compare each
# conversion with that name, even through a copy or a cell declaration.
function _rw_log_binding!(checks, name, raw)
    push!(checks, name isa Symbol && raw isa Symbol ?
          Expr(:call, GlobalRef(Core, :(===)), name, raw) : false)
end
_rw_cell_conversion(ex) = Meta.isexpr(ex, :call, 3) &&
    _rw_resolve(ex.args[1], @__MODULE__) === _cell_array_as

function _rw_named_value(name::Symbol, ctx, env, checks)
    x = get(env, name, nothing)
    if checks !== nothing && _rw_rounding_type(ctx, name) === nothing && !_rw_cell_conversion(x) &&
            _rw_converts(ctx, name)
        _rw_log_binding!(checks, name, x)
    end
    x
end
# The view of a live definition through aliases, retaining the name
# whose assignment can contain the cell conversion.
function _rw_named_view(x, ctx, env, checks)
    name = nothing
    for _ in 1:64
        x isa Symbol || return _rw_view(x, ctx, env, checks, name)
        name = x
        x = _rw_named_value(name, ctx, env, checks)
    end
    nothing
end

# The calls `_rw_view` reads through to the dotted call they hold.
_rw_wrapper(f) = f === _native_broadcast_materialize || f === Base.Broadcast.materialize ||
    f === _cell_array_broadcast || f === _cell_array_materialize || f === _cell_array_as

# The call `ex` makes, or `nothing`. Keep the type of _RwScope.defs through
# the recursion with _rw_named_view, so lookups compare only Symbols.
function _rw_view(ex, ctx::_RwContext, env::Dict{Symbol,Any}, checks = nothing, name = nothing)
    ex isa Expr || return nothing
    if ex.head === :block
        parts = _rw_read_parts(ex)
        return parts === nothing ? nothing : _rw_read_view(parts[2], ctx, env)
    end
    if ex.head === :let
        peeled = _rw_peel_let(ex, ctx, env)
        return peeled === nothing ? nothing : _rw_view(peeled, ctx, env, checks, name)
    end
    ex.head === :call && !isempty(ex.args) || return nothing
    callee = ex.args[1]
    args = Any[ex.args[2:end]...]
    slot = _callable_slot(callee)
    slot === nothing || return _rw_table_view(ctx, slot, args)
    # A copy that a non-allocating step makes, and a broadcast one materializes into its buffer.
    callee === _CACHE_APPLY_ARG && _rw_copied(ex, ctx) !== nothing &&
        return _rw_named_view(last(args), ctx, env, checks)
    _rw_materialize_step(ex, ctx) &&
        return (inner = _rw_view(last(args), ctx, env, checks);
                inner !== nothing && inner.broadcast ? inner : nothing)
    f = _rw_resolve(callee, @__MODULE__)
    f === nothing && return nothing
    # A copy holds the values of what it copies (`reused_storage.jl`).
    _rw_is_copy(f) && !isempty(args) &&
        return _rw_named_view(args[1], ctx, env, checks)
    # A materialized or lazy cell array of a broadcast holds its entries as
    # they are (`_cell_array_materialize` of a `Broadcasted` keeps each one).
    # The non-allocating step program materializes a dotted call that needs no
    # buffer, such as one over a scalar, with Base's own `materialize`.
    if (f === _native_broadcast_materialize || f === Base.Broadcast.materialize ||
        f === _cell_array_broadcast || f === _cell_array_materialize) && length(args) == 1
        inner = _rw_view(args[1], ctx, env, checks)
        return inner !== nothing && inner.broadcast ? inner : nothing
    elseif f === _cell_array_as && length(args) == 2 && _rw_keeps_elements(args[1])
        # A declaration of a named value (`mu::AbstractVector = m`) reads that
        # name's live definition.
        checks === nothing || _rw_log_binding!(checks, name, args[2])
        inner = _rw_named_view(args[2], ctx, env, checks)
        return inner !== nothing && inner.broadcast ? inner : nothing
    elseif _rw_is_broadcasted(f) && !isempty(args)
        g = _rw_resolve(args[1], @__MODULE__)
        return g === nothing ? nothing : _RwView(g, Any[args[2:end]...], true)
    end
    _RwView(f, args, false)
end

# The call an argument makes: inline, or through the definition of the name it
# is. An inline call's operands move with it; a definition's operands must be
# readable at the site (`movable`).
function _rw_operand(a, ctx::_RwContext, env, conversions = nothing)
    named = false
    for _ in 1:64
        # A name bound to another name (an inlined source's `let var"#x#opk" = x`)
        # reads that name's definition.
        hops = 0
        name = nothing
        while a isa Symbol
            haskey(env, a) || return (nothing, false)
            name = a
            value = _rw_named_value(name, ctx, env, conversions)
            a = value
            value isa Symbol || (named = true; break)
            (hops += 1) > 64 && return (nothing, false)
        end
        a isa Symbol && return (nothing, false)
        view = _rw_view(a, ctx, env, conversions, name)
        named |= _rw_reads_named(a)
        # An inlined call's boundary (`sigma.checked_call`, the call's checks
        # stay at their own statements) is `identity` of the value it passes
        # on: the call is that value's.
        view !== nothing && view.f === identity && !view.broadcast &&
            length(view.args) == 1 || return (view, named)
        a = only(view.args)
    end
    (nothing, false)
end
# Whether the view of an inline expression reads a name's definition (a
# declaration of a named value, possibly inside another wrapper): its operands
# are then a definition's, which must be readable at the site.
function _rw_reads_named(a)
    a isa Expr && a.head === :call && !isempty(a.args) || return false
    f = _rw_resolve(a.args[1], @__MODULE__)
    _rw_wrapper(f) || return false
    f === _cell_array_as && length(a.args) == 3 && a.args[3] isa Symbol && return true
    _rw_reads_named(last(a.args))
end
# A definition's operand is readable at the site when the site can read it, or
# when it is a name the program assigns more than once (a plate output's
# buffer, then its narrowed array): a definition that reads such a name stays
# in `env` only until a statement assigns or mutates the name again
# (`_rw_drop_stale!`), so through a live definition it still holds the value
# the definition read.
_rw_movable(x, from_definition::Bool, ctx, env) =
    !from_definition || _rw_movable_operand(x, ctx, env)
_rw_readable(x, ctx, env) = _rw_available(x, ctx, env) ||
    (x isa Symbol && get(ctx.counts, x, 0) >= 2)
_rw_movable_operand(x, ctx, env) = _rw_readable(x, ctx, env) || _rw_movable_arithmetic(x, ctx, env)

# An operand a definition computes inline from such names and literals with
# sums, differences and products (a linear predictor `a .+ b .* x`, read as
# `logistic.(a .+ b .* x)`): the site computes it again from the values the
# definition read. Each of these is evaluated where the definition evaluated
# it first, so it raises nothing new, and a dotted one fuses into the site's
# broadcast.
function _rw_movable_arithmetic(x, ctx, env)
    x isa Expr && x.head === :call && length(x.args) >= 2 || return false
    f = _rw_resolve(x.args[1], @__MODULE__)
    args = x.args[2:end]
    if _rw_is_broadcasted(f)
        f = _rw_resolve(args[1], @__MODULE__)
        args = args[2:end]
        isempty(args) && return false
    end
    # A cell's read (`_rw_read_parts`) is no leaf: only a top-level operand is
    # given a fresh local (`_rw_fresh`).
    (f === (+) || f === (-) || f === (*)) &&
        _all_of(a -> a isa Number || (a isa Symbol && _rw_movable_operand(a, ctx, env)) ||
                 _rw_movable_gather(a, ctx, env) || _rw_movable_arithmetic(a, ctx, env), args)
end

# A summand gathered by index from such names (a group effect read per row,
# `when .+ place[pos]`): RK's own gathers, which read their source and raise
# the `BoundsError` its indexing raises (`_lane_gathered`, `_cell_array_gather`).
function _rw_movable_gather(x, ctx, env)
    x isa Expr && x.head === :call && length(x.args) >= 3 || return false
    f = _rw_resolve(x.args[1], @__MODULE__)
    (f === _lane_gathered || f === _cell_array_gather) || return false
    _all_of(a -> a isa Integer || (a isa Symbol && _rw_movable_operand(a, ctx, env)), x.args[2:end])
end

# During the program's assignment count, keep the writes in traversal order.
# A statement and its nested statements share slices of this one list.
# The table's values are `UnitRange{Int}`s. An `IdDict` stores a value through a
# method that converts whatever it is given to the table's value type, and
# FillArrays extends `convert` to a range type.
struct _RwWrites
    names::Vector{Symbol}
    ranges::IdDict{Expr,Any}
    found::IdDict{Expr,Any}     # what each write in place writes (`_rw_find_writes!`)
    unsteady::Set{Symbol}       # the names that a function of the body assigns
    held::IdDict{Expr,Any}      # the dotted calls that are computed later than they stand
    reads::IdDict{Expr,_RwRead} # a read whose result alone may share the written array
    since::Dict{Symbol,Int}     # for the writes that reach the arrays made since a place, that place
    made::Dict{Symbol,Int}      # where each name got its last value, if there are such writes
end
_RwWrites() = _RwWrites(Symbol[], IdDict{Expr,Any}(), IdDict{Expr,Any}(), Set{Symbol}(), IdDict{Expr,Any}(),
                        IdDict{Expr,_RwRead}(), Dict{Symbol,Int}(), Dict{Symbol,Int}())
# A list of its own for one expression of the same body.
_rw_apart(writes::_RwWrites) =
    _RwWrites(Symbol[], IdDict{Expr,Any}(), writes.found, writes.unsteady, writes.held, writes.reads, writes.since, writes.made)
function _rw_assigned(writes::_RwWrites, ex)
    ex isa Expr || return ()
    range = get(writes.ranges, ex, nothing)::Union{Nothing,UnitRange{Int}}
    # A rewrite can introduce a new statement (e.g. a lazy denominator).
    range === nothing && return keys(_rw_count!(Dict{Symbol,Int}(), ex, _rw_apart(writes)))
    view(writes.names, range)
end

# Each definition records its direct reads once. A write consumes just the
# list for that name. Save both kinds of change so a block or an inlined
# source's `let` can leave its scope without copying all earlier definitions.
struct _RwAbsent end  # `nothing` is a valid binding (a plate index)
const _RwReaders = Vector{Tuple{Symbol,Any}}
# A definition that reads the array through an index alone. An entry that is a number
# is no part of the array any more, but an author's index can give a view of it.
struct _RwIndexed
    value::Any
end
struct _RwScope
    writes::_RwWrites
    defs::Dict{Symbol,Any}
    readers::Dict{Symbol,_RwReaders}
    saved::Vector{Tuple{Symbol,Any}}
    before_write::Base.RefValue{Bool}   # whether `defs` has ever held a `_RwBeforeWrite`
    # nothing undoes a push, a list undoes its removal.
    edges::Vector{Tuple{Symbol,Union{Nothing,_RwReaders}}}
end
_RwScope() = _RwScope(_RwWrites(), Dict{Symbol,Any}(), Dict{Symbol,_RwReaders}(),
                      Tuple{Symbol,Any}[], Ref(false), Tuple{Symbol,Union{Nothing,_RwReaders}}[])

_rw_mark(scope) = (length(scope.saved), length(scope.edges))
function _rw_restore!(scope, (bindings, edges))
    while length(scope.edges) > edges
        name, prior = pop!(scope.edges)
        if prior === nothing
            list = scope.readers[name]
            pop!(list)
            isempty(list) && delete!(scope.readers, name)
        else
            scope.readers[name] = prior
        end
    end
    while length(scope.saved) > bindings
        name, prior = pop!(scope.saved)
        prior isa _RwAbsent ? delete!(scope.defs, name) : (scope.defs[name] = prior)
    end
end

function _rw_set!(scope, name::Symbol, value)
    push!(scope.saved, (name, get(scope.defs, name, _RwAbsent())))
    value isa _RwAbsent ? delete!(scope.defs, name) : (scope.defs[name] = value)
end

# `authored` is the value with the names that the program gives its operands. `value` can read them
# under names of their own (`_rw_keep_operands`), which hold the same arrays where no copy is needed.
function _rw_define!(scope, ctx::_RwContext, name::Symbol, value, authored = nothing)
    computed = value isa _RwRounding ? value.rhs : value
    arguments = _rw_argument_reads(ctx, scope.defs, computed, authored)
    # A name that a function of the body assigns can change with any call, and
    # `a = exp(a)` reads what `a` was before.
    unsteady = scope.writes.unsteady
    reads(names) = _rw_reads_any(names, computed) || _rw_reads_any(names, authored)
    (reads((name,)) || !isempty(unsteady) &&
        (name in unsteady || reads(unsteady) || _any_of(in(unsteady), arguments.arrays) ||
         _any_of(in(unsteady), arguments.entries))) && (value = _RwOuter())
    _rw_set!(scope, name, value)
    _rw_index_reads!(scope, name, value, value isa _RwRounding ? value.rhs : value)
    _rw_index_reads!(scope, name, value, authored)
    foreach(x -> _rw_index_reads!(scope, name, value, x), arguments.arrays)
    foreach(x -> _rw_index_reads!(scope, name, _RwIndexed(value), x), arguments.entries)
end
_rw_reads_any(names, ex) = ex isa Symbol ? ex in names :
    ex isa Expr && !(ex.head in (:quote, :inert, :meta)) && _any_of(a -> _rw_reads_any(names, a), ex.args)
function _rw_index_reads!(scope, name, value, ex)
    if ex isa Symbol
        push!(get!(_RwReaders, scope.readers, ex), (name, value))
        push!(scope.edges, (ex, nothing))
    elseif ex isa Expr && !(ex.head in (:quote, :inert, :meta))
        for arg in ex.args
            _rw_index_reads!(scope, name, value, arg)
        end
    end
    nothing
end

# The reader's own value stays readable. Only its definition goes away,
# and only if it is still the definition we indexed (it may be shadowed).
# One that read the array by an index still holds if it is of numbers.
function _rw_invalidate!(scope, name)
    list = pop!(scope.readers, name, nothing)
    list === nothing && return
    push!(scope.edges, (name, list))
    for (reader, value) in list
        now = get(scope.defs, reader, _RwAbsent())
        if value isa _RwIndexed
            (now isa _RwBeforeWrite ? now.value : now) === value.value && !(value.value isa _RwOuter) || continue
            scope.before_write[] = true
            _rw_set!(scope, reader, _RwBeforeWrite(value.value, nothing))
            continue
        end
        (now isa _RwBeforeWrite ? now.value : now) === value || continue
        _rw_set!(scope, reader, _RwOuter())
        _rw_invalidate_rounded!(scope, reader, value)
    end
end
# The same for the typed locals that got the value of `raw`, which `rhs` computes.
function _rw_invalidate_rounded!(scope, raw::Symbol, rhs)
    for (name, value) in get(scope.readers, raw, ())
        value isa _RwRounding && value.raw === raw && value.rhs === rhs || continue
        now = get(scope.defs, name, _RwAbsent())
        (now isa _RwBeforeWrite ? now.value : now) === value || continue
        _rw_set!(scope, name, _RwOuter())
        _rw_invalidate_rounded!(scope, name, value)
    end
end

function _rw_drop_stale!(scope, ctx, assigned, st = nothing)
    writes = scope.writes
    since = _rw_since(writes, assigned)
    if since != typemax(Int)
        # Only the write itself, standing alone. Nested writes, a loop's
        # next iteration or another possible alias still cost the definition.
        read = since > 0 && st isa Expr ? get(writes.reads, st, nothing) : nothing
        if read !== nothing && !(haskey(scope.defs, read.result) && count(x -> haskey(writes.since, x), assigned) == 1)
            read = nothing
        end
        _rw_drop_definitions!(scope, since; read)
    end
    isempty(scope.readers) && return
    for name in assigned
        (get(ctx.counts, name, 0) >= 2 || name in ctx.program.reassigned::Set{Symbol}) && _rw_invalidate!(scope, name)
    end
end

# The names stay readable, and one that got its value since that place is read
# through its definition only where that is of numbers. The index of a plate has none.
function _rw_drop_definitions!(scope, since::Int = 0; numbers::Bool = true, read = nothing)
    scope.before_write[] |= numbers
    for (name, value) in scope.defs
        (value === nothing || value isa _RwOuter || _rw_made_before(scope.writes, name, since)) && continue
        if numbers && value isa _RwBeforeWrite
            # One read cannot rule out a second write.
            value.read === nothing || _rw_set!(scope, name, _RwBeforeWrite(value.value, nothing))
        else
            _rw_set!(scope, name, numbers ? _RwBeforeWrite(value, read) : _RwOuter())
        end
    end
end

# A dotted outer call may read a scalar or dotted inner call; a scalar outer
# call reads only a scalar one (`log` of a vector is not elementwise).
_rw_fits(outer::_RwView, inner::_RwView) = outer.broadcast || !inner.broadcast

# The rewritten call, in the outer call's form.
_rw_emit(ctx::_RwContext, outer::_RwView, helper::Symbol, args...) = outer.broadcast ?
    Expr(:call, GlobalRef(@__MODULE__, :_native_broadcasted), _rw_helper(helper),
         map(a -> _rw_dotted_operand(_rw_fresh(ctx, a)), args)...) :
    Expr(:call, _rw_helper(helper), map(a -> _rw_fresh(ctx, a), args)...)
# A dotted call around the undotted `f(x)`, as `1 .- exp(s)`, reads one value.
# Of a number, the stable form is computed once for all entries, as Julia
# computes `exp(s)` once. Of a matrix, `f(x)` is the matrix function, whose
# entries the call reads: the call stays as written. `before` and `after` are
# the operands around `f(x)`, in the outer call and in the helper's.
function _rw_emit_of(ctx::_RwContext, outer::_RwView, inner::_RwView, helper::Symbol,
                     before, x, after; f = _rw_ref(inner.f), g = _rw_callable_ref(outer.f), authored = after)
    ctx.parts && outer.broadcast && !inner.broadcast && g !== nothing ||
        return _rw_emit_terms(ctx, outer, helper, before, ((inner.broadcast, f, x),), after)
    Expr(:call, GlobalRef(@__MODULE__, :_native_broadcasted), GlobalRef(Base, :identity),
         Expr(:call, GlobalRef(@__MODULE__, :_rw_once), _rw_helper(helper), g,
              Expr(:tuple, before...), f, _rw_fresh(ctx, x), Expr(:tuple, after...),
              Expr(:tuple, authored...)))
end
@inline _rw_once(helper, g, before::Tuple, f, x::Number, after::Tuple, authored::Tuple) =
    helper(before..., f, x, after...)
@inline _rw_once(helper, g, before::Tuple, f, x, after::Tuple, authored::Tuple) =
    _native_broadcasted(g, before..., f(x), authored...)
# The same for a helper of `before` and `f(x)` that spans more than one authored
# call, as `log.(1 .+ exp(s))`: the entries of a matrix function `f(x)` go
# through the helper with `identity` for `f`.
function _rw_emit_around(ctx::_RwContext, outer::_RwView, dotted::Bool, helper::Symbol, before, f, x)
    ctx.parts && outer.broadcast && !dotted ||
        return _rw_emit_terms(ctx, outer, helper, before, ((dotted, f, x),), ())
    Expr(:call, GlobalRef(@__MODULE__, :_native_broadcasted), GlobalRef(Base, :identity),
         Expr(:call, GlobalRef(@__MODULE__, :_rw_once_around), _rw_helper(helper),
              Expr(:tuple, before...), f, _rw_fresh(ctx, x)))
end
_rw_emit_around(ctx::_RwContext, outer::_RwView, helper::Symbol, before, (inner, x)) =
    _rw_emit_around(ctx, outer, inner.broadcast, helper, before, _rw_ref(inner.f), x)
@inline _rw_once_around(helper, before::Tuple, f, x::Number) = helper(before..., f, x)
@inline _rw_once_around(helper, before::Tuple, f, x) =
    _native_broadcasted(helper, before..., _RwFn(identity), f(x))
# The function and the operand of a helper that reads `f(x)`, which are
# `(identity, f(x))` for a matrix function: of one of two terms (`exp(s) .+ exp.(x)`),
# and of every undotted `f(x)` in a program that a source-reading backend translates.
# Native preparation asks by the type of `x`, which it computes once (`_rw_twice`).
# Such a backend knows the types of the program's names (`ctx.program.asks`). A name
# whose type it does not know is asked about by a helper, whose method it selects. So
# is a sum or product of names, their entries and fields, which is written twice then.
# Any other operand is read as authored.
function _rw_term(ctx::_RwContext, outer::_RwView, dotted::Bool, f, x)
    asks = ctx.program.asks
    asks !== false && outer.broadcast && !dotted || return (f, x)
    ctx.parts && return _rw_asked(:_rw_term_function, :_rw_term_operand, f, _rw_twice(ctx, x))
    number = asks isa _RwTypes ? _rw_number(x, asks) : nothing
    number === true && return (f, x)
    number === nothing && (_rw_site_operand(x) || _rw_plain_arithmetic(x)) ||
        return (GlobalRef(Base, :identity), Expr(:call, f, _rw_fresh(ctx, x)))
    _rw_asked(:_rk_term_function, :_rk_term_operand, f, (_rw_fresh(ctx, x), _rw_fresh(ctx, x)))
end
_rw_asked(g::Symbol, h::Symbol, f, (x, again)) =
    (Expr(:call, _rw_helper(g), f, x), Expr(:call, _rw_helper(h), f, again))
# `x` as the first and as a later operand of one call: a local of its own holds a value
# that is computed.
function _rw_twice(ctx::_RwContext, x)
    _rw_site_operand(x) && return (_rw_fresh(ctx, x), _rw_fresh(ctx, x))
    name = Symbol("#stable_term#", ctx.reads[] += 1)
    (Expr(:block, Expr(:local, Expr(:(=), name, x)), name), name)
end
function _rw_plain_arithmetic(x)
    x isa Union{Number,Symbol} && return true
    x isa Expr && length(x.args) >= 2 || return false
    x.head === :. && return _rw_plain_arithmetic(x.args[1]) && x.args[2] isa QuoteNode
    x.head === :ref && return _all_of(_rw_plain_arithmetic, x.args)
    x.head === :call || return false
    f = _rw_resolve(x.args[1], @__MODULE__)
    (f === (+) || f === (-) || f === (*)) && _all_of(_rw_plain_arithmetic, x.args[2:end])
end
@inline _rw_term_function(f, x::Number) = _RwFn(f)
@inline _rw_term_function(f, x) = _RwFn(identity)
@inline _rw_term_operand(f, x::Number) = x
@inline _rw_term_operand(f, x) = f(x)
@_record_source @inline _rk_term_function(f, x) = identity
@_record_source @inline _rk_term_function(f, x::Number) = f
@_record_source @inline _rk_term_operand(f, x) = f(x)
@_record_source @inline _rk_term_operand(f, x::Number) = x
# The rewritten call of a helper that reads such terms, each given as `(dotted, f, x)`,
# between the operands `before` and `after`.
function _rw_emit_terms(ctx::_RwContext, outer::_RwView, helper::Symbol, before, terms, after)
    operands = Any[before...]
    for (dotted, f, x) in terms
        append!(operands, _rw_term(ctx, outer, dotted, f, x))
    end
    _rw_emit(ctx, outer, helper, operands..., after...)
end
_rw_term_of((inner, x)) = (inner.broadcast, _rw_ref(inner.f), x)

# The types of a program's names, for a backend that knows those of its inputs. They
# are worked out when a rewrite first asks (`_rw_name_types`).
mutable struct _RwTypes
    const body::Any
    const inputs::Dict{Symbol,Any}
    names::Union{Nothing,Dict{Symbol,Any}}
    const made::Vector{Pair{Symbol,Any}}    # names given to operands since (`_rw_name!`)
end
_RwTypes(body, inputs) = _RwTypes(body, inputs, nothing, Pair{Symbol,Any}[])
# An entry of what a loop runs over.
struct _RwEntry
    range::Any
end
# Whether `x` is a number by the types of the names it reads, or `nothing` where
# they do not tell.
function _rw_number(x, asks::_RwTypes)
    T = _rw_type(x, asks)
    T === nothing ? nothing : T <: Number ? true : typeintersect(T, Number) === Union{} ? false : nothing
end
# The type of `x`, or `nothing` where it is not known.
function _rw_type(x, asks::_RwTypes)
    asks.names === nothing && (asks.names = _rw_name_types(asks.body, asks.inputs))
    foreach(((name, value),) -> asks.names[name] = _rw_type(value, asks.names), asks.made)
    empty!(asks.made)
    _rw_type(x, asks.names)
end
function _rw_type(x, types::Dict{Symbol,Any})
    x isa Symbol && return get(types, x, nothing)
    x isa QuoteNode && return Core.Typeof(x.value)
    x isa GlobalRef &&
        return isdefined(x.mod, x.name) && isconst(x.mod, x.name) ? Core.Typeof(getfield(x.mod, x.name)) : nothing
    if x isa _RwEntry
        T = _rw_type(x.range, types)
        return T === nothing ? nothing : _rw_known(eltype(T))
    end
    x isa Expr || return Core.Typeof(x)
    if x.head === :(=) && length(x.args) == 2 || x.head === :block && !isempty(x.args)
        return _rw_type(last(x.args), types)
    elseif x.head === :call
        # A name of the program is a value, not a function of the core's module.
        _symbol_haskey(types, x.args[1]) && return nothing
        f, inputs = _rw_resolve(x.args[1], @__MODULE__), Any[_rw_type(a, types) for a in x.args[2:end]]
    elseif x.head === :ref
        f, inputs = getindex, Any[_rw_type(a, types) for a in x.args]
    elseif x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        f, inputs = _rw_property, Any[_rw_type(x.args[1], types), Val{x.args[2].value}]
    else
        return nothing
    end
    f isa Union{Function,Type} && !_any_of(T -> T === nothing, inputs) || return nothing
    _rw_known(_inferred_recipe_type(f, inputs))
end
_rw_known(T) = T isa Type && T !== Union{} ? T : nothing
# `x.name`, which a type can define otherwise than its fields.
_rw_property(x, ::Val{name}) where {name} = getproperty(x, name)
# The types of the names of `body`, whose inputs have those in `inputs`; `nothing` is
# an unknown one. A name that `body` assigns has the type of all its assignments, and
# a loop's variable that of the entries. One that is bound in any other way, as by a
# tuple, an update or a closure, is unknown. Each assignment is looked at once, when all
# its operands have a type or are unknown. A name whose assignments do not agree becomes
# unknown, and with it every name that was assigned from it. A name in `declared` has the
# type given there, whatever it is assigned.
function _rw_name_types(body, inputs::Dict{Symbol,Any}, declared::Dict{Symbol,Any} = Dict{Symbol,Any}())
    types = Dict{Symbol,Any}(name => _rw_known(T) for (name, T) in inputs)
    writes = _rw_plain_writes!(Pair{Symbol,Any}[], body)
    others = Dict{Symbol,Int}()
    foreach(name -> others[name] = get(others, name, 0) + 1, _kernel_binders!(Symbol[], body, true))
    foreach(((name, _),) -> others[name] = get(others, name, 0) - 1, writes)
    foreach(((name, n),) -> n == 0 || (types[name] = nothing), others)
    merge!(types, declared)
    readers = Dict{Symbol,Vector{Int}}()
    waits = zeros(Int, length(writes))
    for (k, (_, value)) in enumerate(writes)
        reads = _rw_reads!(Dict{Symbol,Int}(), value isa _RwEntry ? value.range : value)
        for name in keys(reads)
            haskey(others, name) || continue
            push!(get!(() -> Int[], readers, name), k)
            haskey(types, name) || (waits[k] += 1)
        end
    end
    pending = Int[k for k in length(writes):-1:1 if waits[k] == 0]
    while !isempty(pending)
        name, value = writes[pop!(pending)]
        (haskey(declared, name) || get(types, name, Any) === nothing) && continue
        T = _rw_type(value, types)
        if !haskey(types, name)
            types[name] = T
            for k in get(readers, name, Int[])
                (waits[k] -= 1) == 0 && push!(pending, k)
            end
        elseif T === nothing || !(T <: types[name])
            dropped = Symbol[name]
            while !isempty(dropped)
                name = pop!(dropped)
                (haskey(declared, name) || types[name] === nothing) && continue
                types[name] = nothing
                for k in get(readers, name, Int[])
                    haskey(types, writes[k][1]) && push!(dropped, writes[k][1])
                end
            end
        end
    end
    foreach(name -> get!(types, name, nothing), keys(others))
    types
end
# The assignments `name = value` of `ex`, and its loops' variables. As in
# `_kernel_binders!`, `label`: `ex` stands in a tuple, `(name = value,)`.
function _rw_plain_writes!(writes, ex, label::Bool = false)
    ex isa Expr && !(ex.head in _RW_OPAQUE) && !(ex.head in _RW_CLOSURES) || return writes
    if ex.head === :for
        spec = ex.args[1]
        for s in (Meta.isexpr(spec, :block) ? spec.args : Any[spec])
            Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol && push!(writes, s.args[1] => _RwEntry(s.args[2]))
        end
        return _rw_plain_writes!(writes, ex.args[2])
    elseif ex.head === :local
        # `local x::T` converts what `x` is assigned, so `x` is unknown, as `x::T` is.
        _each(a -> Meta.isexpr(a, :(::)) && a.args[1] isa Symbol && push!(writes, a.args[1] => a), ex.args)
    end
    ex.head === :(=) && !label && ex.args[1] isa Symbol && push!(writes, ex.args[1] => ex.args[2])
    _each(a -> _rw_plain_writes!(writes, a, _symbol_in(ex.head, (:tuple, :parameters))), ex.args)
    writes
end

# A function operand (`_rw_ref`) of a dotted helper call as an immutable `_RwFn`.
_rw_dotted_operand(a) = a isa GlobalRef && _rw_resolve(a, @__MODULE__) isa Function ?
    Expr(:call, GlobalRef(@__MODULE__, :_RwFn), a) : a
# The function operand of an emitted helper call, as `_rw_ref` spelled it.
_rw_unwrap_fn(a) = a isa Expr && a.head === :call && length(a.args) == 2 &&
    _rw_resolve(a.args[1], @__MODULE__) === _RwFn ? a.args[2] : a

# The inner call of one operand when it is `f(x)` with `f` among `fs` and `x`
# readable at the site: `(view, x)`, else `nothing`.
function _rw_unary(a, ctx, env, outer, pred)
    inner, def = _rw_operand(a, ctx, env)
    inner === nothing && return nothing
    _rw_fits(outer, inner) && length(inner.args) == 1 && pred(inner.f) || return nothing
    x = only(inner.args)
    _rw_movable(x, def, ctx, env) || return nothing
    (inner, x)
end

# `c1 / (c2 + f(w))` with literal ones and `f` an exponential, as
# `(f, c1, c2, u, dotted)` with `u = -w`. The sum and the exponential are both of
# one number, or both dotted and fused, so that each entry of `w` has its own:
# `1 .+ exp(A)` reads the exponential of a matrix, and so does an `exp.(Ref(A))`
# that is an array before the sum reads it.
function _rw_sigmoid(a, ctx, env, outer)
    inner, def = _rw_operand(a, ctx, env)
    inner === nothing && return nothing
    _rw_fits(outer, inner) && inner.f === (/) && length(inner.args) == 2 &&
        _rw_one(inner.args[1]) || return nothing
    den = _rw_view(inner.args[2], ctx, env)
    den !== nothing && den.f === (+) && length(den.args) == 2 || return nothing
    dotted = den.broadcast
    !dotted || inner.broadcast && _rw_fused(inner.args[2]) || return nothing
    c2, e = _rw_one(den.args[1]) ? (den.args[1], den.args[2]) :
            _rw_one(den.args[2]) ? (den.args[2], den.args[1]) : (nothing, nothing)
    c2 === nothing && return nothing
    ev = _rw_view(e, ctx, env)
    ev !== nothing && _rw_is_exp(ev.f) && length(ev.args) == 1 && ev.broadcast == dotted &&
        (!dotted || _rw_fused(e)) || return nothing
    # `exp(-u)`, inline or through a name's definition (`v = -u; exp(v)`), reads `u`.
    # Not through `v = .-u; exp.(v)`: of a matrix in a `Ref`, `v` is the matrix.
    w = only(ev.args)
    neg, named = _rw_operand(w, ctx, env)
    if neg !== nothing && neg.f === (-) && length(neg.args) == 1 && neg.broadcast == dotted &&
       (!dotted || _rw_fused(w))
        u = only(neg.args)
        _rw_movable(u, def || named, ctx, env) && return (ev.f, inner.args[1], c2, u, dotted)
    end
    # Any other operand: `c1 / (c2 + exp(w))` is the logistic of `u = -w`,
    # negated where the site computes it, which is exact.
    _rw_movable(w, def, ctx, env) || return nothing
    minus = GlobalRef(Base, :-)
    u = dotted ? Expr(:call, GlobalRef(@__MODULE__, :_native_broadcasted), ctx.parts ? GlobalRef(@__MODULE__, :_rw_minus) : minus, w) :
        Expr(:call, minus, w)
    (ev.f, inner.args[1], c2, u, dotted)
end
# `-(1//2)` of unsigned numbers throws, and `exp(1//2)` reads the float.
@inline _rw_minus(w) = -w
@inline _rw_minus(w::Rational) = -float(w)
# A dotted call that is part of the broadcast around it, not an array of its own.
_rw_fused(ex) = Meta.isexpr(ex, :call) && _rw_is_broadcasted(_rw_resolve(ex.args[1], @__MODULE__))
# Around an undotted `1 + exp(-u)` a dotted call reads one number, or Julia throws.
function _rw_emit_sigmoid(ctx::_RwContext, outer::_RwView, helper::Symbol, (f, c1, c2, u, dotted))
    ctx.parts && outer.broadcast && !dotted || return _rw_emit(ctx, outer, helper, c1, c2, _rw_ref(f), u)
    Expr(:call, GlobalRef(@__MODULE__, :_native_broadcasted), GlobalRef(Base, :identity),
         _rw_emit(ctx, _RwView(outer.f, Any[], false), helper, c1, c2, _rw_ref(f), u))
end

# A tuple has no unary minus. Native programs can check at run time. A source
# backend keeps a known tuple as written. Where the type is unknown it keeps
# the written quotient, but still simplifies direct calls such as
# `log1p.(-logistic.(g(x)))` so they retain their digits in the tails.
function _rw_undotted_minus(ctx::_RwContext, u, f = nothing, source = nothing)
    asks = ctx.program.asks
    T = asks isa _RwTypes ? _rw_type(u, asks) : nothing
    # A native program can also rule out a tuple from an unmodified
    # parameter's declaration. In particular, keep the two logarithms of
    # p = logistic.(x::Vector) in one broadcast without materializing p.
    if asks === true && source isa Symbol && u isa Symbol && u in ctx.params
        T = get(_rw_origins(ctx).types, u, nothing)
    end
    T !== nothing && typeintersect(T, _RwNoMinus) === Union{} && return u
    if ctx.parts
        check = Expr(:call, GlobalRef(@__MODULE__, :_rw_negatable), _rw_fresh(ctx, u))
        f === nothing || push!(check.args, _rw_ref(f))
        source isa Symbol && push!(check.args, source)
        return check
    end
    asks isa _RwTypes || return u
    f === nothing && return nothing
    T !== nothing && T <: _RwNoMinus ? nothing : u
end
const _RwNoMinus = Union{Tuple,Broadcast.Broadcasted{<:Broadcast.Style{Tuple}}}
@inline _rw_negatable(u) = u
_rw_negatable(u::_RwNoMinus) = throw(MethodError(-, (Broadcast.materialize(u),)))
# Compute the entries before negating the tuple. An entry can itself
# throw, and the argument of the MethodError is the transformed tuple.
@inline _rw_negatable(u, f) = u
_rw_negatable(u::_RwNoMinus, f) = _rw_negatable(u, f, f.(u))
# A named broadcast has already run. Its constructor can return a
# different value on another call.
@inline _rw_negatable(u, f, p) = u
_rw_negatable(u::_RwNoMinus, f, p) = _RwTupleMinus(p, -p)
# A custom broadcast or unary minus can make this call succeed. Use its
# result literally, without applying the inner function again.
struct _RwTupleMinus{P,N}
    p::P
    negative::N
end
@inline _native_broadcasted(::typeof(_rk_log1p_neg_of), ::_RwFn, x::_RwTupleMinus) =
    _native_broadcasted(log1p, x.negative)
@inline _native_broadcasted(::typeof(_rk_log_odds_of), ::_RwFn, x::_RwTupleMinus) =
    _native_broadcasted(-, _native_broadcasted(log, x.p), _native_broadcasted(log1p, x.negative))

# Both the complement and the whole log odds can consume the minus in
# `log1p.(-p)`. Only an undotted minus acts on the result of the broadcast.
function _rw_negated_unary(neg, ctx, env, outer, pred, def = false)
    hit = _rw_unary(only(neg.args), ctx, env, outer, pred)
    hit !== nothing && _rw_movable(hit[2], def, ctx, env) || return nothing
    inner, x = hit
    inner.broadcast && !neg.broadcast || return hit
    u = _rw_undotted_minus(ctx, x, inner.f, only(neg.args))
    u === nothing ? nothing : (inner, u)
end

# --- the rules -----------------------------------------------------------------

# LogExpFunctions' `logistic`, or a package's own formulation of it, declared
# with `_metadata_function` (RKPPL's inverse link `_ppl_logistic`, whose
# reverse stays finite in both tails). The rewritten call names `logistic`
# (`_rw_ref`), whose helper methods compute the stable form without calling it.
_rw_logistic(f) = f === LogExpFunctions.logistic ||
    _runtime_call(_metadata_function, f) === LogExpFunctions.logistic
_rw_exp_or_logistic(f) = _rw_is_exp(f) || _rw_logistic(f)

# The type of a parameter, an alias, or a call over parameters and literals.
# Follow just these live definitions: a cell's indices may be broadcastable(1:n),
# and a saved operand is a copy of the value a helper returned. The copy's
# source supplies type evidence only. The reader still uses the saved name.
function _rw_index_type(x, ctx::_RwContext, env)
    origins = _rw_origins(ctx)
    for _ in 1:64
        x isa Symbol || break
        x in ctx.params && return get(origins.types, x, nothing)
        value = get(env, x, nothing)
        if value isa _RwOuter && _rw_is_operand_name(x)
            values = get(origins.values, x, nothing)
            values !== nothing && length(values) == 1 || return nothing
            x = _rw_copied(only(values), ctx)
        elseif Meta.isexpr(value, :call, 2) &&
               _rw_resolve(value.args[1], @__MODULE__) === Base.broadcastable
            x = value.args[2]
        else
            x = value
        end
    end
    x isa Int && return Int
    Meta.isexpr(x, :call) && !isempty(x.args) && !(x.args[1] isa Symbol) || return nothing
    view = _rw_view(x, ctx, env)
    view !== nothing && !view.broadcast && view.f isa Function &&
        _all_of(a -> a isa Number || (a isa Symbol && a in ctx.params), view.args) || return nothing
    _rw_type(Expr(:call, view.f, view.args...), origins.types)
end

# Guard only the log reader that substitutes x for a stored probability.
# A changed value must go to the original log, including its broadcast
# constructor. Keep the two branches lazy so an index is read only once.
_rw_log_conversions(ctx) = ctx.parts ? Any[] : nothing
@inline _rw_log_stored(x) = log(x)
@inline _rw_log_stored_dotted(x) = Base.broadcasted(log, x)
function _rw_checked_log(guards, outer, a, stable)
    (guards === nothing || isempty(guards)) && return stable
    any(g -> g === false, guards) && return nothing
    f = outer.broadcast ? :_rw_log_stored_dotted : :_rw_log_stored
    Expr(:if, foldr((a, b) -> Expr(:&&, a, b), guards), stable, Expr(:call, _rw_helper(f), a))
end

# log(p[i]) or log.(p[I]) where p = logistic.(x). Keep the index, including
# the native gather's bounds check, at the reader and use the same live
# operand as log.(p). Only ordinary dense vectors and integer indices are
# interchangeable here: a custom getindex or broadcast can change the values.
function _rw_log_index(outer::_RwView, a::Expr, ctx::_RwContext, env)
    if Meta.isexpr(a, :call, 3)
        a.args[1] isa Symbol && return nothing
        f = _rw_resolve(a.args[1], @__MODULE__)
        f === getindex || f === _IndexGather || f === _lane_gathered || return nothing
    elseif !Meta.isexpr(a, :ref, 2)
        return nothing
    end
    base, index = a.args[end-1], a.args[end]
    base isa Symbol || return nothing
    guards = _rw_log_conversions(ctx)
    inner, def = _rw_operand(base, ctx, env, guards)
    inner !== nothing && inner.broadcast && inner.f === LogExpFunctions.logistic &&
        length(inner.args) == 1 || return nothing
    x = only(inner.args)
    x isa Symbol && _rw_movable(x, def, ctx, env) || return nothing
    _rw_index_type(x, ctx, env) in (Vector{Float64}, Vector{Float32}) || return nothing
    parts = _rw_read_parts(index)
    if parts === nothing
        index isa Union{Int,Symbol} || return nothing
        T = _rw_index_type(index, ctx, env)
        T === Int || (outer.broadcast && T in (Vector{Int}, UnitRange{Int})) || return nothing
    else
        # A generated cell read gives one entry of the plate argument.
        call = parts[2]
        _rw_pure_read(index, ctx, env) && length(call.args) == 3 &&
            _rw_index_type(call.args[2], ctx, env) in (Vector{Int}, UnitRange{Int}) || return nothing
    end
    read = a.head === :ref ? Expr(:ref, x, index) : Expr(:call, a.args[1], x, index)
    stable = _rw_emit(ctx, outer, :_rk_log_of, _rw_ref(inner.f), read)
    _rw_checked_log(guards, outer, a, stable)
end

# `log(…)`.
function _rw_rule_log(outer::_RwView, ctx, env)
    length(outer.args) == 1 || return nothing
    a = only(outer.args)
    if a isa Expr && ctx.program.asks === true
        indexed = _rw_log_index(outer, a, ctx, env)
        indexed === nothing || return indexed
    end
    # log(sum(exp.(x)))
    if !outer.broadcast
        inner, def = _rw_operand(a, ctx, env)
        if inner !== nothing && !inner.broadcast && inner.f === sum && length(inner.args) == 1
            hit = _rw_unary(only(inner.args), ctx, env, _RwView(sum, Any[], true), _rw_is_exp)
            if hit !== nothing && hit[1].broadcast && _rw_movable(hit[2], def, ctx, env)
                return _rw_emit(ctx, outer, :_rk_log_sum_of, _rw_ref(hit[1].f), hit[2])
            end
        end
    end
    guards = _rw_log_conversions(ctx)
    inner, def = _rw_operand(a, ctx, env, guards)
    inner === nothing && return nothing
    _rw_fits(outer, inner) || return nothing
    if inner.f === (+) && length(inner.args) == 2
        p, q = inner.args
        # log(exp(a) + exp(b))
        hp = _rw_unary(p, ctx, env, outer, _rw_is_exp)
        hq = _rw_unary(q, ctx, env, outer, _rw_is_exp)
        if hp !== nothing && hq !== nothing && _rw_movable(hp[2], def, ctx, env) &&
           _rw_movable(hq[2], def, ctx, env)
            return _rw_emit_terms(ctx, outer, :_rk_log_add_of, (), (_rw_term_of(hp), _rw_term_of(hq)), ())
        end
        # log(1 + exp(x)), log(1 + y)
        c, y = _rw_one(p) ? (p, q) : _rw_one(q) ? (q, p) : (nothing, nothing)
        c === nothing && return nothing
        hy = _rw_unary(y, ctx, env, outer, _rw_is_exp)
        if hy !== nothing && _rw_movable(hy[2], def, ctx, env)
            return _rw_emit_around(ctx, outer, :_rk_log_one_plus_of, (c,), hy)
        end
        _rw_movable(y, def, ctx, env) || return nothing
        return _rw_emit(ctx, outer, :_rk_log_one_plus, c, y)
    elseif inner.f === (-) && length(inner.args) == 2 && _rw_one(inner.args[1])
        # log(1 - logistic(x)), log(1 - exp(x))
        hy = _rw_unary(inner.args[2], ctx, env, outer, _rw_exp_or_logistic)
        hy !== nothing && _rw_movable(hy[2], def, ctx, env) || return nothing
        return _rw_emit_around(ctx, outer, :_rk_log_one_minus_of, (inner.args[1],), hy)
    elseif inner.f === _rk_one_minus_of && length(inner.args) == 3
        # The same, read through a statement this pass already rewrote
        # (`q = 1 - logistic(x)` before `log(q)`).
        c, g, x = inner.args
        term = Meta.isexpr(g, :call, 3) && _rw_resolve(g.args[1], @__MODULE__) === _rk_term_function
        term && ((g, x) = g.args[2:3])
        g = _rw_resolve(_rw_unwrap_fn(g), @__MODULE__)
        _rw_exp_or_logistic(g) && _rw_movable(x, def, ctx, env) || return nothing
        return _rw_emit_around(ctx, outer, inner.broadcast && !term, :_rk_log_one_minus_of, (c,), _rw_ref(g), x)
    elseif inner.f === identity && inner.broadcast && length(inner.args) == 1
        # The same for one number's `1 .- logistic(x)`, computed once (`_rw_once`).
        once = _rw_view(only(inner.args), ctx, env)
        once !== nothing && once.f === _rw_once &&
            _rw_resolve(once.args[1], @__MODULE__) === _rk_one_minus_of || return nothing
        g, x = _rw_resolve(once.args[4], @__MODULE__), once.args[5]
        _rw_exp_or_logistic(g) && _rw_movable(x, def, ctx, env) || return nothing
        return _rw_emit_around(ctx, outer, false, :_rk_log_one_minus_of, (only(once.args[3].args),),
                               _rw_ref(g), x)
    elseif inner.f === (/) && length(inner.args) == 2
        # log(1 / (1 + exp(-u)))
        s = _rw_sigmoid(a, ctx, env, outer)
        s === nothing && return nothing
        return _rw_emit_sigmoid(ctx, outer, :_rk_log_sigmoid, s)
    elseif (inner.f === (*) || inner.f === _native_mul) && length(inner.args) == 2 &&
           any(_rw_one, inner.args)
        # log(1.0 * exp(x)), log(1.0 * logistic(x)): a law's argument behind
        # RKPPL's Float64 port (todo 0y7sma9).
        c, y = _rw_one(inner.args[1]) ? (inner.args[1], inner.args[2]) : (inner.args[2], inner.args[1])
        hy = _rw_unary(y, ctx, env, outer, _rw_exp_or_logistic)
        hy !== nothing && _rw_movable(hy[2], def, ctx, env) || return nothing
        return _rw_emit_around(ctx, outer, :_rk_log_unit_of, (c,), hy)
    elseif length(inner.args) == 1 && _rw_exp_or_logistic(inner.f)
        x = only(inner.args)
        _rw_movable(x, def, ctx, env) || return nothing
        if ctx.parts && outer.broadcast && inner.broadcast && inner.f === LogExpFunctions.logistic &&
           (def || !_rw_fused(a))
            # An inlined reader can bind an argument to a name (`let q = p`).
            # Use its live source so that the last read walk sees all uses of p.
            # A typed alias can convert that source at its own assignment.
            _rw_site_operand(x) || return nothing
            p = a
            while p isa Symbol && get(env, p, nothing) isa Symbol
                _rw_converts(ctx, p) && break
                p = env[p]
            end
            x = Expr(:call, _rw_helper(:_RwStoredLogistic), _rw_fresh(ctx, x), p)
            stable = _rw_emit_of(ctx, outer, inner, :_rk_log_of, (), x, ())
            return _rw_checked_log(guards, outer, a, stable)
        end
        return _rw_emit_of(ctx, outer, inner, :_rk_log_of, (), x, ())
    end
    nothing
end

# `log1p(…)`.
function _rw_rule_log1p(outer::_RwView, ctx, env)
    length(outer.args) == 1 || return nothing
    a = only(outer.args)
    hit = _rw_unary(a, ctx, env, outer, _rw_is_exp)
    hit === nothing || return _rw_emit_of(ctx, outer, hit[1], :_rk_log1p_of, (), hit[2], ())
    neg, def = _rw_operand(a, ctx, env)
    neg !== nothing && _rw_fits(outer, neg) && neg.f === (-) && length(neg.args) == 1 ||
        return nothing
    b = only(neg.args)
    # log1p(-(1 / (1 + exp(-u))))
    s = _rw_sigmoid(b, ctx, env, outer)
    if s !== nothing && _rw_movable(s[4], def, ctx, env)
        f, c1, c2, u, dotted = s
        dotted && !neg.broadcast && (u = _rw_undotted_minus(ctx, u))
        u === nothing || return _rw_emit_sigmoid(ctx, outer, :_rk_log1m_sigmoid, (f, c1, c2, u, dotted))
    end
    # log1p(-logistic(x)), log1p(-exp(x))
    hit = _rw_negated_unary(neg, ctx, env, outer, _rw_exp_or_logistic, def)
    hit === nothing ? nothing : _rw_emit_around(ctx, outer, :_rk_log1p_neg_of, (), hit)
end

# `logit(…)`.
function _rw_rule_logit(outer::_RwView, ctx, env)
    length(outer.args) == 1 || return nothing
    hit = _rw_unary(only(outer.args), ctx, env, outer, _rw_logistic)
    hit === nothing ? nothing : _rw_emit_of(ctx, outer, hit[1], :_rk_logit_of, (), hit[2], ())
end

# `exp(log(p))` with `p` from a non-negative producer.
function _rw_rule_exp(outer::_RwView, ctx, env)
    length(outer.args) == 1 || return nothing
    hit = _rw_unary(only(outer.args), ctx, env, outer, f -> f === log)
    hit === nothing && return nothing
    p = hit[2]
    producer, _ = _rw_operand(p, ctx, env)
    # Dotted, only entry by entry: `log(P)` and `exp(A)` of matrices are not.
    producer !== nothing && _rw_fits(outer, producer) && _rw_ref(producer.f) !== nothing &&
        (!outer.broadcast || hit[1].broadcast && producer.broadcast) &&
        (producer.f isa _RwNonNegative || _rw_logistic(producer.f)) || return nothing
    _rw_emit(ctx, outer, :_rk_exp_log_of, _rw_ref(producer.f), p)
end

# Match the function by identity, including a distribution package's owned
# loggamma derivative graph. A user function with the same name is unrelated.
_rw_loggamma(f) = nothing

function _rw_gamma_step(outer, high, low, fref, reverse, ctx, env)
    base = only(low.args)
    _rw_available(base, ctx, env) || return nothing
    shift = _rw_view(only(high.args), ctx, env)
    shift !== nothing && shift.f === (+) && length(shift.args) == 2 &&
        high.broadcast == low.broadcast == shift.broadcast == outer.broadcast || return nothing
    x, y = shift.args
    same(z) = typeof(z) === typeof(base) && isequal(z, base)
    count_first = !same(x)
    count_first && !same(y) && return nothing
    count = count_first ? x : y
    _rw_available(count, ctx, env) || return nothing
    _rw_emit(ctx, outer, :_rk_gamma_increment, fref, base, count, count_first, reverse)
end

# `a - b`: `exp(x) - 1`, `1 - logistic(x)`, `1 - exp(x)`, and the log-odds
# `log(p) - log1p(-p)` of `p = logistic(x)`.
function _rw_rule_minus(outer::_RwView, ctx, env)
    length(outer.args) == 2 || return nothing
    a, b = outer.args
    if _rw_one(b)
        hit = _rw_unary(a, ctx, env, outer, _rw_is_exp)
        hit === nothing || return _rw_emit_of(ctx, outer, hit[1], :_rk_minus_one_of, (), hit[2], (b,))
    end
    if _rw_one(a)
        hit = _rw_unary(b, ctx, env, outer, _rw_exp_or_logistic)
        hit === nothing || return _rw_emit_of(ctx, outer, hit[1], :_rk_one_minus_of, (a,), hit[2], ())
    end
    la = _rw_view(a, ctx, env)
    lb = _rw_view(b, ctx, env)
    if la !== nothing && lb !== nothing && la.f === lb.f &&
            (fref = _runtime_call(_rw_loggamma, la.f)::Union{Nothing,GlobalRef}) !== nothing &&
            length(la.args) == length(lb.args) == 1 &&
            _rw_fits(outer, la) && _rw_fits(outer, lb)
        step = _rw_gamma_step(outer, la, lb, fref, false, ctx, env)
        step === nothing || return step
        step = _rw_gamma_step(outer, lb, la, fref, true, ctx, env)
        step === nothing || return step
    end
    la !== nothing && lb !== nothing && la.f === log && lb.f === log1p &&
        length(la.args) == 1 && length(lb.args) == 1 && _rw_fits(outer, la) &&
        _rw_fits(outer, lb) || return nothing
    p = only(la.args)
    neg = _rw_view(only(lb.args), ctx, env)
    neg !== nothing && neg.f === (-) && length(neg.args) == 1 && only(neg.args) == p ||
        return nothing
    hit = _rw_negated_unary(neg, ctx, env, outer, _rw_logistic)
    hit === nothing ? nothing : _rw_emit(ctx, outer, :_rk_log_odds_of, _rw_ref(hit[1].f), hit[2])
end

# The same unit product occurs in the denominator of a division and in
# the shared reciprocal that the summed-plate pass lifts out of its loop.
function _rw_unit_exp(a, ctx, env, outer)
    inner, def = _rw_operand(a, ctx, env)
    inner !== nothing && _rw_fits(outer, inner) &&
        (inner.f === (*) || inner.f === _native_mul) && length(inner.args) == 2 ||
        return nothing
    unit_first = _rw_one(inner.args[1])
    unit_first || _rw_one(inner.args[2]) || return nothing
    c, y = unit_first ? (inner.args[1], inner.args[2]) : (inner.args[2], inner.args[1])
    hit = _rw_unary(y, ctx, env, outer, _rw_is_exp)
    hit !== nothing && _rw_movable(hit[2], def, ctx, env) || return nothing
    product = inner.broadcast ? (unit_first ? :_rw_unit_left_dotted : :_rw_unit_right_dotted) :
        unit_first ? :_rw_unit_left : :_rw_unit_right
    (; c, f = _rw_ref(hit[1].f), x = hit[2], unit_first, product, dotted = hit[1].broadcast)
end
# How the author spells that product, for an `f(x)` that is no number: with the
# one to its left or right, and with a dot or without. Of a number, the call is
# the shared part of a division by the product (`_rk_unit_half_scale`).
struct _RwUnitProduct{Left,Dotted} <: Function end
const _rw_unit_left = _RwUnitProduct{true,false}()
const _rw_unit_right = _RwUnitProduct{false,false}()
const _rw_unit_left_dotted = _RwUnitProduct{true,true}()
const _rw_unit_right_dotted = _RwUnitProduct{false,true}()
@inline (::_RwUnitProduct{true,false})(c, e) = c * e
@inline (::_RwUnitProduct{false,false})(c, e) = e * c
@inline (::_RwUnitProduct{true,true})(c, e) = _native_broadcasted(*, c, e)
@inline (::_RwUnitProduct{false,true})(c, e) = _native_broadcasted(*, e, c)
@inline (::_RwUnitProduct)(c, f, x::Number) = _rk_unit_half_scale(c, f, x)
@inline (product::_RwUnitProduct)(c, f, x) = product

# `inv(exp(x))`, `y / exp(x)`, `exp(x)^k`, `sqrt(exp(x))`.
function _rw_rule_inv(outer::_RwView, ctx, env)
    length(outer.args) == 1 || return nothing
    hit = _rw_unary(only(outer.args), ctx, env, outer, _rw_is_exp)
    hit === nothing || return _rw_emit_of(ctx, outer, hit[1], :_rk_inv_of, (), hit[2], ())
    unit = _rw_unit_exp(only(outer.args), ctx, env, outer)
    unit === nothing && return nothing
    ctx.parts && outer.broadcast && !unit.dotted || return _rw_emit(
        ctx, outer, :_rk_inv_of, _rw_term(ctx, outer, unit.dotted, unit.f, unit.x)..., unit.c, unit.unit_first)
    Expr(:call, GlobalRef(@__MODULE__, :_native_broadcasted), GlobalRef(Base, :identity),
         Expr(:call, GlobalRef(@__MODULE__, :_rw_unit_inverse), _rw_helper(unit.product),
              unit.c, unit.f, _rw_fresh(ctx, unit.x)))
end
# `inv.(c * f(x))`: as `_rw_once`, once for a number `x`.
@inline _rw_unit_inverse(::_RwUnitProduct{Left}, c, f, x::Number) where {Left} = _rk_inv_of(f, x, c, Left)
@inline _rw_unit_inverse(product, c, f, x) = _native_broadcasted(inv, product(c, f(x)))
# A dotted division by one number's exponential, with what its entries share as
# one more operand of the broadcast, computed once. An exponent that is a name, an
# entry or a literal is written in that part again. The value of a computed one
# (`exp(2s + 1)`, which can be a matrix, or `exp(dot(a, b))`) goes to `_rw_shared`,
# which reads it twice. For a backend, a sum or product of known numbers is written
# in that part again too, as it repeats no work.
# A backend with broadcasts of its own reads no method of `_native_broadcasted` for a
# matrix `x`: where its types (`asks`) do not make `x` a number, the operands ask, as
# those of `_rw_term` do.
function _rw_shared_emit(ctx::_RwContext, env, outer::_RwView, helper::Symbol, part::Symbol, operands...)
    x = last(operands)
    types = ctx.program.asks
    number = types isa _RwTypes && (_rw_site_operand(x) || _rw_movable_arithmetic(x, ctx, env)) &&
             _rw_number(x, types) === true
    number && helper === :_rk_div_by_unit_half_of && (part = :_rk_unit_half_scale)
    if types isa _RwTypes && !number
        f, (first, again) = operands[end - 1], _rw_twice(ctx, x)
        terms = _rw_asked(:_rw_term_function, :_rw_term_operand, f, (first, again))
        once = Expr(:call, GlobalRef(@__MODULE__, :_RwFn), Expr(:call, _rw_helper(part), _slice(operands, 1:length(operands) - 1)..., again))
        return _rw_emit(ctx, outer, helper, outer.args[1], _slice(operands, 1:length(operands) - 2)..., terms..., once)
    end
    number || _rw_site_operand(x) ||
        return Expr(:call, GlobalRef(@__MODULE__, :_rw_shared), _rw_helper(helper), _rw_helper(part),
                    _rw_fresh(ctx, outer.args[1]), operands...)
    once = Expr(:call, GlobalRef(@__MODULE__, :_RwFn),
                Expr(:call, _rw_helper(part), map(a -> _rw_fresh(ctx, a), operands)...))
    _rw_emit(ctx, outer, helper, outer.args[1], operands..., once)
end
@inline _rw_shared(helper, part, y, f, x::Number) =
    _native_broadcasted(helper, y, _rw_shared_operand(f), x, _RwFn(part(f, x)))
@inline _rw_shared(helper, part, y, c, f, x::Number) =
    _native_broadcasted(helper, y, c, _rw_shared_operand(f), x, _RwFn(part(c, f, x)))
@inline _rw_shared(helper, part, y, f, x) = _native_broadcasted(/, y, f(x))
@inline _rw_shared(helper, part, y, c, f, x) = _native_broadcasted(/, y, _rw_unit_left(c, f(x)))
@inline _rw_shared(helper, product::_RwUnitProduct, y, c, f, x) = _native_broadcasted(/, y, product(c, f(x)))
@inline _rw_shared(helper, product::_RwUnitProduct, y, c, f, x::Number) =
    _native_broadcasted(helper, y, c, _rw_shared_operand(f), x, _RwFn(product(c, f, x)))
# Of a square matrix `x`, `y ./ exp(x)` reads the entries of the matrix exponential,
# which no entry of `x` gives: the division stays as written. In a dotted call
# these two helpers stand only for a division by an undotted `f(x)`, alone or in
# a unit product, whose shared part is one `_RwFn`. In `Y ./ exp.(u)` with one scale
# per row that part is an array (`_nonalloc_spread_operands!`), and `f` is dotted.
@inline _native_broadcasted(helper::typeof(_rk_div_by_half_of), y, f::_RwFn, x, half::_RwFn) =
    x isa Number ? Base.broadcasted(helper, y, f, x, half) : _native_broadcasted(/, y, f[](x))
@inline _native_broadcasted(helper::typeof(_rk_div_by_unit_half_of), y, c, f::_RwFn, x, half::_RwFn) =
    x isa Number ? Base.broadcasted(helper, y, c, f, x, half) :
        _native_broadcasted(/, y, something(half[], _rw_unit_left)(c, f[](x)))
@inline _rw_shared_operand(x) = x
@inline _rw_shared_operand(f::Function) = _RwFn(f)

# `x`, or when it is `nothing` what `alternative()` gives.
_rw_or(x, alternative) = x === nothing ? alternative() : x
# `lazy` is the context around a lazy denominator's choice
# (`_rw_div_conditional`), whose arm is `outer`: around the outermost one where
# a choice stands in an arm of another.
function _rw_rule_div(outer::_RwView, ctx, env; lazy = nothing)
    length(outer.args) == 2 || return nothing
    around = lazy === nothing ? ctx : lazy
    conditional = _rw_div_conditional(outer, ctx, env, around)
    conditional === nothing || return conditional
    hit = _rw_unary(outer.args[2], ctx, env, outer, _rw_is_exp)
    if hit === nothing
        unit = _rw_unit_exp(outer.args[2], ctx, env, outer)
        unit === nothing && return nothing
        (; c, f, x) = unit
        ctx.parts && outer.broadcast && !unit.dotted && return _rw_shared_emit(
            ctx, env, outer, :_rk_div_by_unit_half_of,
            unit.product === :_rw_unit_left ? :_rk_unit_half_scale : unit.product, c, f, x)
        outer.broadcast && return _rw_emit(ctx, outer, :_rk_div_by_unit_of, outer.args[1], c,
                                           _rw_term(ctx, outer, unit.dotted, f, x)...)
        # The reciprocal before the nearest plate's cells, read by the cells
        # of that plate's copy where it is finite (`_rk_div_by_unit_scale`,
        # `_rw_plate_version`).
        operands = Any[c, f, x]
        part = outer.broadcast ? nothing :
            _rw_plate_version(around, env, :_rk_div_by_unit_scale, operands)
        half = part === nothing && lazy === nothing && !outer.broadcast ?
            _rw_loop_half(ctx, env, :_rk_unit_half_scale, operands) : nothing
        half === nothing ||
            return _rw_emit(ctx, outer, :_rk_div_by_unit_half_of, outer.args[1], c, f, x, half)
        half = part === nothing && lazy === nothing && !outer.broadcast ?
            _rw_arm_half(ctx, env, :_rk_unit_finite_half_scale, operands) : nothing
        half === nothing ||
            return _rw_emit(ctx, outer, :_rk_div_by_unit_finite_half_of, outer.args[1], c, f, x, half)
        return part === nothing ?
            _rw_emit(ctx, outer, :_rk_div_by_unit_of, outer.args[1], c, f, x) :
            _rw_emit(ctx, outer, :_rk_div_by_unit_of, outer.args[1], c, f, x, part)
    end
    f, x = _rw_ref(hit[1].f), hit[2]
    ctx.parts && outer.broadcast && !hit[1].broadcast && return _rw_shared_emit(
        ctx, env, outer, :_rk_div_by_half_of, :_rk_half_scale, f, x)
    outer.broadcast &&
        return _rw_emit_terms(ctx, outer, :_rk_div_by_of, (outer.args[1],), (_rw_term_of(hit),), ())
    # Before the nearest plate's cells, as for a unit-scaled reciprocal above.
    scale = outer.broadcast ? nothing :
        _rw_plate_version(around, env, :_rk_div_by_finite_scale, Any[f, x])
    half = scale === nothing && lazy === nothing && !outer.broadcast ?
        _rw_loop_half(ctx, env, :_rk_half_scale, Any[f, x]) : nothing
    half === nothing ||
        return _rw_emit(ctx, outer, :_rk_div_by_half_of, outer.args[1], f, x, half)
    half = scale === nothing && lazy === nothing && !outer.broadcast ?
        _rw_arm_half(ctx, env, :_rk_finite_half_scale, Any[f, x]) : nothing
    half === nothing ||
        return _rw_emit(ctx, outer, :_rk_div_by_finite_half_of, outer.args[1], f, x, half)
    scale === nothing ? _rw_emit(ctx, outer, :_rk_div_by_of, outer.args[1], f, x) :
        _rw_emit(ctx, outer, :_rk_div_by_of, outer.args[1], f, x, scale)
end

# Distribute a division over its inline lazy denominator only when an arm
# has a stable rewrite. Evaluate the numerator first and once, as the call
# did, and retain the condition and each denominator inside its own arm.
# No arm's reciprocal may move before this choice, except an exponential's,
# unit-scaled or not, in the copy of the plate where it is finite
# (`_rk_div_by_unit_scale`, `_rk_div_by_finite_scale`, `_rw_versioned_loop`):
# the cells that select its arm then read it, and the others never use it.
# `around` is the context in which the cell chooses: an arm that chooses again
# passes it on, since the context of an arm hides the plate.
function _rw_div_conditional(outer::_RwView, ctx, env, around)
    outer.broadcast && return nothing
    denominator = outer.args[2]
    denominator isa Expr && denominator.head === :if && length(denominator.args) == 3 ||
        return nothing
    arms = Any[]
    for arm in denominator.args[2:3]
        statements = arm isa Expr && arm.head === :block ?
            Any[a for a in arm.args if !(a isa LineNumberNode)] : Any[arm]
        length(statements) == 1 || return nothing
        push!(arms, only(statements))
    end
    name = Symbol("#stable_numerator#", ctx.reads[] += 1)
    localctx = _RwContext(ctx.recipes, ctx.counts, ctx.params, ctx.reads,
                          ctx.hoisted, _RwLoop[_rw_barrier()], ctx.parts,
                          ctx.vectorize_cells, ctx.named, ctx.program)
    rewritten = Any[_rw_rule_div(_RwView(/, Any[name, arm], false), localctx, env; lazy = around)
                    for arm in arms]
    all(isnothing, rewritten) && return nothing
    results = Any[r === nothing ? Expr(:call, GlobalRef(Base, :/), name, arm) : r
                  for (r, arm) in zip(rewritten, arms)]
    Expr(:let, Expr(:block, Expr(:(=), name, outer.args[1])),
         Expr(:if, denominator.args[1], results...))
end

# Recognize only RK's own cell loops. Their domain is CartesianIndices over
# prepared axes, so checking emptiness adds no user iterator calls. SIMD's
# generated control flow is scaffolding, whereas branches in the cell body
# remain semantic boundaries for lifting. A reduction grouped by index runs
# and the flat loop it keeps (`_index_run_arms`) are one plate: each arm runs
# the same cells over the same axes, so one prelude before their conditional
# serves both, and a run loop is never a barrier inside its own plate (snag
# radon-slope-valu-0c41c09b).
function _rw_plate_loop(ex::Expr)
    arms = _index_run_arms(ex)
    if arms !== nothing
        axes, index, grouped, flat = arms
        replace = rewritten -> Expr(:if, ex.args[1],
            _rw_with_cell(ex.args[2], index, rewritten[1]),
            _rw_with_cell(ex.args[3], index, rewritten[2]))
        return (; axes, index, bodies = Any[grouped, flat], simd = true, replace)
    end
    simd = _index_run_simd_plate(ex)
    if simd !== nothing
        axes, index, body = simd
        replace = rewritten -> _rw_with_cell(ex, index, only(rewritten))
        return (; axes, index, bodies = Any[body], simd = true, replace)
    end
    ex.head === :for && length(ex.args) == 2 || return nothing
    binding = ex.args[1]
    _rw_assignment(binding) === nothing && return nothing
    domain = binding.args[2]
    _index_run_call(domain, GlobalRef(@__MODULE__, :_plate_cells), 1) || return nothing
    indices = domain.args[2]
    _index_run_call(indices, GlobalRef(Base, :CartesianIndices), 1) || return nothing
    (; axes = indices.args[2], index = binding.args[1], bodies = Any[ex.args[2]], simd = false,
       replace = rewritten -> Expr(:for, binding, only(rewritten)))
end

# `ex` with the statements after its cell's `index = …` replaced by those of
# `rewritten`.
function _rw_with_cell(ex::Expr, index::Symbol, rewritten::Expr)
    _index_run_replace(ex) do node
        node.head === :block || return node
        statements = Any[a for a in node.args if !(a isa LineNumberNode)]
        isempty(statements) && return node
        first_statement = first(statements)
        _rw_assignment(first_statement) !== nothing &&
            first_statement.args[1] === index || return node
        Expr(:block, first_statement, rewritten.args...)
    end
end

# The assignment counts a plate cell's statements see: a name the cell assigns
# once, and never reads before that assignment, is a definition inside the
# cell however often the program assigns it elsewhere (a summed plate's
# factored loop and its own loop spell one cell twice,
# `summed_plate_factors.jl`). A name a cell carries to the next
# (`total = add(total, term)`) never is.
function _rw_cell_counts(body, counts::Dict{Symbol,Int}, writes::_RwWrites)
    cell = _rw_count!(Dict{Symbol,Int}(), body, _rw_apart(writes))
    isempty(cell) && return counts
    carried = Set{Symbol}()
    seen = (names = Set{Symbol}(), added = Symbol[])
    _rw_cell_carried!(carried, seen, cell, body)
    merged = copy(counts)
    for (name, k) in cell
        merged[name] = k == 1 && !(name in carried) ? 1 : max(k, 2)
    end
    merged
end

# A cell can contain many inlined sources. Undo only the names each adds
# instead of copying the growing set of earlier assignments at every `let`.
function _rw_cell_seen!(seen, name::Symbol)
    name in seen.names && return
    push!(seen.names, name)
    push!(seen.added, name)
end
function _rw_cell_restore!(seen, mark)
    while length(seen.added) > mark
        delete!(seen.names, pop!(seen.added))
    end
end

# Reads before assignment in execution order. An embedded branch arm is one
# expression in the cell, but its local definitions still precede their uses.
# Only definitions reached on both arms are available after a conditional.
function _rw_cell_carried!(carried, seen, cell, ex)
    if ex isa Expr && ex.head === :block
        for st in ex.args
            _rw_cell_carried!(carried, seen, cell, st)
        end
        return
    elseif ex isa Expr && ex.head === :(=) && ex.args[1] isa Symbol
        _rw_cell_carried!(carried, seen, cell, ex.args[2])
        _rw_cell_seen!(seen, ex.args[1])
        return
    elseif ex isa Expr && ex.head in (:if, :elseif) && length(ex.args) in (2, 3)
        _rw_cell_carried!(carried, seen, cell, ex.args[1])
        mark = length(seen.added)
        _rw_cell_carried!(carried, seen, cell, ex.args[2])
        yes = seen.added[mark+1:end]
        _rw_cell_restore!(seen, mark)
        length(ex.args) == 2 && return
        _rw_cell_carried!(carried, seen, cell, ex.args[3])
        filter!(name -> name in seen.names, yes)
        _rw_cell_restore!(seen, mark)
        foreach(name -> _rw_cell_seen!(seen, name), yes)
        return
    elseif ex isa Expr && ex.head === :let && length(ex.args) == 2
        mark = length(seen.added)
        _rw_cell_carried!(carried, seen, cell, ex.args[1])
        _rw_cell_carried!(carried, seen, cell, ex.args[2])
        _rw_cell_restore!(seen, mark)
        return
    end
    for name in keys(_rw_reads!(Dict{Symbol,Int}(), ex))
        haskey(cell, name) && !(name in seen.names) && push!(carried, name)
    end
    for name in keys(_rw_count!(Dict{Symbol,Int}(), ex))
        _rw_cell_seen!(seen, name)
    end
    nothing
end

function _rw_plate_expr(ex, plate, ctx, scope)
    assigned = _rw_assigned(scope.writes, ex)
    loop = _RwLoop(_rw_steady(assigned, ctx, scope),
                   Dict{Any,Symbol}(), Any[], true, Pair{Symbol,Symbol}[], nothing, false, Set{Symbol}())
    push!(ctx.loops, loop)
    mark = _rw_mark(scope)
    # A name the loop assigns has no definition from before it, and no
    # definition from before it reads such a name.
    for name in assigned
        haskey(scope.defs, name) && _rw_set!(scope, name, _RwAbsent())
    end
    _rw_enter_loop!(scope, ctx, assigned, ctx.hoisted)
    # The extracted cell body starts after SIMD's index assignment. Keep the
    # index readable by existing cell-read rewrites, but never loop-invariant.
    _rw_set!(scope, plate.index, nothing)
    # Every arm's cells share the loop's one prelude.
    rewritten = Any[_rw_inner_scope(body,
                                    _RwContext(ctx.recipes, _rw_cell_counts(body, ctx.counts, scope.writes),
                                               ctx.params, ctx.reads, ctx.hoisted, ctx.loops,
                                               ctx.parts, ctx.vectorize_cells, ctx.named,
                                               ctx.program),
                                    scope) for body in plate.bodies]
    _rw_restore!(scope, mark)
    pop!(ctx.loops)
    # Before the cell's vector forms are chosen: they read its final statements.
    _each(body -> _rw_restore_named!(body, ctx), rewritten)
    if ctx.vectorize_cells && plate.simd
        # Native tables hold each recipe's callable; the nonallocating
        # lowering also appends its decomposition steps as callables directly.
        function callable(callee)
            k = _callable_slot(callee)
            k !== nothing && 1 <= k <= length(ctx.recipes) || return nothing
            r = ctx.recipes[k]
            Some(r isa Recipe ? _recipe_table_entry(r) : r)
        end
        for k in eachindex(rewritten)
            rewritten[k] = _vectorize_cell(rewritten[k], callable)
        end
    end
    result = plate.replace(rewritten)
    isempty(loop.prelude) && return result
    isempty(loop.versions) || (result = _rw_versioned_loop(result, ex, loop, ctx))
    has_cells = Expr(:call, GlobalRef(Base, :!), Expr(:call, GlobalRef(Base, :isempty),
        Expr(:call, GlobalRef(Base, :CartesianIndices), plate.axes)))
    Expr(:if, has_cells, Expr(:block, loop.prelude..., result))
end
# `f(x)^k` as `exp(k * x)` only for a power below 1, where it keeps a finite
# value and slope beyond `exp(x)`'s range. Above 1 it overflows at a smaller
# `x` than the authored power's operands do, so where the program discards
# the power (an unselected arm, a factor its plate does not use), reverse mode
# would multiply its zero adjoint by an infinite slope, NaN where the authored
# derivative is 0; and it extends no range there. The power 0 is 1 for every
# `x`, where `0 * x` is NaN at an infinite or NaN one.
_rw_fused_power(k::Real) = k < 1 && !iszero(k)
function _rw_rule_pow(outer::_RwView, ctx, env)
    length(outer.args) == 2 || return nothing
    k = outer.args[2]
    k isa Union{Int,Float64} && _rw_fused_power(k) || return nothing
    hit = _rw_unary(outer.args[1], ctx, env, outer, _rw_is_exp)
    hit === nothing && return nothing
    power = k isa Int ? Expr(:call, GlobalRef(Base, :Val), k) : k
    _rw_emit_of(ctx, outer, hit[1], :_rk_pow_of, (), hit[2], (power,); authored = (k,))
end
function _rw_rule_literal_pow(outer::_RwView, ctx, env)
    length(outer.args) == 3 || return nothing
    _rw_resolve(outer.args[1], @__MODULE__) === (^) || return nothing
    power = outer.args[3]
    Meta.isexpr(power, :call, 2) && power.args[2] isa Int && _rw_fused_power(power.args[2]) &&
        _rw_resolve(power.args[1], @__MODULE__) === Val || return nothing
    hit = _rw_unary(outer.args[2], ctx, env, outer, _rw_is_exp)
    hit === nothing && return nothing
    _rw_emit_of(ctx, outer, hit[1], :_rk_pow_of, (), hit[2], (power,);
                g = GlobalRef(Base, :^), authored = (power.args[2],))
end
function _rw_rule_sqrt(outer::_RwView, ctx, env)
    length(outer.args) == 1 || return nothing
    hit = _rw_unary(only(outer.args), ctx, env, outer, _rw_is_exp)
    hit === nothing ? nothing : _rw_emit_of(ctx, outer, hit[1], :_rk_sqrt_of, (), hit[2], ())
end

# A reference the rewritten program calls `f` by: the binding it is the
# constant value of.
function _rw_callable_ref(f)
    r = _rw_ref(f)
    r === nothing || return r
    f isa Function || return nothing
    m, name = _parentmodule(f), _nameof(f)
    _rw_binding(m, name) === f ? GlobalRef(m, name) : nothing
end

# An operand that stays at its site and is read there as written.
_rw_site_operand(a) = a isa Union{Number,Symbol,QuoteNode,GlobalRef} ||
    _rw_read_parts(a) !== nothing

# A name for `helper(operands...)`, computed once before the cells of the
# nearest plate loop when every operand is readable there (a name the loop
# never assigns, a literal, a constant), else `nothing`. One name serves every
# use of the same call in that loop.
function _rw_loop_part(ctx::_RwContext, env, helper, operands,
                       loop = isempty(ctx.loops) ? nothing : last(ctx.loops); halves = false)
    loop === nothing && return nothing
    loop.hoist || (halves && loop.halves) || return nothing
    resolved = Any[]
    for a in operands
        r = _rw_loop_operand(a, env, loop)
        r === nothing && return nothing
        push!(resolved, r)
    end
    call = Expr(:call, helper isa Symbol ? _rw_helper(helper) : helper, resolved...)
    get!(loop.scales, call) do
        name = Symbol("#stable_scale#", ctx.reads[] += 1)
        push!(loop.prelude, Expr(:(=), name, call))
        name
    end
end

# The two equal factors of a division by an exponential (`_rk_times_exp`),
# computed once before the plain loop whose steps divide. Each step multiplies
# by them as by its own, so its value is the same. Not in a branch arm.
_rw_loop_half(ctx::_RwContext, env, helper::Symbol, operands) =
    ctx.parts && !isempty(ctx.loops) && last(ctx.loops).halves ?
        _rw_loop_part(ctx, env, helper, operands; halves = true) : nothing

# The same for a division in a branch arm of a step, by a factor that is finite or
# marked (`_rk_finite_half_scale`).
function _rw_arm_half(ctx::_RwContext, env, helper::Symbol, operands)
    ctx.parts && !isempty(ctx.loops) || return nothing
    loop = last(ctx.loops).plate
    loop !== nothing && loop.steady !== nothing || return nothing
    resolved = Any[_rw_arm_operand(a, env, loop) for a in operands]
    _any_of(isnothing, resolved) && return nothing
    call = Expr(:call, _rw_helper(helper), resolved...)
    get!(loop.scales, call) do
        # Numbered apart from the other names, whose count starts again with each
        # form that `_rw_number_arms` tries.
        name = Symbol("#stable_half#", (ctx.program.halves::Base.RefValue{Int})[] += 1)
        push!(loop.prelude, Expr(:(=), name, call))
        name
    end
end
# An operand of a branch arm as the part before the plain loop reads it: a literal, a
# constant that is there, or a name that stands for the same value in every step. No
# call, which could throw where no step takes the arm. The part reads the value only
# of a number, which no write into an array changes.
function _rw_arm_operand(a, env, loop::_RwLoop, depth::Int = 0)
    a isa Number && return a
    a isa GlobalRef && return _rw_resolve(a, @__MODULE__) === nothing ? nothing : a
    a isa Symbol && depth < 16 || return nothing
    _rw_is_steady(loop, a) && return a
    d = _symbol_get(env, a, nothing)
    d isa Union{Symbol,Number} ? _rw_arm_operand(d, env, loop, depth + 1) : nothing
end

# A cell operand for a part computed once before the nearest plate's cells
# (`_rw_loop_part`) that only some calls of it allow: the plate then runs in
# two copies (`_rw_versioned_loop`), whose cells read `_rk_part_scale(part)`
# where `_rk_part_ok(part)` holds and `nothing` elsewhere for the operand. One
# operand serves every use of the same part in that loop.
function _rw_loop_version(ctx::_RwContext, env, helper::Symbol, operands,
                          loop = isempty(ctx.loops) ? nothing : last(ctx.loops))
    part = _rw_loop_part(ctx, env, helper, operands, loop)
    part === nothing && return nothing
    for (operand, p) in loop.versions
        p === part && return operand
    end
    operand = Symbol(_RW_OPERAND, ctx.reads[] += 1)
    push!(loop.versions, operand => part)
    operand
end

# In a branch arm of a plate cell (a law's guard on its parameters, `nu > 0
# && scale > 0 ? density : -Inf`), the same versioned part of the plate around
# the arm, or `nothing`. Only the cells that take the arm read it, as in a
# lazy denominator's arm (`_rw_div_conditional`): when none does, reverse mode
# multiplies a zero adjoint by the finite part, never by an overflowed
# exponential, and where the part is not finite the plate's other copy
# computes what the source does.
function _rw_arm_version(ctx::_RwContext, env, helper::Symbol, operands)
    ctx.parts && !isempty(ctx.loops) || return nothing
    plate = last(ctx.loops).plate
    plate === nothing ? nothing : _rw_loop_version(ctx, env, helper, operands, plate)
end

# The versioned part of the nearest plate around a site: its own cells
# (`_rw_loop_version`), or those around the branch arms it stands in
# (`_rw_arm_version`).
_rw_plate_version(ctx::_RwContext, env, helper::Symbol, operands) = ctx.parts ?
    _rw_or(_rw_loop_version(ctx, env, helper, operands),
           () -> _rw_arm_version(ctx, env, helper, operands)) : nothing

# The plate loop `result` (rewritten from `original`) in its two copies
# (`_rw_loop_version`): where every versioned part allows it, the cells read
# each part's value; elsewhere they read `nothing` and compute what the source
# does. The second copy names its own locals, as a plate's direct copy does
# (`_plate_direct_local`): a name assigned in both copies would no longer be
# one definition. A name the program also assigns or reads outside the loop
# (its running total, a flag declared above it) is the same in both copies.
# A name only the cells assign and read but the program declares above the loop
# carries its value from cell to cell (work computed at the first cell, or once
# per entry of one axis): the second copy declares its own name above its loop.
function _rw_versioned_loop(result, original, loop::_RwLoop, ctx::_RwContext)
    versions = loop.versions
    calls = Dict{Symbol,Any}(name => call for (call, name) in loop.scales)
    own_counts = _rw_count!(Dict{Symbol,Int}(), original)
    own_reads = _rw_reads!(Dict{Symbol,Int}(), original)
    mapping = Dict{Symbol,Any}()
    for name in keys(_rw_count!(Dict{Symbol,Int}(), result))
        _lowering_gensym(name) || continue
        _symbol_get(ctx.program.counts, name, 0) == _symbol_get(own_counts, name, 0) &&
            _symbol_get(ctx.program.reads, name, 0) == _symbol_get(own_reads, name, 0) ||
            continue
        mapping[name] = Symbol(name, "#fallback")
    end
    own = Set{Symbol}(first(d) for d in _rw_declared!(Pair{Symbol,Any}[], original))
    # `ctx.program` is untyped: read its declarations at their own type, so that
    # `name` is a `Symbol` in both lookups. Untyped, they compare it with
    # `isequal`, which a package's method on its own type and `Symbol` would
    # invalidate (`test_nonallocating_symbol_invalidation.jl`).
    declared = ctx.program.declared::Vector{Pair{Symbol,Any}}
    carried = Any[Expr(:local, declaration) for (name, declaration) in declared
                  if haskey(mapping, name) && !(name in own)]
    foreach(((operand, _),) -> mapping[operand] = nothing, versions)
    ok = foldl((a, b) -> Expr(:&&, a, b),
               Any[Expr(:call, _rw_helper(:_rk_part_ok), part) for (_, part) in versions])
    fast = Expr(:block, Any[Expr(:(=), operand, _rw_part_value(get(calls, part, nothing), part))
                            for (operand, part) in versions]..., result)
    Expr(:if, ok, fast, Expr(:block,
        Any[_substitute_symbols(d, mapping) for d in carried]...,
        _substitute_symbols(result, mapping)))
end

# What the copy where every part is finite reads for the part `part = call`:
# the reciprocal the call's operands give, which there equals the part's
# scale bit for bit (`_rk_finite_exp`) and is a stable helper the generated
# plate reverse expands (`_RK_STABLE_HELPERS`). It is computed only in that
# copy, so reverse mode never multiplies an overflowed exponential by a zero
# adjoint. `_rk_part_scale(part)` for any other part.
function _rw_part_value(call, part::Symbol)
    if Meta.isexpr(call, :call)
        f = call.args[1]
        f == _rw_helper(:_rk_div_by_unit_scale) &&
            return Expr(:call, _rw_helper(:_rk_div_by_unit_inv), call.args[2:end]...)
        f == _rw_helper(:_rk_div_by_finite_scale) &&
            return Expr(:call, _rw_helper(:_rk_div_by_scale), call.args[2:end]...)
    end
    Expr(:call, _rw_helper(:_rk_part_scale), part)
end

# An operand of such a part as the prelude reads it: a literal, a constant, a
# name the loop never assigns, or a name the cell binds to one of these, to an
# inlined source over them, or to its product with a literal one (RKPPL's
# Float64 port of a law's argument, `1.0 * nu`, which a law embedded in a
# plate cell computes in each cell; todo 0tzozvy). Else `nothing`.
function _rw_loop_operand(a, env, loop::_RwLoop, depth::Int = 0)
    a isa Union{Number,GlobalRef} && return a
    a isa Symbol && a in loop.available && return a
    depth < 16 && a isa Symbol || return nothing
    d = get(env, a, nothing)
    if d isa Expr && d.head === :let
        d = _rw_peel_let(d, x -> _rw_loop_operand(x, env, loop, depth + 1) !== nothing)
    end
    d isa Union{Symbol,Number} && return _rw_loop_operand(d, env, loop, depth + 1)
    d isa Expr && d.head === :call && length(d.args) == 3 || return nothing
    f = _rw_resolve(d.args[1], @__MODULE__)
    f === (*) || f === _native_mul || return nothing
    c, y = _rw_one(d.args[2]) ? (d.args[2], d.args[3]) :
           _rw_one(d.args[3]) ? (d.args[3], d.args[2]) : (nothing, nothing)
    c === nothing && return nothing
    y = _rw_loop_operand(y, env, loop, depth + 1)
    y === nothing ? nothing : Expr(:call, d.args[1], c, y)
end

# `f(params..., e(x))` (`mid` empty) or `f(params..., (e(x) - c) / s)` (`mid`
# = `(c, s)`) as the call of `helper` given its parameter part: computed once
# before a plate loop's cells, or once for a dotted call, else at a call that
# runs once (`helper1`). A call the program repeats whose part cannot run once
# keeps the literal, which costs less there than computing the part each time.
function _rw_log_abs_emit(ctx::_RwContext, env, outer::_RwView, helper::Symbol,
                          part::Symbol, fref, hit, mid, params)
    eref, x = _rw_ref(hit[1].f), hit[2]
    operands = Any[fref, eref, mid..., params...]
    if ctx.parts && outer.broadcast
        all(a -> a isa Union{Number,Symbol,GlobalRef}, Any[mid..., params...]) ||
            return nothing
        once = Expr(:call, GlobalRef(@__MODULE__, :_RwFn),
                    Expr(:call, _rw_helper(part), operands...))
        return _rw_emit_terms(ctx, outer, helper, (fref,), (_rw_term_of(hit),), (mid..., once, params...))
    elseif ctx.parts
        name = _rw_loop_part(ctx, env, part, operands)
        name === nothing ||
            return _rw_emit(ctx, outer, helper, fref, eref, x, mid..., name, params...)
    end
    isempty(ctx.loops) || return nothing
    _rw_emit_terms(ctx, outer, Symbol(helper, 1), (fref,), (_rw_term_of(hit),), (mid..., params...))
end

# `f(args..., z)` with `f` a kernel of a log-magnitude (`_rk_log_abs_form`) and
# `z` an exponential, `exp(x)`, or its standardization, `(exp(x) - c) / s`.
function _rw_rule_log_abs(outer::_RwView, ctx, env)
    isempty(outer.args) && return nothing
    fref = _rw_callable_ref(outer.f)
    fref === nothing && return nothing
    params = outer.args[1:end-1]
    all(_rw_site_operand, params) || return nothing
    z = outer.args[end]
    hit = _rw_unary(z, ctx, env, outer, _rw_is_exp)
    hit === nothing ||
        return _rw_log_abs_emit(ctx, env, outer, :_rk_at_exp, :_rk_at_exp_part, fref, hit, (), params)
    q, def = _rw_operand(z, ctx, env)
    q !== nothing && _rw_fits(outer, q) && q.f === (/) && length(q.args) == 2 || return nothing
    num, s = q.args
    n, ndef = _rw_operand(num, ctx, env)
    n !== nothing && _rw_fits(outer, n) && n.f === (-) && length(n.args) == 2 || return nothing
    hit = _rw_unary(n.args[1], ctx, env, outer, _rw_is_exp)
    hit === nothing && return nothing
    c = n.args[2]
    moved = def || ndef
    all(a -> _rw_movable(a, moved, ctx, env), (hit[2], c, s)) || return nothing
    _rw_log_abs_emit(ctx, env, outer, :_rk_at_exp_std, :_rk_at_exp_std_part, fref, hit, (c, s), params)
end

# `f(args...)` with `f` a function that declares the part of its work its
# shared arguments decide (`_rk_shared_part`): inside a plate loop whose cells
# all pass the same operands there, the call given that part, computed once
# before the cells. Native programs only: `jax_source` translates the call as
# written, where an operation on a value every row shares already runs once.
function _rw_rule_shared_part(ex::Expr, outer::_RwView, ctx, env)
    ctx.parts && !outer.broadcast || return nothing
    form = _runtime_call(_rk_shared_part, outer.f)
    arity = form.arity::Int
    length(outer.args) == arity && length(ex.args) == arity + 1 || return nothing
    reference = _rw_callable_ref(form.part)
    reference === nothing && return nothing
    name = _rw_loop_part(ctx, env, reference,
                         Any[outer.args[i] for i in _shared_part_positions(form)])
    name === nothing && return nothing
    Expr(:call, ex.args..., name)
end

# The rewritten call `ex`, or `nothing` when no rule applies. A dotted call is
# matched at its lazy `_native_broadcasted` node, a plain one at its call.
function _rw_rules(ex::Expr, ctx::_RwContext, env)
    callee = ex.args[1]
    _callable_slot(callee) === nothing || return nothing
    f = _rw_resolve(callee, @__MODULE__)
    f === nothing && return nothing
    # A wrapper the view reads through keeps its call: the walk rewrites the
    # dotted call inside it, so a materialized value stays materialized and a
    # declaration still converts.
    _rw_wrapper(f) && return nothing
    outer = _rw_view(ex, ctx, env)
    outer === nothing && return nothing
    g = outer.f
    g === log && return _rw_rule_log(outer, ctx, env)
    g === log1p && return _rw_rule_log1p(outer, ctx, env)
    g === LogExpFunctions.logit && return _rw_rule_logit(outer, ctx, env)
    _rw_is_exp(g) && return _rw_rule_exp(outer, ctx, env)
    g === (-) && return _rw_rule_minus(outer, ctx, env)
    g === inv && return _rw_rule_inv(outer, ctx, env)
    g === (/) && return _rw_rule_div(outer, ctx, env)
    g === (^) && return _rw_rule_pow(outer, ctx, env)
    g === Base.literal_pow && return _rw_rule_literal_pow(outer, ctx, env)
    g === sqrt && return _rw_rule_sqrt(outer, ctx, env)
    _runtime_call(_rk_log_abs_form, g) === nothing || return _rw_rule_log_abs(outer, ctx, env)
    _runtime_call(_rk_shared_part, g) === nothing ||
        return _rw_rule_shared_part(ex, outer, ctx, env)
    nothing
end

# A call through the callables table whose recipe is one source call (a law's
# hoisted `log(scale)`): matched as that call over the table call's arguments.
function _rw_table_rules(ex::Expr, ctx::_RwContext, env)
    slot = _callable_slot(ex.args[1])
    slot === nothing && return nothing
    view = _rw_table_view(ctx, slot, Any[ex.args[2:end]...])
    view === nothing && return nothing
    rewritten = _rw_resolve_view_rule(view, ctx, env)
    rewritten === nothing || return rewritten
    # An exact bare call keeps the function itself in the table: the same
    # entry is called with its shared part.
    recipe = ctx.recipes[slot]
    recipe isa Recipe && recipe.op === view.f &&
        _runtime_call(_rk_shared_part, view.f) !== nothing || return nothing
    _rw_rule_shared_part(ex, view, ctx, env)
end
function _rw_resolve_view_rule(outer::_RwView, ctx, env)
    g = outer.f
    g === log && return _rw_rule_log(outer, ctx, env)
    g === log1p && return _rw_rule_log1p(outer, ctx, env)
    g === LogExpFunctions.logit && return _rw_rule_logit(outer, ctx, env)
    g === (-) && return _rw_rule_minus(outer, ctx, env)
    g === inv && return _rw_rule_inv(outer, ctx, env)
    g === Base.literal_pow && return _rw_rule_literal_pow(outer, ctx, env)
    g === (/) && return _rw_rule_div(outer, ctx, env)
    g === sqrt && return _rw_rule_sqrt(outer, ctx, env)
    _runtime_call(_rk_log_abs_form, g) === nothing || return _rw_rule_log_abs(outer, ctx, env)
    nothing
end

# --- the walk -----------------------------------------------------------------

const _RW_OPAQUE = (:quote, :inert, :meta, :inbounds, :boundscheck, :loopinfo,
                    :simdloop, :gc_preserve_begin, :gc_preserve_end, :line)
const _RW_CLOSURES = (:->, :function, :do, :generator, :comprehension,
                      :typed_comprehension)

# The name and value of an assignment statement, or `nothing`.
function _rw_assignment(st)
    st isa Expr || return nothing
    if st.head === :(=) && length(st.args) == 2 && st.args[1] isa Symbol
        return (st.args[1], st.args[2])
    elseif st.head === :local && length(st.args) == 1
        inner = st.args[1]
        inner isa Expr && inner.head === :(=) && length(inner.args) == 2 &&
            inner.args[1] isa Symbol && return (inner.args[1], inner.args[2])
    end
    nothing
end

# Assignments of each name anywhere in `ex`; a loop's iteration variable and
# a name a closure binds count as repeated, so neither is ever a definition.
function _rw_count!(counts::Dict{Symbol,Int}, ex, writes = nothing)
    ex isa Expr || return counts
    ex.head in _RW_OPAQUE && return counts
    if writes !== nothing
        for name in _rw_written_names(writes.found, ex.head === :do ? ex.args[1] : ex)
            _rw_count_name!(counts, writes, name, 2)
        end
    end
    if ex.head === :for
        spec = ex.args[1]
        for s in (spec isa Expr && spec.head === :block ? spec.args : Any[spec])
            s isa Expr && s.head === :(=) || continue
            foreach(name -> _rw_count_name!(counts, writes, name, 2), _rw_binds!(Symbol[], s.args[1]))
            # `for x[(y = 2; 1)] in xs` computes a part of its left side too.
            _each(a -> _rw_count!(counts, a, writes), s.args)
        end
    elseif ex.head in _RW_CLOSURES
        # A closure can assign a name of the enclosing body (a boxed capture):
        # every name assigned inside it is never a definition. Neither is the
        # name of a function.
        _rw_closure_assigned!(counts, ex, writes)
        ex.head === :function && Meta.isexpr(ex.args[1], (:call, :where, :(::))) &&
            (name = _called_name(_rw_signature(ex.args[1]).args[1])) isa Symbol && _rw_count_name!(counts, writes, name, 2)
        writes === nothing || _rw_count_written!(counts, writes, ex)
        return counts
    elseif ex.head === :(=) && ex.args[1] isa Symbol
        _rw_count_name!(counts, writes, ex.args[1], 1)
    elseif (_write_updating(ex.head) || _symbol_in(ex.head, _RW_DOTTED_UPDATES)) && ex.args[1] isa Symbol
        _rw_count_name!(counts, writes, ex.args[1], 2)
    elseif ex.head === :try && ex.args[2] isa Symbol
        # `catch a` assigns what was thrown to the `a` of the body, if it has one.
        _rw_count_name!(counts, writes, ex.args[2], 2)
    end
    # A name whose value is written in place (`x[i] = v`, `x .= v`, a mutating
    # `f!(x, …)` call) no longer holds what its assignment computed: never a
    # definition, never an operand to move.
    _rw_mutated!(counts, ex, writes)
    for i in eachindex(ex.args)
        ex.head === :for && i == 1 && continue
        a = ex.args[i]
        if writes !== nothing && a isa Expr && ex.head === :block
            start = length(writes.names) + 1
            _rw_count!(counts, a, writes)
            writes.ranges[a] = start:length(writes.names)
        else
            _rw_count!(counts, a, writes)
        end
    end
    counts
end

# The names that `ex` and all that stands inside it write in place. What a function
# writes counts where it stands: `(v -> (x[1] = v))(3.0)` runs there.
function _rw_count_written!(counts, writes, ex)
    ex isa Expr && !(ex.head in _RW_OPAQUE) || return
    foreach(name -> _rw_count_name!(counts, writes, name, 2), _rw_written_names(writes.found, ex))
    _each(a -> _rw_count_written!(counts, writes, a), ex.args)
end

function _rw_count_name!(counts, writes, name::Symbol, n)
    counts[name] = _symbol_get(counts, name, 0) + n
    writes === nothing || push!(writes.names, name)
    nothing
end

function _rw_mutated!(counts::Dict{Symbol,Int}, ex::Expr, writes)
    target = nothing
    if ex.head === :(=) && ex.args[1] isa Expr && _symbol_in(ex.args[1].head, (:ref, :., :curly))
        target = ex.args[1].args[1]
    elseif ex.head === :(.=)
        target = ex.args[1] isa Expr && ex.args[1].head === :ref ? ex.args[1].args[1] : ex.args[1]
    elseif ex.head === :call && length(ex.args) >= 2
        callee = ex.args[1]
        name = callee isa GlobalRef ? callee.name : callee isa Symbol ? callee :
               callee isa Expr && callee.head === :. && length(callee.args) == 2 &&
               callee.args[2] isa QuoteNode ? callee.args[2].value : nothing
        name isa Symbol && endswith(String(name), "!") && (target = ex.args[2])
    end
    target isa Symbol && _rw_count_name!(counts, writes, target, 2)
    counts
end

function _rw_closure_assigned!(counts::Dict{Symbol,Int}, ex, writes)
    ex isa Expr || return counts
    ex.head in (:quote, :inert) && return counts
    if ex.head === :(=) || _write_updating(ex.head)
        foreach(name -> _rw_count_name!(counts, writes, name, 2), _rw_binds!(Symbol[], ex.args[1]))
    elseif ex.head === :try && ex.args[2] isa Symbol
        _rw_count_name!(counts, writes, ex.args[2], 2)
    end
    foreach(a -> _rw_closure_assigned!(counts, a, writes), ex.args)
    counts
end

function _rw_enter_loop!(scope, ctx, assigned, hoisted)
    if hoisted
        for name in keys(scope.defs)
            _rw_set!(scope, name, _RwOuter())
        end
    else
        _rw_drop_stale!(scope, ctx, assigned)
    end
end

# `ex`, a part of the program with a scope of its own. A name that it declares
# (`local a`, wherever that stands in it) is another variable than outside.
_rw_inner_scope(ex, ctx::_RwContext, scope::_RwScope) = ex isa Expr ?
    _rw_with_own_names(_rw_expr, ex, ctx, scope, _kernel_explicit_locals!(Set{Symbol}(), ex)) : ex
# `rewrite(ex, ctx, scope)` where `names` are other variables than outside: no
# definition from outside is of such a name or reads it, and nothing that reads
# it is computed before a loop outside.
function _rw_with_own_names(rewrite::F, ex, ctx::_RwContext, scope::_RwScope, names::Set{Symbol}) where {F}
    isempty(names) && return rewrite(ex, ctx, scope)
    own = ctx.program.own::Set{Symbol}
    parameters = setdiff!(intersect(ctx.params, names), own)
    union!(own, parameters)
    result = _rw_with_other_names(rewrite, ex, ctx, scope, names)
    setdiff!(own, parameters)
    result
end
function _rw_with_other_names(rewrite::F, ex, ctx::_RwContext, scope::_RwScope, names::Set{Symbol}) where {F}
    loop = isempty(ctx.loops) ? nothing : last(ctx.loops)
    before_loop(name) = loop !== nothing && (name in loop.available ||
        loop.plate !== nothing && (name in loop.plate.available || _rw_is_steady(loop.plate, name)))
    in_arms(name) = _rw_is_steady(loop, name)
    filter!(name -> haskey(scope.defs, name) || haskey(scope.readers, name) || before_loop(name) || in_arms(name), names)
    isempty(names) && return rewrite(ex, ctx, scope)
    mark = _rw_mark(scope)
    for name in names
        _rw_invalidate!(scope, name)
        haskey(scope.defs, name) && _rw_set!(scope, name, _RwAbsent())
    end
    stays = _any_of(before_loop, names)
    hidden = stays || _any_of(in_arms, names)
    hidden && push!(ctx.loops, stays ? _rw_barrier() : _rw_without_steady(loop))
    result = rewrite(ex, ctx, scope)
    hidden && pop!(ctx.loops)
    _rw_restore!(scope, mark)
    result
end

# Every recursive call leaves the surrounding definitions as it found them.
function _rw_expr(ex, ctx::_RwContext, scope::_RwScope)
    ex isa Expr || return ex
    head = ex.head
    head in _RW_OPAQUE && return ex
    head in _RW_CLOSURES && return ex
    plate = _rw_plate_loop(ex)
    plate === nothing || return _rw_plate_expr(ex, plate, ctx, scope)
    env = scope.defs
    if head === :block
        return _rw_block(ex, ctx, scope)
    elseif head === :let
        length(ex.args) == 2 || return ex
        bare = Set{Symbol}()
        _each(b -> union!(bare, _rw_bare_names(b)), Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]])
        return _rw_with_own_names(_rw_let_expr, ex, ctx, scope, bare)
    elseif head in (:if, :elseif, :&&, :||)
        args = Any[_rw_expr(ex.args[1], ctx, scope)]
        loops = copy(ctx.loops)
        empty!(ctx.loops)
        # A branch inside a loop is still repeated, but nothing in it moves
        # before the loop, except a part its cells read only in the copy of
        # their plate where the part is finite (`_rw_arm_version`), and the
        # finite factor of a division in a marked plain loop (`_rw_arm_half`).
        isempty(loops) || push!(ctx.loops, _rw_barrier(_rw_arm_plate(loops)))
        for a in ex.args[2:end]
            push!(args, _rw_expr(a, ctx, scope))
        end
        empty!(ctx.loops)
        append!(ctx.loops, loops)
        return Expr(head, args...)
    elseif head in (:for, :while, :try)
        loops = copy(ctx.loops)
        empty!(ctx.loops)
        assigned = _rw_assigned(scope.writes, ex)
        plain = head === :for && ctx.parts && !ctx.hoisted ? _rw_plain_loop(ex, assigned, ctx, scope) : nothing
        (head !== :try || !isempty(loops)) &&
            push!(ctx.loops, plain === nothing ? _rw_barrier() : plain)
        # A later pass through the body, its condition or a handler sees what
        # the body assigned, so no definition reading such a name reaches it.
        mark = _rw_mark(scope)
        _rw_enter_loop!(scope, ctx, assigned, head === :for && ctx.hoisted)
        condition = head === :for ? ex.args[1] : head === :while ? _rw_expr(ex.args[1], ctx, scope) :
            _rw_inner_scope(ex.args[1], ctx, scope)
        result = Expr(head, condition,
            Any[_rw_inner_scope(a, ctx, scope) for a in ex.args[2:end]]...)
        _rw_restore!(scope, mark)
        empty!(ctx.loops)
        append!(ctx.loops, loops)
        plain === nothing || isempty(plain.prelude) ||
            return Expr(:block, plain.prelude..., result)
        return result
    elseif _rw_short_function(ex)
        # `g(t) = …` runs where it is called, and `t` is a name of its own.
        loops = copy(ctx.loops)
        empty!(ctx.loops)
        push!(ctx.loops, _rw_barrier())
        mark = _rw_mark(scope)
        _rw_drop_definitions!(scope; numbers = false)
        result = Expr(:(=), ex.args[1], _rw_expr(ex.args[2], ctx, scope))
        _rw_restore!(scope, mark)
        empty!(ctx.loops)
        append!(ctx.loops, loops)
        return result
    elseif head === :(=) && length(ex.args) == 2
        return Expr(:(=), ex.args[1], _rw_expr(ex.args[2], ctx, scope))
    elseif head === :local
        return Expr(:local, Any[_rw_expr(a, ctx, scope) for a in ex.args]...)
    elseif head === :call && !isempty(ex.args) && _plate_first_cell_call(ex.args[1])
        return Expr(:call, Any[_rw_first_cell_program(a, ctx) for a in ex.args]...)
    elseif head === :call && !isempty(ex.args) && haskey(scope.writes.held, ex)
        # Computed later than it stands, it reads the arrays named here as they
        # are then, and no array that a definition read before.
        mark = _rw_mark(scope)
        _rw_drop_definitions!(scope)
        result = _rw_call_expr(ex, ctx, scope)
        _rw_restore!(scope, mark)
        return result
    elseif head === :call && !isempty(ex.args)
        return _rw_call_expr(ex, ctx, scope)
    end
    Expr(head, Any[_rw_expr(a, ctx, scope) for a in ex.args]...)
end
# The names that a binding of a `let` gives no definition: `let a`, `let a::T`,
# `let (a, b) = t` and `let a(x) = …`.
_rw_bare_names(b) = _rw_assignment(b) === nothing ? _kernel_explicit_locals!(Set{Symbol}(), Expr(:local, b)) : Set{Symbol}()
function _rw_let_expr(ex::Expr, ctx::_RwContext, scope::_RwScope)
    env = scope.defs
    bindings = _rw_expr(ex.args[1], ctx, scope)
    # Resolve rounding aliases in the outer scope before shadowing any of them.
    bound = Tuple{Symbol,Any}[]
    for b in (bindings isa Expr && bindings.head === :block ? bindings.args : Any[bindings])
        a = _rw_assignment(b)
        a === nothing ? _each(name -> push!(bound, (name, _RwAbsent())), _rw_bare_names(b)) :
            push!(bound, (a[1], _rw_same_name(a[2], env)))
    end
    mark = _rw_mark(scope)
    body_writes = _rw_assigned(scope.writes, ex.args[2])
    for (name, value) in bound
        # A definition reading an outer name the binding shadows no
        # longer reads what that name means inside.
        _rw_invalidate!(scope, name)
        value isa _RwAbsent && continue
        # The body can give the name another value.
        _symbol_in(name, body_writes) && _rw_rebinds(scope.writes.found, name, ex.args[2]) &&
            (value = _RwOuter())
        _rw_define!(scope, ctx, name, value, value isa _RwRounding ? value.raw : nothing)
        value isa _RwRounding && push!(ctx.program.rounded::Set{Symbol}, name)
    end
    since = _rw_since(scope.writes, _rw_assigned(scope.writes, ex.args[1]))
    since == typemax(Int) || _rw_drop_definitions!(scope, since)
    body = _rw_inner_scope(ex.args[2], ctx, scope)
    _rw_restore!(scope, mark)
    Expr(:let, bindings, body)
end
function _rw_call_expr(ex::Expr, ctx::_RwContext, scope::_RwScope)
    arms = _rw_number_arms(ex, ctx, scope)
    env = scope.defs
    arm = _rw_arm_view(ctx, ex.args[1], Any[ex.args[2:end]...], env)
    rewritten = _rw_applied_rule(ex, arm, ctx, env)
    if rewritten !== nothing
        rewritten.head === :call || return _rw_with_arms(arms, _rw_expr(rewritten, ctx, scope))
        ex = rewritten
    elseif arm === nothing
        unrounded = _rw_unrounded(ex, ctx, scope)
        unrounded === nothing || return _rw_with_arms(arms, unrounded)
    end
    _rw_with_arms(arms, Expr(ex.head, ex.args[1], Any[_rw_expr(a, ctx, scope) for a in ex.args[2:end]]...))
end
_rw_applied_rule(ex::Expr, arm, ctx::_RwContext, env) =
    arm !== nothing ? _rw_resolve_view_rule(arm, ctx, env) :
    _callable_slot(ex.args[1]) === nothing ? _rw_rules(ex, ctx, env) : _rw_table_rules(ex, ctx, env)

# An inlined source binds its parameters to names (`let x = v; log(x) end`): a
# parameter bound to a local that can round stands for that local.
_rw_same_name(value, env) = value isa Symbol && get(env, value, nothing) isa _RwRounding ?
    env[value] : value

# The call `ex` where a rule applies only through the definition of a local that
# can round its value (`_RwRounding`): the stable form if each such local left
# its value as it was, and the call as written otherwise. The test is on types,
# so it is decided when the program is compiled. `nothing` when no rule applies.
function _rw_unrounded(ex::Expr, ctx::_RwContext, scope::_RwScope)
    env = scope.defs
    held = Pair{Symbol,_RwRounding}[]
    for name in ctx.program.rounded::Set{Symbol}
        d = get(env, name, nothing)
        d isa _RwRounding && push!(held, name => d)
    end
    isempty(held) && return nothing
    # The rules read through these locals for this one call.
    for (name, d) in held
        env[name] = d.rhs
    end
    rewritten = _rw_applied_rule(ex, nothing, ctx, env)
    for (name, d) in held
        env[name] = d
    end
    rewritten === nothing && return nothing
    locals = _rw_rounding_operands!(_RwRounding[], ex, env, Set{Symbol}())
    kept = Any[Expr(:call, GlobalRef(Core, :(<:)), Expr(:call, GlobalRef(Core, :typeof), d.raw), d.type)
               for d in locals]
    written = Expr(ex.head, ex.args[1], Any[_rw_expr(a, ctx, scope) for a in ex.args[2:end]]...)
    Expr(:if, foldr((a, b) -> Expr(:&&, a, b), kept), _rw_expr(rewritten, ctx, scope), written)
end
# The rounding locals `ex` reads, itself or through the definitions it reads.
function _rw_rounding_operands!(locals, ex, env, seen::Set{Symbol})
    if ex isa Symbol
        ex in seen && return locals
        push!(seen, ex)
        d = get(env, ex, nothing)
        d isa _RwRounding && !any(l -> l.raw === d.raw, locals) && push!(locals, d)
        _rw_rounding_operands!(locals, d isa _RwRounding ? d.rhs : d, env, seen)
    elseif ex isa Expr && !(ex.head in _RW_OPAQUE)
        foreach(a -> _rw_rounding_operands!(locals, a, env, seen), ex.args)
    end
    locals
end

# The forms of the call `ex` that rest on definitions made before a write which
# another name may see (`_RwBeforeWrite`), each with the test that these are of
# numbers. As above, the tests are on types, so one form is left when the program
# is compiled. The first is the form that all of the definitions give. Others leave
# out one that it needs, which may be of an array: `log(exp(a) + sum(x))`.
function _rw_number_arms(ex::Expr, ctx::_RwContext, scope::_RwScope)
    env = scope.defs
    arms = Tuple{Any,Any}[]
    scope.before_write[] || return arms
    names = _rw_before_write!(Symbol[], ex, env, Set{Symbol}())
    _any_of(name -> env[name] isa _RwBeforeWrite, names) || return arms
    tests = Dict{Symbol,Vector{Any}}()
    filter!(name -> (test = _rw_number_tests(name, ctx, env)) !== nothing && (tests[name] = test; true), names)
    # Nothing in an arm moves before the loop around it (as in `_rw_expr`), except
    # the factor of a division in a plain loop, and that only in the forms that stay.
    loops = copy(ctx.loops)
    empty!(ctx.loops)
    isempty(loops) || push!(ctx.loops, _rw_barrier())
    around = _rw_arm_plate(loops)
    count = ctx.reads[]
    function form(few)
        ctx.reads[] = count
        held = Any[env[name] for name in few]
        foreach(name -> env[name] = _rw_before(env[name]), few)
        arm = _rw_arm_view(ctx, ex.args[1], Any[ex.args[2:end]...], env)
        result = _rw_applied_rule(ex, arm, ctx, env)
        foreach((name, d) -> env[name] = d, few, held)
        result
    end
    written = form(Symbol[])
    # Of `from`, the definitions that its form needs, or `nothing` for the call as written.
    function needed(from)
        whole = form(from)
        (whole === nothing || whole == written) && return nothing
        few, size = from, length(from)
        while size > 0
            for part in collect(Iterators.partition(few, size))
                less = setdiff(few, part)
                form(less) == whole && (few = less)
            end
            size = size == 1 ? 0 : cld(size, 2)
        end
        few
    end
    sets = Vector{Symbol}[]
    best = needed(names)
    best === nothing || push!(sets, best)
    for name in (best === nothing ? names : best)
        few = needed(filter(!=(name), names))
        few === nothing || few in sets || push!(sets, few)
    end
    around !== nothing && around.steady !== nothing && (ctx.loops[1] = _rw_barrier(around))
    for few in sets
        rewritten = form(few)
        test = foldr((a, b) -> Expr(:&&, a, b), _unique!(identity, reduce(vcat, [tests[name] for name in few])))
        push!(arms, (test, _rw_expr(rewritten, ctx, scope)))
    end
    empty!(ctx.loops)
    append!(ctx.loops, loops)
    arms
end
_rw_with_arms(arms, written) = foldr(((test, form), other) -> Expr(:if, test, form, other), arms; init = written)
_rw_before(d::_RwBeforeWrite) = _rw_before(d.value)
_rw_before(d) = d isa _RwRounding ? d.rhs : d
# The names of such definitions that `ex` reads, itself or through a definition,
# and of the typed locals among them (`_RwRounding`), which take a test as well.
function _rw_before_write!(names, ex, env, seen::Set{Symbol})
    if ex isa Symbol
        ex in seen && return names
        push!(seen, ex)
        d = get(env, ex, nothing)
        d isa Union{_RwBeforeWrite,_RwRounding} && push!(names, ex)
        _rw_before_write!(names, _rw_before(d), env, seen)
    elseif ex isa Expr && !(ex.head in _RW_OPAQUE)
        foreach(a -> _rw_before_write!(names, a, env, seen), ex.args)
    end
    names
end
# What says that `name` and all that its definition reads are numbers, and that a
# typed local left its value as it was (`_RwRounding`), or `nothing` where that
# cannot be asked.
function _rw_number_tests(name::Symbol, ctx, env)
    d = env[name]::Union{_RwBeforeWrite,_RwRounding}
    of(x, T) = Expr(:call, GlobalRef(Core, :(<:)), Expr(:call, GlobalRef(Core, :typeof), x), T)
    names = Symbol[name]
    d isa _RwRounding && return Any[of(d.raw, d.type)]
    _rw_reads_names!(names, _rw_before(d), Symbol[], ctx, env) || return nothing
    # Only the original array operand is known to be independent of the
    # write. Another name can hold the written array even through a dotted
    # call on a wrapper. The first name is the definition, not an operand.
    read = d.read
    independent = read !== nothing && length(names) > 1 &&
        _all_of(x -> x === read.operand, @view names[2:end])
    tests = Any[of(x, GlobalRef(Core, :Number)) for x in unique!(names)]
    if independent
        array, result = read.operand, read.result
        # Test the values themselves. A new method of getindex can give
        # a view even where inference used to say Float64.
        if haskey(env, result) && (array in ctx.params || haskey(env, array))
            plain = Expr(:&&, of(result, _RwPlainNumber), of(array, Array{<:_RwPlainNumber}))
            tests = Any[Expr(:||, plain, foldr((a, b) -> Expr(:&&, a, b), tests))]
        end
    end
    d.value isa _RwRounding && push!(tests, of(d.value.raw, d.value.type))
    tests
end
# Puts the names of the body that `x` reads into `names`, but for those that it
# binds itself, and gives `false` for what is no call of known functions.
function _rw_reads_names!(names, x, bound::Vector{Symbol}, ctx, env)
    (x isa Number || x isa LineNumberNode) && return true
    if x isa Symbol
        x in bound && return true
        haskey(env, x) || x in ctx.params || return _rw_resolve(x, @__MODULE__) isa Number
        # The pass itself can name the dotted argument of a stored logistic
        # (`_rw_logistic_argument`). That broadcast is not computed yet, so ask
        # about what it reads, as where it stands inside the call.
        if _rw_is_operand_name(x)
            d = _rw_before(get(env, x, nothing))
            _rw_fused(d) && return _rw_reads_names!(names, d, Symbol[], ctx, env)
        end
        push!(names, x)
        return true
    end
    x isa GlobalRef && return _rw_resolve(x, @__MODULE__) isa Number
    x isa Expr || return false
    if x.head === :let && length(x.args) == 2
        bindings = Meta.isexpr(x.args[1], :block) ? x.args[1].args : Any[x.args[1]]
        inside = copy(bound)
        return _all_of(b -> _rw_binds_read!(names, b, inside, ctx, env), bindings) &&
            _rw_reads_names!(names, x.args[2], inside, ctx, env)
    elseif x.head === :block
        inside = copy(bound)
        return _all_of(a -> Meta.isexpr(a, :(=)) ? _rw_binds_read!(names, a, inside, ctx, env) :
            _rw_reads_names!(names, a, inside, ctx, env), x.args)
    end
    x.head === :call || return false
    f, operands = x.args[1], @view x.args[2:end]
    if _rw_is_broadcasted(_rw_resolve(f, @__MODULE__)) && !isempty(operands)
        f, operands = operands[1], @view operands[2:end]
    end
    local_name = f isa Symbol && (f in bound || haskey(env, f) || f in ctx.params || haskey(ctx.counts, f))
    !local_name && (_callable_slot(f) !== nothing || _rw_resolve(f, @__MODULE__) !== nothing) &&
        _all_of(a -> _rw_reads_names!(names, a, bound, ctx, env), operands)
end
function _rw_binds_read!(names, b, bound::Vector{Symbol}, ctx, env)
    b isa LineNumberNode && return true
    Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol && _rw_reads_names!(names, b.args[2], bound, ctx, env) || return false
    push!(bound, b.args[1])
    true
end

# The programs of a call ahead of a plate's loop (`_plate_first_cell_call`)
# compute what the cells compute, so they are rewritten as the cells are, each
# in its own scope.
_rw_first_cell_program(x, ::_RwContext) = x
function _rw_first_cell_program(program::_PlateProgram, ctx::_RwContext)
    # Its parameters are its own, so no type is known.
    asks = ctx.program.asks isa Bool ? ctx.program.asks : Dict{Symbol,Any}()
    ast = _stable_rewrites(program.ast, ctx.recipes; ctx.hoisted, ctx.parts, asks, ctx.vectorize_cells)
    ast === program.ast ? program : _PlateProgram(ast, program.axes, program.always_inline)
end

# A pointwise plate keeps its marker p for similar(p, ...). It cannot turn
# p into a lazy cell array. For an ordinary dense probability with no other
# readers the scalar log can still read the original argument at this index.
function _rw_plate_probability(p::Symbol, ctx, env)
    get(ctx.program.reads, p, 0) == 2 || return nothing
    declared = false
    for (name, slot) in ctx.program.declared
        name === p || continue
        !declared && Meta.isexpr(slot, :(::), 2) && slot.args[2] === Vector{Float64} ||
            return nothing
        declared = true
    end
    declared || return nothing
    rhs = get(env, p, nothing)
    # A cached step, or the name the stable pass gave the unconverted RHS.
    if rhs isa Symbol
        any(d -> first(d) === rhs, ctx.program.declared) && return nothing
        get(ctx.program.reads, rhs, 1) == 1 || return nothing
        rhs = get(env, rhs, nothing)
    end
    rhs isa Expr || return nothing
    if Meta.isexpr(rhs, :let, 2)
        rhs = _rw_peel_let(rhs, y -> y isa Symbol && y in ctx.params)
        _index_run_call(rhs, _rw_helper(:_native_broadcast_materialize), 1) || return nothing
        bc = rhs.args[2]
        _index_run_call(bc, _rw_helper(:_native_broadcasted), 2) || return nothing
    else
        _rw_materialize_step(rhs, ctx) &&
            _nonalloc_step_index(rhs, length(ctx.recipes)) !== nothing || return nothing
        bc = rhs.args[4]
        _index_run_call(bc, GlobalRef(Base.Broadcast, :broadcasted), 2) || return nothing
    end
    f, x = bc.args[2], bc.args[3]
    f isa GlobalRef && _rw_resolve(f, @__MODULE__) === LogExpFunctions.logistic &&
        x isa Symbol && x in ctx.params && !haskey(env, x) &&
        get(_rw_origins(ctx).types, x, nothing) === Vector{Float64} || return nothing
    x
end

# Passing a borrowed output back as x can give the read and the store the
# same array. Each cell reads its entry first. Protect other overlapping
# storage once, before the loop writes its first entry.
@inline _rw_plate_log_source(x, z) = x !== z && _shares_storage(x, z) ? copy(x) : x

# Recognize the marked native loop while its allocation and finishing call
# are still adjacent. The surrounding walk has already applied the write
# barriers to env. Leave reductions, other uses of the marker, and other
# functions of a materialized value alone.
function _rw_pointwise_log(block, before, after, ctx, env)
    length(block.args) == 2 && Meta.isexpr(block.args[2], :for, 2) || return block
    loop = _rw_plate_loop(block.args[2])
    loop === nothing && return block
    alloc, finish = _rw_assignment(before), _rw_assignment(after)
    alloc !== nothing && finish !== nothing || return block
    z, call = alloc
    z === finish[1] && !_symbol_in(z, ctx.params) && loop.axes isa Symbol || return block
    reuse = _index_run_call(call, _rw_helper(:_lane_acquire), 7)
    if reuse
        call.args[2] isa Symbol && call.args[3] === call.args[7] &&
            call.args[4] === loop.axes && call.args[5] == _rw_helper(:_plate_similar_output) ||
            return block
    else
        _index_run_call(call, _rw_helper(:_plate_similar_output), 3) || return block
    end
    marker = call.args[end-2]
    marker isa Symbol && get(ctx.program.reads, marker, 0) == 2 && last(call.args) === loop.axes &&
        finish[2] == Expr(:call, _rw_helper(:_plate_finish_output), marker, z) || return block
    p = get(env, marker, nothing)
    p isa Symbol || return block
    body = only(loop.bodies)
    Meta.isexpr(body, :block, 2) && Meta.isexpr(body.args[1], :(=), 2) || return block
    store = _rw_assignment(body.args[1])
    store === nothing && return block
    value, logged = store
    index = loop.index
    body.args[2] == _inbounds_expr(Expr(:(=), Expr(:ref, z, index), value)) || return block
    Meta.isexpr(logged, :call, 2) || return block
    k = _callable_slot(logged.args[1])
    k !== nothing && 1 <= k <= length(ctx.recipes) || return block
    recipe = ctx.recipes[k]
    recipe isa Recipe && _recipe_table_entry(recipe) === log && length(recipe.inputs) == 1 ||
        return block
    parts = _rw_read_parts(logged.args[2])
    parts !== nothing && _index_run_call(parts[2], _rw_helper(:_plate_read), 2) || return block
    arg = parts[2].args[2]
    arg isa Symbol && get(ctx.program.reads, arg, 0) == 3 && parts[2].args[3] === index &&
        get(env, arg, nothing) == Expr(:call, GlobalRef(Base, :broadcastable), p) || return block
    for (name, slot) in ctx.program.declared
        name in (arg, marker, z, value, index) && slot isa Expr && return block
    end
    shape = Expr(:call, _rw_helper(:_plate_require_axes), _plate_combined_axes_expr((arg,)))
    _symbol_get(env, loop.axes, nothing) == shape || return block
    x = _rw_plate_probability(p, ctx, env)
    x === nothing && return block
    source = reuse ? Symbol("#stable_plate_input#", ctx.reads[] += 1) : x
    entry = Expr(:call, _rw_helper(:_plate_read), source, index)
    read = Expr(:block, Expr(:inbounds, true), Expr(:local, Expr(:(=), parts[1], entry)),
                Expr(:inbounds, :pop), parts[1])
    stable = Expr(:call, _rw_helper(:_rk_log_of), _rw_ref(LogExpFunctions.logistic), _rw_fresh(ctx, read))
    cell = Expr(:block, Expr(:(=), value, stable), body.args[2])
    out = Expr(:block, block.args[1])
    reuse && push!(out.args, Expr(:(=), source, Expr(:call, _rw_helper(:_rw_plate_log_source), x, z)))
    push!(out.args, loop.replace(Any[cell]))
    out
end

# A block's statements in order, each after the definitions before it.
function _rw_block(ex::Expr, ctx::_RwContext, scope::_RwScope)
    mark = _rw_mark(scope)
    env = scope.defs
    out = Expr(:block)
    reads = _rw_read_parts(ex) !== nothing
    dense = ex === _rw_origins(ctx).body ? ctx.program.dense : nothing
    native = ctx.parts && ctx.vectorize_cells && ctx.program.asks === true &&
        !ctx.hoisted && ex === _rw_origins(ctx).body && !_rw_origins(ctx).inner
    for (i, st) in pairs(ex.args)
        # Before the statement: any part of it may run after its own
        # assignment of such a name (a branch's condition, a loop's later pass).
        _rw_drop_stale!(scope, ctx, _rw_assigned(scope.writes, st), st)
        new = _rw_expr(st, ctx, scope)
        if native && _is_plate_block(new) && 1 < i < length(ex.args)
            new = _rw_pointwise_log(new, ex.args[i-1], ex.args[i+1], ctx, env)
        end
        parts = _rw_name_operands(new, ctx, env)
        for part in (parts isa Tuple ? parts : copy(parts))
            kept = reads ? nothing : _rw_keep_operands(part, parts, ctx, env)
            if kept !== nothing
                append!(out.args, kept.copies)
                foreach(st -> _rw_set!(scope, st.args[1], _RwOuter()), kept.copies)
            end
            push!(out.args, part)
            dense === nothing || _rw_note_dense!(dense.inputs, part, dense)
            a = _rw_assignment(part)
            a !== nothing && _symbol_get(ctx.counts, a[1], 0) == 1 || continue
            T = part.head === :(=) ? _rw_rounding_type(ctx, a[1]) : nothing
            # `_rw_name_operands` named the value before the assignment. `value`
            # is a variable so that the lookups see a `Symbol` (`_symbol_get`).
            value = a[2]
            definition = T === nothing ? value :
                value isa Symbol && haskey(env, value) ? _RwRounding(T, value, env[value]) : _RwOuter()
            # A rounding local goes with the definition of the value that it got.
            kept === nothing || T !== nothing ? _rw_define!(scope, ctx, a[1], definition, T === nothing ? nothing : value) :
                _rw_define!(scope, ctx, a[1], kept.definition, value)
            T === nothing || push!(ctx.program.rounded::Set{Symbol}, a[1])
        end
    end
    _rw_restore!(scope, mark)
    out
end

# --- storage that a function writes over again --------------------------------

# A function may give storage that it writes over at its next call (`reused_storage.jl`), so
# `log.(e)` with `u = f(a); e = exp.(u)` is `u` only as `u` was then. A definition reads such an operand
# under a name of its own, which is a copy made where the definition stands. The types decide whether a copy
# is needed (`_owned_copy_beside`), and a name that no rewrite reads goes again (`_rw_restore_named!`).
# A cell's read of an entry stays as it is (`_rw_read_parts`), and it is the entry that is copied.

# What the program assigns to each name, wherever it does, and what follows for the names.
struct _RwOrigins
    body::Any
    types::Dict{Symbol,Any}             # the declared types of its parameters
    inner::Bool                         # whether another program calls it (`_as_inner_program`)
    values::Dict{Symbol,Vector{Any}}    # what the program writes into an array as `[x]`
    stored::Set{Symbol}                 # the arrays that it writes into
    read::Base.RefValue{Bool}
    calls::Base.RefValue{Int}           # the calls of other functions, or -1 before they are counted
    certain::Base.RefValue{Bool}        # whether one of them is such a call whatever the types of the parameters
    given::Set{Symbol}                  # else the parameters whose types tell
    safe::Set{Symbol}                   # names that hold no such storage
    data::Dict{Symbol,Bool}             # whether a name holds no function
end
function _RwOrigins(signature::Expr, body)
    types = Dict{Symbol,Any}()
    for arg in signature.args
        T = Meta.isexpr(arg, :(::), 2) && arg.args[1] isa Symbol && arg.args[2] isa Type ? arg.args[2] : Any
        foreach(name -> types[name] = T, _kernel_assignment_names!(Set{Symbol}(), arg))
    end
    _RwOrigins(body, types, get(task_local_storage(), _INNER_PROGRAM, false)::Bool, Dict{Symbol,Vector{Any}}(), Set{Symbol}(),
        Ref(false), Ref(-1), Ref(false), Set{Symbol}(), Set{Symbol}(), Dict{Symbol,Bool}())
end
# `f(args...)`, which prepares the step of a scan or a kernel that another one calls: what it is given can be
# what a function gave before, as in an earlier step.
const _INNER_PROGRAM = :ReactiveKernels_inner_program
Base.@nospecializeinfer _as_inner_program(@nospecialize(f), @nospecialize(args...)) =
    _with_task_value(f, _INNER_PROGRAM, true, args...)
_prepare_inner(spec::KernelSpec) = _as_inner_program(_prepare_inner_spec, spec)
_prepare_inner_spec(spec::KernelSpec) = _deferring_unbound_names(() -> prepare(spec))
_rw_origins(ctx::_RwContext) = ctx.program.origins::_RwOrigins
function _rw_assigned_values(x::_RwOrigins, name::Symbol)
    x.read[] || (x.read[] = true; _rw_collect_assigned!(x, x.body))
    get(x.values, name, nothing)
end
function _rw_collect_assigned!(x::_RwOrigins, ex, entry::Bool = false)
    ex isa Expr && !(ex.head in (:quote, :inert, :meta)) || return
    assigned!(name, value) = push!(get!(() -> Any[], x.values, name), value)
    stored!(name::Symbol, value) = (push!(x.stored, name); assigned!(name, Expr(:vect, value)))
    if ex.head === :(=) && length(ex.args) == 2
        left, value = ex.args
        if Meta.isexpr(left, :ref) && left.args[1] isa Symbol
            stored!(left.args[1], value)
        else
            # `(a, b) = x` and `for a in x` read entries of `x`.
            (entry || Meta.isexpr(left, :tuple)) && (value = Expr(:call, GlobalRef(Base, :getindex), value))
            _each(name -> assigned!(name, value), _kernel_assignment_names!(Set{Symbol}(), left))
        end
    elseif Meta.isexpr(ex, :(.=), 2)
        into = Meta.isexpr(ex.args[1], :ref) ? ex.args[1].args[1] : ex.args[1]
        into isa Symbol && stored!(into, ex.args[2])
    elseif ex.head === :call && !isempty(ex.args) && _rw_writer(ex.args[1])
        # `push!(us, x)`: any of its arguments can be the array.
        _each(a -> a isa Symbol && stored!(a, ex), @view ex.args[2:end])
    end
    heads = ex.head === :for ? (1:1) : ex.head === :generator ? (2:length(ex.args)) : (1:0)
    for (k, a) in enumerate(ex.args)
        k in heads && Meta.isexpr(a, :block) ? _each(b -> _rw_collect_assigned!(x, b, true), a.args) :
            _rw_collect_assigned!(x, a, k in heads)
    end
end

# The operands of the definition `st` that may be such storage, each copied under a new name ahead of `st`:
# these statements and the definition that reads the new names, or `nothing`. `parts` are the
# statements that `st` stands in (`_rw_name_operands`). Only a native program has such storage, not one
# that an exporter reads. A single call writes over what it gave only where it runs again, so then only what
# the program keeps in an array, or is given by another one, needs a copy.
function _rw_keep_operands(st, parts, ctx::_RwContext, env)
    a = _rw_assignment(st)
    ctx.parts && !(ctx.program.asks isa _RwTypes) && a !== nothing && _symbol_get(ctx.counts, a[1], 0) == 1 &&
        _rw_call_count(ctx) > 0 || return nothing
    value = a[2]
    Meta.isexpr(value, :let) && (value = _rw_peel_let(value, ctx, env))
    Meta.isexpr(value, :call) && _rw_copied(value, ctx) === nothing || return nothing
    at = Pair{Any,Any}[]
    for x in _rw_call_operands!(Any[], value)
        origins = _rw_origins(ctx)
        x isa Symbol && x in origins.safe && continue
        shared, asked, seen, axes = _rw_storage_of(x, ctx, env)
        if shared == _RW_NOT_SHARED && isempty(asked)
            union!(origins.safe, seen)
            continue
        end
        _rw_call_count(ctx) > 1 ||
            _any_of(name -> name in origins.stored || origins.inner && haskey(origins.types, name), seen) || continue
        # A name that `st` reads has its value there, also one that two arms assign, but for a name of its own.
        x isa Symbol && !(x in _local_symbols!(Set{Symbol}(), value)) || _rw_available(x, ctx, env) || return nothing
        beside = shared == _RW_NOT_SHARED ? asked : origins.certain[] ? nothing : sort!(collect(origins.given))
        copied(f, args...) = Expr(:call, GlobalRef(@__MODULE__, f), x, args...)
        push!(at, x => beside !== nothing ? copied(:_owned_copy_beside, beside...) :
                       shared == _RW_ENTRIES_SHARED ? copied(:_owned_entries) :
                       shared == _RW_SHARED_WITHOUT_AXIS ? copied(:_owned_beside_axes, axes...) : _owned_argument(x))
    end
    isempty(at) && return nothing
    fresh = isempty(ctx.named) || (last(ctx.named)::_RwNamed).statements !== parts
    group = fresh ? _RwNamed(Any[], Symbol[], st) : last(ctx.named)::_RwNamed
    copies = Any[]
    named = Pair{Any,Symbol}[]
    for (x, copy) in at
        name = _rw_name!(group, _rw_operand_name(group, length(ctx.named) + fresh, ctx), copy, ctx)
        push!(copies, Expr(:(=), name, copy))
        push!(named, x => name)
    end
    if fresh
        append!(group.statements, copies)
        push!(group.statements, st)
        push!(ctx.named, group)
    else
        splice!(group.statements, (k = findfirst(x -> x === st, group.statements)::Int; k:k-1), copies)
    end
    (; copies, definition = _rw_put_names(value, named))
end
function _rw_put_names(ex, named)
    for (x, name) in named
        _same_source(x, ex) && return name
    end
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :meta) && return ex
    Expr(ex.head, Any[_rw_put_names(a, named) for a in ex.args]...)
end
_rw_is_copy(f) = f === _owned_copy || f === _owned_copy_beside || f === _owned_entries || f === _owned_beside_axes
# What `ex` copies, also as a step of a program without allocations, or `nothing`.
function _rw_copied(ex, ctx::_RwContext)
    Meta.isexpr(ex, :call) && length(ex.args) >= 2 || return nothing
    _rw_is_copy(_rw_resolve(ex.args[1], @__MODULE__)) && return ex.args[2]
    ex.args[1] === _CACHE_APPLY_ARG && length(ex.args) == 4 || return nothing
    k = _callable_slot(ex.args[3])
    k !== nothing && 1 <= k <= length(ctx.recipes) && ctx.recipes[k] === _owned_copy ? ex.args[4] : nothing
end
# The names that the call `ex` and the calls in it are given, and the entries that they read in a cell.
function _rw_call_operands!(names::Vector{Any}, ex)
    if ex isa Symbol || _rw_read_parts(ex) !== nothing
        _any_of(x -> _same_source(x, ex), names) || push!(names, ex)
        return names
    end
    ex isa Expr || return names
    first_operand = ex.head !== :call ? 1 : _rw_is_broadcasted(_rw_resolve(ex.args[1], @__MODULE__)) ? 3 : 2
    foreach(a -> _rw_call_operands!(names, a), @view ex.args[first_operand:end])
    names
end

_rw_is_dotted_node(x) = Meta.isexpr(x, :call) && length(x.args) >= 2 &&
    _rw_is_broadcasted(_rw_resolve(x.args[1], @__MODULE__))
_rw_dots_numbers(x) = _rw_is_dotted_node(x) && _rw_numbers(_rw_resolve(x.args[2], @__MODULE__))
_rw_numbers(f) = f === _native_mul || _rw_arithmetic(f) || _rw_of_numbers(f)
_rw_own_operation(f) = !(f isa Union) &&
    _module_root(_parentmodule(f isa Union{Function,Type} ? f : typeof(f))) === @__MODULE__
# Whether `op`, a function, a type, an object that can be called or a step of a program, may run a
# function that is not Julia's own, apart from its operands. Not every operation is known.
function _rw_runs_others(op)
    op === nothing && return true
    op isa NonAllocatingKernel && return true
    op isa PreparedKernel && return _calls_others(op, nothing)
    if _rw_own_operation(op)
        op isa Union{Function,Type} && return false
        return _any_of(T -> T isa Type && _may_call_others(T), typeof(op).parameters)
    end
    op isa Type ? op isa Union || !(_julia_function(op) || _numbers_function(op)) : _is_other_function(op)
end
# The functions of Julia that call nothing they are given, and those whose result holds nothing of it.
_rw_calls_nothing(op) = op isa Function &&
    (_any_of(g -> g === op, (Base.broadcastable, Base.Broadcast.preprocess, Base.Broadcast._broadcast_getindex)) ||
     _symbol_in(_nameof(op), _CALL_NOTHING_ALONE))
_rw_holds_nothing(op, n::Int) = op isa Function && _rw_holds(op, n) === _RW_NOT_HELD || _any_of(g -> g === op,
    (CartesianIndex, Base.simd_index, Base.simd_outer_range, Base.simd_inner_length))
# The operation that the call `ex` makes and its operands: a function, a recipe or a step of the
# program, or `nothing` for one that is not known.
function _rw_operation(ex::Expr, ctx::_RwContext)
    first_operand = ex.args[1] === _CACHE_APPLY_ARG && length(ex.args) > 3 ? 4 : 2
    callee, args = ex.args[first_operand-1], ex.args[first_operand:end]
    slot = _callable_slot(callee)
    slot === nothing ? (_rw_resolve(callee, @__MODULE__), args) :
        (1 <= slot <= length(ctx.recipes) ? ctx.recipes[slot] : nothing, args)
end

# How much of `x` can be the storage of a function: nothing, its entries where `x` is an array or a tuple of
# its own, or `x`, which can hang on whether one of the parameters `axes` has an axis (`_rw_axis`).
# Where the function is among the values of the names `asked`, their types tell. An
# input of the program is taken to be no result of a function that the program calls, but for an inner program.
const _RW_NOT_SHARED, _RW_ENTRIES_SHARED, _RW_SHARED_WITHOUT_AXIS, _RW_SHARED = 0, 1, 2, 3
function _rw_storage_of(x, ctx::_RwContext, env)
    asked, axes, levels = Symbol[], Symbol[], Dict{Symbol,Int}()
    # A name can be computed from itself, as in a loop: again until nothing changes.
    while true
        before, seen = copy(levels), Set{Symbol}()
        shared = _rw_storage_of!(asked, x, ctx, env, levels, seen, axes)
        levels == before && return (; shared, asked, seen, axes)
    end
end
function _rw_storage_of!(asked::Vector{Symbol}, x, ctx::_RwContext, env, levels::Dict{Symbol,Int},
                         seen::Set{Symbol}, axes::Vector{Symbol})::Int
    of(a) = _rw_storage_of!(asked, a, ctx, env, levels, seen, axes)
    # Reads all, for the names in `seen`.
    most(all) = (n = _RW_NOT_SHARED; foreach(a -> n = max(n, of(a)), all); n)
    entries(shared) = min(shared, _RW_ENTRIES_SHARED)
    if x isa Symbol
        x in seen && return get(levels, x, _RW_NOT_SHARED)
        push!(seen, x)
        origins = _rw_origins(ctx)
        values = _rw_assigned_values(origins, x)
        shared = origins.inner && haskey(origins.types, x) ? _RW_SHARED : _RW_NOT_SHARED
        values === nothing || (shared = max(shared, most(values)))
        shared == _RW_NOT_SHARED || (levels[x] = shared)
        return shared
    end
    x isa Expr || return _RW_NOT_SHARED
    _constant_slot(x) === nothing || return _RW_NOT_SHARED
    inner = _rw_parts_of(x)
    inner === nothing || return isempty(inner) ? _RW_SHARED :
        _symbol_in(x.head, (:tuple, :vect)) ? entries(most(inner)) : most(inner)
    x.head === :call || return _RW_SHARED
    ask(a) = _rw_ask!(asked, a, ctx, env)
    if _rw_copied(x, ctx) !== nothing
        # A copy that the types decide on can be what it was given.
        _rw_resolve(x.args[1], @__MODULE__) === _owned_copy_beside || return _RW_NOT_SHARED
        return _all_of(ask, @view x.args[3:end]) ? of(x.args[2]) : _RW_SHARED
    end
    # A dotted call makes an array of its own, whose entries can be what the function gives, and
    # `f.(Ref(x))` is what the function gives. Of functions of numbers the entries are numbers.
    function dotted(a)
        shared = _rw_dots_numbers(a) ? _RW_NOT_SHARED : of(a)
        shared == _RW_NOT_SHARED && return shared
        axis = _rw_axis(a, ctx)
        axis.known && return _RW_ENTRIES_SHARED
        isempty(axis.beside) || !isempty(axes) && !issetequal(axes, axis.beside) && return _RW_SHARED
        isempty(axes) && append!(axes, axis.beside)
        _RW_SHARED_WITHOUT_AXIS
    end
    _rw_materialize_step(x, ctx) && return dotted(last(x.args))
    op, args = _rw_operation(x, ctx)
    if op isa Recipe
        given = most(args)
        return length(args) == length(op.inputs) && !_calls_others(op) && _all_of(i -> ask(args[i]), _asked_inputs(op)) &&
            given == _RW_NOT_SHARED ? _RW_NOT_SHARED : _RW_SHARED
    end
    _rw_holds_nothing(op, length(args)) && return _RW_NOT_SHARED
    if _rw_materializes(op) && length(args) == 1
        return dotted(args[1])
    elseif _rw_is_broadcasted(op)
        f, given = _rw_resolve(first(args), @__MODULE__), most(@view args[2:end])
        return _rw_numbers(f) || !_rw_runs_others(f) && _all_of(ask, @view args[2:end]) ? given : _RW_SHARED
    end
    _rw_of_numbers(op) && return _RW_NOT_SHARED
    # A step of a program without allocations writes into an array of its own, and so do `copy` and `fill`.
    if _nonalloc_fresh_step(op) || _rw_makes(op, length(args)) !== _RW_GIVEN
        return most(args) == _RW_NOT_SHARED && _all_of(ask, args) ? _RW_NOT_SHARED : _RW_ENTRIES_SHARED
    end
    length(args) == 2 && _rw_numbers(op) && return _all_of(ask, args) ? _RW_NOT_SHARED : _RW_SHARED
    given = most(args)
    !_rw_runs_others(op) && (_rw_own_operation(op) || _rw_calls_nothing(op) || _all_of(ask, args)) || return _RW_SHARED
    given == _RW_NOT_SHARED || _rw_gives_operand(op) ? given : _RW_SHARED
end
# The functions whose result is an operand, or an array of the same entries.
_rw_gives_operand(op) = _any_of(g -> g === op, (Base.broadcastable, Base.Broadcast.preprocess, _plate_finish_output))
# Whether `x` has an axis, so that a dotted call that reads it makes an array: `known`, or where one of the
# parameters `beside` has one.
_rw_axis(x, ctx::_RwContext) = _rw_axis(x, ctx, Set{Symbol}())
function _rw_axis(x, ctx::_RwContext, seen::Set{Symbol})::@NamedTuple{known::Bool, beside::Vector{Symbol}}
    of(a) = _rw_axis(a, ctx, seen)
    no, yes = (; known = false, beside = Symbol[]), (; known = true, beside = Symbol[])
    # One operand with an axis is enough, and every value that a name can have needs one.
    # Keep the known result type even when inference stops at the recursion.
    # Widening a map here calls the similar method that CategoricalArrays extends.
    function one(all)
        axes = _vector(of, typeof(no), all)
        beside = Symbol[]
        foreach(a -> union!(beside, a.beside), axes)
        _any_of(a -> a.known, axes) ? yes : (; known = false, beside)
    end
    function every(all)
        open = filter!(a -> !a.known, _vector(of, typeof(no), all))
        isempty(all) ? no : isempty(open) ? yes : length(open) == 1 ? only(open) : no
    end
    if x isa Symbol
        x in seen && return no
        push!(seen, x)
        origins = _rw_origins(ctx)
        T, values = get(origins.types, x, nothing), _rw_assigned_values(origins, x)
        T === nothing && return values === nothing ? no : every(values)
        return values !== nothing ? no : _has_axis(T) ? yes : (; known = false, beside = [x])
    end
    x isa Expr || return no
    inner = _rw_parts_of(x)
    inner === nothing || return _symbol_in(x.head, (:tuple, :vect)) ? yes : every(inner)
    x.head === :call || return no
    copied = _rw_copied(x, ctx)
    copied === nothing || return of(copied)
    _rw_materialize_step(x, ctx) && return of(last(x.args))
    op, args = _rw_operation(x, ctx)
    _rw_is_broadcasted(op) && return one(args[2:end])
    (_rw_materializes(op) || _rw_gives_operand(op)) && !isempty(args) ? of(last(args)) : no
end
# The expressions one of which the value of `ex` is or is made of, where `ex` is no call: the
# arms of a branch, the last statement of a block, `x[i]` as a call. `nothing` for a call, and none
# where it is not known.
function _rw_parts_of(ex::Expr)
    if ex.head === :let
        peeled = _rw_peel_let(ex, _ -> true)
        return peeled === nothing ? Any[] : Any[peeled]
    elseif ex.head === :block
        parts = _rw_read_parts(ex)
        parts === nothing || return Any[parts[2]]
        assigns = _all_of(a -> a isa LineNumberNode || Meta.isexpr(a, :(=)), @view ex.args[1:end-1])
        return isempty(ex.args) || !assigns ? Any[] : Any[last(ex.args)]
    elseif ex.head === :if || ex.head === :elseif
        return length(ex.args) == 3 ? ex.args[2:3] : Any[]
    elseif ex.head === :ref
        return Any[Expr(:call, GlobalRef(Base, :getindex), ex.args...)]
    end
    _symbol_in(ex.head, (:tuple, :vect)) && !isempty(ex.args) ? ex.args : nothing
end
# Puts the names that `x` reads and that may hold a function into `asked`, and gives `false` where `x`
# can hold one whatever the types of these are.
function _rw_ask!(asked::Vector{Symbol}, x, ctx::_RwContext, env)
    if x isa Symbol
        _rw_is_data(x, ctx) && return true
        _rw_available(x, ctx, env) || return false
        x in asked || push!(asked, x)
        return true
    end
    x isa Expr || return _rw_is_data(x, ctx)
    x.head === :tuple && return _all_of(a -> _rw_ask!(asked, a, ctx, env), x.args)
    x.head === :call || return false
    op, args = _rw_operation(x, ctx)
    !(op isa Recipe) && !_rw_runs_others(op) && _all_of(a -> _rw_ask!(asked, a, ctx, env), args)
end
# Whether `x` holds no function, by the declared types of the parameters and by what computes it. With `given`,
# parameters of another type go there.
function _rw_is_data(x, ctx::_RwContext)
    x isa Symbol || return _rw_is_data(x, ctx, Set{Symbol}())
    known = _rw_origins(ctx).data
    get!(known, x) do
        seen = Set{Symbol}()
        data = _rw_is_data(x, ctx, seen)
        data && foreach(name -> known[name] = true, seen)
        data
    end
end
function _rw_is_data(x, ctx::_RwContext, seen::Set{Symbol}, given::Union{Nothing,Set{Symbol}} = nothing)
    of(a) = _rw_is_data(a, ctx, seen, given)
    if x isa Symbol
        x in seen && return true
        push!(seen, x)
        origins = _rw_origins(ctx)
        values = _rw_assigned_values(origins, x)
        T = get(origins.types, x, nothing)
        if T === nothing ? values === nothing : T === Any || _may_call_others(T)
            given !== nothing && x in ctx.params || return false
            push!(given, x)
        end
        return values === nothing || _all_of(of, values)
    end
    if !(x isa Expr)
        f = x isa GlobalRef ? _rw_resolve(x, @__MODULE__) : x
        f === nothing && return x === nothing
        return f isa Function && _rw_own_operation(f) || !_is_other_function(f)
    end
    _constant_slot(x) === nothing || return false
    inner = _rw_parts_of(x)
    inner === nothing || return !isempty(inner) && _all_of(of, inner)
    x.head === :call || return false
    copied = _rw_copied(x, ctx)
    copied === nothing || return of(copied)
    _rw_materialize_step(x, ctx) && return _rw_dots_numbers(last(x.args)) || of(last(x.args))
    op, args = _rw_operation(x, ctx)
    op isa Recipe && return !_calls_others(op) && !_holds_function(op.op) && _all_of(of, args)
    _rw_materializes(op) && length(args) == 1 && _rw_dots_numbers(args[1]) && return true
    _rw_of_numbers(op) || _rw_holds_nothing(op, length(args)) || !_rw_runs_others(op) && _all_of(of, args)
end
# How many calls in the program may run a function that is not Julia's own.
function _rw_call_count(ctx::_RwContext)
    origins = _rw_origins(ctx)
    origins.calls[] < 0 && (origins.calls[] = _rw_count_calls(origins.body, ctx))
    origins.calls[]
end
function _rw_count_calls(ex, ctx::_RwContext)::Int
    ex isa _PlateProgram && return (_rw_origins(ctx).certain[] = true; 2)
    ex isa Expr && !(ex.head in (:quote, :inert, :meta)) || return 0
    n = 0
    _each(a -> n += _rw_count_calls(a, ctx), ex.args)
    n + (ex.head === :call && !isempty(ex.args) && _rw_calls_other(ex, ctx))
end
function _rw_calls_other(ex::Expr, ctx::_RwContext)
    _rw_calls_other(ex, ctx, a -> _rw_is_data(a, ctx)) || return false
    origins = _rw_origins(ctx)
    origins.certain[] |= _rw_calls_other(ex, ctx, a -> _rw_is_data(a, ctx, Set{Symbol}(), origins.given))
    true
end
function _rw_calls_other(ex::Expr, ctx::_RwContext, @nospecialize(data))
    Meta.isexpr(ex.args[1], (:function, :->)) && return false    # its body is read by itself
    op, args = _rw_operation(ex, ctx)
    op isa Recipe && return _calls_others(op) || length(args) != length(op.inputs) ||
        !_all_of(i -> data(args[i]), _asked_inputs(op))
    _rw_numbers(op) && return false
    if _rw_is_broadcasted(op)
        f = _rw_resolve(first(args), @__MODULE__)
        return !_rw_numbers(f) && _rw_runs_others(f) || !_all_of(data, @view args[2:end])
    end
    # What a call in the operands of a function of this package runs is counted there.
    _rw_runs_others(op) || (_rw_own_operation(op) ? !_all_of(a -> a isa Expr || data(a), args) :
        !_rw_calls_nothing(op) && !_all_of(data, args))
end

# --- naming a definition's operands -------------------------------------------

# A definition `p = logistic(a + b * x)` whose operand is computed inline. A
# site that reads `p` (`log(p)`, `1 - p`) needs the operand's value, which no
# name holds, so the definition is spelled as the author could have spelled it:
#
#     v1 = a + b * x
#     p = logistic(v1)
#
# The operand is named as one value, and so is every argument Julia evaluates
# before it, in that order; what is evaluated after it stays where it is. So
# nothing is computed twice, moved or left out, no property of the functions
# called is needed, and the rest of the definition keeps the form the rules
# read (`1 / (1 + exp(v1))`). A definition no rewrite read through gets its
# authored statement back (`_rw_restore_named!`).
const _RW_OPERAND = "#stable_operand#"
_rw_is_operand_name(name::Symbol) = startswith(String(name), _RW_OPERAND)
struct _RwNamed
    statements::Vector{Any}
    names::Vector{Symbol}
    authored::Any
    _RwNamed(statements, names, authored) =
        new(_field(Vector{Any}, statements), _field(Vector{Symbol}, names), authored)
end

# The declared type of local `name` if it can round its value, or `nothing`.
_rw_rounding_type(ctx::_RwContext, name::Symbol) =
    get(ctx.program.rounding::Dict{Symbol,Any}, name, nothing)
function _rw_rounding_types(declared::Vector{Pair{Symbol,Any}})
    types = Dict{Symbol,Any}()
    for (name, declaration) in declared
        Meta.isexpr(declaration, :(::), 2) && _rounding_local(declaration.args[2]) &&
            (types[name] = declaration.args[2])
    end
    types
end

# Whether the declaration of the local `name` can change the value it is assigned, or
# throw. Those of `p::Vector{Float64} = logistic.(x)` and `s::Float64 = sum(p)` do
# neither: the rewrites treat such a name as one without a type. `prepare` declares every
# typed value of a kernel with a plate or a scan like this. The answer needs the types of
# the program, so only a name that a rewrite would read through or drop is asked about.
function _rw_converts(ctx::_RwContext, name::Symbol)
    program = ctx.program
    name in (program.typed::Set{Symbol}) || return false
    plain = program.plain::Base.RefValue{Any}
    if !(plain[] isa Set{Symbol})
        plain[] = plain[] === nothing ?
            _rw_plain_locals(program.declared::Vector{Pair{Symbol,Any}}, program.counts::Dict{Symbol,Int},
                             program.types::_RwTypes) : plain[]()
    end
    !(name in (plain[]::Set{Symbol}))
end
# The locals declared once, with a type, and assigned once, a value of that type.
function _rw_plain_locals(declared::Vector{Pair{Symbol,Any}}, counts::Dict{Symbol,Int}, types::_RwTypes)
    given, plain = Dict{Symbol,Any}(), Set{Symbol}()
    for (name, declaration) in declared
        once = !haskey(given, name) && !haskey(types.inputs, name) && _symbol_get(counts, name, 0) == 1
        given[name] = once && Meta.isexpr(declaration, :(::), 2) && declaration.args[2] isa Type ?
            declaration.args[2] : nothing
    end
    filter!(((_, T),) -> T !== nothing, given)
    isempty(given) && return plain
    body = _rw_as_blocks(types.body)
    names = _rw_name_types(body, types.inputs, filter(((_, T),) -> isconcretetype(T), given))
    for (name, value) in _rw_plain_writes!(Pair{Symbol,Any}[], body)
        haskey(given, name) || continue
        T = _rw_type(value, names)
        T === nothing || !(T <: given[name]) || push!(plain, name)
    end
    plain
end
# `ex` with a block for each `let`, as `prepare` writes a recipe's source (`p = let v = x;
# logistic.(v) end`): `_rw_type` reads the value of a block. A name that two of them bind
# has one type for both, or none.
_rw_as_blocks(ex) = !(ex isa Expr) || ex.head in _RW_OPAQUE ? ex :
    Expr(ex.head === :let ? :block : ex.head, _runtime_map(_rw_as_blocks, ex.args)...)
# `ex` with its local `name` declared without a type.
function _rw_bare_local(ex, name::Symbol)
    ex isa Expr || return ex
    ex.head in _RW_OPAQUE && return ex
    args = ex.head === :local ?
        Any[Meta.isexpr(a, :(::), 2) && a.args[1] === name ? name : a for a in ex.args] :
        Any[_rw_bare_local(a, name) for a in ex.args]
    _all_of(i -> args[i] === ex.args[i], eachindex(args)) && return ex
    bare = Expr(ex.head)
    bare.args = args
    bare
end

# The statements `st` becomes: itself, or its operands' definitions and `st`
# over their names. A local that can round its value is assigned from a name of
# its own, so that a rewrite can ask whether it did (`_rw_unrounded`).
function _rw_name_operands(st, ctx::_RwContext, env)
    st isa Expr && st.head === :(=) || return (st,)
    name = st.args[1]
    name isa Symbol || return (st,)
    get(ctx.counts, name, 0) == 1 || return (st,)
    _rw_rounding_type(ctx, name) === nothing || return _rw_name_rounded(st, ctx, env)
    # Keep a typed probability's original value for _rw_checked_log.
    # A bare alias already names the value on its right.
    rhs = st.args[2]
    cell = ctx.parts && _rw_cell_conversion(rhs) && _rw_keeps_elements(rhs.args[2])
    if ctx.parts && rhs isa Expr && (cell || name in (ctx.program.typed::Set{Symbol}))
        inner, _ = _rw_operand(rhs, ctx, env)
        inner !== nothing && inner.broadcast && inner.f === LogExpFunctions.logistic &&
            (cell || _rw_converts(ctx, name)) && return _rw_name_rounded(st, ctx, env, cell)
    end
    _rw_lift_definition(st, ctx, env)
end
function _rw_name_rounded(st, ctx::_RwContext, env, cell = false)
    value = st.args[2]
    # Cell lowering can put the conversion inside the assignment. Keep
    # the value before it, as for a separate declaration.
    rhs = cell ? value.args[3] : value
    rhs isa Expr && rhs.head in (:call, :let) || return (st,)
    raw = Symbol("#stable_unrounded#", length(ctx.named) + 1)
    ctx.counts[raw] = 1
    lifted = _rw_lift_definition(Expr(:(=), raw, rhs), ctx, env)
    # One group: the operands' names and the value's are kept or go together.
    names = lifted isa Tuple ? Symbol[] : pop!(ctx.named).names
    converted = cell ? Expr(:call, value.args[1], value.args[2], raw) : raw
    statements = Any[lifted..., Expr(:(=), st.args[1], converted)]
    push!(ctx.named, _RwNamed(statements, Symbol[names..., raw], st))
    statements
end
function _rw_lift_definition(st, ctx::_RwContext, env)
    rhs = st.args[2]
    rhs isa Expr && rhs.head in (:call, :let) && _rw_hides_operand(rhs, ctx) || return (st,)
    group = _RwNamed(Any[], Symbol[], st)
    call = _rw_name_bindings!(group, rhs, ctx, env)
    call === nothing && return (st,)
    lifted = _rw_lift_operands!(group, call, ctx)
    lifted === nothing && return (st,)
    push!(group.statements, Expr(:(=), st.args[1], lifted))
    isempty(group.names) && return (st,)
    push!(ctx.named, group)
    group.statements
end

# A stored logistic can use a dotted operation whose constructor has an
# effect of its own. Keep the actual argument at the assignment. A nested
# logistic stays in the broadcast it is part of.
function _rw_logistic_argument(ex, ctx::_RwContext)
    ctx.parts && Meta.isexpr(ex, :call) && length(ex.args) >= 2 || return nothing
    bc = last(ex.args)
    _rw_dotted_inner(bc) && _rw_resolve(bc.args[2], @__MODULE__) === LogExpFunctions.logistic &&
        !_rw_site_operand(bc.args[3]) || return nothing
    _rw_materialize_step(ex, ctx) && return bc
    f = _rw_resolve(ex.args[1], @__MODULE__)
    length(ex.args) == 2 && (f === _native_broadcast_materialize || f === Base.Broadcast.materialize) ? bc : nothing
end

# The arrays that a definition reads through names the pass gave to its operands. Such
# a name can hold a broadcast that is not computed yet, or a view, so a write into an
# array that its value reads ends each definition over the name too (`_rw_define!`).
# `entries` are those that it reads by an index alone (`_RwIndexed`). Only the arrays
# that the body writes in place count: another value for the name `x` changes nothing
# that was computed from `x` before.
function _rw_argument_reads(ctx::_RwContext, env, value, authored)
    reads = (; arrays = Symbol[], entries = Symbol[])
    isempty(ctx.program.written::Dict{Symbol,Int}) && return reads
    foreach(ex -> _rw_argument_reads!(reads, ex, ctx, env, false, false), (value, authored))
    reads
end
function _rw_argument_reads!(reads, ex, ctx::_RwContext, env, inside::Bool, indexed::Bool)
    if ex isa Symbol
        inside && haskey(ctx.program.written::Dict{Symbol,Int}, ex) && push!(indexed ? reads.entries : reads.arrays, ex)
        _rw_is_operand_name(ex) || return nothing
        foreach(v -> _rw_argument_reads!(reads, v, ctx, env, true, indexed), get(_rw_origins(ctx).values, ex, ()))
    elseif ex isa Expr && !(ex.head in (:quote, :inert, :meta))
        called = inside ? _rw_undotted_call(ex, ctx) : nothing
        if called !== nothing && called[1] === getindex
            before = length(reads.entries)
            foreach(a -> _rw_argument_reads!(reads, a, ctx, env, true, true), called[2])
            # `x[end]` is the entry at `lastindex(x)`.
            indices = ex.head === :ref ? _kernel_ref_indices(called[2][1], called[2][2:end]) : called[2][2:end]
            length(reads.entries) > before && !isempty(indices) && _all_of(i -> _rw_plain_index(i, ctx, env), indices) &&
                resize!(reads.entries, before)
            return nothing
        end
        inside && _rw_reads_by_value(ex, called, ctx) && return nothing
        foreach(a -> _rw_argument_reads!(reads, a, ctx, env, inside, indexed), ex.args)
    end
    nothing
end
# The function that `ex` calls without a dot and its operands, or `nothing` where that is
# not known. A name of the body is a value, not the function of that name.
function _rw_undotted_call(ex::Expr, ctx::_RwContext)
    ex.head === :ref && return (getindex, ex.args)
    ex.head === :call && !isempty(ex.args) || return nothing
    callee, operands = ex.args[1], Any[ex.args[2:end]...]
    slot = _callable_slot(callee)
    if slot !== nothing
        view = _rw_table_view(ctx, slot, operands)
        return view === nothing ? nothing : (view.f, operands)
    end
    callee isa Symbol && (haskey(ctx.counts, callee) || callee in ctx.params) && return nothing
    f = _rw_resolve(callee, @__MODULE__)
    f === nothing || _rw_is_broadcasted(f) ? nothing : (f, operands)
end
# Whether `x[i]` is an entry of `x`, or an array of its own with some of them: `i` is an
# integer of Julia's, `:`, a range or an array of them, or a mask. Any other index can be
# the author's.
function _rw_plain_index(i, ctx::_RwContext, env)
    (i isa Number || i === :(:)) && return true
    # The index of a plate has no definition.
    i isa Symbol && get(env, i, _RwAbsent()) === nothing && return true
    T = _rw_type(i, ctx.program.types::_RwTypes)
    T !== nothing && T <: Union{Base.BitInteger,Colon,Base.AbstractCartesianIndex,AbstractRange{<:Base.BitInteger},
                                Array{<:Union{Bool,Base.BitInteger}},BitArray}
end
# Whether a write into the arrays that `ex` reads leaves its value as it is, as `sum(x)`
# and `2 * x`. A dotted call that is not computed yet reads them later, and an author's
# function can give its argument back (`_rw_holds`), as can a copy that is made only
# where the types ask for one. `called` is what `ex` calls (`_rw_undotted_call`).
function _rw_reads_by_value(ex::Expr, called, ctx::_RwContext)
    _rw_copied(ex, ctx) === nothing ||
        return ex.args[1] === _CACHE_APPLY_ARG || _rw_resolve(ex.args[1], @__MODULE__) === _owned_copy
    dotted = _rw_materialize_step(ex, ctx) ? last(ex.args) :
        called !== nothing && _rw_materializes(called[1]) && length(called[2]) == 1 ? only(called[2]) : nothing
    if dotted !== nothing
        applied = _rw_dotted_call(dotted)
        return applied !== nothing && _rw_new_value(applied...)
    end
    called !== nothing && (_rw_holds(called[1], length(called[2])) != _RW_HELD || _rw_new_value(called...))
end
# The names that `ex` writes in place somewhere, as `x` in `x[1] = 3`.
function _rw_written_in_place!(names::Dict{Symbol,Int}, found, ex)
    ex isa Expr && !(ex.head in _RW_OPAQUE) || return names
    _rw_mutated!(names, ex, nothing)
    foreach(name -> names[name] = 2, _rw_written_names(found, ex.head === :do ? ex.args[1] : ex))
    foreach(a -> _rw_written_in_place!(names, found, a), ex.args)
    names
end

# Whether `ex` holds an undotted call of one of the rules' inner functions over
# an operand that is neither a literal nor a name.
function _rw_hides_operand(ex, ctx::_RwContext)
    ex isa Expr || return false
    (ex.head in _RW_OPAQUE || ex.head in _RW_CLOSURES) && return false
    _rw_logistic_argument(ex, ctx) !== nothing && return true
    if ex.head === :call && length(ex.args) == 2
        _rw_exp_or_logistic(_rw_resolve(ex.args[1], @__MODULE__)) &&
            !(ex.args[2] isa Union{Number,Symbol}) && return true
    end
    _rw_dotted_inner(ex) && _rw_hides_call(ex.args[3]) && return true
    exponent = _rw_written_exponent(ex)
    exponent !== nothing && _any_of(_rw_makes_array, _rw_dotted_leaves(exponent)) && return true
    ex.head in (:call, :let, :block, :(=)) && _any_of(a -> _rw_hides_operand(a, ctx), ex.args)
end

# A dotted call of one of the rules' inner functions.
_rw_dotted_inner(ex) = Meta.isexpr(ex, :call, 3) &&
    _rw_is_broadcasted(_rw_resolve(ex.args[1], @__MODULE__)) &&
    _rw_exp_or_logistic(_rw_resolve(ex.args[2], @__MODULE__))
# Whether an operand of a dotted call computes something no site can compute
# again as it is (`_rw_movable_arithmetic`): an undotted call, as the matrix
# product in `logistic.(a .+ X * b)`.
function _rw_hides_call(x)
    # Indexing is an undotted call too. Keep its result where it was read,
    # including any checks or user-defined getindex, just as for f(x).
    Meta.isexpr(x, :ref) && return true
    x isa Expr && x.head === :call && length(x.args) >= 2 || return false
    f = _rw_resolve(x.args[1], @__MODULE__)
    _rw_is_broadcasted(f) && return _any_of(_rw_hides_call, x.args[3:end])
    f === (+) || f === (-) || f === (*) ? _any_of(_rw_hides_call, x.args[2:end]) :
        !(f === _lane_gathered || f === _cell_array_gather)
end
# The dotted definition `ex` with those calls named, as the author could have
# named them: `v1 = X * b; p = logistic.(a .+ v1)`. A lazy dotted call
# evaluates nothing but its operands, in order, so every operand that is an
# expression, up to the last such call, is named in that order.
# In `p = 1 ./ (1 .+ exp.(-x))` the array `-x` is named too: the two logarithms
# `log.(p)` and `log1p.(.-p)` would each make it again.
function _rw_lift_dotted!(group::_RwNamed, ex, ctx::_RwContext)
    leaves = _rw_dotted_leaves(ex)
    written = Any[]
    _rw_written_arrays!(written, ex)
    last_call = findlast(x -> _rw_hides_call(x) || _any_of(w -> w === x, written), leaves)
    last_call === nothing && return nothing
    named = IdDict{Any,Symbol}()
    for leaf in leaves[1:last_call]
        named[leaf] = _rw_name!(group, leaf, ctx)
    end
    replace_leaves(x) = haskey(named, x) ? named[x] :
        x isa Expr ? Expr(x.head, _runtime_map(replace_leaves, x.args)...) : x
    replace_leaves(ex)
end

# The operands of a dotted call and of those fused into it that are expressions, in order.
_rw_dotted_leaves(ex) = _rw_dotted_leaves!(Any[], ex)
function _rw_dotted_leaves!(leaves::Vector{Any}, x)
    x isa Expr || return leaves
    f = x.head === :call && !isempty(x.args) ? _rw_resolve(x.args[1], @__MODULE__) : nothing
    if _rw_is_broadcasted(f)
        foreach(a -> _rw_dotted_leaves!(leaves, a), x.args[3:end])
    elseif _rw_wrapper(f) && length(x.args) >= 2
        _rw_dotted_leaves!(leaves, last(x.args))
    else
        push!(leaves, x)
    end
    leaves
end
# Those of them that make an array in the exponent of a logistic function written out with dots.
function _rw_written_arrays!(arrays::Vector{Any}, x)
    Meta.isexpr(x, :call) || return
    exponent = _rw_written_exponent(x)
    if exponent !== nothing
        for leaf in _rw_dotted_leaves(exponent)
            _rw_makes_array(leaf) && push!(arrays, leaf)
        end
    end
    foreach(a -> _rw_written_arrays!(arrays, a), x.args)
end
# An undotted call of a dotted call's operand, but for a read of a gathered row.
function _rw_makes_array(x)
    Meta.isexpr(x, :call) && length(x.args) >= 2 && _rw_read_parts(x) === nothing || return false
    f = _rw_resolve(x.args[1], @__MODULE__)
    !(f === _lane_gathered || f === _cell_array_gather)
end
# `w` of a dotted `1 ./ (1 .+ exp.(w))`, the logistic function of `-w` written out, or `nothing`.
function _rw_written_exponent(ex)
    quotient = _rw_dotted_call(ex)
    quotient !== nothing && quotient[1] === (/) && length(quotient[2]) == 2 && _rw_one(quotient[2][1]) || return nothing
    sum = _rw_dotted_call(quotient[2][2])
    sum !== nothing && sum[1] === (+) && length(sum[2]) == 2 || return nothing
    one, e = _rw_one(sum[2][1]) ? sum[2] : reverse(sum[2])
    called = _rw_one(one) ? _rw_dotted_call(e) : nothing
    called !== nothing && _rw_is_exp(called[1]) && length(called[2]) == 1 ? only(called[2]) : nothing
end

# The call an inlined source `let <param> = <arg>, … ; <call> end` makes, its
# parameters replaced by what they are bound to: a literal, a name the site can
# read, or a new name of the group. `nothing` when the body is no single call.
function _rw_name_bindings!(group::_RwNamed, rhs::Expr, ctx::_RwContext, env)
    rhs.head === :call && return _rw_plain_call(rhs) ? rhs : nothing
    length(rhs.args) == 2 || return nothing
    bindings, body = rhs.args
    pairs = Any[b for b in (bindings isa Expr && bindings.head === :block ? bindings.args : Any[bindings])
                if !(b isa LineNumberNode)]
    all(b -> b isa Expr && b.head === :(=) && length(b.args) == 2 && b.args[1] isa Symbol, pairs) ||
        return nothing
    statements = body isa Expr && body.head === :block ?
        Any[s for s in body.args if !(s isa LineNumberNode)] : Any[body]
    length(statements) == 1 && _rw_plain_call(only(statements)) || return nothing
    subst = Dict{Symbol,Any}()
    for b in pairs
        value = _rw_substitute(b.args[2], subst)
        subst[b.args[1]] = value isa Number || (value isa Symbol && _rw_available(value, ctx, env)) ?
            value : _rw_name!(group, value, ctx)
    end
    _rw_substitute(only(statements), subst)
end

# A call over positional arguments whose callee is a reference.
_rw_plain_call(ex) = ex isa Expr && ex.head === :call && !isempty(ex.args) &&
    (ex.args[1] isa Union{Symbol,GlobalRef,Function} || _callable_slot(ex.args[1]) !== nothing ||
     _rw_resolve(ex.args[1], @__MODULE__) !== nothing) &&
    !any(a -> a isa Expr && a.head in (:parameters, :kw, :...), ex.args)

# `ex` with the operand of each undotted exponential or logistic it holds named
# as one value, and every argument evaluated before such an operand named as
# one value too, lifted first; `nothing` when one is inside something other
# than a plain call (a branch, a block), which is left as written.
function _rw_lift_operands!(group::_RwNamed, ex, ctx::_RwContext)
    _rw_hides_operand(ex, ctx) || return ex
    _rw_plain_call(ex) || return nothing
    bc = _rw_logistic_argument(ex, ctx)
    if bc !== nothing
        x = _rw_name!(group, bc.args[3], ctx)
        return Expr(:call, ex.args[1:end-1]..., Expr(:call, bc.args[1], bc.args[2], x))
    end
    # A step that fills a reused array keeps its places in the program's tables:
    # by them the rules know it (`_rw_materialize_step`).
    if _rw_materialize_step(ex, ctx)
        filled = _rw_lift_operands!(group, last(ex.args), ctx)
        return filled === nothing ? nothing : Expr(:call, ex.args[1:3]..., filled)
    end
    f = _rw_resolve(ex.args[1], @__MODULE__)
    (_rw_wrapper(f) || _rw_is_broadcasted(f)) && return _rw_lift_dotted!(group, ex, ctx)
    args = ex.args[2:end]
    if length(args) == 1 && _rw_exp_or_logistic(_rw_resolve(ex.args[1], @__MODULE__))
        return Expr(:call, ex.args[1], _rw_name!(group, only(args), ctx))
    end
    at = findlast(a -> _rw_hides_operand(a, ctx), args)
    lifted = Any[]
    for (k, a) in enumerate(args)
        if k < at && a isa Expr
            inner = _rw_lift_operands!(group, a, ctx)
            inner === nothing && return nothing
            push!(lifted, _rw_name!(group, inner, ctx))
        elseif k == at
            inner = _rw_lift_operands!(group, a, ctx)
            inner === nothing && return nothing
            push!(lifted, inner)
        else
            push!(lifted, a)
        end
    end
    Expr(:call, ex.args[1], lifted...)
end

# A new name holding `value`, numbered in the walk's order (as `_rw_fresh`).
function _rw_name!(group::_RwNamed, value, ctx::_RwContext)
    name = _rw_operand_name(group, length(ctx.named) + 1, ctx)
    push!(group.statements, Expr(:(=), name, value))
    _rw_name!(group, name, value, ctx)
end
# The next name of the group with number `n`. The program can have some already, from an earlier pass.
function _rw_operand_name(group::_RwNamed, n::Int, ctx::_RwContext)
    k = length(group.names) + 1
    while true
        name = Symbol(_RW_OPERAND, n, "#", k)
        _symbol_get(ctx.counts, name, 0) == 0 && return name
        k += 1
    end
end
function _rw_name!(group::_RwNamed, name::Symbol, value, ctx::_RwContext)
    push!(group.names, name)
    ctx.program.asks isa _RwTypes && push!(ctx.program.asks.made, name => value)
    _rw_origins(ctx).values[name] = Any[value]
    ctx.counts[name] = 1
    name
end

# Gives each definition whose named operands nothing else reads its authored
# statement back, in `body`, the part of the program that can read them.
# `ctx.named` also holds the groups of other parts and those that got their
# statement back in an earlier call (a plate's cells come before the program).
# They have no reads in `body` to take away: counted, they would hide a read of
# an operand that they name again, and its definition would go too.
function _rw_restore_named!(body, ctx::_RwContext)
    isempty(ctx.named) && return body
    reads = _rw_reads!(Dict{Symbol,Int}(), body)
    standing = _rw_block_statements!(IdDict{Any,Nothing}(), body)
    authored = IdDict{Any,_RwNamed}()
    # The last first: its operands can be the names of an earlier one (`_rw_keep_operands`).
    for k in length(ctx.named):-1:1
        group = ctx.named[k]::_RwNamed
        haskey(standing, first(group.statements)) || continue
        own = Dict{Symbol,Int}()
        foreach(st -> _rw_reads!(own, st), group.statements)
        _all_of(name -> _symbol_get(reads, name, 0) == _symbol_get(own, name, 0), group.names) || continue
        authored[first(group.statements)] = group
        foreach(((name, n),) -> reads[name] = _symbol_get(reads, name, 0) - n, own)
        _rw_reads!(reads, group.authored)
        _rw_block_statements!(standing, group.authored)
    end
    isempty(authored) || _rw_restore_blocks!(body, authored)
    body
end
# The statements of the blocks that `_rw_restore_blocks!` visits.
function _rw_block_statements!(standing::IdDict{Any,Nothing}, ex)
    ex isa Expr || return standing
    (ex.head in _RW_OPAQUE || ex.head in _RW_CLOSURES) && return standing
    ex.head === :block && foreach(a -> a isa Expr && (standing[a] = nothing), ex.args)
    foreach(a -> _rw_block_statements!(standing, a), ex.args)
    standing
end
function _rw_restore_blocks!(ex, authored)
    ex isa Expr || return
    (ex.head in _RW_OPAQUE || ex.head in _RW_CLOSURES) && return
    if ex.head === :block
        args = Any[]
        k = 1
        while k <= length(ex.args)
            group = get(authored, ex.args[k], nothing)
            push!(args, group === nothing ? ex.args[k] : group.authored)
            k += group === nothing ? 1 : length(group.statements)
        end
        length(args) < length(ex.args) && (ex.args = args)
    end
    foreach(a -> _rw_restore_blocks!(a, authored), ex.args)
end

# --- removing what nothing reads ---------------------------------------------------

# Reads of each name in `ex`: every occurrence but an assignment's target and a
# declaration. On the final pass count the reads that only need a stored
# probability for a custom array separately, in `stored`.
function _rw_reads!(reads::Dict{Symbol,Int}, ex, stored = nothing)
    if ex isa Symbol
        reads[ex] = get(reads, ex, 0) + 1
    elseif ex isa Expr
        ex.head in (:quote, :inert, :meta) && return reads
        if ex.head === :(=) && ex.args[1] isa Symbol
            _rw_reads!(reads, ex.args[2], stored)
        elseif ex.head === :local
            for a in ex.args
                a isa Symbol && continue
                a isa Expr && a.head === :(::) && a.args[1] isa Symbol && continue
                _rw_reads!(reads, a, stored)
            end
        else
            if stored !== nothing && Meta.isexpr(ex, :call, 3) &&
               ex.args[1] isa GlobalRef && ex.args[1] == _rw_helper(:_RwStoredLogistic)
                p = ex.args[3]
                p isa Symbol && (stored[p] = get(stored, p, 0) + 1)
            end
            foreach(a -> _rw_reads!(reads, a, stored), ex.args)
        end
    end
    reads
end

# The names `ex` declares with `local` and no value, in order, each with its
# declaration (`x` or `x::T`). For broadcast elimination, also exclude names
# that can convert on assignment, including `x::T = value`.
function _rw_declared!(declared::Vector{Pair{Symbol,Any}}, ex, dense = nothing)
    ex isa Expr || return declared
    ex.head in (:quote, :inert, :meta) && return declared
    if ex.head === :local
        for a in ex.args
            name = Meta.isexpr(a, :(::), 2) ? a.args[1] : a
            name isa Symbol && push!(declared, name => a)
        end
    end
    if dense !== nothing && Meta.isexpr(ex, :(::), 2) && ex.args[1] isa Symbol
        push!(dense.typed, ex.args[1])
    end
    foreach(a -> _rw_declared!(declared, a, dense), ex.args)
    declared
end

# Standard Base broadcasting of exp or LogExpFunctions.logistic on one
# dense float vector has no size mismatch or throwing entry. Require the
# actual builtin operation, not a function with the same stable identity.
_rw_dense_float_vector(T) = T === Vector{Float32} || T === Vector{Float64}
function _rw_dense_broadcast(rhs)
    Meta.isexpr(rhs, :call, 2) && rhs.args[1] isa GlobalRef &&
        rhs.args[1] == _rw_helper(:_native_broadcast_materialize) || return nothing
    bc = rhs.args[2]
    Meta.isexpr(bc, :call) && length(bc.args) in (3, 4) &&
        bc.args[1] isa GlobalRef && bc.args[1] == _rw_helper(:_native_broadcasted) &&
        bc.args[2] isa GlobalRef && last(bc.args) isa Symbol ? bc : nothing
end
function _rw_dense_unary(bc)
    bc !== nothing && length(bc.args) == 3 || return nothing
    f = _rw_resolve(bc.args[2], @__MODULE__)
    f === exp || f === LogExpFunctions.logistic ? bc.args[3] : nothing
end

# Native formals carry their types in the signature. A source backend
# supplies translated types for its bare formals. In particular do not
# rely on a reactive recipe's inferred metadata as an input declaration.
function _rw_dense_inputs(types, params)
    inputs = Set{Symbol}()
    for (name, T) in types
        _rw_dense_float_vector(T) && name in params && push!(inputs, name)
    end
    isempty(inputs) ? nothing : (; inputs, typed = Set{Symbol}(), pure = IdDict{Expr,Nothing}())
end
function _rw_note_dense_block!(dense, body, proof)
    for st in body.args
        _rw_note_dense!(dense, st, proof)
        isempty(dense) && break
    end
end
function _rw_note_dense!(dense::Set{Symbol}, st, proof)
    isempty(dense) && return
    st isa LineNumberNode && return
    # _stable_body wraps the recipe's own block in the program block.
    if Meta.isexpr(st, :block)
        _rw_note_dense_block!(dense, st, proof)
        return empty!(dense)
    end
    if Meta.isexpr(st, :local) && all(a -> a isa Symbol ||
            (Meta.isexpr(a, :(::), 2) && a.args[1] isa Symbol && a.args[2] isa Type), st.args)
        return
    end
    if Meta.isexpr(st, :call, 3) && st.args[1] isa GlobalRef && st.args[1] == _rw_helper(:_input_check) &&
            st.args[2] isa QuoteNode && st.args[3] isa Symbol
        return
    end
    if Meta.isexpr(st, :(=), 2)
        name, rhs = st.args
    elseif Meta.isexpr(st, :let, 2)
        name, rhs = nothing, st
    else
        return empty!(dense)
    end
    # Writing an entry, also through another name, cannot rebind the vector.
    Meta.isexpr(name, :ref) && !isempty(name.args) && name.args[1] isa Symbol &&
        all(i -> i isa Int, @view name.args[2:end]) && rhs isa Union{Int,Float32,Float64} && return
    name === nothing || name isa Symbol && !(name in dense) || return empty!(dense)
    if Meta.isexpr(rhs, :let, 2)
        binding, body = rhs.args
        Meta.isexpr(binding, :block, 1) && (binding = only(binding.args))
        if Meta.isexpr(binding, :(=), 2) && binding.args[1] isa Symbol &&
                !_symbol_in(binding.args[1], dense) && !_symbol_in(binding.args[1], proof.typed) &&
                _symbol_in(binding.args[2], dense)
            # A separate recipe can be just `p = let u = x; logistic.(u) end`.
            value = _kernel_branch_unwrap(body)
            if name isa Symbol && !(name in proof.typed) &&
                    _rw_dense_unary(_rw_dense_broadcast(value)) === binding.args[1]
                proof.pure[rhs] = nothing
            elseif Meta.isexpr(body, :block)
                _rw_note_dense_block!(Set{Symbol}((binding.args[1],)), body, proof)
            end
        end
        return empty!(dense)
    end
    _symbol_in(name, proof.typed) && return empty!(dense)
    rhs isa Symbol && rhs in dense && return
    bc = _rw_dense_broadcast(rhs)
    bc !== nothing && _symbol_in(last(bc.args), dense) || return empty!(dense)
    if length(bc.args) == 4 && _rw_resolve(bc.args[2], @__MODULE__) === (*) &&
            bc.args[3] isa Union{Int,Float32,Float64}
        push!(dense, name)
    elseif _rw_dense_unary(bc) !== nothing
        # _rw_call_expr builds a fresh call at each occurrence. Restoring a
        # named operand can replace that call, in which case the proof lapses.
        proof.pure[rhs] = nothing
    else
        empty!(dense)
    end
end

# Whether `rhs` is a call of a pure, total inner function of the rules over
# names and literals, whose statement can go once nothing reads its name.
function _rw_pure(rhs, ctx::_RwContext)
    rhs isa Symbol && return true
    rhs isa Expr || return false
    dense = ctx.program === nothing ? nothing : ctx.program.dense
    dense !== nothing && haskey(dense.pure, rhs) && return true
    # Constructing a broadcast does not call its function. Materializing it
    # does, even when the program never reads the resulting array.
    _rw_materialize_step(rhs, ctx) && return false
    _rw_copied(rhs, ctx) === nothing || return _all_of(a -> a isa Symbol, @view rhs.args[rhs.args[1] === _CACHE_APPLY_ARG ? (4:4) : (2:end)])
    if rhs.head === :let
        length(rhs.args) == 2 || return false
        bindings, body = rhs.args
        for b in (bindings isa Expr && bindings.head === :block ? bindings.args : Any[bindings])
            b isa LineNumberNode && continue
            b isa Expr && b.head === :(=) && b.args[1] isa Symbol &&
                (b.args[2] isa Symbol || b.args[2] isa Number ||
                 _rw_read_parts(b.args[2]) !== nothing) || return false
        end
        statements = body isa Expr && body.head === :block ?
            Any[s for s in body.args if !(s isa LineNumberNode)] : Any[body]
        return length(statements) == 1 && _rw_pure(only(statements), ctx)
    end
    rhs.head === :call && !isempty(rhs.args) || return false
    simple(a) = a isa Symbol || a isa Number || _rw_read_parts(a) !== nothing
    slot = _callable_slot(rhs.args[1])
    if slot !== nothing
        # A table call of the raw function (`p = logistic(e)` in a cell).
        1 <= slot <= length(ctx.recipes) && ctx.recipes[slot] isa Recipe || return false
        op = ctx.recipes[slot].op
        return _rw_exp_or_logistic(op) &&
               all(simple, rhs.args[2:end])
    end
    f = _rw_resolve(rhs.args[1], @__MODULE__)
    if _rw_is_broadcasted(f)
        length(rhs.args) >= 2 || return false
        g = _rw_resolve(rhs.args[2], @__MODULE__)
        return _rw_exp_or_logistic(g) &&
               all(simple, rhs.args[3:end])
    end
    _rw_exp_or_logistic(f) && all(simple, rhs.args[2:end])
end
# Where the only uses of p are the fallback reads above, keep its constructor
# at the assignment, even if a branch skips every read. A custom constructor
# can return an ordinary descriptor, so check the source operand too.
@inline _rw_skip_logistic(x, bc) = _rw_sizes_decide(x, bc) && _rw_sizes_meet(bc)
@inline _rw_sizes_decide(x, bc) = _rw_log_input(x) && _rw_plain_entries(x) &&
    _rw_default_unary(bc, LogExpFunctions.logistic)
function _rw_stored_logistic(rhs::Expr, ctx::_RwContext)
    bc = last(rhs.args)
    _rw_dotted_inner(bc) && _rw_resolve(bc.args[2], @__MODULE__) === LogExpFunctions.logistic || return nothing
    x, arg = _rw_twice(ctx, bc.args[3])
    value, again = _rw_twice(ctx, Expr(:call, bc.args[1], bc.args[2], arg))
    materialize = Expr(:call, rhs.args[1:end-1]..., again)
    Expr(:if, Expr(:call, _rw_helper(:_rw_skip_logistic), x, value), nothing, materialize)
end

# An unread `exp.(w)`, `logistic.(w)` or `1 ./ (1 .+ exp.(w))` needs only a
# size check where the types say no entry can throw. Otherwise keep the
# original materialization, for instance for `logistic` of a matrix. With
# `stored`, only the fallback for a stored probability reads the value.
function _rw_unread_broadcast(rhs, ctx::_RwContext, stored::Bool = false)
    ctx.parts && rhs isa Expr || return nothing
    if rhs.head === :let && length(rhs.args) == 2
        inner = Meta.isexpr(rhs.args[2], :block) ? Any[s for s in rhs.args[2].args if !(s isa LineNumberNode)] : Any[rhs.args[2]]
        length(inner) == 1 || return nothing
        unread = _rw_unread_broadcast(only(inner), ctx, stored)
        return unread === nothing ? nothing : Expr(:let, rhs.args[1], Expr(:block, unread))
    end
    rhs.head === :call || return nothing
    if !_rw_materialize_step(rhs, ctx)
        f = _rw_resolve(rhs.args[1], @__MODULE__)
        (f === _native_broadcast_materialize || f === Base.Broadcast.materialize) && length(rhs.args) == 2 || return nothing
    end
    stored && return _rw_stored_logistic(rhs, ctx)
    bc = last(rhs.args)
    called = _rw_dotted_call(bc)
    called === nothing && return nothing
    exponent = length(called[2]) == 1 && _rw_exp_or_logistic(called[1]) ?
        only(called[2]) : _rw_written_exponent(bc)
    exponent !== nothing && _rw_dotted_arithmetic(exponent) || return nothing
    # A custom broadcast constructor must run just once, including when
    # its result still needs materializing.
    value, again = _rw_twice(ctx, bc)
    materialize = Expr(:call, rhs.args[1:end-1]..., again)
    Expr(:if, Expr(:call, GlobalRef(@__MODULE__, :_rw_only_sizes), value), nothing, materialize)
end
function _rw_dotted_arithmetic(ex)
    (ex isa Symbol || ex isa Number || _rw_read_parts(ex) !== nothing) && return true
    called = _rw_dotted_call(ex)
    called !== nothing && (called[1] === (+) || called[1] === (-) || called[1] === (*) || called[1] === _native_mul) &&
        _all_of(_rw_dotted_arithmetic, called[2])
end
# Whether the types say that no entry of the broadcast `b` can throw. Its lengths may not
# match, for which this throws as the broadcast does.
@inline _rw_only_sizes(b) = _rw_sizes_decide(b) && _rw_sizes_meet(b)
@inline _rw_sizes_meet(b) = (axes(b); true)
# The part of both questions that the types answer (`_nonalloc_known_checks!`).
@inline _rw_sizes_decide(b) = _rw_plain_entries(b)
# A name of the program can hold a broadcast of any function. One operand at a time, for
# the compiler.
@inline _rw_plain_entries(b::Broadcast.Broadcasted) = _rw_never_throws(b.f, b.args...) && _rw_all_plain(b.args...)
@inline _rw_never_throws(::Union{typeof(+),typeof(-),typeof(*),typeof(/),typeof(_native_mul)}, a, b) = true
@inline _rw_never_throws(::Union{typeof(-),_RwExp,typeof(LogExpFunctions.logistic)}, a) = true
@inline _rw_never_throws(f, args...) = false
const _RwPlainIndex = Union{Base.BitInteger,Base.OneTo{Int},Base.Slice{Base.OneTo{Int}},UnitRange{<:Base.BitInteger},
                            StepRange{<:Base.BitInteger,<:Base.BitInteger},Vector{Int}}
@inline _rw_log_input(x::SubArray{<:Any,<:Any,<:Any,<:Tuple{Vararg{_RwPlainIndex}}}) = _rw_log_input(parent(x))
@inline _rw_plain_entries(::Union{_RwPlainNumber,Bool,Tuple{Vararg{Union{_RwPlainNumber,Bool}}}}) = true
@inline _rw_plain_entries(::Union{Array{T},SubArray{T,<:Any,<:Array,<:Tuple{Vararg{_RwPlainIndex}}},Base.RefValue{T}}) where {T} =
    _rw_plain_type(T)
@inline _rw_plain_entries(_) = false
# Every place of an array of these holds a number. `Union{}` is a subtype of each of them too,
# and a place of that type throws when it is read. So may an index vector of a package's own.
@inline _rw_plain_type(::Type{T}) where {T} = isbitstype(T) && T <: Union{_RwPlainNumber,Bool}
@inline _rw_all_plain() = true
@inline _rw_all_plain(a, others...) = _rw_plain_entries(a) && _rw_all_plain(others...)
# The function and the operands of a dotted call that is part of a broadcast, or `nothing`.
_rw_dotted_call(ex) = _rw_fused(ex) && length(ex.args) >= 2 ? (_rw_resolve(ex.args[2], @__MODULE__), ex.args[3:end]) : nothing

# Remove pure statements whose names nothing reads. The outer block is fresh,
# but the walk can reuse an assignment target, loop header or callee from the
# input, including blocks inside them such as the index in `y[(p = logistic(v); 1)]`.
function _rw_drop_dead!(body::Expr, ctx::_RwContext, reads::Dict{Symbol,Int}, stored = nothing)
    args = _rw_kept_args(body, ctx, reads, true, stored)
    args === body.args && return false
    body.args = args
    true
end

# Rebuild only the paths to removed statements. Returning the original
# argument vector signals that the entire subtree is unchanged.
# `used` says whether the value of `ex` is read: the value of a block is that of
# its last statement, so an assignment that goes from the end of a block whose
# value is read leaves its right side (`y = begin t = x end`).
function _rw_kept_args(ex::Expr, ctx::_RwContext, reads::Dict{Symbol,Int}, used::Bool, stored)
    args = ex.args
    (ex.head in _RW_OPAQUE || ex.head in _RW_CLOSURES) && return args
    # An inlined source's binding of a name its body no longer reads (the
    # rewritten call reads the definition's operand instead) goes too, so the
    # name it bound can become unread.
    if ex.head === :let && length(ex.args) == 2
        bindings = ex.args[1]
        unread(b) = b isa Expr && b.head === :(=) && length(b.args) == 2 &&
            b.args[1] isa Symbol && _symbol_get(reads, b.args[1], 0) == 0 &&
            (b.args[2] isa Symbol || b.args[2] isa Number ||
             _rw_read_parts(b.args[2]) !== nothing)
        if bindings isa Expr && bindings.head === :block
            keep = Any[b for b in bindings.args if !unread(b)]
            length(keep) < length(bindings.args) && (args = Any[Expr(:block, keep...), ex.args[2]])
        elseif unread(bindings)
            args = Any[Expr(:block), ex.args[2]]
        end
    end
    last = 0
    if ex.head === :block
        changed = false
        for i in eachindex(ex.args)
            ex.args[i] isa LineNumberNode || (last = i)
        end
        keep = Any[]
        kept_last = 0
        for i in eachindex(ex.args)
            st = ex.args[i]
            a = st isa Expr && st.head === :(=) ? _rw_assignment(st) : nothing
            if a !== nothing && _symbol_get(ctx.counts, a[1], 0) == 1 && _symbol_get(reads, a[1], 0) == 0 &&
               _rw_pure(a[2], ctx)
                changed = true
                if used && i == last
                    push!(keep, a[2])
                    kept_last = length(keep)
                end
                continue
            end
            if a !== nothing && !(used && i == last) && _symbol_get(ctx.counts, a[1], 0) == 1
                n = _symbol_get(reads, a[1], 0)
                if n == 0 || (stored !== nothing && n == _symbol_get(stored, a[1], 0))
                    rhs = _rw_unread_broadcast(a[2], ctx, n > 0)
                    rhs === nothing || (changed = true; st = n == 0 ? rhs : Expr(:(=), a[1], rhs))
                end
            end
            push!(keep, st)
            i == last && (kept_last = length(keep))
        end
        changed && (args = keep)
        last = kept_last
    end
    for i in eachindex(args)
        child = args[i]
        child isa Expr || continue
        # What is read of a statement: the last one of a block whose value is read,
        # the arms of a conditional and the body of a `let` that are read themselves,
        # and the condition of a loop. The bindings of a `let`, the ranges of a `for`
        # and the body of a loop give no value.
        head = ex.head
        inner = head === :block ? used && i == last :
                head === :if || head === :elseif ? i == 1 || used :
                head === :let ? i == 2 && used :
                head === :while ? i == 1 :
                head === :for ? false : true
        kept = _rw_kept_args(child, ctx, reads, inner, stored)
        kept === child.args && continue
        args === ex.args && (args = copy(args))
        replacement = Expr(child.head)
        replacement.args = kept
        args[i] = replacement
    end
    args
end

# --- the pass -------------------------------------------------------------------

"""
    _stable_rewrites(ast::Expr, recipes::Tuple[, definitions]; hoisted = false, parts = true, asks = parts) -> Expr

The generated function `ast` with its numerically fragile compositions in their
stable forms (the file header). `recipes` holds what each position of the
callables table the body calls through runs: a lowered recipe, or a
non-allocating step. `definitions` binds parameters of `ast` to the
expressions that computed them before it, over other parameters of `ast` (a
source-reading backend's earlier statements, `jax_source`), so a composition
across them is found as one within the body is. With `hoisted = true` a
statement inside a loop reads a value defined outside it as it is, never
through its definition: a value hoisted out of a loop stays computed once
(`lower_batched`). With `parts = false` a kernel of a log-magnitude is
rewritten only where its call runs once, through its declared one-call form
(`jax_source`, which translates that form and not the parameter part's
`NamedTuple`). `exp(A)` of a square matrix is the matrix exponential, also in
a dotted call, as `x ./ exp(A)`. With `asks = true` the program asks by the type
of `A` when it runs. For a source-reading backend, `asks` holds the types of the
parameters that are known, and the program relies on no method that the backend
replaces by its own. With `asks = false` every undotted `f(x)`
in a dotted call has to be of a number (the gradient package gives no definition
where it is not). `plain` holds a function that gives the typed locals whose declaration
keeps their value (`_rw_converts`), for a caller that knows more types than `ast` shows.
Returns `ast` itself when nothing applies.
"""
Base.@nospecializeinfer function _stable_rewrites(ast::Expr, @nospecialize(recipes::Tuple),
                          definitions::Dict{Symbol,Any} = Dict{Symbol,Any}();
                          hoisted::Bool = false, parts::Bool = true, asks::Union{Bool,Dict{Symbol,Any}} = parts,
                          vectorize_cells::Bool = false, plain::Base.RefValue{Any} = Ref{Any}(nothing))
    ast.head in (:function, :->) && length(ast.args) == 2 &&
        ast.args[1] isa Expr && ast.args[1].head === :tuple || return ast
    scope = _RwScope()
    _rw_find_writes!(scope.writes, ast.args[2], _rw_binds!(Symbol[], ast.args[1]), recipes)
    counts = _rw_count!(Dict{Symbol,Int}(), ast.args[2], scope.writes)
    # A parameter that the body assigns once has two values as well. A `let` that
    # binds a parameter's name has a variable of its own.
    params, reassigned = Set{Symbol}(), Set{Symbol}()
    for arg in ast.args[1].args
        name = arg isa Symbol ? arg :
               arg isa Expr && arg.head === :(::) && arg.args[1] isa Symbol ? arg.args[1] : nothing
        name === nothing && continue
        assignments = _symbol_get(counts, name, 0)
        assignments == 0 && push!(params, name)
        assignments == 1 && _rw_rebinds(scope.writes.found, name, ast.args[2]) && push!(reassigned, name)
    end
    origins = _RwOrigins(ast.args[1], ast.args[2])
    dense = parts && asks === true ? _rw_dense_inputs(origins.types, params) :
        !parts && asks isa Dict{Symbol,Any} ? _rw_dense_inputs(asks, params) : nothing
    declared = _rw_declared!(Pair{Symbol,Any}[], ast.args[2], dense)
    # A parameter without a type is unknown, also where the body assigns it.
    inputs = copy(asks isa Dict{Symbol,Any} ? asks : origins.types)
    for arg in ast.args[1].args, name in _kernel_assignment_names!(Set{Symbol}(), arg)
        get!(inputs, name, nothing)
    end
    types = _RwTypes(ast.args[2], inputs)
    # A reactive getter's types are no declarations, as for `dense`.
    parts && asks isa Dict{Symbol,Any} && (plain = Ref{Any}(Set{Symbol}()))
    asks isa Dict{Symbol,Any} && (asks = types)
    typed = Set{Symbol}(name for (name, declaration) in declared if declaration isa Expr)
    program = (; counts = copy(counts), reads = _rw_reads!(Dict{Symbol,Int}(), ast.args[2]),
               declared, typed, plain, rounding = _rw_rounding_types(declared), rounded = Set{Symbol}(),
               written = _rw_written_in_place!(Dict{Symbol,Int}(), scope.writes.found, ast.args[2]), asks, types,
               reassigned, origins, dense, halves = Ref(0),
               own = Set{Symbol}())
    ctx = _RwContext(recipes, counts, params, Ref(0), hoisted, _RwLoop[], parts, vectorize_cells,
                     Any[], program)
    for (name, value) in definitions
        _rw_define!(scope, ctx, name, value)
    end
    body = _rw_expr(ast.args[2], ctx, scope)
    body isa Expr && body.head === :block || return ast
    _rw_restore_named!(body, ctx)
    body == ast.args[2] && return ast
    # A cell counts its own names (`_rw_cell_counts`).
    for group in ctx.named, name in (group::_RwNamed).names
        counts[name] = 1
    end
    stored = Dict{Symbol,Int}()
    while true
        reads = _rw_reads!(Dict{Symbol,Int}(), body, empty!(stored))
        # A declaration on a separate line still converts at assignment.
        # Neither dropping the RHS nor checking only its axes performs it.
        for name in typed
            n = get(reads, name, 0)
            n == get(stored, name, 0) || continue
            if _rw_converts(ctx, name)
                reads[name] = n + 1
                delete!(stored, name)
            elseif n > 0
                # `nothing` can take the place of a stored probability.
                body = _rw_bare_local(body, name)
            end
        end
        _rw_drop_dead!(body, ctx, reads, stored) || break
    end
    Expr(ast.head, ast.args[1], body)
end
