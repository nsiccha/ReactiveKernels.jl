# The value-only recipe skips work in both tails and returns the joint
# recipe's Float64 bits there. For `x >= 34`, `exp(-x) < 2^-48 <= eps(x) / 2`,
# so `x + log1p(exp(-x))` rounds to `x`: no `exp`. For `x < -37`,
# `exp(x) < 2^-53`, where Julia's `log1p` returns its argument: no `log1p`.
@_record_source @inline _rk_log1pexp_value(x) =
    x >= 34.0 ? x : x < -37.0 ? exp(x) : _rk_log1pexp_middle(x)

@_record_source @inline _rk_log1pexp_middle(x) =
    max(x, 0.0) + log1p(exp(-abs(x)))

# Each sign-specific primal is smooth at zero, with derivative 1/2 there.
# Splitting a near-zero value into its positive part and abs(x) gives ordinary
# AD two nonsmooth intermediates whose selected derivatives need not cancel.
# These arms retain the joint recipe's Float64 values, omitting an addition
# of zero for negative x, without relying on the generated derivative rule.
@_record_source @inline function _rk_log1pexp_middle(x::Float64)
    if x > 0.0
        x + log1p(exp(-x))
    else
        log1p(exp(x))
    end
end

# A joint numerical graph keeps the expensive exponential available to both
# the stable value and its partial. Planning selects the value-only recipe for
# a primal call and the joint recipe for a derivative cut.
# Keep the generic real-input helper available (notably for Float32); the
# result declarations retain the callable's existing Float64 output contract.
@kernel rk_log1pexp_graph(x::Real) = begin
    value::Float64 = _rk_log1pexp_value(x)
    q::Float64 = exp(-abs(x))
    @recipe (value, partial::Float64) = (max(x, 0.0) + log1p(q), ifelse(x >= 0, 1.0, q) / (1 + q))
    return value, partial
end

"""
    rk_log1pexp(x::Real)

Stable `log(1 + exp(x))` with a generated scalar derivative rule. The joint
value/partial graph shares `exp(-abs(x))`; neither tail evaluates `exp(abs(x))`.
A primal-only call selects a value recipe that returns `x` for `x >= 34`
without an `exp` and `exp(x)` for `x < -37` without a `log1p`, the same
Float64 values. The Float64 middle region uses sign-specific smooth
expressions, so ordinary differentiation of that primal itself gives `1/2`
at either signed zero. Supported AD adapters select the joint value/partial
recipe.
The result is Float64. Other real inputs retain the generic helper's
arithmetic before that output conversion.
"""
const rk_log1pexp = scalar_derivative_rule(rk_log1pexp_graph;
    primal=:value, partials=(x=:partial,), name=:rk_log1pexp)

# For an argument that is never positive, `max(x, 0)` is zero and
# `exp(-abs(x))` is `exp(x)`, so the joint recipe above is `log1p(q)` and
# `q / (1 + q)` with `q = exp(x)`, without its `abs`, `max` and sign select.
@kernel rk_log1pexp_nonpositive_graph(x::Real) = begin
    q::Float64 = exp(x)
    value::Float64 = log1p(q)
    @recipe (value, partial::Float64) = (log1p(q), q / (1 + q))
    return value, partial
end

"""
    rk_log1pexp_nonpositive(x::Real)

`log(1 + exp(x))` for an argument its caller knows is not positive, such as
the `-abs(t)` a stable law computes as `ifelse(t > 0, -t, t)`, with a
generated scalar derivative rule. The value and partial are `log1p(exp(x))`
and `exp(x) / (1 + exp(x))` from one exponential: for every `x <= 0`, tails
and both signed zeros included, the Float64 bits [`rk_log1pexp`](@ref)
returns, from less arithmetic. The sign is the caller's statement and is not
checked: a positive argument gets `log1p(exp(x))` too, which is `Inf` above
about 709 where `rk_log1pexp` returns `x`.
The result is Float64.
"""
const rk_log1pexp_nonpositive = scalar_derivative_rule(rk_log1pexp_nonpositive_graph;
    primal=:value, partials=(x=:partial,), name=:rk_log1pexp_nonpositive)

# ------------------------------------------------ the softplus of a vector loop
#
# Base's `log1p` chooses among range branches, so a loop that calls it stays
# scalar. `VectorLogarithms.log1p` is straight-line arithmetic: a loop over it runs
# as vector code, at about 1.7 ns a cell where the recipes above take about
# 8 ns. Called one number at a time it takes about twice as long as Base's,
# and one other call that keeps a loop scalar (Base's `log`, say) makes a cell
# with it twice as slow as before. So only a loop whose every call the
# compiler can vectorize calls it: a summed plate's cells
# (`_vector_safe_cell`) and a broadcast materialized by itself
# (`_vector_safe_broadcast`). Everywhere else `rk_log1pexp` and
# `LogExpFunctions.log1pexp` run as written.
@_record_source @inline _vector_log1p(q::Float64) = VectorLogarithms.log1p(q)

# `log1p(q)` for `0 <= q <= 1`, the only arguments of the vector softplus. The
# general function above carries two-number sums for every argument and was 8 of
# the 21 instructions a logistic regression's gradient took per row (AVX-512,
# 10,000 rows); this one saves 7 of them. Below `sqrt(2) - 1` it takes the series at
# `q`, above at `(1 + q) / 2 - 1`, which is exact, and adds back what `1 + q`
# rounded away. In a survey of 480,000 numbers its value was at most 0.82 units
# in the last place from the exact one, and the softplus stays within the 1.5
# stated below. `NaN` stays `NaN`. Scheme and coefficients are those of fdlibm's `log1p`:
#     Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
#     Developed at SunPro, a Sun Microsystems, Inc. business.
#     Permission to use, copy, modify, and distribute this software is freely
#     granted, provided that this notice is preserved.
@_record_source @inline function _vector_log1p_unit(q::Float64)
    u = 1.0 + q
    upper = u > 1.4142135623730951
    f = ifelse(upper, muladd(0.5, u, -1.0), q)
    lost = ifelse(upper, (q - (u - 1.0)) * muladd(-0.5, f, 0.5), 0.0)
    half = 0.5 * f * f
    s = f / (2.0 + f)
    z = s * s
    series = z * evalpoly(z, (6.666666666666735130e-01, 3.999999999940941908e-01,
                              2.857142874366239149e-01, 2.222219843214978396e-01,
                              1.818357216161805012e-01, 1.531383769920937332e-01,
                              1.479819860511658591e-01))
    log2_high = ifelse(upper, 6.93147180369123816490e-01, 0.0)
    log2_low = ifelse(upper, 1.90821492927058770002e-10, 0.0)
    log2_high - ((half - muladd(s, half + series, log2_low + lost)) - f)
end

# `exp(x)` for `x <= 0`, the only arguments of the vector softplus. Base's `exp`
# reads a table of 256 entries and handles both ends; without them the gradient of
# a logistic regression takes 2 fewer of its 14 instructions per row. `x` is
# `k * log(2) + r`. Adding `shifted`'s large number rounds to `k` and leaves `k`
# plus the bias of an exponent and 64 in the low bits, so `scale` is
# `2^(k + 64)`. The last factor takes the 64 back and rounds once, also where the
# result is a subnormal number. Below -746 the result is 0, and `NaN` stays `NaN`.
# The coefficients interpolate `(exp(r) - 1 - r) / r^2` at ten Chebyshev points of
# `abs(r) <= log(2) / 2`, with a relative error of 1.6e-17 in `exp(r)`. In a survey
# of 320,000 numbers the value was at most 1.0 units in the last place from the
# exact one where the result is a normal number, and Base's 0.52.
@_record_source @inline function _vector_exp_nonpositive(x::Float64)
    c = ifelse(x < -746.0, -746.0, x)
    shifted = muladd(c, 1.4426950408889634, 6.755399441056831e15)
    k = shifted - 6.755399441056831e15
    scale = reinterpret(Float64, reinterpret(UInt64, shifted) << 52)
    r = muladd(k, -1.90821492927058770002e-10, muladd(k, -6.93147180369123816490e-01, c))
    series = evalpoly(r, (0.5000000000000001, 0.16666666666666669, 0.04166666666662413,
                          0.008333333333330062, 0.0013888888917213717, 0.00019841269863053618,
                          2.4801521295954376e-5, 2.7557268459997064e-6,
                          2.7620088445409746e-7, 2.510038549551032e-8))
    (1.0 + muladd(r * r, series, r)) * scale * 5.421010862427522e-20
end

# `exp(-abs(x))` cannot overflow, and both tails follow from it without a
# branch. For `x >= 34`, `exp(-x) < 2^-48 <= eps(x) / 2`, so the sum rounds to
# `x`. For very negative `x` the first term is zero and `log1p` of a number
# below `2^-53` is that number, `exp(x)`. `max(x, 0)` is one half of this
# identity for `log(1 + exp(x))`, which is smooth at zero with derivative
# `logistic(x)`.
@_record_source @inline _vector_softplus_value(x::Float64) =
    max(x, 0.0) + _vector_log1p_unit(_vector_exp_nonpositive(-abs(x)))

# The value alone comes from the vector recipe. A derivative cut keeps Base's
# `exp` and `log1p` and the partial `rk_log1pexp_graph` authors: the loops that
# run a cut are not vector loops.
@kernel _vector_softplus_graph(x::Float64) = begin
    value::Float64 = _vector_softplus_value(x)
    q::Float64 = exp(-abs(x))
    @recipe (value, partial::Float64) = (max(x, 0.0) + log1p(q), ifelse(x >= 0, 1.0, q) / (1 + q))
    return value, partial
end

# `log(1 + exp(x))` of a `Float64` inside a vector loop. In a survey of 200,000
# numbers its value was at most about 1.6 units in the last place from the exact
# one. From `rk_log1pexp(x)` it usually differed by at most one unit, and by two
# at 443 of four million numbers between 0 and 0.02, at 49,392 of four million
# between 0.02 and 1 and at 14,103 of four million between -1 and 0. A derivative
# cut returns `rk_log1pexp`'s value and partial bit for bit.
const _vector_softplus = scalar_derivative_rule(_vector_softplus_graph;
    primal=:value, partials=(x=:partial,), name=:_vector_softplus)

# The vector softplus a vector loop calls: every `Float64` method below and
# the helpers' twins (vector_cells.jl) call this. It is the rule object
# `_vector_softplus` for every caller: a primal call, every AD backend, native
# Enzyme and the generated plate reverse, which reads this call as the rule's
# (`_pr_flatten!`) and runs its rule bodies natively.
#
# Native Enzyme differentiates the rule too, calling its value and partial out
# of line on every row, with Base's `exp` and `log1p`. Where the loaded Enzyme
# carried dogfood repair `simd_known_math_adjoints`, native Enzyme used to
# differentiate the vector value itself, as vector code (decision `1f13o16` of
# ReactiveKernels:flatppl-gap). On 18 December, with dogfood Enzyme `5337400a`
# and libEnzyme `d4ea6e59`, the rule's gradients were 1.14 to 1.30 times
# faster on RKPPL Bernoulli-logit plates of 200 to 5,000 rows and 3.4 times
# faster on 2,000 rows grouped into 2 cells. With the rule a fresh process took
# about 10 s longer to its first gradient (decision `1vdy7jp`).
@inline _vector_softplus_call(x::Float64) = _vector_softplus(x)

# What a vector loop calls where its source calls `rk_log1pexp` or
# `LogExpFunctions.log1pexp`: the vector softplus for a `Float64`, the source's
# own function for any other argument.
@inline _vector_rk_log1pexp(x::Float64) = _vector_softplus_call(x)
@inline _vector_rk_log1pexp(x) = rk_log1pexp(x)
@inline _vector_log1pexp(x::Float64) = _vector_softplus_call(x)
@inline _vector_log1pexp(x) = LogExpFunctions.log1pexp(x)

# The logarithms of a logistic are a softplus by definition
# (`loglogistic(x) = -log1pexp(-x)`, `log1mlogistic(x) = -log1pexp(x)`), so a
# vector loop computes them from the vector softplus too.
@inline _vector_loglogistic(x::Float64) = -_vector_softplus_call(-x)
@inline _vector_loglogistic(x) = LogExpFunctions.loglogistic(x)
@inline _vector_log1mlogistic(x::Float64) = -_vector_softplus_call(x)
@inline _vector_log1mlogistic(x) = LogExpFunctions.log1mlogistic(x)

# The vector loop's softplus of an argument that is never positive: no `abs`, no
# `max`, and the derivative cut of `rk_log1pexp_nonpositive`, bit for bit. A
# positive argument gets `log1p(exp(x))` too, so this rule keeps the general
# `exp` and `log1p`; its value is within two units in the last place of the
# vector softplus's. `VectorLogarithms.log1p` returns `Inf` above `1e307`, where that is
# `x` as long as `exp(x)` is finite.
@_record_source @inline _vector_softplus_nonpositive_value(x::Float64) =
    _vector_log1p_exp(x, _native_scalar_exp(x))
@_record_source @inline _vector_log1p_exp(x::Float64, q::Float64) =
    ifelse((x > 700.0) & (q < Inf), x, _vector_log1p(q))
@kernel _vector_softplus_nonpositive_graph(x::Float64) = begin
    value::Float64 = _vector_softplus_nonpositive_value(x)
    q::Float64 = exp(x)
    @recipe (value, partial::Float64) = (log1p(q), q / (1 + q))
    return value, partial
end
const _vector_softplus_nonpositive = scalar_derivative_rule(_vector_softplus_nonpositive_graph;
    primal=:value, partials=(x=:partial,), name=:_vector_softplus_nonpositive)

# What a vector loop calls for it, and what every caller differentiates there,
# as for the vector softplus (`_vector_softplus_call`): the rule.
@inline _vector_softplus_nonpositive_call(x::Float64) = _vector_softplus_nonpositive(x)

@inline _vector_rk_log1pexp_nonpositive(x::Float64) = _vector_softplus_nonpositive_call(x)
@inline _vector_rk_log1pexp_nonpositive(x) = rk_log1pexp_nonpositive(x)

# The two vector softplus rules where a loop that runs their cut is itself
# vector code: the generated plate reverse's SIMD sweep (`_pr_vector_rule`).
# The cut computes the vector value and the authored partial from one inlined
# exponential, the straight-line `log1p` and no branch. The value is the vector
# rule's, bit for bit. The partial is `rk_log1pexp`'s formula with the vector
# softplus's exponential, within two units in the last place of it, and
# `rk_log1pexp_nonpositive`'s bit for bit. Elsewhere a cut runs one cell at a
# time, where Base's `log1p` is faster.
@kernel _vector_softplus_joint_graph(x::Float64) = begin
    value::Float64 = _vector_softplus_value(x)
    q::Float64 = _vector_exp_nonpositive(-abs(x))
    @recipe (value, partial::Float64) =
        (max(x, 0.0) + _vector_log1p_unit(q), ifelse(x >= 0, 1.0, q) / (1 + q))
    return value, partial
end
const _vector_softplus_joint = scalar_derivative_rule(_vector_softplus_joint_graph;
    primal=:value, partials=(x=:partial,), name=:_vector_softplus_joint)
@kernel _vector_softplus_nonpositive_joint_graph(x::Float64) = begin
    value::Float64 = _vector_softplus_nonpositive_value(x)
    q::Float64 = _native_scalar_exp(x)
    @recipe (value, partial::Float64) = (_vector_log1p_exp(x, q), q / (1 + q))
    return value, partial
end
const _vector_softplus_nonpositive_joint = scalar_derivative_rule(
    _vector_softplus_nonpositive_joint_graph;
    primal=:value, partials=(x=:partial,), name=:_vector_softplus_nonpositive_joint)
_pr_vector_rule(::typeof(_vector_softplus)) = :_vector_softplus_joint
_pr_vector_rule(::typeof(_vector_softplus_nonpositive)) = :_vector_softplus_nonpositive_joint

_cell_known_total_return(::Type{<:Union{typeof(rk_log1pexp),typeof(_vector_rk_log1pexp),
                                        typeof(rk_log1pexp_nonpositive),
                                        typeof(_vector_rk_log1pexp_nonpositive)}},
                         args::Vector{Any}) =
    length(args) == 1 && _cell_real_type(args[1]) ? Float64 : nothing
_cell_known_total_return(::Type{<:Union{typeof(_vector_log1pexp),typeof(_vector_loglogistic),
                                        typeof(_vector_log1mlogistic)}},
                         args::Vector{Any}) =
    length(args) == 1 && _cell_real_type(args[1]) ? float(args[1]) : nothing

# The loop whose compiled form `_vector_doubles` reads: a sum over the vector
# softplus, as a summed plate's cell loop runs it.
function _vector_softplus_probe(x::Vector{Float64})
    total = 0.0
    @inbounds @simd for i in eachindex(x)
        total += _vector_softplus_value(x[i])
    end
    total
end

# How many `Float64` one vector holds in the code this process compiles for a
# sum over the vector softplus: 8 with AVX-512, 4 with AVX2, 2 with SSE2 or
# NEON, 1 where the loop stays scalar. It is read once per process from the
# compiled loop itself, so it follows the CPU target Julia was started with
# (`-C`), which a query of the host's CPU does not. 0 means not read yet
# (`__init__` resets it: an image must not carry another process's answer).
const _VECTOR_DOUBLES = Ref(0)
function _vector_doubles()
    doubles = _VECTOR_DOUBLES[]
    doubles == 0 || return doubles
    code = _llvm_code(_vector_softplus_probe, Tuple{Vector{Float64}})
    widths = (parse(Int, m.captures[1]) for m in eachmatch(r"<(\d+) x double>", code))
    _VECTOR_DOUBLES[] = maximum(widths; init = 1)
end

# Whether this process's compiler runs the materialize step's folded loop
# (`_direct_fill_folded!`) of the vector softplus over a view as vector code:
# AVX-512 does (masked vector steps), AVX2 leaves it scalar. Read once per
# process from that compiled loop, as `_vector_doubles` is, on the first
# broadcast or generated reverse that asks for a masked softplus step.
# 0 means not read yet, and a broadcast then runs the unfolded loop
# (`__init__` resets it), 1 folds, 2 does not.
const _VECTOR_FOLDS = Ref(0)
function _vector_folds()
    folds = _VECTOR_FOLDS[]
    folds == 0 || return folds == 1
    view_type = SubArray{Float64,1,Vector{Float64},Tuple{UnitRange{Int}},true}
    vector = occursin(r"<\d+ x double>", _llvm_code(_direct_fill_folded!,
        Tuple{Vector{Float64},_DirectCall{typeof(_vector_log1pexp),Tuple{view_type}},Base.OneTo{Int}}))
    _VECTOR_FOLDS[] = vector ? 1 : 2
    vector
end

# The vector softplus costs about twice the scalar one a cell, so it pays off
# only where a vector holds at least four cells: per cell of a summed loop,
# 1.8 ns against 11.7 ns with eight (Zen 5) and 5.3 ns against 9.6 ns with
# four (Zen 3). With two it would be level at best, so those loops keep the
# source's softplus.
const _VECTOR_SOFTPLUS_DOUBLES = 4

# The functions that compute a softplus, each with the name of its vector twin.
_vector_softplus_twins() = ((rk_log1pexp, :_vector_rk_log1pexp),
    (rk_log1pexp_nonpositive, :_vector_rk_log1pexp_nonpositive),
    (LogExpFunctions.log1pexp, :_vector_log1pexp),
    (LogExpFunctions.loglogistic, :_vector_loglogistic),
    (LogExpFunctions.log1mlogistic, :_vector_log1mlogistic))

# The vector twin of such a function where a vector holds `doubles` cells (this
# process's CPU unless given), or `nothing`.
function _vector_softplus_twin(f, doubles = _vector_doubles())
    doubles < _VECTOR_SOFTPLUS_DOUBLES && return nothing
    for (source, twin) in _vector_softplus_twins()
        f === source && return twin
    end
    nothing
end

# The function a vector-loop call stands for, for the passes that read a cell
# by the function it computes: `LogExpFunctions.log1pexp` for either softplus
# twin, the nonpositive softplus and the logistic logarithm for their twins.
_vector_softplus_source(f) =
    f === _vector_rk_log1pexp || f === _vector_log1pexp ? LogExpFunctions.log1pexp :
    f === _vector_rk_log1pexp_nonpositive ? rk_log1pexp_nonpositive :
    f === _vector_loglogistic ? LogExpFunctions.loglogistic :
    f === _vector_log1mlogistic ? LogExpFunctions.log1mlogistic : f

# Calls known to leave a loop straight-line arithmetic: the compiler turns a
# loop of these into vector code. They are the answers that need no asking;
# for a call of any other function the compiler is asked (`_vector_compiles`,
# vector_cells.jl).
_vector_safe_function(f) = f === (+) || f === (-) || f === (*) || f === (/) ||
    f === _native_mul || f === _native_scalar_exp ||
    f === abs || f === abs2 || f === max || f === min || f === ifelse || f === muladd ||
    f === float || f === identity || f === Float64 ||
    f === (<) || f === (<=) || f === (>) || f === (>=) || f === (==) || f === (!=) ||
    f === (!) || f === (&) || f === (|) || f === xor || f === isfinite || f === _rw_minus ||
    f === Base.CartesianIndex || f === Base.Broadcast._broadcast_getindex ||
    f === _plate_read || f === _plate_total_add || f === _cell_multiplicity_weighted ||
    f === rk_log1pexp || f === LogExpFunctions.log1pexp || f === rk_log1pexp_nonpositive ||
    f === _vector_rk_log1pexp || f === _vector_log1pexp || f === _vector_rk_log1pexp_nonpositive ||
    f === _vector_loglogistic || f === _vector_log1mlogistic

# Whether a summed plate's cell `ex` is straight-line arithmetic: assignments
# and calls that leave a loop vector code, with no lazy branch, loop or indexed
# read of its own (a constant's table read aside). A call is one of
# `safe_function`'s, or one the compiler turns into vector code together with
# the expressions it is given (`_vector_compiles`). `callable(callee)` answers
# the function a callee that is not a global names, or `nothing`.
function _vector_safe_cell(ex, callable = Returns(nothing), safe_function = _vector_safe_function)
    ex isa Expr || return true
    head = ex.head
    head in (:quote, :inert, :meta, :inbounds, :boundscheck, :loopinfo, :line) && return true
    if head === :call
        isempty(ex.args) && return false
        value = _vector_callee_value(ex.args[1])
        value === nothing && (value = callable(ex.args[1]))
        value === nothing && return false
        safe_function(something(value)) || return _vector_compiles(ex, callable)
        return _all_of(arg -> _vector_safe_cell(arg, callable, safe_function), @view ex.args[2:end])
    elseif head === :ref
        return length(ex.args) == 2 && ex.args[1] === _CONSTANTS_ARG
    elseif head in (:block, :(=), :local, :let, :tuple, :(::))
        return _all_of(arg -> _vector_safe_cell(arg, callable, safe_function), ex.args)
    end
    false
end

# Whether a broadcast of a softplus over operands of these types is vector
# code once materialized: each operand is a number or an array of Julia's own
# (`_julia_array`), or a lazy broadcast of `_vector_safe_function`s over such
# operands. An array type of another package can have methods of its own for
# each part of a broadcast (`broadcasted`, `similar`, `copyto!`), so a broadcast
# that reads one runs as the source has it. The function a
# dotted helper of the stable rewrites is given is an operand too (`_RwFn`),
# and leaves the choice to the helper. A nonallocating
# program's step reads its operands at its own index, its parameter views
# included (`_materialize_direct!`).
_vector_safe_broadcast(types) = all(_vector_safe_operand, types)
_vector_safe_operand(T) = T isa Type && (T <: Union{_JoinedNumber,_RwFn} || _julia_array(T) ||
    T isa DataType && T <: Base.Broadcast.Broadcasted && length(T.parameters) == 4 &&
    _vector_safe_broadcast_function(T.parameters[3]) &&
    T.parameters[4] isa DataType && T.parameters[4] <: Tuple &&
    all(_vector_safe_operand, T.parameters[4].parameters))
# Whether `T` is an array of Julia's own over Julia's own numbers.
_julia_array(T) = isconcretetype(T) && (T <: Array{<:_JoinedNumber} ||
    T <: Union{UnitRange{<:_JoinedNumber},Base.OneTo{<:_JoinedNumber},StepRange{<:_JoinedNumber,<:_JoinedNumber},
               LinRange{<:_JoinedNumber,Int},
               StepRangeLen{<:_JoinedNumber,<:Union{_JoinedNumber,Base.TwicePrecision},<:Union{_JoinedNumber,Base.TwicePrecision},Int}} ||
    T <: Union{Base.ReshapedArray,LinearAlgebra.Adjoint,LinearAlgebra.Transpose} && _julia_array(fieldtype(T, :parent)) ||
    T <: SubArray && _julia_array(fieldtype(T, :parent)) && all(_julia_index, fieldtype(T, :indices).parameters))
_julia_index(I) = I <: Base.BitInteger || I <: Base.Slice{<:Base.OneTo} || _julia_array(I)
# Only the outermost call gets its twin, so a softplus among the operands stays
# the source's and keeps the loop scalar.
_vector_safe_broadcast_function(F) = F isa DataType && isdefined(F, :instance) &&
    _vector_safe_function(F.instance) && !_any_of(row -> row[1] === F.instance, _vector_softplus_twins())

# The function a callee expression names, when it is a global that is bound.
function _vector_callee_value(callee)
    callee isa GlobalRef && isdefined(callee.mod, callee.name) &&
        return Some(getglobal(callee.mod, callee.name))
    callee isa Function && return Some(callee)
    nothing
end

# `ex` with each softplus call replaced by its vector twin, or `ex` itself
# where it holds none. `ex` is code a vector loop runs: a summed plate's cell.
# `callable(callee)` answers the function a callee that is not a global names,
# or `nothing`.
function _vector_softplus_calls(ex, callable = Returns(nothing))
    ex isa Expr || return ex
    ex.head in (:quote, :inert, :meta, :macrocall) && return ex
    args = Any[_vector_softplus_calls(arg, callable) for arg in ex.args]
    changed = any(i -> args[i] !== ex.args[i], eachindex(args))
    if ex.head === :call && !isempty(args)
        value = _vector_callee_value(ex.args[1])
        value === nothing && (value = callable(ex.args[1]))
        twin = value === nothing ? nothing : _vector_softplus_twin(something(value))
        twin === nothing || (args[1] = GlobalRef(@__MODULE__, twin); changed = true)
    end
    changed ? Expr(ex.head, args...) : ex
end
