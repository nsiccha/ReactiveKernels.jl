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
# scalar. SLEEFPirates' `log1p` is straight-line arithmetic: a loop over it runs
# as vector code, at about 1.7 ns a cell where the recipes above take about
# 8 ns. Called one number at a time it takes about twice as long as Base's,
# and one other call that keeps a loop scalar (Base's `log`, say) makes a cell
# with it twice as slow as before. So only a loop whose every call the
# compiler can vectorize calls it: a summed plate's cells
# (`_vector_safe_cell`) and a broadcast materialized by itself
# (`_vector_safe_broadcast`). Everywhere else `rk_log1pexp` and
# `LogExpFunctions.log1pexp` run as written.
@_record_source @inline _vector_log1p(q::Float64) = SLEEFPirates.log1p(q)

# `exp(-abs(x))` cannot overflow, and both tails follow from it without a
# branch. For `x >= 34`, `exp(-x) < 2^-48 <= eps(x) / 2`, so the sum rounds to
# `x`. For very negative `x` the first term is zero and `log1p` of a number
# below `2^-53` is that number, `exp(x)`. `max(x, 0)` is one half of this
# identity for `log(1 + exp(x))`, which is smooth at zero with derivative
# `logistic(x)`. The exponential is Base's, inlined where it is called
# (`_native_scalar_exp`).
@_record_source @inline _vector_softplus_value(x::Float64) =
    max(x, 0.0) + _vector_log1p(_native_scalar_exp(-abs(x)))

# The value alone comes from the vector recipe. A derivative cut keeps Base's
# `exp` and `log1p` and the partial `rk_log1pexp_graph` authors: the loops that
# run a cut are not vector loops.
@kernel _vector_softplus_graph(x::Float64) = begin
    value::Float64 = _vector_softplus_value(x)
    q::Float64 = exp(-abs(x))
    @recipe (value, partial::Float64) = (max(x, 0.0) + log1p(q), ifelse(x >= 0, 1.0, q) / (1 + q))
    return value, partial
end

# `log(1 + exp(x))` of a `Float64` inside a vector loop. Its value agrees with
# `rk_log1pexp(x)` to one unit in the last place, and a derivative cut returns
# `rk_log1pexp`'s value and partial bit for bit.
const _vector_softplus = scalar_derivative_rule(_vector_softplus_graph;
    primal=:value, partials=(x=:partial,), name=:_vector_softplus)

# The vector softplus a vector loop calls: every `Float64` method below and
# the helpers' twins (vector_cells.jl) call this.
#
# Outside native Enzyme it is the rule object `_vector_softplus`.
# `EnzymeCore.within_autodiff()` is the constant `false` there. So a primal
# call, every other AD backend and the generated plate reverse call the rule
# as before. The generated plate reverse reads this call as the rule's
# (`_pr_flatten!`), and its rule bodies run natively.
#
# Native Enzyme folds `within_autodiff()` to `true` when it compiles a
# derivative and differentiates `_vector_softplus_enzyme`. Neither path is a
# branch in the compiled loop.
@inline _vector_softplus_call(x::Float64) =
    EnzymeCore.within_autodiff() ? _vector_softplus_enzyme(x) : _vector_softplus(x)

# What native Enzyme differentiates where a vector loop calls the softplus.
# Here it is the rule, whose value and partial Enzyme calls out of line on
# every row, with Base's `exp` and `log1p`. Plain Enzyme reversed the vector
# recipe about four times slower.
#
# Where the loaded Enzyme carries dogfood repair `simd_known_math_adjoints`,
# the Enzyme extension adds the `Float64` method that returns the vector
# recipe (`_vector_softplus_recipe`). Enzyme then differentiates the recipe
# itself as vector code. On an
# RKPPL Bernoulli-logit plate this measured 0.8 to 1.0 times the gradient time,
# with a first gradient about 45% shorter (decision `1f13o16` of
# ReactiveKernels:flatppl-gap).
#
# This rule fallback goes once a registered Enzyme release carries the repair:
# registered Enzyme from 0.13.220 pins its `Enzyme_jll` exactly, and no release
# carries it yet. That release then becomes the Enzyme compat floor. The
# recipe becomes this function's only method, and the extension's switch goes.
@inline _vector_softplus_enzyme(x::Real) = _vector_softplus(x)

# The vector recipe native Enzyme differentiates (`_vector_softplus_enzyme`).
# Its Float64 values are `_vector_softplus_value`'s, bit for bit
# (test/test_shared_softplus.jl). One comparison selects both operands:
# `x + log1p(exp(-x))` for `x >= 0` and `log1p(exp(x))` below. Each operand is
# smooth, and both have derivative `1/2` at zero, so the ordinary derivative
# is `logistic(x)` whichever one a signed zero selects, however the compiler
# rewrites the code that computes `x`.
#
# `_vector_softplus_value` has kinks at zero, in `max` and `abs`, and Enzyme
# takes their derivatives there by different comparisons. In a plate cell
# `-softplus(ifelse(y, -e, e))`, LLVM folds `abs(ifelse(y, -e, e))` to
# `abs(e)`, so `abs`'s derivative is taken on the other side of zero from the
# selected value. At `e = -0.0` the cell's ordinary derivative was `3/2` for
# `y = true` and `1/2` for `y = false`, not `1/2` and `-1/2` (native Enzyme,
# dogfood and registered). Spelling `max(x, 0)` as `ifelse(x >= 0, x, 0)`
# leaves `abs`, and the cell's derivative for `y = true` is then `3/2` at
# either zero. As a primal this form takes about 8% longer in a vector loop
# (5,000 rows, Julia 1.10, AVX-512), so primal calls and the rule keep
# `_vector_softplus_value`.
@inline function _vector_softplus_recipe(x::Float64)
    upper = x >= 0.0
    ifelse(upper, x, 0.0) + _vector_log1p(_native_scalar_exp(ifelse(upper, -x, x)))
end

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

# The vector loop's softplus of an argument that is never positive: the vector
# softplus's value without its `abs` and `max` (the same bits there), and the
# derivative cut of `rk_log1pexp_nonpositive`, bit for bit.
@_record_source @inline _vector_softplus_nonpositive_value(x::Float64) =
    _vector_log1p(_native_scalar_exp(x))
@kernel _vector_softplus_nonpositive_graph(x::Float64) = begin
    value::Float64 = _vector_softplus_nonpositive_value(x)
    q::Float64 = exp(x)
    @recipe (value, partial::Float64) = (log1p(q), q / (1 + q))
    return value, partial
end
const _vector_softplus_nonpositive = scalar_derivative_rule(_vector_softplus_nonpositive_graph;
    primal=:value, partials=(x=:partial,), name=:_vector_softplus_nonpositive)

# What a vector loop calls for it, and what native Enzyme differentiates there,
# chosen as for the vector softplus (`_vector_softplus_call`): the rule, or
# where the loaded Enzyme carries `simd_known_math_adjoints` the value's own
# recipe, through a `Float64` method the Enzyme extension adds. The value has no
# `abs`, `max` or select, so it needs no second spelling for its derivative.
@inline _vector_softplus_nonpositive_call(x::Float64) =
    EnzymeCore.within_autodiff() ? _vector_softplus_nonpositive_enzyme(x) :
    _vector_softplus_nonpositive(x)
@inline _vector_softplus_nonpositive_enzyme(x::Real) = _vector_softplus_nonpositive(x)

@inline _vector_rk_log1pexp_nonpositive(x::Float64) = _vector_softplus_nonpositive_call(x)
@inline _vector_rk_log1pexp_nonpositive(x) = rk_log1pexp_nonpositive(x)

# The two vector softplus rules where a loop that runs their cut is itself
# vector code: the generated plate reverse's SIMD sweep (`_pr_vector_rule`).
# The cut computes the vector value and the authored partial from one inlined
# exponential, the straight-line `log1p` and no branch: the value is the vector
# rule's and the partial `rk_log1pexp`'s (`rk_log1pexp_nonpositive`'s), bit for
# bit. Elsewhere a cut runs one cell at a time, where Base's `log1p` is faster.
@kernel _vector_softplus_joint_graph(x::Float64) = begin
    value::Float64 = _vector_softplus_value(x)
    q::Float64 = _native_scalar_exp(-abs(x))
    @recipe (value, partial::Float64) =
        (max(x, 0.0) + _vector_log1p(q), ifelse(x >= 0, 1.0, q) / (1 + q))
    return value, partial
end
const _vector_softplus_joint = scalar_derivative_rule(_vector_softplus_joint_graph;
    primal=:value, partials=(x=:partial,), name=:_vector_softplus_joint)
@kernel _vector_softplus_nonpositive_joint_graph(x::Float64) = begin
    value::Float64 = _vector_softplus_nonpositive_value(x)
    q::Float64 = _native_scalar_exp(x)
    @recipe (value, partial::Float64) = (_vector_log1p(q), q / (1 + q))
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
    io = IOBuffer()
    InteractiveUtils.code_llvm(io, _vector_softplus_probe, Tuple{Vector{Float64}}; debuginfo = :none)
    widths = (parse(Int, m.captures[1]) for m in eachmatch(r"<(\d+) x double>", String(take!(io))))
    _VECTOR_DOUBLES[] = maximum(widths; init = 1)
end

# Whether this process's compiler runs the materialize step's folded loop
# (`_direct_fill_folded!`) of the vector softplus over a view as vector code:
# AVX-512 does (masked vector steps), AVX2 leaves it scalar. Read once per
# process from that compiled loop, as `_vector_doubles` is, when a program
# first applies the vector softplus to a broadcast; 0 means not read yet,
# and a step then runs the unfolded loop (`__init__` resets it), 1 folds,
# 2 does not.
const _VECTOR_FOLDS = Ref(0)
function _vector_folds()
    folds = _VECTOR_FOLDS[]
    folds == 0 || return folds == 1
    view_type = SubArray{Float64,1,Vector{Float64},Tuple{UnitRange{Int}},true}
    io = IOBuffer()
    InteractiveUtils.code_llvm(io, _direct_fill_folded!,
        Tuple{Vector{Float64},_DirectCall{typeof(_vector_log1pexp),Tuple{view_type}},Base.OneTo{Int}};
        debuginfo = :none)
    vector = occursin(r"<\d+ x double>", String(take!(io)))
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
    f === (!) || f === (&) || f === (|) || f === xor || f === isfinite ||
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
# code once materialized: each operand is an array or a number, or a lazy
# broadcast of `_vector_safe_function`s over such operands. A nonallocating
# program's step reads its operands at its own index, its parameter views
# included (`_materialize_direct!`).
_vector_safe_broadcast(types) = all(_vector_safe_operand, types)
_vector_safe_operand(T) = T isa Type && (T <: Union{Number,AbstractArray{<:Number}} ||
    T isa DataType && T <: Base.Broadcast.Broadcasted && length(T.parameters) == 4 &&
    _vector_safe_broadcast_function(T.parameters[3]) &&
    T.parameters[4] isa DataType && T.parameters[4] <: Tuple &&
    all(_vector_safe_operand, T.parameters[4].parameters))
_vector_safe_broadcast_function(F) = F isa DataType && isdefined(F, :instance) &&
    _vector_safe_function(F.instance)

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
