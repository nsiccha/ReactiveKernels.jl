# `@rkppl` program → Wren model.
#
# | `@rkppl` statement                         | Wren statement                                    |
# | ------------------------------------------ | ------------------------------------------------- |
# | `x ~ D(a, b)`                              | `x ~ D(a, b)`                                     |
# | `y ~ D(a, b)`, observed                    | `@observe y ~ D(a, b)`                            |
# | `x[1:n] .~ D(a, b)`, numbers `a`, `b`      | `@iid x ~ D(a, b) size=n`                         |
# | `x[1:n] .~ D.(a, b)`, an array among them  | `x ~ independent(D.(a, b))`                       |
# | `y .~ D.(a, b)`, observed                  | `@batch for i in eachindex(y) @observe y[i] ~ D(a[i], b) end` |
# | `y .~ D.(f.(a), b)`, observed              | `y_μ = f.(a)`, then the loop over `y_μ[i]`        |
# | `@plate for i in R … y[i] ~ D(a, b) … end` | `for i in R … @observe y[i] ~ D(a, b) … end` (`@batch for` without cell locals) |
# | `name = value`                             | `name = value`                                    |
# | `x ~ restricted(D(a, b), lo, hi)`          | flat prior on `(lo, hi)`, then `@observe x ~ D(a, b)` |
# | an observed `y` whose type admits `missing` | `for i in eachindex(y) if !ismissing(y[i]) @observe y[i] ~ D(…) end end` |
# | `@plate for i in R … z[i] ~ D … end`       | `z = Vector{Float64}(undef, length(R))`, then `for i in R … z[i] ~ D … end` |
# | `@scan begin h[1] ~ …; for t in 2:T … end end` | `h = Vector{Float64}(undef, T)`, the seeds, then the loop |
# | `c[levels(g)] .~ D(a, b)`, read `c[g]`     | `@iid c ~ D(a, b) size=length(levels(g))`, read `c[g_code]` |
# | `b[1:K] ~ MvNormal(m, S)`                  | `b ~ MvNormalScale(m, cholesky(Symmetric(S)).L)`  |
# | `eachrow(B[levels(g), 1:K]) .~ D`          | `B = Matrix{Float64}(undef, …)`, then `B[j, :] ~ D` per row |
# | `z ~ sm(a)`                                | `z_value = (z ~ sm(a))`, `@wren function sm(…)`   |

# The authored program of a model, a binding or a bound plan, with the values
# of its inputs and observations.
struct RKPPLProgram
    block::Expr
    mod::Module
    values::Dict{Symbol,Any}
    observed::Set{Symbol}
    # Observed arrays whose type admits `missing`. An `@rkppl` observation skips
    # their missing entries; the Wren model observes each entry under
    # `if !ismissing(y[i])`, which skips the same entries.
    missing::Set{Symbol}
end
function RKPPLProgram(block, mod, values, observed)
    missing = Set{Symbol}(name for name in observed
        if values[name] isa AbstractArray && Missing <: eltype(values[name]))
    return RKPPLProgram(block, mod, values, observed, missing)
end

function _program(m::RKPPLModel, data = Dict{Symbol,Any}())
    isempty(m.rewrites) && isempty(m.marginalized) && isempty(m.chains) || _refuse(
        "a model with scoped rewrites, marginalized arrays or Markov chains is not translated")
    values = Dict{Symbol,Any}(pairs(m.fixed))
    merge!(values, data, m.conditioned)
    return RKPPLProgram(m.ast, m.mod, values, Set{Symbol}(keys(m.conditioned)))
end
_program(b::RKPPLBoundModel) = _program(b.model, b.data)
function _program(plan::StructuralPlan)
    source = plan.draw_source
    source === nothing && _refuse("this plan was not lowered from an `@rkppl` program")
    isempty(source.generated.args) || _refuse("a program with `@generate` is not translated")
    values = Dict{Symbol,Any}(k => plan.columns[k] for k in source.inputs if haskey(plan.columns, k))
    # A conditioned declaration (`b[1:K] ~ MvNormal(…)` bound `| (; b)`) is stored
    # as `_rkppl_conditioned_b`, which the program reads as `b`: that column is
    # its observed value.
    for name in ReactiveKernelsPPL._conditioned_inputs(plan)
        column = get(plan.columns, ReactiveKernelsPPL._conditioned_input(name), nothing)
        column === nothing || haskey(values, name) || (values[name] = column)
    end
    observed = intersect(source.observed, keys(values))
    # A bound response with missing entries is stored as a concrete array beside
    # its presence mask: the authored value has `missing` where the mask is false.
    for name in observed
        mask = get(plan.columns, ReactiveKernelsPPL._observed_mask_name(name), nothing)
        mask === nothing && continue
        value = values[name]
        authored = similar(value, Union{Missing,eltype(value)})
        map!((present, x) -> present ? x : missing, authored, mask, value)
        values[name] = authored
    end
    return RKPPLProgram(_authored_calls(source.model, source.scopes), source.mod,
        values, observed)
end

mutable struct RKPPLTranslation
    const program::RKPPLProgram
    # How a distribution constructor is written: its WrenDists name => an expression.
    const constructor::Any
    # How `independent` is written.
    const independent::Any
    # The shape (see `_shape`) of each name the program has bound so far.
    const shapes::Dict{Symbol,Symbol}
    const statements::Vector{Any}
    # The axes of each array declared over labels (`c[levels(g)]`), and the
    # name of each label vector's codes on such an axis.
    const level_axes::Dict{Symbol,Vector{Any}}
    const codes::Dict{Tuple{Any,Any},Symbol}
    # The `@wren` function of each submodel the program calls, shared with
    # the translations of their bodies: its name => its definition.
    const submodels::Vector{Tuple{Symbol,Expr,Module}}
    # Each submodel call the program has made, by its binder (see `_CallBinding`).
    const calls::Dict{Symbol,Any}
    counter::Int
end

# ── Laws ───────────────────────────────────────────────────────────────────

_call_parts(ex) = _is_dotted_call(ex) ? (ex.args[1], ex.args[2].args) : (ex.args[1], ex.args[2:end])

function _keyword(args, name::Symbol)
    for a in args
        Meta.isexpr(a, :kw, 2) && a.args[1] === name && return a.args[2]
    end
    return nothing
end

"""The `Law` an `@rkppl` right-hand side spells, dotted or not."""
function _parse_law(rhs, statement)
    Meta.isexpr(rhs, :call) || _is_dotted_call(rhs) || _refuse("`$(_shown(statement))`: " *
        "the right-hand side must be a distribution constructor call")
    head, args = _call_parts(rhs)
    head isa Symbol || _refuse("`$(_shown(statement))`: `$(_shown(head))` is not a " *
        "distribution name")
    if head in (:truncated, :restricted)
        positional = Any[a for a in args if !Meta.isexpr(a, (:kw, :parameters))]
        keywords = Any[]
        for a in args
            Meta.isexpr(a, :parameters) ? append!(keywords, a.args) :
                Meta.isexpr(a, :kw) && push!(keywords, a)
        end
        isempty(positional) && _refuse("`$(_shown(statement))`: `$head` needs a distribution")
        inner = _parse_law(positional[1], statement)
        inner.wrapper === nothing || _refuse("`$(_shown(statement))`: nested `truncated` " *
            "or `restricted` is not translated")
        lower = length(positional) >= 2 ? positional[2] : _keyword(keywords, :lower)
        upper = length(positional) >= 3 ? positional[3] : _keyword(keywords, :upper)
        return _bounded(inner, head, something(lower, :(-Inf)), something(upper, :Inf))
    end
    any(a -> Meta.isexpr(a, (:kw, :parameters)), args) && _refuse(
        "`$(_shown(statement))`: keyword arguments of a distribution are not translated")
    return Law(head, Any[args...])
end

_is_negative_infinity(x) = x == :(-Inf) || (x isa Number && x == -Inf)

# The WrenDists flat prior on a support: its name and arguments.
function _support_call(lower, upper, statement)
    _is_negative_infinity(lower) && _is_infinity(upper) && return (:Flat, Any[])
    _is_zero(lower) && _is_infinity(upper) && return (:PositiveFlat, Any[])
    (_is_negative_infinity(lower) || _is_infinity(upper)) && _refuse(
        "`$(_shown(statement))`: WrenDists has a flat prior on the positive numbers and on " *
        "a finite interval, not on this support")
    return (:TruncatedFlat, Any[lower, upper])
end
_support_law(t::RKPPLTranslation, lower, upper, statement) =
    ((name, args) = _support_call(lower, upper, statement); Expr(:call, t.constructor(name), args...))

# `logistic(e)` or `logistic.(e)`: the argument `e`, else `nothing`.
function _link_argument(ex, link::Symbol)
    (Meta.isexpr(ex, :call) || _is_dotted_call(ex)) || return nothing
    head, args = _call_parts(ex)
    return head === link && length(args) == 1 ? only(args) : nothing
end

# Wren's name and arguments for a law without a wrapper. A link written
# around a rate or probability selects the WrenDists distribution on that
# scale, which states the same density.
function _wren_family(law::Law, statement)
    head, args = law.head, law.args
    if head === :Bernoulli && length(args) == 1
        logit = _link_argument(args[1], :logistic)
        logit === nothing || return (:BernoulliLogit, Any[logit])
    elseif head === :Binomial && length(args) == 2
        logit = _link_argument(args[2], :logistic)
        logit === nothing || return (:BinomialLogit, Any[args[1], logit])
    elseif head === :Poisson && length(args) == 1
        log_rate = _link_argument(args[1], :exp)
        log_rate === nothing || return (:PoissonLog, Any[log_rate])
    end
    head === :TDist && return (:TDist, args)
    for (wren, name, defaults) in _SHARED_LAWS
        name === head || continue
        length(args) <= length(defaults) || _refuse("`$(_shown(statement))`: `$head` " *
            "takes at most $(length(defaults)) arguments in WrenDists")
        return (nameof(wren), args)
    end
    for (wren, _, _, half) in _HALF_LAWS
        half === head || continue
        length(args) == 1 || _refuse("`$(_shown(statement))`: `$head` takes its scale")
        return (nameof(wren), Any[0.0, only(args)])
    end
    _refuse("`$(_shown(statement))`: `$head` has no WrenDists distribution")
end

"""
The WrenDists constructor name and arguments of `law`. `restricted` around a
proper distribution is not a distribution of its own in Wren: a statement
splits it first (`_is_restricted`).
"""
function _wren_call(law::Law, statement)
    if law.wrapper === :truncated
        _is_zero(law.bounds[1]) && _is_infinity(law.bounds[2]) || _refuse(
            "`$(_shown(statement))`: WrenDists truncates at zero from below only")
        for (wren, name, _, _) in _HALF_LAWS
            (name === law.head || (name === :StudentT && law.head === :TDist)) || continue
            return (nameof(wren), law.args)
        end
        _refuse("`$(_shown(statement))`: WrenDists has no `$(law.head)` truncated at zero")
    elseif law.wrapper === :restricted
        _is_flat(law) || error("unreachable: a restricted law is split before it is written")
        return _support_call(law.bounds..., statement)
    end
    return _wren_family(law, statement)
end

_wren_law(t::RKPPLTranslation, law::Law, statement) =
    ((name, args) = _wren_call(law, statement); Expr(:call, t.constructor(name), args...))

# A law restricted to a support without renormalizing is Wren's flat prior on
# that support together with an observation of the parameter.
_is_restricted(law::Law) = law.wrapper === :restricted && !_is_flat(law)
_unrestricted(law::Law) = Law(law.head, law.args)

# ── Shapes ─────────────────────────────────────────────────────────────────
#
# A dotted statement shares a number with every element and reads a vector
# element by element, so writing it as a Wren loop needs the shape of each
# argument: `:scalar`, `:vector`, `:array` (any other rank) or `:unknown`.

const _REDUCTIONS = Set{Symbol}((:sum, :prod, :mean, :std, :var, :minimum, :maximum,
    :length, :dot, :norm, :logsumexp, :first, :last, :det, :logdet, :tr))
const _ARITHMETIC = Set{Symbol}((:+, :-, :*, :/, :\, :^))

# The shape of a broadcast over values of these shapes.
_combine(shapes) = :unknown in shapes ? :unknown : :array in shapes ? :array :
    :vector in shapes ? :vector : :scalar

_value_shape(v) = v isa AbstractVector ? :vector : v isa AbstractArray ? :array :
    v isa Number ? :scalar : :unknown

_dotted_operator(f) = f isa Symbol && startswith(String(f), ".") && f !== :(..) &&
    Base.isoperator(Symbol(String(f)[2:end]))

# Whether `ex` reads only inputs and names of the defining module, so that
# its value is known before the model runs.
function _is_data_only(t::RKPPLTranslation, ex)
    ex isa Symbol && return haskey(t.program.values, ex) ||
        (!haskey(t.shapes, ex) && isdefined(t.program.mod, ex))
    ex isa Expr || return true
    ex.head in (:quote, :(=), :->, :function, :macrocall) && return false
    return all(a -> _is_data_only(t, a), ex.args)
end

function _evaluated_shape(t::RKPPLTranslation, ex)
    names = filter(k -> _reads(ex, k), collect(keys(t.program.values)))
    bindings = Any[Expr(:(=), k, QuoteNode(t.program.values[k])) for k in names]
    try
        return _value_shape(Core.eval(t.program.mod, Expr(:let, Expr(:block, bindings...), ex)))
    catch
        return :unknown
    end
end

"""The shape of the value of `ex` in the program."""
function _shape(t::RKPPLTranslation, ex)
    ex isa Number && return :scalar
    if ex isa Symbol
        haskey(t.shapes, ex) && return t.shapes[ex]
        ex in (:pi, :π, :Inf) && return :scalar
        isdefined(t.program.mod, ex) && return _value_shape(getglobal(t.program.mod, ex))
        return :unknown
    end
    ex isa Expr || return :unknown
    if _is_data_only(t, ex)
        shape = _evaluated_shape(t, ex)
        shape === :unknown || return shape
    end
    # A local of a submodel call, read from Wren's record of the call or from
    # the value the call returns beside its own.
    if Meta.isexpr(ex, :., 2) && ex.args[1] isa Symbol && ex.args[2] isa QuoteNode
        for call in values(t.calls)
            ex.args[1] === call.parts || continue
            return get(call.shapes, ex.args[2].value, :unknown)
        end
    end
    if _is_dotted_call(ex)
        return _combine(Symbol[_shape(t, a) for a in ex.args[2].args])
    elseif ex.head === :ref
        # Each scalar index removes an axis; a colon or a gather through a
        # vector keeps one.
        shapes = Symbol[i === :(:) ? :vector : _shape(t, i) for i in ex.args[2:end]]
        all(==(:scalar), shapes) && return :scalar
        return count(==(:vector), shapes) == 1 && all(in((:scalar, :vector)), shapes) ?
            :vector : :unknown
    elseif ex.head === :call
        f, args = ex.args[1], ex.args[2:end]
        shapes = Symbol[_shape(t, a) for a in args]
        _dotted_operator(f) && return _combine(shapes)
        f in _REDUCTIONS && return :scalar
        f === :size && length(args) == 2 && return :scalar
        f in _SCALAR_FUNCTIONS && all(==(:scalar), shapes) && return :scalar
        # A matrix times a vector is a vector; a number scales any array.
        f === :* && shapes == [:array, :vector] && return :vector
        f in _ARITHMETIC && count(!=(:scalar), shapes) <= 1 && return _combine(shapes)
        f in (:+, :-) && return _combine(shapes)
    end
    return :unknown
end

# ── Arguments of a loop ────────────────────────────────────────────────────

# The name a vector argument of an observation is bound to before its loop:
# the observed array and the argument's WrenDists field (`y_μ`).
function _argument_name(t::RKPPLTranslation, response::Symbol, constructor::Symbol, position::Int)
    fields = fieldnames(getglobal(WrenDists, constructor))
    role = position <= length(fields) ? fields[position] : position
    name = Symbol(response, :_, role)
    while haskey(t.shapes, name) || _reads(t.program.block, name)
        name = Symbol(name, :_)
    end
    return name
end

"""
Argument `position` of the Wren constructor `constructor` in the loop over
`i` that observes `response`. A number is shared; a named vector is read at
`i`; a vector-valued expression is first bound to a name, as a Wren model
writes it and as `@batch` requires; `Ref(x)` shares `x` whole. Returns
`nothing` for an array of another rank.
"""
function _loop_argument!(t::RKPPLTranslation, pending::Vector{Any}, arg, i::Symbol,
        response::Symbol, constructor::Symbol, position::Int)
    Meta.isexpr(arg, :call, 2) && arg.args[1] === :Ref && return arg.args[2]
    shape = _shape(t, arg)
    shape === :scalar && return arg
    shape === :vector || return nothing
    arg isa Symbol && return Expr(:ref, arg, i)
    name = _argument_name(t, response, constructor, position)
    t.shapes[name] = :vector
    push!(pending, Expr(:(=), name, arg))
    return Expr(:ref, name, i)
end

# ── Statements ─────────────────────────────────────────────────────────────

_macro(name::String, args...) = _macrocall(Symbol(name), args...)
_tilde(lhs, rhs) = Expr(:call, :~, lhs, rhs)

# A loop index no statement of the program names.
function _index!(t::RKPPLTranslation)
    while true
        t.counter += 1
        index = t.counter == 1 ? :i : Symbol(:i, t.counter)
        _reads(t.program.block, index) || return index
    end
end

_is_observed(t::RKPPLTranslation, name::Symbol) = name in t.program.observed

# An axis of labels: the levels or the distinct values of a data vector.
# Its entries are positions `1:length(axis)` in Wren, where a read by label
# reads the label's position on the axis.
_is_label_axis(axis) = Meta.isexpr(axis, :call, 2) && axis.args[1] in (:levels, :unique)

# The labels of an axis, as the Wren model computes them. A `levels(g)` axis is
# `DataAPI.levels(g)` whatever the program's module binds (`_grouping_levels`);
# it is written `levels(g)` unless that module binds `levels` to another
# function, which a call the program itself writes still reaches.
function _axis_labels(t::RKPPLTranslation, axis)
    axis.args[1] === :levels || return axis
    mod = t.program.mod
    isdefined(mod, :levels) && getglobal(mod, :levels) !== DataAPI.levels || return axis
    return Expr(:call, Expr(:., :DataAPI, QuoteNode(:levels)), axis.args[2])
end

# The Wren `size` of an array declared over `axes`.
function _axis_size(t::RKPPLTranslation, axis, statement)
    Meta.isexpr(axis, :call, 3) && axis.args[1] === :(:) && axis.args[2] === 1 && return axis.args[3]
    Meta.isexpr(axis, :call, 3) && axis.args[1] === :axes &&
        return Expr(:call, :size, axis.args[2], axis.args[3])
    _is_label_axis(axis) && return Expr(:call, :length, _axis_labels(t, axis))
    _refuse("`$(_shown(statement))`: an axis is translated when it is positional (`1:n`, " *
        "`axes(X, d)`) or every level of a data vector (`levels(g)`, `unique(g)`)")
end
function _axes_size(t::RKPPLTranslation, axes, statement)
    sizes = Any[_axis_size(t, a, statement) for a in axes]
    return length(sizes) == 1 ? only(sizes) : Expr(:tuple, sizes...)
end

# Record the axes of a declared array that has an axis of labels.
_declare_axes!(t::RKPPLTranslation, name::Symbol, axes) =
    any(_is_label_axis, axes) && (t.level_axes[name] = Any[axes...])

# The positions on `axis` of the labels `labels` (a data vector), bound once
# to a name before the statement that reads them: `g_code = Int.(indexin(g, levels(g)))`.
function _codes!(t::RKPPLTranslation, labels::Symbol, axis)
    get!(t.codes, (labels, axis)) do
        name = Symbol(labels, :_code)
        while haskey(t.shapes, name) || haskey(t.program.values, name) || _reads(t.program.block, name)
            name = Symbol(name, :_)
        end
        t.shapes[name] = :vector
        push!(t.statements, Expr(:(=), name,
            Expr(:., :Int, Expr(:tuple, Expr(:call, :indexin, labels, _axis_labels(t, axis))))))
        name
    end
end

# An index into an axis of labels, read by label: a data vector of labels
# (`c[g]`) or one of its entries (`c[g[i]]`). Other indices stay positions.
_is_label_vector(t::RKPPLTranslation, name) =
    name isa Symbol && get(t.program.values, name, nothing) isa AbstractVector

function _label_index!(t::RKPPLTranslation, index, axis, read, statement)
    index === :(:) && return index
    _is_label_vector(t, index) && return _codes!(t, index, axis)
    Meta.isexpr(index, :ref, 2) && _is_label_vector(t, index.args[1]) &&
        return Expr(:ref, _codes!(t, index.args[1], axis), index.args[2])
    _refuse("`$(_shown(statement))`: `$(_shown(read))` reads an array over `$(_shown(axis))` " *
        "at `$(_shown(index))`; a translated read is by a data vector of labels (`c[g]`), " *
        "one of its entries (`c[g[i]]`) or the whole axis (`c[:]`)")
end

# `ex` with each read of an array declared over labels read at the labels'
# positions.
function _label_reads!(t::RKPPLTranslation, ex, statement = ex)
    isempty(t.level_axes) && return ex
    ex isa Expr || return ex
    args = Any[_label_reads!(t, a, statement) for a in ex.args]
    if ex.head === :ref && args[1] isa Symbol && haskey(t.level_axes, args[1])
        axes = t.level_axes[args[1]]
        for d in 1:min(length(axes), length(args) - 1)
            _is_label_axis(axes[d]) &&
                (args[d + 1] = _label_index!(t, args[d + 1], axes[d], ex, statement))
        end
    end
    return Expr(ex.head, args...)
end

function _scalar!(t::RKPPLTranslation, name::Symbol, rhs, statement)
    law = _parse_law(rhs, statement)
    _is_dotted_call(rhs) && _refuse("`$(_shown(statement))`: a dotted distribution needs `.~`")
    t.shapes[name] = :scalar
    if _is_observed(t, name)
        _is_restricted(law) && _refuse("`$(_shown(statement))`: an observation under a " *
            "`restricted` distribution is not translated")
        return push!(t.statements, _macro("@observe", _tilde(name, _wren_law(t, law, statement))))
    end
    return _latent_draw!(t.statements, t, name, law, statement)
end

# `@observe name[i] ~ D(…)` under `if !ismissing(name[i])`: Wren observes the
# present entries of an array that holds `missing`, as an `@rkppl` observation
# skips the missing ones.
_present_only(name::Symbol, i::Symbol, observe) = Expr(:if,
    Expr(:call, :!, Expr(:call, :ismissing, Expr(:ref, name, i))), Expr(:block, observe))

# `@observe name[i] ~ D(…)` for every `i`, each argument read at `i`, or every
# element under the one law when `shared`; `nothing` when an argument has no
# elementwise reading. An array with missing entries observes its present
# entries in a plain loop, since Wren's `@batch` takes sampling statements only.
function _observe_loop!(t::RKPPLTranslation, name::Symbol, law::Law, statement;
        shared::Bool = false)
    skips = name in t.program.missing
    # A linear index reads every element of an array of any rank, when the
    # arguments are shared.
    shape = _shape(t, name)
    shape === :vector || (shared && shape === :array) || return nothing
    constructor, args = _wren_call(law, statement)
    i = _index!(t)
    pending, elements = Any[], Any[]
    for (position, arg) in enumerate(args)
        element = shared ? arg :
            _loop_argument!(t, pending, arg, i, name, constructor, position)
        if element === nothing
            foreach(definition -> delete!(t.shapes, definition.args[1]), pending)
            return nothing
        end
        push!(elements, element)
    end
    append!(t.statements, pending)
    wren = Expr(:call, t.constructor(constructor), elements...)
    observe = _macro("@observe", _tilde(Expr(:ref, name, i), wren))
    loop(body) = Expr(:for, Expr(:(=), i, Expr(:call, :eachindex, name)), Expr(:block, body))
    skips && return push!(t.statements, loop(_present_only(name, i, observe)))
    return push!(t.statements, _macro("@batch", loop(observe)))
end

# An observation of a whole array under `law`, its arguments broadcast.
# `dotted` says how the program wrote the constructor.
function _observe_array!(t::RKPPLTranslation, name::Symbol, law::Law, statement;
        dotted::Bool = true)
    shapes = Symbol[_shape(t, a) for a in law.args]
    skips = name in t.program.missing
    if _takes_vectors(law)
        # Undotted, every element shares the vector: Wren's `@iid`.
        dotted && _refuse("`$(_shown(statement))`: a dotted `$(law.head)` takes one " *
            "argument per element, which is not translated; share the vector undotted")
        skips && _observe_loop!(t, name, law, statement; shared = true) !== nothing &&
            return t.statements
        skips && _refuse_missing(name, statement)
        return push!(t.statements, _macro("@observe",
            _macro("@iid", _tilde(name, _wren_law(t, law, statement)))))
    end
    if all(==(:scalar), shapes)
        skips && _observe_loop!(t, name, law, statement; shared = true) !== nothing &&
            return t.statements
        skips && _refuse_missing(name, statement)
        return push!(t.statements, _macro("@observe",
            _macro("@iid", _tilde(name, _wren_law(t, law, statement)))))
    end
    _observe_loop!(t, name, law, statement) === nothing || return t.statements
    skips && _refuse_missing(name, statement)
    :unknown in shapes && _refuse("`$(_shown(statement))`: the shape of an argument is not " *
        "known before the model runs; name it in a definition over the program's arrays")
    wren = _wren_law(t, law, statement)
    dotted = Expr(:., wren.args[1], Expr(:tuple, wren.args[2:end]...))
    return push!(t.statements, _macro("@observe", _tilde(name, Expr(:call, t.independent, dotted))))
end

# Wren skips a missing entry only in a loop that reads the array entry by
# entry; a statement over the whole array evaluates the density at each entry.
_refuse_missing(name, statement) = _refuse("`$(_shown(statement))`: the observed `$name` " *
    "has missing entries, which a Wren model skips only in a loop over its entries, " *
    "and an argument of this statement is not read entry by entry")

# An undotted constructor is one distribution, and a distribution of numbers
# takes numbers: `Normal(m, s)` with an array for `m` is not a distribution in
# Julia, whatever a lowering makes of it. Only a dotted constructor reads an
# array argument per element.
function _check_one_distribution(t::RKPPLTranslation, law::Law, rhs, statement)
    head, args = _call_parts(rhs)
    if head in (:truncated, :restricted)
        # Broadcasting a wrapper does not broadcast the constructor it wraps.
        # Check each call as written before `_parse_law` loses that distinction.
        inner = first(a for a in args if !Meta.isexpr(a, (:kw, :parameters)))
        _check_one_distribution(t, law, inner, statement)
    end
    (_is_dotted_call(rhs) || _takes_vectors(law)) && return nothing
    for a in law.args
        _shape(t, a) === :scalar || _refuse("`$(_shown(statement))`: `$(_shown(rhs))` is one " *
            "distribution, and `$(_shown(a))` is not known to be a number. Write the " *
            "constructor dotted, `$(law.head).(…)`, to give each element its own arguments")
    end
    return nothing
end

# ── Joint draws ────────────────────────────────────────────────────────────
#
# A distribution of a vector is one draw of the whole vector in both
# languages. WrenDists states a multivariate normal by its mean and a lower
# scale factor, as Wren's own models write a covariance matrix:
# `MvNormalScale(μ, cholesky(Symmetric(Σ)).L)`.

const _JOINT_LAWS = Set{Symbol}((:MvNormal, :MvNormalCholesky, :Dirichlet, :Multinomial,
    :MvTDist, :MvTDistCholesky, :LKJCholesky, :Ordered))

_is_joint(law::Law) = law.wrapper === nothing && law.head in _JOINT_LAWS

function _joint_law(t::RKPPLTranslation, law::Law, statement)
    head, args = law.head, law.args
    if head === :MvNormalCholesky && length(args) == 2
        return Expr(:call, t.constructor(:MvNormalScale), args...)
    elseif head === :MvNormal && length(args) == 2
        factor = Expr(:., Expr(:call, :cholesky, Expr(:call, :Symmetric, args[2])), QuoteNode(:L))
        return Expr(:call, t.constructor(:MvNormalScale), args[1], factor)
    elseif head === :Dirichlet && length(args) == 1
        return Expr(:call, t.constructor(:Dirichlet), args[1])
    elseif head === :Dirichlet && length(args) == 2
        return Expr(:call, t.constructor(:Dirichlet), Expr(:call, :fill, args[2], args[1]))
    elseif head === :Multinomial && length(args) == 2
        return Expr(:call, t.constructor(:Multinomial), args...)
    end
    head in (:MvNormal, :MvNormalCholesky, :Dirichlet, :Multinomial) && _refuse(
        "`$(_shown(statement))`: `$head` takes $(head === :Dirichlet ? "`(alpha)` or `(K, a)`" :
            "two arguments") in a translated program")
    _refuse("`$(_shown(statement))`: WrenDists has no `$head` distribution; its " *
        "distributions of vectors are `MvNormalScale`, `Dirichlet` and `Multinomial`")
end

# An unobserved vector of counts is not integer state of an `@rkppl` program
# (guide "Integer parameters"), so it has no program to translate.
_refuse_latent_counts(name, statement) = _refuse("`$(_shown(statement))`: `$name` is " *
    "an unobserved `Multinomial`. An `@rkppl` program holds an unobserved integer under " *
    "`Bernoulli`, `Binomial`, `Categorical`, `DiscreteUniform`, `Poisson` or " *
    "`NegativeBinomial`, never a vector of counts; observe `$name`")

# `name ~ law` or `name[axes...] ~ law`: one draw of the whole array.
function _joint!(t::RKPPLTranslation, name::Symbol, axes, rhs, statement)
    law = _parse_law(rhs, statement)
    _is_dotted_call(rhs) && _refuse("`$(_shown(statement))`: a dotted distribution needs `.~`")
    _is_joint(law) || _refuse("`$(_shown(statement))`: `$name` with its axes is one draw " *
        "of the whole array, and `$(law.head)` is a distribution of numbers; declare the " *
        "array elementwise with `.~`")
    wren = _joint_law(t, law, statement)
    t.shapes[name] = :vector
    axes === nothing || _declare_axes!(t, name, axes)
    if _is_observed(t, name)
        name in t.program.missing && _refuse_missing(name, statement)
        return push!(t.statements, _macro("@observe", _tilde(name, wren)))
    end
    law.head === :Multinomial && _refuse_latent_counts(name, statement)
    return push!(t.statements, _tilde(name, wren))
end

# The name of a matrix the statement slices or reads by slices: a name as is,
# a matrix assembled from vectors (`hcat(y1, y2)`) bound to a name first.
function _named_matrix!(t::RKPPLTranslation, matrix, statement)
    matrix isa Symbol && return matrix
    name = _fresh(t, matrix.args[1] === :vcat ? :stacked : :columns, statement)
    t.shapes[name] = :array
    push!(t.statements, Expr(:(=), name, matrix))
    return name
end
_is_assembled(t::RKPPLTranslation, matrix) = Meta.isexpr(matrix, :call) &&
    matrix.args[1] in (:hcat, :vcat) && length(matrix.args) > 1 &&
    all(a -> a isa Symbol && _is_observed(t, a), matrix.args[2:end])

# `eachrow(B[a, b]) .~ D` or `eachcol(B[a, b]) .~ D`: a loop over the rows or
# columns of `B`, one joint draw per slice. An undotted constructor shares its
# arguments; a dotted one reads slice `j` of an `eachrow`/`eachcol` argument,
# entry `j` of a collection, the whole value under `Ref`, and a number as is.
# The slices of an observed matrix, or of one assembled from observed vectors
# (`eachrow(hcat(c1, c2, c3))`), are observations.
function _slices!(t::RKPPLTranslation, lhs, rhs, statement)
    slicing = lhs.args[1]
    matrix = lhs.args[2]
    assembled = _is_assembled(t, matrix)
    (Meta.isexpr(matrix, :ref, 3) && matrix.args[1] isa Symbol) || (matrix isa Symbol &&
        _is_observed(t, matrix)) || assembled || _refuse("`$(_shown(statement))`: `$slicing` " *
        "slices a matrix declared with its two axes, `B[a, b]`, an observed matrix, or one " *
        "assembled from observed vectors (`hcat(y1, y2)`)")
    law = _parse_law(rhs, statement)
    _is_joint(law) || _refuse("`$(_shown(statement))`: each slice is one draw of a vector, " *
        "and `$(law.head)` is a distribution of numbers")
    name = assembled ? _named_matrix!(t, matrix, statement) :
        matrix isa Symbol ? matrix : matrix.args[1]
    observed = assembled || _is_observed(t, name)
    dotted = _is_dotted_call(rhs)
    j = _index!(t)
    slice(ex) = slicing === :eachrow ? Expr(:ref, ex, j, :(:)) : Expr(:ref, ex, :(:), j)
    count = matrix isa Symbol || assembled ?
        Expr(:call, :size, name, slicing === :eachrow ? 1 : 2) :
        _axis_size(t, matrix.args[slicing === :eachrow ? 2 : 3], statement)
    args = Any[]
    for a in law.args
        if !dotted || _shape(t, a) === :scalar
            push!(args, a)
        elseif Meta.isexpr(a, :call, 2) && a.args[1] === :Ref
            push!(args, a.args[2])
        elseif Meta.isexpr(a, :call, 2) && a.args[1] in (:eachrow, :eachcol)
            sliced = _named_matrix!(t, a.args[2], statement)
            push!(args, a.args[1] === :eachrow ? Expr(:ref, sliced, j, :(:)) :
                Expr(:ref, sliced, :(:), j))
        else
            push!(args, Expr(:ref, a, j))
        end
    end
    wren = _joint_law(t, Law(law.head, args), statement)
    if observed
        # A slice is one draw of a vector, which has no density at a missing entry.
        sources = assembled ? matrix.args[2:end] : Any[name]
        for source in sources
            source in t.program.missing && _refuse_missing(source, statement)
        end
        body = _macro("@observe", _tilde(slice(name), wren))
    else
        law.head === :Multinomial && _refuse_latent_counts(name, statement)
        haskey(t.shapes, name) && _refuse("`$(_shown(statement))`: `$name` is already bound")
        axes = matrix.args[2:3]
        _declare_axes!(t, name, axes)
        push!(t.statements, Expr(:(=), name, Expr(:call, Expr(:curly, :Matrix, :Float64),
            :undef, (_axis_size(t, a, statement) for a in axes)...)))
        body = _tilde(slice(name), wren)
    end
    t.shapes[name] = :array
    return push!(t.statements, Expr(:for, Expr(:(=), j, Expr(:call, :(:), 1, count)),
        Expr(:block, body)))
end

function _broadcast!(t::RKPPLTranslation, lhs, rhs, statement)
    Meta.isexpr(lhs, :call, 2) && lhs.args[1] in (:eachrow, :eachcol) &&
        return _slices!(t, lhs, rhs, statement)
    name, axes = lhs isa Symbol ? (lhs, nothing) :
        Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol ? (lhs.args[1], lhs.args[2:end]) :
        _refuse("`$(_shown(statement))`: `.~` declares or observes a named array or its " *
            "slices (`eachrow(B[a, b])`, `eachcol(B[a, b])`)")
    law = _parse_law(rhs, statement)
    _check_one_distribution(t, law, rhs, statement)
    observed = _is_observed(t, name)
    observed || axes !== nothing || _refuse("`$(_shown(statement))`: `$name` is neither " *
        "observed nor declared with its axes")
    if observed
        _is_restricted(law) && _refuse("`$(_shown(statement))`: an observation under a " *
            "`restricted` distribution is not translated")
        return _observe_array!(t, name, law, statement; dotted = _is_dotted_call(rhs))
    end
    t.shapes[name] = length(axes) == 1 ? :vector : :array
    size = _axes_size(t, axes, statement)
    _declare_axes!(t, name, axes)
    if _takes_vectors(law)
        # A law over a whole vector, shared by every element: `@iid`.
        _is_dotted_call(rhs) && _refuse("`$(_shown(statement))`: a dotted `$(law.head)` " *
            "takes one argument per element, which is not translated; share the vector undotted")
        return push!(t.statements, _macro("@iid", _tilde(name, _wren_law(t, law, statement)),
            Expr(:(=), :size, size)))
    end
    if _is_restricted(law)
        push!(t.statements, _macro("@iid",
            _tilde(name, _support_law(t, law.bounds..., statement)), Expr(:(=), :size, size)))
        return _observe_array!(t, name, _unrestricted(law), statement)
    end
    shapes = Symbol[_shape(t, a) for a in law.args]
    if all(==(:scalar), shapes)
        return push!(t.statements, _macro("@iid", _tilde(name, _wren_law(t, law, statement)),
            Expr(:(=), :size, size)))
    end
    :unknown in shapes && _refuse("`$(_shown(statement))`: the shape of an argument is not " *
        "known before the model runs; name it in a definition over the program's arrays")
    length(axes) == 1 || _refuse("`$(_shown(statement))`: a declared matrix with " *
        "per-element arguments is not translated")
    wren = _wren_law(t, law, statement)
    dotted = Expr(:., wren.args[1], Expr(:tuple, wren.args[2:end]...))
    return push!(t.statements, _tilde(name, Expr(:call, t.independent, dotted)))
end

# The number of indices of a loop range that starts at 1, spelled as a Wren
# model would size an array for it; `nothing` for a range that may start
# elsewhere.
function _range_length(range)
    Meta.isexpr(range, :call) || return nothing
    f, args = range.args[1], range.args[2:end]
    f === :(:) && length(args) == 2 && args[1] == 1 && return args[2]
    f === :eachindex && length(args) == 1 && return Expr(:call, :length, args[1])
    f === :axes && length(args) == 2 && return Expr(:call, :size, args...)
    f === :axes && length(args) == 1 && return Expr(:call, :length, args[1])
    f in (:OneTo, :(Base.OneTo)) && length(args) == 1 && return args[1]
    return nothing
end

# The array a Wren model writes an indexed draw into: Wren samples `z[i]`
# into an existing array, `z = Vector{Float64}(undef, n)`. A latent integer
# is held as an integer.
function _template(name::Symbol, law::Law, extent)
    T = _is_integer_law(law) ? :Int : :Float64
    return Expr(:(=), name, Expr(:call, Expr(:curly, :Vector, T), :undef, extent))
end

# The draw of a latent `lhs` under `law`, as Wren states it: a restricted law
# is the flat prior on its support and an observation of the parameter.
function _latent_draw!(body::Vector{Any}, t::RKPPLTranslation, lhs, law::Law, statement)
    if _is_restricted(law)
        push!(body, _tilde(lhs, _support_law(t, law.bounds..., statement)))
        return push!(body, _macro("@observe", _tilde(lhs, _wren_law(t, _unrestricted(law), statement))))
    end
    return push!(body, _tilde(lhs, _wren_law(t, law, statement)))
end

function _plate!(t::RKPPLTranslation, loop::Expr, statement)
    index, range = loop.args[1].args
    cells = Any[c for c in loop.args[2].args if !(c isa LineNumberNode)]
    body, templates = Any[], Any[]
    for cell in cells
        # A cell reads the calls an earlier cell makes as their values.
        cell = _call_reads(t, cell)
        if Meta.isexpr(cell, :call, 3) && cell.args[1] === :~
            lhs, rhs = cell.args[2], cell.args[3]
            Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol && lhs.args[2] === index ||
                _refuse("`$(_shown(cell))`: a `@plate` cell samples or observes `name[$index]`")
            name = lhs.args[1]
            call = _submodel_call(t, rhs)
            if call !== nothing
                _cell_call!(t, body, templates, lhs, call, range, cell)
                continue
            end
            law = _parse_law(rhs, cell)
            _is_dotted_call(rhs) && _refuse("`$(_shown(cell))`: a dotted distribution needs `.~`")
            if _is_observed(t, name)
                _is_restricted(law) && _refuse("`$(_shown(cell))`: an observation under a " *
                    "`restricted` distribution is not translated")
                observe = _macro("@observe", _tilde(lhs, _wren_law(t, law, cell)))
                push!(body, name in t.program.missing ?
                    _present_only(name, index, observe) : observe)
                continue
            end
            # A latent cell: one draw per index, into an array of the range's length.
            haskey(t.shapes, name) && _refuse("`$(_shown(cell))`: `$name` is already bound")
            extent = _range_length(range)
            extent === nothing && _refuse("`$(_shown(cell))`: the latent `$name` is sized by " *
                "its plate's range, which is translated when it starts at 1 " *
                "(`1:n`, `eachindex(x)`, `axes(x, d)`)")
            t.shapes[name] = :vector
            push!(templates, _template(name, law, extent))
            _latent_draw!(body, t, lhs, law, cell)
        elseif Meta.isexpr(cell, :(=), 2) && cell.args[1] isa Symbol
            push!(body, cell)
        else
            _refuse("`$(_shown(cell))`: this `@plate` cell has no Wren counterpart")
        end
    end
    append!(t.statements, templates)
    loop = Expr(:for, Expr(:(=), index, range), Expr(:block, body...))
    # Wren's `@batch` takes sampling statements only, each site once; a loop
    # with cell locals, or with a parameter observed after its flat prior, is
    # the plain loop. So is a loop that draws latents: WrenCore 0.2.6 cannot
    # vectorize a batched latent site that has no entries (an empty range;
    # snag `Wren/wren-batch-laten-e21de283`). And so is a loop with an
    # argument Wren does not batch (one that reads the index other than as an
    # index): there `@batch` announces that it is disabled and evaluates each
    # site on its own, which is the plain loop.
    sampled = Any[_sampled_lhs(cell) for cell in body]
    batched = isempty(templates) && all(!isnothing, sampled) && allunique(sampled) &&
        all(cell -> all(a -> _batchable(a, index), _law_arguments(cell)), body)
    return push!(t.statements, batched ? _macro("@batch", loop) : loop)
end

# Whether Wren batches the argument `ex` of a law in a loop over `index`: it
# reads the index only as an index, `x[i]` or `B[g[i], 1]`.
_mentions(ex, index::Symbol) = ex === index || (ex isa Expr && any(a -> _mentions(a, index), ex.args))
_batchable(ex, index::Symbol) = ex === index || !_mentions(ex, index) ||
    (Meta.isexpr(ex, :ref) && !_mentions(ex.args[1], index) &&
        all(a -> _batchable(a, index), ex.args[2:end]))

# The arguments of the law of a sampling statement, `@observe` or not.
function _law_arguments(statement)
    Meta.isexpr(statement, :macrocall) && return _law_arguments(statement.args[end])
    Meta.isexpr(statement, :call, 3) && statement.args[1] === :~ || return Any[]
    rhs = statement.args[3]
    return Meta.isexpr(rhs, :call) ? rhs.args[2:end] : Any[]
end

# ── Recurrences ────────────────────────────────────────────────────────────
#
# A `@scan` is a Julia loop over its steps after its seeds, which is how a
# Wren model writes a recurrence. Each carried array is an array the loop
# fills, `h = Vector{Float64}(undef, T)`, and each draw of a step local
# (`z ~ Normal(0, 1)`) is a draw per step, `z[t - m] ~ Normal(0, 1)`: Wren
# names every site, and a site drawn again in the next step would be the same
# name. The step's reads of `z` read that step's draw.

# Replace every read of the symbol `name` in `ex` by `replacement`.
_substitute(ex, name::Symbol, replacement) = ex === name ? replacement :
    ex isa Expr ? Expr(ex.head, Any[_substitute(a, name, replacement) for a in ex.args]...) : ex

# `name`, or a variant of it, that no statement of the program outside
# `statement` names and the translation has not bound.
function _fresh(t::RKPPLTranslation, name::Symbol, statement)
    outside = Expr(:block, Any[s for s in t.program.block.args if s !== statement]...)
    while haskey(t.shapes, name) || haskey(t.program.values, name) || _reads(outside, name)
        name = Symbol(name, :_)
    end
    return name
end

# The target of a carried write `a[k]`, with `k` the loop index or a literal.
function _carried(lhs, index)
    Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol || return nothing
    k = lhs.args[2]
    return (k === index || k isa Integer) ? lhs.args[1] : nothing
end

# A submodel called once per index of a `@scan` step: not translated yet.
_refuse_cell_call(t::RKPPLTranslation, rhs, statement) = _submodel_call(t, rhs) === nothing ||
    _refuse("`$(_shown(statement))`: a submodel called once per step of a `@scan` is " *
        "not translated yet")

# A submodel called once per index of a `@plate`, `col[i] ~ sm(args...)`. Wren
# names each call's draws `col[i].b`, so `col` is an array of the calls'
# records, `col = Vector{Any}(undef, n)`. The calls' return values are an
# array of their own, `col_value[i] = (col[i] ~ sm(args...))`, which the
# program's reads of `col` read. The program holds the same draws as columns,
# one per local of the submodel: `col.t[i]`, `col.b[i]`.
function _cell_call!(t::RKPPLTranslation, body::Vector{Any}, templates::Vector{Any}, lhs,
        call, range, cell)
    name, index = lhs.args[1], lhs.args[2]
    _is_observed(t, name) && _refuse("`$(_shown(cell))`: an observed submodel called once " *
        "per index of a `@plate` is not translated yet")
    haskey(t.shapes, name) && _refuse("`$(_shown(cell))`: `$name` is already bound")
    extent = _range_length(range)
    extent === nothing && _refuse("`$(_shown(cell))`: the calls of `$name` are held in an " *
        "array sized by its plate's range, which is translated when it starts at 1 " *
        "(`1:n`, `eachindex(x)`, `axes(x, d)`)")
    # The arguments read the plate's index, a number.
    shadowed = get(t.shapes, index, nothing)
    t.shapes[index] = :scalar
    f = try
        _submodel_function!(t, name, call, cell)
    finally
        shadowed === nothing ? delete!(t.shapes, index) : (t.shapes[index] = shadowed)
    end
    array(a, T) = Expr(:(=), a, Expr(:call, Expr(:curly, :Vector, T), :undef, extent))
    element(ex, path) = _shape(f.body, ex) !== :scalar ? :Any :
        _draws_integer(f.body.program.block.args, f.body.program.mod, path) ? :Int : :Float64
    push!(templates, array(name, :Any))
    t.shapes[name] = :unknown
    tilde = _tilde(lhs, Expr(:call, f.name, f.arguments...))
    # The cell's own statement reads `name` once; any other read is of the
    # calls' values, or of fields of them.
    value = _value_reads(t.program.block, name) > 1 || any(p -> !(p[1] in f.locals), f.paths) ?
        _fresh(t, Symbol(name, :_value), cell) : nothing
    if value !== nothing
        push!(templates, array(value, element(_label_reads!(f.body, _call_reads(f.body, f.ret)),
            f.ret isa Symbol ? [f.ret] : Symbol[])))
        t.shapes[value] = :vector
    end
    columns = Dict{Vector{Symbol},Symbol}()
    if isempty(f.fields)
        push!(body, value === nothing ? tilde : Expr(:(=), Expr(:ref, value, index), tilde))
    else
        # The function returns each path the program reads beside its value,
        # and each goes into an array of its own.
        parts = _fresh(t, Symbol(name, :_parts), cell)
        t.shapes[parts] = :unknown
        push!(body, Expr(:(=), parts, tilde))
        value === nothing ||
            push!(body, Expr(:(=), Expr(:ref, value, index), Expr(:., parts, QuoteNode(f.key))))
        for (p, field) in sort!(collect(f.fields); by = last)
            column = _fresh(t, Symbol(name, :_, field), cell)
            columns[p] = column
            t.shapes[column] = :vector
            push!(templates, array(column, element(_call_reads(f.body, _chain(p[1], p[2:end])), p)))
            push!(body, Expr(:(=), Expr(:ref, column, index), Expr(:., parts, QuoteNode(field))))
        end
    end
    t.calls[name] = _CallBinding(something(value, name), nothing, Dict{Vector{Symbol},Symbol}(),
        Dict{Symbol,Symbol}(), columns)
    return body
end

# Whether `statements` draw the local at `path` under an integer law: `[b]`
# drawn by `b ~ Poisson(…)`, `[w, b]` by the call `w` they make, and `[w]` if
# that call returns such a draw.
function _draws_integer(statements, mod::Module, path::Vector{Symbol})
    isempty(path) && return false
    for s in statements
        Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] === path[1] || continue
        rhs = s.args[3]
        sm = rhs isa _SubmodelCall ? rhs.definition :
            Meta.isexpr(rhs, :call) ? ReactiveKernelsPPL._resolve_submodel(rhs, mod) : nothing
        if sm === nothing
            return length(path) == 1 && Meta.isexpr(rhs, :call) && rhs.args[1] in _INTEGER_LAWS
        end
        inner, ret = ReactiveKernelsPPL._submodel_body_parts(sm)
        return _draws_integer(inner, sm.mod, length(path) > 1 ? path[2:end] :
            ret isa Symbol ? [ret] : Symbol[])
    end
    return false
end

# A scan writes a number per site: `.~` with number arguments is `~`.
function _scan_law(t::RKPPLTranslation, rhs, statement)
    _refuse_cell_call(t, rhs, statement)
    law = _parse_law(rhs, statement)
    _is_dotted_call(rhs) || return law
    for a in law.args
        _shape(t, a) === :scalar || _refuse("`$(_shown(statement))`: a `@scan` site is " *
            "one number, and `$(_shown(a))` is not known to be one")
    end
    return law
end

# A sampling statement of a scan at `lhs`: an observation of an observed
# array, else a draw.
function _scan_draw!(body::Vector{Any}, t::RKPPLTranslation, name::Symbol, lhs, rhs, statement)
    law = _scan_law(t, rhs, statement)
    if _is_observed(t, name)
        _is_restricted(law) && _refuse("`$(_shown(statement))`: an observation under a " *
            "`restricted` distribution is not translated")
        return push!(body, _macro("@observe", _tilde(lhs, _wren_law(t, law, statement))))
    end
    return _latent_draw!(body, t, lhs, law, statement)
end

function _scan!(t::RKPPLTranslation, block, statement)
    Meta.isexpr(block, :block) || _refuse("`$(_shown(statement))`: `@scan` takes a " *
        "`begin … end` block")
    statements = Any[s for s in block.args if !(s isa LineNumberNode)]
    loop = isempty(statements) ? nothing : statements[end]
    (Meta.isexpr(loop, :for) && Meta.isexpr(loop.args[1], :(=), 2) &&
        loop.args[1].args[1] isa Symbol) || _refuse("`$(_shown(statement))`: a `@scan` " *
        "ends in its loop over the steps, `for t in (m + 1):T`")
    index, range = loop.args[1].args
    (Meta.isexpr(range, :call, 3) && range.args[1] === :(:) && range.args[2] isa Integer) ||
        _refuse("`$(_shown(statement))`: the steps of a `@scan` are `(m + 1):T`")
    depth, last_step = range.args[2] - 1, range.args[3]
    seeds, steps = statements[1:(end - 1)], Any[s for s in loop.args[2].args if !(s isa LineNumberNode)]
    # The arrays the scan carries, each in the order it is first written.
    carried, first_law = Symbol[], Dict{Symbol,Any}()
    for s in Iterators.flatten((seeds, steps))
        Meta.isexpr(s, (:(=), :call)) || continue
        lhs = Meta.isexpr(s, :(=)) ? s.args[1] : s.args[1] in (:~, :.~) ? s.args[2] : nothing
        name = _carried(lhs, index)
        name === nothing && continue
        name in carried || push!(carried, name)
        Meta.isexpr(s, :call) && !haskey(first_law, name) &&
            (first_law[name] = _parse_law(s.args[3], s))
    end
    # A length name that the program does not supply is the length of the
    # observed array the scan writes, as in the program.
    head = Any[]
    if last_step isa Symbol && !haskey(t.shapes, last_step) && !haskey(t.program.values, last_step) &&
            !isdefined(t.program.mod, last_step)
        observed = filter(n -> _is_observed(t, n), carried)
        isempty(observed) && _refuse("`$(_shown(statement))`: the length `$last_step` of " *
            "this `@scan` is not supplied; bind it with the program's inputs")
        push!(head, Expr(:(=), last_step, Expr(:call, :length, first(observed))))
        t.shapes[last_step] = :scalar
    end
    for name in carried
        _is_observed(t, name) && continue
        haskey(t.shapes, name) && _refuse("`$(_shown(statement))`: `$name` is already bound")
        law = get(first_law, name, Law(:Normal, Any[]))
        push!(head, _template(name, law, last_step))
    end
    # Step locals: each draw becomes an array of one draw per step.
    t.shapes[index] = :scalar
    step = depth == 0 ? index : Expr(:call, :-, index, depth)
    step_count = depth == 0 ? last_step : Expr(:call, :-, last_step, depth)
    renames = Dict{Symbol,Any}()
    body = Any[]
    rename(ex) = foldl((e, (n, r)) -> _substitute(e, n, r), renames; init = ex)
    for s in steps
        if Meta.isexpr(s, :call, 3) && s.args[1] in (:~, :.~)
            lhs, rhs = s.args[2], rename(s.args[3])
            if lhs isa Symbol
                # A draw of a step local, one per step.
                _is_observed(t, lhs) && _refuse("`$(_shown(s))`: a `@scan` step observes " *
                    "an array at the step, `$lhs[$index]`")
                law = _scan_law(t, rhs, s)
                draws = _fresh(t, lhs, statement)
                push!(head, _template(draws, law, step_count))
                t.shapes[draws] = :vector
                renames[lhs] = Expr(:ref, draws, step)
                t.shapes[lhs] = :scalar
                _latent_draw!(body, t, renames[lhs], law, s)
                continue
            end
            name = _carried(lhs, index)
            name === nothing && _refuse("`$(_shown(s))`: a `@scan` step draws a local or " *
                "writes a carried array at the step, `a[$index]`")
            _scan_draw!(body, t, name, lhs, rhs, s)
        elseif Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol
            local_name = _fresh(t, s.args[1], statement)
            local_name === s.args[1] || (renames[s.args[1]] = local_name)
            t.shapes[s.args[1]] = :scalar
            push!(body, Expr(:(=), local_name, rename(s.args[2])))
        elseif Meta.isexpr(s, :(=), 2) && _carried(s.args[1], index) !== nothing
            name = _carried(s.args[1], index)
            _is_observed(t, name) && _refuse("`$(_shown(s))`: `$name` is observed and " *
                "written only by `~`")
            push!(body, Expr(:(=), s.args[1], rename(s.args[2])))
        else
            _refuse("`$(_shown(s))`: this `@scan` step has no Wren counterpart")
        end
    end
    for s in seeds
        if Meta.isexpr(s, :call, 3) && s.args[1] in (:~, :.~) && _carried(s.args[2], index) !== nothing
            _scan_draw!(head, t, _carried(s.args[2], index), s.args[2], s.args[3], s)
        elseif Meta.isexpr(s, :(=), 2) && _carried(s.args[1], index) !== nothing
            _is_observed(t, _carried(s.args[1], index)) && _refuse("`$(_shown(s))`: " *
                "`$(_carried(s.args[1], index))` is observed and written only by `~`")
            push!(head, s)
        else
            _refuse("`$(_shown(s))`: a `@scan` seed fills a carried array at a literal " *
                "index, `a[1] = …` or `a[1] ~ …`")
        end
    end
    for name in keys(renames)
        delete!(t.shapes, name)
    end
    delete!(t.shapes, index)
    foreach(name -> t.shapes[name] = :vector, carried)
    append!(t.statements, head)
    return push!(t.statements, Expr(:for, Expr(:(=), index, range), Expr(:block, body...)))
end

# The left-hand side a Wren sampling statement draws or observes, else `nothing`.
function _sampled_lhs(statement)
    Meta.isexpr(statement, :macrocall) && statement.args[1] === Symbol("@observe") &&
        return _sampled_lhs(statement.args[end])
    Meta.isexpr(statement, :call, 3) && statement.args[1] === :~ && return statement.args[2]
    return nothing
end

# ── Submodels ──────────────────────────────────────────────────────────────
#
# An `@rkppl` submodel is a Wren submodel: `z ~ sm(args...)` calls a
# `@wren function sm(formals...)` translated from its body. Both languages
# name the call's draws by their paths (`z.b`). They differ in what `z`
# names: in `@rkppl` it is the call's return value, in Wren the record of its
# draws (a `VarNamedTuple`, which the model cannot read by property), while
# the return value is the value of the `~` expression. So the return value is
# bound to a name of its own, `z_value = (z ~ sm(args...))`, and the
# program's reads of `z` read it. The program's reads of a local, `z.b`, read
# the value the function returns beside its return value.

# A call as the program states it: the submodel and its arguments, one per
# formal (keyword defaults written out).
struct _SubmodelCall
    definition::RKPPLSubmodel
    arguments::Vector{Any}
end
Base.show(io::IO, call::_SubmodelCall) =
    Base.show_unquoted(io, Expr(:call, call.definition.name, call.arguments...))

# How the program reads a call `z`: its return value as `value`, and each
# path of locals it reads as a field of `parts`: `z.b` as `parts.b`, and
# `z.w.b`, a local `b` of a call `w` the body makes, as `parts.w_b`.
struct _CallBinding
    value::Symbol
    parts::Union{Symbol,Nothing}
    fields::Dict{Vector{Symbol},Symbol}
    # The shape of each local and of each field.
    shapes::Dict{Symbol,Symbol}
    # For the calls a plate cell makes, the array holding each path the
    # program reads, one entry per cell: `col.b` and `col[i].b` read `col_b`.
    columns::Dict{Vector{Symbol},Symbol}
end

function _submodel_call(t::RKPPLTranslation, rhs)
    rhs isa _SubmodelCall && return rhs
    Meta.isexpr(rhs, :call) || return nothing
    sm = ReactiveKernelsPPL._resolve_submodel(rhs, t.program.mod)
    sm === nothing && return nothing
    return _SubmodelCall(sm, ReactiveKernelsPPL._bind_submodel_arguments(rhs, sm))
end

# The value of a data-only expression `ex` of the program, or `nothing`.
function _data_value(t::RKPPLTranslation, ex)
    ex isa Symbol && haskey(t.program.values, ex) && return Some(t.program.values[ex])
    _is_data_only(t, ex) || return nothing
    names = filter(k -> _reads(ex, k), collect(keys(t.program.values)))
    bindings = Any[Expr(:(=), k, QuoteNode(t.program.values[k])) for k in names]
    try
        return Some(Core.eval(t.program.mod, Expr(:let, Expr(:block, bindings...), ex)))
    catch
        return nothing
    end
end

# `ex` with the program's reads of each call's binder written as Wren reads them.
function _call_reads(t::RKPPLTranslation, ex, statement = ex)
    isempty(t.calls) && return ex
    ex isa Symbol && return haskey(t.calls, ex) ? t.calls[ex].value : ex
    ex isa Expr || return ex
    read = _read_path(ex)
    if read !== nothing && haskey(t.calls, read.z)
        call = t.calls[read.z]
        indices = read.indices === nothing ? nothing :
            Any[_call_reads(t, i, statement) for i in read.indices]
        # The longest start of the path the call holds apart.
        for k in length(read.path):-1:1
            start, rest = read.path[1:k], read.path[k+1:end]
            if haskey(call.columns, start)
                column = call.columns[start]
                return _chain(indices === nothing ? column : Expr(:ref, column, indices...), rest)
            elseif indices === nothing && haskey(call.fields, start)
                return _chain(Expr(:., call.parts, QuoteNode(call.fields[start])), rest)
            end
        end
        # A field of the return value.
        return _chain(indices === nothing ? call.value : Expr(:ref, call.value, indices...), read.path)
    end
    return Expr(ex.head, Any[_call_reads(t, a, statement) for a in ex.args]...)
end

# A read `z.p.q` of a name `z`, or `z[i].p.q`: the name, the indices (or
# `nothing`) and the path `[p, q]`; `nothing` for any other expression.
function _read_path(ex)
    path = Symbol[]
    while Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol
        pushfirst!(path, ex.args[2].value)
        ex = ex.args[1]
    end
    isempty(path) && return nothing
    ex isa Symbol && return (; z = ex, indices = nothing, path)
    Meta.isexpr(ex, :ref) && ex.args[1] isa Symbol && return (; z = ex.args[1], indices = ex.args[2:end], path)
    return nothing
end

# `root.p.q` for the path `[p, q]`.
_chain(root, path) = foldl((ex, q) -> Expr(:., ex, QuoteNode(q)), path; init = root)

# How many times `ex` names `z`; a call's own statement names it once.
_occurrences(ex, z::Symbol) = ex === z ? 1 :
    ex isa Expr ? sum((_occurrences(a, z) for a in ex.args); init = 0) : 0

# The paths `[p, q]` the program reads as `z.p.q`, or as `z[i].p.q` of the
# calls a plate cell makes.
function _path_reads!(out::Set{Vector{Symbol}}, ex, z::Symbol)
    ex isa Expr || return out
    read = _read_path(ex)
    if read !== nothing && read.z === z
        push!(out, read.path)
        read.indices === nothing || foreach(i -> _path_reads!(out, i, z), read.indices)
        return out
    end
    foreach(a -> _path_reads!(out, a, z), ex.args)
    return out
end

# How many times `ex` reads the value of a call `z`, not a local of it.
_value_reads(ex, z::Symbol) = ex === z ? 1 : !(ex isa Expr) ? 0 :
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode && ex.args[1] === z ? 0 :
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode && Meta.isexpr(ex.args[1], :ref) &&
        ex.args[1].args[1] === z ? sum((_value_reads(a, z) for a in ex.args[1].args[2:end]); init = 0) :
    sum((_value_reads(a, z) for a in ex.args); init = 0)

# A variant made with `merge(submodel, …)` holds its edits and pins of its
# own locals in its body, a pin as `p = _bound_value(value)`: the value is
# written as is.
_pinned_literals(ex) = ex isa Expr ? (_is_pin(ex) ? _pin_value(ex.args[2]) :
    Expr(ex.head, Any[_pinned_literals(a) for a in ex.args]...)) : ex
_is_pin(ex) = Meta.isexpr(ex, :call, 2) && ex.args[1] isa GlobalRef &&
    ex.args[1].mod === ReactiveKernelsPPL && ex.args[1].name in (:_bound_value, :_bound_array_value)
_pin_value(v) = v isa QuoteNode ? v.value : v

# A variant's edits and pins of a local of a call its body makes,
# `merge(sm, :(w.tau ~ D))` or `merge(sm, (; var"w.tau" = 0.5))`, edit that
# call: it calls the variant its submodel's own `merge` makes of them,
# `merge(callee, :(tau ~ D))`. An edit reads the names of the variant's scope,
# so the ones it reads of the variant's arguments and locals are passed to
# the call as arguments of their own.
function _scoped_variants(sm::RKPPLSubmodel, statements::Vector{Any}, statement)
    isempty(sm.rewrites) && isempty(sm.fixed) && return statements
    R = ReactiveKernelsPPL
    scope = Set{Symbol}(R._submodel_args(sm))
    foreach(s -> R._collect_binders!(scope, s), statements)
    edits, reads = Dict{Symbol,Vector{Any}}(), Dict{Symbol,Set{Symbol}}()
    for raw in sm.rewrites
        target = R._merge_scope_target(R._merge_edit_lhs(raw))
        (target === nothing || target.cell !== nothing) && _refuse("`$(_shown(statement))`: " *
            "`$(sm.name)` is a variant whose edit `$(_shown(raw))` names a local of a call " *
            "made in a plate cell of its body, which is not translated yet")
        w = target.path[1]
        read = get!(reads, w, Set{Symbol}())
        note(ex) = (_free_names!(read, ex); ex)
        relative = R._map_scoped_merge(raw; transform = note) do st
            lhs = R._merge_edit_lhs(st)
            inner = R._merge_scope_target(lhs)
            (inner.cell === nothing && inner.path[1] === w) || _refuse("`$(_shown(statement))`: " *
                "`$(sm.name)` is a variant whose edit `$(_shown(raw))` names locals of " *
                "more than one call, or of a call made in a plate cell, which is not translated yet")
            R._is_remove_factor(st) || note(last(st.args))
            R._replace_statement(st, R._replace_scope_path(lhs, inner.path[2:end]), last(st.args))
        end
        push!(get!(edits, w, Any[]), relative)
    end
    for (key, value) in sm.fixed
        path = Symbol.(split(String(key), '.'))
        push!(get!(edits, path[1], Any[]), NamedTuple{(Symbol(join(path[2:end], '.')),)}((value,)))
    end
    out = map(statements) do s
        (Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] isa Symbol &&
            haskey(edits, s.args[2])) || return s
        w, rhs = s.args[2], s.args[3]
        callee = rhs isa _SubmodelCall ? rhs.definition :
            Meta.isexpr(rhs, :call) ? R._resolve_submodel(rhs, sm.mod) : nothing
        callee === nothing && _refuse("`$(_shown(statement))`: `$(sm.name)` is a variant " *
            "that edits `$w` as a call, but its body draws `$w` from a distribution")
        arguments = rhs isa _SubmodelCall ? rhs.arguments : R._bind_submodel_arguments(rhs, callee)
        # The variant's names an edit reads, each passed under a name the
        # callee's own scope does not hold.
        inner = Set{Symbol}(R._submodel_args(callee))
        foreach(b -> R._collect_binders!(inner, b), first(R._submodel_body_parts(callee)))
        passed = sort!(collect(intersect(get(reads, w, Set{Symbol}()), scope)))
        renamed = Dict{Symbol,Any}()
        for name in passed
            formal = name
            while formal in inner || formal in values(renamed)
                formal = Symbol(formal, :_)
            end
            renamed[name] = formal
        end
        parts = Any[part isa Expr ? _renamed_reads(part, renamed) : part for part in pop!(edits, w)]
        variant = Base.merge(callee, parts...)
        if !isempty(passed)
            n = length(variant.argnames)
            variant = RKPPLSubmodel(variant.name,
                Symbol[variant.argnames; Symbol[renamed[p] for p in passed]], variant.body,
                variant.mod, variant.kwdefaults, variant.rewrites, variant.fixed, variant.documentation)
            arguments = Any[arguments[1:n]; passed; arguments[n+1:end]]
        end
        return Expr(:call, :~, w, _SubmodelCall(variant, arguments))
    end
    isempty(edits) || _refuse("`$(_shown(statement))`: `$(sm.name)` is a variant that edits " *
        "or pins a local of `$(first(keys(edits)))`, which its body does not bind by a call")
    return out
end

# An edit `merge` makes with its reads of the names in `renamed` renamed.
_renamed_reads(edit::Expr, renamed) = isempty(renamed) ? edit :
    ReactiveKernelsPPL._map_scoped_merge(edit; transform = ex -> ReactiveKernelsPPL._hsubst(ex, renamed)) do st
        rhs = ReactiveKernelsPPL._is_remove_factor(st) ? nothing :
            ReactiveKernelsPPL._hsubst(last(st.args), renamed)
        ReactiveKernelsPPL._replace_statement(st, ReactiveKernelsPPL._merge_edit_lhs(st), rhs)
    end

# The function a call `z ~ sm(args...)` is translated to: the Wren function's
# name (one per distinct translated body), the call's arguments, the body's
# translation and return value, and the locals the caller reads beside it.
function _submodel_function!(t::RKPPLTranslation, z::Symbol, call::_SubmodelCall, statement)
    sm = call.definition
    formals = ReactiveKernelsPPL._submodel_args(sm)
    # The paths the caller reads; the body reads the part of each that
    # continues into a call it makes, `w.b` of `z.w.b`.
    paths = _path_reads!(Set{Vector{Symbol}}(), t.program.block, z)
    onward = Any[_chain(p[1], p[2:end]) for p in paths if length(p) > 1]
    statements, ret = ReactiveKernelsPPL._submodel_body_parts(sm)
    statements = _scoped_variants(sm, statements, statement)
    statements = Any[_pinned_literals(s) for s in statements]
    arguments = Any[_label_reads!(t, _call_reads(t, a, statement), statement)
        for a in call.arguments]
    if _is_observed(t, z)
        # An observation stream: the submodel returns the response its body
        # observes, and the call observes `z`. A Wren submodel observes what it
        # is passed, so the observations are its last argument.
        (ret isa Symbol && haskey(t.program.values, z)) || _refuse("`$(_shown(statement))`: " *
            "`$z` is observed, so `$(sm.name)` returns the response it observes")
        formals = Any[formals..., ret]
        arguments = Any[arguments..., z]
    end
    # The body's inputs: each formal, with its argument's value when that is
    # data, its shape otherwise; a formal bound to an observed array observes it.
    values, observed = Dict{Symbol,Any}(), Set{Symbol}()
    shapes = Dict{Symbol,Symbol}()
    for (formal, argument) in zip(formals, arguments)
        value = _data_value(t, argument)
        value === nothing || (values[formal] = something(value))
        shapes[formal] = value === nothing ? _shape(t, argument) : _value_shape(something(value))
        argument isa Symbol && _is_observed(t, argument) && push!(observed, formal)
    end
    # The body's program ends in its return value, which reads its names too.
    body = RKPPLTranslation(RKPPLProgram(Expr(:block, statements..., ret, onward...), sm.mod, values, observed),
        t.constructor, t.independent, shapes, Any[], Dict{Symbol,Vector{Any}}(),
        Dict{Tuple{Any,Any},Symbol}(), t.submodels, Dict{Symbol,Any}(), 0)
    foreach(s -> _translate!(body, s), statements)
    locals = Set{Symbol}()
    foreach(s -> ReactiveKernelsPPL._collect_binders!(locals, s), statements)
    # The function returns each local the caller reads, and each path into a
    # call the body makes, beside the return value: `z.w.b` as the field `w_b`.
    fields = Dict{Vector{Symbol},Symbol}()
    for p in sort!(collect(paths); by = p -> (length(p), p))
        p[1] in locals || continue
        p = length(p) > 1 && haskey(body.calls, p[1]) ? p : p[1:1]
        haskey(fields, p) && continue
        field = Symbol(join(p, :_))
        while (length(p) > 1 && field in locals) || field in Base.values(fields)
            field = Symbol(field, :_)
        end
        fields[p] = field
    end
    returned = _label_reads!(body, _call_reads(body, ret))
    name = sm.name
    key = :value
    if !isempty(fields)
        while key in Base.values(fields)
            key = Symbol(key, :_)
        end
        named = sort!([(f, _call_reads(body, _chain(p[1], p[2:end]))) for (p, f) in fields]; by = first)
        returned = Expr(:tuple, Expr(:parameters, Expr(:kw, key, returned),
            (Expr(:kw, f, read) for (f, read) in named)...))
        name = Symbol(name, :_with_, join(first.(named), :_))
    end
    definition = _wren_definition(Expr(:call, name, formals...),
        Expr(:block, body.statements..., Expr(:return, returned)))
    # One function per distinct translated body: the shapes of the arguments
    # decide how a dotted statement is written. A name the program reads is
    # not taken.
    while true
        i = findfirst(d -> d[1] === name, t.submodels)
        if i === nothing
            (haskey(t.shapes, name) || haskey(t.program.values, name)) && (name = Symbol(name, :_); continue)
            push!(t.submodels, (name, _renamed(definition, name), sm.mod))
            break
        end
        t.submodels[i][2] == _renamed(definition, name) && t.submodels[i][3] === sm.mod && break
        name = Symbol(name, :_)
    end
    return (; name, arguments, body, fields, key, ret, locals, paths)
end

function _submodel!(t::RKPPLTranslation, z::Symbol, call::_SubmodelCall, statement)
    (; name, arguments, body, fields, key, ret, locals) = _submodel_function!(t, z, call, statement)
    value = _fresh(t, Symbol(z, :_value), statement)
    t.shapes[value] = _shape(body, _label_reads!(body, _call_reads(body, ret)))
    t.shapes[z] = :unknown
    tilde = _tilde(z, Expr(:call, name, arguments...))
    if isempty(fields) && _occurrences(t.program.block, z) <= 1
        # Nothing reads the call's value.
        push!(t.statements, tilde)
        parts = nothing
    elseif isempty(fields)
        push!(t.statements, Expr(:(=), value, tilde))
        parts = nothing
    else
        parts = _fresh(t, Symbol(z, :_parts), statement)
        t.shapes[parts] = :unknown
        push!(t.statements, Expr(:(=), parts, tilde))
        push!(t.statements, Expr(:(=), value, Expr(:., parts, QuoteNode(key))))
    end
    shapes = Dict{Symbol,Symbol}(p => _shape(body, _call_reads(body, p)) for p in locals)
    for (p, f) in fields
        shapes[f] = _shape(body, _call_reads(body, _chain(p[1], p[2:end])))
    end
    t.calls[z] = _CallBinding(value, parts, fields, shapes, Dict{Vector{Symbol},Symbol}())
    return t
end

# A `@wren function` definition, its macro written as `@wren` (`to_wren`
# qualifies it).
_wren_definition(signature, body) = _macrocall(Symbol("@wren"), Expr(:function, signature, body))
function _renamed(definition::Expr, name::Symbol)
    f = definition.args[end]
    signature = Expr(:call, name, f.args[1].args[2:end]...)
    return _macrocall(definition.args[1], Expr(:function, signature, f.args[2]))
end

# The program of a bound plan states each submodel call by the statements it
# expands into, and reads a local `p` of a call `z` by its path's identifier
# `var"z.p"`. Each call's statements become the call again, from the
# definition and arguments the plan records for it, and each read of a local
# reads `z.p`.
function _authored_calls(model::Expr, scopes)
    isempty(scopes) && return model
    for s in scopes
        s.source === nothing && _refuse("this plan does not record its submodel calls")
    end
    top = filter(s -> length(s.path) == 1, scopes)
    owner = Dict{Symbol,Any}()
    paths = Dict{Symbol,Any}()
    for s in scopes
        root = only(filter(r -> r.path[1] == s.path[1], top))
        for (p, id) in s.locals
            owner[id] = root
            # The calls a plate cell makes hold the local they return under
            # their binding, which the program reads as their values.
            root.per_cell && id === root.binding && continue
            paths[id] = foldl((ex, q) -> Expr(:., ex, QuoteNode(q)), (s.path[2:end]..., p);
                init = s.path[1])
        end
    end
    foreach(s -> owner[s.binding] = s, top)
    out, written = Any[], Set{Any}()
    for statement in model.args
        statement isa LineNumberNode && (push!(out, statement); continue)
        if Meta.isexpr(statement, :macrocall) && statement.args[1] === Symbol("@plate")
            push!(out, _authored_cells(statement, owner, paths, written))
            continue
        end
        binders = ReactiveKernelsPPL._collect_binders!(Set{Symbol}(), statement)
        owners = unique(Any[owner[b] for b in binders if haskey(owner, b)])
        if isempty(owners)
            push!(out, _substitute_all(statement, paths))
            continue
        end
        length(owners) == 1 || _refuse("`$(_shown(statement))`: a statement of two submodel calls")
        s = only(owners)
        s in written && continue
        push!(written, s)
        definition = s.source.definition
        arguments = Any[s.source.arguments[f] for f in ReactiveKernelsPPL._submodel_args(definition)]
        push!(out, _tilde(s.binding, _SubmodelCall(definition, arguments)))
    end
    for s in top
        s.per_cell && !(s in written) && _refuse("a submodel called once per step of a " *
            "`@scan` (`$(s.binding)[t] ~ …`) is not translated yet")
    end
    return Expr(:block, out...)
end

# A plate of the plan with each call its cells make, expanded into the
# submodel's statements, written as the call `col[i] ~ sm(args...)` again.
function _authored_cells(plate::Expr, owner, paths, written)
    loop = plate.args[end]
    Meta.isexpr(loop, :for) || return _substitute_all(plate, paths)
    index = loop.args[1].args[1]
    cells = Any[]
    for cell in loop.args[2].args
        cell isa LineNumberNode && (push!(cells, cell); continue)
        binders = ReactiveKernelsPPL._collect_binders!(Set{Symbol}(), cell)
        owners = unique(Any[owner[b] for b in binders if haskey(owner, b) && owner[b].per_cell])
        if isempty(owners)
            push!(cells, _substitute_all(cell, paths))
            continue
        end
        s = only(owners)
        s in written && continue
        push!(written, s)
        definition = s.source.definition
        arguments = Any[s.source.arguments[f] for f in ReactiveKernelsPPL._submodel_args(definition)]
        push!(cells, _tilde(Expr(:ref, s.binding, index), _SubmodelCall(definition, arguments)))
    end
    return Expr(:macrocall, plate.args[1:end-1]..., Expr(:for, loop.args[1], Expr(:block, cells...)))
end

_substitute_all(ex, map::Dict{Symbol,Any}) = ex isa Symbol ? get(map, ex, ex) :
    ex isa Expr ? Expr(ex.head, Any[_substitute_all(a, map) for a in ex.args]...) : ex

function _translate!(t::RKPPLTranslation, statement)
    statement isa LineNumberNode && return push!(t.statements, statement)
    statement isa Expr || return t
    statement = _label_reads!(t, _call_reads(t, statement))
    if Meta.isexpr(statement, :call, 3) && statement.args[1] === :~
        lhs, rhs = statement.args[2], statement.args[3]
        if lhs isa Symbol
            call = _submodel_call(t, rhs)
            call === nothing || return _submodel!(t, lhs, call, statement)
            _is_joint(_parse_law(rhs, statement)) && return _joint!(t, lhs, nothing, rhs, statement)
            return _scalar!(t, lhs, rhs, statement)
        elseif Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol
            return _joint!(t, lhs.args[1], lhs.args[2:end], rhs, statement)
        end
        _refuse("`$(_shown(statement))`: `~` draws one name, `x ~ D` or `x[axes...] ~ D`")
    elseif Meta.isexpr(statement, :call, 3) && statement.args[1] === :.~
        return _broadcast!(t, statement.args[2], statement.args[3], statement)
    elseif Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol
        t.shapes[statement.args[1]] = _shape(t, statement.args[2])
        return push!(t.statements, statement)
    elseif Meta.isexpr(statement, :(=), 2) && Meta.isexpr(statement.args[1], :tuple) &&
            all(n -> n isa Symbol, statement.args[1].args)
        # `N, D = size(X)`: each extent is a number; any other tuple is unknown.
        target, value = statement.args
        shape = Meta.isexpr(value, :call, 2) && value.args[1] === :size ? :scalar : :unknown
        foreach(n -> t.shapes[n] = shape, target.args)
        return push!(t.statements, statement)
    elseif Meta.isexpr(statement, :macrocall) && statement.args[1] === Symbol("@plate") &&
            length(statement.args) == 3 && Meta.isexpr(statement.args[3], :for) &&
            Meta.isexpr(statement.args[3].args[1], :(=), 2)
        return _plate!(t, statement.args[3], statement)
    elseif Meta.isexpr(statement, :macrocall) && statement.args[1] === Symbol("@scan") &&
            length(statement.args) == 3
        return _scan!(t, statement.args[3], statement)
    elseif Meta.isexpr(statement, :macrocall) && statement.args[1] isa GlobalRef &&
            statement.args[1].name === Symbol("@doc")
        return _translate!(t, statement.args[end])
    end
    _refuse("`$(_shown(statement))`: this statement has no Wren counterpart")
end

# ── The model function ─────────────────────────────────────────────────────

function _translation(program::RKPPLProgram, constructor, independent)
    shapes = Dict{Symbol,Symbol}(k => _value_shape(v) for (k, v) in program.values)
    t = RKPPLTranslation(program, constructor, independent, shapes, Any[],
        Dict{Symbol,Vector{Any}}(), Dict{Tuple{Any,Any},Symbol}(), Tuple{Symbol,Expr,Module}[],
        Dict{Symbol,Any}(), 0)
    foreach(statement -> _translate!(t, statement), program.block.args)
    return t
end

# The inputs the function reads, in the order its statements first name them.
function _arguments(t::RKPPLTranslation)
    arguments = Symbol[]
    function visit(ex)
        ex isa Symbol && haskey(t.program.values, ex) && ex ∉ arguments && push!(arguments, ex)
        ex isa Expr && foreach(visit, ex.args)
    end
    foreach(visit, t.statements)
    return arguments
end

# `function name(inputs...) statements...; return nothing end`.
_function(t::RKPPLTranslation, name::Symbol) = Expr(:function, Expr(:call, name, _arguments(t)...),
    Expr(:block, t.statements..., Expr(:return, :nothing)))

const _Translatable = Union{RKPPLModel,RKPPLBoundModel,StructuralPlan}

_constructor(dists::Nothing) = identity
_constructor(dists::Symbol) = name -> Expr(:., dists, QuoteNode(name))

function wren_source(model::_Translatable; name::Symbol = :model,
        dists::Union{Nothing,Symbol} = :WrenDists)
    t = _translation(_program(model), _constructor(dists), :(WrenCore.independent))
    main = _macrocall(Symbol("@wren"), _function(t, name))
    isempty(t.submodels) && return _readable(main)
    # The submodels' functions, each before the functions that call it.
    return _readable(Expr(:block, (d[2] for d in t.submodels)..., main))
end

# Names a model body may read without the defining module binding them: the
# link functions an `@rkppl` program spells by name, the levels of a vector of
# labels (`levels`, or `DataAPI.levels` beside a module's own `levels`), and
# the factorization a covariance argument is written with.
const _LINK_NAMES = (:logistic, :logit, :log1pexp, :logsumexp, :logaddexp, :log1mexp)
const _HOME_NAMES = Dict{Symbol,GlobalRef}(
    (name => GlobalRef(LogExpFunctions, name) for name in _LINK_NAMES)...,
    :levels => GlobalRef(DataAPI, :levels),
    :DataAPI => GlobalRef(@__MODULE__, :DataAPI),
    :cholesky => GlobalRef(LinearAlgebra, :cholesky),
    :Symmetric => GlobalRef(LinearAlgebra, :Symmetric))

function _free_names!(names::Set{Symbol}, ex)
    ex isa Symbol && push!(names, ex)
    ex isa Expr && foreach(a -> _free_names!(names, a), ex.args)
    return names
end

# The module every model `to_wren` returns is evaluated in. WrenCore
# evaluates a model with a RuntimeGeneratedFunction, whose module needs a
# method that `RuntimeGeneratedFunctions.init` defines. Defined here, when the
# extension loads, that method is older than any caller of `to_wren`, so the
# caller can evaluate the model in the function that made it. The module binds
# none of the names a model reads: each is a `GlobalRef` into the module that
# defines it.
module WrenHome end
WrenCore.RuntimeGeneratedFunctions.init(WrenHome)

# A translated `@wren` function, made without defining a method: called with
# the function's arguments, it returns the model `@wren`'s function would.
# `WrenCore._wren` builds a model's statements and evaluation function the
# same way, then defines a method returning the model. A method defined at
# run time is newer than the function that called `to_wren`, which could not
# call it.
struct _WrenFunction{N,S,F,C<:Val}
    name::Symbol
    statements::S
    evaluation_fn::F
    enzyme_copy_argnames::C
end
_WrenFunction{N}(name::Symbol, statements::S, evaluation_fn::F, copied::C) where {N,S,F,C} =
    _WrenFunction{N,S,F,C}(name, statements, evaluation_fn, copied)
(f::_WrenFunction{N})(args::Vararg{Any,K}) where {N,K} = WrenCore.Model(f.name,
    NamedTuple{N}(args), f.statements, WrenHome; enzyme_copy_argnames = f.enzyme_copy_argnames,
    _unsafe_reuse_evaluation_fn = f.evaluation_fn)

# The `_WrenFunction` of `function name(args...) body end`, whose body reads
# the names of `mod` and calls the functions in `functions`.
function _wren_model_function(definition::Expr, mod::Module, functions::Dict{Symbol,Any})
    signature, body = definition.args
    name, argnames = signature.args[1], Tuple(Symbol[signature.args[2:end]...])
    body = _called_functions(_home_reads(body, mod, functions, argnames), functions)
    statements, copied = WrenCore.run_dataflow_analysis(
        WrenCore.to_wren_exprs(body, WrenHome), Set{Symbol}(argnames))
    evaluation_fn = WrenCore.make_evaluation_fn(argnames, statements, WrenHome)
    # Sorted, as `@wren` sorts them, so that one set of names gives one type.
    return _WrenFunction{argnames}(name, statements, evaluation_fn,
        Val(Tuple(sort!(collect(Symbol, copied)))))
end

# `body` with each name it reads of `mod`, or of `_HOME_NAMES`, as a
# `GlobalRef`. A name the function binds anywhere (an argument, a local, a
# loop or closure variable) stays a name.
function _home_reads(body, mod::Module, functions::Dict{Symbol,Any}, argnames)
    bound = _bound_names!(Set{Symbol}(argnames), body)
    reads = Dict{Symbol,Any}()
    for symbol in _free_names!(Set{Symbol}(), body)
        (symbol in bound || haskey(functions, symbol)) && continue
        ref = _home_name(mod, symbol)
        ref === nothing || (reads[symbol] = ref)
    end
    return _globalized(body, reads)
end

# `ex` with each name in `reads` replaced by its `GlobalRef` wherever it
# names a value or a function, a qualified one's module included
# (`DataAPI.levels(g)`); a keyword, a NamedTuple key, a macro or a field
# keeps its name. A key written alone, `(; k)`, becomes `k = <GlobalRef>`.
function _globalized(ex, reads::Dict{Symbol,Any})
    ex isa Symbol && return get(reads, ex, ex)
    ex isa Expr || return ex
    sub(a) = _globalized(a, reads)
    key(a) = Meta.isexpr(a, (:(=), :kw), 2) && a.args[1] isa Symbol ? Expr(a.head, a.args[1], sub(a.args[2])) :
        a isa Symbol && haskey(reads, a) ? Expr(:kw, a, reads[a]) : sub(a)
    ex.head === :macrocall && return Expr(:macrocall, ex.args[1], Any[sub(a) for a in ex.args[2:end]]...)
    Meta.isexpr(ex, :kw, 2) && return Expr(:kw, ex.args[1], sub(ex.args[2]))
    ex.head === :parameters && return Expr(:parameters, Any[key(a) for a in ex.args]...)
    # `(a = v, …)`: a NamedTuple key is a name, not a value.
    ex.head === :tuple && return Expr(:tuple, Any[a isa Symbol ? sub(a) : key(a) for a in ex.args]...)
    return Expr(ex.head, Any[sub(a) for a in ex.args]...)
end

# The `GlobalRef` a name of `mod` is read through; `nothing` for a name Base
# or Core exports with the same value, which every module reads alike.
function _home_name(mod::Module, symbol::Symbol)
    if isdefined(mod, symbol)
        value = getglobal(mod, symbol)
        any(m -> Base.isexported(m, symbol) && getglobal(m, symbol) === value, (Base, Core)) &&
            return nothing
        return GlobalRef(mod, symbol)
    end
    return get(_HOME_NAMES, symbol, nothing)
end

# Every name `ex` binds anywhere: what `=` and `~` assign, loop, generator
# and `let` variables (each an `=`), and closure parameters.
function _bound_names!(out::Set{Symbol}, ex)
    ex isa Expr || return out
    if Meta.isexpr(ex, :(=), 2)
        _assigned_names!(out, ex.args[1])
    elseif Meta.isexpr(ex, :call, 3) && ex.args[1] === :~
        _assigned_names!(out, ex.args[2])
    elseif Meta.isexpr(ex, :->, 2)
        ReactiveKernelsPPL._param_names!(out, ex.args[1])
    end
    foreach(a -> _bound_names!(out, a), ex.args)
    return out
end
_assigned_names!(out::Set{Symbol}, lhs::Symbol) = push!(out, lhs)
function _assigned_names!(out::Set{Symbol}, lhs::Expr)
    if lhs.head in (:ref, :(::)) && !isempty(lhs.args)
        _assigned_names!(out, lhs.args[1])
    elseif lhs.head in (:tuple, :parameters)
        foreach(a -> _assigned_names!(out, a), lhs.args)
    end
    return out
end
_assigned_names!(out::Set{Symbol}, lhs) = out

# `ex` with each call `f(args...)` of a function in `functions` a call of its
# `_WrenFunction`.
_called_functions(ex, functions::Dict{Symbol,Any}) = !(ex isa Expr) ? ex :
    Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && haskey(functions, ex.args[1]) ?
        Expr(:call, functions[ex.args[1]], Any[_called_functions(a, functions) for a in ex.args[2:end]]...) :
    Expr(ex.head, Any[_called_functions(a, functions) for a in ex.args]...)

function to_wren(model::_Translatable; name::Symbol = :model)
    program = _program(model)
    t = _translation(program, name -> GlobalRef(WrenDists, name), GlobalRef(WrenCore, :independent))
    # Each submodel's function before the functions that call it. Every body
    # reads the names of the program's module: RKPPL resolves a submodel's
    # free names in its caller, wherever the submodel is defined.
    functions = Dict{Symbol,Any}()
    for (f, definition, _) in t.submodels
        functions[f] = _wren_model_function(definition.args[end], program.mod, functions)
    end
    main = _wren_model_function(_function(t, name), program.mod, functions)
    return main((program.values[k] for k in _arguments(t))...)
end
