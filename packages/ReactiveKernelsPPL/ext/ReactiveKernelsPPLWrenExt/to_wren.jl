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
    isempty(source.scopes) || _refuse("a program that calls submodels is not translated")
    isempty(source.generated.args) || _refuse("a program with `@generate` is not translated")
    values = Dict{Symbol,Any}(k => plan.columns[k] for k in source.inputs if haskey(plan.columns, k))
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
    return RKPPLProgram(source.model, source.mod, values, observed)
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

# The Wren `size` of an array declared over `axes`.
function _axis_size(axis, statement)
    Meta.isexpr(axis, :call, 3) && axis.args[1] === :(:) && axis.args[2] === 1 && return axis.args[3]
    Meta.isexpr(axis, :call, 3) && axis.args[1] === :axes &&
        return Expr(:call, :size, axis.args[2], axis.args[3])
    _refuse("`$(_shown(statement))`: only positional axes (`1:n`, `axes(X, d)`) are " *
        "translated; an array indexed by labels is not")
end
function _axes_size(axes, statement)
    sizes = Any[_axis_size(a, statement) for a in axes]
    return length(sizes) == 1 ? only(sizes) : Expr(:tuple, sizes...)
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
    if _is_restricted(law)
        push!(t.statements, _tilde(name, _support_law(t, law.bounds..., statement)))
        return push!(t.statements, _macro("@observe",
            _tilde(name, _wren_law(t, _unrestricted(law), statement))))
    end
    return push!(t.statements, _tilde(name, _wren_law(t, law, statement)))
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

function _broadcast!(t::RKPPLTranslation, lhs, rhs, statement)
    name, axes = lhs isa Symbol ? (lhs, nothing) :
        Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol ? (lhs.args[1], lhs.args[2:end]) :
        _refuse("`$(_shown(statement))`: `.~` declares or observes a named array; slices " *
            "(`eachrow`, `eachcol`) are not translated")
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
    size = _axes_size(axes, statement)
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

function _plate!(t::RKPPLTranslation, loop::Expr, statement)
    index, range = loop.args[1].args
    cells = Any[c for c in loop.args[2].args if !(c isa LineNumberNode)]
    body = Any[]
    for cell in cells
        if Meta.isexpr(cell, :call, 3) && cell.args[1] === :~
            lhs, rhs = cell.args[2], cell.args[3]
            Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol && lhs.args[2] === index ||
                _refuse("`$(_shown(cell))`: a `@plate` cell samples or observes `name[$index]`")
            name = lhs.args[1]
            _is_observed(t, name) || _refuse("`$(_shown(cell))`: a latent sampled in a " *
                "`@plate` is not translated; declare the array with `.~`")
            law = _parse_law(rhs, cell)
            _is_restricted(law) && _refuse("`$(_shown(cell))`: an observation under a " *
                "`restricted` distribution is not translated")
            observe = _macro("@observe", _tilde(lhs, _wren_law(t, law, cell)))
            push!(body, name in t.program.missing ? _present_only(name, index, observe) : observe)
        elseif Meta.isexpr(cell, :(=), 2) && cell.args[1] isa Symbol
            push!(body, cell)
        else
            _refuse("`$(_shown(cell))`: this `@plate` cell has no Wren counterpart")
        end
    end
    loop = Expr(:for, Expr(:(=), index, range), Expr(:block, body...))
    # Wren's `@batch` takes sampling statements only; a loop with cell locals
    # is the plain loop.
    batched = all(cell -> Meta.isexpr(cell, :macrocall), body)
    return push!(t.statements, batched ? _macro("@batch", loop) : loop)
end

function _translate!(t::RKPPLTranslation, statement)
    statement isa LineNumberNode && return push!(t.statements, statement)
    statement isa Expr || return t
    if Meta.isexpr(statement, :call, 3) && statement.args[1] === :~
        lhs, rhs = statement.args[2], statement.args[3]
        lhs isa Symbol || _refuse("`$(_shown(statement))`: a joint draw of an indexed " *
            "array or of several names is not translated")
        return _scalar!(t, lhs, rhs, statement)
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
    elseif Meta.isexpr(statement, :macrocall) && statement.args[1] isa GlobalRef &&
            statement.args[1].name === Symbol("@doc")
        return _translate!(t, statement.args[end])
    end
    _refuse("`$(_shown(statement))`: this statement has no Wren counterpart")
end

# ── The model function ─────────────────────────────────────────────────────

function _translation(program::RKPPLProgram, constructor, independent)
    shapes = Dict{Symbol,Symbol}(k => _value_shape(v) for (k, v) in program.values)
    t = RKPPLTranslation(program, constructor, independent, shapes, Any[], 0)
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

function _wren_function(t::RKPPLTranslation, name::Symbol, macro_name)
    signature = Expr(:call, name, _arguments(t)...)
    body = Expr(:block, t.statements..., Expr(:return, :nothing))
    return _macrocall(macro_name, Expr(:function, signature, body))
end

const _Translatable = Union{RKPPLModel,RKPPLBoundModel,StructuralPlan}

_constructor(dists::Nothing) = identity
_constructor(dists::Symbol) = name -> Expr(:., dists, QuoteNode(name))

function wren_source(model::_Translatable; name::Symbol = :model,
        dists::Union{Nothing,Symbol} = :WrenDists)
    t = _translation(_program(model), _constructor(dists), :(WrenCore.independent))
    return _readable(_wren_function(t, name, Symbol("@wren")))
end

# Names a model body may read without the defining module binding them: the
# link functions an `@rkppl` program spells by name.
const _LINK_NAMES = (:logistic, :logit, :log1pexp, :logsumexp, :logaddexp, :log1mexp)

function _free_names!(names::Set{Symbol}, ex)
    ex isa Symbol && push!(names, ex)
    ex isa Expr && foreach(a -> _free_names!(names, a), ex.args)
    return names
end

function to_wren(model::_Translatable; name::Symbol = :model)
    program = _program(model)
    t = _translation(program, name -> GlobalRef(WrenDists, name), GlobalRef(WrenCore, :independent))
    definition = _wren_function(t, name, GlobalRef(WrenCore, Symbol("@wren")))
    arguments = _arguments(t)
    # The function is defined in a module of its own, where the names its body
    # reads are the defining module's: evaluating into that module could
    # replace a binding of the caller's, and fails in a precompiled package.
    home = Module(:WrenTranslation)
    # `@wren` evaluates its model's evaluation function into the module.
    Core.eval(home, :(eval(x) = Core.eval($home, x)))
    for symbol in _free_names!(Set{Symbol}(), Expr(:block, t.statements...))
        symbol in arguments && continue
        if isdefined(program.mod, symbol)
            value = getglobal(program.mod, symbol)
            any(m -> Base.isexported(m, symbol) && getglobal(m, symbol) === value, (Base, Core)) &&
                continue
            Core.eval(home, Expr(:const, Expr(:(=), symbol, GlobalRef(program.mod, symbol))))
        elseif symbol in _LINK_NAMES
            Core.eval(home, Expr(:const, Expr(:(=), symbol, GlobalRef(LogExpFunctions, symbol))))
        end
    end
    Core.eval(home, definition)
    return Base.invokelatest(getglobal(home, name), (program.values[k] for k in arguments)...)
end
