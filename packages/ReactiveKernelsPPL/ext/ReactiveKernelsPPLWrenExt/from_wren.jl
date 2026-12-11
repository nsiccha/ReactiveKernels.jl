# Wren model → `@rkppl` program.
#
# | Wren statement                                 | `@rkppl` statement                    |
# | ---------------------------------------------- | ------------------------------------- |
# | `x ~ D(a, b)`                                  | `x ~ D(a, b)`                         |
# | `@iid x ~ D(a, b) size=n`                      | `x[1:n] .~ D(a, b)`                   |
# | `@observe y ~ D(a, b)`, `model \| (; y)`        | `y ~ D(a, b)`, observed               |
# | `@observe @iid y ~ D(a, b)`                    | `y .~ D(a, b)`, observed             |
# | `for i in R … x[i] ~ D(a[i], b) … end`         | `x .~ D.(a, b)`, or the `@plate` loop |
# | `@batch for …`                                 | as `for`                              |
# | `name = value`, `@track name = value`          | `name = value`                        |
# | `a, b = value`                                 | `(a, b) = value`                      |
# | `@addloglikelihood value`                      | `score = value; score ~ LogDensity(identity)`, conditioned |
# | `return nothing`                               | (ends the program)                    |
# | flat prior on `x`, then `@observe x ~ D(a, b)` | `x ~ D(a, b)` on the flat support     |
# | `x ~ independent(D.(a, b))`                    | `x[axes(a, 1)] .~ D.(a, b)`           |
# | `x ~ iid(D(a, b), n)`                          | `x[1:n] .~ D(a, b)`                   |
# | `if !ismissing(y[i]) @observe y[i] ~ D(…) end` in a loop | as unguarded; `y` keeps its `missing` entries, which the observation skips |

# One sampling statement of the program. `axes === nothing` is `name ~ law`;
# an empty `axes` is `name .~ law.(…)` on a whole array; otherwise
# `name[axes...] .~ law.(…)` declares the array.
struct Declaration
    name::Symbol
    axes::Union{Nothing,Vector{Any}}
    law::Law
    observed::Bool
    source::Any
    # Every element is drawn from the one distribution, as `@iid` states it;
    # otherwise each element has its own arguments.
    shared::Bool
end
Declaration(name, axes, law, observed, source) =
    Declaration(name, axes, law, observed, source, false)

# `target = value`: a name, or a tuple of names for a destructuring.
struct Definition
    target::Any
    value::Any
end

# An explicit Wren likelihood contribution, before choosing a fresh name in
# the complete translated program. `LogDensity(identity)` scores its value.
struct LikelihoodTerm
    value::Any
end

# `@plate for index in range … end`, its cells already `@rkppl` statements.
struct Plate
    index::Symbol
    range::Any
    body::Vector{Any}
end

mutable struct WrenTranslation
    const mod::Module
    # The values the model was given: its arguments and its conditioned values,
    # which replace an argument of the same name.
    const values::NamedTuple
    const conditioned::NamedTuple
    const loops::Symbol
    const statements::Vector{Any}
    # Parameter name => position of its declaration in `statements`.
    const parameters::Dict{Symbol,Int}
    # Names whose value is one number: shared by every element of a dotted statement.
    const scalars::Set{Symbol}
    const observed::Vector{Symbol}
    # Observed arrays whose every observation is guarded by
    # `if !ismissing(y[i])`: Wren skips their missing entries, as an `@rkppl`
    # observation does.
    const skipped::Set{Symbol}
    finished::Bool
end

# Wren's statement tree as the Julia expression its author wrote.
_expr(x) = x
_expr(x::WrenExpr) = Expr(x.head, Any[_expr(a) for a in x.args]...)
_expr(x::OtherStatement) = x.expr
_expr(x::Union{Sample,Observe,IID,Batch,AddLogLikelihood,TrackedQuantity,ReturnStatement}) =
    _refuse("`$x`: a probabilistic statement inside an expression is not translated")

_reads(ex, name::Symbol) = ex === name || (ex isa Expr && any(a -> _reads(a, name), ex.args))

# Functions of numbers that return a number.
const _SCALAR_FUNCTIONS = Set{Symbol}((:+, :-, :*, :/, :^, :exp, :log, :log1p, :expm1,
    :sqrt, :abs, :abs2, :inv, :sin, :cos, :tan, :tanh, :logistic, :logit, :log1pexp,
    :min, :max, :float, :Float64, :Int, :one, :zero))

_is_scalar(ex::Number, scalars) = true
_is_scalar(ex::Symbol, scalars) = ex in scalars || ex in (:pi, :π, :Inf)
function _is_scalar(ex::Expr, scalars)
    if ex.head === :call
        f, args = ex.args[1], ex.args[2:end]
        f === :length && length(args) == 1 && return true
        f === :size && length(args) == 2 && return true
        return f in _SCALAR_FUNCTIONS && all(a -> _is_scalar(a, scalars), args)
    end
    # One element of an array.
    return ex.head === :ref && all(a -> _is_scalar(a, scalars), ex.args[2:end])
end
_is_scalar(ex, scalars) = false

"""
One loop iteration's expression `ex` over index `i` as an expression over
whole arrays: `a[i]` reads `a`, `a[g[i]]` reads the gather `a[g]`, and a call
reached by the index becomes a dotted call. Returns the expression and whether
the index reaches it, or `nothing` when the index is read another way or a
dotted call would broadcast over an argument the loop shares whole.
"""
function _whole(ex, i::Symbol, scalars)
    ex === i && return nothing
    ex isa Expr || return (ex, false)
    if ex.head === :ref
        array, indices = ex.args[1], ex.args[2:end]
        _reads(array, i) && return nothing
        any(index -> _reads(index, i), indices) || return (ex, false)
        length(indices) == 1 || return nothing
        only(indices) === i && return (array, true)
        inner = _whole(only(indices), i, scalars)
        inner === nothing && return nothing
        return (Expr(:ref, array, first(inner)), true)
    elseif ex.head === :call
        f, args = ex.args[1], ex.args[2:end]
        _reads(f, i) && return nothing
        parts = Any[_whole(a, i, scalars) for a in args]
        any(isnothing, parts) && return nothing
        any(last, parts) || return (ex, false)
        any(a -> Meta.isexpr(a, (:kw, :parameters, :...)), args) && return nothing
        for (a, part) in zip(args, parts)
            last(part) || _is_scalar(a, scalars) || return nothing
        end
        whole = Any[first(part) for part in parts]
        if f isa Symbol && Base.isoperator(f)
            f === :(:) && return nothing
            return (Expr(:call, Symbol(:., f), whole...), true)
        end
        return (Expr(:., f, Expr(:tuple, whole...)), true)
    end
    return _reads(ex, i) ? nothing : (ex, false)
end

# ── Array extents ──────────────────────────────────────────────────────────

_is_vector(t::WrenTranslation, name) =
    name isa Symbol && haskey(t.values, name) && t.values[name] isa AbstractVector

# The declared axis of an array with `n` elements along it.
function _size_axis(t::WrenTranslation, n)
    Meta.isexpr(n, :call, 3) && n.args[1] === :size &&
        return Expr(:call, :axes, n.args[2], n.args[3])
    Meta.isexpr(n, :call, 2) && n.args[1] === :length && _is_vector(t, n.args[2]) &&
        return Expr(:call, :axes, n.args[2], 1)
    return Expr(:call, :(:), 1, n)
end
_size_axes(t::WrenTranslation, size) =
    Meta.isexpr(size, :tuple) ? Any[_size_axis(t, n) for n in size.args] : Any[_size_axis(t, size)]

# The declared axis a loop range runs over, or `nothing` when the range is
# not the positions of an array.
function _range_axis(t::WrenTranslation, range)
    Meta.isexpr(range, :call, 2) && range.args[1] === :eachindex && _is_vector(t, range.args[2]) &&
        return Expr(:call, :axes, range.args[2], 1)
    Meta.isexpr(range, :call, 3) && range.args[1] === :axes && return range
    Meta.isexpr(range, :call, 3) && range.args[1] === :(:) && range.args[2] === 1 &&
        return _size_axis(t, range.args[3])
    return nothing
end

# Whether a loop over `range` visits every element of the vector `name` once,
# whatever the model's arguments are. The range is compared as written, never
# by a length the arguments happen to have: the translated program must mean
# the same for other arguments.
function _covers(t::WrenTranslation, range, name::Symbol)
    range in (:(eachindex($name)), :(axes($name, 1)), :(1:length($name))) && return true
    haskey(t.parameters, name) || return false
    declaration = t.statements[t.parameters[name]]
    declaration isa Declaration || return false
    declared = declaration.axes
    declared !== nothing && length(declared) == 1 || return false
    return only(declared) == range || only(declared) == _range_axis(t, range)
end

# ── Declarations ───────────────────────────────────────────────────────────

_is_observed(t::WrenTranslation, name::Symbol, stmt) =
    stmt isa Observe || haskey(t.conditioned, name)

# An observation of a parameter with a flat prior states that parameter's
# density, so the two statements are one `@rkppl` declaration: the observed
# law on the flat prior's support.
function _fold!(t::WrenTranslation, d::Declaration)
    position = t.parameters[d.name]
    prior = t.statements[position]
    prior isa Declaration || _refuse("`$(d.source)`: `$(d.name)` is sampled in a `@plate`, " *
        "and an `@rkppl` program states one density per parameter")
    _is_flat(prior.law) || _refuse("`$(d.source)`: `$(d.name)` already has the prior " *
        "`$(_shown(_law_expr(prior.law)))`, and an `@rkppl` program states one density per " *
        "parameter. Only a parameter with a flat prior takes its density from an observation")
    (prior.axes === nothing) == (d.axes === nothing) || _refuse("`$(d.source)`: " *
        "`$(d.name)` is declared with another shape")
    law = d.law
    if prior.law.wrapper !== nothing
        law.wrapper === nothing || _refuse("`$(d.source)`: `$(d.name)` has a bounded flat " *
            "prior, and its observed distribution is already truncated")
        law = _bounded(law, prior.law.wrapper, prior.law.bounds...)
    end
    t.statements[position] = nothing
    push!(t.statements, Declaration(d.name, prior.axes, law, false, d.source, d.shared))
    t.parameters[d.name] = lastindex(t.statements)
    return t
end

# Record `name` as observed data of the program.
function _observe!(t::WrenTranslation, name::Symbol, source; once::Bool = true)
    haskey(t.values, name) || _refuse("`$source`: `$name` is not an argument of the model. " *
        "An `@rkppl` program observes data; a value the model computes is not translated")
    value = t.values[name]
    # Wren evaluates the density at every entry it observes, and a WrenDists
    # density of `missing` is not defined. Under `if !ismissing(y[i])` it
    # observes the present entries only, which is what an `@rkppl` observation
    # of an array holding `missing` states.
    name in t.skipped || !(value isa AbstractArray && any(ismissing, value)) || _refuse(
        "`$source`: `$name` has missing entries, and the Wren model evaluates a density " *
        "at each of them. Observe `$name[i]` under `if !ismissing($name[i])` in a loop: " *
        "Wren then skips the missing entries, as an `@rkppl` observation does")
    name in t.observed && once && _refuse("`$source`: `$name` is observed twice")
    name in t.observed || push!(t.observed, name)
    return t
end

function _declare!(t::WrenTranslation, d::Declaration)
    if d.observed && haskey(t.parameters, d.name)
        return _fold!(t, d)
    elseif d.observed
        _observe!(t, d.name, d.source)
        push!(t.statements, d)
    else
        haskey(t.parameters, d.name) && _refuse("`$(d.source)`: `$(d.name)` is sampled twice")
        d = Declaration(d.name, d.axes, _latent_law(d.law), d.observed, d.source, d.shared)
        push!(t.statements, d)
        t.parameters[d.name] = lastindex(t.statements)
        delete!(t.scalars, d.name)
        d.axes === nothing && _is_univariate(_expr(d.source.rhs), t.mod) && push!(t.scalars, d.name)
    end
    return t
end

function _define!(t::WrenTranslation, target, value, source)
    if Meta.isexpr(target, :tuple) && all(n -> n isa Symbol, target.args)
        # `N, D = size(X)`: each extent is a number.
        numbers = Meta.isexpr(value, :call, 2) && value.args[1] === :size
        for name in target.args
            delete!(t.scalars, name)
            numbers && push!(t.scalars, name)
        end
        push!(t.statements, Definition(target, value))
        return t
    end
    target isa Symbol || _refuse("`$source`: only `name = value` and `a, b = value` " *
        "assign at the top level of an `@rkppl` program")
    delete!(t.scalars, target)
    _is_scalar(value, t.scalars) && push!(t.scalars, target)
    push!(t.statements, Definition(target, value))
    return t
end

_whole_name(lhs, stmt) = lhs isa Symbol ? lhs : _refuse("`$stmt`: the left-hand side must " *
    "be a name here; `name[i] ~ …` is translated inside a loop, a field never")

# ── Statements ─────────────────────────────────────────────────────────────

_translate!(t::WrenTranslation, stmt::LineNumberNode) = push!(t.statements, stmt)

# The axis of a declared array drawn from `independent(D.(args...))`: that
# of the first argument whose extent the program can state.
function _product_axis(t::WrenTranslation, args, stmt)
    for a in args
        _is_vector(t, a) && !haskey(t.parameters, a) && return Expr(:call, :axes, a, 1)
        if a isa Symbol && haskey(t.parameters, a)
            declaration = t.statements[t.parameters[a]]
            declaration isa Declaration && declaration.axes !== nothing &&
                length(declaration.axes) == 1 && return only(declaration.axes)
        end
    end
    _refuse("`$stmt`: no argument of the distributions is a data vector or a declared " *
        "array, and an `@rkppl` program sizes a declared array from one")
end

# `independent(D.(args...))` and `iid(D(args...), size)` as a law and the
# axes of the array they draw; `nothing` for any other right-hand side.
function _product(t::WrenTranslation, rhs, stmt)
    Meta.isexpr(rhs, :call) || return nothing
    f = _resolve(t.mod, rhs.args[1])
    if f === WrenCore.independent && length(rhs.args) == 2 && _is_dotted_call(rhs.args[2])
        constructor, args = rhs.args[2].args[1], rhs.args[2].args[2].args
        inner = Expr(:call, constructor, args...)
        _is_univariate(inner, t.mod) || _refuse("`$stmt`: `independent` over " *
            "distributions of arrays is not translated")
        return (_rkppl_law(inner, t.mod, stmt), () -> Any[_product_axis(t, args, stmt)], false)
    elseif f === WrenCore.iid && length(rhs.args) == 3
        _is_univariate(rhs.args[2], t.mod) || _refuse("`$stmt`: `iid` over a distribution " *
            "of arrays is not translated")
        return (_rkppl_law(rhs.args[2], t.mod, stmt), () -> _size_axes(t, rhs.args[3]), true)
    end
    return nothing
end

function _translate!(t::WrenTranslation, stmt::Union{Sample,Observe})
    name = _whole_name(stmt.lhs, stmt)
    rhs = _expr(stmt.rhs)
    observed = _is_observed(t, name, stmt)
    product = _product(t, rhs, stmt)
    if product !== nothing
        law, axes, shared = product
        return _declare!(t, Declaration(name, observed ? Any[] : axes(), law, observed, stmt, shared))
    end
    _declare!(t, Declaration(name, nothing, _rkppl_law(rhs, t.mod, stmt), observed, stmt))
end

function _translate!(t::WrenTranslation, stmt::IID)
    tilde = stmt.tilde
    name = _whole_name(tilde.lhs, stmt)
    rhs = _expr(tilde.rhs)
    law = _rkppl_law(rhs, t.mod, stmt)
    _is_univariate(rhs, t.mod) || _refuse("`$stmt`: `@iid` over a distribution of " *
        "arrays is not translated")
    if _is_observed(t, name, tilde)
        return _declare!(t, Declaration(name, Any[], law, true, tilde, true))
    end
    stmt.size === nothing && _refuse("`$stmt`: the array takes its size from the argument " *
        "`$name`, which this statement makes a parameter. An `@rkppl` program sizes a " *
        "declared array from data: write `size=` from another argument")
    _declare!(t, Declaration(name, _size_axes(t, _expr(stmt.size)), law, false, tilde, true))
end

function _translate!(t::WrenTranslation, stmt::TrackedQuantity)
    value = _expr(stmt.expr)
    value === stmt.name && return t
    _define!(t, stmt.name, value, stmt)
end

function _translate!(t::WrenTranslation, stmt::ReturnStatement)
    # `return nothing` holds the name `nothing`, a bare `return` the value.
    stmt.expr === nothing || stmt.expr === :nothing || _refuse(
        "`$stmt`: an `@rkppl` program has no return value. " *
        "Return `nothing`, and name a value of interest with `@track name = value`")
    t.finished = true
    return t
end

_translate!(t::WrenTranslation, stmt::AddLogLikelihood) =
    push!(t.statements, LikelihoodTerm(_expr(stmt.expr)))

_translate!(t::WrenTranslation, stmt::Batch) =
    _loop!(t, stmt.loop_idx, _expr(stmt.loop_iters), stmt.body, stmt)

function _translate!(t::WrenTranslation, stmt::OtherStatement)
    # A literal or a bare name computes nothing the density reads.
    stmt.expr isa Expr || return t
    _refuse("`$stmt`: this statement has no `@rkppl` counterpart")
end

function _translate!(t::WrenTranslation, stmt::WrenExpr)
    if stmt.head === :(=) && length(stmt.args) == 2
        return _define!(t, _expr(stmt.args[1]), _expr(stmt.args[2]), stmt)
    elseif stmt.head === :block
        for inner in stmt.args
            t.finished && break
            _translate!(t, inner)
        end
        return t
    elseif stmt.head === :for && length(stmt.args) == 2
        spec = stmt.args[1]
        spec isa WrenExpr && spec.head === :(=) && spec.args[1] isa Symbol || _refuse(
            "`$stmt`: only `for index in range` loops are translated")
        return _loop!(t, spec.args[1], _expr(spec.args[2]), stmt.args[2], stmt)
    end
    stmt.head in (:if, :while, :try) && _refuse("`$stmt`: an `@rkppl` program has no " *
        "`$(stmt.head)` at the top level; its statements all hold")
    _refuse("`$stmt`: this statement has no `@rkppl` counterpart")
end

# ── Loops ──────────────────────────────────────────────────────────────────

_cell_statements(body::WrenExpr) = body.head === :block ? body.args : Any[body]
_cell_statements(body) = Any[body]

# The array a loop cell samples or observes: `name` of `name[index] ~ …`.
function _cell_name(stmt::Union{Sample,Observe}, index::Symbol)
    lhs = stmt.lhs
    Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol && lhs.args[2] === index ||
        _refuse("`$stmt`: a loop over `$index` samples or observes `name[$index]`")
    return lhs.args[1]
end

# `if !ismissing(name[index]) … end` around the one observation of
# `name[index]`: that observation, its array's missing entries skipped.
# Anything else stays a cell, which no loop translates.
function _present_only!(t::WrenTranslation, cell, index::Symbol)
    cell isa WrenExpr && cell.head === :if && length(cell.args) == 2 || return cell
    observed = Any[c for c in _cell_statements(cell.args[2]) if !(c isa LineNumberNode)]
    length(observed) == 1 && only(observed) isa Union{Sample,Observe} || return cell
    observation = only(observed)
    name = _cell_name(observation, index)
    _expr(cell.args[1]) == :(!(ismissing($name[$index]))) || return cell
    _is_observed(t, name, observation) || _refuse("`$cell`: `$name` is not observed, " *
        "and a parameter has no missing entries to skip")
    push!(t.skipped, name)
    return observation
end

function _loop!(t::WrenTranslation, index::Symbol, range, body, source)
    cells = Any[_present_only!(t, c, index) for c in _cell_statements(body)
        if !(c isa LineNumberNode)]
    for cell in cells
        cell isa Union{Sample,Observe} || continue
        name = _cell_name(cell, index)
        _is_observed(t, name, cell) || !_reads(range, name) || _refuse(
            "`$source`: the loop takes its range from the argument `$name`, which it makes " *
            "a parameter. An `@rkppl` program sizes a declared array from data: loop over " *
            "a range computed from another argument")
    end
    dotted = t.loops === :broadcast ? _dotted(t, index, range, cells) : nothing
    if dotted !== nothing
        foreach(d -> _declare!(t, d), dotted)
        return t
    end
    return _plate!(t, index, range, cells, source)
end

# The loop as dotted statements, or `nothing` when a cell is not elementwise.
function _dotted(t::WrenTranslation, index::Symbol, range, cells)
    declarations = Declaration[]
    for cell in cells
        cell isa Union{Sample,Observe} || return nothing
        name = _cell_name(cell, index)
        rhs = _expr(cell.rhs)
        _is_univariate(rhs, t.mod) || return nothing
        law = _rkppl_law(rhs, t.mod, cell)
        args = Any[]
        # An argument the index does not reach is shared by every element.
        # For a distribution of numbers it is a number; a law over a whole
        # vector shares that vector, and has no dotted form over a slice
        # per element.
        varies = false
        for a in law.args
            whole = _whole(a, index, t.scalars)
            whole === nothing && return nothing
            varies |= last(whole)
            push!(args, first(whole))
        end
        varies && _takes_vectors(law) && return nothing
        law = Law(law.head, args, law.wrapper, law.bounds)
        observed = _is_observed(t, name, cell)
        if observed || haskey(t.parameters, name)
            _covers(t, range, name) || return nothing
            push!(declarations, Declaration(name, Any[], law, observed, cell, !varies))
        else
            axis = _range_axis(t, range)
            axis === nothing && return nothing
            push!(declarations, Declaration(name, Any[axis], law, false, cell, !varies))
        end
    end
    return declarations
end

function _plate_cell!(t::WrenTranslation, body::Vector{Any}, cell, index::Symbol)
    if cell isa Union{Sample,Observe}
        name = _cell_name(cell, index)
        law = _rkppl_law(_expr(cell.rhs), t.mod, cell)
        if _is_observed(t, name, cell)
            haskey(t.parameters, name) && _refuse("`$cell`: `$name` is a parameter, and " *
                "an `@rkppl` program states one density per parameter")
            _observe!(t, name, cell; once = false)
        else
            haskey(t.parameters, name) && _refuse("`$cell`: `$name` is sampled twice")
            law = _latent_law(law)
            # The plate itself is pushed next.
            t.parameters[name] = lastindex(t.statements) + 1
            delete!(t.scalars, name)
        end
        push!(body, Expr(:call, :~, Expr(:ref, name, index), _law_expr(law)))
    elseif cell isa WrenExpr && cell.head === :(=) && length(cell.args) == 2
        push!(body, _expr(cell))
    elseif cell isa WrenExpr && cell.head === :for || cell isa Batch
        _refuse("`$cell`: a loop inside a loop is not translated")
    else
        _refuse("`$cell`: this loop statement has no `@rkppl` counterpart")
    end
    return body
end

function _plate!(t::WrenTranslation, index::Symbol, range, cells, source)
    body = Any[]
    foreach(cell -> _plate_cell!(t, body, cell, index), cells)
    push!(t.statements, Plate(index, range, body))
    return t
end

# ── The program ────────────────────────────────────────────────────────────

function _translation(model::WrenCore.Model; loops::Symbol = :broadcast)
    loops in (:broadcast, :plate) || throw(ArgumentError(
        "loops must be :broadcast or :plate, got $(repr(loops))"))
    conditioned = model.conditioned
    values = merge(model.args, conditioned)
    scalars = Set{Symbol}(k for (k, v) in pairs(values) if v isa Number)
    t = WrenTranslation(model.mod, values, conditioned, loops, Any[], Dict{Symbol,Int}(),
        scalars, Symbol[], Set{Symbol}(), false)
    for stmt in model.stmts
        t.finished && break
        _translate!(t, stmt)
    end
    return t
end

_statement(stmt::LineNumberNode) = stmt
_statement(stmt::Definition) = Expr(:(=), stmt.target, stmt.value)
function _statement(d::Declaration)
    d.axes === nothing && return Expr(:call, :~, d.name, _law_expr(d.law))
    lhs = isempty(d.axes) ? d.name : Expr(:ref, d.name, d.axes...)
    # `@iid` constructs one shared law, for declarations and observations
    # alike. A per-element constructor retains its own broadcasting boundary.
    dotted = !d.shared
    return Expr(:call, :.~, lhs, _law_expr(d.law; dotted))
end
_statement(p::Plate) = _macrocall(Symbol("@plate"),
    Expr(:for, Expr(:(=), p.index, p.range), Expr(:block, p.body...)))

# The program, and the names its likelihood terms take.
function _block(t::WrenTranslation)
    # Include later declarations and all expression reads before choosing a
    # name. Repeated translations are stable and cannot capture an authored
    # input, definition or parameter with the same spelling.
    taken = Set{Symbol}(keys(t.values))
    terms = Symbol[]
    for s in t.statements
        s === nothing && continue
        _mentioned!(taken, s isa LikelihoodTerm ? s.value : _statement(s))
    end
    statements = Any[]
    index = 0
    for s in t.statements
        s === nothing && continue
        if s isa LikelihoodTerm
            index += 1
            name = Symbol(:_wren_loglikelihood_, index)
            while name in taken
                index += 1
                name = Symbol(:_wren_loglikelihood_, index)
            end
            push!(taken, name)
            push!(terms, name)
            push!(statements, Expr(:(=), name, s.value))
            push!(statements, Expr(:call, :~, name,
                Expr(:call, GlobalRef(ReactiveKernelsPPL, :LogDensity),
                    GlobalRef(Base, :identity))))
        else
            push!(statements, _statement(s))
        end
    end
    return Expr(:block, statements...), terms
end

function _mentioned!(names::Set{Symbol}, ex)
    ex isa Symbol && push!(names, ex)
    ex isa Expr && foreach(a -> _mentioned!(names, a), ex.args)
    return names
end

function rkppl_source(model::WrenCore.Model; kwargs...)
    return _readable(first(_block(_translation(model; kwargs...))))
end

function from_wren(model::WrenCore.Model; kwargs...)
    t = _translation(model; kwargs...)
    block, terms = _block(t)
    mentioned = _mentioned!(Set{Symbol}(), block)
    inputs = (; (k => v for (k, v) in pairs(t.values)
        if k in mentioned && !haskey(t.parameters, k) && k ∉ t.observed)...)
    observations = (; (k => t.values[k] for k in t.observed)...)
    # The translations of one `@wren` definition share one owner per loop
    # spelling and set of conditioned names, so a fresh translation reuses the
    # preparation an earlier one made, also for other data (`_shared_owner`).
    # Every model of the definition, conditioned or not, carries the
    # definition's statement vector: an `@rkppl` model, too, keeps one owner
    # for all its bindings. The owner builds afresh for a model that generates
    # another program (`_model_build_spec`).
    owner = ReactiveKernelsPPL._shared_owner(model.stmts,
        (t.loops, Tuple(sort!(collect(keys(model.conditioned))))))
    binding = ReactiveKernelsPPL._model_with_owner(block, t.mod, owner)(; inputs...)
    bound = isempty(observations) ? binding : binding | observations
    isempty(terms) && return bound
    # `@addloglikelihood` adds to Wren's likelihood. A term reading a
    # parameter is a density factor on its value, which `@rkppl` counts in
    # `prior` unless conditioned; a term of data alone is an observation
    # already. Condition the factors, so each term is counted in
    # `likelihood` and `:pointwise`, as in Wren.
    plan = ReactiveKernelsPPL._bound_plan(bound)
    factors = [name for name in terms if any(f -> f.name === name, plan.factors)]
    return isempty(factors) ? bound : ReactiveKernelsPPL._condition(plan; factors)
end
