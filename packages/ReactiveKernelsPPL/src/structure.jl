# A model's structure read-out (`jax_source(built, plan; structure = true)`,
# todo `0okub65`, decision `103ymqi`): per observed statement its family, the
# value feeding each distribution parameter (its role) and, for each parameter
# array that value depends on, which elements each observation reads.
#
# The read-out is an abstract evaluation of the plan's definitions: each value
# is either data (an expression over bound data and literals) or a sum of read
# terms, one per parameter array it depends on. A term records how the value's
# entries read the array:
#
#   - `:index`    entry i reads element `index[i]` with weight `weight[i]`;
#   - `:shared`   entry i reads every element j with weight `rows[i] * columns[j]`;
#   - `:matrix`   entry i reads element j with weight `matrix[i, j]`;
#   - `:everything` the value's dependence on the array was not followed.
#
# Indices, weights, rows, columns and matrices are data expressions, so the
# tables are data-only definitions of the program: `prepare_data` computes them
# from the bound data, and one module serves every binding. A weight that reads
# parameters is not data; the term then keeps its index and records the
# parameters the weight reads. Whether a value is linear in a parameter is
# tracked separately: a value is linear in `p` when no operation it went
# through is nonlinear in `p`.

# A data expression with its rank: 0 a number, otherwise the number of
# dimensions of an array (1 a vector, 2 a matrix), and -1 when it is neither
# or not known. The rank is that of the value the binding has for the
# expression (`_sr_expr_rank`): part of the value's type, so the same for
# every binding of the program.
struct _SRData
    expr::Any
    rank::Int
end

struct _SRTerm
    array::Symbol
    form::Symbol
    index::Any        # :index: :identity, an Int, or an _SRData
    weight::Union{Nothing,_SRData}
    rows::Union{Nothing,_SRData}
    columns::Union{Nothing,_SRData}
    matrix::Union{Nothing,_SRData}
    weight_reads::Vector{Symbol}
end

_sr_term(array, form; index = nothing, weight = nothing, rows = nothing,
         columns = nothing, matrix = nothing, weight_reads = Symbol[]) =
    _SRTerm(array, form, index, weight, rows, columns, matrix, sort!(unique(weight_reads)))

# `data` is the value's expression when it reads no parameter; `rank` its rank.
# `unknown` marks a value that reads no parameter but has no data expression
# (`length` of a computed value): it scales weights to `nothing`.
struct _SRValue
    data::Union{Nothing,_SRData}
    rank::Int
    terms::Vector{_SRTerm}
    reads::Set{Symbol}
    nonlinear::Set{Symbol}
    unknown::Bool
end

_sr_data(expr, rank) = _SRValue(_SRData(expr, rank), rank, _SRTerm[], Set{Symbol}(), Set{Symbol}(), false)
_sr_unknown(rank = -1) = _SRValue(nothing, rank, _SRTerm[], Set{Symbol}(), Set{Symbol}(), true)
_sr_isdata(v::_SRValue) = v.data !== nothing
_sr_constant(v::_SRValue) = isempty(v.reads)

const _SR_ONE = _SRData(1.0, 0)

# Weight arithmetic on data expressions; `nothing` stays `nothing`.
_sr_mul(::Nothing, ::Union{Nothing,_SRData}) = nothing
_sr_mul(::_SRData, ::Nothing) = nothing
function _sr_mul(a::_SRData, b::_SRData)
    a.expr == 1.0 && return b
    b.expr == 1.0 && return a
    _SRData(:($(a.expr) .* $(b.expr)), max(a.rank, b.rank) < 0 ? -1 : max(a.rank, b.rank))
end
_sr_neg(::Nothing) = nothing
_sr_neg(a::_SRData) = _SRData(:(.-($(a.expr))), a.rank)
_sr_gather(::Nothing, idx) = nothing
_sr_gather(a::_SRData, idx::_SRData) = a.rank == 0 ? a : _SRData(:($(a.expr)[$(idx.expr)]), idx.rank)
_sr_gather(a::_SRData, k::Int) = a.rank == 0 ? a : _SRData(:($(a.expr)[$k]), 0)

# Whether the data value `d` meets a value along that value's own axis: one
# number, or one per entry.
_sr_along(d::_SRData) = d.rank == 0 || d.rank == 1

# The terms of a value whose entries no longer correspond to those of the
# value the terms described (a broadcast against a matrix, or against data
# whose rank is not known): each array is still read, without its entries.
function _sr_unshaped(terms; reads = Symbol[])
    map(terms) do t
        t.form === :shared ? _sr_term(t.array, :shared; columns = t.columns,
                                      weight_reads = [t.weight_reads; reads]) :
            _sr_term(t.array, :everything)
    end
end

# The terms of `v` scaled by the data value `d` on `v`'s axis.
function _sr_scale_terms(terms, d::Union{Nothing,_SRData}; reads = Symbol[])
    d === nothing || _sr_along(d) || return _sr_unshaped(terms; reads)
    map(terms) do t
        if t.form === :index
            _sr_term(t.array, :index; index = t.index, weight = _sr_mul(t.weight, d),
                     weight_reads = [t.weight_reads; reads])
        elseif t.form === :shared
            _sr_term(t.array, :shared; rows = _sr_mul(t.rows, d), columns = t.columns,
                     weight_reads = [t.weight_reads; reads])
        elseif t.form === :matrix
            _sr_term(t.array, :matrix; matrix = t.matrix,
                     weight = d === nothing ? nothing : (t.weight === nothing ? d : _sr_mul(t.weight, d)),
                     weight_reads = [t.weight_reads; reads])
        else
            t
        end
    end
end
_sr_drop_weights(terms, reads) = _sr_scale_terms(terms, nothing; reads)

function _sr_param_value(v::_SRValue)
    _sr_isdata(v) && return _SRValue(nothing, v.rank, _SRTerm[], Set{Symbol}(), Set{Symbol}(), false)
    v
end

_sr_rank(a::Int, b::Int) = (a < 0 || b < 0) ? -1 : max(a, b)

function _sr_add(a::_SRValue, b::_SRValue; op = :.+)
    _sr_isdata(a) && _sr_isdata(b) &&
        return _sr_data(Expr(:call, op, a.data.expr, b.data.expr), _sr_rank(a.rank, b.rank))
    # Data that is neither a number nor one value per entry broadcasts the
    # other operand's entries to another shape.
    ta = _sr_isdata(b) && !_sr_along(b.data) ? _sr_unshaped(a.terms) : a.terms
    tb = _sr_isdata(a) && !_sr_along(a.data) ? _sr_unshaped(b.terms) : b.terms
    _SRValue(nothing, _sr_rank(a.rank, b.rank), [ta; tb], a.reads ∪ b.reads,
             a.nonlinear ∪ b.nonlinear, false)
end

function _sr_negate(a::_SRValue)
    _sr_isdata(a) && return _sr_data(:(.-($(a.data.expr))), a.rank)
    terms = map(a.terms) do t
        t.form === :index ? _sr_term(t.array, :index; index = t.index, weight = _sr_neg(t.weight),
                                     weight_reads = t.weight_reads) :
        t.form === :shared ? _sr_term(t.array, :shared; rows = _sr_neg(t.rows), columns = t.columns,
                                      weight_reads = t.weight_reads) :
        t.form === :matrix ? _sr_term(t.array, :matrix; matrix = t.matrix,
            weight = t.weight === nothing ? _SRData(-1.0, 0) : _sr_neg(t.weight),
            weight_reads = t.weight_reads) : t
    end
    _SRValue(nothing, a.rank, terms, a.reads, a.nonlinear, a.unknown)
end

function _sr_product(a::_SRValue, b::_SRValue; op = :.*)
    _sr_isdata(a) && _sr_isdata(b) &&
        return _sr_data(Expr(:call, op, a.data.expr, b.data.expr), _sr_rank(a.rank, b.rank))
    rank = _sr_rank(a.rank, b.rank)
    if _sr_constant(a)
        return _SRValue(nothing, rank, _sr_scale_terms(b.terms, a.data), b.reads, b.nonlinear, false)
    elseif _sr_constant(b)
        return _SRValue(nothing, rank, _sr_scale_terms(a.terms, b.data), a.reads, a.nonlinear, false)
    end
    terms = [_sr_drop_weights(a.terms, collect(b.reads)); _sr_drop_weights(b.terms, collect(a.reads))]
    _SRValue(nothing, rank, terms, a.reads ∪ b.reads,
             a.nonlinear ∪ b.nonlinear ∪ intersect(a.reads, b.reads), false)
end

function _sr_quotient(a::_SRValue, b::_SRValue; op = :./)
    _sr_isdata(a) && _sr_isdata(b) &&
        return _sr_data(Expr(:call, op, a.data.expr, b.data.expr), _sr_rank(a.rank, b.rank))
    rank = _sr_rank(a.rank, b.rank)
    if _sr_constant(b)
        d = b.data === nothing ? nothing : _SRData(:(1.0 ./ $(b.data.expr)), b.rank)
        return _SRValue(nothing, rank, _sr_scale_terms(a.terms, d), a.reads, a.nonlinear, false)
    end
    nb = _sr_nonlinear(b)
    terms = [_sr_drop_weights(a.terms, collect(b.reads)); _sr_drop_weights(nb.terms, collect(a.reads))]
    _SRValue(nothing, rank, terms, a.reads ∪ b.reads, a.nonlinear ∪ nb.nonlinear, false)
end

# A nonlinear function of `v`: every term keeps where it reads, without weights.
function _sr_nonlinear(v::_SRValue; rank = v.rank)
    _sr_constant(v) && return v.data === nothing ? _sr_unknown(rank) : v
    _SRValue(nothing, rank, _sr_drop_weights(v.terms, Symbol[]), v.reads, copy(v.reads), false)
end

# A value that reads `reads` in a way this analysis does not follow.
function _sr_opaque(reads, scalars::Set{Symbol}; rank = -1)
    terms = [p in scalars ? _sr_term(p, :shared) : _sr_term(p, :everything) for p in sort!(collect(reads))]
    _SRValue(nothing, rank, terms, Set{Symbol}(reads), Set{Symbol}(reads), false)
end

function _sr_gather_value(v::_SRValue, idx)
    k = idx isa Int ? idx : nothing
    if _sr_isdata(v)
        # What an index reads from data not known to be an array (a tuple of
        # values) has no rank here: the binding's value gives it (`_sr_expr`).
        read = k === nothing ? :($(v.data.expr)[$(idx.expr)]) : :($(v.data.expr)[$k])
        return _sr_data(read, v.rank < 0 ? -1 : k === nothing ? idx.rank : 0)
    end
    rank = k === nothing ? idx.rank : 0
    terms = map(v.terms) do t
        if t.form === :index
            index = t.index === :identity ? idx :
                t.index isa Int ? t.index :
                k === nothing ? _SRData(:($(t.index.expr)[$(idx.expr)]), idx.rank) :
                    _SRData(:($(t.index.expr)[$k]), 0)
            _sr_term(t.array, :index; index, weight = _sr_gather(t.weight, idx),
                     weight_reads = t.weight_reads)
        elseif t.form === :shared
            _sr_term(t.array, :shared; rows = _sr_gather(t.rows, idx), columns = t.columns,
                     weight_reads = t.weight_reads)
        elseif t.form === :matrix
            m = k === nothing ? _SRData(:($(t.matrix.expr)[$(idx.expr), :]), 2) :
                _SRData(:($(t.matrix.expr)[$k:$k, :]), 2)
            _sr_term(t.array, :matrix; matrix = m, weight = _sr_gather(t.weight, idx),
                     weight_reads = t.weight_reads)
        else
            t
        end
    end
    _SRValue(nothing, rank, terms, v.reads, v.nonlinear, false)
end

# The sum of a value's entries: a scalar.
function _sr_sum(v::_SRValue)
    _sr_isdata(v) && return _sr_data(:(sum($(v.data.expr))), 0)
    terms = map(v.terms) do t
        if t.form === :index && t.index === :identity
            _sr_term(t.array, :shared; rows = _SR_ONE, columns = t.weight === nothing ? nothing : t.weight,
                     weight_reads = t.weight_reads)
        elseif t.form === :index && t.index isa Int
            _sr_term(t.array, :index; index = t.index,
                     weight = t.weight === nothing || t.weight.rank != 1 ? nothing :
                        _SRData(:(sum($(t.weight.expr))), 0), weight_reads = t.weight_reads)
        elseif t.form === :shared
            _sr_term(t.array, :shared; rows = t.rows === nothing || t.rows.rank != 1 ? nothing :
                        _SRData(:(sum($(t.rows.expr))), 0), columns = t.columns,
                     weight_reads = t.weight_reads)
        elseif t.form === :everything
            t
        else
            # A sum over an index or matrix read reads what they read, as one
            # shared read of the array.
            _sr_term(t.array, :shared; weight_reads = t.weight_reads)
        end
    end
    _SRValue(nothing, 0, terms, v.reads, v.nonlinear, false)
end

# `X * b` with a data matrix `X` and a vector `b`. An element of `b` that is
# element j of an array times the data weight `w[j]` reads that array through
# column j of `X` times `w[j]`: the matrix `X .* transpose(w)`. A matrix
# term's own `weight` scales its rows (`_sr_scale_terms`), so it starts at one.
function _sr_matvec(x::_SRData, b::_SRValue, entries)
    terms = map(b.terms) do t
        if t.form === :index && t.index === :identity && length(entries[t.array].dims) == 1
            w = t.weight
            w === nothing ? _sr_term(t.array, :matrix; matrix = x, weight_reads = t.weight_reads) :
            w.rank == 0 ? _sr_term(t.array, :matrix; matrix = x, weight = w,
                                   weight_reads = t.weight_reads) :
                _sr_term(t.array, :matrix; weight = _SR_ONE, weight_reads = t.weight_reads,
                         matrix = _SRData(:($(x.expr) .* transpose($(w.expr))), 2))
        elseif t.form === :shared
            # A read of every element stays one: each row of the product reads it.
            _sr_term(t.array, :shared; weight_reads = t.weight_reads)
        else
            _sr_term(t.array, :everything)
        end
    end
    _SRValue(nothing, 1, terms, b.reads, b.nonlinear, false)
end

# The analysis context of one binding.
struct _SRContext
    plan::StructuralPlan
    layout::LayoutTable
    exprs::Dict{Symbol,Any}
    predictors::Dict{Symbol,PredictorSpec}
    entries::Dict{Symbol,Any}
    scalars::Set{Symbol}
    deps::Dict{Symbol,Set{Symbol}}
    memo::Dict{Symbol,_SRValue}
    visited::Vector{Symbol}
    active::Set{Symbol}
    names::Set{Symbol}          # every name the plan defines
    lookup::Any                 # the binding's value of a data definition
    calls::Dict{Any,Any}        # its evaluated module calls
    data_only::Dict{Symbol,Bool}
end

const _SR_ARITH = Dict(:+ => :.+, :.+ => :.+, :- => :.-, :.- => :.-)
const _SR_NONLINEAR = Set([:exp, :log, :sqrt, :inv, :abs, :abs2, :log1p, :expm1, :logistic,
    :logit, :log1pexp, :tanh, :sin, :cos, :^, :.^, :cbrt, :exp2, :exp10, :log2, :log10,
    :invlogit, :softplus, :erf, :erfc, :loggamma, :sigmoid, :max, :min, :clamp])

function _structure_context(built, plan::StructuralPlan, def)
    layout = built.layout
    exprs = Dict{Symbol,Any}(first(_definition_exprs(plan)))
    for (name, node) in plan.named_values
        exprs[name] = node
    end
    predictors = Dict{Symbol,PredictorSpec}(p.name => p for p in plan.predictors)
    entries = Dict{Symbol,Any}()
    scalars = Set{Symbol}()
    for e in layout.entries
        e.kind === :integer && continue
        entries[e.name] = e
        isempty(e.dims) && e.size == 1 && push!(scalars, e.name)
    end
    deps = _structure_dependencies(def, Set(keys(entries)))
    lookup = _definition_lookup(plan, plan.columns, _definition_exprs(plan)...)
    _SRContext(plan, layout, exprs, predictors, entries, scalars, deps,
               Dict{Symbol,_SRValue}(), Symbol[], Set{Symbol}(),
               _all_name_set(plan), lookup, Dict{Any,Any}(), Dict{Symbol,Bool}())
end

# Whether the name `s` is data alone: bound data, or a definition that reads
# only such names, whatever computes it (a call, a kernel function, a plate).
function _sr_data_only(ctx::_SRContext, s::Symbol, active::Set{Symbol} = Set{Symbol}())
    haskey(ctx.data_only, s) && return ctx.data_only[s]
    s in active && return false
    ok = if haskey(ctx.entries, s) || haskey(ctx.predictors, s)
        false
    elseif haskey(ctx.exprs, s)
        push!(active, s)
        r = all(t -> _sr_data_only(ctx, t, active), _expr_value_symbols(ctx.exprs[s]))
        delete!(active, s)
        r
    else
        # A name the plan does not define is bound data; one it defines
        # without a definition is a parameter or a latent.
        !(s in ctx.names)
    end
    isempty(active) && (ctx.data_only[s] = ok)
    ok
end
_sr_data_only(ctx::_SRContext, ex) = all(s -> _sr_data_only(ctx, s), _expr_value_symbols(ex))

_sr_value_rank(v) = v isa Number ? 0 : v isa AbstractArray ? ndims(v) : -1

# The rank of the data expression `ex`: that of the value the binding has for
# it, evaluated as `bind_data` evaluates a data definition (a definition's
# value is kept, so `jax_source` does not compute it again). A value this
# binding cannot compute (it reads an input the binding leaves absent) has no
# known rank, and what reads it is not followed.
function _sr_expr_rank(ctx::_SRContext, ex)
    v = try
        ex isa Symbol && _holds_bound_value(ctx.plan, ctx.plan.columns, ex) ?
            _bound_value(ctx.plan, ctx.plan.columns, ex) :
            _eval_value_expr(ex, ctx.lookup, :structure; calls = ctx.calls,
                             kernels = spec -> _prepared_kernel(ctx.plan, spec))
    catch e
        e isa InterruptException && rethrow()
        return -1
    end
    _sr_value_rank(v)
end

# Per top-level statement of the generated program, the packed latents its
# value reads, through the statements before it.
function _structure_dependencies(def, params::Set{Symbol})
    deps = Dict{Symbol,Set{Symbol}}()
    body = def.args[2]
    for st in body.args
        Meta.isexpr(st, :(=), 2) || continue
        lhs = st.args[1]
        name = Meta.isexpr(lhs, :(::), 2) ? lhs.args[1] : lhs
        name isa Symbol || continue
        reads = Set{Symbol}()
        for s in _expr_symbols(st.args[2])
            s in params && push!(reads, s)
            haskey(deps, s) && union!(reads, deps[s])
        end
        name in params && push!(reads, name)
        deps[name] = reads
    end
    deps
end

function _sr_symbol(ctx::_SRContext, s::Symbol)
    haskey(ctx.memo, s) && return ctx.memo[s]
    s in ctx.active && return _sr_opaque(get(ctx.deps, s, Set{Symbol}()), ctx.scalars)
    v = if haskey(ctx.entries, s)
        e = ctx.entries[s]
        s in ctx.scalars ?
            _SRValue(nothing, 0, [_sr_term(s, :shared; rows = _SR_ONE, columns = _SR_ONE)],
                     Set([s]), Set{Symbol}(), false) :
            _SRValue(nothing, length(e.dims) == 1 ? 1 : -1,
                     [_sr_term(s, :index; index = :identity, weight = _SR_ONE)],
                     Set([s]), Set{Symbol}(), false)
    elseif haskey(ctx.plan.columns, s) && !haskey(ctx.exprs, s)
        col = ctx.plan.columns[s]
        _sr_data(s, col isa AbstractArray ? ndims(col) : 0)
    elseif _sr_data_only(ctx, s)
        # A data-only definition is a data value of the program, whatever
        # computes it: `X = hcat(ones(length(g)), x)` is the matrix it binds.
        _sr_data(s, _sr_expr_rank(ctx, s))
    else
        push!(ctx.active, s)
        r = if haskey(ctx.predictors, s)
            _sr_predictor(ctx, ctx.predictors[s])
        elseif haskey(ctx.exprs, s)
            _sr_expr(ctx, ctx.exprs[s])
        else
            _sr_opaque(get(ctx.deps, s, Set{Symbol}()), ctx.scalars)
        end
        delete!(ctx.active, s)
        push!(ctx.visited, s)
        # A data value keeps its own name: it is a value of the program.
        _sr_isdata(r) ? _sr_data(s, r.rank) : r
    end
    ctx.memo[s] = v
end

# Julia's `a * b`. A number scales the other operand, and a data matrix times
# a vector is `_sr_matvec`: the vector is known to be one, or is a computed
# value these rules track no rank for. Any other product (of a matrix value,
# or with data whose rank is not known) is not followed: reading it as an
# elementwise product would state reads the program does not make.
function _sr_matmul(ctx::_SRContext, a::_SRValue, b::_SRValue)
    if _sr_isdata(a) && _sr_isdata(b)
        ex = :($(a.data.expr) * $(b.data.expr))
        return _sr_data(ex, _sr_expr_rank(ctx, ex))
    end
    (a.rank == 0 || b.rank == 0) && return _sr_product(a, b)
    _sr_isdata(a) && a.rank == 2 && !_sr_isdata(b) && (b.rank == 1 || b.rank < 0) &&
        return _sr_matvec(a.data, b, ctx.entries)
    _sr_opaque(a.reads ∪ b.reads, ctx.scalars)
end

_sr_scale_value(v::_SRValue, d::_SRData) = _SRValue(nothing, v.rank, _sr_scale_terms(v.terms, d),
                                                    v.reads, v.nonlinear, false)

function _sr_predictor(ctx::_SRContext, pred::PredictorSpec)
    acc = _sr_data(0.0, 0)
    for t in pred.terms
        sign = get(t.options, :sign, 1) == -1 ? -1 : 1
        v = if t.kind === InterceptTerm && hasproperty(t.options, :parameter)
            _sr_symbol(ctx, t.options.parameter)
        elseif t.kind === ContinuousTerm && hasproperty(t.options, :parameter) && length(t.columns) == 1
            _sr_product(_sr_symbol(ctx, only(t.columns)), _sr_symbol(ctx, t.options.parameter))
        elseif t.kind in (OffsetTerm, LatentTerm) && length(t.columns) == 1
            _sr_symbol(ctx, only(t.columns))
        elseif t.kind === ComposedTerm
            _sr_expr(ctx, _composed_expr(ctx.plan, pred, t))
        else
            # Factor, matrix and scan terms, and blocks without a declared
            # parameter: what the predictor reads, not followed.
            nothing
        end
        if v === nothing
            return _sr_opaque(get(ctx.deps, pred.name, Set{Symbol}()), ctx.scalars)
        end
        acc = _sr_add(acc, sign == -1 ? _sr_negate(v) : v)
    end
    acc
end

_sr_literal(x) = x isa Real && !(x isa Bool)

function _sr_expr(ctx::_SRContext, ex)
    v = _sr_follow(ctx, ex)
    # A data value the rules below give no rank has its binding's.
    ex isa Expr && _sr_isdata(v) && v.rank < 0 ?
        _sr_data(v.data.expr, _sr_expr_rank(ctx, ex)) : v
end

function _sr_follow(ctx::_SRContext, ex)
    ex isa Symbol && return _sr_symbol(ctx, ex)
    _sr_literal(ex) && return _sr_data(ex, 0)
    ex isa QuoteNode && return _sr_data(ex, -1)
    ex isa Expr || return _sr_opaque(Set{Symbol}(), ctx.scalars)
    reads() = reduce(union, (get(ctx.deps, s, Set{Symbol}()) ∪ (haskey(ctx.entries, s) ? Set([s]) : Set{Symbol}())
                             for s in _expr_symbols(ex)); init = Set{Symbol}())
    # An expression these rules do not follow is still data when it reads
    # data alone.
    opaque() = _sr_data_only(ctx, ex) ? _sr_data(ex, -1) : _sr_opaque(reads(), ctx.scalars)
    if ex.head === :call
        f = ex.args[1]
        args = ex.args[2:end]
        f isa GlobalRef && f.name === :_bound_value && return _sr_data(ex, -1)
        fname = f isa GlobalRef ? f.name : f
        fname isa Symbol || return opaque()
        if haskey(_SR_ARITH, fname)
            op = _SR_ARITH[fname]
            vals = [_sr_expr(ctx, a) for a in args]
            length(vals) == 1 && return op === :.- ? _sr_negate(vals[1]) : vals[1]
            acc = vals[1]
            for v in vals[2:end]
                acc = op === :.- ? _sr_add(acc, _sr_negate(v)) : _sr_add(acc, v)
            end
            return acc
        elseif fname in (:*, :.*)
            vals = [_sr_expr(ctx, a) for a in args]
            # A product of data is the data value the program computes.
            fname === :* && all(_sr_isdata, vals) && return _sr_data(ex, -1)
            acc = vals[1]
            for v in vals[2:end]
                acc = fname === :* ? _sr_matmul(ctx, acc, v) : _sr_product(acc, v)
            end
            return acc
        elseif fname in (:/, :./) && length(args) == 2
            return _sr_quotient(_sr_expr(ctx, args[1]), _sr_expr(ctx, args[2]))
        elseif fname === :sum && length(args) == 1
            return _sr_sum(_sr_expr(ctx, args[1]))
        elseif fname === :mean && length(args) == 1
            v = _sr_expr(ctx, args[1])
            _sr_isdata(v) && return _sr_data(ex, 0)
            n = _sr_length(ctx, args[1])
            return n === nothing ? _sr_nonlinear(_sr_sum(v); rank = 0) :
                _sr_quotient(_sr_sum(v), _sr_data(n, 0))
        elseif fname === :length && length(args) == 1
            n = _sr_length(ctx, args[1])
            return n === nothing ? _sr_unknown(0) : _sr_data(n, 0)
        elseif fname in _SR_NONLINEAR || fname in (:float, :Float64)
            vals = [_sr_expr(ctx, a) for a in args]
            all(_sr_isdata, vals) && return _sr_data(ex, foldl(_sr_rank, (v.rank for v in vals); init = 0))
            fname in (:float, :Float64) && length(vals) == 1 && return vals[1]
            acc = vals[1]
            for v in vals[2:end]
                acc = _sr_add(acc, v)
            end
            return _sr_nonlinear(acc)
        else
            vals = [_sr_expr(ctx, a) for a in args]
            all(_sr_isdata, vals) && return _sr_data(ex, -1)
            return opaque()
        end
    elseif ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        # `f.(x...)`: an elementwise call.
        f = ex.args[1]
        args = ex.args[2].args
        vals = [_sr_expr(ctx, a) for a in args]
        all(_sr_isdata, vals) && return _sr_data(ex, foldl(_sr_rank, (v.rank for v in vals); init = 0))
        f in (:float, :Float64) && length(vals) == 1 && return vals[1]
        acc = vals[1]
        for v in vals[2:end]
            acc = _sr_add(acc, v)
        end
        return _sr_nonlinear(acc)
    elseif ex.head === :ref && length(ex.args) == 2
        v = _sr_expr(ctx, ex.args[1])
        i = ex.args[2]
        if i isa Integer
            return _sr_gather_value(v, Int(i))
        end
        iv = _sr_expr(ctx, i)
        _sr_isdata(iv) && iv.rank == 1 || return _sr_isdata(v) && _sr_isdata(iv) ?
            _sr_data(ex, -1) : opaque()
        return _sr_gather_value(v, iv.data)
    elseif ex.head === :block
        stmts = filter(a -> !(a isa LineNumberNode), ex.args)
        length(stmts) == 1 && return _sr_expr(ctx, only(stmts))
    end
    return opaque()
end

# The number of elements of `ex`, as a data expression: a packed latent's
# from its packed positions, a data value's `length`.
function _sr_length(ctx::_SRContext, ex)
    if ex isa Symbol && haskey(ctx.entries, ex)
        e = ctx.entries[ex]
        e.positions === nothing && return e.size
        lo, hi = e.positions
        return :($hi - $lo + 1)
    end
    v = _sr_expr(ctx, ex)
    _sr_isdata(v) && return :(length($(v.data.expr)))
    # A computed value of one latent's own axis has that latent's length.
    arrays = unique([t.array for t in v.terms if t.form === :index && t.index === :identity])
    length(arrays) == 1 && return _sr_length(ctx, only(arrays))
    nothing
end

# The read-out of one binding: one record per observed statement.
struct _SRRole
    role::Symbol
    feeds::Symbol            # :parameter, :data, :constant, :computed
    value::Any               # the value's name, a constant, or an expression
    analysis::Union{Nothing,_SRValue}
end

struct _SRStatement
    name::Symbol             # the observed name
    response::Symbol         # its data value
    family::String
    link::String
    roles::Vector{_SRRole}
end

_sr_family_name(f) = (s = string(f); endswith(s, "Fam") ? s[1:end-3] : s)
_sr_link_name(l) = lowercase(replace(string(l), "Link" => ""))

function _structure_role(ctx::_SRContext, role::Symbol, value)
    value === nothing && return nothing
    if _sr_literal(value)
        return _SRRole(role, :constant, value, nothing)
    end
    value isa ScalePredictorRef && (value = value.predictor)
    value isa Symbol || return _SRRole(role, :computed, value, _sr_expr(ctx, value))
    a = _sr_symbol(ctx, value)
    feeds = haskey(ctx.entries, value) ? :parameter : _sr_isdata(a) ? :data : :computed
    _SRRole(role, feeds, value, a)
end

function _structure_statements(ctx::_SRContext)
    out = _SRStatement[]
    for r in ctx.plan.responses
        roles = _SRRole[]
        loc = _structure_role(ctx, :location, r.predictor)
        loc === nothing || push!(roles, loc)
        sc = _structure_role(ctx, :scale, r.scale)
        sc === nothing || push!(roles, sc)
        tr = r.trials isa Int ? _SRRole(:trials, :constant, r.trials, nothing) :
            _structure_role(ctx, :trials, r.trials)
        tr === nothing || push!(roles, tr)
        r.nu === nothing || (nu = _structure_role(ctx, :nu, r.nu); nu === nothing || push!(roles, nu))
        for (k, p) in enumerate(r.extra_predictors)
            x = _structure_role(ctx, Symbol(:predictor_, k + 1), p)
            x === nothing || push!(roles, x)
        end
        push!(out, _SRStatement(_observation_name(ctx.plan, r.response), r.response,
                                _sr_family_name(r.family), _sr_link_name(r.link), roles))
    end
    out
end

# The named values the read-out followed that are linear in some parameter
# (a linear predictor), with those parameters.
function _structure_curves(ctx::_SRContext)
    out = Pair{Symbol,Vector{Symbol}}[]
    for s in ctx.visited
        startswith(String(s), "_") && continue
        v = ctx.memo[s]
        _sr_isdata(v) && continue
        linear = sort!(collect(setdiff(v.reads, v.nonlinear)))
        isempty(linear) || push!(out, s => linear)
    end
    sort!(out; by = first)
end

_sr_reads_name(i::Int, j::Int, field::Symbol) = Symbol(:_rkppl_reads_, i, :_, j, :_, field)

# A data expression with every name the program `model` has no value of
# replaced by its definition (a definition the lowering inlined).
function _sr_portable(ctx::_SRContext, model, ex, seen = Set{Symbol}())
    if ex isa Symbol
        haskey(model.ports, ex) && return ex
        if haskey(ctx.exprs, ex) && !(ex in seen)
            return _sr_portable(ctx, model, ctx.exprs[ex], seen ∪ Set([ex]))
        end
        return ex
    end
    ex isa Expr || return ex
    Expr(ex.head, (_sr_portable(ctx, model, a, seen) for a in ex.args)...)
end

# An expression of the program `model` computing the value named `name`: the
# name itself when the program has it, else its definition, or for a
# predictor the sum of its terms; `nothing` when a term has no such form.
function _sr_value_expr(ctx::_SRContext, model, name::Symbol)
    haskey(model.ports, name) && return name
    if haskey(ctx.predictors, name)
        pred = ctx.predictors[name]
        parts = Any[]
        for t in pred.terms
            x = if t.kind === InterceptTerm && hasproperty(t.options, :parameter)
                t.options.parameter
            elseif t.kind === ContinuousTerm && hasproperty(t.options, :parameter) && length(t.columns) == 1
                :($(only(t.columns)) .* $(t.options.parameter))
            elseif t.kind in (OffsetTerm, LatentTerm) && length(t.columns) == 1
                only(t.columns)
            elseif t.kind === ComposedTerm
                _composed_expr(ctx.plan, pred, t)
            else
                return nothing
            end
            push!(parts, get(t.options, :sign, 1) == -1 ? :(.-($x)) : x)
        end
        isempty(parts) && return 0.0
        return _sr_portable(ctx, model, foldl((a, b) -> :($a .+ $b), parts))
    end
    haskey(ctx.exprs, name) && return _sr_portable(ctx, model, ctx.exprs[name])
    nothing
end

# The tables one term contributes, as `(field => data expression)` pairs over
# the statement's `n` observations, and its constant description.
function _sr_term_tables(ctx, t::_SRTerm, n)
    desc = Pair{String,Any}["form" => String(t.form)]
    tables = Pair{Symbol,Any}[]
    obs(d::_SRData) = :(zeros(length($n)) .+ $(d.expr))
    if t.form === :index
        # The array's own elements, as the program broadcasts them over the
        # observations: one each, or its one element for all of them.
        index = t.index === :identity ?
                :(zeros(Int, length($n)) .+ collect(1:$(_sr_length(ctx, t.array)))) :
            t.index isa Int ? :(zeros(Int, length($n)) .+ $(t.index)) :
            :(zeros(Int, length($n)) .+ $(t.index.expr))
        push!(tables, :index => index)
        t.weight === nothing || push!(tables, :weight => obs(t.weight))
        push!(desc, "weight" => t.weight === nothing ? "none" : "data")
    elseif t.form === :shared
        t.rows === nothing || push!(tables, :rows => obs(t.rows))
        len = _sr_length(ctx, t.array)
        t.columns === nothing || len === nothing ||
            push!(tables, :columns => :(zeros($len) .+ $(t.columns.expr)))
        push!(desc, "rows" => t.rows === nothing ? "none" : "data",
              "columns" => t.columns === nothing || len === nothing ? "none" : "data")
    elseif t.form === :matrix
        m = t.weight === nothing || t.weight.expr == 1.0 ? t.matrix.expr :
            :($(t.weight.expr) .* $(t.matrix.expr))
        push!(tables, :matrix => :(1.0 .* $m))
        push!(desc, "weight" => t.weight === nothing ? "none" : "data")
    end
    isempty(t.weight_reads) || push!(desc, "weight_reads" => String.(t.weight_reads))
    tables, desc
end

"""
The structure read-out of a built program `model` (its kernel spec, charted
or not) for the binding `plan`: the program with the read tables and role
values appended (`spec`), the names `prepare_data` keeps (`tables`), the
`structure_values` WANT, the `STRUCTURE` constant and the layout of
`observation_reads`.
"""
function _structure_readout(built, plan::StructuralPlan, model)
    def = _kernel_expr(plan, built.layout; validated = true)
    ctx = _structure_context(built, plan, def)
    statements = _structure_statements(ctx)
    curves = _structure_curves(ctx)
    port_type(n) = ReactiveKernels.valtype(model.ports[n])
    inputs = Dict{Symbol,Any}()
    stmts = Expr[]
    function define!(name, ex)
        ex = _sr_portable(ctx, model, ex)
        for s in _expr_symbols(ex)
            haskey(model.ports, s) && (inputs[s] = port_type(s))
        end
        push!(stmts, :($name = $ex))
        name
    end
    tables = Symbol[]
    described = Pair{String,Any}[]
    reads = Pair{String,Any}[]
    role_wants = Pair{Symbol,Any}[]
    k = 0
    for (i, s) in enumerate(statements)
        roles_desc = Pair{String,Any}[]
        roles_reads = Pair{String,Any}[]
        role_values = Pair{Symbol,Symbol}[]
        for r in s.roles
            entry = Pair{String,Any}["feeds" => String(r.feeds)]
            if r.feeds === :constant
                push!(entry, "value" => r.value)
            else
                push!(entry, "value" => r.value isa Symbol ? String(r.value) : string(r.value))
                ex = r.value isa Symbol ? _sr_value_expr(ctx, model, r.value) : r.value
                if ex !== nothing
                    name = ex isa Symbol && haskey(model.ports, ex) ? ex :
                        define!(Symbol(:_rkppl_role_, i, :_, r.role), ex)
                    push!(role_values, r.role => name)
                end
            end
            a = r.analysis
            if a !== nothing && !_sr_isdata(a) && !a.unknown
                push!(entry, "reads" => String.(sort!(collect(a.reads))),
                             "linear_in" => String.(sort!(collect(setdiff(a.reads, a.nonlinear)))))
                arrays_desc = Pair{String,Any}[]
                arrays_reads = Pair{String,Any}[]
                for p in sort!(unique([t.array for t in a.terms]))
                    terms_desc = Any[]
                    terms_reads = Any[]
                    for t in a.terms
                        t.array === p || continue
                        k += 1
                        ts, d = _sr_term_tables(ctx, t, s.response)
                        push!(terms_desc, d)
                        fields = Pair{String,Any}["form" => String(t.form)]
                        for (field, ex) in ts
                            push!(tables, define!(_sr_reads_name(i, k, field), ex))
                            push!(fields, String(field) => last(tables))
                        end
                        t.form === :index && t.weight === nothing && push!(fields, "weight" => nothing)
                        push!(terms_reads, fields)
                    end
                    push!(arrays_desc, String(p) => terms_desc)
                    push!(arrays_reads, String(p) => terms_reads)
                end
                push!(entry, "arrays" => arrays_desc)
                isempty(arrays_reads) || push!(roles_reads, String(r.role) => arrays_reads)
            end
            push!(roles_desc, String(r.role) => entry)
        end
        name = String(s.name)
        push!(described, name => Pair{String,Any}["family" => s.family, "link" => s.link,
            "observations" => String(s.response), "roles" => roles_desc])
        push!(reads, name => roles_reads)
        push!(role_wants, s.name => NamedTuple{Tuple(first.(role_values))}(Tuple(last.(role_values))))
    end
    curve_names = [c for c in curves if haskey(model.ports, first(c))]
    constant = Pair{String,Any}["statements" => described,
        "values" => Pair{String,Any}[String(n) => Pair{String,Any}["linear_in" => String.(l)]
                                      for (n, l) in curve_names]]
    want = (statements = NamedTuple{Tuple(first.(role_wants))}(Tuple(last.(role_wants))),
            values = NamedTuple{Tuple(first.(curve_names))}(Tuple(first.(curve_names))))
    spec = if isempty(stmts)
        model
    else
        push!(stmts, :(return $(last(stmts).args[1])))
        args = Any[:($n::$(inputs[n])) for n in sort!(collect(keys(inputs)))]
        fragment = _eval_kernel_def(Expr(:(=), Expr(:call, :_rkppl_structure_fragment, args...),
                                         Expr(:block, stmts...)))
        ReactiveKernels.compose(model, fragment)
    end
    (; spec, tables, want, constant, reads)
end

# `observation_reads(prepared)`: the read tables `prepare_data` returned, in the
# layout `STRUCTURE` describes.
function _jax_with_structure(src::ReactiveKernels.JAXSource, reads)
    py(x::Symbol) = haskey(src.prepared, x) ? "prepared[" * repr(src.prepared[x]) * "]" :
        throw(ContractValidationError("[jax] the structure read-out reads `$x`, which " *
                                      "`prepare_data` does not return"))
    py(x::Nothing) = "None"
    py(x::AbstractString) = repr(x)
    py(x::AbstractVector{<:Pair}) = "{" * join((repr(String(k)) * ": " * py(v) for (k, v) in x), ", ") * "}"
    py(x::AbstractVector) = "[" * join((py(v) for v in x), ", ") * "]"
    text = """


def observation_reads(prepared: dict) -> dict:
    \"\"\"For each observed statement, role and parameter array, which elements each observation
    reads, for the data `prepared` (what `prepare_data` returned). Each array has a list of read
    terms, described in `STRUCTURE`: `index` (observation i reads element `index[i]`, 1-based in the
    array's column-major order, with weight `weight[i]`, `None` when the weight is not data),
    `shared` (observation i reads every element j with weight `rows[i] * columns[j]`), `matrix`
    (observation i reads element j with weight `matrix[i, j]`) and `everything` (the program's
    dependence was not followed: every element may be read).\"\"\"
    return $(py(reads))
"""
    ReactiveKernels.JAXSource(src.text * text,
        [src.functions;
         ReactiveKernels.JAXFunction("observation_reads", ["prepared" => Dict], ["reads" => Dict])],
        src.prepared)
end
