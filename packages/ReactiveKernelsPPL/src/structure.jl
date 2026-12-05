# A model's structure read-out (`jax_source(built, plan; structure = true)`,
# todo `0okub65`, decision `103ymqi`): per observed statement its family, the
# value feeding each distribution parameter (its role) and, for each parameter
# array that value depends on, which elements each observation reads.
#
# Every observed statement is listed: the statements are the fields of the
# generated program's `pointwise` value, and a statement's roles together read
# every parameter its densities depend on in that program. What no described
# role reads is the statement's `other` role, not followed.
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
#
# An index is a position in the array's column-major order. A value computed
# from an array of several axes keeps that array's axes while its entries stay
# in place (`_SRValue.shape`), so a gather with one index per axis
# (`b[g, 2]`) becomes a gather by position (`_sr_position`).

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

# One axis of a value whose shape the declarations give. `extent` is its length
# as the program reads it, a literal or a data expression; `declared` is the
# extent as the model declares it (`J` for the first axis of `z[1:J, 1:K]`).
# Two axes with equal declarations have equal lengths in every binding.
struct _SRAxis
    extent::Any
    declared::Any
end

# `data` is the value's expression when it reads no parameter; `rank` its rank.
# `unknown` marks a value that reads no parameter but has no data expression
# (`length` of a computed value): it scales weights to `nothing`. `shape` is
# the value's axes when the declarations give them: those of a declared array,
# kept by arithmetic that leaves its entries in place (`_sr_broadcast_axes`).
struct _SRValue
    data::Union{Nothing,_SRData}
    rank::Int
    terms::Vector{_SRTerm}
    reads::Set{Symbol}
    nonlinear::Set{Symbol}
    unknown::Bool
    shape::Union{Nothing,Vector{_SRAxis}}
end
_SRValue(data, rank, terms, reads, nonlinear, unknown) =
    _SRValue(data, rank, terms, reads, nonlinear, unknown, nothing)

# `v` with the axes `shape`, which give its rank.
_sr_shaped(v::_SRValue, ::Nothing) = v
_sr_shaped(v::_SRValue, shape::Vector{_SRAxis}) =
    _SRValue(v.data, length(shape), v.terms, v.reads, v.nonlinear, v.unknown, shape)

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
        elseif t.index === :identity
            # Read as a whole (`_sr_scattered`).
            _sr_term(t.array, :everything; index = :identity, weight_reads = [t.weight_reads; reads])
        else
            t
        end
    end
end
_sr_drop_weights(terms, reads) = _sr_scale_terms(terms, nothing; reads)

# The terms of a broadcast whose operands are not shown to line up
# (`_sr_broadcast_axes`): which entry reads which element is not followed, so
# an array reads as `:everything`. Where the entries of an operand read an
# array's elements one each (`:identity`), the result as a whole still reads
# every element, each through some entry. The term keeps that index, and the
# parameters its weight reads, for `_sr_sum`; a gather drops them.
function _sr_scattered(terms)
    map(terms, _sr_unshaped(terms)) do t, u
        t.index === :identity ?
            _sr_term(t.array, :everything; index = :identity, weight_reads = t.weight_reads) : u
    end
end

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
    _SRValue(nothing, a.rank, terms, a.reads, a.nonlinear, a.unknown, a.shape)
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
    _SRValue(nothing, rank, _sr_drop_weights(v.terms, Symbol[]), v.reads, copy(v.reads), false,
             rank == v.rank ? v.shape : nothing)
end

# A value that reads `reads` in a way this analysis does not follow.
function _sr_opaque(reads, scalars::Set{Symbol}; rank = -1)
    terms = [p in scalars ? _sr_term(p, :shared) : _sr_term(p, :everything) for p in sort!(collect(reads))]
    _SRValue(nothing, rank, terms, Set{Symbol}(reads), Set{Symbol}(reads), false)
end

# Whether an `:index` term reads one position for every entry of its value: a
# literal, or a data scalar (`z[2, k]` with a bound `k`).
_sr_one_position(index) = index isa Int || (index isa _SRData && index.rank == 0)

# The entries of `v` at `idx`, a position or a data value of positions in
# `v`'s column-major order.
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
                _sr_one_position(t.index) ? t.index :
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
            _sr_term(t.array, :everything)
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
        elseif t.form === :index && _sr_one_position(t.index)
            _sr_term(t.array, :index; index = t.index,
                     weight = t.weight === nothing || t.weight.rank != 1 ? nothing :
                        _SRData(:(sum($(t.weight.expr))), 0), weight_reads = t.weight_reads)
        elseif t.form === :shared
            _sr_term(t.array, :shared; rows = t.rows === nothing || t.rows.rank != 1 ? nothing :
                        _SRData(:(sum($(t.rows.expr))), 0), columns = t.columns,
                     weight_reads = t.weight_reads)
        elseif t.form === :everything
            # The sum of a value that reads every element as a whole
            # (`_sr_scattered`) reads every element.
            t.index === :identity ?
                _sr_term(t.array, :shared; rows = _SR_ONE, weight_reads = t.weight_reads) : t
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

# The axes of the broadcast of `a` with `b` when every entry of the result
# reads the entry of each operand that the operand's own terms name: `nothing`
# when no shape is known, `missing` when the operands are not shown to line up.
# A number lines up with anything. Two values of one axis, or of unknown rank,
# are taken to have the result's length, as an array read at the observations'
# length is. A value of several axes holds its entries in column-major order,
# so another array lines up with it only when the declarations give both the
# same axes, a missing trailing axis being one of length 1 (`w[1:J]` beside
# `z[1:J, 1:1]`). A vector broadcast along the rows of several columns does
# not: entry `i + (k - 1) * J` of the result reads `w[i]`.
function _sr_broadcast_axes(a::_SRValue, b::_SRValue)
    a.rank == 0 && return b.shape
    b.rank == 0 && return a.shape
    if a.rank < 2 && b.rank < 2
        a.shape !== nothing && b.shape !== nothing && _sr_same_axes(a.shape, b.shape) &&
            return a.shape
        return nothing
    end
    (a.shape === nothing || b.shape === nothing) && return missing
    long, short = length(a.shape) >= length(b.shape) ? (a.shape, b.shape) : (b.shape, a.shape)
    _sr_same_axes(long, short) ? long : missing
end
_sr_same_axes(long::Vector{_SRAxis}, short::Vector{_SRAxis}) = all(eachindex(long)) do d
    long[d].declared == (d <= length(short) ? short[d].declared : 1)
end

# Sums and products of positions as data expressions; literals fold.
_sr_plus(a::Int, b::Int) = a + b
_sr_plus(a, b) = a == 0 ? b : b == 0 ? a : :($a .+ $b)
_sr_times(a::Int, b::Int) = a * b
_sr_times(a, b) = (a == 0 || b == 0) ? 0 : a == 1 ? b : b == 1 ? a : :($a .* $b)

# One index of `A[i...]`: a literal position, `:` for a whole axis, a data
# value, or `nothing` for an index that reads a parameter.
function _sr_index(ctx, i)
    i isa Integer && !(i isa Bool) && return Int(i)
    i === :(:) && return i
    iv = _sr_expr(ctx, i)
    _sr_isdata(iv) ? iv.data : nothing
end
_sr_index_rank(i::Int) = 0
_sr_index_rank(i::Symbol) = 1
_sr_index_rank(i::_SRData) = i.rank

# `A[i...]` with one index per axis as a gather by position in `A`'s
# column-major order: `(position, axis)`, the position a literal or a data
# value, `axis` the axis a `:` runs over (else `nothing`). `nothing` when the
# gather is not followed: `A`'s axes are not known, or more than one index is
# not a single position (a block of `A`, whose entries are not one per
# observation). Entry `(i, k)` of an array with `J` rows is at `i + (k - 1) * J`,
# so only the axes before the last index that is not the literal 1 are read.
function _sr_position(v::_SRValue, idx::Vector{Any})
    shape = v.shape
    shape === nothing && return nothing
    length(idx) >= length(shape) || return nothing
    all(d -> idx[d] === 1, length(shape)+1:length(idx)) || return nothing
    all(r -> r in (0, 1), map(_sr_index_rank, idx)) || return nothing
    count(i -> _sr_index_rank(i) == 1, idx) <= 1 || return nothing
    along(d) = :(collect(1:$(shape[d].extent)))
    # The position among the axes after the first, counted from zero.
    rest = 0
    for d in length(shape):-1:2
        i = idx[d]
        offset = i isa Int ? i - 1 : :($(i isa Symbol ? along(d) : i.expr) .- 1)
        rest = _sr_plus(offset, _sr_times(shape[d].extent, rest))
    end
    i = idx[1]
    row = i isa Int ? i : i isa Symbol ? along(1) : i.expr
    position = _sr_plus(row, _sr_times(shape[1].extent, rest))
    axis = findfirst(i -> i isa Symbol, idx)
    rank = maximum(_sr_index_rank, idx)
    (position isa Int ? position : _SRData(position, rank), axis)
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
    julia::Base.RefValue{Bool}  # following a kernel function's own source
    locals::Base.RefValue{Int}  # values of kernel functions named so far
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
    deps = _structure_dependencies(def, layout, Set(keys(entries)))
    lookup = _definition_lookup(plan, plan.columns, _definition_exprs(plan)...)
    _SRContext(plan, layout, exprs, predictors, entries, scalars, deps,
               Dict{Symbol,_SRValue}(), Symbol[], Set{Symbol}(),
               _all_name_set(plan), lookup, Dict{Any,Any}(), Dict{Symbol,Bool}(),
               Ref(false), Ref(0))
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

# `unconstrained[i]` or `view(unconstrained, i)`: the index `i` of a direct
# read of the packed vector, else `nothing`.
function _sr_packed_index(ex::Expr)
    ex.head === :ref && length(ex.args) == 2 && ex.args[1] === :unconstrained && return ex.args[2]
    ex.head === :call && length(ex.args) == 3 && ex.args[2] === :unconstrained || return nothing
    f = ex.args[1]
    f === :view || f == :(Base.view) || (f isa GlobalRef && f.name === :view) ? ex.args[3] : nothing
end

# The packed latents the direct reads of the packed vector in `ex` read. A
# read at literal positions reads the latents packed there, and a read of the
# range a latent's positions name (`_entry_range`) that latent. Another use of
# the packed vector is not placed: it reads every latent.
function _sr_packed_reads!(reads::Set{Symbol}, ex, entries)
    ex === :unconstrained && return union!(reads, (e.name for e in entries))
    ex isa Expr || return reads
    index = _sr_packed_index(ex)
    index === nothing && return foldl((r, a) -> _sr_packed_reads!(r, a, entries), ex.args; init = reads)
    range = Meta.isexpr(index, :call) && index.args[1] === :(:) && length(index.args) in (3, 4)
    lo, hi = range ? (index.args[2], index.args[end]) : (index, index)
    if lo isa Integer && hi isa Integer
        for e in entries
            e.size > 0 && e.offset <= hi && lo <= e.offset + e.size - 1 && push!(reads, e.name)
        end
        return reads
    end
    named = findfirst(e -> e.positions == (lo, hi), entries)
    named === nothing && return union!(reads, (e.name for e in entries))
    push!(reads, entries[named].name)
end

# Per top-level statement of the generated program, the packed latents its
# value reads, through the statements before it and its own reads of the
# packed vector.
function _structure_dependencies(def, layout::LayoutTable, params::Set{Symbol})
    entries = [e for e in layout.entries if e.name in params]
    deps = Dict{Symbol,Set{Symbol}}()
    for st in def.args[2].args
        Meta.isexpr(st, :(=), 2) || continue
        names = _assigned_names(st)
        isempty(names) && continue
        reads = _sr_packed_reads!(Set{Symbol}(), st.args[2], entries)
        for s in _expr_symbols(st.args[2])
            s in params && push!(reads, s)
            haskey(deps, s) && union!(reads, deps[s])
        end
        for name in names
            name in params && push!(reads, name)
            deps[name] = reads
        end
    end
    deps
end

# The axes of a declared array whose elements are packed one by one, in
# column-major order: `nothing` for any other latent. A slice transform (the
# rows of a simplex) packs another shape than the array's.
function _sr_entry_axes(ctx::_SRContext, e::LayoutEntry)
    e.kind === :array && !isempty(e.dims) && !_is_slice_transform(e.transform) || return nothing
    i = findfirst(p -> p.name === e.name, ctx.plan.array_parameters)
    i === nothing && return nothing
    declared = ctx.plan.array_parameters[i].dims
    extents = something(e.axes, e.dims)
    length(declared) == length(extents) == length(e.dims) || return nothing
    all(n -> n isa Union{Int,Symbol,Expr}, extents) || return nothing
    _SRAxis[_SRAxis(n, d) for (n, d) in zip(extents, declared)]
end

function _sr_symbol(ctx::_SRContext, s::Symbol)
    haskey(ctx.memo, s) && return ctx.memo[s]
    s in ctx.active && return _sr_opaque(get(ctx.deps, s, Set{Symbol}()), ctx.scalars)
    v = if haskey(ctx.entries, s)
        e = ctx.entries[s]
        if s in ctx.scalars
            _SRValue(nothing, 0, [_sr_term(s, :shared; rows = _SR_ONE, columns = _SR_ONE)],
                     Set([s]), Set{Symbol}(), false)
        else
            # A declared array has the rank of its declaration, whether or not
            # its axes are followed (the rows of a simplex are not).
            _SRValue(nothing, isempty(e.dims) ? -1 : length(e.dims),
                     [_sr_term(s, :index; index = :identity, weight = _SR_ONE)],
                     Set([s]), Set{Symbol}(), false, _sr_entry_axes(ctx, e))
        end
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
    (a.rank == 0 || b.rank == 0) && return _sr_broadcast(ctx, _sr_product, a, b)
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
        acc = _sr_broadcast(ctx, _sr_add, acc, sign == -1 ? _sr_negate(v) : v)
    end
    acc
end

# `f(a, b)` for a broadcast `f` of two values. When the operands are not shown
# to line up (`_sr_broadcast_axes`), where each entry reads is not followed
# (`_sr_scattered`): the result keeps `f`'s reads and what `f` leaves linear,
# which do not depend on how the entries line up.
function _sr_broadcast(ctx::_SRContext, f, a::_SRValue, b::_SRValue)
    _sr_isdata(a) && _sr_isdata(b) && return f(a, b)
    shape = _sr_broadcast_axes(a, b)
    r = f(a, b)
    shape === missing || return _sr_shaped(r, shape)
    _sr_constant(r) && return r
    _SRValue(nothing, _sr_rank(a.rank, b.rank), _sr_scattered(r.terms), r.reads, r.nonlinear, false)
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
        spec = _sr_kernel_spec(f)
        if spec !== nothing
            v = _sr_kernel_call(ctx, spec, args)
            v === nothing || return v
        end
        fname = f isa GlobalRef ? f.name : f
        fname isa Symbol || return opaque()
        if haskey(_SR_ARITH, fname)
            op = _SR_ARITH[fname]
            vals = [_sr_expr(ctx, a) for a in args]
            length(vals) == 1 && return op === :.- ? _sr_negate(vals[1]) : vals[1]
            acc = vals[1]
            for v in vals[2:end]
                acc = _sr_broadcast(ctx, _sr_add, acc, op === :.- ? _sr_negate(v) : v)
            end
            return acc
        elseif fname in (:*, :.*)
            vals = [_sr_expr(ctx, a) for a in args]
            # A product of data is the data value the program computes.
            fname === :* && all(_sr_isdata, vals) && return _sr_data(ex, -1)
            acc = vals[1]
            for v in vals[2:end]
                acc = fname === :* ? _sr_matmul(ctx, acc, v) : _sr_broadcast(ctx, _sr_product, acc, v)
            end
            return acc
        elseif fname in (:/, :./) && length(args) == 2
            a, b = _sr_expr(ctx, args[1]), _sr_expr(ctx, args[2])
            if ctx.julia[] && fname === :/
                # Julia's `a / b` divides by a number and solves with an array.
                _sr_isdata(a) && _sr_isdata(b) && return _sr_data(ex, -1)
                b.rank == 0 || return opaque()
            end
            return _sr_broadcast(ctx, _sr_quotient, a, b)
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
            # Julia's `exp(x)` of an array is no function of its entries (a
            # matrix function, or no method).
            ctx.julia[] && !all(v -> _sr_isdata(v) || v.rank == 0, vals) && return opaque()
            acc = vals[1]
            for v in vals[2:end]
                acc = _sr_broadcast(ctx, _sr_add, acc, v)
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
            acc = _sr_broadcast(ctx, _sr_add, acc, v)
        end
        return _sr_nonlinear(acc)
    elseif ex.head === :ref && length(ex.args) >= 2
        v = _sr_expr(ctx, ex.args[1])
        idx = Any[_sr_index(ctx, i) for i in ex.args[2:end]]
        any(isnothing, idx) && return opaque()
        if length(idx) == 1
            # One index reads by position, whatever the value's axes.
            i = only(idx)
            i isa Int && return _sr_gather_value(v, i)
            i isa _SRData && i.rank == 1 && return _sr_gather_value(v, i)
            return _sr_isdata(v) ? _sr_data(ex, -1) : opaque()
        end
        # Data read by data is data: the binding's value gives its rank
        # (`_sr_expr`).
        _sr_isdata(v) && return _sr_data(ex, -1)
        at = _sr_position(v, idx)
        at === nothing && return opaque()
        position, axis = at
        r = _sr_gather_value(v, position)
        return axis === nothing ? r : _sr_shaped(r, [v.shape[axis]])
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

# A kernel function called with a parameter among its arguments
# (`basis_product(x, z)`, whose body computes `PHI * z`).
#
# The call is followed through the function's own graph, which holds every
# kernel function it calls in turn. A value of the function that reads its data
# arguments alone is a data value of the program: where the function names it
# (`PHI = ...`), it is the function's boundary from those arguments to that
# name (`extract`), called on the arguments' expressions, so a read table
# states it as the program computes it. Each statement that reads a parameter
# is followed from its authored source, with the names it reads replaced by
# what they are here. That source is Julia in the function's module, not a
# model's statement, so a function it calls is read by the rules above only
# where it is the function the model's own scope has under that name, and
# with Julia's meaning of it (`_SRContext.julia`). A statement in any other
# form reads what its inputs read, without entries.
struct _SRKernelCall
    spec::ReactiveKernels.KernelSpec
    values::Dict{ReactiveKernels.ValueId,_SRValue}   # canonical id => the value
    pure::Set{ReactiveKernels.ValueId}                # reads data arguments alone
    active::Set{ReactiveKernels.ValueId}
    names::Dict{ReactiveKernels.ValueId,Symbol}       # the name the function gives a value
    have::Vector{Symbol}                              # its data arguments, in call order,
    exprs::Vector{Any}                                # and their expressions in the program
end

_sr_kernel_spec(f) = nothing
_sr_kernel_spec(f::ReactiveKernels.KernelSpec) = f
function _sr_kernel_spec(f::GlobalRef)
    isdefined(f.mod, f.name) || return nothing
    v = getglobal(f.mod, f.name)
    v isa ReactiveKernels.KernelSpec ? v : nothing
end

# Whether a positional call gives the function's inputs in their own order.
_sr_kernel_positional(::ReactiveKernels._KernelCallSignature{P,K}, have) where {P,K} =
    K === () && collect(Any, P) == have
_sr_kernel_positional(::Nothing, have) = true
_sr_kernel_positional(signature, have) = false

# The value of `spec(args...)`, or `nothing` when the call is not followed:
# every argument is data (the call is then the data value it computes), or the
# call or the function has a form the rules below do not read.
function _sr_kernel_call(ctx::_SRContext, spec::ReactiveKernels.KernelSpec, args)
    have, want = spec.have_names, spec.want_names
    length(want) == 1 && !isempty(args) && length(args) == length(have) || return nothing
    any(a -> a isa Expr && a.head in (:parameters, :kw, :...), args) && return nothing
    _sr_kernel_positional(spec.call_signature, have) || return nothing
    vals = [_sr_expr(ctx, a) for a in args]
    all(_sr_isdata, vals) && return nothing
    # An argument that reads no parameter must have a data expression: the
    # function's data values are stated from its data arguments.
    all(v -> _sr_isdata(v) || !_sr_constant(v), vals) || return nothing
    g = spec.graph
    call = _SRKernelCall(spec, Dict{ReactiveKernels.ValueId,_SRValue}(),
                         Set{ReactiveKernels.ValueId}(), Set{ReactiveKernels.ValueId}(),
                         Dict{ReactiveKernels.ValueId,Symbol}(), Symbol[], Any[])
    for (name, v) in zip(have, vals)
        id = ReactiveKernels.canon_id(g, spec.ports[name].id)
        haskey(call.values, id) && return nothing
        call.values[id] = v
        if _sr_isdata(v)
            push!(call.pure, id)
            push!(call.have, name)
            push!(call.exprs, v.data.expr)
        end
    end
    for name in spec.port_order
        get!(call.names, ReactiveKernels.canon_id(g, spec.ports[name].id), name)
    end
    _sr_kernel_value(ctx, call, spec.ports[only(want)].id)
end

# The value with the id `id` in the called function, or `nothing` when the
# graph does not say how the function computes it (no recipe, or several).
function _sr_kernel_value(ctx::_SRContext, call::_SRKernelCall, id)
    g = call.spec.graph
    id = ReactiveKernels.canon_id(g, id)
    haskey(call.values, id) && return call.values[id]
    id in call.active && return nothing
    producers = get(g.producers, id, Int[])
    length(producers) == 1 || return nothing
    r = g.recipes[only(producers)]
    push!(call.active, id)
    inputs = Any[_sr_kernel_value(ctx, call, x.id) for x in r.inputs]
    delete!(call.active, id)
    any(isnothing, inputs) && return nothing
    v = if !r.effectful && all(x -> ReactiveKernels.canon_id(g, x.id) in call.pure, r.inputs)
        push!(call.pure, id)
        _sr_kernel_data(ctx, call, id)
    else
        _sr_kernel_recipe(ctx, call, r, inputs)
    end
    call.values[id] = v
end

# A value of the function that reads its data arguments alone: the function's
# boundary from them to the value's name, called on their expressions. A value
# the function does not name, and one of a function with no data argument,
# has no expression in the program.
function _sr_kernel_data(ctx::_SRContext, call::_SRKernelCall, id)
    name = get(call.names, id, nothing)
    (name === nothing || isempty(call.have)) && return _sr_unknown()
    ex = Expr(:call, _sr_kernel_boundary(ctx.plan, call.spec, call.have, name), call.exprs...)
    _sr_data(ex, _sr_expr_rank(ctx, ex))
end

# The boundary of `spec` from the inputs `have` to its value `want`, one per
# plan: the plan keeps what it prepares by the kernel it prepared.
function _sr_kernel_boundary(plan::StructuralPlan, spec::ReactiveKernels.KernelSpec,
                             have::Vector{Symbol}, want::Symbol)
    boundary() = ReactiveKernels.extract(spec; have = Tuple(have), want = (want,))
    _structural_enabled() || return boundary()
    cache = _structural_cache(plan)
    key = (:structure_boundary, spec, Tuple(have), want)
    lock(() -> get!(boundary, cache.entries, key), cache.lock)
end

# A name for the value `v` of a kernel function, which the program does not
# name: the rules read it as they read a name of the program.
function _sr_kernel_local!(ctx::_SRContext, v::_SRValue)
    name = Symbol("#rkppl#structure#", ctx.locals[] += 1)
    ctx.memo[name] = v
    ctx.deps[name] = copy(v.reads)
    ctx.data_only[name] = false
    name
end

# The value the recipe `r` computes from `inputs`, at least one of which reads
# a parameter.
function _sr_kernel_recipe(ctx::_SRContext, call::_SRKernelCall, r, inputs)
    unfollowed() = _sr_opaque(reduce(union, (v.reads for v in inputs); init = Set{Symbol}()),
                              ctx.scalars)
    length(r.outputs) == 1 || return unfollowed()
    authored = ReactiveKernels._bound_shape_source(r)
    authored === nothing && return unfollowed()
    # A captured value has no name in the function's module.
    isempty(ReactiveKernels._source_capture_names(getfield(r.op, :f))) || return unfollowed()
    g = call.spec.graph
    env = Dict{Symbol,Any}()
    named = Dict{ReactiveKernels.ValueId,Any}()
    for (name, input) in authored.names
        id = ReactiveKernels.canon_id(g, input.id)
        env[name] = get!(named, id) do
            v = call.values[id]
            _sr_isdata(v) ? v.data.expr : _sr_kernel_local!(ctx, v)
        end
    end
    ex = _sr_kernel_source(authored.source, authored.mod, env)
    ex === nothing && return unfollowed()
    julia = ctx.julia[]
    ctx.julia[] = true
    try
        _sr_expr(ctx, something(ex))
    finally
        ctx.julia[] = julia
    end
end

# The names the rules of `_sr_follow` read a call by.
_sr_ruled(name::Symbol) = haskey(_SR_ARITH, name) || name in _SR_NONLINEAR ||
    name in (:*, :/, :sum, :mean, :length, :float, :Float64, :_bound_value)

# The head of a call in a kernel function's source, as the rules read it:
# `Some(head)`, or `nothing` when they cannot. `f` names a function in the
# source's module `mod`. Where that function is the one the model's own scope
# has under the name, the name reads as it does in a model; any other
# function is called as a model calls a module's function, unless its name is
# one the rules read as another function. A broadcast reads the same whatever
# function is broadcast.
function _sr_kernel_head(f, mod::Module, broadcast::Bool)
    operator = f isa Symbol && f !== :. && startswith(String(f), ".")
    name = operator ? Symbol(String(f)[2:end]) : f
    owner = mod
    if name isa GlobalRef
        owner, name = name.mod, name.name
    elseif Meta.isexpr(name, :., 2) && name.args[2] isa QuoteNode && name.args[2].value isa Symbol
        parent = ReactiveKernels._bound_shape_callee(name.args[1], mod)
        parent isa Module || return nothing
        owner, name = parent, name.args[2].value
    end
    name isa Symbol || return nothing
    bound = ReactiveKernels._global_value(owner, name)
    bound === nothing && return nothing
    ReactiveKernels._global_isconst(owner, name) || return nothing
    callee = something(bound)
    callee isa Union{Function,Type} || return nothing
    # The model's scope binds `logistic` to the distribution, and a model's
    # value `logistic` is the function (`_eval_callee`).
    here = name === :logistic ? nothing : ReactiveKernels._global_value(PPLGeneratedModels, name)
    here !== nothing && something(here) === callee && return Some(operator ? f : name)
    operator && return nothing
    !broadcast && _sr_ruled(name) && return nothing
    Some(GlobalRef(owner, name))
end

# The source `ex` of a statement of a kernel function, as an expression the
# rules follow: each name in `env` replaced by what it is in the program, and
# each called function resolved in the source's module `mod`
# (`_sr_kernel_head`). `Some(expression)`, or `nothing` for a source with any
# other name or syntax.
function _sr_kernel_source(ex, mod::Module, env::Dict{Symbol,Any})
    if ex isa Symbol
        haskey(env, ex) && return Some(env[ex])
        # A whole axis and the ends of an indexed value are no names.
        return ex in (:(:), :end, :begin) ? Some(ex) : nothing
    end
    ex isa Expr || return Some(ex)
    function each(items)
        out = Any[]
        for item in items
            x = _sr_kernel_source(item, mod, env)
            x === nothing && return nothing
            push!(out, something(x))
        end
        out
    end
    if ex.head === :call && !isempty(ex.args)
        head = _sr_kernel_head(ex.args[1], mod, false)
        head === nothing && return nothing
        args = each(ex.args[2:end])
        return args === nothing ? nothing : Some(Expr(:call, something(head), args...))
    elseif ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        head = _sr_kernel_head(ex.args[1], mod, true)
        head === nothing && return nothing
        args = each(ex.args[2].args)
        return args === nothing ? nothing : Some(Expr(:., something(head), Expr(:tuple, args...)))
    elseif ex.head === :kw && length(ex.args) == 2
        value = _sr_kernel_source(ex.args[2], mod, env)
        return value === nothing ? nothing : Some(Expr(:kw, ex.args[1], something(value)))
    elseif ex.head === :parameters
        # `f(x; s)` is `f(x; s = s)`.
        args = each(Any[a isa Symbol ? Expr(:kw, a, a) : a for a in ex.args])
        return args === nothing ? nothing : Some(Expr(:parameters, args...))
    elseif ex.head in (:ref, :block, :tuple, :vect)
        args = each(ex.args)
        return args === nothing ? nothing : Some(Expr(ex.head, args...))
    end
    nothing
end

# The read-out of one binding: one record per observed statement.
struct _SRRole
    role::Symbol
    feeds::Symbol            # :parameter, :data, :constant, :computed
    value::Any               # the value's name, a constant, an expression, or `nothing`
    analysis::Union{Nothing,_SRValue}
end

struct _SRStatement
    name::Symbol             # the observed name
    response::Symbol         # its data value
    family::Union{Nothing,String}
    link::Union{Nothing,String}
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
    value isa TrialsValue && (value = value.name)
    value isa Symbol || return _SRRole(role, :computed, value, _sr_expr(ctx, value))
    a = _sr_symbol(ctx, value)
    feeds = haskey(ctx.entries, value) ? :parameter : _sr_isdata(a) ? :data : :computed
    _SRRole(role, feeds, value, a)
end

# The role that reads what a statement's densities depend on in the generated
# program and no other role of it reads.
const _SR_OTHER = :other

# A statement of a built-in family: its distribution parameters.
function _structure_response(ctx::_SRContext, name::Symbol, r::LikelihoodSpec)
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
    _SRStatement(name, r.response, _sr_family_name(r.family), _sr_link_name(r.link), roles)
end

# A caller-owned law's declaration (`y .~ LogDensity.(f, x)`, a caller's own
# distribution type) observed under `name`, or `nothing`.
function _structure_law(plan::StructuralPlan, name::Symbol)
    for p in plan.external_observations
        _observation_name(plan, p.name) === name && return p
    end
    for p in Iterators.flatten((plan.parameters, plan.plate_parameters))
        p.name === name && p.family === :external && return p
    end
    nothing
end

# The law as written: its call, or the bare value a statement scores.
_sr_law_call(rhs) = Meta.isexpr(rhs, :call) ? rhs :
    Meta.isexpr(rhs, :., 2) && Meta.isexpr(rhs.args[2], :tuple) ?
        Expr(:call, rhs.args[1], rhs.args[2].args...) : nothing
_sr_law_name(head::Symbol) = Base.isgensym(head) ? nothing : String(head)
_sr_law_name(head::GlobalRef) = _sr_law_name(head.name)
_sr_law_name(head) = Meta.isexpr(head, :., 2) && head.args[2] isa QuoteNode ?
    _sr_law_name(head.args[2].value) : nothing

# One argument of a caller-owned law, as a role: a number, a named data value,
# or a value reading parameters. `aligned` holds when entry `i` of an argument
# of rank 1 is the one observation `i` receives; the argument's reads are then
# followed as a built-in role's are. A function or another argument that is no
# value of the model is no role.
function _structure_argument(ctx::_SRContext, role::Symbol, value, aligned::Bool)
    _sr_literal(value) && return _SRRole(role, :constant, value, nothing)
    named = !any(Base.isgensym, _expr_symbols(value))
    a = _sr_expr(ctx, value)
    if _sr_isdata(a)
        return value isa Symbol && named && aligned && a.rank in (0, 1) ?
            _SRRole(role, :data, value, a) : nothing
    end
    isempty(a.reads) && return nothing
    feeds = value isa Symbol && haskey(ctx.entries, value) ? :parameter : :computed
    aligned && named && a.rank in (0, 1) && return _SRRole(role, feeds, value, a)
    _SRRole(role, feeds, nothing, _sr_opaque(a.reads, ctx.scalars))
end

# A statement of a caller-owned law: the law's name as written and its
# arguments, by position as written (`argument_2` of `LogDensity.(f, x)` is
# `x`) or by keyword.
function _structure_law_statement(ctx::_SRContext, name::Symbol, p)
    plan = ctx.plan
    call = _sr_law_call(p.args.rhs)
    family = _sr_law_name(call === nothing ? p.args.rhs : call.args[1])
    roles = _SRRole[]
    call === nothing && return _SRStatement(name, p.name, family, nothing, roles)
    # `y .~ law.(arguments...)` over a bound vector scores observation `i`
    # with entry `i` of each argument.
    column = get(plan.columns, p.name, nothing)
    aligned = any(q -> q === p, plan.external_observations) && p.args.broadcast &&
        get(p.args, :observation, p.name) === p.name && column isa AbstractVector &&
        !_cell_broadcast_observation(plan, p.name) && !(p.name in plan.indexed_observations)
    args = (; rhs = call)
    for (k, x) in enumerate(_external_arguments(args))
        keyword = Meta.isexpr(x, :kw, 2) && x.args[1] isa Symbol
        role = _structure_argument(ctx, keyword ? x.args[1] : Symbol(:argument_, k),
                                   keyword ? x.args[2] : x, aligned)
        role === nothing || push!(roles, role)
    end
    for x in _external_keywords(args)
        key, value = Meta.isexpr(x, :kw, 2) ? (x.args[1], x.args[2]) : (x, x)
        key isa Symbol || continue
        role = _structure_argument(ctx, key, value, aligned)
        role === nothing || push!(roles, role)
    end
    # One role per name: the reads of a repeated or reserved name stay with
    # the statement's `other` role.
    names = [r.role for r in roles]
    filter!(r -> r.role !== _SR_OTHER && count(==(r.role), names) == 1, roles)
    _SRStatement(name, p.name, family, nothing, roles)
end

# The parameters the roles of a statement read.
function _sr_role_reads(roles)
    out = Set{Symbol}()
    for r in roles
        a = r.analysis
        a === nothing || _sr_isdata(a) || a.unknown || union!(out, a.reads)
    end
    out
end

# One record per observed statement: per field `name => reads` of the
# program's `pointwise` value, its description, completed by the `other` role
# so that its roles read every parameter in `reads`.
function _structure_statements(ctx::_SRContext, terms)
    plan = ctx.plan
    responses = Dict(_observation_name(plan, r.response) => r for r in plan.responses)
    out = _SRStatement[]
    for (name, reads) in terms
        law = haskey(responses, name) ? nothing : _structure_law(plan, name)
        s = haskey(responses, name) ? _structure_response(ctx, name, responses[name]) :
            law !== nothing ? _structure_law_statement(ctx, name, law) :
            _SRStatement(name, name, nothing, nothing, _SRRole[])
        rest = setdiff(reads, _sr_role_reads(s.roles))
        isempty(rest) || push!(s.roles, _SRRole(_SR_OTHER, :computed, nothing,
                                                _sr_opaque(rest, ctx.scalars)))
        push!(out, s)
    end
    out
end

# The first `pointwise = (name = value, ...)` in `ex`, searched through nested
# cells, else `nothing`.
function _sr_pointwise_fields(ex)
    ex isa Expr || return nothing
    if Meta.isexpr(ex, :(=), 2) && ex.args[1] === :pointwise
        value = ex.args[2]
        Meta.isexpr(value, :tuple) && !isempty(value.args) &&
            all(a -> Meta.isexpr(a, :(=), 2) && a.args[1] isa Symbol, value.args) && return value
    end
    for a in ex.args
        found = _sr_pointwise_fields(a)
        found === nothing || return found
    end
    nothing
end

# The observation terms of the generated program `def`: the fields of its
# `pointwise` value, in order, each with the packed latents its densities
# read. The program of a marginalized integer parameter computes that value
# over the parameter's states: its fields are those of the cell's own
# `pointwise`, and each reads what the whole value reads.
function _structure_terms(ctx::_SRContext, def)
    reads(ex) = reduce(union, (get(ctx.deps, s, Set{Symbol}()) ∪
                               (haskey(ctx.entries, s) ? Set([s]) : Set{Symbol}())
                               for s in _expr_symbols(ex)); init = Set{Symbol}())
    body = def.args[2].args
    i = findlast(st -> _assigned_name(st) === :pointwise, body)
    i === nothing && return Pair{Symbol,Set{Symbol}}[]
    value = body[i].args[2]
    fields = _sr_pointwise_fields(body[i])
    fields === nothing ||
        return Pair{Symbol,Set{Symbol}}[a.args[1] => reads(a.args[2]) for a in fields.args]
    fields = _sr_pointwise_fields(def)
    if fields === nothing
        # No observed statement, or a value whose fields this pass cannot
        # name: a list that left statements out would read as "nothing reads
        # these parameters".
        value == :(NamedTuple()) || throw(ContractValidationError(
            "[jax] the structure read-out cannot name the observed statements of this " *
            "program: its `pointwise` value is `$value`"))
        return Pair{Symbol,Set{Symbol}}[]
    end
    whole = reads(value)
    Pair{Symbol,Set{Symbol}}[a.args[1] => copy(whole) for a in fields.args]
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

# The extracted data boundary is a graph, not an opaque runtime callable.
# Use RK's structural-constructor protocol to splice its recipes into the
# read-table fragment. The quoted value is the unbound graph; all data are
# still arguments of its call. No module bindings or evaluated source are
# created for these per-analysis boundaries.
_sr_data_graph(spec::ReactiveKernels.KernelSpec) = spec
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(_sr_data_graph), arguments, ::Module)
    length(arguments) == 1 || return nothing
    spec = only(arguments)
    spec isa QuoteNode && spec.value isa ReactiveKernels.KernelSpec || return nothing
    spec.value
end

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
    if ex.head === :call && ex.args[1] isa ReactiveKernels.KernelSpec
        callee = Expr(:call, GlobalRef(@__MODULE__, :_sr_data_graph), QuoteNode(ex.args[1]))
        return Expr(:call, callee,
                    (_sr_portable(ctx, model, a, seen) for a in ex.args[2:end])...)
    end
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
    t.form === :everything || isempty(t.weight_reads) ||
        push!(desc, "weight_reads" => String.(t.weight_reads))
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
    statements = _structure_statements(ctx, _structure_terms(ctx, def))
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
            elseif r.value !== nothing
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
    dependence was not followed: every element may be read). Every observed statement is listed,
    and its roles together read every parameter its density depends on: the role `other` reads
    those no other role of the statement reads.\"\"\"
    return $(py(reads))
"""
    ReactiveKernels.JAXSource(src.text * text,
        [src.functions;
         ReactiveKernels.JAXFunction("observation_reads", ["prepared" => Dict], ["reads" => Dict])],
        src.prepared)
end
