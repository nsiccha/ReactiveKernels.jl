# Elementwise steps over vectors or matrices, and the sums over them, as one loop.
#
# A non-allocating program fills one buffer per dotted statement and then runs
# one loop per `sum` or `dot`. A density and its gradient read the same rows in
# several of these:
#
#     z = (y .- mu) .* w;  a = sum(z);  b = sum(abs2, z);  g = z .* w
#
# `_nonalloc_joined_loops!` runs them in one loop, which keeps an entry in a
# register and writes an array only when something outside the loop reads it.
#
# - What joins: a step that materializes a broadcast of plain arithmetic
#   (`_JOINED_ARITHMETIC`) over vectors of floats, and `sum` and `dot` of
#   vectors. An `exp` or a function of the author keeps its own loop: one call
#   that does not vectorize would slow all the others down. Where only a part of
#   a step is a `log` or `log1p` of floats (`_JOINED_AHEAD`), that part
#   alone keeps its own loop, just before the one that the rest joins, and has a
#   buffer: `-z .^ 2 ./ 2 .- log.(s)` and its sum are one loop after that of the
#   logarithms. A step that would then join nothing stays whole. The undotted `x + y`,
#   `x - y` and `-x` of arrays join as their dotted forms do, but repeat nothing:
#   arrays of two sizes throw, as in Base.
# - Matrices join as vectors do, entry by entry in storage order, but not beside
#   a vector: that spreads over the columns. `dot` of matrices keeps its own
#   loop, as it asks for equal lengths only. So does what a row sweep may take
#   (`_joined_apart`).
# - What is one loop: steps and sums linked by a common vector, none of which
#   needs a total of the same loop. Whatever needs one is in a later loop.
# - What moves: statements between two that may write memory
#   (`_sweep_barrier`). They are pure, so their order is free.
# - Sizes: a check before the loop finds the vectors' common length, or that
#   the matrices have one size. Where Base would repeat a vector of length 1 or
#   a single row or column, each step runs on its own, as written.
# - Sums: added up in blocks of 1024 entries, so that a long sum is about as
#   accurate as Base's.
#
# Unlike a row sweep (`_nonalloc_sweeps!`), this changes the program that
# differentiation reads as well: a density written as dotted statements is then
# as fast to differentiate as one written as a loop over its rows.

# --- the loop --------------------------------------------------------------

# A loop's expressions are types, and each vector and each number they read is
# an argument of its own. In a tuple of operands, data and differentiated
# values would share memory, which Enzyme cannot tell apart ("Mismatched
# activity").
struct _JoinedCall{f,Args<:Tuple} end   # `f(args...)`
struct _JoinedEntry{K} end              # the entry of the loop's `K`-th step, computed before
struct _JoinedOperand{K} end            # the `K`-th operand: a vector's entry, or a number
struct _JoinedLiteral{x} end            # `x`, known when the loop is compiled: `z < 1` compares a
                                        # float with an integer, which vectorizes only for a known one
struct _JoinedFactor{K} end             # the `K`-th number to multiply by (`_joined_once!`)
struct _JoinedLoop{Steps<:Tuple,Elements<:Tuple,Sums<:Tuple,Totals<:Tuple} end

# The source of an expression; `leaf` gives that of an operand or an entry.
_joined_source(::Type{_JoinedLiteral{x}}, leaf) where {x} = x isa Symbol ? QuoteNode(x) : x
_joined_source(::Type{_JoinedCall{f,Args}}, leaf) where {f,Args} =
    Expr(:call, f, map(A -> _joined_source(A, leaf), fieldtypes(Args))...)
_joined_source(L::Type, leaf) = leaf(L)

# A dotted division by one number's exponential multiplies each row by two equal
# factors (`_rk_half_scale`), and so gives the quotient where their product is no
# normal number. Where it is one, that product is the only factor: `E` with
# those. `factors` gets the operands of each; `number` tells whether an operand
# is a number in this loop.
_joined_once!(factors, E, number) = E
function _joined_once!(factors, ::Type{_JoinedCall{f,Args}}, number) where {f,Args}
    args = fieldtypes(Args)
    parts = f === _rk_div_by_half_of ? (args[4],) : f === _rk_div_by_unit_half_of ? (args[5], args[2]) : ()
    if !isempty(parts) && all(number, parts)
        k = findfirst(==(parts), factors)
        k === nothing && (push!(factors, parts); k = length(factors))
        return _JoinedCall{*,Tuple{_joined_once!(factors, args[1], number),_JoinedFactor{k}}}
    end
    _JoinedCall{f,Tuple{map(A -> _joined_once!(factors, A, number), args)...}}
end
@inline _joined_factor(half) = half * half
# `half * half` may lose digits that a small `c` would bring back.
@inline _joined_factor(half, c) = half / c * half
@inline _joined_normal(x::Base.IEEEFloat) = floatmin(x) <= abs(x) <= floatmax(x)

# The entry of a `dot`, and those of the undotted `x + y`, `x - y` and `-x`.
@inline _joined_product(x, y) = x * y
@inline _joined_plus(xs...) = +(xs...)
@inline _joined_minus(xs...) = -(xs...)
# These repeat nothing: their operands have one size.
_joined_exact(f) = f === _joined_product || f === _joined_plus || f === _joined_minus

@inline _joined_at(x::Number, i) = x
@inline _joined_at(x::Ref, i) = x[]
@inline _joined_at(x::AbstractArray, i) = @inbounds x[i]

# The common length of vectors, or of matrices of one size, or -1. Where the
# types say `Matrix`, a view of a vector as a matrix may stand (`_matrix_reader`).
@inline _joined_length(x) = length(x)
@inline _joined_length(x, y, rest...) =
    _joined_one_size(x, y) ? _joined_length(y, rest...) : -1
@inline _joined_one_size(x::AbstractVector, y::AbstractVector) = length(x) == length(y)
@inline _joined_one_size(x::AbstractMatrix, y::AbstractMatrix) = size(x) == size(y)

const _JOINED_BLOCK = 1024
const _JoinedNumber = Union{Base.IEEEFloat,Base.BitInteger,Bool}

"""
    _joined_run!(loop, n, arrays..., operands...) -> (arrays..., totals...)

Run the steps of `loop` and add up its sums in one loop over `1:n`. `arrays`
has a buffer for each step whose entries are stored, and `nothing` for the
others. When the vectors among `operands` have no common length (`n < 0`), a
vector of length 1 is repeated, as in a broadcast, and each step has a length
of its own (`_joined_rows_of`). The same plain loop runs where one factor cannot
stand for a division (`_joined_once!`).

The `!` is what tells prepared differentiation that a buffer among the
arguments is written (`_ad_na_write_targets`).
"""
@generated function _joined_run!(loop::_JoinedLoop{Steps}, n::Int, xs::Vararg{Any,N}) where {Steps,N}
    x(k) = :(getfield(xs, $k))
    quote
        $(Expr(:meta, :inline))
        ($(map(x, 1:fieldcount(Steps))...), _joined_rows!(loop, n, $(map(x, 1:N)...))...)
    end
end

# The arrays among the arguments of a `_joined_run!` call, or `nothing` for any
# other expression. The call returns them and numbers, and none of its operands.
_joined_buffers(ex) = Meta.isexpr(ex, :call) && first(ex.args) == GlobalRef(@__MODULE__, :_joined_run!) ?
    ex.args[4:(3 + _joined_steps(ex.args[2]))] : nothing
_joined_steps(::_JoinedLoop{Steps}) where {Steps} = fieldcount(Steps)

# The lengths of the steps and then of the sums along `axis`, as statements that
# name them.
function _joined_lengths_source(steps, sums, operand, rows, axis)
    count(::Type{<:_JoinedLiteral}) = 1
    count(::Type{_JoinedOperand{K}}) where {K} = :(_joined_count($(operand(K)), $axis))
    count(::Type{_JoinedEntry{K}}) where {K} = rows(K)
    count(::Type{_JoinedCall{f,Args}}) where {f,Args} =
        foldl((n, m) -> :(_joined_common($(_joined_exact(f)), $n, $m)), map(count, fieldtypes(Args)))
    [:($(rows(k)) = $(count(E))) for (k, E) in enumerate((steps..., sums...))]
end

# The generator needs both `_JoinedNumber` and `_joined_lengths_source`
# in its definition world, even when the lengths are unused at run time.
#
# The loop, in a call of its own with nothing beside it: Enzyme then runs it and
# its reverse in one pass over the rows.
@noinline @generated function _joined_rows!(::_JoinedLoop{Steps,Elements,Sums,Totals}, n::Int,
                                           xs::Vararg{Any,N}) where {Steps,Elements,Sums,Totals,N}
    steps, sums, S = fieldtypes(Steps), fieldtypes(Sums), fieldcount(Steps)
    name(prefix) = k -> Symbol(prefix, k)
    x, entry, total, part, rows, columns, factor =
        map(name, (:x_, :entry_, :total_, :part_, :rows_, :columns_, :factor_))
    source(read, at...) = E -> _joined_source(E, L -> L <: _JoinedEntry ? entry(only(L.parameters)) :
        L <: _JoinedFactor ? factor(only(L.parameters)) : :($read($(x(S + only(L.parameters))), $(at...))))
    # Matrices have rows and columns where each step runs on its own.
    sides = any(X -> X <: AbstractMatrix, xs) ? ((:i, rows), (:j, columns)) : ((:i, rows),)
    each, spread, number = source(:_joined_at, :i), source(:_joined_spread, map(first, sides)...), source(:_joined_at, 1)
    all_sides(test) = foldl((a, b) -> :($a && $b), map(splat(test), sides))
    inside(k) = all_sides((i, n) -> :($i <= $(n(k))))
    factors = Any[]
    isnumber(L) = L <: _JoinedLiteral ? only(L.parameters) isa _JoinedNumber :
        L <: _JoinedOperand && xs[S+only(L.parameters)] <: Union{_JoinedNumber,_RwFn{<:Base.IEEEFloat}}
    once(E) = _joined_once!(factors, E, isnumber)
    fast_steps, fast_sums = map(once, steps), map(once, sums)
    stored = [k for k in 1:S if xs[k] !== Nothing]
    none(k) = -zero(fieldtype(Totals, k))     # adds nothing, not even a sign
    # An empty sum is `0.0`. Chosen where the total starts, from the length alone:
    # chosen at the end, from the total, it makes Enzyme's reverse four times slower.
    start(empty) = (:($(total(k)) = ifelse($(empty(k)), $(zero(fieldtype(Totals, k))), $(none(k)))) for k in eachindex(sums))
    totals = Expr(:tuple, map(total, eachindex(sums))...)
    # Without `ivdep`, which doubles the time of Enzyme's reverse.
    pass(range, add) = quote
        @simd for i in $range
            $((:($(entry(k)) = $(each(fast_steps[k]))) for k in 1:S)...)
            $((:(@inbounds $(x(k))[i] = $(entry(k))) for k in stored)...)
            $((:($(add(k)) += $(each(fast_sums[k]))) for k in eachindex(sums))...)
        end
    end
    # Blocking controls roundoff in long sums. A loop that just fills an
    # array (e.g. the logarithms) needs no blocks. For a step read only by
    # its sum, add straight to the total when the rows fit in one block.
    fast = if isempty(sums)
        pass(:(1:n), total)
    else
        blocks = quote
            for block in 0:((n + $(_JOINED_BLOCK - 1)) >> $(trailing_zeros(_JOINED_BLOCK)))-1
                from = block * $_JOINED_BLOCK + 1
                to = min(n, from + $(_JOINED_BLOCK - 1))
                $((:($(part(k)) = $(none(k))) for k in eachindex(sums))...)
                $(pass(:(from:to), part))
                $((:($(total(k)) += $(part(k))) for k in eachindex(sums))...)
            end
        end
        if S == 1 && isempty(stored) && sums === (_JoinedEntry{1},)
            :(if n <= $_JOINED_BLOCK
                  $(pass(:(1:n), total))
              else
                  $blocks
              end)
        else
            blocks
        end
    end
    quote
        $((:($(x(k)) = getfield(xs, $k)) for k in 1:N)...)
        $((:($(factor(k)) = _joined_factor($(map(number, parts)...))) for (k, parts) in enumerate(factors))...)
        if $(foldl((a, k) -> :($a || !_joined_normal($(factor(k)))), eachindex(factors); init = :(n < 0)))
            $((statement for (axis, (_, n)) in enumerate(sides)
               for statement in _joined_lengths_source(steps, sums, k -> x(S + k), n, axis))...)
            $(start(k -> foldl((a, b) -> :($a || $b), [:($(n(S + k)) == 0) for (_, n) in sides]))...)
            $(foldl((rest, (i, n)) -> :(for $i in 1:max($(map(n, 1:S+length(sums))...)); $rest; end), sides; init = quote
                $((:($(entry(k)) = $(all_sides((i, n) -> :(($i <= $(n(k)) || $(n(k)) == 1)))) ?
                    $(spread(steps[k])) : $(zero(fieldtype(Elements, k)))) for k in 1:S)...)
                $((:($(inside(k)) && (@inbounds $(x(k))[$(map(first, sides)...)] = $(entry(k)))) for k in stored)...)
                $((:($(inside(S + k)) && ($(total(k)) += $(spread(sums[k])))) for k in eachindex(sums))...)
            end))
            return $totals
        end
        $(start(k -> :(n == 0))...)
        $fast
        $totals
    end
end

# The length of step `K` along `axis`. `xs` has the loop's vectors or matrices, and
# `nothing` for a number.
@inline _joined_rows_of(loop, step, axis::Val, n::Int, xs::Vararg{Any,N}) where {N} =
    n < 0 ? _joined_own_rows(loop, step, axis, xs...) : _joined_side(axis, n, xs...)
@inline _joined_side(axis, n, ::Nothing, xs::Vararg{Any,N}) where {N} = _joined_side(axis, n, xs...)
@inline _joined_side(axis, n, ::AbstractVector, xs::Vararg{Any,N}) where {N} = n
@inline _joined_side(::Val{axis}, n, x::AbstractMatrix, xs::Vararg{Any,N}) where {axis,N} = size(x, axis)
@noinline @generated function _joined_own_rows(::_JoinedLoop{Steps}, ::Val{K}, ::Val{axis},
                                               xs::Vararg{Any,N}) where {Steps,K,axis,N}
    rows(k) = Symbol(:rows_, k)
    quote
        $(_joined_lengths_source(fieldtypes(Steps)[1:K], (), k -> :(getfield(xs, $k)), rows, axis)...)
        $(rows(K))
    end
end
# How many entries a call computes that runs ahead of a loop: `own`, those of its
# own vectors, or none where the step that reads them has none, since a broadcast
# calls nothing then. That step is the last of `upto`, which has the steps and
# sums written up to it. Their sizes are checked first: they throw before the call.
@inline _joined_ahead_rows(upto, n::Int, own::Int, xs::Vararg{Any,N}) where {N} =
    n < 0 && _joined_empty(upto, xs...) ? 0 : own
@noinline @generated function _joined_empty(::_JoinedLoop{Steps,<:Any,Sums}, xs::Vararg{Any,N}) where {Steps,Sums,N}
    sides = any(X -> X <: AbstractMatrix, xs) ? (1, 2) : (1,)
    rows(axis) = k -> Symbol(:rows_, axis, :_, k)
    quote
        $((statement for axis in sides for statement in _joined_lengths_source(
            fieldtypes(Steps), fieldtypes(Sums), k -> :(getfield(xs, $k)), rows(axis), axis))...)
        $(foldl((a, b) -> :($a || $b), [:($(rows(axis)(fieldcount(Steps))) == 0) for axis in sides]))
    end
end
@inline _joined_count(x, axis) = 1
@inline _joined_count(x::AbstractVector, axis) = length(x)
@inline _joined_count(x::AbstractMatrix, axis) = size(x, axis)
# A `dot` repeats nothing, nor does an undotted sum (`exact`).
@inline _joined_common(exact::Bool, n::Int, m::Int) =
    n == m || !exact && m == 1 ? n : !exact && n == 1 ? m : _joined_mismatch(n, m)
@noinline _joined_mismatch(n, m) =
    throw(DimensionMismatch("arrays of lengths $n and $m along one axis do not match"))
@inline _joined_spread(x, i) = _joined_at(x, i)
@inline _joined_spread(x::AbstractVector, i) = @inbounds x[length(x) == 1 ? 1 : i]
@inline _joined_spread(x, i, j) = _joined_at(x, i)
@inline _joined_spread(x::AbstractMatrix, i, j) = @inbounds x[size(x, 1) == 1 ? 1 : i, size(x, 2) == 1 ? 1 : j]

# --- which statements join ---------------------------------------------------

const _JOINED_ARITHMETIC = Any[+, -, *, /, abs, abs2, inv, min, max, muladd, ifelse,
    _joined_product, _joined_plus, _joined_minus, <, <=, >, >=, ==, !=, !, &, |,
    zero, one, identity, isnan, Float16, Float32, Float64,
    _rk_div_by_half_of, _rk_div_by_unit_half_of]
# Calls that a step's loop does not take but may read the entries of: functions
# of Base on floats, which have no effect that a call more or less would show.
# No `exp`: a loop over a whole term with one can take several rows at a time, and
# Enzyme's gradient of `y .* z .- exp.(z)` took 30 % more instructions in two loops.
const _JOINED_AHEAD = (log, log1p)
_joined_ahead(f) = any(g -> g === f, _JOINED_AHEAD)
const _JoinedVector = Union{Vector{<:_JoinedNumber},
    SubArray{<:_JoinedNumber,1,<:Vector,<:Tuple{AbstractUnitRange{Int}},true}}
const _JoinedArray = Union{_JoinedVector,Matrix{<:_JoinedNumber}}

# A step (`array` is its buffer's type) or a sum (`array` is `nothing`, `T` the
# type of the total). `vectors`, or matrices, are read entry by entry, `reads`
# otherwise.
struct _JoinedNode
    name::Symbol
    value::Any
    statement::Any
    array::Any
    T::DataType
    vectors::Vector{Symbol}
    reads::Set{Symbol}
    # The calls in the step that run ahead of its loop. `value` has their names,
    # `whole` the calls; what they read is in `vectors` and `reads`.
    ahead::Vector{Any}
    whole::Any
end
_JoinedNode(name, value, statement, array, T, vectors, reads) =
    _JoinedNode(name, value, statement, array, T, vectors, reads, Any[], value)
# A call that runs ahead of a loop, and the type of the array it fills.
struct _JoinedAhead
    name::Symbol
    value::Any
    array::DataType
    vectors::Vector{Symbol}
    reads::Set{Symbol}
end
struct _JoinedContext
    prog::_StepProgram
    recipes::Vector{Recipe}
    type_of::Function
    # The types of names, which `type_of` reads; the pass adds its totals.
    typed::Dict{Symbol,Any}
    # `v = step` names a step's value a second time, unless `local v::T` converts it.
    same::Dict{Symbol,Symbol}
    # The step that now holds the buffer of a stored one.
    moved::Dict{Int,Int}
    # Steps whose buffer only steps and sums read.
    private::Set{Symbol}
    # Matrices that a row sweep may take.
    apart::Set{Symbol}
    # How many axes the arrays that a step reads have. The type of an array may be
    # known by its second name alone.
    axes::Dict{Symbol,Int}
    # Steps that no part runs ahead of, as they would join nothing without it
    # either; `nothing` for all.
    whole::Union{Nothing,Set{Symbol}}
end
# Whether a statement gives a value a second name, and the value it names. A name
# with several values (`b = a`, then `flag && (b = x)`) is no second name.
_joined_same(ctx, statement) = _symbol_haskey(ctx.same, _assignment_symbol(statement))
_joined_second(ctx, statement) = _joined_same(ctx, statement) ? _joined_name(ctx, statement.args[2]) : nothing
_joined_name(ctx::_JoinedContext, x) = x
_joined_name(ctx::_JoinedContext, x::Symbol) =
    haskey(ctx.same, x) ? _joined_name(ctx, ctx.same[x]) : x

# The operands of an elementwise expression, `nothing` for any other: the
# function, and which arguments of the call are operands.
function _joined_call(ctx::_JoinedContext, ex)
    Meta.isexpr(ex, :call) && length(ex.args) >= 3 && ex.args[1] isa GlobalRef || return nothing
    head = _nonalloc_callee(ex.args[1], ctx.prog.ops)
    if head === Base.broadcasted || head === _native_broadcasted
        f = _nonalloc_callee(ex.args[2], ctx.prog.ops)
        return f, f === Base.literal_pow ? (4:4) : (3:length(ex.args))
    end
    # `_rw_shared(helper, part, y, operands...)`
    head === _rw_shared && return _nonalloc_callee(ex.args[2], ctx.prog.ops), 4:4
    nothing
end
# A power that is a product: `x .^ 2`, spelled `literal_pow(^, x, Val(2))`.
_joined_power(ctx::_JoinedContext, ex) = length(ex.args) == 5 &&
    _nonalloc_callee(ex.args[3], ctx.prog.ops) === (^) && Meta.isexpr(ex.args[5], :call, 2) &&
    _nonalloc_callee(ex.args[5].args[1], ctx.prog.ops) === Val && ex.args[5].args[2] in (1, 2, 3)

# Whether `ex` is plain arithmetic over arrays and numbers, which are noted. With
# `ahead`, calls that may run ahead count too, and a division by an exponential
# does not: its loop may go over rows that it was told not to (`_joined_once!`).
function _joined_operand!(vectors, reads, ctx::_JoinedContext, ex; ahead = false)
    call = _joined_call(ctx, ex)
    if call !== nothing
        f, operands = call
        _identical_in(f, _JOINED_ARITHMETIC) || f === Base.literal_pow && _joined_power(ctx, ex) ||
            ahead && _joined_ahead(f) || return false
        # A division by `exp(x)`: of a matrix `x`, that is the matrix exponential, which
        # no entry of `x` gives.
        if f === _rk_div_by_half_of || f === _rk_div_by_unit_half_of
            ahead && return false
            X = length(operands) > 1 ? ctx.type_of(ex.args[end - 1]) : Float64
            X isa Type && X <: _JoinedNumber || return false
        end
        for k in 3:length(ex.args)
            if !(k in operands)
                # `_rw_shared` computes with these before the loop.
                T = ctx.type_of(ex.args[k])
                f === Base.literal_pow || T isa DataType &&
                    (T <: _JoinedNumber || Base.issingletontype(T)) || return false
                _nonalloc_mentions!(reads, ex.args[k])
            elseif !_joined_operand!(vectors, reads, ctx, ex.args[k]; ahead)
                return false
            end
        end
        return true
    end
    T = ctx.type_of(ex)
    T isa DataType && isconcretetype(T) || return false
    if T <: _JoinedArray
        ex isa Symbol || return false
        name = _joined_name(ctx, ex)
        ctx.axes[name] = ndims(T)
        push!(vectors, name)
        return true
    end
    _nonalloc_mentions!(reads, ex)
    T <: _JoinedNumber || Base.issingletontype(T) || T <: _RwFn
end

# Whether each operand without fields in `ex` has a type of Julia's or of this
# package. An author's may have a broadcast of its own, which a loop over the
# entries skips. TODO `0uozjmb`: steps that join without a call ahead do not ask.
function _joined_known(ctx::_JoinedContext, ex)
    _joined_call(ctx, ex) === nothing || return all(k -> _joined_known(ctx, ex.args[k]), 3:length(ex.args))
    T = ctx.type_of(ex)
    !(T isa DataType && Base.issingletontype(T)) || _module_root(parentmodule(T)) in (Base, Core, @__MODULE__)
end
# `ex` with a name for each call in it that may run ahead; `calls` gets those.
function _joined_split!(calls, ctx::_JoinedContext, ex)
    call = _joined_call(ctx, ex)
    call === nothing && return ex
    f, operands = call
    if _joined_ahead(f)
        k = findfirst(c -> _joined_alike(c.value, ex), calls)
        k === nothing || return calls[k].name
        made = _joined_made_ahead(ctx, ex)
        made === nothing && return ex
        push!(calls, made)
        return made.name
    end
    Expr(:call, ex.args[1:2]..., (k in operands ? _joined_split!(calls, ctx, ex.args[k]) : ex.args[k]
                                  for k in 3:length(ex.args))...)
end
# `ex` for the question what type it has. The `Val(2)` of a power is a call there,
# of which inference knows no type: its value stands in for it.
_joined_valued(ctx::_JoinedContext, ex) = ex
function _joined_valued(ctx::_JoinedContext, ex::Expr)
    call = _joined_call(ctx, ex)
    call === nothing && return ex
    args = _vector(x -> _joined_valued(ctx, x), Any, ex.args)
    first(call) === Base.literal_pow && _joined_power(ctx, ex) && (args[5] = QuoteNode(Val(ex.args[5].args[2])))
    Expr(:call, args...)
end
function _joined_made_ahead(ctx::_JoinedContext, ex)
    vectors, reads = Symbol[], Set{Symbol}()
    _joined_operand!(vectors, reads, ctx, ex; ahead = true) && !isempty(vectors) &&
        all(v -> eltype(ctx.type_of(v)) <: Base.IEEEFloat, vectors) || return nothing
    A = ctx.type_of(Expr(:call, GlobalRef(Base.Broadcast, :materialize), _joined_valued(ctx, ex)))
    A isa DataType && A <: Union{Vector{<:Base.IEEEFloat},Matrix{<:Base.IEEEFloat}} && isconcretetype(A) ||
        return nothing
    name = gensym(:joined_ahead)
    ctx.typed[name] = A
    _JoinedAhead(name, ex, A, unique!(vectors), reads)
end

# Whether a step with operation `op` may join, and what it computes from `args`
# as an elementwise expression, or `nothing`.
_joined_op(op) = op isa _MaterializeStep || op === (+) || op === (-)
function _joined_value(ctx::_JoinedContext, op, args)
    op isa _MaterializeStep && return length(args) == 1 ? only(args) : nothing
    # `A + λ * I` is no elementwise sum.
    all(a -> (T = ctx.type_of(a); T isa DataType && T <: _JoinedArray), args) || return nothing
    Expr(:call, GlobalRef(Base.Broadcast, :broadcasted),
         GlobalRef(@__MODULE__, op === (+) ? :_joined_plus : :_joined_minus), args...)
end
function _joined_step(ctx::_JoinedContext, statement)
    Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol || return nothing
    name, call = statement.args
    j = _nonalloc_step_index(call, length(ctx.prog.ops))
    j !== nothing && _joined_op(ctx.prog.ops[j]) && ctx.prog.caches[j] isa Base.RefValue || return nothing
    # The loop has the entries of the step's buffer. A typed local whose assignment
    # converts them has others: `p::Vector{Int} = x + w` of `Float64` entries. Between
    # two float types the conversion is a step too (`_nonalloc_convert_declared!`).
    _nonalloc_holds_buffer(ctx.prog, name, j) || return nothing
    value = _joined_value(ctx, ctx.prog.ops[j], @view call.args[4:end])
    value === nothing && return nothing
    A = _nonalloc_slot_value(eltype(ctx.prog.caches[j]))
    A isa DataType && A <: Union{Vector{<:Base.IEEEFloat},Matrix{<:Base.IEEEFloat}} && isconcretetype(A) &&
        !_symbol_in(name, ctx.apart) || return nothing
    # A number among its operands may come from a call that writes.
    _joined_writes(ctx, value) && return nothing
    vectors, reads = Symbol[], Set{Symbol}()
    fits() = !isempty(vectors) && all(v -> ctx.axes[v] == ndims(A), vectors)
    _joined_operand!(vectors, reads, ctx, value) &&
        return fits() ? _JoinedNode(name, value, statement, A, eltype(A), unique!(vectors), reads) : nothing
    # A part of the step may run ahead: not all of it, and not where the rest
    # would only copy that part.
    call = _joined_call(ctx, value)
    (ctx.whole === nothing || _symbol_in(name, ctx.whole) || call === nothing || _joined_ahead(first(call))) &&
        return nothing
    _joined_known(ctx, value) || return nothing
    calls = _JoinedAhead[]
    rest = _joined_split!(calls, ctx, value)
    empty!(vectors); empty!(reads)
    !isempty(calls) && _joined_operand!(vectors, reads, ctx, rest) || return nothing
    filter!(v -> all(c -> c.name !== v, calls), vectors)
    isempty(vectors) && return nothing
    foreach(c -> (append!(vectors, c.vectors); union!(reads, c.reads)), calls)
    fits() ? _JoinedNode(name, rest, statement, A, eltype(A), unique!(vectors), reads, calls, value) : nothing
end

# The sums in `ex` become nodes of their own, read by a new name. Only sums that
# run exactly once: not those in a branch, a loop or a function, where `dot` may
# also throw what the author's condition keeps from running. And beside an
# operand that may write, only those of steps in `private`, which it cannot reach
# (`nothing`: any).
_joined_sums!(nodes, ctx::_JoinedContext, ex; beside = false, private = ctx.private) = ex
function _joined_sums!(nodes, ctx::_JoinedContext, ex::Expr; beside = false, private = ctx.private)
    ex.head in (:(=), :return, :call, :ref, :tuple, :., :parameters, :kw, :vect) || return ex
    node = _joined_sum(ctx, ex)
    if node !== nothing
        beside && private !== nothing && !(node.vectors ⊆ private) && return ex
        push!(nodes, node)
        return node.name
    end
    beside |= any(a -> _joined_writes(ctx, a), ex.args)
    # A step's own operands: a broadcast there is lazy.
    Expr(ex.head, _vector(a -> _joined_sums!(nodes, ctx, a; beside, private), Any, ex.args)...)
end
# Fill `ctx.private`: a step that any other statement mentions is not.
function _joined_private!(ctx::_JoinedContext, statements, definitions)
    handed_on = Set{Symbol}()
    for statement in statements
        node = _joined_step(ctx, statement)
        if node !== nothing && haskey(definitions, node.name)
            push!(ctx.private, node.name)
        elseif !_joined_same(ctx, statement)
            rest = _joined_sums!(_JoinedNode[], ctx, statement; private = nothing)
            foreach(v -> push!(handed_on, _joined_name(ctx, v)), _nonalloc_mentions!(Set{Symbol}(), rest))
        end
    end
    setdiff!(ctx.private, handed_on)
    ctx
end
# Whether an operand may write memory. A branch does only if a part of it does.
function _joined_writes(ctx::_JoinedContext, ex)
    parts = Any[]
    _sweep_effects(_joined_unbranched!(parts, ex), ctx.prog, ctx.recipes) || any(a -> _joined_writes(ctx, a), parts)
end
_joined_unbranched!(parts, ex) = ex
_joined_unbranched!(parts, ex::Expr) = ex.head in (:if, :elseif, :&&, :||, :block) ?
    (append!(parts, ex.args); nothing) : Expr(ex.head, _vector(a -> _joined_unbranched!(parts, a), Any, ex.args)...)
function _joined_sum(ctx::_JoinedContext, ex)
    Meta.isexpr(ex, :call) && length(ex.args) in 2:3 && ex.args[1] isa GlobalRef || return nothing
    f = _nonalloc_callee(ex.args[1], ctx.prog.ops)
    if f === Base.sum && length(ex.args) == 2
        x = ex.args[2]
        # The view a reduction reads its operand's buffer through.
        Meta.isexpr(x, :call, 3) && x.args[1] == GlobalRef(@__MODULE__, :_reduced_broadcast_view) &&
            (x = x.args[2])
        x isa Symbol || return nothing
        vectors = Symbol[_joined_name(ctx, x)]
        value = only(vectors)
    elseif f === Base.sum && length(ex.args) == 3 && ex.args[3] isa Symbol &&
            _identical_in(_nonalloc_callee(ex.args[2], ctx.prog.ops), (abs2, abs, identity))
        # `sum(abs2, x)`. For any other function the sum over nothing throws.
        vectors = Symbol[_joined_name(ctx, ex.args[3])]
        value = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), ex.args[2], only(vectors))
    elseif f === LinearAlgebra.dot && length(ex.args) == 3 && all(a -> a isa Symbol, ex.args[2:3])
        vectors = Symbol[_joined_name(ctx, a) for a in ex.args[2:3]]
        value = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted),
            GlobalRef(@__MODULE__, :_joined_product), vectors...)
    else
        return nothing
    end
    joins = f === LinearAlgebra.dot ? _JoinedVector : _JoinedArray
    all(v -> (A = ctx.type_of(v); A isa DataType && A <: joins && eltype(A) <: Base.IEEEFloat), vectors) ||
        return nothing
    T = ctx.type_of(ex)
    T isa DataType && T <: Base.IEEEFloat || return nothing
    name = gensym(:joined_total)
    ctx.typed[name] = T
    _JoinedNode(name, value, ex, nothing, T, unique!(vectors), Set{Symbol}())
end

# --- checks that the types answer ---------------------------------------------

# An unread `e = exp.(w)` or `p = logistic.(x)` leaves a question in its place
# (`_rw_unread_broadcast`, `_rw_stored_logistic`): can no entry throw, and do the
# sizes meet? As a branch it keeps its place, between two loops that would join.
# The types of this program answer the first part. What is left is a call that
# reads sizes, whose order is free, and nothing where one array gives them all.
function _nonalloc_known_checks!(prog::_StepProgram, types::Dict{Symbol,Any}, constants, body::Expr)
    any(statement -> _size_question(statement) !== nothing, body.args) || return body
    definitions = _nonalloc_all_definitions(body)
    typed = _nonalloc_step_types(prog, types, definitions)
    args = Any[]
    for statement in body.args
        question = _size_question(statement)
        if question !== nothing
            name, operands = question
            given = Any[_nonalloc_static_type(x, typed, definitions, constants, prog.ops) for x in operands]
            if !(nothing in given) && Base.promote_op(_sizes_decide, given...) === Val{true}
                b = last(operands)
                checked = _names_alone(b, definitions) && _arrays_in(last(given)) <= 1 ? nothing :
                    Expr(:call, GlobalRef(@__MODULE__, :_checked_sizes), b)
                name === nothing && checked === nothing && continue
                statement = Expr(:(=), something(name, gensym(:sizes)), checked)
            end
        end
        push!(args, statement)
    end
    before = _nonalloc_cache_reads!(Set{Int}(), body)
    body = Expr(:block, args...)
    # The array that the other answer would have filled.
    for j in setdiff(before, _nonalloc_cache_reads!(Set{Int}(), body))
        prog.caches[j] = nothing
    end
    body
end
_sizes_decide(operands...) = Val(_rw_sizes_decide(operands...))
@inline _checked_sizes(b) = (_rw_sizes_meet(b); nothing)

# `if question(operands...) nothing else <materialize> end`, perhaps the value of a
# name: that name or `nothing`, and the operands. Each may name its value on the way
# (`_rw_twice`), also for a later one.
function _size_question(statement)
    name, ex = Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol ?
        (statement.args[1], statement.args[2]) : (nothing, statement)
    Meta.isexpr(ex, :if, 3) && ex.args[2] === nothing && Meta.isexpr(ex.args[1], :call) || return nothing
    asked = ex.args[1].args
    asked[1] == GlobalRef(@__MODULE__, :_rw_only_sizes) ||
        asked[1] == GlobalRef(@__MODULE__, :_rw_skip_logistic) || return nothing
    values, operands = Dict{Symbol,Any}(), Any[]
    for operand in asked[2:end]
        if Meta.isexpr(operand, :block, 2) && Meta.isexpr(operand.args[1], :local, 1) &&
                Meta.isexpr(operand.args[1].args[1], :(=), 2)
            own, value = operand.args[1].args[1].args
            own isa Symbol && operand.args[2] === own || return nothing
            operand = values[own] = _joined_replace(value, values)
        else
            operand = _joined_replace(operand, values)
        end
        push!(operands, operand)
    end
    name, operands
end
# Whether `b` is a broadcast of named arrays and numbers alone: then nothing but
# its sizes can throw, or write. A name with several values may have none.
_names_alone(b, definitions) = b isa Number ||
    b isa Symbol && !(get(definitions, b, nothing) isa _AssignedValues) ||
    Meta.isexpr(b, :call) && _rw_is_broadcasted(_rw_resolve(b.args[1], @__MODULE__)) &&
        _all_of(a -> _names_alone(a, definitions), b.args[3:end])
# How many arrays give the sizes of a broadcast of this type.
_arrays_in(::Type{<:Broadcast.Broadcasted{<:Any,<:Any,<:Any,A}}) where {A} = sum(_arrays_in, fieldtypes(A); init = 0)
_arrays_in(::Type{<:Number}) = 0
_arrays_in(::Type) = 1

# --- the statements in their new order ----------------------------------------

function _joined_context(prog, types, recipes, constants, body, definitions; whole = nothing)
    typed = copy(types)
    for (name, value) in definitions
        j = _nonalloc_step_index(value, length(prog.ops))
        j !== nothing && prog.caches[j] isa Base.RefValue || continue
        T = _nonalloc_slot_value(eltype(prog.caches[j]))
        T isa Type && isconcretetype(T) && (typed[name] = _nonalloc_local_type(prog, name, T))
    end
    assigned = Set{Symbol}()
    _index_run_visit(body) do ex
        ex.head === :(=) && ex.args[1] isa Symbol && push!(assigned, ex.args[1])
    end
    type_of = ex -> _nonalloc_static_type(ex, typed, definitions, constants, prog.ops)
    # A typed local whose assignment converts holds a value of its own.
    function keeps(name, value)
        T = get(prog.declared, name, nothing)
        T === nothing && return true
        S = type_of(value)
        T isa Type && S isa Type && S <: T
    end
    same = Dict{Symbol,Symbol}(name => value for (name, value) in definitions
        if value isa Symbol && (haskey(definitions, value) || !(value in assigned)) && keeps(name, value))
    _JoinedContext(prog, recipes, type_of, typed, same, Dict{Int,Int}(), Set{Symbol}(),
        _joined_apart(prog, body.args, same), Dict{Symbol,Int}(), whole)
end

"""
    _nonalloc_joined_loops!(prog, types, recipes, constants, body) -> body

`body` with the elementwise steps and the sums over the same vectors in one
loop, or `body` itself when nothing joins.
"""
function _nonalloc_joined_loops!(prog::_StepProgram, types::Dict{Symbol,Any}, recipes,
                                 constants, body::Expr)
    any(_joined_op, prog.ops) || return body
    definitions = _nonalloc_table_definitions(body)
    ctx = _joined_context(prog, types, recipes, constants, body, definitions; whole = Set{Symbol}())
    _joined_private!(ctx, body.args, definitions)
    written = _joined_early_sums(ctx, body.args, definitions)
    statements, joined = Any[], false
    first_ = 1
    for (k, statement) in pairs(written)
        k == lastindex(written) || _joined_barrier(statement, ctx, definitions) || continue
        joined |= _joined_segment!(statements, ctx, written, first_:k, definitions)
        first_ = k + 1
    end
    joined || return body
    before = _nonalloc_cache_reads!(Set{Int}(), body)
    body = Expr(:block, statements...)
    # A cached reshape reads the slot of its owner's buffer.
    _index_run_visit(body) do ex
        ex.head === :call && first(ex.args) == GlobalRef(@__MODULE__, :_array_header!) || return
        i = _table_slot(ex.args[4], _CACHES_ARG)
        haskey(ctx.moved, i) && (ex.args[4] = Expr(:ref, _CACHES_ARG, ctx.moved[i]))
    end
    # A step that is now an entry of a loop holds no buffer. The slot of a lane
    # does: its read joins the body after this pass (`_nonallocating_program`).
    for j in setdiff(before, _nonalloc_cache_reads!(Set{Int}(), body))
        prog.caches[j] = nothing
    end
    body
end

# The matrices that a row sweep may take later (`_nonalloc_sweeps!`): broadcasts
# that a running sum or an `hcat` reads or that read one, over any number of
# steps, and those that a sum of each row reads beside gathered rows. `same` has
# the second names.
function _joined_apart(prog::_StepProgram, statements, same)
    first_name(x) = haskey(same, x) ? first_name(same[x]) : x
    mentions(ex) = Set{Symbol}(first_name(x) for x in _nonalloc_mentions!(Set{Symbol}(), ex))
    apart = Set{Symbol}()
    links = [(link.name, link.kind, mapreduce(mentions, union!, link.args; init = Set{Symbol}()))
             for link in map(s -> _sweep_link(prog, s), statements) if link !== nothing]
    names = Set{Symbol}(name for (name, _, _) in links)
    if any(op -> op === _GatherStep(), prog.ops)
        step_of(s) = Meta.isexpr(s, :(=), 2) ? _nonalloc_step_index(s.args[2], length(prog.ops)) : nothing
        # A vector beside the gathered rows joins as before.
        matrices = Set{Symbol}(s.args[1] for s in statements if step_of(s) !== nothing && s.args[1] isa Symbol &&
            prog.caches[step_of(s)] isa Base.RefValue && _nonalloc_slot_value(eltype(prog.caches[step_of(s)])) <: Matrix)
        for s in statements
            j = step_of(s)
            j !== nothing && prog.ops[j] === _RowReduceStep(sum, 2) && union!(apart, intersect(mentions(s.args[2]), matrices))
        end
    end
    known = -1
    while known != length(apart)
        known = length(apart)
        for (name, kind, reads) in links
            kind === :broadcast && !(name in apart) && isdisjoint(reads, apart) && continue
            push!(apart, name)
            union!(apart, intersect(reads, names))
        end
    end
    apart
end

# Whether a statement keeps its place: it may write memory, or it gives a value
# to a name that has several. A declaration (`local lp::Float64`) does neither.
_joined_barrier(statement, ctx::_JoinedContext, definitions) =
    !(statement isa LineNumberNode || Meta.isexpr(statement, :local)) &&
    (_sweep_barrier(statement, ctx.prog, ctx.recipes) || !_symbol_haskey(definitions, statement.args[1]))

# The statements, with each sum that stands behind one that may write memory
# taken to the first such statement after its vectors are filled. Only a sum of
# steps' own buffers moves, and only if every other statement up to there reads
# them by entry alone: then nothing can have changed them.
function _joined_early_sums(ctx::_JoinedContext, statements, definitions)
    barriers = [k for (k, s) in pairs(statements) if _joined_barrier(s, ctx, definitions)]
    isempty(barriers) && return statements
    made = Dict{Symbol,Int}()     # a step's position
    exposed = Set{Symbol}()       # steps whose buffer a statement may have handed on
    before = Dict{Int,Vector{Any}}()
    out = collect(Any, statements)
    for (k, statement) in pairs(statements)
        node = _joined_step(ctx, statement)
        if node !== nothing && haskey(definitions, node.name)
            made[node.name] = k
            continue
        end
        _joined_same(ctx, statement) && continue
        sums = _JoinedNode[]
        rest = _joined_sums!(sums, ctx, statement)
        for v in _nonalloc_mentions!(Set{Symbol}(), rest)
            push!(exposed, _joined_name(ctx, v))
        end
        stay = Dict{Symbol,Any}(node.name => node.statement for node in sums)
        for node in sums
            all(v -> haskey(made, v) && !(v in exposed), node.vectors) || continue
            at = searchsortedfirst(barriers, maximum(v -> made[v], node.vectors))
            at <= length(barriers) && barriers[at] < k || continue
            push!(get!(Vector{Any}, before, barriers[at]), Expr(:(=), node.name, node.statement))
            delete!(stay, node.name)
            definitions[node.name] = node.statement
        end
        length(stay) == length(sums) || (out[k] = _joined_replace(rest, stay))
    end
    isempty(before) && return statements
    moved = Any[]
    for (k, statement) in pairs(out)
        append!(moved, get(before, k, ()))
        push!(moved, statement)
    end
    moved
end
_joined_replace(ex, by) = ex isa Symbol ? get(by, ex, ex) :
    ex isa Expr ? Expr(ex.head, _vector(a -> _joined_replace(a, by), Any, ex.args)...) : ex

# Order the statements at `range`, all pure but the last, into levels: what
# needs no loop, the first loops, what needs their results, the next loops.
function _joined_segment!(statements, ctx::_JoinedContext, all_, range, definitions)
    nodes = _JoinedNode[]
    steps = Dict{Symbol,Int}()
    # In the order written: a node, or another statement with its sums taken out.
    order = Any[]
    for k in range
        known = length(nodes)
        statement = _joined_sums!(nodes, ctx, all_[k])
        append!(order, known+1:length(nodes))
        node = k == last(range) ? nothing : _joined_step(ctx, statement)
        if node !== nothing && haskey(definitions, node.name)
            push!(nodes, node)
            steps[node.name] = length(nodes)
            push!(order, length(nodes))
        else
            push!(order, statement)
        end
    end
    length(nodes) >= 2 || (append!(statements, @view all_[range]); return false)

    # Loops of one size: linked by a common vector.
    size_of = Dict{Symbol,Symbol}()
    function representative(v)
        while get(size_of, v, v) !== v
            v = size_of[v]
        end
        v
    end
    for node in nodes
        root = representative(first(node.vectors))
        for v in (node.array === nothing ? node.vectors : [node.vectors; node.name])
            other = representative(v)
            other === root || (size_of[other] = root)
        end
    end
    family(node) = representative(first(node.vectors))

    # `level[name]` is the loop that gives `name`, or after which it is known.
    level = Dict{Symbol,Int}()
    levels = Int[]
    known(names) = maximum(n -> get(level, _joined_name(ctx, n), 0), names; init = 0)
    for item in order
        if item isa Int
            node = nodes[item]
            here = max(1, known(node.reads) + 1)
            for v in node.vectors
                own = get(steps, v, 0)
                same = own != 0 && family(nodes[own]) === family(node) && !any(c -> v in c.vectors, node.ahead)
                here = max(here, same ? level[v] : get(level, v, 0) + 1)
            end
            level[node.name] = here
        else
            names = _nonalloc_mentions!(Set{Symbol}(), item)
            here = known(names)
            name = _assignment_symbol(item)
            name === nothing || haskey(ctx.same, name) || (level[name] = here)
        end
        push!(levels, here)
    end
    deepest = maximum(levels)
    levels[end] = deepest     # The last statement may write memory: it stays last.

    groups = Dict{Tuple{Int,Symbol},Vector{Int}}()
    for (item, here) in zip(order, levels)
        item isa Int && push!(get!(Vector{Int}, groups, (here, family(nodes[item]))), item)
    end
    # A step of which a part would run ahead for nothing stays whole.
    alone = [nodes[only(g)].name for g in values(groups) if length(g) == 1 && !isempty(nodes[only(g)].ahead)]
    if !isempty(alone)
        union!(ctx.whole, alone)
        return _joined_segment!(statements, ctx, all_, range, definitions)
    end
    any(g -> length(g) >= 2, values(groups)) || (append!(statements, @view all_[range]); return false)

    # An array that anything but its own loop reads is stored.
    stored = Set{Symbol}()
    note(names) = foreach(n -> push!(stored, _joined_name(ctx, n)), names)
    for item in order
        item isa Int || _symbol_haskey(steps, _joined_second(ctx, item)) || note(_nonalloc_mentions!(Set{Symbol}(), item))
    end
    for k in last(range)+1:length(all_)
        note(_nonalloc_mentions!(Set{Symbol}(), all_[k]))
    end
    for ((here, _), group) in groups, item in group
        note(nodes[item].reads)
        for v in nodes[item].vectors
            get(level, v, 0) == here && length(group) >= 2 && haskey(steps, v) && steps[v] in group || push!(stored, v)
        end
    end
    for here in 0:deepest
        for key in sort!([key for key in keys(groups) if key[1] == here])
            _joined_group!(statements, ctx, nodes[groups[key]], stored)
        end
        for (item, at) in zip(order, levels)
            at == here && !(item isa Int) || continue
            # A second name of an array that is not stored has no reader left.
            array = _joined_second(ctx, item)
            _symbol_haskey(steps, array) && !_symbol_in(array, stored) && continue
            push!(statements, item)
        end
    end
    true
end

# One loop's statements: its buffers, the loop, and the names of its results. A
# writer (`_into_joined`) gives the `destination` of the one stored array.
function _joined_group!(statements, ctx::_JoinedContext, group::Vector{_JoinedNode}, stored;
                        destination = nothing)
    if length(group) == 1 && destination === nothing
        node = only(group)
        push!(statements, node.array === nothing ? Expr(:(=), node.name, node.statement) : node.statement)
        return
    end
    here(name) = GlobalRef(@__MODULE__, name)
    steps, sums = filter(n -> n.array !== nothing, group), filter(n -> n.array === nothing, group)
    place = Dict{Symbol,Int}(node.name => k for (k, node) in pairs(steps))
    vectors = unique!(Symbol[v for node in group for v in node.vectors if !haskey(place, v)])
    # A buffer step takes every value its loop reads (`_CollectStep`): one it
    # aliases, or one that a gradient is taken in.
    names = keys(ctx.typed)
    ahead = Set{Symbol}(call.name for node in group for call in node.ahead)
    others = sort!([v for v in union((node.reads for node in group)...) if v in names && !(v in vectors)])
    rows, result = gensym(:joined_rows), gensym(:joined)
    operands = Any[]
    types(nodes) = Tuple{(_joined_type!(operands, statements, ctx, node.value, place) for node in nodes)...}
    loop = _JoinedLoop{types(steps),Tuple{(node.T for node in steps)...},
                       types(sums),Tuple{(node.T for node in sums)...}}()
    entries = Expr(:call, here(:_joined_length), vectors...)
    destination === nothing || (entries = Expr(:call, here(:_into_rows), destination, entries))
    push!(statements, Expr(:(=), rows, entries))
    for (k, node) in enumerate(group), call in node.ahead
        _joined_ahead!(statements, ctx, call, view(group, 1:k), place, rows)
    end
    sized = _vector(x -> _symbol_in(x, vectors) || _symbol_in(x, ahead) ? x : nothing, Any, operands)
    arrays = _vector(Any, enumerate(steps)) do (k, node)
        node.name in stored || return nothing
        D = ndims(node.array)
        lengths = [Expr(:call, here(:_joined_rows_of), loop, Val(k), Val(axis), rows, sized...) for axis in 1:D]
        if destination !== nothing
            # A writer supplies the only stored array. Check even when one
            # of the sources expands from a singleton before any inbounds store.
            push!(statements, Expr(:call, here(:_into_check_axes), destination,
                                   Expr(:call, GlobalRef(Base, :CartesianIndices), Expr(:tuple, lengths...))))
            return destination
        end
        j = _step!(ctx.prog, _CollectStep{node.T,D}(), _nonalloc_slot(node.array))
        ctx.moved[_nonalloc_step_index(node.statement.args[2], length(ctx.prog.ops))] = j
        buffer = gensym(:joined_array)
        push!(statements, Expr(:(=), buffer, _step_call(j, lengths..., vectors..., others...)))
        buffer
    end
    push!(statements, Expr(:(=), result, Expr(:call, here(:_joined_run!), loop, rows, arrays..., operands...)))
    for (k, node) in pairs([steps; sums])
        node.array === nothing || node.name in stored || continue
        push!(statements, Expr(:(=), node.name, Expr(:call, GlobalRef(Core, :getfield), result, k)))
    end
end
# The statements that fill the array of a call that runs ahead of a loop, which is
# a loop of its own. `written` has the nodes of the later loop up to the step that
# reads the array, `place` its steps and `rows` the name of its length.
function _joined_ahead!(statements, ctx::_JoinedContext, call::_JoinedAhead, written, place, rows)
    here(name) = GlobalRef(@__MODULE__, name)
    arrays = Set{Symbol}(v for node in written for v in node.vectors)
    vectors(xs) = _vector(x -> _symbol_in(x, arrays) ? x : nothing, Any, xs)
    read = Any[]
    types(nodes) = Tuple{(_joined_type!(read, Any[], ctx, node.whole, place) for node in nodes)...}
    upto = _JoinedLoop{types(filter(n -> n.array !== nothing, written)),Tuple{},
                       types(filter(n -> n.array === nothing, written)),Tuple{}}()
    operands = Any[]
    E = _joined_type!(operands, statements, ctx, call.value, Dict{Symbol,Int}())
    T, D = eltype(call.array), ndims(call.array)
    loop = _JoinedLoop{Tuple{E},Tuple{T},Tuple{},Tuple{}}()
    n, buffer, result = gensym(:joined_rows), gensym(:joined_array), gensym(:joined)
    push!(statements, Expr(:(=), n, Expr(:call, here(:_joined_ahead_rows), upto, rows,
        Expr(:call, here(:_joined_length), call.vectors...), vectors(read)...)))
    # The array has its own size, also where nothing is computed.
    lengths = [Expr(:call, here(:_joined_rows_of), loop, Val(1), Val(axis), rows, vectors(operands)...) for axis in 1:D]
    j = _step!(ctx.prog, _CollectStep{T,D}(), _nonalloc_slot(call.array))
    others = sort!([v for v in call.reads if haskey(ctx.typed, v) && !(v in call.vectors)])
    push!(statements, Expr(:(=), buffer, _step_call(j, lengths..., call.vectors..., others...)))
    push!(statements, Expr(:(=), result, Expr(:call, here(:_joined_run!), loop, n, buffer, operands...)))
    push!(statements, Expr(:(=), call.name, Expr(:call, GlobalRef(Core, :getfield), result, 1)))
end
# Not `==`, for which `f(1)` and `f(1.0)` are one expression.
_joined_alike(a, b) = a === b
_joined_alike(a::Expr, b::Expr) = a.head === b.head && length(a.args) == length(b.args) &&
    all(splat(_joined_alike), zip(a.args, b.args))
# The type of an elementwise expression in a loop whose steps are at `place`.
# Its vectors and numbers join `operands`; `statements` compute what comes first.
function _joined_type!(operands, statements, ctx::_JoinedContext, ex, place)
    type(x) = _joined_type!(operands, statements, ctx, x, place)
    function operand(x)
        k = findfirst(y -> _joined_alike(y, x), operands)
        k === nothing && (push!(operands, x); k = length(operands))
        _JoinedOperand{k}
    end
    if ex isa Symbol
        ex = _joined_name(ctx, ex)
        haskey(place, ex) && return _JoinedEntry{place[ex]}
    end
    ex isa _JoinedNumber && return _JoinedLiteral{ex}
    call = _joined_call(ctx, ex)
    if call === nothing
        T = ctx.type_of(ex)
        Base.issingletontype(T) || return operand(ex)
        return _JoinedLiteral{T <: Union{Ref,AbstractArray{<:Any,0}} ? T.instance[] : T.instance}
    end
    f = first(call)
    f === Base.literal_pow &&
        return _JoinedCall{f,Tuple{_JoinedLiteral{^},type(ex.args[4]),_JoinedLiteral{Val(ex.args[5].args[2])}}}
    _nonalloc_callee(ex.args[1], ctx.prog.ops) === _rw_shared ||
        return _JoinedCall{f,Tuple{map(type, ex.args[3:end])...}}
    # What `_rw_shared` does, with each of its numbers computed once.
    numbers = map(ex.args[5:end]) do x
        x isa Union{Symbol,GlobalRef,Number} && return x
        name = gensym(:joined_number)
        push!(statements, Expr(:(=), name, x))
        name
    end
    outer = _vector(Any, _zip(ex.args[5:end], numbers)) do (x, number)
        T = ctx.type_of(x)
        Base.issingletontype(T) ? _JoinedLiteral{T.instance} :
            number isa Number ? _JoinedLiteral{number} : operand(number)
    end
    shared = operand(Expr(:call, GlobalRef(@__MODULE__, :_RwFn), Expr(:call, ex.args[3], numbers...)))
    _JoinedCall{f,Tuple{type(ex.args[4]),outer...,shared}}
end
