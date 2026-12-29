# ------------------------------------------ a dotted softplus as a vector loop
#
# `log1pexp.(x)`, and every other spelling of a softplus with dots, takes one
# entry at a time in Base's broadcast loop: Base's `log1p` has branches. Where
# such a call makes its array by itself, a prepared kernel computes it with the
# vector softplus (shared_softplus.jl), as a summed plate's cells do and as a
# program with reused arrays does: a gradient over 1000 entries took a fifth of
# the instructions. The values differ from the source's in the last digits: from
# `LogExpFunctions.log1pexp` by one step in most such places and by two at a
# few arguments just above zero, where that function computes `log1p(exp(x))`
# and the vector softplus `x + log1p(exp(-x))`.
#
# `_vector_tails` puts `_vector_materialize` in place of the call, so it is in
# the body `code_expr` shows and in no body that a derivative is taken of.
# Enzyme applied to the prepared kernel itself runs the source's call
# (`within_autodiff()`).

# The twin of a softplus function, or of a helper the stable rewrites write for
# one (`_rk_log_of.(logistic, x)`), called with dots on `arguments`; `nothing`
# where it has none on this process's CPU.
function _vector_dotted_twin(f, arguments)
    twin = _vector_softplus_twin(f)
    twin === nothing || return getglobal(@__MODULE__, twin)
    _vector_doubles() < _VECTOR_SOFTPLUS_DOUBLES && return nothing
    _vector_helper_twin(f, Any[_vector_dotted_callee(a) for a in arguments])
end
# A dotted helper call holds the function it is given in an `_RwFn`.
_vector_dotted_callee(a) = Meta.isexpr(a, :call, 2) && _vector_log_callee(a.args[1]) === _RwFn ? a.args[2] : a
# The step that fills a reused array reads its operands directly for them too.
@inline _prefer_direct_function(::Union{map(typeof, _RK_VECTOR_HELPERS)...}) = true

# Each twin with the function it stands for and the number of its operands.
const _VECTOR_TWIN_SOURCES = (
    map(row -> (getglobal(@__MODULE__, row[2]), row[1], 1), _vector_softplus_twins())...,
    map(row -> (row[2], row[1], row[3] + 1), _VECTOR_HELPER_TWINS)...)
@inline _vector_twin_source(twin) = _vector_twin_row(twin, _VECTOR_TWIN_SOURCES)
@inline _vector_twin_row(twin, ::Tuple{}) = (twin, twin, -1)
@inline _vector_twin_row(twin, rows::Tuple) =
    twin === first(rows)[1] ? first(rows) : _vector_twin_row(twin, Base.tail(rows))
# Whether the lazy call is the one the twin was chosen for. An author's own
# `Base.broadcasted` method for the function may answer with another call.
@inline function _vector_twin_applies(twin, bc)
    _, source, operands = _vector_twin_source(twin)
    bc.f === source && length(bc.args) == operands
end

# The twin of the function that the lazy call `ex` applies, or `nothing`.
function _vector_lazy_twin(ex)
    Meta.isexpr(ex, :call) && length(ex.args) >= 3 && _rw_is_broadcasted(_vector_log_callee(ex.args[1])) ||
        return nothing
    f = _vector_log_callee(ex.args[2])
    twin = f === nothing ? nothing : _vector_dotted_twin(f, @view ex.args[3:end])
    twin === nothing && return nothing
    # Read before the loop runs, as `_materialize_direct!` needs it.
    _vector_folds()
    GlobalRef(@__MODULE__, nameof(twin))
end

function _vector_broadcast(ex::Expr)
    Meta.isexpr(ex, :call, 2) && ex.args[1] == GlobalRef(@__MODULE__, :_native_broadcast_materialize) ||
        return nothing
    twin = _vector_lazy_twin(ex.args[2])
    twin === nothing ? nothing : Expr(:call, GlobalRef(@__MODULE__, :_vector_materialize), twin, ex.args[2])
end

# A program with reused arrays, with the same choice in each step that fills an
# array with such a call. A softplus the source names has its twin already
# (`_decompose_broadcast`); a helper is written into the finished steps.
_vector_steps(ex, ops) = ex
function _vector_steps(ex::Expr, ops)
    ex.head in _RW_OPAQUE && return ex
    args = Any[_vector_steps(a, ops) for a in ex.args]
    step = length(ex.args) == 4 ? _nonalloc_step_index(ex, length(ops)) : nothing
    if step !== nothing && _unresized(ops[step]) isa _MaterializeStep
        twin = _vector_lazy_twin(ex.args[4])
        twin === nothing || (args[4] = Expr(:call, GlobalRef(@__MODULE__, :_vector_lazy), twin, args[4]))
    end
    any(i -> args[i] !== ex.args[i], eachindex(args)) ? Expr(ex.head, args...) : ex
end
@inline _vector_lazy(twin, x) = x
@inline _vector_lazy(twin, bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}) =
    _vector_twin_applies(twin, bc) && _vector_safe_arguments(bc.args) ?
        Base.Broadcast.Broadcasted(bc.style, twin, bc.args, bc.axes) : bc

# From how many entries on the vector loop is used. Over fewer, Base's loop was
# the faster one: with eight doubles in a vector one entry took 45 ns against
# 32 ns and four were level. With four doubles, where the last entries run one
# at a time, four took 558 instructions against 742, five 870 against 888 and
# seven 1,292 against 1,180 (Julia 1.10.12).
# It is one number for every processor. A call that asked `_vector_folds` would
# hold a call dispatched at run time, which `type_stability = :error` refuses,
# and a saved kernel's numbers could depend on whether the process has asked.
const _VECTOR_LEAST = 4
# Whether an instantiated call that holds a twin runs the source's function
# after all: over too few entries, and where an operand is spread in a way that
# leaves the loop scalar. A fresh and a reused array ask the same question, so
# equal calls give equal numbers. Enzyme over a program with reused arrays
# differentiates the twin at every length.
@inline _vector_refused(ready) = _vector_twin_source(ready.f)[3] >= 0 && !EnzymeCore.within_autodiff() &&
    !(length(ready) >= _VECTOR_LEAST && _cell_broadcast_eltype(ready) === Float64 &&
      _vector_spreads(axes(ready), ready.args))
@inline _vector_source_call(bc) =
    Base.Broadcast.Broadcasted(bc.style, _vector_twin_source(bc.f)[2], bc.args, bc.axes)
# A step's fresh array.
@inline _vector_fresh(bc) = Base.Broadcast.materialize(bc)
@inline function _vector_fresh(bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
    _vector_twin_source(bc.f)[3] >= 0 || return Base.Broadcast.materialize(bc)
    ready = Base.Broadcast.instantiate(bc)
    _vector_refused(ready) ? Base.Broadcast.materialize(_vector_source_call(ready)) :
        Base.Broadcast.materialize(ready)
end

# The call's array: the vector loop where every operand is a number or one of
# Julia's own arrays, or arithmetic of these that leaves the loop vector code
# (`_vector_safe_operand`), and the source's call anywhere else.
@inline _vector_materialize(twin, x) = _native_broadcast_materialize(x)
@inline _vector_materialize(twin, bc::Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{0}}) =
    _native_broadcast_materialize(bc)
@inline function _vector_materialize(twin::F,
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}) where {F}
    bc.axes === nothing && _vector_twin_applies(twin, bc) && _vector_safe_arguments(bc.args) &&
        !EnzymeCore.within_autodiff() ||
        return _native_broadcast_materialize(bc)
    ready = Base.Broadcast.instantiate(Base.Broadcast.Broadcasted(bc.style, twin, bc.args, nothing))
    _vector_refused(ready) && return _native_broadcast_materialize(bc)
    dest = similar(ready, Float64)
    _vector_reads(axes(ready), ready.args) ? _materialize_direct!(dest, ready) :
        copyto!(dest, Base.Broadcast.preprocess(nothing, ready))
end
@inline @generated _vector_safe_arguments(args::Tuple) = _vector_safe_broadcast(args.parameters)

# Whether each array is read at the result's own index.
@inline _vector_reads(ax, ::Tuple{}) = true
@inline _vector_reads(ax, args::Tuple) =
    _vector_reads(ax, first(args)) && _vector_reads(ax, Base.tail(args))
@inline _vector_reads(ax, ::Union{Number,Ref,AbstractArray{<:Any,0}}) = true
@inline _vector_reads(ax, x::AbstractArray) = axes(x) == ax
@inline _vector_reads(ax, bc::Base.Broadcast.Broadcasted) = _vector_reads(ax, bc.args)
# The same, or one entry spread over a vector: Base's loop is vector code there
# too (1000 entries with `prepare`: 17,300 cycles, 41,700 with the source's
# function). A column spread over a matrix of 1000 by 4 leaves it scalar (with
# reused arrays 383,000 cycles, 172,000 with the source's function).
@inline _vector_spreads(ax, ::Tuple{}) = true
@inline _vector_spreads(ax, args::Tuple) =
    _vector_spreads(ax, first(args)) && _vector_spreads(ax, Base.tail(args))
@inline _vector_spreads(ax, x) = _vector_reads(ax, x)
@inline _vector_spreads(ax::Tuple{Any}, x::AbstractVector) = axes(x) == ax || length(x) == 1
@inline _vector_spreads(ax, bc::Base.Broadcast.Broadcasted) = _vector_spreads(ax, bc.args)
