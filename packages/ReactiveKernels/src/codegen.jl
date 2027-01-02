# Lowering a Plan to ordinary straight-line Julia, the optional AST-transform
# boundary, and final RGF compilation into a PreparedKernel.
#
# Operations are *not* referenced as globals in the generated code (that would
# be fragile under world age; gist §9). Instead the generated function takes
# two positional tuples, one entry per lowered recipe each: `__constants__`
# holds the values of the bound constants (`_BoundConstant` recipes), read as
# `x = __constants__[k]`, and `__callables__` the operations the body still
# calls or reads a capture from, called by literal index as
# `y = (__callables__[k])(x)`; every other entry is `nothing`. A recipe whose
# source runs in the body (`inline_sources.jl`) references neither. The
# generated body is closed over nothing and specializes on the concrete
# constant and operation types; the hot path touches no graph object.
# Rebinding replaces the constants tuple alone (`partial_evaluation.jl`).

const _CONSTANTS_ARG = :__constants__
const _CALLABLES_ARG = :__callables__
const _CACHES_ARG = :__caches__
const _CACHE_APPLY_ARG = :__cache_apply__
const _TABLES_ARG = :__tables__

# Names a `@kernel` generates rather than authors: gensyms and the synthesized
# result ports of a computed `return` and of a plate cell's final expression.
_generated_value_name(name::Symbol) =
    name === _KERNEL_RETURN_PORT || name === _KERNEL_PLATE_VALUE_PORT ||
    startswith(String(name), '#')

# A generated name without the counters that differ between builds of one
# program: a gensym's `#<n>` and a value id's long numeric suffix
# (`scale_binding_641723669287000073`). The gensym counter is process-wide, so
# the same model built in a fresh process and in a session that built other
# kernels first numbers its `##checked_call#<n>` differently. Source emitters
# (`jax_source`, `cpp_source`) spell their identifiers from this name, so a
# program emits one text whatever ran before it, and the numbering of repeated
# names (`cell_2`) follows the emission order (snag `cpp-source-names-73c294bc`).
# The body of a keyword function `f` is `#f#<n>`, and `#f#kw_body#<n>` from Julia 1.14 on.
_stable_generated_name(hint) =
    replace(replace(String(Symbol(hint)), r"(#kw_body)?#\d+" => ""), r"_\d{6,}(?=_|$)" => "")

# The value whose name each alias class is shown by: its first-declared member
# with an authored name. A kernel declares its ports before it clones a
# composed child, so the caller's name for a child boundary (the argument it
# passes, the name it assigns the result to) precedes the child's own formal
# and result names. A class with no authored name keeps its canonical value's.
function _class_name_values(g::Graph)
    chosen = Dict{ValueId,ValueId}()
    for (id, value) in g.values
        _generated_value_name(value.name) && continue
        root = canon_id(g, id)
        first = get(chosen, root, nothing)
        (first === nothing || id < first) && (chosen[root] = id)
    end
    chosen
end

# A value's name can be a `gensym` minted by another process: a package image
# keeps the names its kernels were authored with (`##plate_argument#6015`),
# and each process counts its `gensym`s from the start again. Lowering mints
# its scratch locals with `gensym` (so does the `@simd` it expands), and every
# `gensym` begins with `##`, so a value bound under such a name could share
# one variable with a fresh scratch local: the later assignment silently
# replaces the value (snag `in-a-fresh-julia-19d79835`, where an outer plate's
# argument replaced an inner plate's hoisted `1:length(observed)`). A value is
# therefore never bound under a name that begins with `##`; such a name keeps
# one leading `#` (`#plate_argument#6015`).
function _value_local_name(name::Symbol)
    text = String(name)
    startswith(text, "##") ? Symbol('#', lstrip(text, '#')) : name
end

# `Any[f(v) for v in inputs]` without a method instance per input tuple type:
# the comprehension over a recipe's inputs compiled once per arity, so a recipe
# over a hundred bound ports compiled it for its own (`test_wide_prepared_call.jl`).
function _input_list(f, @nospecialize(inputs::Tuple))
    out = Vector{Any}(undef, nfields(inputs))
    for i in eachindex(out)
        out[i] = f(getfield(inputs, i))
    end
    out
end

# The new positions (`moved`) of the operand positions `group` that remain, as
# a tuple. Every plate has its own tuple of shared positions, so a generator
# over one is compiled for each of their lengths.
Base.@nospecializeinfer function _moved_positions(moved::Dict{Int,Int}, @nospecialize(group))
    positions = Int[]
    for position in group
        haskey(moved, position::Int) && push!(positions, moved[position::Int])
    end
    Tuple(positions)
end

# Assign a globally unique source-variable Symbol to every canonical value in
# the plan. User names are diagnostic hints, not binding authority: they may
# collide with one another, with a generated disambiguation such as `a_12`,
# with a hidden argument (`__constants__`, `__callables__`), or with a scratch
# local the lowering mints (`_value_local_name`).
function _varnames(p::Plan)
    g = p.graph
    ids = ValueId[]
    for v in p.have; push!(ids, canon_id(g, v.id)); end
    for r in p.recipes, o in r.outputs; push!(ids, canon_id(g, o.id)); end
    for w in p.want; push!(ids, canon_id(g, w.id)); end
    unique!(ids)
    # Julia 1.10–1.12's @simd expands in the caller's scope. Its loop reads
    # Base.simd_*, zero(n), <, += and nothing. A value bound under one of
    # those names would be captured by the plate program even when the cell
    # never reads it. Disambiguate the local only, keeping the port's name.
    used = Set{Symbol}((_CONSTANTS_ARG, _CALLABLES_ARG, _CACHES_ARG, _CACHE_APPLY_ARG,
                        _TABLES_ARG, :Base, :zero, :<, :+, :nothing))
    out = Dict{ValueId,Symbol}()
    named = _class_name_values(g)
    # Plan order is stable across equivalent graphs; graph IDs are not. Use
    # that order to disambiguate locals without changing compilation identity
    # whenever a composed child receives fresh value IDs.
    for (position, id) in enumerate(ids)
        base = _value_local_name(g.values[get(named, id, id)].name)
        candidate = base
        suffix = 0
        while candidate in used
            candidate = suffix == 0 ? Symbol(base, :_, position) :
                        Symbol(base, :_, position, :_, suffix)
            suffix += 1
        end
        out[id] = candidate
        push!(used, candidate)
    end
    out
end

_embedded_kernel(op) = nothing

# A first-class authored plate keeps its scalar pointwise kernel as compiler
# metadata.  The ordinary call method is a semantic fallback (and is useful to
# low-level consumers); `_lower_with_ops` recognizes the operation and emits
# the fused native loop directly.
struct _AuthoredPlateOp{K,A}
    kernel::K
    # Cold lowering metadata: each tuple names the non-atomic arguments of an
    # absorbed plate. Its original broadcast domain must still be valid even
    # when a later plate adds axes (or the scalar body ignores an argument).
    axis_checks::Tuple
end
_AuthoredPlateOp{K,A}(kernel::K) where {K,A} =
    _AuthoredPlateOp{K,A}(kernel, ())

# Every plate cell's kernel has a type of its own (its operation table is
# among its parameters), and a constructor call compiles once per concrete
# type: the default constructors of five plates cost 0.45 s of LLVM
# optimization in a web-simulator first view (todo 181xtys). Build the
# operation from its parameters without specializing, as `_KernelSourceOp`
# is built; lowering still reads the exact kernel type.
Base.@nospecializeinfer function _authored_plate_op(@nospecialize(kernel), @nospecialize(atomic),
                                                   @nospecialize(axis_checks::Tuple = ()))
    T = _AuthoredPlateOp{typeof(kernel),atomic}
    _kernel_new_instance(T, (kernel, axis_checks))::_AuthoredPlateOp
end

"The transparent scalar plan captured by an authored `plate(...) do` recipe."
function plate_body(recipe::Recipe)
    recipe.op isa _AuthoredPlateOp || throw(ArgumentError(
        "recipe $(recipe.id) is not an authored plate"))
    recipe.op.kernel.plan
end

# Marker discovery must not invoke arbitrary iteration or `broadcastable`
# machinery: outer HAVE values can be atomic structures whose derived fields
# eventually feed a plate.  Restrict axis recognition to the collection shapes
# that the native authored-plate lowering consumes directly.  Backends can
# extend this internal trait for another array representation when necessary.
@inline _authored_plate_is_axis(x) = false
@inline _authored_plate_is_axis(x::AbstractArray) = !isempty(axes(x))
@inline _authored_plate_is_axis(x::Tuple) = !isempty(axes(x))
@inline _authored_plate_is_axis(x::Base.Broadcast.Broadcasted) =
    !isempty(axes(x))

# Compile-time counterpart of `_authored_plate_is_axis`, over a port's declared
# value TYPE. The native plate lowering uses it to bind the axis marker to a
# specific argument statically instead of via a runtime `findfirst` (which
# defeats reverse-mode Enzyme's static-activity analysis — see
# `_lower_authored_plate_native!`). It is deliberately CONSERVATIVE: it returns
# `:axis` / `:not_axis` only when the type PROVES what `_authored_plate_is_axis`
# would decide at runtime for every value of that type, and `:ambiguous`
# otherwise. A metadata-`Any` port (which may hold a runtime scalar), an abstract
# array type, a `Broadcasted`, or a non-axis struct is `:ambiguous`, so the caller
# keeps the runtime marker for it. A rank-0 array has empty axes, so — like a
# scalar — it is `:not_axis`.
@inline _static_plate_axis_class(::Type) = :ambiguous
@inline _static_plate_axis_class(::Type{<:Number}) = :not_axis
@inline _static_plate_axis_class(::Type{<:AbstractArray{<:Any,0}}) = :not_axis
@inline _static_plate_axis_class(::Type{<:AbstractArray{<:Any,N}}) where {N} =
    :axis
@inline _static_plate_axis_class(::Type{<:Tuple}) = :axis

@inline _authored_plate_argument(::Val{A}, index, arg) where {A} =
    index in A ? Ref(arg) : arg

# Keep construction of the immutable Broadcasted descriptor inside the lowered
# plate call.  On Julia 1.10, returning a multi-axis descriptor across either
# helper boundary defeats scalar replacement and allocates on every reduction.
# Generated kernels call this at run time, so the tuple's type must infer:
# construction code's `_ntuple` collects into a `Vector{Any}` instead.
@inline function _authored_plate_arguments(::Val{A}, args...) where {A}
    ntuple(Val(length(args))) do index
        _authored_plate_argument(Val(A), index, getfield(args, index))
    end
end

@inline function _authored_plate_broadcast(::Val{A}, args...) where {A}
    wrapped = _authored_plate_arguments(Val(A), args...)
    broadcasted = Base.broadcasted(tuple, wrapped...)
    # Instantiation performs Julia's ordinary broadcast-axis compatibility
    # check before any scalar endpoint recipe or output mutation executes.
    Base.Broadcast.instantiate(broadcasted)
end

# The first non-atomic argument that is an axis, as an unrolled conditional
# chain over the argument positions. `_authored_plate_is_axis` is decided by
# the argument's type for every collection the lowering accepts, so the chain
# folds to one argument when the generated body is compiled for concrete types;
# a `findfirst` closure over the argument tuple instead allocated per call
# (304 bytes for a three-port plate whose domain port carries no declared type).
@generated function _authored_plate_marker(::Val{A}, args...) where {A}
    body = :(nothing)
    for position in reverse(eachindex(args))
        position in A && continue
        body = :(_authored_plate_is_axis(getfield(args, $position)) ?
            getfield(args, $position) : $body)
    end
    body
end
# The running total of a fused summed plate. It starts at `zero(T)` for the
# cells' inferred element type `T` when that type is numeric. Any other cell
# type starts from its first cell, as Julia's `sum` does: cells that hold
# arrays (`zero(Vector{Float64})` has no method) add elementwise, with
# Julia's `DimensionMismatch` for unequal shapes. `_PlateFirstCell{T}` holds
# the place of a concrete `T`, and an empty plate's total is then Julia's sum
# of no `T` values, `zero(T)`, which fails exactly as `sum(T[])` does.
# Where the cells' type is not known before the call, adding them one by one
# need not give their `sum`, which widens small integers, starts with the first
# two cells and splits more than 1,024 of them into halves. That matters for cells
# of several types. So `_PlateCells` keeps the cells, and Julia's `sum` adds them
# after the loop. It costs an array of the cells, on a path without concrete
# types; a declared cell type avoids it.
# A non-numeric abstract `T` (usually `Any`, which Julia's inference can produce
# for a cell that calls a nested prepared kernel; see `_declare_typed_output!`)
# says nothing about the cells, not even for an empty plate, which still needs
# a zero without any cell: its `_PlateCells` carries the
# fallback element type `F` (the axis marker's element type, or a scan
# consumer's output type), whose zero the total then takes, and a non-numeric
# `F` asks for the cell type to be declared. The fallback is passed as the
# marker itself (or the type) and its element type is taken only for a
# non-concrete `T`: an unconditional `eltype(marker)` in the lowered code is a
# runtime call under native Enzyme when the marker is not an array (Julia 1.12
# fails to compile it).
struct _PlateFirstCell{T} end
struct _PlateCells{T,F}
    cells::Vector{T}
end

@inline _plate_fallback_eltype(::Type{F}) where {F} = F
@inline _plate_fallback_eltype(marker) = eltype(marker)

@inline _plate_total_seed(::Type{T}, fallback) where {T<:Number} =
    _sum_starts_at_zero(T) ? Base.reduce_empty(Base.add_sum, T) : _PlateCells{T,T}(T[])
@inline _plate_total_seed(::Type{T}, fallback) where {T} = isconcretetype(T) ?
    _PlateFirstCell{T}() : _PlateCells{T,_plate_fallback_eltype(fallback)}(T[])

# Whether additions to a zero give the `sum` of cells of the number type `T`. A
# union has such a zero where all its types are small signed or all small unsigned
# integers, which `sum` widens alike, and where it has `Int` and types that an
# `Int` 0 leaves as they are, such as `Float64`. `Bool` or the small signed
# integers may be with them, not both: `true + Int8(1)` is an `Int8`.
@inline _sum_starts_at_zero(::Type{T}) where {T} = T <: Number && (isconcretetype(T) ||
    T <: Union{Int8,Int16,Int32} || T <: Union{UInt8,UInt16,UInt32} ||
    T isa Union && Int <: T && (_int_zero_is_neutral(T, Bool) ||
                                _int_zero_is_neutral(T, Union{Int8,Int16,Int32})))
@inline _int_zero_is_neutral(@nospecialize(T), @nospecialize(Small)) =
    T isa Union ? _int_zero_is_neutral(T.a, Small) && _int_zero_is_neutral(T.b, Small) :
    T === Int || T <: Small || isconcretetype(T) && promote_type(Int, T) === T

@inline _plate_total_add(total, cell) = total + cell
@inline _plate_total_add(::_PlateFirstCell, cell) = cell
@inline _plate_total_add(total::_PlateCells, cell) = (push!(total.cells, cell); total)

@inline _plate_total_value(total) = total
@inline _plate_total_value(::_PlateFirstCell{T}) where {T} = zero(T)
@inline _plate_total_value(total::_PlateCells{T,F}) where {T,F} =
    isempty(total.cells) ? _plate_empty_total(F) : sum(total.cells)

# The partial total of one index run (`index_runs.jl`) starts as the plate
# total does: at the numeric total's zero, or from the run's first cell.
@inline _plate_run_seed(total) = zero(total)
@inline _plate_run_seed(total::_PlateFirstCell) = total
@inline _plate_run_seed(total::AbstractArray) = _PlateFirstCell{typeof(total)}()

_plate_empty_total(::Type{F}) where {F<:Number} = zero(F)
_plate_empty_total(::Type{F}) where {F} = throw(ArgumentError(
    "an empty summed plate has no total: its cell result type was not " *
    "inferred to a concrete type, and the fallback element type $F has no " *
    "zero. Declare the cell's result type, for example " *
    "`cell::Float64 = ...`, so that the empty total is its zero."))

# `log(exp(x) + exp(y))` with the values of `LogExpFunctions.logaddexp`,
# non-finite inputs included. Each arm is the smooth `x + log1pexp(y - x)` with
# the larger argument outside `log1pexp`, so ordinary reverse mode returns the
# exact gradient (1/2, 1/2) at a finite tie; `LogExpFunctions.logaddexp` zeroes
# the difference at every tie and returns (1, 0). Only the infinite tie, whose
# difference is NaN, returns the shared infinity.
@inline _tie_exact_logaddexp(x, y, correction=log1pexp) = x >= y ?
    (isinf(x) & (x == y) ? x : x + correction(y - x)) : y + correction(x - y)

# An abstract or different cell type keeps the scalar step or first cell
# until its type is known. Scalar logaddexp is also used on partial values.
struct _PlateLogSumExpSeed{F} end

@inline _plate_total_seed(::typeof(LogExpFunctions.logsumexp), ::Type{T},
                          fallback) where {T} =
    T <: Real && isconcretetype(T) ? convert(float(T), -Inf) :
        _PlateLogSumExpSeed{_plate_fallback_eltype(fallback)}()

@noinline _plate_total_add(::typeof(LogExpFunctions.logsumexp), total, cell) =
    _tie_exact_logaddexp(total, cell)

# The difference passed to the correction is nonpositive, so exp cannot
# overflow. Short support loops also save one transcendental pair per row
# by taking the first cell directly from the -Inf seed.
@inline _nonpositive_log1pexp(x) = log1p(exp(x))
@inline function _plate_total_add(::typeof(LogExpFunctions.logsumexp), total::T, cell::T
        ) where {T<:Union{Float32,Float64}}
    total == -Inf && cell > -Inf && return cell + zero(T)
    return @noinline _tie_exact_logaddexp(total, cell, _nonpositive_log1pexp)
end

@inline _plate_total_add(::typeof(LogExpFunctions.logsumexp),
                         ::_PlateLogSumExpSeed, cell) = cell

@inline _plate_total_value(::_PlateLogSumExpSeed{F}) where {F} =
    _plate_empty_logsumexp(F)

_plate_empty_logsumexp(::Type{F}) where {F<:Real} = convert(float(F), -Inf)
_plate_empty_logsumexp(::Type{F}) where {F} = throw(ArgumentError(
    "an empty log-sum-exp plate has no total: its cell result type was not " *
    "inferred to a concrete type, and the fallback element type $F is not " *
    "real. Declare the cell's result type, for example " *
    "`cell::Float64 = ...`, so that the empty total is `-Inf`."))

# Real floating-point cells retain the peak and the rest of the exponential
# mass separately until the result is requested. Rounding to a single log
# total inside the loop loses the multiplicity of tied, large-magnitude
# cells, which changes their ordinary reverse derivatives. The tail excludes
# one maximal cell so that log1p also preserves small contributions.
struct _PlateLogSum{T}
    peak::T
    tail::T
end

@inline _plate_total_seed(::typeof(LogExpFunctions.logsumexp), ::Type{T}, fallback
        ) where {T<:Union{Float32,Float64}} = _PlateLogSum(T(-Inf), zero(T))
@inline _plate_total_value(s::_PlateLogSum) = s.peak + log1p(s.tail)

# Leave the zero-mass shortcut in the cell loop. On the 318-event CaptureMb
# density / ordinary reverse it took 1.32 / 2.46 µs, versus 1.45 / 2.32 µs
# out of line and 1.38 / 2.51 µs with binary logaddexp. On 237-event CaptureMt
# the three pairs were 0.26 / 0.72, 0.35 / 0.84 and 0.29 / 0.79 µs.
@inline function _plate_logsum_step(s::_PlateLogSum{T}, x::T, copies) where T
    m, tail = s.peak, s.tail
    if x <= m
        # An impossible cell adds no exponential mass. At +Inf retain the
        # first infinite peak, including its ordinary reverse derivative.
        (x == -Inf || m == Inf) && return s
        return _PlateLogSum(m, tail + T(copies) * exp(x - m))
    elseif x > m
        rest = T(copies - 1)
        (m == -Inf || x == Inf) && return _PlateLogSum(x, rest)
        return _PlateLogSum(x, rest + (one(T) + tail) * exp(m - x))
    end
    # Only an unordered comparison reaches here. LogExpFunctions returns a
    # constant NaN for a NaN cell.
    _PlateLogSum(T(NaN), zero(T))
end

@inline _plate_total_add(::typeof(LogExpFunctions.logsumexp), s::_PlateLogSum{T},
                         x::Real) where {T} = _plate_logsum_step(s, convert(T, x), 1)
@inline _plate_total_add(f::typeof(LogExpFunctions.logsumexp), ::_PlateLogSumExpSeed,
                         x::T) where {T<:Union{Float32,Float64}} =
    _plate_total_add(f, _plate_total_seed(f, T, T), x)

# The raw scalar fold that the cell loop can accumulate. A finalizer or an
# explicit seed is lowered separately, before the sum passes see the plan.
function _plate_total_consumer_fold(recipe::Recipe)
    # The grouped reduction streams but cannot be reassociated like a plain
    # sum. In particular its cells are not eligible for index-run partials.
    recipe.op === _plate_repeated_sum && return _plate_repeated_sum
    _plate_raw_reducer(_plate_fold_description(recipe))
end

function _plate_raw_reducer(fold)
    fold === nothing && return nothing
    fold.init === nothing && (fold.reducer === sum || fold.reducer === LogExpFunctions.logsumexp || fold.reducer isa _PlateFolds) ?
        fold.reducer : nothing
end

# The generated-code reference of a streamed fold other than `sum`.
_plate_fold_ref(::typeof(sum)) = GlobalRef(Base, :sum)
_plate_fold_ref(::typeof(LogExpFunctions.logsumexp)) =
    GlobalRef(LogExpFunctions, :logsumexp)

# The pointwise buffer's container type and shape come from the axis marker. For
# an array marker `similar(marker, T, output_axes)` is the single-allocation fast
# path (unchanged). A `Tuple` axis marker — a tuple-valued batched argument, or a
# plate whose sole axis is a tuple — has no `similar(::Tuple, T, axes)` method, so
# the native/nonallocating pointwise allocation used to crash on it. Julia's
# broadcast rule collapses a `Tuple` against arrays (or a lone `Tuple`) to a
# plain `Array`, so allocate the `Array` of the combined output shape directly,
# matching the container `_plate_similar` (style-combining) produces for a
# tuple axis.
# (`_plate_similar` alone does not cover a plate whose SOLE axis is a tuple — a
# lone `Style{Tuple}` would materialize a tuple, not an array — so this marker
# dispatch is the general fix. The name retains `similar` so the lowering's
# materialization proxy in `test_authored_plate.jl` still matches.)
@inline _plate_similar_output(marker, ::Type{T}, output_axes) where {T} =
    similar(marker, T, output_axes)
@inline _plate_similar_output(marker::Tuple, ::Type{T}, output_axes) where {T} =
    similar(Array{T}, output_axes)
@inline _plate_similar_output(::Nothing, ::Type{T}, output_axes::Tuple{}) where {T} =
    similar(Array{T}, output_axes)

# Julia's zero-axis broadcast evaluates one cell and returns that cell's
# value, even when the value is itself an array. Keep its genuine rank-zero
# buffer during the runtime loop, then remove only the broadcast container.
@inline _plate_finish_output(marker, result) = _narrow_plate_output(result)
@inline _plate_finish_output(::Nothing, result) = result[]
@inline _plate_finish_total(marker, total, fold) = _plate_total_value(total)
@inline _plate_finish_total(::Nothing, total, fold) = fold(_plate_total_value(total))

# Keep scan allocation identifiable to the partition planner: the fresh output
# cannot alias the sequence used to choose its container type and dimensions.
@inline _scan_similar_output(marker, ::Type{T}, dims...) where {T} =
    similar(marker, T, dims...)

# A column projection's element type: the field's type in a concrete
# named-tuple scan output, else `Any`, as the projection plate infers it.
@inline _scan_column_eltype(::Type{T}, ::Val{name}) where {T,name} =
    T <: NamedTuple && isconcretetype(T) && hasfield(T, name) ? fieldtype(T, name) : Any

# An untyped plate cell exposes its result through a metadata-`Any` boundary
# port (type annotations are optional metadata in an authored kernel), so the
# native lowering allocates its pointwise container as a boxed `Vector{Any}` —
# even when every cell yields the same concrete type. Narrow the filled
# container once to its concrete element type, mirroring `map(identity, ·)`:
# a homogeneous cell
# collapses to `Vector{Float64}`, while a genuinely heterogeneous cell keeps its
# wide container. Reached only when the boundary type is `Any`; a typed cell
# keeps the original single-allocation fast path untouched.
@inline _narrow_plate_output(x::AbstractArray) = _narrow_plate_output(x, eltype(x))
@inline _narrow_plate_output(x::AbstractArray, ::Type) = x
function _narrow_plate_output(x::AbstractArray, ::Type{Any})
    isempty(x) && return x
    narrowed = mapreduce(typeof, Base.promote_typejoin, x)
    narrowed === Any && return x
    result = similar(x, narrowed)
    copyto!(result, x)
    result
end

# Concrete element type of an authored plate's pointwise result, inferred from
# the scalar body kernel over the per-coordinate argument types. Each argument is
# projected to what the scalar body actually receives per coordinate: an
# atomic/`Ref` or `Number` argument whole, an axis argument by its `eltype`.
# `Base.promote_op` over the whole (nested) plate body kernel narrows to that
# concrete type at ordinary call sites; only inside a RuntimeGeneratedFunction
# does it fail to const-fold, so the generated native lowering derives the same
# type through the individual recipe ops instead. This types the pointwise buffer
# and total accumulator UP FRONT — no boxed `Vector{Any}` is ever built and the
# accumulator seed matches the summed cells (`_narrow_plate_output` above is a
# post-hoc narrowing that still allocates the boxed container first and leaves the
# accumulator untyped).
#
# When `promote_op` cannot pin a CONCRETE type — a genuinely uninferrable body,
# but also a STATIC call over an UNTYPED batched port, whose projected element
# type is `Any` (`_plate_cache_slot`/`_plate_result_type` call this with the
# plan-level HAVE types, where an unannotated port is `Any`) — fall back to the
# scalar body kernel's DECLARED output valtype. For a typed body (`::Float64`)
# that valtype is authoritative and concrete, so the nonallocating cache slot is
# seeded `Array{Float64}` instead of a boxed `Array{Any}` that would re-box every
# element through `broadcast!` on each call (the `want=:pointwise` regression:
# 16 KB/call for a length-1000 untyped plate whose cells are Float64). A body
# with no concrete declared type stays `Any`, where `_narrow_plate_output` still
# recovers a homogeneous element type at runtime.
function _authored_plate_result_eltype(op::_AuthoredPlateOp{K,A},
                                       argtypes) where {K,A}
    # Called at run time too; see `_authored_plate_arguments`.
    element_types = ntuple(Val(length(argtypes))) do position
        argtype = argtypes[position]
        (position in A || argtype <: Number) ? argtype : eltype(argtype)
    end
    T = Base.promote_op(op.kernel, element_types...)
    _plate_result_eltype(T, valtype(only(outputs(op.kernel))))
end

# The positions of a plate's atomic arguments (its second type parameter), for
# code that holds a plate operation of unknown type.
_plate_atomic_positions(@nospecialize(op::_AuthoredPlateOp)) = typeof(op).parameters[2]

# The same answer while a program is prepared, where the argument types come as
# a vector: one compiled method for every plate. A plate's kernel has a type of
# its own, so the method above, which a plate call needs compiled for its own
# types, was compiled once more for every plate of a program being typed, and
# `Base.promote_op` with it.
Base.@nospecializeinfer function _authored_plate_result_eltype(
        @nospecialize(op::_AuthoredPlateOp), argtypes::Vector{Any})
    A = _plate_atomic_positions(op)
    element_types = Vector{Any}(undef, length(argtypes))
    for position in eachindex(argtypes)
        argtype = argtypes[position]
        element_types[position] =
            (position in A || argtype <: Number) ? argtype : eltype(argtype)
    end
    kernel = getfield(op, :kernel)
    # `Base.promote_op(kernel, element_types...)`: `Union{}` for a `Union{}`
    # argument, otherwise the inferred return type (`_inferred_recipe_type`).
    T = something(_inferred_recipe_type(kernel, element_types), Union{})
    _plate_result_eltype(T, valtype(only(_kernel_outputs(kernel))))
end

# A kernel's outputs, for code that holds a kernel of unknown type. A prepared
# kernel's are read by field: `outputs` would be compiled for the kernel's own
# type, and every plate's kernel has one.
Base.@nospecializeinfer _kernel_outputs(@nospecialize(kernel)) =
    kernel isa PreparedKernel ? getfield(kernel, :outputs) : outputs(kernel)

@inline function _plate_result_eltype(::Type{T}, ::Type{D}) where {T,D}
    isconcretetype(T) && return T
    isconcretetype(D) && return D
    T === Union{} ? D : T
end

# A plate is a pure graph map/reduction. Once Julia has instantiated the
# broadcast axes, a recipe only needs to run again when a dimension kept by
# one of its transitive HAVE roots changes in Cartesian iteration order. The
# cached value is a scalar local, never an axis-sized intermediate.
@inline _plate_dependency_changed(index, previous,
                                  arg::Union{Number,Ref}) = false

@inline function _plate_dependency_changed(
        index, previous, arg::Base.Broadcast.Extruded)
    @inbounds for dimension in eachindex(arg.keeps)
        arg.keeps[dimension] && index[dimension] != previous[dimension] &&
            return true
    end
    false
end

@inline function _plate_dependency_changed(index, previous, arg)
    argument_axes = axes(arg)
    @inbounds for dimension in eachindex(argument_axes)
        length(argument_axes[dimension]) == 1 && continue
        index[dimension] != previous[dimension] && return true
    end
    false
end

function _plate_similar(arguments::Tuple, ::Type{T}, output_axes) where {T}
    style = Base.Broadcast.combine_styles(arguments...)
    broadcasted = Base.Broadcast.Broadcasted(
        style, identity, arguments, output_axes)
    similar(broadcasted, T)
end

@inline _plate_require_axes(output_axes) = output_axes

# Whether a plate's cells can read the batched argument `arg` (its
# `Base.broadcastable` value) at their own coordinates: an array with exactly
# the plate's axes, which broadcasting never extrudes. Anything else, a
# `Broadcasted` or a tuple included, keeps its broadcast read
# (`_plate_direct_read_loop`).
@inline _plate_spans_axis(output_axes, arg::AbstractArray) = axes(arg) == output_axes
@inline _plate_spans_axis(output_axes, arg) = false

# A dense array stores its length separately from its dimensions. With bounds
# checks enabled, LLVM needs their equality to see that every linear read is
# in bounds. Check it once per array before entering the direct loop.
@inline function _plate_spans_axis(output_axes::NTuple{N,Base.OneTo{Int}},
                                   arg::Array{T,N}) where {T,N}
    axes(arg) == output_axes || return false
    N < 2 || length(arg) == length(only(_plate_linear_axes(output_axes)))
end

# A cell's read of such an array: its entry at the cell's own coordinate.
# Base's `_broadcast_getindex` of an array is `A[newindex(A, I)]`, which still
# tests every axis for length one at each read, so it is not this read.
Base.@propagate_inbounds _plate_read(arg::AbstractArray, index) = arg[index]
# Never reached: `_plate_spans_axis` is `false` for anything else.
Base.@propagate_inbounds _plate_read(arg, index) =
    Base.Broadcast._broadcast_getindex(arg, index)
# The same read where `_plate_spans_axis` has been asked about `arg`, of a value
# computed where it is read (`_cell_array_row_reads`). Only there may a composed
# column read the arrays it is computed from at the row itself.
Base.@propagate_inbounds _plate_row_read(arg, index) = _plate_read(arg, index)
_is_plate_read(f) = f === _plate_read || f === _plate_row_read

# Whether every cell's own entry of `rows`, an argument with the plate's axes,
# is an index of the vector `x` that all cells share, asked once ahead of the
# cells (`_plate_row_reads`). `false`, for other containers too, keeps the loop
# that checks each read and raises where Julia does.
# A view can have axes of its own (`view(x, Base.IdentityUnitRange(3:5))`).
const _PlateIndexed = Union{Array{T,1},SubArray{T,1,Array{T,N},<:Tuple,true}} where {T,N}
@inline _plate_rows_inside(x::_PlateIndexed, rows::Array{Int}) =
    _indices_in_bounds(rows, firstindex(x), lastindex(x))
# The indices of `eachindex(x)`, `axes(x, 1)` or `2:n` are inside when both ends are.
@inline _plate_rows_inside(x::_PlateIndexed, rows::Union{Base.OneTo{Int},UnitRange{Int}}) =
    isempty(rows) || first(rows) >= firstindex(x) && last(rows) <= lastindex(x)
@inline _plate_rows_inside(x, rows) = false

# Base's `combine_axes(a1, a2, …)` for a lowered plate's batched operands. The
# lowered body reads each operand's `axes` and passes only those integer axis
# tuples to `_plate_broadcast_shape`, which folds them exactly as Base does.
# Base's own `combine_axes(A, B...)` recursion splats the operands themselves:
# past 33 operands Julia lowers its inner step to a dynamic `_apply_iterate`
# over one tuple holding every remaining operand, and native Reverse rejects
# the constant arrays of arrays stored there beside live vectors (snag
# `rk-cached-bound-aa544610`). With no operand the domain is Julia's
# zero-axis broadcast domain, containing one CartesianIndex().
function _plate_combined_axes_expr(arguments)
    isempty(arguments) && return Expr(:tuple)
    shapes = Expr(:tuple, Any[Expr(:call, GlobalRef(Base, :axes), argument)
                              for argument in arguments]...)
    Expr(:call, GlobalRef(@__MODULE__, :_plate_broadcast_shape), shapes)
end

# The right fold `broadcast_shape(s1, broadcast_shape(s2, …))` of Base's
# `combine_axes`, so results and `DimensionMismatch` messages are unchanged.
# Inline the identity and single binary shape operation: hiding their result
# behind a call hides invariant loop extents from native Reverse and can make
# a nested plate allocate a separate tape per outer cell. Longer folds stay
# out of line: inlined, one 50-operand reader plate's fold kept a large model's
# native Reverse gradient compiling for over 33 minutes; out of line the same
# gradient compiled in about a minute.
@generated function _plate_broadcast_shape(shapes::Tuple)
    fieldcount(shapes) == 0 && return :(())
    fold = foldr(Any[:(getfield(shapes, $index))
                     for index in 1:fieldcount(shapes)]) do shape, rest
        Expr(:call, GlobalRef(Base.Broadcast, :broadcast_shape), shape, rest)
    end
    Expr(:block, Expr(:meta, fieldcount(shapes) <= 2 ? :inline : :noinline), fold)
end

# The body of `_promote_op` over `f` and `N` argument types `types`.
function _promote_op_body(N)
    arguments = Any[:(getfield(types, $index)) for index in 1:N]
    bottom::Any = false
    for argument in Iterators.reverse(arguments)
        bottom = :($argument === Union{} || $bottom)
    end
    quote
        $bottom && return Union{}
        Base._return_type(f, Core.apply_type(Tuple, $(arguments...)))
    end
end

# `Base.promote_op(f, T1, …, Tn)` for the types an emitted body computes: the
# same result (`Union{}` when an argument type is `Union{}`, otherwise the
# inferred return type over `Tuple{T1, …, Tn}`). Base forms that tuple type
# through two splats (`promote_op(f, S...)`, `TupleOrBottom(tt...)`), which past
# 32 types (`max_tuple_splat`) stay runtime `Core._apply_iterate` calls: a plate
# cell with 33 or more operands then computed its element type on every call,
# allocating about 900 B per plate call. Spelled out positionally, the tuple
# type folds at compile time for any number of types.
@static if VERSION < v"1.14-"
    @inline @generated _promote_op(f, types::Vararg{Type,N}) where {N} = _promote_op_body(N)
else
    # Julia 1.14 tells `Core.TypeEgal{T}`, the type of exactly `T`, from `Type{T}`, and
    # often infers only the latter. It then writes a generated function's body only if
    # the generator has at least as many slots as the call has arguments
    # (`Base.may_invoke_generator`). With the types as separate arguments it has fewer,
    # and the call was inferred as `Any`. As one tuple they are one argument.
    @inline _promote_op(f, types::Vararg{Type,N}) where {N} = _promote_op_of(f, types)
    @inline @generated _promote_op_of(f, types::Tuple{Vararg{Type,N}}) where {N} =
        _promote_op_body(N)
end

function (op::_AuthoredPlateOp{K,A})(args...) where {K,A}
    batch = _authored_plate_broadcast(Val(A), args...)
    marker = _authored_plate_marker(Val(A), args...)
    # Type the buffer up front from the inferred pointwise element type, so a
    # homogeneous untyped cell fills a `Vector{Float64}` directly instead of a
    # boxed `Vector{Any}`.
    result = _plate_similar_output(marker,
                                   _authored_plate_result_eltype(op, map(typeof, args)),
                                   axes(batch))
    for index in eachindex(batch)
        scalar_args = batch[index]
        result[index] = op.kernel(scalar_args...)
    end
    # Fallback runtime narrowing when the element type was genuinely
    # uninferrable (`valtype(output) === Any` and `promote_op` could not narrow):
    # a no-op for the typed buffer above, recovering a homogeneous element type
    # otherwise.
    _plate_finish_output(marker, result)
end

# One cell of an authored plate at a runtime index (`plate_cell`, cells.jl):
# the recipe's first input is the index, the rest are the plate's arguments.
# Lowering slices every batched argument to that cell and lowers the plate over
# the one-cell domain, so the cell runs exactly the plate's own scalar body. A
# single-consumer plate upstream composes into it (`_fuse_authored_plate_chains`)
# and so runs at that cell only as well.
struct _AuthoredPlateCellOp{K,A}
    plate::_AuthoredPlateOp{K,A}
    # What preparation does with a value the cell reads at rows but would
    # compute whole (`_cell_locality_check!`, plate_partition.jl): `:error`,
    # `:warn` or `:ignore`; `nothing` reads the `cell_locality` preference.
    locality::Union{Nothing,Symbol}
    # A partition (`plate_partition`, plate_partition.jl): the first input
    # holds the linear positions of the cells to run (a `Vector{Int}`), not
    # one position, and the value is the sum of those cells.
    rows::Bool
    # The separability rule of a partition (`partition_separability`): each
    # per-partition HAVE port with the label of each of its positions
    # (`missing` for a shared position).
    partitioned::Tuple{Vararg{Pair{Symbol,<:AbstractVector}}}
    # The HAVE port holding a partition's plan (`plate_partition(…; plan)`,
    # `partition_plan`): the integer bookkeeping of a label, computed once and
    # read by the body instead of recomputed per call; `nothing` for none.
    plan::Union{Nothing,Symbol}
    # HAVE ports whose values are constant per label (`plate_partition(…;
    # plan_constant)`): the plan may read them (a compact overlay's slot map).
    plan_constant::Tuple{Vararg{Symbol}}
end
_AuthoredPlateCellOp(plate::_AuthoredPlateOp) = _AuthoredPlateCellOp(plate, nothing, false, ())
_AuthoredPlateCellOp(plate::_AuthoredPlateOp, locality) =
    _AuthoredPlateCellOp(plate, locality, false, ())
_AuthoredPlateCellOp(plate::_AuthoredPlateOp, locality, rows::Bool) =
    _AuthoredPlateCellOp(plate, locality, rows, ())
_AuthoredPlateCellOp(plate::_AuthoredPlateOp, locality, rows::Bool, partitioned) =
    _AuthoredPlateCellOp(plate, locality, rows, partitioned, nothing)
_AuthoredPlateCellOp(plate::_AuthoredPlateOp, locality, rows::Bool, partitioned, plan) =
    _AuthoredPlateCellOp(plate, locality, rows, partitioned, plan, ())

function (op::_AuthoredPlateCellOp{K,A})(index, args...) where {K,A}
    op.rows && return sum(op.plate(_plate_partition_slices(Val(A), index, args...)...))
    only(op.plate(_plate_cell_slices(Val(A), index, args...)...))
end

# The plate's batched arguments restricted to the cells at the linear
# positions `rows` of its (one-dimensional) domain, shared arguments
# unchanged: views along the first axis (`_cell_row_slice`), bounds-checked
# against the domain. The lowered partition emits the same steps.
@generated function _plate_partition_slices(::Val{A}, rows, args::Vararg{Any,N}) where {A,N}
    batched = [position for position in 1:N if !(position in A)]
    raw(position) = :($(GlobalRef(Base, :broadcastable))(getfield(args, $position)))
    shape = _plate_combined_axes_expr(Any[raw(position) for position in batched])
    slices = Any[position in A ? :(getfield(args, $position)) :
                 :(_cell_row_slice($(raw(position)), positions)) for position in 1:N]
    quote
        positions = _partition_rows(rows)
        _partition_check_rows(_plate_require_axes($shape), positions)
        ($(slices...),)
    end
end

# The plate's batched arguments restricted to the cell at `index` (a linear or
# Cartesian position in the plate's broadcast domain), shared arguments
# unchanged. The domain is Base's `combine_axes` of the batched arguments, as
# the plate's own loop computes it (`_plate_combined_axes_expr`), and indexing
# its `CartesianIndices` keeps Julia's bounds check. An argument extruded along
# a dimension keeps that singleton dimension, so the one-cell broadcast reads
# exactly the elements the cell reads in the plate. Only axes are combined: a
# tuple wrapping the shared arguments beside the batched ones would put
# constant and active arrays in one value, which native Enzyme Reverse rejects.
# Lowered cells emit the same steps per argument (`_lower_authored_plate_cell!`);
# this is the operation's ordinary call.
@generated function _plate_cell_slices(::Val{A}, index, args::Vararg{Any,N}) where {A,N}
    batched = [position for position in 1:N if !(position in A)]
    raw(position) = :($(GlobalRef(Base, :broadcastable))(getfield(args, $position)))
    shape = _plate_combined_axes_expr(Any[raw(position) for position in batched])
    slices = Any[position in A ? :(getfield(args, $position)) :
                 :(_plate_cell_slice($(raw(position)), cell)) for position in 1:N]
    quote
        cell = _plate_cell_position(_plate_require_axes($shape), index)
        ($(slices...),)
    end
end

@inline _plate_cell_position(shape, index) = CartesianIndices(shape)[index]

@inline _plate_cell_slice(arg, cell) = arg
@inline _plate_cell_slice(arg::Tuple, cell) =
    length(arg) == 1 ? arg : (arg[cell[1]],)
# A view, never a copy: a fresh container holding the caller's element arrays
# (one array per cell) gives native Reverse a shadow that aliases them, and the
# gradient then accumulates into the caller's data.
@inline function _plate_cell_slice(arg::AbstractArray{<:Any,N}, cell) where {N}
    N == 0 && return arg
    ranges = ntuple(N) do dimension
        axis = axes(arg, dimension)
        position = length(axis) == 1 ? first(axis) : cell[dimension]
        position:position
    end
    view(arg, ranges...)
end

# A first-class authored SEQUENTIAL scan.  Unlike `plate` (a pure broadcast map),
# it threads a carry through an ordered loop; its scalar step is a 2-`want` kernel
# `(carry, x, shared...) -> (new_carry, output)`. Native lowering inlines that
# step and can stream its output into a reducing plate; calling the operation
# runs `_scan_loop`.
# The op's argument order is fixed by authoring: index 1 = carry seed, index 2 =
# the sequence `xs`, index 3+ = Ref-shared operands; `A` records the atomic
# (broadcast-invariant) indices {1, 3, 4, …}. `I` is the authored
# `include_init` literal: when `true` the result is `[init, output…]`, one
# element longer than the sequences, written into one buffer. `H` is true for
# `history = h0`: then `h0` is the LAST argument (atomic) and the step's last
# formal reads the outputs written so far.
struct _AuthoredScanOp{K,A,I,H}
    kernel::K
end
_AuthoredScanOp{K,A}(kernel::K) where {K,A} = _AuthoredScanOp{K,A,false,false}(kernel)
_scan_has_history(::_AuthoredScanOp{K,A,I,H}) where {K,A,I,H} = H

_scan_includes_init(::_AuthoredScanOp{K,A,I}) where {K,A,I} = I

"The transparent scalar step plan captured by an authored `scan(...) do` recipe."
function scan_body(recipe::Recipe)
    recipe.op isa _AuthoredScanOp || throw(ArgumentError(
        "recipe $(recipe.id) is not an authored scan"))
    recipe.op.kernel.plan
end

# `A` is the atomic (broadcast-invariant) index set over the op's argument tuple
# `(init, operand...)`: index 1 (the carry seed) plus every `Ref`-shared operand.
# The iterated sequences are the remaining operand indices (>= 2, not in `A`).
# Split them at compile time so `_scan_loop` receives the sequence tuple and
# the shared tuple explicitly.
@generated function (op::_AuthoredScanOp{K,A,I,H})(args...) where {K,A,I,H}
    n = length(args)
    n >= 2 + H || return :(throw(ArgumentError(
        "an authored scan expects (init, sequence, shared...) arguments")))
    last_shared = H ? n - 1 : n
    iterated = Expr(:tuple, (:(args[$i]) for i in 2:last_shared if !(i in A))...)
    shared = Expr(:tuple, (:(args[$i]) for i in 2:last_shared if i in A)...)
    H && return :(_scan_history_loop(op.kernel, args[1], args[$n],
                                     $iterated, $shared))
    :(_scan_loop(op.kernel, args[1], $iterated, $shared, Val($I)))
end

# The operations whose call method is a semantic fallback the lowering never
# runs: `prepare` emits a plate, a plate cell or a scan as a native loop. Their
# calls are neither inferred (`_recipe_inferred_output_types`) nor run by a
# compiled reactive state (`_reactive_native_op`, stateful.jl).
const _LoweredOnlyOp = Union{_AuthoredPlateOp,_AuthoredPlateCellOp,_AuthoredScanOp}

function _lhs_symbols!(symbols::Set{Symbol}, lhs)
    lhs isa Symbol && return push!(symbols, lhs)
    lhs isa Expr || return symbols
    if lhs.head === :(::) || lhs.head === :...
        _lhs_symbols!(symbols, lhs.args[1])
    elseif lhs.head === :tuple
        foreach(item -> _lhs_symbols!(symbols, item), lhs.args)
    end
    symbols
end

# The field labels of a named tuple (`(a = x,)`, `(; a = x)`) and the labels
# of keyword arguments (`f(x; a = y)`) are syntax, not names: a recipe's source
# emitted into the body (`inline_sources.jl`) spells them where its generated
# source function used to hide them. The labeled item's value, or the item
# itself when it carries no label.
_labeled_value(item) =
    item isa Expr && item.head in (:(=), :kw) && length(item.args) == 2 &&
        item.args[1] isa Symbol ? item.args[2] : item

# In `(a = (b = x),)` only `b` is assigned. Strip the label at the tuple
# boundary so assignment walks still visit the entire value.
_assignment_children(ex::Expr) =
    ex.head === :tuple ? (_labeled_value(item) for item in ex.args) : ex.args

function _local_symbols!(symbols::Set{Symbol}, node)
    node isa Expr || return symbols
    node.head in _INLINE_OPAQUE_HEADS && return symbols
    if node.head === :(=)
        _lhs_symbols!(symbols, node.args[1])
    elseif node.head === :for
        iteration = node.args[1]
        iteration isa Expr && iteration.head === :(=) &&
            _lhs_symbols!(symbols, iteration.args[1])
    elseif node.head in (:tuple, :parameters)
        foreach(item -> _local_symbols!(symbols, _labeled_value(item)), node.args)
        return symbols
    elseif node.head === :kw
        return _local_symbols!(symbols, node.args[end])
    end
    foreach(child -> _local_symbols!(symbols, child), node.args)
    symbols
end

_signature_name(name::Symbol) = name
_signature_name(annotation::Expr) = annotation.head === :(::) ?
    _signature_name(annotation.args[1]) : throw(ArgumentError(
        "embedded kernel has an unsupported argument form: $annotation"))

function _rewrite_embedded(node, names::Dict{Symbol,Any}, op_offset::Int)
    node isa Symbol && return get(names, node, node)
    node isa Expr || return node
    node.head in _INLINE_OPAQUE_HEADS && return node
    if node.head === :ref && length(node.args) == 2 &&
       (node.args[1] === _CONSTANTS_ARG || node.args[1] === _CALLABLES_ARG) &&
       node.args[2] isa Int
        return Expr(:ref, node.args[1], op_offset + node.args[2])
    end
    # A named tuple's field labels and keyword labels are syntax
    # (`_labeled_value`): their values are rewritten, the labels stay.
    if node.head === :tuple
        return Expr(:tuple,
                    (_rewrite_labeled(item, names, op_offset) for item in node.args)...)
    elseif node.head === :parameters
        return Expr(:parameters,
                    (_rewrite_parameter(item, names, op_offset) for item in node.args)...)
    elseif node.head === :kw && _labeled_value(node) !== node
        return Expr(:kw, node.args[1], _rewrite_embedded(node.args[2], names, op_offset))
    end
    Expr(node.head,
         (_rewrite_embedded(child, names, op_offset) for child in node.args)...)
end
_rewrite_labeled(item, names::Dict{Symbol,Any}, op_offset::Int) =
    _labeled_value(item) === item ? _rewrite_embedded(item, names, op_offset) :
    Expr(item.head, item.args[1], _rewrite_embedded(item.args[2], names, op_offset))
# `(; x)` and `f(; x)` name the field or keyword `x` by the value `x` reads:
# the label stays, the value is rewritten.
_rewrite_parameter(item, names::Dict{Symbol,Any}, op_offset::Int) =
    item isa Symbol ? Expr(:kw, item, _rewrite_embedded(item, names, op_offset)) :
    _rewrite_labeled(item, names, op_offset)

# With `moved`, a set of the body's own locals, each top-level statement
# assigning one of them goes to `prefix` instead, renamed alike: the caller
# runs those once, before the embedded statements (`_authored_scan_step`). `kept` are the
# locals whose values are kept as copies (`_kept_locals`).
function _embedded_statements(ast::Expr, callargs, lhs, op_offset::Int;
                              source_ids = nothing, value_ids = nothing,
                              moved = nothing, prefix = nothing, kept = nothing,
                              inline_tag = "")
    ast.head === :function || throw(ArgumentError(
        "nested preparation requires an RK-generated function expression"))
    signature, body = ast.args
    signature isa Expr && signature.head === :tuple && length(signature.args) >= 2 &&
        signature.args[1] === _CONSTANTS_ARG && signature.args[2] === _CALLABLES_ARG ||
        throw(ArgumentError("embedded kernel has an unsupported signature"))
    params = signature.args[3:end]
    length(params) == length(callargs) || throw(ArgumentError(
        "embedded kernel expected $(length(params)) inputs, got $(length(callargs))"))

    statements = Any[]
    names = Dict{Symbol,Any}()
    for (param, callarg) in _zip(params, callargs)
        name = _signature_name(param)
        # A call evaluates each argument once, before entering its body.
        # Preserve that boundary when embedding: substituting an array
        # projection at each use can move its load into nested loops.
        if callarg isa Expr
            binding = gensym(Symbol(:embedded_argument_, name))
            push!(statements, Expr(:(=), binding, callarg))
            names[name] = binding
        else
            names[name] = callarg
        end
    end
    locals = _local_symbols!(Set{Symbol}(), body)
    for local_name in locals
        haskey(names, local_name) && continue
        # An inline statement's locals carry their recipe's position, which
        # moves with the recipes (`_inline_local_name`). Copies sharing one
        # table can distinguish their locals with a tag before that position.
        names[local_name] = _inline_local_index(local_name) === nothing ?
            gensym(Symbol(:embedded_, local_name)) :
            _inline_shifted_local(local_name, op_offset, inline_tag)
    end
    # Retained regions belong to the caller's graph. Carry their value ids
    # through the same renaming as their code, for downstream storage planning.
    if source_ids !== nothing && value_ids !== nothing
        for (name, id) in source_ids
            renamed = get(names, name, name)
            renamed isa Symbol && (value_ids[renamed] = id)
        end
    end

    bodyargs = body.args
    return_index = findlast(statement ->
        statement isa Expr && statement.head === :return, bodyargs)
    return_index === nothing && throw(ArgumentError(
        "embedded RK kernel has no terminal return"))
    _any_of(statement -> statement isa Expr && statement.head === :return,
        bodyargs[1:(return_index - 1)]) && throw(ArgumentError(
            "embedded RK kernel has an early return"))
    # A plate first binds an uninitialized buffer and finishes it after its
    # loop. Only the completed array can be read to keep its entries.
    finished = Dict{Symbol,Int}()
    if kept !== nothing && !isempty(kept) && moved === nothing
        for i in 1:(return_index - 1)
            name = _assignment_symbol(bodyargs[i])
            name === nothing && continue
            form = _symbol_get(kept, name, false)
            form isa Vector{Any} && isempty(form) && (finished[name] = i)
        end
    end
    for i in 1:(return_index - 1)
        statement = bodyargs[i]
        statement isa LineNumberNode && continue
        assigned = _assignment_symbol(statement)
        keep = kept === nothing || assigned === nothing || get(finished, assigned, i) != i ?
            false : _symbol_get(kept, assigned, false)
        if keep isa Vector{Any}
            # An operand that the statement no longer spells is not asked: it gets the copy.
            read = _kernel_collect_symbols!(Set{Symbol}(), statement.args[2])
            keep = _all_of(a -> _symbol_in(a, read), keep) ?
                Any[_rewrite_embedded(a, names, op_offset) for a in keep] : true
        end
        append!(moved !== nothing && assigned !== nothing && _symbol_in(assigned, moved) ? prefix : statements,
                _kept_statements(_rewrite_embedded(statement, names, op_offset), keep))
        # A scan can assign its trajectory or a reader in the arms of an
        # emptiness test. One statement can also assign two values.
        several = Meta.isexpr(statement, :(=), 2) && Meta.isexpr(statement.args[1], :tuple)
        kept !== nothing && moved === nothing && (several || Meta.isexpr(statement, :if)) && !isempty(kept) || continue
        for name in _local_symbols!(Set{Symbol}(), statement)
            keep = _symbol_get(kept, name, false)
            keep === true || keep isa Vector{Any} && (several || isempty(keep)) || continue
            append!(statements, _kept_statements(Expr(:(=), names[name], names[name]),
                keep === true || Any[_rewrite_embedded(a, names, op_offset) for a in keep]))
        end
    end
    returned = _rewrite_embedded(
        bodyargs[return_index].args[1], names, op_offset)
    push!(statements, Expr(:(=), lhs, returned))
    statements
end

_plain_sum_recipe(recipe::Recipe) = _plate_total_consumer_fold(recipe) === sum

# The selected recipe that reduces an authored plate's pointwise port by a
# streamed fold (`_plate_total_consumer_fold`), or `nothing`.
function _authored_plate_total_recipe(p::Plan, plate_recipe::Recipe)
    pointwise = only(plate_recipe.outputs)
    pointwise_id = canon_id(p.graph, pointwise.id)
    selected = nothing
    for recipe in p.recipes
        length(recipe.inputs) == 1 || continue
        canon_id(p.graph, only(recipe.inputs).id) == pointwise_id || continue
        _plate_total_consumer_fold(recipe) === nothing && continue
        # Two outputs may reduce the same cells differently. Materializing
        # that shared port lets each use its own reduction.
        selected === nothing || return nothing
        selected = recipe
    end
    selected === nothing || _plate_output_converts(p, plate_recipe) ? nothing : selected
end

# The selected summing consumer of an authored plate, or `nothing`.
function _authored_plate_sum_recipe(p::Plan, plate_recipe::Recipe)
    recipe = _authored_plate_total_recipe(p, plate_recipe)
    recipe === nothing && return nothing
    _plate_total_consumer_fold(recipe) === sum ? recipe : nothing
end

# A scan step whose own operation table holds one plain operation per recipe.
# Preparing a step lowers a nested plate, scan or embedded kernel into the
# step's table, whose slots then no longer line up with the step's recipes.
_scan_step_is_plain(step) =
    nfields(step.callables) == length(step.plan.recipes) &&
    !any(op -> op isa Union{_AuthoredPlateOp,_AuthoredScanOp} ||
         _embedded_kernel(op) !== nothing, _kernel_ops(step))

# The step operands of a scan from its argument types `(init, operand...)`:
# the carry seed, one element of each iterated sequence, then the shared
# operands. A `history = h0` scan's last argument is the fill value.
function _scan_step_input_types(op::_AuthoredScanOp, input_types)
    atomic = typeof(op).parameters[2]
    last_shared = length(input_types) - _scan_has_history(op)
    Any[input_types[1],
        (Expr(:call, GlobalRef(Base, :eltype), input_types[i])
         for i in 2:last_shared if !(i in atomic))...,
        (input_types[i] for i in 2:last_shared if i in atomic)...]
end

# The type of a scan's result from its argument types and the step's
# output type `element`: the seed promoted in for `include_init = true`, or
# the history column types (independent of `element`).
function _scan_result_type_expr(op::_AuthoredScanOp, input_types, element)
    _scan_has_history(op) && return Expr(:call,
        GlobalRef(@__MODULE__, :_scan_history_result_type), input_types[end])
    element = _scan_includes_init(op) ?
            Expr(:call, GlobalRef(Base, :promote_type), input_types[1], element) :
            element
    Expr(:curly, GlobalRef(Base, :Vector), element)
end

# The leaf-operation type of a scan step's per-step output (its second WANT).
# Each recipe of the step's plan gets a cold type-only slot, nested plates and
# scans recursing (`_body_types!`). A step that owns a plate, scan or embedded
# kernel declares its typed locals (`_lower_with_ops`), so a concrete declared
# type is the value's type there.
Base.@nospecializeinfer _scan_step_output_type!(runtime_ops, runtime_recipes, @nospecialize(step),
                                                @nospecialize(input_types), base) =
    _scan_step_types!(runtime_ops, runtime_recipes, step, input_types, base)[2]

# The same leaf-operation types of the step's carry (its first WANT) and
# per-step output; the carry's is `nothing` when the chain does not reach it.
Base.@nospecializeinfer function _scan_step_types!(runtime_ops, runtime_recipes,
                                                   @nospecialize(step), @nospecialize(input_types),
                                                   base)
    p = getfield(step, :plan)::Plan
    types = _body_types!(runtime_ops, runtime_recipes, p,
        Any[recipe.op for recipe in p.recipes], p.recipes, input_types, base;
        declared = true)
    (get(types, canon_id(p.graph, p.want[1].id), nothing),
     types[canon_id(p.graph, p.want[2].id)])
end

# Cold type-only slots for a scan step that is not plain, appended by both
# backend products right after the step's own operations so their tables stay
# equal. Only the native product reads them: they type a nested step's output
# from its leaf operations. Querying the scan operation itself instead would
# pass its complete step PreparedKernel, with the graph and `Expr` metadata, to
# a runtime type query that ordinary Reverse cannot prove readonly
# (`EnzymeMutabilityException`), and an empty sequence would have no output
# type. Returns the slots' table offset, or `nothing` when the step needs none.
function _scan_type_slots!(runtime_ops, runtime_recipes, op::_AuthoredScanOp)
    (_scan_has_history(op) || _scan_step_is_plain(op.kernel)) && return nothing
    offset = length(runtime_ops)
    _scan_step_output_type!(runtime_ops, runtime_recipes, op.kernel,
        Any[GlobalRef(Core, :Any) for _ in op.kernel.plan.have], 0)
    offset
end

# The static type of an inlined scan step's per-step output, as a chain of
# `_promote_op` over the step's own operations: the type the first step's
# output would have, without running it. The authored-plate element type uses
# the same chain; unlike inferring the nested PreparedKernel as a whole, each
# operation infers exactly inside the enclosing generated body. A step that is
# not plain is typed from the cold slots `_scan_type_slots!` placed at
# `type_offset`, re-deriving the same layout; `nothing` without them.
_authored_scan_step_output_type(step, input_types, offset; type_offset = nothing) =
    _authored_scan_step_types(step, input_types, offset; type_offset)[2]

# The same static types of the step's carry (first WANT) and per-step output
# (second), each `nothing` when the chain does not reach it.
function _authored_scan_step_types(step, input_types, offset; type_offset = nothing)
    p = step.plan
    if !_scan_step_is_plain(step)
        type_offset === nothing && return (nothing, nothing)
        return _scan_step_types!(Any[], Recipe[], step, input_types, type_offset)
    end
    types = _have_types(p, input_types)
    for (i, recipe) in enumerate(p.recipes)
        _all_of(v -> haskey(types, canon_id(p.graph, v.id)), recipe.inputs) ||
            return (nothing, nothing)
        T = _slot_type_expr(recipe, offset + i,
                            (types[canon_id(p.graph, v.id)] for v in recipe.inputs))
        # The step's body assigns its typed locals, so each has its declared
        # type here, as in `_body_types!`.
        if length(recipe.outputs) == 1
            types[canon_id(p.graph, only(recipe.outputs).id)] =
                _declared_body_type(true, recipe, only(recipe.outputs), T)
        else
            for (j, output) in enumerate(recipe.outputs)
                types[canon_id(p.graph, output.id)] = _declared_body_type(
                    true, recipe, output,
                    Expr(:call, GlobalRef(Base, :fieldtype), T, j))
            end
        end
    end
    length(p.want) == 2 || return (nothing, nothing)
    (get(types, canon_id(p.graph, p.want[1].id), nothing),
     get(types, canon_id(p.graph, p.want[2].id), nothing))
end

# These roots are compiler-generated type queries, not arbitrary user code.
# Their Expr objects form a DAG: substituting a shared predecessor at every
# use turns a sequence of diamonds into an exponentially large Julia AST.
# Emit each reachable query once, in dependency order and in the block where
# the root already executes. Identity memoization visits the DAG once; after
# replacing children with locals, structural interning also shares separately
# constructed identical queries without hashing their expanded trees.
function _bind_native_type_exprs!(body, roots)
    nodes = IdDict{Expr,Any}()
    queries = Dict{Expr,Symbol}()
    bind(x) = x
    function bind(ex::Expr)
        get!(nodes, ex) do
            ex.head in (:call, :curly) || return ex
            query = Expr(ex.head, _runtime_map(bind, ex.args)...)
            get!(queries, query) do
                name = gensym(:native_type)
                push!(body.args, Expr(:(=), name, query))
                name
            end
        end
    end
    _runtime_map(bind, roots)
end

# The inlined scalar step of a scan without `history`, shared by its native
# lowerings: the iterated sequences `seqs` (`xs` defines the axis), the step
# body reading one element of each sequence at `index` and binding
# `(carry, output)`, and the step's static output type. The step reads the
# carry and the sequence elements by the names given; shared operands pass
# whole. Its step-invariant statements (`_authored_scan_invariant_locals`)
# are the separate `prefix`, which a lowering runs once before its first step
# and only when a step runs.
function _authored_scan_step(op::_AuthoredScanOp, callargs, offset, index, carry,
                             output; strips = nothing, type_offset = nothing, given = nothing)
    step = op.kernel
    # `A` marks the atomic operands: index 1 (the carry seed) plus the `Ref`
    # shareds.  The iterated sequences are the remaining operand indices; each is
    # indexed by the loop counter per step, while shared operands pass whole.
    atomic = typeof(op).parameters[2]
    iterated_positions = _vector(Int, (i for i in 2:length(callargs) if !(i in atomic)))
    shared_positions = _vector(Int, (i for i in 2:length(callargs) if i in atomic))
    # A strip-fused sequence (`strips`, `_lower_authored_scan_strips!`) holds
    # only the current strip, `strips.lo:strips.hi`; the domain it spans stands
    # in for it wherever the whole sequence is meant.
    fused(i) = strips !== nothing && i in strips.positions
    domain = strips === nothing ? nothing :
        Expr(:call, GlobalRef(Base, :LinearIndices), Expr(:tuple, strips.axis))
    seqs = Any[fused(i) ? domain : callargs[i] for i in iterated_positions]
    xs = first(seqs)                                    # the axis-defining sequence
    arguments = Any[carry]
    # One element of each sequence per step. The index comes from
    # `eachindex(seqs...)`, valid for every sequence, so the read needs no
    # bounds check (the hand loop's `@inbounds`); a strip read is offset into
    # the strip, which always covers the step.
    elements = Any[]
    for i in iterated_positions
        element = gensym(:scan_element)
        position = fused(i) ? :($index - $(strips.lo) + 1) : index
        push!(elements, :($element = $(_inbounds_value(:($(callargs[i])[$position])))))
        push!(arguments, element)
    end
    # A hoisted statement's value is already in its strip buffer: it is
    # found by its output local before the embedding renames the step's
    # locals.
    step_ast = strips !== nothing && !isempty(strips.hoisted) ?
        _scan_hoisted_rewrite(step.ast, strips, index) : step.ast
    moved = _authored_scan_invariant_locals(op, step_ast)
    step_ast = _scan_moved_operands(op, step_ast, moved, given)
    prefix = Any[]
    append!(arguments, _scan_shared_arguments!(prefix, moved,
        Any[callargs[i] for i in shared_positions]))
    step_statements = _embedded_statements(
        step_ast, arguments, Expr(:tuple, carry, output), offset; moved, prefix,
        kept = _scan_kept_locals(op, moved, given))
    step_body = Expr(:block, elements..., step_statements...)
    # The step's static output type for an empty sequence: the step's argument
    # types are the carry seed, one element of each sequence and the shared
    # operands, exactly as the first step would receive them.
    typeof_ref, eltype_ref = GlobalRef(Base, :typeof), GlobalRef(Base, :eltype)
    step_input_types = Any[Expr(:call, typeof_ref, callargs[1])]
    for i in iterated_positions
        push!(step_input_types, Expr(:call, eltype_ref, callargs[i]))
    end
    for i in shared_positions
        push!(step_input_types, _scan_shared_type(callargs[i]))
    end
    carry_type, output_type = _authored_scan_step_types(step, step_input_types,
                                                        offset; type_offset)
    inferred_output_type = something(output_type, Any)
    inferred_carry_type = something(carry_type, Any)
    (; seqs, xs, step_body, prefix, inferred_output_type, inferred_carry_type)
end

# The step-body locals of a plain scan step's step-invariant statements: each
# reads neither the carry, a sequence element nor the `history` vector, only
# shared operands (closure captures and `Ref` operands) and earlier such
# statements, so every step computes the same value. Such subexpressions of a
# mixed statement are recipes of their own (`_scan_split_shared`). A native
# lowering runs them once, before the first step and only when a step runs,
# instead of at every step: a gather `v[rows]` the step reads at its index
# would otherwise cost the whole gather per step, which makes the scan
# quadratic in its length. Their values and derivatives are the first step's,
# and an empty scan still runs none of them. A lazy branch whose condition and
# arms read only shared values moves whole, so its arm still runs only when
# taken.
#
# A statement moves only when it is the one binding of its own local (no other
# statement assigns or declares it), and every name it reads from the step is
# a shared parameter or the local of an earlier moved statement. The names that a
# rewrite gave its operands (`_rw_is_operand_name`) are no recipes: they move with it.
function _authored_scan_invariant_locals(op::_AuthoredScanOp, ast::Expr)
    moved = Set{Symbol}()
    step = op.kernel
    _scan_step_is_plain(step) || return moved
    sp = step.plan
    cid(v) = canon_id(sp.graph, v.id)
    shared = _scan_shared_parameters(op)
    invariant = Set(cid(sp.have[i]) for i in shared)
    step_names = _varnames(sp)
    candidates = Set{Symbol}()
    for r in sp.recipes
        (r.effectful || isempty(r.inputs) || length(r.outputs) != 1) && continue
        _all_of(v -> cid(v) in invariant, r.inputs) || continue
        push!(invariant, cid(only(r.outputs)))
        push!(candidates, step_names[cid(only(r.outputs))])
    end
    isempty(candidates) && return moved
    signature, body = ast.args
    params = Symbol[_signature_name(p) for p in signature.args[3:end]]
    statements = Any[s for s in body.args if !(s isa LineNumberNode)]
    bindings = Dict{Symbol,Int}()
    for s in statements, name in _scan_bound_names(s)
        bindings[name] = get(bindings, name, 0) + 1
    end
    allowed = Set{Symbol}(params[i] for i in shared)
    dynamic = union!(Set{Symbol}(keys(bindings)), params)
    operands = Dict{Symbol,Set{Symbol}}()    # with the operands that each reads itself
    for s in statements
        s isa Expr && s.head === :(=) && s.args[1] isa Symbol || continue
        name = s.args[1]
        operand = _rw_is_operand_name(name)
        (operand || _symbol_in(name, candidates)) && _symbol_get(bindings, name, 0) == 1 || continue
        # What an operand asks besides is answered there (`_scan_moved_operands`).
        rhs = operand && _asks_beside(s.args[2]) ? s.args[2].args[2] : s.args[2]
        reads = setdiff(_kernel_loop_symbols!(Set{Symbol}(), rhs),
                        _local_symbols!(Set{Symbol}(), rhs))
        _any_of(r -> r in dynamic && !(r in allowed) && !haskey(operands, r), reads) && continue
        own = Set{Symbol}()
        foreach(r -> haskey(operands, r) && union!(push!(own, r), operands[r]), reads)
        operand && (operands[name] = own; continue)
        push!(own, name)
        union!(moved, own)
        union!(allowed, own)
    end
    moved
end

# The program `ast` of a step, where an operand moved ahead of the loop no longer asks for the type of the
# carry or of an entry, which has no value there. The type that the kernel declares for the entries answers, and
# else the operand is a copy: a later carry can hold a function that the first one does not.
_asks_beside(ex) = Meta.isexpr(ex, :call) && ex.args[1] == GlobalRef(@__MODULE__, :_owned_copy_beside)
function _scan_moved_operands(op::_AuthoredScanOp, ast::Expr, moved, given)
    _any_of(_rw_is_operand_name, moved) || return ast
    signature, body = ast.args
    params = Symbol[_signature_name(p) for p in signature.args[3:end]]
    there = union!(Set{Symbol}(moved), (params[i] for i in _scan_shared_parameters(op)))
    types = _given_types(op, given)
    data = Set{Symbol}()
    types === nothing || foreach(2:length(params)) do k
        types[k] === Any || _may_call_others(types[k]) || push!(data, params[k])
    end
    function answered(s)
        Meta.isexpr(s, :(=), 2) && _symbol_in(s.args[1], moved) && _rw_is_operand_name(s.args[1]) &&
            _asks_beside(s.args[2]) || return s
        call = s.args[2]
        asked = filter(a -> !_symbol_in(a, data), call.args[3:end])
        value = isempty(asked) ? call.args[2] : _all_of(a -> _symbol_in(a, there), asked) ?
            Expr(:call, call.args[1], call.args[2], asked...) : _owned_argument(call.args[2])
        Expr(:(=), s.args[1], value)
    end
    Expr(ast.head, signature, Expr(body.head, Any[answered(s) for s in body.args]...))
end

# Of the locals `moved` ahead of a scan, those whose value the steps' own calls may write
# over (`_reused_recipes`), with `true` or the names of the operands that decide it. `given` holds the
# inputs of the scan's recipe, where they are known.
function _scan_kept_locals(op::_AuthoredScanOp, moved, given)
    isempty(moved) && return nothing
    sp = op.kernel.plan
    filter!(entry -> _symbol_in(first(entry), moved), _kept_locals(sp, eachindex(sp.recipes), sp, _given_types(op, given)))
end

# The positions of a scan step's shared parameters among its HAVE ports
# `(carry, element..., shared..., [history])`: the atomic operands after the
# carry seed, without a `history =` scan's last one, the history vector.
_scan_shared_parameters(op::_AuthoredScanOp) =
    _vector(Int, (i for i in 2:(length(op.kernel.plan.have) - _scan_has_history(op))
                  if i in typeof(op).parameters[2]))

# Every local a step statement binds, once per binding, and every name it
# declares `local`.
function _scan_bound_names(statement)
    names = collect(_local_symbols!(Set{Symbol}(), statement))
    declare(ex) = ex isa Expr && (ex.head === :local ?
        foreach(a -> append!(names, _lhs_symbols!(Set{Symbol}(),
            a isa Expr && a.head === :(=) ? a.args[1] : a)), ex.args) :
        foreach(declare, ex.args))
    declare(statement)
    names
end

# The shared operands a step receives. When statements move to the prefix, an
# operand the caller computes (not a bare local) is bound once in the prefix,
# so a moved statement reads it there instead of from a per-step binding.
function _scan_shared_arguments!(prefix, moved, args)
    isempty(moved) && return args
    _runtime_map(args) do arg
        arg isa Expr || return arg
        name = gensym(:scan_shared)
        push!(prefix, :($name = $arg))
        name
    end
end

# Inline the scalar step into the ordered native loop. Calling the nested
# PreparedKernel from a loop with a changing carry defeats inference across the
# RGF boundary; the same step AST and operation table specialize normally here.
# An empty sequence runs no step: the scan port is an empty vector of the
# step's output type and a fused plate consumer sums nothing. An
# `include_init = true` scan writes the carry seed and then each output into
# one buffer one element longer than the sequences (`[init]` when empty).
#
# When the step's inferred output type is concrete, the first output has
# exactly that type, so each buffer is allocated once with it, before the
# emptiness branch, and both arms return that one allocation. Two buffers
# allocated in separate arms would meet in one SSA value, which Enzyme's
# static activity analysis rejects once the empty arm's buffer is never
# written with active data (`EnzymeRuntimeActivityError`;
# `benchmark/repro_enzyme_branch_allocation_phi.jl`). Allocating after a
# branch that peels the first step to type the buffer does not avoid it: the
# optimizer splits that allocation back into the arms. An inferred type that
# is not concrete keeps one allocation per arm, typed by the first output when
# there is one. A step with a nested plate, scan or embedded kernel is typed
# from the cold slots at `type_offset` (`_scan_type_slots!`); without them its
# type is `Any`.
function _lower_authored_scan_native!(body, op::_AuthoredScanOp, callargs, lhs,
                                      offset; consumer = nothing, recycled = nothing,
                                      pointwise_recycled = nothing,
                                      type_offset = nothing, strips = nothing,
                                      terminals = nothing, columns = nothing,
                                      element_type = nothing, typed::Bool = false, given = nothing)
    _scan_has_history(op) && return _lower_authored_scan_history_native!(
        body, op, callargs, lhs, offset; recycled, typed, given)
    indices, index, carry, output, output_type, position = gensym.((:scan_indices,
        :scan_index, :scan_carry, :scan_output, :scan_output_type, :scan_position))
    (; seqs, xs, step_body, prefix, inferred_output_type, inferred_carry_type) =
        _authored_scan_step(op, callargs, offset, index, carry, output; strips,
                            type_offset, given)
    typeof_ref = GlobalRef(Base, :typeof)
    invariant = Any[]
    # `typing` runs before the emptiness branch: it binds the inferred output
    # type and, when that type is concrete, preallocates every buffer into its
    # own untyped local. Each arm binds the buffer to that preallocation, or
    # allocates when there is none; with a concrete type the test folds away
    # and both arms bind the one preallocated buffer. The buffer's own name is
    # never bound to `nothing`: a declared output type converts every
    # assignment to it.
    typing = Expr(:block)
    empty_output, initial_output = Expr(:block), Expr(:block)
    loop_output, final_output = Expr(:block), Expr(:block)
    inferred_output_type, inferred_carry_type = _bind_native_type_exprs!(
        typing, [inferred_output_type, inferred_carry_type])
    push!(typing.args, :($output_type = $inferred_output_type))
    # The conditions under which the loop starts at the first index instead of
    # after a peeled first step (`_scan_unpeeled`).
    unpeeled_conditions = Any[:($(GlobalRef(@__MODULE__, :_scan_unpeeled))(
        $inferred_carry_type, $output_type, $(callargs[1])))]
    concrete = gensym(:scan_concrete_output)
    push!(typing.args, :($concrete = $(GlobalRef(Base, :isconcretetype))($output_type)))
    push!(initial_output.args, :($output_type = $typeof_ref($output)))
    function buffer!(name, allocation)
        preallocated = gensym(:scan_preallocated)
        push!(typing.args, :($preallocated = $concrete ? $allocation : nothing))
        for block in (empty_output, initial_output)
            push!(block.args,
                  :($name = $preallocated === nothing ? $allocation : $preallocated))
        end
    end
    axes_ref = GlobalRef(Base, :axes)
    if lhs !== nothing && _scan_includes_init(op)
        seed, similar_ref = callargs[1], GlobalRef(@__MODULE__, :_scan_similar_output)
        promote_ref, length_ref = GlobalRef(Base, :promote_type), GlobalRef(Base, :length)
        trajectory_type = something(element_type,
            :($promote_ref($typeof_ref($seed), $output_type)))
        allocation = :($similar_ref($xs, $trajectory_type, $length_ref($indices) + 1))
        buffer!(lhs, recycled === nothing ? allocation : _lane_allocation(recycled,
            trajectory_type, :(($(GlobalRef(Base, :OneTo))($length_ref($indices) + 1),)),
            allocation))
        for block in (empty_output, initial_output)
            push!(block.args, :($lhs[1] = $seed))
        end
        push!(initial_output.args, :($lhs[2] = $output))
        push!(initial_output.args, :($position = 2))
        push!(loop_output.args, :($position += 1))
        # `position` stays within the `length(indices) + 1` buffer.
        push!(loop_output.args, _inbounds_expr(:($lhs[$position] = $output)))
    elseif lhs !== nothing
        buffer_type = something(element_type, output_type)
        allocation = :($(GlobalRef(@__MODULE__, :_scan_similar_output))($xs, $buffer_type))
        buffer!(lhs, recycled === nothing ? allocation :
            _lane_allocation(recycled, buffer_type, :($axes_ref($xs)), allocation))
        push!(initial_output.args, :($lhs[$index] = $output))
        # The buffer shares the sequences' axes, which `index` comes from.
        push!(loop_output.args, _inbounds_expr(:($lhs[$index] = $output)))
    end
    if columns !== nothing
        # Each projected field of the named-tuple output goes straight into its
        # column's buffer, typed and narrowed as the projection plate's own
        # pointwise buffer (`_authored_scan_column_projections`).
        for column in columns
            field = QuoteNode(column.field)
            column_type = something(column.element_type,
                :($(GlobalRef(@__MODULE__, :_scan_column_eltype))(
                    $output_type, $(GlobalRef(Base, :Val))($field))))
            allocation = :($(GlobalRef(@__MODULE__, :_scan_similar_output))($xs, $column_type))
            buffer!(column.lhs, column.recycled === nothing ? allocation :
                _lane_allocation(column.recycled, column_type, :($axes_ref($xs)),
                                 allocation))
            value = :($(GlobalRef(Base, :getproperty))($output, $field))
            push!(initial_output.args, :($(column.lhs)[$index] = $value))
            push!(loop_output.args, _inbounds_expr(:($(column.lhs)[$index] = $value)))
            push!(final_output.args, :($(column.lhs) =
                $(GlobalRef(@__MODULE__, :_narrow_plate_output))($(column.lhs))))
        end
    end
    if consumer !== nothing
        cell, args, positions, cell_offset, pointwise_lhs, total_lhs, pointwise_type = consumer
        cell_output = gensym(:scan_cell)
        cell_args = Any[i in positions ? output : arg for (i, arg) in enumerate(args)]
        invariant, dynamic, cell_type = _authored_scan_cell_statements(
            cell, cell_args, positions, cell_output, cell_offset; output_type)
        append!(step_body.args, dynamic)
        # Match ordinary plate lowering's inferred result type, including
        # heterogeneous cells; the first value alone cannot type that buffer.
        plate_eltype = gensym(:scan_plate_eltype)
        for block in (typing, initial_output)
            push!(block.args, :($plate_eltype = $cell_type))
        end
        # Without the peel the total starts at its zero, as the empty arm's
        # does; any other needs the peel.
        push!(unpeeled_conditions,
              :($(GlobalRef(@__MODULE__, :_sum_starts_at_zero))($plate_eltype)))
        if pointwise_lhs !== nothing
            buffer_type = something(pointwise_type, plate_eltype)
            allocation = :($(GlobalRef(@__MODULE__, :_scan_similar_output))($xs, $buffer_type))
            buffer!(pointwise_lhs, pointwise_recycled === nothing ? allocation :
                _lane_allocation(pointwise_recycled, buffer_type,
                    :($axes_ref($xs)), allocation))
            push!(initial_output.args, :($pointwise_lhs[$index] = $cell_output))
            push!(loop_output.args, :($pointwise_lhs[$index] = $cell_output))
            push!(final_output.args, :($pointwise_lhs =
                $(GlobalRef(@__MODULE__, :_narrow_plate_output))($pointwise_lhs)))
        end
        total_seed = :($(GlobalRef(@__MODULE__, :_plate_total_seed))(
            $plate_eltype, $output_type))
        push!(initial_output.args, :($total_lhs =
            $(GlobalRef(@__MODULE__, :_plate_total_add))($total_seed, $cell_output)))
        push!(empty_output.args, :($total_lhs =
            $(GlobalRef(@__MODULE__, :_plate_total_value))($total_seed)))
        push!(loop_output.args, :($total_lhs =
            $(GlobalRef(@__MODULE__, :_plate_total_add))($total_lhs, $cell_output)))
        push!(final_output.args, :($total_lhs =
            $(GlobalRef(@__MODULE__, :_plate_total_value))($total_lhs)))
    end
    terminal_init = Expr(:block)
    if terminals !== nothing
        seed_sample, sample = gensym.((:scan_terminal_seed, :scan_terminal_sample))
        storage_type = gensym(:scan_terminal_storage_type)
        push!(typing.args, :($storage_type = $(GlobalRef(Base, :promote_type))(
            $typeof_ref($(callargs[1])), $output_type)))
        # The declared local converts the allocated vector before any writes.
        # Its element type therefore controls each seed/output conversion.
        converted(value) = terminals.eltype === nothing ?
            :($(GlobalRef(Base, :convert))($storage_type, $value)) :
            _scan_terminal_convert(terminals.eltype, value)
        push!(terminal_init.args, :($seed_sample = $(converted(callargs[1]))))
        for block in (initial_output, loop_output)
            push!(block.args, :($sample = $(converted(output))))
        end
        for term in terminals.items
            cell(value) = term.transform === nothing ? value :
                _scan_terminal_convert(term.eltype, _scan_terminal_scalar(
                    term.source, term.bindings, term.scan_names,
                    value, seed_sample, term.mod))
            accumulator = gensym(:scan_minimum)
            push!(terminal_init.args, :($accumulator = $(cell(seed_sample))))
            for block in (initial_output, loop_output)
                push!(block.args, :($accumulator = $(GlobalRef(Base, :min))(
                    $accumulator, $(cell(sample)))))
            end
            # A declared reduction result converts once, after the reduction.
            push!(final_output.args, :($(term.lhs) = $accumulator))
        end
    end
    unpeeled = gensym(:scan_unpeeled)
    push!(typing.args, :($unpeeled = $(foldl((a, b) -> :($a && $b), unpeeled_conditions))))
    # `eachindex(seqs...)` throws `DimensionMismatch` unless every iterated
    # sequence shares axes, giving the lockstep length check for free.
    push!(body.args, :($indices = $(GlobalRef(Base, :eachindex))($(seqs...))))
    append!(body.args, invariant)
    append!(body.args, typing.args)
    outer_body = body
    if terminals !== nothing
        # Dense vector storage has ordinary element conversion and indexing.
        # Custom/non-vector storage and uninferred step types retain exactly
        # the materialized scan and its original source callables.
        fallback = Expr(:block)
        _lower_authored_scan_native!(fallback, op, callargs, terminals.scan_lhs,
            offset; recycled, type_offset, given)
        for term in terminals.items
            input = terminals.scan_lhs
            if term.transform !== nothing
                input = term.transform_lhs
                term.eltype === nothing || push!(fallback.args,
                    Expr(:local, Expr(:(::), input, valtype(only(term.transform.outputs)))))
                call = term.recycled === nothing ? nothing :
                    _lane_source_expr(term.transform, term.args, term.recycled)
                call === nothing && (call = Expr(:call,
                    Expr(:ref, _CALLABLES_ARG, term.slot), term.args...))
                push!(fallback.args, :($input = $call))
            end
            push!(fallback.args, :($(term.lhs) = $(GlobalRef(Base, :minimum))($input)))
        end
        ready = :($xs isa $(Vector) && $storage_type <: $(Union{Float16,Float32,Float64}))
        for seq in seqs[2:end]
            ready = :($ready && $seq isa $(AbstractVector))
        end
        body = Expr(:block, terminal_init.args...)
        push!(outer_body.args, Expr(:if, ready, body, fallback))
    end
    # The loops over the remaining steps after `first_steps`'s: one loop over
    # `rest` without strips; with strips, the rest of the first strip, then one
    # strip at a time: refill the strip, then run its steps in a loop of their
    # own, so the refill never sits inside the loop that carries the recurrence.
    function loops!(block, rest, first_strip)
        steps(range) = Expr(:for, :($index = $range),
            Expr(:block, copy(step_body).args..., copy(Expr(:block, loop_output.args...)).args...))
        strips === nothing && return push!(block.args, steps(rest))
        lo, hi, last_index = strips.lo, strips.hi, gensym(:scan_last)
        push!(block.args, :($last_index = $(GlobalRef(Base, :last))($indices)))
        push!(block.args, steps(:($first_strip:$hi)))
        push!(block.args, :($lo = $hi + 1))
        push!(block.args, Expr(:while, :($lo <= $last_index), Expr(:block,
            :($hi = $(GlobalRef(Base, :min))(
                $lo + $(GlobalRef(@__MODULE__, :_PLATE_STRIP)) - 1, $last_index)),
            copy(strips.refill).args...,
            steps(:($lo:$hi)),
            :($lo = $hi + 1))))
    end
    first_index = :($(GlobalRef(Base, :first))($indices))
    nonempty = Expr(:block)
    push!(nonempty.args, :($carry = $(callargs[1])))
    push!(nonempty.args, :($index = $first_index))
    append!(nonempty.args, step_body.args)
    append!(nonempty.args, initial_output.args)
    loops!(nonempty, :($(GlobalRef(@__MODULE__, :_scan_rest))($indices)),
           :($first_index + 1))
    # Without the peel the buffers, seeds and totals start as the empty arm's
    # do, and every step runs in the loop.
    flat = Expr(:block, copy(empty_output).args...)
    push!(flat.args, :($carry = $(callargs[1])))
    lhs !== nothing && _scan_includes_init(op) && push!(flat.args, :($position = 1))
    loops!(flat, indices, first_index)
    # The step-invariant statements run once, when a step runs.
    push!(body.args, Expr(:if, :($(GlobalRef(Base, :isempty))($indices)),
                          empty_output,
                          Expr(:block, prefix..., Expr(:if, unpeeled, flat, nonempty))))
    append!(body.args, final_output.args)
    outer_body
end

# A scan read only through `trajectory[lo:hi]` (`_authored_scan_slice_demand`)
# runs only the steps that slice reads and writes their outputs straight into
# the slice's result, emitted where the reader is. One read through
# `trajectory[k]`, `last(trajectory)` or `first(trajectory)` (`demand.scalar`)
# keeps only the output of step `k` in the reader's scalar result: no buffer. It stops after the last
# demanded step; a `carry_free` step (one that reads neither its carry nor
# history) also skips every step before the first demanded one. The steps it
# skips compute only values nothing reads, as plan selection drops unread
# values elsewhere. The result is the reader's: the same bounds, an
# out-of-bounds slice throws the `BoundsError` that slicing the whole
# trajectory throws, and an empty slice runs no step. The demand loop needs a
# concrete trajectory element type, `Int` bounds, unit-range step indices and
# a vector or range sequence (whose trajectory is a `Vector`), all decided
# when the body is compiled; otherwise the ordinary scan and the reader's own
# call `reader_call` run.
function _lower_authored_scan_slice_native!(body, op::_AuthoredScanOp, callargs,
        offset, demand, reader_args, lhs, reader_call; type_offset = nothing, given = nothing)
    # Binding and source splitting can lift `lo:hi` into a reader argument.
    # Its concrete type selects slice demand here; integer and other index
    # arguments retain the existing element/fallback path. Inspect the range
    # only inside its selected arm, and evaluate the argument just once.
    if demand.index_position !== nothing
        at = demand.index_position
        argument = gensym(:scan_reader_index)
        push!(body.args, :($argument = $(reader_args[at])))
        arguments = Any[reader_args...]
        arguments[at] = argument
        element = _runtime_call(merge, demand, (; index_position = nothing))::NamedTuple
        parameter = demand.params[at]
        window = _runtime_call(merge, element, (; scalar = false,
            lo = Expr(:call, GlobalRef(Base, :first), parameter),
            hi = Expr(:call, GlobalRef(Base, :last), parameter)))::NamedTuple
        range_body, element_body = Expr(:block), Expr(:block)
        _lower_authored_scan_slice_native!(range_body, op, callargs, offset,
            window, arguments, lhs, reader_call; type_offset, given)
        _lower_authored_scan_slice_native!(element_body, op, callargs, offset,
            element, arguments, lhs, reader_call; type_offset, given)
        push!(body.args, Expr(:if, :($argument isa $(UnitRange{Int})),
                             range_body, element_body))
        return body
    end
    indices, index, carry, output = gensym.((:scan_indices, :scan_index,
        :scan_carry, :scan_output))
    (; seqs, xs, step_body, prefix, inferred_output_type, inferred_carry_type) =
        _authored_scan_step(op, callargs, offset, index, carry, output; type_offset, given)
    init = Int(_scan_includes_init(op))
    seed = callargs[1]
    # Evaluate each reader argument once, as its call would.
    reader_args = Any[reader_args...]
    for (i, arg) in enumerate(reader_args)
        (i == demand.position || arg isa Symbol) && continue
        name = gensym(:scan_slice_argument)
        push!(body.args, :($name = $arg))
        reader_args[i] = name
    end
    trajectory_length, lo, hi, element_type, slot, position = gensym.((
        :scan_trajectory_length, :scan_slice_lo, :scan_slice_hi,
        :scan_trajectory_eltype, :scan_slice_slot, :scan_slice_position))
    lo_ex, hi_ex = _scan_slice_bound_exprs(demand, reader_args, trajectory_length)

    ordinary = Expr(:block)
    trajectory = gensym(:scan_trajectory)
    _lower_authored_scan_native!(ordinary, op, callargs, trajectory, offset; type_offset, given)
    ordinary_args = copy(reader_args)
    ordinary_args[demand.position] = trajectory
    push!(ordinary.args, Expr(:(=), lhs, Expr(:call, reader_call, ordinary_args...)))

    typing = Expr(:block)
    output_type, carry_type = _bind_native_type_exprs!(
        typing, [inferred_output_type, inferred_carry_type])
    append!(body.args, typing.args)
    push!(body.args, :($indices = $(GlobalRef(Base, :eachindex))($(seqs...))))
    push!(body.args, :($element_type = $(init == 1 ?
        :($(GlobalRef(Base, :promote_type))($(GlobalRef(Base, :typeof))($seed), $output_type)) :
        output_type)))
    push!(body.args, :($trajectory_length = $(GlobalRef(Base, :length))($indices) + $init))
    push!(body.args, :($lo = $lo_ex))
    push!(body.args, :($hi = $hi_ex))

    vector_ref = GlobalRef(Base, :Vector)
    step_at(k) = Expr(:block, :($index = $(_inbounds_value(:($indices[$k])))),
                      copy(step_body).args...)
    unpeeled = :($(GlobalRef(@__MODULE__, :_scan_unpeeled))(
        $carry_type, $output_type, $seed))
    demanded = Expr(:block)
    if demand.scalar
        # One element `trajectory[k]` (`lo == hi == k`): the steps through `k`
        # (only step `k` when carry-free) run, and only the last output is
        # kept, as the trajectory would store it: converted to its element
        # type, the seed itself at `k == 1` when the seed is included. An index
        # outside the trajectory throws the `BoundsError` of indexing it.
        convert_ref = GlobalRef(Base, :convert)
        push!(demanded.args, :(1 <= $lo <= $trajectory_length ||
            $(GlobalRef(Core, :throw))($(GlobalRef(Core, :BoundsError))(
                $vector_ref{$element_type}(undef, $trajectory_length), ($lo,)))))
        last_step = gensym(:scan_element_step)
        push!(demanded.args, :($last_step = $lo - $init))
        # The step-invariant statements run once, before the first step run.
        steps = Expr(:block, :($carry = $seed), prefix...)
        if demand.carry_free
            append!(steps.args, step_at(last_step).args)
        else
            # Steps 1 through `k`, the first peeled as in the slice loop below
            # unless the step returns the seed's carry type. Either way the
            # step that writes the kept output runs outside a loop or last in
            # it, so `output` holds it afterwards.
            peeled = Expr(:block, step_at(1).args...,
                Expr(:for, :($slot = 2:$last_step), step_at(slot)))
            # `peeled` and `flat` both hold a step outside a loop, and the arms
            # of an `if` share one scope, so one of the two takes typed locals
            # of its own.
            final_step = step_at(last_step)
            final_step = _rename_locals(final_step,
                                        _typed_local_names!(Set{Symbol}(), final_step))
            flat = Expr(:block, Expr(:for, :($slot = 1:($last_step - 1)), step_at(slot)),
                final_step.args...)
            push!(steps.args, Expr(:if, unpeeled, flat, peeled))
        end
        push!(steps.args, :($lhs = $convert_ref($element_type, $output)))
        if init == 1
            push!(demanded.args, Expr(:if, :($last_step == 0),
                :($lhs = $convert_ref($element_type, $seed)), steps))
        else
            append!(demanded.args, steps.args)
        end
    else
        store(at, value) = _inbounds_expr(:($lhs[$at - $lo + 1] = $value))
        push!(demanded.args, :($lo <= $hi && !(1 <= $lo && $hi <= $trajectory_length) &&
            $(GlobalRef(Core, :throw))($(GlobalRef(Core, :BoundsError))(
                $vector_ref{$element_type}(undef, $trajectory_length), ($lo:$hi,)))))
        push!(demanded.args, :($lhs = $vector_ref{$element_type}(undef,
            $(GlobalRef(Base, :max))($hi - $lo + 1, 0))))
        init == 1 && push!(demanded.args, :($lo == 1 && $hi >= 1 && $(store(1, seed))))
        if demand.carry_free
            # Each output depends on its own step: run exactly the demanded ones.
            first_position = gensym(:scan_slice_first)
            push!(demanded.args,
                :($first_position = $(GlobalRef(Base, :max))($lo, $(1 + init))))
            push!(demanded.args, :($carry = $seed))
            # The step-invariant statements run once, when a step runs.
            push!(demanded.args, Expr(:if, :($first_position <= $hi), Expr(:block,
                prefix...,
                Expr(:for, Expr(:(=), position, :($first_position:$hi)),
                    Expr(:block, step_at(:($position - $init)).args...,
                         store(position, output))))))
        else
            # Steps 1 through the last demanded one, the first peeled so the
            # carry takes the step's type, as in the ordinary loop, unless the
            # step returns the seed's carry type (`_scan_unpeeled`; the output
            # type is concrete here).
            last_step = gensym(:scan_slice_last_step)
            stored(at) = Expr(:block, step_at(at).args...,
                :($position = $at + $init),
                :($position >= $lo && $(store(position, output))))
            peeled = Expr(:block, :($carry = $seed), stored(1).args...,
                Expr(:for, :($slot = 2:$last_step), stored(slot)))
            flat = Expr(:block, :($carry = $seed),
                Expr(:for, :($slot = 1:$last_step), stored(slot)))
            steps = Expr(:block, prefix..., Expr(:if, unpeeled, flat, peeled))
            push!(demanded.args, :($last_step = $hi - $init))
            push!(demanded.args, Expr(:if, :($lo <= $hi && $last_step >= 1), steps))
        end
    end
    ready = :($(GlobalRef(Base, :isconcretetype))($element_type) &&
              $lo isa $Int && $hi isa $Int &&
              $indices isa $(AbstractUnitRange{Int}) &&
              $xs isa $(Union{AbstractRange,Vector}))
    push!(body.args, Expr(:if, ready, demanded, ordinary))
    body
end

# `block` with fresh names for the locals `names`. Julia accepts one typed
# declaration of a local per scope, so a second copy of statements that declare
# typed locals (`_typed_local_names!`) needs names of its own there.
_rename_locals(block, names) = isempty(names) ? block :
    _rewrite_embedded(block, Dict{Symbol,Any}(name => gensym(name) for name in names), 0)
# The typed locals `node` declares in the scope that holds it. A loop body or
# any other scope inside `node` keeps its declarations to itself.
function _typed_local_names!(found::Set{Symbol}, node)
    node isa Expr || return found
    (node.head in _INLINE_OPAQUE_HEADS || node.head in _INLINE_SCOPE_HEADS) && return found
    if node.head === :local
        for declaration in node.args
            target = Meta.isexpr(declaration, :(=), 2) ? declaration.args[1] : declaration
            Meta.isexpr(target, :(::), 2) && _program_bound_target!(found, target)
        end
    end
    foreach(child -> _typed_local_names!(found, child), node.args)
    found
end

# The step body with each hoisted statement, named by its output local
# (`strips.hoisted`, from the step plan's `_varnames`), reading its strip
# buffer at the step (`_lower_authored_scan_strips!`). The statement's shape
# (a table call, an inlined source, a call by name) does not matter.
function _scan_hoisted_rewrite(ast::Expr, strips, index)
    signature, body = ast.args
    Expr(:function, signature,
         Expr(:block, Any[_scan_hoisted_read(statement, strips, index)
                          for statement in body.args]...))
end
function _scan_hoisted_read(statement, strips, index)
    statement isa Expr && statement.head === :(=) && statement.args[1] isa Symbol ||
        return statement
    buffer = _symbol_get(strips.hoisted, statement.args[1], nothing)
    buffer === nothing && return statement
    Expr(:(=), statement.args[1],
         _inbounds_value(:($buffer[$index - $(strips.lo) + 1])))
end

# A `history = h0` scan: the result vector is filled with `h0` before the first
# step and each step writes its output into it, so the step's last argument —
# a read-only view of that vector — holds the outputs of the earlier steps and
# `h0` at and after the current one: the in-place hand loop. Its element type
# is `typeof(h0)`; an empty sequence runs no step and yields an empty vector.
# A vector `history = leading` starts the result with those entries and writes
# each output after them (`_scan_history_offset`).
# A typed local (`typed`) is assigned the finished vector: the steps read what
# they wrote, not what the local's type makes of it.
function _lower_authored_scan_history_native!(body, op::_AuthoredScanOp, callargs,
                                              lhs, offset; recycled = nothing,
                                              typed::Bool = false, given = nothing)
    lhs === nothing && throw(ArgumentError(
        "a `history =` scan materializes its output vector"))
    buffer = typed ? gensym(:scan_history_buffer) : lhs
    step = op.kernel
    indices, index, carry, output, earlier = gensym.((:scan_indices,
        :scan_index, :scan_carry, :scan_output, :scan_history))
    atomic = typeof(op).parameters[2]
    fill_value = callargs[end]
    iterated_positions = _vector(Int, (i for i in 2:(length(callargs) - 1) if !(i in atomic)))
    shared_positions = _vector(Int, (i for i in 2:(length(callargs) - 1) if i in atomic))
    seqs = Any[callargs[i] for i in iterated_positions]
    arguments = Any[carry]
    for i in iterated_positions
        push!(arguments, Expr(:ref, callargs[i], index))
    end
    # Step-invariant statements run once, when a step runs (`_authored_scan_step`).
    moved = _authored_scan_invariant_locals(op, step.ast)
    prefix = Any[]
    append!(arguments, _scan_shared_arguments!(prefix, moved,
        Any[callargs[i] for i in shared_positions]))
    push!(arguments, earlier)
    step_body = _embedded_statements(
        _scan_moved_operands(op, step.ast, moved, given), arguments, Expr(:tuple, carry, output), offset;
        moved, prefix, kept = _scan_kept_locals(op, moved, given))
    module_ref(name) = GlobalRef(@__MODULE__, name)
    start = gensym(:scan_history_offset)
    record = Any[
        :($carry = $(module_ref(:_scan_history_carry))($carry)),
        :($(module_ref(:_scan_history_record!))($buffer, $start, $index, $output))]
    push!(body.args, :($indices = $(GlobalRef(Base, :eachindex))($(seqs...))))
    push!(body.args, :($buffer = $(module_ref(:_scan_history_buffer))(
        $((recycled === nothing ? () : (recycled,))...), $(first(seqs)), $fill_value)))
    push!(body.args, :($start = $(module_ref(:_scan_history_offset))($fill_value)))
    push!(body.args, :($earlier = $(module_ref(:_scan_history_views))($buffer)))
    # The result's element type is the history's, so only the carry needs the
    # peeled first step: none when the step returns the seed's carry type
    # (`_scan_unpeeled`). A step that is not plain has no type chain here and
    # keeps the peel.
    typeof_ref, eltype_ref = GlobalRef(Base, :typeof), GlobalRef(Base, :eltype)
    input_types = Any[:($typeof_ref($(callargs[1])))]
    append!(input_types, Any[:($eltype_ref($(callargs[i]))) for i in iterated_positions])
    append!(input_types, Any[_scan_shared_type(callargs[i]) for i in shared_positions])
    push!(input_types, :($typeof_ref($earlier)))
    carry_type = something(first(_authored_scan_step_types(step, input_types, offset)), Any)
    typing = Expr(:block)
    carry_type = only(_bind_native_type_exprs!(typing, [carry_type]))
    append!(body.args, typing.args)
    nonempty = Expr(:block,
        :($carry = $(callargs[1])),
        :($index = $(GlobalRef(Base, :first))($indices)),
        step_body..., record...,
        Expr(:for, :($index = $(GlobalRef(@__MODULE__, :_scan_rest))($indices)),
             Expr(:block, step_body..., record...)))
    flat = Expr(:block, :($carry = $(callargs[1])),
        Expr(:for, :($index = $indices), Expr(:block, step_body..., record...)))
    push!(body.args, Expr(:if, :(!$(GlobalRef(Base, :isempty))($indices)),
        Expr(:block, prefix...,
             Expr(:if, :($carry_type === $typeof_ref($(callargs[1]))), flat, nonempty))))
    typed && push!(body.args, :($lhs = $buffer))
    body
end

function _authored_scan_cell_statements(cell, args, positions, output, offset;
                                        output_type = nothing)
    inner = cell.plan::Plan
    nfields(cell.callables) == length(inner.recipes) || throw(ArgumentError(
        "an authored plate body must lower to one operation per transparent scalar recipe"))
    roots = Set(canon_id(inner.graph, inner.have[i].id) for i in positions)
    dependencies = _plate_dependencies(inner, roots).recipes
    locals = Dict(canon_id(inner.graph, v.id) => arg
                  for (v, arg) in zip(inner.have, args))
    # The scan output's type is supplied by the caller when given, so the empty
    # sequence (which has no output value) types the plate the same way.
    types = Dict{ValueId,Any}(canon_id(inner.graph, v.id) =>
        (output_type !== nothing && i in positions ? output_type :
         Expr(:call, GlobalRef(Base, :typeof), arg))
        for (i, (v, arg)) in enumerate(zip(inner.have, args)))
    invariant, dynamic = Any[], Any[]
    for (i, recipe) in enumerate(inner.recipes)
        length(recipe.outputs) == 1 || throw(ArgumentError(
            "an authored plate currently requires single-output scalar recipes"))
        value = only(recipe.outputs)
        result = gensym(Symbol(:scan_cell_, value.name))
        inputs = Any[locals[canon_id(inner.graph, v.id)] for v in recipe.inputs]
        statement = Expr(:(=), result, _slot_call_expr(recipe, offset + i, inputs))
        statements = isempty(dependencies[i]) ? invariant : dynamic
        # A typed local of the cell converts here as in a loop of the cell's own.
        T = _assigned_type(recipe, value)
        T === Any || push!(statements, Expr(:local, Expr(:(::), result, T)))
        push!(statements, statement)
        locals[canon_id(inner.graph, value.id)] = result
        input_types = Any[types[canon_id(inner.graph, v.id)] for v in recipe.inputs]
        types[canon_id(inner.graph, value.id)] = _declared_body_type(true, recipe, value,
            _slot_type_expr(recipe, offset + i, input_types))
    end
    push!(dynamic, :($output = $(locals[canon_id(inner.graph, only(inner.want).id)])))
    invariant, dynamic, types[canon_id(inner.graph, only(inner.want).id)]
end

# Fuse only a sole scalar plate consumer with a selected sum. Other array
# operands need full broadcast-axis validation; other consumers or WANTs need
# the materialized scan. In either case ordinary native scan lowering applies.
function _authored_scan_sum_consumer(p::Plan, scan_recipe::Recipe)
    # The fused loop streams one cell per step; the seed slot of an
    # init-including scan would need a cell of its own, and a history scan
    # reads its own output vector, so both materialize.
    (_scan_includes_init(scan_recipe.op) || _scan_has_history(scan_recipe.op)) &&
        return nothing
    output_id = canon_id(p.graph, only(scan_recipe.outputs).id)
    any(w -> canon_id(p.graph, w.id) == output_id, _wanted_and_checked(p)) && return nothing
    consumers = filter(p.recipes) do recipe
        output_id in _operand_ids(p.graph, recipe.inputs)
    end
    length(consumers) == 1 || return nothing
    consumer = only(consumers)
    consumer.op isa _AuthoredPlateOp || return nothing
    # Composed plate chains retain separate broadcast-domain checks. Let their
    # ordinary lowering validate those domains against a materialized scan.
    isempty(consumer.op.axis_checks) || return nothing
    _authored_plate_sum_recipe(p, consumer) === nothing && return nothing
    atomic = typeof(consumer.op).parameters[2]
    for (i, input) in enumerate(consumer.inputs)
        if canon_id(p.graph, input.id) == output_id
            i in atomic && return nothing # Ref(errors) consumes the whole vector.
        elseif !(i in atomic || valtype(input) <: Number)
            return nothing
        end
    end
    consumer
end

# The field `name` when `recipe` is a column projection of the scan output
# `rows_id`, `plate(rows) do row; row.name end` (`_scan_column_expr`), else
# `nothing`. The cell is exactly the undeclared field read of its one lane.
function _scan_column_projection_field(p::Plan, recipe::Recipe, rows_id)
    recipe.op isa _AuthoredPlateOp && length(recipe.inputs) == 1 &&
        length(recipe.outputs) == 1 || return nothing
    canon_id(p.graph, only(recipe.inputs).id) == rows_id || return nothing
    1 in typeof(recipe.op).parameters[2] && return nothing # Ref(rows) is whole.
    isempty(recipe.op.axis_checks) || return nothing
    inner = recipe.op.kernel.plan
    length(inner.have) == 1 && length(inner.recipes) == 1 &&
        length(inner.want) == 1 || return nothing
    cell = only(inner.recipes)
    length(cell.inputs) == 1 && length(cell.outputs) == 1 || return nothing
    canon_id(inner.graph, only(cell.inputs).id) ==
        canon_id(inner.graph, only(inner.have).id) || return nothing
    canon_id(inner.graph, only(cell.outputs).id) ==
        canon_id(inner.graph, only(inner.want).id) || return nothing
    valtype(only(inner.want)) === Any || return nothing
    cell.op isa _KernelSourceOp || return nothing
    source = cell.source
    source isa Expr && source.head === :. && length(source.args) == 2 &&
        source.args[2] isa QuoteNode && source.args[2].value isa Symbol &&
        source.args[1] === only(_recipe_source_names(cell)) || return nothing
    source.args[2].value
end

# A scan whose rows are read only through column projections writes each
# projected column directly, so neither the row vector nor a projection pass
# is materialized. Each projection's output must be needed and unsummed: a
# selected total would need the plate's own streamed fold. Returns
# `[(; recipe, field)]` in plan order, or `nothing`.
function _authored_scan_column_projections(p::Plan, scan_recipe::Recipe)
    op = scan_recipe.op
    (_scan_includes_init(op) || _scan_has_history(op)) && return nothing
    g = p.graph
    rows_id = canon_id(g, only(scan_recipe.outputs).id)
    _any_of(v -> canon_id(g, v.id) == rows_id, vcat(_wanted_and_checked(p), p.have)) && return nothing
    columns = Any[]
    for recipe in p.recipes
        rows_id in _operand_ids(g, recipe.inputs) || continue
        field = _scan_column_projection_field(p, recipe, rows_id)
        field === nothing && return nothing
        _authored_plate_total_recipe(p, recipe) === nothing || return nothing
        push!(columns, (; recipe, field))
    end
    isempty(columns) ? nothing : columns
end

# Scalarize only a verified Base arithmetic broadcast over primitive scalar
# operands. Preserve expression nesting, including division after multiplication;
# no monotonicity identity is used to move a transform outside its minimum.
function _scan_terminal_scalar(ex, bindings, scan_names, sample, seed, mod)
    ex isa Real && isprimitivetype(typeof(ex)) && return ex
    ex isa Symbol && return ex in scan_names ? sample : get(bindings, ex, nothing)
    ex isa Expr || return nothing
    if ex.head === :ref
        return length(ex.args) == 2 && _symbol_in(ex.args[1], scan_names) &&
            ex.args[2] === 1 ? seed : nothing
    end
    name, operands = if ex.head === :call
        callee = ex.args[1]
        callee isa Symbol && _is_broadcast_operator(callee) || return nothing
        Symbol(String(callee)[2:end]), ex.args[2:end]
    elseif ex.head === :. && length(ex.args) == 2 &&
           ex.args[2] isa Expr && ex.args[2].head === :tuple
        # Base's @. expansion spells arithmetic as (+).(a, b), rather
        # than the :call node used by explicitly written a .+ b.
        ex.args[1], ex.args[2].args
    else
        return nothing
    end
    _symbol_in(name, (:+, :-, :*, :/)) || return nothing
    isdefined(mod, name) && isconst(mod, name) || return nothing
    _kernel_resolve_binding(mod, name) === getglobal(Base, name) || return nothing
    args = Any[_scan_terminal_scalar(arg, bindings, scan_names, sample, seed, mod)
               for arg in operands]
    _any_of(isnothing, args) && return nothing
    Expr(:call, GlobalRef(Base, name), args...)
end

_scan_terminal_convert(::Nothing, value) = value
_scan_terminal_convert(T::Type, value) = Expr(:call, GlobalRef(Base, :convert), T, value)

function _scan_terminal_eltype(T)
    T <: AbstractVector || return nothing
    E = eltype(T)
    isconcretetype(E) && E <: Union{Float16,Float32,Float64} &&
        (T === Vector{E} || T === AbstractVector{E}) ? E : nothing
end

# A scan may feed several direct minima and one-level dotted transforms, each
# used only by a minimum. Requesting the trajectory or a transform, or giving
# either another consumer, retains the ordinary buffers. Restrict to a typed
# floating trajectory with ordinary vector conversions. Other declarations,
# captured callables and whole-array reads keep the materialized path.
function _authored_scan_terminal_minima(p::Plan, scan_recipe::Recipe)
    op = scan_recipe.op
    (_scan_includes_init(op) && !_scan_has_history(op)) || return nothing
    scan_value = only(scan_recipe.outputs)
    _scan_terminal_eltype(valtype(scan_value)) === nothing && return nothing
    g = p.graph
    scan_id = canon_id(g, scan_value.id)
    any(w -> canon_id(g, w.id) == scan_id, _wanted_and_checked(p)) && return nothing
    scan_index = findfirst(==(scan_recipe), p.recipes)
    available = Set(canon_id(g, v.id) for v in p.have)
    for r in p.recipes[1:scan_index-1], v in r.outputs
        push!(available, canon_id(g, v.id))
    end
    readers(id) = [r for r in p.recipes if any(v -> canon_id(g, v.id) == id, r.inputs)]
    terminal = Any[]
    for reader in readers(scan_id)
        reader.effectful && return nothing
        if reader.op === Base.minimum && length(reader.inputs) == 1
            push!(terminal, (; reduction = reader, transform = nothing, source = nothing))
            continue
        end
        length(reader.outputs) == 1 && reader.op isa _KernelSourceOp || return nothing
        closure = _lane_source_closure(reader)
        closure === nothing && return nothing
        _, _, mod = closure
        source = _lane_expand_dot(_lane_strip_lines(reader.source), mod)
        declared = valtype(only(reader.outputs))
        declared === Any || _scan_terminal_eltype(declared) !== nothing || return nothing
        transform_id = canon_id(g, only(reader.outputs).id)
        any(w -> canon_id(g, w.id) == transform_id, _wanted_and_checked(p)) && return nothing
        names = _recipe_source_names(reader)
        scalar_names, scan_names = Dict{Symbol,Any}(), Set{Symbol}()
        for (name, v) in zip(names, reader.inputs)
            cid = canon_id(g, v.id)
            if cid == scan_id
                push!(scan_names, name)
            else
                T = valtype(v)
                cid in available && T <: Real && isprimitivetype(T) || return nothing
                scalar_names[name] = name
            end
        end
        _scan_terminal_scalar(source, scalar_names, scan_names, :sample, :seed,
            mod) === nothing && return nothing
        downstream = readers(transform_id)
        length(downstream) == 1 || return nothing
        reduction = only(downstream)
        reduction.op === Base.minimum && length(reduction.inputs) == 1 &&
            !reduction.effectful || return nothing
        push!(terminal, (; reduction, transform = reader, source))
    end
    isempty(terminal) && return nothing
    last_index = maximum(findfirst(==(term.reduction), p.recipes) for term in terminal)
    any(r -> r.effectful, p.recipes[scan_index:last_index]) && return nothing
    terminal
end

# A scan read only through one slice `trajectory[lo:hi]`, or one element
# `trajectory[k]`, `last(trajectory)` or `first(trajectory)`, whose other steps
# compute nothing that is read (`_lower_authored_scan_slice_native!`). Returns
# `(; reader, position, lo, hi, params, mod, carry_free, scalar, index_position)`
# or `nothing`. An index supplied as a reader argument can be either an
# integer or a unit range; its runtime type chooses the matching demand.
#
# The scan has no `history` and a pure step; its result is no WANT and is read
# by exactly one recipe, as exactly one of that recipe's inputs (`position`).
# The reader is a pure ordinary source operation (`_lane_source_closure`)
# whose native body is `x[lo:hi]` for the scan's parameter `x`, with Base's
# `:` and bounds that do not read `x` (`begin`/`end` there are the
# trajectory's first and last index). An element read is the one-element
# demand `lo = hi = k` with `scalar = true`: `x[k]` for an index `k` that does
# not read `x`, `last(x)` (`x[end]`, as Base defines it for an array) and
# `first(x)` (`x[begin]`), with Base's `last` and `first`. No effectful recipe
# runs between the scan and its reader, where the slice is emitted.
# `carry_free`: the step reads neither its carry nor history, so each output
# depends on its own step only.
function _authored_scan_slice_demand(p::Plan, scan_recipe::Recipe)
    op = scan_recipe.op
    op isa _AuthoredScanOp && !_scan_has_history(op) || return nothing
    step = op.kernel.plan
    _any_of(r -> r.effectful, step.recipes) && return nothing
    g = p.graph
    scan_id = canon_id(g, only(scan_recipe.outputs).id)
    _any_of(w -> canon_id(g, w.id) == scan_id, _wanted_and_checked(p)) && return nothing
    readers = [r for r in p.recipes if scan_id in _operand_ids(g, r.inputs)]
    length(readers) == 1 || return nothing
    reader = only(readers)
    !reader.effectful && length(reader.outputs) == 1 || return nothing
    positions = findall(v -> canon_id(g, v.id) == scan_id, reader.inputs)
    length(positions) == 1 || return nothing
    position = only(positions)
    closure = _lane_source_closure(reader)
    if closure === nothing
        # A bare call `last(x)` or `first(x)` is a plain operation on its
        # input, not an authored source: read it as the same native body over
        # a placeholder name.
        params = Symbol[Symbol(:argument, i) for i in eachindex(reader.inputs)]
        mod = @__MODULE__
        native = _scan_element_native(reader, position, params)
        native === nothing && return nothing
    else
        _, params, mod = closure
        source = _lane_expand_dot(_lane_strip_lines(reader.source), mod)
        source isa Expr && !_lane_has_macro(source) || return nothing
        native = _lane_strip_lines(_kernel_native_body(source, mod, Set{Symbol}(params)))
    end
    native isa Expr || return nothing
    trajectory = params[position]
    index_position = nothing
    if native.head === :ref && length(native.args) == 2 && native.args[1] === trajectory
        index = native.args[2]
        if index isa Expr && index.head === :call && !isempty(index.args) &&
                _kernel_resolve_binding(mod, index.args[1]) === Base.:(:)
            length(index.args) == 3 || return nothing
            lo, hi, scalar = index.args[2], index.args[3], false
        else
            # `x[:]` is the whole trajectory, not an element.
            index === :(:) && return nothing
            lo = hi = index
            scalar = true
            index isa Symbol && (index_position = findfirst(==(index), params))
        end
    elseif native.head === :call && length(native.args) == 2 && native.args[2] === trajectory
        accessor = _kernel_resolve_binding(mod, native.args[1])
        accessor === Base.last || accessor === Base.first || return nothing
        lo = hi = accessor === Base.last ? :end : :begin
        scalar = true
    else
        return nothing
    end
    trajectory in _source_symbols!(Set{Symbol}(), Expr(:tuple, lo, hi)) &&
        return nothing
    demand = (; reader, position, lo, hi, params, mod, carry_free = false,
              scalar, index_position)
    # The bounds must be expressible over the reader's arguments.
    placeholders = Any[gensym(:argument) for _ in reader.inputs]
    _any_of(isnothing, _scan_slice_bound_exprs(demand, placeholders, :length)) &&
        return nothing
    scan_index = findfirst(r -> r === scan_recipe, p.recipes)
    reader_index = findfirst(r -> r === reader, p.recipes)
    scan_index !== nothing && reader_index !== nothing && scan_index < reader_index ||
        return nothing
    _any_of(r -> r.effectful, p.recipes[(scan_index + 1):(reader_index - 1)]) &&
        return nothing
    carry = canon_id(step.graph, first(step.have).id)
    carry_free = canon_id(step.graph, step.want[2].id) != carry &&
        !_any_of(r -> _any_of(v -> canon_id(step.graph, v.id) == carry, r.inputs), step.recipes)
    (; demand..., carry_free)
end

# The native body of a bare element read `last(x)` or `first(x)` of the scan,
# the reader's only input, named `params[1]`; `nothing` for any other
# operation. (`x[k]` and `x[end]` are authored sources, read through
# `_lane_source_closure`.)
function _scan_element_native(reader::Recipe, position, params)
    op = reader.op
    position == 1 && length(reader.inputs) == 1 &&
        (op === Base.last || op === Base.first) || return nothing
    Expr(:call, op === Base.last ? :last : :first, params[1])
end

# The slice bounds of `demand` over the reader's call arguments, with `end`
# meaning `trajectory_length`; `nothing` for a bound outside the source grammar
# (`_lane_source_node`).
function _scan_slice_bound_exprs(demand, reader_args, trajectory_length)
    ctx = _LaneSourceContext(demand.mod, _named_values(demand.params, reader_args))
    ends = (trajectory_length, 1)
    (_lane_source_node(ctx, demand.lo, ends), _lane_source_node(ctx, demand.hi, ends))
end

# Plates that compute a scan's per-step sequences, and that only that scan (or
# another such plate) consumes, run strip by strip with it: the generated loop
# fills a strip of `_PLATE_STRIP` cells of every such plate, then advances the
# scan over the strip, so their outputs are never stored at full length
# (`_lower_authored_scan_strips!`). A plate qualifies when its output is no
# WANT or HAVE, every use of it is a lane (not `Ref`) argument of a plate in
# the region or an iterated sequence of the scan, and it has no nested plate or
# scan. A composed chain qualifies too: every outer lane shares the strip axis
# (`_plate_strip_ready`), so each absorbed plate's domain is that axis, and its
# own domain checks run on every strip. Returns the region's plate recipes in
# plan order, or `nothing`. An init-including or history scan reads its own output and
# keeps the materialized sequences.
function _authored_scan_strip_region(p::Plan, scan_recipe::Recipe)
    op = scan_recipe.op
    (_scan_includes_init(op) || _scan_has_history(op)) && return nothing
    g = p.graph
    cid(v) = canon_id(g, v.id)
    outside = Set(cid(v) for v in vcat(_wanted_and_checked(p), p.have))
    producer = Dict{ValueId,Recipe}()
    for r in p.recipes, output in r.outputs
        producer[cid(output)] = r
    end
    lanes(r) = r.op isa _AuthoredScanOp ?
        Set(i for i in 2:length(r.inputs) if !(i in typeof(r.op).parameters[2])) :
        Set(i for i in eachindex(r.inputs) if !(i in typeof(r.op).parameters[2]))
    eligible(r) = r.op isa _AuthoredPlateOp && length(r.outputs) == 1 &&
        !(cid(only(r.outputs)) in outside) &&
        !_any_of(x -> x.op isa _AuthoredPlateOp || x.op isa _AuthoredScanOp,
             r.op.kernel.plan.recipes)
    region = Dict{Int,Recipe}()
    frontier = Recipe[]
    for i in lanes(scan_recipe)
        r = get(producer, cid(scan_recipe.inputs[i]), nothing)
        r === nothing || push!(frontier, r)
    end
    while !isempty(frontier)
        r = pop!(frontier)
        (haskey(region, r.id) || !eligible(r)) && continue
        region[r.id] = r
        for i in lanes(r)
            q = get(producer, cid(r.inputs[i]), nothing)
            q === nothing || push!(frontier, q)
        end
    end
    # Keep only plates whose every use is a lane of the scan or of a kept plate.
    changed = true
    while changed
        changed = false
        for (id, r) in collect(region)
            output = cid(only(r.outputs))
            contained = all(p.recipes) do c
                uses = findall(v -> cid(v) == output, c.inputs)
                isempty(uses) && return true
                (c === scan_recipe || haskey(region, c.id)) && issubset(uses, lanes(c))
            end
            contained && continue
            delete!(region, id)
            changed = true
        end
    end
    any(i -> haskey(producer, cid(scan_recipe.inputs[i])) &&
             haskey(region, producer[cid(scan_recipe.inputs[i])].id),
        lanes(scan_recipe)) || return nothing
    [r for r in p.recipes if haskey(region, r.id)]
end

# The carry-independent statements of a plain scan step (`_scan_step_is_plain`)
# that read at least one per-step element: each reads only the step's
# elements, its shared operands and earlier such statements, never the carry
# or a `history` vector. Those that are, or feed, a fold over shared operands
# run as one-cell plates in the scan's strip region (`_scan_hoisted_plate`),
# the step reading their values from the strip. Returns the step recipe
# indices in order, or an empty vector.
function _authored_scan_hoistable(op::_AuthoredScanOp)
    hoisted = Int[]
    (_scan_includes_init(op) || _scan_has_history(op)) && return hoisted
    step = op.kernel
    _scan_step_is_plain(step) || return hoisted
    sp = step.plan
    # A checked call's argument and body dependencies must stay together.
    # The ordinary step retains their checks; individual strip statements do not.
    isempty(sp.checks) || return hoisted
    cid(v) = canon_id(sp.graph, v.id)
    atomic = typeof(op).parameters[2]
    count = length(sp.have)
    iterated = [i for i in 2:count if !(i in atomic)]
    lanes = Set(cid(sp.have[1 + t]) for t in eachindex(iterated))
    shared = Set(cid(v) for v in sp.have[2 + length(iterated):end])
    candidates = Int[]
    candidate_of = Dict{ValueId,Int}()
    for (index, r) in enumerate(sp.recipes)
        length(r.outputs) == 1 && !r.effectful || continue
        inputs = _operand_ids(sp.graph, r.inputs)
        _all_of(c -> c in lanes || c in shared || haskey(candidate_of, c), inputs) || continue
        _any_of(c -> c in lanes || haskey(candidate_of, c), inputs) || continue
        push!(candidates, index)
        candidate_of[cid(only(r.outputs))] = index
    end
    # Hoist only a fold over shared operands (`_scan_step_fold`) and the
    # carry-independent statements it reads: cheaper work already runs beside
    # the carry chain, and moving it out would only add strip buffers.
    keep = Set{Int}()
    pending = [index for index in candidates if _scan_step_fold(_kernel_ops(step)[index])]
    while !isempty(pending)
        index = pop!(pending)
        index in keep && continue
        push!(keep, index)
        for v in sp.recipes[index].inputs
            producer = get(candidate_of, cid(v), nothing)
            producer === nothing || push!(pending, producer)
        end
    end
    append!(hoisted, (index for index in candidates if index in keep))
    hoisted
end

# A step operation that folds over a shared operand, which the strip region
# runs across steps: Base's `evalpoly` (the coefficient-outer chunks) or a
# gathered generator sum (the dose-outer passes).
_scan_step_fold(op) = false
_scan_step_fold(::typeof(evalpoly)) = true
_scan_step_fold(::_KernelReduction) = true

# Step recipe `index` as a one-cell plate: lanes are scan sequences
# (`lane_of`) or earlier hoisted strip buffers (`hoisted_of`), `Ref` operands
# the step's shared ones (`shared_of`). Its one operation is the step's own,
# so a plate lowering whose table is cut at the step's slot reads that slot.
function _scan_hoisted_plate(step, index, lane_of, shared_of, hoisted_of)
    sp = step.plan
    recipe = sp.recipes[index]
    graph = Graph()
    have, callargs, callvalues, atomic = Value[], Any[], Value[], Int[]
    mapped = Dict{ValueId,Value}()
    for v in recipe.inputs
        cid = canon_id(sp.graph, v.id)
        haskey(mapped, cid) && continue
        local_value = value!(graph, v.name, valtype(v); declaration = v.declaration)
        mapped[cid] = local_value
        push!(have, local_value)
        if haskey(lane_of, cid)
            push!(callargs, lane_of[cid].arg)
            push!(callvalues, lane_of[cid].value)
        elseif haskey(hoisted_of, cid)
            push!(callargs, hoisted_of[cid])
            push!(callvalues, Value(v.name, Vector))
        else
            push!(callargs, shared_of[cid].arg)
            push!(callvalues, shared_of[cid].value)
            push!(atomic, length(callargs))
        end
    end
    output = only(recipe.outputs)
    result = value!(graph, output.name, valtype(output); declaration = output.declaration)
    add!(graph, Tuple(_input_list(v -> mapped[canon_id(sp.graph, v.id)], recipe.inputs)) =>
         (result,), recipe.op; cost = recipe.cost, effectful = recipe.effectful,
         source = recipe.source)
    cell_plan = plan(graph; have, want = (result,))
    kernel = _prepare(cell_plan, _lower_with_ops(cell_plan; inline_embedded = false)...)
    kernel = _prepared_kernel(kernel.f, kernel.constants, kernel.callables, kernel.inputs,
        kernel.outputs, kernel.plan, kernel.ast, (step.lowered_recipes[index],))
    (; op = _authored_plate_op(kernel, Tuple(atomic), ()), callargs,
       callvalues)
end

# Append a strip record for each hoisted step statement of `scan_recipe`
# (`_authored_scan_hoistable`) and return the step slots they replace, each
# mapped to its strip buffer. A statement's lanes are the scan sequences its
# step elements come from (a region plate's sequence is that plate's strip
# buffer) and earlier hoisted buffers; its shared operands stay whole.
function _scan_hoisted_records!(records, scan_recipe::Recipe, callargs, hoisted,
                                offset)
    slots = Dict{Int,Symbol}()
    lhs = Dict{Symbol,Symbol}()
    isempty(hoisted) && return (; slots, lhs, types = Any[])
    op = scan_recipe.op
    step = op.kernel
    sp = step.plan
    cid(v) = canon_id(sp.graph, v.id)
    # The step body names each value by the step plan's local (`_varnames`);
    # a hoisted statement is found by that name, whatever its shape (a table
    # call, an inlined source, a call by name).
    step_names = _varnames(sp)
    atomic = typeof(op).parameters[2]
    count = length(sp.have)
    iterated = _vector(Int, (i for i in 2:count if !(i in atomic)))
    shared_positions = _vector(Int, (i for i in 2:count if i in atomic))
    lane_of = Dict(cid(sp.have[1 + t]) =>
        (; arg = callargs[position], value = scan_recipe.inputs[position])
        for (t, position) in enumerate(iterated))
    shared_of = Dict(cid(sp.have[1 + length(iterated) + s]) =>
        (; arg = callargs[position], value = scan_recipe.inputs[position])
        for (s, position) in enumerate(shared_positions))
    hoisted_of = Dict{ValueId,Symbol}()
    # The type of each hoisted value, from its step slot over the element,
    # shared and earlier hoisted types: only concrete numbers are strip-filled
    # (`_scan_hoisted_numbers`), the rest of the step stays as authored.
    types = Dict{ValueId,Any}()
    for (c, lane) in lane_of
        types[c] = Expr(:call, GlobalRef(Base, :eltype), lane.arg)
    end
    for (c, shared) in shared_of
        types[c] = Expr(:call, GlobalRef(Base, :typeof), shared.arg)
    end
    hoisted_types = Any[]
    for index in hoisted
        cell = _scan_hoisted_plate(step, index, lane_of, shared_of, hoisted_of)
        output = only(sp.recipes[index].outputs)
        buffer = gensym(Symbol(:scan_hoisted_, output.name))
        push!(records, (; cell..., lhs = buffer, hints = nothing, recycled = nothing,
                          offset = offset + index - 1, hoisted = true,
                          element_type = nothing))
        hoisted_of[cid(output)] = buffer
        slots[offset + index] = buffer
        lhs[step_names[cid(output)]] = buffer
        inferred = _slot_type_expr(sp.recipes[index], offset + index,
            (types[cid(v)] for v in sp.recipes[index].inputs))
        types[cid(output)] = _declared_body_type(true, sp.recipes[index], output, inferred)
        push!(hoisted_types, types[cid(output)])
    end
    (; slots, lhs, types = hoisted_types)
end

# Whether every hoisted step value is a concrete number, so its strip buffer
# is a plain numeric vector (types folded when the kernel compiles).
@inline _scan_hoisted_numbers() = true
@inline _scan_hoisted_numbers(::Type{T}, rest...) where {T} =
    isconcretetype(T) && T <: Number && _scan_hoisted_numbers(rest...)

# Whether the cells of a strip region's plate share work on a whole array
# (`sum(M * v)` of captured `M` and `v`). Every strip would run it again, so
# that plate runs once ahead of the scan. A shared number's work, repeated once
# per strip, costs less than leaving the strips; so does one entry of an array.
function _plate_shares_array_work(record)
    inner = _plate_body(record.op).plan
    atomic = _plate_atomic(record.op)
    cid(v) = canon_id(inner.graph, v.id)
    shared, arrays = Set{ValueId}(), Set{ValueId}()
    for (i, v) in enumerate(inner.have)
        T = valtype(record.callvalues[i])
        i in atomic || T <: Number || continue
        push!(shared, cid(v))
        T <: AbstractArray && push!(arrays, cid(v))
    end
    isempty(arrays) && return false
    for r in inner.recipes
        _all_of(v -> cid(v) in shared, r.inputs) || continue
        _any_of(v -> cid(v) in arrays, r.inputs) &&
            !(_has_source(r) && Meta.isexpr(r.source, :ref)) && return true
        _each(v -> push!(shared, cid(v)), r.outputs)
    end
    false
end

# Lower a scan together with its strip region: the plates of
# `_authored_scan_strip_region` and the hoisted step statements of
# `_authored_scan_hoistable`. Each record names a plate operation, its call
# arguments and values, its output local, input type hints, recycled buffer
# and the operation-table offset its plate lowering reads from (a region
# plate's slots are reserved at its own position, a hoisted statement's are
# the step's own, so both backend products keep one table). When every lane
# the region reads from outside it, and every other scan sequence, is a vector
# over one axis, the plates run over views of those lanes, one strip at a
# time: the first strip allocates each plate's buffer and every later strip,
# never longer, refills it in place (one allocation, so native reverse AD sees
# no allocate-or-reuse merge), and the step reads hoisted values from their
# strip buffers. Otherwise the plates materialize and the scan runs as usual.
# Values are the same either way: every cell and step is computed as authored,
# in order (only an error a hoisted statement raises can name a later step).
function _lower_authored_scan_strips!(body, scan_recipe::Recipe, records,
                                      hoisting, callargs, lhs, offset,
                                      runtime_ops, runtime_recipes;
                                      type_offset = nothing, recycled = nothing,
                                      columns = nothing, element_type = nothing)
    op = scan_recipe.op
    region_outputs = Dict{Symbol,Nothing}()
    for record in records
        region_outputs[record.lhs] = nothing
    end
    outer = Any[]
    for record in records
        atomic = typeof(record.op).parameters[2]
        for (i, arg) in enumerate(record.callargs)
            (i in atomic || valtype(record.callvalues[i]) <: Number ||
             _symbol_haskey(region_outputs, arg) || arg in outer) && continue
            push!(outer, arg)
        end
    end
    scan_atomic = typeof(op).parameters[2]
    positions = Set(i for i in 2:length(callargs)
                    if !(i in scan_atomic) && _symbol_haskey(region_outputs, callargs[i]))
    others = Any[callargs[i] for i in 2:length(callargs)
                 if !(i in scan_atomic) && !(i in positions)]
    function emit_plates!(block, strip::Bool, reuse::Bool; ordinary = false)
        for record in records
            ordinary && record.hoisted && continue
            args = Any[strip && haskey(views, arg) ? views[arg] : arg
                       for arg in record.callargs]
            _lower_authored_plate_native!(block,
                runtime_ops[1:record.offset], runtime_recipes[1:record.offset],
                record.op, args, record.callvalues, record.lhs, nothing;
                recycled = strip ? nothing : record.recycled,
                input_type_hints = record.hints, element_type = record.element_type,
                into = strip && reuse)
        end
        block
    end
    if isempty(outer) || _any_of(_plate_shares_array_work, records)
        emit_plates!(body, false, false; ordinary = true)
        return _lower_authored_scan_native!(body, op, callargs, lhs, offset; given = scan_recipe.inputs,
                                            type_offset, recycled, columns, element_type)
    end
    lo, hi, axis = gensym(:strip_lo), gensym(:strip_hi), gensym(:strip_axis)
    views = Dict(arg => gensym(:strip_lane) for arg in outer)
    bind_views(block) = (for arg in outer
        push!(block.args, :($(views[arg]) =
            $(GlobalRef(Base, :view))($arg, $lo:$hi)))
    end; block)
    refill = emit_plates!(bind_views(Expr(:block)), true, true)
    fused = Expr(:block,
        :($axis = $(GlobalRef(Base, :axes))($(first(outer)), 1)),
        :($lo = $(GlobalRef(Base, :first))($axis)),
        :($hi = $(GlobalRef(Base, :min))(
            $lo + $(GlobalRef(@__MODULE__, :_PLATE_STRIP)) - 1,
            $(GlobalRef(Base, :last))($axis))))
    emit_plates!(bind_views(fused), true, false)
    _lower_authored_scan_native!(fused, op, callargs, lhs, offset; type_offset, given = scan_recipe.inputs,
        recycled, columns, element_type, strips = (; positions, lo, hi, axis, refill,
                                       hoisted = hoisting.lhs))
    ordinary = emit_plates!(Expr(:block), false, false; ordinary = true)
    _lower_authored_scan_native!(ordinary, op, callargs, lhs, offset; type_offset, given = scan_recipe.inputs,
                                 recycled, columns, element_type)
    ready = Expr(:call, GlobalRef(@__MODULE__, :_plate_strip_ready), outer..., others...)
    isempty(hoisting.types) || (ready = Expr(:&&, ready,
        Expr(:call, GlobalRef(@__MODULE__, :_scan_hoisted_numbers), hoisting.types...)))
    push!(body.args, Expr(:if, ready, fused, ordinary))
    body
end

# A composed plate whose scalar plan is settled but not yet lowered. A later
# scheduling pass may compose it again, so `_fuse_authored_plate_chains` builds
# one `_AuthoredPlateOp` (lowering and compilation) per recipe that remains,
# rather than one per intermediate composition.
struct _AuthoredPlateDraft{A}
    plan::Plan
    lowered_recipes::Tuple
    axis_checks::Tuple
end
struct _AuthoredPlateCellDraft{A}
    plate::_AuthoredPlateDraft{A}
    locality::Union{Nothing,Symbol}
    rows::Bool
    partitioned::Tuple{Vararg{Pair{Symbol,<:AbstractVector}}}
    plan::Union{Nothing,Symbol}
    plan_constant::Tuple{Vararg{Symbol}}
end
const _AuthoredPlateLike = Union{_AuthoredPlateOp,_AuthoredPlateDraft}
const _AuthoredPlateCellLike = Union{_AuthoredPlateCellOp,_AuthoredPlateCellDraft}
_plate_atomic(::_AuthoredPlateOp{K,A}) where {K,A} = A
_plate_atomic(::_AuthoredPlateDraft{A}) where {A} = A
_plate_body(op::_AuthoredPlateOp) = op.kernel
_plate_body(op::_AuthoredPlateDraft) = op

function _built_plate_op(draft::_AuthoredPlateDraft{A}) where {A}
    kernel = _prepare(draft.plan, _lower_with_ops(draft.plan; inline_embedded = false)...)
    # Source RHSs use the original scalar formal names. Keep their original
    # recipe metadata in operation-table order so readable code binds those
    # names to the newly projected scalar arguments, including across chains.
    kernel = _prepared_kernel(kernel.f, kernel.constants, kernel.callables, kernel.inputs,
        kernel.outputs, kernel.plan, kernel.ast, draft.lowered_recipes)
    _authored_plate_op(kernel, A, draft.axis_checks)
end
_built_plate_op(draft::_AuthoredPlateCellDraft) =
    _AuthoredPlateCellOp(_built_plate_op(draft.plate), draft.locality, draft.rows,
                         draft.partitioned, draft.plan, draft.plan_constant)
_built_plate_recipe(r::Recipe) =
    r.op isa Union{_AuthoredPlateDraft,_AuthoredPlateCellDraft} ?
    Recipe(r.id, r.inputs, r.outputs, _built_plate_op(r.op), r.cost, r.cse_key,
           r.effectful, r.source) : r

# Copy a selected scalar plan's checks with its cloned values. Scheduling-only
# body identities outside this selected plan do not participate in the clone.
function _clone_selected_checks!(graph::Graph, source::Plan, mapped, have)
    cid(v::Value) = canon_id(source.graph, v.id)
    cid(id::ValueId) = canon_id(source.graph, id)
    have_ids = Set(canon_id(graph, v.id) for v in have)
    source_have = Set{ValueId}(cid(v) for v in source.have)
    # A call's body is what the selected plan computes inside the call. A body
    # identity the plan takes as an input instead (the mean a law could also
    # compute from its logarithm, supplied here) is no work of the call. Its
    # clone may be a value the composition computes, which the call's own
    # arguments read: ordered after them as body, it would wait for itself.
    computed = Set{ValueId}()
    for r in source.recipes, v in r.outputs
        push!(computed, cid(v))
    end
    copied = InputCheck[]
    for check in source.checks
        haskey(mapped, cid(check.input)) || return false
        all(a -> !(a isa Value) || haskey(mapped, cid(a)), check.args) || return false
        input = mapped[cid(check.input)]
        # A cloned internal formal keeps its declaration: `_plan_checks`
        # recreates its type check after the producer, before its readers.
        # Other input checks belong to HAVE; keep their original cell when
        # composition would turn that boundary into a computed value.
        declaration = input.declaration
        declared_check = check.f isa _AuthoredInputCheck &&
            declaration !== nothing && declaration.role === :input &&
            _plate_check_signature(check.f) == (declaration.type,)
        check.f isa _AuthoredCallCheck || declared_check ||
            canon_id(graph, input.id) in have_ids || return false
        f = check.f
        if f isa _AuthoredCallCheck
            body = Value[]
            for v in _items(f.body)
                id = cid(v::Value)
                id in computed && haskey(mapped, id) && push!(body, mapped[id]::Value)
            end
            f = typeof(f)(Tuple(body))
        end
        args = map(a -> a isa Value ? mapped[cid(a)] : a, check.args)
        push!(copied, _moved_check(check, input.id, f, args))
    end
    append!(graph.checks, copied)
    true
end

# Whether the declaration-only type of `value` (see `_compose_authored_plates`)
# is a concrete type with at least one axis.
_contract_axis_value(::Nothing, g::Graph, value::Value) = false
function _contract_axis_value(value_types, g::Graph, value::Value)
    T = get(value_types(), canon_id(g, value.id), Any)
    T isa Type && isconcretetype(T) && _static_plate_axis_class(T) === :axis
end

_proven_number(T) = T isa Type && T !== Union{} && T <: Number

# Whether a plate's cell returns a number whatever its arguments hold: Julia's
# inference of the cell graph with every input `Any`, the declared locals'
# conversions included. Like an enforced declaration, this holds for every
# binding, since no metadata or exemplar takes part. A cell that returns a
# checked value, `_one_distribution_argument(x, refusal)` in an RKPPL
# constructor argument (a number or a throw), is one. A cell that never
# returns (`Union{}`) proves nothing.
function _plate_cell_always_number(op)
    inner = _plate_body(op).plan
    g = inner.graph
    want = canon_id(g, only(inner.want).id)
    any_inputs = Dict{ValueId,Any}(canon_id(g, v.id) => Any for v in inner.have)
    types = _plate_contract_value_types(inner; have_types = any_inputs)
    _proven_number(get(types, want, Any)) && return true
    # Inference does not open a source operation's generated function for
    # abstract arguments, so read the producing call itself.
    r = get(inner.producer, want, nothing)
    r === nothing ? false : _source_call_returns_number(r)
end

# A loop's index vector, `collect(a:b)`, `collect(axes(v, d))` or
# `collect(eachindex(v))`, as RKPPL lowers a `@plate for` iterator
# (`_plate_index_values`). The first two always have one axis. The third has
# at least one unless `eachindex(v)` is itself zero-dimensional, which only a
# zero-dimensional Cartesian-indexed array (or a custom `eachindex` method)
# gives; a plate over it would return its cell value itself (decision on
# todo 0i0i8dg).
function _index_vector_value(g::Graph, value::Value)
    ids = producers_of(g, value.id)
    length(ids) == 1 || return false
    r = g.recipes[only(ids)]
    analyzed = _cell_native(r)
    analyzed === nothing && return false
    native, params, mod = analyzed
    Meta.isexpr(native, :call, 2) && _cell_binding(native.args[1], mod) === Base.collect ||
        return false
    inner = native.args[2]
    Meta.isexpr(inner, :call) || return false
    f = _cell_binding(inner.args[1], mod)
    f === Base.eachindex && length(inner.args) == 2 ||
        f === Base.axes && length(inner.args) == 3 ||
        f === Base.:(:) && length(inner.args) == 3
end

# A gather of an array's entries at a vector of indices (`_readonly_gather`,
# or `_readonly_gather_runs` once bound indices carry their runs), as RKPPL
# reads `z[group]`. Every method taking `indices::AbstractVector{<:Integer}`
# returns a vector along the indices' one axis (a view, or a cell window's
# rows), so indices declared as a vector, or a loop's index vector, prove that
# axis. Without such indices the scalar method may apply (`array[index]`).
function _gather_axis_value(g::Graph, value::Value)
    ids = producers_of(g, value.id)
    length(ids) == 1 || return false
    r = g.recipes[only(ids)]
    _index_run_gather(r.op) && length(r.inputs) == 2 ||
        r.op === _readonly_gather_runs && length(r.inputs) == 3 || return false
    indices = r.inputs[2]
    any(declaration -> declaration.type <: AbstractVector,
        _authored_boundary_declarations(g, indices)) || _index_vector_value(g, indices)
end

# Whether a source recipe's value is a call whose function returns a number for
# arguments of any type (`Base._return_type` with every argument `Any`).
function _source_call_returns_number(r::Recipe)
    length(r.outputs) == 1 || return false
    analyzed = _cell_native(r; outlined = true)
    analyzed === nothing && return false
    native, params, mod = analyzed
    Meta.isexpr(native, :call) && !isempty(native.args) || return false
    callee, arguments = native.args[1], native.args[2:end]
    _native_callee_shadowed(callee, params) && return false
    _any_of(a -> Meta.isexpr(a, (:..., :parameters, :kw)), arguments) && return false
    f = _cell_binding(callee, mod)
    f isa Function || return false
    _proven_number(_promote_op(f, ntuple(_ -> Any, length(arguments))...))
end


# Compose selected scalar DAGs only at code generation. The public graph and
# Plan retain every named array node, so another WANT/HAVE query can still
# materialize it or cut the graph there. A whole-array/Ref use is a boundary,
# as is any additional selected consumer; no source expression is rewritten.
#
# `value_types`, when given, returns the plan's declaration-only value types
# (`_plate_contract_value_types`): what Julia infers for each value from the
# enforced HAVE declarations and declared locals, never from metadata or
# exemplars. Like a declaration it holds for every binding, so a batched
# operand such as `1:length(weights)` with `weights::Vector{Float64}` proves
# the producer's axis although the range itself declares nothing.
function _compose_authored_plates(g::Graph, producer::Recipe, consumer::Recipe;
                                  value_types = nothing)
    # With a zero-axis producer Julia returns its cell value directly. If that
    # value is a collection, the next broadcast reads its elements rather than
    # receiving the collection as one cell. Keep that binding boundary unless
    # an enforced source declaration, or a type inferred from enforced
    # declarations alone, proves a nonzero producer axis, or a declaration
    # proves a numeric cell result, or the cell's own operations return a
    # number for any argument values (`_plate_cell_always_number`).
    # Metadata/exemplars alone do not constrain rebinding.
    producer_atomic = _plate_atomic(producer.op)
    constrained_axis = any(enumerate(producer.inputs)) do (index, input)
        # Aliases share declarations enforced at their HAVE or bound boundary.
        # Metadata and exemplars alone still do not constrain rebinding.
        !(index in producer_atomic) && (any(
            declaration -> _static_plate_axis_class(declaration.type) === :axis,
            _authored_boundary_declarations(g, input)) ||
            _contract_axis_value(value_types, g, input) || _index_vector_value(g, input) ||
            _gather_axis_value(g, input))
    end
    result_declaration = only(_plate_body(producer.op).plan.want).declaration
    numeric_cell = result_declaration !== nothing &&
                   result_declaration.type <: Number ||
                   !constrained_axis && _plate_cell_always_number(producer.op)
    constrained_axis || numeric_cell || return nothing
    scalar_graph = Graph()
    callvalues = Value[]
    scalar_have = Value[]
    atomic = Int[]
    positions = Dict{Tuple{ValueId,Bool},Int}()
    checks = Tuple[]
    readable_recipes = Dict{Int,Recipe}()
    producer_id = canon_id(g, only(producer.outputs).id)

    function append_body(recipe, replacement = nothing)
        op = recipe.op
        body = _plate_body(op)
        inner = body.plan
        old_atomic = _plate_atomic(op)
        mapped = Dict{ValueId,Value}()
        input_positions = Vector{Tuple}(undef, length(recipe.inputs))
        for (index, (outer, input)) in enumerate(zip(recipe.inputs, inner.have))
            cid = canon_id(g, outer.id)
            if replacement !== nothing && cid == producer_id
                mapped[canon_id(inner.graph, input.id)] = replacement.value
                input_positions[index] = replacement.axes
                continue
            end
            key = (cid, index in old_atomic)
            position = get!(positions, key) do
                push!(callvalues, outer)
                push!(scalar_have, value!(scalar_graph, input.name, valtype(input);
                                         declaration = input.declaration))
                last(key) && push!(atomic, length(callvalues))
                length(callvalues)
            end
            mapped[canon_id(inner.graph, input.id)] = scalar_have[position]
            input_positions[index] = (position,)
        end
        # Preserve all absorbed domain checks, including singleton/empty axes
        # and unused formals. Flattening only the scalar dependencies loses them.
        # A loop, not `Int[… for index in group for position in …]`
        # (`construction_iteration.jl`): `group` is untyped.
        function remap(group)
            positions_read = Int[]
            for index in group, position in input_positions[index]
                push!(positions_read, position)
            end
            return Tuple(unique(positions_read))
        end
        append!(checks, (remap(group) for group in op.axis_checks))
        batched = Int[]
        for index in 1:length(recipe.inputs)
            index in old_atomic || push!(batched, index)
        end
        axes = remap(batched)
        push!(checks, axes)
        for (recipe_index, r) in enumerate(inner.recipes)
            ins = Tuple(_input_list(v -> mapped[canon_id(inner.graph, v.id)], r.inputs))
            outs = Tuple(_input_list(v -> get!(mapped, canon_id(inner.graph, v.id)) do
                value!(scalar_graph, v.name, valtype(v); declaration = v.declaration)
            end, r.outputs))
            copied = add!(scalar_graph, ins => outs, r.op; cost = r.cost,
                          effectful = r.effectful, source = r.source)
            readable_recipes[copied.id] = body.lowered_recipes[recipe_index]
        end
        _clone_selected_checks!(scalar_graph, inner, mapped, scalar_have) || return nothing
        (; value = mapped[canon_id(inner.graph, only(inner.want).id)], axes)
    end

    intermediate = append_body(producer)
    intermediate === nothing && return nothing
    result = append_body(consumer, intermediate)
    result === nothing && return nothing
    # Keep the complete HAVE boundary, including unused axis arguments.
    scalar_plan = plan(scalar_graph; have = scalar_have, want = (result.value,))
    draft = _AuthoredPlateDraft{Tuple(atomic)}(scalar_plan,
        Tuple(readable_recipes[r.id] for r in scalar_plan.recipes), Tuple(unique(checks)))
    Recipe(consumer.id, Tuple(callvalues), consumer.outputs, draft,
           producer.cost + consumer.cost, nothing, false, consumer.source)
end

# Whether joining `producer` into its reader would run it once for every column
# of a matrix: its cells run over vectors, and the reader's over a declared
# array of more dimensions. It then keeps its own loop and its result.
function _plate_repeats(producer::Recipe, consumer::Recipe)
    consumer.op isa _AuthoredPlateLike && !(consumer.op isa _AuthoredPlateCellLike) || return false
    lanes(r) = Any[valtype(v) for (i, v) in enumerate(r.inputs) if !(i in _plate_atomic(r.op))]
    _any_of(T -> T <: AbstractArray{<:Any,2} || T <: AbstractArray{<:Any,3}, lanes(consumer)) &&
        _all_of(T -> T <: Union{AbstractVector,Number,Tuple}, lanes(producer))
end

# A plate whose cell returns a tuple (`(a, b, c)`) that other plates read only
# through constant entries (`t[2]`) keeps, in one query's plan, only the work of
# the entries that plan reads: a query computes a value only when asked, and a
# cell sharing its locals among several values (one evaluation per index) must
# not make every query pay for all of them. An unread entry takes the value of a
# read one, so the cell keeps its arity and its readers are unchanged, and the
# statements only unread entries need leave the cell. Effectful work stays.
function _drop_unread_plate_entries(p::Plan)
    g = p.graph
    boundary = Set(canon_id(g, v.id) for v in vcat(p.have, _wanted_and_checked(p)))
    recipes = collect(p.recipes)
    # A sliced plate keeps its inputs, so the readers stay current.
    readers = _recipe_readers_if_plates(g, recipes)
    changed = false
    for (index, producer) in enumerate(recipes)
        producer.op isa _AuthoredPlateLike && length(producer.outputs) == 1 || continue
        cid = canon_id(g, only(producer.outputs).id)
        cid in boundary && continue
        read = _plate_entries_read(g, recipes, cid, _readers_of(readers, cid))
        read === nothing && continue
        sliced = _plate_keeping_entries(producer, read)
        sliced === nothing && continue
        recipes[index] = sliced
        changed = true
    end
    changed || return p
    producer = _producers(g, recipes)
    Plan(g, p.have, p.want, recipes, producer, p.cost, p.candidates)
end

# The positions of the recipes reading each canonical value, so that finding a
# value's readers costs its readers rather than a scan of every recipe (a scan
# per plate made plate fusion quadratic in the plan). `nothing` entries are
# removed recipes. Callers that replace a recipe update it through
# `_remove_readers!` and `_add_readers!`.
function _recipe_readers(g::Graph, recipes)
    readers = Dict{ValueId,Set{Int}}()
    for (index, r) in enumerate(recipes)
        r === nothing || _add_readers!(readers, g, r, index)
    end
    readers
end
# Loops over the abstractly typed inputs, not `foreach`, which would compile
# once per input tuple type.
function _add_readers!(readers, g::Graph, r::Recipe, index)
    for v in r.inputs
        push!(get!(Set{Int}, readers, canon_id(g, v.id)), index)
    end
end
function _remove_readers!(readers, g::Graph, r::Recipe, index)
    for v in r.inputs
        delete!(readers[canon_id(g, v.id)], index)
    end
end
# Only a plate's readers are ever asked for: a plan without one builds no index.
_recipe_readers_if_plates(g::Graph, recipes) =
    any(r -> r !== nothing && r.op isa _AuthoredPlateLike, recipes) ?
        _recipe_readers(g, recipes) : Dict{ValueId,Set{Int}}()
# The positions of the recipes reading `cid`, ascending.
_readers_of(readers, cid) = haskey(readers, cid) ? sort!(collect(readers[cid])) : Int[]

# The tuple entries the readers of plate output `cid` read, or `nothing` when
# one reads it otherwise: every reader must be a plate (or one cell of one)
# zipping it, whose cell reads it only as `t[k]` with a literal `k`. `positions`
# narrows the recipes searched for readers (`_readers_of`).
function _plate_entries_read(g::Graph, recipes, cid, positions = eachindex(recipes))
    read = Set{Int}()
    found = false
    for at in positions
        r = recipes[at]
        cid in _operand_ids(g, r.inputs) || continue
        found = true
        cell = r.op isa _AuthoredPlateCellLike
        cell && canon_id(g, first(r.inputs).id) == cid && return nothing
        op = cell ? r.op.plate : r.op
        op isa _AuthoredPlateLike || return nothing
        inputs = cell ? _slice(r.inputs, 2:length(r.inputs)) : r.inputs
        inner = _plate_body(op).plan
        ig = inner.graph
        results = Set(canon_id(ig, v.id) for v in inner.want)
        for (position, outer) in enumerate(inputs)
            canon_id(g, outer.id) == cid || continue
            position in _plate_atomic(op) && return nothing
            have = canon_id(ig, inner.have[position].id)
            have in results && return nothing
            for q in inner.recipes
                _any_of(v -> canon_id(ig, v.id) == have, q.inputs) || continue
                k = _constant_tuple_entry(q)
                k === nothing && return nothing
                push!(read, k)
            end
        end
    end
    found ? read : nothing
end

# `k` when recipe `q` is the source `t[k]` of its one input with a literal
# integer `k`, otherwise `nothing`.
function _constant_tuple_entry(q::Recipe)
    q.op isa _KernelSourceOp && length(q.inputs) == 1 && length(q.outputs) == 1 &&
        !q.effectful || return nothing
    source = q.source
    Meta.isexpr(source, :ref, 2) && source.args[2] isa Int || return nothing
    source.args[1] === only(_recipe_source_names(q)) || return nothing
    source.args[2]
end

# The position in `inner.recipes` of the source tuple of its inputs a plate cell
# returns, or `nothing` when the cell returns anything else.
function _plate_tuple_statement(inner::Plan)
    ig = inner.graph
    result = canon_id(ig, only(inner.want).id)
    at = findfirst(q -> any(v -> canon_id(ig, v.id) == result, q.outputs), inner.recipes)
    at === nothing && return nothing
    tuple = inner.recipes[at]
    tuple.op isa _KernelSourceOp && length(tuple.outputs) == 1 && !tuple.effectful ||
        return nothing
    Meta.isexpr(tuple.source, :tuple, length(tuple.inputs)) &&
        tuple.source.args == _recipe_source_names(tuple) || return nothing
    at
end

# `producer` with a cell computing only tuple entries `read`, or `nothing` when
# its cell is not a source tuple of its inputs, every entry is read, or the
# entries left unread need effectful work.
function _plate_keeping_entries(producer::Recipe, read::Set{Int})
    op = producer.op
    body = _plate_body(op)
    inner = body.plan
    ig = inner.graph
    length(body.lowered_recipes) == length(inner.recipes) || return nothing
    result = canon_id(ig, only(inner.want).id)
    at = _plate_tuple_statement(inner)
    at === nothing && return nothing
    tuple = inner.recipes[at]
    n = length(tuple.inputs)
    !isempty(read) && _runtime_call(issubset, read, 1:n)::Bool && length(read) < n || return nothing
    stand_in = tuple.inputs[minimum(read)]
    inputs = Tuple(k in read ? tuple.inputs[k] : stand_in for k in 1:n)
    # A later fusion pass can see the same unread slots after they have
    # already been replaced. Preserve plan identity when no dependency changes;
    # cell composition uses it to detect that it has reached a fixed point.
    _all_of(k -> canon_id(ig, inputs[k].id) == canon_id(ig, tuple.inputs[k].id), 1:n) &&
        return nothing
    recipes = Recipe[q for q in inner.recipes]
    recipes[at] = Recipe(tuple.id, inputs, tuple.outputs, tuple.op, tuple.cost,
                         nothing, false, tuple.source)
    needed = Set((result,))
    keep = falses(length(recipes))
    for index in reverse(eachindex(recipes))
        q = recipes[index]
        _any_of(v -> canon_id(ig, v.id) in needed, q.outputs) || continue
        keep[index] = true
        for v in q.inputs
            push!(needed, canon_id(ig, v.id))
        end
    end
    _any_of(index -> !keep[index] && recipes[index].effectful, eachindex(recipes)) &&
        return nothing
    sliced = _partial_subplan(inner, inner.have, inner.want, recipes[keep])
    draft = _AuthoredPlateDraft{_plate_atomic(op)}(sliced,
        Tuple(body.lowered_recipes[keep]), op.axis_checks)
    Recipe(producer.id, producer.inputs, producer.outputs, draft, producer.cost,
           nothing, producer.effectful, producer.source)
end

# A plate whose planned cell no longer reads a shared operand (a capture or
# `Ref`) stops taking it, and the work only such operands
# needed leaves the plan: a cell of one value of a shared cell computes nothing
# only the other values read (snag `sibling-only-pla-2b3df69e`). A zipped
# operand stays, as it shapes the domain. Already-built cells may retain
# unused formals after their own planning, so they need the same pruning.
#
# The plan's input checks (`checks`) read values too. A check of a HAVE input
# runs wherever the plan reads that input, so the values it names stay, as do
# those of a check left to this plan (`InputCheck.owed`); the check of a computed
# value (a call's result, a produced formal) runs where that value is computed, so
# its arguments stay with the recipe computing it.
# A check whose argument left the plan would leave the plan's checks with it
# (`_plan_checks`): a bound size read only by `input_check!` (todo `0r7gp8k`).
# `value_types()`: the types of the plan's values (`_plate_contract_value_types`),
# asked for only where a check alone reads an operand.
function _drop_unread_plate_operands!(g::Graph, recipes, want, checks = InputCheck[];
                                      value_types = nothing)
    replaced = Recipe[]
    for (index, r) in enumerate(recipes)
        r === nothing && continue
        trimmed = _plate_without_unread_operands(g, r; value_types)
        trimmed === nothing && continue
        recipes[index] = trimmed
        push!(replaced, r)
    end
    isempty(replaced) && return false
    # A bound constant that no recipe read before stays: a later step finds it in
    # the plan (`_own_bound_return!`). All other work that nothing reads goes, also
    # what an earlier pass left behind.
    reads = Set{ValueId}()
    for r in Iterators.flatten((recipes, replaced))
        r === nothing || union!(reads, _operand_ids(g, r.inputs))
    end
    read = Set(canon_id(g, v.id) for v in want)
    produced = _output_ids(g, recipes)
    checked = Dict{ValueId,Vector{InputCheck}}()
    read_arguments!(c) = for a in c.args
        a isa Value && push!(read, canon_id(g, a.id))
    end
    for c in checks
        input = canon_id(g, c.input)
        input in produced && !c.owed ? push!(get!(Vector{InputCheck}, checked, input), c) :
            read_arguments!(c)
    end
    for index in reverse(eachindex(recipes))
        r = recipes[index]
        r === nothing && continue
        if r.effectful || _any_of(in(read), _operand_ids(g, r.outputs)) ||
                r.op isa _BoundConstant && !_any_of(in(reads), _operand_ids(g, r.outputs))
            union!(read, _operand_ids(g, r.inputs))
            for v in r.outputs
                foreach(read_arguments!, get(checked, canon_id(g, v.id), InputCheck[]))
            end
        else
            recipes[index] = nothing
        end
    end
    true
end

# Plate (or cell) recipe `r` of `g` without the shared operands its cell does
# not read, or `nothing` when it reads them all.
function _plate_without_unread_operands(g::Graph, r::Recipe; value_types = nothing)
    cell = r.op isa _AuthoredPlateCellLike
    op = cell ? r.op.plate : r.op
    op isa _AuthoredPlateLike || return nothing
    body = _plate_body(op)
    inner = body.plan
    length(body.lowered_recipes) == length(inner.recipes) || return nothing
    ig = inner.graph
    read = Set(canon_id(ig, v.id) for v in inner.want)
    for q in inner.recipes, v in q.inputs
        push!(read, canon_id(ig, v.id))
    end
    atomic = _plate_atomic(op)
    inputs = cell ? _slice(r.inputs, 2:length(r.inputs)) : r.inputs
    # So do the cell's checks: without one of its arguments a check would leave
    # the cell, with what it asks of the others (todo `1wsebma`). An operand
    # whose type `g` proves, or whose inferred type is the declared one, passes:
    # no check has to read it.
    operands = Dict{ValueId,Value}()
    for position in atomic
        cid = canon_id(ig, inner.have[position::Int].id)
        cid in read || (operands[cid] = inputs[position::Int])
    end
    isempty(operands) && return nothing
    passes(a, T) = a isa Value && (operand = get(operands, canon_id(ig, a.id), nothing);
                                   operand !== nothing && (_kernel_source_proves(g, operand, T) ||
                                       _value_type_proves(value_types, canon_id(g, operand.id), T)))
    for c in inner.checks
        types = _authored_check(c.f) ? _plate_check_signature(c.f) : ()
        for (i, a) in enumerate(c.args)
            a isa Value && !(length(types) == length(c.args) && passes(a, types[i])) &&
                push!(read, canon_id(ig, a.id))
        end
    end
    unread = Set{Int}()
    for position in atomic
        canon_id(ig, inner.have[position::Int].id) in read || push!(unread, position::Int)
    end
    isempty(unread) && return nothing
    ig = _graph_without_check_arguments(ig, Set{ValueId}(
        cid for cid in keys(operands) if !(cid in read)))
    kept = Int[]
    for position in 1:length(inputs)::Int
        position in unread || push!(kept, position)
    end
    moved = Dict{Int,Int}(old => new for (new, old) in enumerate(kept))
    checks = Any[]
    for group in op.axis_checks
        push!(checks, _moved_positions(moved, group))
    end
    draft = _AuthoredPlateDraft{_moved_positions(moved, atomic)}(
        _partial_subplan(ig, inner.have[kept], inner.want, collect(inner.recipes)),
        body.lowered_recipes, Tuple(checks))
    cell || return Recipe(r.id, _slice(inputs, kept), r.outputs, draft, r.cost, nothing,
                          r.effectful, r.source)
    Recipe(r.id, (first(r.inputs), _slice(inputs, kept)...), r.outputs,
           _AuthoredPlateCellDraft(draft, r.op.locality, r.op.rows, r.op.partitioned,
                                   r.op.plan, r.op.plan_constant),
           r.cost, nothing, r.effectful, r.source)
end

_value_type_proves(value_types, id::ValueId, @nospecialize(T)) =
    value_types !== nothing && _check_type_proven(get(value_types(), id, Any), T)

# `g`, where the check of a call asks nothing of the arguments in `dropped`,
# canonical ids. A check of such arguments alone keeps them: a plan without them
# leaves it out.
function _graph_without_check_arguments(g::Graph, dropped::Set{ValueId})
    checks = copy(g.checks)
    changed = false
    for (index, c) in enumerate(checks)
        types = _call_check_types(c)
        types === nothing && continue
        kept = Int[i for (i, a) in enumerate(c.args)
                   if !(a isa Value && canon_id(g, a.id) in dropped)]
        (isempty(kept) || length(kept) == length(c.args)) && continue
        names = typeof(c.f).parameters[2]::Tuple
        f = _AuthoredCallCheck{Core.apply_type(Tuple, Any[types[i] for i in kept]...),
                               Tuple(Any[names[i] for i in kept])}(c.f.body)
        checks[index] = InputCheck(c.input, f, Tuple(Any[c.args[i] for i in kept]))
        changed = true
    end
    changed || return g
    _graph_copy(g; checks)
end

# Whether a plate several cells read (`consumers`, cell recipes) is left for the
# cell lowering to compute at the union of the rows those cells read
# (`_cell_pushdowns` / `_CellEmitter`, cell_windows.jl) instead of being copied
# into each cell. Copying runs the plate's cell once per reading cell: an
# `@plate for` cell observed twice (snag `partition-over-s-c28c8326`) ran its
# whole body once for each observation's plate in a partition, where the whole
# kernel runs it once. Leaving it needs a row form (`_cell_plate_form`: its
# inputs are its body's distinct HAVE ports and it has a batched one) and each
# cell reading it only as a batched argument of one kind of cell. The cell
# lowering composes it after all when its pushdown is then refused
# (`_cell_outlined_pushdowns`).
function _shared_cell_producer(g::Graph, producer::Recipe, consumers)
    producer.op isa _AuthoredPlateLike && length(producer.outputs) == 1 || return false
    inner = producer.op isa _AuthoredPlateOp ? producer.op.kernel.plan : producer.op.plan
    roots = ValueId[canon_id(inner.graph, v.id) for v in inner.have]
    length(roots) == length(producer.inputs) && allunique(roots) || return false
    atomic = _plate_atomic(producer.op)
    any(k -> !(k in atomic), eachindex(producer.inputs)) || return false
    cid = canon_id(g, only(producer.outputs).id)
    rows = first(consumers).op.rows
    all(consumers) do c
        c.op isa _AuthoredPlateCellLike && c.op.rows === rows || return false
        shared = _plate_atomic(c.op.plate)
        canon_id(g, first(c.inputs).id) != cid &&
            all(k -> canon_id(g, c.inputs[k].id) != cid || !(k - 1 in shared),
                2:length(c.inputs))
    end
end

# `compose_shared`: whether a plate read only by several cells is copied into
# each of them (`true`), left for the cell lowering when `_shared_cell_producer`
# admits it (`false`), or copied only when its output is in the given set.
function _fuse_authored_plate_chains(original::Plan; cells_only = false,
                                     compose_shared::Union{Bool,Set{ValueId}} = false,
                                     have_types = nothing)
    p = _drop_unread_plate_entries(original)
    recipes = Union{Nothing,Recipe}[p.recipes...]
    boundary = Set(canon_id(p.graph, v.id) for v in vcat(p.have, _wanted_and_checked(p)))
    changed = p !== original
    # Declaration-only value types of the selected plan, inferred on the first
    # composition that needs them. Composition rewrites recipes but keeps every
    # outer value and its type. `have_types` supplies the types of HAVE values
    # that carry no declaration of their own (`_composed_cell_plan`).
    contract_types = Ref{Any}(nothing)
    function value_types()
        contract_types[] === nothing &&
            (contract_types[] = _plate_contract_value_types(p; have_types, checked = true))
        contract_types[]
    end
    # The checks that read each value, as an argument or as the call result
    # they check. A composed plate's output is no longer computed, and a plan
    # runs only the checks whose values it computes (`_plan_checks`), so an
    # output composes only when each of its checks cannot fail.
    checked = Dict{ValueId,Vector{InputCheck}}()
    for c in p.checks
        push!(get!(Vector{InputCheck}, checked, canon_id(p.graph, c.input)), c)
        for a in c.args
            a isa Value || continue
            list = get!(Vector{InputCheck}, checked, canon_id(p.graph, a.id))
            c in list || push!(list, c)
        end
    end
    unchecked(cid) = all(c -> _check_proven(p.graph, c, value_types()),
                         get(checked, cid, InputCheck[]))
    readers = _recipe_readers_if_plates(p.graph, recipes)
    function set_recipe!(index, recipe)
        old = recipes[index]
        old === nothing || _remove_readers!(readers, p.graph, old, index)
        recipe === nothing || _add_readers!(readers, p.graph, recipe, index)
        recipes[index] = recipe
    end
    # A plate's output, unless it is a boundary value, and the positions of the
    # recipes that read it, ascending.
    function consumers_of(index)
        producer = recipes[index]
        producer === nothing && return nothing
        producer.op isa _AuthoredPlateLike || return nothing
        length(producer.outputs) == 1 || return nothing
        cid = canon_id(p.graph, only(producer.outputs).id)
        cid in boundary && return nothing
        unchecked(cid) || return nothing
        consumers = _readers_of(readers, cid)
        all(>(index), consumers) || return nothing
        return cid, consumers
    end
    # Composing a consumer can leave an earlier producer with fewer readers: a
    # branch composed into the plate it reconverges into leaves their shared
    # producer read by that plate alone. Both passes therefore repeat until
    # neither composes. Each composition removes a recipe, so this terminates,
    # and a producer body is copied only into its sole remaining reader(s).
    progressed = true
    while progressed
        progressed = false
        for index in eachindex(recipes)
            found = consumers_of(index)
            found === nothing && continue
            cid, consumers = found
            length(consumers) == 1 || continue
            cells_only && !(recipes[only(consumers)].op isa _AuthoredPlateCellLike) && continue
            _plate_repeats(recipes[index], recipes[only(consumers)]) && continue
            composed = _compose_plate_into(p.graph, recipes[index], recipes[only(consumers)], cid;
                value_types)
            composed === nothing && continue
            set_recipe!(only(consumers), composed)
            set_recipe!(index, nothing)
            progressed = true
        end
        # A plate read only by cells of other plates composes into each cell,
        # unless the cell lowering computes it once at the union of their rows
        # (`_shared_cell_producer`). Each consumer retains its own selected
        # positions, so even disjoint selections run only the producer cells
        # they actually read.
        for index in eachindex(recipes)
            found = consumers_of(index)
            found === nothing && continue
            cid, consumers = found
            length(consumers) >= 2 || continue
            all(c -> recipes[c].op isa _AuthoredPlateCellLike, consumers) || continue
            compose = compose_shared isa Bool ? compose_shared : cid in compose_shared
            compose || !_shared_cell_producer(p.graph, recipes[index],
                Recipe[recipes[c] for c in consumers]) || continue
            composed = [_compose_plate_into(p.graph, recipes[index], recipes[c], cid;
                                            value_types)
                for c in consumers]
            any(isnothing, composed) && continue
            foreach(set_recipe!, consumers, composed)
            set_recipe!(index, nothing)
            progressed = true
        end
        changed |= progressed
    end
    # Not the types a check enforces (`checked`): no check may rest on another here.
    given_types = Ref{Any}(nothing)
    changed |= _drop_unread_plate_operands!(p.graph, recipes, p.want, p.checks; value_types = () -> begin
        given_types[] === nothing && (given_types[] = _plate_contract_value_types(p; have_types))
        given_types[]
    end)
    changed || return p
    selected = Recipe[_built_plate_recipe(r) for r in recipes if r !== nothing]
    producer = _producers(p.graph, selected)
    Plan(p.graph, p.have, p.want, selected, producer, p.cost, p.candidates)
end

# When both assignments are selected, the untyped one can provide the
# original value to a typed local. Only the local converts. Sharing any
# earlier would let a supplied value of one port bypass the other call.
function _share_local_calls(p::Plan)
    eligible(r) = !r.effectful && length(r.outputs) == 1 && r.cse_key !== nothing &&
        !_authored_key(r.cse_key) && !_kernel_call_boundary(r)
    typed(r) = eligible(r) && _assigned_type(only(r.outputs)) !== Any
    any(typed, p.recipes) || return p

    # Neither call may move ahead of its own check. Do not extend the
    # lifetime of an array that a later call could overwrite, either.
    g = p.graph
    protected = Set{ValueId}()
    for c in p.checks
        if c.f isa _AuthoredCallCheck
            union!(protected, _operand_ids(g, c.f.body))
        else
            push!(protected, canon_id(g, c.input))
        end
    end
    key(r) = (r.cse_key, _operand_ids(g, r.inputs))
    raw = Dict{Any,Int}()
    for (i, r) in enumerate(p.recipes)
        eligible(r) || continue
        v = only(r.outputs)
        v.declaration === nothing && _holds_no_array(valtype(v)) &&
            !(canon_id(g, v.id) in protected) && (raw[key(r)] = i)
    end
    isempty(raw) && return p

    sources = Dict{Int,Recipe}()
    for (i, r) in enumerate(p.recipes)
        typed(r) && !(canon_id(g, only(r.outputs).id) in protected) || continue
        j = get(raw, key(r), 0)
        j == 0 && continue
        # A later input check can narrow an untyped result's apparent
        # type. A call in between could reuse its storage even then.
        between = @view p.recipes[min(i,j)+1:max(i,j)-1]
        any(q -> q.effectful || _calls_others(q) || !isempty(_asked_inputs(q)), between) && continue
        sources[r.id] = p.recipes[j]
    end
    isempty(sources) && return p
    selected = Recipe[]
    emitted = Set{Int}()
    for r in p.recipes
        r.id in emitted && continue
        source = get(sources, r.id, nothing)
        if source !== nothing
            # Compute the common expression where it first occurs.
            if !(source.id in emitted)
                push!(selected, source)
                push!(emitted, source.id)
            end
            v = only(source.outputs)
            r = Recipe(r.id, (v,), r.outputs, identity, 0.0, nothing, false,
                       Expr(:call, GlobalRef(Base, :identity), v.name))
        end
        push!(selected, r)
        push!(emitted, r.id)
    end
    Plan(g, p.have, p.want, selected, _producers(g, selected), p.cost, p.candidates, p.checks)
end

# Both backend products keep plate boundaries until lowering. Shared cell work
# belongs inside its plate's nonempty-domain guard, not in the enclosing plan.
_lowering_plan(p::Plan) = _fuse_authored_plate_chains(_share_local_calls(p))

# The plan a native program is compiled from (`prepare`, `prepare_nonallocating`
# and a kernel they embed): a single-use gather `rows = W[index, :]` whose rows
# are multiplied by another matrix and summed over the second dimension is one
# loop that reads `W` in place (`_gathered_sum_plan`, lane_sources.jl), except
# where a plate cell reads the sum at its rows. A bound-statistics region's
# arms (`_LSRegion`), which `js_source` emits, are `_lowering_plan`'s and keep
# the authored statements.
_native_lowering_plan(p::Plan) = _gathered_sum_plan(_lowering_plan(p); shared = false)

# Shared recipes of a cell that contains another plate. Delegates to the
# shared plate-invariant chokepoint (`plate_invariants.jl`); the native
# lowering emits them once inside the outer plate's nonempty guard and passes
# their frontier to the residual cell. `proven` (`_cell_inputs_proven`) leaves
# out of the shared work the inputs whose checks could fail.
#
# Shared work behind a statement of the cell that may throw (`late_shared`)
# leaves the cell too: kept there, every cell would compute it again. `head`
# lists what the lowering runs ahead of the cells for it, after `moved`, as
# positions in `inner.recipes`, each with whether it is shared work. Where the
# cell's own statements ahead of it are proven pure (`late_prologue`), the
# first cell runs them there first, so it raises what it raises as written.
# Statements that compute arrays or run plates have no such proof, and running
# them once more would cost a cell's work, so the shared work runs ahead of
# them: a plate whose first cell would raise, and whose shared work raises as
# well, then reports the shared work's error. Computing the shared work at the
# first cell instead would carry its value through the cell loop, and reverse
# mode records a carried array at every cell.
#
# A plate or scan over shared values alone is shared work too. It has no
# operation to call, so the run of `head` that holds it is one plan, lowered as
# the cell is (`regions`, each with the recipes it stands for): a plate that only
# a sum of the same run reads streams into it, as it does within a cell.
#
# `checks` are the cell's input checks that run ahead of its statements and
# that the evidence does not prove. They come first in the cell, so the first
# cell runs them ahead of its late work as well.
Base.@nospecializeinfer function _nested_contract_types(@nospecialize(atomic), @nospecialize(callvalues))
    types = Any[]
    for pos in 1:length(callvalues)::Int
        push!(types, _plate_contract_argument_type(valtype(callvalues[pos]), pos in atomic))
    end
    Tuple(types)
end

Base.@nospecializeinfer function _nested_plate_invariants(
        inner::Plan, @nospecialize(atomic), @nospecialize(callvalues);
        @nospecialize(proven = nothing), @nospecialize(arguments = nothing))
    ig = inner.graph
    # The cells `_lower_authored_plate_loop_native!` lowers whole (`nested`);
    # every other cell keeps its codegen-time invariant grouping.
    any(q -> q.op isa _AuthoredPlateOp, inner.recipes) || return nothing
    all_types = arguments !== nothing && length(arguments)::Int == length(inner.have) ?
        _tuple(arguments) :
        _nested_contract_types(atomic, callvalues)
    shared = Any[]
    for pos in eachindex(inner.have)
        push!(shared, (pos in atomic || valtype(callvalues[pos]) <: Number) ?
            all_types[pos] : nothing)
    end
    shared_types = Tuple(shared)
    split = _split_plate_invariants(inner, shared_types; all_types, proven,
                                    allow_result = false, require_concrete = false)
    split === nothing && return nothing
    moved = split.moved
    late = _nested_late_invariants(inner, split; regions = true)
    isempty(moved) && isempty(late) && return nothing
    residual = Recipe[r for (i, r) in enumerate(inner.recipes) if !(i in moved) && !(i in late)]
    head = Tuple{Int,Bool}[(i, true) for i in late]
    if !isempty(late) && split.late_prologue
        ahead = [i for i in 1:last(late) if !(i in moved)]
        any(ahead) do i
            op = inner.recipes[i].op
            op isa _SharedCall || op isa _LoweredOnlyOp && !(i in late)
        end || (head = [(i, i in late) for i in ahead])
    end
    checks = InputCheck[]
    if !isempty(late) && proven !== nothing
        accepted, oks = Dict{ValueId,Bool}(), _items(proven)
        for k in 1:min(length(inner.have), length(oks))
            accepted[canon_id(ig, inner.have[k].id)] = oks[k]::Bool
        end
        for check in inner.checks
            read = ValueId[canon_id(ig, a.id) for a in check.args if a isa Value]
            all(in(keys(accepted)), read) && !all(cid -> accepted[cid], read) &&
                push!(checks, check)
        end
    end
    produced = Set(canon_id(ig, v.id) for i in Iterators.flatten((moved, late))
                   for v in inner.recipes[i].outputs)
    frontier = Value[]
    for q in residual, v in q.inputs
        cid = canon_id(ig, v.id)
        cid in produced && !any(f -> canon_id(ig, f.id) == cid, frontier) &&
            push!(frontier, v)
    end
    (; moved, head, checks, frontier, residual,
       regions = _nested_shared_regions(inner, head, frontier))
end

# The runs of shared work in `head` that hold a plate or scan, as plans of cell
# plan `inner`: each computes the values that the residual cell (`frontier`) or
# a later part of `head` reads.
function _nested_shared_regions(inner::Plan, head, frontier)
    g = inner.graph
    id(v) = canon_id(g, v.id)
    regions = NamedTuple{(:indices, :plan),Tuple{Vector{Int},Plan}}[]
    position = 1
    while position <= length(head)
        stop = something(findnext(!last, head, position), length(head) + 1)
        indices = Int[first(head[k]) for k in position:stop-1]
        position = something(findnext(last, head, stop), length(head) + 1)
        recipes = Recipe[inner.recipes[i] for i in indices]
        any(r -> r.op isa _LoweredOnlyOp, recipes) || continue
        produced = Set(id(only(r.outputs)) for r in recipes)
        have = Value[]
        for r in recipes, v in r.inputs
            id(v) in produced || any(h -> id(h) == id(v), have) || push!(have, v)
        end
        read = Set(id(v) for v in frontier)
        for k in stop:length(head), v in inner.recipes[first(head[k])].inputs
            push!(read, id(v))
        end
        want = Value[only(r.outputs) for r in recipes if id(only(r.outputs)) in read]
        isempty(want) || push!(regions, (; indices, plan = _partial_subplan(inner, have, want, recipes)))
    end
    regions
end

# The call that runs input check `check` on `args` in a lowered body.
_input_check_call(check::InputCheck, args...) =
    Expr(:call, GlobalRef(@__MODULE__, :_input_check),
         _authored_check(check.f) ? QuoteNode(_program_check(check.f)) :
             _function_name(check.f), (a isa Function ? _function_name(a) : a for a in args)...)
_function_name(f::Function) = GlobalRef(_parentmodule(f), _nameof(f))

# `producer` (an authored plate with output `cid`) composed into `consumer`, an
# authored plate or one cell of one, or `nothing` when the consumer reads that
# output other than per cell.
function _compose_plate_into(g::Graph, producer::Recipe, consumer::Recipe, cid;
                             value_types = nothing)
    # A plate cell composes its producer as its plate does; its first input is
    # the cell index, which the producer never is.
    cell = consumer.op isa _AuthoredPlateCellLike
    cell && canon_id(g, first(consumer.inputs).id) == cid && return nothing
    plate = cell ? Recipe(consumer.id, _slice(consumer.inputs, 2:length(consumer.inputs)), consumer.outputs,
        consumer.op.plate, consumer.cost, nothing, false, consumer.source) : consumer
    plate.op isa _AuthoredPlateLike || return nothing
    atomic = _plate_atomic(plate.op)
    any(position -> position in atomic && canon_id(g, plate.inputs[position].id) == cid,
        eachindex(plate.inputs)) && return nothing
    composed = _compose_authored_plates(g, producer, plate; value_types)
    composed === nothing && return nothing
    cell || return composed
    Recipe(composed.id, (first(consumer.inputs), composed.inputs...), composed.outputs,
        _AuthoredPlateCellDraft(composed.op, consumer.op.locality, consumer.op.rows,
                                consumer.op.partitioned, consumer.op.plan,
                                consumer.op.plan_constant),
        composed.cost, nothing, false, composed.source)
end

function _plate_dependencies(plan::Plan, root_ids::Set{ValueId})
    graph = plan.graph
    dependencies = Dict{ValueId,Set{ValueId}}()
    for input in plan.have
        cid = canon_id(graph, input.id)
        dependencies[cid] = cid in root_ids ? Set((cid,)) : Set{ValueId}()
    end
    recipe_dependencies = Vector{Set{ValueId}}(undef, length(plan.recipes))
    for (recipe_index, recipe) in enumerate(plan.recipes)
        roots = Set{ValueId}()
        for input in recipe.inputs
            union!(roots, get(dependencies, canon_id(graph, input.id), Set{ValueId}()))
        end
        recipe_dependencies[recipe_index] = roots
        for output in recipe.outputs
            cid = canon_id(graph, output.id)
            haskey(dependencies, cid) || (dependencies[cid] = copy(roots))
        end
    end
    (; values = dependencies, recipes = recipe_dependencies)
end

function _authored_plate_condition(callargs, roots, positions, atomic)
    tests = Any[Expr(:call, GlobalRef(@__MODULE__, :_authored_plate_is_axis),
                     callargs[positions[root]])
                for root in sort!(collect(roots); by = root -> positions[root])
                if !(positions[root] in atomic)]
    isempty(tests) && return false
    foldl((left, right) -> Expr(:||, left, right), tests)
end

# The coordinates at which a scheduled recipe group runs. The group is emitted
# once, inside the cell loop. A root that is one-dimensional when called runs
# it at every coordinate. Otherwise it runs at the first coordinate and, when a
# root holds an axis, again wherever a dimension that root keeps changes. A
# group whose roots hold no axis (a scalar passed through an untyped port) is a
# plate invariant: computed at the first coordinate and reused at every later
# one. A root whose declared type is an array of rank two or more is an axis
# and never one-dimensional, so its runtime tests are left out.
function _authored_plate_schedule(callargs, roots, positions, atomic, callvalues,
                                  index, previous, first_coordinate)
    declared_axis(root) =
        _static_plate_axis_class(valtype(callvalues[positions[root]])) === :axis
    undeclared = Set(root for root in roots if !declared_axis(root))
    unconditional = _authored_plate_runtime_unconditional(
        callargs, undeclared, positions, atomic)
    changed = _authored_plate_changed(
        callargs, roots, positions, atomic, index, previous)
    rerun = length(undeclared) < length(roots) ? changed : Expr(:&&,
        _authored_plate_condition(callargs, roots, positions, atomic), changed)
    condition = Expr(:||, first_coordinate, rerun)
    unconditional === false ? condition : Expr(:||, unconditional, condition)
end

function _authored_plate_changed(callargs, roots, positions, atomic,
                                 index, previous)
    tests = Any[
        Expr(:call, GlobalRef(@__MODULE__, :_plate_dependency_changed),
             index, previous, callargs[positions[root]])
        for root in sort!(collect(roots); by = root -> positions[root])
        if !(positions[root] in atomic)
    ]
    isempty(tests) && return false
    foldl((left, right) -> Expr(:||, left, right), tests)
end

function _authored_plate_recipe_groups(inner::Plan, dependencies,
                                       positions, atomic, callvalues;
                                       late_shared::Set{Int} = Set{Int}())
    groups = Tuple{Set{ValueId},Vector{Int}}[]
    for (recipe_index, recipe) in enumerate(inner.recipes)
        length(recipe.outputs) == 1 || throw(ArgumentError(
            "an authored plate currently requires single-output scalar recipes"))
        roots = get(dependencies,
                    canon_id(inner.graph, only(recipe.outputs).id), Set{ValueId}())
        dynamic = Set{ValueId}(root for root in roots
                      if !(positions[root] in atomic) &&
                         !(valtype(callvalues[positions[root]]) <: Number))
        is_late = isempty(dynamic) && recipe_index in late_shared
        prev_late = !isempty(groups) && isempty(first(last(groups))) &&
            first(last(groups)[2]) in late_shared
        if !isempty(groups) && first(last(groups)) == dynamic && prev_late == is_late
            push!(last(groups)[2], recipe_index)
        else
            push!(groups, (dynamic, [recipe_index]))
        end
    end
    groups
end

# A run of plate invariants that `_split_plate_invariants` moves above the loop
# past the cell's own work keeps the first cell's order only while that work,
# or the run itself, is pure and nonthrowing. The split proves this when it
# lowers the plate, for the methods defined then (todo 0d1nbk3). Ahead of the
# run, `_plate_hoist_guard` asks Julia again, for the methods defined when it
# compiles the plate. While either still holds, the call is empty. Otherwise,
# where the run is free of effects, the call computes it once more; if that
# throws, the call evaluates the cell's own work at the first cell, with its
# effects and its errors, as the plate as written does there, and then raises
# the run's error. The loop never starts, so the work runs only once.
#
# Work that keeps state of its own (a scan, its slice or a nested plate) cannot
# be evaluated at the first cell on its own: no call guards a run behind it.
_plate_guard_prefix_recipe(recipe::Recipe) =
    !(recipe.op isa Union{_AuthoredPlateOp,_AuthoredScanOp,_AuthoredPlateCellOp})

# Evaluate the cell's own work `recipe_indices` (in plan order) at the first
# cell into `block`. Its values take fresh names, typed as declared, so a
# declared conversion raises where the cell raises it; `locals` names the
# values computed ahead of it.
Base.@nospecializeinfer function _plate_first_cell_prefix!(
        block::Expr, inner::Plan, recipe_indices, locals, op_offset::Int,
        @nospecialize(callargs), @nospecialize(callvalues), prepared_arguments,
        @nospecialize(atomic), output_axes)
    g = inner.graph
    names = Dict{ValueId,Symbol}(locals)
    declared = Set{Symbol}()
    cell = gensym(:plate_first_cell)
    push!(block.args, Expr(:(=), cell,
        Expr(:call, GlobalRef(@__MODULE__, :_plate_first_cell), output_axes)))
    for i in recipe_indices
        recipe = inner.recipes[i]
        _plate_guard_prefix_recipe(recipe) || throw(ArgumentError(
            "internal: cell work that cannot run at the first cell was evaluated there"))
        output = only(recipe.outputs)
        out = gensym(Symbol(:plate_first_, output.name))
        args = Any[_authored_plate_scalar_ref(inner, names, callargs, callvalues,
                       prepared_arguments, atomic, input, cell, true;
                       read = GlobalRef(@__MODULE__, :_plate_first_cell_read))
                   for input in recipe.inputs]
        # A read takes a name, through which the stable rewrites read it as
        # they read a cell's own (`_rw_first_cell_program`).
        for (k, arg) in enumerate(args)
            arg isa Expr || continue
            args[k] = gensym(:plate_first_read)
            push!(block.args, Expr(:(=), args[k], arg))
        end
        recipe.op isa _BoundConstant || _declare_typed_output!(block, output, out, declared)
        _lower_plate_recipe_native!(block, recipe, args, out,
            Expr(:ref, _CALLABLES_ARG, op_offset + i), nothing;
            slot_inlines = _inline_sources_enabled())
        names[canon_id(g, output.id)] = out
    end
    block
end

# The names of `visible` that `node` reads, in order of first use.
function _plate_program_reads!(found::Vector{Symbol}, node, visible::Set{Symbol})
    if node isa Symbol
        node in visible && !(node in found) && push!(found, node)
    elseif node isa Expr && !(node.head in (:quote, :inert))
        foreach(arg -> _plate_program_reads!(found, arg, visible), node.args)
    end
    found
end

# The guard ahead of the invariant run `run` (recipe indices in plan order)
# that the plate computes above its loop past the cell's own work `prefix`:
# a call of `_plate_hoist_guard` with a program that computes the run and one
# that evaluates the work at the first cell, both over the names the body binds
# ahead of the run (`locals` for the values). A copy that is a plate program
# binds its prepared arguments itself (`deferred`), and so do these programs.
# `nothing` where they would take too many values.
Base.@nospecializeinfer function _plate_hoist_guard_call(
        inner::Plan, run::Vector{Int}, prefix::Vector{Int}, locals, op_offset::Int,
        @nospecialize(callargs), @nospecialize(callvalues), prepared_arguments,
        @nospecialize(atomic), output_axes; deferred = nothing, raw_arguments = ())
    g = inner.graph
    computed = Expr(:block)
    entered = Dict{ValueId,Symbol}(locals)
    names = copy(entered)
    declared = Set{Symbol}()
    for i in run
        recipe = inner.recipes[i]
        output = only(recipe.outputs)
        out = gensym(Symbol(:plate_guard_, output.name))
        args = Any[_authored_plate_scalar_ref(inner, names, callargs, callvalues,
                       prepared_arguments, atomic, input, nothing, false)
                   for input in recipe.inputs]
        recipe.op isa _BoundConstant || _declare_typed_output!(computed, output, out, declared)
        _lower_plate_recipe_native!(computed, recipe, args, out,
            Expr(:ref, _CALLABLES_ARG, op_offset + i), nothing;
            slot_inlines = _inline_sources_enabled())
        names[canon_id(g, output.id)] = out
    end
    work = _plate_first_cell_prefix!(Expr(:block), inner, prefix, locals, op_offset,
        callargs, callvalues, prepared_arguments, atomic, output_axes)
    visible = Set{Symbol}((_CALLABLES_ARG, _CONSTANTS_ARG))
    output_axes isa Symbol && push!(visible, output_axes)
    foreach(a -> a isa Symbol && push!(visible, a), prepared_arguments)
    foreach(a -> a isa Symbol && push!(visible, a), callargs)
    union!(visible, values(entered))
    # The preparation reads the plate's arguments as the body binds them.
    foreach(a -> a isa Symbol && push!(visible, a), raw_arguments)
    for block in (computed, work)
        preparation = deferred === nothing ? Any[] : _needed_deferred(deferred, block)
        prepend!(block.args, preparation)
        for statement in preparation
            name = _assignment_symbol(statement)
            name === nothing || delete!(visible, name)
        end
    end
    # Every name a program binds is its own (`gensym`), so none hides one.
    captures = _plate_program_reads!(_plate_program_reads!(Symbol[], computed, visible),
                                     work, visible)
    length(captures) <= _PLATE_CALL_MAX_ARGUMENTS || return nothing
    program(block) = _PlateProgram(Expr(:function, Expr(:tuple, captures...),
                                        Expr(:block, block.args..., nothing)))
    Expr(:call, GlobalRef(@__MODULE__, :_plate_hoist_guard),
         program(computed), program(work), captures...)
end

# CartesianIndices advances its first dimension at every coordinate. A recipe
# with any one-dimensional array/tuple root can therefore be evaluated
# unconditionally in the scalar loop: even when that root is singleton-expanded,
# recomputation is semantically identical under the plate's pure-recipe
# contract. Keeping this decision in generated code removes loop-carried
# scheduler control from the common vector-plate kernel while retaining the
# dependency scheduler for higher-dimensional partial-axis broadcasts.
function _authored_plate_unconditional_group(
        roots, positions, atomic, callvalues)
    _any_of(roots) do root
        position = positions[root]
        position in atomic && return false
        type = valtype(callvalues[position])
        type <: AbstractVector || type <: Tuple
    end && return true
    # A recipe that reads every argument the plate runs over: from one
    # coordinate to the next, at least one of them moves to another entry,
    # whatever their shapes.
    read = Set{Int}(positions[root] for root in roots)
    !isempty(roots) && _all_of(eachindex(callvalues)) do position
        position in read || position in atomic || valtype(callvalues[position]) <: Number
    end
end

const _PlateCollected = Union{Base.Generator,AbstractSet,Base.ValueIterator,
    (getfield(Base.Iterators, name) for name in (:Zip, :Enumerate, :Filter, :Rest, :Take, :Drop,
        :TakeWhile, :DropWhile, :Flatten, :ProductIterator, :PartitionIterator, :Reverse, :Accumulate))...}
# The same decision from the VALUE a call receives. A port without a declared
# type (`observations = domain(plan)`, one graph serving several plan types)
# keeps the scheduling guard above at lowering time, but the generated body is
# compiled for the concrete argument types: this trait is a constant there, so
# a one-dimensional domain drops the guard and its per-coordinate bookkeeping
# exactly as a declared `UnitRange`/`Vector` domain does, while a runtime
# scalar keeps the guard (and its value, computed at the first coordinate).
@inline _plate_unconditional_root(::AbstractVector) = true
@inline _plate_unconditional_root(::Tuple) = true
# An iterator that broadcasting collects into an array of its elements: the
# cells read that array, so each has an element of its own.
@inline _plate_unconditional_root(::_PlateCollected) = true
@inline _plate_unconditional_root(_) = false

function _authored_plate_runtime_unconditional(callargs, roots, positions, atomic)
    tests = Any[]
    for root in sort!(_runtime_collect(roots); by = root -> positions[root])
        positions[root] in atomic && continue
        push!(tests, Expr(:call, GlobalRef(@__MODULE__, :_plate_unconditional_root),
                          callargs[positions[root]]))
    end
    isempty(tests) && return false
    foldl((left, right) -> Expr(:||, left, right), tests)
end

function _authored_plate_scalar_ref(inner::Plan, locals, callargs,
                                    callvalues, prepared_arguments, atomic,
                                    input::Value, index, looped::Bool;
                                    read = nothing)
    graph = inner.graph
    cid = canon_id(graph, input.id)
    have_index = findfirst(value -> canon_id(graph, value.id) == cid, inner.have)
    if have_index !== nothing
        arg = callargs[have_index]
        # Numbers and explicit `Ref` arguments are statically scalar. Keep them
        # as ordinary loop invariants instead of routing them through a
        # broadcast wrapper and indexed projection on every coordinate.
        statically_scalar = have_index in atomic ||
                            valtype(callvalues[have_index]) <: Number
        # Every looped coordinate comes from `CartesianIndices(output_axes)`,
        # with `output_axes` the `combine_axes` of these same preprocessed
        # arguments, so the read is in bounds by construction — Base's own
        # broadcast `copyto!` reads `bc[I]` under `@inbounds` on the same
        # contract. Only this projection is unchecked; the cell body keeps
        # its own bounds checks. A checked read keeps LLVM from vectorizing
        # the cell loop.
        # `read` replaces the projection (`_plate_first_cell_read`).
        looped && !statically_scalar || return arg
        read === nothing || return Expr(:call, read, prepared_arguments[have_index], index)
        return _inbounds_value(Expr(:call, GlobalRef(Base.Broadcast, :_broadcast_getindex),
                                    prepared_arguments[have_index], index))
    end
    locals[cid]
end

# Dose-outer lowering of a gathered generator-sum cell (`_KernelReduction`).
#
# A cell `sum(w[j] * get(u, t - s[j], 0.0) for j in eachindex(s); init = 0.0)`
# runs observation-outer as authored: per cell, one pass over the doses, each
# testing whether its lag is in range. With the doses and `u` shared by every
# cell, the same sum runs dose-outer — one pass over the cells per dose, each
# cell accumulating `add_sum(acc, term)` in the authored dose order, so every
# cell's value is the authored fold, bitwise — and when the gather index moves
# by exactly one per cell (checked at run time, `_plate_affine_index`), each
# pass splits at the window where the index is in range: a contiguous read of
# `u` without the test there, the default outside. That is the shape of a
# hand-written shifted-slice accumulation loop.
#
# The plan is static: the materialized pointwise result is the reduction
# recipe's output, every other cell recipe is a plate invariant (computed once
# above the loop), and the iterator and gather source read invariants only.
# The types are checked when the body is compiled (`_plate_reduction_ready`);
# otherwise the ordinary cell loop runs.
# The generated cell function is part of the kernel's type. This planner
# only reads its callables table after it has found a candidate reduction.
Base.@nospecializeinfer function _plate_reduction_plan(
        inner::Plan, @nospecialize(inner_kernel), dependencies,
        root_positions, atomic, callvalues, pointwise_lhs)
    pointwise_lhs === nothing && return nothing
    graph = inner.graph
    want = canon_id(graph, only(inner.want).id)
    dynamic(cid) = Set{ValueId}(root for root in get(dependencies, cid, Set{ValueId}())
                       if !(root_positions[root] in atomic) &&
                          !(valtype(callvalues[root_positions[root]]) <: Number))
    recipe_index = nothing
    for (position, recipe) in enumerate(inner.recipes)
        length(recipe.outputs) == 1 || return nothing
        output = canon_id(graph, only(recipe.outputs).id)
        if output == want
            recipe_index = position
        elseif !isempty(dynamic(output))
            return nothing
        end
    end
    recipe_index === nothing && return nothing
    recipe = inner.recipes[recipe_index]
    roots = dynamic(want)
    isempty(roots) && return nothing
    _plate_reduction_kind(getfield(inner_kernel, :callables)[recipe_index], recipe, recipe_index,
                          roots, input -> dynamic(canon_id(graph, input.id)))
end

# Which fold-outer lowering the plate's value recipe admits, from its
# operation, or `nothing`. `dynamic(input)` names the plate roots an input
# varies with; the fold's iterator and coefficients must vary with none.
_plate_reduction_kind(op, recipe, recipe_index, roots, dynamic) = nothing
# A generator sum (the table holds its parts, `_KernelReduction`): gathered
# (`get(A, K, D)`, dose-outer) or gather-free.
Base.@nospecializeinfer function _plate_reduction_kind(
        @nospecialize(f::_KernelReduction), recipe, recipe_index, roots, dynamic)
    II, XI, KI, AI = (typeof(f)::DataType).parameters
    for position in (II..., AI...)
        isempty(dynamic(recipe.inputs[position])) || return nothing
    end
    (; kind = Val(getfield(f, :index) === nothing ? :sum : :gather), recipe_index, recipe,
       roots, iterator = II, init = XI, index = KI, source = AI)
end
# A cell that is exactly Base's `evalpoly(x, c)` (an authored `evalpoly(x, c)`
# over two ports is stored as the bare function, inputs in argument order)
# with coefficients `c` shared by every cell.
function _plate_reduction_kind(::typeof(evalpoly), recipe, recipe_index, roots,
                               dynamic)
    length(recipe.inputs) == 2 || return nothing
    isempty(dynamic(recipe.inputs[2])) || return nothing
    (; kind = Val(:evalpoly), recipe_index, recipe, roots)
end

# Fill a recycled lane buffer (`_lane_reuse`) instead of evaluating
# `allocation`, a call, when it fits; `recycled` is a recycle argument of
# `_lower_with_ops`. A lane slot keeps a fresh allocation (`_lane_keep!`).
# The choice between the two buffers is made inside `_lane_acquire`, so the
# program receives one array from one call (see there).
function _lane_allocation(recycled, eltype, output_axes, allocation)
    allocation isa Expr && allocation.head === :call &&
        length(allocation.args) - 1 in _LANE_ACQUIRE_ARITIES &&
        !any(arg -> arg isa Expr && arg.head in (:parameters, :kw, :...),
             allocation.args) || throw(ArgumentError(
        "a lane allocation must be a positional call with " *
        "$(_LANE_ACQUIRE_ARITIES) arguments; got $allocation"))
    Expr(:call, GlobalRef(@__MODULE__, :_lane_acquire), recycled, eltype,
         output_axes, allocation.args...)
end

# `@inbounds` for generated code, which carries no macro calls.
_inbounds_expr(ex) = Expr(:block, Expr(:inbounds, true), ex, Expr(:inbounds, :pop))
function _inbounds_value(ex)
    value = gensym(:inbounds_value)
    Expr(:block, Expr(:inbounds, true), Expr(:local, Expr(:(=), value, ex)),
         Expr(:inbounds, :pop), value)
end

# The compile-time check of a generator-sum reduction (`_plate_reduction_ready`)
# over the recipe's argument types: a HAVE port's per-cell element (or atomic
# value) type, an invariant local's own type.
function _plate_reduction_ready_call(reduction, inner::Plan, locals, root_positions,
                                     plate_type_exprs, op_offset, plate_eltype)
    graph = inner.graph
    types = Any[haskey(root_positions, canon_id(graph, input.id)) ?
                plate_type_exprs[canon_id(graph, input.id)] :
                Expr(:call, GlobalRef(Base, :typeof), locals[canon_id(graph, input.id)])
                for input in reduction.recipe.inputs]
    Expr(:call, GlobalRef(@__MODULE__, :_plate_reduction_ready),
         Expr(:ref, _CALLABLES_ARG, op_offset + reduction.recipe_index),
         plate_eltype, Expr(:curly, GlobalRef(Core, :Tuple), types...))
end

# A fold-outer pass computes the cell at every coordinate, so the plate's value
# recipe must run at every coordinate, as it does for a domain value that is a
# vector or tuple when called.
function _plate_reduction_every_cell(ready, reduction, callargs, root_positions,
                                     atomic, callvalues)
    _authored_plate_unconditional_group(
        reduction.roots, root_positions, atomic, callvalues) && return ready
    Expr(:&&, _authored_plate_runtime_unconditional(
        callargs, reduction.roots, root_positions, atomic), ready)
end

# The tiles of a fold-outer pass over a one-axis plate: `body` runs per tile
# with `lo:hi` its positions in `cells`; `tile_cells(body)` runs `body` per cell
# of the tile. A tile of `_PLATE_FOLD_TILE` cells keeps its accumulators and
# cell values in the first-level cache across the passes.
function _plate_fold_tiles(count, lo, hi, body)
    tile = GlobalRef(@__MODULE__, :_PLATE_FOLD_TILE)
    Expr(:for, :($lo = 1:$tile:$count), Expr(:block,
        :($hi = $(GlobalRef(Base, :min))($lo + $tile - 1, $count)), body))
end
_plate_tile_cells(cells, position, lo, hi, cell, body) =
    Expr(:for, :($position = $lo:$hi),
        Expr(:block, :($cell = $(_inbounds_value(:($cells[$position])))), body))
# The plate total adds the cells in coordinate order, as the cell loop does.
_plate_fold_total(accumulator, cells, count, position, cell, entry) =
    Expr(:for, :($position = 1:$count), Expr(:block,
        :($cell = $(_inbounds_value(:($cells[$position])))),
        :($accumulator = $(GlobalRef(@__MODULE__, :_plate_total_add))(
            $accumulator, $(_inbounds_value(entry))))))

function _lower_plate_reduction_native(::Val{:gather}, reduction, inner::Plan,
                                       locals, callargs,
                                       callvalues, raw_arguments, prepared_arguments,
                                       atomic, root_positions, plate_type_exprs, op_offset,
                                       plate_eltype, output_axes, pointwise_lhs,
                                       accumulator, cell_loop)
    recipe = reduction.recipe
    graph = inner.graph
    arguments(cell) = Any[_authored_plate_scalar_ref(
        inner, locals, callargs, callvalues, prepared_arguments, atomic,
        input, cell, true) for input in recipe.inputs]
    select(positions, cell) = arguments(cell)[collect(Int, positions)]
    ready = _plate_reduction_every_cell(
        _plate_reduction_ready_call(reduction, inner, locals, root_positions,
                                    plate_type_exprs, op_offset, plate_eltype),
        reduction, callargs, root_positions, atomic, callvalues)

    parts = gensym(:plate_reduction)
    cells = gensym(:plate_cells)
    count = gensym(:plate_count)
    iterator = gensym(:plate_iterator)
    source = gensym(:plate_source)
    element = gensym(:plate_element)
    index_of = gensym(:plate_index_of)
    affine = gensym(:plate_affine)
    first_index = gensym(:plate_first_index)
    lo = gensym(:plate_lo)
    hi = gensym(:plate_hi)
    position = gensym(:plate_position)
    cell = gensym(:plate_cell)
    entry = :($pointwise_lhs[$cell])
    step(f, extra...) = _inbounds_expr(:($entry = $parts.$f(
        $entry, $element, $(extra...), $(arguments(cell)...))))
    window(range, body) = Expr(:for, Expr(:(=), position, range),
        Expr(:block, Expr(:(=), cell, _inbounds_value(:($cells[$position]))), body))
    every(body) = Expr(:for, Expr(:(=), cell,
        :($(GlobalRef(@__MODULE__, :_plate_cells))($cells))), Expr(:block, body))
    # The index function passed to the out-of-line check (`_PlateCellIndex`).
    # Its per-cell arguments are the raw plate arguments, read at the cell:
    # each must span the plate's axes (no singleton expansion), which also
    # puts every cell in bounds.
    index_arguments = Any[]
    spanning = Any[]
    for position in reduction.index
        cid = canon_id(graph, recipe.inputs[position].id)
        have_index = get(root_positions, cid, nothing)
        if have_index === nothing
            push!(index_arguments, Expr(:call,
                GlobalRef(@__MODULE__, :_PlateSharedArgument), locals[cid]))
        elseif have_index in atomic || valtype(callvalues[have_index]) <: Number
            push!(index_arguments, Expr(:call,
                GlobalRef(@__MODULE__, :_PlateSharedArgument), callargs[have_index]))
        else
            push!(index_arguments, Expr(:call,
                GlobalRef(@__MODULE__, :_PlateCellArgument), raw_arguments[have_index]))
            push!(spanning, raw_arguments[have_index])
        end
    end
    isempty(spanning) || (ready = Expr(:&&, ready, Expr(:call,
        GlobalRef(@__MODULE__, :_plate_spans), output_axes, spanning...)))
    index_function = Expr(:call, GlobalRef(@__MODULE__, :_PlateCellIndex),
        :($parts.index), element, Expr(:tuple, index_arguments...))
    gathered = _inbounds_value(:($source[$first_index + ($position - 1)]))
    passes = quote
        $iterator = $parts.iterator($(select(reduction.iterator, nothing)...))
        $source = $parts.array($(select(reduction.source, nothing)...))
        $(every(_inbounds_expr(:($entry = $parts.init($(select(reduction.init, cell)...))))))
        for $element in $iterator
            $index_of = $index_function
            ($affine, $first_index) =
                $(GlobalRef(@__MODULE__, :_plate_affine_index))($index_of, $cells)
            if $affine
                ($lo, $hi) = $(GlobalRef(@__MODULE__, :_plate_gather_window))(
                    $source, $first_index, $count)
                $(window(:(1:($lo - 1)), step(:step_out)))
                $(window(:($lo:$hi), step(:step_in, gathered)))
                $(window(:(($hi + 1):$count), step(:step_out)))
            else
                $(every(step(:step)))
            end
        end
    end
    interchanged = quote
        $parts = $(Expr(:ref, _CALLABLES_ARG, op_offset + reduction.recipe_index))
        $cells = $(GlobalRef(Base, :CartesianIndices))($output_axes)
        $count = length($cells)
        $count > 0 && $passes
    end
    if accumulator !== nothing
        # The total adds the cells in coordinate order, as the cell loop does.
        push!(interchanged.args, every(:($accumulator =
            $(GlobalRef(@__MODULE__, :_plate_total_add))(
                $accumulator, $(_inbounds_value(entry))))))
    end
    Expr(:if, ready, interchanged, cell_loop)
end

# Coefficient-outer lowering of an `evalpoly(x, c)` cell over coefficients
# shared by every cell. Per cell, Base's `evalpoly(x, c::AbstractVector)` is a
# runtime Horner loop, `ex = c[end]`, then `ex = muladd(x, ex, c[i])` for
# `i = length(c)-1:-1:1`: a chain of dependent multiply-adds that cannot run
# across cells. Here the cells run side by side, a chunk of them at a time,
# with their accumulators held in registers across the coefficients
# (`_plate_evalpoly_chunks!`). Every cell performs Base's operations in
# Base's order. The types are checked when the body is compiled
# (`_plate_evalpoly_ready`); coefficients with offset axes, which Base's
# `evalpoly` rejects, domains with more than one axis, and an `x` whose axes
# are not the plate's keep the cell loop.
function _lower_plate_reduction_native(::Val{:evalpoly}, reduction, inner::Plan,
                                       locals, callargs, callvalues, raw_arguments,
                                       prepared_arguments, atomic, root_positions,
                                       plate_type_exprs, op_offset, plate_eltype,
                                       output_axes, pointwise_lhs, accumulator,
                                       cell_loop)
    graph = inner.graph
    x_input, c_input = reduction.recipe.inputs
    argument(input, cell) = _authored_plate_scalar_ref(
        inner, locals, callargs, callvalues, prepared_arguments, atomic,
        input, cell, true)
    type_of(input) = let cid = canon_id(graph, input.id)
        haskey(root_positions, cid) ? plate_type_exprs[cid] :
            Expr(:call, GlobalRef(Base, :typeof), locals[cid])
    end
    coefficients = argument(c_input, nothing)
    ready = Expr(:&&,
        Expr(:call, GlobalRef(@__MODULE__, :_plate_evalpoly_ready), plate_eltype,
             type_of(x_input), type_of(c_input), output_axes),
        Expr(:call, GlobalRef(Base, :!),
             Expr(:call, GlobalRef(Base, :has_offset_axes), coefficients)))
    ready = _plate_reduction_every_cell(ready, reduction, callargs, root_positions,
                                        atomic, callvalues)
    # `x` varies per cell, so it is a plate argument (an invariant `x` would
    # make the cell invariant). When its axes are the plate's, the chunks read
    # it directly: the broadcast projection selects its index per read.
    x_have = root_positions[canon_id(graph, x_input.id)]
    raw_x = raw_arguments[x_have]
    raw_x === nothing && return cell_loop
    ready = Expr(:&&, ready, Expr(:call,
        GlobalRef(@__MODULE__, :_plate_spans), output_axes, raw_x))
    c, axis, position = gensym.((:plate_coefficients, :plate_axis_range, :plate_position))
    base(name) = GlobalRef(Base, name)
    interchanged = quote
        $c = $coefficients
        $axis = $(base(:only))($output_axes)
        $(base(:isempty))($axis) ||
            $(GlobalRef(@__MODULE__, :_plate_evalpoly_chunks!))($pointwise_lhs, $raw_x, $c, $axis)
    end
    if accumulator !== nothing
        # The total adds the cells in coordinate order, as the cell loop does.
        push!(interchanged.args, Expr(:for, :($position = $axis), Expr(:block,
            :($accumulator = $(GlobalRef(@__MODULE__, :_plate_total_add))(
                $accumulator, $(_inbounds_value(:($pointwise_lhs[$position]))))))))
    end
    Expr(:if, ready, interchanged, cell_loop)
end

# Fold-outer lowering of a gather-free generator-sum cell whose term is plain
# arithmetic (`_kernel_fold_arithmetic`), `sum(term for j in iterator; init)`
# over an iterator shared by every cell. Per cell, the sum is a chain of
# dependent `add_sum`s, which cannot run across cells; across cells, the terms
# of one element are independent. Here the cells of one tile take their seed,
# then each element in turn: one contiguous pass `acc = add_sum(acc, term)`
# over the tile per element, which vectorizes across cells. Every cell's value
# is the authored fold in the authored order, bitwise. Measured on a Linux fleet host
# (Julia 1.10.12, 16321 cells): `w[j] / (t + s[j])` 3.2-3.5 -> 0.32-0.35
# ns/cell over 3 elements and 8.9-9.3 -> 1.16-1.24 over 12; a term calling
# `exp` gains nothing and loses up to 13 % over 12 elements, which is why only
# arithmetic terms are recognized. The types are checked when the body is
# compiled (`_plate_reduction_ready`); a domain with more than one axis keeps
# the cell loop.
function _lower_plate_reduction_native(::Val{:sum}, reduction, inner::Plan,
                                       locals, callargs, callvalues, raw_arguments,
                                       prepared_arguments, atomic, root_positions,
                                       plate_type_exprs, op_offset, plate_eltype,
                                       output_axes, pointwise_lhs, accumulator,
                                       cell_loop)
    arguments(cell) = Any[_authored_plate_scalar_ref(
        inner, locals, callargs, callvalues, prepared_arguments, atomic,
        input, cell, true) for input in reduction.recipe.inputs]
    select(positions, cell) = arguments(cell)[collect(Int, positions)]
    ready = _plate_reduction_every_cell(
        Expr(:&&,
             Expr(:call, GlobalRef(@__MODULE__, :_plate_one_axis), output_axes),
             _plate_reduction_ready_call(reduction, inner, locals, root_positions,
                                         plate_type_exprs, op_offset, plate_eltype)),
        reduction, callargs, root_positions, atomic, callvalues)
    parts, cells, count, iterator, element, lo, hi, position, cell = gensym.((
        :plate_reduction, :plate_cells, :plate_count, :plate_iterator,
        :plate_element, :plate_tile_lo, :plate_tile_hi, :plate_position,
        :plate_cell))
    entry = :($pointwise_lhs[$cell])
    tile_cells(body) = _plate_tile_cells(cells, position, lo, hi, cell, body)
    passes = quote
        $iterator = $parts.iterator($(select(reduction.iterator, nothing)...))
        $(_plate_fold_tiles(count, lo, hi, quote
            $(tile_cells(_inbounds_expr(
                :($entry = $parts.init($(select(reduction.init, cell)...))))))
            for $element in $iterator
                $(tile_cells(_inbounds_expr(
                    :($entry = $parts.step($entry, $element, $(arguments(cell)...))))))
            end
        end))
    end
    interchanged = quote
        $parts = $(Expr(:ref, _CALLABLES_ARG, op_offset + reduction.recipe_index))
        $cells = $(GlobalRef(Base, :CartesianIndices))($output_axes)
        $count = $(GlobalRef(Base, :length))($cells)
        $count > 0 && $passes
    end
    accumulator === nothing || push!(interchanged.args,
        _plate_fold_total(accumulator, cells, count, position, cell, entry))
    Expr(:if, ready, interchanged, cell_loop)
end

# Each authored scan of a plate body: its step operations, then any cold
# type-only slots of a step that is not plain (`_scan_type_slots!`). Both
# backend products append them in this order.
# The scans of a plate cell that run only the steps their one slice reader
# reads (`_lower_authored_scan_slice_native!`): reader index => (scan index,
# demand). The scan then runs where, and as often as, its reader does. The
# reader's dynamic roots include the scan's, so that is correct wherever it
# sits; it adds no evaluations when both groups have the same roots, or when
# both are dynamic groups evaluated at every coordinate (`unconditional`).
# Neither may be a lane branch. The predicate captures the plate's arguments.
# Keeping its type out of inference lets other plates reuse this planner.
Base.@nospecializeinfer function _plate_scan_slice_pairs(
        inner::Plan, groups, lane_arms, @nospecialize(unconditional))
    roots_of = Dict{Int,Any}()
    for (roots, recipe_indices) in groups, recipe_index in recipe_indices
        roots_of[recipe_index] = roots
    end
    pairs = Dict{Int,Tuple{Int,Any}}()
    for (scan_index, recipe) in enumerate(inner.recipes)
        recipe.op isa _AuthoredScanOp || continue
        haskey(roots_of, scan_index) && !haskey(lane_arms, scan_index) || continue
        demand = _authored_scan_slice_demand(inner, recipe)
        demand === nothing && continue
        reader_index = findfirst(r -> r === demand.reader, inner.recipes)
        haskey(roots_of, reader_index) && !haskey(lane_arms, reader_index) || continue
        scan_roots, reader_roots = roots_of[scan_index], roots_of[reader_index]
        scan_roots == reader_roots ||
            unconditional(scan_roots) && unconditional(reader_roots) || continue
        pairs[reader_index] = (scan_index, demand)
    end
    pairs
end

function _plate_scan_offsets!(runtime_ops, runtime_recipes, inner)
    offsets = Dict{Int,NamedTuple{(:offset, :type_offset),
                                  Tuple{Int,Union{Nothing,Int}}}}()
    for (index, recipe) in enumerate(inner.recipes)
        recipe.op isa _AuthoredScanOp || continue
        step = recipe.op.kernel
        offset = length(runtime_ops)
        append!(runtime_ops, _kernel_ops(step))
        _append_items!(runtime_recipes, step.lowered_recipes)
        offsets[index] = (; offset,
            type_offset = _scan_type_slots!(runtime_ops, runtime_recipes, recipe.op))
    end
    offsets
end

# Keep an authored branch in the containing native plate loop. Calling its
# all-in-one source closure can make Enzyme Reverse enter a composed endpoint's
# inactive logarithm when the condition reads a shared scalar. The condition
# and arm callables are the same branch parts used by plate partitioning;
# emitting them here retains the authored lazy choice.
function _native_plate_branch_expr(
        branch::Union{_KernelBranch{CI,TI,EI},_KernelBranchCall{CI,TI,EI}}, reference, args) where {CI,TI,EI}
    condition = Expr(:call, :(getfield($reference, :condition)),
                     (args[i] for i in CI)...)
    arm_expr(arm, field, indices) = begin
        arm_reference = :(getfield($reference, $(QuoteNode(field))))
        selected = Any[args[i] for i in indices]
        arm isa _KernelBranch ? _native_plate_branch_expr(arm, arm_reference, selected) :
            Expr(:call, arm_reference, selected...)
    end
    Expr(:if, condition,
         arm_expr(branch.then_arm, :then_arm, TI),
         arm_expr(branch.else_arm, :else_arm, EI))
end

# Candidate arm variants for a top-level branch over shared operands. The
# executing specialization uses them only when Julia proves that its condition
# is a consistent, effect-free, terminating Bool computation that cannot
# change exception order (`_plate_condition_movable`, or the first-use read
# proof at cell entry). Otherwise the cells evaluate it at each row.
#
# A cell holding a nested plate or scan, an embedded kernel or an effectful
# recipe keeps its per-cell branch, as does a branch with no arm graph.
#
# A branch whose condition is the read of a `Bool` the cell names, and that no
# batched argument decides, is decided on that value where the plate already
# computes it (`_plate_branch_shared_value`). Reading that value moves no
# call, so this form needs no proof of the condition's effects. There the
# cells of an arm run
# alone only where the arm does what the cell's own call of it does, in the
# same place (`_plate_arm_alone`); the other arm, and a value that is not a
# `Bool`, take the cells as written.
Base.@nospecializeinfer function _plate_shared_branch(
        @nospecialize(inner_kernel), @nospecialize(atomic), @nospecialize(callargs),
        @nospecialize(callvalues), readonly_slices; contract_types = nothing)
    inner = getfield(inner_kernel, :plan)::Plan
    for r in inner.recipes
        (r.effectful || length(r.outputs) != 1 ||
         r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} ||
         _embedded_kernel(r.op) !== nothing) && return nothing
    end
    g = inner.graph
    root_positions = Dict(canon_id(g, v.id) => position
                          for (position, v) in enumerate(inner.have))
    dependencies = _plate_dependencies(inner, Set(keys(root_positions))).values
    cell_types = _plate_lane_cell_types(inner, atomic, contract_types)
    # The values the decisions around this kernel read (`_PlateArmVariant`).
    decided = inner_kernel isa _PlateArmVariant ? getfield(inner_kernel, :decided) : Recipe[]
    late = nothing
    for (index, r) in enumerate(inner.recipes)
        _plate_branch_operation(r.op) || continue
        condition_positions = _plate_branch_shared_condition(inner, r, atomic,
                                                             callvalues)
        condition_positions === nothing && late === nothing &&
            (late = _plate_late_invariants(inner, atomic, callvalues, contract_types))
        value = condition_positions === nothing ? _plate_branch_shared_value(
            inner, r, dependencies, root_positions, atomic, callvalues, readonly_slices,
            late) : nothing
        condition_positions === nothing && value === nothing && continue
        names, shared = _plate_branch_source_inputs(inner, r, atomic,
            callvalues, dependencies, root_positions)
        branch = _plate_branch_source_graphs(r, names, shared)
        _plate_branch_has_graph(branch) || continue
        if value === nothing
            then_kernel = _plate_branch_arm_kernel(inner, index, :then, branch, names; shared)
            else_kernel = _plate_branch_arm_kernel(inner, index, :else, branch, names; shared)
            (then_kernel === nothing || else_kernel === nothing) && continue
        else
            input_types = _plate_lane_branch_input_types(g, cell_types, r, names)
            then_kernel = _plate_arm_alone(inner, index, :then, branch, names, shared,
                dependencies, root_positions, atomic, callvalues; decided, input_types)
            else_kernel = _plate_arm_alone(inner, index, :else, branch, names, shared,
                dependencies, root_positions, atomic, callvalues; decided, input_types)
            then_kernel === nothing && else_kernel === nothing && continue
        end
        # Each arm's variant records what this decision reads beside what the
        # decisions around it read: the one recipe of this kernel that
        # produces the value (a value decided by a call has none).
        reads = value === nothing ? decided : Recipe[decided;
            Recipe[q for q in inner.recipes
                   if canon_id(g, only(q.outputs).id) == canon_id(g, value.id)]]
        record(@nospecialize(kernel)) = kernel === nothing ? nothing :
            _PlateArmVariant(getfield(kernel, :plan), getfield(kernel, :constants),
                getfield(kernel, :callables), getfield(kernel, :lowered_recipes), reads)
        return _PlateSharedBranch(index, condition_positions === nothing ? Any[] :
            Any[callargs[p] for p in condition_positions], value,
            record(then_kernel), record(else_kernel))
    end
    nothing
end

# The value a plate reads as argument `position`, from its tuple or list.
Base.@nospecializeinfer _plate_argument(@nospecialize(callvalues), position::Int) =
    (callvalues isa Tuple ? getfield(callvalues, position) :
        (callvalues::Vector)[position])::Value

# Whether plate argument `position` is the same value at every cell. Compiled
# once for all plates: the types of `atomic` and `callvalues` name each one's
# arguments.
Base.@nospecializeinfer function _plate_shared_argument(
        position::Int, @nospecialize(atomic::Tuple), @nospecialize(callvalues))
    for i in 1:nfields(atomic)
        getfield(atomic, i) === position && return true
    end
    valtype(_plate_argument(callvalues, position)) <: Number
end

# The cell value a branch recipe reads as its whole condition, when the plate
# holds that value before its cells: a value the cell names and declares a
# `Bool`, produced by a recipe none of whose roots is batched. Such a recipe is
# a plate invariant, which the plate computes once above its loop whenever it
# has cells, so the value is there to read and no call is moved, dropped or
# repeated to decide on it. A condition that calls anything on the value
# (`!flag`) is not this case. A branch that is a plate invariant itself is
# computed once as it is and has nothing to decide. The loop lowering owns
# lane slots and read-only slice forms. In an ordinary plate a recipe with
# a destination form, such as multiplication, still runs as a plain call.
#
# A value whose recipe is among `late`, the invariants the cells as written
# compute at their first cell (`_plate_late_invariants`), is not there before
# the cells: a statement of the first cell ahead of it runs, or raises, first.
# Deciding on it would call its recipe ahead of that statement, so the cells
# as written decide at each cell.
Base.@nospecializeinfer function _plate_branch_shared_value(
        inner::Plan, r::Recipe, dependencies, root_positions,
        @nospecialize(atomic), @nospecialize(callvalues), readonly_slices, late)
    condition = (typeof(getfield(r.op, :f))::DataType).parameters[1]
    length(condition) == 1 || return nothing
    value = r.inputs[only(condition)]
    valtype(value) === Bool || return nothing
    parts = _kernel_branch_parts(r.source)
    parts !== nothing && parts[1] isa Symbol &&
        parts[1] === _recipe_source_names(r)[only(condition)] || return nothing
    g = inner.graph
    cid = canon_id(g, value.id)
    haskey(root_positions, cid) && return nothing
    invariant(id) = all(root -> _plate_shared_argument(root_positions[root], atomic,
                                                       callvalues),
                        get(dependencies, id, Set{ValueId}()))
    invariant(cid) && !invariant(canon_id(g, only(r.outputs).id)) || return nothing
    keep_destinations = get(task_local_storage(), _CELL_SLOTS, nothing) !== nothing ||
                        !isempty(readonly_slices)
    produced = false
    for (index, q) in enumerate(inner.recipes)
        id = canon_id(g, only(q.outputs).id)
        invariant(id) || continue
        keep_destinations && _replicated_lane_producer(q) && return nothing
        id == cid && index in late && return nothing
        produced |= id == cid
    end
    produced ? value : nothing
end

# The variant of the cell kernel that runs one arm of branch recipe `index`
# alone, for a branch decided on a shared value; `nothing` where the cells as
# written have to serve the arm. The cell as written either calls the arm,
# reading the arm's arguments in the order of the branch's own and running
# all the arm's statements in their order, or embeds the arm's plan, reading
# them in the order of the plan's inputs and running the plan's statements
# (`_plate_lane_arm_form`). The variant must do the same in the same place
# (`_plate_arm_in_place`), so it takes one of two forms.
#
# - The arm's graph, spliced as recipes, where the arm is one expression that
#   becomes one recipe: there is then no second statement to order, to drop or
#   to read an argument again, and the passes that read a cell's arithmetic
#   see the arm's.
# - The arm's own closure, called as the cell calls it, for any other arm
#   without work over shared values alone, and for an arm that is a branch
#   itself (which lowers as it does in the cell as written). A graph spliced
#   from several statements would omit one whose value the arm does not use.
#
# An arm with work over shared values alone keeps the cells as written, which
# run that work at the first cell that takes the arm.
Base.@nospecializeinfer function _plate_arm_alone(
        inner::Plan, index::Int, side::Symbol, @nospecialize(native), names, shared,
        dependencies, root_positions, @nospecialize(atomic), @nospecialize(callvalues);
        decided = Recipe[], input_types = nothing)
    then = side === :then
    spec = getfield(native, then ? :then_spec : :else_spec)
    # Where the cell as written inlines the arm (`_plate_lane_arm_form`) it
    # does not call the closure. With the arm's statements embedded it reads
    # the arm's arguments once, at the arm's start, in the order of the arm
    # plan's inputs, and runs the statements of that plan; with its recipes
    # spliced it runs the arm's work over shared values once, which only the
    # cells as written do.
    written = spec === nothing || !_plate_lane_branch_names_fit(names) ? nothing :
        _plate_lane_arm_form(spec, Set(names), shared; input_types, nested = false)
    written === nothing || written.embedded || return nothing
    order = written === nothing ? nothing :
        Int[something(findfirst(name -> name === port.name, names)) for port in written.plan.have]
    placed(kernel; single::Bool = false) = _plate_arm_in_place(inner, index, side,
        kernel, dependencies, root_positions, atomic, callvalues; single, decided, order)
    spec === nothing &&
        return placed(_plate_branch_arm_kernel(inner, index, side, native, names; shared))
    parts = _kernel_branch_parts(inner.recipes[index].source)
    statement = parts === nothing ? nothing : _kernel_branch_unwrap(parts[then ? 2 : 3])
    if statement !== nothing && !Meta.isexpr(statement, :block)
        kernel = placed(_plate_branch_arm_kernel(inner, index, side, native, names; shared);
                        single = true)
        kernel === nothing || return kernel
    end
    _plate_arm_has_shared_work(_plate_arm_shared_plan(spec, shared), shared) && return nothing
    # The closure runs every statement of the arm. Where the cell as written
    # embeds the arm's plan instead, it leaves out a statement whose value the
    # arm does not use; the cells as written then serve the arm.
    written !== nothing && _plate_arm_has_unused_statement(spec) && return nothing
    placed(_plate_branch_arm_kernel(inner, index, side, native, names; shared, closure = true))
end

# Whether an arm's graph has a recipe its selected plan does not run: a
# statement whose value the arm does not use.
_plate_arm_has_unused_statement(p::Plan) = false
_plate_arm_has_unused_statement(spec) =
    length(kernel_graph(spec).recipes) > length(_plate_arm_plan(spec).recipes)

# The arm variant `kernel` of branch recipe `index`, when the loop evaluates
# every recipe the arm brings where it evaluated the branch: each has the
# batched roots of the branch recipe itself, so it is scheduled as the branch
# was, in the branch's place among the cell's statements. `nothing` for an arm
# that brings a recipe with other roots. One that no batched argument decides
# would run above the loop, ahead of the first cell's own statements, where
# the cell as written runs it at the first cell that takes the arm: a
# statement of that cell which throws must still throw first, with the arm's
# work not done. One that only some of the branch's roots decide would run for
# fewer cells than the branch does.
#
# A batched plate argument is read where a recipe takes it as an input. The
# cell as written reads the arm's arguments once, as the arm starts: in the
# order of the branch's own arguments when it calls the arm, or in `order`,
# positions among the branch recipe's inputs, where it embeds the arm's
# statements (`_plate_arm_alone`). So the first recipe an arm
# brings must take exactly those arguments in that order, and no later one may
# take any: an arm whose statement names its operands in another order, or
# whose later statements take one again, would read a caller's arrays in
# another order or once more per cell.
Base.@nospecializeinfer function _plate_arm_in_place(
        inner::Plan, index::Int, side::Symbol, @nospecialize(kernel), dependencies,
        root_positions, @nospecialize(atomic), @nospecialize(callvalues);
        single::Bool = false, decided = Recipe[], order = nothing)
    kernel === nothing && return nothing
    batched(graph, values, positions, v) = Set{ValueId}(
        root for root in get(values, canon_id(graph, v.id), Set{ValueId}())
        if !_plate_shared_argument(positions[root], atomic, callvalues))
    expected = batched(inner.graph, dependencies, root_positions,
                       only(inner.recipes[index].outputs))
    variant = getfield(kernel, :plan)::Plan
    g = variant.graph
    positions = Dict(canon_id(g, v.id) => position
                     for (position, v) in enumerate(variant.have))
    values = _plate_dependencies(variant, Set(keys(positions))).values
    brought = view(variant.recipes,
                   index:index + length(variant.recipes) - length(inner.recipes))
    single && length(brought) != 1 && return nothing
    all(q -> batched(g, values, positions, only(q.outputs)) == expected, brought) ||
        return nothing
    reads(graph, taken, inputs) = ValueId[canon_id(graph, v.id) for v in inputs
        if (position = get(taken, canon_id(graph, v.id), nothing);
            position !== nothing && !_plate_shared_argument(position, atomic, callvalues))]
    r = inner.recipes[index]
    order = something(order,
        (typeof(getfield(r.op, :f))::DataType).parameters[side === :then ? 2 : 3])
    called = reads(inner.graph, root_positions, Value[r.inputs[i] for i in order])
    reads(g, positions, first(brought).inputs) == called || return nothing
    any(q -> !isempty(reads(g, positions, q.inputs)), Iterators.drop(brought, 1)) &&
        return nothing
    _plate_variant_reads_every_recipe(variant, inner, index, decided) || return nothing
    kernel
end

# Whether every recipe of an arm variant of branch recipe `index` still has a
# reader: its value is the kernel's own, an input of another recipe, or what
# the branch's condition read, which the decision reads in its place. The cell
# as written passes the branch every value either arm reads, so a statement of
# the cell that only the other arm reads is evaluated in every cell. With the
# branch replaced by one arm such a statement has no reader left, and a pass
# that treats recipes as pure may drop it (the stable rewrites do, in a summed
# plate's loop). An arm that would leave one unread does not run alone.
#
# `decided`: the recipes whose values the decisions around `inner` read (a
# kernel that is itself an arm's variant, `_PlateArmVariant`). Such a value
# has no reader inside the kernel, and needs none: its decision computed it
# above the cells it selects and read it there, and the cells take it as
# bound, so no loop holds its statement. A variant keeps the kernel's other
# recipes as the same objects (`_plate_branch_arm_kernel`), and only those
# very recipes are excepted.
function _plate_variant_reads_every_recipe(variant::Plan, inner::Plan, index::Int,
                                           decided = Recipe[])
    g = variant.graph
    read = Set{ValueId}(canon_id(g, v.id) for v in variant.want)
    r = inner.recipes[index]
    for i in (typeof(getfield(r.op, :f))::DataType).parameters[1]
        push!(read, canon_id(g, r.inputs[i].id))
    end
    for q in variant.recipes, v in q.inputs
        push!(read, canon_id(g, v.id))
    end
    all(variant.recipes) do q
        canon_id(g, only(q.outputs).id) in read || any(d -> d === q, decided)
    end
end

function _plate_branch_source_inputs(inner::Plan, r::Recipe, atomic, callvalues,
                                     dependencies, root_positions)
    g = inner.graph
    names = _recipe_source_names(r)
    shared_root(root) = root_positions[root] in atomic ||
        valtype(callvalues[root_positions[root]]) <: Number
    shared = Set{Symbol}(name for (name, id) in zip(names, _operand_ids(g, r.inputs))
        if all(shared_root, get(dependencies, id, Set{ValueId}())))
    names, shared
end

# A constructed endpoint's branch is spliced into the cell as recipes, so its
# authored branch operation does not carry the arm graphs made for a cell's own
# source. Recover those graphs only when a plate lowers it, with the actual
# shared inputs of that plate. The operation's source module owns its globals;
# the graphs remain cold metadata and the original lazy closures execute.
Base.@nospecializeinfer function _plate_branch_source_graphs(
        r::Recipe, names, shared::Set{Symbol})
    branch = getfield(r.op, :f)
    (_plate_branch_has_graph(branch) || isempty(shared) ||
     _kernel_branch_parts(r.source) === nothing) && return branch
    mod = _kernel_endpoint_source_module(r.op)
    key = (Tuple(names), Tuple(sort!(collect(shared))), mod)
    # Every lowering of one plan must append the SAME arm operation objects to
    # its table. Key by source identity: equal expressions in different plans
    # have independent lifetimes. WeakKeyDict compares Exprs structurally, so
    # its entry could belong to a dead earlier plan and be collected between
    # two lowerings of the live plan.
    lock(_PLATE_BRANCH_SOURCE_GRAPHS_LOCK) do
        if Threads.atomic_xchg!(_PLATE_BRANCH_SOURCE_GRAPHS_DIRTY, false)
            filter!(entry -> entry.first.source.value !== nothing,
                    _PLATE_BRANCH_SOURCE_GRAPHS)
        end
        source = r.source::Expr
        by_op = get!(_PLATE_BRANCH_SOURCE_GRAPHS, _PlateBranchSourceKey(source)) do
            # Finalizers only mark the cache for cleanup; dictionary mutation
            # stays under the lowering lock, outside the finalizer.
            finalizer(_ -> (_PLATE_BRANCH_SOURCE_GRAPHS_DIRTY[] = true), source)
            IdDict{Any,Any}()
        end
        by_inputs = get!(by_op, r.op) do
            Dict{Any,Any}()
        end
        get!(by_inputs, key) do
            inputs = Set(names)
            entries = _kernel_plate_arm_entries(r.source, inputs, shared, mod,
                inputs; endpoint_cache = IdDict{Any,Dict{Any,KernelSpec}}())
            entries === nothing ? branch :
                _plate_branch_with_source_graphs(branch, entries, mod)
        end
    end
end

# A stable hash plus weak identity keeps this cold cache from retaining a
# prepared model. Include the hash in equality even after both refs expire.
struct _PlateBranchSourceKey
    source::WeakRef
    id::UInt
end
_PlateBranchSourceKey(source::Expr) = _PlateBranchSourceKey(WeakRef(source), objectid(source))
Base.hash(key::_PlateBranchSourceKey, h::UInt) = hash(key.id, h)
Base.isequal(a::_PlateBranchSourceKey, b::_PlateBranchSourceKey) =
    a.id == b.id && a.source.value === b.source.value

const _PLATE_BRANCH_SOURCE_GRAPHS = Dict{_PlateBranchSourceKey,Any}()
const _PLATE_BRANCH_SOURCE_GRAPHS_DIRTY = Threads.Atomic{Bool}(false)
const _PLATE_BRANCH_SOURCE_GRAPHS_LOCK = ReentrantLock()

Base.@nospecializeinfer function _plate_branch_with_source_graphs(
        @nospecialize(branch), entries, mod::Module)
    CI, TI, EI = (typeof(branch)::DataType).parameters
    child(arm, entry) = arm isa _KernelBranch && entry isa NamedTuple ?
        _plate_branch_with_source_graphs(arm, entry, mod) : arm
    function spec(@nospecialize(arm), entry)
        arm isa _KernelBranch && return nothing
        entry isa Expr || return nothing
        record = _source_record(arm)
        # Julia-owned lexical scopes (in particular shared Core.Box cells)
        # keep their original callable, as in source inlining. Reconstructing
        # a local binding from a Box value would change what that name reads.
        record === nothing || _source_native(record) === nothing || return nothing
        captures = record === nothing ? NamedTuple() : _source_captures(record)
        _kernel_construct(mod, entry, captures)
    end
    _KernelBranch(Val(CI), Val(TI), Val(EI), branch.call, branch.condition,
        child(branch.then_arm, entries.then_arm),
        child(branch.else_arm, entries.else_arm),
        spec(branch.then_arm, entries.then_arm),
        spec(branch.else_arm, entries.else_arm))
end

# The plate argument positions a branch recipe's condition reads, when each is
# statically shared (atomic, or a `Number`); `nothing` otherwise.
Base.@nospecializeinfer function _plate_branch_shared_condition(
        inner::Plan, r::Recipe, @nospecialize(atomic), @nospecialize(callvalues))
    g = inner.graph
    positions = Int[]
    for i in (typeof(getfield(r.op, :f))::DataType).parameters[1]
        cid = canon_id(g, r.inputs[i].id)
        position = findfirst(v -> canon_id(g, v.id) == cid, inner.have)
        position !== nothing && (position in atomic ||
            valtype(callvalues[position]) <: Number) || return nothing
        push!(positions, position)
    end
    positions
end

# The shared branch a cell decides once per call, and its two arm variants of
# the cell kernel. Abstract fields keep the lowering from compiling per model.
# With a `value`, an arm whose cells are not run alone (`_plate_arm_alone`)
# is `nothing`: the cells as written serve it.
struct _PlateSharedBranch
    index::Int
    condition_args::Vector{Any}
    # The cell value the branch reads as its condition
    # (`_plate_branch_shared_value`), or `nothing` for a condition called on
    # shared plate arguments.
    value::Union{Nothing,Value}
    then_kernel::Any
    else_kernel::Any
end

# A cell kernel variant: the fields of a `PreparedKernel` the native plate
# lowering reads.
struct _PlateArmVariant
    plan::Plan
    constants::Tuple
    callables::Tuple
    lowered_recipes::Tuple
    # The recipes whose values the decisions that led to this variant read as
    # their conditions (`_plate_shared_branch`), outermost first. Each such
    # decision computes its value above the cells it selects and reads it
    # there, so the value needs no reader inside the variant
    # (`_plate_variant_reads_every_recipe`).
    decided::Vector{Recipe}
end
_PlateArmVariant(plan::Plan, constants::Tuple, callables::Tuple, lowered_recipes::Tuple) =
    _PlateArmVariant(plan, constants, callables, lowered_recipes, Recipe[])
_kernel_ops(variant::_PlateArmVariant) =
    _table_ops(variant.constants, variant.callables, variant.lowered_recipes)

# Preparation may cut an arm's already selected plan at cached values. Keep
# that exact recipe selection instead of asking the planner to choose again.
_plate_arm_plan(spec) = _checked_cell_values(_owned_inputs(plan(spec); once = false))
_plate_arm_plan(p::Plan) = p

# The cell kernel with every branch its cells' concrete operand types decide
# replaced by the arm it takes, as a `_PlateArmVariant`, or `nothing` when no
# branch is decided. Such a condition (`typeof(x) <: Number`, Stan's scalar
# and array `+`) takes the same arm in every cell of every call, and Julia
# folds it, but the cell would keep the branch: its arm then ran as a closure
# that materialized the arm's broadcast into a fresh array in every cell,
# where the arm written alone stays a lazy broadcast its reader consumes
# (snag `type-decided-bra-2686ef6f`). A condition is decided only when Julia
# reduces its whole body to a literal for these types (`_type_constant_bool`),
# so dropping it drops no effect or error; no condition or arm is evaluated.
# Within one preparation every lowering of the plate reads one variant
# (`_SHARED_CELL_PLANS`), as its nested cell plan does.
Base.@nospecializeinfer function _plate_type_selected_kernel(
        @nospecialize(inner_kernel), @nospecialize(atomic), @nospecialize(callvalues))
    inner = getfield(inner_kernel, :plan)::Plan
    any(r -> _plate_branch_operation(r.op), inner.recipes) || return nothing
    argument_types = Any[_plate_cell_value_type(valtype(callvalues[position]),
                                                position in atomic)
                         for position in eachindex(inner.have)]
    any(isconcretetype, argument_types) || return nothing
    build() = _plate_type_selected_variant(inner, argument_types)
    shared = get(task_local_storage(), _SHARED_CELL_PLANS, nothing)
    shared === nothing && return build()
    get!(build, shared, (:type_selected, inner_kernel, Tuple(argument_types)))
end

Base.@nospecializeinfer function _plate_type_selected_variant(inner::Plan, argument_types)
    types = _cell_value_types(inner; argument_types)
    g = inner.graph
    selections = _runtime_map(inner.recipes) do r
        _plate_branch_operation(r.op) || return nothing
        _type_selected_branch(r,
            Any[get(types, canon_id(g, v.id), Any) for v in r.inputs])
    end
    all(isnothing, selections) && return nothing
    copied = _graph_copy(g)
    fresh = _FreshIds(inner.recipes)
    recipes = Recipe[]
    for (r, selected) in zip(inner.recipes, selections)
        if selected === nothing
            push!(recipes, r)
            continue
        end
        # A composed arm already has a graph. Keep its operations visible to
        # the plate passes (including factoring a summed squared residual).
        if selected.spec !== nothing
            arm = _plate_branch_arm_recipes!(copied, selected.spec, r, _recipe_source_names(r), fresh)
            if arm !== nothing
                append!(recipes, arm)
                continue
            end
        end
        push!(recipes, selected.recipe)
    end
    _plate_arm_variant(inner, copied, recipes)
end

# Shared scalar evidence can arrive after an arm graph was authored. Split
# its retained mixed recipes at that boundary, using the same decomposition
# as partial evaluation. No value is evaluated, and captured callables and
# any already prepared residual plan stay intact.
function _plate_arm_shared_plan(spec, shared)
    p = _plate_arm_plan(spec)
    _partial_split_bound(p, Value[v for v in p.have if _symbol_in(v.name, shared)])
end

# A branch whose condition reads the cell takes its arm per cell, but an arm
# with its own graph is inlined into the cell loop. Its recipes that read only
# shared values run at the first cell that takes the arm and are reused by the
# later ones: an arm nobody takes evaluates nothing, and a shared value that
# throws does so at the same cell as before. The arm recipes take operation
# table slots after the cell's own, in recipe order, in both lowerings. The
# result maps a branch recipe's index to its arms: `(; then_arm, else_arm)`,
# each `nothing` (the arm's closure), `(; offset, plan)` (an inlined graph) or
# a nested branch's own pair. A branch recipe inside an inlined graph whose
# arms hold such work is inlined the same way (`nested`), with its own first
# use: its work runs at the first cell that takes the nested arm.
# With `elide_read = false`, an array input whose read may throw still has its
# element's type. A caller that only asks for types, and drops no read, uses it.
function _plate_lane_cell_types(inner::Plan, @nospecialize(atomic), contract_types;
                                elide_read::Bool = true)
    contract_types === nothing && return nothing
    guard_arguments = Any[_plate_contract_argument_type(T, i in atomic; elide_read)
                          for (i, T) in enumerate(contract_types)]
    length(guard_arguments) == length(inner.have) || return nothing
    g = inner.graph
    actual = _dict_from(Dict{ValueId,Any},
        (canon_id(g, v.id) => T for (v, T) in zip(inner.have, guard_arguments)))
    _plate_contract_value_types(inner; have_types = actual)
end

function _plate_lane_branch_input_types(g::Graph, cell_types, r::Recipe, names)
    cell_types === nothing && return nothing
    types = Dict{Symbol,Any}()
    for (name, id) in zip(names, _operand_ids(g, r.inputs))
        types[name] = get(cell_types, id, Any)
    end
    types
end

Base.@nospecializeinfer function _plate_lane_arm_slots!(
        runtime_ops, runtime_recipes, inner::Plan, @nospecialize(atomic),
        @nospecialize(callvalues); contract_types = nothing)
    arms = Dict{Int,Any}()
    for r in inner.recipes
        (r.effectful || length(r.outputs) != 1 ||
         r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} ||
         _embedded_kernel(r.op) !== nothing) && return arms
    end
    g = inner.graph
    root_positions = Dict(canon_id(g, v.id) => position
                          for (position, v) in enumerate(inner.have))
    dependencies = _plate_dependencies(inner, Set(keys(root_positions))).values
    cell_types = _plate_lane_cell_types(inner, atomic, contract_types)
    for (index, r) in enumerate(inner.recipes)
        _plate_branch_operation(r.op) || continue
        # A shared condition is decided once per call instead.
        _plate_branch_shared_condition(inner, r, atomic, callvalues) === nothing ||
            continue
        names, shared = _plate_branch_source_inputs(inner, r, atomic,
            callvalues, dependencies, root_positions)
        branch = _plate_branch_source_graphs(r, names, shared)
        _plate_branch_has_graph(branch) || continue
        _plate_lane_branch_names_fit(names) || continue
        input_types = _plate_lane_branch_input_types(g, cell_types, r, names)
        slots = _plate_lane_branch_slots!(runtime_ops, runtime_recipes,
            _plate_lane_branch_forms(branch, Set(names), shared; input_types))
        arms[index] = (; branch, names, slots)
    end
    arms
end

# The values of an arm's graph that read only its `shared` inputs.
function _plate_arm_invariants(armplan::Plan, shared::Set{Symbol})
    g = armplan.graph
    invariant = Set{ValueId}(canon_id(g, port.id) for port in armplan.have
                         if _symbol_in(port.name, shared))
    for q in armplan.recipes
        all(v -> canon_id(g, v.id) in invariant, q.inputs) &&
            push!(invariant, canon_id(g, only(q.outputs).id))
    end
    invariant
end

# Whether an arm's graph has a recipe worth running once: one with inputs, all
# of them shared (constants are left to Julia).
function _plate_arm_has_shared_work(armplan::Plan, shared::Set{Symbol})
    g = armplan.graph
    invariant = _plate_arm_invariants(armplan, shared)
    any(q -> !isempty(q.inputs) && all(v -> canon_id(g, v.id) in invariant, q.inputs),
        armplan.recipes)
end

# The branch recipes of an arm's graph that a cell inlines too: those with work
# over shared values alone in an arm of their own, at any depth. Each is
# `(; index, branch, names, forms)`, with `index` its place among the graph's
# recipes. A branch that reads shared values alone is itself such work of the
# arm, and one without any keeps its call.
function _plate_arm_nested_branches(armplan::Plan, shared::Set{Symbol}, input_types)
    nested = NamedTuple[]
    any(q -> _plate_branch_operation(q.op), armplan.recipes) || return nested
    g = armplan.graph
    invariant = _plate_arm_invariants(armplan, shared)
    cell_types = input_types === nothing ? nothing :
        _plate_contract_value_types(armplan; have_types = Dict{ValueId,Any}(
            canon_id(g, port.id) => get(input_types, port.name, Any) for port in armplan.have))
    for (index, q) in enumerate(armplan.recipes)
        _plate_branch_operation(q.op) || continue
        shares = Bool[canon_id(g, v.id) in invariant for v in q.inputs]
        any(shares) && !all(shares) || continue
        names = _recipe_source_names(q)
        _plate_lane_branch_names_fit(names) || continue
        nested_shared = Set{Symbol}(names[shares])
        branch = _plate_branch_source_graphs(q, names, nested_shared)
        _plate_branch_has_graph(branch) || continue
        forms = _plate_lane_branch_forms(branch, Set(names), nested_shared;
            input_types = _plate_lane_branch_input_types(g, cell_types, q, names))
        _plate_lane_form_runs_once(forms) || continue
        push!(nested, (; index, branch, names, forms))
    end
    nested
end

# Whether the cell as written inlines the arms of a branch whose source names
# are `names`: each name must be one of the branch's arguments
# (`_native_plate_lane_branch_expr` looks the arms' inputs up by name).
_plate_lane_branch_names_fit(names) = allunique(names)

# How the cell as written lowers an arm with its own graph `spec`, among a
# branch's source `names` with `shared` ones: `nothing` where the arm does not
# fit the cell, which then calls the arm's closure; otherwise the arm's plan
# and whether its statements are embedded (`embedded`), reading the arm's
# arguments once at its start in the order of the plan's inputs, or its
# recipes spliced, each reading an argument where it takes it and the work
# over shared values alone run at the first cell that takes the arm. With
# `nested`, a branch among the arm's recipes counts too
# (`_plate_arm_nested_branches`, `branches`).
function _plate_lane_arm_form(spec, names, shared; input_types = nothing,
                              nested::Bool = true)
    armplan = _plate_arm_shared_plan(spec, shared)
    fits = _all_of(port -> (name = port.name; name isa Symbol && name in names), armplan.have) &&
        !_any_of(port -> canon_id(armplan.graph, port.id) ==
                     canon_id(armplan.graph, only(armplan.want).id),
             armplan.have) &&
        _all_of(q -> !q.effectful && length(q.outputs) == 1 &&
                 !(q.op isa Union{_AuthoredPlateOp,_AuthoredScanOp}) &&
                 _embedded_kernel(q.op) === nothing, armplan.recipes)
    fits || return nothing
    # A residual arm without shared work keeps its ordinary checked body
    # embedded for stable rewrites. When the arm has shared work and every
    # check in `armplan` is already proven by the enclosing cell's contract
    # types, splice the arm so shared recipes run once on first visit while
    # retaining any typed `:local` declarations (`_native_plate_inline_arm`).
    checks_proven = isempty(armplan.checks) ||
        (input_types !== nothing &&
         _plate_guards_proven(armplan, Any[get(input_types, port.name, Any)
                                           for port in armplan.have];
                              once = nested ? _plate_arm_invariants(armplan, shared) : nothing))
    branches = nested && checks_proven ?
        _plate_arm_nested_branches(armplan, shared, input_types) : NamedTuple[]
    embedded = !checks_proven ||
        isempty(branches) && !_plate_arm_has_shared_work(armplan, shared)
    (; plan = armplan, embedded, branches)
end

# How the cell lowers each arm of `branch`: `(; then_arm, else_arm)`, each
# `nothing` or an arm's form (`_plate_lane_arm_form`), or the pair of an arm
# that is itself a branch.
Base.@nospecializeinfer function _plate_lane_branch_forms(
        @nospecialize(branch), names, shared; input_types = nothing)
    side(@nospecialize(arm), @nospecialize(spec)) = if arm isa _KernelBranch
        _plate_lane_branch_forms(arm, names, shared; input_types)
    elseif spec === nothing
        nothing
    else
        _plate_lane_arm_form(spec, names, shared; input_types)
    end
    (; then_arm = side(getfield(branch, :then_arm), getfield(branch, :then_spec)),
       else_arm = side(getfield(branch, :else_arm), getfield(branch, :else_spec)))
end

# Whether some arm among `form`s runs work at its first taking cell.
_plate_lane_form_runs_once(::Nothing) = false
_plate_lane_form_runs_once(form) = hasproperty(form, :plan) ? !form.embedded :
    _plate_lane_form_runs_once(form.then_arm) || _plate_lane_form_runs_once(form.else_arm)

function _plate_lane_branch_slots!(runtime_ops, runtime_recipes, forms)
    side(form) = if form === nothing
        nothing
    elseif !hasproperty(form, :plan)
        _plate_lane_branch_slots!(runtime_ops, runtime_recipes, form)
    else
        armplan = form.plan
        offset = length(runtime_ops)
        if form.embedded
            ast, _, _, recipes = _lower_with_ops(armplan; inline_embedded = false,
                                                declare = true)
            append!(runtime_ops, Any[q.op for q in recipes])
            _append_items!(runtime_recipes, recipes)
            return (; offset, plan = armplan, ast)
        end
        for q in armplan.recipes
            push!(runtime_ops, q.op)
            push!(runtime_recipes, q)
        end
        nested = Dict{Int,Any}(b.index => (; b.branch, b.names,
            slots = _plate_lane_branch_slots!(runtime_ops, runtime_recipes, b.forms))
            for b in form.branches)
        (; offset, plan = armplan, nested)
    end
    (; then_arm = side(forms.then_arm), else_arm = side(forms.else_arm))
end

# The cell-loop expression of a lane branch with inlined arms (above). `args`
# are the branch recipe's per-cell argument expressions and `inputs` its
# values; `shared(v)` says whether a branch input reads only shared values.
# First-use flags and the arms' shared locals are declared in `declarations`,
# above the loop.
Base.@nospecializeinfer function _native_plate_lane_branch_expr(
        @nospecialize(branch), reference, args, inputs, names, slots, shared,
        declarations)
    CI, TI, EI = (typeof(branch)::DataType).parameters
    by_name = _dict_from(Dict{Symbol,Any}, (name => (arg, shared(v))
                         for (name, arg, v) in _zip(names, args, inputs)))
    condition = Expr(:call, :(getfield($reference, :condition)),
                     (args[i] for i in CI)...)
    arm_expr(@nospecialize(arm), field, indices, entry) = begin
        arm_reference = :(getfield($reference, $(QuoteNode(field))))
        if arm isa _KernelBranch
            _native_plate_lane_branch_expr(arm, arm_reference, args, inputs,
                                           names, entry, shared, declarations)
        elseif entry === nothing
            Expr(:call, arm_reference, (args[i] for i in indices)...)
        else
            _native_plate_inline_arm(entry, by_name, declarations)
        end
    end
    Expr(:if, condition,
         arm_expr(getfield(branch, :then_arm), :then_arm, TI, slots.then_arm),
         arm_expr(getfield(branch, :else_arm), :else_arm, EI, slots.else_arm))
end

function _native_plate_inline_arm(entry, by_name, declarations)
    armplan = entry.plan
    if hasproperty(entry, :ast)
        result = gensym(:arm_result)
        args = Any[first(by_name[port.name]) for port in armplan.have]
        return Expr(:block, _embedded_statements(entry.ast, args, result, entry.offset)...,
                    result)
    end
    g = armplan.graph
    values = Dict{ValueId,Any}()
    invariant = Set{ValueId}()
    for port in armplan.have
        arg, is_shared = by_name[port.name]
        cid = canon_id(g, port.id)
        values[cid] = arg
        is_shared && push!(invariant, cid)
    end
    ready = gensym(:arm_ready)
    once = Expr(:block)
    cell = Expr(:block)
    cell_declared = Set{Symbol}()
    nested_declarations = Any[]
    for (k, q) in enumerate(armplan.recipes)
        outval = only(q.outputs)
        output = canon_id(g, outval.id)
        local_name = gensym(Symbol(:arm_, outval.name))
        args = Any[values[canon_id(g, v.id)] for v in q.inputs]
        call = if haskey(entry.nested, k)
            arm = entry.nested[k]
            _native_plate_lane_branch_expr(arm.branch,
                Expr(:ref, _CALLABLES_ARG, entry.offset + k), args, q.inputs,
                arm.names, arm.slots, v -> canon_id(g, v.id) in invariant,
                nested_declarations)
        else
            _slot_call_expr(q, entry.offset + k, args)
        end
        if _all_of(v -> canon_id(g, v.id) in invariant, q.inputs)
            push!(invariant, output)
            T = _assigned_type(q, outval)
            push!(declarations, Expr(:local, T === Any ? local_name : Expr(:(::), local_name, T)))
            # Later cells read it after other calls (`_kept_form`).
            append!(once.args, _kept_statements(Expr(:(=), local_name, call), _kept_form(q, args)))
        else
            q.op isa _BoundConstant ||
                _declare_typed_output!(cell, outval, local_name, cell_declared)
            push!(cell.args, Expr(:(=), local_name, call))
        end
        values[output] = local_name
    end
    if !isempty(once.args)
        push!(declarations, Expr(:(=), ready, false))
        push!(once.args, Expr(:(=), ready, true))
        pushfirst!(cell.args, Expr(:if, Expr(:call, GlobalRef(Base, :!), ready), once))
    end
    # A nested arm's shared work may read this arm's. The generated reverse
    # sweeps first uses in the opposite order of their flags
    # (`_pr_program_block`), so a nested flag follows this arm's.
    append!(declarations, nested_declarations)
    push!(cell.args, values[canon_id(g, only(armplan.want).id)])
    cell
end

_authored_cell_contract(p::Plan) = !isempty(p.checks) || any(
    v -> _assigned_type(v) !== Any, (v for r in p.recipes for v in r.outputs))

# Guard-only type evidence must not invoke a container's eltype methods.
# Reflect only native primitive storage; arbitrary broadcasting/read protocols
# retain the original checked loop. Atomic operands arrive whole.
@inline _plate_guard_primitive(T) = T isa DataType && T <: Number &&
    getfield(getfield(T, :name), :module) === Core && isprimitivetype(T)

@inline function _plate_guard_argument_type(::Type{T}, atomic::Bool = false) where {T}
    atomic && return T
    _plate_guard_primitive(T) && return T
    T isa DataType || return Any
    wrapper = getfield(getfield(T, :name), :wrapper)
    element = if wrapper === Array || wrapper === Base.RefValue
        getfield(T, :parameters)[1]
    elseif wrapper === SubArray
        E, _, P, I = getfield(T, :parameters)
        # Base views read their parent's storage through their index tuple.
        # Follow native storage and native integer indices only: an abstract
        # element annotation or a custom indexing protocol is not evidence.
        isconcretetype(I) && _plate_guard_argument_type(P) === E &&
            _plate_guard_indices(I) || return Any
        E
    elseif T <: Tuple && isconcretetype(T) && fieldcount(T) > 0
        firsttype = fieldtype(T, 1)
        for i in 2:fieldcount(T)
            fieldtype(T, i) === firsttype || return Any
        end
        firsttype
    else
        Any
    end
    _plate_guard_primitive(element) ? element : Any
end

@inline function _plate_guard_index_type(::Type{I}) where {I}
    T = _plate_guard_argument_type(I)
    T === Any && (T = _plate_contract_range_element(I))
    _plate_guard_primitive(T) && T <: Integer
end
@inline _plate_guard_index_type(::Type{Base.Slice{R}}) where {R} =
    _plate_guard_index_type(R)

# Static evidence starts before broadcastable; runtime guard reflection starts
# after it. Do not infer the projected type from the source container alone.
function _plate_contract_argument_type(T, atomic::Bool; elide_read::Bool = false)
    atomic && return T
    T isa Type || return Any
    element = _plate_guard_argument_type(T)
    element === Any && (element = _plate_contract_range_element(T))
    if element === Any
        element = _plate_contract_array_element(T)
        elide_read && element !== Any && !_plate_contract_array_read_elidable(T) &&
            return Any
    end
    element === Any && return Any
    _promote_op(Base.broadcastable, T) === T ? element : Any
end

# An Array's parameter describes its storage, not a custom getindex method.
# Infer the actual Cartesian read without reading a representative element.
# This proves only the returned type: an otherwise correctly typed read can
# still throw (including an uninitialized reference slot) or have effects.
_plate_contract_array_element(::Type) = Any
function _plate_contract_array_element(::Type{Array{E,N}}) where {E,N}
    isconcretetype(E) || return Any
    _promote_op(_plate_read, Array{E,N}, CartesianIndex{N}) === E ? E : Any
end
# A `BitArray` is Base's own packed storage of `Bool`s: a cell reads one
# `Bool` through Base's indexing, which its type fixes, as an `Array`'s does.
_plate_contract_array_element(::Type{BitArray{N}}) where {N} =
    _promote_op(_plate_read, BitArray{N}, CartesianIndex{N}) === Bool ? Bool : Any

# The dimensional scheduler may omit an unused cell input along with its
# redundant check. Only do that when its in-bounds read is itself removable;
# otherwise the embedded cell binds its arguments before entering the body.
# Composition can still use the returned-type evidence above for ragged data.
function _plate_contract_array_read_elidable(::Type{T}) where {N,T<:Union{Array{<:Any,N},BitArray{N}}}
    found = _plate_condition_effects(
        Tuple{typeof(_plate_first_reads),Tuple{T},CartesianIndex{N}},
        Base.get_world_counter(); refine_nothrow = true)
    found !== nothing && found.nothrow &&
        Core.Compiler.is_effect_free(found.effects) &&
        Core.Compiler.is_terminates(found.effects)
end

# Base's integer-indexed ranges are covered explicitly by static evidence: a
# cell reads one element of the range's element type, read from the type's
# parameter rather than an eltype method, and the plate allocates an Array
# (`_plate_array_type`), as for `plate(1:length(weights))`.
_plate_contract_range_element(::Type) = Any
_plate_contract_range_element(::Type{UnitRange{T}}) where {T} = _plate_range_element(T)
_plate_contract_range_element(::Type{Base.OneTo{T}}) where {T} = _plate_range_element(T)
_plate_contract_range_element(::Type{StepRange{T,S}}) where {T,S} = _plate_range_element(T)
_plate_range_element(T) = _plate_guard_primitive(T) ? T : Any

# The index types alone decide this test. On Julia 1.10, `all` over the
# slice and integer of a matrix column can survive as a run-time call. That
# leaves each view's guard choosing between its element type and Any. With
# three such inputs even the cell's _promote_op dispatches at run time.
@generated _plate_guard_indices(::Type{I}) where {I} =
    all(_plate_guard_index_type, fieldtypes(I))

# Type evidence for omitting a type-only check, distinct from optimization
# metadata. HAVE declarations are checked by the enclosing plan; supplied
# evidence names actual enclosing bindings, never preparation exemplars.
#
# With `checked = true` (the composition proof, `_fuse_authored_plate_chains`)
# a recipe also reads an input at the type an authored check of that input
# enforces, when the check runs before the recipe (`_checked_input_types`):
# an inlined call checks its arguments before its body, so an inlined law
# `f(observed::Vector{Bool}, probabilities::Matrix{Float64}, …)` types the
# plates of its body even when its arguments are undeclared ports. These are
# the types the values have whenever authored execution computes them, which
# is what omitting a later check needs; a reader outside the call's body may
# run before its check, so it keeps the declared type. A value's own entry
# is not refined, so no check is proven by itself or by another check of the
# same value; a check that is not proven keeps the values it reads computed
# (`unchecked`), so it still runs.
function _plate_contract_value_types(p::Plan; have_types = nothing, checked::Bool = false)
    g = p.graph
    types = Dict{ValueId,Any}()
    # Index the graph once, and only if a port lacks evidence from its caller.
    declarations = nothing
    for v in p.have
        cid = canon_id(g, v.id)
        if have_types !== nothing && haskey(have_types, cid)
            types[cid] = have_types[cid]
            continue
        end
        declarations === nothing && (declarations = _authored_declarations(g))
        types[cid] = foldl((T, d) -> typeintersect(T, d.type),
            _authored_boundary_declarations(declarations, g, v); init = Any)
    end
    enforced = checked ? _checked_input_types(p) : nothing
    function input_type(r, v)
        cid = canon_id(g, v.id)
        T = get(types, cid, Any)
        (enforced === nothing || !(T isa Type)) && return T
        for (D, body) in get(enforced, cid, ())
            body === nothing || any(o -> canon_id(g, o.id) in body, r.outputs) || continue
            T = typeintersect(T, D)
        end
        T
    end
    for r in p.recipes
        inputs = Any[input_type(r, v) for v in r.inputs]
        inferred = r.op isa _AuthoredPlateOp ?
            _recipe_output_types(r, _plate_contract_output_type(r.op, inputs)) :
            _recipe_inferred_output_types(r, inputs)
        for (v, T) in zip(r.outputs, inferred)
            cid = canon_id(g, v.id)
            haskey(types, cid) && continue # the first selected binding owns it
            types[cid] = _assigned_value_type(_assigned_type(r, v), T)
        end
    end
    types
end

# Per value, the type each of `p`'s authored checks requires of it, with the
# values whose recipes run only after that check passes: the scope of an
# inlined call's check (`_call_check_scope`); every reader (`nothing`) for a
# formal's own check (`_AuthoredInputCheck`), placed right after its value.
# A user check (`input_check!`) states no type.
function _checked_input_types(p::Plan)
    g = p.graph
    readers = Dict{ValueId,Vector{Recipe}}()
    for r in p.recipes, v in r.inputs
        push!(get!(Vector{Recipe}, readers, canon_id(g, v.id)), r)
    end
    enforced = Dict{ValueId,Vector{Tuple{Any,Union{Nothing,Set{ValueId}}}}}()
    for c in p.checks
        _authored_check(c.f) || continue
        required = _plate_check_signature(c.f)
        length(required) == length(c.args) || continue
        body = c.f isa _AuthoredCallCheck ? _call_check_scope(p, c, readers) : nothing
        for (a, D) in zip(c.args, required)
            a isa Value || continue
            push!(get!(Vector{Tuple{Any,Union{Nothing,Set{ValueId}}}}, enforced,
                       canon_id(g, a.id)), (D, body))
        end
    end
    enforced
end

# The values an inlined call computes only after its argument check: its
# body, which `_authored_call_order` orders after the arguments and the
# check's placement precedes, and each formal an identity recipe binds from
# an argument (`_kernel_inline_alias!` keeps one where the formal declares a
# type its actual does not) when only the body reads that formal. Authored
# execution binds the formals as it enters the body, after the check.
function _call_check_scope(p::Plan, c::InputCheck, readers)
    g = p.graph
    body = Set{ValueId}(_operand_ids(g, c.f.body))
    in_body(r) = any(o -> canon_id(g, o.id) in body, r.outputs)
    arguments = Set{ValueId}(canon_id(g, a.id) for a in c.args if a isa Value)
    scope = copy(body)
    for r in p.recipes
        r.op === identity && length(r.inputs) == 1 && length(r.outputs) == 1 || continue
        canon_id(g, only(r.inputs).id) in arguments || continue
        formal = canon_id(g, only(r.outputs).id)
        formal in body && continue
        formal_readers = get(readers, formal, Recipe[])
        !isempty(formal_readers) && all(in_body, formal_readers) && push!(scope, formal)
    end
    scope
end

# Infer the actual scalar graph and native allocation for a producer plate.
# No metadata or representative element participates. Custom broadcast
# containers keep the unknown result unless their allocation protocol is
# covered explicitly here.
Base.@nospecializeinfer function _plate_contract_output_type(
        @nospecialize(op::_AuthoredPlateOp), inputs)
    _all_of(_concrete_value_type, inputs) || return Any
    atomic = (typeof(op)::DataType).parameters[2]
    _all_of(enumerate(inputs)) do (i, T)
        i in atomic || ((T <: Union{Number,Array,Base.RefValue,Tuple} ||
                         _plate_contract_range_element(T) !== Any) &&
            _promote_op(Base.broadcastable, T) === T)
    end || return Any
    celltypes = Any[_plate_contract_argument_type(T, i in atomic)
                    for (i, T) in enumerate(inputs)]
    _all_of(_concrete_value_type, celltypes) || return Any
    inner = getfield(getfield(op, :kernel), :plan)::Plan
    evidence = _dict_from(Dict{ValueId,Any},
        (canon_id(inner.graph, v.id) => T for (v, T) in _zip(inner.have, celltypes)))
    types = _plate_contract_value_types(inner; have_types = evidence)
    element = get(types, canon_id(inner.graph, only(inner.want).id), Any)
    _concrete_value_type(element) || return Any
    result = _plate_array_type(element, Val(atomic), inputs...)
    _concrete_value_type(result) ? result : Any
end

_plate_check_signature(::_AuthoredInputCheck{T}) where {T} = (T,)
_plate_check_signature(::_AuthoredCallCheck{T}) where {T} = Tuple(T.parameters)

# The values of a cell that no order of evaluation can make throw: a number
# written in the source and `identity` of such a value. A selected branch arm
# leaves these of a called kernel's body (a law's endpoint that is 1.0 on the
# arm taken), and a call check need not hold them behind its arguments.
function _plate_inert_values(inner::Plan)
    g = inner.graph
    inert = Set{ValueId}()
    for r in inner.recipes
        r.effectful && continue
        if _partial_written_literal(r) || (r.op === identity && length(r.inputs) == 1 &&
                canon_id(g, only(r.inputs).id) in inert)
            foreach(v -> push!(inert, canon_id(g, v.id)), r.outputs)
        end
    end
    inert
end

# A passing isa check has no effect. Its argument computations still belong
# to the selected plan. A computed argument must already precede every body
# recipe, through ordinary data dependencies or by its place in the plan.
# Primitive argument families for the guard that admits moving an argument
# computation across another argument of an authored call.
const _PLATE_MOVABLE_INPUT_TYPES = (Float64, Int64)
# Both are compiled once, not for every operation they are asked about.
Base.@nospecializeinfer _plate_nothrow(@nospecialize(f), @nospecialize(Ts)) = try
    Core.Compiler.is_nothrow(Base.infer_effects(f, Ts))
catch
    false
end

Base.@nospecializeinfer _plate_movable_return_type(@nospecialize(f), @nospecialize(Ts)) = try
    Core.Compiler.return_type(f, Tuple{Ts...})
catch
    Any
end

# Whether taking one member of each of `options` gives at most `limit`
# combinations. It stops at the first excess: the product of 63 pairs is past
# `typemax(Int)`, and that of 64 wraps to zero.
function _combinations_within(options, limit::Int)
    count = 1
    for members in options
        count *= length(members)
        count <= limit || return false
    end
    true
end

# The types `f` can return over operands of the types in `operands`, or
# `nothing` unless Julia proves every combination of them `nothrow` with a
# concrete result. The combinations double with every operand of two types, so
# more than `_PLATE_MOVABLE_COMBINATIONS` of them are not asked about.
const _PLATE_MOVABLE_COMBINATIONS = 16
function _plate_movable_call_types(@nospecialize(f), operands::Vector{Vector{DataType}})
    _combinations_within(operands, _PLATE_MOVABLE_COMBINATIONS) || return nothing
    found = DataType[]
    for types in _combinations(operands)
        Ts = Tuple(types)
        _plate_nothrow(f, Ts) || return nothing
        T = _plate_movable_return_type(f, Ts)
        T isa DataType && isconcretetype(T) || return nothing
        T in found || push!(found, T)
    end
    found
end

# The same for a recipe. One with more inputs than its operation can be asked
# about whole, as a regression's location with two predictors
# (`b0 + b1 * x1 + b2 * x2` reads five values), is proven from its source, one
# call at a time: that grows with the expression, not with the combinations.
function _plate_movable_recipe_types(r::Recipe, inputs::Vector{Vector{DataType}})
    _combinations_within(inputs, _PLATE_MOVABLE_COMBINATIONS) &&
        return _plate_movable_call_types(r.op, inputs)
    source = _ls_recipe_source(r)
    source === nothing && return nothing
    names, ex = source
    length(names) == length(inputs) || return nothing
    _plate_movable_expr_types(ex, Dict{Symbol,Vector{DataType}}(zip(names, inputs)))
end

# The callee must be a function of a constant global binding, never a
# parameter. Base defines a sum or product of three or more operands as the
# left fold of its two-operand calls, so it is asked about those.
function _plate_movable_expr_types(@nospecialize(ex), types::Dict{Symbol,Vector{DataType}})
    ex isa Symbol && return get(types, ex, nothing)
    ex isa Union{Float64,Int64} && return DataType[typeof(ex)]
    ex isa Expr || return nothing
    if ex.head === :block
        statements = Any[a for a in ex.args if !(a isa LineNumberNode)]
        return length(statements) == 1 ?
            _plate_movable_expr_types(only(statements), types) : nothing
    end
    ex.head === :call && ex.args[1] isa Union{GlobalRef,Function} || return nothing
    f = _rw_resolve(ex.args[1], @__MODULE__)
    f isa Function || return nothing
    operands = Vector{DataType}[]
    for a in Iterators.drop(ex.args, 1)
        found = _plate_movable_expr_types(a, types)
        found === nothing && return nothing
        push!(operands, found)
    end
    (f === Base.:+ || f === Base.:*) && length(operands) > 2 ||
        return _plate_movable_call_types(f, operands)
    result = first(operands)
    for operand in Iterators.drop(operands, 1)
        result = _plate_movable_call_types(f, Vector{DataType}[result, operand])
        result === nothing && return nothing
    end
    result
end

# Check arguments computed in the cell that cannot throw: a chain of scalar
# recipes reading cell arguments (and bound constants), where Julia's effect
# analysis proves every step (and any typed `:local` conversion) `nothrow` for
# each combination of concrete input types reachable from
# `_PLATE_MOVABLE_INPUT_TYPES`, whole or call by call
# (`_plate_movable_recipe_types`; for example RKPPL's `1.0 * v` port adapter and
# standardized residuals `(x - location) / scale`; `log(s)` is not). Moving
# such a computation cannot change which exception a cell raises first, so
# `_plate_guards_ordered` lets it move, and the runtime guard requires its
# `have` roots to have those types (`_plate_movable_guard`; user decision on
# todo 0epewms).
function _plate_movable_args(inner::Plan)
    isempty(inner.checks) && return Dict{ValueId,Vector{ValueId}}()
    g = inner.graph
    have = Set(canon_id(g, v.id) for v in inner.have)
    any(check -> any(a -> a isa Value && !(canon_id(g, a.id) in have), check.args),
        inner.checks) || return Dict{ValueId,Vector{ValueId}}()
    have_order = Dict(canon_id(g, v.id) => i for (i, v) in enumerate(inner.have))
    value_types = Dict{ValueId,Vector{DataType}}(
        canon_id(g, v.id) => DataType[_PLATE_MOVABLE_INPUT_TYPES...] for v in inner.have)
    value_roots = Dict{ValueId,Set{ValueId}}(
        canon_id(g, v.id) => Set{ValueId}((canon_id(g, v.id),)) for v in inner.have)
    for r in inner.recipes
        length(r.outputs) == 1 && !r.effectful || continue
        if r.op isa _BoundConstant
            T = typeof(r.op.value)
            if T isa DataType && isconcretetype(T)
                cid = canon_id(g, only(r.outputs).id)
                value_types[cid] = DataType[T]
                value_roots[cid] = Set{ValueId}()
            end
            continue
        end
        r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} && continue
        _embedded_kernel(r.op) === nothing || continue
        all(v -> haskey(value_types, canon_id(g, v.id)), r.inputs) || continue
        input_sets = Vector{DataType}[value_types[canon_id(g, v.id)] for v in r.inputs]
        raw_types = _plate_movable_recipe_types(r, input_sets)
        (raw_types === nothing || isempty(raw_types)) && continue
        out = only(r.outputs)
        D = _assigned_type(out)
        if D !== Any
            (D isa DataType && isconcretetype(D) &&
             all(T -> _plate_nothrow(Base.convert, (Type{D}, T)), raw_types)) || continue
            raw_types = DataType[D]
        end
        length(raw_types) <= length(_PLATE_MOVABLE_INPUT_TYPES) || continue
        cid = canon_id(g, out.id)
        value_types[cid] = raw_types
        roots = Set{ValueId}()
        for v in r.inputs
            union!(roots, value_roots[canon_id(g, v.id)])
        end
        value_roots[cid] = roots
    end
    movable = Dict{ValueId,Vector{ValueId}}()
    for check in inner.checks, a in check.args
        a isa Value || continue
        cid = canon_id(g, a.id)
        cid in have && continue
        haskey(value_roots, cid) || continue
        movable[cid] = sort!(collect(value_roots[cid]); by = id -> have_order[id])
    end
    movable
end

# The guard terms a movable argument needs: each of its `have` roots has one of
# `_PLATE_MOVABLE_INPUT_TYPES`. None when the plan is ordered without them.
# The terms follow the checks' arguments and `inner.have` order, one per root:
# value ids differ between two builds of one program, so an order read from a
# `Dict` of them would give the same program two guards and two compiled types
# (test_fresh_module.jl, "one program built twice compiles once").
_plate_movable_guard(inner::Plan, type_of) =
    Any[Expr(:call, GlobalRef(Core, :(<:)), type_of(cid), Union{_PLATE_MOVABLE_INPUT_TYPES...})
        for cid in _plate_movable_roots(inner)]
function _plate_movable_roots(inner::Plan)
    seen = ValueId[]
    _plate_guards_ordered(inner; movable = Dict{ValueId,Vector{ValueId}}(),
                          by_place = false) && return seen
    g = inner.graph
    movable = _plate_movable_args(inner)
    for check in inner.checks, a in check.args
        a isa Value || continue
        for cid in get(movable, canon_id(g, a.id), ValueId[])
            cid in seen || push!(seen, cid)
        end
    end
    seen
end

# The types each cell argument can have where `_plate_runtime_guard` holds: the
# one a check requires of it, or those a moved argument is proven for. An
# argument the guard does not test has no entry.
function _plate_guarded_types(inner::Plan)
    g = inner.graph
    types = Dict{ValueId,Vector{DataType}}(
        cid => DataType[_PLATE_MOVABLE_INPUT_TYPES...] for cid in _plate_movable_roots(inner))
    have = Set(canon_id(g, v.id) for v in inner.have)
    for check in inner.checks
        required = _plate_check_signature(check.f)
        length(required) == length(check.args) || continue
        for (a, D) in zip(check.args, required)
            a isa Value && D isa DataType && isconcretetype(D) || continue
            cid = canon_id(g, a.id)
            cid in have && (types[cid] = DataType[D])
        end
    end
    types
end

# Whether every computed argument of an authored check runs before the body
# that check guards, as authored execution orders them (above
# `_PLATE_MOVABLE_INPUT_TYPES`). A cell runs its recipes in plan order, except
# that work shared by all cells moves ahead of them; where that could change
# which error a cell raises first, the shared work stays behind the first cell's
# own (`_split_plate_invariants`) or a guard raises that cell's error
# (`_plate_hoist_guard_call`), as in a cell without checks. So an argument may
# precede the body by its place in the plan. A branch arm spliced into the cell
# (`_native_plate_inline_arm`) has neither: there its recipes over shared values
# alone, `once`, run first and the others after them, each in plan order.
# `by_place = false` asks for the order the dependencies alone give.
function _plate_guards_ordered(inner::Plan; movable = _plate_movable_args(inner),
                               once = nothing, by_place::Bool = true)
    g = inner.graph
    place = Dict{ValueId,Tuple{Bool,Int}}()
    by_place && for (i, r) in enumerate(inner.recipes), v in r.outputs
        cid = canon_id(g, v.id)
        get!(place, cid, (once !== nothing && !(cid in once), i))
    end
    runs_before(a, b) = haskey(place, a) && haskey(place, b) && place[a] < place[b]
    have = Set(canon_id(g, v.id) for v in inner.have)
    ancestors = Dict{ValueId,Set{ValueId}}()
    for r in inner.recipes
        dependencies = Set{ValueId}()
        for v in r.inputs
            cid = canon_id(g, v.id)
            push!(dependencies, cid)
            union!(dependencies, get(ancestors, cid, Set{ValueId}()))
        end
        for v in r.outputs
            get!(ancestors, canon_id(g, v.id), dependencies)
        end
    end
    inert = _plate_inert_values(inner)
    for check in inner.checks
        _authored_check(check.f) || return false
        computed = ValueId[]
        for a in check.args
            a isa Value && !(canon_id(g, a.id) in have) && push!(computed, canon_id(g, a.id))
        end
        unique!(computed)
        # A shared later argument must not move before an earlier per-cell
        # argument that can throw. Independent argument computations keep
        # the original call scheduler, even when both infer passing types,
        # unless one of the two cannot throw.
        for (i, a) in enumerate(computed), b in computed[i+1:end]
            (haskey(movable, a) || haskey(movable, b) ||
             a in get(ancestors, b, Set{ValueId}()) ||
             b in get(ancestors, a, Set{ValueId}()) ||
             runs_before(a, b)) || return false
        end
        for a in check.args
            a isa Value || continue
            cid = canon_id(g, a.id)
            (cid in have || haskey(movable, cid)) && continue
            # An internal formal checks its produced value before readers of
            # that value. Those readers already depend on its computation;
            # unlike a call check, it orders no independent body or unused
            # argument. The type proof still has to establish that it passes.
            check.f isa _AuthoredInputCheck && continue
            check.f isa _AuthoredCallCheck || return false
            body = Set{ValueId}(_operand_ids(g, check.f.body))
            for r in inner.recipes
                any(v -> canon_id(g, v.id) in body, r.outputs) || continue
                all(v -> canon_id(g, v.id) in inert, r.outputs) && continue
                all(v -> cid in get(ancestors, canon_id(g, v.id), Set{ValueId}()) ||
                         runs_before(cid, canon_id(g, v.id)),
                    r.outputs) || return false
            end
        end
    end
    true
end

# Whether lowering a cell can meet an authored check: one of the cell's own
# plan, or one of a branch arm's graph, which a decision on that branch
# splices into the cell with its checks (`_plate_branch_arm_recipes!`). An
# arm cut at cached values is its selected plan; any other arm is asked for
# the checks its graph declares, without planning it.
function _plate_checks_authored(p::Plan)
    isempty(p.checks) || return true
    any(q -> _plate_branch_operation(q.op) && _plate_branch_checks(getfield(q.op, :f)),
        p.recipes)
end
Base.@nospecializeinfer function _plate_branch_checks(@nospecialize(arm))
    arm isa _KernelBranch || return false
    for field in (:then_spec, :else_spec)
        spec = getfield(arm, field)
        spec === nothing && continue
        (spec isa Plan ? _plate_checks_authored(spec) :
         !isempty(kernel_graph(spec).checks)) && return true
    end
    _plate_branch_checks(getfield(arm, :then_arm)) ||
        _plate_branch_checks(getfield(arm, :else_arm))
end

function _plate_guards_proven(inner::Plan, argument_types; once = nothing)
    isempty(inner.checks) && return true
    argument_types === nothing && return false
    length(argument_types) == length(inner.have) || return false
    _plate_guards_ordered(inner; once) || return false
    # Whether the order holds only because an argument may move. It then holds
    # for the types that proof covers; by place in the plan, for any types.
    moves = !_plate_guards_ordered(inner; once, movable = Dict{ValueId,Vector{ValueId}}())
    g = inner.graph
    actual = _dict_from(Dict{ValueId,Any},
        (canon_id(g, v.id) => T for (v, T) in zip(inner.have, argument_types)))
    types = _plate_contract_value_types(inner; have_types = actual)
    # A moved argument's inputs must have the types its proof covers.
    !moves || all(_plate_movable_guard(inner, cid -> get(types, cid, Any))) do term
        T = term.args[2]
        T isa Type && T !== Union{} && T <: term.args[3]
    end || return false
    all(check -> _check_proven(g, check, types), inner.checks)
end

# Whether an authored `check` cannot fail for values of `types` (value types
# from `_plate_contract_value_types`): every argument's type is concrete and
# within the checked signature. Such a check has no effect.
function _check_proven(g::Graph, check::InputCheck, types)
    _authored_check(check.f) || return false
    required = _plate_check_signature(check.f)
    length(required) == length(check.args) || return false
    all(zip(check.args, required)) do (a, D)
        T = a isa Value ? get(types, canon_id(g, a.id), Any) : typeof(a)
        _check_type_proven(T, D)
    end
end
_check_type_proven(T, D) = T isa Type && T !== Union{} && isconcretetype(T) && T <: D

# Actual type queries select the fast loop; the original checked loop handles
# all other types, including an empty domain whose checks must never run.
function _plate_runtime_guard(inner::Plan, types)
    condition = true
    for check in inner.checks
        required = _plate_check_signature(check.f)
        length(required) == length(check.args) || return false
        for (a, D) in zip(check.args, required)
            T = a isa Value ? get(types, canon_id(inner.graph, a.id), Any) : typeof(a)
            # An array the compiler keeps unevaluated passes as the array it
            # stands for, as in the check itself (`_cell_array_check_passes`).
            authored = Expr(:call, GlobalRef(@__MODULE__, :_cell_array_authored_type), T)
            test = Expr(:&&, Expr(:call, GlobalRef(Base, :isconcretetype), T),
                Expr(:call, GlobalRef(Core, :(<:)), authored, D))
            condition = condition === true ? test : Expr(:&&, condition, test)
        end
    end
    for test in _plate_movable_guard(inner, cid -> get(types, cid, Any))
        condition = condition === true ? test : Expr(:&&, condition, test)
    end
    condition
end

# Branch metadata is read with the `getfield` builtin and without specializing:
# every authored branch is a new concrete type, and these lowering queries must
# not compile per model (the construction rule of the primer's cold-construction
# section).
Base.@nospecializeinfer _plate_branch_operation(@nospecialize(op)) =
    op isa _KernelSourceOp && getfield(op, :f) isa _KernelBranch
Base.@nospecializeinfer function _plate_branch_has_graph(@nospecialize(arm))
    arm isa _KernelBranch || return false
    getfield(arm, :then_spec) !== nothing || getfield(arm, :else_spec) !== nothing ||
        _plate_branch_has_graph(getfield(arm, :then_arm)) ||
        _plate_branch_has_graph(getfield(arm, :else_arm))
end

# The cell kernel with branch recipe `index` replaced by one arm, as a
# `_PlateArmVariant`, or `nothing` when that arm's graph does not
# fit the recipe. An arm with a graph becomes its recipes; any other arm is its
# closure over its own ports (a nested branch stays a branch over every
# argument, and is examined again), as in `_partition_plate_recipe`.
Base.@nospecializeinfer function _plate_branch_arm_kernel(
        inner::Plan, index::Int, side::Symbol, @nospecialize(native), names;
        shared = Set{Symbol}(), closure::Bool = false)
    r = inner.recipes[index]
    then = side === :then
    positions = (typeof(native)::DataType).parameters[then ? 2 : 3]
    # `closure`: the arm's closure also where the arm has a graph.
    spec = closure ? nothing : getfield(native, then ? :then_spec : :else_spec)
    g = inner.graph
    # A shallow structural copy keeps the cell's values and operations; only its
    # registry gains the arm's values.
    copied = _graph_copy(g)
    fresh = _FreshIds(inner.recipes)
    replacement = if spec === nothing
        token, form = kernel_sourceop_token(r.op), kernel_sourceop_form(r.op)
        arm_op = _KernelSourceOp(Val(Symbol(token, :_, side)), Val(form),
            getfield(native, then ? :then_arm : :else_arm), nothing, nothing,
            _kernel_endpoint_source_module(r.op))
        # The arm has only its own inputs, so its source is its part of the branch.
        parts = _kernel_branch_parts(r.source)
        Recipe[Recipe(r.id, Tuple(r.inputs[i] for i in positions), r.outputs,
                      arm_op, r.cost, nothing, false,
                      parts === nothing ? r.source : parts[then ? 2 : 3])]
    else
        _plate_branch_arm_recipes!(copied, _plate_arm_shared_plan(spec, shared),
                                  r, names, fresh)
    end
    replacement === nothing && return nothing
    recipes = Recipe[]
    for (i, q) in enumerate(inner.recipes)
        i == index ? append!(recipes, replacement) : push!(recipes, q)
    end
    _plate_arm_variant(inner, copied, recipes)
end

function _plate_arm_variant(inner::Plan, copied::Graph, recipes::Vector{Recipe})
    template = Plan(copied, inner.have, inner.want, inner.recipes,
                    inner.producer, inner.cost, inner.candidates)
    variant = _partial_subplan(template, inner.have, inner.want, recipes)
    _, constants, callables, lowered = _lower_with_ops(variant; inline_embedded = false)
    length(callables) == length(variant.recipes) || return nothing
    _PlateArmVariant(variant, constants, callables, lowered)
end

# The recipes of an arm's graph over the branch recipe `r`: the arm's ports
# read the branch inputs of the same name and its value is the branch output.
# A plate cell's arm runs inside the cell loop, so it holds no plate, scan or
# embedded kernel; a top-level region's arm (`regions`, branch_regions.jl) is
# lowered as a plan of its own and may.
Base.@nospecializeinfer function _plate_branch_arm_recipes!(
        copied::Graph, @nospecialize(spec), r::Recipe, names, fresh;
        regions::Bool = false)
    arm = _plate_arm_plan(spec)
    ag = arm.graph
    inputs = Dict{Symbol,Value}()
    for (name, v) in zip(names, r.inputs)
        get(inputs, name, v) == v || return nothing
        inputs[name] = v
    end
    mapping = Dict{ValueId,Value}()
    for port in arm.have
        target = _symbol_get(inputs, port.name, nothing)
        target === nothing && return nothing
        mapping[canon_id(ag, port.id)] = target
    end
    value = canon_id(ag, only(arm.want).id)
    haskey(mapping, value) && return nothing
    final = only(arm.want)
    separate = _assigned_type(final) !== Any
    mapping[value] = separate ?
        value!(copied, final.name, valtype(final); declaration = final.declaration) : only(r.outputs)
    recipes = Recipe[]
    for q in arm.recipes
        (q.effectful || length(q.outputs) != 1 ||
         (!regions && (q.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} ||
                       _embedded_kernel(q.op) !== nothing))) && return nothing
        args = Tuple(_input_list(v -> mapping[canon_id(ag, v.id)], q.inputs))
        v = only(q.outputs)
        # Two branches in one cell can use the same arm graph. Each occurrence
        # needs its own intermediate values over its own inputs.
        output = get!(mapping, canon_id(ag, v.id)) do
            value!(copied, v.name, valtype(v); declaration = v.declaration)
        end
        push!(recipes, Recipe(fresh(), args, (output,), q.op, q.cost, nothing, false, q.source))
    end
    # An arm's formals may be computed values in the enclosing cell. Retain
    # that arm's ordinary callable when a HAVE check cannot keep its boundary.
    _clone_selected_checks!(copied, arm, mapping, ()) || return nothing
    separate && push!(recipes, Recipe(fresh(), (mapping[value],), r.outputs, identity,
                                     0.0, nothing, false, nothing))
    recipes
end

Base.@nospecializeinfer function _lower_plate_shared_branch_native!(
        body, runtime_ops, runtime_recipes, @nospecialize(inner_kernel),
        @nospecialize(branch), @nospecialize(atomic), @nospecialize(callargs),
        @nospecialize(callvalues), raw_arguments, prepared_arguments, marker,
        output_axes, pointwise_lhs, total_lhs; recycled, input_type_hints,
        contract_types = nothing, element_type, into, nonempty::Bool,
        total_fold = sum, bound = nothing, total_seed = nothing,
        program::Bool = false, deferred = nothing, one_loop::Bool = false)
    # The cell's own operations come first; the condition and the empty-domain
    # cells read them there. Every arm stores into one container
    # type and seeds one total: the element type the cell's branch gives.
    # `contract_types`: the argument types the declaration proofs read; an
    # arm has the inputs of the cell, so the same types prove its checks.
    types = _plate_cell_types!(runtime_ops, runtime_recipes, inner_kernel, atomic,
        callargs, callvalues, raw_arguments, input_type_hints; contract_types)
    if element_type === nothing
        inner = getfield(inner_kernel, :plan)::Plan
        inferred = only(_bind_native_type_exprs!(body, Any[get(types.plate_type_exprs,
            canon_id(inner.graph, only(inner.want).id), GlobalRef(Core, :Any))]))
        element_type = gensym(:plate_eltype)
        push!(body.args, Expr(:(=), element_type,
            Expr(:call, GlobalRef(@__MODULE__, :_plate_result_eltype),
                 inferred, valtype(only(inner.want)))))
    end
    # One pointwise buffer for every arm, which each arm fills in place: an
    # arm-local buffer would leave native Reverse a value that is active in
    # one arm and constant in another (a constant fallback such as `-Inf`),
    # which its static activity analysis rejects.
    allocate = !nonempty && pointwise_lhs !== nothing && !into
    if allocate
        allocation = :($(GlobalRef(@__MODULE__, :_plate_similar_output))(
            $marker, $element_type, $output_axes))
        push!(body.args, Expr(:(=), pointwise_lhs, recycled === nothing ? allocation :
            _lane_allocation(recycled, element_type, output_axes, allocation)))
    end
    _lower_plate_shared_branch_arms!(body, runtime_ops, runtime_recipes,
        inner_kernel, branch, atomic, callargs, callvalues, raw_arguments,
        prepared_arguments, marker, output_axes, pointwise_lhs, total_lhs;
        recycled, input_type_hints, contract_types, element_type,
        into = into || allocate, nonempty, types, total_fold, bound, total_seed,
        program, deferred, one_loop)
    allocate && push!(body.args, :($pointwise_lhs =
        $(GlobalRef(@__MODULE__, :_plate_finish_output))($marker, $pointwise_lhs)))
    body
end

Base.@nospecializeinfer function _lower_plate_shared_branch_arms!(
        body, runtime_ops, runtime_recipes, @nospecialize(inner_kernel),
        @nospecialize(branch), @nospecialize(atomic), @nospecialize(callargs),
        @nospecialize(callvalues), raw_arguments, prepared_arguments, marker,
        output_axes, pointwise_lhs, total_lhs; recycled, input_type_hints,
        contract_types = nothing, element_type, into, nonempty::Bool, types,
        total_fold = sum, bound = nothing, total_seed = nothing,
        program::Bool = false, deferred = nothing, one_loop::Bool = false)
    held, invariants = bound, Expr(:block)
    if branch.value !== nothing
        inner = getfield(inner_kernel, :plan)::Plan
        held, invariants = _plate_shared_invariants(
            inner, types.op_offset, bound, branch.value, atomic, callargs, callvalues,
            prepared_arguments, _plate_late_invariants(inner, atomic, callvalues,
                                                       contract_types))
        # A summed plate seeds its total ahead of its invariants, and also
        # when it has no cells (`_lower_authored_plate_loop_native!`). The
        # value is read after the invariants ahead of it, so the seed is taken
        # here, once, where the plate as written takes it, and every copy of
        # the cells starts its total from it.
        if total_lhs !== nothing && total_seed === nothing
            total_seed = gensym(:plate_seed)
            seed = Expr(:call, GlobalRef(@__MODULE__, :_plate_total_seed),
                        element_type, marker)
            total_fold === sum || insert!(seed.args, 2, _plate_fold_ref(total_fold))
            push!(body.args, Expr(:(=), total_seed, seed))
        end
    end
    # With `program`, each copy of the cells is a plate program of its own
    # (`_extract_plate_programs`), as the two copies under a type guard are:
    # the decision and the invariants ahead of it stay in the body. A reader
    # of plate programs (the generated reverse) then meets the copy the call
    # runs as it meets any plate's cells. Each copy prepares the arguments its
    # cells read under names of its own, inside its program: the copies
    # exclude one another, so one name would read to the extraction as bound
    # by the copy written first. The body keeps the preparation as written
    # for the invariants and for a copy that marks no program.
    function cells(@nospecialize(kernel); kwargs...)
        prepared, own = prepared_arguments, nothing
        if program && deferred !== nothing
            renames = Dict{Symbol,Symbol}(
                statement.args[1] => gensym(statement.args[1])
                for statement in deferred
                if Meta.isexpr(statement, :(=), 2) && statement.args[1] in prepared_arguments)
            prepared = Any[_substitute_symbols(arg, renames) for arg in prepared_arguments]
            own = Any[_substitute_symbols(statement, renames) for statement in deferred]
        end
        block = _lower_authored_plate_cells_native!(
            Expr(:block), runtime_ops, runtime_recipes, kernel, atomic, callargs,
            callvalues, raw_arguments, prepared, marker, output_axes,
            pointwise_lhs, total_lhs, one_loop; recycled, input_type_hints, contract_types,
            element_type, into, nonempty = true, total_fold, bound = held, total_seed,
            program, deferred = own, kwargs...)
        # No program of this copy took its preparation: keep only what the copy reads.
        if own !== nothing && !isempty(own)
            needed = _needed_deferred(own, block)
            isempty(needed) || prepend!(block.args, needed)
        end
        block
    end
    selected = if branch.value === nothing
        operation = Expr(:ref, _CALLABLES_ARG, types.op_offset + branch.index)
        decided = Expr(:if, Expr(:call, :(getfield($operation, :condition)),
                                 branch.condition_args...),
                       cells(branch.then_kernel), cells(branch.else_kernel))
        # Invariant operands alone do not prove an invariant call. Query the
        # actual callable and operand types in the executing specialization;
        # without that proof the cells as written decide at each row.
        movable = Expr(:call, GlobalRef(@__MODULE__, :_plate_condition_movable),
            :(getfield($operation, :condition)), branch.condition_args...)
        inner = getfield(inner_kernel, :plan)::Plan
        if branch.index == 1 && isempty(inner.checks)
            reads = Expr(:tuple, (a for a in prepared_arguments if a !== nothing)...)
            first_use = Expr(:call, GlobalRef(@__MODULE__, :_plate_condition_at_entry_movable),
                :(getfield($operation, :condition)), reads, output_axes, branch.condition_args...)
            movable = Expr(:||, movable, first_use)
        end
        Expr(:if, movable, decided, cells(inner_kernel; unswitch = false, types))
    else
        # The value is read where the plate as written computes it: after the
        # invariants ahead of it, once, and only for a plate that has cells.
        # The invariants behind it stay with the cells, which compute them
        # above their loop, as do those ahead of it that the cells as written
        # compute at their first cell (`_plate_late_invariants`).
        # The cells as written serve an arm whose statements
        # would not stay in place, and a value that is not a `Bool` when the
        # plate runs: their first cell raises at the branch after its own
        # statements ahead of it.
        value = held[canon_id(getfield(inner_kernel, :plan).graph, branch.value.id)]
        then_block = branch.then_kernel === nothing ? nothing : cells(branch.then_kernel)
        else_block = branch.else_kernel === nothing ? nothing : cells(branch.else_kernel)
        written = cells(inner_kernel; unswitch = false, types)
        is(literal::Bool) = Expr(:call, GlobalRef(Core, :(===)), value, literal)
        # With both arms the test of the type comes first: Julia decides it
        # from the value's inferred type, and then compiles no cells as
        # written for a value it knows to be a `Bool`.
        decided = then_block === nothing ? Expr(:if, is(false), else_block, written) :
            else_block === nothing ? Expr(:if, is(true), then_block, written) :
            Expr(:if, Expr(:call, GlobalRef(Core, :isa), value, GlobalRef(Core, :Bool)),
                 Expr(:block, Expr(:if, value, then_block, else_block)), written)
        Expr(:block, invariants.args..., decided)
    end
    if nonempty
        push!(body.args, selected)
        return body
    end
    # An empty domain evaluates neither the condition, an arm, nor any
    # other cell recipe.
    empty_block = _lower_authored_plate_cells_native!(Expr(:block), runtime_ops,
        runtime_recipes, inner_kernel, atomic, callargs, callvalues,
        raw_arguments, prepared_arguments, marker, output_axes, pointwise_lhs,
        total_lhs, false; recycled, input_type_hints, element_type, into,
        unswitch = false, cells = false, types, total_fold, total_seed)
    has_cells = Expr(:call, GlobalRef(Base, :!), Expr(:call, GlobalRef(Base, :isempty),
        Expr(:call, GlobalRef(Base, :CartesianIndices), output_axes)))
    push!(body.args, Expr(:if, has_cells, selected, empty_block))
    body
end

# The plate invariants of a cell kernel (the recipes none of whose roots is
# batched) up to the one whose value a shared-branch decision reads, lowered
# in recipe order as the plate's loop lowering computes them above its cells
# (`_lower_authored_plate_loop_native!`): the local of each, those an
# enclosing decision already holds (`bound`) among them, and the statements of
# the others. A cell lowered with these locals as its `bound` reads them and
# computes none of them again; the invariants behind `value` it computes
# itself, above its loop. Those among `late`, which the loop lowering computes
# at the first cell (`_plate_late_invariants`), are left to the cells too:
# computed here they would run ahead of that cell's statements before them.
# The value's own recipe is never among them (`_plate_branch_shared_value`).
Base.@nospecializeinfer function _plate_shared_invariants(
        inner::Plan, op_offset::Int, bound, value::Value, @nospecialize(atomic),
        @nospecialize(callargs), @nospecialize(callvalues), prepared_arguments, late)
    g = inner.graph
    root_positions = Dict(canon_id(g, v.id) => position
                          for (position, v) in enumerate(inner.have))
    dependencies = _plate_dependencies(inner, Set(keys(root_positions))).values
    held = bound === nothing ? Dict{ValueId,Symbol}() : copy(bound)
    last = canon_id(g, value.id)
    statements = Expr(:block)
    # A source-typed invariant is a typed local here, where it is computed:
    # every copy of the cells reads it, and none declares it again
    # (`_lower_authored_plate_loop_native!`).
    declared = Set{Symbol}()
    reused = _reused_recipes(inner, _given_types(callvalues, atomic))
    for (recipe_index, recipe) in enumerate(inner.recipes)
        output = only(recipe.outputs)
        cid = canon_id(g, output.id)
        if !haskey(held, cid) && !(recipe_index in late) &&
                all(root -> _plate_shared_argument(root_positions[root], atomic, callvalues),
                    get(dependencies, cid, Set{ValueId}()))
            args = Any[_authored_plate_scalar_ref(inner, held, callargs, callvalues,
                           prepared_arguments, atomic, input, nothing, false)
                       for input in recipe.inputs]
            out = gensym(Symbol(:plate_, output.name))
            held[cid] = out
            recipe.op isa _BoundConstant ||
                _declare_typed_output!(statements, output, out, declared)
            written = length(statements.args)
            _lower_plate_recipe_native!(statements, recipe, args, out,
                Expr(:ref, _CALLABLES_ARG, op_offset + recipe_index), nothing;
                slot_inlines = _inline_sources_enabled())
            _keep_last!(statements, written, get(reused, recipe_index, false), args, out)
        end
        cid == last && break
    end
    held, statements
end

# `recycled`: the lane slot of the recipe's value (`_lower_authored_plate_loop_native!`),
# which a scan, dotted call or slice fills instead of allocating.
# `sum_form`: the recipe's parameters and expression with a scratch slot
# for each eligible reduction (`_plate_sum_lanes!`).
# `slot_inlines`: whether this lowering emits sources inline (the cell
# kernel's own lowering did the same, so the position's record is read for
# its captures only); a `Bool`, so the keyword call has one instance for every
# plate.
function _lower_plate_recipe_native!(body, recipe, args, out, operation, slots;
                                     sum_form = nothing,
                                     recycled = nothing, slot_inlines::Bool = false,
                                     shared::Union{Nothing,Symbol} = nothing,
                                     borrowed::Union{Nothing,Vector{Bool}} = nothing,
                                     readonly_slice::Bool = false)
    # A slice whose readers only read it (`_readonly_cell_slices`). A position
    # residual keeps its lane slot.
    readonly_slice && shared === nothing && recycled === nothing &&
        return _readonly_slice_statements!(body, recipe, args, out)
    # A shared call with the cell loop's table for it (`shared`): the step
    # returns the table and the cell's value. `borrowed` marks the arguments
    # it borrows (`_shared_borrowed_inputs`).
    if shared !== nothing
        push!(body.args, Expr(:(=), Expr(:tuple, shared, out),
            _shared_step_expr(shared, operation, args, borrowed)))
        return body
    end
    if recipe.op isa _AuthoredScanOp
        _lower_authored_scan_native!(body, recipe.op, args, out, slots.offset;
                                     slots.type_offset, recycled, given = recipe.inputs)
        return body
    end
    # The destination form reads each argument where its source does, so
    # evaluate the cell's argument expressions once, as the call would. A lazy
    # branch's form keeps the branch (`_lane_source_expr`). A non-allocating
    # plate can also keep the scratch of a scalar reduction in a typed slot.
    names = Any[gensym(:plate_lane_argument) for _ in args]
    destination = if sum_form !== nothing
        # A computed vector must retain its cell-local name: the cell-array
        # pass checks all its readers before composing it into a sum.
        params, source = sum_form
        names = Any[arg isa Symbol ? arg : name for (name, arg) in _zip(names, args)]
        _substitute_symbols(source, _symbol_dict(Symbol, _zip(params, names)))
    elseif recycled !== nothing
        _lane_source_expr(recipe, names, recycled)
    end
    if destination !== nothing
        _push_each!(body.args, (Expr(:(=), name, arg) for (name, arg) in _zip(names, args)
                                if name !== arg))
        push!(body.args, Expr(:(=), out, destination))
    elseif recipe.op isa _KernelSourceOp && getfield(recipe.op, :f) isa _KernelBranch
        # Splitting the callable into a condition and arms must still read
        # its arguments once, in call order, before evaluating the condition.
        _push_each!(body.args, (Expr(:(=), name, arg) for (name, arg) in _zip(names, args)))
        push!(body.args, Expr(:(=), out,
            _native_plate_branch_expr(getfield(recipe.op, :f), operation, names)))
    else
        # Where the cell kernel's own lowering emitted this recipe's source and
        # left its authored closure in the slot (`inline_sources.jl`), the cell
        # runs that source over its arguments here too; a slot that keeps the
        # operation is called.
        slot = _callable_slot(operation)
        if slot !== nothing && recipe.op isa _BoundConstant
            # A bound constant's value, from the constants table.
            push!(body.args, Expr(:(=), out, Expr(:ref, _CONSTANTS_ARG, slot)))
            return body
        end
        inlined = slot_inlines && slot !== nothing ?
            _inline_source_form(recipe, args, slot) : nothing
        push!(body.args, Expr(:(=), out,
            inlined === nothing ? Expr(:call, operation, args...) : inlined[1]))
    end
    body
end

# Infer nested regions from their leaf operations, never from a recursive
# PreparedKernel call. Keep these cold type-only slots in the same order in
# both products; ordinary reverse AD removes slots unused by execution. `base`
# is the table length before `runtime_ops`, so the same layout can be
# re-derived over slots that are already in the table.
# These read a plate cell's kernel for its plan and tables only. The kernel's
# type is the cell's own, so they compile once for every cell rather than once
# per cell of every model (todo 181xtys).
Base.@nospecializeinfer function _plate_body_types!(
        runtime_ops, runtime_recipes, @nospecialize(kernel), @nospecialize(input_types);
        base = 0)
    _body_types!(runtime_ops, runtime_recipes, getfield(kernel, :plan)::Plan, _kernel_ops(kernel),
                 getfield(kernel, :lowered_recipes), input_types, base; declared = true)
end

# One slot per recipe of `p` (`ops`, `recipes`). A nested plate or scan is typed
# from its own body's leaf operations; a scan operation, like a plate, carries
# its body's whole PreparedKernel and is never itself the subject of a type
# query. Where the lowering declares typed locals (`declared`), a concrete
# declared type is the value's type.
Base.@nospecializeinfer function _body_types!(runtime_ops, runtime_recipes, p::Plan,
                                              @nospecialize(ops), @nospecialize(recipes),
                                              @nospecialize(input_types), base; declared = false)
    offset = base + length(runtime_ops)
    append!(runtime_ops, ops)
    _append_items!(runtime_recipes, recipes)
    types = _have_types(p, input_types)
    for (i, recipe) in enumerate(p.recipes)
        args = Any[types[canon_id(p.graph, v.id)] for v in recipe.inputs]
        T = if recipe.op isa _AuthoredPlateOp
            atomic = typeof(recipe.op).parameters[2]
            elements = Any[Expr(:call, GlobalRef(@__MODULE__, :_plate_argument_type),
                arg, position in atomic) for (position, arg) in enumerate(args)]
            element = only(_plate_body_type!(runtime_ops, runtime_recipes,
                                            recipe.op.kernel, elements; base))
            element = Expr(:call, GlobalRef(@__MODULE__, :_plate_result_eltype),
                element, valtype(only(recipe.op.kernel.plan.want)))
            Expr(:call, GlobalRef(@__MODULE__, :_plate_array_type), element,
                Expr(:call, GlobalRef(Base, :Val), QuoteNode(atomic)), args...)
        elseif recipe.op isa _AuthoredScanOp
            element = _scan_has_history(recipe.op) ? nothing :
                _scan_step_output_type!(runtime_ops, runtime_recipes,
                    recipe.op.kernel, _scan_step_input_types(recipe.op, args), base)
            _scan_result_type_expr(recipe.op, args, element)
        else
            _slot_type_expr(recipe, offset + i, args)
        end
        if length(recipe.outputs) == 1
            types[canon_id(p.graph, only(recipe.outputs).id)] =
                _declared_body_type(declared, recipe, only(recipe.outputs), T)
        else
            for (j, output) in enumerate(recipe.outputs)
                types[canon_id(p.graph, output.id)] = _declared_body_type(
                    declared, recipe, output,
                    Expr(:call, GlobalRef(Base, :fieldtype), T, j))
            end
        end
    end
    types
end

# Infer the assignment `_declare_typed_output!` emits, including Julia's
# bypass of convert when the value already satisfies an abstract declaration.
# A concrete declaration fixes the result type; a bound constant is exempt.
@inline _declared_body_value(::Type{D}, value) where {D} =
    (local assigned::D = value; assigned)
# The type a value of type `T` has once assigned to a local of type `D`.
_assigned_value_type(@nospecialize(D), @nospecialize(T)) =
    D === Any ? T : isconcretetype(D) ? D : _promote_op(_declared_body_value, Type{D}, T)
_declared_body_type(declared, recipe, output, T) =
    _declared_body_type(declared ? _assigned_type(recipe, output) : Any, T)
function _declared_body_type(D, T)
    D === Any && return T
    isconcretetype(D) && return D
    # An abstract declaration can still change the value's concrete type,
    # such as `Integer` assigned a Float64. Infer the actual conversion and
    # assertion instead of assuming either the raw type or abstract target.
    Expr(:call, GlobalRef(@__MODULE__, :_promote_op),
         GlobalRef(@__MODULE__, :_declared_body_value), Type{D}, T)
end

Base.@nospecializeinfer function _plate_body_type!(
        runtime_ops, runtime_recipes, @nospecialize(kernel), @nospecialize(input_types);
        base = 0)
    types = _plate_body_types!(runtime_ops, runtime_recipes, kernel, input_types;
                               base)
    plan = getfield(kernel, :plan)::Plan
    Any[types[canon_id(plan.graph, v.id)] for v in plan.want]
end

# The type `T` that a value of type `X` must be, where `X` says so, or `nothing`.
# Inference gives `Type{T}` for it, and from Julia 1.14 on `Core.TypeEgal{T}`. The
# latter is neither a `DataType` nor `===` to the former. `Core.Typeof(Union{})` has
# no parameter there.
Base.@nospecializeinfer function _type_value(@nospecialize(X))
    X === Core.Typeof(Union{}) && return Union{}
    Base.isType(X) || return nothing
    # The `parameters` of such a type are deprecated from Julia 1.14 on.
    T = isdefined(Base, :type_parameter) ? Base.type_parameter(X) : X.parameters[1]
    T isa Type ? T : nothing
end

@inline _plate_argument_type(::Type{T}, atomic) where {T} =
    atomic || T <: Number ? T : eltype(T)
# An empty tuple has no coordinate type of its own. Its enclosing collection
# can still supply one (e.g. Tuple{Vararg{Float64}}). Use that evidence only
# for bottom; concrete nonempty lanes keep their ordinary inferred types.
@inline _plate_coordinate_type(::Type{T}, hint) where {T} = T
@inline _plate_coordinate_type(::Type{Union{}}, hint) = hint
# The element type of the value that a nested plate runs over, on Julia 1.14. That
# version infers `eltype` of a tuple whose length it does not know as `Type`, where
# Julia 1.13 has `Union{Type{Union{}},Type{Float64}}` for a `Tuple{Vararg{Float64}}`.
# Asking first whether the tuple is empty gives both types back. The value is that of
# `eltype`, and the passes over the generated code have to treat it as that query.
@inline _plate_element_type(x) = eltype(x)
@inline _plate_element_type(x::Tuple) = x isa Tuple{Any,Vararg} ? eltype(x) : Union{}
@inline _plate_marker_type(::Tuple{}) = Nothing
# Inlining each branch of this recursive search expands the broad DataType
# specialization exponentially before constant propagation selects a marker.
@noinline function _plate_marker_type(args::Tuple)
    class = _static_plate_axis_class(first(args))
    class === :axis && return first(args)
    class === :not_axis && return _plate_marker_type(Base.tail(args))
    axes_type = Base.promote_op(axes, first(args))
    axes_type <: Tuple || return Any
    fieldcount(axes_type) > 0 ? first(args) :
        _plate_marker_type(Base.tail(args))
end
@inline @generated function _plate_array_type(::Type{T}, ::Val{A},
                                              args::Vararg{Type,N}) where {T,A,N}
    # Mirror the emitted allocation: select the batched operands, infer their
    # axes individually, and type RK's splat-free broadcast-shape fold. Inferring
    # Base.combine_axes over a wide operand list can take minutes and gigabytes.
    # Keep every type operand positional as well: a forwarded splat or Base's
    # promote_op leaves runtime inference once Julia's tuple-splat limit is hit.
    # An operand inferred as bottom has no axes to type: it comes from the cell
    # of an empty plate, whose element access can only throw.
    _any_of(j -> !(j in A) && _type_value(args[j]) === Union{}, 1:N) && return :(Any)
    batched = Any[]
    for j in 1:N
        j in A || push!(batched, :(getfield(args, $j)))
    end
    shapes = Any[:(_promote_op(axes, $arg)) for arg in batched]
    quote
        marker = _plate_marker_type(($(batched...),))
        marker === Nothing && return T
        marker === Any && return Any
        axes_type = _promote_op(_plate_broadcast_shape,
                               Core.apply_type(Tuple, $(shapes...)))
        _promote_op(_plate_similar_output, marker, Type{T}, axes_type)
    end
end

# The scalar plan of a cell containing another plate: its shared work hoisted
# (`_nested_plate_invariants`) and its plate chains composed. Composing gives the
# composed values fresh identities (`_compose_authored_plates`). One preparation
# can lower a cell more than once, so within a preparation (`_sharing_cell_plans`) every
# lowering of a cell reuses one plan: they name the same values and compose once.
# The plan depends only on the cell kernel, the atomic positions, which call
# values are scalars and the enclosing plan's type evidence for the values the
# cell receives (`_composed_cell_plan`).
const _SHARED_CELL_PLANS = :ReactiveKernels_shared_cell_plans

_sharing_cell_plans(f) = haskey(task_local_storage(), _SHARED_CELL_PLANS) ? f() :
    task_local_storage(f, _SHARED_CELL_PLANS, IdDict{Any,Any}())

# Looked up and stored explicitly: a `get!` closure capturing the cell's
# kernel would compile once per cell type (todo 181xtys).
Base.@nospecializeinfer function _nested_cell_plan(@nospecialize(kernel), @nospecialize(atomic),
                                                   @nospecialize(callvalues),
                                                   @nospecialize(arguments))
    inner = getfield(kernel, :plan)::Plan
    evidence = arguments !== nothing && length(arguments) == length(inner.have) ?
        Tuple(arguments) : nothing
    shared = get(task_local_storage(), _SHARED_CELL_PLANS, nothing)
    shared === nothing && return _composed_cell_plan(inner, atomic, callvalues, evidence)
    scalar_calls = Tuple(valtype(v) <: Number for v in callvalues)
    key = (kernel, atomic, scalar_calls, evidence)
    cached = get(shared, key, nothing)
    cached === nothing || return cached
    shared[key] = _composed_cell_plan(inner, atomic, callvalues, evidence)
end
# `evidence`: the enclosing plan's declaration-only types of the values the
# cell receives (`_plate_contract_argument_type`), or `nothing`.
# Checks keep their effect in a composed cell. Shared work moves out of the
# cell only when it reads inputs whose checks accept that evidence
# (`_cell_inputs_proven`), so it never runs on a value a check would refuse,
# and a move that would leave a check out of the residual cell (a call whose
# result the move computes) is not made. Composition keeps every check it
# cannot prove (`_fuse_authored_plate_chains`). The evidence, and the types it
# infers for the moved values, which carry no declarations, type the cell's
# inputs for composition.
Base.@nospecializeinfer function _composed_cell_plan(inner::Plan, @nospecialize(atomic),
                                                     @nospecialize(callvalues),
                                                     @nospecialize(evidence))
    g = inner.graph
    have_types = Dict{ValueId,Any}()
    if evidence !== nothing
        for (v, T) in zip(inner.have, evidence)
            _concrete_value_type(T) && (have_types[canon_id(g, v.id)] = T)
        end
    end
    proven = _cell_inputs_proven(inner, evidence)
    hoisted = _nested_plate_invariants(inner, atomic, callvalues; proven, arguments = evidence)
    hoisted === nothing && return (nothing, _fuse_authored_plate_chains(inner; have_types))
    scalar = _partial_subplan(inner, vcat(inner.have, hoisted.frontier), inner.want,
                              hoisted.residual)
    isempty(inner.checks) || all(c -> c in scalar.checks, inner.checks) ||
        return (nothing, _fuse_authored_plate_chains(inner; have_types))
    types = _plate_contract_value_types(inner; have_types, checked = true)
    for v in hoisted.frontier
        have_types[canon_id(g, v.id)] = get(types, canon_id(g, v.id), Any)
    end
    regions = map(hoisted.regions) do region
        known = Dict{ValueId,Any}(canon_id(g, v.id) => get(types, canon_id(g, v.id), Any)
                                  for v in region.plan.have)
        (; region.indices, plan = _fuse_authored_plate_chains(region.plan; have_types = known))
    end
    ((; hoisted..., regions), _fuse_authored_plate_chains(scalar; have_types))
end

# Per input of cell plan `inner`, whether each check reading it accepts the
# enclosing plan's evidence for it (`arguments`, declaration-only types of the
# values the cell receives); `nothing` for a cell without checks.
Base.@nospecializeinfer function _cell_inputs_proven(inner::Plan, @nospecialize(arguments))
    isempty(inner.checks) && return nothing
    g = inner.graph
    known = arguments !== nothing && length(arguments) == length(inner.have)
    Tuple(_runtime_map(enumerate(inner.have)) do (position, input)
        cid = canon_id(g, input.id)
        all(inner.checks) do check
            any(a -> a isa Value && canon_id(g, a.id) == cid, check.args) || return true
            known && _authored_check(check.f) || return false
            required = _plate_check_signature(check.f)
            length(required) == length(check.args) || return false
            all(zip(check.args, required)) do (a, D)
                !(a isa Value && canon_id(g, a.id) == cid) ||
                    _check_type_proven(arguments[position], D)
            end
        end
    end)
end

# A cell containing another plate is lowered by the same graph compiler as a
# top-level kernel. Splicing that AST retains each nested runtime loop, fuses
# selected sum consumers, and preserves all named scalar recipes for replay.
# Type-only arguments carry the enclosing DAG's coordinate evidence through
# embedding without rebasing its operation-table references a second time.
# Within a lowering that collects cell slots (`_lower_with_ops(...; cell_slots)`,
# a position residual), every value of the cell other than its result that has a
# destination form keeps a lane slot across cells: `slots` are the slot names
# the cell's AST takes after its inputs, and the collection gains them.
# `result_slot`: the cell's result keeps a slot too, because the plate keeps a
# per-cell table for it (`_plate_stores_cells`).
# The plates of the cell's own lowering keep per-cell tables as well: `tables`
# names them, which the collection gains for binding, and the outer cell's
# result releases them (`_lane_tables_release!`).
# Within a lowering that collects plate lanes instead (`plate_lanes`, a
# non-allocating program), every plate of the cell other than its result
# keeps a lane slot across cells (`_plate_lane_values`), and `slots` names
# them the same way; its other values keep their own storage.
Base.@nospecializeinfer function _plate_nested_native!(
        runtime_ops, runtime_recipes, @nospecialize(kernel), @nospecialize(input_types),
        @nospecialize(atomic), @nospecialize(callvalues); result_slot::Bool = false,
        arguments = nothing)
    hoisted, scalar = _nested_cell_plan(kernel, atomic, callvalues, arguments)
    types = _plate_body_types!(runtime_ops, runtime_recipes, kernel, input_types)
    inner = getfield(kernel, :plan)::Plan
    hint_ids = _declaration_order(inner, keys(types))
    type_hints = Pair{ValueId,Symbol}[cid => gensym(:plate_input_type) for cid in hint_ids]
    cell_slots = get(task_local_storage(), _CELL_SLOTS, nothing)
    recycle = Pair{ValueId,Symbol}[]
    cell_tables = cell_slots === nothing ? nothing : Symbol[]
    if cell_slots !== nothing
        excluded = Set(canon_id(scalar.graph, v.id) for v in
                       (result_slot ? scalar.have : vcat(scalar.want, scalar.have)))
        # What a shared call keeps stays in its table for the whole plate, so
        # it keeps its own allocation (`_shared_keyed_values`). A plate inside
        # the cell whose cells such a call reads keeps no per-cell table
        # either: a table's buffers are refilled when the next outer cell runs
        # that plate, while the stored cells are still a key. Without tables a
        # stored cell takes the buffer it holds out of its slot
        # (`_lane_release!`). An argument the call borrows keeps its slot:
        # every borrowable argument outside `excluded` gets one below, and the
        # call borrows exactly the arguments that have one (`_lower_with_ops`).
        keyed = _shared_keyed_values(scalar; borrow = true, fixed = excluded)
        union!(excluded, keyed)
        _any_of(r -> r.op isa _AuthoredPlateOp &&
                 _any_of(v -> canon_id(scalar.graph, v.id) in keyed, r.outputs),
            scalar.recipes) && (cell_tables = nothing)
        for v in _lane_slot_values(scalar, excluded)
            push!(recycle, canon_id(scalar.graph, v.id) => gensym(Symbol(v.name, :_cell_slot)))
        end
        append!(cell_slots, (last(pair) for pair in recycle))
    end
    outer_lanes = cell_slots === nothing ?
        get(task_local_storage(), _PLATE_LANES, nothing) : nothing
    plate_lanes = nothing
    laned = Pair{ValueId,Pair{Symbol,Type}}[]
    cell_types = Dict{ValueId,Any}()
    if outer_lanes !== nothing
        # The cell's ports receive one cell of each operand, typed from the
        # enclosing lowering's values.
        for (position, v) in enumerate(inner.have)
            T = _plate_cell_value_type(_plate_lane_type(outer_lanes, callvalues[position]),
                                       position in atomic)
            T === Any || (cell_types[canon_id(scalar.graph, v.id)] = T)
        end
        value_types, laned = _plate_lane_types(scalar,
            Any[get(cell_types, canon_id(scalar.graph, v.id), valtype(v)) for v in scalar.have])
        plate_lanes = _PlateLanes(outer_lanes, scalar, value_types)
        append!(recycle, (cid => first(lane) for (cid, lane) in laned))
    end
    # The cell's shared calls read tables the plate loop carries, passed in
    # after the lane slots.
    shares = Pair{Int,Symbol}[r.id => gensym(:shared_call_table)
                              for r in scalar.recipes if r.op isa _SharedCall]
    # Plate lanes leave the cell's lowering as it is without them: it pushes
    # values down into its own plates' cells and outlines what blocks that.
    pushdowns = plate_lanes === nothing ? isempty(recycle) : true
    ast, constants, callables, recipes = _lower_with_ops(scalar; type_hints, recycle,
        pushdowns, outline = pushdowns, cell_slots, cell_tables, plate_lanes, shares,
        cell_have_types = _nested_cell_have_types(inner, scalar, atomic, callvalues))
    cell_tables === nothing || append!(cell_slots, cell_tables)
    # A plate lane the cell's body never reads (its plate streams into a total)
    # keeps no buffer: the cell receives `nothing` for it.
    slot_arguments = Any[last(pair) for pair in recycle]
    slots = Symbol[last(pair) for pair in recycle]
    if plate_lanes !== nothing
        slot_arguments = Any[_lane_argument(ast, slot) for slot in slots]
        slots = Symbol[slot for slot in slot_arguments if slot isa Symbol]
        append!(plate_lanes.lanes, (lane for (_, lane) in laned if first(lane) in slots))
    end
    offset = length(runtime_ops)
    append!(runtime_ops, _table_ops(constants, callables, recipes))
    _append_items!(runtime_recipes, recipes)
    # The cell's shared plates and scans, each run of them one program above the
    # cells. Its values keep slots as the cell's do, the results included: they
    # leave the program, not the plate, and a cell's result that holds one
    # takes its buffer (`_lane_release!`).
    regions = Any[]
    shared_types = outer_lanes === nothing || hoisted === nothing || isempty(hoisted.regions) ?
        nothing : _nonalloc_value_types(inner,
            Any[get(cell_types, canon_id(inner.graph, v.id), valtype(v)) for v in inner.have])
    for region in (hoisted === nothing ? () : hoisted.regions)
        q = region.plan
        kept = Pair{ValueId,Symbol}[]
        lanes = Pair{ValueId,Pair{Symbol,Type}}[]
        region_lanes = nothing
        if cell_slots !== nothing
            excluded = union!(Set(canon_id(q.graph, v.id) for v in q.have),
                              _shared_keyed_values(scalar), _shared_keyed_values(q))
            append!(kept, (canon_id(q.graph, v.id) => gensym(Symbol(v.name, :_cell_slot))
                           for v in _lane_slot_values(q, excluded)))
            append!(cell_slots, (last(pair) for pair in kept))
        elseif outer_lanes !== nothing
            region_types, lanes = _plate_lane_types(q, Any[
                get(shared_types, canon_id(inner.graph, v.id), valtype(v)) for v in q.have];
                results = true, excluded = _shared_keyed_values(scalar))
            region_lanes = _PlateLanes(outer_lanes, q, region_types)
            append!(kept, (cid => first(lane) for (cid, lane) in lanes))
        end
        region_pushdowns = region_lanes === nothing ? isempty(kept) : true
        # Each result by name: `program, tables... =` slices a tuple of untyped
        # values, which widens with `similar` (construction_iteration.jl).
        program, region_constants, region_callables, region_recipes =
            _lower_with_ops(q; recycle = kept, pushdowns = region_pushdowns,
                outline = region_pushdowns, cell_slots, plate_lanes = region_lanes,
                cell_have_types = _nested_cell_have_types(inner, q, atomic, callvalues))
        arguments = Any[last(pair) for pair in kept]
        if region_lanes !== nothing
            arguments = Any[_lane_argument(program, last(pair)) for pair in kept]
            append!(region_lanes.lanes, (lane for (_, lane) in lanes if first(lane) in arguments))
        end
        push!(regions, (; region.indices, kept = _kept_locals(inner, region.indices, q, _given_types(callvalues, atomic)), ast = program, offset = length(runtime_ops),
                        inputs = q.have, outputs = q.want, slot_arguments = arguments,
                        slots = Symbol[slot for slot in arguments if slot isa Symbol]))
        append!(runtime_ops, _table_ops(region_constants, region_callables, region_recipes))
        _append_items!(runtime_recipes, region_recipes)
    end
    T = types[canon_id(inner.graph, only(inner.want).id)]
    (; ast, offset, type = T, inputs = scalar.have, slots, slot_arguments, regions,
       shares = Int[first(pair) for pair in shares],
       tables = cell_tables === nothing ? Symbol[] : cell_tables,
       invariants = hoisted === nothing ? Int[] : hoisted.moved,
       head = hoisted === nothing ? Tuple{Int,Bool}[] : hoisted.head,
       checks = hoisted === nothing ? InputCheck[] : hoisted.checks,
       input_types = Any[types[cid] for cid in hint_ids])
end

# The type of the value one cell of a plate receives for an operand declared
# `T`: the whole operand when it is atomic or a number, and otherwise one
# element of it (`Base.Broadcast._broadcast_getindex` reads an array's
# `eltype`). Anything else stays unknown.
Base.@nospecializeinfer _plate_cell_value_type(@nospecialize(T), atomic::Bool) =
    atomic || T <: Number ? T : T <: AbstractArray ? eltype(T) : Any

# A sum of cells of one machine float type starts and stays in that type.
# If its output local declares that same type, assignment needs no conversion.
function _plate_identity_sum_type(op::_AuthoredPlateOp{K,A}, callvalues, declared) where {K,A}
    declared in (Float16, Float32, Float64) || return nothing
    _owns_array_regions(op.kernel.plan) && return nothing
    types = Any[_plate_cell_value_type(valtype(v), i in A) for (i, v) in pairs(callvalues)]
    _all_of(_concrete_value_type, types) || return nothing
    Base.promote_op(op.kernel, types...) === declared ? declared : nothing
end

# The types the cell ports of `inner` (a plate's cell plan) receive from the
# plate's call values, keyed by their identities in the cell's scalar plan.
# The ports themselves are declared untyped; a plate nested in the cell reads
# these to tell a number shared by all of its cells (a branch condition it
# decides once per call, `_plate_shared_branch`) from a per-cell array.
Base.@nospecializeinfer function _nested_cell_have_types(
        inner::Plan, scalar::Plan, @nospecialize(atomic), @nospecialize(callvalues))
    types = Dict{ValueId,Any}()
    for (position, v) in enumerate(inner.have)
        T = _plate_cell_value_type(valtype(callvalues[position]), position in atomic)
        T === Any || (types[canon_id(scalar.graph, v.id)] = T)
    end
    types
end

# The values computed in a cell plan `p`, for its plates, whose type Julia cannot
# know in the compiled program either: it infers no concrete type although it
# knows those of the recipe's inputs, or one of the inputs is such a value. A
# type that is merely not declared (a port without an entry in `have_types`,
# `_nested_cell_have_types`) is known when the kernel is called, and that of a
# scan is not asked for here. What another plate computes for this one is not
# seen, which costs compile time only.
function _cell_unknown_values(p::Plan, have_types::Dict{ValueId,Any})
    types = _plate_inferred_input_types(p; have_types, infer_ranks = true)
    # Julia compiles each member of a small `Union` for itself.
    known(@nospecialize(T)) = T isa Union ? known(T.a) && known(T.b) : Base.isdispatchelem(T)
    unknown = Set{ValueId}()
    for r in p.recipes
        inputs = _operand_ids(p.graph, r.inputs)
        _any_of(id -> id in unknown, inputs) || !(r.op isa _LoweredOnlyOp) &&
            _all_of(id -> known(get(types, id, Any)), inputs) || continue
        for id in _operand_ids(p.graph, r.outputs)
            haskey(types, id) && !known(types[id]) && push!(unknown, id)
        end
    end
    unknown
end

# Each authored plate carries a generated kernel type. The lowering itself is
# structural, so specializing this orchestration method for every plate only
# recompiles the transpiler; it does not improve the emitted callable.
#
# Nor is it specialized on any other argument. Its optional arguments are
# `nothing` or a table, a name or a type, and Julia compiles a keyword
# function's body once for every combination of their types: this method and
# the two it calls are thousands of statements each, and each further
# combination compiled all three again. The marks are in the signatures, where
# they also hold for keyword arguments.
#
# An argument that has one type, or `nothing` and one type, is declared in all
# three (`body`, `deferred`). Julia knows nothing of a marked argument that is
# not declared, and a call of a Base function on such a value is compiled
# against the methods that exist for any value: a package that adds one drops
# the caller from the package image (`something`, a `Set` constructor).
Base.@nospecializeinfer function _lower_authored_plate_native!(
        body::Expr, @nospecialize(runtime_ops), @nospecialize(runtime_recipes),
        @nospecialize(op::_AuthoredPlateOp), @nospecialize(callargs), @nospecialize(callvalues),
        @nospecialize(pointwise_lhs), @nospecialize(total_lhs); @nospecialize(recycled = nothing),
        @nospecialize(input_type_hints = nothing), @nospecialize(contract_types = nothing),
        @nospecialize(element_type = nothing), into::Bool = false,
        @nospecialize(total_fold = sum), program::Bool = false,
        @nospecialize(readonly_slices = Set{Int}()),
        @nospecialize(batch = nothing), @nospecialize(cell::Union{Nothing,Symbol} = nothing),
        one::Bool = false, one_loop::Bool = false)
    # `into`: `pointwise_lhs` already holds a buffer at least as long as the
    # plate, of its element type; the cells are written into it in place and
    # the binding is left alone (a strip refill, `_lower_authored_scan_strips!`).
    # `cell`: the plate has exactly one cell (a plate computed at one row of a
    # cell, `_cell_window!`), whose value is bound to `cell`; there is no
    # pointwise buffer and no total.
    # `one`: the plate's domain is one cell by construction (a partition of one
    # cell per label, `_partition_single`); its body runs once at that cell,
    # checked (`_plate_one_cell`), as a `cell` plate's does. Its nested plates
    # keep their loops.
    # `one_loop`: an operand's type stays unknown in the compiled program
    # (`_cell_unknown_values`). Every cell then looks the value up at run time,
    # so a second loop gains nothing, but stays in the program, where Enzyme
    # differentiates each.
    cell === nothing || pointwise_lhs === nothing && total_lhs === nothing ||
        throw(ArgumentError("internal: a one-cell plate has no pointwise or total output"))
    cell === nothing || push!(body.args, Expr(:local, cell))
    inner_kernel = op.kernel
    inner = getfield(inner_kernel, :plan)::Plan
    length(inner.want) == 1 || throw(ArgumentError(
        "an authored plate body must have exactly one distinguished result"))
    nfields(getfield(inner_kernel, :callables)) == length(inner.recipes) || throw(ArgumentError(
        "an authored plate body must lower to one operation per transparent scalar recipe"))

    atomic = typeof(op).parameters[2]
    # The distinguished result's element type governs both the materialized
    # pointwise buffer and the total accumulator seed. The plan-level `valtype`
    # is `Any` whenever the plate body's scalar result carries no explicit
    # annotation (a bare arithmetic cell, an unannotated `plate(x) do e; f(e) end`);
    # baking that literal `Any` into `similar`/`zero` allocates a boxed
    # `Vector{Any}` and seeds the accumulator with a type that disagrees with the
    # summed cells, both of which defeat scalar replacement and reverse-mode AD (a
    # `Vector{Int}` axis then seeds `zero(eltype(marker)) = zero(Int)` against
    # `Float64` cells, producing a `Union` accumulator Enzyme rejects). Recover the
    # concrete element type by inferring the scalar body kernel over the actual
    # per-coordinate argument types (`plate_eltype`, bound below). When the body
    # is genuinely uninferrable the first cell starts the total, and only an
    # empty plate falls back to `zero(eltype(marker))` (`_plate_total_seed`).
    # (`_narrow_plate_output` after the loop still recovers a homogeneous element
    # type at runtime in that residual `Any` case.)
    needs_marker = pointwise_lhs !== nothing || total_lhs !== nothing
    marker = gensym(:plate_axis)
    atomic_val = Expr(:call, GlobalRef(Base, :Val), QuoteNode(atomic))
    if needs_marker
        # The marker supplies only the pointwise buffer's container type/shape and
        # the `Any`-fallback element type — never a differentiated value. Emitting
        # a runtime `_authored_plate_marker(Val(atomic), callargs...)` here (a
        # `findfirst` over the whole argument tuple) makes the selected marker
        # CONDITIONALLY active whenever a data-only `Vector{Int}` axis sits beside
        # an active/`Constant` `Vector{Float64}` — the posteriordb M0/Mh/seeds
        # shape — which reverse-mode Enzyme rejects with an
        # `EnzymeRuntimeActivityError` under the standing static-activity config
        # (no `set_runtime_activity`). So bind the marker to a SPECIFIC argument at
        # lowering time — but only when the port value types PROVE it is the same
        # axis the runtime `findfirst` would pick. Walk the non-atomic positions in
        # authored order: skip provable non-axes (scalars, rank-0 arrays), take the
        # first provable axis, and FALL BACK to the runtime marker the moment a
        # preceding candidate is `:ambiguous` (a metadata-`Any` port that may hold a
        # runtime scalar, an abstract array type, a non-axis struct) — because the
        # runtime `_authored_plate_is_axis` could then skip it and select a later
        # argument, and a static pick that is not provably the same axis would build
        # the pointwise buffer from the wrong argument (e.g. a scalar `Any` port).
        axis_position = nothing
        for position in eachindex(callargs)
            position in atomic && continue
            class = _static_plate_axis_class(valtype(callvalues[position]))
            class === :not_axis && continue
            class === :axis && (axis_position = position)
            break
        end
        marker_source = axis_position === nothing ?
            :($(GlobalRef(@__MODULE__, :_authored_plate_marker))(
                $atomic_val, $(callargs...))) :
            callargs[axis_position]
        push!(body.args, :($marker = $marker_source))
    end

    # Reuse Base's ordinary broadcast preparation one argument at a time. A
    # composite `Broadcasted(tuple, ...)` is convenient for primal execution,
    # but carrying that tuple-producing expression through reverse AD leaves a
    # much larger derivative loop. `broadcastable` + `preprocess` preserves
    # scalar, Ref, singleton-expansion, and custom-axis semantics while letting
    # the lowered scalar recipes consume only the projected values they need.
    raw_arguments = Union{Nothing,Symbol}[]
    prepared_arguments = Union{Nothing,Symbol}[]
    # With `program`, only the cells read the prepared arguments: they are
    # prepared in the plate's program (`deferred`), which an empty domain does
    # not call, unless the lowering marks no program.
    deferred = program ? Any[] : nothing
    for (position, arg) in enumerate(callargs)
        statically_scalar = position in atomic ||
                            valtype(callvalues[position]) <: Number
        if statically_scalar
            push!(raw_arguments, nothing)
            push!(prepared_arguments, nothing)
            continue
        end
        raw = gensym(:plate_argument)
        prepared = gensym(:plate_prepared)
        wrapped = Expr(:call, GlobalRef(Base, :broadcastable), arg)
        push!(body.args, Expr(:(=), raw, wrapped))
        push!(something(deferred, body.args), Expr(:(=), prepared,
            Expr(:call, GlobalRef(Base.Broadcast, :preprocess), nothing, raw)))
        push!(raw_arguments, raw)
        push!(prepared_arguments, prepared)
    end
    deferred_at = length(body.args) + 1
    output_axes = gensym(:plate_axes)
    # A fused chain retains each producer's broadcast-compatibility checks.
    # Zero-axis producers are valid: their domain contains one cell. A check
    # over a subset of the combined operands is subsumed by the combined shape.
    combined_positions = Set(position for position in eachindex(raw_arguments)
                             if raw_arguments[position] !== nothing)
    for group in op.axis_checks
        group_positions = Int[position for position in group
                              if raw_arguments[position] !== nothing]
        if issubset(group_positions, combined_positions)
            continue
        end
        group_axes = _plate_combined_axes_expr(
            [raw_arguments[position] for position in group_positions])
        push!(body.args, Expr(:call, GlobalRef(@__MODULE__, :_plate_require_axes),
                              group_axes))
    end
    combined_axes = _plate_combined_axes_expr(
        [arg for arg in raw_arguments if arg !== nothing])
    push!(body.args, Expr(:(=), output_axes,
        Expr(:call, GlobalRef(@__MODULE__, :_plate_require_axes), combined_axes)))
    result = _lower_authored_plate_cells_native!(body, runtime_ops, runtime_recipes,
        inner_kernel, atomic, callargs, callvalues, raw_arguments,
        prepared_arguments, marker, output_axes, pointwise_lhs, total_lhs, one_loop;
        recycled, input_type_hints, contract_types, element_type, into, total_fold, program,
        deferred, readonly_slices, batch, cell, one)
    # No program took the prepared arguments: prepare only what the remaining body reads.
    if deferred !== nothing && !isempty(deferred)
        needed = _needed_deferred(deferred, Expr(:block, body.args[deferred_at:end]...))
        isempty(needed) || splice!(body.args, deferred_at:deferred_at-1, needed)
    end
    result
end

# Read the target once so that a later name lookup keeps its Symbol type.
function _assignment_symbol(statement)
    Meta.isexpr(statement, :(=), 2) || return nothing
    lhs = statement.args[1]
    lhs isa Symbol ? lhs : nothing
end

# The deferred `Base.Broadcast.preprocess` bindings that `node` actually
# references. A plate arm that does not read a batched argument (such as a
# constant `-Inf` shared-branch fallback) or a single-argument loop whose
# direct-read copy reads the broadcastable argument itself omits the dead
# preparation so `_extract_plate_programs` does not pass unread operands into
# that arm's `_PlateProgram`.
function _needed_deferred(deferred, node)
    isempty(deferred) && return Any[]
    used = _mentioned_symbols!(Set{Symbol}(), node)
    needed = Any[]
    for statement in deferred
        lhs = _assignment_symbol(statement)
        lhs !== nothing && !(lhs in used) && continue
        push!(needed, statement)
    end
    needed
end

# The cells of an authored plate, once its arguments, axes and marker are
# bound: the invariants above the loop, the cell loop, the pointwise buffer and
# the total. `inner_kernel` is the plate's cell kernel or a branch-arm variant
# of it (`_PlateArmVariant`). With `cells = false` the domain is
# known to be empty: only the empty result is emitted, with no cell work.
Base.@nospecializeinfer function _lower_authored_plate_cells_native!(
        body::Expr, @nospecialize(runtime_ops), @nospecialize(runtime_recipes),
        @nospecialize(inner_kernel),
        @nospecialize(atomic), @nospecialize(callargs), @nospecialize(callvalues),
        @nospecialize(raw_arguments), @nospecialize(prepared_arguments), @nospecialize(marker),
        @nospecialize(output_axes), @nospecialize(pointwise_lhs), @nospecialize(total_lhs),
        one_loop::Bool;
        @nospecialize(recycled = nothing),
        @nospecialize(input_type_hints = nothing), @nospecialize(contract_types = nothing),
        @nospecialize(element_type = nothing), into::Bool = false,
        unswitch::Bool = true, cells::Bool = true, nonempty::Bool = false,
        @nospecialize(types = nothing), @nospecialize(total_fold = sum), program::Bool = false,
        @nospecialize(deferred::Union{Nothing,Vector{Any}} = nothing),
        @nospecialize(readonly_slices = Set{Int}()), @nospecialize(batch = nothing),
        @nospecialize(cell = nothing), one::Bool = false, @nospecialize(bound = nothing),
        @nospecialize(total_seed = nothing))
    # `one_loop` is the last positional argument and no keyword. The function that
    # holds this body takes the keywords first, and Julia records `@nospecialize`
    # for its first 32 arguments only: one more keyword would move `total_lhs`
    # past them, and Julia would compile the body again for each type of it.
    # One cell (`cell`, or a domain of one cell by construction, `one`): a
    # shared branch is decided at that cell, where its body runs.
    one |= cell !== nothing
    unswitch &= !one
    # A branch the cell's operand types decide is its taken arm. With `types`,
    # the caller already tabled this kernel's operations.
    if types === nothing
        selected = _plate_type_selected_kernel(inner_kernel, atomic, callvalues)
        selected === nothing || (inner_kernel = selected)
    end
    inner = getfield(inner_kernel, :plan)::Plan
    if unswitch
        branch = _plate_shared_branch(inner_kernel, atomic, callargs, callvalues,
            readonly_slices; contract_types)
        branch === nothing || return _lower_plate_shared_branch_native!(
            body, runtime_ops, runtime_recipes, inner_kernel, branch, atomic,
            callargs, callvalues, raw_arguments, prepared_arguments, marker,
            output_axes, pointwise_lhs, total_lhs; recycled, input_type_hints,
            contract_types, element_type, into, nonempty, total_fold, bound,
            total_seed, program, deferred, one_loop)
    end
    plate_eltype = gensym(:plate_eltype)
    index = gensym(:plate_index)
    previous = gensym(:plate_previous)
    first_coordinate = gensym(:plate_first)
    root_positions = Dict(
        canon_id(inner.graph, input.id) => position
        for (position, input) in enumerate(inner.have)
    )
    root_ids = Set(keys(root_positions))
    dependencies = _plate_dependencies(inner, root_ids).values
    # `bound`: the plate invariants an enclosing shared-branch decision already
    # holds in locals (`_plate_shared_invariants`). The cells read them there.
    locals = bound === nothing ? Dict{ValueId,Symbol}() : copy(bound)
    for recipe in inner.recipes, output in recipe.outputs
        cid = canon_id(inner.graph, output.id)
        get!(locals, cid) do
            gensym(Symbol(:plate_, output.name))
        end
    end
    # `types`: this kernel's operations are already in the table there.
    if types === nothing
        # A do-block here specializes its closure on the inner kernel, even
        # though this lowering does not specialize on it. Rebinding would then
        # compile another closure for a newly bound inner kernel.
        scheduled = get(task_local_storage(), _SCHEDULED_PREFIX_LOWERING, false)
        scheduled && task_local_storage(_SCHEDULED_PREFIX_LOWERING, false)
        try
            types = _plate_cell_types!(runtime_ops, runtime_recipes,
                inner_kernel, atomic, callargs, callvalues, raw_arguments,
                input_type_hints; contract_types,
                result_slot = _plate_stores_cells(pointwise_lhs, into, cells))
        finally
            scheduled && task_local_storage(_SCHEDULED_PREFIX_LOWERING, true)
        end
    end
    (; op_offset, scan_offsets, plate_type_exprs, nested, lane_arms, guard_condition) = types
    inferred_eltype = nested === nothing ?
        get(plate_type_exprs, canon_id(inner.graph, only(inner.want).id),
            GlobalRef(Core, :Any)) : nested.type
    inferred_eltype = only(_bind_native_type_exprs!(body, [inferred_eltype]))
    # A caller that already fixes the element type (`_declared_buffer_eltype`)
    # passes it as `element_type`: each cell then converts on store.
    push!(body.args, Expr(:(=), plate_eltype, element_type !== nothing ? element_type :
        Expr(:call, GlobalRef(@__MODULE__, :_plate_result_eltype),
             inferred_eltype, valtype(only(inner.want)))))
    if guard_condition !== nothing && cells &&
            get(task_local_storage(), _CELL_SLOTS, nothing) === nothing
        # Separate local bindings keep the two constant-sized variants
        # independent for the following source/factor passes.
        fast, fallback = Expr(:block), Expr(:block)
        # Value IDs differ across builds. Bind type queries in plan order,
        # so a dictionary's iteration order cannot change the compiled body.
        guard_ids = ValueId[canon_id(inner.graph, v.id) for v in inner.have]
        for recipe in inner.recipes
            append!(guard_ids, _operand_ids(inner.graph, recipe.outputs))
        end
        unique!(guard_ids)
        guard = _plate_runtime_guard(inner,
            _dict_from(Dict{ValueId,Any}, _zip(guard_ids,
                _bind_native_type_exprs!(body, Any[guard_condition[id] for id in guard_ids]))))
        # An invariant an enclosing decision holds (`bound`) is computed once,
        # ahead of both copies: each reads it under its own name.
        fastlocals = Dict(id => (bound !== nothing && haskey(bound, id) ? name :
                                 gensym(name)) for (id, name) in locals)
        # Each extracted program owns its deferred preparation. Reusing the
        # name in both arms makes extraction mistake the fallback's binding
        # for a value already computed by the mutually exclusive fast arm.
        prepared_renames = Dict{Symbol,Symbol}(
            statement.args[1] => gensym(statement.args[1])
            for statement in something(deferred, Any[])
            if program && Meta.isexpr(statement, :(=), 2) &&
               statement.args[1] in prepared_arguments)
        fast_prepared = Any[_substitute_symbols(arg, prepared_renames)
                            for arg in prepared_arguments]
        fast_deferred = deferred === nothing ? nothing :
            Any[_substitute_symbols(statement, prepared_renames) for statement in deferred]
        _lower_authored_plate_loop_native!(fast, inner, inner_kernel, atomic,
            callargs, callvalues, raw_arguments, fast_prepared, marker,
            output_axes, pointwise_lhs, total_lhs, recycled, nothing, into, cells,
            plate_eltype, gensym(:plate_index), gensym(:plate_previous),
            gensym(:plate_first), root_positions,
            dependencies, fastlocals, op_offset, scan_offsets, plate_type_exprs,
            lane_arms, one_loop; nonempty, total_fold, runtime_ops, runtime_recipes,
            program, deferred = fast_deferred,
            readonly_slices, batch = nothing, cell, one, bound, total_seed, contract_types,
            type_guarded = true)
        _lower_authored_plate_loop_native!(fallback, inner, inner_kernel, atomic,
            callargs, callvalues, raw_arguments, prepared_arguments, marker,
            output_axes, pointwise_lhs, total_lhs, recycled, nested, into, cells,
            plate_eltype, index, previous, first_coordinate, root_positions,
            dependencies, locals, op_offset, scan_offsets, plate_type_exprs,
            lane_arms, one_loop; nonempty, total_fold, runtime_ops, runtime_recipes, program,
            deferred, readonly_slices, batch = nothing, cell, one, bound, total_seed,
            contract_types)
        push!(body.args, Expr(:if, guard, fast, fallback))
        return body
    end
    _lower_authored_plate_loop_native!(body, inner, inner_kernel, atomic,
        callargs, callvalues, raw_arguments, prepared_arguments, marker,
        output_axes, pointwise_lhs, total_lhs, recycled, nested, into, cells,
        plate_eltype, index, previous, first_coordinate, root_positions,
        dependencies, locals, op_offset, scan_offsets, plate_type_exprs,
        lane_arms, one_loop; nonempty, total_fold, runtime_ops, runtime_recipes, program,
        deferred, readonly_slices,
        batch = one ? nothing : batch, cell, one,
        bound, total_seed, contract_types)
end

# The type of a shared value of a plate or a scan, in code: `Type{Float64}` for `Float64`, by
# which Julia types the cells and the steps that build an array of it.
_shared_type(arg, holds_type::Bool) =
    Expr(:call, holds_type ? GlobalRef(Core, :Typeof) : GlobalRef(Base, :typeof), arg)
_plate_shared_type(arg, value) = _shared_type(arg, valtype(value) <: Type)
_scan_shared_type(arg) = _shared_type(arg, arg isa Symbol && arg in get(task_local_storage(), _TYPE_NAMES, ()))
# Append a cell kernel's operations to the table and build the type expression
# of every cell value from the argument types.
Base.@nospecializeinfer function _plate_cell_types!(
        runtime_ops, runtime_recipes, @nospecialize(inner_kernel),
        @nospecialize(atomic), @nospecialize(callargs), @nospecialize(callvalues),
        raw_arguments, input_type_hints; result_slot::Bool = false,
        contract_types = nothing)
    inner = getfield(inner_kernel, :plan)::Plan
    op_offset = length(runtime_ops)
    append!(runtime_ops, _kernel_ops(inner_kernel))
    _append_items!(runtime_recipes, getfield(inner_kernel, :lowered_recipes))
    scan_offsets = _plate_scan_offsets!(runtime_ops, runtime_recipes, inner)
    lane_arms = _plate_lane_arm_slots!(runtime_ops, runtime_recipes, inner,
                                       atomic, callvalues; contract_types)
    # Bind the concrete pointwise element type by propagating inferred types
    # through the plate body's scalar recipe DAG. Each individual `__callables__`
    # recipe op is an ordinary callable (a `_KernelSourceOp`, not the opaque
    # nested `PreparedKernel`), so `_promote_op` over it const-folds inside
    # the generated function from the actual per-coordinate argument types Julia
    # infers here — the `Vector{Int}`-axis element / atomic scalar types — rather
    # than the plan-level `Any`. Seeding `promote_op` over the whole plate body
    # kernel instead does NOT fold (nested-RGF inference is opaque) and would
    # inject a runtime inference call. This is a compile-time expression, so it
    # also covers an empty axis with no representative element. A genuinely
    # uninferrable recipe yields `Any`: the pointwise buffer is a `Vector{Any}`
    # narrowed at runtime by `_narrow_plate_output`, and a total starts from its
    # first cell (`_plate_total_seed`).
    element_type = VERSION < v"1.14-" || input_type_hints === nothing ?
        GlobalRef(Base, :eltype) : GlobalRef(@__MODULE__, :_plate_element_type)
    plate_type_exprs = Dict{ValueId,Any}()
    actual_type_exprs = Dict{ValueId,Any}()
    for (position, input) in enumerate(inner.have)
        cid = canon_id(inner.graph, input.id)
        plate_type_exprs[cid] =
            (position in atomic || valtype(callvalues[position]) <: Number) ?
                _plate_shared_type(callargs[position], callvalues[position]) :
                Expr(:call, element_type, raw_arguments[position])
        actual_type_exprs[cid] = position in atomic || raw_arguments[position] === nothing ?
            _plate_shared_type(callargs[position], callvalues[position]) :
            # Rows the compiler keeps unevaluated have the type of the array
            # they stand for: each of their reads returns its element type.
            Expr(:call, GlobalRef(@__MODULE__, :_plate_guard_argument_type),
                Expr(:call, GlobalRef(@__MODULE__, :_cell_array_authored_type),
                    Expr(:call, GlobalRef(Core, :typeof), raw_arguments[position])))
        if input_type_hints !== nothing
            hint = Expr(:call, GlobalRef(@__MODULE__, :_plate_argument_type),
                        input_type_hints[position], position in atomic)
            plate_type_exprs[cid] = Expr(:call,
                GlobalRef(@__MODULE__, :_plate_coordinate_type),
                plate_type_exprs[cid], hint)
        end
    end
    # Invocation guards retain the graph emitter's dependency schedule.
    # Typed locals alone use the ordinary dimensional plate schedule below,
    # with declarations inside its execution scope.
    arguments = contract_types === nothing ? nothing :
        Any[_plate_contract_argument_type(T, i in atomic) for (i, T) in enumerate(contract_types)]
    guard_arguments = contract_types === nothing ? nothing :
        Any[_plate_contract_argument_type(T, i in atomic; elide_read = true)
            for (i, T) in enumerate(contract_types)]
    nested = (!_plate_guards_proven(inner, guard_arguments) ||
              any(r -> r.op isa _AuthoredPlateOp, inner.recipes)) ?
        _plate_nested_native!(runtime_ops, runtime_recipes, inner_kernel,
            Any[plate_type_exprs[canon_id(inner.graph, v.id)] for v in inner.have],
            atomic, callvalues; result_slot, arguments) :
        nothing
    runtime_guard = nested !== nothing && !isempty(inner.checks) &&
        _plate_guards_ordered(inner) && !_owns_array_regions(inner) &&
        !any(r -> r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp}, inner.recipes)
    for (recipe_index, recipe) in enumerate(inner.recipes)
        input_type_exprs = Any[
            get(plate_type_exprs, canon_id(inner.graph, input.id),
                GlobalRef(Core, :Any)) for input in recipe.inputs]
        output_cid = canon_id(inner.graph, only(recipe.outputs).id)
        scan_type = nothing
        if recipe.op isa _AuthoredScanOp
            # Never query the scan operation itself: it carries the step's
            # whole PreparedKernel (`_scan_type_slots!`).
            slots = scan_offsets[recipe_index]
            element = _scan_has_history(recipe.op) ? nothing :
                _authored_scan_step_output_type(recipe.op.kernel,
                    _scan_step_input_types(recipe.op, input_type_exprs),
                    slots.offset; slots.type_offset)
            if _scan_has_history(recipe.op) || element !== nothing
                scan_type = _scan_result_type_expr(recipe.op, input_type_exprs, element)
            end
        end
        inferred = scan_type === nothing ?
            _slot_type_expr(recipe, op_offset + recipe_index, input_type_exprs) : scan_type
        plate_type_exprs[output_cid] = _declared_body_type(true, recipe,
            only(recipe.outputs), inferred)
        if runtime_guard
            actual_inputs = Any[get(actual_type_exprs, canon_id(inner.graph, v.id), Any)
                                for v in recipe.inputs]
            actual_type_exprs[output_cid] = _declared_body_type(true, recipe,
                only(recipe.outputs), _slot_type_expr(recipe, op_offset + recipe_index,
                                                      actual_inputs))
        end
    end
    guard_condition = runtime_guard ? actual_type_exprs : nothing
    (; op_offset, scan_offsets, plate_type_exprs, nested, lane_arms, guard_condition)
end

# Whether `ex` calls the inlined scalar exponential (`_native_exp` of a float),
# and the same statements with those calls made out of line.
_plate_inline_exp_callee(callee) =
    callee === _native_exp || callee === _native_scalar_exp ||
    callee isa GlobalRef && callee.mod === (@__MODULE__) &&
    (callee.name === :_native_exp || callee.name === :_native_scalar_exp)
_plate_holds_inline_exp(ex) = ex isa Expr &&
    (ex.head === :call && !isempty(ex.args) && _plate_inline_exp_callee(ex.args[1]) ||
     any(_plate_holds_inline_exp, ex.args))
function _plate_invariant_exp_calls!(ex)
    ex isa Expr || return ex
    ex.head === :call && !isempty(ex.args) && _plate_inline_exp_callee(ex.args[1]) &&
        (ex.args[1] = GlobalRef(@__MODULE__, :_plate_invariant_exp))
    foreach(_plate_invariant_exp_calls!, ex.args)
    ex
end

# A scalar recipe can contain several sums, e.g. g(sum(z) + sum(f) + sum(h)).
# Plan each read independently, before the direct and broadcast-indexed loops
# are copied. The source form uses fresh argument names so the call site can
# bind a computed argument once and leave an existing local visible to the
# cell-array pass. Each sum has its own typed scratch, never a row-sized table.
function _plate_has_sum(ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    ex.head === :call && length(ex.args) in (2, 3) &&
        _kernel_split_callee_name(first(ex.args)) === :sum && return true
    _any_of(_plate_has_sum, ex.args)
end
_plate_sum_candidate(r) = !r.effectful && length(r.outputs) == 1 &&
    (r.op === sum && length(r.inputs) == 1 ||
     r.op isa _KernelSourceOp && (_plate_has_sum(r.source) || _has_owned_copy(r.source)))

Base.@nospecializeinfer function _plate_sum_lanes!(
        inner::Plan, groups, @nospecialize(atomic), @nospecialize(callvalues))
    outer = get(task_local_storage(), _PLATE_LANES, nothing)
    outer === nothing && return nothing
    forms = Dict{Int,Tuple{Vector{Symbol},Expr}}()
    lanes = nothing
    for (_, indices) in groups, i in indices
        r = inner.recipes[i]
        _plate_sum_candidate(r) || continue
        if lanes === nothing
            inputs = Any[_plate_cell_value_type(_plate_lane_type(outer, v), j in atomic)
                         for (j, v) in enumerate(callvalues)]
            lanes = _PlateLanes(outer, inner, _nonalloc_value_types(inner, inputs))
        end
        params = Symbol[gensym(:sum_argument) for _ in r.inputs]
        source = _plate_sum_source!(lanes, inner, r, params)
        source === nothing || (forms[i] = (params, source))
    end
    isempty(forms) ? nothing : forms
end

# Both the scheduled cell and a whole embedded cell (e.g. the fallback
# retaining argument checks) read the same positional Base.sum forms.
function _plate_sum_source!(lanes, p::Plan, r::Recipe, params)
    source = r.op === sum ? Expr(:call, GlobalRef(Base, :sum), only(params)) :
        _cell_array_source(r, params)
    source isa Expr || return nothing
    # Embedded cells pass local names in _input_list's Vector{Any}. Keep
    # the Symbol keys visible to inference in the operand lookup below.
    inputs = _symbol_dict(Value, _zip(params, r.inputs))
    lowered = _index_run_replace(source) do call
        _is_owned_copy(call) && return _plate_owned_copy!(lanes, p, r, inputs, call)
        Meta.isexpr(call, :call) && length(call.args) in (2, 3) &&
            _cell_array_function(first(call.args)) === sum || return call
        operand = last(call.args)
        if _cell_materialize(operand)
            # `sum(dots)` or `sum(f, dots)`. The slot holds the entries, whose type
            # `f` can change; the call checks their actual type.
            _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), call.args) && return call
            T = length(call.args) == 2 ?
                get(lanes.types, canon_id(p.graph, only(r.outputs).id), Any) :
                _plate_dots_eltype(lanes, p, inputs, operand)
            T in (Float32, Float64) && _plate_sum_takes_view(lanes, p, inputs, call, T) || return call
            helper = :_plate_broadcast_sum
            args = (call.args[1:end-1]..., operand.args[2])
        else
            # Only a vector computed in this cell. A nested plate already
            # stores its output in its own lane or streams it into the sum.
            # Julia 1.10 can lose the Symbol refinement between a membership
            # check and a later inputs[operand]. Look up the input once.
            input = _symbol_get(inputs, operand, nothing)
            input === nothing && return call
            any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), call.args) && return call
            id = canon_id(p.graph, input.id)
            producer = get(p.producer, id, nothing)
            (producer === nothing || producer.op isa _AuthoredPlateOp) && return call
            V = get(lanes.types, id, Any)
            V === Vector{Float32} || V === Vector{Float64} || return call
            T = eltype(V)
            _plate_sum_takes_view(lanes, p, inputs, call, T) || return call
            helper = :_plate_vector_sum
            args = call.args
        end
        slot = gensym(:plate_sum)
        push!(lanes.lanes, slot => Vector{T})
        Expr(:call, GlobalRef(@__MODULE__, helper), slot, args...)
    end
    lowered === source ? nothing : lowered
end

# Whether `sum(y)` or `sum(f, y)`, where `y` may be a dotted expression, picks the
# same methods for a view of a kept array as for the `Vector{T}` of the authored
# line. An author's own `sum` or `mapreduce` for their function and a `Vector` does
# not take a view. Such a sum stays as it is written, and its cell makes the vector.
#
# The array cannot get each cell's length instead (`resize!`): Enzyme repeats every
# change of length on the shadow and takes it back in the reverse pass, so after one
# gradient the array and its shadow differ in length (`_unresized` keeps other
# buffers from it).
Base.@nospecializeinfer function _plate_sum_takes_view(lanes, p::Plan, inputs, call::Expr, @nospecialize(T))
    F = typeof(identity)
    if length(call.args) == 3
        F = _plate_sum_type(lanes, p, inputs, call.args[2])
        F isa Type && (isconcretetype(F) || _type_value(F) !== nothing) || return false
    end
    V, W = Vector{T}, SubArray{T,1,Vector{T},Tuple{UnitRange{Int}},true}
    picked(types...) = Base._which(Tuple{types...}; raise = false)
    same(types...) = (a = picked(types..., V); b = picked(types..., W);
                      a !== nothing && b !== nothing && a.method === b.method)
    (length(call.args) == 3 ? same(typeof(sum), F) : same(typeof(sum))) &&
        same(typeof(mapreduce), F, typeof(Base.add_sum))
end
# The type of an operand of a sum over the cell's own names, each `Module.name` in
# it read as a `GlobalRef`.
Base.@nospecializeinfer _plate_sum_type(lanes, p::Plan, inputs, @nospecialize(ex)) = _nonalloc_expr_type(
    _symbol_dict(Any, (name => get(lanes.types, canon_id(p.graph, v.id), Any) for (name, v) in inputs)),
    _plate_sum_function(ex))
_plate_sum_function(x) = x
function _plate_sum_function(x::Expr)
    if Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        owner = x.args[1] isa Module ? x.args[1] : _cell_array_function(x.args[1])
        owner isa Module && return GlobalRef(owner, x.args[2].value)
    end
    Expr(x.head, (_plate_sum_function(a) for a in x.args)...)
end

# The element type of a dotted vector over the cell's own names, `Any` where
# the names' types do not tell it.
Base.@nospecializeinfer function _plate_dots_eltype(lanes, p::Plan, inputs, @nospecialize(dots))
    V = _plate_sum_type(lanes, p, inputs, dots)
    V isa DataType && V <: Vector && isconcretetype(V) ? eltype(V) : Any
end

# The copy a call in the cell writes into (`_owned_copy`), in a slot the cells
# share: each cell fills it again. Only where the value of the recipe holds no
# array, which could be the slot's own and outlive the cell.
function _plate_owned_copy!(lanes, p::Plan, r::Recipe, inputs, call::Expr)
    input = _symbol_get(inputs, call.args[2], nothing)
    input === nothing && return call
    _holds_no_array(get(lanes.types, canon_id(p.graph, only(r.outputs).id), Any)) || return call
    V = get(lanes.types, canon_id(p.graph, input.id), Any)
    V isa Type && isconcretetype(V) && V <: AbstractArray{<:Number} && !isbitstype(V) || return call
    A = V <: Array ? V : _compact_view(V) ? V.parameters[3] : return call
    slot = gensym(:owned_copy)
    push!(lanes.lanes, slot => A)
    Expr(:call, GlobalRef(@__MODULE__, :_lane_owned_copy), slot, call.args[2])
end
@inline _lane_owned_copy(slot, x) = _owned_copy(x)
@inline function _lane_owned_copy(slot::Base.RefValue{Union{Nothing,A}}, x::A) where {A<:Array}
    buffer = slot[]
    buffer === nothing || size(buffer) != size(x) ? _lane_keep!(slot, copy(x)) : copyto!(buffer, x)
end
@inline function _lane_owned_copy(slot::Base.RefValue{Union{Nothing,A}},
                                  x::SubArray{T,N,A}) where {T,N,A<:Array}
    buffer, dims = slot[], map(length, parentindices(x))
    entries = buffer === nothing || size(buffer) != dims ? _lane_keep!(slot, A(undef, dims)) : buffer
    copyto!(_view_like(x, entries), x)
end

# The recipes of a plate cell over shared values alone that the cells as
# written compute at their first cell, in plan order, and not above their loop:
# one that may throw or have an effect behind a statement of the cell that may
# too (`_split_plate_invariants`' `late_shared`). Above the loop it would run
# ahead of that statement of the first cell, or raise before it. Positions in
# `inner.recipes`.
Base.@nospecializeinfer function _plate_late_invariants(
        inner::Plan, @nospecialize(atomic), @nospecialize(callvalues), contract_types)
    split = _plate_late_split(inner, atomic, callvalues, contract_types)
    split === nothing ? Set{Int}() : split.late_shared
end

# The split `_plate_late_invariants` reads, with `late_prologue`. `type_guarded`:
# the cells run only where `_plate_runtime_guard` holds, so an argument of
# unknown type has one of the types that guard admits (`_plate_guarded_types`).
# The split they give is read only where all of them give the same one.
Base.@nospecializeinfer function _plate_late_split(
        inner::Plan, @nospecialize(atomic), @nospecialize(callvalues), contract_types;
        type_guarded::Bool = false)
    # Lists: a generator here captures tuples whose types name every argument.
    contracts, shared = Any[], Any[]
    for pos in 1:length(callvalues)::Int
        push!(contracts, _plate_contract_argument_type(
            _plate_split_argument_type(contract_types, callvalues, pos), pos in atomic))
        push!(shared, _plate_shared_argument(pos, atomic, callvalues) ? last(contracts) : nothing)
    end
    all_types, shared_types = Tuple(contracts), Tuple(shared)
    split(types) = _split_plate_invariants(inner, shared_types; all_types = types,
                                           require_concrete = false)
    type_guarded || return split(all_types)
    admitted = _plate_guarded_types(inner)
    # A loop, not `map` over a tuple of unknown length, which widens its result
    # with `similar` (construction_iteration.jl).
    choices = Vector{Any}[]
    for (v, T) in _zip(inner.have, all_types)
        push!(choices, T isa Type && isconcretetype(T) ? Any[T] :
            Any[get(admitted, canon_id(inner.graph, v.id), Any[T])...])
    end
    # One split per combination: two types for each of up to four arguments.
    _combinations_within(choices, 16) || return split(all_types)
    splits = Any[]
    for types in _combinations(choices)
        push!(splits, split(Tuple(types)))
    end
    answer(s) = s === nothing ? nothing : (s.late_shared, s.late_prologue)
    allequal(Iterators.map(answer, splits)) ? first(splits) : split(all_types)
end

# The type `_plate_late_split` reads for argument `pos`: its declaration-only
# contract type, unless the plan's type of the value is a concrete subtype of
# it. An RKPPL group effect `z::AbstractVector{Float64}` gathered as `z[group]`
# has the contract type `SubArray` and the plan type of the view the program
# computes. With the contract type alone, a cell reading it is not proven to
# return, and work shared by every cell stays at the first cell. The plan type
# is the evidence a plate with no contract types reads already, and a run the
# split moves above the loop past the cell's own work is guarded for the types
# Julia compiles the plate with (`_plate_hoist_guard_call`).
Base.@nospecializeinfer function _plate_split_argument_type(
        contract_types, @nospecialize(callvalues), pos::Int)
    V = valtype(_plate_argument(callvalues, pos))
    contract_types !== nothing && pos <= length(contract_types) || return V
    C = contract_types[pos]
    C === Any && return V
    C isa Type && !isconcretetype(C) && isconcretetype(V) && V <: C ? V : C
end

# Base.@simd checks the entire syntax tree, including inner loops and quotes.
# A break or continue there needs the ordinary outer cell loop.
_plate_has_loop_control(ex) = ex isa Expr &&
    (ex.head === :break || ex.head === :continue || _any_of(_plate_has_loop_control, ex.args))
_plate_has_loop_control(ex::QuoteNode) = _plate_has_loop_control(ex.value)

# Julia records `@nospecialize` for the first 32 arguments of a method only,
# and the method that holds this body takes the 14 keyword values first. The
# marks therefore end at `plate_eltype`. `nested`, a table or `nothing`, is the
# one argument past that point whose type varies, so it comes before it; each
# argument after `plate_eltype` has one type.
Base.@nospecializeinfer function _lower_authored_plate_loop_native!(
        body::Expr, inner::Plan, @nospecialize(inner_kernel), @nospecialize(atomic),
        @nospecialize(callargs), @nospecialize(callvalues), @nospecialize(raw_arguments),
        @nospecialize(prepared_arguments), @nospecialize(marker), @nospecialize(output_axes),
        @nospecialize(pointwise_lhs), @nospecialize(total_lhs), @nospecialize(recycled),
        @nospecialize(nested), into::Bool, cells::Bool, @nospecialize(plate_eltype),
        index, previous, first_coordinate, root_positions, dependencies, locals,
        op_offset, scan_offsets, plate_type_exprs, lane_arms, one_loop::Bool;
        nonempty::Bool = false, @nospecialize(total_fold = sum),
        @nospecialize(runtime_ops), @nospecialize(runtime_recipes), program::Bool = false,
        @nospecialize(deferred::Union{Nothing,Vector{Any}} = nothing),
        @nospecialize(readonly_slices = Set{Int}()), @nospecialize(batch = nothing),
        @nospecialize(cell = nothing), one::Bool = false,
        @nospecialize(bound = nothing), @nospecialize(total_seed = nothing),
        @nospecialize(contract_types = nothing),
        type_guarded::Bool = false)
    # `one_loop` is positional for the reason given at
    # `_lower_authored_plate_cells_native!`: as a keyword it moved `plate_eltype`
    # past the 32 arguments Julia records `@nospecialize` for.
    late_split = nested === nothing ?
        _plate_late_split(inner, atomic, callvalues, contract_types; type_guarded) : nothing
    late_shared = late_split === nothing ? Set{Int}() : late_split.late_shared
    groups = nested === nothing ? _authored_plate_recipe_groups(
        inner, dependencies, root_positions, atomic, callvalues; late_shared) :
        [(Set{ValueId}(), nested.invariants)]
    is_late_group(roots, indices) = isempty(roots) && !isempty(indices) &&
        first(indices) in late_shared
    slices = _plate_scan_slice_pairs(inner, groups, lane_arms, roots ->
        !isempty(roots) && _authored_plate_unconditional_group(
            roots, root_positions, atomic, callvalues))
    sliced_scans = Set(first(pair) for pair in values(slices))
    # A plate that stores its cells with tables (`_plate_stores_cells`) keeps,
    # per cell, the buffers its stored result holds (below). Only values
    # computed at every cell take part: `every_cell` maps each to the condition
    # under which it is, `true` for an unconditional group, and for a scheduled
    # group the test that its roots are one-dimensional domains at run time
    # (`_authored_plate_runtime_unconditional`, a constant of the compiled
    # body; otherwise the group's value serves several cells). A plate
    # invariant is computed once for all cells.
    tables = get(task_local_storage(), _CELL_TABLES, nothing)
    stores_cells = _plate_stores_cells(pointwise_lhs, into, cells)
    every_cell = Dict{Int,Any}()
    for (roots, indices) in groups
        isempty(roots) && continue
        condition = _authored_plate_unconditional_group(
            roots, root_positions, atomic, callvalues) ||
            _authored_plate_runtime_unconditional(callargs, roots, root_positions, atomic)
        condition === false && continue
        for i in indices
            every_cell[i] = condition
        end
    end
    # Within a lowering that collects cell slots (a position residual), each
    # destination-form value these recipes produce keeps a lane slot across
    # cells, as a nested-bearing cell's own values do (`_plate_nested_native!`).
    # The cell's result is stored by reference, so it keeps one only where a
    # per-cell table keeps its buffer for that cell.
    cell_slots = get(task_local_storage(), _CELL_SLOTS, nothing)
    reduction = cells && nested === nothing && isempty(late_shared) && !_authored_cell_contract(inner) &&
            (total_lhs === nothing || total_fold === sum) ? _plate_reduction_plan(
        inner, inner_kernel, dependencies, root_positions, atomic, callvalues,
        pointwise_lhs) : nothing
    # Cells on several threads would share a plate lane (`_PLATE_LANES`), which
    # one kernel owns for one call at a time.
    parallel_cells = get(task_local_storage(), _SCHEDULED_PREFIX_LOWERING, false) &&
        reduction === nothing && cells && pointwise_lhs !== nothing &&
        total_lhs === nothing && cell_slots === nothing && !into && recycled === nothing &&
        get(task_local_storage(), _PLATE_LANES, nothing) === nothing
    slotted = Pair{Int,Symbol}[]
    # The arguments each shared call borrows (shared_cell_calls.jl), by recipe id.
    borrowed_inputs = Dict{Int,Vector{Bool}}()
    if cell_slots !== nothing
        emitted = Set{Int}()
        for (_, indices) in groups, i in indices
            push!(emitted, i)
        end
        nested === nothing || union!(emitted, (i for (i, late) in nested.head
            if late && !_any_of(region -> i in region.indices, nested.regions)))
        excluded = Set(canon_id(inner.graph, v.id) for v in inner.have)
        # What a shared call keeps stays in its table for the whole plate, so
        # it keeps its own allocation (`_shared_keyed_values`). What it
        # borrows may keep a slot, and the call then keys an owned copy of it.
        keyed = _shared_keyed_values(inner; borrow = true)
        union!(excluded, keyed)
        for r in inner.recipes
            r.op isa _SharedCall || continue
            borrowed = _shared_borrowed_inputs(inner, r, keyed)
            borrowed === nothing || (borrowed_inputs[r.id] = borrowed)
        end
        result_ids = Set(canon_id(inner.graph, v.id) for v in inner.want)
        for i in _lane_slot_recipes(inner, excluded)
            i in emitted && !haskey(lane_arms, i) && !(i in sliced_scans) &&
                !haskey(slices, i) || continue
            canon_id(inner.graph, only(inner.recipes[i].outputs).id) in result_ids &&
                !(stores_cells && haskey(every_cell, i)) && continue
            push!(slotted, i => gensym(Symbol(only(inner.recipes[i].outputs).name,
                                              :_cell_slot)))
        end
        append!(cell_slots, (last(pair) for pair in slotted))
    end
    # A sum's private scratch cannot escape into a cell result, so it needs
    # neither a release nor a table entry. Both indexing paths share it.
    sum_forms = cell_slots === nothing && nested === nothing ?
        _plate_sum_lanes!(inner, groups, atomic, callvalues) : nothing
    sum_form(i) = sum_forms === nothing ? nothing : get(sum_forms, i, nothing)
    slot_of(i) = (k = findfirst(pair -> first(pair) == i, slotted);
                  k === nothing ? nothing : last(slotted[k]))
    # A scan read only through one slice is emitted where that slice is read
    # (`_lower_authored_scan_slice_native!`).
    # Julia parametrizes a closure's type by its captured values' types: with
    # the plate's own kernel, argument and schedule types captured directly,
    # every plate had its own `lower_recipe!` type and compiled body (256
    # instances, 5.5 s of the atlas `problem` stage). Captured through
    # `Ref{Any}` cells, one closure type serves every plate.
    captured = Ref{Any}((; inner_kernel, atomic, callargs, callvalues,
                           prepared_arguments, slices, sliced_scans, scan_offsets,
                           readonly_slices))
    # Each call that cells with equal arguments share (shared_cell_calls.jl)
    # keeps its table in a local the cell loop carries: `nothing` until the
    # first cell that keys it, one table per evaluation of this plate. The
    # tables start the plate's own execution (below), so an extracted plate
    # program binds them itself rather than receiving and returning them: a
    # returned `Union{Nothing,_SharedTable}` made the program's result tuple
    # abstract (snag native-schedulin-e0fbbc74).
    shares = Dict{Int,Symbol}()
    share_tables = Expr[]
    for recipe in inner.recipes
        recipe.op isa _SharedCall || continue
        shares[recipe.id] = gensym(:shared_call_table)
        push!(share_tables, Expr(:(=), shares[recipe.id], parallel_cells ?
            Expr(:call, GlobalRef(@__MODULE__, :_ConcurrentSharedTable)) : nothing))
    end
    if nested !== nothing
        for id in nested.shares
            haskey(shares, id) && continue
            shares[id] = gensym(:shared_call_table)
            push!(share_tables, Expr(:(=), shares[id], parallel_cells ?
                Expr(:call, GlobalRef(@__MODULE__, :_ConcurrentSharedTable)) : nothing))
        end
    end
    cells || append!(body.args, share_tables)
    # What the plate computes once for several cells, a later cell reads after other
    # calls: it is kept as a copy where one of those may write over it (`_kept_form`).
    reused = _reused_recipes(inner, _given_types(callvalues, atomic))
    function lower_kept!(block, recipe_index, args, out, operation, looped)
        written = length(block.args)
        lower_recipe!(block, recipe_index, args, out, operation, looped)
        _keep_last!(block, written, get(reused, recipe_index, false), args, out)
    end
    function lower_recipe!(block, recipe_index, args, out, operation, looped)
        # `getfield`, not `.`: the cell is `Any`, and a property read would
        # compile once per plate's record type.
        c = captured[]
        recipe_index in getfield(c, :sliced_scans) && return block
        haskey(getfield(c, :slices), recipe_index) || return _lower_plate_recipe_native!(
            block, inner.recipes[recipe_index], args, out, operation,
            get(getfield(c, :scan_offsets), recipe_index, nothing); recycled = slot_of(recipe_index),
            sum_form = sum_form(recipe_index),
            slot_inlines = _inline_sources_enabled(),
            shared = looped ? get(shares, inner.recipes[recipe_index].id, nothing) : nothing,
            borrowed = get(borrowed_inputs, inner.recipes[recipe_index].id, nothing),
            readonly_slice = inner.recipes[recipe_index].id in getfield(c, :readonly_slices))
        scan_index, demand = getfield(c, :slices)[recipe_index]
        scan_recipe = inner.recipes[scan_index]
        scan_args = Any[_authored_plate_scalar_ref(
            inner, locals, getfield(c, :callargs), getfield(c, :callvalues),
            getfield(c, :prepared_arguments), getfield(c, :atomic),
            input, index, looped) for input in scan_recipe.inputs]
        slots = getfield(c, :scan_offsets)[scan_index]
        _lower_authored_scan_slice_native!(block, scan_recipe.op, scan_args,
            slots.offset, demand, args, out, operation; slots.type_offset, given = scan_recipe.inputs)
    end
    # The first cell up to its late invariants, ahead of the cell loop
    # (`late_prologue`): the late invariants are then computed above the loop,
    # after the first cell's statements ahead of them, which raise first as
    # written, and the loop carries no first-cell guard. A lane branch there
    # is called as its recipe, which evaluates the arm its condition takes, as
    # the invariants call one; the loop keeps it inlined. A cell whose
    # statements ahead of them are not all unconditional recipes, or that
    # keeps a lane slot, a scan slice or a shared call there, keeps the
    # guard.
    last_late = findlast(((roots, indices),) -> is_late_group(roots, indices), groups)
    prologue = last_late !== nothing && late_split.late_prologue && cells && !one &&
        !parallel_cells && cell_slots === nothing && !stores_cells &&
        _all_of(groups[1:last_late]) do (roots, indices)
            (isempty(roots) || _authored_plate_unconditional_group(
                roots, root_positions, atomic, callvalues)) &&
            _all_of(indices) do i
                op = inner.recipes[i].op
                !haskey(slices, i) && !(i in sliced_scans) &&
                    slot_of(i) === nothing && sum_form(i) === nothing &&
                    !(op isa _SharedCall) && !(op isa _AuthoredScanOp)
            end
        end
    looped_late(roots, indices) = !prologue && is_late_group(roots, indices)
    has_scheduled_groups = _any_of(groups) do (roots, indices)
        looped_late(roots, indices) ||
            (!isempty(roots) && !_authored_plate_unconditional_group(
                roots, root_positions, atomic, callvalues))
    end

    # Every cell recipe is emitted once. A group without dynamic roots is a
    # plate invariant, computed above the loop only when it has cells, except
    # when `_split_plate_invariants` marks it `late_shared` (may throw after a
    # potentially-throwing or effectful per-row prefix), in which case it stays
    # in plan order inside the loop under `if first_coordinate`.
    # Recipes with the same
    # dynamic root set share one scheduling guard inside the loop
    # (`_authored_plate_schedule`), which preserves partial-dimension invariant
    # caching; their outputs are declared here, so a value computed at one
    # coordinate is still bound at the next. Common vector-plate groups are
    # known to be safe to recompute at every coordinate and need no guard in
    # either the primal or differentiated native kernel.
    invariants = Expr(:block)
    # Ahead of each run of invariants above the loop past the cell's own work,
    # a guard keeps the first cell's order for the methods Julia compiles the
    # plate with (`_plate_hoist_guard_call`). A cell lowered here has its input
    # checks proven, statically (`_plate_guards_proven`) or by the type guard
    # of this copy, so they cannot fail at the first cell ahead of that work;
    # an embedded cell (`nested`) is guarded only where it has none.
    above = Set{Int}(i for (roots, indices) in groups
                     if isempty(roots) && !is_late_group(roots, indices) for i in indices)
    guarded = cells && (nested === nothing || isempty(inner.checks))
    for (roots, recipe_indices) in groups
        late = is_late_group(roots, recipe_indices)
        !late && _authored_plate_unconditional_group(
            roots, root_positions, atomic, callvalues) && continue
        for recipe_index in recipe_indices
            recipe = inner.recipes[recipe_index]
            length(recipe.outputs) == 1 || throw(ArgumentError(
                "an authored plate currently requires single-output scalar recipes"))
            output = only(recipe.outputs)
            out = locals[canon_id(inner.graph, output.id)]
            if !isempty(roots) || late
                _assigned_type(output) === Any && push!(body.args, Expr(:local, out))
                continue
            end
            if guarded && !(recipe_index - 1 in above)
                run, next = Int[], recipe_index
                while next in above
                    bound !== nothing && haskey(bound,
                        canon_id(inner.graph, only(inner.recipes[next].outputs).id)) ||
                        push!(run, next)
                    next += 1
                end
                prefix = Int[i for i in 1:recipe_index-1 if !(i in above)]
                if !isempty(run) && !isempty(prefix) && _all_of(prefix) do i
                            !haskey(slices, i) && _plate_guard_prefix_recipe(inner.recipes[i])
                        end
                    guard = _plate_hoist_guard_call(inner, run, prefix, locals, op_offset,
                        callargs, callvalues, prepared_arguments, atomic, output_axes;
                        deferred, raw_arguments)
                    guard === nothing || push!(invariants.args, guard)
                end
            end
            # An enclosing decision computed this invariant (`bound`).
            bound !== nothing && haskey(bound, canon_id(inner.graph, output.id)) &&
                continue
            args = Any[_authored_plate_scalar_ref(
                inner, locals, callargs, callvalues, prepared_arguments, atomic,
                input, index, false) for input in recipe.inputs]
            lower_kept!(invariants, recipe_index, args, out,
                Expr(:ref, _CALLABLES_ARG, op_offset + recipe_index), false)
        end
    end
    # What runs ahead of the cells after the invariants, with whether it is
    # shared work: the first cell up to its late invariants, or a nested cell's
    # (`_nested_plate_invariants`).
    head = nested !== nothing ? nested.head : !prologue ? Tuple{Int,Bool}[] :
        Tuple{Int,Bool}[(i, is_late_group(roots, indices))
                        for (roots, indices) in groups[1:last_late]
                        if !isempty(roots) || is_late_group(roots, indices) for i in indices]
    # The first cell's own values take names of their own there. The stable
    # rewrites (`stable_rewrites.jl`) read through a name only where it is
    # assigned once; sharing the loop's names, the statements ahead of the
    # cells would stay as written while the loop's are rewritten, and could
    # raise where no cell does.
    first_cell = gensym(:plate_head_cell)
    head_locals = copy(locals)
    checks = nested === nothing ? InputCheck[] : nested.checks
    if !isempty(checks) || !_all_of(last, head)
        # Ahead of the invariants too, which the checks precede in the cell.
        entry = Any[:($first_cell = $(GlobalRef(Base, :first))(
            $(GlobalRef(Base, :CartesianIndices))($output_axes)))]
        for check in checks
            push!(entry, _input_check_call(check, (a isa Value ?
                _authored_plate_scalar_ref(inner, locals, callargs, callvalues,
                    prepared_arguments, atomic, a, first_cell, true) : a for a in check.args)...))
        end
        prepend!(invariants.args, entry)
        head_declared = Set{Symbol}()
        for (recipe_index, late) in head
            late && continue
            output = only(inner.recipes[recipe_index].outputs)
            name = gensym(Symbol(:plate_head_, output.name))
            head_locals[canon_id(inner.graph, output.id)] = name
            _declare_typed_output!(invariants, output, name, head_declared)
        end
    end
    lower_head!(block, recipe_index, late) = begin
        recipe = inner.recipes[recipe_index]
        args = Any[_authored_plate_scalar_ref(
            inner, head_locals, callargs, callvalues, prepared_arguments, atomic,
            input, first_cell, !late) for input in recipe.inputs]
        (late ? lower_kept! : lower_recipe!)(block, recipe_index, args,
            head_locals[canon_id(inner.graph, only(recipe.outputs).id)],
            Expr(:ref, _CALLABLES_ARG, op_offset + recipe_index), !late)
    end
    # A run of shared work that holds a plate or scan: its own program, whose
    # results the cells read as they read the other shared values.
    lower_region!(block, region) = begin
        args = Any[_authored_plate_scalar_ref(
            inner, head_locals, callargs, callvalues, prepared_arguments, atomic,
            input, first_cell, false) for input in region.inputs]
        result = gensym(:plate_shared_region)
        append!(block.args, _embedded_statements(region.ast,
            [args; region.slot_arguments], result, region.offset; region.kept))
        for (k, output) in enumerate(region.outputs)
            id = canon_id(inner.graph, output.id)
            bound !== nothing && haskey(bound, id) && continue
            push!(block.args, Expr(:(=), head_locals[id],
                length(region.outputs) == 1 ? result : Expr(:ref, result, k)))
        end
    end
    # The loop computes the first cell's statements again, so they run here
    # only while they are free of effects. The split proved that for the
    # methods defined when it lowered the plate; `_plate_first_cell_ahead`
    # asks Julia again for those it compiles the plate with. Where they have an
    # effect by then, it guards the shared work as moved invariants are
    # (`_plate_hoist_guard_call`): it runs them only once that work has raised.
    ahead = Int[]
    repeatable = nothing
    position = 1
    while position <= length(head)
        stop = something(findnext(last, head, position), length(head) + 1)
        own = Int[first(head[k]) for k in position:stop-1]
        position = something(findnext(!last, head, stop), length(head) + 1)
        region = nested === nothing || stop > length(head) ? nothing :
            findfirst(q -> first(head[stop]) in q.indices, nested.regions)
        run = Int[first(head[k]) for k in stop:position-1
                  if bound === nothing || !haskey(bound,
                      canon_id(inner.graph, only(inner.recipes[first(head[k])].outputs).id))]
        if !isempty(own)
            append!(ahead, own)
            statements = Expr(:block)
            foreach(i -> lower_head!(statements, i, false), own)
            # A guard evaluates operations: of a run that holds a plate or scan,
            # those ahead of it.
            called = Int[i for i in Iterators.takewhile(
                i -> !(inner.recipes[i].op isa _LoweredOnlyOp), run)]
            guard = isempty(run) ? nothing : _plate_hoist_guard_call(inner, called, ahead, locals,
                op_offset, callargs, callvalues, prepared_arguments, atomic, output_axes;
                deferred, raw_arguments)
            if guard === nothing
                append!(invariants.args, statements.args)
            else
                # Statements behind an earlier run read what those ahead of it
                # computed here.
                answer = gensym(:plate_first_cell_ahead)
                push!(invariants.args, Expr(:(=), answer,
                    Expr(:call, GlobalRef(@__MODULE__, :_plate_first_cell_ahead),
                         guard.args[2:end]...)))
                repeatable = repeatable === nothing ? answer : Expr(:&&, repeatable, answer)
                push!(invariants.args, Expr(:if, repeatable, statements))
            end
        end
        region === nothing ? foreach(i -> lower_head!(invariants, i, true), run) :
            lower_region!(invariants, nested.regions[region])
    end

    if pointwise_lhs !== nothing && !into
        allocation = :($(GlobalRef(@__MODULE__, :_plate_similar_output))(
            $marker, $plate_eltype, $output_axes))
        push!(body.args, Expr(:(=), pointwise_lhs, recycled === nothing ? allocation :
            _lane_allocation(recycled, plate_eltype, output_axes, allocation)))
    end
    accumulator = total_lhs === nothing ? nothing : gensym(:plate_total)
    if accumulator !== nothing
        # `zero(T)` for the inferred concrete `T` — never a `zero(Int)` seed
        # against `Float64` cells. Without such a `T` the total keeps its cells
        # for Julia's `sum`, and only an empty plate falls back to
        # `zero(eltype(marker))`.
        seed = Expr(:call, GlobalRef(@__MODULE__, :_plate_total_seed),
                    plate_eltype, marker)
        total_fold === sum || insert!(seed.args, 2, _plate_fold_ref(total_fold))
        # `total_seed`: an enclosing decision on a shared value took the seed
        # where this plate takes it (`_lower_plate_shared_branch_arms!`).
        push!(body.args, Expr(:(=), accumulator, total_seed === nothing ? seed : total_seed))
    end

    loopbody = Expr(:block)
    nested_result = gensym(:plate_nested_result)
    if nested !== nothing
        args = Any[_authored_plate_scalar_ref(
            inner, locals, callargs, callvalues, prepared_arguments, atomic,
            input, index, true) for input in nested.inputs]
        # Hint queries used only by a cell stay inside its loop: an empty outer
        # domain must not evaluate new queries merely to bind an unused hint.
        input_types = _bind_native_type_exprs!(loopbody, nested.input_types)
        append!(loopbody.args,
            _embedded_statements(nested.ast,
                                 [args; nested.slot_arguments; Any[shares[id] for id in nested.shares];
                                  input_types],
                                 nested_result, nested.offset))
    end
    # A lane branch with arm graphs is inlined with first-use shared work
    # (`_plate_lane_arm_slots!`); its flags and shared locals are declared
    # above the loop.
    # A cell that holds a plate declares its own values; what left it for the
    # front of the cells is declared here, so that it converts as written.
    declarations = Any[]
    # `nested` is a table of unknown type here, and so is each entry read from it.
    ahead = nested === nothing ? nothing :
        union(_runtime_call(Set{Int}, nested.invariants)::Set{Int},
              Int[i for (i, late) in nested.head if late])
    if ahead === nothing || !isempty(ahead)
        typed = Expr(:block)
        declared = Set{Symbol}()
        for (i, recipe) in enumerate(inner.recipes), output in recipe.outputs
            recipe.op isa _BoundConstant && continue
            ahead === nothing || i in ahead || continue
            # An enclosing decision declared the invariants it holds (`bound`).
            bound !== nothing && haskey(bound, canon_id(inner.graph, output.id)) &&
                continue
            _declare_typed_output!(typed, output,
                locals[canon_id(inner.graph, output.id)], declared)
        end
        append!(declarations, typed.args)
    end
    shared(v) = _all_of(get(dependencies, canon_id(inner.graph, v.id), Set{ValueId}())) do root
        root_positions[root] in atomic ||
            valtype(callvalues[root_positions[root]]) <: Number
    end
    for (roots, recipe_indices) in groups
        late = looped_late(roots, recipe_indices)
        isempty(roots) && !late && continue
        assignments = Expr(:block)
        for recipe_index in recipe_indices
            recipe = inner.recipes[recipe_index]
            output = only(recipe.outputs)
            late && bound !== nothing && haskey(bound, canon_id(inner.graph, output.id)) &&
                continue
            out = locals[canon_id(inner.graph, output.id)]
            args = Any[_authored_plate_scalar_ref(
                inner, locals, callargs, callvalues, prepared_arguments, atomic,
                input, index, true) for input in recipe.inputs]
            operation = Expr(:ref, _CALLABLES_ARG, op_offset + recipe_index)
            if haskey(lane_arms, recipe_index)
                arm = lane_arms[recipe_index]
                push!(assignments.args, Expr(:(=), out,
                    _native_plate_lane_branch_expr(arm.branch,
                        operation, args, recipe.inputs,
                        arm.names, arm.slots, shared, declarations)))
            else
                once = late || !_authored_plate_unconditional_group(
                    roots, root_positions, atomic, callvalues)
                (once ? lower_kept! : lower_recipe!)(assignments, recipe_index, args, out,
                    operation, true)
            end
        end
        isempty(assignments.args) && continue
        if late
            push!(loopbody.args, Expr(:if, first_coordinate, assignments))
        elseif _authored_plate_unconditional_group(
                roots, root_positions, atomic, callvalues)
            append!(loopbody.args, assignments.args)
        else
            push!(loopbody.args, Expr(:if, _authored_plate_schedule(
                callargs, roots, root_positions, atomic, callvalues,
                index, previous, first_coordinate), assignments))
        end
    end
    # The distinguished result is usually a recipe output bound in `locals`, but
    # an identity/passthrough cell (`plate(x) do v; v end`) names an input as its
    # result. That input never appears in `locals`, so reuse the shared scalar
    # projection, which resolves a HAVE input to its per-coordinate reference and
    # otherwise falls back to `locals`.
    scalar_result = nested === nothing ? _authored_plate_scalar_ref(
        inner, locals, callargs, callvalues, prepared_arguments, atomic,
        only(inner.want), index, true) : nested_result
    # The result leaves the cell: it takes any slot buffer it shares memory
    # with or holds (`_lane_release!`).
    released = Symbol[]
    nested === nothing || _push_each!(released, nested.slots)
    for (_, slot) in slotted
        push!(released, slot)
    end
    nested === nothing || foreach(region -> append!(released, region.slots), nested.regions)
    # A plate that stores its cells with tables (`stores_cells`, above) gives
    # each slot of a value computed at every cell a table
    # (`_lane_cell_take!`, `_lane_cell_release!`): cell `k` of the next position
    # or borrowed call refills the buffers cell `k`'s stored result holds.
    # Where the value's condition fails, its slot is released instead.
    table_entries = Tuple{Symbol,Symbol,Any}[]
    if stores_cells
        per_cell = Pair{Symbol,Any}[]
        if nested !== nothing
            for slot in nested.slots
                push!(per_cell, Pair{Symbol,Any}(slot, true))
            end
        end
        for (i, slot) in slotted
            haskey(every_cell, i) && push!(per_cell, Pair{Symbol,Any}(slot, every_cell[i]))
        end
        for (slot, condition) in per_cell
            table = gensym(Symbol(slot, :_cells))
            push!(tables, table)
            push!(table_entries, (slot, table, condition))
        end
    end
    cell_number = gensym(:plate_cell_number)
    # Whether a cell takes its table entry depends on the plate's arguments
    # and element type only, so it is decided once per run of the plate, before
    # its cells (`take_flags`, bound with `cell_number` below). Passed the
    # element type instead, the take was looked up at run time at every cell
    # whenever that type is a run-time value (snag lane-cell-take-e-45c66e49).
    take_flags = Any[:($(gensym(Symbol(slot, :_takes))) =
                       $condition && $(GlobalRef(@__MODULE__, :_replicated_may_contain_array))(
                           $plate_eltype))
                     for (slot, _, condition) in table_entries]
    if !isempty(table_entries)
        prepend!(loopbody.args, Any[:($cell_number += 1);
            Any[:($(GlobalRef(@__MODULE__, :_lane_cell_take!))(
                    $slot, $table, $cell_number, $(first(flag.args))))
                for ((slot, table, _), flag) in zip(table_entries, take_flags)]])
        kept = Expr(:call, GlobalRef(@__MODULE__, :_lane_cell_release!), scalar_result,
                    cell_number, (Expr(:tuple, entry...) for entry in table_entries)...)
        result = gensym(:plate_cell_result)
        push!(loopbody.args, :($result = $kept))
        scalar_result = result
        released = setdiff(released::Vector{Symbol},
                           Symbol[first(entry) for entry in table_entries])
    end
    if !isempty(released)
        result = gensym(:plate_cell_result)
        push!(loopbody.args, :($result = $(GlobalRef(@__MODULE__, :_lane_release!))(
            $scalar_result, $(released...))))
        scalar_result = result
    end
    # The plates inside the cell keep per-cell tables (`_plate_nested_native!`):
    # the result drops the entries it may hold before the next cell reuses them.
    if nested !== nothing && !isempty(nested.tables)
        result = gensym(:plate_cell_result)
        push!(loopbody.args, :($result = $(GlobalRef(@__MODULE__, :_lane_tables_release!))(
            $scalar_result, $(nested.tables...))))
        scalar_result = result
    end
    # The pointwise buffer has the plate's axes (allocated or recycled for
    # `output_axes`), so this store is in bounds, as the dose-outer passes
    # (`_lower_plate_reduction_native`) already assume.
    pointwise_lhs === nothing ||
        push!(loopbody.args, _inbounds_expr(:($pointwise_lhs[$index] = $scalar_result)))
    cell === nothing || push!(loopbody.args, :($cell = $scalar_result))
    if accumulator !== nothing
        add = Expr(:call, GlobalRef(@__MODULE__, :_plate_total_add),
                   accumulator, scalar_result)
        total_fold === sum || insert!(add.args, 2, _plate_fold_ref(total_fold))
        push!(loopbody.args, :($accumulator = $add))
    end
    if has_scheduled_groups
        push!(loopbody.args, :($previous = $index))
        push!(loopbody.args, :($first_coordinate = false))
    end
    # A one-axis domain iterates its range directly (`_plate_cells`):
    # `CartesianIndices` iteration carries an overflow test into the exit
    # condition that keeps LLVM from computing the trip count, so the cell
    # loop would not vectorize.
    iteration = Expr(:call, GlobalRef(@__MODULE__, :_plate_cells),
                     Expr(:call, GlobalRef(Base, :CartesianIndices), output_axes))
    # The state the cell loop carries from cell to cell starts where the loop
    # does: in a plate program (`program`), inside it. Passed in, `previous`
    # would enter as `nothing` and leave as a cell index, a union native
    # Reverse refuses across the call (`IllegalTypeAnalysisException`).
    carried = has_scheduled_groups && cells ?
        Any[:($previous = nothing), :($first_coordinate = true)] : Any[]
    program || append!(body.args, carried)
    # A domain of one cell by construction (`one`) runs the body once, at the
    # cell `_plate_one_cell` checks it has. Under Enzyme Reverse each loop entry
    # allocates the caches of the values its reverse pass reads (libc `malloc`,
    # `realloc` and `free`), which a one-cell call pays per call; straight-line
    # values need none.
    cell_loop = one ?
        Expr(:block, :($index = $(GlobalRef(@__MODULE__, :_plate_one_cell))($output_axes)),
             loopbody.args...) :
        Expr(:for, Expr(:(=), index, iteration), loopbody)
    isempty(table_entries) ||
        (cell_loop = Expr(:block, :($cell_number = 0), take_flags..., cell_loop))
    # A pure total-only plate can run under `@simd` if its cell syntax allows it.
    # SIMD needs an indexable iteration space, whereas `_plate_cells` returns
    # a Generator for one axis: `_plate_simd_cells` iterates that axis's range
    # directly (and several axes as their `CartesianIndices`), and the body
    # reconstructs the same cell index. This replaces the plain loop rather
    # than branching beside it, so the cell body is emitted once. Expand
    # before an embedded kernel renames locals: late macro expansion can
    # interpret its renamed index as a module global.
    # A cell that fills lane slots carries state from one cell to the next.
    simple_sum = !one && !one_loop && accumulator !== nothing && pointwise_lhs === nothing &&
        total_fold === sum && !has_scheduled_groups && nested === nothing &&
        isempty(released) && _all_of(r -> !r.effectful, inner.recipes) &&
        !_plate_has_loop_control(loopbody)
    if simple_sum && sum_forms === nothing
        linear = gensym(:plate_linear)
        # The compiler can turn this loop into vector code when its cell is
        # straight-line arithmetic (`_vector_safe_cell`), and a softplus in
        # such a cell is the vector softplus (shared_softplus.jl). A scan, a
        # table carried from one cell to the next, or one call that keeps the
        # loop scalar runs the cells one at a time, where the source's
        # softplus is the faster one. A cell that is one call names its
        # function by table position (`__callables__[k]`). The cell is tested
        # with the vector softplus in place, as it would run, and only where
        # it holds a softplus at all.
        vector_cells = isempty(slotted) && isempty(table_entries) && isempty(shares) &&
            !_any_of(r -> r.op isa _AuthoredScanOp, inner.recipes)
        table_function(callee) = (k = _callable_slot(callee);
            k === nothing || !(k in eachindex(runtime_ops)) ? nothing : Some(runtime_ops[k]))
        vector_body = vector_cells ? _vector_softplus_calls(loopbody, table_function) : loopbody
        cell_statements = vector_body !== loopbody && _vector_safe_cell(vector_body, table_function) ?
            vector_body : loopbody
        # Where the cells run one at a time, the exponentials among the
        # invariants are called and not inlined, so that a call stands before
        # the row loop (`_plate_invariant_exp`). A vector loop keeps them
        # inline: it calls nothing, and the call would only cost.
        cell_statements === loopbody && _plate_holds_inline_exp(invariants) &&
            !(vector_cells && _vector_safe_cell(loopbody, table_function)) &&
            _plate_invariant_exp_calls!(invariants)
        simd_body = Expr(:block,
            Expr(:(=), index, Expr(:call, GlobalRef(Base, :CartesianIndex), linear)),
            cell_statements.args...)
        simd_loop = Expr(:for, Expr(:(=), linear,
            Expr(:call, GlobalRef(@__MODULE__, :_plate_simd_cells), output_axes)),
            simd_body)
        cell_loop = _simd_loop(simd_loop)
    end
    if parallel_cells && !one
        cell_loop = _scheduled_prefix_loop!(runtime_ops, runtime_recipes, body,
            invariants, declarations, loopbody, callargs, index, previous,
            first_coordinate, shares, output_axes; deferred,
            held = bound === nothing ? () : values(bound))
    end
    if cells
        # A lane arm's ready flag and cached values live for exactly this
        # execution of the loop. Initialize them inside the extracted plate
        # so its caller receives only values consumed after the loop.
        execution = Expr(:block, share_tables..., declarations..., invariants.args...)
        # The batched tiles of a plate of products (plate_batching.jl), for
        # the plain cell loop only: a strip refill, lane slots, cell tables,
        # scheduled groups, branch arms, scan slices, shared calls, nested
        # plates and a scheduled prefix keep it.
        batched = !one && batch isa _PlateBatchPlan && batch.inner === inner && nested === nothing &&
            !_authored_cell_contract(inner) &&
            !has_scheduled_groups && isempty(lane_arms) && !into && recycled === nothing &&
            cell_slots === nothing && !stores_cells && isempty(slices) && !parallel_cells &&
            isempty(shares) && total_fold === sum
        # A statement the batched tiles run cell by cell, as the loop body does,
        # its batched inputs read from `reads`.
        function residual!(block, recipe_index, reads)
            recipe = inner.recipes[recipe_index]
            out = locals[canon_id(inner.graph, only(recipe.outputs).id)]
            args = Any[get(() -> _authored_plate_scalar_ref(inner, locals, callargs,
                               callvalues, prepared_arguments, atomic, input, index, true),
                           reads, canon_id(inner.graph, input.id))
                       for input in recipe.inputs]
            lower_recipe!(block, recipe_index, args, out,
                Expr(:ref, _CALLABLES_ARG, op_offset + recipe_index), true)
        end
        # A loop of cell arithmetic reads its batched arrays directly when
        # they have the plate's axes (`_plate_direct_read_loop`). Only a summed
        # loop, whose reverse is the one that does not vectorize, gets a
        # second, direct-read copy; any loop over one batched argument reads it
        # directly in its one loop. A cell with a nested plate or a scan would
        # be compiled twice for little: its loop does not vectorize. A loop
        # carrying lane slots, cell tables, shared call tables or scheduled
        # groups from cell to cell keeps one loop, as does a scheduled prefix.
        # The generated plate reverse (`plate_reverse.jl`) differentiates the
        # loop as it is.
        direct_reads = !parallel_cells && nested === nothing && !one &&
            !has_scheduled_groups && isempty(slotted) && isempty(table_entries) &&
            isempty(shares) && !_any_of(r -> r.op isa _AuthoredScanOp, inner.recipes)
        if reduction === nothing && !batched && direct_reads
            shared_names = _mentioned_symbols!(Set{Symbol}(), Expr(:block, declarations...))
            for name in (accumulator, pointwise_lhs, total_lhs)
                name isa Symbol && push!(shared_names, name)
            end
            cell_loop = _plate_direct_read_loop(cell_loop, raw_arguments,
                prepared_arguments, callvalues, output_axes, shared_names; copy = simple_sum)
        end
        if reduction === nothing
            push!(execution.args, batched ? _lower_plate_batched_native(batch, inner, locals,
                callargs, raw_arguments, output_axes, pointwise_lhs, accumulator, cell_loop,
                index, residual!) : cell_loop)
        else
            push!(execution.args, _lower_plate_reduction_native(reduction.kind,
                reduction, inner, locals, callargs, callvalues, raw_arguments,
                prepared_arguments, atomic, root_positions, plate_type_exprs, op_offset, plate_eltype,
                output_axes, pointwise_lhs, accumulator, cell_loop))
        end
        # Allocate the concrete pointwise buffer and seed the total before the
        # guard. Invariants and cells share one guarded scope, so an empty
        # plate neither evaluates a cell recipe nor needs a sentinel value for
        # its result. The same buffer reaches both paths under ordinary Reverse.
        # With `program`, the guarded scope is marked as the plate's program
        # (`_extract_plate_programs`), which runs only over cells.
        has_cells = Expr(:call, GlobalRef(Base, :!),
            Expr(:call, GlobalRef(Base, :isempty),
                Expr(:call, GlobalRef(Base, :CartesianIndices), output_axes)))
        # With `branch_arms = :all` a gradient may differentiate the program
        # through its call (`_inline_plate_programs`), which needs its axes.
        program_axes = _all_branch_arms() ? output_axes : nothing
        if program
            prepend!(execution.args, carried)
            if deferred !== nothing
                needed = _needed_deferred(deferred, execution)
                isempty(needed) || prepend!(execution.args, needed)
                empty!(deferred)
            end
        end
        if nonempty || isempty(invariants.args)
            program ? push!(body.args, _plate_block(execution,
                                                    nonempty ? nothing : has_cells,
                                                    program_axes)) :
                append!(body.args, execution.args)
        else
            push!(body.args, Expr(:if, has_cells,
                program ? _plate_block(execution, nothing, program_axes) : execution))
        end
    end
    # Fallback runtime narrowing of the pointwise container. `plate_eltype`
    # already types the buffer up front, so for an inferable body this is a
    # compile-time no-op (`_narrow_plate_output` dispatches on `eltype`); it only
    # does work in the residual case where inference yielded `Any` and the buffer
    # is a boxed `Vector{Any}`, recovering a homogeneous element type. The
    # total is seeded by `_plate_total_seed`, so this
    # touches only the pointwise materialization.
    if pointwise_lhs !== nothing && !into
        push!(body.args, :($pointwise_lhs =
            $(GlobalRef(@__MODULE__, :_plate_finish_output))($marker, $pointwise_lhs)))
    end
    total_lhs === nothing || push!(body.args, :($total_lhs =
        $(GlobalRef(@__MODULE__, :_plate_finish_total))(
            $marker, $accumulator, $(_plate_fold_ref(total_fold)))))
    body
end

# The cell loop, with each batched array it reads through broadcast extrusion
# read directly instead whenever every one of them has exactly the plate's
# axes, which the plate checks once per call; any other call runs the loop
# as it is. A cell reads an extruded argument (`Broadcast.preprocess`) with
# `_broadcast_getindex`, which selects, per dimension and at every read,
# coordinate `i` or the argument's single entry. LLVM unswitches that select
# out of the primal loop, but native Enzyme's reverse loop keeps it in the
# address of every shadow load and store, and a store that may hit one entry
# in every iteration does not vectorize: a Normal regression plate's gradient
# took 2.4 times a hand loop's, and reading both arrays directly made it the
# hand loop's (snag plate-reverse-lo-31fd6869). The copy reads the
# `Base.broadcastable` value itself with `_plate_read`, its `getindex`. It
# assumes no shape: a call or a rebinding whose arrays do not span the plate
# takes the loop as it is. A tuple is never extruded and keeps its read. A
# plate with one batched argument has that argument's axes, so its one loop
# reads it directly, with no check and no copy.
#
# The copy names its own locals (`_plate_direct_local`): a name assigned in
# both copies would no longer be a definition the stable rewrites read
# through (`_rw_count!`). `shared` names what the loop assigns for code
# outside it (its running total, the pointwise buffer, flags declared above
# it); the copy keeps those.
function _plate_direct_read_loop(cell_loop, raw_arguments, prepared_arguments,
                                 callvalues, output_axes, shared; copy::Bool = true)
    mapping = Dict{Symbol,Symbol}()
    for name in _local_symbols!(Set{Symbol}(), cell_loop)
        name in shared || !_lowering_gensym(name) ||
            (mapping[name] = _plate_direct_local(name))
    end
    checks = Any[]
    for (position, prepared) in enumerate(prepared_arguments)
        prepared === nothing && continue
        valtype(callvalues[position]) <: Tuple && continue
        _mentions_symbol(cell_loop, prepared) || continue
        mapping[prepared] = raw_arguments[position]
        # One call per argument, never one call over all of them: a call
        # splatting many arrays becomes a dynamic `_apply_iterate` that native
        # Reverse rejects (`_plate_combined_axes_expr`).
        push!(checks, Expr(:call, GlobalRef(@__MODULE__, :_plate_spans_axis),
                           output_axes, raw_arguments[position]))
    end
    isempty(checks) && return cell_loop
    direct = Set{Symbol}(raw for (prepared, raw) in mapping if _any_of(a -> a === prepared, prepared_arguments))
    # The direct copy, and where its cells read `x[i]` at a row index `i` of
    # their own, the checks that let them do so without one of their own.
    direct_copy() = _plate_row_reads(
        _plate_direct_reads(_substitute_symbols(cell_loop, mapping), direct), direct, shared)
    either(checks, direct_loop, loop) = Expr(:if,
        foldl((left, right) -> Expr(:&&, left, right), checks),
        Expr(:block, direct_loop), Expr(:block, loop))
    arrays = Any[valtype(callvalues[position]) for (position, prepared) in enumerate(prepared_arguments)
              if _symbol_haskey(mapping, prepared)]
    # One batched argument: the plate's axes are its own, so broadcasting never
    # extrudes it, and the one loop reads it directly with no check.
    if _count_of(a -> a !== nothing, raw_arguments) == 1
        reads = Dict{Symbol,Symbol}(prepared => raw for (prepared, raw) in mapping
                                    if _any_of(a -> a === prepared, prepared_arguments))
        loop = _plate_direct_reads(_substitute_symbols(cell_loop, reads), direct)
        _plate_linear_arrays(arrays) && return _plate_linear_loop(loop, direct)
        copy || return loop
        inside, rows = direct_copy()
        return isempty(rows) ? loop : either(rows, inside, loop)
    end
    copy || return cell_loop
    direct_loop, rows = direct_copy()
    length(arrays) == length(checks) && _plate_linear_arrays(arrays) &&
        (direct_loop = _plate_linear_loop(direct_loop, direct))
    either(Any[checks; rows], direct_loop, cell_loop)
end

# The one value of each name `ex` assigns once. A second assignment, an updating
# one (`k += 1`), a destructuring one, a loop's own variable and a function's
# argument leave a name unknown (`nothing`).
function _plate_cell_definitions!(definitions::Dict{Symbol,Any}, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return definitions
    # Every name in a target, such as `(; k)`, `(m, k...)` or `h(k)`: one too many
    # only keeps a check. `x[i] = v` and `x.f = v` assign no name.
    unknown(target) = Meta.isexpr(target, (:ref, :.)) ||
        foreach(n -> definitions[n] = nothing, _kernel_collect_symbols!(Set{Symbol}(), target))
    target = isempty(ex.args) ? nothing : first(ex.args)
    if ex.head === :(=) && target isa Symbol
        definitions[target] = haskey(definitions, target) ? nothing : ex.args[2]
    elseif _kernel_assignment_head(ex.head) || ex.head === :-> || ex.head === :function
        unknown(target)
    end
    _each(a -> _plate_cell_definitions!(definitions, a), _assignment_children(ex))
    # After its header, which reads as an assignment.
    if ex.head === :for || ex.head === :generator
        for header in (ex.head === :for ? ex.args[1:1] : ex.args[2:end])
            specs = Meta.isexpr(header, (:block, :filter)) ? header.args : Any[header]
            for spec in specs
                Meta.isexpr(spec, :(=), 2) && unknown(spec.args[1])
            end
        end
    end
    definitions
end

# `loop`, the direct copy of a plate's cell loop, with each read `x[i]` of a
# vector from outside the loop at the cell's own entry `i` of an argument (the
# group effect `alpha[g]` of a cell over the rows' groups) made without a
# bounds check, and the calls of `_plate_rows_inside` that allow it. A check in
# every cell can raise, which keeps the loop from becoming vector code.
function _plate_row_reads(loop, direct::Set{Symbol}, shared)
    definitions = _plate_cell_definitions!(Dict{Symbol,Any}(), loop)
    bound = union!(_local_symbols!(Set{Symbol}(), loop), keys(definitions))
    checks = Any[]
    # What a name stands for: through its one definition, `identity` and the
    # block of an unchecked read (`_inbounds_value`).
    function meaning(x, depth = 0)
        depth > 16 && return nothing
        if x isa Symbol
            haskey(definitions, x) && return meaning(definitions[x], depth + 1)
            return _symbol_in(x, bound) || _symbol_in(x, shared) ? nothing : x
        end
        x isa Expr || return nothing
        x.head === :call && length(x.args) == 2 && x.args[1] == GlobalRef(Base, :identity) &&
            return meaning(x.args[2], depth + 1)
        x.head === :block && last(x.args) isa Symbol && _all_of(@view x.args[1:end-1]) do a
                a isa LineNumberNode || Meta.isexpr(a, :inbounds) || Meta.isexpr(a, :local, 1)
            end && return meaning(last(x.args), depth + 1)
        x
    end
    function row(x)
        read = meaning(x)
        Meta.isexpr(read, :call, 3) && read.args[1] == GlobalRef(@__MODULE__, :_plate_read) &&
            read.args[2] isa Symbol && _symbol_in(read.args[2], direct) ? read.args[2] : nothing
    end
    function inside(node)
        node isa Expr || return node
        node.head in (:quote, :inert) && return node
        if node.head === :ref && length(node.args) == 2
            x = meaning(node.args[1])
            rows = x isa Symbol ? row(node.args[2]) : nothing
            if rows !== nothing
                check = Expr(:call, GlobalRef(@__MODULE__, :_plate_rows_inside), x, rows)
                _any_of(==(check), checks) || push!(checks, check)
                return _inbounds_value(node)
            end
        end
        Expr(node.head, Any[inside(a) for a in node.args]...)
    end
    result = inside(loop)
    isempty(checks) ? (loop, checks) : (result, checks)
end

# Dense arrays with one-based axes and the same number of dimensions, at least
# two: with equal axes, one linear index names the same cell in each.
_plate_linear_arrays(types) = !isempty(types) &&
    _all_of(T -> T isa DataType && T <: Array && ndims(T) > 1, types) &&
    _all_of(T -> ndims(T) == ndims(first(types)), types)

# `loop` with each `@simd` loop of its cells run over linear indices
# (`_plate_linear_axes`). A loop whose cells read their index elsewhere, and
# any other loop, stays as it is.
function _plate_linear_loop(loop, direct::Set{Symbol})
    loop isa Expr || return loop
    loop.head === :quote && return loop
    plate = _index_run_simd_plate(loop)
    plate === nothing &&
        return Expr(loop.head, Any[_plate_linear_loop(a, direct) for a in loop.args]...)
    _, index, cellbody = plate
    only_reads(x) = x === index ? false : !(x isa Expr) ||
        (x.head === :call && length(x.args) == 3 &&
         x.args[1] == GlobalRef(@__MODULE__, :_plate_read) && x.args[3] === index &&
         x.args[2] isa Symbol && _symbol_in(x.args[2], direct)) || _all_of(only_reads, x.args)
    only_reads(cellbody) || return loop
    cells = GlobalRef(@__MODULE__, :_plate_simd_cells)
    linear(x) = !(x isa Expr) || x.head === :quote ? x :
        _index_run_call(x, cells, 1) ?
            Expr(:call, cells, Expr(:call, GlobalRef(@__MODULE__, :_plate_linear_axes), x.args[2])) :
            Expr(x.head, Any[linear(a) for a in x.args]...)
    linear(loop)
end

# `node` with each cell read `_broadcast_getindex(arg, index)` of an argument
# in `direct` read with `_plate_read` instead.
function _plate_direct_reads(node, direct::Set{Symbol})
    node isa Expr || return node
    node.head === :quote && return node
    if node.head === :call && length(node.args) == 3 &&
            node.args[1] == GlobalRef(Base.Broadcast, :_broadcast_getindex) &&
            node.args[2] isa Symbol && _symbol_in(node.args[2], direct)
        return Expr(:call, GlobalRef(@__MODULE__, :_plate_read), node.args[2], node.args[3])
    end
    Expr(node.head, Any[_plate_direct_reads(arg, direct) for arg in node.args]...)
end

# A generated local's name in the direct copy. An inline statement's local
# keeps the recipe position it was named from (`_inline_local_parts`), which
# the passes read; a `#` keeps either apart from every authored identifier.
function _plate_direct_local(name::Symbol)
    parts = _inline_local_parts(name)
    parts === nothing ? Symbol(name, "#direct") :
        Symbol(first(parts), "#direct#op", last(parts))
end

# A plate cell lowers as its plate over the one-cell slices of the plate's
# arguments (`_plate_cell_slices`), with the same native plate lowering and the
# same operation-table entries as the plate itself. A partition (`op.rows`)
# lowers as the plate over the rows slices of its arguments
# (`_plate_partition_slices`): one native loop over the partition's cells,
# summed, with every pushed value computed once at the union of the rows the
# partition reads (`_CellEmitter`, cell_windows.jl).
Base.@nospecializeinfer function _lower_authored_plate_cell!(
        body, runtime_ops, runtime_recipes, @nospecialize(recipe::Recipe),
        callargs, lhs; windows = nothing)
    _lower_authored_plate_cells!(body, runtime_ops, runtime_recipes,
        Any[(recipe, callargs, lhs)]; windows)
end

# Several cells of one kind (`_cell_lowering_groups`) with one emitter: every
# value pushed to rows is computed once, at the union of the rows all of them
# read, before any of their plates runs; each cell then takes its own rows. A
# partition of several plates (`plate_partition`), or a cell query of several
# observations, so computes a value they share once, as the whole kernel does
# (snag `partition-over-s-c28c8326`). One member lowers exactly as one cell.
Base.@nospecializeinfer function _lower_authored_plate_cells!(
        body, runtime_ops, runtime_recipes, members; windows = nothing, batches = nothing)
    # In a group with guarded members (`_CellRegions`), a guarded member's
    # bookkeeping follows what it reads and its plate runs under its guard.
    ids = Int[recipe.id for (recipe, _, _) in members]
    states = Any[]
    for (recipe, callargs, lhs) in members
        push!(states, _cell_forced(windows, _cell_member_force(windows, recipe.id, false)) do
            _cell_lowering_setup!(body, recipe, callargs, lhs, windows)
        end)
    end
    # A shared array read only at the cell's own rows whose producer computes
    # it row by row is computed at those rows (`_CellEmitter`, cell_windows.jl).
    # Every pushed value is computed once, at all the rows the cells' lanes and
    # captures read of it; a capture read at a pushed lane's element waits for
    # that lane, so it is computed in a second round. A capture read through
    # several lanes is requested at each lane's rows, in one round.
    if windows !== nothing
        d = windows.pushdowns
        partition = first(states).partition
        waits(s, c) = _any_of(((batched, via),) -> haskey(s.pushed_lanes, batched) ||
            (via != 0 && haskey(s.pushed_lanes, via)), c[3])
        # The row each capture is asked for at, when it is read at one
        # position, so a value computed once per row serves its own row.
        capture_rows = Dict{Tuple{Any,Int},Symbol}()
        request!(emitter, s, (position, value, reads)) = for (batched, via) in reads
            rows = partition && !s.single
            row = _cell_capture_request!(emitter, value, s.slices[batched],
                via == 0 ? nothing : s.slices[via]; rows,
                one = !rows && via == 0 && length(reads) == 1 &&
                    _cell_capture_one(d, s.plate, s.plate_values, position, batched))
            capture_rows[_untyped((s.lhs, position))] = row
        end
        member(f, id) = _cell_forced(f, windows, _cell_member_force(windows, id, false))
        for (id, s) in zip(ids, states)
            member(id) do
                for c in s.captures
                    waits(s, c) || request!(windows, s, c)
                end
            end
        end
        _cell_emit_windows!(windows)
        for (id, s) in zip(ids, states)
            member(id) do
                for (position, lane_row) in s.lane_rows
                    # A vector computed as a number at the one row is taken
                    # as its one-element vector; a value that is a number
                    # stays one (the plate reads it whole).
                    lane = s.pushed_lanes[position]
                    taken = _cell_take!(windows, lane, lane_row)
                    lane in windows.scalar &&
                        (taken = Expr(:call, GlobalRef(@__MODULE__, :_cell_lane_one), taken))
                    s.slices[position] = partition ? taken :
                        Expr(:call, GlobalRef(@__MODULE__, :_cell_batched_slice), taken, s.cell)
                end
            end
        end
        later = _CellEmitter(body, d, windows.names, windows.runtime_ops,
            windows.runtime_recipes; sorted = partition, regions = windows.regions)
        for (id, s) in zip(ids, states)
            member(id) do
                for c in s.captures
                    waits(s, c) && request!(later, s, c)
                end
            end
        end
        any(s -> _any_of(c -> waits(s, c), s.captures), states) && _cell_emit_windows!(later)
        for (id, s) in zip(ids, states)
            member(id) do
                for c in s.captures
                    position, value = c[1], c[2]
                    s.slices[position] = _cell_capture!(waits(s, c) ? later : windows, value,
                        get(capture_rows, _untyped((s.lhs, position)), nothing))
                end
            end
        end
    end
    for (id, s) in zip(ids, states)
        _cell_forced(windows, _cell_member_force(windows, id, true)) do
            _lower_authored_plate_cell_state!(body, runtime_ops, runtime_recipes, s, windows;
                batch = batches === nothing ? nothing : get(batches, id, nothing))
        end
    end
    body
end

# One cell's footprint reads and plate, once its slices are taken.
function _lower_authored_plate_cell_state!(body, runtime_ops, runtime_recipes, s, windows;
                                           batch = nothing)
    for (cid, batched, via) in s.footprint_captures
        _footprint_record_capture!(windows.pushdowns, cid,
            _cell_capture_element(s.slices[batched], via == 0 ? nothing : s.slices[via];
                rows = s.partition && !s.single))
    end
    for (position, program) in s.footprint_programs
        reads = _footprint_plate_reads!(body, runtime_ops, runtime_recipes,
            program, s.atomic, s.slices, s.plate_values)
        _footprint_record!(canon_id(windows.pushdowns.graph, s.plate_values[position].id),
                           :gathered, reads)
    end
    if s.partition
        # A partition's rows run batched like its plate (plate_batching.jl); a
        # partition of one cell per label runs that cell once (`one`).
        _lower_authored_plate_native!(body, runtime_ops, runtime_recipes,
            s.plate, s.slices, s.plate_values, nothing, s.lhs; batch, one = s.single)
        return
    end
    # The checked slices contain exactly one cell. Use the existing scalar
    # result mode, as producer windows at one row do, instead of allocating a
    # one-element pointwise buffer and reading it back with `only`.
    _lower_authored_plate_native!(body, runtime_ops, runtime_recipes,
        s.plate, s.slices, s.plate_values, nothing, nothing; cell = s.lhs)
    nothing
end

# What a group member's statements are forced to (`_cell_force!`): a guarded
# member's plate (`plate`) to its guard, its other statements to what they read;
# everything of an unguarded member, or outside such a group, unguarded.
function _cell_member_force(windows, id::Int, plate::Bool)
    windows === nothing && return _CELL_UNGUARDED
    t = windows.regions
    t === nothing && return _CELL_UNGUARDED
    haskey(t.guards, id) || return _CELL_UNGUARDED
    plate ? id : _CELL_BY_READS
end
_cell_forced(f, ::Nothing, ::Int) = f()

# A group of cells lowered with one emitter (`_cell_lowering_groups`) whose
# members include partition sums with an exclusive region
# (`_cell_partition_regions`): each such member's region (`region_bodies`), the
# work only it reads and its plate run under its nonempty-row guard, and its sum
# is zero otherwise, so an empty member neither computes nor reads its work
# (snag `empty-vector regression`). Values the members share are still
# computed once, at the union of their rows. Statements reading only labels and
# bound data stay unguarded, where a partition's plan computes them per label.
# When the statements cannot be so placed (`_cell_guard_group`), the group
# lowers as before, its regions computed whole.
function _lower_guarded_cell_group!(outer_body::Expr, runtime_ops, runtime_recipes,
        members, guarded::Vector{Int}, p::Plan, cells, names, regions::Dict{Int,Int},
        region_sets::Dict{Int,Vector{Int}}, region_bodies, region_guards;
        sorted::Bool, constant::Set{Symbol})
    g = p.graph
    # This group's keys: its guarded members, and sets of them sharing work.
    sets = Dict{Int,Vector{Int}}()
    for (key, set) in region_sets
        _all_of(in(guarded), set) && (sets[key] = set)
    end
    keys = Int[guarded; collect(Base.keys(sets))]
    owner = Dict{ValueId,Int}()
    for r in p.recipes
        key = get(regions, r.id, 0)
        key in keys && !(r.op isa _AuthoredPlateCellOp) || continue
        foreach(v -> owner[canon_id(g, v.id)] = key, r.outputs)
    end
    symbols = Dict{Symbol,Int}()
    for key in keys, name in _cell_written_names(region_bodies[key], runtime_ops)
        symbols[name] = key
    end
    state = _CellRegions(owner, Dict{Int,Any}(k => region_guards[k] for k in keys), sets,
                         symbols)
    recording = get(task_local_storage(), _FOOTPRINT, nothing)
    snapshot = recording === nothing ? nothing :
        Dict(cid => length(entries) for (cid, entries) in recording.records)
    recording === nothing || (recording.guard = nothing)
    body = Expr(:block)
    windows = _CellEmitter(body, cells, names, runtime_ops, runtime_recipes; sorted,
                           constant, regions = state)
    _lower_authored_plate_cells!(body, runtime_ops, runtime_recipes, members; windows)
    _cell_force!(windows, _CELL_UNGUARDED)
    defaults = Dict{Int,Any}()
    for (r, _, lhs) in members
        r.id in guarded || continue
        T = _cell_partition_sum_type(p, cells, r)
        defaults[r.id] = Expr(:(=), lhs, Expr(:call, GlobalRef(Base, :zero), T))
    end
    guards = collect(values(state.guards))
    placed = _cell_guard_group(body.args, state,
        Dict{Int,Vector{Any}}(k => region_bodies[k].args for k in keys), defaults,
        runtime_ops)
    if placed === nothing
        foreach(k -> append!(outer_body.args, region_bodies[k].args), _cell_region_order(keys, sets))
        append!(outer_body.args, body.args)
        filter!(pair -> !(last(pair) in keys), regions)
        recording === nothing || _footprint_unguard_reads!(recording, snapshot, guards)
    else
        statements, owned = placed
        append!(outer_body.args, statements)
        recording === nothing ||
            _footprint_guard_reads!(recording, snapshot, owned, state.guards)
    end
    nothing
end

# Region keys in an order whose bodies read only earlier ones: sets of more
# members first.
_cell_region_order(keys, sets) = sort(keys; by = k -> (k > 0 ? -1 : -length(sets[k]), k))

# The cells of plan `p` that lower with one emitter
# (`_lower_authored_plate_cells!`): cells of one kind (partitions or single
# cells, with the same plan port and label-constant ports) that compute a
# pushed value in common (`d.pushed`: one they read at a lane or a capture, or
# one such a value is computed from), unless a recipe from the first of them to
# the last reads one of their outputs, since the group lowers at its last
# member. Each member's id maps to its group's ids in plan order; a cell that
# shares no pushed value with another lowers alone, as before.
function _cell_lowering_groups(p::Plan, d)
    g = p.graph
    cid(v) = canon_id(g, v.id)
    # The pushed values each cell computes: its pushed lanes and captures,
    # and their pushed inputs, transitively.
    function computed(r)
        work = ValueId[]
        for k in get(d.batched, r.id, Set{Int}())
            push!(work, cid(r.inputs[1 + k]))
        end
        for k in keys(get(d.captures, r.id, Dict{Int,Vector{Tuple{Int,Int}}}()))
            push!(work, cid(r.inputs[1 + k]))
        end
        seen = Set{ValueId}()
        while !isempty(work)
            v = pop!(work)
            v in d.pushed && !(v in seen) || continue
            push!(seen, v)
            for input in d.producer[v].inputs
                push!(work, cid(input))
            end
        end
        seen
    end
    kinds = Dict{Any,Vector{Tuple{Int,Set{ValueId}}}}()
    for (position, r) in enumerate(p.recipes)
        r.op isa _AuthoredPlateCellOp || continue
        reached = computed(r)
        isempty(reached) && continue
        push!(get!(() -> Tuple{Int,Set{ValueId}}[], kinds,
            (r.op.rows, r.op.plan, r.op.plan_constant)), (position, reached))
    end
    groups = Dict{Int,Vector{Int}}()
    for cells in values(kinds)
        # Connected components of cells sharing a computed value.
        components = Vector{Tuple{Vector{Int},Set{ValueId}}}()
        for (position, reached) in cells
            joined = [c for c in components if !isdisjoint(c[2], reached)]
            merged = (Int[position], copy(reached))
            for c in joined
                append!(merged[1], c[1])
                union!(merged[2], c[2])
            end
            filter!(c -> !any(j -> j === c, joined), components)
            push!(components, merged)
        end
        for (positions, _) in components
            length(positions) >= 2 || continue
            sort!(positions)
            members = Set(positions)
            outputs = Set{ValueId}()
            independent = all(first(positions):last(positions)) do position
                r = p.recipes[position]
                any(v -> cid(v) in outputs, r.inputs) && return false
                if position in members
                    for v in r.outputs
                        push!(outputs, cid(v))
                    end
                end
                true
            end
            independent || continue
            group = Int[p.recipes[position].id for position in positions]
            foreach(id -> groups[id] = group, group)
        end
    end
    groups
end

# One cell's slices, rows and requests (`_lower_authored_plate_cells!`): its
# batched arguments' raw forms and slices, its domain check, each pushed lane
# requested at the cell's rows, and its pushed captures, not yet requested.
Base.@nospecializeinfer function _cell_lowering_setup!(body, @nospecialize(recipe::Recipe),
                                                      callargs, lhs, windows)
    op = recipe.op::_AuthoredPlateCellOp
    plate = op.plate
    atomic = typeof(plate).parameters[2]
    index_arg = first(callargs)
    plate_args = _slice(callargs, 2:length(callargs))
    plate_values = _slice(recipe.inputs, 2:length(recipe.inputs))
    partition = op.rows
    # A partition of one cell per label (`plate_partition(…; single = true)`)
    # runs at one `Int` row, and reads its captures at one position as a cell.
    single = partition && _partition_single(windows, recipe)
    pushed_lanes = Dict{Int,ValueId}()
    if windows !== nothing
        d = windows.pushdowns
        for position in get(d.batched, recipe.id, Set{Int}())
            value = canon_id(d.graph, plate_values[position].id)
            value in d.pushed && (pushed_lanes[position] = value)
        end
    end
    # The steps of `_plate_cell_slices` / `_plate_partition_slices`, one
    # argument at a time.
    raw = Dict{Int,Symbol}()
    for (position, arg) in enumerate(plate_args)
        (position in atomic || haskey(pushed_lanes, position)) && continue
        raw[position] = gensym(:cell_raw)
        push!(body.args, Expr(:(=), raw[position],
            Expr(:call, GlobalRef(Base, :broadcastable), arg)))
    end
    cell = gensym(partition ? :partition_rows : :cell_position)
    axes = Any[haskey(pushed_lanes, position) ?
        _cell_shape!(windows, pushed_lanes[position]) :
        Expr(:call, GlobalRef(Base, :axes), raw[position])
        for position in eachindex(plate_args) if !(position in atomic)]
    shape = Expr(:call, GlobalRef(@__MODULE__, :_plate_broadcast_shape),
        Expr(:tuple, axes...))
    domain = Expr(:call, GlobalRef(@__MODULE__, :_plate_require_axes), shape)
    if partition
        push!(body.args, Expr(:(=), cell,
            Expr(:call, GlobalRef(@__MODULE__, single ? :_partition_row : :_partition_rows),
                 index_arg)))
        cells = windows === nothing ? nothing : _partition_cells_arguments(windows, recipe)
        push!(body.args, cells === nothing ?
            Expr(:call, GlobalRef(@__MODULE__, :_partition_check_rows), domain, cell) :
            Expr(:call, GlobalRef(@__MODULE__, :_partition_check_rows), domain, cell, cells...))
        row = cell
    else
        push!(body.args, Expr(:(=), cell,
            Expr(:call, GlobalRef(@__MODULE__, :_plate_cell_position), domain, index_arg)))
        row = isempty(pushed_lanes) ? nothing : _cell_bind!(windows, :cell_row,
            Expr(:call, GlobalRef(Base, :getindex), cell, 1))
    end
    slices = Any[]
    footprint_programs = Pair{Int,Any}[]
    lane_rows = Dict{Int,Symbol}()
    for (position, arg) in enumerate(plate_args)
        if position in atomic
            push!(slices, arg)
            continue
        end
        if haskey(pushed_lanes, position)
            value = pushed_lanes[position]
            # At one `Int` row (a cell, a one-cell partition) the lane may be a
            # number, taken as its one-element vector (`_cell_lane_one`).
            one = !partition || single
            one && push!(windows.one, row)
            lane_rows[position] = _cell_request!(windows, value,
                _cell_bind_row!(windows, row,
                    Expr(:call, GlobalRef(@__MODULE__, :_cell_leaf_row),
                        _cell_shape!(windows, value), row)); scalar = one)
            push!(slices, nothing)
            continue
        end
        slice = gensym(:cell_argument)
        # A lane viewing a vector at a range reads that vector at the positions
        # of its rows, which a partition's plan computes (`_cell_lane_range_rows`).
        served = partition && !single ?
            _cell_lane_range_rows(windows, plate_values[position], cell) : nothing
        push!(body.args, Expr(:(=), slice, served !== nothing ? served : partition ?
            Expr(:call, GlobalRef(@__MODULE__, :_cell_row_slice), raw[position], cell) :
            Expr(:call, GlobalRef(@__MODULE__, :_plate_cell_slice), raw[position], cell)))
        push!(slices, slice)
        windows === nothing || _footprint_record!(
            canon_id(windows.pushdowns.graph, plate_values[position].id),
            partition ? :rows : :cell, cell)
    end
    # The footprint of the shared arguments: a capture of a value not computed
    # at rows is read at its positions, any other shared argument whole; the
    # index (or rows) argument is read whole. A capture read at a pushed lane's
    # element has no positions until that lane is taken: like its value read,
    # it is recorded after the windows (`_lower_authored_plate_cells!`).
    footprint_captures = Tuple{ValueId,Int,Int}[]
    # The plate reads these, so a guarded member records them under its guard.
    _footprint_recording() && windows !== nothing &&
            _cell_forced(windows, _cell_member_force(windows, recipe.id, true)) do
        d = windows.pushdowns
        _footprint_record!(canon_id(d.graph, first(recipe.inputs).id), :whole, nothing)
        positions = get(d.captures, recipe.id, Dict{Int,Vector{Tuple{Int,Int}}}())
        for (position, value) in enumerate(plate_values)
            position in atomic || continue
            cid = canon_id(d.graph, value.id)
            cid in d.pushed && continue
            if haskey(positions, position)
                for (batched, via) in positions[position]
                    if haskey(pushed_lanes, batched) || (via != 0 && haskey(pushed_lanes, via))
                        push!(footprint_captures, (cid, batched, via))
                        continue
                    end
                    _footprint_record_capture!(d, cid, _cell_capture_element(slices[batched],
                        via == 0 ? nothing : slices[via]; rows = partition))
                end
            else
                program = _footprint_capture_program(plate.kernel.plan, position,
                    (plate, plate_values, windows);
                    captured = _footprint_captured_fits(plate, plate_values, position,
                        v -> get(d.types, canon_id(d.graph, v.id), valtype(v))))
                if program === nothing
                    _footprint_record!(cid, :whole, nothing)
                else
                    push!(footprint_programs, position => program)
                end
            end
        end
    end
    captures = Tuple{Int,ValueId,Vector{Tuple{Int,Int}}}[]
    if windows !== nothing
        # Its own name: `d` above is captured by a closure and so boxed, and
        # `sort!` of its untyped captures is invalidated by a package adding
        # `sort!` methods, such as Pkg (`construction_iteration.jl`).
        pushdowns = windows.pushdowns::_CellPushdowns
        for (position, reads) in sort!(collect(get(pushdowns.captures, recipe.id,
                Dict{Int,Vector{Tuple{Int,Int}}}())); by = first)
            value = canon_id(pushdowns.graph, plate_values[position].id)
            value in pushdowns.pushed && push!(captures, (position, value, reads))
        end
    end
    (; plate, atomic, plate_values, partition, single, pushed_lanes, cell, slices, lane_rows,
       captures, footprint_programs, footprint_captures, lhs)
end

# ---------------------------------------------------------------------------
# Plate programs: each top-level plate loop of a prepared body in a function of
# its own.
#
# Compiled within a body that holds other large plate loops, a loop that
# vectorizes alone ran scalar: LLVM duplicated the first loop of the body to
# vectorize it and left the next ones as they were. An RKPPL program with
# Normal likelihoods over 2000 rows each took 0.22–0.30 ns per row and
# likelihood with one likelihood, 0.69–0.70 with two and 1.13–1.21 with eight
# (snag `sampler-type-dif-ea945700`). In a function of its own every loop
# compiles as a lone loop does: 0.20–0.25 ns at every count.
#
# The plate lowering marks each top-level plate's cell work (`_PlateBlock`)
# when asked to (`plate_programs`, set by `_prepare_plan_body`): the
# invariants and the cell loop, under the guard that the domain has cells
# (`_lower_authored_plate_loop_native!`), together with the preparation of the
# arguments only the cells read. The plate's setup (its arguments, axes, element
# type, buffer and total seed) and its result stay in the body, so a plate
# whose domain is empty, such as a branch arm no row takes, calls no program.
# A plate whose rows a shared branch selects marks each copy of its cells the
# same way, with the decision around them
# (`_lower_plate_shared_branch_arms!`). A plate lowered another way is marked
# whole. Once the
# whole body is lowered, `_extract_plate_programs` records each marked block
# as a `_PlateProgram` (a lone program is inlined when compiled): a function over the names the block reads
# that the body binds, with each literal `__callables__[k]` and
# `__constants__[k]` it reads passed as an argument of its own, returning the
# names the block binds that the rest of the body reads. A name both bind,
# such as the running total, enters and leaves. `_compile` compiles each
# `_PlateProgram` as it compiles the body, behind a `_PlateCall`; ordinary AD
# differentiates the body with the programs inline (`_ad_inline_plate_programs`).

# The first statement of a marked plate block. `condition`, when not
# `nothing`, is the expression under which the block's program runs: the
# lowering left the block unguarded, which as inline code it needs no guard.
struct _PlateBlock
    condition::Any
    axes::Union{Symbol,Nothing}   # the body's name for the plate's axes, if known
end

# Embedded plans rename their locals before plate programs are extracted.
# These markers refer to those same locals although they are not Expr nodes.
function _rewrite_embedded(block::_PlateBlock, names::Dict{Symbol,Any}, op_offset::Int)
    _PlateBlock(_rewrite_embedded(block.condition, names, op_offset),
        block.axes === nothing ? nothing : get(names, block.axes, block.axes))
end

"""
    _PlateProgram(ast)

A plate loop's own function (`ast`, a function expression), called in a
lowered body where the plate's statements stood. `_compile` replaces it with
the compiled function; `code_expr` prints its code.
"""
struct _PlateProgram
    ast::Expr
    # The body's name for the plate's axes when the program is the plate's cell
    # work (`_PlateBlock`), else `nothing`; see `_inline_plate_programs`.
    axes::Union{Symbol,Nothing}
    # Retain a lone plate's boundary for later AD preparation without adding
    # a call to its ordinary primal or ordinary reverse.
    always_inline::Bool
end
_PlateProgram(ast::Expr) = _PlateProgram(ast, nothing)
_PlateProgram(ast::Expr, axes) = _PlateProgram(ast, axes, false)
function _rewrite_embedded(program::_PlateProgram, names::Dict{Symbol,Any}, op_offset::Int)
    # The function has its own scope; only its caller's axes name moves. A
    # program that receives the whole operation table (`_plate_hoist_guard_call`)
    # reads its entries by position, and those move with the embedded body. So
    # do the positions its inline statements' locals carry
    # (`_inline_local_name`).
    signature, body = program.ast.args
    own = Dict{Symbol,Any}()
    for name in _local_symbols!(Set{Symbol}(), body)
        _inline_local_index(name) === nothing ||
            (own[name] = _inline_shifted_local(name, op_offset))
    end
    _PlateProgram(Expr(program.ast.head, signature, _rewrite_embedded(body, own, op_offset)),
        program.axes === nothing ? nothing : get(names, program.axes, program.axes),
        program.always_inline)
end
Base.show(io::IO, program::_PlateProgram) = print(io, '(', program.ast, ')')
Base.:(==)(a::_PlateProgram, b::_PlateProgram) =
    a.ast == b.ast && a.axes === b.axes && a.always_inline === b.always_inline
Base.hash(program::_PlateProgram, h::UInt) =
    hash(program.ast, hash(program.axes, hash(program.always_inline, hash(_PlateProgram, h))))
# A plate program is a value: nothing changes its expression once it is built.
# A deep copy of a body keeps the program itself, so the copy compares equal on
# Julia 1.13, whose `Expr` comparison takes a leaf that is not an expression by
# identity (`===`) rather than by `==`.
Base.deepcopy_internal(program::_PlateProgram, ::IdDict) = program

"""
    _PlateCall(program)

A compiled plate program as the body calls it: a call never inlined, with each
operand a positional argument of its own, entering the generated body as
`_native_body_call_expr` does. A runtime-generated function's own call method
packs its operands into one argument tuple on every call, and native Enzyme
Reverse (the registered release) refuses a bound array stored there beside an
active value (`EnzymeRuntimeActivityError`, ReactiveKernelsPPL
`test_precompiled_build.jl`).
"""
struct _PlateCall{F}
    program::F
end
# One method per operand count and program type (`_native_body_call_expr`
# below): a `Vararg` method would take its operands as one tuple again, and a
# generated one's generator marks its arguments `@nospecialize`, which Julia
# refuses past 32 with a warning.
const _PLATE_CALL_MAX_ARGUMENTS = 64

_plate_block(block::Expr, condition = nothing, axes = nothing) =
    Expr(:block, _PlateBlock(condition, axes), block.args...)
_is_plate_block(node) = node isa Expr && node.head === :block &&
    !isempty(node.args) && first(node.args) isa _PlateBlock
_has_plate_block(node) = _is_plate_block(node) ||
    node isa Expr && node.head !== :quote && any(_has_plate_block, node.args)

# The children of `node` that evaluate. A named-tuple field's or a keyword's name
# is a label, neither read nor bound: a cell's `(location = m, scale = s)` assigns
# no `location`, so no program may return one (todo `0xiwc52`).
# Marker expressions evaluate none of their arguments: `Expr(:inbounds, :pop)`
# ends an `@inbounds` block and reads no `pop`, nor does `Expr(:meta, :inline)`
# read `inline`. Counted as reads, a model value of that name became a
# parameter of an earlier plate program, read before it was bound (todo 0v70ahy).
const _PROGRAM_MARKER_HEADS = (:inbounds, :meta, :loopinfo, :boundscheck, :line,
    :inert, :aliasscope, :popaliasscope, :code_coverage_effect)
function _program_evaluated(node::Expr)
    node.head in _PROGRAM_MARKER_HEADS && return ()
    node.head === :kw && return node.args[2:end]
    node.head === :tuple || return node.args
    Any[arg isa Expr && arg.head === :(=) ? arg.args[2] : arg for arg in node.args]
end

# Every occurrence of a symbol in `node`, in order, passed to `f`; quoted data
# and the block `skip` are left out.
function _program_each_symbol(f, node, skip = nothing; declarations::Bool = true)
    if node isa Symbol
        f(node)
    elseif node isa Expr && node.head !== :quote && node !== skip
        if node.head === :local && !declarations
            # A declaration names its variable without reading it; its type
            # annotation and the value it starts with are read.
            for target in node.args
                if target isa Expr && target.head === :(=)
                    _program_each_symbol(f, target.args[2], skip; declarations)
                    target = target.args[1]
                end
                target isa Expr && target.head === :(::) &&
                    foreach(arg -> _program_each_symbol(f, arg, skip; declarations),
                            target.args[2:end])
            end
            return nothing
        end
        for arg in _program_evaluated(node)
            _program_each_symbol(f, arg, skip; declarations)
        end
    end
    nothing
end
# Every symbol `node` names, in first-occurrence order (`_program_each_symbol`).
function _program_symbols!(found::Vector{Symbol}, seen::Set{Symbol}, node, skip = nothing;
                           declarations::Bool = true)
    _program_each_symbol(node, skip; declarations) do name
        name in seen || (push!(seen, name); push!(found, name))
    end
    found
end

# How often each name occurs: `push!` counts one occurrence, indexing reads a
# count. It collects with `_program_bound!` and `_program_each_symbol`.
struct _ProgramNameCounts
    counts::Dict{Symbol,Int}
end
_ProgramNameCounts() = _ProgramNameCounts(Dict{Symbol,Int}())
Base.push!(c::_ProgramNameCounts, name::Symbol) =
    (c.counts[name] = get(c.counts, name, 0) + 1; c)
Base.getindex(c::_ProgramNameCounts, name::Symbol) = get(c.counts, name, 0)
function _program_symbol_counts(node; declarations::Bool = true)
    counts = _ProgramNameCounts()
    _program_each_symbol(name -> push!(counts, name), node; declarations)
    counts
end

# The names `node` binds: assignment targets, loop and `let` variables, and,
# with `declarations`, names declared `local` without a value. `found` is a set
# or `_ProgramNameCounts`.
function _program_bound!(found, node, skip = nothing; declarations::Bool = true)
    node isa Expr && node.head !== :quote && node !== skip || return found
    if node.head === :(=)
        _program_bound_target!(found, node.args[1])
    elseif node.head === :local && declarations
        foreach(arg -> _program_bound_target!(found, arg), node.args)
    end
    for arg in _program_evaluated(node)
        _program_bound!(found, arg, skip; declarations)
    end
    found
end
_program_bound_target!(found, name::Symbol) = push!(found, name)
function _program_bound_target!(found, target::Expr)
    if target.head === :(::)
        _program_bound_target!(found, target.args[1])
    elseif target.head === :tuple
        foreach(arg -> _program_bound_target!(found, arg), target.args)
    elseif target.head === :(=)
        _program_bound_target!(found, target.args[1])
    end
    found
end
_program_bound_target!(found, _) = found

# When evaluation of a body reaches each of its plate blocks, and when its
# bindings and `local` declarations complete, from one walk of the body. What
# evaluation runs before it reaches a block is exactly the subtrees the walk
# completes before it enters the block, so one walk answers, for every block,
# what one walk of the body per block answered before. That made plate
# program extraction quadratic in the number of plates.
struct _ProgramDeclarations
    done::Vector{Int}      # completion of each `local` declaration of the name, ascending
    target::Vector{Any}    # the latest-entered declaration among those completed by then
    entered::Vector{Int}   # and when the walk entered it
end
struct _ProgramTimeline
    entered::IdDict{Expr,Int}      # when the walk first enters each plate block
    occurrences::IdDict{Expr,Int}  # how often each plate block occurs in the body
    bound::Dict{Symbol,Int}        # when a binding of each name first completes
    declared::Dict{Symbol,_ProgramDeclarations}
end
function _program_timeline(body)
    timeline = _ProgramTimeline(IdDict{Expr,Int}(), IdDict{Expr,Int}(),
                                Dict{Symbol,Int}(), Dict{Symbol,_ProgramDeclarations}())
    _program_timeline!(timeline, body, Ref(0), Set{Symbol}())
end
function _program_timeline!(t::_ProgramTimeline, node, clock, names::Set{Symbol})
    node isa Expr && node.head !== :quote || return t
    entered = clock[] += 1
    if _is_plate_block(node)
        get!(t.entered, node, entered)
        t.occurrences[node] = get(t.occurrences, node, 0) + 1
    end
    for arg in _program_evaluated(node)
        _program_timeline!(t, arg, clock, names)
    end
    done = clock[] += 1
    if node.head === :(=)
        # A binding as `_program_bound!` reads it, without declarations.
        for name in _program_bound_target!(empty!(names), node.args[1])
            get!(t.bound, name, done)
        end
    elseif node.head === :local
        for target in node.args
            name = _program_parameter(target)
            name === nothing && continue
            d = get!(() -> _ProgramDeclarations(Int[], Any[], Int[]), t.declared, name)
            latest = isempty(d.entered) || entered >= last(d.entered)
            push!(d.done, done)
            push!(d.target, latest ? target : last(d.target))
            push!(d.entered, latest ? entered : last(d.entered))
        end
    end
    t
end
# Whether the body binds `name` before evaluation reaches `block`.
_program_bound_before(t::_ProgramTimeline, block::Expr, name::Symbol) =
    get(t.bound, name, typemax(Int)) < t.entered[block]
# The last `local` declaration of `name` the body makes before evaluation
# reaches `block`, or `nothing`: a cell loop's carried state
# (`_plate_lane_branch_slots!`), say, which the loop assigns and must outlive
# one iteration.
function _program_declared_before(t::_ProgramTimeline, block::Expr, name::Symbol)
    d = get(t.declared, name, nothing)
    d === nothing && return nothing
    k = searchsortedlast(d.done, t.entered[block])
    k == 0 ? nothing : d.target[k]
end

_program_parameter(arg::Symbol) = arg
_program_parameter(arg::Expr) = arg.head === :(::) ? _program_parameter(arg.args[1]) : nothing
_program_parameter(arg) = nothing

# `node` with each literal table read, `__callables__[k]` or `__constants__[k]`,
# replaced by its argument name in `slots` (assigned in first-occurrence order).
# A plate program receives the entries it reads, never a whole table: a
# differentiated body passes its bound arrays as operands of their own
# (`_externalize_bound_array_call`), which a table read inside an already
# compiled program would not see.
# `caches` gives each `__caches__[k]` an argument of its own as well; otherwise
# a program that reads one receives the table.
function _program_slot_arguments(node, slots::Vector{Pair{Expr,Symbol}}; caches::Bool = false)
    callable = _callable_slot(node)
    constant = callable === nothing ? _constant_slot(node) : nothing
    cache = caches ? _cache_slot(node) : nothing
    if callable !== nothing || constant !== nothing || cache !== nothing
        index = findfirst(pair -> first(pair) == node, slots)
        if index === nothing
            name = callable !== nothing ? Symbol("##plate_callable#", callable) :
                constant !== nothing ? Symbol("##plate_constant#", constant) :
                Symbol("##plate_cache#", cache)
            push!(slots, copy(node) => name)
            index = length(slots)
        end
        return last(slots[index])
    end
    node isa Expr || return node
    node.head === :quote && return node
    Expr(node.head, Any[_program_slot_arguments(arg, slots; caches) for arg in node.args]...)
end

# The first statement of a least-squares region's row arm (`_ls_region_program`),
# the arm a fit that binding refuses runs. A plate in it keeps its program's
# call even where it is the body's only plate (`always_inline`): inlined, it put
# the rows in one function with the statistics arm, and a refused fit with 919
# rows took 1.29 times the gradient instructions of the same model without
# bound statistics, against 0.62 as a call (todo 1hg7pjd). A taken fit never
# reaches the call. A line node passes embedding and every walker unchanged; a
# pass that drops line nodes leaves the plate inline.
const _LS_ARM_MARK = LineNumberNode(0, Symbol("#least-squares-arm"))
_ls_arm_block(statements) = Expr(:block, _LS_ARM_MARK, statements...)
_is_ls_arm_block(node) = node isa Expr && node.head === :block &&
    !isempty(node.args) && first(node.args) == _LS_ARM_MARK
# A region whose statistics' arm can leave for its row arm (`_ls_refusable`): the
# row arm stands behind the statistics' arm, first in the last statement's `if`.
const _LS_REGION_MARK = LineNumberNode(0, Symbol("#least-squares-region"))
_ls_region_block(statements) = Expr(:block, _LS_REGION_MARK, statements...)
_is_ls_region_block(node) = node isa Expr && node.head === :block &&
    !isempty(node.args) && first(node.args) == _LS_REGION_MARK

# `ast` with each marked plate block (`_PlateBlock`) a call of its own
# `_PlateProgram`, or its statements inline where it rebinds a name the rest of
# the body binds.
function _extract_plate_programs(ast::Expr, captures = (); inline_single::Bool = false,
                                 caches::Bool = false)
    ast.head in (:function, :->) && length(ast.args) == 2 &&
        ast.args[1] isa Expr && ast.args[1].head === :tuple || return ast
    parameters = Set{Symbol}(captures)
    for arg in ast.args[1].args
        name = _program_parameter(arg)
        name === nothing || push!(parameters, name)
    end
    blocks = Expr[]
    arm_blocks = Base.IdSet{Expr}()   # the plate blocks of a row arm (`_ls_arm_block`)
    collect_blocks(node, arm = false) = node isa Expr && node.head !== :quote &&
        (_is_plate_block(node) ? (push!(blocks, node); arm && push!(arm_blocks, node)) :
         foreach(n -> collect_blocks(n, arm || _is_ls_arm_block(node)), node.args))
    collect_blocks(ast.args[2])
    isempty(blocks) && return ast
    single_plate = _program_plate_count(ast.args[2]) == 1
    replacements = IdDict{Expr,Any}()
    body = ast.args[2]
    # What each block asks of the rest of the body, from one walk of it
    # (`_program_timeline`). A name occurs outside a block when the body
    # holds more of its occurrences than the block's occurrences do.
    timeline = _program_timeline(body)
    body_bound = _program_bound!(_ProgramNameCounts(), body; declarations = false)
    body_used = _program_symbol_counts(body; declarations = false)
    for block in blocks
        statements = block.args[2:end]
        inside = _program_bound!(Set{Symbol}(), block)
        times = timeline.occurrences[block]
        block_bound = _program_bound!(_ProgramNameCounts(), block; declarations = false)
        # A name the rest of the body only declares is not a result: a cell
        # loop's lane slot, declared before the plate and assigned only when
        # a lane computes it, would otherwise be read on return unassigned.
        block_used = _program_symbol_counts(block; declarations = false)
        # A name the body binds and the block rebinds, such as a plate's
        # running total, enters the program as an argument and leaves it as a
        # result. A rebound parameter of the body keeps the block inline.
        if !isdisjoint(inside, parameters)
            replacements[block] = Expr(:block, statements...)
            continue
        end
        outputs = Symbol[name for name in
                         _program_symbols!(Symbol[], Set{Symbol}(), block)
                         if name in inside && body_used[name] > times * block_used[name]]
        slots = Pair{Expr,Symbol}[]
        rewritten = Any[_program_slot_arguments(statement, slots; caches) for statement in statements]
        # A name the body declares and the block assigns, but which no
        # assignment binds before it, is declared again at the program's own
        # function scope, where the block's loop would otherwise make it a
        # local of one iteration.
        redeclared = Any[]
        for name in _program_symbols!(Symbol[], Set{Symbol}(), block)
            target = _program_declared_before(timeline, block, name)
            target !== nothing && name in inside &&
                !_program_bound_before(timeline, block, name) &&
                push!(redeclared, Expr(:local, target))
        end
        reads = _program_symbols!(Symbol[], Set{Symbol}(),
                                  Expr(:block, redeclared..., rewritten...))
        free = Symbol[name for name in reads
                      if name in inside ? _program_bound_before(timeline, block, name) :
                         name in parameters || body_bound[name] > times * block_bound[name]]
        # Past `_PLATE_CALL_MAX_ARGUMENTS` operands a call would need one
        # argument tuple again (`_PlateCall`): such a block stays inline.
        if length(free) + length(slots) > _PLATE_CALL_MAX_ARGUMENTS
            replacements[block] = Expr(:block, statements...)
            continue
        end
        result = isempty(outputs) ? nothing :
            length(outputs) == 1 ? only(outputs) : Expr(:tuple, outputs...)
        program = _PlateProgram(Expr(:function,
            Expr(:tuple, free..., (last(pair) for pair in slots)...),
            Expr(:block, redeclared..., rewritten..., result)),
            first(block.args).axes, single_plate && !(block in arm_blocks))
        call = Expr(:call, program, free..., (copy(first(pair)) for pair in slots)...)
        call = isempty(outputs) ? call :
            Expr(:(=), length(outputs) == 1 ? only(outputs) : Expr(:tuple, outputs...), call)
        condition = first(block.args).condition
        replacements[block] = condition === nothing ? call :
            Expr(:if, condition, Expr(:block, call))
    end
    replace_blocks(node) = node isa Expr && node.head !== :quote ?
        get(replacements, node) do
            Expr(node.head, Any[replace_blocks(arg) for arg in node.args]...)
        end : node
    extracted = Expr(ast.head, ast.args[1], replace_blocks(ast.args[2]))
    inline_single && single_plate ?
        _inline_plate_programs(extracted; expand = _inline_native_plate_program) : extracted
end

# Mutually exclusive versions of one plate do not add a second plate to a
# call. Count the largest path through branches, so retaining an optimized
# and a literal arm preserves the original single-plate inlining choice.
# The result is declared and `_sum_of` is a loop: a package that extends `sum` for its own values
# would else discard the compiled code of all callers (test_nonallocating_image_invalidation.jl).
_program_plate_count(node) = 0
function _program_plate_count(node::Expr)::Int
    node.head === :quote && return 0
    _is_plate_block(node) && return 1
    if _is_ls_region_block(node)
        _, rows, rest = last(node.args).args
        return max(_program_plate_count(rows), _program_plate_count(rest) +
            _sum_of(_program_plate_count, @view node.args[2:end-1]))
    end
    if node.head in (:if, :elseif)
        return _program_plate_count(node.args[1]) +
            maximum(_program_plate_count, node.args[2:end]; init = 0)
    end
    _sum_of(_program_plate_count, node.args)
end

# `node` with each call of a `_PlateProgram` replaced by that program's
# statements over the call's arguments: the body `_extract_plate_programs` was
# given, the guard of a program's call kept. Ordinary AD differentiates this
# body (`_ad_inline_plate_programs`).
function _inline_plate_programs(ast; expand = _plate_program_or_inline)
    declared = Set{Symbol}()
    _program_local_declarations!(declared, ast)
    _inline_plate_programs(ast, declared, expand, Set{Symbol}())
end
# `inlined` collects the typed locals of the programs inlined so far. A body
# holds one program several times where it holds copies of a scan step (its
# first step and its loop, say). Inline, two copies can share a scope, so a
# later one names its typed locals afresh. A program's results keep the names
# the body reads.
function _inline_plate_programs(node, declared::Set{Symbol}, expand, inlined::Set{Symbol})
    node isa Expr || return node
    node.head === :quote && return node
    call = node.head === :(=) ? node.args[2] : node
    if call isa Expr && call.head === :call && first(call.args) isa _PlateProgram
        expanded = expand(node, call, declared)
        results = last((first(call.args)::_PlateProgram).ast.args[2].args)
        typed = filter!(name -> !_mentions_symbol(results, name),
                        _typed_local_names!(Set{Symbol}(), expanded))
        repeated = intersect(typed, inlined)
        union!(inlined, typed)
        return _rename_locals(expanded, repeated)
    end
    Expr(node.head, Any[_inline_plate_programs(arg, declared, expand, inlined)
                        for arg in node.args]...)
end
# A program over a plate's cells is differentiated through its call when the
# plate has many cells and inline when it has few: through the call its loop
# vectorizes in the gradient as in the primal, while each call costs native
# Reverse a fixed amount that a small plate does not repay (snag
# `sampler-type-dif-ea945700`). A program whose axes the body does not name
# (a whole plate lowered another way) stays inline.
function _plate_program_or_inline(node::Expr, call::Expr, declared::Set{Symbol})
    inline = _inline_plate_program(call, declared)
    program = first(call.args)::_PlateProgram
    program.always_inline && return inline
    axes = program.axes
    axes === nothing && return inline
    Expr(:if, Expr(:call, GlobalRef(@__MODULE__, :_plate_ad_inline), axes), inline, node)
end
const _PLATE_AD_PROGRAM_CELLS = 64
@inline _plate_ad_inline(axes) = length(CartesianIndices(axes)) < _PLATE_AD_PROGRAM_CELLS

# A program declares again a name the body declares (`_extract_plate_programs`);
# inline, the body's own declaration stands, and a second typed one would not
# compile.
function _inline_plate_program(call::Expr, declared::Set{Symbol})
    program = first(call.args)::_PlateProgram
    parameters = program.ast.args[1].args
    mapping = Dict{Symbol,Any}()
    for (parameter, argument) in zip(parameters, call.args[2:end])
        parameter === argument || (mapping[parameter] = argument)
    end
    redeclaration(statement) = statement isa Expr && statement.head === :local &&
        all(target -> _program_parameter(target) in declared, statement.args)
    statements = Any[statement for statement in program.ast.args[2].args[1:end-1]
                     if !redeclaration(statement)]
    Expr(:block, Any[_substitute_symbols(statement, mapping) for statement in statements]...)
end
# The names `node` declares `local`, outside its plate programs.
function _program_local_declarations!(found::Set{Symbol}, node)
    node isa Expr && node.head !== :quote || return found
    if node.head === :local
        for target in node.args
            name = _program_parameter(target)
            name === nothing || push!(found, name)
        end
    end
    for arg in node.args
        _program_local_declarations!(found, arg)
    end
    found
end
_substitute_symbols(node::Symbol, mapping) = get(mapping, node, node)
_substitute_symbols(node::Expr, mapping) = node.head === :quote ? node :
    Expr(node.head, Any[_substitute_symbols(arg, mapping) for arg in node.args]...)
_substitute_symbols(node, mapping) = node
_mentions_symbol(node::Symbol, name::Symbol) = node === name
_mentions_symbol(node::Expr, name::Symbol) =
    node.head !== :quote && any(arg -> _mentions_symbol(arg, name), node.args)
_mentions_symbol(node, name::Symbol) = false
_mentioned_symbols!(found::Set{Symbol}, node::Symbol) = push!(found, node)
function _mentioned_symbols!(found::Set{Symbol}, node::Expr)
    node.head === :quote && return found
    foreach(arg -> _mentioned_symbols!(found, arg), node.args)
    found
end
_mentioned_symbols!(found::Set{Symbol}, node) = found

_has_plate_programs(node) = node isa _PlateProgram ||
    node isa Expr && node.head !== :quote && any(_has_plate_programs, node.args)

# Only branch_arms = :all retains the axes of a plate's cell program. Read
# that choice from the prepared body, even outside the keyword's scope.
_has_all_arm_plates(node::_PlateProgram) = node.axes !== nothing
_has_all_arm_plates(node) = node isa Expr && node.head !== :quote &&
    any(_has_all_arm_plates, node.args)

_has_inline_plate_programs(node::_PlateProgram) = node.always_inline
_has_inline_plate_programs(node) = node isa Expr && node.head !== :quote &&
    any(_has_inline_plate_programs, node.args)
_inline_native_plate_program(node, call, declared) =
    (first(call.args)::_PlateProgram).always_inline ?
        _inline_plate_program(call, declared) : node

# `ast` with each `_PlateProgram` compiled as `_compile` compiles `ast`.
function _compile_plate_programs(ast, context::Module, native_context::GlobalRef;
                                 vector_tails::Bool = true)
    ast isa _PlateProgram &&
        return _PlateCall(_compile(_shared_plate_ast(ast), context, native_context; vector_tails))
    ast isa Expr || return ast
    ast.head === :quote && return ast
    Expr(ast.head, Any[_compile_plate_programs(arg, context, native_context; vector_tails)
                       for arg in ast.args]...)
end

# A comprehension or generator in a compiled body is a closure, which
# `RuntimeGeneratedFunctions` turns into an opaque closure; Julia refuses to
# expand a generated function whose code holds one while a package image is
# generated ("Impossible to correctly handle OpaqueClosure inside @generated
# returned during precompile process."). A partition plan whose bookkeeping
# sits behind a label-only guard caches it in a comprehension
# (`_partition_guarded_plan`), so such a plan could be neither typed nor
# computed in a downstream workload (snag `partition-plan-o-1d9db0fc`).
# `_compile` therefore lifts each comprehension and generator at the body's
# function scope whose element reads the body's locals and writes none of
# them: the element becomes a program of its own over those locals and the
# iteration variable (`_PlateProgram`, compiled with the body), and the body
# iterates `_ComprehensionElement`, which calls it with the locals' current
# values. A comprehension is `collect` of that generator, as Julia lowers it,
# so its element type, also when it has no elements, is the program's
# inferred return type. Every other closure is left as written.
struct _ComprehensionElement{F,C<:Tuple}
    program::F
    captures::C
end
@inline (element::_ComprehensionElement)(x) =
    getfield(element, :program)(getfield(element, :captures)..., x)
# An element reading more locals than a program call takes operands
# (`_PLATE_CALL_MAX_ARGUMENTS`) receives them as one tuple, which its program
# unpacks into those locals first. A guarded partition plan of a wide model
# reads well over a hundred (109 and 175 in one real plan), and left as a
# closure it failed while an image was generated (snag
# `partition-plan-o-f7bf3fd9`).
struct _PackedComprehensionElement{F,C<:Tuple}
    program::F
    captures::C
end
@inline (element::_PackedComprehensionElement)(x) =
    getfield(element, :program)(getfield(element, :captures), x)

_has_generator(node) = node isa Expr && node.head !== :quote &&
    (node.head === :generator || any(_has_generator, node.args))

# Heads whose arguments the lift leaves as written at function scope: a new
# scope (whose locals the lift does not track), quoted or macro syntax, and
# the forms whose generator is syntax (a nested `for` and a typed
# comprehension).
const _LIFT_OPAQUE_HEADS = (:let, :for, :while, :try, :->, :function, :do, :macrocall,
    :module, :struct, :macro, :toplevel, :quote, :inert, :meta, :flatten,
    :typed_comprehension)
# An assignment that defines a function (`f(x) = …`), whose body is a scope.
_lift_function_definition(target) = Meta.isexpr(target, (:call, :where))

# `ast`, a function expression, with each comprehension and generator lifted
# where `_lift_generator` can.
function _lift_comprehensions(ast::Expr)
    ast.head in (:function, :->) && length(ast.args) == 2 &&
        ast.args[1] isa Expr && ast.args[1].head === :tuple || return ast
    _has_generator(ast.args[2]) || return ast
    visible = Set{Symbol}()
    for arg in ast.args[1].args
        name = _program_parameter(arg)
        name === nothing || push!(visible, name)
    end
    Expr(ast.head, ast.args[1], _lift_comprehensions!(ast.args[2], visible))
end
# `node` at the body's function scope, its statements in evaluation order;
# `visible` holds the parameters and the locals bound before `node`.
function _lift_comprehensions!(node, visible::Set{Symbol})
    node isa Expr || return node
    head = node.head
    head in _LIFT_OPAQUE_HEADS && return node
    if head === :comprehension && length(node.args) == 1 &&
            Meta.isexpr(node.args[1], :generator)
        lifted = _lift_generator(node.args[1], visible)
        return lifted === nothing ? node : Expr(:call, GlobalRef(Base, :collect), lifted)
    elseif head === :generator
        lifted = _lift_generator(node, visible)
        return lifted === nothing ? node : lifted
    elseif head === :(=)
        _lift_function_definition(node.args[1]) && return node
        value = _lift_comprehensions!(node.args[2], visible)
        _program_bound_target!(visible, node.args[1])
        return Expr(:(=), node.args[1], value)
    elseif head === :local
        foreach(target -> _program_bound_target!(visible, target), node.args)
        return node
    elseif head === :kw
        return Expr(:kw, node.args[1], _lift_comprehensions!(node.args[2], visible))
    elseif head === :tuple
        # A named tuple's field names are labels, not locals.
        return Expr(:tuple, Any[Meta.isexpr(arg, :(=), 2) ?
            Expr(:(=), arg.args[1], _lift_comprehensions!(arg.args[2], visible)) :
            _lift_comprehensions!(arg, visible) for arg in node.args]...)
    end
    Expr(head, Any[_lift_comprehensions!(arg, visible) for arg in node.args]...)
end

# `Base.Generator` over `gen`'s element as a program of its own, or `nothing`
# where the element cannot leave the body: more than one iteration
# specification or a filter, an element that assigns or declares a local of
# the body (a closure writes the body's variable, a lifted program its own
# copy), or a construct whose scope the walk does not follow. Past
# `_PLATE_CALL_MAX_ARGUMENTS` operands the locals travel as one tuple
# (`_PackedComprehensionElement`).
function _lift_generator(gen::Expr, visible::Set{Symbol})
    length(gen.args) == 2 || return nothing
    element, spec = gen.args
    Meta.isexpr(spec, :(=), 2) && spec.args[1] isa Symbol || return nothing
    variable = spec.args[1]
    captures = Symbol[]
    _comprehension_captures!(captures, element, visible, Set{Symbol}((variable,))) ||
        return nothing
    domain = _lift_comprehensions!(spec.args[2], visible)
    callable, parameters, body = if length(captures) + 1 <= _PLATE_CALL_MAX_ARGUMENTS
        :_ComprehensionElement, Any[captures..., variable], element
    else
        packed = gensym(:captures)
        :_PackedComprehensionElement, Any[packed, variable],
        Expr(:block, (Expr(:(=), name, Expr(:call, GlobalRef(Core, :getfield), packed, k))
                      for (k, name) in enumerate(captures))..., element)
    end
    program = _PlateProgram(Expr(:function, Expr(:tuple, parameters...), body))
    Expr(:call, GlobalRef(Base, :Generator),
         Expr(:call, GlobalRef(@__MODULE__, callable), program, Expr(:tuple, captures...)),
         domain)
end

# Push onto `found`, in first-occurrence order, the body's locals (`visible`)
# that `node` reads where no binding inside it (`shadowed`) hides them; `false`
# where `node` cannot leave the body (`_lift_generator`).
function _comprehension_captures!(found::Vector{Symbol}, node, visible::Set{Symbol},
                                  shadowed::Set{Symbol})
    if node isa Symbol
        node in visible && !(node in shadowed) && !(node in found) && push!(found, node)
        return true
    end
    node isa Expr || return true
    head = node.head
    head in _INLINE_OPAQUE_HEADS && return true
    walk(arg, hidden = shadowed) = _comprehension_captures!(found, arg, visible, hidden)
    if head === :(=)
        target = node.args[1]
        _lift_function_definition(target) && return false
        for name in _program_bound_target!(Set{Symbol}(), target)
            # A local the body binds: the closure would assign the body's
            # variable. A new name is the element's own and is never captured.
            name in visible && !(name in shadowed) && return false
        end
        Meta.isexpr(target, (:ref, :.)) && (walk(target) || return false)
        Meta.isexpr(target, :(::), 2) && (walk(target.args[2]) || return false)
        return walk(node.args[2])
    elseif head === :local
        # The element's own local, as above; a body's local declared again in
        # the element would be a new variable there and a parameter here.
        for target in node.args
            declared = Meta.isexpr(target, :(=), 2) ? target.args[1] : target
            for name in _program_bound_target!(Set{Symbol}(), declared)
                name in visible && !(name in shadowed) && return false
            end
            Meta.isexpr(declared, :(::), 2) && (walk(declared.args[2]) || return false)
            Meta.isexpr(target, :(=), 2) && (walk(target.args[2]) || return false)
        end
        return true
    elseif head === :let
        inner = copy(shadowed)
        bindings = Meta.isexpr(node.args[1], :block) ? node.args[1].args : Any[node.args[1]]
        for binding in bindings
            binding isa LineNumberNode && continue
            if Meta.isexpr(binding, :(=), 2)
                walk(binding.args[2], inner) || return false
                _program_bound_target!(inner, binding.args[1])
            else
                name = _program_parameter(binding)
                name === nothing && return false
                push!(inner, name)
            end
        end
        return walk(node.args[2], inner)
    elseif head === :generator
        length(node.args) == 2 && Meta.isexpr(node.args[2], :(=), 2) &&
            node.args[2].args[1] isa Symbol || return false
        walk(node.args[2].args[2]) || return false
        return walk(node.args[1], push!(copy(shadowed), node.args[2].args[1]))
    elseif head === :kw
        return walk(node.args[2])
    elseif head === :tuple
        return all(arg -> Meta.isexpr(arg, :(=), 2) ? walk(arg.args[2]) : walk(arg),
                   node.args)
    elseif head === :. && length(node.args) == 2 && node.args[2] isa QuoteNode
        return walk(node.args[1])
    elseif head in (:global, :const, :for, :while, :try, :->, :function, :do,
                    :macrocall, :module, :struct, :macro, :toplevel, :flatten,
                    :typed_comprehension)
        return false
    end
    all(walk, node.args)
end

# A source-typed recipe output is a Julia typed local in every native body.
# Its assignments convert and assert before downstream recipes consume it.
# Inferred Value metadata is not a declaration. Bound constants bypass the
# assignment and are validated as boundary values instead of converted here.
function _declare_typed_output!(body::Expr, value::Value, name, declared::Set{Symbol})
    name isa Symbol || return
    name in declared && return
    T = _assigned_type(value)
    T === Any && return
    push!(declared, name)
    push!(body.args, Expr(:local, Expr(:(::), name, T)))
end

# The element type of the array that the cells or steps of recipe `r` fill for
# its output, where a typed local fixes it, or `nothing`. The local holds the
# array before its entries are written, so an array of another element type
# would be converted there, from memory that no cell has set. `declared` is
# whether the lowering declares its typed locals.
_declared_buffer_eltype(declared::Bool, r::Recipe) = declared ?
    first(_declared_array_layout(_assigned_type(r, only(r.outputs)))) : nothing
# Whether no operand of a plate has axes (`plate(Ref(a))`), as its call and the
# operands' declared types show, so that it returns its only cell.
_plate_without_axes(op::_AuthoredPlateOp{K,A}, values) where {K,A} =
    _all_of(i -> i in A || valtype(values[i]) <: Number, eachindex(values))

# An unannotated outer recipe can still have a provably scalar result. RKPPL
# uses such values for synthesized distribution arguments (`1 - omega`, for
# example), and a plate must classify them as shared without asserting a
# particular numeric type or changing the authored assignment. An opt-in
# exemplar also proves array rank from the parent DAG. This reads types only;
# no recipe or sample value is evaluated to obtain evidence. `have_types`
# narrows the types of HAVE ports by value identity: a nested cell's ports are
# declared untyped, but the enclosing plate's operand types say what each cell
# receives (`_nested_cell_have_types`).
function _plate_inferred_input_types(p::Plan; exemplar_types = nothing,
                                     have_types = nothing, infer_ranks = exemplar_types !== nothing)
    g = p.graph
    # By position and through `_operand_ids`: a generator over a recipe's
    # operands is compiled once per operand tuple type.
    target = Set{ValueId}()
    for r in p.recipes
        r.op isa _AuthoredPlateOp &&
            (infer_ranks ||
             _any_of(q -> _plate_branch_operation(q.op), r.op.kernel.plan.recipes)) || continue
        operands = r.inputs::Tuple
        for position in 1:length(operands)
            v = operands[position]
            (infer_ranks || valtype(v) === Any) && push!(target, canon_id(g, getfield(v, :id)))
        end
    end
    # A region's arms (a statistics region, `_ls_region_exemplar_types`, or a
    # lazy branch's, branch_regions.jl) are lowered from its inputs, which are
    # no plate's operands here.
    if exemplar_types !== nothing
        for r in p.recipes
            _region_arms(r.op) === nothing || union!(target, _operand_ids(g, r.inputs))
        end
    end
    producer = Dict{ValueId,Recipe}()
    for r in p.recipes, id in _operand_ids(g, r.outputs)
        producer[id] = r
    end
    needed = Set{Int}()
    while !isempty(target)
        cid = pop!(target)
        recipe = get(producer, cid, nothing)
        recipe === nothing && continue
        recipe.id in needed && continue
        push!(needed, recipe.id)
        union!(target, _operand_ids(g, recipe.inputs))
    end
    have_type(v) = have_types === nothing ? valtype(v) :
        get(have_types, canon_id(g, v.id), valtype(v))
    types = Dict{ValueId,Any}(canon_id(g, v.id) =>
        (exemplar_types === nothing ? have_type(v) : exemplar_types[i])
        for (i, v) in enumerate(p.have))
    for recipe in p.recipes
        recipe.id in needed || continue
        inputs = Any[get(types, canon_id(g, v.id), Any) for v in recipe.inputs]
        # Infer a preceding plate through the same cell/body and allocation
        # analysis as the native type audit. Its semantic fallback call is not
        # the emitted program, and discarding the result type would hide scalar
        # reads from that array (such as a mixture's shared scale aliases).
        outputs = if recipe.op isa _AuthoredPlateOp && _all_of(_concrete_value_type, inputs)
            T = _checked_recipe_type!(_UninferredValue[], recipe.op, inputs, Symbol[])
            _recipe_output_types(recipe, something(T, Any))
        else
            _recipe_inferred_output_types(recipe, inputs)
        end
        for (v, output_type) in zip(recipe.outputs, outputs)
            declared = valtype(v)
            # Typed locals can convert a producer's result. Keep a narrower
            # inferred type only when it already satisfies the declaration;
            # this also covers abstract array declarations. Bound constants
            # retain their actual type, as they do in the parent lowering.
            types[canon_id(g, v.id)] =
                declared !== Any && !(recipe.op isa _BoundConstant) &&
                    !(output_type <: declared) ? declared : output_type
        end
    end
    types
end

# The types of a recipe's outputs that inference proves from its input types
# `inputs` (`Any` where an input type is unknown): bound data's own type, or
# the type Julia infers its operation returns. A plate's, a plate cell's or a
# scan's call is not inferred: it is a fallback the lowering does not run
# (`_checked_recipe_type!`).
function _recipe_inferred_output_types(recipe::Recipe, inputs)
    T = if recipe.op isa _BoundConstant
        typeof(recipe.op.value)
    elseif recipe.op isa _NonallocNestedPlate
        _runtime_call(_nested_plate_result_type, recipe.op.slot)
    elseif recipe.op isa _LoweredOnlyOp
        Any
    elseif _all_of(t -> t isa Type, inputs)
        # `_promote_op(recipe.op, inputs...)` by the one query every operation
        # type shares (`_inferred_recipe_type`): called with an operation of
        # unknown type, `_promote_op` is generated and compiled again for every
        # operation type and input types asked about. A derivative rule keeps
        # its own method, which answers with the type the rule was built with.
        recipe.op isa DerivativeRule ? _promote_op(recipe.op, inputs...) :
            something(_inferred_recipe_type(recipe.op, inputs), Union{})
    else
        Any
    end
    _recipe_output_types(recipe, T)
end

function _plate_inferred_values(g::Graph, values, scalar_types; rank_types = nothing)
    result = Any[]
    for v in values
        cid = canon_id(g, v.id)
        scalar = get(scalar_types, cid, Any)
        rank = rank_types === nothing ? Any : get(rank_types, cid, Any)
        T = if scalar isa Type && scalar !== Union{} && scalar <: Number
            scalar
        elseif rank isa Type && rank !== Union{} &&
                (rank <: AbstractVector || rank <: Tuple)
            rank
        else
            Any
        end
        push!(result, T !== Any && !(valtype(v) <: T) ?
            Value{T}(v.id, v.name, v.declaration) : v)
    end
    result
end

# `values`, the arguments of a plate in the plan `p`, with `Type` for the shared ones, at
# `atomic`, whose source gives a type, as `T` with `T = eltype(x)` or `T = float(eltype(x))`.
# `typeof(T)` is `DataType`, which leaves a cell with `T[v, 2.0]` untyped, where the same loop
# in Julia has a type (`_shared_type`). `have_types` are the types of a cell's inputs.
function _plate_type_values(p::Plan, values, atomic, have_types)
    g = p.graph
    Any[position in atomic && valtype(v) === Any && _holds_type(p, canon_id(g, v.id), have_types) ?
        Value{Type}(v.id, v.name, v.declaration) : v for (position, v) in enumerate(values)]
end
function _holds_type(p::Plan, id::ValueId, have_types)
    g = p.graph
    have = findfirst(v -> canon_id(g, v.id) == id, p.have)
    have === nothing || return valtype(p.have[have]) <: Type ||
        have_types !== nothing && get(have_types, id, Any) <: Type
    k = findfirst(r -> length(r.outputs) == 1 && canon_id(g, only(r.outputs).id) == id, p.recipes)
    k === nothing && return false
    r = p.recipes[k]
    _names_number_type(r.source) && return true
    # A call such as `float(S)` gives a type where `S` is one. Other sources end the search.
    _names_number_type(r.source, Symbol[v.name for v in r.inputs]) || return false
    _names_number_type(r.source, Symbol[v.name for v in r.inputs
        if _holds_type(p, canon_id(g, v.id), have_types)])
end

# The plate lanes a non-allocating program collects (`plate_lanes` of
# `_lower_with_ops`): each lane's slot name with the array type of its value,
# shared by every nested lowering, and the value types of the plan the current
# lowering lowers, by identity in `graph`, which type the cells and the
# spliced kernels it holds (`_plate_lane_types`).
struct _PlateLanes
    lanes::Vector{Pair{Symbol,Type}}
    types::Dict{ValueId,Any}
    graph::Graph
    _PlateLanes(lanes, types, graph) =
        new(_field(Vector{Pair{Symbol,Type}}, lanes), _field(Dict{ValueId,Any}, types),
            _field(Graph, graph))
end
# The lanes of a nested lowering of `p`, whose values have `types`.
_PlateLanes(outer::_PlateLanes, p::Plan, types::Dict{ValueId,Any}) =
    _PlateLanes(outer.lanes, types, p.graph)
# The type of `v`, a value of the plan the current lowering lowers: its
# inferred type, else its declared one.
function _plate_lane_type(lanes::_PlateLanes, v::Value)
    T = get(lanes.types, canon_id(lanes.graph, v.id), Any)
    T isa Type && T !== Any ? T : valtype(v)
end
# The value types of `p` when its HAVE values have `have_types`, and the lane
# slots of its plates other than its WANT and HAVE values (`_plate_lane_values`)
# whose type is a concrete array: a non-allocating program types each slot by
# it (`_nonallocating_program`). Any other plate allocates its output.
# `results` and `excluded`: those of `_plate_lane_values`.
function _plate_lane_types(p::Plan, have_types; results::Bool = false, excluded = ())
    computed = Dict{ValueId,Any}()
    types = _nonalloc_value_types(p, have_types, computed)
    laned = Pair{ValueId,Pair{Symbol,Type}}[]
    for v in _plate_lane_values(p; results, excluded)
        cid = canon_id(p.graph, v.id)
        A = get(computed, cid, get(types, cid, Any))
        A isa Type && A <: Array && isconcretetype(A) || continue
        push!(laned, cid => (gensym(Symbol(v.name, :_plate_lane)) => A))
    end
    types, laned
end

# `recycle` lists (value id => argument name) pairs, appended to the signature
# after the HAVE ports: each argument is `nothing` or a buffer that the value's
# authored plate or scan may fill instead of allocating its output (the
# position driver hands back the previous position's lane buffer,
# `_lower_replicated_with_ops`). Any other producer ignores it.
# `pushdowns` computes values plate cells read only at their own row inside
# those cells (`_cell_pushdowns`); a value computed there never fills its
# recycled buffer. The position driver keeps it off.
# `plate_element_types` fills a plate's buffer with the element type of its
# declared array output (`y::Vector{Float64} = plate(...)`), each cell
# converting on store, instead of converting a buffer of the cells' own type
# into the declaration afterwards.
# `type_hints` pairs logical value ids with extra type-only arguments of an
# embedded native region, in the order of those arguments. Empty coordinates can use the enclosing DAG's types;
# no sample value or scalar recipe is evaluated to discover them.
# `cell_slots` collects the lane slots that the cells of this lowering's plates
# give their own intermediates (`_plate_nested_native!`), at every nesting
# depth. They are free names of the returned AST, which its caller binds to
# `Ref{Any}` slots (`_lower_replicated_with_ops`). Every other lowering,
# including one started while this one runs, collects none.
# `cell_tables` collects, the same way, the per-cell tables of the plates at
# this lowering's own top level (`_lane_cell_take!`); a cell's own lowering
# collects those of its own plates (`_plate_nested_native!`).
# `plate_lanes` (`_PlateLanes`) collects, outside a position residual, the
# lane slots of the plates computed inside a plate's cell or inside a spliced
# prepared kernel (`_plate_nested_native!`, `_embedded_lane_statements`): a
# non-allocating program binds each to a buffer of its value's type that it
# owns (`_nonallocating_program`). Every other lowering collects none, and
# those plates allocate their outputs.
#
# Lowering recurses: plate cells, parts and partial-evaluation arms lower
# their own plans through this function, with keywords of other types.
# Inferred through, that recursion reaches Julia's recursion limit, and Julia
# 1.10 then caches the lowering for its return type only, without its code, so
# a package image that prepared a program held no compiled lowering and every
# process inferred and compiled it again at its first preparation. Behind the
# barrier each lowering is inferred on its own, and an image keeps its code.
# `_lower_with_ops_collecting` calls itself behind the same barrier. Every call
# has the same compiled body, so one direct call puts a version without code
# beside the compiled one, and Julia 1.10 enables only the former when it loads
# the image (`test_image_lowering.jl`).
# The exemplar types cross it as one vector: a tuple's type holds its length,
# so every number of HAVE values would compile the whole lowering again.
function _lower_with_ops(p::Plan; exemplar_types = nothing,
                         cell_slots::Union{Nothing,Vector{Symbol}} = nothing,
                         cell_tables::Union{Nothing,Vector{Symbol}} = nothing,
                         plate_lanes::Union{Nothing,_PlateLanes} = nothing,
                         indexed_lanes::Union{Nothing,Vector{Pair{Symbol,Symbol}}} = nothing,
                         kwargs...)
    types = exemplar_types === nothing ? nothing : Any[T for T in exemplar_types]
    depth = get(task_local_storage(), _INDEXED_INVARIANT_DEPTH, 0)
    result = task_local_storage(_INDEXED_INVARIANT_DEPTH, depth + 1) do
        task_local_storage(_CELL_TABLES, cell_tables) do
            task_local_storage(_CELL_SLOTS, cell_slots) do
                task_local_storage(_PLATE_LANES, plate_lanes) do
                    task_local_storage(_TYPE_NAMES, Symbol[]) do
                        Base.inferencebarrier(_lower_with_ops_collecting)(p; exemplar_types = types,
                            kwargs...)::Tuple{Expr,Tuple,Tuple,Tuple}
                    end
                end
            end
        end
    end
    ast, constants, callables, recipes = result
    # Analyze spliced nested cells together, so reusable indexed work moves to
    # the widest enclosing plate. Footprints and position scratch retain their
    # own read and storage protocols. `indexed_lanes` collects the names a
    # non-allocating program binds to the tables' lane slots.
    if depth == 0 && get(kwargs, :inline_embedded, true) &&
            !get(kwargs, :footprint, false) && !get(kwargs, :partition_plan, false) &&
            cell_slots === nothing && cell_tables === nothing
        ast = _lower_indexed_invariants(ast, recipes; lanes = indexed_lanes)
    end
    ast, constants, callables, recipes
end
const _CELL_SLOTS = :ReactiveKernels_cell_slots
const _CELL_TABLES = :ReactiveKernels_cell_tables
const _PLATE_LANES = :ReactiveKernels_plate_lanes
# The names of the values that hold a type and that a program's plates and scans share
# (`_scan_shared_type`).
const _TYPE_NAMES = :ReactiveKernels_type_names
const _INDEXED_INVARIANT_DEPTH = :ReactiveKernels_indexed_invariant_depth

# Whether a plate keeps per-cell tables (`_lane_cell_take!`): a plate of a
# lowering that collects them (`_CELL_TABLES`: the position residual's top
# level, or a cell of one of its plates, `_plate_nested_native!`) that stores
# its cells in a buffer of its own.
_plate_stores_cells(pointwise_lhs, into::Bool, cells::Bool) =
    get(task_local_storage(), _CELL_TABLES, nothing) !== nothing &&
    pointwise_lhs !== nothing && !into && cells

# The positions in `p.recipes` of the recipes whose value keeps a lane slot:
# each single-output producer with a destination form
# (`_replicated_lane_producer`) of a value other than an `excluded` id.
function _lane_slot_recipes(p::Plan, excluded)
    positions = Int[]
    for (position, r) in enumerate(p.recipes)
        length(r.outputs) == 1 || continue
        cid = canon_id(p.graph, only(r.outputs).id)
        cid in excluded && continue
        get(p.producer, cid, nothing) === r || continue
        _replicated_lane_producer(r) || continue
        push!(positions, position)
    end
    positions
end
_lane_slot_values(p::Plan, excluded) =
    Value[only(p.recipes[position].outputs) for position in _lane_slot_recipes(p, excluded)]

# The values of `p`, the plan of a plate's cell or of a spliced prepared kernel,
# that keep a plate lane (`plate_lanes` of `_lower_with_ops`): the output of
# each authored plate other than a WANT or HAVE of `p`. Such a value lives
# until the cell or the kernel returns, unless its result holds it, which the
# result's release (`_lane_release!`) finds out. A value a shared call keys
# stays in that call's table for the whole plate (`_shared_keyed_values`), so
# it keeps its own allocation. Every other value keeps its storage: a scan's
# history buffer, for one, would also stop the scan from being read through
# one slice (`_authored_scan_slice_demand`), which needs no buffer at all.
# With `results`, a plate that is a WANT keeps a lane too: `p` is the shared work
# of a plate's cells (`_nested_shared_regions`), whose results stay above them.
# `excluded`: values the cells key a shared call with.
function _plate_lane_values(p::Plan; results::Bool = false, excluded = ())
    g = p.graph
    excluded = Set{ValueId}(excluded)
    union!(excluded, (canon_id(g, v.id) for v in p.have), _shared_keyed_values(p))
    results || union!(excluded, (canon_id(g, v.id) for v in p.want))
    Value[only(r.outputs) for r in p.recipes
          if r.op isa _AuthoredPlateOp && length(r.outputs) == 1 &&
             !(canon_id(g, only(r.outputs).id) in excluded) &&
             get(p.producer, canon_id(g, only(r.outputs).id), nothing) === r]
end

# The plan a lowering reads after its cell rewrites, and the cells they
# window (`nothing` without): with `folds`, an additive fold over a plate first
# expressed as the sum the row passes consume (`_normalize_plate_folds`,
# plate_folds.jl), which can give a weighted fold a plate of its own; with
# `pushdowns`, the values plate cells read only at their own row computed there
# (`_cell_pushdowns`, cell_windows.jl), first outlining with `outline` the
# inline subexpressions that block that (`_cell_outlined_pushdowns`); without,
# a plate several cells read that fusion left for this lowering composed into
# those cells (`_cell_compose_shared`). `captured`: whether the target runs index
# programs that call captured functions (`_cell_captured_rewrites`).
# The lowering below, and the batching pre-pass (`_may_batch_plates`) that
# decides from the same plan without lowering it.
function _lowering_cell_rewrites(p::Plan, exemplar_types; folds::Bool, pushdowns::Bool,
                                 outline::Bool, captured::Bool = false)
    folds && (p = _normalize_plate_folds(p))
    if pushdowns
        rewrites = _CellRewrites(p, exemplar_types, outline)
        p, cells = captured ? _cell_captured_rewrites(rewrites, p) : rewrites(nothing)
        # A value a cell reads at rows but would compute whole is refused or
        # reported by name (`locality`, plate_partition.jl).
        cells === nothing || _cell_locality_check!(p, cells)
        return p, cells
    end
    _any_of(r -> r.op isa _AuthoredPlateCellOp, p.recipes) && return _cell_compose_shared(p), nothing
    p, nothing
end

# The cell rewrites of a plan, given the plates to decline (`_cell_captured_rewrites`).
struct _CellRewrites
    plan::Plan
    types::Any
    outline::Bool
end
function (c::_CellRewrites)(captured)
    c.outline && return _cell_outlined_pushdowns(c.plan; argument_types = c.types, captured)
    cells = _cell_pushdowns(c.plan; argument_types = c.types, captured)
    _cell_compose_unpushed(c.plan, cells) do composed
        _CellRewrites(composed, c.types, false)(captured)
    end
end

# The optional tables are declared and not specialized on: Julia otherwise
# compiles this whole lowering once for every combination of tables a caller
# gives or leaves out (five versions for one bound model). The mark is in the
# signature, where it also holds for a keyword argument; `@nospecialize` in the
# body does not. The declared types keep each table's uses inferred.
Base.@nospecializeinfer function _lower_with_ops_collecting(p::Plan;
                         inline_embedded::Bool = true,
                         native_passes::Bool = true,
                         declare::Bool = inline_embedded && _owns_array_regions(p),
                         recycle::Vector{Pair{ValueId,Symbol}} = Pair{ValueId,Symbol}[],
                         pushdowns::Bool = isempty(recycle),
                         outline::Bool = pushdowns,
                         plate_element_types::Bool = false,
                         @nospecialize(type_hints::Union{Nothing,Vector{Pair{ValueId,Symbol}}} = nothing),
                         @nospecialize(exemplar_types::Union{Nothing,Vector{Any}} = nothing),
                         @nospecialize(value_ids::Union{Nothing,Dict{Symbol,ValueId}} = nothing),
                         footprint::Bool = false,
                         @nospecialize(footprint_selection = nothing),
                         footprint_per_output::Bool = false,
                         partition_plan::Bool = false,
                         inline_sources::Bool = _inline_sources_enabled(),
                         shares::Vector{Pair{Int,Symbol}} = Pair{Int,Symbol}[],
                         @nospecialize(cell_have_types::Union{Nothing,Dict{ValueId,Any}} = nothing),
                         @nospecialize(contract_have_types::Union{Nothing,Dict{ValueId,Any}} = nothing),
                         plate_programs::Bool = false)
    # The footprint variant (`partition_footprint`, plate_partition.jl): the
    # body records every read of a HAVE port and returns them instead of the
    # wanted values. For the barriers here and below see `_lower_with_ops`.
    footprint && return task_local_storage(
            _FOOTPRINT, _FootprintRecords(footprint_selection, footprint_per_output)) do
        Base.inferencebarrier(_lower_with_ops_collecting)(p; inline_embedded, native_passes, declare,
            recycle, pushdowns, outline, plate_element_types, type_hints, exemplar_types, inline_sources,
            shares, cell_have_types, contract_have_types)::Tuple{Expr,Tuple,Tuple,Tuple}
    end
    # Only the lowering the footprint was asked for records reads and returns
    # them: a lowering nested in it (a plate body, an embedded kernel) runs
    # blind to the recording, its reads and its own return untouched.
    recording = get(task_local_storage(), _FOOTPRINT, nothing)
    if recording !== nothing
        recording.active && return task_local_storage(_FOOTPRINT, nothing) do
            Base.inferencebarrier(_lower_with_ops_collecting)(p; inline_embedded, native_passes, declare,
                recycle, pushdowns, outline, plate_element_types, type_hints, exemplar_types, inline_sources,
                shares, cell_have_types, contract_have_types)::Tuple{Expr,Tuple,Tuple,Tuple}
        end
        recording.active = true
    end
    # Values plate cells read only at their own row, computed there
    # (`_cell_pushdowns`, cell_windows.jl). With `outline`, inline
    # subexpressions that block that become recipes of their own first
    # (`_cell_outlined_pushdowns`), so `p` is the plan lowered from here on.
    # A plate several cells read that fusion left for this lowering
    # (`_shared_cell_producer`) is composed into those cells when nothing
    # computes it at their rows: without pushdowns, or when they refuse it.
    # The input checks of the plan as given: the cell rewrites below may
    # rebuild it over a copied graph, which carries no checks.
    input_checks = p.checks
    p, cells = _lowering_cell_rewrites(p, exemplar_types; folds = inline_embedded,
        pushdowns = inline_embedded && pushdowns && type_hints === nothing, outline,
        captured = outline && _cell_captured_enabled())
    g = p.graph
    contract_value_types = nothing
    unknown_values = nothing
    names = _varnames(p)
    if value_ids !== nothing
        for (id, name) in names
            value_ids[name] = id
        end
    end
    nm(v) = names[canon_id(g, v.id)]
    type_names = get(task_local_storage(), _TYPE_NAMES, Symbol[])::Vector{Symbol}
    for r in p.recipes
        r.op isa Union{_AuthoredScanOp,_AuthoredPlateOp} || continue
        for position in typeof(r.op).parameters[2]
            id = canon_id(g, r.inputs[position].id)
            _holds_type(p, id, cell_have_types) && push!(type_names, names[id])
        end
    end
    argexprs = Any[_CONSTANTS_ARG, _CALLABLES_ARG]
    for v in p.have
        push!(argexprs, :($(nm(v))::$(valtype(v))))
    end
    append!(argexprs, (last(pair) for pair in recycle))
    # The tables of the shared calls (shared_cell_calls.jl) of a cell embedded
    # in a plate loop, which carries them (`_plate_nested_native!`).
    append!(argexprs, (last(pair) for pair in shares))
    type_hints === nothing || append!(argexprs, (last(pair) for pair in type_hints))
    type_hints = type_hints === nothing ? nothing : Dict{ValueId,Symbol}(type_hints)
    recycled(cid) = (index = findfirst(pair -> first(pair) == cid, recycle);
                     index === nothing ? nothing : last(recycle[index]))
    body = Expr(:block)
    runtime_ops = Any[]
    runtime_recipes = Recipe[]
    skipped_recipes = Set{Int}()
    terminal_skips = Set{Int}()
    pending_scans = Dict{Int,Any}()
    # Scans read only through one slice, emitted at that reader.
    pending_slices = Dict{Int,Any}()
    inferred_plate_types = nothing
    inferred_exemplar_types = nothing
    readonly_value_types = nothing
    declared = Set{Symbol}()
    # Explicit local assignments convert in every native product. Inferred
    # value metadata never introduces a Julia local declaration.
    declare_types = true
    # HAVE is authoritative, and the first selected producer of any other
    # logical value owns its binding. Later recipes may emit that value as a
    # collateral multi-output; execute the recipe but discard the duplicate so
    # neither authoritative inputs nor earlier logical values are overwritten.
    assigned = Set(canon_id(g, v.id) for v in p.have)
    # Plates strip-fused with the scan they feed: each keeps its
    # operation-table slots at its own position and is emitted at the scan.
    strip_regions = Dict{Int,Vector{Recipe}}()
    strip_plates = Dict{Int,Any}()
    if inline_embedded
        for r in p.recipes
            r.op isa _AuthoredScanOp && _authored_scan_sum_consumer(p, r) === nothing ||
                continue
            region = _authored_scan_strip_region(p, r)
            region === nothing || (strip_regions[r.id] = region)
        end
    end
    strip_members = Set(x.id for region in values(strip_regions) for x in region)
    # Column projections a native scan writes directly
    # (`_authored_scan_column_projections`); each keeps its table slots.
    scan_columns = Set{Int}()
    # Cells sharing one emitter (`_cell_lowering_groups`), each group's
    # members as the loop reaches them.
    cell_groups = inline_embedded && cells !== nothing ? _cell_lowering_groups(p, cells) :
        Dict{Int,Vector{Int}}()
    cell_pending = IdDict{Vector{Int},Vector{Any}}()
    for group in unique(values(cell_groups))
        _runtime_call(setindex!, cell_pending, Any[], group)
    end
    regions, region_sets = _cell_partition_regions(p, cells, cell_groups)
    region_bodies = Dict(id => Expr(:block) for id in unique(values(regions)))
    region_guards = Dict{Int,Any}(r.id => Expr(:call, GlobalRef(Base, :!),
        Expr(:call, GlobalRef(Base, :isempty), nm(first(r.inputs))))
        for r in p.recipes if get(regions, r.id, 0) == r.id)
    # Work several grouped sums share runs when any of them has a cell.
    for (key, set) in region_sets
        region_guards[key] = foldl((a, b) -> Expr(:||, a, b), (region_guards[m] for m in set))
    end
    # Input checks (`InputCheck`) run before any recipe when they read only
    # inputs and literals, and before the return when they read a value this
    # body computes. A footprint body records reads and runs none.
    checking = !_footprint_recording() && !isempty(input_checks)
    if checking
        have_cids = Set(canon_id(g, v.id) for v in p.have)
        at_entry(c) = _all_of(a -> !(a isa Value) || canon_id(g, a.id) in have_cids, c.args)
        check_call(c) = _input_check_call(c, _input_list(a -> a isa Value ? nm(a) : a, c.args)...)
        for c in input_checks
            at_entry(c) && push!(body.args, check_call(c))
        end
    end
    # The others run as soon as the body has computed their arguments.
    pending_checks = checking ? InputCheck[c for c in input_checks if !at_entry(c)] :
        InputCheck[]
    check_ready(c) = _all_of(a -> !(a isa Value) || canon_id(g, a.id) in assigned, c.args)
    # A partition member's region (`region_bodies`) is placed under the
    # member's nonempty-row guard only when its group lowers, so a value it
    # computes is not bound in the outer body before then, and not at all for
    # an empty member. A check reading such a value runs in that region, right
    # after the value (a constrained scalar's bijector argument read only by
    # the member; snag `partition-footpr-0dfffb55`). Of several regions it
    # runs in the one whose members every other region's members include;
    # with none such, or once that region is placed, it runs before the
    # return, under all their guards.
    value_regions = Dict{ValueId,Int}()
    for r in p.recipes
        owner = get(regions, r.id, 0)
        (owner == 0 || r.op isa _AuthoredPlateCellOp) && continue
        foreach(v -> value_regions[canon_id(g, v.id)] = owner, r.outputs)
    end
    placed_regions = Set{Int}()
    region_members(k) = k > 0 ? Int[k] : region_sets[k]
    guarded_checks = Tuple{InputCheck,Vector{Int}}[]
    function place_check!(c)
        check_keys = Int[]
        for a in c.args
            a isa Value && push!(check_keys, get(value_regions, canon_id(g, a.id), 0))
        end
        unique!(check_keys)
        filter!(!=(0), check_keys)
        isempty(check_keys) && return push!(outer_body.args, check_call(c))
        innermost = findfirst(check_keys) do k
            _all_of(o -> issubset(region_members(k), region_members(o)), check_keys)
        end
        if innermost !== nothing && !(check_keys[innermost] in placed_regions)
            push!(region_bodies[check_keys[innermost]].args, check_call(c))
        else
            push!(guarded_checks, (c, check_keys))
        end
    end
    outer_body = body
    for r in p.recipes
        if !isempty(pending_checks)
            for c in pending_checks
                check_ready(c) && place_check!(c)
            end
            filter!(!check_ready, pending_checks)
        end
        owner = get(regions, r.id, 0)
        body = owner == 0 ? outer_body : region_bodies[owner]
        recording === nothing || (recording.guard = get(region_guards, owner, nothing))
        r.id in skipped_recipes && continue
        if r.id in terminal_skips
            # The native scan computed this value. Keep its original slots in
            # the operation table.
            push!(runtime_ops, r.op)
            push!(runtime_recipes, r)
            continue
        end
        callargs = _input_list(nm, r.inputs)
        if cells !== nothing && r.id in cells.recipes && !(r.op isa _AuthoredPlateOp)
            # Its table slot stays here; its consumer cell calls it per row.
            push!(runtime_ops, r.op)
            push!(runtime_recipes, r)
            cells.slots[r.id] = length(runtime_ops)
            for output in r.outputs
                push!(assigned, canon_id(g, output.id))
            end
            continue
        end

        if inline_embedded && r.op isa _AuthoredPlateOp
            callvalues = r.inputs
            contract_types = nothing
            # A cell can read only some of the varying arguments in one
            # recipe (p = logistic(ai)), then all of them in the next
            # (bi * log(p)). Use the contract's vector evidence here too:
            # the first recipe then runs at every index and its definition
            # reaches the second, just as when the author declared a vector.
            if _plate_checks_authored(r.op.kernel.plan) ||
                    (length(r.op.kernel.plan.recipes) > 1 &&
                     _any_of(j -> _plate_shared_argument(j, _plate_atomic(r.op), r.inputs) ||
                         (length(r.inputs) > 1 &&
                          _static_plate_axis_class(valtype(_plate_argument(r.inputs, j))) === :ambiguous),
                         eachindex(r.inputs)))
                contract_value_types === nothing && (contract_value_types =
                    _plate_contract_value_types(p; have_types = contract_have_types))
                contract_types = Any[get(contract_value_types, canon_id(g, v.id), Any)
                                     for v in r.inputs]
            end
            # The emitted body and its operation table are built together,
            # so shared branches can use the exact HAVE types promised by
            # exemplar preparation as well as declared input types. A nested
            # cell's lowering (`type_hints`) infers them from its enclosing
            # plate's operand types (`cell_have_types`), so a branch condition reading a
            # number the cell received is decided once per nested call.
            branch = _any_of(q -> _plate_branch_operation(q.op),
                         r.op.kernel.plan.recipes)
            # The enclosing plate can prove the rank of a group's observations
            # and gathers, just as a top-level exemplar can. Use it to select
            # the existing vector loop, including for a branch-free inner sum.
            cell_window = cells !== nothing && r.id in cells.recipes
            total_recipe = cell_window ? nothing : _authored_plate_total_recipe(p, r)
            total_fold = total_recipe === nothing ? sum : _plate_total_consumer_fold(total_recipe)
            nested_reverse = cell_have_types !== nothing && _plate_reverse_lowering()
            nested_ranks = nested_reverse && total_recipe !== nothing && total_fold === sum
            if (type_hints === nothing || cell_have_types !== nothing) &&
                    (exemplar_types !== nothing || branch || nested_ranks)
                inferred_plate_types === nothing &&
                    (inferred_plate_types = _plate_inferred_input_types(p;
                        have_types = cell_have_types, infer_ranks = nested_reverse))
                if exemplar_types !== nothing
                    inferred_exemplar_types === nothing &&
                        (inferred_exemplar_types =
                            _plate_inferred_input_types(p; exemplar_types))
                end
                scalars = something(inferred_exemplar_types, inferred_plate_types)
                callvalues = _plate_inferred_values(g, r.inputs, scalars;
                    rank_types = nested_ranks ? scalars : inferred_exemplar_types)
            end
            # A vector whose type the contract checks inferred (`mu = alpha[g]`)
            # selects the vector loop as a declared one does.
            contract_types === nothing ||
                (callvalues = _plate_inferred_values(g, callvalues, Dict{ValueId,Any}();
                    rank_types = contract_value_types))
            callvalues = _plate_type_values(p, callvalues, typeof(r.op).parameters[2], cell_have_types)
            length(r.outputs) == 1 || throw(ArgumentError(
                "an authored plate recipe must have exactly one pointwise output"))
            pointwise = only(r.outputs)
            pointwise_id = canon_id(g, pointwise.id)
            if cell_window
                # Computed only at the rows its reading cells read
                # (`_cell_window!`): reserve its table slots here, as for a
                # strip member, and lower it at each of those rows.
                cells.slots[r.id] = length(runtime_ops)
                cells.plates[r.id] = callvalues
                if exemplar_types !== nothing && _readonly_slice_candidate(r)
                    readonly_value_types === nothing && (readonly_value_types =
                        _readonly_value_types(p, exemplar_types))
                    cells.readonly[r.id] = _readonly_cell_slices(p, r, readonly_value_types)
                end
                # At the rows a partition reads, its rows run batched too
                # (plate_batching.jl).
                if exemplar_types !== nothing && !plate_element_types && _plate_batch_candidate(r)
                    readonly_value_types === nothing && (readonly_value_types =
                        _readonly_value_types(p, exemplar_types))
                    plan = _plate_batch_plan(p, r, readonly_value_types)
                    plan === nothing || (cells.batch[r.id] = plan)
                end
                _lower_authored_plate_native!(
                    Expr(:block), runtime_ops, runtime_recipes, r.op, callargs,
                    callvalues, nm(pointwise), nothing)
                push!(assigned, pointwise_id)
                continue
            end
            # Scan consumers and strip refills stream sums only; another fold
            # reads its materialized pointwise port there.
            if total_fold !== sum && (haskey(pending_scans, r.id) || r.id in strip_members)
                total_recipe, total_fold = nothing, sum
            end
            pointwise_needed = pointwise_id in Set(canon_id(g, w.id) for w in _wanted_and_checked(p)) ||
                _any_of(candidate -> candidate !== total_recipe &&
                    pointwise_id in _operand_ids(g, candidate.inputs), p.recipes)
            pointwise_lhs = pointwise_needed ? nm(pointwise) : nothing
            total_lhs = total_recipe === nothing ? nothing : nm(only(total_recipe.outputs))
            pointwise_lhs === nothing || push!(assigned, pointwise_id)
            if total_recipe !== nothing
                push!(assigned, canon_id(g, only(total_recipe.outputs).id))
                push!(skipped_recipes, total_recipe.id)
            end
            pointwise_type = _declared_buffer_eltype(
                declare_types && pointwise_lhs !== nothing, r)
            if declare_types
                pointwise_lhs === nothing ||
                    _declare_typed_output!(body, pointwise, pointwise_lhs, declared)
                total_lhs === nothing || _declare_typed_output!(
                    body, only(total_recipe.outputs), total_lhs, declared)
            end
            if r.id in scan_columns
                # The scan wrote this column; reserve the projection's table
                # slots here, as for a strip member.
                _lower_authored_plate_native!(
                    Expr(:block), runtime_ops, runtime_recipes, r.op, callargs,
                    callvalues, pointwise_lhs, total_lhs; recycled = recycled(pointwise_id),
                    total_fold, contract_types,
                    input_type_hints = type_hints === nothing ? nothing :
                        Any[type_hints[canon_id(g, v.id)] for v in r.inputs])
            elseif haskey(pending_scans, r.id)
                scan_recipe, scan_args, scan_offset, scan_type_offset =
                    pending_scans[r.id]
                output_id = canon_id(g, only(scan_recipe.outputs).id)
                positions = _positions_of(
                    v -> canon_id(g, v.id) == output_id, r.inputs)
                cell_offset = length(runtime_ops)
                append!(runtime_ops, _kernel_ops(r.op.kernel))
                _append_items!(runtime_recipes, r.op.kernel.lowered_recipes)
                consumer = (r.op.kernel, callargs, positions, cell_offset,
                            pointwise_lhs, total_lhs, pointwise_type)
                _lower_authored_scan_native!(
                    body, scan_recipe.op, scan_args, nothing, scan_offset; consumer,
                    pointwise_recycled = recycled(pointwise_id),
                    type_offset = scan_type_offset, given = scan_recipe.inputs)
            elseif r.id in strip_members
                hints = type_hints === nothing ? nothing :
                    Any[type_hints[canon_id(g, v.id)] for v in r.inputs]
                strip_plates[r.id] = (; op = r.op, callargs, callvalues,
                    lhs = pointwise_lhs, hints, recycled = recycled(pointwise_id),
                    element_type = pointwise_type,
                    offset = length(runtime_ops), hoisted = false)
                # Reserve this plate's table slots here; its code is emitted
                # with the scan (`_lower_authored_scan_strips!`).
                _lower_authored_plate_native!(
                    Expr(:block), runtime_ops, runtime_recipes, r.op, callargs,
                    callvalues, pointwise_lhs, total_lhs; recycled = recycled(pointwise_id),
                    input_type_hints = hints)
            else
                # A plate program of its own (`_extract_plate_programs`) where
                # the body is compiled whole. A position residual passes any
                # cell scratch the plate reads as arguments of that program.
                own_program = plate_programs && cells === nothing
                plate_body = own_program ? Expr(:block) : body
                readonly_slices = Set{Int}()
                if exemplar_types !== nothing && _readonly_slice_candidate(r)
                    readonly_value_types === nothing && (readonly_value_types =
                        _readonly_value_types(p, exemplar_types))
                    readonly_slices = _readonly_cell_slices(p, r, readonly_value_types)
                end
                # The batched tiles of a plate of products (plate_batching.jl):
                # planned from the exemplars' types, never for the
                # non-allocating step (`plate_element_types`).
                batch = nothing
                if exemplar_types !== nothing && !plate_element_types && _plate_batch_candidate(r)
                    readonly_value_types === nothing && (readonly_value_types =
                        _readonly_value_types(p, exemplar_types))
                    batch = _plate_batch_plan(p, r, readonly_value_types)
                end
                sum_type = if nested_ranks && declare_types
                    _plate_identity_sum_type(r.op, callvalues, valtype(only(total_recipe.outputs)))
                end
                raw_total = sum_type === nothing ? total_lhs : gensym(:group_sum)
                one_loop = false
                if cell_have_types !== nothing
                    unknown_values === nothing &&
                        (unknown_values = _cell_unknown_values(p, cell_have_types))
                    one_loop = _any_of(id -> id in unknown_values, _operand_ids(g, r.inputs))
                end
                # A plate without axes returns its cell, so a typed local holds
                # that cell and never the array the plate fills.
                lone_cell = pointwise_type !== nothing && _plate_without_axes(r.op, callvalues)
                filled = lone_cell ? gensym(:plate_lone_cell) : pointwise_lhs
                _lower_authored_plate_native!(
                    plate_body, runtime_ops, runtime_recipes, r.op, callargs, callvalues,
                    filled, raw_total; recycled = recycled(pointwise_id),
                    total_fold, contract_types, program = own_program,
                    readonly_slices, batch, one_loop,
                    element_type = lone_cell ? nothing : plate_element_types ?
                        first(_declared_array_layout(valtype(pointwise))) : pointwise_type,
                    input_type_hints = type_hints === nothing ? nothing :
                        Any[type_hints[canon_id(g, v.id)] for v in r.inputs])
                # Keep the declaration for Julia's inference. The assertion
                # also exposes the raw sum's proved type to its reverse.
                sum_type === nothing || push!(plate_body.args, :($total_lhs = $raw_total::$sum_type))
                # The program is the plate's cell work where the lowering marked
                # it (`_lower_authored_plate_cells_native!`), so the setup runs in
                # the body and an empty domain calls no program; otherwise the
                # whole plate.
                if own_program
                    _has_plate_block(plate_body) ? append!(body.args, plate_body.args) :
                        push!(body.args, _plate_block(plate_body))
                end
                lone_cell && push!(body.args, :($pointwise_lhs = $filled))
            end
            continue
        end

        lhsnames = Any[]
        for output in r.outputs
            cid = canon_id(g, output.id)
            if cid in assigned
                push!(lhsnames, gensym(Symbol(nm(output), :_discard)))
            else
                push!(assigned, cid)
                push!(lhsnames, nm(output))
                declare_types && !(r.op isa _BoundConstant) &&
                    _declare_typed_output!(body, output, nm(output), declared)
            end
        end
        lhs = length(lhsnames) == 1 ? only(lhsnames) : Expr(:tuple, lhsnames...)
        if inline_embedded && r.op isa _AuthoredPlateCellOp
            # A group's cells lower together, with one emitter, at the last
            # of them (`_cell_lowering_groups`).
            group = get(cell_groups, r.id, nothing)
            if group !== nothing
                push!(cell_pending[group], (r, callargs, lhs))
                length(cell_pending[group]) < length(group) && continue
            end
            members = group === nothing ? Any[(r, callargs, lhs)] : cell_pending[group]
            guarded = group === nothing || cells === nothing ? Int[] :
                Int[m.id for (m, _, _) in members if get(regions, m.id, 0) == m.id]
            if !isempty(guarded)
                _lower_guarded_cell_group!(outer_body, runtime_ops, runtime_recipes,
                    members, guarded, p, cells, names, regions, region_sets, region_bodies,
                    region_guards; sorted = r.op.rows,
                    constant = Set{Symbol}(names[canon_id(g, v.id)]
                        for v in p.have if v.name in r.op.plan_constant))
                # Its regions are placed now; a later check reading their
                # values runs under their guards (`place_check!`).
                union!(placed_regions, guarded)
                for (key, set) in region_sets
                    issubset(set, guarded) && push!(placed_regions, key)
                end
                continue
            end
            # A partition's members run their rows batched where their plates
            # have a batched form (plate_batching.jl).
            batches = nothing
            if r.op.rows && exemplar_types !== nothing && !plate_element_types
                for (m, _, _) in members
                    m.op isa _AuthoredPlateCellOp && m.op.rows &&
                        _plate_batch_candidate(m.op.plate) || continue
                    readonly_value_types === nothing && (readonly_value_types =
                        _readonly_value_types(p, exemplar_types))
                    plan = _plate_batch_plan(p, m.op.plate, _slice(m.inputs, 2:length(m.inputs)), readonly_value_types)
                    plan === nothing && continue
                    batches === nothing && (batches = Dict{Int,Any}())
                    batches[m.id] = plan
                end
            end
            _lower_authored_plate_cells!(body, runtime_ops, runtime_recipes, members; batches,
                windows = cells === nothing ? nothing :
                    _CellEmitter(body, cells, names, runtime_ops, runtime_recipes;
                                 sorted = r.op.rows,
                                 constant = Set{Symbol}(names[canon_id(g, v.id)]
                                     for v in p.have if v.name in r.op.plan_constant)))
            if owner != 0
                T = _cell_partition_sum_type(p, cells, r)
                empty = Expr(:(=), lhs, Expr(:call, GlobalRef(Base, :zero), T))
                push!(outer_body.args, Expr(:if, region_guards[owner], body, empty))
            end
            continue
        end
        if inline_embedded && r.op isa _AuthoredScanOp
            # The table keeps the scan op; the native body calls its inlined
            # scalar operations.
            push!(runtime_ops, r.op)
            push!(runtime_recipes, r)
            scan_index = length(runtime_ops)
            append!(runtime_ops, _kernel_ops(r.op.kernel))
            _append_items!(runtime_recipes, r.op.kernel.lowered_recipes)
            type_offset = _scan_type_slots!(runtime_ops, runtime_recipes, r.op)
            terminal = _authored_scan_terminal_minima(p, r)
            terminal_records = Any[]
            if terminal !== nothing
                scan_id = canon_id(g, only(r.outputs).id)
                for item in terminal
                    transform = item.transform
                    slot = if transform === nothing
                        nothing
                    else
                        push!(runtime_ops, transform.op)
                        push!(runtime_recipes, transform)
                        length(runtime_ops)
                    end
                    reduction = item.reduction
                    reduction_value = only(reduction.outputs)
                    reduction_id = canon_id(g, reduction_value.id)
                    args = transform === nothing ? Any[] : Any[nm(v) for v in transform.inputs]
                    source_names = transform === nothing ? Symbol[] : _recipe_source_names(transform)
                    push!(terminal_records, (; slot, lhs = nm(reduction_value),
                        transform, args, source = item.source,
                        transform_lhs = transform === nothing ? nothing : nm(only(transform.outputs)),
                        eltype = transform === nothing || !declare_types ? nothing :
                            _scan_terminal_eltype(valtype(only(transform.outputs))),
                        bindings = _dict_from(Dict{Symbol,Any}, (name => arg for (name, arg) in zip(source_names, args))),
                        scan_names = transform === nothing ? Set{Symbol}() :
                            Set(name for (name, v) in zip(source_names, transform.inputs)
                                if canon_id(g, v.id) == scan_id),
                        mod = transform === nothing ? nothing : _kernel_endpoint_source_module(transform.op),
                        recycled = transform === nothing ? nothing :
                            recycled(canon_id(g, only(transform.outputs).id))))
                    transform === nothing || push!(terminal_skips, transform.id)
                    push!(terminal_skips, reduction.id)
                    push!(assigned, reduction_id)
                    declare_types && _declare_typed_output!(body,
                        reduction_value, nm(reduction_value), declared)
                end
            end
            consumer = _authored_scan_sum_consumer(p, r)
            hoisted = consumer === nothing ? _authored_scan_hoistable(r.op) : Int[]
            slice = consumer === nothing && terminal === nothing &&
                !haskey(strip_regions, r.id) &&
                recycled(canon_id(g, only(r.outputs).id)) === nothing ?
                _authored_scan_slice_demand(p, r) : nothing
            if slice !== nothing &&
                    (recycled(canon_id(g, only(slice.reader.outputs).id)) !== nothing ||
                     cells !== nothing && slice.reader.id in cells.recipes)
                slice = nothing
            end
            projections = slice === nothing && terminal === nothing &&
                consumer === nothing ?
                _authored_scan_column_projections(p, r) : nothing
            if projections !== nothing && _any_of(c -> c.recipe.id in strip_members ||
                    (cells !== nothing && c.recipe.id in cells.recipes), projections)
                projections = nothing
            end
            columns = nothing
            if projections !== nothing
                columns = Any[]
                for projection in projections
                    column = only(projection.recipe.outputs)
                    column_id = canon_id(g, column.id)
                    push!(scan_columns, projection.recipe.id)
                    push!(assigned, column_id)
                    declare_types &&
                        _declare_typed_output!(body, column, nm(column), declared)
                    push!(columns, (; projection.field, lhs = nm(column),
                                    recycled = recycled(column_id),
                                    element_type = _declared_buffer_eltype(
                                        declare_types, projection.recipe)))
                end
                # Nothing reads the rows themselves.
                lhs = nothing
            end
            if slice !== nothing
                # Its reader's arguments are ready only there.
                pending_slices[slice.reader.id] =
                    (r, callargs, scan_index, type_offset, slice)
            elseif terminal !== nothing
                _lower_authored_scan_native!(body, r.op, callargs, nothing,
                    scan_index; type_offset, given = r.inputs,
                    recycled = recycled(canon_id(g, only(r.outputs).id)),
                    terminals = (; items = terminal_records, scan_lhs = lhs,
                        eltype = declare_types ? _scan_terminal_eltype(valtype(only(r.outputs))) : nothing))
            elseif haskey(strip_regions, r.id) || !isempty(hoisted)
                output = only(r.outputs)
                records = Any[strip_plates[x.id]
                              for x in get(strip_regions, r.id, Recipe[])]
                hoisting = _scan_hoisted_records!(records, r, callargs,
                    hoisted, scan_index)
                _lower_authored_scan_strips!(body, r, records, hoisting,
                    callargs, lhs, scan_index, runtime_ops,
                    runtime_recipes; type_offset, recycled = lhs === nm(output) ?
                        recycled(canon_id(g, output.id)) : nothing, columns,
                    element_type = _declared_buffer_eltype(declare_types, r))
            elseif consumer === nothing
                output = only(r.outputs)
                _lower_authored_scan_native!(body, r.op, callargs, lhs, scan_index;
                    type_offset, given = r.inputs, recycled = lhs === nm(output) ?
                        recycled(canon_id(g, output.id)) : nothing, columns,
                    element_type = _declared_buffer_eltype(declare_types, r),
                    typed = declare_types && _assigned_type(r, output) !== Any)
            else
                # Emit at the plate, where all its scalar inputs are ready.
                pending_scans[consumer.id] = (r, callargs, scan_index, type_offset)
            end
            continue
        end
        if inline_embedded && r.op isa _LSRegion
            # Statistics eligibility is runtime data. Lower both retained plans
            # with this target's declarations and reusable lane destinations.
            # The containing body runs the native passes once after embedding;
            # factoring a lowered arm again would also factor its fallback.
            region_ids = value_ids === nothing ? nothing : Dict{Symbol,ValueId}()
            # The arms' plates classify their operands as this lowering's own
            # plates do: from the types the exemplars prove for the region's
            # inputs. Without them an untyped shared scalar (RKPPL's
            # `beta[2]`) is lowered as a possible array in both arms.
            if exemplar_types !== nothing && inferred_exemplar_types === nothing
                inferred_exemplar_types = _plate_inferred_input_types(p; exemplar_types)
            end
            contract_value_types === nothing && (contract_value_types =
                _plate_contract_value_types(p; have_types = contract_have_types))
            ast, constants, callables, recipes = _ls_region_program(
                r.op.fast, r.op.literal, r.op.statistics, r.op.guarded;
                exemplar_types = _ls_region_exemplar_types(g, r.op, inferred_exemplar_types),
                contract_have_types = contract_value_types,
                native_passes = false,
                declare, recycle, pushdowns, outline, plate_element_types,
                inline_sources, plate_programs, value_ids = region_ids)
            offset = length(runtime_ops)
            append!(runtime_ops, _table_ops(constants, callables, recipes))
            _append_items!(runtime_recipes, recipes)
            append!(body.args, _embedded_statements(ast,
                Any[callargs; last.(recycle)], lhs, offset;
                source_ids = region_ids, value_ids))
            continue
        end
        if inline_embedded && r.op isa _BranchRegion
            # A lazy branch whose arms hold plates, scans or embedded kernels
            # (branch_regions.jl): each arm's plan, lowered as this target
            # lowers its own recipes, runs in its arm of an `if`.
            region_ids = value_ids === nothing ? nothing : Dict{Symbol,ValueId}()
            if exemplar_types !== nothing && inferred_exemplar_types === nothing
                inferred_exemplar_types = _plate_inferred_input_types(p; exemplar_types)
            end
            contract_value_types === nothing && (contract_value_types =
                _plate_contract_value_types(p; have_types = contract_have_types))
            ast, constants, callables, recipes = _branch_region_program(
                r.op, r, g, inferred_exemplar_types;
                contract_have_types = contract_value_types,
                native_passes = false,
                declare, recycle, pushdowns, outline, plate_element_types,
                inline_sources, plate_programs, value_ids = region_ids)
            offset = length(runtime_ops)
            append!(runtime_ops, _table_ops(constants, callables, recipes))
            _append_items!(runtime_recipes, recipes)
            append!(body.args, _embedded_statements(ast,
                Any[callargs; last.(recycle)], lhs, offset;
                source_ids = region_ids, value_ids))
            continue
        end
        embedded = inline_embedded ? _embedded_kernel(r.op) : nothing
        # A literal child stays a call of its own (`_literal_body_call`): spliced,
        # the outer stable pass would also rewrite its body, and Enzyme would
        # add the caller's derivative terms between its own.
        if embedded === nothing || !embedded.simplify
            push!(runtime_ops, r.op)
            push!(runtime_recipes, r)
            if haskey(pending_slices, r.id)
                scan_recipe, scan_args, scan_offset, scan_type_offset, slice =
                    pending_slices[r.id]
                _lower_authored_scan_slice_native!(body, scan_recipe.op, scan_args,
                    scan_offset, slice, callargs, lhs,
                    Expr(:ref, _CALLABLES_ARG, length(runtime_ops));
                    type_offset = scan_type_offset, given = scan_recipe.inputs)
                continue
            end
            if r.op isa _BoundConstant
                # A bound constant's value, from the constants table.
                push!(body.args, Expr(:(=), lhs, Expr(:ref, _CONSTANTS_ARG, length(runtime_ops))))
                continue
            end
            # A shared call with its plate loop's table (`shares`). It borrows
            # the arguments that keep a lane slot (`_plate_nested_native!`).
            share = r.op isa _SharedCall ? _shared_table_param(shares, r.id) : nothing
            if share !== nothing
                borrowed = Bool[recycled(canon_id(g, v.id)) !== nothing for v in r.inputs]
                push!(body.args, Expr(:(=), Expr(:tuple, share, lhs),
                    _shared_step_expr(share, Expr(:ref, _CALLABLES_ARG, length(runtime_ops)),
                                      callargs, any(borrowed) ? borrowed : nothing)))
                continue
            end
            # A recycled dotted-call or slice result fills its lane buffer
            # (`_lane_source_expr`); the table keeps the operation either way.
            destination = length(r.outputs) == 1 &&
                lhs === nm(only(r.outputs)) ?
                recycled(canon_id(g, only(r.outputs).id)) : nothing
            destination === nothing ||
                (destination = _lane_source_expr(r, callargs, destination))
            if destination === nothing && cell_have_types !== nothing && _plate_sum_candidate(r)
                # A whole plate cell is embedded with its own checks. Its
                # inputs have already been bound to locals by this lowering.
                lanes = get(task_local_storage(), _PLATE_LANES, nothing)
                lanes === nothing ||
                    (destination = _plate_sum_source!(lanes, p, r, callargs))
            end
            if destination === nothing && inline_sources
                # The recipe's source in the body; its record, whose captures
                # the body reads, in the slot (`inline_sources.jl`).
                inlined = _inline_source_form(r, callargs, length(runtime_ops))
                if inlined !== nothing
                    runtime_ops[end] = inlined[2]
                    destination = inlined[1]
                end
            end
            if destination === nothing && inline_sources
                # An exact call of a constant module binding names it
                # (`_const_call_ref`); the table entry then goes unreferenced.
                ref = _const_call_ref(r.op)
                ref === nothing || (destination = Expr(:call, ref, callargs...))
            end
            call = destination === nothing ?
                Expr(:call, Expr(:ref, _CALLABLES_ARG, length(runtime_ops)), callargs...) :
                destination
            push!(body.args, Expr(:(=), lhs, call))
        else
            lanes = get(task_local_storage(), _PLATE_LANES, nothing)
            laned = lanes === nothing ? nothing :
                _embedded_lane_statements(embedded, callargs,
                    Any[_plate_lane_type(lanes, v) for v in r.inputs], lhs,
                    length(runtime_ops), lanes; plate_programs)
            if laned === nothing
                inner_ast = embedded.ast
                op_offset = length(runtime_ops)
                append!(runtime_ops, _kernel_ops(embedded))
                _append_items!(runtime_recipes, embedded.lowered_recipes)
                append!(body.args,
                        _embedded_statements(inner_ast, callargs, lhs, op_offset))
            else
                statements, ops, recipes = laned
                append!(runtime_ops, ops)
                _append_items!(runtime_recipes, recipes)
                append!(body.args, statements)
            end
        end
    end
    body = outer_body
    recording === nothing || (recording.guard = nothing)
    _all_of(((group, pending),) -> length(pending) == length(group), cell_pending) ||
        error("internal: a group of plate cells was not lowered completely")
    foreach(place_check!, pending_checks)
    for (c, check_keys) in guarded_checks
        check_guard = foldl((a, b) -> Expr(:&&, a, b),
                            (copy(region_guards[k]) for k in check_keys))
        push!(body.args, Expr(:if, check_guard, Expr(:block, check_call(c))))
    end
    retval = length(p.want) == 1 ? nm(p.want[1]) :
             Expr(:tuple, (nm(w) for w in p.want)...)
    _footprint_recording() &&
        (retval = _footprint_return(p, cells, names, declared, body;
            guards = Dict(id => region_guards[owner] for (id, owner) in regions),
            recipes = runtime_recipes, ops = runtime_ops))
    push!(body.args, Expr(:return, retval))
    if inline_embedded && native_passes
        # The schedules in the key of a kept program: those of the plan's own gathers.
        keyed = Set{Symbol}(nm(r.inputs[3]) for r in p.recipes if r.op === _readonly_gather_runs)
        body = _lower_body_native(body, runtime_ops, runtime_recipes, argexprs, keyed)
    end
    # A partition with a plan port reads its integer bookkeeping from the
    # port's value, computed once per label; in plan mode the body computes
    # and returns that bookkeeping instead (`_partition_plan_lowering`,
    # plate_partition.jl).
    if _footprint_recording()
        body = _partition_metadata_calls(_footprint_live_statements(body, runtime_ops))
    else
        planned = _partition_plan_lowering(p, body, argexprs, runtime_ops, nm,
                                           partition_plan || _plan_mode())
        planned === nothing || (body = planned)
    end
    ast = Expr(:function, Expr(:tuple, argexprs...), body)
    constants, callables = _lowering_tables(runtime_ops)
    ast, constants, callables, Tuple(runtime_recipes)
end

# The passes over a lowered body with its embedded kernels and regions, once and
# in this order. `arguments` are the names the body's function takes, `keyed` the
# metadata whose index schedule is in the key of a kept program
# (`_lower_index_runs_native`).
function _lower_body_native(body::Expr, ops, recipes, arguments, keyed::Set{Symbol})
    # Compose before index runs duplicate a cell body into grouped/flat arms;
    # otherwise those mutually exclusive definitions appear to escape here.
    body = _lower_cell_arrays_native(body, recipes)
    # Shared factors and terms leave a summed plate's sum (summed_plate_factors.jl)
    # before index runs group the cells that remain.
    body = _lower_summed_plate_factors_native(body, ops, recipes, arguments)
    # A factored sum of squared residuals over bound data reads its frozen
    # least-squares statistics (bound_statistics.jl).
    body = _lower_bound_statistics_native(body, ops)
    _lower_index_runs_native(body, ops, keyed)
end

# The two tables of a lowering over the operations it collected, one entry per
# lowered recipe each: a bound constant's value, or a source's captured
# values, in the constants table; every operation whose code is not its
# source in the callables table; `nothing` elsewhere. A prepared kernel then
# keeps only the callables its final body references (`_native_table`): a
# recipe whose source runs in the body keeps no operation, its captures being
# read from the constants table. The cell and step kernels the plate and scan
# lowerings splice into their own tables keep every operation.
function _lowering_tables(ops::Vector{Any})
    constants = Vector{Any}(nothing, length(ops))
    callables = Vector{Any}(nothing, length(ops))
    for (k, op) in enumerate(ops)
        if op isa _BoundConstant
            constants[k] = op.value
        else
            # A source operation's record or metadata (the wrapper with the
            # token, form and module stays with the recipe), else the
            # operation itself.
            entry = op isa _KernelSourceOp ? getfield(op, :f) : op
            callables[k] = entry
            constants[k] = _source_constant(entry)
        end
    end
    Tuple(constants), Tuple(callables)
end

# The constants-table entry of a source's record or metadata: its captured
# values when it has any (an inlined statement reads them there,
# `_inline_capture_expr`), else `nothing`.
Base.@nospecializeinfer function _source_constant(@nospecialize(entry))
    record = _source_record(entry)
    record === nothing && return nothing
    captures = _source_captures(record)
    isempty(captures) ? nothing : captures
end

# The operations behind two tables and their recipes, one per position: a
# bound constant wrapped again, else the callable. The plate and scan
# lowerings splice a cell or step kernel's operations into their own tables
# with this, and type each of its values from the operation at its position
# (`_slot_type_expr`), so a position the kernel's own body left empty (a
# recipe whose source runs in that body) is filled again from its recipe
# (`_recipe_table_entry`); the enclosing lowering keeps it only where its body
# references it. So is an operation named by position (`_shared_source`), whose
# recipe holds the one with the authored names.
Base.@nospecializeinfer function _table_ops(@nospecialize(constants::Tuple),
                                            @nospecialize(callables::Tuple),
                                            @nospecialize(recipes::Tuple))
    ops = Vector{Any}(undef, nfields(callables))
    for k in eachindex(ops)
        recipe = getfield(recipes, k)
        op = getfield(callables, k)
        ops[k] = recipe.op isa _BoundConstant ? _BoundConstant(getfield(constants, k)) :
            op === nothing || _is_shared_source(op) ? _recipe_table_entry(recipe) : op
    end
    ops
end

# The table entry a spliced recipe stands behind when its own kernel's body
# references none: what the lowering's tables hold for it (`_lowering_tables`),
# a source operation's record or metadata, else the operation itself.
Base.@nospecializeinfer function _recipe_table_entry(@nospecialize(r::Recipe))
    op = r.op
    op isa _KernelSourceOp ? getfield(op, :f) : op
end

# The positions a body reads in the callables table, or `nothing` when it
# reads the table itself.
function _callable_reads(body)
    reads = Set{Int}()
    whole = false
    function walk(node)
        if node === _CALLABLES_ARG
            whole = true
        elseif node isa Expr && node.head !== :quote
            slot = _callable_slot(node)
            slot === nothing ? foreach(walk, node.args) : push!(reads, slot)
        end
    end
    walk(body)
    whole ? nothing : reads
end


"""
    lower(p::Plan) -> Expr

Lower a plan to an ordinary anonymous-function `Expr` of the form

    function (__constants__, __callables__, x::T1, y::T2)
        a = let var"#x#op1" = x, var"#y#op1" = y
            <the first recipe's source over x and y>
        end
        b = (__callables__[2])(a)
        c = __constants__[3]
        ...
        return out
    end

A recipe's authored source runs in the body over its arguments
(`inline_sources.jl`); a bound constant is read from the constants table; an
operation whose code is not its source (a plate, a scan, a raw function, a
branch) is called through the callables table. Both tables have one entry per
lowered recipe, at the recipe's position.

This `Expr` is a first-class artifact: it may be inspected (`code_expr`) and
rewritten (`transform`) before compilation (gist §9). Pair it with its tables
via [`lower_with_ops`](@ref).
"""
lower(p::Plan) = first(_lower_with_ops(p; inline_embedded = false))
_lower_unembedded(p::Plan) = lower(p)

"""
    lower_with_ops(p::Plan; inline_embedded=false) -> (ast, constants, callables, recipes)

Lower a plan to an executable straight-line function `Expr` plus the two
tables it reads. `ast` is `function (__constants__, __callables__, ports...) ... end`
over the plan HAVE ports in order; `constants[i]` is the value the body reads
as `__constants__[i]` (a bound constant's), `callables[i]` the operation it
calls as `__callables__[i]`, each `nothing` where the body does neither (a
recipe whose source runs in the body); `recipes` is the parallel recipe
metadata, one per table position.

Evaluate functionally with [`compile`](@ref) (or `eval`) and call with the
tables first:

    ast, constants, callables, _ = lower_with_ops(p)
    f = compile(ast)
    f(constants, callables, port_values...)

`lower(p)` is `first(lower_with_ops(p))`. With `inline_embedded = true`
embedded prepared kernels are spliced as statements
(the form [`prepare`](@ref) compiles) instead of calls through the table.
"""
function lower_with_ops(p::Plan; inline_embedded::Bool = false)
    ast, constants, callables, recipes = _lower_with_ops(p; inline_embedded = inline_embedded)
    ast, constants, _native_table(ast, callables), recipes
end

# The HAVE positions of a plan's batched port names, an alias's name included
# (`_have_port_index`); `label` names the caller in its errors.
function _plan_have_positions(p::Plan, names, label::String)
    positions = Int[]
    for name in names
        index = _have_port_index(p.graph, p.have, name)
        index === nothing && throw(ArgumentError(
            "$label port :$name is not in the plan HAVE boundary"))
        index in positions && throw(ArgumentError(
            "$label ports name one HAVE port twice: :$name is :$(p.have[index].name)"))
        push!(positions, index)
    end
    Tuple(positions)
end

function _batched_dependency_analysis(p::Plan, batched)
    graph = p.graph
    names = Tuple(batched isa Symbol ? (batched,) : batched)
    isempty(names) && throw(ArgumentError(
        "lower_batched requires at least one batched HAVE port"))
    all(name -> name isa Symbol, names) || throw(ArgumentError(
        "lower_batched batched ports must be Symbols; got $(names)"))
    length(unique(names)) == length(names) || throw(ArgumentError(
        "lower_batched batched ports must be unique; got $(names)"))

    mapped = Value[p.have[index] for index in _plan_have_positions(p, names, "lower_batched")]
    mapped_ids = Set(canon_id(graph, value.id) for value in mapped)
    dependencies = _plate_dependencies(p, mapped_ids)
    want = only(p.want)
    want_dependencies = get(
        dependencies.values, canon_id(graph, want.id), Set{ValueId}())
    isempty(want_dependencies) && throw(ArgumentError(
        "lower_batched: want :$(want.name) is loop-invariant (does not depend on a batched port); nothing to vectorize"))
    (; mapped = Tuple(mapped), mapped_ids,
       recipe_dependencies = dependencies.recipes, want)
end


_replicated_graph_plan(p::Plan) = all(!recipe.effectful for recipe in p.recipes)

function _replicated_dependency_analysis(p::Plan, batched)
    graph = p.graph
    names = Tuple(batched isa Symbol ? (batched,) : batched)
    isempty(names) && throw(ArgumentError(
        "position batching requires at least one batched HAVE port"))
    all(name -> name isa Symbol, names) || throw(ArgumentError(
        "position batching batched ports must be Symbols; got $(names)"))
    length(unique(names)) == length(names) || throw(ArgumentError(
        "position batching batched ports must be unique; got $(names)"))
    positions = _plan_have_positions(p, names, "position batching")
    mapped = Value[p.have[index] for index in positions]
    mapped_ids = Set(canon_id(graph, value.id) for value in mapped)
    dependencies = _plate_dependencies(p, mapped_ids)
    input_types = Tuple{(valtype(p.have[index]) for index in positions)...}
    for T in input_types.parameters
        _replica_expected_rank(T)
    end
    (; mapped = Tuple(mapped), mapped_ids,
       recipe_dependencies = dependencies.recipes, positions, input_types)
end

@inline function _replicated_validate_axes(
        args::Tuple, ::Val{B}, ::Type{BT})::Int where {B,BT}
    replica_count = _replica_batch_count(getfield(args, first(B)), BT.parameters[1])
    for (position, index) in enumerate(B)
        count = _replica_batch_count(getfield(args, index), BT.parameters[position])
        count == replica_count || throw(DimensionMismatch(
            "position-batched ports disagree on batch length; got " *
            "$count and $replica_count"))
    end
    replica_count
end

@inline _replicated_project(arg::AbstractVector, replica_index) = arg[replica_index]
@inline function _replicated_project(
        arg::AbstractArray{T,N}, replica_index) where {T,N}
    copy(selectdim(arg, N, replica_index))
end
# Expand only the record's type-defined fields. Recursing through `map` at
# runtime can widen nested leaf types inside a generated position residual,
# turning the authored arithmetic loops into boxed dynamic dispatch. Array
# lengths and the position count never participate in this structural walk.
function _replicated_record_projection(arg, T, index, lane = nothing)
    (T <: Union{Tuple,NamedTuple} && isconcretetype(T)) || return lane === nothing ?
        :(_replicated_project($arg, $index)) :
        :(_replicated_project!($lane, $arg, $index))
    fields = Any[_replicated_record_projection(
        :(getfield($arg, $i)), fieldtype(T, i), index,
        lane === nothing ? nothing : :(getfield($lane, $i))) for i in 1:fieldcount(T)]
    values = Expr(:tuple, fields...)
    T <: NamedTuple ? :(NamedTuple{$(QuoteNode(fieldnames(T)))}($values)) : values
end
@inline @generated function _replicated_project(arg::T, index) where {T<:Union{Tuple,NamedTuple}}
    isconcretetype(T) ? _replicated_record_projection(:arg, T, :index) :
        :(map(value -> _replicated_project(value, index), arg))
end

# A position reaches its port as a slice of the caller's stack: a dense copy,
# or a read-only view where the port's type admits one (`_replicated_lane`).
# A port of a concrete non-`Array` array type that the slice is not (an
# `SVector{3,Float64}`, say), of the slice's rank and with an element type the
# slice's elements already have, receives the slice through Julia's `convert`,
# as a typed WANT does: the reader chooses the container, never an element's
# type or value. Tuple and named-tuple ports apply this to their leaves. Any
# other position passes unchanged, and the port's authored check refuses what
# its declaration does not admit (a `Float64` stack for a `Vector{Float32}`
# port, or for an `SVector{3,Float32}` one).
_replicated_converts(::Type, ::Type) = false
_replicated_converts(::Type{V}, ::Type{X}) where
        {T,N,V<:AbstractArray{T,N},S,X<:AbstractArray{S,N}} =
    isconcretetype(V) && !(V <: Array) && !(X <: V) && S <: T
function _replicated_converts(::Type{V}, ::Type{X}) where
        {V<:Union{Tuple,NamedTuple},X<:Union{Tuple,NamedTuple}}
    isconcretetype(V) && isconcretetype(X) && !(X <: V) || return false
    if V <: NamedTuple
        X <: NamedTuple && fieldnames(V) == fieldnames(X) || return false
    else
        X <: Tuple && fieldcount(V) == fieldcount(X) || return false
    end
    any(i -> _replicated_converts(fieldtype(V, i), fieldtype(X, i)), 1:fieldcount(V))
end
# Whether a port's type can convert any slice: lowering wraps only such ports'
# projections in `_replicated_admit`, so abstract, `Array` and untyped ports
# keep the code they had.
_replicated_may_convert(::Type) = false
_replicated_may_convert(::Type{V}) where {V<:AbstractArray} =
    isconcretetype(V) && !(V <: Array)
_replicated_may_convert(::Type{V}) where {V<:Union{Tuple,NamedTuple}} =
    isconcretetype(V) && any(_replicated_may_convert, fieldtypes(V))
@inline _replicated_admit(::Type{V}, x::V) where {V} = x
@inline @generated function _replicated_admit(::Type{V}, x::X) where {V,X}
    _replicated_converts(V, X) || return :x
    V <: AbstractArray && return :(convert($V, x)::$V)
    fields = Any[:(_replicated_admit($(fieldtype(V, i)), getfield(x, $i)))
                 for i in 1:fieldcount(V)]
    V <: NamedTuple ? :(NamedTuple{$(QuoteNode(fieldnames(V)))}(($(fields...),))) :
        Expr(:tuple, fields...)
end

# A batched dense numeric array port projects every position into one lane
# buffer of the projection's own type (`Array{T,N-1}`), so the scalar residual
# sees exactly what `_replicated_project` gives it without allocating per
# position. The driver copies every WANT into the stacked result before the
# next position overwrites the lane, and a residual recipe is pure, so no
# position's value is read after its lane is reused. Other leaves keep the
# ordinary projection (`nothing` lane).
_replicated_lane(arg) = nothing
_replicated_lane(arg::Vector{<:Number}) = nothing
_replicated_lane(arg::Array{T,N}) where {T<:Number,N} =
    Array{T,N - 1}(undef, Base.front(size(arg)))
_replicated_lane(arg::Union{Tuple,NamedTuple}) = map(_replicated_lane, arg)

# Dense trailing-axis slices are contiguous. Only expose one when the scalar
# port admits its type; concrete Array ports retain their copying lane.
struct _ReplicatedViewLane end
_replicated_lane(arg, ::Type) = _replicated_lane(arg)
@inline @generated function _replicated_lane(arg::Array{T,N}, ::Type{V}) where {T<:Number,N,V}
    _replicated_column_admitted(Array{T,N}, V) ?
        :(_ReplicatedViewLane()) : :(_replicated_lane(arg))
end
# A borrowed reader keeps its dense lanes between calls (`_borrowed_batch`).
_replicated_lane!(slot, arg) = _replicated_lane(arg)
_replicated_lane!(slot, arg::Vector{<:Number}) = nothing
@inline function _replicated_lane!(slot, arg::Array{T,N}) where {T<:Number,N}
    lane = slot[]
    lane isa Array{T,N - 1} && size(lane) == Base.front(size(arg)) && return lane
    fresh = _replicated_lane(arg)
    slot[] = fresh
    fresh
end
_replicated_lane!(slot, arg, ::Type) = _replicated_lane!(slot, arg)
@inline @generated function _replicated_lane!(slot, arg::Array{T,N}, ::Type{V}) where {T<:Number,N,V}
    _replicated_column_admitted(Array{T,N}, V) ?
        :(_ReplicatedViewLane()) : :(_replicated_lane!(slot, arg))
end
@inline _replicated_project!(::Nothing, arg, index) = _replicated_project(arg, index)
@inline _replicated_project!(::_ReplicatedViewLane, arg::Array{T,N}, index) where {T,N} =
    selectdim(arg, N, index)
@inline function _replicated_project!(lane::Array{T}, arg::Array{T,N}, index) where {T,N}
    count = length(lane)
    copyto!(lane, 1, arg, (index - 1) * count + 1, count)
end
@inline @generated function _replicated_project!(lane::Tuple, arg::T, index) where {T<:Tuple}
    isconcretetype(T) ? _replicated_record_projection(:arg, T, :index, :lane) :
        :(map((item, value) -> _replicated_project!(item, value, index), lane, arg))
end
@inline @generated function _replicated_project!(lane::NamedTuple{K}, arg::T, index) where {K,T<:NamedTuple{K}}
    isconcretetype(T) ? _replicated_record_projection(:arg, T, :index, :lane) :
        :(map((item, value) -> _replicated_project!(item, value, index), lane, arg))
end

# A borrowed reader's first-position scratch. Its producer checks element
# type and shape in `_lane_reuse`, including for undeclared array WANTs.
@inline function _replicated_recycled(slot, ::Type{V}) where {V}
    buffer = slot[]
    buffer isa V ? buffer : nothing
end
_replicated_output_lane(destination, ::Type, index) = nothing
@inline @generated function _replicated_output_lane(destination::Array{T,N}, ::Type{V}, index) where {T,N,V}
    _replicated_column_admitted(Array{T,N}, V) ?
        :(selectdim(destination, $N, index)) : nothing
end

@inline _replicated_same_column(value, destination, index) = false
@inline function _replicated_same_column(value::SubArray, destination, index)
    parent(value) === destination &&
        parentindices(value) == (ntuple(d -> Base.Slice(Base.OneTo(size(destination, d))), ndims(destination) - 1)..., index)
end

# Only the declared output type is available for an empty batch.
@inline function _replicated_empty_output(::Type{T}) where {T}
    isconcretetype(T) || throw(ArgumentError(
        "an empty position batch needs declared output types; cannot infer $T without a position"))
    Vector{T}(undef, 0)
end
_replicated_empty_output(::Type{T}) where {T<:Number} = Vector{T}(undef, 0)
@inline function _replicated_empty_output(::Type{A}) where {T,N,A<:AbstractArray{T,N}}
    Array{T,N + 1}(undef, ntuple(_ -> 0, N + 1))
end
_replicated_empty_output(::Type{A}) where {A<:AbstractArray} =
    similar(A, ntuple(_ -> 0, ndims(A) + 1))
_replicated_empty_output(::Type{T}) where {T<:Tuple} =
    map(_replicated_empty_output, fieldtypes(T))
_replicated_empty_output(::Type{T}) where {T<:NamedTuple} =
    NamedTuple{fieldnames(T)}(map(_replicated_empty_output, fieldtypes(T)))

# A position's array-valued cells must outlive the scalar call's input and
# scratch storage. Keep their representation, including views, while owning
# everything they reference. Dense arrays, tuples and named tuples use a
# concrete recursive copy, and a bits value is its own snapshot; Julia
# supplies the type-preserving copy for other containers. `deepcopy` is
# called on an unspecialized argument, so a cell holding a number beside an
# array (a scan's carried value with a vector of densities) would dispatch
# at run time on every copy.
_replicated_snapshot(value::T) where {T} = isbitstype(T) ? value : deepcopy(value)
_replicated_snapshot(value::Tuple{Vararg{Any,N}}) where {N} =
    ntuple(i -> _replicated_snapshot(getfield(value, i)), Val(N))
_replicated_snapshot(value::NamedTuple{K}) where {K} =
    NamedTuple{K}(_replicated_snapshot(Tuple(value)))
function _replicated_snapshot(value::Array{T,N}) where {T,N}
    isbitstype(T) && return copy(value)
    result = similar(value)
    for i in eachindex(result, value)
        result[i] = _replicated_snapshot(value[i])
    end
    result
end

# A struct is one scalar result, even if its fields hold arrays. Take the
# snapshot before the next position can refill an input lane or scratch slot.
@inline function _replicated_store!(destination, replica_index, value)
    destination isa Vector{typeof(value)} || throw(ArgumentError(
        "position outputs must have the same element type at every position"))
    destination[replica_index] = _replicated_snapshot(value)
    destination
end
@inline function _replicated_store!(destination, replica_index, value::Union{Number,AbstractArray})
    size(selectdim(destination, ndims(destination), replica_index)) == size(value) ||
        throw(DimensionMismatch("position outputs must have the same shape at every position"))
    eltype(destination) === eltype(value) || throw(ArgumentError(
        "position outputs must have the same element type at every position"))
    column = selectdim(destination, ndims(destination), replica_index)
    if eltype(value) <: Number
        _replicated_same_column(value, destination, replica_index) && return destination
        copyto!(column, value)
    else
        # Even a plate writing directly into this column can store a borrowed
        # cell array. Copy its contents before a later cell/position reuses it.
        for i in eachindex(column, value)
            item = value[i]
            item isa AbstractArray || throw(ArgumentError(
                "position output arrays must have numeric or array elements; put record fields in a tuple or named tuple"))
            column[i] = _replicated_snapshot(item)
        end
    end
    destination
end
@inline function _replicated_store!(destination::Tuple, index, value::Tuple)
    length(destination) == length(value) || throw(ArgumentError(
        "position outputs must have the same tuple length"))
    foreach((out, item) -> _replicated_store!(out, index, item), destination, value)
    destination
end
@inline function _replicated_store!(destination::NamedTuple{K}, index,
                                    value::NamedTuple{L}) where {K,L}
    K == L || throw(ArgumentError("position outputs must have the same record fields"))
    foreach((out, item) -> _replicated_store!(out, index, item), destination, value)
    destination
end
@inline _replicated_output(value, replica_count) =
    Vector{typeof(value)}(undef, replica_count)
@inline function _replicated_output(value::AbstractArray, replica_count)
    (eltype(value) <: Number || eltype(value) <: AbstractArray ||
     all(item -> item isa AbstractArray, value)) || throw(ArgumentError(
        "position output arrays must have numeric or array elements; put record fields in a tuple or named tuple"))
    similar(value, (size(value)..., replica_count))
end
@inline _replicated_output(value::NamedTuple, count) =
    map(item -> _replicated_output(item, count), value)
@inline _replicated_output(value::Tuple, count) =
    map(item -> _replicated_output(item, count), value)

# A recipe-free batched HAVE already has the desired stacked layout when its
# leaves are dense numeric arrays. Vectors of scalar records and custom arrays
# still need ordinary projection and stacking; copying their outer container
# would change the output layout or scalar representation.
_replicated_passthrough_compatible(value) = false
_replicated_passthrough_compatible(::Array{T,N}) where {T,N} =
    T <: Number && (N > 1 || (N == 1 && isconcretetype(T)))
_replicated_passthrough_compatible(value::Union{Tuple,NamedTuple}) =
    all(_replicated_passthrough_compatible, value)

_replicated_passthrough_output(value::Array) = copy(value)
_replicated_passthrough_output(value::Union{Tuple,NamedTuple}) =
    map(_replicated_passthrough_output, value)
_replicated_passthrough_reuse(cache, value) = _replicated_passthrough_output(value)
@inline function _replicated_passthrough_reuse(cache, value::Array{T,N})::Array{T,N} where {T,N}
    cache isa typeof(value) && size(cache) == size(value) ?
        copyto!(cache, value) : _replicated_passthrough_output(value)
end
@inline function _replicated_passthrough_reuse(cache::Tuple, value::Tuple)
    length(cache) == length(value) || return _replicated_passthrough_output(value)
    map(_replicated_passthrough_reuse, cache, value)
end
@inline function _replicated_passthrough_reuse(
        cache::NamedTuple{K}, value::NamedTuple{L}) where {K,L}
    K == L || return _replicated_passthrough_output(value)
    map(_replicated_passthrough_reuse, cache, value)
end
@inline function _replicated_passthrough_output!(slot, value, count)
    output = _replicated_passthrough_reuse(_batch_buffer!(slot, count), value)
    slot[] = output
    # Mapping may concretize explicitly abstract NamedTuple fields, just as
    # ordinary projection/stacking does. Its result need not have input's type.
    output
end
@inline function _replicated_fill!(output, value, count)
    for index in Base.OneTo(count)
        _replicated_store!(output, index, value)
    end
    output
end

# Stacking copies an array's elements. A user-defined numeric element can
# itself retain an input lane or an intermediate. Only such results require
# fresh scratch for the next position.
_replicated_reference_cells(x::Number) = !isbitstype(typeof(x))
_replicated_reference_cells(x::AbstractArray) = !isbitstype(eltype(x))
_replicated_reference_cells(x::NamedTuple) = _replicated_reference_cells(values(x))
_replicated_reference_cells(::Tuple{}) = false
@inline _replicated_reference_cells(x::Tuple) =
    _replicated_reference_cells(first(x)) || _replicated_reference_cells(Base.tail(x))
_replicated_reference_cells(x) = false

function _discard_batch_scratch!(slots::Tuple)
    for slot in slots
        slot isa Base.RefValue{Any} && (slot[] = nothing)
    end
    nothing
end

"""
    lower_replicated(p::Plan; batched, reuse = false) -> Expr

Lower a scalar plan over a shared trailing **position axis**. Recipes that
transitively depend on a batched HAVE port execute once per position; recipes
independent of every batched port execute once above the loop. This is position
batching, not broadcast data batching: each batched array port is projected to
its scalar-kernel argument at one position.

The plan is split at its batched HAVE ports exactly as `bound=` partial
evaluation splits it at bound ports (`_replicated_parts`): a shared prefix and
a per-position residual. A residual plate's cell values that read only its
non-batched arguments join the prefix as a plate of their own
(`_replicated_shared_cells`). Each part is lowered by the ordinary native scalar
lowering (`_lower_with_ops`) and spliced into the position driver, so authored
plates emit their fused loops, scans inline their step, and embedded kernels
splice, exactly as [`prepare`](@ref) lowers the same recipes. Their internal
runtime control flow stays inside that per-position body. The operation table
the returned function expects is the second result of
`_lower_replicated_with_ops`.
"""
lower_replicated(p::Plan; batched, reuse = false) =
    first(_lower_replicated_with_ops(p; batched, reuse))

# The shared prefix is every recipe computable from the non-batched HAVE ports
# alone (the same first-producer-wins split `bound=` partial evaluation uses,
# `_partial_split`); the residual is the rest. The residual's HAVE boundary is
# the batched ports plus every prefix-owned value it or the WANT list reads,
# so a shared-only WANT passes through the residual unchanged.
function _replicated_parts(p::Plan, analysis)
    g = p.graph
    mapped_have = Value[v for v in p.have if canon_id(g, v.id) in analysis.mapped_ids]
    shared_have = Value[v for v in p.have if !(canon_id(g, v.id) in analysis.mapped_ids)]
    shared = Set(canon_id(g, v.id) for v in shared_have)
    # A statement that reads a batched port is split around its parts that read
    # shared values alone, as `bound=` splits it: `cholesky(S) \ b` factors a
    # shared `S` once. New values live in a copy of the graph.
    p = _partial_split_recipes(p, shared, Set{Int}(), Dict{Int,Any}())
    g = p.graph
    # Position-invariant cell values of position-dependent plates join the
    # prefix as plates of their own (`_replicated_shared_cells`).
    kept_cells = Set{Int}()
    p = _replicated_shared_cells(p, shared, kept_cells)
    prefix, residual, prefix_owned = _partial_split(p, shared)
    p = _owe_checks(p, shared, prefix_owned)
    g = p.graph
    # A call that gives the same value at every position, with an argument of each one.
    _partial_call_marks!(p, prefix, residual, prefix_owned)
    constants = _partial_constants(p, prefix_owned, residual)
    have_ids = Set(canon_id(g, v.id) for v in p.have)
    prefix_want = Value[v for v in constants if !(canon_id(g, v.id) in have_ids)]
    residual_plan = _partial_subplan(p, vcat(mapped_have, constants), p.want, residual)
    (; plan = p, kept_cells, prefix = _partial_subplan(p, shared_have, prefix_want, prefix),
       residual = _lane_fuse_gathered_sums(residual_plan))
end

# Lower one part as `prepare` lowers a scalar kernel, stable rewrites included
# (`stable_rewrites.jl`). Every output is declared, as the position driver
# always did. The pass reads one part at a time: a residual statement reads a
# prefix value as the input it is, so a composition across the two parts
# (`log(s)` per position of a shared `s = exp(a)`) is computed as written.
function _replicated_part_ast(part::Plan; recycle = Pair{ValueId,Symbol}[],
                              cell_slots = nothing, cell_tables = nothing)
    ast, constants, callables, recipes = _lower_with_ops(_lowering_plan(part);
        declare = true, recycle, cell_slots, cell_tables, plate_programs = true)
    _simplify() && (ast = _stable_rewrites(ast, recipes))
    # Both parts can contain unchanged plate loops shared by other readers.
    # Their scratch slots are bound by the position driver, outside this part;
    # each extracted plate takes the ones it reads as ordinary arguments.
    # Expand a lone plate before embedding renames its assignments and uses.
    captures = Iterators.flatten((something(cell_slots, ()), something(cell_tables, ())))
    ast = _extract_plate_programs(ast, captures; inline_single = true)
    ast, constants, callables, recipes
end
# The locals of the shared part's program that are kept as copies: every position reads them after the calls of the
# earlier ones.
function _replicated_kept_locals(parts)
    shared = _lowering_plan(parts.prefix)
    _kept_locals(shared, eachindex(shared.recipes), shared; batch = parts)
end

# A bound constant keeps its exact value type (a bound view stays a view).
function _replicated_declares(p::Plan, value::Value)
    producer = get(p.producer, canon_id(p.graph, value.id), nothing)
    !(producer isa Recipe && producer.op isa _BoundConstant)
end

function _lower_replicated_with_ops(p::Plan; batched, reuse = false)
    _replicated_graph_plan(p) || throw(ArgumentError(
        "position batching requires pure recipes"))
    # A value the positions share is computed once for all of them.
    p = _owned_inputs(p; once = false)
    analysis = _replicated_dependency_analysis(p, batched)
    parts = _replicated_parts(p, analysis)
    p = parts.plan
    g = p.graph
    names = _varnames(p)
    nm(v) = names[canon_id(g, v.id)]
    mapped(cid) = cid in analysis.mapped_ids
    have_ids = Set(canon_id(g, v.id) for v in p.have)
    declared = Set{Symbol}()

    # Shared design values are recomputed on every call. A borrowed serial
    # reader can reuse their storage just as it reuses a position's scratch.
    prefix_recycle = Pair{ValueId,Symbol}[]
    prefix_slots = Symbol[]
    if reuse && !isempty(parts.prefix.want)
        for v in _lane_slot_values(parts.prefix, have_ids)
            name = gensym(Symbol(v.name, :_prefix))
            push!(prefix_recycle, canon_id(g, v.id) => name)
            push!(prefix_slots, name)
        end
    end
    prefix_ast, prefix_constants, prefix_callables = if isempty(parts.prefix.want)
        nothing, (), ()
    else
        ast, constants, callables, _ = _replicated_part_ast(parts.prefix;
            recycle=prefix_recycle, cell_slots=reuse ? prefix_slots : nothing)
        ast, constants, callables
    end
    # A WANT whose residual producer has a destination form (an authored plate
    # or scan, a top-level dotted call or slice) receives the first position's
    # value as scratch (`recycle`, see `_lower_with_ops`). Later positions
    # reuse the scratch; a plate or scan writes into the owned destination
    # column instead when its type admits a view. A dotted call or slice keeps
    # a dense array, as its consumers always saw. A borrowed reader keeps that
    # scratch between calls, with its producer checking element type and axes.
    nout, nhave = length(p.want), length(p.have)
    recycle = Pair{ValueId,Symbol}[]
    recycle_wants = Int[]
    column_wants = Set{Int}()
    for (output_index, v) in enumerate(p.want)
        cid = canon_id(g, v.id)
        cid in have_ids && continue
        _any_of(pair -> first(pair) == cid, recycle) && continue
        producer = get(parts.residual.producer, cid, nothing)
        producer isa Recipe && _replicated_lane_producer(producer) || continue
        push!(recycle, cid => gensym(Symbol(v.name, :_recycled)))
        push!(recycle_wants, output_index)
        producer.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} &&
            push!(column_wants, output_index)
    end
    recycle_vars = Any[gensym(Symbol(p.want[k].name, :_lane)) for k in recycle_wants]
    # Every other residual value with a destination form keeps its buffer in a
    # lane slot (`_lane_reuse(::Base.RefValue{Any}, ...)`) across positions and,
    # for a borrowed reader, across calls. A value the residual lowering fuses
    # away (a summed plate, a scan feeding a plate) never touches its slot.
    excluded = Set(canon_id(g, v.id) for v in vcat(p.want, parts.residual.have))
    scratch_vars = Any[]
    for v in _lane_slot_values(parts.residual, excluded)
        push!(recycle, canon_id(g, v.id) => gensym(Symbol(v.name, :_recycled)))
        push!(scratch_vars, gensym(Symbol(v.name, :_scratch)))
    end
    # The intermediates inside its plates' cells keep lane slots too, across
    # cells as well as positions (`_plate_nested_native!`): the residual AST
    # reads each by its collected name, bound below with the scratch slots.
    cell_slots = Symbol[]
    cell_tables = Symbol[]
    residual_ast, residual_constants, residual_callables, _ =
        _replicated_part_ast(parts.residual; recycle, cell_slots, cell_tables)
    residual_offset = length(prefix_callables)
    lane_vars = Dict(canon_id(g, v.id) => gensym(Symbol(v.name, :_lane))
                     for v in parts.residual.have if mapped(canon_id(g, v.id)))

    # One per-position block: project the batched ports into their lanes, then
    # the spliced residual body binds one fresh local per WANT.
    # `_embedded_statements` renames every residual local, so the
    # first-position block and the loop body are independent copies of the
    # same scalar program.
    function position_block!(destination, replica_index, want_vars, recycled)
        callargs = Any[]
        for v in parts.residual.have
            if mapped(canon_id(g, v.id))
                projected = gensym(Symbol(v.name, :_position))
                projection = :($(GlobalRef(@__MODULE__,
                    :_replicated_project!))($(lane_vars[canon_id(g, v.id)]),
                    $(nm(v)), $replica_index))
                _replicated_may_convert(valtype(v)) && (projection = :($(GlobalRef(
                    @__MODULE__, :_replicated_admit))($(valtype(v)), $projection)))
                push!(destination.args, :($projected = $projection))
                push!(callargs, projected)
            else
                push!(callargs, nm(v))
            end
        end
        append!(callargs, recycled)
        append!(callargs, scratch_vars)
        for (v, variable) in _zip(p.want, want_vars)
            canon_id(g, v.id) in have_ids && continue
            _replicated_declares(p, v) &&
                _declare_typed_output!(destination, v, variable, declared)
        end
        lhs = length(want_vars) == 1 ? only(want_vars) : Expr(:tuple, want_vars...)
        append!(destination.args,
                _embedded_statements(residual_ast, callargs, lhs, residual_offset))
    end

    argexprs = Any[_CONSTANTS_ARG, _CALLABLES_ARG]
    reuse && push!(argexprs, :__output_caches__)
    for v in p.have
        push!(argexprs, nm(v))
    end
    body = Expr(:block)
    runtime_args = Expr(:tuple, (nm(v) for v in p.have)...)
    push!(body.args, :(replica_count = _replicated_validate_axes(
        $runtime_args, Val($(analysis.positions)),
        $(analysis.input_types))))
    empty_outputs = Any[Expr(:call, GlobalRef(@__MODULE__, :_replicated_empty_output),
                            valtype(v)) for v in p.want]
    empty_result = length(empty_outputs) == 1 ? only(empty_outputs) :
                   Expr(:tuple, empty_outputs...)
    push!(body.args, :(if replica_count == 0
        return $empty_result
    end))
    if isempty(p.recipes)
        compatible = Expr(:call, GlobalRef(Base, :all),
            GlobalRef(@__MODULE__, :_replicated_passthrough_compatible),
            Expr(:tuple, (nm(v) for v in p.want if mapped(canon_id(g, v.id)))...))
        passthrough_outputs = _runtime_map(enumerate(p.want)) do (output_index, v)
            value = nm(v)
            if mapped(canon_id(g, v.id))
                reuse ? Expr(:call, GlobalRef(@__MODULE__, :_replicated_passthrough_output!),
                             Expr(:ref, :__output_caches__, output_index), value, :replica_count) :
                        Expr(:call, GlobalRef(@__MODULE__, :_replicated_passthrough_output), value)
            else
                allocation = reuse ?
                    Expr(:call, GlobalRef(@__MODULE__, :_replicated_output!),
                         Expr(:ref, :__output_caches__, output_index), value, :replica_count) :
                    Expr(:call, GlobalRef(@__MODULE__, :_replicated_output), value, :replica_count)
                Expr(:call, GlobalRef(@__MODULE__, :_replicated_fill!),
                     allocation, value, :replica_count)
            end
        end
        passthrough_result = length(p.want) == 1 ? only(passthrough_outputs) :
                             Expr(:tuple, passthrough_outputs...)
        push!(body.args, Expr(:if, compatible, Expr(:return, passthrough_result)))
    end
    slot(index) = Expr(:ref, :__output_caches__, index)
    residual_slots = [scratch_vars; cell_slots; cell_tables]
    prefix_start = 2 * nout + nhave + length(residual_slots)
    if prefix_ast !== nothing
        for (index, name) in enumerate(prefix_slots)
            push!(body.args, Expr(:(=), name, slot(prefix_start + index)))
        end
        prefix_names = Any[nm(v) for v in parts.prefix.want]
        for v in parts.prefix.want
            _replicated_declares(p, v) &&
                _declare_typed_output!(body, v, nm(v), declared)
        end
        lhs = length(prefix_names) == 1 ? only(prefix_names) :
              Expr(:tuple, prefix_names...)
        arguments = Any[nm(v) for v in parts.prefix.have]
        append!(arguments, last.(prefix_recycle))
        append!(body.args, _embedded_statements(prefix_ast, arguments, lhs, 0; kept = _replicated_kept_locals(parts)))
    end

    # Borrowed cache slots: the stacked outputs, then one lane per HAVE port,
    # then one recycled buffer per WANT, then one slot per intermediate
    # (`_borrowed_batch`). An owning call keeps its intermediate
    # slots for that call only.
    for (position, v) in enumerate(p.have)
        lane = get(lane_vars, canon_id(g, v.id), nothing)
        lane === nothing && continue
        allocation = reuse ?
            Expr(:call, GlobalRef(@__MODULE__, :_replicated_lane!),
                 slot(nout + position), nm(v), valtype(v)) :
            Expr(:call, GlobalRef(@__MODULE__, :_replicated_lane), nm(v), valtype(v))
        push!(body.args, Expr(:(=), lane, allocation))
    end
    for (index, scratch) in enumerate(residual_slots)
        push!(body.args, Expr(:(=), scratch, reuse ? slot(2 * nout + nhave + index) :
            Expr(:call, Expr(:curly, GlobalRef(Base, :RefValue), GlobalRef(Core, :Any)),
                 GlobalRef(Core, :nothing))))
    end
    # Source recipes can fall back to arbitrary Julia methods, which may
    # return an input. Only their destination-producing methods may put an
    # array in the slot. Plates and scans also accept a direct output column.
    first_recycled = Any[]
    for (lane, k) in zip(recycle_vars, recycle_wants)
        if k in column_wants
            push!(first_recycled, reuse ? :($(GlobalRef(@__MODULE__, :_replicated_recycled))(
                $(slot(nout + nhave + k)), $(valtype(p.want[k])))) : nothing)
        else
            storage = reuse ? slot(nout + nhave + k) : :(Ref{Any}(nothing))
            push!(body.args, :($lane = $storage))
            push!(first_recycled, lane)
        end
    end

    output_vars = Dict(canon_id(g, v.id) => gensym(Symbol(v.name, :_batched))
                       for v in p.want)
    first_index = gensym(:replica_index)
    first_vars = Any[gensym(Symbol(v.name, :_first)) for v in p.want]
    push!(body.args, :($first_index = 1))
    position_block!(body, first_index, first_vars, first_recycled)
    for (lane, k) in zip(recycle_vars, recycle_wants)
        k in column_wants || continue
        push!(body.args, :($lane = $(first_vars[k])))
    end
    for (output_index, v) in enumerate(p.want)
        cid = canon_id(g, v.id)
        value = first_vars[output_index]
        # A later scalar recipe can dispatch on the concrete column view
        # produced by a plate or scan (including the type of its parent).
        observed_column = output_index in column_wants && _any_of(parts.residual.recipes) do r
            _any_of(input -> canon_id(g, input.id) == cid, r.inputs)
        end
        allocation = reuse ?
            Expr(:call, GlobalRef(@__MODULE__,
                 observed_column ? :_replicated_observed_output! : :_replicated_output!),
                 Expr(:ref, :__output_caches__, output_index), value, :replica_count) :
            Expr(:call, GlobalRef(@__MODULE__, :_replicated_output), value, :replica_count)
        push!(body.args, Expr(:(=), output_vars[cid], allocation))
        push!(body.args,
              Expr(:call, GlobalRef(@__MODULE__, :_replicated_store!),
                   output_vars[cid], first_index, value))
    end

    rest_body = Expr(:block)
    reference_cells = gensym(:reference_cells)
    push!(body.args, :($reference_cells = $(GlobalRef(@__MODULE__, :_replicated_reference_cells))(
        $(Expr(:tuple, first_vars...)))))
    fresh = Expr(:block)
    local_slots = Any[residual_slots...]
    for (lane, k) in zip(recycle_vars, recycle_wants)
        k in column_wants ? push!(fresh.args, :($lane = nothing)) : push!(local_slots, lane)
    end
    isempty(local_slots) || push!(fresh.args, Expr(:call, GlobalRef(@__MODULE__, :_discard_batch_scratch!),
                                                  Expr(:tuple, local_slots...)))
    for v in p.have
        lane = get(lane_vars, canon_id(g, v.id), nothing)
        lane === nothing || push!(fresh.args, :($lane = $(GlobalRef(@__MODULE__, :_replicated_lane))(
            $(nm(v)), $(valtype(v)))))
    end
    isempty(fresh.args) || push!(rest_body.args, Expr(:if, reference_cells, fresh))
    rest_vars = Any[gensym(Symbol(v.name, :_position)) for v in p.want]
    rest_recycled = Any[k in column_wants ?
        :(let column = $(GlobalRef(@__MODULE__, :_replicated_output_lane))(
            $(output_vars[canon_id(g, p.want[k].id)]), $(valtype(p.want[k])), replica_index)
            column === nothing ? $lane : column
        end) : lane for (lane, k) in zip(recycle_vars, recycle_wants)]
    position_block!(rest_body, :replica_index, rest_vars, rest_recycled)
    for (output_index, v) in enumerate(p.want)
        push!(rest_body.args,
              Expr(:call, GlobalRef(@__MODULE__, :_replicated_store!),
                   output_vars[canon_id(g, v.id)], :replica_index,
                   rest_vars[output_index]))
    end
    # Keep the first lane as scratch across calls, never a view of an escaped
    # output. All later positions use it or their own destination column.
    push!(body.args, Expr(:for,
        Expr(:(=), :replica_index,
             Expr(:call, GlobalRef(Base, :OneTo), :replica_count)),
        Expr(:if, Expr(:call, GlobalRef(Base, :(==)), :replica_index, 1),
             Expr(:block, Expr(:continue)), rest_body)))
    if reuse
        for (lane, k) in zip(recycle_vars, recycle_wants)
            k in column_wants || continue
            push!(body.args, :($(slot(nout + nhave + k))[] = $lane))
        end
        push!(body.args, :($reference_cells &&
            $(GlobalRef(@__MODULE__, :_discard_batch_scratch!))(__output_caches__)))
    end
    retval = length(p.want) == 1 ? output_vars[canon_id(g, only(p.want).id)] :
             Expr(:tuple, (output_vars[canon_id(g, v.id)] for v in p.want)...)
    push!(body.args, Expr(:return, retval))
    ast = Expr(:function, Expr(:tuple, argexprs...), body)
    ast, (prefix_constants..., residual_constants...),
    _native_table(ast, (prefix_callables..., residual_callables...)),
    prefix_start + length(prefix_slots)
end

# Destination-form producers of a position value: authored plates and scans,
# and source recipes whose result is a top-level dotted call or array slice.
_replicated_lane_producer(r::Recipe) =
    r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp} || _lane_source_eligible(r)

# Infer a broadcast read without indexing, even on empty axes. A custom
# array's getindex can give a more precise type than its eltype.
@inline _batched_read_type(arg, ::NTuple{N,Any}) where {N} =
    _promote_op(Base.Broadcast._broadcast_getindex, typeof(arg), CartesianIndex{N})

# Shared values are already available. Propagate the read types through the
# remaining recipes, including each local's conversion in both cell loops.
function _batched_sum_type!(body, p::Plan, groups, name, prepared, axes, want)
    declared = valtype(want)
    isconcretetype(declared) && return declared
    cid(v) = canon_id(p.graph, v.id)
    types = Dict{ValueId,Any}(id => Expr(:call, GlobalRef(@__MODULE__, :_batched_read_type), arg, axes)
                              for (id, arg) in prepared)
    for (_, members) in groups, k in members
        r = p.recipes[k]
        out = only(r.outputs)
        inputs = (get(types, cid(v), Expr(:call, GlobalRef(Core, :Typeof), name(v))) for v in r.inputs)
        types[cid(out)] = _declared_body_type(valtype(out), _slot_type_expr(r, k, inputs))
    end
    inferred = only(_bind_native_type_exprs!(body, [types[cid(want)]]))
    Expr(:call, GlobalRef(@__MODULE__, :_plate_result_eltype), inferred, declared)
end

"""
    lower_batched(p::Plan; batched, reduce = :+) -> Expr

Lower a pure plan to a batched, **dependency-stratified** kernel. The `batched`
HAVE ports participate in ordinary Julia broadcasting: compatible axes zip,
singleton dimensions expand, scalars repeat, and `Ref(x)` keeps an array-valued
input atomic. Broadcast axes are instantiated and checked before any recipe or
output mutation executes.

Every recipe inherits the transitive set of batched HAVE ports it depends on.
During Cartesian broadcast traversal, its scalar result is recomputed only when
a kept broadcast dimension of one of those roots changes. This is equivalent to
placing the recipe at the narrowest valid nested-loop boundary: an outer-only
scale transform runs once per scale coordinate and is reused through all inner
coordinates without an intermediate buffer. Recipes independent of every
batched port are emitted once above the traversal.

The single scalar `want` is accumulated by `reduce` (default `:+`, a sum).
The sum infers the cell type without evaluating a sample. It uses Julia's
integer widening and collects the cells if their type stays unknown.
Pass `reduce=nothing` to collect the broadcast-shaped pointwise wants instead;
only that requested output is materialized.

Restricted (this lowering) to single-output recipes and a single scalar `want`
that is itself batched (the per-element density). Other reducers are spliced
as bare callees, so use a `Base` reducer symbol such as `:max`.
"""
function lower_batched(p::Plan; batched, reduce = :+)
    g = p.graph
    length(p.want) == 1 || throw(ArgumentError(
        "lower_batched requires a single scalar want; got $(length(p.want))"))
    for r in p.recipes
        length(r.outputs) == 1 || throw(ArgumentError(
            "lower_batched requires single-output recipes; recipe $(r.id) has $(length(r.outputs)) outputs"))
    end
    analysis = _batched_dependency_analysis(p, batched)
    names = _varnames(p)
    nm(v) = names[canon_id(g, v.id)]
    mapped(value) = canon_id(g, value.id) in analysis.mapped_ids

    index = gensym(:plate_index)
    previous = gensym(:plate_previous)
    first_coordinate = gensym(:plate_first)
    raw_arguments = Dict{ValueId,Symbol}()
    prepared_arguments = Dict{ValueId,Symbol}()
    have_rank = Dict{ValueId,Int}(canon_id(g, v.id) => i for (i, v) in enumerate(p.have))
    for value in analysis.mapped
        cid = canon_id(g, value.id)
        raw_arguments[cid] = gensym(Symbol(:plate_argument_, value.name))
        prepared_arguments[cid] = gensym(Symbol(:plate_prepared_, value.name))
    end

    # Recipe `k`'s statement over `args`: its authored source, as `lower` emits
    # it (`inline_sources.jl`), else its call or constant through the tables.
    function callexpr(k, r, args = Any[nm(input) for input in r.inputs])
        if _inline_sources_enabled()
            inlined = _inline_source_form(r, args, k)
            inlined === nothing || return inlined[1]
        end
        _slot_call_expr(r, k, args)
    end

    argexprs = Any[_CONSTANTS_ARG, _CALLABLES_ARG]
    for v in p.have
        push!(argexprs, mapped(v) ? nm(v) : :($(nm(v))::$(valtype(v))))
    end

    body = Expr(:block)
    for value in analysis.mapped
        cid = canon_id(g, value.id)
        raw = raw_arguments[cid]
        prepared = prepared_arguments[cid]
        push!(body.args, Expr(:(=), raw,
            Expr(:call, GlobalRef(Base, :broadcastable), nm(value))))
        push!(body.args, Expr(:(=), prepared,
            Expr(:call, GlobalRef(Base.Broadcast, :preprocess), nothing, raw)))
    end
    broadcast_arguments = Expr(
        :tuple, (raw_arguments[canon_id(g, value.id)]
                 for value in analysis.mapped)...)
    output_axes = gensym(:plate_axes)
    combined_axes = _plate_combined_axes_expr(
        [raw_arguments[canon_id(g, value.id)] for value in analysis.mapped])
    push!(body.args, Expr(:(=), output_axes,
        Expr(:call, GlobalRef(@__MODULE__, :_plate_require_axes),
             combined_axes)))

    assigned = Set(canon_id(g, v.id) for v in p.have)
    declared = Set{Symbol}()
    reused = _reused_recipes(p)
    for (k, r) in enumerate(p.recipes)
        isempty(analysis.recipe_dependencies[k]) || continue
        out = only(r.outputs)
        cid = canon_id(g, out.id)
        cid in assigned && continue
        push!(assigned, cid)
        r.op isa _BoundConstant || _declare_typed_output!(body, out, nm(out), declared)
        push!(body.args, Expr(:(=), nm(out), callexpr(k, r)))
        # The entries read it after other calls, as they read what depends on some of the batched ports (`_kept_form`).
        _keep_last!(body, length(body.args) - 1, get(reused, k, false), Any[nm(input) for input in r.inputs], nm(out))
    end

    # The batch-dependent recipes, grouped by the batched ports they depend on:
    # one group recomputes under one condition, its recipes in plan order, its
    # batched ports read once at the current coordinate. A recipe depends on
    # the ports of each recipe it reads, so ordering the groups by their number
    # of ports keeps every producer ahead of its consumers. Within a group a
    # recipe's statement follows its producers' in one block, where the stable
    # rewrites can read them (`stable_rewrites.jl`).
    loopbody = Expr(:block)
    loop_assigned = copy(assigned)
    groups = Dict{Set{ValueId},Vector{Int}}()
    for (k, r) in enumerate(p.recipes)
        roots = analysis.recipe_dependencies[k]
        isempty(roots) && continue
        out = only(r.outputs)
        cid = canon_id(g, out.id)
        cid in loop_assigned && continue
        push!(loop_assigned, cid)
        push!(body.args, Expr(:local, Expr(:(::), nm(out), valtype(out))))
        push!(get!(() -> Int[], groups, roots), k)
    end
    ordered_groups = sort!(collect(groups);
        by = group -> (length(first(group)), first(last(group))))
    # The statements of `members`: `name(v)` names a value and `read(port)` is
    # a batched port's entry at the current coordinate, read once in `reads`.
    function group_statements!(block, members, name, read, reads = Dict{ValueId,Symbol}())
        for k in members
            r = p.recipes[k]
            args = Any[]
            for input in r.inputs
                cid = canon_id(g, input.id)
                if haskey(prepared_arguments, cid)
                    push!(args, get!(reads, cid) do
                        element = gensym(Symbol(:plate_element_, input.name))
                        push!(block.args, Expr(:(=), element, read(cid)))
                        element
                    end)
                else
                    push!(args, name(input))
                end
            end
            push!(block.args, Expr(:(=), name(only(r.outputs)), callexpr(k, r, args)))
            length(analysis.recipe_dependencies[k]) == length(prepared_arguments) ||
                _keep_last!(block, length(block.args) - 1, get(reused, k, false), args, name(only(r.outputs)))
        end
        block
    end
    for (roots, members) in ordered_groups
        # `_broadcast_getindex` implements Julia's scalar, Ref, and singleton
        # projection at the current Cartesian coordinate.
        block = group_statements!(Expr(:block), members, nm, cid ->
            Expr(:call, GlobalRef(Base.Broadcast, :_broadcast_getindex),
                 prepared_arguments[cid], index))
        changed = foldl((left, right) -> Expr(:||, left, right),
            (Expr(:call, GlobalRef(@__MODULE__, :_plate_dependency_changed),
                  index, previous, prepared_arguments[root])
             for root in sort!(collect(roots); by = root -> have_rank[root])))
        push!(loopbody.args, Expr(:if, Expr(:||, first_coordinate, changed), block))
    end

    want = analysis.want
    result = gensym(reduce === nothing ? :collected : :accumulator)
    if reduce === nothing
        push!(body.args, Expr(:(=), result,
            Expr(:call, GlobalRef(@__MODULE__, :_plate_similar),
                 broadcast_arguments, valtype(want), output_axes)))
        push!(loopbody.args,
              Expr(:(=), Expr(:ref, result, index), nm(want)))
    elseif reduce === :+
        T = _batched_sum_type!(body, p, ordered_groups, nm, prepared_arguments, output_axes, want)
        push!(body.args, Expr(:(=), result,
            Expr(:call, GlobalRef(@__MODULE__, :_plate_total_seed), T, valtype(want))))
        push!(loopbody.args, Expr(:(=), result,
            Expr(:call, GlobalRef(@__MODULE__, :_plate_total_add), result, nm(want))))
    else
        # Any other operator starts from the first cell, as Julia's `reduce`.
        push!(body.args, Expr(:local, Expr(:(::), result, valtype(want))))
        push!(loopbody.args, Expr(:(=), result,
            Expr(:if, first_coordinate, nm(want), Expr(:call, reduce, result, nm(want)))))
    end

    push!(loopbody.args, Expr(:(=), previous, index))
    push!(loopbody.args, Expr(:(=), first_coordinate, false))
    pushfirst!(loopbody.args, Expr(:if, first_coordinate,
                                   Expr(:(=), previous, index)))
    iteration = Expr(:call, GlobalRef(Base, :CartesianIndices), output_axes)
    broadcast_loop = Expr(:block, Expr(:(=), previous, nothing),
        Expr(:(=), first_coordinate, true),
        Expr(:for, Expr(:(=), index, iteration), loopbody))
    direct_loop = reduce === nothing || reduce === :+ ?
        _batched_direct_loop(p, ordered_groups, group_statements!, nm, raw_arguments,
                             output_axes, result, reduce, want) : nothing
    if direct_loop === nothing
        append!(body.args, broadcast_loop.args)
    else
        push!(body.args, Expr(:if,
            foldl((left, right) -> Expr(:&&, left, right),
                  Any[Expr(:call, GlobalRef(@__MODULE__, :_plate_spans_axis), output_axes,
                           raw_arguments[canon_id(g, value.id)]) for value in analysis.mapped]),
            direct_loop, broadcast_loop))
    end
    # Without a cell: what Julia's `reduce` gives or throws.
    reduce === nothing || reduce === :+ || push!(body.args, Expr(:if, first_coordinate,
        Expr(:(=), result, Expr(:call, GlobalRef(Base, :reduce_empty), reduce, valtype(want)))))
    total = reduce === :+ ? Expr(:call, GlobalRef(@__MODULE__, :_plate_total_value), result) : result
    push!(body.args, Expr(:return, total))
    Expr(:function, Expr(:tuple, argexprs...), body)
end

# The loop of `lower_batched` where every batched argument is an array with the
# plate's axes: each cell reads its own entries (`_plate_read`), so no value is
# kept from the cell before, and the compiler can make the loop vector code.
# The general loop's kept values and their tests ran it one cell at a time, 8
# times slower for a cell of two operations. It names its own locals, as the
# direct copy of an authored plate's loop does (`_plate_direct_read_loop`).
# `nothing` where a cell writes outside itself or leaves the loop.
function _batched_direct_loop(p::Plan, groups, group_statements!, name, raw_arguments,
                              output_axes, result::Symbol, reduce, want::Value)
    any(r -> r.effectful, p.recipes) && return nothing
    g = p.graph
    looped = Dict{ValueId,Symbol}()
    declarations = Any[]
    for (_, members) in groups, k in members
        out = only(p.recipes[k].outputs)
        direct = looped[canon_id(g, out.id)] = _plate_direct_local(name(out))
        push!(declarations, Expr(:local, Expr(:(::), direct, valtype(out))))
    end
    # A want that is a batched port or no cell's value keeps the general loop.
    haskey(looped, canon_id(g, want.id)) || return nothing
    index, linear = gensym(:plate_index), gensym(:plate_linear)
    cell = Expr(:block, Expr(:(=), index, Expr(:call, GlobalRef(Base, :CartesianIndex), linear)),
                declarations...)
    reads = Dict{ValueId,Symbol}()
    for (_, members) in groups
        group_statements!(cell, members, v -> get(looped, canon_id(g, v.id), name(v)), cid ->
            _inbounds_value(Expr(:call, GlobalRef(@__MODULE__, :_plate_read),
                                 raw_arguments[cid], index)), reads)
    end
    # The locals an inlined source binds have one name per recipe.
    bound = Dict{Symbol,Symbol}(local_name => _plate_direct_local(local_name)
        for local_name in _local_symbols!(Set{Symbol}(), cell)
        if _inline_local_parts(local_name) !== nothing)
    cell = _substitute_symbols(cell, bound)
    value = looped[canon_id(g, want.id)]
    push!(cell.args, reduce === nothing ?
        _inbounds_expr(Expr(:(=), Expr(:ref, result, index), value)) :
        Expr(:(=), result, Expr(:call, GlobalRef(@__MODULE__, :_plate_total_add), result, value)))
    _plate_has_loop_control(cell) && return nothing
    loop(cell) = _simd_loop(Expr(:for, Expr(:(=), linear,
        Expr(:call, GlobalRef(@__MODULE__, :_plate_simd_cells), output_axes)), cell))
    decided = _batched_decided_cells(cell, value)
    decided === nothing && return loop(cell)
    condition, taken, otherwise = decided
    Expr(:if, Expr(:call, GlobalRef(Core, :isa), condition, GlobalRef(Core, :Bool)),
        Expr(:if, condition, loop(taken), loop(otherwise)), loop(cell))
end

# The cell of `_batched_direct_loop` whose result `value` is a lazy branch on a
# value the program holds before the loop: that value's name, and the cell with
# either arm in place of the branch. The loop then runs once per arm under one
# test: with the test in the cell the compiler left it in the loop, which took
# 1.4 times as long for a cell of an `exp` and a `log1p`. Only a `Bool` is
# decided, for the reasons `_batched_decide_shared_branch` gives. `nothing` for
# any other cell.
function _batched_decided_cells(cell::Expr, value::Symbol)
    k = findfirst(s -> Meta.isexpr(s, :(=), 2) && s.args[1] === value, cell.args)
    k === nothing && return nothing
    parts = _batched_branch_parts(cell.args[k].args[2])
    parts === nothing && return nothing
    condition = parts.condition
    condition isa Symbol || return nothing
    bound = findlast(binding -> binding.args[1] === condition, parts.bindings)
    held = bound === nothing ? condition : parts.bindings[bound].args[2]
    held isa Symbol && _program_bound!(_ProgramNameCounts(), cell)[held] == 0 || return nothing
    function decided(arm)
        chosen = copy(cell)
        chosen.args[k] = Expr(:(=), value, Expr(:let, Expr(:block, copy.(parts.bindings)...),
                                                arm isa Expr ? copy(arm) : arm))
        chosen
    end
    held, decided(parts.taken), decided(parts.otherwise)
end

# The parts of a statement's right-hand side that is an inlined lazy branch,
# `let bindings; if condition; a; else; b; end; end` (`_inline_source_form`),
# or `nothing` for any other form.
function _batched_branch_parts(rhs)
    Meta.isexpr(rhs, :let, 2) || return nothing
    header, value = rhs.args
    bindings = Meta.isexpr(header, :block) ? header.args : Any[header]
    all(binding -> Meta.isexpr(binding, :(=), 2) && binding.args[1] isa Symbol,
        bindings) || return nothing
    while Meta.isexpr(value, :block)
        statements = Any[s for s in value.args if !(s isa LineNumberNode)]
        length(statements) == 1 || return nothing
        value = only(statements)
    end
    Meta.isexpr(value, :if, 3) || return nothing
    otherwise = value.args[3]
    Meta.isexpr(otherwise, :elseif) && (otherwise = Expr(:if, otherwise.args...))
    (; bindings, condition = value.args[1], taken = value.args[2], otherwise)
end

# `name = f(arguments...)` with exactly `n` arguments, as those arguments, or
# `nothing` for any other statement.
function _batched_call_arguments(statement, f::GlobalRef, n::Int)
    Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol || return nothing
    call = statement.args[2]
    Meta.isexpr(call, :call, n + 1) && call.args[1] === f || return nothing
    call.args[2:end]
end

# Whether `node` names one of `names`.
function _batched_names_any(node, names::Set{Symbol})
    found = false
    _program_each_symbol(node; declarations = false) do name
        found |= name in names
    end
    found
end

# The arrays `node` stores into: `array[...] = value`.
function _batched_stored!(found::Set{Symbol}, node)
    node isa Expr && node.head !== :quote || return found
    node.head === :(=) && Meta.isexpr(node.args[1], :ref) &&
        node.args[1].args[1] isa Symbol && push!(found, node.args[1].args[1])
    foreach(arg -> _batched_stored!(found, arg), node.args)
    found
end

# The preprocessed arguments `cell` reads at a coordinate.
function _batched_reads!(found::Vector{Any}, node)
    node isa Expr && node.head !== :quote || return found
    Meta.isexpr(node, :call, 3) &&
        node.args[1] === GlobalRef(Base.Broadcast, :_broadcast_getindex) &&
        push!(found, node.args[2])
    foreach(arg -> _batched_reads!(found, arg), node.args)
    found
end

"""
    _batched_decide_shared_branch(ast::Expr, active) -> Expr

For the gradient of a program in its HAVE positions `active`, decide once each
batched traversal's terminal lazy branch whose condition is a `Bool` the
program holds before that traversal. `ast` is a program after the stable
rewrites: `lower_batched`'s own, or an outer kernel's with such a traversal
spliced into it.

A traversal is a top-level loop over the coordinates of axes that
`_plate_require_axes` returned. It is decided where

- an active input reaches one of the arguments it reads at its coordinates:
  the argument is the input, or a value a top-level statement computes from
  one (a gradient there writes an adjoint per coordinate; a gradient in shared
  inputs alone keeps the traversal as written);
- exactly one statement of the traversal is an inlined lazy branch whose
  condition is a name the traversal does not assign and the program assigns
  before it (an argument, or the value of a recipe no batched port decides);
- that statement's value goes straight into the traversal's result: the next
  statement stores it at the coordinate of an array, or reduces it into an
  accumulator, that the program holds before the traversal.

The traversal is then emitted once per arm under a test of that value, with
the statement as the arm: the coordinates of the taken arm hold no statement
of the other, which a reverse pass otherwise pays for in every cell. The
authored plate's lowering does the same for a cell that is such a branch
(`_plate_shared_branch`).

This pass decides a value only: a `Bool` the program already holds. Reading a
`Bool` has no effect, cannot throw and has no method to select, so testing it
once is what testing it in every cell is (CONTRIBUTING.md, "Lazy branches"). A
condition that is a call is outside the pass and stays in its cell, called
there as before. That is the scope of this pass and no rule about such
conditions: a pure invariant comparison may be decided once where its dispatch
and observable behaviour are preserved, and this pass does not attempt it. A
kernel whose branch this pass should decide names the condition as a value of
its graph. The two traversals are selected only where the value is a `Bool` when
the program runs. For any other value the one traversal runs as written, so a
call with an argument of another type keeps its behaviour. The traversals are
the program's own loop, so no body depends on the data or its length. Any
other program is returned as it is.
"""
function _batched_decide_shared_branch(ast::Expr, active)
    Meta.isexpr(ast, :function, 2) && Meta.isexpr(ast.args[1], :tuple) &&
        Meta.isexpr(ast.args[2], :block) || return ast
    signature, body = ast.args
    # What an active input reaches: itself, and every name assigned by a
    # top-level statement that reads a reached name.
    reached = Set{Symbol}()
    for position in _ad_selector_indices(active)
        1 <= position <= length(signature.args) - 2 || continue
        name = _program_parameter(signature.args[position + 2])
        name === nothing || push!(reached, name)
    end
    isempty(reached) && return ast
    held = Set{Symbol}(name for name in map(_program_parameter, signature.args)
                       if name !== nothing)
    wrapped = Dict{Symbol,Any}()      # a broadcastable object's name => what it wraps
    prepared = Dict{Symbol,Symbol}()  # a preprocessed argument's name => its object's
    axes = Set{Symbol}()              # the names `_plate_require_axes` assigned
    decided = body
    for (position, statement) in enumerate(body.args)
        # The traversal itself, or beside its direct copy
        # (`_batched_direct_loop`), which has decided its branch already.
        beside = Meta.isexpr(statement, :if, 3) && Meta.isexpr(statement.args[3], :block) &&
            !isempty(statement.args[3].args) && Meta.isexpr(statement.args[3].args[end], :for, 2)
        if beside || Meta.isexpr(statement, :for, 2)
            loop = beside ? statement.args[3].args[end] : statement
            traversal = _batched_decided_traversal(loop, held, reached, wrapped,
                                                   prepared, axes)
            if traversal !== nothing
                decided === body && (decided = copy(body))
                if beside
                    decided.args[position].args[3].args[end] = traversal
                else
                    decided.args[position] = traversal
                end
            end
        end
        if _batched_names_any(statement, reached)
            _program_bound!(reached, statement; declarations = false)
            _batched_stored!(reached, statement)
        end
        Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol || continue
        name = statement.args[1]
        push!(held, name)
        delete!(wrapped, name); delete!(prepared, name); delete!(axes, name)
        arguments = _batched_call_arguments(statement, GlobalRef(Base, :broadcastable), 1)
        arguments === nothing || (wrapped[name] = arguments[1])
        arguments = _batched_call_arguments(statement, GlobalRef(Base.Broadcast, :preprocess), 2)
        arguments !== nothing && arguments[1] === nothing && arguments[2] isa Symbol &&
            (prepared[name] = arguments[2])
        _batched_call_arguments(statement, GlobalRef(@__MODULE__, :_plate_require_axes), 1) ===
            nothing || push!(axes, name)
    end
    decided === body ? ast : Expr(:function, signature, decided)
end

# The traversal `loop` under a test of the `Bool` its terminal branch reads,
# once per arm and once as written, or `nothing` where it is no batched
# traversal an active input reaches or holds no such branch
# (`_batched_decide_shared_branch`).
function _batched_decided_traversal(loop::Expr, held::Set{Symbol}, reached::Set{Symbol},
                                    wrapped::Dict{Symbol,Any}, prepared::Dict{Symbol,Symbol},
                                    axes::Set{Symbol})
    header, cell = loop.args
    Meta.isexpr(header, :(=), 2) && header.args[1] isa Symbol &&
        Meta.isexpr(cell, :block) || return nothing
    index, iteration = header.args
    Meta.isexpr(iteration, :call, 2) &&
        iteration.args[1] === GlobalRef(Base, :CartesianIndices) &&
        iteration.args[2] in axes || return nothing
    # Every argument read at a coordinate is one the program preprocessed from
    # a broadcastable object, and an active input reaches one of them.
    reads = _batched_reads!(Any[], cell)
    isempty(reads) && return nothing
    reaches = false
    for argument in reads
        argument isa Symbol && haskey(prepared, argument) &&
            haskey(wrapped, prepared[argument]) || return nothing
        reaches |= _batched_names_any(wrapped[prepared[argument]], reached)
    end
    reaches || return nothing
    # A group of the traversal: `if first || changed; statements; end`.
    group(statement) = Meta.isexpr(statement, :if, 2) &&
        Meta.isexpr(statement.args[1], :||, 2) && Meta.isexpr(statement.args[2], :block)
    assignments = _program_bound!(_ProgramNameCounts(), cell)
    inner(name) = name === index || assignments[name] > 0
    decided = nothing
    candidates = 0
    for (g, statements) in enumerate(cell.args)
        group(statements) || continue
        for (i, statement) in enumerate(statements.args[2].args)
            Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol || continue
            parts = _batched_branch_parts(statement.args[2])
            parts === nothing && continue
            # The condition is a name: one the statement binds to a name held
            # before the traversal, or such a name itself.
            condition = parts.condition
            condition isa Symbol || continue
            bound = findlast(binding -> binding.args[1] === condition, parts.bindings)
            value = bound === nothing ? condition : parts.bindings[bound].args[2]
            value isa Symbol && value in held && !inner(value) || continue
            candidates += 1
            decided = (g, i, parts, value)
        end
    end
    candidates == 1 || return nothing
    g, i, parts, value = decided
    # Distribute the reduction or store over the branch that supplies its
    # cell value. Distributing through further row work duplicates that
    # work in the reverse program, e.g. a density's Jacobian adjustment.
    group_body = cell.args[g].args[2]
    i == length(group_body.args) && g < length(cell.args) || return nothing
    terminal = group_body.args[i].args[1]
    store = cell.args[g+1]
    Meta.isexpr(store, :(=), 2) || return nothing
    dest, rhs = store.args
    collected = Meta.isexpr(dest, :ref, 2) && dest.args[1] isa Symbol &&
        dest.args[1] in held && !inner(dest.args[1]) && dest.args[2] === index &&
        rhs === terminal
    reduced = dest isa Symbol && dest in held && assignments[dest] == 1 &&
        Meta.isexpr(rhs, :call, 3) && rhs.args[2] === dest && rhs.args[3] === terminal
    collected || reduced || return nothing
    # A selected traversal is a copy of the loop whose branch statement keeps
    # its bindings and one arm. Both are taken from that copy, which owns its
    # expression nodes; an arm may be any syntax leaf (a name, a literal).
    function traversal(taken::Bool)
        selected = copy(loop)
        statement = selected.args[2].args[g].args[2].args[i]
        own = _batched_branch_parts(statement.args[2])
        statement.args[2] = Expr(:let, Expr(:block, own.bindings...),
                                 taken ? own.taken : own.otherwise)
        selected
    end
    Expr(:if, Expr(:call, GlobalRef(Core, :isa), value, GlobalRef(Core, :Bool)),
        Expr(:block, Expr(:if, value, Expr(:block, traversal(true)),
                          Expr(:block, traversal(false)))),
        Expr(:block, copy(loop)))
end

"""
    transform(ast, passes...) -> Expr

Apply zero or more AST passes (each an `Expr -> Expr` function) in order. This
is the extension point for simplification, mutation/bufferization, or
backend-specific rewrites; it must not change planning semantics (gist §9).
"""
transform(ast::Expr, passes...) = foldl((a, pass) -> pass(a), passes; init = ast)

"""
    compile(ast::Expr) -> callable

Compile a lowered `Expr` into a native Julia function via
`RuntimeGeneratedFunctions`. The returned callable takes `(constants, callables, args...)`.
Prepared callables may be stored as package-level constants: during package
precompilation, the package being compiled owns the generated expression cache.
Global names in the lowered body still resolve in `ReactiveKernels`. The
callable does not hold the expression; the cache retains it for
`RuntimeGeneratedFunctions.get_expression`. A program that a loaded package
image compiled returns that image's generated function, with the code the
image compiled for it. This holds as well for a package image that a system
image holds.
"""
compile(ast::Expr) =
    _compile(ast, @__MODULE__, GlobalRef(@__MODULE__, Symbol("@_native_context")))

# `compile` of a body a derivative is taken of or generated from, or of a
# compiled body whose arguments alone changed: its loops run as they are
# written, without a last vector step (vector_tails.jl).
_compile_as_written(ast::Expr) =
    _compile(ast, @__MODULE__, GlobalRef(@__MODULE__, Symbol("@_native_context"));
             vector_tails = false)

# RuntimeGeneratedFunctions names a module in a program's content id by its
# path (`fullname`), so that the id a package image computed for a program is
# the id of the same program once the image is loaded. Re-evaluating a module
# definition (a REPL or test file `include`d again, `include_string`) makes a
# second module object at the first one's path, and the two modules' programs
# then had one id although each reads its own bindings: RGF's body cache
# returned the first body for that id, and the method compiled for the
# callable's type ran it. A kernel prepared from the new module's `@kernel`
# silently called the old module's functions (snag `prepared-kernel-b879ce51`).
# So each module a program names has a generation in this process: the number
# of distinct module objects at its path that were named before it, 0 for the
# first. A program naming a module of a later generation begins with a
# `_ModuleGenerations` statement listing those, which changes its id and lowers
# to nothing. A program naming only first modules keeps the id it has in every
# process. Registering a loaded image makes the image's modules the first at
# their paths (`_register_image_programs`), so a module that replaces one of
# them is never served the image's programs.
struct _ModuleGenerations
    generations::Tuple
end

# Each path's module objects, the last one named first. A collected module
# keeps its generation. A law's endpoint is compiled in a generated function's
# generator, so this table has no lock (`_EntryChain`).
struct _ModuleGeneration
    path::Tuple{Vararg{Symbol}}
    ref::WeakRef
    generation::Int
end
const _MODULE_GENERATIONS = _entry_chains(_ModuleGeneration, 256)

function _module_generation(m::Module)
    path = fullname(m)
    chain = _MODULE_GENERATIONS[hash(path) % length(_MODULE_GENERATIONS) + 1]
    first = @atomic :acquire chain.first
    while true
        generation = 0
        link = first
        while link !== nothing
            named = link.entry
            if named.path == path
                named.ref.value === m && return named.generation
                generation = max(generation, named.generation + 1)
            end
            link = link.next
        end
        first, added = _add_entry!(chain, first, _ModuleGeneration(path, WeakRef(m), generation))
        added && return generation
    end
end

# Make `m` and its submodules the first modules at their paths.
function _first_module_generations!(m::Module, visited::Vector{Module} = Module[])
    any(v -> v === m, visited) && return nothing
    push!(visited, m)
    _module_generation(m)
    for name in names(m; all = true)
        Base.invokelatest(isdefined, m, name) || continue
        value = Base.invokelatest(getglobal, m, name)
        value isa Module && value !== m && parentmodule(value) === m &&
            _first_module_generations!(value, visited)
    end
    nothing
end

_note_module!(found::Vector{Module}, m::Module) =
    (any(f -> f === m, found) || push!(found, m); nothing)

# The modules a program's content id names (RuntimeGeneratedFunctions'
# `expr_to_id`): those of its global references and module literals, and the
# modules of the types it embeds, of the values it embeds and of their fields.
function _program_modules!(found::Vector{Module}, @nospecialize(x), seen::IdDict{Any,Nothing})
    if ismutable(x)
        haskey(seen, x) && return nothing
        seen[x] = nothing
    end
    if x isa Expr
        for arg in x.args
            _program_modules!(found, arg, seen)
        end
    elseif x isa GlobalRef
        _note_module!(found, x.mod)
    elseif x isa Module
        _note_module!(found, x)
    elseif x isa Symbol || x isa LineNumberNode || x isa String
        nothing
    elseif x isa DataType
        _note_module!(found, x.name.module)
        for p in x.parameters
            _program_modules!(found, p, seen)
        end
    elseif x isa Union
        _program_modules!(found, x.a, seen)
        _program_modules!(found, x.b, seen)
    elseif x isa UnionAll
        _program_modules!(found, x.var, seen)
        _program_modules!(found, x.body, seen)
    elseif x isa TypeVar
        _program_modules!(found, x.lb, seen)
        _program_modules!(found, x.ub, seen)
    else
        T = typeof(x)
        _program_modules!(found, T, seen)
        if x isa _ElementStorage
            isprimitivetype(eltype(x)) && return nothing
            for i in eachindex(x)
                isassigned(x, i) && _program_modules!(found, x[i], seen)
            end
        elseif !isprimitivetype(T)
            for i in 1:nfields(x)
                isdefined(x, i) && _program_modules!(found, getfield(x, i), seen)
            end
        end
    end
    nothing
end

# `ast` with a `_ModuleGenerations` statement when it names a module that is
# not the first at its path.
function _distinguish_module_generations(ast::Expr)
    found = Module[]
    _program_modules!(found, ast, IdDict{Any,Nothing}())
    generations = Tuple{Tuple{Vararg{Symbol}},Int}[]
    for m in found
        generation = _module_generation(m)
        generation == 0 || push!(generations, (fullname(m), generation))
    end
    isempty(generations) && return ast
    ast.head in (:->, :function) && length(ast.args) == 2 || throw(ArgumentError(
        "cannot compile `$(ast.head)` expression: expected a function expression"))
    Expr(ast.head, ast.args[1],
         Expr(:block, _ModuleGenerations(Tuple(sort!(generations; alg = InsertionSort))), ast.args[2]))
end

# What `RuntimeGeneratedFunctions.get_expression(f)` returns. A package that
# prepares kernels inside one call while it is precompiled gets its cache of
# expressions during that call. `get_expression` would read the new binding from
# an older world, which Julia 1.12 warns about and a later version refuses.
Base.@nospecializeinfer function _stored_expression(@nospecialize(f))
    program = _native_generated_function(f)::RuntimeGeneratedFunctions.RuntimeGeneratedFunction
    parameters = (typeof(program)::DataType).parameters
    argnames = parameters[1]::Tuple{Vararg{Symbol}}
    Expr(:->, Expr(:tuple, argnames...), _companion_cached_body(parameters[2], parameters[4]))
end

# The expression of the compiled program `f` as it was lowered, without the
# statement `_distinguish_module_generations` added and without the statement
# scopes `_compile` added (`_source_markers`, ad_cost.jl).
function _program_expression(@nospecialize(f))
    ex = _strip_source_markers(_stored_expression(f))
    ex isa Expr && length(ex.args) == 2 || return ex
    body = ex.args[2]
    body isa Expr && body.head === :block && length(body.args) == 2 &&
        body.args[1] isa _ModuleGenerations || return ex
    Expr(ex.head, ex.args[1], body.args[2])
end

# The program's own source location. The calls of plate programs below are
# generated before the statement marker code in ad_cost.jl is loaded.
const _SOURCE_MARKER_PREFIX = "rk:"
const _SOURCE_MARKER_PROGRAM = "(other statements)"
const _SOURCE_SCOPE_LINE = 1
const _SOURCE_PROGRAM_LINE = LineNumberNode(_SOURCE_SCOPE_LINE,
    Symbol(_SOURCE_MARKER_PREFIX, _SOURCE_MARKER_PROGRAM))

# `compile` with the body's global names resolved in `context` instead of RK.
# `native_context` names a macro defined in `context` that returns its argument
# unchanged, as `@_native_context` below does: its hygiene qualifies the globals.
# A package whose lowered bodies name its own functions compiles them this way.
# A summed vector-softplus plate gains its last vector step here
# (`_vector_tails`), as `code_expr` shows it.
function _compile(ast::Expr, context::Module, native_context::GlobalRef;
                  vector_tails::Bool = true)
    _has_inline_plate_programs(ast) &&
        (ast = _inline_plate_programs(ast; expand = _inline_native_plate_program))
    ast = _compilable(ast, context, native_context; vector_tails)
    # Statement scopes for profiles (`_source_markers`, ad_cost.jl): debug
    # information only, so the compiled code is unchanged.
    ast = _generated_scope_lines(_single_loop_iterations(_source_markers(ast)))
    f = RuntimeGeneratedFunction(context, context, ast)
    image = _image_program(f)
    image === nothing || return image
    cache_module = something(_image_target_module(), context)
    cache_module === context && return RuntimeGeneratedFunctions.drop_expr(f)
    Base.invokelatest(RuntimeGeneratedFunctions.init, cache_module)
    _mark_generated_callfunc_recursion!(cache_module)
    # The cache and generated method must share an owner on Julia 1.12: a
    # generator defined in an older dependency cannot read new global bindings.
    # Julia's macro hygiene resolves globals in `context` while preserving
    # lexical scopes, rather than guessing which symbols in the body are free names.
    qualified = _qualified_program(ast, context, native_context)
    native = Base.invokelatest(RuntimeGeneratedFunction, cache_module, cache_module, qualified)
    # The call needs only the callable's type. A retained body is a mutable
    # `Expr` in every prepared callable, and wherever the generated call is not
    # inlined, such as a prepared lazy-arm child, Julia passes the callable by
    # reference; ordinary Enzyme reverse then cannot prove it read-only.
    native = Base.invokelatest(RuntimeGeneratedFunctions.drop_expr, native)
    # A function built before the new context method becomes visible needs this
    # barrier, e.g. in a builder that immediately warms its first kernel. Every
    # function of an image has it, whether this caller needs it or not: a
    # program that calls this one holds its type, barrier included, in its own
    # body and so in its id, which must not depend on the caller's world.
    program = _PrecompileWarmFunction(native)
    _record_image_program!(cache_module, f, program)
    program
end

macro _native_context(ast)
    ast
end

# `ast` as `_compile` hands it to `RuntimeGeneratedFunctions`: its plate programs
# compiled, and its names and embedded values in their canonical form.
function _compilable(ast::Expr, context::Module, native_context::GlobalRef;
                     vector_tails::Bool = true)
    vector_tails && (ast = _vector_tails(ast))
    ast = _compile_plate_programs(_lift_comprehensions(ast), context, native_context;
                                  vector_tails)
    _distinguish_module_generations(
        _canonical_embedded(_canonical_locals(_canonical_globals(ast))))
end

# `ast` with its globals resolved in `context`, for a cache in another module.
function _qualified_program(ast::Expr, context::Module, native_context::GlobalRef)
    qualified = _single_loop_iterations(macroexpand(context, Expr(:macrocall,
        native_context, LineNumberNode(0), _split_slurping(ast))))
    # Hygiene renames every local through the global `gensym` counter again.
    _canonical_locals(_native_parameter_names(ast, qualified))
end

# From Julia 1.12 on, macro hygiene returns the iteration of every `for` loop
# as a block, one iteration included: `for i in 1:n` comes back as
# `for begin var"#1#i" = 1:n end`, where 1.10 and 1.11 return the assignment
# itself. The two are one loop. Every program `_compile` compiles takes the
# single assignment, so a compiled body reads alike on every Julia version for
# its readers (`_program_expression`): the C++ and JAX emitters, which
# translate a loop of one iteration only, and the analyses of compiled bodies.
# A loop over several iterations (`for i in a, j in b`) keeps its block.
# Unchanged subtrees are shared; nothing is written in place.
_single_loop_iterations(x) = x
function _single_loop_iterations(ex::Expr)
    ex.head in (:quote, :inert) && return ex
    args = ex.args
    for (k, arg) in enumerate(ex.args)
        new = _single_loop_iterations(arg)
        new === arg && continue
        args === ex.args && (args = copy(ex.args))
        args[k] = new
    end
    if ex.head === :for && length(args) == 2 && Meta.isexpr(args[1], :block)
        iterations = Any[a for a in args[1].args if !(a isa LineNumberNode)]
        if length(iterations) == 1 && Meta.isexpr(only(iterations), :(=), 2)
            args === ex.args && (args = copy(ex.args))
            args[1] = only(iterations)
        end
    end
    args === ex.args ? ex : Expr(ex.head, args...)
end

# `loop` as `Base.@simd` expands it. From Julia 1.13 on its outer loop comes back
# with a block for its iteration too, and the passes over a program that is not
# compiled yet read the assignment: `_lower_indexed_invariants` counts the reads of
# a table by it.
_simd_loop(loop::Expr) = _single_loop_iterations(macroexpand(@__MODULE__,
    Expr(:macrocall, GlobalRef(Base, Symbol("@simd")), LineNumberNode(0), loop)))

# `for j in a, i in b; body; end`, a loop over several iterations, is Julia's
# loop nest: `i` runs fastest, `b` is evaluated anew for each `j` (it may read
# `j`), and `continue` goes to the next `i`. That is the nest of one-iteration
# loops the emitters translate, except that `break` leaves the whole nest: a
# `break` of the nest's own body (not of a loop, function or comprehension in
# it) sets a flag, local to the nest, that each enclosing level tests after its
# inner loop.
#
# Each pass of the body begins with every variable as its loop bound it: a body
# that assigns `j` does not change it for the next `i`. Such a loop runs over a
# name of its own, and what reads `j` inside begins with `j` set to that.
# `last`: for the innermost loop too, or a single one, in a target whose loop
# variables cannot be assigned.
#
# The rewrite of one `for` expression, or `ex` itself when it needs none.
const _NEST_BREAK = Symbol("rk#nest_break")
function _nested_loop_iterations(ex; last::Bool = false)
    Meta.isexpr(ex, :for, 2) || return ex
    iterations = Meta.isexpr(ex.args[1], :block) ?
        Any[a for a in ex.args[1].args if !(a isa LineNumberNode)] : Any[ex.args[1]]
    levels = length(iterations)
    levels >= 1 && all(a -> Meta.isexpr(a, :(=), 2), iterations) || return ex
    assigned = _nest_assigned!(Set{Symbol}(), ex.args[2])
    # The variables of each loop that need a name for what the loop bound.
    owned = Vector{Symbol}[level == levels && !last ? Symbol[] :
        Symbol[name for name in _nest_variables!(Symbol[], iterations[level].args[1]) if name in assigned]
        for level in 1:levels]
    levels >= 2 || !isempty(only(owned)) || return ex
    # Those of them that what a later loop runs over assigns. Each such assignment
    # lasts until the next pass of the variable's own loop, and the body begins with it:
    # the loop binds the variable itself, and a second name takes what each range left.
    ranges = Set{Symbol}[_nest_assigned!(Set{Symbol}(), iteration.args[2]) for iteration in iterations]
    left = Vector{Symbol}[Symbol[name for name in owned[level] if any(range -> name in range, ranges[level+1:end])]
        for level in 1:levels]
    foreach((names, moved) -> filter!(name -> !(name in moved), names), owned, left)
    # `inner`, begun with the variables of the first `level` loops that `reads` names.
    function begun(level, reads, inner)
        names = Symbol[name for list in owned[1:level] for name in list
                       if _kernel_mentions_any(reads, Set{Symbol}((name,)))]
        starts = Any[Expr(:local, Expr(:(=), name, _nest_own_name(name))) for name in names]
        if level == levels
            for list in left, name in list
                push!(starts, Expr(:local, Expr(:(=), name, _nest_left_name(name))))
            end
        else
            for name in left[level]
                push!(starts, Expr(:local, Expr(:(=), _nest_left_name(name), name)))
            end
        end
        isempty(starts) ? inner : Expr(:block, starts..., inner)
    end
    function over(level)
        target, range = iterations[level].args
        names = Symbol[name for list in left[1:level-1] for name in list if name in ranges[level]]
        isempty(owned[level]) && isempty(names) && return iterations[level]
        Expr(:(=), _nest_own_names(target, owned[level]), isempty(names) ? range : _nest_leaving(range, names))
    end
    body = levels == 1 ? ex.args[2] : _nest_breaks(ex.args[2])
    breaks = body !== ex.args[2]
    nest = Expr(:for, over(levels), begun(levels, ex.args[2], body))
    for level in levels-1:-1:1
        # Each enclosing level leaves after an inner loop a `break` left.
        inner = breaks ? Expr(:block, nest, Expr(:if, _NEST_BREAK, Expr(:break))) : nest
        nest = Expr(:for, over(level), begun(level, iterations[level+1].args[2], inner))
    end
    breaks ? Expr(:block, Expr(:local, Expr(:(=), _NEST_BREAK, false)), nest) : nest
end
_nest_own_name(name::Symbol) = Symbol("rk#nest_", name)
_nest_left_name(name::Symbol) = Symbol("rk#left_", name)
# `range`, after which the second name of each of `names` holds what `range` left in it.
# The range stays the last expression of its block where that assigns none of them, so
# that an emitter still reads its ends.
function _nest_leaving(range, names)
    keep = Any[Expr(:(=), _nest_left_name(name), name) for name in names]
    if Meta.isexpr(range, :block) && !isempty(range.args)
        value = range.args[end]
        isdisjoint(_nest_assigned!(Set{Symbol}(), value), names) &&
            return Expr(:block, range.args[1:end-1]..., keep..., value)
    end
    value = Symbol("rk#nest_range")
    Expr(:block, Expr(:local, Expr(:(=), value, range)), keep..., value)
end
_nest_own_names(target, names) =
    target isa Symbol ? (target in names ? _nest_own_name(target) : target) :
    target isa Expr ? Expr(target.head, Any[_nest_own_names(a, names) for a in target.args]...) : target
# The variables a loop binds, in their order.
function _nest_variables!(names::Vector{Symbol}, target)
    target isa Symbol && push!(names, target)
    # Inference then knows `target.args`: JSON extends `foreach`.
    target isa Expr || return names
    Meta.isexpr(target, :(::), 2) && _nest_variables!(names, target.args[1])
    Meta.isexpr(target, (:tuple, :parameters)) && foreach(a -> _nest_variables!(names, a), target.args)
    names
end
# The names a loop's body assigns, in the loops, branches and generators in it too,
# and in what those run over. One that such a loop, a `let` or a `local` made
# another variable counts as well: the outer one then has a name of its own that it
# did not need.
function _nest_assigned!(names::Set{Symbol}, ex)
    ex isa Expr || return names
    ex.head in (:quote, :inert, :(->), :function) && return names
    if ex.head in (:for, :let)
        _nest_bound_assigned!(names, ex.args[1])
        return _nest_assigned!(names, ex.args[2])
    elseif ex.head in (:generator, :filter)
        _nest_assigned!(names, ex.args[1])
        foreach(a -> _nest_bound_assigned!(names, a), ex.args[2:end])
        return names
    end
    if ex.head === :tuple
        foreach(a -> _nest_assigned!(names, Meta.isexpr(a, :(=), 2) ? a.args[2] : a), ex.args)
        return names
    end
    _kernel_assignment_head(ex.head) && !startswith(String(ex.head), ".") && length(ex.args) == 2 &&
        _lhs_names!(names, ex.args[1])
    foreach(a -> _nest_assigned!(names, a), ex.args)
    names
end
# The names assigned by what `binding` binds a variable to: `a` in `i = a`, or in each
# of several.
function _nest_bound_assigned!(names::Set{Symbol}, binding)
    Meta.isexpr(binding, :block) && foreach(a -> _nest_bound_assigned!(names, a), binding.args)
    Meta.isexpr(binding, :block) ? names :
        _nest_assigned!(names, Meta.isexpr(binding, :(=), 2) ? binding.args[2] : binding)
end
# `body` with each `break` that leaves the loop it is written in replaced by
# setting `_NEST_BREAK` first, or `body` itself when it has none.
function _nest_breaks(ex)
    ex isa Expr || return ex
    ex.head === :break && return Expr(:block, Expr(:(=), _NEST_BREAK, true), Expr(:break))
    ex.head in (:for, :while, :function, :(->), :quote, :inert, :generator, :comprehension,
                :typed_comprehension) && return ex
    args = ex.args
    for (k, arg) in enumerate(ex.args)
        new = _nest_breaks(arg)
        new === arg && continue
        args === ex.args && (args = copy(ex.args))
        args[k] = new
    end
    args === ex.args ? ex : Expr(ex.head, args...)
end

# Lowering mints its scratch locals with `gensym` (plate axes and indices, scan
# carries, the renamed locals of a spliced embedded kernel), and `gensym` draws
# on a process-global counter: two lowerings of one unchanged plan differ in
# exactly those names. `RuntimeGeneratedFunctions` keys its body cache on a
# content hash of the expression and carries that hash in the callable's TYPE,
# so every fresh lowering would otherwise mint a new `RuntimeGeneratedFunction`
# type — and with it a new `PreparedKernel`/`_ArrayFunction` constructor
# specialization at `prepare` time plus a new `generated_callfunc` expansion at
# the first call — on EVERY `prepare` of an unchanged graph (snag
# `prepare-with-bou-2b4faf57`: ~15–60 ms of compilation per request-time
# `prepare(...; bound = ...)` of a graph embedding a prepared plate child).
# Alpha-rename the gensym'd locals in first-occurrence order before the body
# reaches the cache: identical lowerings then produce byte-identical bodies,
# one callable type, and one compilation per graph shape. Distinct originals
# map to distinct names (the map is a bijection on the symbols it touches), so
# hygiene is preserved; quoted data and every other symbol are untouched. A
# name derived from a gensym carries its counter too (a bound lazy-arm lane,
# `lane_then_##plate_argument#245`), so a `##` anywhere marks one. This can
# also number a generated port whose original name has no counter. `names` gets
# the new name of each.
_lowering_gensym(s::Symbol) =
    (str = String(s); !isempty(str) && (str[1] == '#' || occursin("##", str)))

function _canonical_locals(ast::Expr, names::Dict{Symbol,Symbol} = Dict{Symbol,Symbol}();
                           preserve_labels::Bool = true)
    function canonical(s::Symbol)
        _lowering_gensym(s) || return s
        get!(names, s) do
            Symbol(replace(String(s), r"#\d+" => ""), '#', length(names) + 1)
        end
    end
    # A generated keyword or field name is data, even when the value on
    # its right reads a local with the very same spelling.
    _rename_variables(canonical, ast, preserve_labels)
end

# A body embeds objects: a composed call splices the source operations of the
# endpoint it inlines into its own source (`$(QuoteNode(op))`,
# `_kernel_inline_endpoint_call`), a lazy arm calls a child prepared when its
# caller was defined (`_KernelPreparedChild`), and a spliced operation's record
# holds the values its source captured, a prepared child among them (an
# object's in-place endpoint, `prepared:standardized`). `RuntimeGeneratedFunctions`
# hashes every field of what a body embeds into the body's content id, which
# the callable's type carries. Some of those fields name the build rather than
# the computation: a source operation's definition token (the process-global
# `gensym` counter, which composition merges recipes on) and its module (BRM
# creates one per build, `##RKEmittedModels#N`), and a prepared child's plan,
# lowered AST and recipes, whose value ids come from a process-global counter
# whose namespace's count changes with every value allocated. So every build of
# one program compiled another body of another type, and every reader of it
# compiled again (snag `sampler-runtimeg-13afd928`: an downstream archive sampler, one
# new type per build of the same binding).
#
# The body therefore embeds an execution copy of each object, of the same type:
# what a call reads (a source operation's record, form, call identity and
# throw-stripped twin; a prepared kernel's compiled body and its tables) is
# kept and copied in turn, and what names the build is replaced. A source
# operation takes one token and no module, a value an id in a namespace that
# allocates nothing, numbered in order of first occurrence in the body, and a
# prepared kernel an empty plan, AST and recipes. Captured values and data stay,
# so bodies that run different code or read different values keep different
# ids. Two bodies that agree up to these names share one cached body, whose
# objects are the first one's. That is sound only for objects no call writes,
# so an object that reaches mutable state other than an array of bits or an
# expression (a `Ref`, a cache cell, a `Core.Box`, a dictionary) is embedded as
# it is: its body keeps its own id, as before. An array of bits is data, which a
# kernel only reads, and an expression is code.
# The plan, `lowered_recipes` and `code_expr` keep the original objects.
const _EMBEDDED_SOURCE_TOKEN = :rk_srcop
const _EXECUTION_NAMESPACE = ValueNamespace(UInt(0))
const _EXECUTION_PLAN = Plan(Graph(), Value[], Value[], Recipe[], Dict{ValueId,Recipe}(),
                             0.0, Recipe[])
const _EXECUTION_RECIPE = Recipe(0, (), (), nothing, 0.0, nothing, false)
const _EXECUTION_AST = Expr(:block)

# One body's copies: value ids and generated names in order of first
# occurrence, each object copied once, and whether a copy reached state.
mutable struct _ExecutionCopier
    ids::Dict{ValueId,Int}
    names::Dict{Symbol,Symbol}
    copies::IdDict{Any,Any}
    stateful::Bool
end
_ExecutionCopier() = _ExecutionCopier(Dict{ValueId,Int}(), Dict{Symbol,Symbol}(),
                                      IdDict{Any,Any}(), false)

# The execution copy of `x` alone.
_embedded_execution_copy(@nospecialize(x)) = _execution_copy(_ExecutionCopier(), x)

Base.@nospecializeinfer function _execution_copy(c::_ExecutionCopier, @nospecialize(x))
    # Julia declares these mutable, but nothing writes them.
    x isa Union{Symbol,String,Module,Type} && return x
    T = typeof(x)
    if ismutabletype(T)
        # Data and code; anything else may be written by a call.
        x isa Array && isbitstype(eltype(x)) || x isa Expr || (c.stateful = true)
        return x
    end
    (isbitstype(T) || !isstructtype(T)) && return x
    haskey(c.copies, x) && return c.copies[x]
    y = _execution_copy_object(c, x)
    c.copies[x] = y
    y
end

# An immutable object with each field copied; the object itself when no field changes.
Base.@nospecializeinfer function _execution_copy_object(c::_ExecutionCopier, @nospecialize(x))
    n = nfields(x)
    fields = Vector{Any}(undef, n)
    changed = false
    for i in 1:n
        isdefined(x, i) || return x
        field = getfield(x, i)
        copy = _execution_copy(c, field)
        changed |= copy !== field
        fields[i] = copy
    end
    changed ? _kernel_new_instance(typeof(x), Tuple(fields)) : x
end

_execution_name(c::_ExecutionCopier, name::Symbol) =
    _lowering_gensym(name) ? get!(c.names, name) do
        Symbol(replace(String(name), r"#\d+" => ""), '#', length(c.names) + 1)
    end : name

Base.@nospecializeinfer _execution_copy_object(c::_ExecutionCopier,
                                               @nospecialize(id::ValueId)) =
    ValueId(_EXECUTION_NAMESPACE, get!(() -> length(c.ids) + 1, c.ids, id))

Base.@nospecializeinfer _execution_copy_object(c::_ExecutionCopier,
                                               @nospecialize(v::Value)) =
    _kernel_new_instance(typeof(v), (_execution_copy(c, getfield(v, :id)),
                                     _execution_name(c, getfield(v, :name)),
                                     getfield(v, :declaration)))

Base.@nospecializeinfer _execution_copy_object(c::_ExecutionCopier,
                                               @nospecialize(check::_AuthoredCallCheck)) =
    _program_check(check)

Base.@nospecializeinfer function _execution_copy_object(c::_ExecutionCopier,
                                                        @nospecialize(op::_KernelSourceOp))
    # The retained recipe source belongs to translation, not execution: it
    # contains exactly the build-specific objects this copy canonicalizes.
    _KernelSourceOp(Val(_EMBEDDED_SOURCE_TOKEN), Val(getfield(op, :form)),
                    _execution_copy(c, getfield(op, :f)),
                    _execution_copy(c, getfield(op, :ignored_throws)),
                    _execution_copy(c, getfield(op, :call_identity)), nothing)
end

# A lazy branch keeps its condition and arms. Its arm graphs (`then_spec`,
# `else_spec`) are lowering metadata: lowering reads them from the original
# operation in the plan, and no call reads them. A graph holds mutable tables
# and the value ids its build allocated, so copying one would reach state, and
# the whole embedded value, build names included, would be kept as it is. An
# ordinary branch in a scalar kernel carries arm graphs (`_kernel_expand`), so a
# censored location-scale observation's arm compiled once per build of one
# program (snag `rk-0-1-206-every-58bdc046`). The copy leaves the graphs out.
Base.@nospecializeinfer function _execution_copy_object(c::_ExecutionCopier,
                                                        @nospecialize(b::_KernelBranch))
    parts = Any[_execution_copy(c, getfield(b, f))
                for f in (:call, :condition, :then_arm, :else_arm)]
    getfield(b, :then_spec) === nothing && getfield(b, :else_spec) === nothing &&
        all(i -> parts[i] === getfield(b, i), 1:4) && return b
    _kernel_new_instance(typeof(b), (parts..., nothing, nothing))
end

# `ast` with each object it embeds replaced by its execution copy, unless the
# copy reached state.
_canonical_embedded(ast::Expr) = _canonical_embedded_node(ast)::Expr

# Neither function below is compiled for the type of an embedded object: a
# program embeds one of its own type for every plate.
Base.@nospecializeinfer function _canonical_embedded_value(@nospecialize(value))
    c = _ExecutionCopier()
    copy = _execution_copy(c, value)
    c.stateful ? value : copy
end

Base.@nospecializeinfer function _canonical_embedded_node(@nospecialize(node))
    if node isa QuoteNode
        value = _canonical_embedded_value(node.value)
        return value === node.value ? node : QuoteNode(value)
    end
    node isa Union{Symbol,LineNumberNode,GlobalRef,Number,String,Nothing} && return node
    node isa Expr || return _canonical_embedded_value(node)
    node.head === :quote && return node
    Expr(node.head, Any[_canonical_embedded_node(arg) for arg in node.args]...)
end

# `ast`, a body compiled from `source`, with each execution copy it embeds
# replaced by the object `source` embeds that it stands for. A source
# translator needs this where it reads the compiled body: a prepared kernel's
# copy has no plan to translate, and the recipe source a body was compiled
# from keeps the kernel itself. A copy is matched by the id that decides
# whether two builds share one compiled body, so a body cached from an earlier
# build of the same source finds this build's objects. An object `source`
# does not embed stays as it is.
function _embedded_originals(ast, source)
    plain(value) = value isa Union{Symbol,LineNumberNode,GlobalRef,Number,String,Nothing}
    originals = Dict{Any,Any}()
    function record!(node)
        if node isa Expr
            node.head === :quote || foreach(record!, node.args)
            return
        end
        value = node isa QuoteNode ? node.value : node
        plain(value) && return
        c = _ExecutionCopier()
        copy = _execution_copy(c, value)
        c.stateful || copy === value ||
            (originals[RuntimeGeneratedFunctions.expr_to_id(copy)] = value)
        nothing
    end
    record!(source)
    isempty(originals) && return ast
    original(value) = plain(value) ? value :
        get(originals, RuntimeGeneratedFunctions.expr_to_id(value), value)
    function walk(node)
        if node isa QuoteNode
            value = original(node.value)
            return value === node.value ? node : QuoteNode(value)
        end
        node isa Expr || return original(node)
        node.head === :quote && return node
        Expr(node.head, Any[walk(arg) for arg in node.args]...)
    end
    walk(ast)
end

# A program generator evaluates each lowering in a module of its own (BRM's
# `##RKEmittedModels#N`; RKPPL's `PPLGeneratedModels`, or while an image is
# generated a scope module standing in for it), and hygiene qualifies every
# global a body reads in that module: `ones`, `eltype` and an imported helper
# become `##RKEmittedModels#231.ones`, and so on. The body then differs between
# lowerings of one program, and so does the callable's type (snag
# `compiled-reader-be3cadbb`). Name each global by the module that owns its
# binding instead; a scope module's alias by the binding it stands in for; and
# a constant bound to a module, a named function or a named type by that
# value's own binding: the same reference in every lowering and every process.
# A binding a lowering module itself owns otherwise stays as qualified.
_anonymous_module(m::Module) = (name = String(nameof(m)); !isempty(name) && name[1] == '#')

# Lowering reads the bindings of the modules a program is lowered in: a caller's
# module or a docs page's sandbox, BRM's and RKPPL's generated modules. Before
# Julia 1.12 the first read of a name a module has only from a `using` binds
# the name to that import for good (`isdefined`, `isconst` and `binding_module`
# read it too), and the module can no longer define the name itself. A docs
# page that prepared the uniform example after another module had lowered the
# same kernel, whose branch closure has a parameter `lower`, then failed on
# `lower = -1.0`: "cannot assign a value to imported variable
# ReactiveKernels.lower" (snag `docs-distributio-30373f1f`). So lowering reads
# what a name denotes without binding it: before 1.12 by Julia's own lookup of
# a module's imports (`jl_resolve_owner` and `using_resolve_binding`,
# `src/module.c`, the same in 1.10 and 1.11), recording nothing. From 1.12 a
# read binds nothing for good, and the ordinary reflection applies.
@static if VERSION < v"1.12.0-"
    # The module owning the binding `name` denotes in `m`, or `m` when it
    # denotes none, as `Base.binding_module` answers.
    function _binding_owner(m::Module, name::Symbol)
        Base.isbindingresolved(m, name) && return Base.binding_module(m, name)
        something(_imported_binding_owner(m, name, ()), m)
    end

    # The owner of the binding `m`'s `using`s give `name`, or `nothing`: imports
    # that export different bindings give none, and among equal ones the oldest
    # import wins, a deprecated one only when no other exports the name.
    function _imported_binding_owner(m::Module, name::Symbol, visiting::Tuple)
        m in visiting && return nothing
        found = nothing
        # Newest import first, as Julia searches them.
        for imported in ccall(:jl_module_usings, Any, (Any,), m)::Vector{Any}
            imported = imported::Module
            Base.isexported(imported, name) || continue
            owner = Base.isbindingresolved(imported, name) ?
                Base.binding_module(imported, name) :
                _imported_binding_owner(imported, name, (visiting..., m))
            owner === nothing && continue
            deprecated = Base.isdeprecated(owner, name)
            found === nothing || deprecated || Base.isdeprecated(found, name) ||
                _same_binding(found, owner, name) || return nothing
            (found === nothing || !deprecated) && (found = owner)
        end
        # Julia skips a deprecated binding whose value is `nothing`.
        found === nothing || !Base.isdeprecated(found, name) || !isdefined(found, name) ||
            getglobal(found, name) !== nothing || return nothing
        found
    end

    # The bindings two owners own are the same, or constants of one value.
    _same_binding(a::Module, b::Module, name::Symbol) = a === b ||
        isconst(a, name) && isconst(b, name) && isdefined(a, name) && isdefined(b, name) &&
        getglobal(a, name) === getglobal(b, name)

    # The module whose own binding `name` reads in `m`, or `nothing`. A
    # resolved binding reads through `m` itself: the owner of an
    # `import X: f as g` binding holds it as `f`, not as `g`.
    function _binding_holder(m::Module, name::Symbol)
        Base.isbindingresolved(m, name) && return m
        owner = _binding_owner(m, name)
        Base.isbindingresolved(owner, name) ? owner : nothing
    end
else
    # A name two imports export as distinct constants of one value has no one
    # owner: `Base.binding_module` throws "Constant binding was imported from
    # multiple modules", where 1.10 and 1.11 name the oldest import. The name
    # still reads its value in `m`, so it answers `m`, as for no binding.
    function _binding_owner(m::Module, name::Symbol)
        try
            return _binding_query(Base.binding_module, m, name)::Module
        catch e
            e isa ErrorException && _binding_query(isdefined, m, name) || rethrow()
            return m
        end
    end
    _binding_holder(m::Module, ::Symbol) = m
end

# Generated definitions can refer to a module created after their caller
# entered its world. A runtime KernelSpec instead resolves names and compiles
# its instructions in one world, including these canonicalization probes.
_binding_query(f, m::Module, name::Symbol) =
    _runtime_expansion() === nothing ? Base.invokelatest(f, m, name) : f(m, name)

# `Some(value)` of the binding `name` denotes in `m`, or `nothing` when it
# denotes no defined one. Binds nothing in `m`.
function _global_value(m::Module, name::Symbol)
    holder = _binding_holder(m, name)
    (holder !== nothing && _binding_query(isdefined, holder, name)) || return nothing
    Some(_binding_query(getglobal, holder, name))
end

function _global_isconst(m::Module, name::Symbol)
    holder = _binding_holder(m, name)
    holder !== nothing && _binding_query(isconst, holder, name)
end

Base.@nospecializeinfer function _canonical_global(ref::GlobalRef)
    m, name = ref.mod, ref.name
    (m === Base || m === Core) && return ref
    owner = _binding_owner(m, name)
    # The owner of an `import X: f as g` binding holds it as `f`, and its `g`
    # is another binding or none: such a name is named by its value below.
    owner === m || _global_value(owner, name) !== _global_value(m, name) ||
        return _canonical_global(GlobalRef(owner, name))
    value = _global_value(m, name)
    (value !== nothing && _global_isconst(m, name)) || return ref
    value = something(value)
    origin = _kernel_scope_origin(m)
    origin === m || _global_value(origin, name) !== Some(value) ||
        return _canonical_global(GlobalRef(origin, name))
    named = value isa Type ? Base.unwrap_unionall(value) : nothing
    home = value isa Module ? value :
        value isa Function && Base.issingletontype(typeof(value)) ?
            parentmodule(typeof(value)) :
        named isa DataType ? named.name.module : nothing
    home === nothing && return ref
    own = named isa DataType ? named.name.name : nameof(value)
    (home !== m && !_anonymous_module(home) && _global_value(home, own) === Some(value)) ||
        return ref
    _canonical_global(GlobalRef(home, own))
end

function _canonical_globals(ast::Expr)
    seen = Dict{GlobalRef,GlobalRef}()
    function walk(node)
        node isa GlobalRef && return get!(() -> _canonical_global(node), seen, node)
        node isa Expr || return node
        node.head === :quote && return node
        Expr(node.head, Any[walk(arg) for arg in node.args]...)
    end
    walk(ast)
end

# The ids of `p`'s values in declaration order: its HAVE ports, then each
# recipe's outputs. Generated code orders values this way, never by identity: a
# `ValueId` orders by the key of the namespace that allocated it, and that key
# differs in every process. A program composed of values a package image made
# and values made at run time must preserve its ordering so that the image's
# compiled reader also applies at run time.
function _declaration_order(p::Plan, ids)
    wanted = Set{ValueId}(ids)
    order = ValueId[]
    function take(v)
        cid = canon_id(p.graph, v.id)
        cid in wanted && !(cid in order) && push!(order, cid)
    end
    foreach(take, p.have)
    for r in p.recipes
        foreach(take, r.outputs)
    end
    length(order) == length(wanted) || throw(ArgumentError(
        "values to order are not all values of the plan"))
    order
end

# Preserve the lowered argument names used by operation-table inspection.
# Macro hygiene still owns every local binding and qualifies every global.
function _native_parameter_names(original, qualified)
    original.args[1] isa Expr && original.args[1].head === :tuple &&
        qualified.args[1] isa Expr && qualified.args[1].head === :tuple ||
        return qualified
    names = Dict{Symbol,Symbol}()
    for (old, new) in _zip(original.args[1].args, qualified.args[1].args)
        old = old isa Expr && old.head === :(::) ? old.args[1] : old
        new = new isa Expr && new.head === :(::) ? new.args[1] : new
        old isa Symbol && new isa Symbol && (names[new] = old)
    end
    function restore(node)
        node isa Symbol && return get(names, node, node)
        node isa Expr || return node
        node.head === :quote && return node
        Expr(node.head, Any[restore(arg) for arg in node.args]...)
    end
    restore(qualified)
end

# Whether the generated method of the generated function `f` is visible in the
# caller's world: `Core._hasmethod` on the complete signature, a constant
# inference folds (as for a native source closure, `src/core.jl`). It is not
# while the first compiling call of an image defines that method, and it is
# once the image is loaded, so a loaded image's kernel calls carry no run-time
# image check or latest-world branch.
@generated function _warm_visible(f::F, args::Vararg{Any,N}) where {F,N}
    signature = Expr(:curly, GlobalRef(Core, :Tuple),
        :(typeof(RuntimeGeneratedFunctions.generated_callfunc)), F, args...)
    Expr(:block, Expr(:meta, :inline), :(Core._hasmethod($signature)))
end

@inline function (f::_PrecompileWarmFunction)(args...)
    # Latest-world dispatch only where the context method is not visible yet.
    _warm_visible(f.f, args...) ? f.f(args...) : _precompile_warm_call(f.f, args...)
end

@inline function _precompile_warm_call(f, args...)
    result_type = Core.Compiler.return_type(f, typeof(args))
    # The first call can precede the new method's world. After load, retain
    # the native return type rather than leaking invokelatest's Any result.
    Base.invokelatest(f, args...)::(result_type === Union{} ? Any : result_type)
end

_native_generated_function(f) = f
_native_generated_function(f::_PrecompileWarmFunction) = f.f
RuntimeGeneratedFunctions.get_expression(f::_PrecompileWarmFunction) =
    Base.invokelatest(RuntimeGeneratedFunctions.get_expression, f.f)
RuntimeGeneratedFunctions.drop_expr(f::_PrecompileWarmFunction) =
    _PrecompileWarmFunction(Base.invokelatest(RuntimeGeneratedFunctions.drop_expr, f.f))
@inline RuntimeGeneratedFunctions.generated_callfunc(f::_PrecompileWarmFunction, args...) =
    f(args...)

# RGF caches created in an already-loaded dependency are not part of a
# consumer's package image. Use Julia's actual precompilation target rather
# than the graph's author module: consumers can prepare imported graphs, and
# preparation can run inside helpers or submodules. This is cold-path loader
# state only. Ordinary runtime preparation uses `_compile`'s context module.

# The root module of the package whose image Julia is generating, or `nothing`
# outside incremental package precompilation.
function _image_target_module()
    (ccall(:jl_generating_output, Cint, ()) == 0 ||
     Base.JLOptions().incremental == 0) && return nothing
    target = @static if isdefined(Base, :precompilation_target)
        # Julia 1.10 / 1.11.
        Base.precompilation_target
    elseif isdefined(Base, :precompilation_stack)
        # Julia 1.12+ records nested package precompilation in order.
        isempty(Base.precompilation_stack) ? nothing : last(Base.precompilation_stack)
    else
        error("cannot identify the package owning generated functions during precompilation")
    end
    # Non-package output generation has no package-loader target.
    target === nothing ? nothing : Base.root_module(target)
end

# A program compiled while a package image is generated gets a generated
# function tagged with that image's cache, so an identical program prepared
# after loading the image would mint a new RuntimeGeneratedFunction type and
# compile it again in every process. The image therefore keeps, in its root
# module, the function it made for each program, keyed by the identity of the
# function `compile` makes from the same lowered expression in RK's own cache:
# its argument names and the content id RuntimeGeneratedFunctions computes from
# the body, which is the same in every process. Loading the image registers
# that table, and `compile` returns the image's function for a program in it.
#
# The table keeps the function in the `_PrecompileWarmFunction` that `_compile`
# returned it in. A program that calls it was compiled with that type in its
# body, and a loading process finds it only by building the same body. While the
# wrapper was there only for a caller that could not see the method yet, and
# the table held the bare function, the programs a package built within the call
# that compiled its first one, and that call others, had another id in every
# loading process, which compiled them again.
struct _ImagePrograms
    functions::Dict{Any,Any}
end

const _IMAGE_PROGRAMS = Symbol("#_ReactiveKernels_image_programs")

mutable struct _LoadedImagePrograms
    # Replaced, never mutated, so `compile` reads it without the lock.
    @atomic tables::Vector{_ImagePrograms}
    const lock::ReentrantLock
end

const _LOADED_IMAGE_PROGRAMS = _LoadedImagePrograms(_ImagePrograms[], ReentrantLock())

# A build can look up hundreds of programs. Order the tables once for the
# calling task, and again only if Julia loads another package during the build.
const _IMAGE_PROGRAM_ORDER = gensym(:image_program_order)
mutable struct _ImageProgramOrder
    const preferred::Module
    registered::Vector{_ImagePrograms}
    ordered::Vector{_ImagePrograms}
    found::Bool
end

"""
    ReactiveKernels.with_image_programs(f, mod::Module)
    ReactiveKernels.with_image_programs(MyPackage) do ... end

Run `f()` in the current task, looking first for compiled functions and
closures saved by package `mod`. Pass the loaded package's root module.
For a missing or unusable entry (or a package with no registered programs),
the usual search in package load order still applies.

When two packages precompile the same inner function, each can compile a
different outer function with its own copy. Wrap the whole build so the
inner functions already come from the preferred package when the outer
function is looked up.

For example, include both `graph = MyPackage.build_graph(data)` and
`prepare(graph)` in the block. Calling the resulting reader needs no
preference. A nested call temporarily replaces the preference, which is
restored even if the build throws.
"""
function with_image_programs(f, mod::Module)
    order = _ImageProgramOrder(mod, _ImagePrograms[], _ImagePrograms[], false)
    task_local_storage(f, _IMAGE_PROGRAM_ORDER, order)
end

function _image_program_tables()
    tables = @atomic :acquire _LOADED_IMAGE_PROGRAMS.tables
    isempty(tables) && return tables, false
    order = get(task_local_storage(), _IMAGE_PROGRAM_ORDER, nothing)
    order isa _ImageProgramOrder || return tables, false
    order.registered === tables && return order.ordered, order.found
    mod = order.preferred
    preferred = isdefined(mod, _IMAGE_PROGRAMS) ? getglobal(mod, _IMAGE_PROGRAMS) : nothing
    i = findfirst(t -> t === preferred, tables)
    # Never touch the published vector. Move only a registered table, keeping
    # all other packages (including dependencies of mod) in their usual order.
    ordered = tables
    if i !== nothing && i != 1
        ordered = copy(tables)
        pushfirst!(deleteat!(ordered, i), tables[i])
    end
    order.ordered = ordered
    order.registered = tables
    order.found = i !== nothing
    ordered, order.found
end

# Its argument names and body id. These helpers read type parameters rather
# than dispatch on them, and the key has one type for every argument count, so
# they compile once, not once per program.
Base.@nospecializeinfer function _image_program_key(@nospecialize(f::RuntimeGeneratedFunction))
    parameters = typeof(f).parameters
    argnames = parameters[1]::Tuple
    names = Vector{Symbol}(undef, nfields(argnames))
    for i in eachindex(names)
        names[i] = getfield(argnames, i)::Symbol
    end
    (names, parameters[4])
end

# The generated function a loaded image compiled for the program `f` names.
Base.@nospecializeinfer function _image_program(@nospecialize(f::RuntimeGeneratedFunction))
    tables, _ = _image_program_tables()
    isempty(tables) && return nothing
    key = _image_program_key(f)
    for table in tables
        program = get(table.functions, key, nothing)
        # A caller whose world predates the image cannot call its function.
        # Asked at run time: each package that caches generated functions adds
        # a method to `generated_callfunc`, which would invalidate this one.
        program !== nothing &&
            _runtime_call(applicable, RuntimeGeneratedFunctions.generated_callfunc,
                          _native_generated_function(program))::Bool &&
            return program
    end
    nothing
end

# Record, in the image being generated, its function for the program `f` names.
Base.@nospecializeinfer function _record_image_program!(target::Module,
        @nospecialize(f::RuntimeGeneratedFunction), @nospecialize(program))
    @lock _LOADED_IMAGE_PROGRAMS.lock begin
        Base.invokelatest(isdefined, target, _IMAGE_PROGRAMS) ||
            Core.eval(target, :(const $_IMAGE_PROGRAMS = $(_ImagePrograms(Dict{Any,Any}()))))
        table = Base.invokelatest(getglobal, target, _IMAGE_PROGRAMS)::_ImagePrograms
        table.functions[_image_program_key(f)] = program
    end
    nothing
end

# Record, in the image being generated, a closure type `_kernel_shared_closure`
# shares, and find the one a loaded image recorded for the same scope.
Base.@nospecializeinfer function _record_image_closure!(target::Module, @nospecialize(key),
                                                        @nospecialize(entry))
    @lock _LOADED_IMAGE_PROGRAMS.lock begin
        Base.invokelatest(isdefined, target, _IMAGE_PROGRAMS) ||
            Core.eval(target, :(const $_IMAGE_PROGRAMS = $(_ImagePrograms(Dict{Any,Any}()))))
        table = Base.invokelatest(getglobal, target, _IMAGE_PROGRAMS)::_ImagePrograms
        entries = get!(() -> Any[], table.functions, key)
        _any_of(e -> e === entry, entries) || push!(entries, entry)
    end
    nothing
end

Base.@nospecializeinfer function _image_shared_closure(@nospecialize(key), scope::Vector{Any},
                                                       @nospecialize(T::DataType))
    tables, scoped = _image_program_tables()
    for table in tables, entry in get(table.functions, key, ())
        _kernel_same_scope(first(entry), scope) || continue
        S = _kernel_closure_type(T, last(entry))
        S === nothing || return S
        # A preferred package can store a capture in a box where the caller
        # stores it directly. Keep looking for a compatible layout. Outside
        # a preference the first scope match still decides, as before.
        scoped || return T
    end
    nothing
end

# Registers the programs table of the root module `mod`, if it holds one that
# is not registered yet.
function _register_image_programs(mod::Module)
    isdefined(mod, _IMAGE_PROGRAMS) || return nothing
    table = getglobal(mod, _IMAGE_PROGRAMS)::_ImagePrograms
    @lock _LOADED_IMAGE_PROGRAMS.lock begin
        tables = @atomic :acquire _LOADED_IMAGE_PROGRAMS.tables
        any(t -> t === table, tables) && return nothing
        # A module that later replaces one of the image's is not served its programs.
        _first_module_generations!(mod)
        @atomic :release _LOADED_IMAGE_PROGRAMS.tables = push!(copy(tables), table)
    end
    nothing
end

# A `Base.package_callbacks` entry, installed by `__init__`: registers the
# programs table of each package loaded after ReactiveKernels.
_register_image_programs(package::Base.PkgId) =
    _register_image_programs(Base.root_module(package))

# Called by `__init__`: registers, in load order, the tables of the modules
# loaded before it ran. Julia restores every module a system image holds before
# it runs any `__init__`, and never runs package callbacks for them, so this is
# the only registration those modules get. The registry is rebuilt rather than
# kept: `__init__` has just reset the module generations that registration seeds.
function _register_loaded_image_programs()
    @lock _LOADED_IMAGE_PROGRAMS.lock begin
        @atomic :release _LOADED_IMAGE_PROGRAMS.tables = _ImagePrograms[]
    end
    foreach(_register_image_programs, Base.loaded_modules_array())
    nothing
end

# A plated or embedding kernel keeps its compiled native body in this wrapper
# and presents exactly the same PreparedKernel API as every scalar kernel. The
# call enters the generated body with positional operands
# (`_native_array_body_call`), and AD differentiates `native` directly
# (`_ad_kernel_call`).
struct _ArrayFunction{N,B}
    native::N
    # How a call relates to the kernel's plan: `nothing` when the body
    # computes the plan as written; a `_PlateBatching` when it is a batched
    # kernel (`plate(spec; batched, reduce)`), whose plan is the scalar cell.
    # Never read on the call path.
    batching::B
end
_ArrayFunction(native) = _ArrayFunction(native, nothing)
# The same calling convention around another body (a gradient's).
_with_native(f::_ArrayFunction, native) = _ArrayFunction(native, f.batching)

# A batched kernel's calling convention, for exporters that translate its
# plan: the cell is computed at each coordinate of the plan's HAVE ports at
# `Positions`, which broadcast; the other ports are passed whole. `Reduce`
# folds the cell values from `zero`, as `lower_batched` does (`:+`, a sum), or
# is `nothing`, which collects them. A reducer that cannot be a type
# parameter is its type, which no exporter translates.
struct _PlateBatching{Positions,Reduce} end
_plate_batching(positions::Tuple{Vararg{Int}}, reduce) =
    _PlateBatching{positions,_plate_batching_reduce(reduce)}()
_plate_batching_reduce(reduce::Union{Symbol,Nothing}) = reduce
_plate_batching_reduce(reduce) = isbits(reduce) ? reduce : typeof(reduce)
_plate_batching_positions(::_PlateBatching{Positions}) where {Positions} = Positions
_plate_batching_reduce(::_PlateBatching{Positions,Reduce}) where {Positions,Reduce} = Reduce

@inline (f::_ArrayFunction)(constants, callables, args...) =
    _native_array_body_call(f.native, constants, callables, args)

"""
    PreparedKernel

A small callable object holding the RGF-generated function, the positional
`ops` tuple, and metadata (graph values in call/return order, the plan, and the
lowered AST). Runtime invocation does not consult any planning logic.
"""
struct PreparedKernel{F,C,O,IN,OUT,RR,S}
    f::F
    constants::C
    callables::O
    inputs::IN
    outputs::OUT
    plan::Plan
    ast::Expr
    lowered_recipes::RR
    # The vectorized lowerings shared by every binding of the bound template
    # this kernel instantiates (`_BoundVectorizations`, partial_evaluation.jl),
    # or `nothing`. Never read on the call path.
    rebinding::Any
    # Exporters that read the plan must use the scalar rewrite setting of
    # this preparation, including an explicit opt-out.
    simplify::Bool
    # Whether the kernel's code asks for a type. Read where a call gives it an array of a
    # method's storage (`_given_ours`).
    asks::Bool
end

# Assemble new prepared types without compiling a constructor for each one;
# equivalent generated bodies and operation types can reuse their existing
# specializations. Calls still dispatch on the exact prepared type.
Base.@nospecializeinfer function _prepared_kernel(
        @nospecialize(f), @nospecialize(constants::Tuple), @nospecialize(callables::Tuple),
        @nospecialize(inputs::Tuple), @nospecialize(outputs::Tuple), plan::Plan, ast::Expr,
        @nospecialize(lowered_recipes::Tuple); exact_signature::Type = Nothing,
        @nospecialize(rebinding = nothing), simplify::Bool = _simplify())
    _executed_prepared_kernel(f, constants, callables, inputs, outputs,
                              plan, ast, lowered_recipes, exact_signature, rebinding, simplify)
end

# The same, as a rebinding builds it over the kept callables.
Base.@nospecializeinfer function _executed_prepared_kernel(
        @nospecialize(f), @nospecialize(constants::Tuple), @nospecialize(callables::Tuple),
        @nospecialize(inputs::Tuple), @nospecialize(outputs::Tuple), plan::Plan, ast::Expr,
        @nospecialize(lowered_recipes::Tuple), exact_signature::Type,
        @nospecialize(rebinding), simplify::Bool,
        asks::Bool = _steps_ask(callables, lowered_recipes))
    T = PreparedKernel{typeof(f),typeof(constants),typeof(callables),typeof(inputs),
                       typeof(outputs),typeof(lowered_recipes),exact_signature}
    _kernel_new_instance(T, (f, constants, callables, inputs, outputs, plan, ast,
                             lowered_recipes, rebinding, simplify, asks))::PreparedKernel
end

# The `exact_signature` a prepared kernel was built with.
_exact_signature(@nospecialize(kernel::PreparedKernel)) =
    (typeof(kernel)::DataType).parameters[7]

# A prepared kernel a body embeds (`_canonical_embedded`): a call reads its
# compiled body and tables, which are copied in turn; its plan, AST, lowered
# recipes and rebinding name the build it was prepared in and are replaced by
# empty ones of the same types.
Base.@nospecializeinfer function _execution_copy_object(c::_ExecutionCopier,
                                                        @nospecialize(k::PreparedKernel))
    recipes = getfield(k, :lowered_recipes)
    _all_of(r -> r isa Recipe, recipes) || (c.stateful = true; return k)
    _executed_prepared_kernel(
        _execution_copy(c, getfield(k, :f)), _execution_copy(c, getfield(k, :constants)),
        _execution_copy(c, getfield(k, :callables)), _execution_copy(c, getfield(k, :inputs)),
        _execution_copy(c, getfield(k, :outputs)), _EXECUTION_PLAN, _EXECUTION_AST,
        ntuple(_ -> _EXECUTION_RECIPE, length(recipes)), _exact_signature(k), nothing, k.simplify, k.asks)
end

# One operation per lowered recipe of a prepared kernel (`_table_ops`).
Base.@nospecializeinfer _kernel_ops(@nospecialize(kernel::PreparedKernel)) =
    _table_ops(getfield(kernel, :constants), getfield(kernel, :callables),
               getfield(kernel, :lowered_recipes))

# A source record (`_KernelSource`) is callable from any world, so a kernel
# prepared for a caller that guarantees a latest-world entry is the kernel
# itself. The name remains for the callers that selected that mode
# (ReactiveKernelsPPL's query path, ReactiveKernelsDistributionKernels' base
# kernels).
_kernel_latest_prepared(kernel::PreparedKernel) = kernel

# Partial evaluation deliberately stores hoisted values in the prepared
# kernel's constants tuple so the public residual kernel has only its unbound
# HAVE ports. Compiler and differentiation backends must nevertheless be able
# to receive array-valued constants as explicit inactive operands: capturing
# them in the callable can either turn a whole dataset into source-level
# literals or obscure its read-only activity. This compact call boundary
# replaces only array-containing constants with trailing hidden operands. The
# public PreparedKernel is unchanged; ordinary execution and inspection retain
# the residual ABI.
struct _ExternalBoundArraySlot{I} end

struct _ExternalizedBoundArrayCall{F,C,O,I,H,N}
    f::F
    constants::C   # the constants table, a placeholder at each externalized position
    callables::O
end

# Build a call to the existing body, with `args` its complete positional
# operands, without the RGF vararg wrapper, which packs all operands into one
# tuple. Keeping readonly structured operands beside live storage in that
# temporary obscures their activity. Past 32 operands (`max_tuple_splat`) the
# wrapper's splat also stays a dynamic `Core._apply_iterate` over a heap tuple,
# which allocates on every call and which native Reverse rejects when constant
# arrays share it with active storage. This changes only the call boundary, not
# the generated model body or its operands.
# The generator of each kernel's call method builds its body here once, so these
# methods do not specialize on the body's type either (as `_prepare`).
# Whether `F` is a literal kernel's generated body, which starts with
# `_LITERAL_BODY_MARK` (`_literal_body`): its call is `_literal_body_call`.
const _LITERAL_BODY_MARK = Expr(:meta, :noinline)
_literal_body(ast::Expr) =
    ast.head === :function && length(ast.args) == 2 && ast.args[2] isa Expr &&
        ast.args[2].head === :block ?
    Expr(:function, ast.args[1], Expr(:block, _LITERAL_BODY_MARK, ast.args[2].args...)) : ast
Base.@nospecializeinfer function _literal_native_body(@nospecialize(F::Type))
    F isa DataType && F <: _PrecompileWarmFunction && (F = F.parameters[1])
    F isa DataType && F <: RuntimeGeneratedFunctions.RuntimeGeneratedFunction || return false
    _literal_marked(_companion_cached_body(F.parameters[2], F.parameters[4]))
end
# `compile` wraps a body as `return begin … end` between location metas.
function _literal_marked(ex)
    ex isa Expr || return false
    ex == _LITERAL_BODY_MARK && return true
    ex.head === :return && length(ex.args) == 1 && return _literal_marked(ex.args[1])
    ex.head === :block || return false
    for statement in ex.args
        statement isa LineNumberNode && continue
        statement isa Expr && statement.head === :meta && statement != _LITERAL_BODY_MARK &&
            continue
        return _literal_marked(statement)
    end
    false
end

# Julia 1.14 keeps one source file per generated operation. The statement
# owns that file in the body, and the program owns the call into the body.
# Give the existing @inline call its source without adding a call boundary.
function _inline_generated_call(f, args)
    call = :(Base.@inline RuntimeGeneratedFunctions.generated_callfunc($f, $(args...)))
    VERSION >= v"1.14-" && (call.args[2] = _SOURCE_PROGRAM_LINE)
    call
end

# What an `@inline @generated` function returns. An explicit `return` hands Julia this
# Expr alone, without the function's own `@inline`, so the mark goes into the Expr.
_inline_body(ex) = Expr(:block, Expr(:meta, :inline), ex)

Base.@nospecializeinfer function _native_body_call_expr(@nospecialize(F::Type), f, args;
                                                        boundary::Bool = true)
    boundary && _literal_native_body(F) &&
        return :($(GlobalRef(@__MODULE__, :_literal_body_call))($f, $(args...)))
    if F <: RuntimeGeneratedFunctions.RuntimeGeneratedFunction
        return _inline_generated_call(f, args)
    elseif F <: _PrecompileWarmFunction
        # Enter the wrapped generated body directly wherever its context
        # method is visible (`_warm_visible`, folded by inference), and
        # cross to the latest world only where it is not yet.
        direct = _inline_generated_call(:(getfield($f, :f)), args)
        return :($(GlobalRef(@__MODULE__, :_warm_visible))(getfield($f, :f), $(args...)) ?
                 $direct : $f($(args...)))
    end
    :($f($(args...)))
end

# Set the location on the whole definition as well as the @inline call.
# On 1.14, @eval masks the call's file. With only the call marked, a method
# frame at line zero can lose the first statement in a live backtrace and
# leave the last one attributed to the preceding statement.
function _define_body_call(method::Expr)
    VERSION >= v"1.14-" && (method = Expr(:block, _SOURCE_PROGRAM_LINE, method))
    Core.eval(@__MODULE__, method)
end

# The `_PlateCall` methods, one per operand count and program type. Each
# operand's type is a parameter of its own: Julia does not otherwise specialize
# a method on a `Function` it only passes on, and a plate program receives its
# callables as operands.
for count in 0:_PLATE_CALL_MAX_ARGUMENTS
    local arguments = Any[Symbol("argument", index) for index in 1:count]
    local types = Any[Symbol("Argument", index) for index in 1:count]
    local typed = Any[:($argument::$type) for (argument, type) in zip(arguments, types)]
    for F in (RuntimeGeneratedFunctions.RuntimeGeneratedFunction, _PrecompileWarmFunction)
        local body = _native_body_call_expr(F, :(getfield(call, :program)), arguments)
        _define_body_call(
            :(@noinline (call::_PlateCall{<:$F})($(typed...)) where {$(types...)} = $body))
    end
end

# A literal kernel (`simplify = false`) is entered through a call Julia never
# inlines, wherever it is called: by a kernel as a statement, inside an
# expression or as a plate's cell, or by any other code. Enzyme then sums the
# derivative contributions inside it before adding the sum to its caller's,
# as JAX does for the `jax.jit`ed literal child (`_jax_literal_child_boundary!`,
# jax.jl). Inlined, a caller's term of a shared scalar input was added between
# two of the child's; where those cancel exactly (`loggamma(x + n) -
# loggamma(x)` at `x = 2^62`, where `x + n == x`) it was lost, and the
# gradient was 0 where the children's add up to 13 in `log(x)`. Enzyme fixes
# no order of these additions: LLVM regrouped them under registered Enzyme's
# fast-math `reassoc` and happened to keep the term; Enzyme dogfood computes
# derivatives without `reassoc`. A call that returns its argument unchanged
# does not help, since Enzyme reads its result as the argument itself. Array
# inputs share their shadow with the caller, so their contributions still
# meet in it in the order of the reverse sweep.
#
# The literal body starts with `_LITERAL_BODY_MARK` (`_literal_body`), which
# `_native_body_call_expr` reads from the generated function's type
# (`_literal_native_body`); the `:noinline` meta alone has no effect, since the
# body is spliced into `generated_callfunc` and called `@inline`. One method
# per operand count, each operand's type a parameter of its own, as for
# `_PlateCall`.
for count in 0:_PLATE_CALL_MAX_ARGUMENTS
    local arguments = Any[Symbol("argument", index) for index in 1:count]
    local types = Any[Symbol("Argument", index) for index in 1:count]
    local typed = Any[:($argument::$type) for (argument, type) in zip(arguments, types)]
    for F in (RuntimeGeneratedFunctions.RuntimeGeneratedFunction, _PrecompileWarmFunction)
        local body = _native_body_call_expr(F, :f, arguments; boundary = false)
        _define_body_call(
            :(@noinline _literal_body_call(f::G, $(typed...)) where {G<:$F,$(types...)} = $body))
    end
end
@noinline _literal_body_call(f::G, args::Vararg{Any,N}) where {G,N} = f(args...)

# A differentiated call boundary enters a warm wrapper's generated body
# directly. The image-build branch above hands the operation table to a
# latest-world dynamic call, which boxes a copy of the table read from the
# differentiated callable. Once the table holds heap references, such as a
# captured `Ref` or array, plain Enzyme Reverse can no longer prove that
# callable read-only. Enzyme compiles in the caller's world, so differentiating
# while an image is being built requires the context method to be visible there.
Base.@nospecializeinfer _differentiated_body_call_expr(@nospecialize(F::Type), f, args) =
    _native_body_call_expr(F, f, args)
Base.@nospecializeinfer _differentiated_body_call_expr(
        @nospecialize(F::Type{<:_PrecompileWarmFunction}), f, args) =
    _inline_generated_call(:(getfield($f, :f)), args)

# Enter the existing generated body with positional operands. Together with
# the inline prepared call, this keeps captured readonly operations out of a
# temporary aggregate that ordinary Reverse otherwise treats as writable.
@inline @generated function _native_array_body_call(f::F, constants, callables,
                                                     args::A) where {F,A<:Tuple}
    forwarded = [:(getfield(args, $index)) for index in 1:fieldcount(A)]
    # Explicit return keeps the Expr's own source in Julia 1.14 lowering.
    return _inline_body(_native_body_call_expr(F, :f, Any[:constants, :callables, forwarded...]))
end

@generated function (call::_ExternalizedBoundArrayCall{F,C,O,I,H,E})(
        args::Vararg{Any,N}) where {F,C,O,I,H,E,N}
    # Replaced positions and trailing operands differ in a rewritten body: a
    # structured value contributes each of its leaves (`_bound_operand_leaves`).
    external_count = E
    public_count = N - external_count
    public_count >= 0 || return :(throw(ArgumentError(
        "externalized bound-array call is missing hidden operands")))
    if H
        forwarded = Any[:(getfield(args,$index)) for index in 1:N]
        return _native_body_call_expr(
            F, :(getfield(call,:f)),
            Any[:(getfield(call,:constants)), :(getfield(call,:callables)), forwarded...])
    end
    replacements = Dict(index => slot for (slot, index) in enumerate(I))
    constants = Any[]
    for index in 1:fieldcount(C)
        if haskey(replacements, index)
            argument = public_count + replacements[index]
            push!(constants, :(getfield(args, $argument)))
        else
            push!(constants, :(getfield(getfield(call, :constants), $index)))
        end
    end
    public_args = Any[
        :(getfield(args, $index)) for index in 1:public_count]
    return _native_body_call_expr(
        F, :(getfield(call, :f)),
        Any[Expr(:tuple, constants...), :(getfield(call, :callables)), public_args...])
end

"""
    _externalize_bound_arrays(kernel; min_elements = 0) -> (call, values)

Return an internal backend call plus the array-containing partial-evaluation
constants it expects as trailing hidden operands. If the kernel contains no
such constants, return the kernel itself and an empty tuple. Scalar and other
small static constants remain in the operation table; `min_elements` lets a
backend keep arrays below that element count in the table as well, so a small
static dataset stays a compiler literal it can fold rather than a runtime
operand it must read. By default every array is externalized. A tuple or named
tuple containing arrays crosses without capturing the arrays in the
differentiated callable, and it crosses when any of its array leaves meets
`min_elements`. When the compiled body reads the operation table at literal
positions, each array or value leaf (`_bound_value_leaf`) crosses as its own
operand (depth-first order) and the body rebuilds the tuple where it was read,
with only the leaves no value can change as literals; otherwise the value
crosses as one structured operand. Either way the body holds no bound number,
so another value of one keeps the body and the callable's type.

This is a backend ABI adapter, not a different model boundary: `kernel` keeps
its original public inputs, and `call(public_args..., values...)` is exactly
equivalent to `kernel(public_args...)`.

With `materialize_view_copies`, a bound `SubArray` crosses as an owning copy
(`collect`) of its elements instead of the prebuilt view. A `SubArray`-typed
`Constant` operand defeats static-activity analysis under reverse-mode
automatic differentiation (it
unboxes the parent pointer into an active slot), while an owning array with
identical contents differentiates cleanly (snag plain-enzyme-rev-3dc5d563).

With `externalize_scalars`, bound numeric values also leave the callable's
operation table and cross as inactive operands. Leaving their fields in the
callable can defeat native Enzyme's readonly analysis when it reconstructs that
callable beside active values; moving the same fixed values out of those fields
preserves the public kernel boundary.
"""
Base.@nospecializeinfer function _externalize_bound_array_call(@nospecialize(f),
        @nospecialize(constants::Tuple), @nospecialize(callables::Tuple);
        min_elements::Integer = 0, materialize_view_copies::Bool = false,
        externalize_scalars::Bool = false, body_memo = nothing)
    # Walk the table without a generator or `ntuple` over it: those compile
    # once per table type, so once per program (snag `rkbrmi-start-up-c31e3789`).
    positions = Int[]
    for index in 1:nfields(constants)
        value = getfield(constants, index)
        value === nothing && continue
        (_has_external_bound_array(value, min_elements) ||
         externalize_scalars && _has_external_bound_scalar(value)) && push!(positions, index)
    end
    isempty(positions) && return nothing, ()
    entries = Vector{Any}(undef, nfields(constants))
    for i in eachindex(entries)
        entries[i] = getfield(constants, i)
    end
    values = Vector{Any}(undef, length(positions))
    for (slot, index) in enumerate(positions)
        values[slot] = _externalize_bound_value(entries[index], materialize_view_copies)
        entries[index] = _ExternalBoundArraySlot{slot}()
    end
    stripped = Tuple(entries)
    structured = any(value -> value isa Union{Tuple,NamedTuple} ||
                              _bound_record(value), values)
    external_body = !structured ? nothing :
        body_memo === nothing ? _externalize_bound_array_body(f, positions, values) :
        _externalized_body!(body_memo, f, positions, values)
    callable = external_body === nothing ? f : external_body
    external_values = external_body === nothing ? Tuple(values) :
        _tuple(Iterators.flatten(_bound_operand_leaves(v) for v in values))
    call = _kernel_new_instance(_ExternalizedBoundArrayCall{
        typeof(callable),typeof(stripped),typeof(callables),Tuple(positions),
        external_body !== nothing,length(external_values)},
        (callable, stripped, callables))
    call, external_values
end

# A rewritten body takes every array and value leaf of a bound value as its own
# operand and rebuilds the tuple or named tuple where the table was read. A
# multi-field structure crossing as one operand beside a view of the active
# input fails native Enzyme's static activity analysis, while its leaves cross
# cleanly (snag `interpolated-err-41772e14`).
_bound_operand_leaves(values::Tuple) =
    Tuple(Iterators.flatten(map(_bound_operand_leaves, values)))
_bound_operand_leaves(value::NamedTuple) = _bound_operand_leaves(Tuple(value))
_bound_operand_leaves(value::AbstractArray) = (value,)
_bound_operand_leaves(value) =
    _bound_value_leaf(value) ? (value,) :
    _bound_record(value) ? _bound_operand_leaves(_bound_record_fields(value)) : ()

# A leaf whose value its type does not determine: a number, or a pointer-free
# immutable that holds one, such as a range or a scale. Spelled in the body, it
# would make each value another generated function, so another type, and a new
# compile of the whole derivative (snag `prepare-sampler-e69f1b38`; the user's
# direction on numeric values, `runtime-values requirement` decision
# `2026-11-06T01-09-46-212-0ikeidi`). Tuples and records never reach this as a
# whole. Anything else, a singleton or a name such as a `Symbol` or a type, has
# no number to keep out of the body and stays a literal of the rebuild.
_bound_value_leaf(value) = value isa Number ||
    (isbits(value) && !Base.issingletontype(typeof(value)))

# A bound immutable struct whose fields hold arrays or numbers (a model's
# wrapper around a data matrix or a scale, say) is a record: its leaves leave
# the callable like a named tuple's, and the body rebuilds it with `new` from
# the same field values. Left in the operation table, the arrays are part of
# the callable, whose readonly proof native Reverse cannot then always complete.
_bound_record(value) = _bound_record_type(typeof(value)) &&
    (_has_external_bound_array(_bound_record_fields(value), 0) ||
     _has_external_bound_scalar(_bound_record_fields(value)))
#
# A prepared child (`_KernelPreparedChild`, an endpoint a lazy arm calls in
# place) is code, not a record: the arrays it reaches are its plan's, which no
# call reads, and its own tables', which its own call alone reads. Read as a
# record, each child sent its plan's five arrays across as hidden operands and
# the body rebuilt the child from them on every call.
_bound_record_type(T::DataType) = isconcretetype(T) && isstructtype(T) &&
    !ismutabletype(T) && fieldcount(T) > 0 &&
    !(T <: Union{Tuple,NamedTuple,AbstractArray,Number,Function,Type,
                 Module,Symbol,AbstractString,_KernelPreparedChild})
_bound_record_type(T) = false
_bound_record_fieldnames(value) = fieldnames(typeof(value))
_bound_record_fields(value) =
    map(name -> getfield(value, name), _bound_record_fieldnames(value))

# A prepared child executes only its body and operation tables. Its remaining
# fields describe preparation; rebuilding them from hidden operands exposed
# Plan.have/want as Vector{Value} reads in otherwise concrete AD programs.
# Keep that metadata on the captured object, without making it an operand.
_bound_record_fieldnames(::PreparedKernel) = (:f, :constants, :callables)
_bound_record(::PreparedKernel) = true

# Removing the child's metadata must not also hide numeric captures merely
# because the execution fields have no arrays. Those numbers still cross the
# AD boundary as runtime operands, including inside ordinary capture records.
_has_external_bound_scalar(value::Number) = true
_has_external_bound_scalar(value::Union{Tuple,NamedTuple}) =
    any(_has_external_bound_scalar, value)
_has_external_bound_scalar(value) = _bound_record_type(typeof(value)) &&
    any(_has_external_bound_scalar, _bound_record_fields(value))

function _bound_rebuild_expr(value::NamedTuple, ports, next::Ref{Int})
    fields = Any[_bound_rebuild_expr(v, ports, next) for v in value]
    :(NamedTuple{$(keys(value))}(($(fields...),)))
end
_bound_rebuild_expr(value::Tuple, ports, next::Ref{Int}) =
    Expr(:tuple, Any[_bound_rebuild_expr(v, ports, next) for v in value]...)
_bound_rebuild_expr(::AbstractArray, ports, next::Ref{Int}) =
    ports[next[] += 1]
function _bound_rebuild_expr(value, ports, next::Ref{Int})
    _bound_value_leaf(value) && return ports[next[] += 1]
    _bound_record(value) || return QuoteNode(value)
    names = _bound_record_fieldnames(value)
    fields = Any[name in names ? _bound_rebuild_expr(getfield(value, name), ports, next) :
                 QuoteNode(getfield(value, name)) for name in fieldnames(typeof(value))]
    Expr(:new, typeof(value), fields...)
end

# A compiled body whose constants-table reads are literal can load hidden
# bound operands directly. This changes only its internal argument boundary;
# every loop, branch and arithmetic expression stays intact. Rebuilding an
# array-containing operation tuple beside an active argument can obscure its
# activity before the tuple is optimized away. Source transforms that inspect
# or dynamically access the table keep the reconstruction path above.
_externalize_bound_array_body(f, positions, values) = nothing
function _externalize_bound_array_body(
        f::Union{RuntimeGeneratedFunctions.RuntimeGeneratedFunction,
                 _PrecompileWarmFunction}, positions, values)
    # A program may hold a module as a value (an update's `^` reads
    # `Core.getglobal(<module>, :^)`), which `deepcopy` refuses.
    ast = _deepcopy_code(_program_expression(f), IdDict())
    operands = Symbol[]
    loads = Dict{Int,Any}()
    for (index, value) in zip(positions, values)
        ports = [gensym(:_rk_bound_operand)
                 for _ in 1:length(_bound_operand_leaves(value))]
        append!(operands, ports)
        loads[index] = _bound_rebuild_expr(value, ports, Ref(0))
    end
    valid = true
    function replace_load(node)
        if node === _CONSTANTS_ARG
            valid = false
            return node
        end
        node isa Expr || return node
        node.head === :quote && return node
        slot = _constant_slot(node)
        slot === nothing || return get(loads, slot, node)
        Expr(node.head, _tuple(replace_load(arg) for arg in node.args)...)
    end
    body = replace_load(ast.args[2])
    valid || return nothing
    append!(ast.args[1].args, operands)
    ast.args[2] = body
    _compile_as_written(ast)
end

# The rewritten body of `f` for one shape of bound values, kept in `memo`: the
# body depends on the positions and on how each value rebuilds
# (`_bound_rebuild_expr`), never on the numbers or arrays it reads, so the
# bindings of one step program share it (`_ADNAProgram`).
# Keep the fresh position and shape vectors as the key. A tuple key compiled
# lookup and insertion for each program's entire operand list. Neither vector
# is changed after construction.
const _ExternalizedBodyKey = Tuple{Vector{Int},Vector{Any}}
# `split` holds the bodies `_ad_split_body!` (ad_split.jl) makes of these, by the
# body's type, its argument types and the two sizes.
const _ADSplitBodyKey = Tuple{DataType,Vector{Any},Tuple{Int,Int}}
struct _ExternalizedBodies
    lock::ReentrantLock
    bodies::Dict{_ExternalizedBodyKey,Any}
    split::Dict{_ADSplitBodyKey,Any}
end
_ExternalizedBodies() = _ExternalizedBodies(ReentrantLock(), Dict{_ExternalizedBodyKey,Any}(),
                                            Dict{_ADSplitBodyKey,Any}())

function _externalized_body!(memo::_ExternalizedBodies, @nospecialize(f),
                             positions::Vector{Int}, values::Vector{Any})
    key = (positions, Any[_bound_value_shape(v) for v in values])
    @lock memo.lock begin
        haskey(memo.bodies, key) && return memo.bodies[key]
    end
    body = _externalize_bound_array_body(f, positions, values)
    @lock memo.lock get!(Returns{Any}(body), memo.bodies, key)
end

# How `_bound_rebuild_expr` rebuilds a bound value: its structure and the
# literals it embeds (by identity), without the numbers and arrays that cross
# as operands.
_bound_value_shape(value::NamedTuple) =
    (:namedtuple, keys(value), map(_bound_value_shape, Tuple(value)))
_bound_value_shape(value::Tuple) = (:tuple, map(_bound_value_shape, value))
_bound_value_shape(::AbstractArray) = :array
function _bound_value_shape(value)
    _bound_value_leaf(value) && return :leaf
    _bound_record(value) || return (:literal, typeof(value), objectid(value))
    names = _bound_record_fieldnames(value)
    shapes = map(fieldnames(typeof(value))) do name
        field = getfield(value, name)
        name in names ? _bound_value_shape(field) : (:literal, typeof(field), objectid(field))
    end
    (:record, typeof(value), shapes)
end

_has_external_bound_array(value, min_elements) =
    _bound_record_type(typeof(value)) &&
    _has_external_bound_array(_bound_record_fields(value), min_elements)
_has_external_bound_array(value::AbstractArray, min_elements) =
    length(value) >= min_elements
_has_external_bound_array(value::Union{Tuple,NamedTuple}, min_elements) =
    any(v -> _has_external_bound_array(v, min_elements), value)

function _externalize_bound_arrays(kernel::PreparedKernel;
                                   min_elements::Integer = 0,
                                   materialize_view_copies::Bool = false,
                                   externalize_scalars::Bool = false)
    call, values = _externalize_bound_array_call(
        kernel.f, kernel.constants, kernel.callables;
        min_elements, materialize_view_copies, externalize_scalars)
    call === nothing ? (kernel, ()) : (call, values)
end

# Decide how one bound array crosses the externalized boundary. Owning arrays
# cross whole; with `materialize_view_copies`, a `SubArray` crosses as an
# owning copy with identical contents, axes, and element type. The copy
# snapshots the view at preparation time; bound data is documented as fixed at
# preparation, so unlike the primal's aliasing view this cannot observe a later
# mutation of the parent — the same freeze `prepare_ad` already applies to the
# externalized operand objects themselves.
function _externalize_bound_value(value::AbstractArray,
                                  materialize_view_copies::Bool)
    (value isa SubArray && materialize_view_copies) || return value
    collected = collect(value)
    axes(collected) == axes(value) || return value
    collected
end

_externalize_bound_value(value, materialize_view_copies::Bool) = value
_externalize_bound_value(value::Union{Tuple,NamedTuple},
                         materialize_view_copies::Bool) =
    map(v -> _externalize_bound_value(v, materialize_view_copies), value)

# Prepared RK kernels are compiler-owned program structure when used as recipe
# operations. Flatten them automatically so ordinary composition of `plate`
# and scalar prepared kernels produces one generated outer program rather than
# an opaque nested callback.
_embedded_kernel(kernel::PreparedKernel) = kernel

# Only re-lower an embedded kernel when its prepared body and tables are the
# ordinary lowering of that plan. A source pass may change the computation;
# the plan alone cannot reproduce it. Compare with plate programs expanded
# and generated locals normalized, so preparation's fresh names do not matter.
function _plate_lane_source(kernel::PreparedKernel, p::Plan)
    ast, constants, callables, recipes = _sharing_cell_plans() do
        _lower_with_ops(p; plate_programs = true, plate_lanes = nothing)
    end
    _simplify() && (ast = _store_gathered_cells(
        _stable_rewrites(ast, recipes; vectorize_cells = true)))
    ast = _extract_plate_programs(ast)
    callables = _native_table(ast, callables)
    isequal(constants, kernel.constants) && isequal(callables, kernel.callables) ||
        return false
    expand(node, call, declared) = _inline_plate_program(call, declared)
    normalize(body) = _canonical_locals(_inline_plate_programs(body; expand))
    isequal(normalize(ast), normalize(kernel.ast))
end

# A prepared kernel spliced into a lowering that collects plate lanes
# (`_PLATE_LANES`, a non-allocating program): its plan lowered again as its
# preparation lowers it (`_prepare_plan_body`), with a lane slot for each of
# its plates (`_plate_lane_values`) and plate lanes for its plates' cells, so
# that a kernel called in every cell of a plate (a mixture law's component
# scores) fills buffers the program owns. The result releases its slots
# (`_lane_release!`): a result that holds one of their buffers takes it, and
# the next call allocates afresh. Returns the statements, operation table and
# recipes, or `nothing` to splice the prepared body: for a kernel that owns
# no plate, scan or array-valued kernel, which its plan's lowering gives no
# buffer to keep, for a result of several names, and when the prepared body
# differs from the plan's ordinary lowering (`_plate_lane_source`).
function _embedded_lane_statements(kernel::PreparedKernel, callargs, argument_types,
                                   lhs, offset::Int, lanes::_PlateLanes;
                                   plate_programs::Bool = false)
    lhs isa Symbol && _owns_array_regions(kernel.plan) || return nothing
    p = _native_lowering_plan(kernel.plan)
    length(p.have) == length(argument_types) || return nothing
    _plate_lane_source(kernel, p) || return nothing
    types, laned = _plate_lane_types(p, argument_types)
    recycle = Pair{ValueId,Symbol}[cid => first(lane) for (cid, lane) in laned]
    ast, constants, callables, recipes = _sharing_cell_plans() do
        _lower_with_ops(p; recycle, pushdowns = true, outline = true,
                        plate_lanes = _PlateLanes(lanes, p, types), plate_programs)
    end
    slot_arguments = Any[_lane_argument(ast, last(pair)) for pair in recycle]
    slots = Symbol[slot for slot in slot_arguments if slot isa Symbol]
    append!(lanes.lanes, (lane for (_, lane) in laned if first(lane) in slots))
    statements = _embedded_statements(ast, Any[callargs; slot_arguments], lhs, offset)
    isempty(slots) || push!(statements, :($lhs = $(GlobalRef(@__MODULE__, :_lane_release!))(
        $lhs, $(slots...))))
    statements, _table_ops(constants, callables, recipes), recipes
end

# The argument a lowered body (`ast`, from `_lower_with_ops`) receives for its
# plate lane `slot`: the slot, or `nothing` when the body never reads it.
_lane_argument(ast::Expr, slot::Symbol) =
    _mentions_symbol(ast.args[2], slot) ? slot : nothing

# Whether a plan owns a plate, a scan over live inputs, or an embedded kernel
# that does. `prepare` then keeps its body in an `_ArrayFunction`, and its
# lowering declares typed locals (`_declare_typed_output!`).
function _owns_array_regions(p::Plan)
    any(p.recipes) do recipe
        recipe.op isa _AuthoredPlateOp && return true
        recipe.op isa _AuthoredScanOp && !isempty(p.have) && return true
        kernel = _embedded_kernel(recipe.op)
        kernel !== nothing && kernel.f isa _ArrayFunction
    end
end

"""
    ReplicatedKernel

A callable produced by [`replica`](@ref). It preserves a scalar prepared
kernel as the single source of truth and maps that complete callable over a
trailing replica axis on selected HAVE ports.
"""
struct ReplicatedKernel{B,BT,OT,K,IN,OUT}
    target::K
    inputs::IN
    outputs::OUT
end

@inline function (k::ReplicatedKernel{B})(args::Vararg{Any,N}) where {B,N}
    length(args) == length(k.inputs) || throw(MethodError(k, args))
    _replica_call(k, args)
end

inputs(k::ReplicatedKernel) = k.inputs
outputs(k::ReplicatedKernel) = k.outputs
code_expr(k::ReplicatedKernel; kwargs...) = code_expr(k.target; kwargs...)

function Base.show(io::IO, k::ReplicatedKernel{B}) where {B}
    names = Tuple(k.inputs[i].name for i in B)
    print(io, "ReplicatedKernel(batched=", names, ", target=")
    show(io, k.target)
    print(io, ")")
end

_replica_rank(::Type{T}) where {T<:Number} = 0
_replica_rank(::Type{T}) where {T<:AbstractArray} = ndims(T)
_replica_rank(::Type{T}) where {T} = throw(ArgumentError(
    "replica batched ports must be Numbers or AbstractArrays; got $T"))

# Known numeric ranks retain their validation. Untyped and record boundaries
# derive their layout from the runtime container, without narrowing the scalar
# graph's HAVE types or inventing a second mathematical graph. A declared rank
# is known whatever the element type: `AbstractVector` checks like
# `Vector{Float64}` (an element type bound outside the `<:` skipped the check
# for it; snag rk-declared-rank-317aa725).
_replica_expected_rank(::Type{T}) where {T<:Number} = 1
_replica_expected_rank(::Type{<:AbstractArray{<:Any,N}}) where {N} = N + 1
_replica_expected_rank(::Type{<:AbstractArray}) = nothing
_replica_expected_rank(::Type{Any}) = nothing
_replica_expected_rank(::Type{T}) where {T<:Union{Tuple,NamedTuple}} = nothing
_replica_expected_rank(::Type{T}) where {T} = throw(ArgumentError(
    "position-batched ports must be numeric, tuple or named-tuple values; got $T"))

@inline function _replica_batch_count(arg::AbstractArray, ::Type{T}) where {T}
    expected = _replica_expected_rank(T)
    ndims(arg) > 0 || throw(DimensionMismatch("a position batch needs a trailing axis"))
    expected === nothing || ndims(arg) == expected || throw(DimensionMismatch(
        "position-batched input has rank $(ndims(arg)); expected $expected"))
    Base.require_one_based_indexing(arg)
    size(arg, ndims(arg))
end
@inline _replica_field_types(::Type{Any}, arg) = map(_ -> Any, arg)
@inline _replica_field_types(::Type{T}, arg::Tuple) where {T<:Tuple} =
    isconcretetype(T) ? fieldtypes(T) : map(_ -> Any, arg)
@inline function _replica_field_types(::Type{T}, arg::NamedTuple{K}) where
        {K,T<:NamedTuple}
    isconcretetype(T) || return map(_ -> Any, arg)
    fieldnames(T) == K || throw(ArgumentError("position record fields differ from the scalar port"))
    NamedTuple{K}(fieldtypes(T))
end
@inline function _replica_batch_count(arg::Union{Tuple,NamedTuple}, ::Type{T}) where {T}
    isempty(arg) && throw(ArgumentError("a position record needs at least one batched leaf"))
    types = _replica_field_types(T, arg)
    length(types) == length(arg) || throw(ArgumentError(
        "position tuple length differs from the scalar port"))
    counts = map(_replica_batch_count, arg, types)
    count = first(counts)
    all(==(count), counts) || throw(DimensionMismatch(
        "position record leaves disagree on batch length"))
    count
end
_replica_batch_count(arg, ::Type{T}) where {T} = throw(ArgumentError(
    "position batches need arrays or tuple/named-tuple trees of arrays; got $(typeof(arg))"))

# `graph` resolves a port named by an alias (`_have_alias_index`); `nothing`
# where the target holds no plan.
function _replica_batch_indices(boundary, batched, graph::Union{Graph,Nothing})
    names = Tuple(batched isa Symbol ? (batched,) : batched)
    isempty(names) && throw(ArgumentError("replica requires at least one batched port"))
    length(unique(names)) == length(names) || throw(ArgumentError(
        "replica batched port names must be unique; got $(names)"))
    all(name -> name isa Symbol, names) || throw(ArgumentError(
        "replica batched ports must be Symbols; got $(names)"))

    # A typed vector: `sort!` of an untyped one is invalidated by a package
    # adding `sort!` methods, such as Pkg (`construction_iteration.jl`).
    indices = Int[]
    for name in names
        index = _have_port_index(graph, boundary, name)
        index === nothing && throw(ArgumentError(
            "replica batched port :$name is not in the prepared HAVE boundary"))
        index in indices && throw(ArgumentError(
            "replica batched ports name one HAVE port twice: :$name is " *
            ":$(boundary[index].name)"))
        push!(indices, index)
    end
    Tuple(sort!(indices))
end

# The boundary's own names of the batched ports, in boundary order: what the
# position lowering reads them by.
_replica_batched_names(boundary, indices) = Tuple(boundary[i].name for i in indices)

# The graph a target's HAVE boundary was planned in, or `nothing`.
_boundary_graph(@nospecialize(target)) = nothing
_boundary_graph(target::PreparedKernel) = getfield(target, :plan).graph

function _replica(target, batched)
    boundary = inputs(target)
    indices = _replica_batch_indices(boundary, batched, _boundary_graph(target))
    input_types = Tuple{(valtype(boundary[i]) for i in indices)...}
    for T in input_types.parameters
        _replica_expected_rank(T)
    end
    output_types = Tuple{(valtype(value) for value in outputs(target))...}
    ReplicatedKernel{indices,input_types,output_types,typeof(target),
                     typeof(boundary),typeof(outputs(target))}(
        target, boundary, outputs(target))
end

"""
    replica(kernel::PreparedKernel; batched) -> ReplicatedKernel

Lift a complete scalar prepared kernel over a trailing replica axis. `batched`
names the HAVE ports that receive that extra final dimension. Scalar batched
ports therefore become vectors, vectors become matrices, and so on; shared
ports retain their scalar-kernel shapes. Outputs receive the same trailing
replica axis.

The scalar kernel remains the only mathematical definition. In particular,
reductions inside it still reduce only their original dimensions, so a scalar
`dot(q, q)` becomes one dot product per replica rather than a reduction across
replicas. Native Julia evaluates scalar replicas and stacks their results.
"""
replica(kernel::PreparedKernel; batched) = _replica(kernel, batched)

"""
    GraphReplicatedKernel

Native position-batched lowering for a straight-line scalar plan. Shared-only
recipes are evaluated once above the position loop; recipes depending on a
batched HAVE port execute once per position. The scalar `PreparedKernel` is
retained as the mathematical authority.
"""
struct GraphReplicatedKernel{B,BT,OT,F,C,O,P,K,IN,OUT}
    target::K
    native::F
    constants::C
    callables::O
    plan::P
    ast::Expr
    inputs::IN
    outputs::OUT
end

@inline function (k::GraphReplicatedKernel{B})(args::Vararg{Any,N}) where {B,N}
    length(args) == length(k.inputs) || throw(MethodError(k, args))
    k.native(k.constants, k.callables, args...)
end

inputs(k::GraphReplicatedKernel) = k.inputs
outputs(k::GraphReplicatedKernel) = k.outputs
code_expr(k::GraphReplicatedKernel) = _vector_tails(k.ast)
plan(k::GraphReplicatedKernel) = k.plan

function Base.show(io::IO, k::GraphReplicatedKernel{B}) where {B}
    names = Tuple(k.inputs[i].name for i in B)
    print(io, "GraphReplicatedKernel(batched=", names, ", target=")
    show(io, k.target)
    print(io, ")")
end

# Like the other construction helpers, these compile once rather than once per
# kernel type: specialized, a large program's reader compiled its constructors
# for seconds each (snag `compiled-reader-be3cadbb`).
Base.@nospecializeinfer function _replica_graph(@nospecialize(target::PreparedKernel),
                                                @nospecialize(batched))
    plan = getfield(target, :plan)::Plan
    boundary = getfield(target, :inputs)::Tuple
    wants = getfield(target, :outputs)::Tuple
    indices = _replica_batch_indices(boundary, batched, plan.graph)
    _replicated_graph_plan(plan) || throw(ArgumentError(
        "scalar kernel requires the complete-callable replica fallback"))
    ast, constants, callables = _lower_replicated_with_ops(
        plan; batched = _replica_batched_names(boundary, indices))
    native = compile(ast)
    input_types = Tuple{Any[valtype(boundary[i]) for i in indices]...}
    output_types = Tuple{Any[valtype(value) for value in wants]...}
    T = GraphReplicatedKernel{indices,input_types,output_types,
                              typeof(native),typeof(constants),typeof(callables),Plan,
                              typeof(target),typeof(boundary),typeof(wants)}
    _kernel_new_instance(T, (target, native, constants, callables, plan, ast, boundary, wants))
end

replica_graph(@nospecialize(kernel::PreparedKernel); batched) = _replica_graph(kernel, batched)

# Reuse only the final stacked buffers; the owning surface has no mutable
# cache. Position intermediates use lane slots (`_lower_replicated_with_ops`).
_replicated_reuse(cache, value::AbstractArray, count) = _replicated_output(value, count)
@inline function _replicated_reuse(cache, value, count)
    cache isa Vector{typeof(value)} && length(cache) == count ?
        cache : _replicated_output(value, count)
end
@inline function _replicated_reuse(cache::AbstractArray, value::Array{T,N}, count) where {T,N}
    cache isa Array{T,N+1} && size(cache) == (size(value)..., count) ?
        cache : _replicated_output(value, count)
end
@inline function _replicated_reuse(cache::AbstractArray, value::SubArray{T,N,P}, count) where {T,N,P<:Array}
    cache isa Array{T,N+1} && size(cache) == (size(value)..., count) ?
        cache : _replicated_output(value, count)
end
@inline function _replicated_reuse(cache::Tuple, value::Tuple, count)
    length(cache) == length(value) || return _replicated_output(value, count)
    map((out, item) -> _replicated_reuse(out, item, count), cache, value)
end
@inline function _replicated_reuse(cache::NamedTuple{K}, value::NamedTuple{L}, count) where {K,L}
    K == L || return _replicated_output(value, count)
    map((out, item) -> _replicated_reuse(out, item, count), cache, value)
end
_replicated_destination_type(::Type{<:AbstractArray}) = Any
_replicated_destination_type(::Type{T}) where {T} =
    isconcretetype(T) ? Vector{T} : Any
_replicated_destination_type(::Type{Array{T,N}}) where {T,N} = Array{T,N+1}
_replicated_destination_type(::Type{<:SubArray{T,N,P}}) where {T,N,P<:Array} = Array{T,N+1}
function _replicated_destination_type(::Type{T}) where {T<:Tuple}
    isconcretetype(T) || return Any
    Tuple{map(_replicated_destination_type, fieldtypes(T))...}
end
function _replicated_destination_type(::Type{T}) where {T<:NamedTuple}
    isconcretetype(T) || return Any
    leaves = Tuple{map(_replicated_destination_type, fieldtypes(T))...}
    # NamedTuple's tuple parameter is invariant: a predicted Any field would
    # reject a concrete custom-array destination. Keep such records broad.
    isconcretetype(leaves) ? NamedTuple{fieldnames(T),leaves} : Any
end

@inline @generated function _replicated_output!(slot, value::V, count) where {V}
    # Only the scalar value's structural type determines this assertion, never
    # a data length or shape. Cache slots still accept later shapes/types, and
    # custom `similar` results retain the broad fallback. Emit the type itself
    # so nested native records stay concrete before the retained position loop.
    destination = _replicated_destination_type(V)
    quote
        output = _replicated_reuse(_batch_buffer!(slot, count), value, count)
        slot[] = output
        output::$destination
    end
end
@inline _replicated_observed_output!(slot, value, count) = _replicated_output!(slot, value, count)

# An array of concrete numeric records cannot hide an array that aliases an
# output. Keep the outer-array check, and walk elements when their type leaves
# room for a nested array (including abstract fields and custom records).
# The answer depends on the type alone, so the walk runs once per type, when a
# caller compiles, and the predicate is a constant there. Walked at run time,
# `any` over `fieldtypes(T)`, a tuple of `DataType` values, dispatched on every
# field at every call: 17 % of a borrowed population read whose plate cells
# are records (`_lane_cell_take!`, snag lane-cell-take-e-45c66e49). An element
# type with no values (`Union{}`) holds no array.
_replicated_type_may_contain_array(::Type) = true
_replicated_type_may_contain_array(::Type{T}) where {T<:Number} = !isbitstype(T)
_replicated_type_may_contain_array(::Type{Union{}}) = false
function _replicated_type_may_contain_array(::Type{T}) where {T<:Union{Tuple,NamedTuple}}
    isconcretetype(T) || return true
    any(_replicated_type_may_contain_array, fieldtypes(T))
end
@generated _replicated_may_contain_array(::Type{T}) where {T} =
    _replicated_type_may_contain_array(T)

# These walks run on every borrowed call, over every input. They unroll tuples
# by their type and loop over arrays, so the walk allocates nothing: `any` with
# a closure over a heterogeneous tuple dispatched and boxed at every element
# (over a million allocations per call over a ragged population design, snag
# reuse-readers-al-25b23112). A named tuple is walked field by field too, not
# through `values`: Julia builds the tuple of more than 32 fields with a call
# dispatched at run time, which `type_stability = :error` refuses (snag
# namedtuple-over-fb8dab52).
function _replicated_alias(cache::AbstractArray, arg::AbstractArray)
    _shares_storage(cache, arg) && return true
    # The arrays in the fields of a type that hides them have been compared.
    _replicated_may_contain_array(eltype(arg)) && !_hides_storage(typeof(arg)) || return false
    for item in arg
        _replicated_alias(cache, item) && return true
    end
    false
end
# An entry of an `Array` may be undefined. It holds no array, and a program that
# never reads it runs, so the walk passes over it.
function _replicated_alias(cache::AbstractArray, arg::_ElementStorage)
    _shares_storage(cache, arg) && return true
    _replicated_may_contain_array(eltype(arg)) || return false
    for i in eachindex(arg)
        isassigned(arg, i) && _replicated_alias(cache, arg[i]) && return true
    end
    false
end
_replicated_alias(cache::AbstractArray, arg::Union{Tuple,NamedTuple}) =
    _replicated_alias_any(cache, arg)
_replicated_alias(cache::AbstractArray, arg) =
    !isbitstype(typeof(arg)) && _into_aliases(cache, arg)
_replicated_alias(cache, arg) = false
@generated function _replicated_alias_any(cache, items::Union{Tuple,NamedTuple})
    foldr((i, rest) -> :(_replicated_alias(cache, getfield(items, $i)) || $rest),
          1:fieldcount(items); init = false)
end
_replicated_aliases(cache::AbstractArray, args::Tuple) = _replicated_alias_any(cache, args)
_replicated_aliases(cache::AbstractArray, args) = _replicated_alias(cache, args)
@generated function _replicated_aliases(cache::Union{Tuple,NamedTuple}, args)
    foldr((i, rest) -> :(_replicated_aliases(getfield(cache, $i), args) || $rest),
          1:fieldcount(cache); init = false)
end
_replicated_aliases(cache, args) = false

struct BorrowedBatchedKernel{K,F,C,O,CA}
    target::K
    native::F
    constants::C
    callables::O
    caches::CA
    ast::Expr
end
# One slot per stacked output, then one input lane per HAVE port, one recycled
# lane buffer per WANT and one slot per position intermediate with a
# destination form; `_lower_replicated_with_ops` returns the count.
mutable struct _BatchOutputSlot
    width::Int
    buffer::Any
    other_width::Int
    other::Any
end
_BatchOutputSlot() = _BatchOutputSlot(-1, nothing, -1, nothing)
Base.getindex(slot::_BatchOutputSlot) = slot.buffer
Base.setindex!(slot::_BatchOutputSlot, buffer) = (slot.buffer = buffer)

@inline function _batch_buffer!(slot::_BatchOutputSlot, count)
    if slot.width != count
        next = slot.other_width == count ? slot.other : nothing
        slot.other_width, slot.other = slot.width, slot.buffer
        slot.width, slot.buffer = count, next
    end
    slot.buffer
end
# A plain `Ref` keeps one buffer whatever the width, which `_replicated_reuse`
# replaces when its shape or type no longer fits. RKPPL's integer-state
# recovery (`_integer_conditional_columns`) stacks its columns into a fresh
# `Ref{Any}(nothing)` this way.
@inline _batch_buffer!(slot::Base.RefValue, count) = slot[]

@inline function _detach_batch_inputs!(slot::_BatchOutputSlot, args)
    _replicated_aliases(slot.buffer, args) && (slot.buffer = nothing)
    _replicated_aliases(slot.other, args) && (slot.other = nothing)
    nothing
end

_borrowed_batch_caches(count::Int, outputs::Int) =
    (ntuple(_ -> _BatchOutputSlot(), outputs)...,
     ntuple(_ -> Ref{Any}(nothing), count - outputs)...)
Base.@nospecializeinfer _borrowed_batch(@nospecialize(target::GraphReplicatedKernel)) =
    _borrowed_batch(target, getfield(target, :plan)::Plan, batched_ports(target))
# `target` answers `inputs`, `outputs` and `plan` for the borrowed driver of `p`.
Base.@nospecializeinfer function _borrowed_batch(@nospecialize(target), p::Plan,
                                                 @nospecialize(batched))
    ast, constants, callables, slot_count = _lower_replicated_with_ops(p; batched, reuse=true)
    native = compile(ast)
    caches = _borrowed_batch_caches(slot_count, length(p.want))
    T = BorrowedBatchedKernel{typeof(target),typeof(native),typeof(constants),
                              typeof(callables),typeof(caches)}
    _kernel_new_instance(T, (target, native, constants, callables, caches, ast))
end

# A new native execution instance shares the read-only computation, not the
# buffers of an earlier call. No planning, lowering or compilation occurs, and
# the copy itself compiles once rather than once per reader type.
Base.@nospecializeinfer Base.copy(@nospecialize(kernel::BorrowedBatchedKernel)) =
    _kernel_new_instance(typeof(kernel), (getfield(kernel, :target), getfield(kernel, :native),
        getfield(kernel, :constants), getfield(kernel, :callables),
        _borrowed_batch_caches(length(getfield(kernel, :caches)), length(outputs(kernel))),
        getfield(kernel, :ast)))

@inline function (kernel::BorrowedBatchedKernel)(args::Vararg{Any,N}) where {N}
    length(args) == length(inputs(kernel)) || throw(MethodError(kernel, args))
    for index in 1:length(outputs(kernel))
        # A caller may feed an earlier borrowed output into the next call.
        # Detach in that case so no input is modified through an output alias.
        # The lane slots after the outputs never leave the call.
        _detach_batch_inputs!(kernel.caches[index], args)
    end
    kernel.native(kernel.constants, kernel.callables, kernel.caches, args...)
end
inputs(kernel::BorrowedBatchedKernel) = inputs(kernel.target)
outputs(kernel::BorrowedBatchedKernel) = outputs(kernel.target)
plan(kernel::BorrowedBatchedKernel) = plan(kernel.target)
code_expr(kernel::BorrowedBatchedKernel) = _vector_tails(kernel.ast)

@inline _replica_native_arg(arg, ::Type{T}, replica_index) where {T<:Number} =
    arg[replica_index]
@inline _replica_native_arg(arg, ::Type{T}, replica_index) where {T<:AbstractArray} =
    _replicated_admit(T, copy(selectdim(arg, ndims(arg), replica_index)))
@inline _replica_native_arg(arg, ::Type{T}, index) where {T} =
    _replicated_admit(T, _replicated_project(arg, index))

@generated function _replica_native_inputs(
        ::Val{B}, ::Type{BT}, args::A, replica_index) where {B,BT,A}
    batched_lookup = Dict(index => position for (position, index) in enumerate(B))
    values = Any[]
    for index in 1:length(A.parameters)
        if haskey(batched_lookup, index)
            position = batched_lookup[index]
            push!(values, :(_replica_native_arg(
                getfield(args, $index), $(BT.parameters[position]), replica_index)))
        else
            push!(values, :(getfield(args, $index)))
        end
    end
    Expr(:tuple, values...)
end

_replica_stack(values, ::Type{T}) where {T<:Number} = collect(values)
_replica_stack(values, ::Type{T}) where {T<:AbstractArray} = stack(values)
function _replica_stack(values, ::Type{T}) where {T}
    isempty(values) && return _replicated_empty_output(T)
    result = _replicated_output(first(values), length(values))
    for (index, value) in enumerate(values)
        _replicated_store!(result, index, value)
    end
    result
end

function _replica_native_outputs(results, ::Type{OT}) where {OT<:Tuple}
    output_types = OT.parameters
    if length(output_types) == 1
        return _replica_stack(results, only(output_types))
    end
    ntuple(length(output_types)) do output_index
        _replica_stack((result[output_index] for result in results),
                       output_types[output_index])
    end
end

function _replica_call(k::ReplicatedKernel{B,BT,OT}, args) where {B,BT,OT}
    replica_count = _replicated_validate_axes(args, Val(B), BT)
    results = map(1:replica_count) do replica_index
        scalar_args = _replica_native_inputs(
            Val(B), BT, args, replica_index)
        k.target(scalar_args...)
    end
    _replica_native_outputs(results, OT)
end

# Emit positional arguments explicitly: on Julia 1.12, splatting the captured
# `args` tuple into some RGF call shapes allocates even though the emitted
# function itself is allocation-free. The body is entered without the RGF
# vararg wrapper (`_native_body_call_expr`), whose own splat stays a call
# dispatched at run time past 32 operands, the operation table included: a
# program over 32 or more HAVE ports that owns no array region
# (`_owns_array_regions`) was refused by `type_stability = :error` (snag
# `prepared-entry-s-e3544953`). Keep the public call nongenerated so
# reflection over it continues to accept abstract argument types.
@inline @generated function _prepared_call(
        k::PreparedKernel{F}, args::A, ::Val{N}) where {F,A<:Tuple,N}
    positional = Any[:(getfield(args, $index)) for index in 1:N]
    # As in _native_array_body_call, keep the generated call's location.
    return _inline_body(_native_body_call_expr(F, :(k.f), Any[:(k.constants), :(k.callables), positional...]))
end

@inline function (k::PreparedKernel{F,C,O,IN,OUT,RR,S})(
        args::Vararg{Any,N}) where {F,C,O,IN,OUT,RR,S,N}
    N == fieldcount(IN) || throw(MethodError(k, args))
    S === Nothing || args isa S || _prepared_argument_types_error(k, S, args)
    # The field first: where a type is known only at run time, all else is a call of its own.
    k.asks && _given_ours(args) && _asks_in_storage()
    _prepared_call(k, args, Val(N))
end

@noinline _prepared_argument_types_error(k, ::Type{S}, args) where {S} =
    throw(ArgumentError("this kernel was prepared from exemplar argument " *
        "types $(Tuple(fieldtypes(S))) and was called with $(map(typeof, args)); " *
        "prepare another kernel for the new types"))

# A prepared child a body calls (`_KernelPreparedChild`, a plate cell's or a
# lazy arm's kernel) is entered through the same methods as its caller:
# `_prepared_call`, an `_ArrayFunction`'s call, `_native_array_body_call` and
# the generated function's `generated_callfunc`. Julia's inference treats each
# such recurring method edge as possible unbounded recursion and limits the
# inner signature, as for nested source operations (`core.jl`,
# `_mark_source_call_recursion!`). Whether it does depends on what the
# inference cache already holds: inferred cold, a prepared child that owns a
# plate or scan, called inside a lazy arm, infers `Any` while the same call
# infers concretely once its pieces were inferred at top level. Native
# preparation usually leaves them inferred; Enzyme infers in a cache of its
# own, so the derivative met the abstract value: a LogNormal `var()` read by
# a plate over observation rows failed static Reverse with
# `EnzymeRuntimeActivityError`, and one computed in a plate cell gave a
# `Vector{Any}` cell buffer (snags `native-lognormal-a666a8e1`,
# `native-truncated-9d7d9eda`). Each nesting level is a different prepared
# program (a program can call only programs that already exist), so the
# recursion is well founded unless the inner callee is the outer one or its
# type contains the outer's, which keep Julia's default limiting.
_prepared_callee_type(@nospecialize(T)) = T isa DataType &&
    (T <: PreparedKernel || T <: _ArrayFunction || T <: _PrecompileWarmFunction ||
     T <: RuntimeGeneratedFunctions.RuntimeGeneratedFunction)

# The prepared program a prepared-call signature runs: its first parameter
# that is one.
function _prepared_call_identity(@nospecialize(sig))
    tuple = Base.unwrap_unionall(sig)
    tuple isa DataType || return nothing
    for parameter in tuple.parameters
        _prepared_callee_type(parameter) && return parameter
    end
    return nothing
end

# The `recursion_relation` of the prepared-call methods (arguments as for
# `_source_call_recursion_well_founded`).
function _prepared_call_recursion_well_founded(
        @nospecialize(method), @nospecialize(callee),
        @nospecialize(sig), @nospecialize(parent_sig))
    inner = _prepared_call_identity(sig)
    outer = _prepared_call_identity(parent_sig)
    (inner === nothing || outer === nothing) && return false
    return inner !== outer && !_type_mentions(inner, outer)
end

# The callable that a question for the type of a plate's cell is about (`_promote_op`).
_asked_about(@nospecialize(sig)) = (question = Base.unwrap_unionall(sig);
    question isa DataType && length(question.parameters) > 1 ? question.parameters[2] : nothing)
# The package's own callables: what the types of this module hold, and a prepared program.
_is_own_callable(@nospecialize(T)) = T isa DataType && (T.name.module === (@__MODULE__) || _prepared_callee_type(T))

# The `recursion_relation` of `_promote_op`. A cell that calls a child kernel with a plate
# asks for the type of that plate's cell within the question for its own. Limited, the first
# such kernel of a process had cells of an abstract type, and a later one those of its own.
# As for the calls themselves, a question about the package's own callables ends unless the
# inner one is the outer one or its type contains it. About any other function Julia decides:
# one that calls itself with ever larger types has no end.
function _cell_question_well_founded(
        @nospecialize(method), @nospecialize(callee),
        @nospecialize(sig), @nospecialize(parent_sig))
    inner, outer = _asked_about(sig), _asked_about(parent_sig)
    _is_own_callable(inner) && _is_own_callable(outer) || return false
    return inner !== outer && !_type_mentions(inner, outer)
end

# The `generated_callfunc` methods in `mod`: the one
# `RuntimeGeneratedFunctions.init(mod)` defines for the generated functions
# cached there, and in ReactiveKernels also its `_PrecompileWarmFunction`
# method. Only modules whose cache ReactiveKernels creates are marked, so the
# generated functions of other packages keep Julia's default limiting.
function _mark_generated_callfunc_recursion!(mod::Module)
    hasfield(Method, :recursion_relation) || return nothing
    for method in methods(RuntimeGeneratedFunctions.generated_callfunc)
        method.module === mod || continue
        isdefined(method, :recursion_relation) &&
            method.recursion_relation === _prepared_call_recursion_well_founded &&
            continue
        method.recursion_relation = _prepared_call_recursion_well_founded
    end
    return nothing
end

# Every ReactiveKernels method a prepared child re-enters. Run once all of
# them are defined (`ReactiveKernels.jl`); `_compile` marks the
# `generated_callfunc` of each package cache it creates.
function _mark_prepared_call_recursion!()
    hasfield(Method, :recursion_relation) || return nothing
    for method in (methods(_prepared_call)..., methods(_native_array_body_call)...,
                   which(Tuple{_ArrayFunction,Any,Any,Vararg{Any}}))
        method.recursion_relation = _prepared_call_recursion_well_founded
    end
    which(Tuple{typeof(_promote_op),Any,Vararg{Type}}).recursion_relation = _cell_question_well_founded
    @static if VERSION >= v"1.14-"
        only(methods(_promote_op_of)).recursion_relation = _cell_question_well_founded
    end
    _mark_generated_callfunc_recursion!(@__MODULE__)
    return nothing
end

# The compiled body's type is new for every prepared kernel, so specializing
# this assembly step on it would compile code that is never reused.
Base.@nospecializeinfer function _prepare(p::Plan, ast::Expr,
                                          @nospecialize(constants::Tuple),
                                          @nospecialize(callables::Tuple),
                                          @nospecialize(recipes::Tuple);
                                          exact_signature::Type = Nothing,
                                          simplified::Bool = false,
                                          literal_boundary::Bool = false)
    # Every program compiled here gets the stable rewrites once, unless its
    # preparation already applied them (`_prepare_plan_body`).
    simplified || !_simplify() || (ast = _stable_rewrites(ast, recipes))
    native = compile(literal_boundary ? _literal_body(ast) : ast)
    _prepared_kernel(native, constants, callables, Tuple(p.have), Tuple(p.want),
        p, ast, recipes; exact_signature)
end

"""
    _prepare_batched(p::Plan; batched, reduce = :+, simplify = nothing) -> PreparedKernel

Internal constructor for public plate authoring. It compiles the
allocation-free native loop, with the stable rewrites (`stable_rewrites.jl`)
unless `simplify = false` or the project preference turns them off.
"""
function _prepare_batched(p::Plan; batched, reduce = :+, simplify = nothing)
    batched_names = Set{Symbol}(batched isa Symbol ? (batched,) : batched)
    any(name -> _have_port_index(p.graph, p.have, name) !== nothing, batched_names) ||
        throw(ArgumentError(
        "lower_batched: none of the have ports are batched (batched = $(sort(collect(batched_names))))"))

    # Shared work inside a statement of the cell runs once too.
    shared = Set{ValueId}(canon_id(p.graph, v.id) for v in p.have if !(v.name in batched_names))
    p = _partial_split_recipes(p, shared, Set{Int}(), Dict{Int,Any}())
    native_ast = lower_batched(p; batched = batched, reduce = reduce)
    recipes = Tuple(p.recipes)
    _with_simplify(simplify) do
        _simplify() && (native_ast = _stable_rewrites(native_ast, recipes; hoisted = true))
        native = compile(native_ast)
        constants, callables = _lowering_tables(Any[r.op for r in p.recipes])
        callables = _native_table(native_ast, callables)
        positions = _plan_have_positions(p, Tuple(batched isa Symbol ? (batched,) : batched),
                                         "lower_batched")
        batching = _plate_batching(Tuple(sort!(collect(positions))), reduce)
        _prepared_kernel(_ArrayFunction(native, batching), constants, callables, Tuple(p.have),
                         Tuple(p.want), p, native_ast, recipes)
    end
end

# The optional MutatingFunctions extension uses one typed cache cell per
# selected recipe. Its `nothing` value requests the allocating implementation
# on first use; later calls feed the stored value back to the extension helper.
_cache_slot(::Value{T}) where {T} = Ref{Union{Nothing,T}}(nothing)

# A non-allocating kernel's tables, behind one reference its generated body
# receives. A mutable object, so the reference exists once: a tuple passed by
# value to a body Julia does not inline is boxed on every call, 672 B per call
# for a plate of array cells on Julia 1.10, whose body holds a nested body and
# so is not inlined. Its fields never change.
mutable struct _NonallocTables{K,O,C,A}
    const constants::K
    const callables::O
    const caches::C
    const cache_apply::A
end

"""
    NonAllocatingKernel

A stateful prepared kernel whose selected single-output recipes are invoked
through `MutatingFunctions.apply!!`. Each recipe owns a persistent typed cache:
the first call seeds it and later calls offer it back for in-place reuse.

Each cache slot retains whatever its operation returned on the first call.
Registered allocating operations such as `copy` normally seed fresh
kernel-retained storage, but aliasing operations may retain caller-owned
inputs, and a no-recipe plan returns its `have` value directly. Treat mutable
results as borrowed values that may alias inputs or be overwritten by later
calls. Writing into one can also change the data a later call reads. Copy
it first. A kernel instance is neither reentrant nor safe for concurrent
calls. Prepare one instance per independent caller.

A kernel prepared from exemplar arguments (`prepare_nonallocating(spec,
args...)`) is typed for exactly those argument types (`S`, a `Tuple` type);
calling it with arguments of other types is an `ArgumentError`. `S` is
`Nothing` for a kernel typed by its declared HAVE port types.
"""
struct NonAllocatingKernel{F,K,O,C,A,IN,OUT,S}
    f::F
    constants::K
    callables::O
    caches::C
    cache_apply::A
    tables::_NonallocTables{K,O,C,A}
    inputs::IN
    outputs::OUT
    plan::Plan
    ast::Expr
end

NonAllocatingKernel{S}(f::F, constants::K, callables::O, caches::C, cache_apply::A,
                       inputs::IN, outputs::OUT, plan::Plan,
                       ast::Expr) where {F,K,O,C,A,IN,OUT,S} =
    NonAllocatingKernel{F,K,O,C,A,IN,OUT,S}(f, constants, callables, caches, cache_apply,
        _NonallocTables{K,O,C,A}(constants, callables, caches, cache_apply),
        inputs, outputs, plan, ast)

# The same kernel without compiling a constructor for its types, as
# `_executed_prepared_kernel` assembles an ordinary one.
Base.@nospecializeinfer function _nonallocating_kernel(S::Type,
        @nospecialize(f), @nospecialize(constants::Tuple), @nospecialize(callables::Tuple),
        @nospecialize(caches::Tuple), @nospecialize(cache_apply),
        @nospecialize(inputs::Tuple), @nospecialize(outputs::Tuple), plan::Plan, ast::Expr)
    K, O, C, A = typeof(constants), typeof(callables), typeof(caches), typeof(cache_apply)
    tables = _kernel_new_instance(_NonallocTables{K,O,C,A},
                                  (constants, callables, caches, cache_apply))
    T = NonAllocatingKernel{typeof(f),K,O,C,A,typeof(inputs),typeof(outputs),S}
    _kernel_new_instance(T, (f, constants, callables, caches, cache_apply, tables,
                             inputs, outputs, plan, ast))::NonAllocatingKernel
end

# A row sweep preserves each result but can reorder contributions to a
# shared input in reverse. Direct differentiation enters the original body.
# Prepared differentiation rewrites that body's step program (`ordered_ast`).
struct _SweptBody{F,G}
    primal::F
    ordered::G
    ordered_ast::Expr
    steps::Int
    expanded::BitSet
end

Base.@nospecializeinfer _native_body_call_expr(@nospecialize(F::Type{<:_SweptBody}), f, args) =
    _native_body_call_expr(fieldtype(F, :primal), :(getfield($f, :primal)), args)
Base.@nospecializeinfer _differentiated_body_call_expr(@nospecialize(F::Type{<:_SweptBody}), f, args) =
    _differentiated_body_call_expr(fieldtype(F, :ordered), :(getfield($f, :ordered)), args)

# The body of a differentiated plate cell whose scans run in column loops.
# The type tells the plate that a scan's width can change while the length of
# the cell's result stays the same, so it rechecks the cell's buffer shapes.
struct _ColumnCell{F}
    body::F
end
_native_body_call_expr(::Type{<:_ColumnCell{F}}, f, args) where {F} =
    _native_body_call_expr(F, :(getfield($f, :body)), args)

# Emit positional arguments explicitly: splatting the captured `args` tuple
# into the RGF call allocates (one tuple box per call) even though the emitted
# program itself is allocation-free. The body is entered without the RGF vararg
# wrapper, whose own splat allocates per call past 32 HAVE ports
# (`_native_body_call_expr`). Keep the public call nongenerated so reflection
# over it continues to accept abstract argument types.
#
# A differentiated call runs the original steps over fresh slots
# (`_nonalloc_differentiated_tables`). The kernel's own slots hold the buffers
# its steps fill, and a backend that receives the kernel as constant data
# (`Enzyme.Const(k)`) treats memory reachable from it as holding no
# derivatives: a value computed from an active argument and read back from a
# slot lost its derivative, with no error (snag plain-enzyme-wit-f04ab36b).
# Unannotated, Enzyme could not prove the kernel readonly. Fresh slots are
# allocated inside the differentiated call, so the backend shadows them, and
# nothing is written into the kernel. Every step then allocates its result
# there, as `prepare`'s program does; `prepare_ad` is the gradient that reuses
# buffers, and it enters the body through `_ADNonAllocatingKernelCall`, never
# through this call.
# `within_autodiff()` is the constant `false` outside differentiation and
# Enzyme's interpreter folds it to `true` inside, so the primal call is
# unchanged.
@generated function _nonallocating_call(
        k::NonAllocatingKernel{F}, args::A, ::Val{N}) where {F,A<:Tuple,N}
    positional = Any[:(getfield(args, $index)) for index in 1:N]
    primal = _native_body_call_expr(F, :(k.f), Any[:(k.tables), positional...])
    differentiated = _differentiated_body_call_expr(F, :(k.f),
        Any[:($(GlobalRef(@__MODULE__, :_nonalloc_differentiated_tables))(k)), positional...])
    return :($(GlobalRef(EnzymeCore, :within_autodiff))() ? $differentiated : $primal)
end

# A plate lane: the kernel-owned buffer of a plate computed inside another
# plate's cell or inside a spliced prepared kernel (`plate_lanes` of
# `_lower_with_ops`, bound by `_nonallocating_program`). Each execution of the
# plate fills it when it holds a buffer of the right element type and axes,
# and keeps a new allocation otherwise; the value that leaves the cell or the
# kernel releases it if it may hold the buffer (`_lane_release!`). The
# slot is typed by the inferred array type; element counts stay runtime data.
# Its operation-table entry is never called.
struct _NonallocPlateLane end

# The tables a differentiated call reads: the kernel's constants, callables and
# driver, and a fresh slot for each of its slots. The body reads them by field
# name, as it reads `_NonallocTables`. An immutable record, so after inlining
# the backend sees each field on its own and no constant value is stored into
# memory it shadows.
struct _NonallocFreshTables{K,O,C,A}
    constants::K
    callables::O
    caches::C
    cache_apply::A
end

@inline _nonalloc_differentiated_tables(k::NonAllocatingKernel) =
    _NonallocFreshTables(getfield(k, :constants), _unresized(getfield(k, :callables)),
        _nonalloc_fresh_caches(getfield(k, :caches)), getfield(k, :cache_apply))

# One fresh slot per slot, unrolled: `map` over a tuple of more than 32 slots
# would build it through a `Vector{Any}`.
@generated _nonalloc_fresh_caches(caches::C) where {C<:Tuple} =
    Expr(:tuple, (:(_nonalloc_fresh_slot(getfield(caches, $i))) for i in 1:fieldcount(C))...)

# A slot as preparation leaves it. Every slot whose type admits `nothing`
# starts there, and each step that finds `nothing` allocates its result and
# keeps it (`cache_apply`, `_lane_acquire`, `_array_header!`). A step without a
# slot keeps none.
@inline _nonalloc_fresh_slot(::Nothing) = nothing
_nonalloc_fresh_slot(slot) = _nonalloc_no_fresh_slot(slot)
@inline _nonalloc_fresh_slot(slot::Base.RefValue{T}) where {T} =
    Nothing <: T ? Base.RefValue{T}(nothing) : _nonalloc_fresh_seeded_slot(slot)
# A slot preparation seeds with a value of its own is fresh only by a method for
# its kind; the MutatingFunctions extension's nested plate slot has one. Any
# other kind refuses, rather than give the backend the kernel's own storage.
_nonalloc_fresh_seeded_slot(slot) = _nonalloc_no_fresh_slot(slot)
@noinline _nonalloc_no_fresh_slot(slot) = throw(ArgumentError(
    "a NonAllocatingKernel called inside automatic differentiation runs over " *
    "fresh cache slots, and it has no fresh form for a slot of type " *
    "$(typeof(slot)). Differentiate it through `prepare_ad`, whose gradient " *
    "owns its caches"))

@inline function (k::NonAllocatingKernel{F,K,O,C,A,IN,OUT,S})(
        args::Vararg{Any,N}) where {F,K,O,C,A,IN,OUT,S,N}
    N == fieldcount(IN) || throw(MethodError(k, args))
    S === Nothing || args isa S || _nonallocating_argument_types_error(k, S, args)
    _nonallocating_call(k, args, Val(N))
end

@noinline _nonallocating_argument_types_error(k, ::Type{S}, args) where {S} =
    throw(ArgumentError(
        "this NonAllocatingKernel was prepared from exemplar arguments of types " *
        "$(Tuple(fieldtypes(S))) and is typed for exactly those; it was called " *
        "with $(map(typeof, args)). Prepare another kernel from exemplars of " *
        "the new types"))

# Storage steps require single-output recipes. A statement that names several
# results (`value, slope = f(x)`) is split first (`_plate_cell_plan`), except in
# a statistics region, which is inlined before step construction: inspect its
# retained recipes instead of the tuple of results it returns to the enclosing
# plan.
function _nonallocating_unsupported_recipe(p::Plan, inlined::Bool = false)
    for r in p.recipes
        arms = _region_arms(r.op)
        if arms !== nothing
            for arm in arms
                unsupported = _nonallocating_unsupported_recipe(arm, true)
                unsupported === nothing || return unsupported
            end
        elseif inlined && length(r.outputs) != 1
            return r
        end
    end
    nothing
end
# RKPPL's `nonallocating = :auto` uses the same preparation check.
_nonallocating_plan_supported(p::Plan) = _nonallocating_unsupported_recipe(p) === nothing

function _prepare_nonallocating(p::Plan, cache_apply; have_types=nothing,
                                exact_signature::Bool=false, passes=(),
                                lowered_recipes::Union{Nothing,Base.RefValue{Any}}=nothing,
                                bound=Set{ValueId}(),
                                row_ports::Union{Nothing,Base.RefValue{Any}}=nothing)
    p = _owned_inputs(p; have_types)
    r = _nonallocating_unsupported_recipe(p)
    if r !== nothing
        throw(ArgumentError(
            "prepare_nonallocating requires single-output recipes; recipe $(r.id) has $(length(r.outputs)) outputs"))
    end
    any(r -> length(r.outputs) > 1 && _region_arms(r.op) === nothing, p.recipes) &&
        (p = _plate_cell_plan(p))
    rewritten, constants, callables, caches, recipes, ordered =
        _nonallocating_program(p; have_types, cache_apply, passes, bound, row_ports)
    lowered_recipes === nothing || (lowered_recipes[] = recipes)
    exact_signature &&
        (rewritten = _nonalloc_exact_signature(rewritten, have_types))
    f = compile(_nonallocating_body(rewritten))
    if ordered !== nothing
        ast = exact_signature ? _nonalloc_exact_signature(ordered.ast, have_types) : ordered.ast
        f = _SweptBody(f, compile(_nonallocating_body(ast)), ast, ordered.steps, ordered.expanded)
    end
    S = exact_signature ? Tuple{have_types...} : Nothing
    _nonallocating_kernel(S, f, constants, callables, caches, cache_apply, Tuple(p.have),
                          Tuple(p.want), p, rewritten)
end

# The check `prepare` makes, of a non-allocating kernel: its plan's values and,
# at `:rk` and `:all`, the code of its step program, which reads values back
# from its caches' slots, so its types can differ from the ordinary program's
# (snag default-non-allo-a0c23dd8). A kernel prepared with exemplars accepts
# exactly their types (`have_types`), so they type the check; without, its
# declared HAVE types do, as for `prepare`. The public entry points check the
# kernel they return; a nested plate's cell kernel is checked as a callee of
# the program that calls it.
_check_nonallocating(@nospecialize(kernel::NonAllocatingKernel), ::Nothing) =
    (_check_unbound_names(getfield(kernel, :plan)); _check_uninferred_values(kernel))
_check_nonallocating(@nospecialize(kernel::NonAllocatingKernel), @nospecialize(have_types::Tuple)) =
    (_check_unbound_names(getfield(kernel, :plan)); _check_uninferred_values(kernel, have_types))

# The body a kernel compiles from its step program (`k.ast`): the same statements,
# reading the two tables, cache tuple and driver from the one reference each call
# passes (`_NonallocTables`). The body holds code only. RGF caches bodies by
# content, so preparations of one program share one body and one type, whatever
# values their tables hold, and each kernel still owns its slots, which belong to
# the kernel and not to the shared code. A body that held its caches would need
# its own identity per kernel, so its own type and compile per preparation; one
# that held bound numbers would specialize on their values (the user's direction
# on numeric values, `runtime-values requirement` decision
# `2026-11-06T01-09-46-212-0ikeidi`).
function _nonallocating_body(ast::Expr)
    read(name, field) = Expr(:(=), name,
        Expr(:call, GlobalRef(Core, :getfield), _TABLES_ARG, QuoteNode(field)))
    Expr(:function, Expr(:tuple, _TABLES_ARG, ast.args[1].args[5:end]...),
         Expr(:block,
              read(_CONSTANTS_ARG, :constants),
              read(_CALLABLES_ARG, :callables),
              read(_CACHES_ARG, :caches),
              read(_CACHE_APPLY_ARG, :cache_apply),
              ast.args[2].args...))
end

"""
    prepare(p::Plan; passes=(), bound=(), binding_cache=nothing, on_error=nothing, exemplars=nothing, type_stability=nothing, type_stability_level=nothing, unbound_names=nothing) -> PreparedKernel
    prepare(g::Graph; have, want, passes=(), bound=(), binding_cache=nothing, on_error=nothing, exemplars=nothing, type_stability=nothing, type_stability_level=nothing, unbound_names=nothing) -> PreparedKernel

Ergonomic composition of `plan -> lower -> transform -> compile`. `passes` is a
tuple of AST passes applied before compilation.

`bound` opts into the [`partial_evaluation`](@ref) pre-pass: pass one
`Value => data` pair (or an iterable of them) naming HAVE ports whose runtime
values are fixed for this preparation. The data-only subgraph reachable from
only those ports runs once, here, and the returned kernel takes just the
remaining HAVE ports positionally (in their original relative order); the
hoisted values are baked in as constants. With `bound = ()` (the default)
behavior is unchanged. `passes` apply to the residual (per-call) kernel.

When an ordinary native call returns a stored array computed from bound
data, you get a copy. Outputs that use one stored array share its copy
within one call. A matrix and a view of it that a function returned while
binding are stored as separate arrays.
Returning a view can copy its entire parent. A returned input or a view
of one can still share your storage.
This covers arrays returned directly, through views, in lists and
immutable records, and inside a `Ref` cell. Other mutable objects can
still expose the arrays they hold.

Preparing a `Graph` (or an authored `KernelSpec`) with a non-empty `bound`
reuses the plan and the compiled data-only prefix from earlier bindings of the
same graph version, HAVE/WANT boundary, bound port set and passes, and the
compiled residual of an earlier binding with the same types and the same
distinction between supplied and computed arrays in the returned values,
exactly as [`prepare!`](@ref) does with a [`PreparationCache`](@ref), which also
names the residuals that are lowered at every binding. Otherwise a binding of
new values costs the prefix's execution, not a fresh planning, lowering and
compilation. The graph holds these entries, so they live as long as the graph,
a mutation of the graph starts afresh, and they keep no bound values. Passes
that are not singletons (closures) are not retained: such a binding is
prepared afresh. A `Plan` is always prepared afresh.

Pass a [`BindingCache`](@ref) as `binding_cache` to share eligible data-only
results across preparations that use the same fixed data.

`exemplars = (x, ...)` opts into native type evidence from one value per
remaining positional HAVE port. Native calls then require those exact input
types; prepare another kernel for different types. The native signature keeps
the declared port types; only plate lowering reads the exemplar evidence.
Lengths and values are not baked into
the program. A graph prepared with exemplars is compiled afresh.

Preparation computes numerically fragile compositions in their stable form
(`simplify = true`, the default): `log(exp(u))` as `u`, `log(logistic(x))` as
`loglogistic(x)`, `log(1 + x)` as `log1p(x)`, `y / exp(u)` as `y * exp(-u)`
(with the exponential in two equal factors where `exp(-u)` may overflow),
`log(exp(a) + exp(b))` as a log-sum-exp, and the rest of the rule table in
`src/stable_rewrites.jl`. The literal composition is finite only where
its intermediate is representable, and its ordinary reverse forms `0 * Inf` at
the edges; the stable form agrees with it to within rounding wherever it is
finite and stays finite, with a finite derivative, beyond. Errors, lazy branches
and non-`Real` operands keep the literal program. The rewrite applies across
statements and inside plate cells, to compositions the generated program
spells (recipe sources, a law's hoisted terms); it never sees inside an opaque
function. `simplify = false` compiles the literal arithmetic; `nothing` takes
the setting of an enclosing preparation, else the project's ReactiveKernels
preference `simplify` (`Preferences.set_preferences!(ReactiveKernels,
"simplify" => false)`), else `true`. Cached preparations are kept per setting.
The same setting governs [`prepare_nonallocating`](@ref), [`plate`](@ref) over
a scalar spec, [`vectorize`](@ref) and [`prepare_reactive`](@ref), which take
`simplify` too, and [`jax_source`](@ref), which reads the enclosing setting or
the preference.

The same setting takes shared work out of a summed plate. When a cell's value
is `a + c * t`, with `a` and `c` reading only values its cells share, the cells
sum `t` alone and the plate adds `n * a + c * sum(t)` once: a Normal
observation plate with one scale sums its squared residuals and divides by the
scale once, and its ordinary reverse no longer accumulates the scale's
derivative cell by cell. A law's guard on a shared value (`scale == 0` before
a cell's own test) is decided once per call. The plate's own loop runs instead
whenever such a guard holds, a shared factor is not a normal number, or the
factored sum is not finite, so every finite value and its derivatives agree
with the plate's own to rounding.

With `bound` data and `bound_statistics = true` (the default, with `simplify`)
a summed plate that sums `(y - mu)^2` this way, `y` bound and `mu` linear in
live values with bound coefficients, is evaluated from least-squares
statistics of the bound rows computed at binding. `mu` may be a bound matrix
times a live vector, live numbers, or live vectors gathered through one bound
index, each times bound coefficients, plus bound offsets. A call then costs
time in the number of parameters, not of rows, and `mu` is not computed; the
plate's own loop, where it runs, reads it row by row. A binding whose data do
not fit (fewer than two rows per parameter of a block, a non-finite entry, a
response that is not a vector) compiles the plate as before.
`bound_statistics = false` keeps the rows; `nothing` takes the enclosing
setting ([`with_bound_statistics`](@ref)), else the project's ReactiveKernels
preference `bound_statistics`, else `true`.

Selected authored plates with a single plate consumer are composed during
lowering, eliminating the intermediate array. Named ports remain in `p`: asking
for an intermediate, supplying it as HAVE, or selecting another consumer keeps
that boundary. Whole-array (`Ref`) consumers and opaque intervening recipes
also retain their materialization boundary. So does a plate that is not proven
to have an array axis or a numeric cell (an argument declared as an array, a
loop's index vector such as `collect(eachindex(v))`, an array's entries at
indices declared as a vector, or a cell that Julia's inference shows returns a
number): over scalars only, Julia's broadcast returns
the cell value itself, and a following broadcast reads a collection-valued cell
by element.

Preparation checks that the program is type stable, from the declared types of
the HAVE ports where those are concrete and from the bound data. How far it
checks is `type_stability_level`:

- `:values` checks that every value of the program infers a concrete type. A
  recipe whose inputs are concretely typed but whose result Julia does not
  infer concretely (`Any`, an abstract type, a `Union`, or an array of such
  elements), such as a call to a function whose result is not inferable, is
  reported, naming the value and its recipe.
- `:rk` also audits the code of the prepared program: the body ReactiveKernels
  generates and the functions it calls from ReactiveKernels' packages
  (ReactiveKernels, the other packages of its repository, ReactiveKernelsPPL
  wherever it is installed, and their extensions), identified by package
  UUID. A used value
  Julia does not infer concretely, or a call dispatched at run time, is
  reported with its method. Every other function the code calls is a leaf,
  whatever its package's name: its call must be dispatched statically and
  return a concrete type.
- `:all` (the default) also audits every function that code calls, a client
  function's body included, except Julia's own Base, Core and standard
  libraries, which stay leaves. Where Julia inlines such a function, an untyped
  value that only this function reads is not reported either, such as the
  buffer of the `Channel` that `@sync` makes.

Every recipe and plate cell that reads a non-concrete value dispatches
dynamically. Native reverse-mode AD may refuse the program or return an
incorrect gradient even when the value is correct.
[`prepare_ad`](@ref) repeats the check with the types of its exemplar
arguments, auditing the callable its backend differentiates.

`type_stability` is what preparation does with a finding: `:warn` (the
default) logs a warning once per process and preparation succeeds; `:error`
throws a [`TypeInstabilityError`](@ref) naming every finding, at every
preparation. Either keyword's default `nothing` takes the setting of an
enclosing preparation, else the project's ReactiveKernels preference of the
same name (read at the first preparation of a Julia session), else the default.
A project sets them for every preparation, including those other packages make
for it, with for example
`Preferences.set_preferences!(ReactiveKernels, "type_stability" => "error")`,
which writes `[ReactiveKernels] type_stability = "error"` to its
`LocalPreferences.toml`. A keyword applies to the preparations its call makes,
nested ones included, and cached preparations are kept per setting.

Preparation also checks that the names the kernel's own code reads are defined:
a misspelled function in a recipe, in a plate cell or in a nested function would
otherwise surface as an `UndefVarError` at the first call that reaches it.
`unbound_names` is what preparation does with such a name: `:warn` (the default)
logs a warning once per process, naming the name, its module and its recipe, and
preparation succeeds, since the name may be defined before the kernel runs or be
read only by a branch no call takes; `:error` throws an
[`UnboundNameError`](@ref) naming every one. `nothing` takes the setting of an
enclosing preparation or the project's preference `unbound_names`, as above. The
check needs no input types and evaluates nothing. It does not read the ordinary
functions the kernel calls.
"""
function prepare(p::Plan; passes = (), bound = (), binding_cache = nothing, on_error = nothing,
                 exemplars = nothing, type_stability = nothing,
                 type_stability_level = nothing, unbound_names = nothing,
                 branch_arms = nothing, simplify = nothing, bound_statistics = nothing,
                 _data_cache = nothing, _nonallocating = nothing)
    _with_unbound_names(unbound_names) do
    _with_branch_arms(branch_arms) do
    _with_settings(simplify, bound_statistics) do
        _with_type_stability(type_stability, type_stability_level) do
            data = _binding_preparation(binding_cache, _data_cache, on_error)
            kernel = _prepare_plan(p; passes = passes, bound = bound, on_error = on_error,
                                   exemplars, _data_cache = data, _nonallocating)
            kernel isa _NonallocatingSelected &&
                return _prepare_selected_nonallocating(_nonallocating, kernel.plan,
                                                       exemplars, passes)
            _check_unbound_names(kernel.plan)
            _check_uninferred_values(kernel)
            kernel
        end
    end
    end
    end
end

# A caller that runs the non-allocating program of a plan in place of its
# ordinary one wherever `select(plan)` accepts the plan and the ordinary
# program runs no plate as matrix products (`_runs_batched_plates`):
# ReactiveKernelsPPL's sampler under `nonallocating = :auto`. `prepare`'s
# internal `_nonallocating` keyword takes it. Nothing runs the ordinary program
# then: it is not lowered where the plan shows no plate can batch
# (`_may_batch_plates`), and otherwise lowered to decide but neither compiled
# nor checked.
# `vectorizations` (a `_BoundVectorizations`, or `nothing`) holds the
# non-allocating programs a bound template's bindings share
# (`_prepare_nonallocating_shared`).
struct _NonallocatingSelection{F}
    select::F
    vectorizations::Any
end
_NonallocatingSelection(select) = _NonallocatingSelection(select, nothing)

# What `_prepare_plan` returns for a selected plan in place of a kernel.
struct _NonallocatingSelected
    plan::Plan
end

_selects(::Nothing, p::Plan) = false
_selects(selection::_NonallocatingSelection, p::Plan) = selection.select(p)::Bool

# The non-allocating kernel of a selected plan, prepared as
# `prepare_nonallocating(kernel, exemplars...)` prepares it from the ordinary
# kernel of `plan`, outside the bound pre-pass's exemplar context, which that
# call never sees.
function _prepare_selected_nonallocating(selection::_NonallocatingSelection, plan::Plan,
                                         @nospecialize(exemplars), @nospecialize(passes))
    task_local_storage(_PARTIAL_EXEMPLARS, nothing) do
        # Dispatched at run time: the MutatingFunctions extension replaces this
        # hook, which would otherwise drop every caller up to the binding entry
        # from the image.
        Base.inferencebarrier(_bound_prepare_nonallocating)(
            selection.vectorizations, plan, something(exemplars, ()); passes)
    end
end

# The MutatingFunctions extension supplies the method.
_bound_prepare_nonallocating(args...; kwargs...) =
    Base.inferencebarrier(prepare_nonallocating)(args...; kwargs...)

# `prepare` without the type-stability check, for a program RK runs once while
# it prepares another (the data-only prefix of a bound preparation): its values
# feed the checked program as bound data of their runtime types.
function _prepare_plan(p::Plan; passes = (), bound = (), on_error = nothing,
                       exemplars = nothing, _data_cache = nothing, _nonallocating = nothing,
                       _exemplar_types = nothing)
    body() = _prepare_plan_body(p; passes, bound, on_error, exemplars, _data_cache, _nonallocating,
                                _exemplar_types)
    # See `_CELL_INDEX_PROGRAMS`.
    planned() = isempty(passes) && on_error === nothing ? body() :
        task_local_storage(body, _CELL_INDEX_PROGRAMS, :plain)
    on_error === nothing ? planned() : task_local_storage(planned, _INLINE_SOURCES_OFF, true)
end

function _prepare_plan_body(p::Plan; passes = (), bound = (), on_error = nothing,
                            exemplars = nothing, _data_cache = nothing,
                            _nonallocating = nothing, _exemplar_types = nothing)
    p = _kernel_error_policy(_owned_inputs(p; bound = _bound_values(bound)), on_error)
    # The bound pre-pass uses the same exemplars to type the remaining HAVE ports.
    unbound = p
    p = _with_partial_exemplars(() -> _partial_apply(unbound, bound; _data_cache),
                                exemplars)
    exemplar_types = if exemplars === nothing
        _exemplar_types
    else
        exemplars isa Tuple || throw(ArgumentError(
            "prepare exemplars must be a tuple in positional HAVE order"))
        length(exemplars) == length(p.have) || throw(ArgumentError(
            "prepare received $(length(exemplars)) exemplars for " *
            "$(length(p.have)) remaining HAVE ports"))
        map(Tuple(p.have), exemplars) do port, value
            typeof(value) <: valtype(port) || throw(ArgumentError(
                "the exemplar for HAVE port `$(port.name)` has type " *
                "$(typeof(value)), which is not a $(valtype(port))"))
            typeof(value)
        end
    end
    lowered_plan = _branch_regions(_native_lowering_plan(p))
    record = _plan_exemplar_record(exemplars)
    # A caller selecting the non-allocating program takes it where the ordinary
    # program runs no plate as matrix products, which is decided before that
    # program is lowered (`_may_batch_plates`), or else by its lowering, which
    # alone places every batched plate's tiles; nothing later is needed.
    selected = _selects(_nonallocating, p)
    selected && !_sharing_cell_plans(() -> _with_plan_exemplars(
        () -> _may_batch_plates(lowered_plan, exemplar_types), record)) &&
        return _NonallocatingSelected(p)
    native_ast, constants, callables, recipes = _sharing_cell_plans() do
        _with_plan_exemplars(record) do
            _lower_with_ops(lowered_plan; exemplar_types, plate_programs = true)
        end
    end
    selected && !_reads_batch_tile(native_ast) && return _NonallocatingSelected(p)
    # A plan port typed on the exemplars is called with plans of that type.
    exemplar_types = _plan_typed_exemplars(exemplar_types, record)
    exact_signature = exemplar_types === nothing ? Nothing : Tuple{exemplar_types...}
    # The stable rewrites (`stable_rewrites.jl`) read the body while its plate
    # loops are still inline, so a cell's term can read the value a
    # transformation outside the plate was computed from.
    _simplify() && (native_ast = _store_gathered_cells(
        _stable_rewrites(native_ast, recipes; vectorize_cells = true)))
    _own_bound_return!(native_ast, recipes, lowered_plan)
    isempty(passes) || (native_ast = transform(native_ast, passes...))
    # Each top-level plate loop in a function of its own (`_PlateProgram`).
    native_ast = _extract_plate_programs(native_ast)
    # A literal kernel's compiled body carries `_LITERAL_BODY_MARK`; the body
    # it keeps (`code_expr`) does not.
    literal_boundary = !_simplify()
    # The callables the final body reads; a pass may read one the lowering's
    # body did not (`test_ad.jl`, a source transform over the scan metadata).
    callables = _native_table(native_ast, callables)
    _owns_array_regions(p) ||
        return _prepare(p, native_ast, constants, callables, recipes; exact_signature,
                        simplified = true, literal_boundary)

    native = compile(literal_boundary ? _literal_body(native_ast) : native_ast)
    _prepared_kernel(_ArrayFunction(native), constants, callables, Tuple(p.have),
        Tuple(p.want), p, native_ast, recipes; exact_signature)
end

function prepare(g::Graph; have = (), want = (), passes = (), bound = (), binding_cache = nothing,
                 on_error = nothing, exemplars = nothing, type_stability = nothing,
                 type_stability_level = nothing, unbound_names = nothing,
                 branch_arms = nothing, simplify = nothing, bound_statistics = nothing,
                 _data_cache = nothing, _nonallocating = nothing)
    # One type for every selection's width before the closure captures them.
    haves, wants, binding = _value_list(have), _value_list(want), _bound_list(bound)
    _with_unbound_names(unbound_names) do
    _with_branch_arms(branch_arms) do
    _with_settings(simplify, bound_statistics) do
        _with_type_stability(type_stability, type_stability_level) do
            _reuses_bound_preparation(binding, passes) &&
                return _graph_bound_preparation(g, haves, wants, passes, binding, on_error;
                    _data_cache = _binding_preparation(binding_cache, _data_cache, on_error),
                    exemplars, _nonallocating)
            p = plan(g; have = haves, want = wants)
            prepare(p; passes = passes, bound = binding, on_error = on_error, exemplars,
                binding_cache, _data_cache, _nonallocating)
        end
    end
    end
    end
end

"""
    prepare_nonallocating(p::Plan, exemplars...; passes=(), simplify=nothing, type_stability=nothing, type_stability_level=nothing, unbound_names=nothing) -> NonAllocatingKernel
    prepare_nonallocating(g::Graph, exemplars...; have, want, passes=(), simplify=nothing, type_stability=nothing, type_stability_level=nothing, unbound_names=nothing) -> NonAllocatingKernel

Optional MutatingFunctions-backed preparation interface. Install and load
`MutatingFunctions` alongside `ReactiveKernels` to activate the package
extension that supplies these methods (for a `Plan`, a `Graph`, an authored
`KernelSpec`, or an already-prepared `PreparedKernel`'s plan). The extension
lowers the same native program as [`prepare`](@ref): plate chains compose,
summed plates fold into running totals, scans stream into the plates they
feed. It then routes the program's remaining allocations to storage the kernel
keeps: each materialized authored plate or scan output fills a buffer kept
across calls, and every other operation with a destination-passing form goes
through `MutatingFunctions.apply!!` and a persistent per-step cache. User
`passes` run on the native program before this final transform.

`simplify` selects the stable rewrites as for [`prepare`](@ref), and they reach
the buffered steps. A `PreparedKernel` argument contributes its plan, not its
own setting: pass `simplify = false` here too to keep a literal program.

A step keeps a cache only when its result is fresh storage that a
destination-passing method fills: the decomposition's own steps below, or an
operation with a registered `apply!!` method for its concrete cache and
argument types. Every other operation is called directly, and its result is
never written into: a cached value may alias caller data (a field read, row
slices of a caller matrix), and `apply!!`'s generic fallback would copy the
next call's result into it.

Operations synthesized from captured `@kernel` source are decomposed into
destination-passing steps where the captured expression allows: lazy wrappers
and isbits-valued calls run inline, broadcast materializations, `vcat`, range
`getindex`, and `zeros`/`ones` reuse typed destination buffers, and every
other resolved call with a registered `apply!!` method (e.g. `mul!`-backed
`*`) becomes its own cache step. A solve with a triangular matrix over dense
storage (`L \\ z`, `transpose(L) \\ z`, `X / L`) fills its buffer without
copying or factoring the matrix. A call through a HAVE port whose static type
is a singleton function type (`f::typeof(g)`, or an exemplar or bound value
`g`) is the call `g(...)`, and takes the step that call takes; a call through
any other port, such as a closure with captures, runs as one operation. Source
shapes outside that grammar run as one operation.

A [`@traceable`](@ref) helper with loops and indexed stores gets a buffer for
each array it makes with `zeros`, `ones` or `copy`: one array or several
returned in a tuple, arrays made in a loop or a branch, and those of the
`@traceable` helpers it calls. Its statements, loops and branches run as
written, and a default argument that the call leaves out is computed as in the
call. A helper is called as written and allocates its arrays if it has keywords,
if it has a default argument and a declared result type, if its body does not
have the declared result type already, if a default left out is anything but a
number or an immutable value made of numbers, assigns a name or passes on a
quoted symbol, if it has a default argument and reads a variable of the `let` or
function that it is defined in, or if the types of the arguments
do not say which of its methods is called. In `g(x) + f(x)`, a helper `f` with
defaults also keeps its ordinary call if `g(x)` still has to run, so that
the default cannot run first. An array still read in the
next iteration, or passed to a function that may keep it, is allocated afresh. So is a returned array of another
operation that could write over an argument of the same element type, which may
be the previous result: `2 .* x` when the helper reads such an argument later,
and `A * x` with such an argument. In a loop such an array keeps its buffer, and
the helper returns a copy of it, if the result is an array or a tuple of arrays. A helper that stores into its own argument,
calls itself, or has a statement outside this grammar is called as written and
allocates its arrays. A vector that a loop makes with another length in every
pass, by a dotted call, a slice, a product, `zeros`, `copy` or a comprehension,
keeps the memory of the longest one, unless the helper returns or reshapes it.

Cache types and step selection are fixed at preparation from static types. A
HAVE port without a concrete declared type leaves everything computed from it
untyped. Pass `exemplars`, one value per positional HAVE port in `inputs`
order, to type the program from those values' types instead; the returned
kernel then accepts exactly those argument types (any other is an
`ArgumentError`). A declared array output of an authored plate
(`y::Vector{Float64} = plate(...)`) fixes the element type of its buffer, as
the native kernel's typed local does.

The first invocation populates the caches and may allocate. Later invocations
reuse them when the selected operations provide allocation-free `apply!!`
methods for the runtime argument and cache types. Operations without one
allocate their result as the ordinary kernel does, so allocation freedom is a
property of the complete lowered operation set rather than a planner
guarantee.

Every selected recipe must have exactly one output. A no-recipe plan returns
its input directly, and a directly called operation's result may alias an
input. Treat mutable results as borrowed values that may alias inputs or be
overwritten by the next call. Writing into a borrowed array or view can
change a value computed once from bound data, affecting every later call.
Use `copy(result)` for a writable array of numbers. A prepared instance
is neither reentrant nor thread-safe.

Preparation checks the non-allocating program as [`prepare`](@ref) checks its
own, with the same `type_stability` and `type_stability_level` keywords and
preferences: the types of the program's values and, at `:rk` and `:all`, its
code. That code reads values back from the kernel's caches, so it is checked
on its own even where the ordinary program passed. A kernel prepared with
`exemplars` is checked over their types, the only ones it accepts; without,
over the declared HAVE types. A `PreparedKernel` argument contributes its plan,
not its settings: the keywords here, or the enclosing setting, apply.
"""
function prepare_nonallocating(args...; kwargs...)
    Base.get_extension(@__MODULE__, :ReactiveKernelsMutatingFunctionsExt) === nothing || throw(ArgumentError(
        "prepare_nonallocating takes a kernel, a prepared kernel, a method, a Plan or a Graph (with have/want)" *
        (isempty(args) ? "" : string(", not a ", typeof(args[1]).name.name)) *
        ". A batched kernel reuses its output buffers as `vectorize(kernel; batched, reuse = true)`"))
    throw(ArgumentError(
        "prepare_nonallocating requires the optional MutatingFunctions extension; " *
        "install MutatingFunctions and load it with `using MutatingFunctions`. " *
        "With the extension loaded it accepts a Plan, a Graph (with have/want), " *
        "or a PreparedKernel"))
end

"Graph values in positional call order."
inputs(k::PreparedKernel) = k.inputs
inputs(k::NonAllocatingKernel) = k.inputs
inputs(p::Plan) = Tuple(p.have)
"Graph values in return order."
outputs(k::PreparedKernel) = k.outputs
outputs(k::NonAllocatingKernel) = k.outputs
outputs(p::Plan) = Tuple(p.want)

"""
    code_expr(spec_or_plan_or_kernel) -> Expr
    code_expr(kernel; cells = true) -> NamedTuple
    code_expr(scheduled_reader) -> NamedTuple

The generated Julia `Expr` before RGF compilation. A `KernelSpec` or `Graph`
is planned at its default boundary unless `have`/`want` are given. A `Plan`
is lowered to its generated expression; a prepared kernel returns the
expression its native code is compiled from. Useful for asserting that unused
operations are literally absent.
A scheduled reader returns the expressions for its shared prefix and chunk
worker as `(; prefix, worker)`, with `nothing` for an absent prefix.

`string(code_expr(x))` is Julia syntax, to read or highlight rather than to run:
an object the expression holds, such as an input check, is `\$(QuoteNode(…))`
around what `show` prints for it. An object of another package whose `show`
prints something else keeps the text from parsing.

A [`prepare_nonallocating`](@ref) kernel runs the cell of a plate whose cells
return arrays as a kernel of its own, with its own buffers, and its expression
calls that kernel. `cells = true` returns `(; program, cells)`: the kernel's own
expression and, per such plate in call order, the same pair for its cell. A
[`prepare`](@ref) kernel holds every cell in its own expression, so its `cells`
is empty.
"""
code_expr(p::Plan) = lower(p)
code_expr(k::PreparedKernel; cells::Bool = false) = _code_expr(k, cells)
code_expr(k::NonAllocatingKernel; cells::Bool = false) = _code_expr(k, cells)
function _code_expr(k, cells::Bool)
    program = _vector_tails(k.ast)
    cells ? (; program, cells = Any[_code_expr(cell, true) for cell in _cell_kernels(k)]) :
        program
end
# The kernels a non-allocating kernel's nested plates run for their cells, held
# in its slots. The extension that defines those slots adds their method.
_cell_kernels(::PreparedKernel) = ()
_cell_kernels(k::NonAllocatingKernel) = Iterators.filter(!isnothing,
    Iterators.map(_slot_cell_kernel, getfield(k, :caches)))
_slot_cell_kernel(slot) = nothing

# --- explanation -----------------------------------------------------------

_opname(op) = try
    n = nameof(op)
    startswith(string(n), "#") ? string(op) : string(n)
catch
    string(op)
end
_opname(::_AuthoredPlateOp) = "plate"
_opname(::_AuthoredScanOp) = "scan"
_opname(op::_TypeOperation) = _opname(_type_operation_type(op))
# Captured `@kernel` source is shown through its recipe's retained source
# (`_recipe_label`, display.jl); the operation object itself is only "source".
_opname(::_KernelSourceOp) = "source"

function _readable_callee(op)
    name = try
        nameof(op)
    catch
        nothing
    end
    name isa Symbol && !startswith(string(name), "#") ? name : :operation
end
_readable_callee(op::_TypeOperation) = _readable_callee(_type_operation_type(op))

# The position a literal table read names: `__callables__[k]` or
# `__constants__[k]`; `nothing` for any other expression.
_callable_slot(node) = _table_slot(node, _CALLABLES_ARG)
_constant_slot(node) = _table_slot(node, _CONSTANTS_ARG)
_cache_slot(node) = _table_slot(node, _CACHES_ARG)
function _table_slot(node, table::Symbol)
    node isa Expr && node.head === :ref && length(node.args) == 2 &&
        node.args[1] === table && node.args[2] isa Int || return nothing
    node.args[2]
end
# A statement that calls an operation (`(__callables__[k])(args...)`) or reads
# a constant (`__constants__[k]`): the recipe position it names, or `nothing`.
function _statement_slot(rhs)
    rhs isa Expr || return nothing
    rhs.head === :call && return _callable_slot(rhs.args[1])
    _constant_slot(rhs)
end
# The statement of recipe `r` at position `k` over `args`: a bound constant's
# value read from the constants table, else the operation's call.
_slot_call_expr(r::Recipe, k::Int, args) = r.op isa _BoundConstant ?
    Expr(:ref, _CONSTANTS_ARG, k) : Expr(:call, Expr(:ref, _CALLABLES_ARG, k), args...)
# The constant global binding of a raw operation, as the `GlobalRef` the body
# calls by name (`w = sin(z)`), or `nothing`: a singleton function, or the
# type behind `_TypeOperation`, bound `const` under its own name in its home
# module, so the call names exactly what runs and the callables table need not
# hold it. One instance for every operation type.
Base.@nospecializeinfer function _const_call_ref(@nospecialize(op))
    op isa _TypeOperation && return _const_type_ref(_type_operation_type(op))
    op isa Function || return nothing
    T = typeof(op)
    T isa DataType && Base.issingletontype(T) || return nothing
    # `nameof` of the function value is its name (`:sin`); of its type, the
    # type's (`Symbol("#sin")`).
    home, name = parentmodule(T), _nameof(op)
    (isdefined(home, name) && isconst(home, name) && getglobal(home, name) === op) ||
        return nothing
    _canonical_global(GlobalRef(home, name))
end
Base.@nospecializeinfer function _const_type_ref(@nospecialize(T))
    base = T isa UnionAll ? Base.unwrap_unionall(T) : T
    base isa DataType || return nothing
    home, name = base.name.module, base.name.name
    (isdefined(home, name) && isconst(home, name) && getglobal(home, name) === T) ||
        return nothing
    _canonical_global(GlobalRef(home, name))
end
# The type expression of recipe `r`'s value at position `k` over its inputs'
# type expressions: the constant's type, else `_promote_op` of the operation.
_slot_type_expr(r::Recipe, k::Int, input_types) = r.op isa _BoundConstant ?
    Expr(:call, GlobalRef(Base, :typeof), Expr(:ref, _CONSTANTS_ARG, k)) :
    Expr(:call, GlobalRef(@__MODULE__, :_promote_op), Expr(:ref, _CALLABLES_ARG, k),
         input_types...)

# --- display-only value inlining ---------------------------------------------------
#
# This internal source-aware recipe view shows a recipe's source with each authored name it reads in
# place of the program variable that holds it, as a human writes an inlined
# call: `exp(unconstrained[2])`, not `let u = unconstrained[2]; exp(u) end`. A
# name, literal or once-read value takes the name's place. A computed value
# read more than once, a name read inside a function, loop, comprehension or
# macro body, and anything a substitution could capture (a name the source
# itself binds) stay `let` bindings. Display only: `code_expr` keeps the ports.
_readable_literal(x) = x isa Union{Number,AbstractString,Char,Nothing,QuoteNode}

const _READABLE_SCOPE_HEADS = (:->, :function, :for, :while, :generator,
    :comprehension, :typed_comprehension, :macrocall, :struct, :module)

_readable_let_bindings(header) =
    header isa Expr && header.head === :block ? header.args : Any[header]

_readable_symbols!(names, x::Symbol) = push!(names, x)
_readable_symbols!(names, x) = names
function _readable_symbols!(names, ex::Expr)
    ex.head in (:quote, :inert) && return names
    foreach(arg -> _readable_symbols!(names, arg), ex.args)
    names
end

# Every name `ex` binds where a substitution can reach: assignment, `let` and
# `local` targets, function parameters, loop and generator variables. A
# do-block's body is never substituted into, so its parameters and locals bind
# nothing a substitution could be captured by.
function _readable_bound_names!(names, ex)
    ex isa Expr || return names
    ex.head in (:quote, :inert) && return names
    ex.head === :do && length(ex.args) == 2 &&
        return _readable_bound_names!(names, ex.args[1])
    if ex.head === :kw
        return _readable_bound_names!(names, ex.args[end])
    elseif ex.head in (:(=), :->, :function) && !isempty(ex.args)
        _readable_symbols!(names, ex.args[1])
    elseif ex.head in (:local, :global)
        _readable_symbols!(names, ex)
    elseif ex.head === :let
        for binding in _readable_let_bindings(ex.args[1])
            binding isa Symbol && push!(names, binding)
        end
    end
    foreach(arg -> _readable_bound_names!(names, arg), ex.args)
    names
end

# The number of free reads of `name` in `ex`, or `nothing` when one sits in a
# scope this display rewrite does not analyze. An assignment target, keyword
# or named-field label is not a read; a do-block's call arguments are, and
# its body reads `name` only when no parameter of the block shadows it.
function _readable_free_uses(ex, name::Symbol)
    ex === name && return 1
    ex isa Expr || return 0
    ex.head in (:quote, :inert) && return 0
    if ex.head in _READABLE_SCOPE_HEADS
        return _readable_mentions(ex, name) ? nothing : 0
    elseif ex.head === :do && length(ex.args) == 2
        block = ex.args[2]
        shadowed = block isa Expr && block.head === :-> && !isempty(block.args) &&
            name in _readable_symbols!(Set{Symbol}(), block.args[1])
        !shadowed && _readable_mentions(block, name) && return nothing
        return _readable_free_uses(ex.args[1], name)
    end
    args = ex.head in (:(=), :kw) && length(ex.args) == 2 ? ex.args[2:2] : ex.args
    uses = 0
    for arg in args
        n = _readable_free_uses(arg, name)
        n === nothing && return nothing
        uses += n
    end
    uses
end

_readable_mentions(ex, name::Symbol) =
    ex === name || ex isa Expr && any(arg -> _readable_mentions(arg, name), ex.args)

# Simultaneous substitution of the free names in `subst`, at the positions
# `_readable_free_uses` counts.
function _readable_substitute(ex, subst::AbstractDict)
    ex isa Symbol && return get(subst, ex, ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    ex.head in _READABLE_SCOPE_HEADS && return ex
    ex.head === :do && length(ex.args) == 2 &&
        return Expr(:do, _readable_substitute(ex.args[1], subst), ex.args[2])
    ex.head in (:(=), :kw) && length(ex.args) == 2 &&
        return Expr(ex.head, ex.args[1], _readable_substitute(ex.args[2], subst))
    Expr(ex.head, Any[_readable_substitute(arg, subst) for arg in ex.args]...)
end

# Whether `value` is the program variable codegen made of the authored `name`
# to avoid a collision (`_varnames`: `name_<position>` or `name_<position>_<k>`). Such a
# name stays an explicit binding, so the authored spelling remains visible.
_readable_collision_rename(name::Symbol, value) =
    value isa Symbol &&
    occursin(Regex("^\\Q" * String(name) * "\\E_\\d+(_\\d+)?\$"), String(value))

# `ex` with as many of the `name => value` pairs substituted as is safe, and
# the pairs that stay bindings, in their given order.
function _readable_inline_values(ex, pairs)
    bound = _readable_bound_names!(Set{Symbol}(), ex)
    inline = falses(length(pairs))
    for (index, (name, value)) in enumerate(pairs)
        name in bound && continue
        _readable_collision_rename(name, value) && continue
        uses = _readable_free_uses(ex, name)
        inline[index] = uses !== nothing &&
            (uses <= 1 || value isa Symbol || _readable_literal(value))
    end
    # A substituted value must not read a name the source binds or a name that
    # stays a binding: it would then read that binding instead.
    changed = true
    while changed
        changed = false
        blocked = copy(bound)
        for (index, (name, _)) in enumerate(pairs)
            inline[index] || push!(blocked, name)
        end
        for (index, (_, value)) in enumerate(pairs)
            inline[index] || continue
            isdisjoint(_readable_symbols!(Set{Symbol}(), value), blocked) && continue
            inline[index] = false
            changed = true
        end
    end
    subst = Dict{Symbol,Any}(pairs[index] for index in eachindex(pairs) if inline[index])
    (isempty(subst) ? ex : _readable_substitute(ex, subst)), pairs[.!inline]
end

# The names a recipe's authored source reads its inputs by. They are its input
# values' names except where the graph renamed those values: a bound child
# endpoint scoped under its owner port (`standard.z`), or a composed child's
# value scoped under the caller's result (`lp.scale`), keeps its source, which
# still reads `z` or `scale`. The operation keeps the authored names as the
# parameters of its source closure, or as the arguments of an exact bare call.
# Any other operation (a plate, a scan) reads a scoped input by the part of its
# name after a scope prefix that its source spells.
function _recipe_source_names(recipe::Recipe)::Vector{Symbol}
    spelled = Set{Symbol}()
    _source_symbols!(spelled, recipe.source)
    names = _source_parameter_names(recipe.op, recipe.source, length(recipe.inputs))
    names === nothing ||
        return _spelled_parameter_names(names, spelled, recipe.inputs)::Vector{Symbol}
    Symbol[_unscoped_source_name(value.name, spelled) for value in recipe.inputs]
end
# Julia's lowering reports a gensym parameter (`##endpoint_value#7`) without
# its leading `##` (`endpoint_value#7`), while the source still spells the
# gensym; an unmapped name would leave that gensym in the display.
function _spelled_parameter_name(name::Symbol, spelled)
    name in spelled && return name
    gensym_name = Symbol("##", name)
    gensym_name in spelled && return gensym_name
    # A companion spells a gensym parameter canonically (`##name#k`,
    # `_canonical_locals`) while the source spells it with its own number;
    # the source's one gensym of that base is the parameter.
    base = _gensym_base(name)
    base === nothing && return name
    matches = Symbol[s for s in spelled if _parameter_base_matches(s, base)]
    length(matches) == 1 ? only(matches) : name
end
# `_canonical_locals` adds a counter to an unnumbered `##name` too. A
# plain `name` in the same source is a distinct binding. It drops every
# counter of a name derived from a generated one, not only a last one: a
# prepared part `##terms#371_data1` becomes `##terms_data1#2`.
_parameter_base_matches(s::Symbol, base) =
    s === Symbol("##", base) || _gensym_base(s) == base ||
    _lowering_gensym(s) && lstrip(replace(String(s), r"#\d+" => ""), '#') == base

# The same for the parameters of a source over `inputs` (the recipe's values,
# one per parameter in order). A companion spells several parameters of one
# gensym base canonically (two lifted cell invariants, `##cell_invariant#2`
# and `##cell_invariant#3`) where the source spells as many of that base
# (`##cell_invariant#231`, `##cell_invariant#232`); such a parameter is the
# input at its position when the source spells that input's name. The inputs
# tuple is read without specializing: its type names the recipe's port
# selection, which preparation may not compile per port count.
Base.@nospecializeinfer function _spelled_parameter_names(names, spelled,
                                                          @nospecialize(inputs))
    result = Symbol[_spelled_parameter_name(name, spelled) for name in names]
    length(inputs) == length(names) || return result
    for (index, name) in enumerate(names)
        # A canonical counter may coincide with another input's actual
        # counter. In that case the positional spelling still wins.
        input = inputs[index].name
        input !== name && _symbol_in(input, spelled) || continue
        base = _gensym_base(name)
        base === nothing && continue
        _parameter_base_matches(input, base) && (result[index] = input)
    end
    result
end
_gensym_base(name::Symbol) =
    (m = match(r"^#*(.+)#\d+$", String(name))) === nothing ? nothing : m.captures[1]
_source_symbols!(names, x::Symbol) = push!(names, x)
_source_symbols!(names, x) = names
function _source_symbols!(names, ex::Expr)
    ex.head in (:quote, :inert) && return names
    foreach(arg -> _source_symbols!(names, arg), ex.args)
    names
end
function _unscoped_source_name(name::Symbol, spelled)
    name in spelled && return name
    text = String(name)
    for index in findall(==('.'), text)
        suffix = Symbol(text[(index + 1):end])
        suffix in spelled && return suffix
    end
    name
end
# One instance for every operation type, reading fields with the `getfield`
# builtin: a program lowers thousands of distinct operation types through
# these readers, and the atlas `problem` stage compiled 1150 instances of
# `_source_parameter_names` and 1045 of `_kernel_endpoint_source_module`.
Base.@nospecializeinfer function _source_parameter_names(
        @nospecialize(op::_KernelSourceOp), @nospecialize(source), n)
    # A branch preparation rebuilt names its arguments itself.
    f = getfield(op, :f)
    names = _branch_call_names(f)
    names === nothing || return length(names) == n ? names : nothing
    record = _source_record(f)
    record === nothing ? _closure_parameter_names(f, n) : _source_params(record, n)
end
# The source record behind branch and reduction metadata is its whole call's.
Base.@nospecializeinfer _source_record(@nospecialize(branch::_KernelBranch)) =
    _source_record(getfield(branch, :call))
Base.@nospecializeinfer _source_record(@nospecialize(reduction::_KernelReduction)) =
    _source_record(getfield(reduction, :call))
Base.@nospecializeinfer _source_parameter_names(@nospecialize(op::Function), source::Expr, n) =
    source.head === :call && length(source.args) == n + 1 &&
        all(arg -> arg isa Symbol, source.args[2:end]) ?
        Symbol[source.args[2:end]...] : nothing
Base.@nospecializeinfer _source_parameter_names(@nospecialize(op), @nospecialize(source), n) = nothing
Base.@nospecializeinfer function _closure_parameter_names(@nospecialize(f), n)
    f isa Function || return nothing
    candidates = methods(f)
    length(candidates) == 1 || return nothing
    method = only(candidates)
    method.isva && return nothing
    names = Base.method_argnames(method)[2:end]
    length(names) == n ? names : nothing
end

function _recipe_line(r::Recipe)
    ins = join([string(v.name) for v in r.inputs], ", ")
    outs = length(r.outputs) == 1 ? string(r.outputs[1].name) :
           "(" * join([string(v.name) for v in r.outputs], ", ") * ")"
    # Synthesized tuple unpacks read as field access, not as accessor calls.
    if length(r.inputs) == 1
        suffix = _unpack_access_suffix(r.op)
        suffix !== nothing && return "$outs = $(only(r.inputs).name)$suffix"
    end
    r.op isa _KernelSourceOp && _has_source(r) && return "$outs = $(_recipe_label(r))"
    "$outs = $(_opname(r.op))($ins)"
end

# A recipe for a message about the author's statement. The compiler names a
# computed argument itself (`##kernel_argument#45`), which the source does not show.
function _authored_recipe_line(r::Recipe)
    line = _recipe_line(r)
    name = string(first(r.outputs).name)
    startswith(name, "##") && (line = chopprefix(line, name * " = "))
    _authored_names(line)
end
# Code as text, with the author's part of each name that the compiler numbered:
# `var"##total#45"` and `var"#i#4"` read `total` and `i`.
_authored_names(text) = replace(text, r"var\"#+([^#\"]+)#\d+\"" => s"\1", r"##+([^#\s]+)#\d+" => s"\1")

"""
    explain(p::Plan) -> String

Human-readable account of the plan: the have/want boundary, the selected
recipes with costs, the total cost, and the backward-reachable alternatives
that were not selected (gist §16). An alternative marked `not searched` is one the
planner ruled out before it compared costs, because it can never be better than
another recipe for the same value.
"""
function explain(p::Plan)
    io = IOBuffer()
    println(io, "Have:")
    println(io, "  ", isempty(p.have) ? "(none)" : join([string(v.name) for v in p.have], ", "))
    println(io, "Want:")
    println(io, "  ", join([string(v.name) for v in p.want], ", "))
    println(io, "Selected recipes:")
    if isempty(p.recipes)
        println(io, "  (none — all wanted values are already in HAVE)")
    else
        lines = [_recipe_line(r) for r in p.recipes]
        w = maximum(length, lines)
        for (r, l) in zip(p.recipes, lines)
            println(io, "  ", rpad(l, w + 2), "cost ", r.cost)
        end
    end
    unused, unsearched = _plan_alternatives(p)
    if !isempty(unused)
        println(io, "Alternatives not selected:")
        for r in unused
            println(io, "  ", _recipe_line(r), "  (cost ", r.cost,
                    r.id in unsearched ? ", not searched)" : ")")
        end
    end
    print(io, "Total graph cost: ", p.cost)
    String(take!(io))
end

Base.show(io::IO, p::Plan) = print(io, explain(p))
function Base.show(io::IO, k::PreparedKernel)
    print(io, "PreparedKernel(")
    _show_boundary(io, (v.name for v in k.inputs), (v.name for v in k.outputs))
    print(io, ")")
end

function Base.show(io::IO, k::NonAllocatingKernel)
    print(io, "NonAllocatingKernel(")
    _show_boundary(io, (v.name for v in k.inputs), (v.name for v in k.outputs))
    print(io, ")")
end
