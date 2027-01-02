# Destination-passing decomposition for the optional non-allocating
# preparation (`prepare_nonallocating`).
#
# The previous non-allocating rewrite routed EVERY selected recipe through one
# opaque per-recipe cache cell. A recipe operation synthesized from captured
# `@kernel` source (`_KernelSourceOp`, form `:fused`) is an anonymous
# function, so the in-place layer has no mutating counterpart for it and every
# call took the allocating fallback — a fused `W * transpose(X) .+ b` or
# `vcat(zeros(1, n), m)` reallocated its full result on each invocation, and a
# fused lazy wrapper such as `reshape(view(u, r), a, b)` was worse than the
# ordinary prepared kernel because storing it into the declared typed slot
# forced a full `convert` copy per call.
#
# This file decomposes such fused sources into primitive steps at preparation
# time, so the `cache_apply` layer sees operations buffers can actually be
# reused for:
#
# - identity-preserving wrappers (`view`, `reshape`, `transpose`, `eachcol`,
#   postfix `'`/`.'`, ranges, scalar arithmetic, …) and isbits-valued calls
#   are emitted inline — they never owned a buffer worth caching;
# - broadcast materializations (dotted calls, and array `getindex` with
#   range/vector indices via `view`) become `_MaterializeStep` destination
#   steps; the unary minus of an array operand joins the broadcast lazily;
# - `vcat` and `hcat` become `_ConcatenateStep`, with vector literals of
#   numbers (`vcat([a], [b], v)`) concatenated as their elements, and
#   `zeros`/`ones` become `_FillConstructorStep`; `sum`/`prod`/`minimum`/
#   `maximum`/`any`/`all` with a preparation-constant `dims` keyword become
#   `_RowReduceStep`, `argmin`/`argmax`/`findmin`/`findmax` with one become
#   `_RowPositionStep`, and `cumsum`/`cumprod` with one `_AccumulateStep`;
# - `end` and `begin` in an index read the indexed array's `lastindex` and
#   `firstindex` along that axis, as Julia lowers them, and a tuple `(a, b)`
#   holds its decomposed values;
# - every other resolved call stays a generic per-step cache operation, so
#   registered in-place coverage (e.g. `mul!`-backed `*`) applies per step.
#
# Soundness: the fused operation's callable is a module-anonymous function
# with no captured fields, so its free symbols resolve in
# the native source closure's defining module. Decomposition resolves every
# free symbol against that module, requires the binding to be `const`, and emits
# `GlobalRef`s to those exact bindings — never name-based guesses. Module-qualified callees
# (`Pkg.f`) resolve through the same rule, requiring every path segment to be
# a `const` module binding. A call through a port resolves only when the
# port's static type is a singleton function type, which names the one
# function it can hold (`_nonalloc_port_function`). Any source shape outside
# the grammar (keyword calls other than constant-`dims` reductions, a
# non-`const` global, a call through any other port — including `dims` read
# from a port) falls back to the
# previous whole-recipe cache step, so decomposition never widens behavior;
# it only exposes the same computation at a granularity the in-place layer
# can reuse.

# --- destination step operations -------------------------------------------
# Core-owned; CALLING one is the exact allocating semantics, so a hand-written
# or absent in-place layer stays correct. The MutatingFunctions extension adds
# buffer-reusing `apply!!` methods for them.

"Materialize a lazily-built broadcast; in-place layers may reuse a destination."
struct _MaterializeStep end
@inline (::_MaterializeStep)(bc) = _vector_fresh(bc)

# A broadcast that calls a vector softplus (`_vector_softplus_twins`) or
# reads a range gather can read each array at the destination's own index
# when none of the operands are extruded. The vector softplus relies on
# vectorization of its broadcast loop (`_vector_safe_broadcast`).
# Base's loop chooses each operand's index cell by cell
# (`Base.Broadcast.Extruded`), and over a view, a nonallocating
# program's parameter, it stays scalar code: the vector softplus over a
# 1000-element view took 18 ns a cell there and 2.4 ns here, over the vector
# itself 3.1 ns there (Julia 1.13.1, znver5; todo 1l11ff9). In a nested
# plate, differentiating Base's unalias call on two range gathers cost
# 32 bytes per gather even for disjoint storage (Julia 1.10.12). The
# direct loop checks disjointness and reads the gathers in place. Each cell
# makes the calls Base's loop makes, on the same elements, in the same
# order. Base's loop first copies an operand that may share memory with the
# destination, so such an operand keeps it, except the destination itself,
# which each cell reads where it writes.
_direct_broadcast(dest, bc::Base.Broadcast.Broadcasted) =
    _prefer_direct(bc) && _direct_operands(dest, axes(dest), bc.args)
@inline _prefer_direct(x::Base.Broadcast.Broadcasted) =
    _prefer_direct_function(x.f) || _prefer_direct_args(x.args)
@inline _prefer_direct(x) = false
@inline _prefer_direct_function(f) = _vector_softplus_source(f) !== f
@inline _prefer_direct_args(::Tuple{}) = false
@inline _prefer_direct_args(args::Tuple) =
    _prefer_direct(first(args)) || _prefer_direct_args(Base.tail(args))
@inline _direct_operands(dest, ax, ::Tuple{}) = true
@inline _direct_operands(dest, ax, args::Tuple) =
    _direct_operand(dest, ax, first(args)) && _direct_operands(dest, ax, Base.tail(args))
@inline _direct_operand(dest, ax, ::Union{Number,Ref}) = true
@inline _direct_operand(dest, ax, ::AbstractArray{<:Any,0}) = true
@inline _direct_operand(dest, ax, x::AbstractArray) =
    axes(x) == ax && (x === dest || !_shares_storage(dest, x))
@inline _direct_operand(dest, ax, x::Base.Broadcast.Broadcasted) =
    _direct_operands(dest, ax, x.args)
@inline _direct_operand(dest, ax, x) = false

# A vector read as a matrix (`_matrix_reader`). Base's loop goes over a matrix
# column by column, so over one row it starts again at every entry, and this
# reader turns each pair of indices back into a place in the vector: a value of
# `permutedims(v) .+ t` over 999 entries took 1.5 times as long as with an array
# header. Where every operand has the destination's axes, the entries are read in
# the same order by their place alone, in one vector loop.
const _VectorAsMatrix = Base.ReshapedArray{<:Base.IEEEFloat,2,<:Vector,Tuple{}}
@inline _prefer_direct(::_VectorAsMatrix) = true
@inline _direct_indices(dest, bc) = _reads_vector_as_matrix(bc) && _reads_by_place(dest) &&
    _reads_by_place(bc) ? eachindex(IndexLinear(), dest) : eachindex(bc)
@inline _reads_vector_as_matrix(::_VectorAsMatrix) = true
@inline _reads_vector_as_matrix(x::Base.Broadcast.Broadcasted) = _reads_vector_as_matrix(x.args)
@inline _reads_vector_as_matrix(args::Tuple) =
    _reads_vector_as_matrix(first(args)) || _reads_vector_as_matrix(Base.tail(args))
@inline _reads_vector_as_matrix(x) = false
@inline _reads_vector_as_matrix(::Tuple{}) = false
@inline _reads_by_place(x::Base.Broadcast.Broadcasted) = _reads_by_place(x.args)
@inline _reads_by_place(args::Tuple) = _reads_by_place(first(args)) && _reads_by_place(Base.tail(args))
@inline _reads_by_place(::Tuple{}) = true
@inline _reads_by_place(x::AbstractArray) = IndexStyle(x) === IndexLinear()
@inline _reads_by_place(x) = true

# A cell's calls with its scalar operands read once, before the loop, as Base
# reads a `Ref` or a zero-dimensional array whatever the index.
struct _DirectCall{F,A<:Tuple}
    f::F
    args::A
end
struct _DirectScalar{T}
    value::T
end
# Base's `map` over a tuple of 32 or more operands goes through a
# `Vector{Any}`; `_native_broadcast_map` keeps their types (snag
# `rk-ad-broadcast-10677923`: a 32-operand mean refused at
# `type_stability = :error`).
@inline _direct_hoist(x::Base.Broadcast.Broadcasted) =
    _DirectCall(x.f, _native_broadcast_map(_direct_hoist, x.args))
@inline _direct_hoist(x::Union{Ref,AbstractArray{<:Any,0}}) = _DirectScalar(x[])
@inline _direct_hoist(::Ref{Type{T}}) where {T} = _DirectScalar{Type{T}}(T)
@inline _direct_hoist(x) = x
Base.@propagate_inbounds _direct_at(x::_DirectCall, I) = x.f(_direct_args(x.args, I)...)
Base.@propagate_inbounds _direct_args(::Tuple{}, I) = ()
Base.@propagate_inbounds _direct_args(args::Tuple, I) =
    (_direct_at(first(args), I), _direct_args(Base.tail(args), I)...)
Base.@propagate_inbounds _direct_at(x::AbstractArray, I) = x[I]
@inline _direct_at(x::_DirectScalar, I) = x.value
@inline _direct_at(x::Number, I) = x

# `dest .= bc` for an instantiated `bc` with `dest`'s axes that
# `_direct_broadcast` accepts. Out of line: inlined into a nonallocating
# program's body, the vector softplus's loop over a 12-element view stayed
# scalar code (a toy Binomial-logit density took 246 ns there, 138 ns with
# this barrier, before folding).
@noinline function _materialize_direct!(dest, bc::Base.Broadcast.Broadcasted)
    cell, indices = _direct_hoist(bc), _direct_indices(dest, bc)
    _VECTOR_FOLDS[] == 1 ? _direct_fill_folded!(dest, cell, indices) :
        _direct_fill!(dest, cell, indices)
end
@inline function _direct_fill!(dest, cell, indices)
    @inbounds @simd for I in indices
        dest[I] = _direct_at(cell, I)
    end
    dest
end
# Ask LLVM to mask the last vector's inactive lanes, including their stores.
# Used for a broadcast and for the final step of a generated plate reverse.
_folded_loopinfo() = Expr(:loopinfo, Symbol("julia.simdloop"),
                          (Symbol("llvm.loop.vectorize.predicate.enable"), true))

# Over one axis, where this process's compiler folds the loop's last cells
# into one masked vector step (LLVM's tail folding; `_vector_folds`), not one
# cell at a time. The vector softplus costs about twice Base's softplus a
# cell when run alone, so a short loop lost to the scalar one: over a
# 12-element view, 61 ns folded against 112 ns unfolded and 89 ns for Base's
# `log1pexp`, and 2.5 us either way over 1000 cells (Julia 1.13.1, znver5).
# With AVX2 (znver3) the folded loop stays scalar code, at 217 ns against
# 65 ns unfolded (todo 1l11ff9).
@eval @inline function _direct_fill_folded!(dest, cell, indices::AbstractUnitRange)
    @inbounds for i in indices
        dest[i] = _direct_at(cell, i)
        $(_folded_loopinfo())
    end
    dest
end
@inline _direct_fill_folded!(dest, cell, indices) = _direct_fill!(dest, cell, indices)

# A function or `Val` operand of a broadcast, held as Base's `broadcastable`
# holds one (`Ref(^)`, `Ref(Val(2))`), but immutable. Base's `Ref` is a mutable
# cell, and the step program passes the `Broadcasted` it builds to the step
# that fills a buffer, so the cells escape: `x .^ 2`, lowered to
# `broadcasted(literal_pow, ^, x, Val(2))`, allocated two 8 B cells on every
# evaluation. A zero-dimensional array broadcasts exactly as `Ref` does (both
# are `DefaultArrayStyle{0}`), so the result and its type are unchanged.
struct _BroadcastConstant{T} <: AbstractArray{T,0}
    value::T
end
Base.size(::_BroadcastConstant) = ()
Base.IndexStyle(::Type{<:_BroadcastConstant}) = IndexLinear()
@inline Base.getindex(c::_BroadcastConstant) = c.value
@inline Base.getindex(c::_BroadcastConstant, ::Int) = c.value

# Wrap each operand of a `broadcasted` call in `ex` (Base's, or
# `_native_broadcasted`, which forwards to it) that names a function, or is the
# `Val` of a literal power, in a `_BroadcastConstant`. The stable rewrites make
# `_rk_pow_of(exp, x, Val(-2))` of such a power of `exp(x)`. Any other `Val` is the
# author's own operand, which a `broadcasted` method of theirs may dispatch on and a
# `Diagonal` reads to keep its type. Run once the step program is final:
# the stable rewrites match `literal_pow(^, x, Val(k))` as the source spells
# it, and the static types read before then are those of the source.
function _nonalloc_broadcast_constants(ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    args = Any[_nonalloc_broadcast_constants(a) for a in ex.args]
    if ex.head === :call && !isempty(args) && args[1] isa GlobalRef &&
       isdefined(args[1].mod, args[1].name) &&
       _identical_in(getglobal(args[1].mod, args[1].name), (Base.Broadcast.broadcasted, _native_broadcasted))
        power = length(args) > 1 &&
            args[2] in (GlobalRef(Base, :literal_pow), GlobalRef(@__MODULE__, :_rk_pow_of))
        for i in 3:length(args)
            (power || args[i] isa GlobalRef) && _nonalloc_constant_operand(args[i]) || continue
            args[i] = Expr(:call, GlobalRef(@__MODULE__, :_BroadcastConstant), args[i])
        end
    end
    Expr(ex.head, args...)
end
function _nonalloc_constant_operand(arg)
    if arg isa GlobalRef
        isdefined(arg.mod, arg.name) && isconst(arg.mod, arg.name) || return false
        v = getglobal(arg.mod, arg.name)
        return v isa Function && Base.issingletontype(typeof(v))
    end
    Meta.isexpr(arg, :call, 2) && arg.args[1] == GlobalRef(Base, :Val) &&
        arg.args[2] isa Int
end

# The type of `Val` of a literal, the integer of `Val(2)` or the quoted symbol of
# `Val(:fused)`, or `nothing` for any other argument. Inferred from the type of
# its argument, `Val(2)` would be a `Val` of any value.
_literal_val_type(literal) = literal isa Integer && isbits(literal) ? Val{literal} :
    literal isa QuoteNode && literal.value isa Symbol ? Val{literal.value} : nothing
# The literal of `Val(2)` or `Val{2}()` as source of the module `mod` spells it, or
# `nothing` for any other expression. A name in `bindings` hides the module's.
function _val_literal(mod, ex, bindings)
    callee, literal = if Meta.isexpr(ex, :call, 2)
        ex.args
    elseif Meta.isexpr(ex, :call, 1) && Meta.isexpr(ex.args[1], :curly, 2)
        ex.args[1].args
    else
        return nothing
    end
    _literal_val_type(literal) === nothing && return nothing
    resolved = _update_callee(mod, callee, bindings)
    resolved !== nothing && first(resolved) === Val ? literal : nothing
end

"Concatenate arrays; in-place layers may copy segments into a destination."
struct _ConcatenateStep{F}
    f::F
end
@inline (op::_ConcatenateStep)(args::Vararg{Any,N}) where {N} = _operands_call(op.f, args)

"""
Matrix product with a guarded destination. The in-place layer's raw `*`
coverage follows `mul!`'s pre-sized convention (the cache must already have
the result shape), so a batch-size change between calls would hand `mul!` a
stale destination; this step owns the shape/eltype guard and reseeds instead.
"""
struct _MatMulStep end
# The product the native body computes (`_native_mul`): Base's, or its own loop
# for an operand BLAS cannot take.
@inline (::_MatMulStep)(A, B) = _native_mul(A, B)

# Give the extension an RK-owned callable on which to register the
# destination method for LinearAlgebra's unpivoted factorization.
struct _CholeskyStep end
@inline (::_CholeskyStep)(A) = LinearAlgebra.cholesky(A)
const _StridedSelfAdjoint = Union{
    LinearAlgebra.Symmetric{<:Union{Float32,Float64},<:StridedMatrix},
    LinearAlgebra.Hermitian{<:LinearAlgebra.BlasFloat,<:StridedMatrix}}
_nonalloc_destination_op(f, types) = f
function _nonalloc_destination_op(f::typeof(LinearAlgebra.cholesky), types)
    length(types) == 1 && only(types) isa Type &&
        only(types) <: _StridedSelfAdjoint &&
        return _CholeskyStep()
    f
end

"""
A solve, `A \\ b` or `X / A`, with a guarded destination. The in-place layer's
raw `\\` and `/` need a cache that already has the result's shape, and factor
every matrix with `lu`. This step returns the ordinary result when the cache
does not fit, and solves with a triangular matrix in the cache, with no
factorization or copy of the matrix.
"""
struct _SolveStep{F}
    f::F
end
@inline (op::_SolveStep)(A, B) = op.f(A, B)

# The solves LinearAlgebra computes in their result's own storage: a
# triangular matrix over strided storage (`transpose(L)` of a lower one is an
# upper one over a transpose), and a strided right-hand side.
const _StridedStorage{T} = Union{StridedMatrix{T},
    LinearAlgebra.AdjOrTrans{T,<:StridedMatrix{T}}}
const _StridedTriangular{T<:LinearAlgebra.BlasFloat} = Union{
    LinearAlgebra.LowerTriangular{T,<:_StridedStorage{T}},
    LinearAlgebra.UnitLowerTriangular{T,<:_StridedStorage{T}},
    LinearAlgebra.UpperTriangular{T,<:_StridedStorage{T}},
    LinearAlgebra.UnitUpperTriangular{T,<:_StridedStorage{T}}}
const _StridedRightHandSide{T<:LinearAlgebra.BlasFloat} =
    Union{StridedVector{T},_StridedStorage{T}}

_triangular_solve(::typeof(\), A, B) = A <: _StridedTriangular && B <: _StridedRightHandSide
_triangular_solve(::typeof(/), B, A) =
    A <: _StridedTriangular && B <: _StridedStorage{<:LinearAlgebra.BlasFloat}

const _SolveOperand = Union{AbstractVecOrMat,LinearAlgebra.Factorization}
function _nonalloc_destination_op(f::Union{typeof(\),typeof(/)}, types)
    length(types) == 2 && all(t -> t isa Type && t <: _SolveOperand, types) || return f
    _SolveStep(f)
end

# LinearAlgebra computes a dense row product by wrapping a matrix-vector
# product. The wrapper borrows its parent vector's storage. The product is the
# native body's (`_native_mul`), Base's value without `gemv!` (core.jl).
const _StridedBlasRow{T<:LinearAlgebra.BlasFloat} =
    LinearAlgebra.AdjOrTrans{T,<:StridedVector{T}}
@inline _row_product_parent(row, A) = parent(_native_mul(row, A))

function _row_product_wrapper(f, types)
    (f === (*) || f === _native_mul) && length(types) == 2 || return nothing
    row, matrix = types
    row isa Type && isconcretetype(row) && row <: _StridedBlasRow &&
        matrix isa Type && matrix <: StridedMatrix{eltype(row)} || return nothing
    GlobalRef(Base, row <: LinearAlgebra.Transpose ? :transpose : :adjoint)
end

"Array constructor with a known fill value (`zeros`/`ones`)."
struct _FillConstructorStep{F,T}
    f::F
end
_FillConstructorStep(f::F, ::Type{T}) where {F,T} = _FillConstructorStep{F,T}(f)

"""
Row/column reduction with a preparation-constant `dims` keyword
(`sum`/`prod`/`minimum`/`maximum`). The callable is the exact allocating
semantics (`f(A; dims = ...)`); the MutatingFunctions extension reuses the
destination through Base's `reducedim!` family, which runs the same
per-lane `mapreducedim` pass as the allocating twin. `map` is the function a
mapped reduction, `sum(abs2, A; dims = 2)`, calls on each entry.
"""
struct _RowReduceStep{F,D,G}
    f::F
    dims::D
    map::G
end
_RowReduceStep(f, dims) = _RowReduceStep(f, dims, identity)
@inline (op::_RowReduceStep)(A) = _row_reduce(op.f, op.map, A, op.dims)
@inline _row_reduce(f, g, A, dims) = f(g, A; dims)
@inline _row_reduce(f, ::typeof(identity), A, dims) = f(A; dims)

# The two preparations share this test of the authored call. Only names of
# inputs are moved into the sum, never an expression that might write or throw.
function _difference_sum_call(source, mod, params)
    length(params) == 2 && Meta.isexpr(source, :call, 4) || return nothing
    f, a, b, c = source.args
    # A semicolon puts the keyword first, a comma leaves it last.
    g, diff, kw = Meta.isexpr(a, :parameters, 1) ? (b, c, only(a.args)) : (a, b, c)
    Meta.isexpr(kw, :kw, 2) && kw.args[1] === :dims || return nothing
    d = kw.args[2]
    d === 1 || d === 2 || return nothing
    Meta.isexpr(diff, :call, 3) || return nothing
    # The kernel can declare m before X. Keep the order of the subtraction.
    x = diff.args[2] === params[1] ? 1 : 2
    m = 3 - x
    diff.args[2] === params[x] && diff.args[3] === params[m] || return nothing
    sub = _broadcast_operator_callee(diff.args[1])
    for (name, fn) in ((f, sum), (g, abs2), (sub, -))
        !_native_callee_shadowed(name, params) && _rw_resolve(name, mod) === fn || return nothing
    end
    (; dims = d, x, m)
end

# Keep Float32 on its original path. With two arrays to read, Julia 1.10
# can group its SIMD additions differently and change the last digits.
# Check the keyword call on the matrix that materializing the difference gives.
function _difference_sum_types(A, B)
    A === Matrix{Float64} && (B === A || B === Vector{Float64}) || return false
    kw = NamedTuple{(:dims,),Tuple{Int}}
    style = Base.Broadcast.DefaultArrayStyle{2}
    lazy = Base.Broadcast.Broadcasted{style,Nothing,typeof(-),Tuple{A,B}}
    ready = Base.Broadcast.Broadcasted{style,NTuple{2,Base.OneTo{Int}},typeof(-),Tuple{A,B}}
    for (f, types) in ((Core.kwcall, (kw, typeof(sum), typeof(abs2), A)),
                       (abs2, (Float64,)), (-, (Float64, Float64)),
                       (Base.broadcasted, (typeof(-), A, B)),
                       (Base.broadcasted, (style, typeof(-), A, B)),
                       (Base.materialize, (lazy,)), (Base.Broadcast.instantiate, (lazy,)),
                       (copy, (ready,)))
        method = _unique_method(f, types)
        method !== nothing && method.module in (Base, Base.Broadcast) || return false
    end
    true
end

# Keep Base's short-column loop out of line. If the compiler sees the
# limit of 16, it can split the sum differently and change the last digits.
@noinline function _short_square_columns!(out, X, m, offset::F) where {F}
    @inbounds for j in axes(X, 2)
        r = out[1, j]
        c = offset(m, j)
        @simd for i in axes(X, 1)
            r = Base.add_sum(r, abs2(X[i, j] - _direct_at(c, i)))
        end
        out[1, j] = r
    end
    out
end

# Index a dense column directly. Passing a view to the reduction can allocate
# per column and change the order of the SIMD additions on Julia 1.10.
struct _SquareColumn
    data::Matrix{Float64}
    j::Int
end
@inline _square_column(A::Matrix, j) = _SquareColumn(A, size(A, 2) == 1 ? 1 : j)
@inline _square_column(v::Vector, j) = v
Base.@propagate_inbounds _direct_at(c::_SquareColumn, i) = c.data[i, c.j]
@inline _square_operand(a) = length(a) == 1 ? @inbounds(a[1]) : a
@noinline function _short_square_column(x, m, n)
    r = 0.0
    @inbounds @simd for i in 1:n
        r = Base.add_sum(r, abs2(_direct_at(x, i) - _direct_at(m, i)))
    end
    r
end

# For a single short row Base's @simd loop over each column allows a
# fused multiply-add. Separate multiplication and addition can round twice.
# Keep this loop out of line so another use of the product cannot prevent fusion.
@noinline function _short_square_row(x, m, n)
    r = 0.0
    @inbounds for j in 1:n
        d = _direct_at(x, j) - _direct_at(m, j)
        r = muladd(d, d, r)
    end
    r
end

# For longer columns Base._mapreducedim! adds a pairwise sum to zero.
@inline _sum_square_column(f, rows) =
    0.0 + Base.mapreduce_impl(f, Base.add_sum, rows, 1, length(rows))
@inline function _sum_square_column(x, m, n)
    n <= 16 && return _short_square_column(x, m, n)
    _sum_square_column(Base.OneTo(n)) do i
        @inbounds abs2(_direct_at(x, i) - _direct_at(m, i))
    end
end

@inline _difference_sums(d, X, m) = _difference_sums(nothing, d, X, m)
@inline _difference_sums(cache, d, X, m) = sum(abs2, X .- m; dims = d)
@inline function _difference_sums(cache, d, X::Matrix{Float64},
                                  m::Union{Vector{Float64},Matrix{Float64}})
    bc = Base.Broadcast.instantiate(Base.broadcasted(-, X, m))
    rows, cols = axes(bc)
    shape = d == 1 ? (1, length(cols)) : (length(rows), 1)
    out = cache isa Matrix{Float64} && size(cache) == shape &&
        !_shares_storage(cache, X) && !_shares_storage(cache, m) ? cache : Matrix{Float64}(undef, shape)
    if d == 2 && length(rows) == 1
        # Base treats a single long row as one contiguous reduction too.
        out[1, 1] = length(cols) <= 16 ?
            _short_square_row(_square_operand(X), _square_operand(m), length(cols)) :
            _sum_square_column(_square_operand(X), _square_operand(m), length(cols))
        return out
    end
    # A singleton dimension can expand on either side, also on a later call.
    axes(X) == axes(bc) || return _expanded_difference_sums!(out, d, X, m, bc)
    if m isa Vector
        axes(m, 1) == rows && return _direct_difference_sums!(out, d, X, m, _offset_per_row)
    elseif size(m) == (1, length(cols))
        return _direct_difference_sums!(out, d, X, m, _offset_per_column)
    elseif axes(m) == axes(X)
        return _direct_difference_sums!(out, d, X, m, _offset_per_entry)
    elseif size(m) == (length(rows), 1)
        return _direct_difference_sums!(out, d, X, m, _offset_per_row)
    end
    _expanded_difference_sums!(out, d, X, m, bc)
end

# What the direct loops subtract in column `j`: an entry for each row (from a
# vector or a matrix of one column), one entry for the whole column, or the
# column of a matrix of X's own size.
@inline _offset_per_row(m::Vector, j) = m
@inline _offset_per_row(m::Matrix, j) = _SquareColumn(m, 1)
@inline _offset_per_column(m, j) = @inbounds m[1, j]
@inline _offset_per_entry(m, j) = _SquareColumn(m, j)

# X has the size of the differences.
@inline function _direct_difference_sums!(out, d, X, m, offset::F) where {F}
    rows, cols = axes(X)
    if d == 1 && length(rows) > 16
        @inbounds for j in cols
            c = offset(m, j)
            out[1, j] = _sum_square_column(rows) do i
                @inbounds abs2(X[i, j] - _direct_at(c, i))
            end
        end
        return out
    end
    fill!(out, 0.0)
    d == 1 && return _short_square_columns!(out, X, m, offset)
    @inbounds for j in cols
        c = offset(m, j)
        @simd for i in rows
            out[i, 1] += abs2(X[i, j] - _direct_at(c, i))
        end
    end
    out
end

# X or m has one row or one column that stands for all of them.
@inline function _expanded_difference_sums!(out, d, X, m, bc)
    rows, cols = axes(bc)
    if d == 1
        @inbounds for j in cols
            x, c = _square_column(X, j), _square_column(m, j)
            # Hoist singleton reads and keep both operands concrete.
            out[1, j] = if size(X, 1) == 1
                _sum_square_column(_direct_at(x, 1), c, length(rows))
            elseif size(m, 1) == 1
                _sum_square_column(x, _direct_at(c, 1), length(rows))
            else
                _sum_square_column(x, c, length(rows))
            end
        end
        return out
    end
    fill!(out, 0.0)
    @inbounds for j in cols
        @simd for i in rows
            out[i, 1] += abs2(bc[i, j])
        end
    end
    out
end

const _DifferenceSumStep = _RowReduceStep{typeof(sum),Int,typeof(abs2)}
@inline (op::_DifferenceSumStep)(X, m) = _difference_sums(op.dims, X, m)

# The entries for a fused sum are still a broadcast when the reduction
# receives them. A fresh destination follows the same path as a reused one.
struct _RowSumEntries{B}
    bc::B
end
@inline function (op::_RowReduceStep{typeof(sum)})(entries::_RowSumEntries)
    b = entries.bc
    out = Matrix{_sweep_eltype(b)}(undef, length(first(axes(b))), 1)
    _sum_columns!(out, b)
end

# `any` and `all` over a broadcast read each entry where their loop needs it, so
# a mask such as `x .> c` takes no array of its own. Called, the step builds the
# mask and reduces it, as the source does.
# `any(p, x; dims)` has no mask in the source. Its result has the type `T` that Julia
# gives it, where that of a mask is a `BitArray`.
struct _TruthOf{T,F}
    f::F
end
_TruthOf{T}(f::F) where {T,F} = _TruthOf{T,F}(f)
@inline (t::_TruthOf{T})(mask; dims) where {T} = convert(T, t.f(mask; dims))
const _Truth = Union{typeof(any),typeof(all),_TruthOf}
_decides(f) = f === any
_decides(t::_TruthOf) = t.f === any
@inline (op::_RowReduceStep{<:_Truth})(bc::Base.Broadcast.Broadcasted) =
    op.f(Base.Broadcast.materialize(bc); dims = op.dims)

# The index of the entry that `I`'s lane collects in, along the reduced `dims`.
@inline _lane_start(I::CartesianIndex{N}, dims, offset = 0) where {N} =
    CartesianIndex(ntuple(d -> _reduces_axis(d + offset, dims) ? 1 : I[d], Val(N)))
@inline _reduces_axis(d, dims::Integer) = d == dims
@inline _reduces_axis(d, dims::Tuple) = d in dims
@inline _reduces_axis(d, ::Colon) = true

# `any(entries; dims)` or `all(entries; dims)` into `out`, which has the reduced
# axes. `entries` is an array or a broadcast that `Broadcast.preprocess` prepared.
@inline function _fill_truth!(f::_Truth, out::AbstractArray{Bool}, entries, dims)
    decided = _decides(f)
    fill!(out, !decided)
    @inbounds for I in CartesianIndices(axes(entries))
        _entry_at(entries, I) === decided && (out[_lane_start(I, dims)] = decided)
    end
    out
end
Base.@propagate_inbounds _entry_at(a::AbstractArray, I) = a[I]
Base.@propagate_inbounds _entry_at(bc::Base.Broadcast.Broadcasted, I) =
    Base.Broadcast._broadcast_getindex(bc, I)

"""
The positions of the smallest or largest entries along a preparation-constant
`dims` (`argmin`/`argmax`): integers for a vector, `CartesianIndex`es for an
array of more axes. The callable is the exact allocating semantics; the
MutatingFunctions extension fills its own array of positions
(`_fill_positions!`). `findmin` and `findmax` are this step and a gather of the
entries at its positions.
"""
struct _RowPositionStep{F,D}
    f::F
    dims::D
end
@inline (op::_RowPositionStep)(A) = op.f(A; dims = op.dims)

# Base's order for these functions: the first entry stays unless a later one is
# strictly smaller (larger), `-0.0` is smaller than `0.0`, and a `NaN` is both
# the smallest and the largest.
@inline _displaces(::typeof(argmin), held, entry) = Base.isgreater(held, entry)
@inline _displaces(::typeof(argmax), held, entry) = isless(held, entry)

@inline _position(::Type{Int}, i, ::CartesianIndex{0}) = i
@inline _position(::Type{<:CartesianIndex}, i, J) = CartesianIndex(i, J)

# Into `at`, which has the axes of `A` reduced along `dims`, visiting `A` in
# memory order. A lane begins with its first entry. Along the first axis the
# entry it holds stays in a register, and otherwise it is read at the position
# found so far. `A` has at least one entry.
@inline function _fill_positions!(f, at::Array{K}, A::AbstractArray, dims) where {K}
    along = _reduces_axis(1, dims)
    @inbounds for J in CartesianIndices(Base.tail(axes(A)))
        R = _lane_start(J, dims, 1)
        starts = R == J
        if along
            k = starts ? _position(K, 1, J) : at[1, R]
            held = A[k]
            for i in (starts ? 2 : 1):size(A, 1)
                entry = A[i, J]
                if _displaces(f, held, entry)
                    held = entry
                    k = _position(K, i, J)
                end
            end
            at[1, R] = k
        elseif starts
            for i in 1:size(A, 1)
                at[i, R] = _position(K, i, J)
            end
        else
            for i in 1:size(A, 1)
                _displaces(f, A[at[i, R]], A[i, J]) && (at[i, R] = _position(K, i, J))
            end
        end
    end
    at
end

"""
Running sum or product along a preparation-constant axis (`cumsum`/`cumprod`
with a literal `dims` keyword). Keep that axis in the type so the allocating
path and its derivative specialize on the same axis as the authored call.
"""
struct _AccumulateStep{F,D}
    f::F
end
_AccumulateStep(f::F, dims::Int) where {F} = _AccumulateStep{F,dims}(f)
@inline (op::_AccumulateStep{F,D})(A) where {F,D} = op.f(A; dims = D)
# A float matrix along either axis runs RK's own loop into a fresh matrix.
# Base reaches the `dims = 2` pass through a function barrier it documents as
# not type stable, which native Enzyme reverse dispatches at run time on every
# gradient: through this call when a step seeds or reseeds its buffer, and
# through the destination-passing method that fills it otherwise.
@inline function (op::_AccumulateStep{F,D})(A::Matrix{T}) where
        {F<:Union{typeof(cumsum),typeof(cumprod)},D,T<:Base.IEEEFloat}
    D == 1 || D == 2 || return op.f(A; dims = D)
    _rk_accumulate!(_rk_accumulate_op(op.f), similar(A), A, D)
end
# A running scan over an operand it reads lazily (`_decompose_scan_operand`):
# a broadcast, or an index gather, of the values the authored call would
# have materialized first. Called, it materializes them and scans the result.
@inline (op::_AccumulateStep)(bc::Base.Broadcast.Broadcasted) =
    op(Base.Broadcast.materialize(bc))

_rk_accumulate_op(::typeof(cumsum)) = Base.add_sum
_rk_accumulate_op(::typeof(cumprod)) = Base.mul_prod

# Base's `accumulate!` along axis `d` of a matrix: each line's first entry,
# then `f` of the previous result and the next entry, in order, so the values
# are those of `cumsum(A; dims = d)`/`cumprod(A; dims = d)`. `A` has `B`'s
# axes: a matrix, an index gather, or a broadcast that
# `Broadcast.preprocess` prepared (`_rk_scan_at`). Each entry of a lazy
# operand is computed where the loop reads it, so the scan and its operand
# are one loop.
@inline function _rk_accumulate!(f, B::Matrix, A, d::Int)
    m, n = size(B)
    if d == 1
        for j in 1:n
            m == 0 && break
            tmp = _rk_scan_at(A, 1, j)
            @inbounds B[1, j] = tmp
            for i in 2:m
                tmp = f(tmp, _rk_scan_at(A, i, j))
                @inbounds B[i, j] = tmp
            end
        end
    elseif n > 0
        for i in 1:m
            @inbounds B[i, 1] = _rk_scan_at(A, i, 1)
        end
        for j in 2:n, i in 1:m
            @inbounds B[i, j] = f(B[i, j - 1], _rk_scan_at(A, i, j))
        end
    end
    B
end

# Entry `(i, j)` of a scan's operand, inside its axes. A prepared broadcast
# reads it as Base's broadcast loop does after its bounds check.
@inline _rk_scan_at(A::AbstractMatrix, i::Int, j::Int) = @inbounds A[i, j]
@inline _rk_scan_at(bc::Base.Broadcast.Broadcasted, i::Int, j::Int) =
    @inbounds Base.Broadcast._broadcast_getindex(bc, CartesianIndex(i, j))

"""
The reduction `logsumexp(A; dims)` starts with (LogExpFunctions'
`_logsumexp(A, dims)`): one pass over each lane that keeps its running maximum
and the sum of the exponentials scaled by it, as an array of pairs. The
callable is that reduction as the package writes it. Into a destination of
its own, `_logsumexp_pass!` runs the same pass as `LogExpFunctions.logsumexp!`
runs into scratch it allocates. The decomposition finishes the value with the
package's broadcast, `first(r) + log1p(last(r))`.
"""
struct _LogSumExpPass{D}
    dims::D
end
@inline function (op::_LogSumExpPass)(A::AbstractArray{T}) where {T<:Number}
    FT = float(T)
    reduce(LogExpFunctions._logsumexp_onepass_op, A; dims = op.dims,
           init = (FT(-Inf), zero(FT)))
end

# `reduce(op, A; dims, init)` fills a fresh array with `init` and runs
# `Base.mapreducedim!` into it, as `Base.reducedim!` does into `R`.
function _logsumexp_pass!(R::Array{Tuple{FT,FT}}, A::AbstractArray) where {FT}
    fill!(R, (FT(-Inf), zero(FT)))
    Base.reducedim!(LogExpFunctions._logsumexp_onepass_op, R, A)
end

"""
Slice or gather (`x[idx...]`); in-place layers may copy into a destination.

`_GatherStep{true}` packs a row the cell's readers only read
(`_nonalloc_row_choice!`): nothing the cell returns holds its buffer
(`_readonly_cell_slices`), so a plate can keep the cell's result as returned.
"""
struct _GatherStep{UnreturnedRow} end
_GatherStep() = _GatherStep{false}()
@inline (::_GatherStep)(x, idx...) = x[idx...]

"""
    _IndexGather(x, I)

The values of `x[I]` for one integer index array `I` of any rank, read where
they are used instead of copied first: entry `k` is `x[I[k]]`, and the array
has `I`'s axes. The decomposition builds one for an operand `x[I]` of a
broadcast or of a running scan (`_decompose_index_gather`), so the loop that
consumes it reads `x` through `I` itself and `x[I]` takes no buffer and no pass
of its own. Built, it checks every index in `I` against `x`'s linear indices
and throws the `BoundsError` `x[I]` would, before any entry is read. Each
check is a spelled-out integer comparison: under reverse-mode Enzyme on Julia
1.12, per-element `checkbounds` calls allocate (see the lane gathers in the
MutatingFunctions extension). `x` and `I` are read, never written.
"""
struct _IndexGather{T,N,X<:AbstractArray{T},I<:AbstractArray{<:Integer,N}} <: AbstractArray{T,N}
    x::X
    idx::I
    # Inlined into the program that builds it. Left as a separate call, it made
    # the reverse pass of a 295 × 28 gathered two-scan row sweep about a fifth
    # slower, with the same checks and bit-identical results.
    @inline function _IndexGather(x::X, idx::I) where {T,N,X<:AbstractArray{T},
                                                       I<:AbstractArray{<:Integer,N}}
        # A Bool array is a logical mask, which `x[I]` reads otherwise.
        eltype(I) <: Bool && throw(ArgumentError("an index gather reads integer indices, not a logical mask"))
        lo, hi = firstindex(x), lastindex(x)
        # A dense table of machine integers can be checked in parallel.
        # On failure report the first invalid index in the original order.
        if !(idx isa Array{Int} && lo isa Int && hi isa Int && _indices_in_bounds(idx, lo, hi))
            for j in idx
                (lo <= j <= hi) || throw(BoundsError(x, j))
            end
        end
        new{T,N,X,I}(x, idx)
    end
end
# An index lies in lo:hi exactly when its distance from lo, read as an
# unsigned integer, is at most the span: the wrapping subtraction sends every
# index below lo past the span. An integer maximum vectorizes inside the
# differentiated program too, where a Bool accumulator ran element by element.
@inline function _indices_in_bounds(idx::Array{Int}, lo::Int, hi::Int)
    hi < lo && return isempty(idx)
    span = (hi - lo) % UInt
    farthest = zero(UInt)
    @inbounds for k in eachindex(idx)
        farthest = max(farthest, (idx[k] - lo) % UInt)
    end
    farthest <= span
end
Base.size(g::_IndexGather) = size(g.idx)
Base.axes(g::_IndexGather) = axes(g.idx)
# Indexed as `I` is, so Base's loops over it (a broadcast's, a reduction's)
# take the path they take over `x[I]` itself, an `Array` when `I` is one.
Base.IndexStyle(::Type{<:_IndexGather{T,N,X,I}}) where {T,N,X,I} = IndexStyle(I)
@inline _index_in_axis(ax, k::Int) = first(ax) <= k <= last(ax)
Base.@propagate_inbounds function Base.getindex(g::_IndexGather, k::Int)
    @boundscheck (firstindex(g.idx) <= k <= lastindex(g.idx)) || throw(BoundsError(g, k))
    @inbounds g.x[g.idx[k]]
end
Base.@propagate_inbounds function Base.getindex(g::_IndexGather, k1::Int, k2::Int,
                                                ks::Int...)
    k = (k1, k2, ks...)
    # Other than one index per axis (trailing singletons), through the linear
    # index Base's `LinearIndices` gives them, with its bounds check.
    length(k) == ndims(g.idx) || return g[LinearIndices(g.idx)[k...]]
    @boundscheck all(map(_index_in_axis, axes(g.idx), k)) || throw(BoundsError(g, k))
    @inbounds g.x[g.idx[k...]]
end
# What `x[I]` shares memory with is what `x` and `I` do; a broadcast or a
# scan that writes over either reads a copy.
Base.dataids(g::_IndexGather) = (Base.dataids(g.x)..., Base.dataids(g.idx)...)
Base.unaliascopy(g::_IndexGather) = _IndexGather(Base.unaliascopy(g.x), Base.unaliascopy(g.idx))
@inline _prefer_direct(::_IndexGather{T,1,Vector{T},UnitRange{Int}}) where {T<:Base.IEEEFloat} = true

# A checked read of x[rows, :] inside a single-use row sum. Keep the
# original bounds check at the gather, even for an empty column axis.
struct _GatheredRows{T,X<:AbstractMatrix{T}} <: AbstractMatrix{T}
    x::X
    rows::Vector{Int}
    @inline function _GatheredRows(x::X, rows::Vector{Int}, ::Colon) where {T,X<:AbstractMatrix{T}}
        _indices_in_bounds(rows, 1, size(x, 1)) || throw(BoundsError(x, (rows, :)))
        new{T,X}(x, rows)
    end
end
Base.size(g::_GatheredRows) = (length(g.rows), size(g.x, 2))
Base.dataids(g::_GatheredRows) = (Base.dataids(g.x)..., Base.dataids(g.rows)...)
@inline _into_aliases(dst, g::_GatheredRows, seen) = _into_aliases(dst, (g.x, g.rows), seen)
Base.@propagate_inbounds Base.getindex(g::_GatheredRows, i::Int, j::Int) = g.x[g.rows[i], j]

# Like the broadcast fill, visit columns in storage order, with a row
# vector's entry loaded once per column. A reshaped contiguous view also
# admits linear reads. Repeated row numbers scatter in reverse storage
# order, just as in the separate gather's derivative.
struct _GatheredColumn{X}
    x::X
    rows::Vector{Int}
    offset::Int
end
@inline _ad_na_column_operand(dest, ax, g::_GatheredRows) =
    axes(g) == ax && !_shares_storage(dest, g)
@inline _ad_na_column(g::_GatheredRows, J, sizes) =
    _GatheredColumn(g.x, g.rows, (J[1] - 1) * size(g.x, 1))
Base.@propagate_inbounds _direct_at(c::_GatheredColumn, i) = c.x[c.offset + c.rows[i]]

@inline function _sum_columns!(out::Matrix{T}, bc) where {T}
    ax = axes(bc)
    sizes = map(length, ax)
    # A single row can take Base's pairwise path. Preserve its order.
    sizes[1] == 1 && return sum!(out, Base.Broadcast.materialize(bc))
    fill!(out, zero(T))
    # Singleton expansion can change between calls. Use Base's broadcast
    # indices then, still visiting each entry once in storage order.
    if !_ad_na_column_operands(out, ax, bc.args)
        @inbounds for I in CartesianIndices(ax)
            out[I[1]] += Base.Broadcast._broadcast_getindex(bc, I)
        end
        return out
    end
    @inbounds for j in 1:sizes[2]
        cell = _ad_na_column(bc, (j,), sizes)
        for i in 1:sizes[1]
            out[i] += _direct_at(cell, i)
        end
    end
    out
end

# A running scan of an index gather it reads lazily (`_AccumulateStep` above).
@inline (op::_AccumulateStep)(g::_IndexGather) = op(copy(g))

# --- row sweeps --------------------------------------------------------------

"""
    _SweepScan(op, A)
    _SweepHcat(pieces...)

Matrices that a row sweep (`_sweep!`) computes where it reads them instead of
storing them. A row sweep computes each row's columns in order, and carries
state from one column to the next.

- `_SweepScan(op, A)` is `cumsum(A; dims = 2)` or `cumprod(A; dims = 2)`,
  where `op` is `Base.add_sum` or `Base.mul_prod` (`_rk_accumulate_op`).
- `_SweepHcat(pieces...)` is `hcat(pieces...)` of vectors and matrices.

Their operands are broadcasts, arrays, index gathers and other sweep values.
The row-sweep pass (`_nonalloc_sweeps!`) builds them for a chain of running
scans along `dims = 2`, `hcat`s and matrix broadcasts in which each
intermediate value is read only by the next link. The chain is then one loop
nest that writes only its last value. Each entry is the authored
computation's: the same calls on the same operands, in the same order along a
row. An entry read at random is computed from the start of its row.
"""
abstract type _SweepValue{T} <: AbstractMatrix{T} end

# The element type of an operand of a sweep value: Base's for a broadcast, as
# its materialization computes it.
_sweep_eltype(bc::Base.Broadcast.Broadcasted) = Base.Broadcast.combine_eltypes(bc.f, bc.args)
_sweep_eltype(x::AbstractArray) = eltype(x)
# The number of columns of an `hcat` piece: one for a vector.
_sweep_width(x) = (ax = axes(x); length(ax) >= 2 ? length(ax[2]) : 1)

struct _SweepScan{T,F,A} <: _SweepValue{T}
    op::F
    arg::A
    function _SweepScan(op::F, arg::A) where {F,A}
        length(axes(arg)) == 2 || throw(ArgumentError("a row sweep scans a matrix"))
        new{_sweep_eltype(arg),F,A}(op, arg)
    end
end
Base.axes(s::_SweepScan) = axes(s.arg)

struct _SweepHcat{T,P<:Tuple} <: _SweepValue{T}
    pieces::P
    # Base's `hcat` checks the rows of its pieces before it copies any.
    # `Vararg{Any,N}` compiles the constructor for its pieces' types. A bare
    # `pieces...` compiles for `(::Vector{Float64}, ::Vararg{Any})` where a
    # program calls it without inlining (a broadcast piece), and the row check
    # and element type then dispatch at run time on every evaluation.
    function _SweepHcat(pieces::Vararg{Any,N}) where {N}
        rows = map(p -> length(first(axes(p))), pieces)
        all(==(first(rows)), rows) || throw(DimensionMismatch(
            "number of rows of each array must match (got $rows)"))
        new{Base.promote_type(map(_sweep_eltype, pieces)...),typeof(pieces)}(pieces)
    end
end
Base.axes(h::_SweepHcat) =
    (first(axes(first(h.pieces))), Base.OneTo(_sweep_total_width(h.pieces)))
_sweep_total_width(::Tuple{}) = 0
_sweep_total_width(xs::Tuple) = _sweep_width(first(xs)) + _sweep_total_width(Base.tail(xs))

Base.size(x::_SweepValue) = map(length, axes(x))
# An entry read at random: its row computed up to its column.
Base.@propagate_inbounds function Base.getindex(x::_SweepValue{T}, i::Int, j::Int) where {T}
    @boundscheck checkbounds(x, i, j)
    row = _sweep_rows!(Matrix{T}(undef, 1, j), x, i:i, j)
    @inbounds row[1, j]
end
Base.copy(x::_SweepValue) = _sweep!(similar(x), x)
# What a sweep value shares memory with is what its operands do.
Base.dataids(x::_SweepValue) = _sweep_dataids(x)
_sweep_dataids(x::_SweepScan) = _sweep_dataids(x.arg)
_sweep_dataids(x::_SweepHcat) = _sweep_dataids_all(x.pieces)
_sweep_dataids(bc::Base.Broadcast.Broadcasted) = _sweep_dataids_all(bc.args)
_sweep_dataids(x::AbstractArray) = Base.dataids(x)
_sweep_dataids(x) = ()
_sweep_dataids_all(::Tuple{}) = ()
_sweep_dataids_all(xs::Tuple) =
    (_sweep_dataids(first(xs))..., _sweep_dataids_all(Base.tail(xs))...)
Base.unaliascopy(x::_SweepScan) = _SweepScan(x.op, _sweep_unalias(x.arg))
Base.unaliascopy(x::_SweepHcat) = _SweepHcat(map(_sweep_unalias, x.pieces)...)
_sweep_unalias(bc::Base.Broadcast.Broadcasted) =
    Base.Broadcast.Broadcasted(bc.f, map(_sweep_unalias, bc.args), bc.axes)
_sweep_unalias(x::AbstractArray) = Base.unaliascopy(x)
_sweep_unalias(x) = x

# Fill `dest`, which has the axes of `x`, a sweep value or a broadcast over
# sweep values, each row's columns in order. `dest` shares no memory with `x`.
@inline _sweep!(dest::AbstractMatrix, x) = _sweep_rows!(dest, x, axes(dest, 1), size(dest, 2))

# The code `_sweep_rows!` generates: statements before its loop, the checks
# that no sweep value is extruded, and a counter that names its locals.
# For prepared reverse, collect a separate column loop for each scan
# (`columns`). For a loop over blocks of rows, collect what runs once per
# column before the loop over the block's rows (`stages`), the row indices
# that such a loop computes first (`heads`), and what the loops read through
# its address (`kept`).
mutable struct _SweepCode
    prelude::Vector{Any}
    checks::Vector{Any}
    count::Int
    columns::Union{Nothing,Vector{Any}}
    stages::Union{Nothing,Vector{Any}}
    heads::Vector{Any}
    kept::Vector{Any}
    _SweepCode(prelude, checks, count, columns, stages = nothing) =
        new(prelude, checks, count, columns, stages, Any[], Any[])
end
_sweep_local!(code::_SweepCode, name::Symbol) = Symbol(name, :_, code.count += 1)

# One value for each row of a block: memory on the stack, which a call does
# not allocate. An entry is stored before it is read.
const _SWEEP_BLOCK = 128
_sweep_block(::Type{T}) where {T} = isbitstype(T) ? Ref{NTuple{_SWEEP_BLOCK,T}}() :
    throw(ArgumentError("a row sweep computes numbers stored in place, got $T"))
@inline _block_load(b::Base.RefValue{NTuple{N,T}}, k::Int) where {N,T} =
    GC.@preserve b unsafe_load(Ptr{T}(pointer_from_objref(b)), k)
@inline _block_store!(b::Base.RefValue{NTuple{N,T}}, v::T, k::Int) where {N,T} =
    GC.@preserve b unsafe_store!(Ptr{T}(pointer_from_objref(b)), v, k)

# The loop over a block's rows that runs `body`, after the row indices it reads.
# It writes only the blocks and the destination, which shares no memory with
# what the sweep reads, and a row reads only its own entries of them.
_sweep_block_loop(code::_SweepCode, body...) = quote
    @simd ivdep for k in 1:block
        i = before + k
        $(code.heads...)
        $(body...)
    end
end

# The block of the piece that holds column `col`, where piece `k` ends at
# column `ends[k]`. Halving the pieces takes few comparisons for many pieces.
function _sweep_piece(col, ends, blocks, pieces = eachindex(blocks))
    length(pieces) == 1 && return blocks[only(pieces)]
    mid = (first(pieces) + last(pieces)) >> 1
    Expr(:if, :($col <= $(ends[mid])), _sweep_piece(col, ends, blocks, first(pieces):mid),
         _sweep_piece(col, ends, blocks, mid+1:last(pieces)))
end

# Whether a broadcast, or a broadcast nested in it, has a sweep value operand.
_sweep_reads_value(@nospecialize(X)) = any(fieldtypes(fieldtype(X, :args))) do A
    A <: _SweepValue || A <: Base.Broadcast.Broadcasted && _sweep_reads_value(A)
end

# Whether a sweep of `X` carries a running scan's value along each row.
_sweep_scans(@nospecialize(X)) = X <: _SweepScan ||
    X <: _SweepHcat && any(_sweep_scans, fieldtypes(fieldtype(X, :pieces))) ||
    X <: Base.Broadcast.Broadcasted && any(_sweep_scans, fieldtypes(fieldtype(X, :args)))

# The local that holds the address of the entries of an `hcat`'s column `col`
# in a block of rows. The piece is chosen once per column, and what reads the
# entries is written only once. An array's column is read where it is, and so
# is a column of an `hcat` among the pieces. Any other piece's entries are
# computed into memory first, as are those of a broadcast's operand where it
# is extruded: its rows are then not the block's.
function _sweep_column!(code::_SweepCode, @nospecialize(X), obj::Symbol, row, col)
    T = X.parameters[1]
    local!(name) = _sweep_local!(code, name)
    load!(name, ex) = (s = local!(name); push!(code.prelude, :($s = $ex)); s)
    column = local!(:column)
    # Memory for computed entries: one piece's at a time.
    entries = nothing
    outer = code.stages
    ends, blocks = Any[], Any[]
    start = 0
    for (n, P) in enumerate(fieldtypes(fieldtype(X, :pieces)))
        piece = load!(:piece, :(getfield(getfield($obj, :pieces), $n)))
        c = local!(:col)
        code.stages = Any[:($c = $col - $start)]
        address = if P <: _SweepHcat{T}
            :($column = $(_sweep_column!(code, P, piece, row, c)))
        else
            dense = P <: Union{Vector{T},Matrix{T}}
            read = :($column = pointer($piece, ($c - 1) * size($piece, 1) + before + 1))
            dense && push!(code.kept, piece)
            if dense && isempty(code.heads)
                read
            else
                if entries === nothing
                    entries = load!(:entries, :(_sweep_block($T)))
                    push!(code.kept, entries)
                end
                stmts, value = _sweep_code!(code, P, piece, row, c, :own, nothing)
                store = :(_block_store!($entries, convert($T, $value), k))
                fill = quote
                    $(_sweep_block_loop(code, stmts..., store))
                    $column = Ptr{$T}(pointer_from_objref($entries))
                end
                dense ? Expr(:sweep_column, read, fill) : fill
            end
        end
        push!(blocks, Expr(:block, code.stages..., address))
        start = load!(:end, :($start + _sweep_width($piece)))
        push!(ends, start)
    end
    code.stages = outer
    push!(outer, _sweep_piece(col, ends, blocks))
    column
end

# An index of an operand that a broadcast may extrude (`_sweep_code!`):
# `index` where the operand keeps the axis, else 1; `index` itself in the
# loop that runs when the check before it found no extruded sweep value.
_sweep_indices(ex, mode::Symbol) = ex
function _sweep_indices(ex::Expr, mode::Symbol)
    if ex.head in (:sweep_gather, :sweep_weight, :scan_read)
        return last(ex.args)
    elseif ex.head === :sweep_column
        direct, general = ex.args
        return mode === :direct ? direct : _sweep_indices(general, mode)
    elseif ex.head === :sweep_index
        local_, keep, index = ex.args
        return mode === :direct ? :($local_ = $index) : :($local_ = $keep ? $index : 1)
    end
    Expr(ex.head, map(a -> _sweep_indices(a, mode), ex.args)...)
end

# The statements that compute the entry at `row`, `col` of the value the local
# `obj`, of type `X`, holds, and the local or value that holds the entry.
# `context` is `:broadcast` for an operand of a broadcast, read as Base's
# broadcast reads it, and `:own` for the sweep's value itself, a scan's
# operand or an `hcat` piece, read at its own row and column. `axes` names the
# axes over which a broadcast operand is read: those of the outermost
# broadcast it belongs to, which evaluates a nested broadcast at its own
# indices and extrudes only the nested broadcast's operands.
function _sweep_code!(code::_SweepCode, @nospecialize(X), obj::Symbol, row, col,
                      context::Symbol, axes)
    local!(name) = _sweep_local!(code, name)
    load!(name, ex) = (s = local!(name); push!(code.prelude, :($s = $ex)); s)
    if X <: Base.Broadcast.Broadcasted
        context === :own && push!(code.prelude, :(Base.Broadcast.instantiate($obj)))
        f = load!(:f, :(getfield($obj, :f)))
        operands = fieldtypes(fieldtype(X, :args))
        if context === :own
            axes = _sweep_reads_value(X) ? load!(:axes, :(axes($obj))) : nothing
        end
        body, values = Any[], Any[]
        for (k, A) in enumerate(operands)
            a = load!(:arg, :(getfield(getfield($obj, :args), $k)))
            stmts, value = _sweep_code!(code, A, a, row, col, :broadcast, axes)
            append!(body, stmts)
            push!(values, value)
        end
        v = local!(:v)
        push!(body, :($v = $f($(values...))))
        return body, v
    elseif X <: _SweepValue && context === :broadcast
        # Base's `Extruded`: index 1 along an axis of length 1. Where the
        # broadcast itself has length 1 or 0 along that axis, the index is 1
        # or never taken, so the operand is read at the index it is given.
        keep_row = load!(:keep_row, :(size($obj, 1) != 1))
        keep_col = load!(:keep_col, :(size($obj, 2) != 1))
        if code.columns === nothing
            push!(code.checks, :($keep_row || length($axes[1]) <= 1),
                  :($keep_col || length($axes[2]) <= 1))
        else
            # Even an empty broadcast can hide a nonempty active scan.
            push!(code.checks, :(axes($obj) == $axes))
        end
        r, c = local!(:row), local!(:col)
        at_row, at_col = Expr(:sweep_index, r, keep_row, row), Expr(:sweep_index, c, keep_col, col)
        if code.stages !== nothing
            push!(code.stages, at_col)
            push!(code.heads, at_row)
            stmts, v = _sweep_code!(code, X, obj, r, c, :own, nothing)
            pop!(code.heads)
            return Any[at_row; stmts], v
        end
        stmts, v = _sweep_code!(code, X, obj, r, c, :own, nothing)
        return Any[at_row; at_col; stmts], v
    elseif X <: _SweepScan
        # Base's `accumulate!` along `dims = 2` (`_rk_accumulate!`): a row's
        # first entry, then `op` of the previous result and the next entry,
        # each stored as the result's element type. A scan read at the first
        # column only, along which it is extruded, computes it afresh.
        T = X.parameters[1]
        op = load!(:op, :(getfield($obj, :op)))
        arg = load!(:arg, :(getfield($obj, :arg)))
        if code.stages !== nothing
            previous = load!(:previous, :(_sweep_block($T)))
            body, a = _sweep_code!(code, fieldtype(X, :arg), arg, row, col, :own, nothing)
            acc = local!(:acc)
            push!(body, :($acc = $col == 1 ? convert($T, $a) :
                              convert($T, $op(_block_load($previous, k), $a))),
                  :(_block_store!($previous, $acc, k)))
            return body, acc
        end
        acc = load!(:acc, :(zero($T)))
        # Retain the producer and its read site until the complete
        # expression is available to schedule the columns.
        body, a = _sweep_code!(code, fieldtype(X, :arg), arg, :i, :j, :own, nothing)
        index = length(code.columns) + 1
        buf = load!(:buf, :(_column_storage(states[$index])))
        # A common leading dimension makes every column offset explicit,
        # including reads of a scan inside a horizontal concatenation.
        push!(code.checks, :($buf isa Matrix{$T} && axes($buf) == axes($obj) &&
                             axes($buf, 1) == axes(dest, 1)))
        push!(code.columns, (; buf, body, op, T, a))
        read = :($acc = @inbounds $buf[($col - 1) * rows + $row])
        return Any[Expr(:scan_read, acc, read)], acc
    elseif X <: _SweepHcat
        T = X.parameters[1]
        v = local!(:v)
        if code.stages !== nothing
            column = _sweep_column!(code, X, obj, row, col)
            return Any[:($v = unsafe_load($column, k))], v
        end
        branches = Any[]
        offset = 0
        for (k, P) in enumerate(fieldtypes(fieldtype(X, :pieces)))
            piece = load!(:piece, :(getfield(getfield($obj, :pieces), $k)))
            width = load!(:width, :(_sweep_width($piece)))
            start = load!(:offset, offset)
            c = local!(:col)
            stmts, value = _sweep_code!(code, P, piece, row, c, :own, nothing)
            push!(branches, (:($col <= $start + $width),
                             Expr(:block, :($c = $col - $start), stmts...,
                                  :($v = convert($T, $value)))))
            offset = :($start + $width)
        end
        chain = last(branches)[2]
        for (test, block) in reverse(branches[1:end-1])
            chain = Expr(:if, test, block, chain)
        end
        return Any[chain], v
    elseif X <: AbstractArray && context === :own
        v = local!(:v)
        return Any[:($v = @inbounds $obj[$row, $col])], v
    elseif X <: Union{Ref,AbstractArray{<:Any,0}}
        return Any[], load!(:scalar, :($obj[]))
    elseif X <: AbstractArray
        e = load!(:extruded, :(Base.Broadcast.extrude($obj)))
        v = local!(:v)
        read = :($v = @inbounds Base.Broadcast._broadcast_getindex(
            $e, CartesianIndex($row, $col)))
        if code.columns !== nothing && row === :i && col === :j
            if X <: _IndexGather{<:Any,2,<:Vector,Matrix{Int}}
                read = Expr(:sweep_gather, v, obj, read)
            elseif X <: Union{Vector,Matrix}
                read = Expr(:sweep_weight, v, obj, X <: Vector, read)
            end
        end
        return Any[read], v
    elseif X <: Number
        return Any[], obj
    end
    v = local!(:v)
    Any[:($v = @inbounds Base.Broadcast._broadcast_getindex($obj, CartesianIndex($row, $col)))], v
end

# A dense index gather may start every column with a contiguous slice.
# The same prefix length for all columns keeps the inner trip count fixed.
# The remaining rows use the ordinary gather, including repeated indices.
function _scan_column_loop(code, scan; rolling = false)
    (; buf, body, op, T, a) = scan
    cur = rolling ? :current : :((j - 1) * rows)
    prev = rolling ? :previous : :((j - 2) * rows)
    store = :(@inbounds $buf[$cur + i] = j == 1 ?
        convert($T, $a) : convert($T, $op($buf[$prev + i], $a)))
    reads = findall(s -> Meta.isexpr(s, :sweep_gather), body)
    if length(reads) != 1
        return nothing, quote
            for i in 1:rows
                $(body...)
                $store
            end
        end
    end
    r = only(reads)
    v, gather, _ = body[r].args
    push!(code.checks, :(size($gather) == size($buf)))
    body[r] = :($v = @inbounds $gather.x[$gather.idx[(j - 1) * rows + i]])
    offset = _sweep_local!(code, :offset)
    prefix = _sweep_local!(code, :prefix)
    direct = copy(body)
    direct[r] = :($v = @inbounds $gather.x[$offset + i])
    :($prefix = _gather_prefix($gather, $buf)), quote
        $offset = $prefix > 0 ? (@inbounds $gather.idx[1, j] - 1) : 0
        for i in 1:$prefix
            $(direct...)
            $store
        end
        for i in ($prefix + 1):rows
            $(body...)
            $store
        end
    end
end

# _IndexGather already checked the bounds. Recheck the pattern on every
# call because the index table can change between evaluations.
@inline function _gather_prefix(g, buf)
    m, n = size(buf)
    size(g.idx) == (m, n) && m > 0 || return 0
    prefix = m
    @inbounds for j in 1:n
        prefix = min(prefix, length(g.x) - g.idx[1, j] + 1)
    end
    @inbounds for j in 1:n
        offset = g.idx[1, j] - 1
        good = true
        for i in 1:prefix
            good &= g.idx[i, j] == offset + i
        end
        good || return 0
    end
    prefix
end

# The generator must be defined after the methods it uses, including
# when Julia loads the module directly from source.
# The loop nest of a row sweep over `x`, for rows `rows` and columns `1:n`
# into the rows of `dest`, generated from `x`'s type (`_sweep_code!`). Before
# the loop it loads every operand once, checks each broadcast as Base's
# materialization checks it (`instantiate`), extrudes each array as Base's
# broadcast does, and reads each scalar. The body computes the entry at
# `(i, j)` in straight-line code. Built recursively at run time, the nested
# state of such a chain exceeded the type complexity inference keeps, and lost
# its types. Every read stays in bounds: the broadcasts are checked, an extruded
# operand is read at index 1 along its extruded axes, and an `hcat` checked
# its pieces' rows.
#
# A sweep value that a broadcast extrudes is read at index 1 along that axis.
# When none is, which a check before the loop establishes, a second copy of
# the loop reads each sweep value at the indices it is given, avoiding the
# per-entry index selection in both the forward pass and its reverse.
#
# The loops run down the columns, in storage order. A running scan carries a
# value along each row. Its rows are taken in blocks: a block's columns in
# order, and in each column every row of the block. So each scan keeps one value
# per row of the block, each row still adds its entries in the order of its
# columns, and the loop over the rows is vector code. Row by row instead, every
# entry is written a whole column away from the last one.
@generated function _sweep_rows!(dest::AbstractMatrix, x, rows::AbstractUnitRange{Int},
                                 n::Int)
    scans = _sweep_scans(x)
    code = _SweepCode(Any[], Any[], 0, nothing, scans ? Any[] : nothing)
    body, v = _sweep_code!(code, x, :x, :i, :j, :own, nothing)
    push!(body, :(@inbounds dest[i - i0 + 1, j] = $v))
    nest = scans ? quote
        GC.@preserve $(code.kept...) for before in (i0 - 1):_SWEEP_BLOCK:(last(rows) - 1)
            block = min(_SWEEP_BLOCK, last(rows) - before)
            for j in 1:n
                $(code.stages...)
                $(_sweep_block_loop(code, body...))
            end
        end
    end : :(for j in 1:n; @simd for i in rows; $(body...); end; end)
    loop(mode) = _sweep_indices(nest, mode)
    sweep = isempty(code.checks) ? loop(:general) :
        Expr(:if, foldl((a, b) -> :($a && $b), code.checks), loop(:direct), loop(:general))
    quote
        $(code.prelude...)
        i0 = first(rows)
        $sweep
        dest
    end
end

"""
The last value of a row-sweep chain (`_nonalloc_sweeps!`), filled into a
destination by one row sweep (`_sweep!`). Its operand is a sweep value or a
broadcast over sweep values. Called, it fills a fresh matrix.
"""
struct _SweepStep end
(::_SweepStep)(x) = _sweep!(Matrix{_sweep_eltype(x)}(undef, map(length, axes(x))...), x)

# Whether the cells of a broadcast read a whole array, as `f.(x, Ref(q))`, a list
# of arrays or a function that captured one do, and that array is the destination
# `cache`. Julia copies an operand that shares memory with the destination, but
# does not look into these, nor into an array type that hides what it stores
# (`_hides_storage`), as the reversed vector of `v = Reversed(v) .+ 1` in a loop.
_broadcast_holds_array(::Type{<:Base.Broadcast.Broadcasted{<:Any,<:Any,F,A}}) where {F,A} =
    _broadcast_holds_array(F) || !(A isa DataType) || any(_broadcast_holds_array, fieldtypes(A))
_broadcast_holds_array(T) =
    T <: AbstractArray ? !isbitstype(eltype(T)) || _hides_array(T) :
    T <: Base.RefValue ? !isbitstype(eltype(T)) :
    !isbitstype(T) && !(T <: Type)
@generated function _broadcast_reads_whole(cache, bc::Base.Broadcast.Broadcasted{S,X,F,A}) where {S,X,F,A}
    reads = Any[:(_broadcast_reads_whole(cache, bc.args[$i]))
                for (i, T) in enumerate(fieldtypes(A)) if _broadcast_holds_array(T)]
    _broadcast_holds_array(F) && push!(reads, :(_replicated_alias(cache, bc.f)))
    foldr((a, b) -> :($a || $b), reads; init = false)
end
_broadcast_reads_whole(cache, x::Base.RefValue) = isassigned(x) && _replicated_alias(cache, x[])
_broadcast_reads_whole(cache, x) = _replicated_alias(cache, x)

# The extra operands are live during the stores that follow the copy. They
# let the destination driver protect a previous result passed back as a view.
struct _CopyForUpdate end
@inline (::_CopyForUpdate)(A, inputs...) = copy(A)

# The array that a typed local `W::Matrix{Float64} = reshape(view(u, r), m, n)`
# makes of a lazy one with the same entries (`_nonalloc_convert_declared!`).
struct _ConvertStep{A<:Array} end
@inline (::_ConvertStep{A})(x) where {A} = convert(A, x)
@inline (op::_FillConstructorStep{F,T})(dims::Integer...) where {F,T} = op.f(T, dims...)
_fill_constructor_value(::_FillConstructorStep{typeof(zeros),T}) where {T} = zero(T)
_fill_constructor_value(::_FillConstructorStep{typeof(ones),T}) where {T} = one(T)

# A fresh `zeros`/`ones` array of `N` dimensions and entries `T` that a `@traceable`
# helper then fills with indexed stores. The first `N` operands are its
# dimensions. The rest are the helper's other arguments, which the stores may
# read: as for `_CopyForUpdate`, they let the destination driver refuse a
# previous result passed back as one of them. The array of `fill(v, …)` in a body
# (`_decompose_body_array`) has the number `v` between the two.
struct _FillForUpdate{F,N,T}
    f::F
end
_FillForUpdate(f::F, ::Val{N}, ::Type{T}) where {F,N,T} = _FillForUpdate{F,N,T}(f)
# The first `N` operands as `Int` dimensions, by constant field index: a
# closure indexing the mixed operand tuple at run time boxes each read. A
# dimension computed by the update (`zeros(length(x) + 1)`) is checked here: as
# for `zeros` itself, only an integer is a dimension, so `2.0` fails rather
# than becoming `2`.
@inline _fill_update_dim(d::Integer) = Int(d)
@generated _fill_update_dims(::Val{N}, args::Tuple) where {N} =
    Expr(:tuple, (:(_fill_update_dim(getfield(args, $i))) for i in 1:N)...)
@inline (op::_FillForUpdate{F,N,T})(args::Vararg{Any,M}) where {F,N,T,M} =
    op.f(T, _fill_update_dims(Val(N), args)...)
_fill_constructor_value(::_FillForUpdate{typeof(zeros),N,T}) where {N,T} = zero(T)
_fill_constructor_value(::_FillForUpdate{typeof(ones),N,T}) where {N,T} = one(T)
@inline (op::_FillForUpdate{typeof(fill),N,T})(args::Vararg{Any,M}) where {N,T,M} =
    fill(_fill_update_value(op, args), _fill_update_dims(Val(N), args)...)
# The number every entry starts with.
@inline _fill_update_value(op::_FillForUpdate, args::Tuple) = _fill_constructor_value(op)
@inline _fill_update_value(::_FillForUpdate{typeof(fill),N,T}, args::Tuple) where {N,T} =
    getfield(args, N + 1)::T

# The array of a comprehension (`_decompose_comprehension`), given its size and
# then every array and number its loops read: as for `_CopyForUpdate`, those
# let the destination driver refuse a buffer one of them aliases. The contents
# are undefined, and the loops that follow the step write every entry.
struct _CollectStep{T,N} end
@inline (::_CollectStep{T,N})(args::Vararg{Any,M}) where {T,N,M} =
    Array{T,N}(undef, _fill_update_dims(Val(N), args)...)

# --- step program accumulator ----------------------------------------------

mutable struct _StepProgram
    ops::Vector{Any}
    caches::Vector{Any}
    # The extension's `cache_apply` callable; `_nonalloc_destination`
    # dispatches on it to ask which steps fill an owned destination.
    cache_apply::Any
    # The steps the loop rule placed in a loop's body (`_nonalloc_loop!`),
    # which refill their buffers on every iteration.
    loop_steps::Set{Int}
    # The names of composed values (`_nonalloc_note_composed!`), whose readers
    # the cell-array lowering rewrote to their recipes' sources.
    composed::Set{Symbol}
    # How many loop bodies the step rule is inside (`_nonalloc_loop!`).
    loop_depth::Int
    # How many read choices of a row the step rule is inside
    # (`_nonalloc_row_choice!`).
    row_choice_depth::Int
    # The length of each row with a read choice, as the array it is sliced
    # from and that array's dimensions whose sizes multiply to it, or `nothing`
    # for a length the cell's indices decide (`_nonalloc_row_extent`).
    row_choices::Vector{Union{Nothing,Tuple{Symbol,Tuple{Vararg{Int}}}}}
    # The types of the typed locals (`local p::T`) the step rule has passed.
    declared::Dict{Symbol,Any}
end
_StepProgram(ops, caches, cache_apply) =
    _StepProgram(ops, caches, cache_apply, Set{Int}(), Set{Symbol}(), 0, 0,
                 Union{Nothing,Tuple{Symbol,Tuple{Vararg{Int}}}}[], Dict{Symbol,Any}())

# --- cache ownership --------------------------------------------------------
# A cache slot holds its step's first result, and every later call offers that
# value to `apply!!` as the destination of the new result. Only storage the
# kernel owns may be offered: `apply!!`'s generic fallback copies the new
# result INTO the cached value, so a first result that aliases caller data (a
# field read such as `sched.xs`, `eachrow` slices of a caller matrix) would
# receive the next call's input — the previous call's caller-owned arrays
# silently overwritten — and an immutable first result (a range) would throw.
# A step therefore keeps a slot only when its result is fresh storage that a
# destination-passing method fills. Every other step is a plain call: its
# result is returned as a borrowed value that may alias an input, and is never
# written into. The generic fallback allocates the result before copying it,
# so the plain call does no more work.
#
# The decomposition's own step operations carry destination-passing methods in
# the extension. A partitioned plate's lane gather (`_LaneGather`) is not one:
# it returns a view of its argument, which allocates nothing, so it is a plain
# call, as in the ordinary program. Copying it into an owned vector instead
# cost a gather per call and a scatter in the reverse pass, and left the seeds
# models' non-allocating gradients 3-5 % slower than the ordinary ones.
# The entries of a composed vector that gathers read
# (`_cell_array_gathered_source`), in a buffer as long as the vector.
struct _GatheredSourceStep end
@inline (::_GatheredSourceStep)(bc, indices...) = _cell_array_fill_gathered!(
    Vector{Base.Broadcast.combine_eltypes(bc.f, bc.args)}(undef, length(bc)), bc, indices...)
_nonalloc_fresh_step(op) = false
_nonalloc_fresh_step(::Union{_GatheredSourceStep,_MaterializeStep,_GatherStep,_MatMulStep,_SolveStep,
                             _ConcatenateStep,_FillConstructorStep,
                             _RowReduceStep,_RowPositionStep,_AccumulateStep,_LogSumExpPass,
                             _SweepStep,_CollectStep,_ConvertStep}) = true

# The output array of a plate inside a loop's body, such as the next state a
# scan's step builds with a plate (`_nonalloc_plate_output!`): the
# `_plate_similar_output` call the plate lowering emits, with the element type
# preparation inferred. The extension's method fills nothing: the plate writes
# every cell of the buffer it is given.
struct _PlateOutputStep{T} end
@inline (::_PlateOutputStep{T})(marker, output_axes) where {T} =
    _plate_similar_output(marker, T, output_axes)

# Whether a step with operation `op`, inferred result type `T` and argument
# types `argtypes` keeps a cache slot. The extension adds the method for its
# `cache_apply` callable that also recognizes registered `apply!!` methods.
_nonalloc_destination(cache_apply, op, T, argtypes) = _nonalloc_fresh_step(op)

function _step!(prog::_StepProgram, op, cache)
    push!(prog.ops, op)
    push!(prog.caches, cache)
    length(prog.ops)
end

_step_call(j::Int, args...) = Expr(:call, _CACHE_APPLY_ARG,
    Expr(:ref, _CACHES_ARG, j), Expr(:ref, _CALLABLES_ARG, j), args...)
_plain_call(j::Int, args...) = Expr(:call, Expr(:ref, _CALLABLES_ARG, j), args...)

# The cache and operation of a destination step occupy the same table index.
function _nonalloc_step_index(node, ops_length::Int)
    Meta.isexpr(node, :call) && length(node.args) >= 3 &&
        node.args[1] === _CACHE_APPLY_ARG || return nothing
    step = _table_slot(node.args[2], _CACHES_ARG)
    step !== nothing && step == _callable_slot(node.args[3]) &&
        1 <= step <= ops_length || return nothing
    step
end

# --- static typing helpers --------------------------------------------------

# Inference-derived upper bound for a call's result; `Any` when unknown.
Base.@nospecializeinfer function _static_type(@nospecialize(f), @nospecialize(argtypes...))
    for T in argtypes
        T isa Type || return Any
    end
    T = _inferred_return_type(f, argtypes)
    T === Union{} ? Any : T
end

# `Base.promote_op(f, argtypes...)`, `Any` where inference throws, kept per
# signature in the world the calling task runs in.
#
# Inference first collects every method the signature matches, with no limit:
# `getindex` over an operand of unknown type matched 175 methods, about 1.2 ms
# a query, and preparing one non-allocating sampler for the Wren announcement
# model `mnist_batch` asked that same query 28 times (finding `44fd2ae2`).
# `promote_op` infers in the task's world (`Base.tls_world_age`), and in one
# world the method tables, and so the answer for one signature, are fixed. Any
# other world empties the table. Nothing is kept while Julia writes a package
# image: the image would keep a world that is not the loaded process's. Nor in a
# generated function's generator (`_keeps_results`).
const _RETURN_TYPES = IdDict{Any,Any}()
const _RETURN_TYPES_WORLD = Ref{UInt}(0)
const _RETURN_TYPES_LOCK = ReentrantLock()
const _RETURN_TYPES_LIMIT = 4096

# Whether a table that a `ReentrantLock` guards may be read or extended here.
# Not while Julia writes a package image, and not while a generated function's
# generator runs, which prepares a law's endpoint (`_kernel_object_value_body`):
# Julia refuses a task switch there, so a lock that another task holds cannot be
# waited for. The generator failed instead, inference discarded its error and
# typed the call `Any` (snag `source-call-gene-902d0ddd`). It also runs in its
# method's world, not its caller's.
_keeps_results() = ccall(:jl_generating_output, Cint, ()) == 0 && !_in_generator()

# The world the calling task runs in.
_task_world() = @static isdefined(Base, :tls_world_age) ? Base.tls_world_age() :
    ccall(:jl_get_tls_world_age, UInt, ())

Base.@nospecializeinfer function _inferred_return_type(@nospecialize(f), @nospecialize(argtypes::Tuple))
    retained = _keeps_results()
    world = _task_world()
    signature = Tuple{Core.Typeof(f), argtypes...}
    if retained
        hit = @lock _RETURN_TYPES_LOCK begin
            _RETURN_TYPES_WORLD[] == world ? get(_RETURN_TYPES, signature, nothing) : nothing
        end
        hit === nothing || return something(hit)
    end
    # `Base.promote_op(f, argtypes...)` without the instance of it Julia would
    # compile for every operation type asked about: its own two steps.
    T = try
        bottom = false
        for index in 1:nfields(argtypes)
            bottom |= getfield(argtypes, index) === Union{}
        end
        bottom ? Union{} : _preparation_return_type(f, Core.apply_type(Tuple, argtypes...))
    catch
        Any
    end
    retained || return T
    @lock _RETURN_TYPES_LOCK begin
        if _RETURN_TYPES_WORLD[] != world || length(_RETURN_TYPES) >= _RETURN_TYPES_LIMIT
            empty!(_RETURN_TYPES)
            _RETURN_TYPES_WORLD[] = world
        end
        _RETURN_TYPES[signature] = Some(T)
    end
    T
end

# The type later steps assume for a decomposed recipe's value. The plan's type
# (inference over the whole recipe) and the decomposition's (assembled from its
# parts) both bound the value's type from above, so their intersection does.
# The decomposition's can be the wider one, `Any` for a part inference cannot
# type alone, and it replaced the plan's: a `log.(x)` step over an `x` typed
# `Any` that way kept a `Ref{Any}` slot (`_nonalloc_step_type`). Should the
# two ever disagree, the decomposition is the code that runs: its type.
function _nonalloc_tighter_type(planned, decomposed)
    planned isa Type && decomposed isa Type || return decomposed
    T = typeintersect(planned, decomposed)
    T === Union{} ? decomposed : T
end
# The type of the local `name` once a value of type `T` is assigned to it. Its
# declaration converts that value: `p::Vector{Float32} = log.(x)` holds
# `Float32` entries, although the step that computes `log.(x)` has `Float64`.
function _nonalloc_local_type(prog::_StepProgram, name::Symbol, @nospecialize(T))
    D = get(prog.declared, name, Any)
    D isa Type && T isa Type ? _assigned_value_type(D, T) : T
end
_nonalloc_type_decomposed!(prog::_StepProgram, types::Dict{Symbol,Any}, name::Symbol, T) =
    types[name] = _nonalloc_tighter_type(get(types, name, Any), _nonalloc_local_type(prog, name, T))
_nonalloc_type_assigned!(prog::_StepProgram, types::Dict{Symbol,Any}, name::Symbol, T) =
    types[name] = _nonalloc_local_type(prog, name, T)

# A square dense matrix plus a `UniformScaling` (`K + sigma * I`), as
# LinearAlgebra computes it: a copy of the matrix with `λ` added along its
# diagonal, into a matching cache. Copied element by element, the loop native
# Enzyme reverse differentiates. Another shape, element type or a cache that
# may share memory with the matrix takes Base's own call, and its errors.
# `_ad_na_arith_loop!` uses this loop for the differentiated step. The primal
# step uses MutatingFunctions' own `apply!!` method.
@inline function _uniform_add_into!(cache::Matrix{T}, A::Matrix{T},
                                    J::UniformScaling) where {T}
    (Base.promote_op(+, T, typeof(J.λ)) === T && size(A, 1) == size(A, 2) &&
     size(cache) == size(A) && !Base.mightalias(cache, A)) || return A + J
    @inbounds for i in eachindex(A)
        cache[i] = A[i]
    end
    @inbounds for i in 1:size(A, 1)
        cache[i, i] += J.λ
    end
    cache
end
@inline _uniform_add_into!(cache, A, J::UniformScaling) = A + J

_nonalloc_slot(::Type{T}) where {T} = Ref{Union{Nothing,T}}(nothing)
_nonalloc_slot(op, ::Type{T}) where {T} = _nonalloc_slot(T)

# The type of the value a slot of `Ref{S}` holds once seeded: `Any` for the
# `Ref{Any}` of a step whose type preparation could not infer.
_nonalloc_slot_value(::Type{Union{Nothing,T}}) where {T} = T
_nonalloc_slot_value(::Type{T}) where {T} = T

# The type `op(args...)` infers to, folded at compile time (as `_promote_op`):
# the type the native program's plain call of a step has. A cache driver
# reading a slot whose value type is not concrete returns its result as this
# type (`_nonalloc_step_type`), so the slot keeps its buffer without hiding
# the result's type from the rest of the program.
@inline @generated _nonalloc_step_type(::Type{S}, op, args::Vararg{Any,N}) where {S,N} =
    isconcretetype(_nonalloc_slot_value(S)) ? nothing :
        :(Base._return_type(op, $(Tuple{args...})))

# Identity-preserving wrappers that are cheaper to rebuild inline than to
# cache: caching them buys no buffer reuse and may force conversion copies.
const _NONALLOC_LAZY_CALLEES = (
    view, reshape, transpose, adjoint, vec, eachcol, eachrow, identity,
)
_nonalloc_is_lazy(f) = any(l -> l === f, _NONALLOC_LAZY_CALLEES)
_nonalloc_is_lazy(::_BoundConstant) = true

function _nonalloc_resolve_const(mod::Module, s::Symbol)
    isdefined(mod, s) || return nothing
    isconst(mod, s) || return nothing
    Some(getglobal(mod, s))
end

# Resolve a callee that is either a bare name or a module-qualified path
# (`LogExpFunctions.logistic`, `A.B.f`). Every step must name a `const`
# binding — the same rule bare names follow — and the owner of each path
# segment must itself be a `const` module binding, so the emitted `GlobalRef`
# always names the exact function the fused closure would call. Returns
# `(function value, GlobalRef)` or `nothing`.
function _nonalloc_resolve_function(mod::Module, callee)
    if callee isa Symbol
        r = _nonalloc_resolve_const(mod, callee)
        r === nothing && return nothing
        return (something(r), GlobalRef(mod, callee))
    end
    # A generated source names its helpers by `GlobalRef` (RKPPL's gathers).
    if callee isa GlobalRef
        r = _nonalloc_resolve_const(callee.mod, callee.name)
        r === nothing && return nothing
        return (something(r), callee)
    end
    callee isa Expr && callee.head === :. && length(callee.args) == 2 &&
        callee.args[2] isa QuoteNode || return nothing
    owner = if callee.args[1] isa Symbol
        r = _nonalloc_resolve_const(mod, callee.args[1])
        if r === nothing
            return nothing
        end
        something(r)
    else
        r = _nonalloc_resolve_function(mod, callee.args[1])
        if r === nothing
            return nothing
        end
        first(r)
    end
    owner isa Module || return nothing
    name = callee.args[2].value
    name isa Symbol && isdefined(owner, name) && isconst(owner, name) ||
        return nothing
    (getglobal(owner, name), GlobalRef(owner, name))
end

function _nonalloc_undotted(s::Symbol)
    str = String(s)
    length(str) > 1 && startswith(str, '.') || return nothing
    s in (:.., :(...)) && return nothing
    Symbol(str[2:end])
end

# --- fused-source decomposition --------------------------------------------

# The `@traceable` calls being decomposed.
struct _ActiveHelpers
    # Their signatures, outermost first.
    signatures::Vector{Any}
    # How many calls of a helper within its outermost one counted up in their
    # types (`_traceable_outgrown!`).
    climbs::IdDict{Method,Int}
    # An earlier operand still has to run inside the enclosing expression.
    pending_operand::Bool
end
_ActiveHelpers() = _ActiveHelpers(Any[], IdDict{Method,Int}(), false)

struct _FusedDecomposition
    mod::Module
    # What each name of the source stands for. `nothing`, with the type `Any`, for a name of
    # its own that has no value the program can read there (`_unset_names!`).
    argmap::Dict{Symbol,Any}
    argtypes::Dict{Symbol,Any}
    stmts::Vector{Any}
    ops::Vector{Any}
    caches::Vector{Any}
    offset::Int
    cache_apply::Any
    # Inside a body with loops (`_decompose_body!`): the operands, with their
    # types, that every array made there is checked against. `nothing` outside.
    guards::Union{Nothing,Vector{Tuple{Any,Any}}}
    # The `@traceable` calls being decomposed. A helper that calls itself keeps
    # its plain call, at once with the same signature and after a few calls with
    # ever larger ones (`_traceable_outgrown!`). `nothing` when only the type of
    # an expression is asked for, which decomposes no helper.
    active::Union{Nothing,_ActiveHelpers}
    # Callers pass values inference cannot type (`_field`).
    _FusedDecomposition(mod, argmap, argtypes, stmts, ops, caches, offset, cache_apply,
                        guards, active) =
        new(_field(Module, mod), _field(Dict{Symbol,Any}, argmap),
            _field(Dict{Symbol,Any}, argtypes), _field(Vector{Any}, stmts),
            _field(Vector{Any}, ops), _field(Vector{Any}, caches), _field(Int, offset),
            cache_apply, _field(Union{Nothing,Vector{Tuple{Any,Any}}}, guards),
            _field(Union{Nothing,_ActiveHelpers}, active))
end
_FusedDecomposition(mod, argmap, argtypes, stmts, ops, caches, offset, cache_apply) =
    _FusedDecomposition(mod, argmap, argtypes, stmts, ops, caches, offset, cache_apply,
                        nothing, _ActiveHelpers())

function _emit_step!(ctx::_FusedDecomposition, op, ::Type{T}, args...) where {T}
    push!(ctx.ops, op)
    push!(ctx.caches, _nonalloc_slot(op, T))
    j = ctx.offset + length(ctx.ops)
    tmp = gensym(:step)
    push!(ctx.stmts, Expr(:(=), tmp, _step_call(j, args...)))
    tmp
end

# The static type of a constant the program names or holds: `Type{Float64}`
# for the type `Float64`, as inference types the constant in the call itself.
# Its `typeof`, `DataType`, describes every type: `floatmin(Float64)` and
# `Float64.(x .>= y)` inferred `Any` that way, and their steps kept `Ref{Any}`
# slots that the program read back untyped.
_nonalloc_constant_type(value) = Core.Typeof(value)

# Decompose one source node. Returns `(expr, statictype)` or `nothing` when
# the node is outside the supported grammar (the caller then falls back to the
# whole-recipe cache step). `allow_lazy_broadcast` keeps a dotted child lazy
# inside an enclosing dotted call, preserving Julia's dot fusion exactly.
function _decompose(ctx::_FusedDecomposition, node, allow_lazy_broadcast::Bool,
                    fuse_scale::Bool = true)
    if node isa Symbol
        if haskey(ctx.argmap, node)
            _name_unset(ctx, node) && return nothing
            return (ctx.argmap[node], get(ctx.argtypes, node, Any))
        end
        resolved = _nonalloc_resolve_const(ctx.mod, node)
        resolved === nothing && return nothing
        return (GlobalRef(ctx.mod, node), _nonalloc_constant_type(something(resolved)))
    end
    # A generated source's global by `GlobalRef` (`LinearAlgebra.I`): the
    # constant it names, as a bare name resolves above.
    if node isa GlobalRef
        resolved = _nonalloc_resolve_const(node.mod, node.name)
        resolved === nothing && return nothing
        return (node, _nonalloc_constant_type(something(resolved)))
    end
    # A quoted symbol is the symbol, which may choose the method of a call.
    node isa Expr || return (node, _nonalloc_constant_type(node isa QuoteNode ? node.value : node))
    # `Val` of a literal, such as an argument that selects a helper's method, or the
    # exponent of a literal power that is lowered already (`_decompose_broadcast`).
    literal = _val_literal(ctx.mod, node, ctx.argmap)
    literal === nothing ||
        return (Expr(:call, GlobalRef(Base, :Val), literal), _literal_val_type(literal))
    if node.head === :vcat && !any(a -> Meta.isexpr(a, :row) || Meta.isexpr(a, :...), node.args)
        return _decompose_call(ctx, GlobalRef(@__MODULE__, :_native_vcat), node.args)
    end
    # A vector literal of numbers fills a buffer; any other literal keeps the
    # whole-recipe fallback.
    _nonalloc_vect_operand(node) && return _decompose_vcat_numbers(ctx, Any[node])
    if node.head === :call && !isempty(node.args)
        callee = node.args[1]
        callee isa QuoteNode && callee.value isa _KernelPreparedChild &&
            return _decompose_child(ctx, callee.value, node.args[2:end])
        # A spliced kernel can name its operation by value. It is already
        # resolved in the child, even if the caller binds the name differently.
        callee isa QuoteNode && callee.value isa Function &&
            return _decompose_call_resolved(ctx, callee, callee.value, callee, node.args[2:end])
        names = _named_tuple_constructor(callee)
        names === nothing || length(node.args) != 2 ||
            return _decompose_named_tuple(ctx, names, node.args[2])
        callee isa Symbol || callee isa Expr || callee isa GlobalRef ||
            return nothing
        callee isa Symbol ||
            _nonalloc_resolve_function(ctx.mod, callee) !== nothing ||
            return nothing
        base = callee isa Symbol ? _nonalloc_undotted(callee) : nothing
        base === nothing ||
            return _decompose_broadcast(ctx, base, node.args[2:end],
                                        allow_lazy_broadcast, fuse_scale)
        return _decompose_call(ctx, callee, node.args[2:end])
    end
    # Postfix `'` parses as `Expr(:')` and `.'` as `Expr(:.')` — unary
    # operator-expression heads, not `:call`s with an operator callee. Route
    # them through the ordinary call path under their exact Base names.
    (node.head === Symbol("'") || node.head === Symbol(".'")) &&
        length(node.args) == 1 &&
        return _decompose_call(ctx,
            node.head === Symbol("'") ? :adjoint : :transpose,
            Any[node.args[1]])
    if node.head === :ref && length(node.args) == 2 && allow_lazy_broadcast
        gather = _decompose_index_gather(ctx, node.args[1], node.args[2])
        gather === nothing || return gather
    end
    node.head === :ref && length(node.args) >= 2 &&
        return _decompose_getindex(ctx, node.args[1], node.args[2:end])
    node.head === :. && length(node.args) == 2 &&
        return _decompose_dotcall(ctx, node.args[1], node.args[2],
                                  allow_lazy_broadcast, fuse_scale)
    (node.head === :if || node.head === :elseif) && 2 <= length(node.args) <= 3 &&
        return _decompose_branch(ctx, node)
    node.head === :tuple && return _decompose_tuple(ctx, node)
    if node.head === :comprehension || node.head === :typed_comprehension
        d = _decompose_comprehension(ctx, node)
        return d === nothing ? _decompose_collection(ctx, node) : d
    end
    nothing
end

# A tuple `(a, b)` of plain values, as a helper returns several results
# (`return z, l, lr`): its values decomposed in order, each evaluated once where
# the tuple is built. A named tuple (`(; a, b = x)`, `(a = 1,)`) is that tuple
# with names. A splat, or a value of an abstract type, is outside the grammar.
function _decompose_tuple(ctx::_FusedDecomposition, node::Expr)
    named = _named_tuple_values(node)
    if named !== nothing
        names, values = named
        d = _decompose_tuple(ctx, Expr(:tuple, values...))
        d === nothing && return nothing
        return (Expr(:call, Expr(:curly, GlobalRef(Core, :NamedTuple),
                                 Expr(:tuple, _runtime_map(QuoteNode, names)...)), d[1]),
                NamedTuple{Tuple(names),d[2]})
    end
    any(a -> a isa Expr && a.head in (:(=), :..., :parameters, :kw), node.args) &&
        return nothing
    decomposed = _decompose_arguments(ctx, node.args)
    decomposed === nothing && return nothing
    args, types = decomposed
    all(t -> t isa Type && isconcretetype(t), types) || return nothing
    (Expr(:tuple, args...), Tuple{types...})
end

# `NamedTuple{names}(values)` of a tuple, as a call of a kernel with several
# results is spelled.
function _named_tuple_constructor(callee)
    Meta.isexpr(callee, :curly, 2) && Meta.isexpr(callee.args[2], :tuple) || return nothing
    callee.args[1] == GlobalRef(Core, :NamedTuple) ||
        callee.args[1] == Expr(:., :Core, QuoteNode(:NamedTuple)) || return nothing
    names = callee.args[2].args
    all(name -> name isa QuoteNode && name.value isa Symbol, names) || return nothing
    Tuple(name.value for name in names)
end
function _decompose_named_tuple(ctx::_FusedDecomposition, names::Tuple, node)
    d = _decompose(ctx, node, false)
    d === nothing && return nothing
    value, T = d
    T isa DataType && isconcretetype(T) && T <: Tuple && fieldcount(T) == length(names) || return nothing
    (Expr(:call, Expr(:curly, GlobalRef(Core, :NamedTuple), Expr(:tuple, map(QuoteNode, names)...)), value),
     NamedTuple{names,T})
end

# The names and the values of a named tuple's syntax, or `nothing` for a tuple
# without names and for one with a splat or a repeated name.
function _named_tuple_values(node::Expr)
    entries = length(node.args) == 1 && Meta.isexpr(node.args[1], :parameters) ?
        node.args[1].args : node.args
    names, values = Symbol[], Any[]
    for a in entries
        if Meta.isexpr(a, (:(=), :kw), 2) && a.args[1] isa Symbol
            push!(names, a.args[1])
            push!(values, a.args[2])
        elseif a isa Symbol && entries !== node.args
            push!(names, a)
            push!(values, a)
        else
            return nothing
        end
    end
    isempty(names) || !allunique(names) ? nothing : (names, values)
end

# `if c; a; else; b; end`, as an authored branch (`_KernelBranch`) spells it:
# the condition, then each arm decomposed into statements of its own, which
# run only when the arm is taken. A missing `else` arm is `nothing`. A name that
# the condition or an arm sets belongs to the whole source, as in Julia, but its
# value stays in that part (`_decompose_arm`): the arms cannot read one that the
# condition sets, nor what follows the branch one that any part sets.
function _decompose_branch(ctx::_FusedDecomposition, node::Expr)
    marks = (length(ctx.ops), length(ctx.caches))
    parts = Any[]
    types = Any[]
    for (i, part) in enumerate(node.args)
        d = _decompose_arm(ctx, part)
        if d === nothing
            resize!(ctx.ops, marks[1])
            resize!(ctx.caches, marks[2])
            return nothing
        end
        push!(parts, d[1])
        # An arm that throws (an argument check's `else throw(...)`) returns
        # no value, so the branch has the other arms' type.
        i == 1 || d[2] === Any && _nonalloc_throws(ctx, part) || push!(types, d[2])
        i == 1 && _unset_names!(ctx, _body_assigned!(Symbol[], part))
    end
    _unset_names!(ctx, _body_assigned!(Symbol[], node))
    length(node.args) == 2 && push!(types, Nothing)
    (Expr(node.head, parts...), isempty(types) ? Any : Union{types...})
end

# From here on `names` hide what the module calls so, and have no value that the program
# can read: an expression that reads one is outside the grammar.
function _unset_names!(ctx::_FusedDecomposition, names)
    for name in names
        ctx.argmap[name], ctx.argtypes[name] = nothing, Any
    end
end
_name_unset(ctx::_FusedDecomposition, name) = ctx.argmap[name] === nothing && get(ctx.argtypes, name, Any) !== Nothing
# The names that `source` assigns, before it runs. Those that are arguments have a value.
_unset_locals!(ctx::_FusedDecomposition, source) =
    _unset_names!(ctx, filter(name -> !haskey(ctx.argmap, name), _body_assigned!(Symbol[], source)))

# Whether an arm's value is a call that never returns, whatever its arguments are:
# `throw`, `error`, or a helper that ends with one of them.
function _nonalloc_throws(ctx::_FusedDecomposition, ex)
    lines = _nonalloc_straight_line(ex)
    lines === nothing && return false
    final = lines[2]
    final isa Expr && final.head === :call && !isempty(final.args) || return false
    callee = final.args[1]
    callee isa Symbol && haskey(ctx.argmap, callee) && return false
    # A name that the arm itself sets hides the function of the module. Only a
    # `Symbol` is looked up: a lookup of a value of unknown type among Symbols is
    # compiled anew when a package defines `==` or `isequal` with a Symbol.
    callee isa Symbol && callee in _nonalloc_mentions!(Set{Symbol}(), Expr(:block, lines[1]...)) && return false
    resolved = _nonalloc_resolve_function(ctx.mod, callee)
    resolved === nothing && return false
    any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), final.args) && return false
    _inferred_return_type(first(resolved), ntuple(_ -> Any, length(final.args) - 1)) === Union{}
end

# One arm (or condition) of a branch as a block of its own statements and its
# value. Its names stay inside it.
function _decompose_arm(ctx::_FusedDecomposition, ex)
    lines = _nonalloc_straight_line(ex)
    lines === nothing && return nothing
    statements, final = lines
    arm = _FusedDecomposition(ctx.mod, copy(ctx.argmap), copy(ctx.argtypes),
                              Any[], ctx.ops, ctx.caches, ctx.offset,
                              ctx.cache_apply, ctx.guards, ctx.active)
    all(st -> _decompose_traced_statement!(arm, st), statements) || return nothing
    d = _decompose(arm, final, false)
    d === nothing && return nothing
    (isempty(arm.stmts) ? d[1] : Expr(:block, arm.stmts..., d[1]), d[2])
end

# `f.(args)` parses as `Expr(:., f, Expr(:tuple, ...))` — unlike operator-dot
# `a .+ b`, which is a `:call` with a dotted callee. Same broadcast
# semantics, same treatment; `f` may be a bare name or a module-qualified
# path. A Cholesky property such as `cholesky(Symmetric(A)).L` reads the
# factor after the reusable step. Leave that property access to Julia so
# each LinearAlgebra version retains its own triangle and wrapper semantics.
function _decompose_dotcall(ctx::_FusedDecomposition, func, tup,
                             allow_lazy_broadcast::Bool, fuse_scale::Bool)
    if tup isa QuoteNode && tup.value isa Symbol
        operand = _decompose(ctx, func, false)
        operand === nothing && return nothing
        value, T = operand
        # A field of a bundle (`D.nmat`: a named tuple, or an immutable struct
        # whose `getproperty` reads its fields) is the value it holds, read
        # where the helper reads it, as are a factorization's properties.
        _nonalloc_field_bundle(T, tup.value) &&
            return (Expr(:., value, tup), fieldtype(T, tup.value))
        T isa Type && T <: LinearAlgebra.Cholesky || return nothing
        property_type = _static_type(_nonalloc_property, T, Val{tup.value})
        return (Expr(:., value, tup), property_type)
    end
    tup isa Expr && tup.head === :tuple || return nothing
    if func isa Symbol
        return _decompose_broadcast(ctx, func, tup.args, allow_lazy_broadcast, fuse_scale)
    end
    rf = _nonalloc_resolve_function(ctx.mod, func)
    rf === nothing && return nothing
    _decompose_broadcast(ctx, rf[1], rf[2], tup.args, allow_lazy_broadcast;
                         fuse_scale, literal_power = _kernel_literal_power(func, tup.args))
end

@inline _nonalloc_property(x, ::Val{field}) where {field} = getproperty(x, field)
_nonalloc_field_bundle(T, name) = T isa DataType && isconcretetype(T) && isstructtype(T) &&
    !ismutabletype(T) && hasfield(T, name) && isconcretetype(fieldtype(T, name)) &&
    (T <: NamedTuple || _update_plain_properties(T))

# In `first(x) + helper(x)`, expanding a default of `helper` into a statement
# would run it before `first(x)` if that call is still inline. Keep the helper
# call inline too. The restriction follows nested operands, and ends with the
# argument list. A value already computed into a temporary needs no such care.
function _after_operand(ctx::_FusedDecomposition, value)
    active = ctx.active
    (value isa Expr && active !== nothing && !active.pending_operand) || return ctx
    _FusedDecomposition(ctx.mod, ctx.argmap, ctx.argtypes, ctx.stmts, ctx.ops, ctx.caches,
                        ctx.offset, ctx.cache_apply, ctx.guards,
                        _ActiveHelpers(active.signatures, active.climbs, true))
end

function _decompose_arguments(ctx::_FusedDecomposition, rawargs; dotted = nothing, fuse_scale = nothing)
    args = Any[]
    types = Any[]
    for (i, raw) in enumerate(rawargs)
        i === 1 || (ctx = _after_operand(ctx, last(args)))
        d = fuse_scale === nothing ? _decompose(ctx, raw, i === dotted) :
            _decompose_broadcast_operand(ctx, raw, fuse_scale)
        d === nothing && return nothing
        push!(args, d[1])
        push!(types, d[2])
    end
    (args, types)
end

# A call through a port resolves as a call by name when the port's static type
# is a singleton function type (`_singleton_callable`): the program's
# signature and input checks admit no other value, as inference bounds a
# computed one. The emitted code still reads the port. Any other port, a
# closure with captures included, returns `nothing`: its call keeps the
# whole-recipe step.
function _nonalloc_port_function(ctx::_FusedDecomposition, name::Symbol)
    f = _singleton_callable(get(ctx.argtypes, name, Any))
    f === nothing ? nothing : (f, ctx.argmap[name])
end

function _decompose_call(ctx::_FusedDecomposition, callee::Symbol, rawargs)
    rf = haskey(ctx.argmap, callee) ? _nonalloc_port_function(ctx, callee) :
        _nonalloc_resolve_function(ctx.mod, callee)
    rf === nothing && return nothing
    _decompose_call_resolved(ctx, callee, rf[1], rf[2], rawargs)
end

function _decompose_call(ctx::_FusedDecomposition, callee, rawargs)
    rf = _nonalloc_resolve_function(ctx.mod, callee)
    rf === nothing && return nothing
    _decompose_call_resolved(ctx, callee, rf[1], rf[2], rawargs)
end

function _decompose_call_resolved(ctx::_FusedDecomposition, callee, f, fref,
                                  rawargs, lazy_scale::Bool = false)
    if f === Base.collect
        node = Expr(:call, callee, rawargs...)
        d = _decompose_comprehension(ctx, node)
        d === nothing && (d = _decompose_collection(ctx, node))
        d === nothing || return d
    end
    if f === stack && length(rawargs) == 1 && !Meta.isexpr(only(rawargs), :parameters)
        d = _decompose_stack(ctx, only(rawargs))
        d === nothing || return d
    end
    # Scalar sum with runtime `init` keeps the exact keyword call, while its
    # array operands can use the ordinary reusable steps. Dimensional
    # reductions use `_RowReduceStep` below. Other keyword shapes retain the
    # whole-recipe fallback.
    kwargs = nothing
    positional = rawargs
    if !isempty(rawargs) && rawargs[1] isa Expr &&
       rawargs[1].head === :parameters
        kwargs = rawargs[1].args
        positional = _runtime_call(getindex, rawargs, 2:length(rawargs))::Array
        if f === Base.sum && length(kwargs) == 1 &&
           Meta.isexpr(only(kwargs), :kw, 2) && only(kwargs).args[1] === :init
            args = Any[]
            types = Any[]
            # Julia evaluates positional operands before keywords. Bind each
            # operand here so a step inside `init` cannot run ahead of it.
            for raw in positional
                d = _decompose(ctx, raw, false)
                d === nothing && return nothing
                expr, T = _traced_value!(ctx, d)
                push!(args, expr)
                push!(types, T)
            end
            init = _decompose(ctx, only(kwargs).args[2], false)
            init === nothing && return nothing
            kwtype = NamedTuple{(:init,),Tuple{init[2]}}
            T = _static_type(Core.kwcall, kwtype, _nonalloc_constant_type(f), types...)
            isconcretetype(T) && isbitstype(T) || return nothing
            return (Expr(:call, fref,
                Expr(:parameters, Expr(:kw, :init, init[1])), args...), T)
        end
        kwargs = Any[_written_axis(ctx, kw) for kw in kwargs]
        for kw in kwargs
            kw isa Expr && kw.head === :kw && length(kw.args) == 2 &&
                kw.args[1] === :dims || return nothing
        end
    end
    if kwargs !== nothing && f === Base.dropdims && length(kwargs) == 1 &&
       length(positional) == 1
        dims = _nonalloc_dims_const(only(kwargs))
        dims === nothing && return nothing
        d = _decompose(ctx, only(positional), false)
        d === nothing && return nothing
        # Keep Base's singleton check and its alias to the operand. The
        # reduction inside dropdims can now fill its own destination.
        return (Expr(:call, fref, Expr(:parameters, only(kwargs)), d[1]),
                _static_dims_type(f, something(dims), d[2]))
    end
    if kwargs !== nothing && (f === Base.cumsum || f === Base.cumprod) &&
       length(positional) == 1
        # A running sum or product along a constant axis fills its own buffer.
        dimsval = _nonalloc_dims_const(only(kwargs))
        dimsval === nothing && return nothing
        axis = something(dimsval)
        axis isa Int || return nothing
        fused = _decompose_scan_operand(ctx, f, axis, only(positional))
        fused === nothing || return fused
        fused = _decompose_comprehension(ctx, only(positional); scan = (f, axis))
        fused === nothing || return fused
        decomposed = _decompose_arguments(ctx, positional)
        decomposed === nothing && return nothing
        args, types = decomposed
        length(types) == 1 && types[1] isa Type || return nothing
        T = _static_dims_type(f, axis, only(types))
        T isa DataType && isconcretetype(T) && T <: Array || return nothing
        # Base defines `cumsum(v)` of a vector as `cumsum(v; dims = 1)`, so both
        # run the one step that fills a vector through the registered `cumsum!`
        # (pairwise for floats, unlike the matrix loop) or `cumprod!`.
        axis == 1 && only(types) <: AbstractVector &&
            _nonalloc_destination(ctx.cache_apply, f, T, types) &&
            return (_emit_step!(ctx, f, T, args...), T)
        return (_emit_step!(ctx, _AccumulateStep(f, axis), T, args...), T)
    end
    if kwargs !== nothing && f === LogExpFunctions.logsumexp && length(positional) == 1 &&
       isdefined(LogExpFunctions, :_logsumexp_onepass_op)
        # LogExpFunctions' own two stages, each into a buffer of its own: the
        # one-pass reduction to pairs, then `first(r) + log1p(last(r))`.
        dimsval = _nonalloc_dims_const(only(kwargs))
        dimsval === nothing && return nothing
        decomposed = _decompose_arguments(ctx, positional)
        decomposed === nothing && return nothing
        args, types = decomposed
        A = only(types)
        A isa DataType && isconcretetype(A) && A <: Array{<:Base.IEEEFloat} ||
            return nothing
        pass = _LogSumExpPass(something(dimsval))
        R = _static_type(pass, A)
        T = _static_dims_type(f, pass.dims, A)
        all(S -> S isa DataType && isconcretetype(S) && S <: Array, (R, T)) ||
            return nothing
        pairs = _emit_step!(ctx, pass, R, args...)
        lanes(g, xs...) = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted),
                               GlobalRef(Base, g), xs...)
        finish = lanes(:+, lanes(:first, pairs), lanes(:log1p, lanes(:last, pairs)))
        return (_emit_step!(ctx, _MaterializeStep(), T, finish), T)
    end
    if kwargs !== nothing && (f === Base.any || f === Base.all)
        dimsval = _nonalloc_dims_const(only(kwargs))
        dimsval === nothing && return nothing
        return _decompose_truth(ctx, f, something(dimsval), positional)
    end
    if kwargs !== nothing && length(positional) == 1 &&
       (f === Base.argmin || f === Base.argmax || f === Base.findmin || f === Base.findmax)
        dimsval = _nonalloc_dims_const(only(kwargs))
        dimsval === nothing && return nothing
        return _decompose_positions(ctx, f, something(dimsval), only(positional))
    end
    if kwargs !== nothing
        f === Base.sum || f === Base.prod ||
            f === Base.minimum || f === Base.maximum || return nothing
        # `sum(abs2, X; dims)` calls `abs2` on each entry it adds.
        g = identity
        if length(positional) == 2
            g = first(positional)
            g isa Symbol && haskey(ctx.argmap, g) && return nothing
            entrywise = _nonalloc_resolve_function(ctx.mod, g)
            entrywise !== nothing && first(entrywise) isa _EntrywiseFunction || return nothing
            g = first(entrywise)
        end
        length(positional) in (1, 2) || return nothing
        dimsval = _nonalloc_dims_const(only(kwargs))
        dimsval === nothing && return nothing
        # A dimensional reduction retains singleton axes, including when
        # its operand already has just one entry.
        decomposed = _decompose_arguments(ctx, Any[last(positional)])
        decomposed === nothing && return nothing
        args, types = decomposed
        length(types) == 1 && types[1] isa Type || return nothing
        g === identity || types[1] <: Array{<:Base.IEEEFloat} || return nothing
        D = something(dimsval)
        step = _RowReduceStep(f, D, g)
        T = g === identity ? _static_dims_type(f, D, only(types)) : _static_type(step, only(types))
        T isa DataType && isconcretetype(T) && T <: AbstractArray ||
            return nothing
        return (_emit_step!(ctx, step, T, args...), T)
    end
    rawargs = positional
    f === Base.vcat && any(_nonalloc_vect_operand, rawargs) &&
        return _decompose_vcat_numbers(ctx, rawargs)
    if (f === Base.sum || f === Base.prod ||
        f === Base.minimum || f === Base.maximum) && length(rawargs) == 1
        reduced = _decompose_singleton_reduction(ctx, f, rawargs[1])
        reduced !== nothing && return reduced
    end
    product = length(rawargs) == 2 && _scale_operator(f)
    # Keep a dotted operand available for fusion, but check dispatch on the
    # type the original (undotted) call receives. Visit each operand once:
    # trying the product and then decomposing the same arguments again makes
    # preparation exponential in the depth of nested multiplications.
    # With two dotted operands preserve the original materialization order.
    dotted = if product
        left, right = _cell_dotted(rawargs[1]), _cell_dotted(rawargs[2])
        left == right ? nothing : left ? 1 : 2
    end
    decomposed = _decompose_arguments(ctx, rawargs; dotted)
    decomposed === nothing && return nothing
    args, types = decomposed
    f === (^) && _name_exponent!(ctx, callee, rawargs, args)
    BT = dotted === nothing ? nothing : types[dotted]
    _gives_one_result(BT) && return nothing
    dotted === nothing || (types[dotted] = _static_type(Base.Broadcast.materialize, BT))
    # `n^-1` of an integer `n` is a float, and `n^p` is not.
    T = _kernel_literal_power(fref, args) ?
        _static_type(Base.literal_pow, _nonalloc_constant_type(f), first(types), Val{last(args)}) :
        _static_type(f, types...)
    if (product || f === Base.zero) && T isa DataType && isconcretetype(T) && T <: Array
        op = _scalar_array_op(f, types)
        if op !== nothing
            scaled = _decompose_scalar_array(ctx, op, args, types, T, dotted, BT, lazy_scale)
            scaled === nothing || return scaled
        end
    end
    if dotted !== nothing
        # A matrix product, a specialized method, or incompatible broadcast
        # styles need the materialized operand as in the authored call.
        args[dotted] = _materialize_broadcast!(ctx, args[dotted], types[dotted])
    end
    _nonalloc_is_lazy(f) && return (Expr(:call, fref, args...), T)
    # A reduction of a vector broadcast reads it through a view
    # (`_reduced_broadcast_view`). A matrix broadcast's reduction may instead
    # join a row sweep (`_sweep_link`), which reads the step's result itself.
    if (f === Base.sum || f === Base.prod ||
        f === Base.minimum || f === Base.maximum) && length(args) == 1 &&
            isconcretetype(T) && isbitstype(T) &&
            only(types) isa DataType && only(types) <: Vector
        bc = _reduced_broadcast(ctx, only(args))
        bc === nothing || return (Expr(:call, fref, Expr(:call,
            GlobalRef(@__MODULE__, :_reduced_broadcast_view), only(args), bc)), T)
    end
    # A vector literal of numbers (`[w, 1 - w]`, which RKPPL computes once for
    # the cells that share it) is `vcat` of those numbers: the same element
    # type and values, filled into a buffer as `_decompose_vcat_numbers` fills
    # a literal operand of `vcat`.
    if f === Base.vect && !isempty(types) &&
            all(t -> t isa Type && isconcretetype(t) && t <: Number, types) &&
            T isa DataType && isconcretetype(T) && T <: Vector && isbitstype(eltype(T)) &&
            _static_type(_native_vcat, types...) === T
        return (_emit_step!(ctx, _ConcatenateStep(_native_vcat), T, args...), T)
    end
    wrap = _row_product_wrapper(f, types)
    if wrap !== nothing
        buffer = _emit_step!(ctx, _row_product_parent, Vector{eltype(types[1])}, args...)
        return (Expr(:call, wrap, buffer), T)
    end
    bits = isconcretetype(T) && isbitstype(T)
    dest_op = _nonalloc_destination_op(f, types)
    if bits || T isa DataType && isconcretetype(T) && !ismutabletype(T)
        # An immutable value owns no reusable buffer: a cache step would only
        # store it back through the passthrough fallback, so emit the
        # construction inline exactly as the fused closure would run it. This
        # covers wrapper structs, tuples, and other immutable constructors;
        # mutable results (arrays, refs, dicts) keep their cache steps below.
        # A registered destination method of an immutable result fills the
        # buffers it holds (RKPPL's simplex and its log-Jacobian), and a
        # `@traceable` helper's body may build arrays of its own (an
        # `MvNormal` density's factor).
        !bits && _nonalloc_destination(ctx.cache_apply, dest_op, T, types) &&
            return (_emit_step!(ctx, dest_op, T, args...), T)
        traced = _decompose_traceable(ctx, f, args, types)
        traced === nothing || return traced
        return (Expr(:call, fref, args...), T)
    end
    T isa Type || return nothing
    # A plate of dense rows has a runtime number of operands. Keep the
    # collection intact so the destination can be filled in one loop.
    if f === Base.reduce && length(types) == 2 && types[1] === typeof(vcat) &&
            T isa DataType && isconcretetype(T) && T <: Vector{<:_NativeBroadcastNumber} &&
            types[2] === Vector{T}
        return (_emit_step!(ctx, _ConcatenateStep(f), T, args...), T)
    end
    # A reader of a composed value can arrive as native source, with
    # _native_hcat joining the dense matrices its slices produced. An
    # operand with a user-defined element or index can have its own hcat.
    (f === Base.vcat || f === Base.hcat ||
     (f === _native_hcat && T isa DataType && isconcretetype(T) &&
      T <: Matrix{<:_NativeBroadcastNumber} && !isempty(types) &&
      all(t -> t isa DataType && isconcretetype(t) && t <: _BufferedHcatOperand &&
          (t <: _NativeBroadcastNumber || _julia_array(t)), types)) ||
     (f === _native_vcat && T <: Vector && isbitstype(eltype(T)) &&
      all(t -> t isa Type && t <: _NativeColumnOperand, types))) &&
        return (_emit_step!(ctx, _ConcatenateStep(f), T, args...), T)
    f === _collect_entries && return _decompose_collect_entries(ctx, args, types)
    (f === Base.zeros || f === Base.ones) &&
        ((args, types) = _fill_dimensions(ctx, args, types))
    made = _decompose_body_array(ctx, f, args, types, T)
    made === nothing || return made
    if f === Base.zeros || f === Base.ones
        sizes = _fill_sizes(args, types, T)
        if sizes !== nothing
            _fill_type!(ctx, args, types, T)
            return (_emit_step!(ctx, _FillConstructorStep(f, eltype(T)), T, first(sizes)...), T)
        end
    end
    if f === Base.:* || f === _native_mul
        length(types) == 2 &&
            all(t -> t isa Type && isconcretetype(t) &&
                     t <: AbstractVecOrMat, types) ||
            return nothing
        return (_emit_step!(ctx, _MatMulStep(), T, args...), T)
    end
    if f === _native_broadcast_materialize && length(args) == 1 &&
       T isa DataType && isconcretetype(T) && T <: Array && !_gives_one_result(only(types))
        return (_emit_step!(ctx, _MaterializeStep(), T, args...), T)
    end
    # A triangular solve fills its buffer with the values of the authored call.
    # The in-place layer solves any other matrix through `lu`, where `\` may
    # choose another factorization, so those keep the whole-recipe fallback.
    if f === Base.:\ || f === Base.:/
        dest_op isa _SolveStep && _triangular_solve(f, types...) &&
            _nonalloc_destination(ctx.cache_apply, dest_op, T, types) || return nothing
        return (_emit_step!(ctx, dest_op, T, args...), T)
    end
    _nonalloc_destination(ctx.cache_apply, f, T, types) &&
        return (_emit_step!(ctx, f, T, args...), T)
    # A `@traceable` helper decomposes as its recorded source over these
    # arguments, as other source-reading compilers translate it.
    traced = _decompose_traceable(ctx, f, args, types)
    traced === nothing || return traced
    # A call without a destination-passing method returns its own result,
    # which may alias an argument: run it inline, never as a cache step.
    (Expr(:call, fref, args...), T)
end

# Julia calls `literal_pow` for an integer exponent that the source writes, as in `x^-1`, and
# `^` for a name that holds one, as in `x^p` with `p = -1`. A name of a helper can stand for
# the integer itself here. The call then gets a name again, or Julia would take it for `x^-1`.
function _name_exponent!(ctx::_FusedDecomposition, callee, rawargs, args)
    length(args) == 2 && args[2] isa Int && !_kernel_literal_power(callee, rawargs) || return
    name = gensym(:exponent)
    push!(ctx.stmts, Expr(:(=), name, args[2]))
    args[2] = name
    nothing
end

# The operands of `zeros` and `ones` with sizes given as a tuple
# (`zeros(size(x))`) as one operand per dimension.
function _fill_dimensions(ctx::_FusedDecomposition, args, types)
    isempty(types) && return args, types
    D = last(types)
    D isa DataType && D <: Tuple{Vararg{Integer}} && isconcretetype(D) && fieldcount(D) > 0 ||
        return args, types
    dims, _ = _traced_value!(ctx, (last(args), D))
    (Any[args[1:end-1]..., (Expr(:call, GlobalRef(Core, :getfield), dims, i) for i in 1:fieldcount(D))...],
     Any[types[1:end-1]..., fieldtypes(D)...])
end

# The operands of `zeros` or `ones` that are sizes, and their types, for a call that
# gives an array of numbers of type `T`: all of them, or all but a leading element
# type, as in `zeros(eltype(x), n)`. `nothing` for any other call.
function _fill_sizes(args, types, T)
    T isa DataType && T <: Array && eltype(T) <: _NativeBroadcastNumber && !isempty(types) ||
        return nothing
    _type_value(first(types)) == eltype(T) && ((args, types) = (args[2:end], types[2:end]))
    !isempty(types) && all(t -> t isa Type && t <: Integer, types) &&
        T === Array{eltype(T),length(types)} ? (args, types) : nothing
end

# Whether `fill` of these argument types, with integer sizes or a tuple of them, runs
# Julia's own methods. An author may have written one for a type of their own, such as a
# size.
function _julias_fill(types)
    length(types) >= 2 && all(t -> t isa Type, types) || return false
    V, sizes = first(types), Tuple(types[2:end])
    tupled = length(sizes) == 1 && first(sizes) <: Tuple
    D = tupled ? first(sizes) : Tuple{sizes...}
    D <: Tuple{Vararg{Integer}} && isconcretetype(D) || return false
    ints = NTuple{fieldcount(D),Int}
    which(fill, Tuple{V,D}) === which(fill, Tuple{Any,ints}) &&
        (tupled || which(fill, Tuple{V,sizes...}) === which(fill, Tuple{Any,fieldtypes(ints)...}))
end

# The step of such a call takes no element type. One whose reading could fail, as in
# `zeros(typeof(x[1]), n)`, is read by a statement of its own before the step.
_fill_type!(ctx::_FusedDecomposition, args, types, T) =
    _type_value(first(types)) != eltype(T) || _fill_type_operand(first(args)) ||
    _traced_value!(ctx, (first(args), first(types)))

# A type, a name, or `eltype` or `typeof` of names and their fields.
const _FILL_TYPE_READS = Any[eltype, typeof, getfield, getproperty]
_fill_type_operand(ex) = !(ex isa Expr) ||
    ex.head === :. && _fill_type_operand(first(ex.args)) ||
    ex.head === :call && ex.args[1] isa GlobalRef && isdefined(ex.args[1].mod, ex.args[1].name) &&
    _identical_in(getglobal(ex.args[1].mod, ex.args[1].name), _FILL_TYPE_READS) &&
    all(_fill_type_operand, @view ex.args[2:end])

# The result type of `f(A; dims)` for an argument of type `A`, through a
# function barrier: a closure over a local the caller assigns more than once
# reads it from a box, which inference cannot see through.
_static_dims_type(f, dims, A) = _static_type(x -> f(x; dims), A)

# The authored body of the `@traceable` method that arguments of `types` call
# (`_traceable_source`), decomposed with its formals bound to the decomposed
# arguments and its globals resolved in its own module. Each argument is
# evaluated once, as in the call. `nothing`, with no step added, when the body
# is outside the grammar: the caller then runs the call itself.
function _decompose_traceable(ctx::_FusedDecomposition, f, args, types)
    all(t -> t isa Type, types) || return nothing
    ctx.active === nothing && return nothing
    signature = Tuple{Core.Typeof(f),types...}
    signatures = ctx.active.signatures
    any(S -> S === signature, signatures) && return nothing
    push!(signatures, signature)
    marks = (length(ctx.stmts), length(ctx.ops), length(ctx.caches))
    d = try
        _decompose_traceable_source(ctx, f, args, types)
    finally
        pop!(signatures)
    end
    d === nothing && return nothing
    if _converts_result(f, types, d[2])
        resize!(ctx.stmts, marks[1])
        resize!(ctx.ops, marks[2])
        resize!(ctx.caches, marks[3])
        return nothing
    end
    d
end

# Whether the call decomposed last in `active`, one of `method`, belongs to a
# recursion whose argument types only grow, such as
# `nest(x, acc, n) = n == 0 ? sum(x) : nest(x, (n, acc), n - 1)`. The values end
# it, but by the types alone there is always another signature to decompose. The
# call is left as it is
# - once its signature outgrows `_CODE_FINDINGS_MAX_GROWTH` of those it is
#   inside of, the rule the type audit follows such a recursion by
#   (`_code_outgrows`);
# - after `_TRACEABLE_MAX_CLIMBS` calls that count up in their types (`Val(1)`,
#   `Val(2)`, ...). The audit takes each signature once and allows 31 of these in
#   a row. A helper is decomposed at every call, so one that calls itself twice
#   would be decomposed 2^31 times. All calls inside the outermost one count.
# A recursion that ends by its types, such as one that takes a tuple apart, does
# not grow in this sense and is decomposed to its end.
function _traceable_outgrown!(active::_ActiveHelpers, method::Method)
    signatures = active.signatures
    inside = Any[]
    for i in 1:length(signatures)-1
        signatures[i] <: method.sig && push!(inside, signatures[i])
    end
    if isempty(inside)
        active.climbs[method] = 0
        return false
    end
    signature = last(signatures)
    length(inside) >= _CODE_FINDINGS_MAX_GROWTH &&
        _outgrown(method, signature, inside, false) >= _CODE_FINDINGS_MAX_GROWTH && return true
    _outgrown(method, signature, inside, true) > 0 || return false
    # The calls it is inside of may all be of a more specific method, which has its own count.
    (active.climbs[method] = get(active.climbs, method, 0) + 1) > _TRACEABLE_MAX_CLIMBS
end
const _TRACEABLE_MAX_CLIMBS = 32

# How many of the signatures `inside` the signature `signature` outgrows, with
# an `Int` counted by its value or not (`_code_signature_counts`).
function _outgrown(method::Method, @nospecialize(signature), inside::Vector{Any}, values::Bool)
    counts = _code_signature_counts(method, signature, values)
    n = 0
    for S in inside
        n += _code_outgrows(counts, _code_signature_counts(method, S, values))
    end
    n
end

# Whether a call of `f(x)::T` can convert the result of its body, of type `R`, which the
# recorded body does not say: the call then runs as written.
_converts_result(@nospecialize(f), types, @nospecialize(R)) =
    _recorded_source(_traceable_result, f, types) !== nothing &&
    !(R isa Type && isconcretetype(R) && R === _static_type(f, types...))

# What `registry` holds for the arguments' types: `nothing` without a record, `missing`
# where two records fit and neither is more specific. The method called may be one that
# has no record.
_recorded_source(registry, @nospecialize(f), types) = try
    registry(typeof(f), types...)
catch err
    err isa MethodError && err.f === registry ? missing : rethrow()
end

# The method that arguments of `types` call and its recorded source, or `nothing`.
# The source is the `@traceable` method's, and stands for the call only when that method is
# the one called:
# - A more specific plain method (a `Float64` specialization, say) can be.
# - So can another method for the values of an argument whose type is not known.
# - An author can define a method anew, also the shorter one that Julia makes for a default
#   argument: a record that is older than the method belongs to one that this has replaced.
function _called_traceable_source(@nospecialize(f), types, pending_operand)
    for registry in (_traceable_source, _traceable_default_source)
        pending_operand && registry === _traceable_default_source && continue
        source = _recorded_source(registry, f, types)
        # A record written by hand can hold less, as that of a FourierTools plan does.
        source isa Tuple && length(source) >= 4 || continue
        world = _task_world()
        signature = Tuple{typeof(f),types...}
        Base.isdispatchtuple(signature) || _one_method(signature, world) || return nothing
        called = Base._which(signature; world, raise = false)
        called === nothing && return nothing
        called.method.sig == source[4] || continue
        record = Base._which(Tuple{typeof(registry),Type{typeof(f)},(Type{T} for T in types)...}; world, raise = false)
        record !== nothing && record.method.primary_world >= called.method.primary_world || continue
        return called.method, source
    end
    nothing
end

# Whether every call of `signature`, whose types are not all known, reaches one method:
# no other one takes some of its values, and for none are two ambiguous.
function _one_method(@nospecialize(signature), world)
    ambiguous = Ref{Int32}(0)
    found = Base._methods_by_ftype(signature, nothing, -1, world, false,
                                   Ref(typemin(UInt)), Ref(typemax(UInt)), ambiguous)
    found !== nothing && length(found) == 1 && iszero(ambiguous[])
end

# How many defaults the method Julia made for a shorter call computes before it calls `f`
# again: all that are left, or the next one only when a default reads another argument that
# is left out. That call then takes another method. `0` where the method is not of this form.
function _defaults_passed(method::Method, given::Int)
    isdefined(method, :source) && method.source !== nothing || return 0
    code = Base.uncompressed_ast(method).code
    k = findlast(st -> Meta.isexpr(st, :call) && first(st.args) === Core.SlotNumber(1), code)
    k === nothing ? 0 : length(code[k].args) - 1 - given
end

# A shorter call of a helper with default arguments: the defaults are computed from the
# arguments given and passed on to `f`, as the method Julia made does. The call runs as
# written where a default
# - is an array or anything else that can be written into, since the helper may return it,
#   or its type is not known;
# - assigns a name: Julia computes the defaults in one scope, where the next one reads it;
# - reads a `where` parameter that has no value, or whose value the types known here do not
#   say.
function _decompose_default_call(ctx::_FusedDecomposition, @nospecialize(f), method, source, args, types)
    names, _, mod, _, statics, _, omitted = source
    defaults = _items(omitted)
    count = _defaults_passed(method, length(names))
    1 <= count <= length(defaults) || return nothing
    # Julia computes these together, where the names of the others are globals.
    count > 1 && _any_of(d -> _any_of(o -> _kernel_mentions(last(d), first(o)), defaults), defaults) &&
        return nothing
    _any_of(k -> _assigns_name(last(defaults[k])), 1:count) && return nothing
    known = Base.isdispatchtuple(Tuple{typeof(f),types...})
    parameters = Dict{Symbol,Any}()
    # Without `where` parameters the record holds `()`.
    wheres = statics isa NamedTuple ? _named_values(keys(statics), values(statics)) : Dict{Symbol,Any}()
    for (name, value) in wheres
        _any_of(k -> _kernel_mentions(last(defaults[k]), name), 1:count) || continue
        known && (value isa Type || isbits(value) && value !== nothing) || return nothing
        parameters[name] = value
    end
    marks = (length(ctx.stmts), length(ctx.ops), length(ctx.caches))
    given, passed_types = Any[], copy(_items(types))
    for (arg, T) in _zip(args, types)
        push!(given, first(_traced_value!(ctx, (arg, T))))
    end
    passed = copy(given)
    named(value) = (name = gensym(:default); push!(ctx.stmts, Expr(:(=), name, value)); name)
    d = nothing
    for k in 1:count+1
        if k > count
            d = _decompose_traceable(ctx, f, passed, passed_types)
            break
        end
        inner = _FusedDecomposition(mod, _named_values(names, given), _named_values(names, types),
                                    ctx.stmts, ctx.ops, ctx.caches, ctx.offset,
                                    ctx.cache_apply, ctx.guards, ctx.active)
        default = last(defaults[k])
        for (name, value) in parameters
            _kernel_mentions(default, name) || continue
            inner.argmap[name] = value isa Type ? value : named(value)
            inner.argtypes[name] = Core.Typeof(value)
        end
        default = _decompose(inner, default, false)
        default !== nothing && _default_type(default[2]) || break
        # An integer stays visible, as one given in the call does: it can be an axis.
        push!(passed, default[1] isa Int ? default[1] : named(default[1]))
        push!(passed_types, default[2])
    end
    if d === nothing
        resize!(ctx.stmts, marks[1])
        resize!(ctx.ops, marks[2])
        resize!(ctx.caches, marks[3])
    end
    d
end
# Whether `ex` holds an assignment, `a = b` or an update such as `a += b`.
_assigns_name(ex) = ex isa Expr &&
    (ex.head === :local || ex.head === :global || endswith(string(ex.head), '=') || _any_of(_assigns_name, ex.args))
# The types a default may have: known, and nothing of it can be written into.
_default_type(@nospecialize(T)) = T isa DataType &&
    (isbitstype(T) || T === Symbol || T === String || T.name === Type.body.name)

function _decompose_traceable_source(ctx::_FusedDecomposition, f, args, types)
    found = _called_traceable_source(f, types, ctx.active.pending_operand)
    found === nothing && return nothing
    called, source = found
    names, body, mod = source
    _traceable_outgrown!(ctx.active, called) && return nothing
    length(source) >= 7 && return _decompose_default_call(ctx, f, called, source, args, types)
    formal_types = _traceable_arguments(source, types, rest -> Tuple{rest...})
    formal_types === nothing && return nothing
    lines = _nonalloc_straight_line(body)
    lines === nothing && return nothing
    statements, body = lines
    marks = (length(ctx.stmts), length(ctx.ops), length(ctx.caches))
    bound = Any[]
    for arg in args
        if arg isa Symbol || arg isa GlobalRef || !(arg isa Expr)
            push!(bound, arg)
        else
            tmp = gensym(:traced_argument)
            push!(ctx.stmts, Expr(:(=), tmp, arg))
            push!(bound, tmp)
        end
    end
    # A Vararg formal is the tuple of the trailing arguments, as in the call.
    bound = _traceable_arguments(source, bound, rest -> begin
        tmp = gensym(:traced_varargs)
        push!(ctx.stmts, Expr(:(=), tmp, Expr(:tuple, rest...)))
        tmp
    end)
    bound_arguments = length(ctx.stmts) - marks[1]
    inner = _FusedDecomposition(mod, _named_values(names, bound), _named_values(names, formal_types),
                                ctx.stmts, ctx.ops, ctx.caches, ctx.offset,
                                ctx.cache_apply, ctx.guards, ctx.active)
    updated = _decompose_copy_update!(inner, statements, body, f, types, first(source),
                                      length(source) >= 5 ? keys(source[5]) : ())
    updated === nothing || return updated
    # A static parameter (`T[...]` in a helper `where {T}`) hides a module
    # constant of its name, which the grammar would read in its place.
    hidden = length(source) >= 5 && any(keys(source[5])) do name
        isdefined(mod, name) &&
            any(ex -> _kernel_mentions(ex, name), Any[statements..., body])
    end
    formals = (copy(inner.argmap), copy(inner.argtypes))
    # A loop or a store ends the attempt below. Found first, so that each helper
    # called before it is decomposed once, not once per attempt at every level
    # of nested helpers.
    straight = !any(st -> Meta.isexpr(st, (:for, :while, :(+=), :(-=), :(*=), :(/=))) ||
                          Meta.isexpr(st, :(=), 2) && Meta.isexpr(st.args[1], :ref), statements)
    hidden || !straight || _unset_locals!(inner, Expr(:block, statements..., body))
    d = !hidden && straight && all(st -> _decompose_traced_statement!(inner, st), statements) ?
        _decompose(inner, body, false) : nothing
    d === nothing || return d
    # A body with loops that makes several arrays (nonallocating_bodies.jl). The
    # attempt above bound the locals it reached.
    copy!(inner.argmap, formals[1])
    copy!(inner.argtypes, formals[2])
    resize!(ctx.stmts, marks[1] + bound_arguments)
    resize!(ctx.ops, marks[2])
    resize!(ctx.caches, marks[3])
    d = _decompose_body!(inner, statements, body, f, types,
                         length(source) >= 5 ? source[5] : (;))
    d === nothing || return d
    resize!(ctx.stmts, marks[1])
    nothing
end

# The name a dotted path starts from: `D` of `D.scale.s`, `Base` of `Base.sin`.
function _update_field_root(ex)
    while Meta.isexpr(ex, :., 2)
        ex = first(ex.args)
    end
    ex
end

_update_callee(mod, callee, bindings) =
    _symbol_haskey(bindings, _update_field_root(callee)) ? nothing :
        _nonalloc_resolve_function(mod, callee)

# The functions an update may call: index arithmetic and scalar math, none of
# which keeps or writes its arguments.
const _TRACED_UPDATE_CALLS = (eachindex, axes, firstindex, lastindex, length,
    size, (:), +, -, *, /, ^, div, rem, mod, min, max, abs, abs2, sqrt, exp,
    log, log1p, expm1, tanh, muladd, fma, ifelse, zero, one, !,
    <, <=, >, >=, ==, !=)

# The scalar locals an update assigns (`i, j, w = 1, 2, 1.0`, or a temporary
# `t = z[p]` inside its loop): each is translated to one fresh name. The
# translated stores keep the helper's statements, loops and branches as they
# are, only renamed, so each local has the helper's scope (the whole update,
# or one loop body) and its value at every use; a read before the first
# assignment fails, as in the helper. `nothing` when a name would shadow a
# formal, a static parameter or the destination, or when code outside of the loop or
# `let` that sets a name has it too, where it stands for something else. `beside` is such
# code next to the statements.
function _traced_update_locals(statements, bindings, target, beside)
    names = Symbol[]
    function scan(ex)
        ex isa Expr || return true
        # A loop's iteration variable is bound by the loop itself, and a
        # generator's by its clause.
        Meta.isexpr(ex, :for, 2) && return scan(ex.args[2])
        ex.head in (:generator, :filter) &&
            return all(a -> Meta.isexpr(a, :(=), 2) ? scan(a.args[2]) : scan(a), ex.args)
        if ex.head in (:(=), :(+=), :(-=), :(*=), :(/=)) && length(ex.args) == 2
            lhs = first(ex.args)
            assigned = lhs isa Symbol ? (lhs,) :
                Meta.isexpr(lhs, :tuple) && all(a -> a isa Symbol, lhs.args) ?
                Tuple(lhs.args) : ()
            for name in assigned
                (name === target || _symbol_haskey(bindings, name)) && return false
                _symbol_in(name, names) || push!(names, name)
            end
            return scan(ex.args[2])
        end
        all(scan, ex.args)
    end
    all(scan, statements) || return nothing
    isempty(names) && return names
    # Whether each of `names` in `ex` is one of the scope it stands in, or of a scope around
    # that, whose names are `known`.
    function settled(ex, known)
        ex isa Symbol && return !_symbol_in(ex, names) || _symbol_in(ex, known)
        ex isa Expr || return true
        within(part) = settled(part, _body_assigned!(copy(known), part))
        if ex.head === :let
            # A value of the header sees the names before it, and those it sets itself.
            inner = known
            for (k, binding) in enumerate(_body_let_bindings(ex))
                set = Meta.isexpr(binding, :(=), 2)
                k == 1 || (inner = _body_assigned!(copy(inner), set ? binding.args[2] : nothing))
                set && !settled(binding.args[2], inner) && return false
                inner = union(inner, _lhs_names!(Set{Symbol}(), set ? binding.args[1] : binding))
            end
            return settled(ex.args[2], _body_assigned!(copy(inner), ex.args[2]))
        elseif _symbol_in(ex.head, (:for, :while, :generator))
            filters = ex.head === :generator ?
                Any[spec.args[1] for spec in ex.args[2:end] if Meta.isexpr(spec, :filter)] : Any[]
            return all(a -> settled(a, known), _body_outer_parts(ex)) && all(within, filters) &&
                within(ex.args[ex.head === :generator ? 1 : 2])
        end
        all(a -> settled(a, known), ex.args)
    end
    known = _body_assigned!(Symbol[], Expr(:block, statements...))
    settled(beside, known) && all(st -> settled(st, known), statements) ? names : nothing
end

# Whether an update may read an operand of type `T` with all the storage it
# holds visible to the destination driver's alias check
# (`_replicated_aliases`): a bits number holds none, a strided array of bits
# numbers is checked whole, and an immutable bundle of such values (a named
# tuple of sizes and index vectors, a tuple, a struct) is checked field by
# field. The update reads a bundle's fields by name (`D.n`, `D.ro[g]`), which
# for a struct is a plain field read only under the default `getproperty`.
# `seen` holds the bundles being checked: an immutable struct may name itself
# as a field type (left undefined by its constructor), which no finite check
# could accept.
_update_readable_type(T, seen = ()) = T isa Type &&
    (T <: Number ? isbitstype(T) :
     T <: StridedArray{<:Number} ? isbitstype(eltype(T)) : _update_bundle_type(T, seen))
_update_bundle_type(T, seen) = T isa DataType && isconcretetype(T) && isstructtype(T) &&
    !ismutabletype(T) && !(T in seen) &&
    (T <: Union{Tuple,NamedTuple} || _update_plain_properties(T)) &&
    all(F -> _update_readable_type(F, (seen..., T)), fieldtypes(T))
_update_plain_properties(T) =
    which(getproperty, Tuple{T,Symbol}) === which(getproperty, Tuple{Any,Symbol})

# Whether a macro call's name is Base's `@inbounds`, as the helper's module
# resolves it (`@inbounds`, `Base.@inbounds`).
function _update_inbounds_macro(mod, name)
    resolved = _nonalloc_resolve_function(mod, name)
    resolved !== nothing && first(resolved) === Base.var"@inbounds"
end

# Translate only reads of the visible operands and writes to the private
# copy or to the update's scalar locals (`assignable`, their translated
# names). Preserve the loop's lexical binding, iteration order and bounds
# checks: an `@inbounds` the helper writes stays where it is, in Base's own
# expansion, so the update elides the checks the helper elides and no other.
# An integer power keeps the `literal_pow` Julia lowers `x^2` to.
# A name that is none of these may read a `const` number (`pi`, `NaN`) or a
# `const` bits type (`Int` of `floor(Int, x)`), a quoted symbol is a constant
# (`:square` of `D.mode === Val(:square)`), and a field read (`D.n`) reads its
# object's field. A
# call outside `_TRACED_UPDATE_CALLS` (a special function, a distribution's
# CDF) is translated too and pushed to `calls`: the update keeps it only if
# each of its arguments is a bits value or such a constant
# (`_update_calls_typed`), which the call can neither keep nor write.
# A `while` loop stays the loop it is: its condition is read anew before each
# pass, as in the helper. `end` and `begin` in an index of a named array or field
# are the `lastindex` and `firstindex` Julia lowers them to.
#
# A generator's `sum` over a data-length range, `sum(term for i in 1:k [if
# condition] [; init])`, is the loop the native body spells it as
# (`_kernel_native_fold_loop`): Base's left fold, its first element, its empty
# result and its errors. A `let` binds fresh locals in order, as in Julia.
function _traced_update_expr(ex, mod, bindings, target,
                             assignable::Set{Symbol} = Set{Symbol}(),
                             calls::Vector{Any} = Any[])
    if ex isa Symbol
        haskey(bindings, ex) && return bindings[ex]
        value = _nonalloc_resolve_const(mod, ex)
        return value !== nothing && _update_constant_value(something(value)) ?
            GlobalRef(mod, ex) : nothing
    end
    # The one function value the grammar reads: the `identity` a fold of a
    # generator's own variable asks Base about for its empty result.
    ex isa GlobalRef && return ex == GlobalRef(Base, :identity) ? ex : nothing
    ex isa Union{Number,LineNumberNode} && return ex
    ex isa QuoteNode && return ex.value isa Symbol ? ex : nothing
    ex isa Expr || return nothing
    lower(arg) = _traced_update_expr(arg, mod, bindings, target, assignable, calls)
    local_name(name) = name isa Symbol &&
        _symbol_in(get(bindings, name, nothing), assignable)
    if Meta.isexpr(ex, :for, 2)
        iter, body = ex.args
        Meta.isexpr(iter, :(=), 2) || return nothing
        name, domain = iter.args
        name isa Symbol && name !== target || return nothing
        range = lower(domain)
        range === nothing && return nothing
        index = gensym(name)
        locals = merge(bindings, Dict(name::Symbol => index))
        store = _traced_update_expr(body, mod, locals, target, assignable, calls)
        store === nothing && return nothing
        return Expr(:for, Expr(:(=), index, range), store)
    elseif Meta.isexpr(ex, :let, 2)
        header, body = ex.args
        specs = Meta.isexpr(header, :block) ?
            Any[a for a in header.args if !(a isa LineNumberNode)] : Any[header]
        scope = bindings
        assignments = Any[]
        for spec in specs
            Meta.isexpr(spec, :(=), 2) && spec.args[1] isa Symbol &&
                spec.args[1] !== target || return nothing
            value = _traced_update_expr(spec.args[2], mod, scope, target, assignable, calls)
            value === nothing && return nothing
            name = gensym(spec.args[1]::Symbol)
            scope = merge(scope, Dict(spec.args[1]::Symbol => name))
            push!(assignable, name)
            push!(assignments, Expr(:(=), name, value))
        end
        value = _traced_update_expr(body, mod, scope, target, assignable, calls)
        value === nothing && return nothing
        return Expr(:block, assignments..., value)
    elseif ex.head === :call
        resolved = _update_callee(mod, first(ex.args), bindings)
        resolved === nothing && return nothing
        f, ref = resolved
        if f === Base.sum
            parts = _kernel_generator_fold_parts(
                Expr(:call, GlobalRef(Base, :sum), ex.args[2:end]...))
            parts !== nothing && _kernel_native_fold_eligible(parts) &&
                return lower(_kernel_native_fold_loop(parts, identity))
        end
        args = _runtime_map(lower, ex.args[2:end])
        any(isnothing, args) && return nothing
        # logcosh is scalar math too: retaining its stable library call must
        # not prevent a traced update from reusing its owned destination.
        if !(_identical_in(f, _TRACED_UPDATE_CALLS) || f === LogExpFunctions.logcosh)
            call = Expr(:call, ref, args...)
            push!(calls, call)
            return call
        end
        if _kernel_literal_power(first(ex.args), ex.args[2:end])
            return Expr(:call, GlobalRef(Base, :literal_pow), ref, args[1],
                        Expr(:call, GlobalRef(Base, :Val), ex.args[3]))
        end
        # A resolved GlobalRef named `^` would trigger Julia's syntactic
        # literal-power lowering again, even when the source used an alias
        # or a property-qualified call. Read the same function as a value.
        callee = f === (^) ? Expr(:call, GlobalRef(Core, :getglobal),
                                  ref.mod, QuoteNode(ref.name)) : ref
        return Expr(:call, callee, args...)
    elseif ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode &&
           ex.args[2].value isa Symbol
        # A field read (`D.n`), as the helper reads it; a broadcast (`f.(x)`)
        # has a tuple here and stays outside the grammar.
        object = lower(ex.args[1])
        object === nothing && return nothing
        return Expr(:., object, ex.args[2])
    elseif ex.head === :ref && any(_kernel_ref_has_endpoint, ex.args[2:end])
        # An array that is itself computed would be evaluated twice.
        array = first(ex.args)
        _update_field_root(array) isa Symbol || return nothing
        return lower(Expr(:ref, array, _kernel_ref_indices(array, ex.args[2:end])...))
    elseif ex.head === :macrocall && length(ex.args) == 3 &&
           _update_inbounds_macro(mod, ex.args[1])
        body = lower(ex.args[3])
        body === nothing && return nothing
        value = gensym(:inbounds)
        return Expr(:block, Expr(:inbounds, true),
                    Expr(:local, Expr(:(=), value, body)),
                    Expr(:inbounds, :pop), value)
    elseif ex.head in (:(=), :(+=), :(-=), :(*=), :(/=)) && length(ex.args) == 2
        lhs = first(ex.args)
        if Meta.isexpr(lhs, :ref)
            first(lhs.args) === target || return nothing
        elseif ex.head === :(=) && Meta.isexpr(lhs, :tuple)
            all(local_name, lhs.args) || return nothing
        else
            local_name(lhs) || return nothing
        end
    elseif !(ex.head in (:block, :ref, :tuple, :if, :elseif, :&&, :||, :while))
        return nothing
    end
    args = _runtime_map(lower, ex.args)
    any(isnothing, args) ? nothing : Expr(ex.head, args...)
end

# A global an update reads by name: a bits number, or a bits type, which a call
# takes as a constant (`floor(Int, x)`).
_update_constant_value(value) =
    value isa Number ? isbits(value) : value isa DataType && isbitstype(value)

# The static type of a translated update expression, by `_static_type` over
# its parts: a name by `env` (the update's operands, its array, its locals),
# a constant by its value. `Union{}` for a value not yet typed, `Any` when
# unknown.
function _update_expr_type(ex, env)
    ex isa Symbol && return get(env, ex, Any)
    ex isa GlobalRef &&
        return isdefined(ex.mod, ex.name) ? Core.Typeof(getglobal(ex.mod, ex.name)) : Any
    ex isa QuoteNode && return Core.Typeof(ex.value)
    ex isa Expr || return Core.Typeof(ex)
    if ex.head === :call
        callee = first(ex.args)
        if Meta.isexpr(callee, :curly, 2) && callee.args[1] == GlobalRef(Core, :NamedTuple)
            # The named tuple `_decompose_tuple` builds from a tuple of values.
            T = _update_expr_type(ex.args[2], env)
            T === Union{} && return Union{}
            return NamedTuple{Tuple(_runtime_map(name -> name.value, callee.args[2].args)),T}
        end
        f = if callee isa GlobalRef
            isdefined(callee.mod, callee.name) ? getglobal(callee.mod, callee.name) : nothing
        elseif callee isa QuoteNode
            # The emitted loop can call a spliced operation or a prepared child.
            callee.value
        elseif Meta.isexpr(callee, :call, 3) && callee.args[1] == GlobalRef(Core, :getglobal)
            getglobal(callee.args[2], callee.args[3].value)
        end
        f === nothing && return Any
        # A field of a tuple, by its literal position.
        if f === getfield && length(ex.args) == 3 && ex.args[3] isa Int
            T = _update_expr_type(ex.args[2], env)
            T isa DataType && T <: Tuple && isconcretetype(T) && 1 <= ex.args[3] <= fieldcount(T) &&
                return fieldtype(T, ex.args[3])
        end
        # `Val` of a literal, such as the integer of a power.
        if f === Val && length(ex.args) == 2
            V = _literal_val_type(ex.args[2])
            V === nothing || return V
        end
        return _update_call_type(f, Any[_update_expr_type(a, env) for a in ex.args[2:end]])
    elseif ex.head === :body_value
        return _body_value_type(ex, env)
    elseif ex.head === :body_step
        return ex.args[2]
    elseif ex.head === :ref
        return _update_call_type(getindex, Any[_update_expr_type(a, env) for a in ex.args])
    elseif ex.head === :if || ex.head === :elseif
        arms = Any[_update_expr_type(a, env) for a in ex.args[2:end]]
        length(arms) == 1 && push!(arms, Nothing)
        return Union{arms...}
    elseif ex.head === :&& || ex.head === :||
        return Union{Bool, _update_expr_type(ex.args[2], env)}
    elseif ex.head === :tuple
        parts = Any[_update_expr_type(a, env) for a in ex.args]
        any(==(Union{}), parts) && return Union{}
        return Tuple{parts...}
    elseif ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        # A field read of a bundle (`_update_bundle_type`) or of a value.
        T = _update_expr_type(ex.args[1], env)
        T === Union{} && return Union{}
        name = ex.args[2].value
        return T isa DataType && isconcretetype(T) && name isa Symbol && hasfield(T, name) &&
            (T <: NamedTuple || _update_plain_properties(T)) ? fieldtype(T, name) : Any
    elseif ex.head === :block
        # `@inbounds value`, in Base's expansion.
        read = _inbounds_read(ex)
        read === nothing || return _update_expr_type(read, env)
        # Otherwise its last expression's, such as a `let`'s or a fold's.
        last = findlast(a -> !(a isa LineNumberNode), ex.args)
        last === nothing || return _update_expr_type(ex.args[last], env)
    end
    Any
end

# A call with an argument of a union type dispatches on the value it holds, so
# its type is the union over the signatures of the union's members, as Julia
# splits such a call (up to four signatures, `Core.Compiler`'s
# `MAX_UNION_SPLITTING`). A signature that never returns adds nothing. A
# generator's `sum` reads its accumulator, `Union{_NoFoldInit, T}`, through
# `_native_sum_value`, whose method for `_NoFoldInit` is Base's empty sum: the
# zero of a generator of its own variable, otherwise the empty-collection
# error, which adds nothing. Inferred over the whole union, the method for any
# accumulator returned the union.
function _update_call_type(f, types)
    any(==(Union{}), types) && return Union{}
    all(T -> T isa Type, types) || return Any
    members = Any[Base.uniontypes(T) for T in types]
    count = prod(length, members; init = 1)
    1 < count <= 4 || return _static_type(f, types...)
    returned = Any[]
    for signature in _combinations(members)
        R = _inferred_return_type(f, Tuple(signature))
        R === Union{} || push!(returned, R)
    end
    isempty(returned) ? Any : Union{returned...}
end

_update_bits_type(T) = T isa Type && T !== Union{} && all(isbitstype, Base.uniontypes(T))

# Whether every call outside `_TRACED_UPDATE_CALLS` that an update makes takes
# only bits values and constants: a quoted symbol or a bits type, which holds
# no storage of the update's operands. An update whose types do not settle is
# refused.
function _update_calls_typed(calls, code, env)
    isempty(calls) || _update_types_settled!(env, code) && _update_calls_bits(calls, env)
end
_update_calls_bits(calls, env) =
    all(call -> all(a -> _update_constant_argument(a) || _update_bits_type(_update_expr_type(a, env)),
                    call.args[2:end]), calls)
_update_constant_argument(a) = a isa QuoteNode ? a.value isa Symbol :
    a isa GlobalRef && isdefined(a.mod, a.name) && isconst(a.mod, a.name) &&
    _update_constant_value(getglobal(a.mod, a.name))

# Add the types of an update's locals, loop indices and computed sizes to
# `env`, by one flow-insensitive pass over its translated code: each name takes
# the union of every value assigned to it, repeated until no type changes.
# Whether they settled.
function _update_types_settled!(env, code)
    # Every name the code assigns starts untyped, so a read the pass meets
    # before the name's assignment does not widen it to `Any`.
    function seed(ex)
        ex isa Expr || return
        if Meta.isexpr(ex, :for, 2)
            env[ex.args[1].args[1]] = Union{}
        elseif ex.head in (:(=), :(+=), :(-=), :(*=), :(/=))
            lhs = ex.args[1]
            for name in (lhs isa Symbol ? (lhs,) : Meta.isexpr(lhs, :tuple) ? lhs.args : ())
                env[name] = Union{}
            end
        end
        foreach(seed, ex.args)
    end
    foreach(seed, code)
    function widen!(name, T, changed)
        old = env[name]
        new = old === Union{} ? T : T === Union{} ? old : Union{old, T}
        new == old || (env[name] = new; changed[] = true)
    end
    function visit(ex, changed)
        ex isa Expr || return
        if Meta.isexpr(ex, :for, 2)
            index, range = ex.args[1].args
            R = _update_expr_type(range, env)
            widen!(index, R === Union{} ? Union{} :
                   R isa Type && R !== Any ? eltype(R) : Any, changed)
            visit(ex.args[2], changed)
        elseif ex.head === :(=) && ex.args[1] isa Symbol
            # The value may itself hold code, such as the loop an `@inbounds`
            # statement's expansion assigns to its value.
            visit(ex.args[2], changed)
            widen!(ex.args[1], _update_expr_type(ex.args[2], env), changed)
        elseif ex.head === :(=) && Meta.isexpr(ex.args[1], :tuple)
            lhs, rhs = ex.args
            if Meta.isexpr(rhs, :tuple, length(lhs.args))
                for (name, value) in zip(lhs.args, rhs.args)
                    widen!(name, _update_expr_type(value, env), changed)
                end
            else
                R = _update_expr_type(rhs, env)
                for (k, name) in enumerate(lhs.args)
                    widen!(name, R === Union{} ? Union{} :
                        R isa DataType && R <: Tuple && isconcretetype(R) &&
                        k <= fieldcount(R) ? fieldtype(R, k) : Any, changed)
                end
            end
        elseif ex.head in (:(+=), :(-=), :(*=), :(/=)) && ex.args[1] isa Symbol
            op = ex.head === :(+=) ? (+) : ex.head === :(-=) ? (-) :
                 ex.head === :(*=) ? (*) : (/)
            name = ex.args[1]
            widen!(name, _update_call_type(op, Any[get(env, name, Union{}),
                                                   _update_expr_type(ex.args[2], env)]),
                   changed)
        else
            foreach(a -> visit(a, changed), ex.args)
        end
    end
    settled = false
    for _ in 1:32
        changed = Ref(false)
        foreach(ex -> visit(ex, changed), code)
        changed[] || (settled = true; break)
    end
    settled
end

# The step that gives an update its private array, from the statement that
# creates it: `copy(A)` of a dense argument (`_CopyForUpdate`), or a `Float64`
# `zeros`/`ones` (`_FillForUpdate`), written with or without the element type.
# A dimension is an integer literal, an integer argument, or a scalar
# expression of the arguments and of the update's locals in the update grammar
# (`length(x) + 1`, `n > 0 ? n : 0`), computed once before the array is made.
# `(op, T, operands, operand types, size statements)`, or `nothing` for any
# other statement. The operands end with every argument in `names`, which the
# stores may read; the size statements compute the dimensions that are
# expressions, and run before the step.
function _update_initial_step(ctx, f, types, names::Vector{Symbol}, resolved, call_args,
                              bindings, target, calls)
    init = first(resolved)
    if init === copy && length(call_args) == 1
        array = only(call_args)
        array isa Symbol || return nothing
        T = get(ctx.argtypes, array, Any)
        T <: Array && isconcretetype(T) && _static_type(f, types...) === T ||
            return nothing
        which(copy, Tuple{T}) === which(copy, Tuple{Array}) || return nothing
        others = filter(n -> n !== array, names)
        guards = _update_guards(ctx, T)
        return (_CopyForUpdate(), T,
                Any[ctx.argmap[array], (ctx.argmap[n] for n in others)..., (g[1] for g in guards)...],
                Any[T, (ctx.argtypes[n] for n in others)..., (g[2] for g in guards)...], Any[])
    end
    (init === zeros || init === ones) && !isempty(call_args) || return nothing
    dims, E = call_args, Float64
    element = first(dims)
    # A leading element type is a global (`Float64`, `Base.Float64`); a field
    # read of an argument (`zeros(D.n)`) is a dimension.
    if element isa GlobalRef ||
       Meta.isexpr(element, :., 2) && !_symbol_haskey(bindings, _update_field_root(element)) ||
       element isa Symbol && !haskey(bindings, element)
        element = _update_callee(ctx.mod, element, bindings)
        element === nothing && return nothing
        E = first(element)
        E isa Type && isconcretetype(E) && E <: _NativeBroadcastNumber || return nothing
        dims = dims[2:end]
    end
    isempty(dims) && return nothing
    operands, argtypes, sizes = Any[], Any[], Any[]
    for d in dims
        if d isa Integer && !(d isa Bool)
            push!(operands, d)
            push!(argtypes, typeof(d))
        elseif d isa Symbol && haskey(ctx.argmap, d) &&
               get(ctx.argtypes, d, Any) <: Integer
            push!(operands, ctx.argmap[d])
            push!(argtypes, ctx.argtypes[d])
        else
            # Read-only: a dimension assigns nothing, and reads no array the
            # update has not made yet.
            value = _traced_update_expr(d, ctx.mod, bindings, target,
                                        Set{Symbol}(), calls)
            value === nothing && return nothing
            size = gensym(:fill_dimension)
            push!(sizes, Expr(:(=), size, value))
            push!(operands, size)
            push!(argtypes, Int)
        end
    end
    T = Array{E,length(dims)}
    _static_type(f, types...) === T || return nothing
    guards = _update_guards(ctx, T)
    (_FillForUpdate(init, Val(length(dims)), E), T,
     Any[operands..., (ctx.argmap[n] for n in names)..., (g[1] for g in guards)...],
     Any[argtypes..., (ctx.argtypes[n] for n in names)..., (g[2] for g in guards)...], sizes)
end

# Whether each computed dimension is one number, and not the tuple of `size(x)` or a
# range, which `zeros` takes as well. The step refuses a number that is no integer, as
# `zeros` does. A local's type is known once all settle.
_update_sizes_scalar(sizes, code, env) =
    all(st -> _update_expr_type(st.args[2], env) <: Number, sizes) ||
    _update_types_settled!(env, code) && all(st -> _update_expr_type(st.args[1], env) <: Number, sizes)

# What an array of type `T` made inside an enclosing helper's body is also checked
# against: that body's operands (`guards`), except those the update already passes.
_update_guards(ctx::_FusedDecomposition, T) = ctx.guards === nothing ? Tuple{Any,Any}[] :
    filter(g -> !any(operand -> operand === g[1], values(ctx.argmap)), _body_guards(ctx.guards, T))

# The stores of a helper whose early returns `@traceable` moved into its
# branches (`_traceable_tail_body`), so that its body ends in an `if` each path
# of which ends with the array: `out = zeros(n); if c; …; out else …; out end`.
# They are that `if` with each path's final `out` dropped, and the helper then
# returns `out`, so the update leaves its stores where the helper returns and
# does not return from the kernel. Nothing moves into or out of a loop, a `let`
# or an `@inbounds` block, and a `nothing` the rewrite left as a statement of
# its own, which does nothing, is dropped. `nothing` when a path ends with
# anything else.
function _update_tail_stores(ex, result)
    ex === result && return Expr(:block)
    if Meta.isexpr(ex, :block)
        last = findlast(a -> !(a isa LineNumberNode), ex.args)
        last === nothing && return nothing
        tail = _update_tail_stores(ex.args[last], result)
        tail === nothing && return nothing
        kept = Any[a for a in ex.args[1:last-1] if !(a === nothing || a === :nothing)]
        return Expr(:block, kept..., tail)
    elseif (Meta.isexpr(ex, :if, 3) || Meta.isexpr(ex, :elseif, 3))
        arms = Any[_update_tail_stores(a, result) for a in ex.args[2:3]]
        any(isnothing, arms) && return nothing
        return Expr(ex.head, ex.args[1], arms...)
    end
    nothing
end
# The name the first path of a tail `if` ends with, if it is a name.
function _update_tail_name(ex)
    while true
        ex isa Symbol && return ex
        if Meta.isexpr(ex, :block)
            last = findlast(a -> !(a isa LineNumberNode), ex.args)
            last === nothing && return nothing
            ex = ex.args[last]
        elseif Meta.isexpr(ex, :if, 3) || Meta.isexpr(ex, :elseif, 3)
            ex = ex.args[2]
        else
            return nothing
        end
    end
end

# An update: statements that create the array `result` (`_update_initial_step`)
# and then fill it with indexed stores, and return it. Scalar statements may
# come before the array is made (`len = 0; for d in eachindex(m); len += m[d];
# end; out = zeros(len)`): they run first, as written, in the update grammar,
# and may not mention `result`. `names` are the arguments the update reads by
# name (a `@traceable` helper's formals, a `@kernel` statement's inputs);
# `shadowed` are names that hide a global function without being arguments (a
# helper's static parameters).
# Compiled once, not once per helper or statement operation `f` (a type of its
# own each) and count of names.
Base.@nospecializeinfer function _decompose_copy_update!(
        ctx, statements, result, @nospecialize(f), types, @nospecialize(names),
        @nospecialize(shadowed))
    if Meta.isexpr(result, :if)
        name = _update_tail_name(result)
        stores = name === nothing ? nothing : _update_tail_stores(result, name)
        stores === nothing && return nothing
        # A call, not an assignment to `result`: the closures below would box
        # a reassigned `result` and leave every lookup of it untyped.
        return _decompose_copy_update!(ctx, Any[statements..., stores], name, f, types,
                                       names, shadowed)
    end
    result isa Symbol && !haskey(ctx.argmap, result) || return nothing
    k = findfirst(st -> Meta.isexpr(st, :(=), 2) && st.args[1] === result, statements)
    k !== nothing && k < length(statements) || return nothing
    before, init, updates = statements[1:k-1], statements[k], statements[k+1:end]
    any(st -> _kernel_mentions(st, result), before) && return nothing
    call = init.args[2]
    Meta.isexpr(call, :call) && length(call.args) >= 2 || return nothing
    # A static parameter can shadow a global function just as a formal can.
    bindings = copy(ctx.argmap)
    for name in shadowed
        bindings[name::Symbol] = nothing
    end
    locals = _traced_update_locals(Any[before..., updates...], bindings, result, call)
    locals === nothing && return nothing
    assignable = Set{Symbol}()
    for name in locals
        bindings[name] = gensym(name)
        push!(assignable, bindings[name])
    end
    # A local can shadow a global function too.
    resolved = _update_callee(ctx.mod, first(call.args), bindings)
    resolved === nothing && return nothing
    calls = Any[]
    preamble = isempty(before) ? nothing :
        _traced_update_expr(Expr(:block, before...), ctx.mod, bindings, result,
                            assignable, calls)
    isempty(before) || preamble !== nothing || return nothing
    initial = _update_initial_step(ctx, f, types, collect(Symbol, names)::Vector{Symbol}, resolved,
                                   call.args[2:end], bindings, result, calls)
    initial === nothing && return nothing
    op, T, operands, argtypes, sizes = initial
    # All storage the update can read is visible to the runtime alias check.
    all(_update_readable_type, values(ctx.argtypes)) || return nothing
    _nonalloc_destination(ctx.cache_apply, op, T, Tuple(argtypes)) || return nothing
    dest = gensym(:updated)
    bindings[result::Symbol] = dest
    stores = _traced_update_expr(Expr(:block, updates...), ctx.mod, bindings,
                                 result, assignable, calls)
    stores === nothing && return nothing
    env = Dict{Symbol,Any}(dest => T)
    for (name, operand) in ctx.argmap
        operand isa Symbol && (env[operand] = get(ctx.argtypes, name, Any))
    end
    code = Any[sizes..., stores]
    preamble === nothing || pushfirst!(code, preamble)
    _update_calls_typed(calls, code, env) || return nothing
    _update_sizes_scalar(sizes, code, env) || return nothing
    preamble === nothing || push!(ctx.stmts, preamble)
    append!(ctx.stmts, sizes)
    tmp = _emit_step!(ctx, op, T, operands...)
    push!(ctx.stmts, Expr(:(=), dest, tmp), stores)
    (dest, T)
end

# The iterators a comprehension's loops may read by position: ranges and dense
# vectors, whose `i`-th element in iteration order is `v[i]` for `i` in
# `1:length(v)`. A range or view with axes of its own is not one of them.
function _comprehension_iterator(V)
    V isa DataType && isconcretetype(V) &&
        V <: Union{AbstractRange{<:Real},StridedVector{<:Number}} &&
        isconcretetype(eltype(V)) && isbitstype(eltype(V)) &&
        _static_type(axes, V) === Tuple{Base.OneTo{Int}}
end

# What a comprehension's entry may read by name: a range, or a bits number, a
# strided array of them, or a dense array of such arrays at any depth, such as
# the rows a plate collects (`rows[i][j]`). The buffer the entries fill is
# compared with every array the operand holds (`_replicated_alias`).
_comprehension_operand(T) = T isa Type && (T <: AbstractRange || T <: Number && isbitstype(T) ||
    _comprehension_array(T))
_comprehension_array(T) = T <: StridedArray{<:Number} && isbitstype(eltype(T)) ||
    T <: Array && isconcretetype(T) && isconcretetype(eltype(T)) && _comprehension_array(eltype(T))

# A comprehension `[value for i in I, j in J]` of numbers, or `T[...]`: one
# step gives the array (`_CollectStep`), and one retained loop per iterator,
# the first innermost as `collect` runs them, stores each entry. `value` is in
# the update grammar (`_traced_update_expr`): indexing, scalar math and calls of
# bits values, with scalar statements and branches of its own. The iterators are
# evaluated once, before the array is made, without the loop variables in scope.
#
# The entry type is what `collect` finds: the one concrete type every entry
# has, or `T`, to which the stores convert. The loops are over the run time
# lengths, and an iterator that is `1:n` counts the positions itself.
#
# With `scan = (cumsum, d)` or `(cumprod, d)`, the result is that running scan
# of the comprehension along its axis `d` (a float matrix, the shapes
# `_AccumulateStep` covers). Entries are computed in column-major order, so the
# previous result along either axis is stored before the entry that needs it:
# the same loops accumulate as they go, with no buffer for the operand.
#
# `nothing`, with no step left behind, for any other node: a filter, nested
# `for`s, a destructured loop variable, entries that are not numbers or have no
# one type, or a value outside the grammar.
#
# `collect(generator)` and `collect(T, generator)` are the same comprehensions
# (`_comprehension_syntax`).
function _decompose_comprehension(ctx::_FusedDecomposition, node; scan = nothing)
    node = _comprehension_syntax(ctx, node)
    node === nothing && return nothing
    marks = (length(ctx.stmts), length(ctx.ops), length(ctx.caches))
    d = _decompose_comprehension_loops(ctx, node, scan)
    d === nothing || return d
    resize!(ctx.stmts, marks[1])
    resize!(ctx.ops, marks[2])
    resize!(ctx.caches, marks[3])
    nothing
end

# A comprehension as written, `[value for …]` or `T[value for …]`, or as Julia
# lowers it, `collect(generator)` or `collect(T, generator)`: the same array,
# element type and errors. Generated sources write the call: BRM's RKBRMI emits
# each model-scope comprehension as `Base.collect(generator)`, because RKPPL
# takes no comprehension as a value (snag `cumprod-of-a-com-a332cb08`, co-report
# `bfd4f2ed`). `nothing` for any other node, and for a `collect` that a binding
# of the program shadows.
function _comprehension_syntax(ctx::_FusedDecomposition, node)
    Meta.isexpr(node, (:comprehension, :typed_comprehension)) && return node
    Meta.isexpr(node, :call) && length(node.args) in (2, 3) || return nothing
    generator = last(node.args)
    Meta.isexpr(generator, :generator) || return nothing
    length(node.args) == 3 && Meta.isexpr(node.args[2], :parameters) && return nothing
    callee = _update_callee(ctx.mod, first(node.args), ctx.argmap)
    callee !== nothing && first(callee) === Base.collect || return nothing
    length(node.args) == 2 ? Expr(:comprehension, generator) :
        Expr(:typed_comprehension, node.args[2], generator)
end

function _decompose_comprehension_loops(ctx::_FusedDecomposition, node::Expr, scan)
    generator = last(node.args)
    Meta.isexpr(generator, :generator) && length(generator.args) >= 2 || return nothing
    specs = generator.args[2:end]
    all(s -> Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol, specs) || return nothing
    variables = Symbol[s.args[1] for s in specs]
    allunique(variables) || return nothing
    lines = _nonalloc_straight_line(first(generator.args))
    lines === nothing && return nothing
    element = nothing
    if node.head === :typed_comprehension
        element = _update_callee(ctx.mod, first(node.args), ctx.argmap)
        element !== nothing && first(element) isa DataType || return nothing
    end
    iterators = Any[]
    for s in specs
        d = _decompose(ctx, s.args[2], false)
        d === nothing && return nothing
        push!(iterators, _traced_value!(ctx, d))
    end
    all(((_, V),) -> _comprehension_iterator(V), iterators) || return nothing
    # Each axis's position, and its loop variable read there. `1:n` written so
    # is its own positions.
    counts = [V <: Base.OneTo || V <: UnitRange{Int} && Meta.isexpr(s.args[2], :call, 3) &&
              s.args[2].args[1] === :(:) && s.args[2].args[2] === 1
              for (s, (_, V)) in _zip(specs, iterators)]
    bindings = copy(ctx.argmap)
    entry = gensym(:entry)
    for name in variables
        bindings[name] = gensym(name)
    end
    statements, value = lines
    locals = _traced_update_locals(statements, bindings, entry, value)
    locals === nothing && return nothing
    assignable = Set{Symbol}()
    for name in locals
        bindings[name] = gensym(name)
        push!(assignable, bindings[name])
    end
    calls = Any[]
    body = _traced_update_expr(Expr(:block, statements..., Expr(:(=), entry, value)),
                               ctx.mod, merge(bindings, Dict{Symbol,Any}(entry => entry)),
                               entry, push!(assignable, entry), calls)
    body === nothing && return nothing
    positions = Symbol[own ? bindings[name] : gensym(:position)
                       for (name, own) in _zip(variables, counts)]
    function loops(ex)
        for (name, position, own, (iterator, _)) in zip(variables, positions, counts, iterators)
            domain = own ? iterator : Expr(:call, GlobalRef(Base, :OneTo),
                                           Expr(:call, GlobalRef(Base, :length), iterator))
            own || (ex = Expr(:block,
                Expr(:(=), bindings[name], Expr(:ref, iterator, position)), ex))
            ex = Expr(:for, Expr(:(=), position, domain), ex)
        end
        ex
    end
    # The operands the loops read, for the types below and the alias check.
    env = Dict{Symbol,Any}()
    for (iterator, V) in iterators
        iterator isa Symbol && (env[iterator] = V)
    end
    read = _nonalloc_mentions!(Set{Symbol}(), body)
    for (name, operand) in ctx.argmap
        operand isa Symbol && operand in read && (env[operand] = get(ctx.argtypes, name, Any))
    end
    captured = sort!(collect(keys(env)); by = string)
    all(name -> _comprehension_operand(env[name]), captured) || return nothing
    argtypes = Any[env[name] for name in captured]
    _update_types_settled!(env, Any[loops(body)]) &&
        _update_calls_typed(calls, Any[loops(body)], env) || return nothing
    E = env[entry]
    _update_bits_type(E) || return nothing
    T = element === nothing ? E : first(element)
    T isa DataType && isconcretetype(T) && isbitstype(T) && T <: Number || return nothing
    N = length(specs)
    A = Array{T,N}
    dest = gensym(:collected)
    store = Any[body]
    if scan !== nothing
        f, axis = scan
        (axis == 1 || axis == 2) && N == 2 && T <: Base.IEEEFloat && E === T &&
            _static_dims_type(f, axis, A) === A || return nothing
        previous = Any[positions...]
        previous[axis] = Expr(:call, GlobalRef(Base, :-), positions[axis], 1)
        push!(store, Expr(:if, Expr(:call, GlobalRef(Base, :>), positions[axis], 1),
            Expr(:(=), entry, Expr(:call, f === cumsum ? GlobalRef(Base, :add_sum) :
                                          GlobalRef(Base, :mul_prod),
                                   Expr(:ref, dest, previous...), entry))))
    end
    push!(store, Expr(:(=), Expr(:ref, dest, positions...), entry))
    op = _CollectStep{T,N}()
    lengths = (Expr(:call, GlobalRef(Base, :length), iterator) for (iterator, _) in iterators)
    operands = Any[lengths..., captured...]
    _nonalloc_destination(ctx.cache_apply, op, A,
                          (ntuple(_ -> Int, N)..., argtypes...)) || return nothing
    tmp = _emit_step!(ctx, op, A, operands...)
    push!(ctx.stmts, Expr(:(=), dest, tmp), loops(Expr(:block, store...)))
    (dest, A)
end

# A body's statements before its final expression, past line numbers and
# nested blocks: `(statements, final)`, or `nothing` for an empty body. A
# final `return x` is its value `x`.
function _nonalloc_straight_line(ex)
    while ex isa Expr && ex.head === :block
        exprs = filter(a -> !(a isa LineNumberNode), ex.args)
        isempty(exprs) && return nothing
        length(exprs) == 1 ||
            return (exprs[1:end-1], _nonalloc_returned(exprs[end]))
        ex = only(exprs)
    end
    ex isa LineNumberNode ? nothing : (Any[], _nonalloc_returned(ex))
end

_nonalloc_returned(ex) = ex isa Expr && ex.head === :return &&
    length(ex.args) == 1 ? only(ex.args) : ex

# One statement of a traced body, run where the helper's call runs it: an
# assignment `x = value`, `a, b = x, y` or `a, b = f(x)` binds its names to
# the decomposed values, each evaluated once, and a call (an argument check,
# say) runs for its effect. `false` for anything else, such as a loop or a
# branch.
function _decompose_traced_statement!(ctx::_FusedDecomposition, st)
    st isa Expr || return false
    if st.head === :(=) && st.args[1] isa Symbol
        return _bind_traced!(ctx, st.args[1], st.args[2])
    elseif st.head === :(=) && st.args[1] isa Expr && st.args[1].head === :tuple &&
           st.args[2] isa Expr && st.args[2].head === :tuple &&
           length(st.args[1].args) == length(st.args[2].args) &&
           all(n -> n isa Symbol, st.args[1].args)
        # Every right-hand value is evaluated before any name is bound.
        values = Any[]
        for value in st.args[2].args
            d = _decompose(ctx, value, false)
            d === nothing && return false
            push!(values, _traced_value!(ctx, d))
        end
        for (name, value) in zip(st.args[1].args, values)
            ctx.argmap[name], ctx.argtypes[name] = value
        end
        return true
    elseif st.head === :(=) && st.args[1] isa Expr && st.args[1].head === :tuple &&
           all(n -> n isa Symbol, st.args[1].args)
        return _bind_traced_fields!(ctx, st.args[1].args, st.args[2])
    elseif st.head === :call
        d = _decompose(ctx, st, false)
        d === nothing && return false
        d[1] isa Symbol || push!(ctx.stmts, Expr(:(=), gensym(:traced_statement), d[1]))
        return true
    elseif st.head === :if
        # A branch the argument types decide, such as a bundle's `Val` field
        # compared with `Val(:fused)`, runs the arm the call would take: only
        # that arm is decomposed and run, the other never.
        arm = _traced_static_arm(ctx, st)
        arm === nothing && return false
        statements = Meta.isexpr(arm, :block) ? arm.args : Any[arm]
        return all(s -> s isa LineNumberNode || _decompose_traced_statement!(ctx, s), statements)
    end
    false
end

# The arm of `if`/`elseif` chain `st` that the argument types select, an empty
# block when none does, or `nothing` when a condition is not decided by types.
function _traced_static_arm(ctx::_FusedDecomposition, st)
    taken = _traced_static_condition(ctx, st.args[1])
    taken === nothing && return nothing
    taken && return st.args[2]
    length(st.args) < 3 && return Expr(:block)
    other = st.args[3]
    Meta.isexpr(other, :elseif) ? _traced_static_arm(ctx, other) : other
end

# `a === b` or `a !== b` of two values whose types are singletons (`Val(:fused)`,
# a bundle's `Val` field, `nothing`): two such values are identical exactly when
# their types are, so the types decide it. `nothing` for any other condition.
function _traced_static_condition(ctx::_FusedDecomposition, cond)
    if Meta.isexpr(cond, :block)
        parts = filter(a -> !(a isa LineNumberNode), cond.args)
        length(parts) == 1 || return nothing
        cond = only(parts)
    end
    Meta.isexpr(cond, :call, 3) || return nothing
    resolved = _update_callee(ctx.mod, cond.args[1], ctx.argmap)
    resolved === nothing && return nothing
    f = first(resolved)
    f === (===) || f === (!==) || return nothing
    A = _traced_singleton_type(ctx, cond.args[2])
    B = _traced_singleton_type(ctx, cond.args[3])
    A === nothing || B === nothing ? nothing : (A === B) == (f === (===))
end

# The singleton type of an argument, a field read of a bundle argument
# (`D.factor`), `nothing`, or `Val` of a literal, or `nothing`.
function _traced_singleton_type(ctx::_FusedDecomposition, ex)
    T = if ex isa Symbol
        haskey(ctx.argtypes, ex) ? ctx.argtypes[ex] :
            haskey(ctx.argmap, ex) ? nothing :
            (v = _nonalloc_resolve_const(ctx.mod, ex); v === nothing ? nothing : typeof(something(v)))
    elseif Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol
        R = _traced_bundle_type(ctx, ex.args[1])
        name = ex.args[2].value
        R isa DataType && isconcretetype(R) && hasfield(R, name) &&
            (R <: NamedTuple || _update_plain_properties(R)) ? fieldtype(R, name) : nothing
    else
        _literal_val_type(_val_literal(ctx.mod, ex, ctx.argmap))
    end
    T isa Type && Base.issingletontype(T) ? T : nothing
end
_traced_bundle_type(ctx::_FusedDecomposition, ex) =
    ex isa Symbol ? get(ctx.argtypes, ex, nothing) : nothing

function _bind_traced!(ctx::_FusedDecomposition, name::Symbol, value)
    d = _decompose(ctx, value, false)
    d === nothing && return false
    ctx.argmap[name], ctx.argtypes[name] = _traced_value!(ctx, d)
    true
end

# `a, b = f(x)`: one value, a tuple of exactly as many fields as names, read
# field by field, which is what destructuring a tuple reads. The value
# decomposes as any other, so a helper whose tuple result has a registered
# destination keeps its buffers. A name `_`
# reads nothing. Any other value, such as one of an abstract type, is outside
# the grammar.
function _bind_traced_fields!(ctx::_FusedDecomposition, names, value)
    d = _decompose(ctx, value, false)
    d === nothing && return false
    T = d[2]
    T isa DataType && T <: Tuple && isconcretetype(T) &&
        fieldcount(T) == length(names) || return false
    if d[1] isa Expr && d[1].head === :tuple && length(d[1].args) == length(names)
        # A tuple built right here (a traced helper's `return z, l, lr`): its
        # values, each evaluated once in order, with no tuple in between.
        values = [_traced_value!(ctx, (v, fieldtype(T, i)))
                  for (i, v) in enumerate(d[1].args)]
        for (name, value) in _zip(names, values)
            name === :_ && continue
            ctx.argmap[name], ctx.argtypes[name] = value
        end
        return true
    end
    tuple, _ = _traced_value!(ctx, d)
    for (i, name) in enumerate(names)
        name === :_ && continue
        field = gensym(:traced_field)
        push!(ctx.stmts, Expr(:(=), field,
            Expr(:call, GlobalRef(Core, :getfield), tuple, i)))
        ctx.argmap[name], ctx.argtypes[name] = field, fieldtype(T, i)
    end
    true
end

# A decomposed value as an operand later statements read: a name or a
# constant as it is, any other expression evaluated once, here.
function _traced_value!(ctx::_FusedDecomposition, (expr, T))
    (expr isa Symbol || expr isa GlobalRef || !(expr isa Expr)) && return (expr, T)
    tmp = gensym(:traced_value)
    push!(ctx.stmts, Expr(:(=), tmp, expr))
    (tmp, T)
end

# `any(mask; dims)`, `any(p, x; dims)` and the same of `all`: one pass that reads
# the mask's entries, or `p` of `x`'s, without building an array of them.
function _decompose_truth(ctx::_FusedDecomposition, f, dims, positional)
    if length(positional) == 2
        p = _update_callee(ctx.mod, positional[1], ctx.argmap)
        p === nothing && return nothing
        d = _decompose_broadcast(ctx, p[1], p[2], Any[positional[2]], true)
        d === nothing && return nothing
        entries, B = d
        P = _nonalloc_constant_type(p[1])
        X = _static_type(Base.Broadcast.materialize, _static_type(Base.Broadcast.broadcasted,
            typeof(identity), fieldtype(fieldtype(B, :args), 1)))
        T = _static_type((p, x) -> f(p, x; dims), P, X)
        reduction = _TruthOf{T}(f)
    elseif length(positional) == 1
        d = _decompose(ctx, only(positional), true)
        d === nothing && return nothing
        entries, B = d
        M = B isa DataType && B <: Base.Broadcast.Broadcasted ?
            _static_type(Base.Broadcast.materialize, B) : B
        M isa Type && M <: AbstractArray{Bool} || return nothing
        T, reduction = _static_dims_type(f, dims, M), f
    else
        return nothing
    end
    T isa DataType && isconcretetype(T) && T <: Union{Array{Bool},BitArray} || return nothing
    (_emit_step!(ctx, _RowReduceStep(reduction, dims), T, entries), T)
end

# `argmin`/`argmax(A; dims)`, and `findmin`/`findmax` as the entries of `A` at
# those positions beside them.
function _decompose_positions(ctx::_FusedDecomposition, f, dims, operand)
    d = _decompose(ctx, operand, false)
    d === nothing && return nothing
    A, TA = _traced_value!(ctx, d)
    TA isa DataType && isconcretetype(TA) && TA <: StridedArray{<:Real} || return nothing
    place = f === Base.findmin || f === Base.argmin ? argmin : argmax
    K = _static_dims_type(place, dims, TA)
    K isa DataType && isconcretetype(K) && K <: Array || return nothing
    at = _emit_step!(ctx, _RowPositionStep(place, dims), K, A)
    f === place && return (at, K)
    T = _static_type(getindex, TA, K)
    T isa DataType && isconcretetype(T) && T <: Array || return nothing
    (Expr(:tuple, _emit_step!(ctx, _GatherStep(), T, A, at), at), Tuple{T,K})
end

# The keyword `dims = d` with the integer that the name `d` of a helper stands for, also in a
# tuple, as if the source wrote it. `dims` alone is `dims = dims`. Any other name stays.
function _written_axis(ctx::_FusedDecomposition, kw)
    kw === :dims && (kw = Expr(:kw, :dims, :dims))
    Meta.isexpr(kw, :kw, 2) && kw.args[1] === :dims || return kw
    written(v) = v isa Symbol && get(ctx.argmap, v, nothing) isa Int ? ctx.argmap[v] : v
    v = kw.args[2]
    Expr(:kw, :dims, Meta.isexpr(v, :tuple) ? Expr(:tuple, _runtime_map(written, v.args)...) : written(v))
end

# A preparation-constant reduction axis: an `Int`, `Colon`, or a tuple of
# `Int`s written as a literal in the source. Anything computed (a port read,
# a call) would freeze a preparation-time value into the step table and is
# therefore outside the grammar.
function _nonalloc_dims_const(kw)
    kw isa Expr && kw.head === :kw && length(kw.args) == 2 || return nothing
    v = kw.args[2]
    v isa Int && return Some(v)
    v === Colon() && return Some(Colon())
    v isa Expr && v.head === :tuple && all(a -> a isa Integer, v.args) &&
        return Some(Tuple(v.args))
    nothing
end

# A reduction's operand that the decomposition materialized from a broadcast
# (`sum(f.(x))`): the broadcast, when the statement just emitted is that
# operand's `_MaterializeStep`. The reduction reads the step's result, which
# has the broadcast's axes, and the names the broadcast reads; every later
# step sees those reads, as it sees the reduction's read of the result.
function _reduced_broadcast(ctx::_FusedDecomposition, operand)
    operand isa Symbol && !isempty(ctx.stmts) || return nothing
    statement = ctx.stmts[end]
    Meta.isexpr(statement, :(=), 2) && statement.args[1] === operand || return nothing
    call = statement.args[2]
    Meta.isexpr(call, :call, 4) && call.args[1] === _CACHE_APPLY_ARG &&
        Meta.isexpr(call.args[2], :ref, 2) && call.args[2].args[2] isa Int ||
        return nothing
    j = call.args[2].args[2] - ctx.offset
    1 <= j <= length(ctx.ops) && ctx.ops[j] isa _MaterializeStep || return nothing
    bc = call.args[4]
    Meta.isexpr(bc, :call) && _reduced_rebuildable(ctx, bc) || return nothing
    bc
end
# The view rebuilds the broadcast for its axes, so its arguments are evaluated
# a second time. Only arguments that evaluate identically and compute nothing
# qualify: names, constants, broadcasts of them, and a `view` of a name over
# names, numbers and `lo:hi` ranges of them (RKPPL's `view(unconstrained,
# 3:last)`; `_decompose_singleton_reduction` admits the same bounds). A
# broadcast of any other call (`u[1] .* x`) keeps reading the buffer itself.
function _reduced_rebuildable(ctx::_FusedDecomposition, ex)
    (ex isa Symbol || ex isa GlobalRef || ex isa QuoteNode || isbits(ex)) && return true
    Meta.isexpr(ex, :call) && !isempty(ex.args) || return false
    f, operands = ex.args[1], @view ex.args[2:end]
    f == GlobalRef(Base.Broadcast, :broadcasted) &&
        return all(x -> _reduced_rebuildable(ctx, x), operands)
    _reduced_resolves(ctx, f, Base.view) && length(operands) >= 2 &&
        first(operands) isa Symbol &&
        all(i -> _reduced_bound(i) || _reduced_range(ctx, i), @view operands[2:end])
end
_reduced_bound(x) = x isa Union{Symbol,Number}
_reduced_range(ctx::_FusedDecomposition, ex) = Meta.isexpr(ex, :call, 3) &&
    _reduced_resolves(ctx, ex.args[1], Base.:(:)) &&
    _reduced_bound(ex.args[2]) && _reduced_bound(ex.args[3])
function _reduced_resolves(ctx::_FusedDecomposition, f, value)
    resolved = f isa Symbol ?
        (haskey(ctx.argmap, f) ? nothing : _nonalloc_resolve_const(ctx.mod, f)) :
        f isa GlobalRef ? _nonalloc_resolve_const(f.mod, f.name) : nothing
    resolved !== nothing && something(resolved) === value
end

# The reduction reads its operand's buffer through a view over the
# broadcast's axes. A fresh array's length is its operands' length, which the
# compiler carries into the reduction and its derivative; a buffer's length is
# a load from its memory, which the compiler cannot relate to the operands
# (`Enzyme.API.printperf!` reports the same cached loads either way, so the
# difference is in the code compiled for the loop). The view's axes are the
# operands' (`instantiate` materializes no operand); it reads the same
# elements, and Base reduces a contiguous view by the path it reduces the
# array by (`_mapreduce` over linear indices), so the value is the same. The
# view's bounds check holds by construction: the step returns its buffer only
# when the buffer has these axes, and a fresh array of them otherwise.
@inline _reduced_broadcast_view(a, bc::Base.Broadcast.Broadcasted) =
    _reduced_view(a, Base.axes(Base.Broadcast.instantiate(bc)))
@inline _reduced_view(a::Vector, axes::Tuple{Base.OneTo{Int}}) = view(a, only(axes))
@inline _reduced_view(a, axes) = a

# A scalar reduction (`sum`/`prod`/`minimum`/`maximum`) over a provably
# single-element view reads that element — no summation algorithm runs, so
# there is no rounding to preserve. Under `sum` and `prod` the element goes
# through `Base.reduce_first`, as in Julia: a small integer comes back as an
# `Int` or `UInt`, and a `Bool` under `sum` as an `Int`. A float comes back as
# it is, and then the read stays the plain one. Match `view(x, a:a, ...)` with every index
# a syntactic `lo:lo` range over side-effect-free bounds (a Symbol or Number
# used twice evaluates identically, and evaluates once in the rewritten form),
# and only when the view call itself statically resolves to an array (so the
# fused closure's `view` would have succeeded, with identical bounds behavior:
# `a:a` in-bounds ⟺ `a` in-bounds). Anything else returns `nothing` and the
# reduction decomposes normally. This is the packed-read spelling
# `sum(view(unconstrained, i:i))` the query layer generates per scalar layout
# entry, which otherwise boxes one view object per entry per call.
function _decompose_singleton_reduction(ctx::_FusedDecomposition, f, raw)
    raw isa Expr && raw.head === :call && length(raw.args) >= 3 || return nothing
    vcallee = raw.args[1]
    vcallee isa Symbol || return nothing
    haskey(ctx.argmap, vcallee) && return nothing
    vresolved = _nonalloc_resolve_const(ctx.mod, vcallee)
    vresolved === nothing || something(vresolved) !== Base.view && return nothing
    xraw = raw.args[2]
    vidx = raw.args[3:end]
    # Every index is a syntactic `lo:lo` range over provably idempotent bounds
    # (a name or literal evaluates identically every time, and is evaluated
    # once in the rewritten form).
    for idx in vidx
        idx isa Expr && idx.head === :call && length(idx.args) == 3 &&
            idx.args[1] === Symbol(":") || return nothing
        lo, hi = idx.args[2], idx.args[3]
        lo == hi && lo isa Union{Symbol,Number} || return nothing
    end
    colonresolved = _nonalloc_resolve_const(ctx.mod, Symbol(":"))
    colonresolved === nothing && return nothing
    colonfn = something(colonresolved)
    dx = _decompose(ctx, xraw, false)
    dx === nothing && return nothing
    dx[2] isa Type || return nothing
    # The twin's range construction and `view` call must statically resolve to
    # concrete range and array types: then the twin's `view` provably succeeds
    # (with identical bounds behavior: `a:a` in-bounds ⟺ `a` in-bounds), the
    # view holds exactly one element, and scalar `getindex` is that element.
    trngs = Any[]
    loexprs = Any[]
    lotypes = Any[]
    for idx in vidx
        lo = idx.args[2]
        dlo = _decompose(ctx, lo, false)
        dlo === nothing && return nothing
        push!(loexprs, dlo[1])
        push!(lotypes, dlo[2])
        trng = _static_type(colonfn, dlo[2], dlo[2])
        trng isa DataType && trng <: AbstractRange || return nothing
        push!(trngs, trng)
    end
    tview = _static_type(Base.view, dx[2], trngs...)
    tview isa DataType && tview <: AbstractArray || return nothing
    getexpr = Expr(:call, GlobalRef(Base, :getindex), dx[1], loexprs...)
    T = _static_type(Base.getindex, dx[2], lotypes...)
    op = f === Base.sum ? Base.add_sum : f === Base.prod ? Base.mul_prod : nothing
    op === nothing && return (getexpr, T)
    R = _static_type(Base.reduce_first, typeof(op), T)
    R === T && isconcretetype(T) && return (getexpr, T)
    (Expr(:call, GlobalRef(Base, :reduce_first), GlobalRef(Base, nameof(op)), getexpr), R)
end

function _decompose_broadcast(ctx::_FusedDecomposition, base::Symbol, rawargs,
                              allow_lazy_broadcast::Bool, fuse_scale::Bool)
    haskey(ctx.argmap, base) &&
        return _decompose_argument_broadcast(ctx, base, rawargs, allow_lazy_broadcast, fuse_scale)
    rf = _nonalloc_resolve_function(ctx.mod, base)
    rf === nothing && return nothing
    _decompose_broadcast(ctx, rf[1], rf[2], rawargs, allow_lazy_broadcast;
                         fuse_scale, literal_power = _kernel_literal_power(base, rawargs))
end

# A callable the cell receives (`f.(x)` over a plate operand `f`, as RKPPL
# passes a captured helper into a cell) broadcasts as a constant function does:
# the operand is the broadcast's function and its type types the result. Before,
# such a broadcast left the whole statement to one opaque call, which allocated
# its result, and every array it built, in every cell.
function _decompose_argument_broadcast(ctx::_FusedDecomposition, base::Symbol,
                                       rawargs, allow_lazy_broadcast::Bool, fuse_scale::Bool)
    F = get(ctx.argtypes, base, Any)
    F isa DataType && isconcretetype(F) &&
        !(F <: Union{Number,AbstractArray,Tuple,NamedTuple,Type}) || return nothing
    marks = (length(ctx.stmts), length(ctx.ops), length(ctx.caches))
    d = _decompose_broadcast(ctx, nothing, ctx.argmap[base], rawargs,
                             allow_lazy_broadcast; fuse_scale, ftype = F)
    if d !== nothing
        T = allow_lazy_broadcast ? _static_type(Base.Broadcast.materialize, d[2]) : d[2]
        isconcretetype(T) && return d
    end
    resize!(ctx.stmts, marks[1])
    resize!(ctx.ops, marks[2])
    resize!(ctx.caches, marks[3])
    nothing
end

function _decompose_broadcast(ctx::_FusedDecomposition, f, fref,
                              rawargs, allow_lazy_broadcast::Bool;
                              literal_power::Bool = false, fuse_scale::Bool = true,
                              ftype = _nonalloc_constant_type(f))
    exponent_type = literal_power ? typeof(Val(rawargs[2])) : nothing
    if literal_power
        rawargs = Any[fref, rawargs[1],
            Expr(:call, GlobalRef(Base, :Val), rawargs[2])]
        f = Base.literal_pow
        fref = GlobalRef(Base, :literal_pow)
        ftype = _nonalloc_constant_type(f)
    end
    # In `other .+ a * f.(row)` the product must evaluate over row's own
    # axes, even when other expands the result or makes it empty. Only let
    # a scale join this dotted tree if no sibling can change its axes.
    if fuse_scale && length(rawargs) > 1
        fuse_scale = count(x -> !(_nonalloc_expr_type(ctx.argtypes, x) <: Number),
                           rawargs) <= 1
    end
    decomposed = _decompose_arguments(ctx, rawargs; fuse_scale)
    decomposed === nothing && return nothing
    args, types = decomposed
    # The source supplies an Int literal here. Inferring Val from Int alone
    # forgets that literal, widening the broadcast's result and its cache slot.
    # Keep the emitted Val call, but retain its exact type for preparation.
    literal_power && (types[3] = exponent_type)
    # A softplus broadcast that is materialized by itself, over arrays or
    # vector-safe arithmetic of arrays, is a vector loop: it applies the
    # vector softplus (shared_softplus.jl). Fused into a larger broadcast it
    # keeps the source's, since that loop may hold a call that stays scalar.
    twin = allow_lazy_broadcast ? nothing : _vector_softplus_twin(f)
    if twin !== nothing && _vector_safe_broadcast(types)
        f = getglobal(@__MODULE__, twin)
        fref = GlobalRef(@__MODULE__, twin)
        ftype = _nonalloc_constant_type(f)
        # Whether its loop folds (`_materialize_direct!`), read before it runs.
        _vector_folds()
    end
    BT = _static_type(Base.Broadcast.broadcasted, ftype, types...)
    # A costly vector operand of a matrix's broadcast is stored first
    # (`_spread_expr`), in a buffer of its own.
    if _spread_matrix(BT)
        store(ex, B) = (S = _static_type(Base.Broadcast.materialize, B);
            S isa Type && _cell_broadcast_tree_eltype(B, Base.get_world_counter(), Any[]) !== nothing ?
                (_materialize_broadcast!(ctx, ex, S), S) : nothing)
        for i in eachindex(args)
            _spread_costly(types[i]) || continue
            stored = store(args[i], types[i])
            stored === nothing || ((args[i], types[i]) = stored)
        end
        division = _spread_division(ftype)
        if division !== nothing && _spread_column(last(types))
            part, helper = division
            ref(g) = GlobalRef(@__MODULE__, _nameof(g))
            stored = store(Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), ref(part), args[2:end]...),
                _static_type(Base.Broadcast.broadcasted, typeof(part), types[2:end]...))
            if stored !== nothing
                push!(args, stored[1]); push!(types, stored[2])
                f, fref, ftype = helper, ref(helper), typeof(helper)
            end
        end
        BT = _static_type(Base.Broadcast.broadcasted, ftype, types...)
    end
    bc = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted),
              fref, args...)
    allow_lazy_broadcast && return (bc, BT)
    T = _static_type(Base.Broadcast.materialize, BT)
    T isa Type && !_gives_one_result(BT) || return nothing
    (_materialize_broadcast!(ctx, bc, T), T)
end

# Over numbers and `Ref`s alone a broadcast makes no array: it gives what its
# function returns, which may be one of the arguments. Such a call is left as it
# is written, unless it gives a number.
_gives_one_result(@nospecialize(BT)) =
    BT isa Type && BT <: Base.Broadcast.Broadcasted{<:Base.Broadcast.AbstractArrayStyle{0}} &&
    !isbitstype(_static_type(Base.Broadcast.materialize, BT))

function _materialize_broadcast!(ctx::_FusedDecomposition, bc, T)
    isconcretetype(T) && isbitstype(T) &&
        return Expr(:call, GlobalRef(Base.Broadcast, :materialize), bc)
    _emit_step!(ctx, _MaterializeStep(), T, bc)
end

# An operand of a dotted call. Base defines the unary minus of an array as
# its elementwise negation (`broadcast_preserving_zero_d(-, A)`), so inside
# the enclosing broadcast an operand `-A`, as in `log1pexp.(-x)`, reads the
# same values as `.-A`: it joins the broadcast lazily instead of materializing
# a negated copy on every call. A product or quotient of an array and a number
# (`_scalar_array_op`), as in `exp.(c * x)`, joins it the same way. Every
# other operand decomposes as before.
function _decompose_broadcast_operand(ctx::_FusedDecomposition, raw, fuse_scale::Bool)
    if fuse_scale && raw isa Expr && raw.head === :call && length(raw.args) == 3
        rf = _update_callee(ctx.mod, first(raw.args), ctx.argmap)
        if rf !== nothing && _scale_operator(rf[1])
            return _decompose_call_resolved(ctx, raw.args[1], rf[1], rf[2],
                                            raw.args[2:3], true)
        end
    end
    if raw isa Expr && raw.head === :call && length(raw.args) == 2 &&
       raw.args[1] === :-
        rf = _nonalloc_resolve_function(ctx.mod, :-)
        if rf !== nothing && rf[1] === Base.:-
            marks = (length(ctx.stmts), length(ctx.ops), length(ctx.caches))
            d = _decompose(ctx, raw.args[2], false)
            d === nothing && return nothing
            A = d[2]
            if A isa Type && isconcretetype(A) && A <: AbstractArray{<:Number}
                BT = _static_type(Base.Broadcast.broadcasted, typeof(Base.:-), A)
                return (Expr(:call, GlobalRef(Base.Broadcast, :broadcasted),
                             rf[2], d[1]), BT)
            end
            # Not an array of numbers: drop the operand's steps and decompose
            # the call as any other.
            resize!(ctx.stmts, marks[1])
            resize!(ctx.ops, marks[2])
            resize!(ctx.caches, marks[3])
        end
    end
    _decompose(ctx, raw, true, fuse_scale)
end

# Base's product or quotient of an array and a number, `a * x`, `x * a`,
# `x / a` or `a \ x` (`_scalar_array_method`), is that array's elementwise
# broadcast: for an array of rank one or more, `broadcast_preserving_zero_d`
# is `materialize(broadcasted(op, ...))`. The operation (`*`, `/` or `\`) when
# a call of `f` (`*`, `/`, `\` or `_native_mul`) with arguments of the
# concrete `types` is that method, else `nothing`. Callers also require the
# result to be an `Array`, as the broadcast of a range or of an adjoint vector
# is not. `zero(x)` of an array of numbers is `zero.(x)` in the same way.
function _scalar_array_op(f, types)
    f === Base.zero && return length(types) == 1 && _bits_number_array(types[1]) ? f : nothing
    op = f === _native_mul ? Base.:* : f
    length(types) == 2 && all(t -> t isa DataType && isconcretetype(t), types) &&
        _scalar_array_method(op, types...) || return nothing
    ndims(types[1] <: Number ? types[2] : types[1]) >= 1 || return nothing
    f === _native_mul && !_native_mul_forwards(types) && return nothing
    op
end

_bits_number_array(T) = T isa DataType && isconcretetype(T) && T <: Array && ndims(T) >= 1 &&
    eltype(T) <: Number && isbitstype(eltype(T)) && eltype(T) !== Bool  # `zero.(x)` of Booleans is a `BitArray`.

_scale_operator(f) = f === Base.:* || f === _native_mul || f === Base.:/ || f === Base.:\

# Fuse the array operand in `c * (y .- m)` only if the fused broadcast still
# materializes to the original result type. A dotted scalar, for example,
# must be evaluated once even if the array is empty.
function _decompose_scalar_array(ctx::_FusedDecomposition, op, args, types, T,
                                 dotted, operand_type, lazy::Bool)
    if dotted !== nothing
        types[dotted] <: Array || return nothing
        types = copy(types)
        types[dotted] = operand_type
    end
    BT = _static_type(Base.Broadcast.broadcasted, typeof(op), types...)
    _static_type(Base.Broadcast.materialize, BT) === T || return nothing
    bc = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted),
              GlobalRef(Base, _nameof(op)), args...)
    lazy && return (bc, BT)
    (_emit_step!(ctx, _MaterializeStep(), T, bc), T)
end

# An index a gather step reads: a scalar, range, colon or integer vector
# (`_LaneIndex`), or an array of any rank of integers or `CartesianIndex`es (the
# positions `argmin(A; dims)` gives), whose shape the result
# takes (`haz[lagwin]` for an index matrix `lagwin`). Before, an index matrix
# left the whole statement to one opaque allocating call, so a `cumsum` or
# `cumprod(…; dims)` beside it never reached its own destination step.
_gather_index_type(t) = t isa Type && (t <: _LaneIndex ||
    t <: AbstractArray{<:Union{Integer,CartesianIndex}})

function _decompose_getindex(ctx::_FusedDecomposition, xraw, idxraws)
    dx = _decompose(ctx, xraw, false)
    dx === nothing && return nothing
    # An entry of a tuple at a literal position, such as one array of a helper's
    # results (`parts[2] .* x`): the value the tuple holds, read where the source
    # reads it, as a field of a bundle is (`_decompose_dotcall`).
    if length(idxraws) == 1 && only(idxraws) isa Int && dx[2] isa DataType &&
       dx[2] <: Union{Tuple,NamedTuple} && isconcretetype(dx[2]) &&
       1 <= only(idxraws) <= fieldcount(dx[2])
        return (Expr(:call, GlobalRef(Base, :getindex), dx[1], only(idxraws)),
                fieldtype(dx[2], only(idxraws)))
    end
    decomposed = if any(raw -> _nonalloc_mentions(raw, :end) ||
                               _nonalloc_mentions(raw, :begin), idxraws)
        dx = _traced_value!(ctx, dx)
        _decompose_end_indices(ctx, dx, idxraws)
    else
        _decompose_arguments(ctx, idxraws)
    end
    decomposed === nothing && return nothing
    idxs, itypes = decomposed
    T = _static_type(Base.getindex, dx[2], itypes...)
    isconcretetype(T) && isbitstype(T) &&
        return (Expr(:call, GlobalRef(Base, :getindex), dx[1], idxs...), T)
    dx[2] isa Type && dx[2] <: AbstractArray || return nothing
    all(_gather_index_type, itypes) || return nothing
    if any(t -> t <: Integer, itypes)
        # A slice drops its scalar axes. An all-scalar read may return a
        # mutable element of the input, which cannot seed a destination. A body,
        # which follows whose storage a value is (`_body_reached`), reads such an
        # array in place, as in `2 .* rows[k]`.
        if all(t -> t <: Integer, itypes)
            ctx.guards !== nothing && T isa DataType && isconcretetype(T) && T <: Array || return nothing
            return (Expr(:call, GlobalRef(Base, :getindex), dx[1], idxs...), T)
        end
        dx[2] <: StridedArray && T <: Array || return nothing
    end
    # A dedicated gather step whose arguments are the array and the index
    # values: one-dimensional vector gathers copy without constructing the
    # intermediate view object (which otherwise escapes once per call), while
    # every other shape takes the same view-plus-materialize computation the
    # in-place layer applies below, so behavior never regresses.
    (_emit_step!(ctx, _GatherStep(), T, dx[1], idxs...), T)
end

# An operand `x[I]` of an enclosing broadcast or running scan, for one integer
# index array `I` (any rank; a range included, a Bool mask not): the values
# read through `I` where they are used (`_IndexGather`), not copied into a
# buffer of their own first. `x` and `I` are evaluated in the order `x[I]`
# evaluates them, and every index is checked before any entry is read, as
# `x[I]` checks them. `nothing`, with no step left behind, for any other read:
# the caller decomposes it as a gather (`_decompose_getindex`).
function _decompose_index_gather(ctx::_FusedDecomposition, xraw, iraw)
    (_nonalloc_mentions(iraw, :end) || _nonalloc_mentions(iraw, :begin)) &&
        return nothing
    marks = (length(ctx.stmts), length(ctx.ops), length(ctx.caches))
    dx = _decompose(ctx, xraw, false)
    di = dx === nothing ? nothing : _decompose(ctx, iraw, false)
    if di !== nothing
        X, I = dx[2], di[2]
        if X isa DataType && isconcretetype(X) && X <: AbstractArray &&
           I isa DataType && isconcretetype(I) && I <: AbstractArray{<:Integer} &&
           !(eltype(I) <: Bool)
            G = _static_type(_IndexGather, X, I)
            G isa DataType && isconcretetype(G) && G <: _IndexGather &&
                return (Expr(:call, GlobalRef(@__MODULE__, :_IndexGather),
                             dx[1], di[1]), G)
        end
    end
    resize!(ctx.stmts, marks[1])
    resize!(ctx.ops, marks[2])
    resize!(ctx.caches, marks[3])
    nothing
end

# `cumsum`/`cumprod(A; dims = axis)` whose operand `A` is elementwise: a
# dotted call, kept lazy as inside an enclosing broadcast, or an index gather
# (`_IndexGather`). The scan computes each entry of `A` where its loop reads
# it (`_rk_accumulate!`), so `A` takes no buffer and no pass of its own: one
# loop carries the recurrence along `axis` and evaluates the operand.
# Covered: a float matrix along either axis, the destination method's
# shapes. `nothing`, with no step left behind, for any other operand: the
# caller then materializes it as before.
function _decompose_scan_operand(ctx::_FusedDecomposition, f, axis::Int, raw)
    (axis == 1 || axis == 2) || return nothing
    marks = (length(ctx.stmts), length(ctx.ops), length(ctx.caches))
    d = _decompose(ctx, raw, true)
    if d !== nothing
        expr, A = d
        M = if A isa DataType && A <: Base.Broadcast.Broadcasted
            _static_type(Base.Broadcast.materialize, A)
        elseif A isa DataType && A <: _IndexGather
            _static_type(copy, A)
        else
            nothing
        end
        if M isa DataType && isconcretetype(M) && M <: Matrix{<:Base.IEEEFloat} &&
           _static_dims_type(f, axis, M) === M
            return (_emit_step!(ctx, _AccumulateStep(f, axis), M, expr), M)
        end
    end
    resize!(ctx.stmts, marks[1])
    resize!(ctx.ops, marks[2])
    resize!(ctx.caches, marks[3])
    nothing
end

# Whether an index expression reads `endpoint` (`end` or `begin`) of the
# array it indexes. One inside a nested indexing expression belongs to that.
_nonalloc_mentions(ex, endpoint::Symbol) = ex === endpoint ||
    ex isa Expr && !(ex.head in (:ref, :quote, :inert)) &&
    any(a -> _nonalloc_mentions(a, endpoint), ex.args)

# The indices of `x[i, …]` when one reads `end` or `begin`: Julia lowers them
# in index `d` of `n` to `lastindex(x, d)` and `firstindex(x, d)` (without `d`
# for one index), as `_kernel_ref_endpoints` resolves them, so each index
# that reads one does, with `x` evaluated once beforehand. A nested indexing
# expression binds them again for its own indices.
function _decompose_end_indices(ctx::_FusedDecomposition, (x, Tx), idxraws)
    Tx isa Type || return nothing
    n = length(idxraws)
    endpoints = ((:end, :lastindex), (:begin, :firstindex))
    outer = _runtime_collect(haskey(ctx.argmap, e) ? (ctx.argmap[e], ctx.argtypes[e]) : nothing
             for (e, _) in endpoints)
    args = Any[]
    types = Any[]
    try
        for (d, raw) in enumerate(idxraws)
            for (endpoint, f) in endpoints
                _nonalloc_mentions(raw, endpoint) || continue
                call = n == 1 ? Expr(:call, GlobalRef(Base, f), x) :
                    Expr(:call, GlobalRef(Base, f), x, d)
                L = n == 1 ? _static_type(getglobal(Base, f), Tx) :
                    _static_type(getglobal(Base, f), Tx, Int)
                L isa Type && L <: Integer || return nothing
                tmp = gensym(endpoint === :end ? :traced_end : :traced_begin)
                push!(ctx.stmts, Expr(:(=), tmp, call))
                ctx.argmap[endpoint], ctx.argtypes[endpoint] = tmp, L
            end
            index = _decompose(ctx, raw, false)
            index === nothing && return nothing
            push!(args, index[1])
            push!(types, index[2])
        end
    finally
        for ((endpoint, _), saved) in zip(endpoints, outer)
            if saved === nothing
                delete!(ctx.argmap, endpoint)
                delete!(ctx.argtypes, endpoint)
            else
                ctx.argmap[endpoint], ctx.argtypes[endpoint] = saved
            end
        end
    end
    (args, types)
end

# A vector literal `[a, b, ...]` without splats, keywords or rows.
_nonalloc_vect_operand(node) = node isa Expr && node.head === :vect &&
    !any(a -> a isa Expr && a.head in (:..., :parameters, :kw), node.args)

# `vcat([a, b], v)`, as RKPPL writes a coefficient vector of scalar
# parameters (`vcat([alpha], [beta])`) or a scan trajectory after its initial
# values (`vcat([x1, x2], rest)`). Julia builds each literal as a fresh vector
# before concatenating it. When the literal's elements are numbers whose
# promoted type is the element type of the result, those elements are the
# result's rows, each converted once to that type, which is what
# `vcat(a, b, v)` computes. The step concatenates them with the native body's
# `vcat` (`_native_vcat`), which native Enzyme reverse differentiates over
# numbers beside vectors, so neither the literals nor the result are allocated
# on each call. Any other literal keeps the whole-recipe fallback.
function _decompose_vcat_numbers(ctx::_FusedDecomposition, rawargs)
    operands = Any[]       # the step's arguments
    operand_types = Any[]
    authored_types = Any[] # the types `vcat` sees in the source
    literal_eltypes = Any[]
    for raw in rawargs
        if _nonalloc_vect_operand(raw)
            isempty(raw.args) && return nothing
            decomposed = _decompose_arguments(ctx, raw.args)
            decomposed === nothing && return nothing
            args, types = decomposed
            all(t -> t isa Type && isconcretetype(t) && t <: Number, types) ||
                return nothing
            P = promote_type(types...)
            push!(literal_eltypes, P)
            push!(authored_types, Vector{P})
            append!(operands, args)
            append!(operand_types, types)
        else
            d = _decompose(ctx, raw, false)
            d === nothing && return nothing
            push!(operands, d[1])
            push!(operand_types, d[2])
            push!(authored_types, d[2])
        end
    end
    T = _static_type(Base.vcat, authored_types...)
    T isa DataType && isconcretetype(T) && T <: Vector && isbitstype(eltype(T)) ||
        return nothing
    all(P -> P === eltype(T), literal_eltypes) || return nothing
    _static_type(_native_vcat, operand_types...) === T || return nothing
    (_emit_step!(ctx, _ConcatenateStep(_native_vcat), T, operands...), T)
end

# Try to decompose one fused-source recipe statement. Returns
# `(stmts, result_type)` or `nothing` (fall back to the whole-recipe step).
function _decompose_fused_recipe!(prog::_StepProgram, r::Recipe, callargs,
                                  input_types, lhs)
    op = r.op
    # A call through a port is a fused expression with the port as its callee.
    _kernel_expression_form(kernel_sourceop_form(op)) || return nothing
    # The source reads its inputs by its parameter names, not by the input
    # values' names (`_lane_source_params`); a capturing source keeps its step.
    # A lazy branch's source is its `if`, over its all-in-one closure's
    # parameters (`_lane_source_callable`).
    params = _lane_source_params(_lane_source_callable(getfield(op, :f)), r)
    params === nothing && return nothing
    ctx = _FusedDecomposition(_kernel_endpoint_source_module(op),
                              _lane_source_arguments(params, callargs),
                              _lane_source_arguments(params, input_types),
                              Any[], Any[], Any[], length(prog.ops),
                              prog.cache_apply)
    call = _difference_sum_call(r.source, ctx.mod, params)
    d = if call !== nothing && _difference_sum_types(input_types[call.x], input_types[call.m])
        T = input_types[call.x]
        step = _RowReduceStep(sum, call.dims, abs2)
        (_emit_step!(ctx, step, T, callargs[call.x], callargs[call.m]), T)
    elseif Meta.isexpr(r.source, (:block, :let))
        _decompose_fused_update!(ctx, r.source, op, input_types, params)
    else
        _unset_locals!(ctx, r.source)
        _decompose(ctx, r.source, false)
    end
    d === nothing && return nothing
    append!(prog.ops, ctx.ops)
    append!(prog.caches, ctx.caches)
    stmts = ctx.stmts
    push!(stmts, Expr(:(=), lhs, d[1]))
    (stmts, d[2])
end

# A `@kernel` statement whose value is a `begin … end` block that makes an
# array, fills it by indexed stores and returns it (`out = zeros(n); for t in
# 1:n; out[t] = …; end; out`) is the update a `@traceable` helper's body may
# be (`_decompose_copy_update!`), over the statement's inputs: the array is
# owned storage the program refills on every call, and the stores run where
# the statement ran them. Any other block keeps its whole-recipe step.
# One compiled method for every statement: its operation has a type of its own.
Base.@nospecializeinfer function _decompose_fused_update!(
        ctx::_FusedDecomposition, source::Expr, @nospecialize(op), input_types,
        @nospecialize(params))
    lines = _nonalloc_straight_line(source)
    lines === nothing && return nothing
    statements, body = lines
    updated = _decompose_copy_update!(ctx, statements, body, op, input_types, params, ())
    updated === nothing || return updated
    _decompose_body!(ctx, statements, body, op, input_types, (;))
end

# --- authored-plate cache slots ---------------------------------------------

# An authored plate's borrowed cache is seeded as a concrete empty Array so
# later calls reuse it through `broadcast!`. When the batched argument types
# are statically known, the broadcast rank is too, and a rank-concrete slot
# keeps the whole plate call inference-visible instead of loading an unranked
# `Array{T}` on every invocation.
function _plate_broadcast_rank(::Val{A}, argtypes) where {A}
    all(t -> t isa Type && isconcretetype(t), argtypes) || return nothing
    BT = _static_type(_authored_plate_broadcast, Val{A}, argtypes...)
    if BT <: Base.Broadcast.Broadcasted && isconcretetype(BT)
        axes_type = BT.parameters[2]
        axes_type <: Tuple && return length(axes_type.parameters)
    end
    # Wide tuples of operands can defeat inference of Broadcasted itself.
    # Dense array, tuple and scalar types still prove Julia's result rank.
    ranks = Int[]
    for (i, T) in enumerate(argtypes)
        (i in A || T <: Number) && continue
        if T <: AbstractArray
            push!(ranks, ndims(T))
        elseif T <: Tuple
            push!(ranks, 1)
        else
            return nothing
        end
    end
    maximum(ranks; init=0)
end

# The recorded result type of an authored plate uses the inferred concrete
# element type (`_authored_plate_result_eltype`) rather than the plan-level
# `Any` of an unannotated body, as the ordinary native lowering does.
_nested_plate_cache(op, argtypes, T, N, cell::Plan, bound) = nothing
_nested_plate_result_type(slot) = Any
function _nonalloc_plan_result_types(kernel, argument_types)
    p = kernel.plan
    types = _nonalloc_value_types(p, argument_types)
    _tuple(get(types, canon_id(p.graph, v.id), Any) for v in p.want)
end
# Static types of every value of `p`, keyed by canonical value id, from the
# HAVE argument types. A typed local has the type its declaration converts to:
# after `v::Vector{Float32} = cumsum(x)` every reader gets `Float32` entries.
# `computed` receives, for a local declared as another type than an `Array`, the
# type of what is assigned to it, which is what a lane of its producer keeps.
function _nonalloc_value_types(p::Plan, argument_types, computed = nothing)
    types = _plan_value_types(p, argument_types) do recipe, inputs
        results = _recipe_output_types(recipe, _nonalloc_recipe_type(recipe.op, inputs,
            length(recipe.outputs) == 1 ? valtype(only(recipe.outputs)) : Any))
        _runtime_map(recipe.outputs, results) do output, T
            held = _assigned_value_type(_assigned_type(recipe, output), T)
            computed === nothing || held === T || held isa Type && held <: Array ||
                (computed[canon_id(p.graph, output.id)] = T)
            held
        end
    end
    for r in p.recipes
        arms = _region_arms(r.op)
        arms === nothing && continue
        joined = Dict{ValueId,Any}()
        for arm in arms
            inputs = _runtime_collect(get(types, canon_id(p.graph, v.id), Any) for v in arm.have)
            for (id, T) in _nonalloc_value_types(arm, inputs, computed)
                joined[id] = haskey(joined, id) ? typejoin(joined[id], T) : T
            end
        end
        # A region's value is bounded from above both by the inference of its
        # whole operation, the type the plan's later values were computed from
        # above, and by the join of its arms' values, so by their intersection
        # (`_nonalloc_tighter_type`). The join alone widened it: an arm the
        # condition rules out for these input types (the `else` of
        # `typeof(past) <: AbstractMatrix ? f(past) : g(past)` for a matrix)
        # can be untypable, `Any`, and every value read from the region then
        # lost its type, down to a `Ref{Any}` lane slot for a plate over it.
        outputs = Set{ValueId}(_operand_ids(p.graph, r.outputs))
        for (id, T) in joined
            types[id] = id in outputs && haskey(types, id) ?
                _nonalloc_tighter_type(types[id], T) :
                haskey(types, id) ? typejoin(types[id], T) : T
        end
    end
    types
end
Base.@nospecializeinfer _nonalloc_recipe_type(@nospecialize(op), types,
                                              @nospecialize(declared::Type = Any)) =
    _static_type(op, types...)
function _nonalloc_recipe_type(op::_AuthoredScanOp{K,A,I,H}, types,
                               declared::Type = Any) where {K,A,I,H}
    H && return _static_type(op, types...)
    output = last(_nonalloc_plan_result_types(op.kernel,
                                              _scan_step_argument_types(op, types)))
    _scan_result_type(op, types, output)
end
# A plate's type names its body kernel, so every plate has a type of its own:
# these four are compiled once, not once per plate of the program being typed.
Base.@nospecializeinfer _nonalloc_recipe_type(@nospecialize(op::_AuthoredPlateOp), types,
                                              @nospecialize(declared::Type = Any)) =
    _plate_result_type(op, types, declared)

# A declared array output (`y::Vector{Float64} = plate(...)`) fixes the
# element type and rank the native kernel's typed local converts the plate's
# result to (`_declare_typed_output!`). Returns `(eltype, rank)`, either
# `nothing` when the declaration leaves it open.
function _declared_array_layout(::Type{D}) where {D}
    D <: AbstractArray || return (nothing, nothing)
    E = eltype(D)
    rank = findfirst(n -> D <: AbstractArray{<:Any,n}, 0:16)
    (isconcretetype(E) ? E : nothing, rank === nothing ? nothing : rank - 1)
end

Base.@nospecializeinfer function _nonalloc_plate_eltype(
        @nospecialize(op::_AuthoredPlateOp), argtypes, @nospecialize(declared::Type = Any))
    A = _plate_atomic_positions(op)
    T = _authored_plate_result_eltype(op, argtypes)
    # A zero-axis broadcast returns the cell itself. Its array declaration
    # therefore describes that cell, not an outer array's element type.
    E = _plate_broadcast_rank(Val(A), argtypes) === 0 ? nothing :
        first(_declared_array_layout(declared))
    E === nothing || return E
    isconcretetype(T) && return T
    elements = _runtime_collect((i in A || argtypes[i] <: Number) ? argtypes[i] : eltype(argtypes[i])
        for i in eachindex(argtypes))
    only(_nonalloc_plan_result_types(getfield(op, :kernel), elements))
end
Base.@nospecializeinfer function _nonalloc_plate_rank(
        @nospecialize(op::_AuthoredPlateOp), argtypes, @nospecialize(declared::Type))
    N = _plate_broadcast_rank(Val(_plate_atomic_positions(op)), argtypes)
    N === nothing ? last(_declared_array_layout(declared)) : N
end

Base.@nospecializeinfer function _plate_result_type(
        @nospecialize(op::_AuthoredPlateOp), argtypes, @nospecialize(declared::Type = Any))
    T = _nonalloc_plate_eltype(op, argtypes, declared)
    N = _nonalloc_plate_rank(op, argtypes, declared)
    N === 0 ? T : N === nothing ? Array{T} : Array{T,N}
end

# --- program builder ---------------------------------------------------------

# A plate whose cells return arrays stays one cache step: its slot
# (`_nested_plate_cache`, the MutatingFunctions extension) reuses the cells'
# arrays as well as the outer array, where the native plate lowering would
# allocate every cell's array afresh. Wrapping the plate keeps the lowering
# from inlining it; calling the wrapper is the plate's own call.
struct _NonallocNestedPlate{P,S}
    plate::P
    slot::S
end
(op::_NonallocNestedPlate)(args...) = op.plate(args...)

# `bound` holds the values of `p` that are bound data: a cell reads no slice of
# one in place (`readonly_slices.jl`), however deep its plate is nested.
function _nonalloc_nested_plates(p::Plan, types::AbstractDict, bound)
    g = p.graph
    bound = union(bound, _readonly_bound_values(p))
    changed = false
    recipes = _runtime_map(p.recipes) do r
        arms = _region_arms(r.op)
        if arms !== nothing
            first, second = _nonalloc_nested_plates(arms[1], types, bound),
                            _nonalloc_nested_plates(arms[2], types, bound)
            first === arms[1] && second === arms[2] && return r
            changed = true
            return Recipe(r.id, r.inputs, r.outputs,
                _region_with_arms(r.op, first, second), r.cost,
                r.cse_key, r.effectful, r.source)
        end
        r.op isa _AuthoredPlateOp && length(r.outputs) == 1 || return r
        argtypes = Any[get(types, canon_id(g, v.id), Any) for v in r.inputs]
        declared = valtype(only(r.outputs))
        T = _nonalloc_plate_eltype(r.op, argtypes, declared)
        T isa Type && T <: AbstractArray || return r
        slot = _nested_plate_cache(r.op, argtypes, T,
            _nonalloc_plate_rank(r.op, argtypes, declared),
            _readonly_cell_plan(p, r, types, bound), _readonly_bound_ports(p, r, bound))
        slot === nothing && return r
        changed = true
        Recipe(r.id, r.inputs, r.outputs, _NonallocNestedPlate(r.op, slot),
               r.cost, r.cse_key, r.effectful, r.source)
    end
    changed || return p
    producer = _producers(g, recipes)
    Plan(g, p.have, p.want, recipes, producer, p.cost, p.candidates)
end

# A lane slot: the kernel-owned buffer of one materialized authored plate or
# scan output, top-level dotted call or array slice (the `recycle` protocol of
# `_lower_with_ops`, `_lane_reuse`/`_lane_keep!`). Its producer fills it in
# place once it holds a buffer of the right element type and axes, and keeps
# its first allocation otherwise. Its operation-table entry is never called.
struct _NonallocLane end

# A lane's slot, typed by its value's inferred type so that the program reads it
# concretely: a dense array (`_lane_reuse`), or the named tuple of a history's
# column arrays (`_scan_history_columns`). A value of any other or of an
# uninferred type keeps a `Ref{Any}`, whose read infers `Any`.
_nonalloc_lane_slot(@nospecialize(A)) = _nonalloc_typed_lane(A) ?
    Base.RefValue{Union{Nothing,A}}(nothing) : Ref{Any}(nothing)
_nonalloc_typed_lane(@nospecialize(A)) = A isa DataType && isconcretetype(A) &&
    (A <: Array || A <: NamedTuple && all(T -> T <: Array, fieldtypes(A)))

function _nonalloc_lanes(p::Plan, types::AbstractDict)
    g = p.graph
    have_ids = Set(canon_id(g, v.id) for v in p.have)
    recycle = Pair{ValueId,Symbol}[]
    for r in p.recipes
        arms = _region_arms(r.op)
        if arms !== nothing
            for arm in arms, pair in _nonalloc_lanes(arm, types)
                any(p -> first(p) == first(pair), recycle) || push!(recycle, pair)
            end
            continue
        end
        # An effect may retain the value it was given; its storage stays fresh.
        length(r.outputs) == 1 && !r.effectful || continue
        cid = canon_id(g, only(r.outputs).id)
        cid in have_ids && continue
        # A scalar slice `x[i]` is a value, not storage.
        T = get(types, cid, Any)
        T isa Type && isconcretetype(T) && isbitstype(T) && continue
        get(p.producer, cid, nothing) === r || continue
        any(pair -> first(pair) == cid, recycle) && continue
        # Fused sources take the step rule instead: their decomposition also
        # reuses the buffers of the calls inside a dotted expression. A
        # gathered row sum (`_GatheredRowSum`) fills its lane's buffer.
        r.op isa Union{_AuthoredPlateOp,_AuthoredScanOp,_GatheredRowSum} || continue
        push!(recycle, cid => gensym(Symbol(only(r.outputs).name, :_lane)))
    end
    recycle
end

function _nonalloc_argument_types(types::Dict{Symbol,Any}, callargs)
    Any[a isa Symbol ? get(types, a, Any) :
        a isa Expr ? Any : typeof(a) for a in callargs]
end

# The statements of one block of the native program, each by the rule below,
# except that a row a SIMD loop reads may choose its read with the statements
# that read it (`_nonalloc_row_choice!`).
function _nonalloc_statements!(prog::_StepProgram, recipes::Vector{Recipe},
                               types::Dict{Symbol,Any}, statements, value_names::Set{Symbol})
    out = Any[]
    k = firstindex(statements)
    while k <= lastindex(statements)
        choice = _nonalloc_row_choice!(prog, recipes, types, statements, k, value_names)
        if choice === nothing
            append!(out, _nonalloc_statement!(prog, recipes, types, statements[k], value_names))
            k += 1
        else
            append!(out, choice.statements)
            k = choice.next
        end
    end
    out
end

# The types after a branch: a name keeps a type both arms give it.
function _nonalloc_join_types!(types::Dict{Symbol,Any}, a::Dict{Symbol,Any}, b::Dict{Symbol,Any})
    for name in union(keys(a), keys(b))
        types[name] = typejoin(get(a, name, Any), get(b, name, Any))
    end
    types
end

# One top-level statement of the native program. An operation call
# `lhs = (__callables__[i])(callargs...)` takes the step rule; everything else
# (a constant's read, the inlined plates, scans and cells, lane-filling
# sources, control flow) is kept.
#
# `types` follows the program statement by statement. A value of the plan
# (`value_names`) keeps its planned type wherever the program assigns it. Any
# other local, such as a scan's carry, its sequence element or a value of its
# step body, is typed by the statement that assigns it: by that statement's
# decomposition, or, for a statement kept as it is, by the static type of its
# right-hand side (`_nonalloc_kept_type`). The steps of a scan's peeled first
# step read such locals; untyped, each kept a `Ref{Any}` slot. A statement
# that assigns such a local again (the carry's update, a loop) first drops its
# type, since the new value's type may differ. A destructured tuple of values,
# such as a scan step's `(carry, output) = (next, total)`, types each name by
# its own value. A loop takes the loop rule (`_nonalloc_loop!`).
function _nonalloc_statement!(prog::_StepProgram, recipes::Vector{Recipe},
                              types::Dict{Symbol,Any}, stmt, value_names::Set{Symbol})
    Meta.isexpr(stmt, :for, 2) &&
        return _nonalloc_loop!(prog, recipes, types, stmt, value_names)
    Meta.isexpr(stmt, :local) && for target in stmt.args
        Meta.isexpr(target, :(::), 2) && target.args[1] isa Symbol &&
            (prog.declared[target.args[1]] = target.args[2])
    end
    previous = _nonalloc_forget_locals!(types, value_names, stmt)
    out = _nonalloc_statement_steps!(prog, recipes, types, stmt, value_names)
    if length(out) == 1 && out[1] === stmt && Meta.isexpr(stmt, :(=), 2)
        lhs, rhs = stmt.args
        # The value is computed before the assignment, from the names it
        # assigns as they were: `x = f(x)` reads `x` of its previous type.
        merge!(types, previous)
        if lhs isa Symbol
            T = lhs in value_names ? Any :
                _nonalloc_local_type(prog, lhs, _nonalloc_kept_type(prog, recipes, types, rhs))
            foreach(name -> delete!(types, name), keys(previous))
            _nonalloc_type_kept!(types, lhs, T)
        elseif Meta.isexpr(lhs, :tuple) && Meta.isexpr(rhs, :tuple, length(lhs.args))
            # Every right-hand value is evaluated before any name is assigned.
            kept = Any[_nonalloc_kept_type(prog, recipes, types, value) for value in rhs.args]
            foreach(name -> delete!(types, name), keys(previous))
            for (name, T) in zip(lhs.args, kept)
                name isa Symbol && !(name in value_names) &&
                    _nonalloc_type_kept!(types, name, _nonalloc_local_type(prog, name, T))
            end
        else
            foreach(name -> delete!(types, name), keys(previous))
        end
    end
    out
end
_nonalloc_type_kept!(types::Dict{Symbol,Any}, name::Symbol, T) =
    T isa Type && T !== Any && (types[name] = T)

# The static type of the value a kept statement assigns: a direct or inlined
# recipe's result over its arguments' types, as the step rule types a recipe
# call (`_nonalloc_step!`), or else the expression's own. Hoisted calls retain
# their types too, so a broadcast reading them can use a typed buffer. An
# argument can be an expression, such as the row a plate reads at its first
# cell ahead of shared work: it has its own static type. Taken as `Any`, it
# left `a = x[row]` untyped, and `a .+ b` kept a `Ref{Any}` slot.
function _nonalloc_kept_type(prog::_StepProgram, recipes::Vector{Recipe},
                             types::Dict{Symbol,Any}, rhs)
    inlined = _inline_statement_call(rhs)
    if inlined === nothing && Meta.isexpr(rhs, :call)
        slot = _callable_slot(rhs.args[1])
        slot === nothing || (inlined = (slot, rhs.args[2:end]))
    end
    inlined === nothing && return _nonalloc_expr_type(types, rhs, prog.ops)
    i, args = inlined
    1 <= i <= length(recipes) && length(args) == length(recipes[i].inputs) ||
        return Any
    _static_type(prog.ops[i],
        (_nonalloc_expr_type(types, a, prog.ops) for a in args)...)
end

# Drop the type of every local that `ex` assigns, other than the plan's values.
# Returns the types dropped.
function _nonalloc_forget_locals!(types::Dict{Symbol,Any}, value_names::Set{Symbol}, ex)
    previous = Dict{Symbol,Any}()
    for name in _assigned_names!(Set{Symbol}(), ex, _REBINDING_HEADS)
        name in value_names || haskey(types, name) && (previous[name] = pop!(types, name))
    end
    previous
end

# --- loops ------------------------------------------------------------------
# A loop's body runs once per iteration, so a step inside it fills its buffer
# again on every iteration: a scan's steps allocate nothing after its first
# call. That is sound only where no value still in use lives in the buffer
# being refilled. The body's statements take the step rule as any other
# statement does, and then every step it created is checked against what its
# value reaches, by the storage each local may share (`_nonalloc_loop_origins!`):
#
# - a value that reaches a store (`out[i] = x`) or a statement the rule does
#   not know may be retained past the iteration, so its step allocates afresh
#   on every iteration, as before;
# - a value the body carries into its next iteration (a scan's carry) is read
#   there, after the iteration's steps may have refilled its buffer, so its
#   step alternates between two buffers: an iteration writes the one the
#   previous iteration did not. That holds while the carry lives for one
#   iteration; a carry that can hold its own previous value (a tuple carry
#   that shifts, a branch that keeps it) allocates instead;
# - any other value lives within its iteration, and its step keeps one buffer.
#
# A loop that the rule does not cover stays whole, as it was: one with a loop
# of its own as a statement, a jump or a plate inside, one whose body changes a
# carried value's type, one with a step inside a loop nested in a statement's
# value (in both cases its steps are then undone), and one with a step whose
# slot is not a plain value slot.
function _nonalloc_loop!(prog::_StepProgram, recipes::Vector{Recipe},
                         types::Dict{Symbol,Any}, stmt::Expr, value_names::Set{Symbol})
    entry = copy(types)
    _nonalloc_forget_locals!(types, value_names, stmt)
    kept = Any[stmt]
    spec, body = stmt.args
    Meta.isexpr(spec, :(=), 2) && spec.args[1] isa Symbol &&
        Meta.isexpr(body, :block) && _nonalloc_loop_supported(body) || return kept
    variable = spec.args[1]::Symbol
    assigned = _assigned_names!(Set{Symbol}(), body, _REBINDING_HEADS)
    isdisjoint(assigned, value_names) && !(variable in value_names) || return kept
    iterated = _nonalloc_expr_type(entry, spec.args[2])
    iterated isa Type && iterated !== Any || return kept
    # Every iteration's element has this type, not just the first one's.
    element = iterated isa DataType ? eltype(iterated) : Any
    element isa Type && isconcretetype(element) || return kept
    carried = _nonalloc_exposed!(Set{Symbol}(), Set{Symbol}(), assigned, body)
    localtypes = copy(types)
    localtypes[variable] = element
    for name in carried
        T = get(entry, name, Any)
        T isa Type && isconcretetype(T) || return kept
        localtypes[name] = T
    end
    ops0, caches0 = copy(prog.ops), copy(prog.caches)
    undo() = (copy!(prog.ops, ops0); copy!(prog.caches, caches0); kept)
    statements = Any[]
    prog.loop_depth += 1
    try
        for st in body.args
            append!(statements, _nonalloc_statement!(prog, recipes, localtypes, st, value_names))
        end
    finally
        prog.loop_depth -= 1
    end
    # The body must leave every carried value the type it entered with.
    for name in carried
        T = get(localtypes, name, Any)
        T isa Type && T <: entry[name] || return undo()
    end
    new_body = Expr(:block, statements...)
    # A loop nested in a statement's value runs many times per iteration,
    # which the analysis below does not model: it may hold no step.
    _nonalloc_nested_loop_step(new_body, length(prog.ops)) && return undo()
    # One slot per call site: a step of a table entry that existed before the
    # loop (a recipe's own call) may share that entry with a site outside the
    # loop, such as the scan's peeled first step. The loop's site takes an
    # entry of its own, and the shared one is restored.
    sites = Dict{Int,Int}()
    _nonalloc_map_steps!(new_body, length(prog.ops)) do j, call
        j <= length(ops0) || return call
        k = get!(sites, j) do
            _step!(prog, prog.ops[j], prog.caches[j])
        end
        _step_call(k, call.args[4:end]...)
    end
    for j in keys(sites)
        prog.ops[j], prog.caches[j] = ops0[j], caches0[j]
    end
    steps = Set{Int}()
    _nonalloc_map_steps!((j, call) -> (push!(steps, j); call), new_body, length(prog.ops))
    all(j -> _nonalloc_value_slot(prog.caches[j]), steps) || return undo()
    # Where each step's value reaches. Both kinds of entry are untyped here: a
    # set that mixes them compares a typed `:carried` with each as `_symbol_in`
    # says a lookup must not.
    origins = Dict{Symbol,Set{Any}}(name => Set{Any}(Any[:carried]) for name in carried)
    escaped = Set{Any}()
    holders = _nonalloc_holder_steps(prog.caches, steps)
    _nonalloc_loop_origins!(origins, escaped, localtypes, prog.ops, holders, new_body)
    carried_steps = Set{Int}()
    recurrent = false
    for name in carried
        reached = get(origins, name, Set{Any}(Any[:carried]))
        recurrent |= any(j -> j === :carried, reached)
        for j in reached
            j isa Int && push!(carried_steps, j)
        end
    end
    fresh = Set{Int}(j for j in escaped if j isa Int)
    # A carried value that is stored lives on: two buffers in turn would
    # overwrite it two iterations later.
    (recurrent || any(j -> j === :carried, escaped)) && union!(fresh, carried_steps)
    alternating = setdiff(carried_steps, fresh)
    parity = gensym(:loop_parity)
    _nonalloc_map_steps!(new_body, length(prog.ops)) do j, call
        args = call.args[4:end]
        if j in fresh
            prog.caches[j] = nothing
            return _plain_call(j, args...)
        end
        j in alternating || return call
        k = _step!(prog, prog.ops[j], typeof(prog.caches[j])(nothing))
        Expr(:if, parity, call, _step_call(k, _runtime_map(a -> a isa Expr ? copy(a) : a, args)...))
    end
    # A local the loop assigns leaves it with the type of its last assignment,
    # or of its value before the loop, which it keeps when the loop runs no
    # iteration.
    for name in assigned
        T = get(localtypes, name, Any)
        T isa Type && T !== Any || continue
        types[name] = haskey(entry, name) ? typejoin(entry[name], T) : T
    end
    _nonalloc_map_steps!((j, call) -> (push!(prog.loop_steps, j); call), new_body,
                         length(prog.ops))
    isempty(alternating) && return Any[Expr(:for, spec, new_body)]
    pushfirst!(new_body.args, Expr(:(=), parity, Expr(:call, GlobalRef(Base, :!), parity)))
    Any[Expr(:(=), parity, false), Expr(:for, spec, new_body)]
end

# Whether the loop rule covers a body: straight-line statements and branches,
# without a loop as a statement of its own, a `while`, a jump, a nested
# function or a plate's marked block (whose cell loop keeps its own storage).
# A `for` inside a statement's value is covered, such as the loop that a
# generator's `sum` in a scan's step lowers to
# (`let acc = 0.0; for s in 1:n; acc = acc + w[s] * x[s]; end; acc end`):
# the statement rule leaves it as it is, and the loop rule checks that no step
# ended up inside it (`_nonalloc_nested_loop_step`). Each name such a loop
# assigns must be bound inside the statement, by the loop itself, an enclosing
# `let` or a `local` (`bound`), so that what it holds leaves the statement only
# as the statement's value, which `_nonalloc_loop_origins!` follows; a loop
# that assigns a local of the body, or stores into an array or object not bound
# inside the statement, is not covered.
# `statement` is whether `ex` sits where the statement rule walks: the body,
# a branch's arms, and their blocks. `nested` is whether `ex` is inside such a
# loop.
function _nonalloc_loop_supported(ex, statement::Bool = true, nested::Bool = false,
                                  bound::Set{Symbol} = Set{Symbol}())
    ex isa Expr || return true
    ex.head in (:while, :break, :continue, :return, :goto, :symbolicgoto,
                :symboliclabel, :try, :function, :->, :global, :const, :macrocall) &&
        return false
    _is_plate_block(ex) && return false
    if ex.head === :for
        statement && return false
        spec, body = ex.args
        inner = copy(bound)
        for s in (Meta.isexpr(spec, :block) ? spec.args : Any[spec])
            Meta.isexpr(s, :(=), 2) || return false
            _nonalloc_loop_supported(s.args[2], false, nested, bound) || return false
            _lhs_names!(inner, s.args[1])
        end
        return _nonalloc_loop_supported(body, false, true, inner)
    elseif ex.head === :let
        inner = copy(bound)
        bindings, body = ex.args
        for b in (Meta.isexpr(bindings, :block) ? bindings.args : Any[bindings])
            if Meta.isexpr(b, :(=), 2)
                _nonalloc_loop_supported(b.args[2], false, nested, inner) || return false
                _lhs_names!(inner, b.args[1])
            elseif b isa Symbol
                push!(inner, b)
            else
                b isa LineNumberNode || return false
            end
        end
        return _nonalloc_loop_supported(body, false, nested, inner)
    elseif nested && ex.head === :block
        # A `local` declares its names for the rest of the block.
        inner = copy(bound)
        for a in ex.args
            if Meta.isexpr(a, :local)
                for d in a.args
                    Meta.isexpr(d, :(=), 2) || (_lhs_names!(inner, d); continue)
                    _nonalloc_loop_supported(d.args[2], false, true, inner) || return false
                    _lhs_names!(inner, d.args[1])
                end
            else
                _nonalloc_loop_supported(a, false, true, inner) || return false
            end
        end
        return true
    elseif nested && (ex.head === :local || endswith(String(ex.head), "="))
        # An assignment, an updating one (`+=`, `.=`) or a store.
        _nonalloc_writes_bound(ex.args[1], bound) || return false
    end
    inner = statement && ex.head in (:block, :if, :elseif)
    all(a -> _nonalloc_loop_supported(a, inner, nested, bound), ex.args)
end

# Whether everything that an assignment's left side `lhs` writes is in `bound`:
# each name it binds, and the array or object that each store goes into.
function _nonalloc_writes_bound(lhs, bound::Set{Symbol})
    while Meta.isexpr(lhs, :ref) || Meta.isexpr(lhs, :.)
        lhs = lhs.args[1]
    end
    lhs isa Symbol && return lhs in bound
    Meta.isexpr(lhs, :(::), 2) && return _nonalloc_writes_bound(lhs.args[1], bound)
    (Meta.isexpr(lhs, :tuple) || Meta.isexpr(lhs, :parameters)) &&
        return all(a -> _nonalloc_writes_bound(a, bound), lhs.args)
    false
end

# Whether a step call sits inside a `for` nested in a statement's value in the
# loop body `ex`: a loop that `_nonalloc_loop_supported` accepts there. A loop
# the step rule made a statement of its own, such as a comprehension's
# (`_decompose_comprehension`), is left to `_nonalloc_loop_origins!`.
function _nonalloc_nested_loop_step(ex, ops_length::Int, statement::Bool = true,
                                    nested::Bool = false)
    ex isa Expr || return false
    nested && _nonalloc_step_index(ex, ops_length) !== nothing && return true
    inner_nested = nested || ex.head === :for && !statement
    inner_statement = statement && ex.head in (:block, :if, :elseif, :for)
    any(a -> _nonalloc_nested_loop_step(a, ops_length, inner_statement, inner_nested),
        ex.args)
end

# A slot that holds one value of its step and nothing else, which a second
# slot of the same type can stand in for.
_nonalloc_value_slot(slot) = false
_nonalloc_value_slot(slot::Base.RefValue{Union{Nothing,T}}) where {T} = slot[] === nothing
# The `steps` whose value may hold references. A slot of `nothing` belongs to a
# step that keeps no buffer; its value may hold anything.
_nonalloc_holder_steps(caches, steps) = Set{Int}(j for j in steps
    if caches[j] === nothing || !_nonalloc_holds_no_references(_nonalloc_slot_value(eltype(caches[j]))))

# Rewrite every step call `__cache_apply__(__caches__[j], __callables__[j], …)`
# in `ex`, innermost first, by `f(j, call)`.
function _nonalloc_map_steps!(f, ex::Expr, ops_length::Int)
    for (i, arg) in pairs(ex.args)
        arg isa Expr || continue
        _nonalloc_map_steps!(f, arg, ops_length)
        j = _nonalloc_step_index(arg, ops_length)
        j === nothing || (ex.args[i] = f(j, arg))
    end
    ex
end

# The locals of `assigned` that `ex` reads before it assigns them, in
# evaluation order: those a loop body carries from one iteration into the next.
# A name assigned in only one arm of a branch is not assigned after it.
function _nonalloc_exposed!(exposed::Set{Symbol}, defined::Set{Symbol},
                            assigned::Set{Symbol}, ex)
    if ex isa Symbol
        ex in assigned && !(ex in defined) && push!(exposed, ex)
    elseif ex isa Expr
        if ex.head === :(=) && length(ex.args) == 2
            lhs, rhs = ex.args
            _nonalloc_exposed!(exposed, defined, assigned, rhs)
            if Meta.isexpr(lhs, :ref)
                foreach(a -> _nonalloc_exposed!(exposed, defined, assigned, a), lhs.args)
            else
                _lhs_names!(defined, lhs)
            end
        elseif ex.head === :tuple
            # A named tuple's field name is a label, not an assignment.
            for a in ex.args
                _nonalloc_exposed!(exposed, defined, assigned,
                                   Meta.isexpr(a, :(=), 2) ? a.args[2] : a)
            end
        elseif ex.head === :local
            # A local declared in the body is a new binding in every
            # iteration, never the previous iteration's value.
            for a in ex.args
                a isa Symbol || Meta.isexpr(a, :(::), 2) ? _lhs_names!(defined, a) :
                    _nonalloc_exposed!(exposed, defined, assigned, a)
            end
        elseif ex.head === :if
            _nonalloc_exposed!(exposed, defined, assigned, ex.args[1])
            arms = Set{Symbol}[]
            for arm in ex.args[2:end]
                inner = copy(defined)
                _nonalloc_exposed!(exposed, inner, assigned, arm)
                push!(arms, inner)
            end
            length(arms) == 2 && union!(defined, intersect(arms...))
        elseif !(ex.head in (:inbounds, :meta, :line, :boundscheck))
            foreach(a -> _nonalloc_exposed!(exposed, defined, assigned, a), ex.args)
        end
    end
    exposed
end

# The storage a loop body's locals may share, statement by statement:
# `origins[name]` holds the steps whose buffers the value of `name` may be, or
# share memory with, and `:carried` for the value a carried local entered the
# iteration with. A value of a step is its own buffer, with its operands' storage
# where it can hold references (`holders`); any other value may
# share the storage of everything its expression reads, unless its type is a
# bits type. `escaped` collects what a store or an unknown statement may keep.
# A plate's program (`_PlateProgram`) writes its cells into the output buffer
# it is passed. It keeps nothing when no operand it is passed can hold a
# reference (`_nonalloc_holds_no_references`), such as a vector of numbers:
# a scan's step that builds its next state with a plate, reading the previous
# state, keeps neither state.
function _nonalloc_loop_origins!(origins::Dict{Symbol,Set{Any}}, escaped::Set{Any},
                                 types::Dict{Symbol,Any}, ops::Vector{Any},
                                 holders::Set{Int}, ex,
                                 exits::Vector{Dict{Symbol,Set{Any}}} = Dict{Symbol,Set{Any}}[])
    ex isa Expr || return origins
    ops_length = length(ops)
    if ex.head === :block
        foreach(st -> _nonalloc_loop_origins!(origins, escaped, types, ops, holders, st, exits), ex.args)
    elseif ex.head === :local && length(ex.args) == 1 && Meta.isexpr(ex.args[1], :(=), 2)
        _nonalloc_loop_origins!(origins, escaped, types, ops, holders, ex.args[1])
    elseif ex.head === :local
        # A declaration alone reads and keeps nothing.
    elseif ex.head === :(=) && length(ex.args) == 2
        lhs, rhs = ex.args
        # A store anywhere inside the value, as in a block, keeps what it
        # stores, and so may a mutating call (`push!(v, x)`) or a plate's
        # program that may store a reference.
        if _nonalloc_has_store(rhs) || _nonalloc_program_retains(types, ops, rhs)
            reached = _nonalloc_reached(origins, ops_length, holders, rhs)
            # A copy made for a call to write into: what else the call writes
            # into is such a copy too, so nothing that lasts can hold it.
            _nonalloc_assigns(rhs) || filter!(j -> !(j isa Int && ops[j] === _owned_copy), reached)
            union!(escaped, reached)
        end
        if lhs isa Symbol
            origins[lhs] = _nonalloc_bits_local(types, lhs) ? Set{Any}() :
                _nonalloc_reached(origins, ops_length, holders, rhs)
        elseif Meta.isexpr(lhs, :tuple) && Meta.isexpr(rhs, :tuple, length(lhs.args))
            values = [_nonalloc_reached(origins, ops_length, holders, v) for v in rhs.args]
            for (name, reached) in zip(lhs.args, values)
                name isa Symbol || (union!(escaped, reached); continue)
                origins[name] = _nonalloc_bits_local(types, name) ? Set{Any}() : reached
            end
        elseif Meta.isexpr(lhs, :tuple)
            reached = _nonalloc_reached(origins, ops_length, holders, rhs)
            for name in lhs.args
                name isa Symbol ? (origins[name] = copy(reached)) : union!(escaped, reached)
            end
        elseif !_nonalloc_number_store(origins, ops, lhs)
            # `x[i] = v` and anything else that writes into a value.
            union!(escaped, _nonalloc_reached(origins, ops_length, holders, ex))
        end
    elseif ex.head === :&& || ex.head === :||
        # `a && b` as a statement is `if a; b; end`.
        arms = ex.head === :&& ? (ex.args[2],) : (nothing, ex.args[2])
        _nonalloc_loop_origins!(origins, escaped, types, ops, holders,
                                Expr(:if, ex.args[1], arms...), exits)
    elseif ex.head === :if || ex.head === :elseif
        (_nonalloc_has_store(ex.args[1]) || _nonalloc_program_retains(types, ops, ex.args[1])) &&
            union!(escaped, _nonalloc_reached(origins, ops_length, holders, ex.args[1]))
        arms = Dict{Symbol,Set{Any}}[]
        for arm in ex.args[2:end]
            inner = Dict(k => copy(v) for (k, v) in origins)
            _nonalloc_loop_origins!(inner, escaped, types, ops, holders, arm, exits)
            push!(arms, inner)
        end
        length(arms) == 1 && push!(arms, origins)
        for name in union(keys(arms[1]), keys(arms[2]))
            origins[name] = union(get(arms[1], name, Set{Any}(Any[:carried])),
                                  get(arms[2], name, Set{Any}(Any[:carried])))
        end
    elseif ex.head in (:+=, :-=, :*=, :/=) && length(ex.args) == 2
        # `s += v` is `s = s + v`.
        f = Symbol(chop(String(ex.head)))
        _nonalloc_loop_origins!(origins, escaped, types, ops, holders,
                                Expr(:(=), ex.args[1], Expr(:call, f, ex.args...)))
    elseif ex.head === :for && length(ex.args) == 2
        # The loop of a helper or a comprehension. A name leaves it with the
        # value it entered with, or with the one it has at the end of any pass
        # or at a jump (`exits`), and the next pass reads the same: follow the
        # passes until no name gains a buffer.
        pass, grew = Expr(:block, ex.args...), true
        while grew
            grew = false
            inner = Dict(k => copy(v) for (k, v) in origins)
            left = Dict{Symbol,Set{Any}}[inner]
            _nonalloc_loop_origins!(inner, escaped, types, ops, holders, pass, left)
            for ends in left, (name, reached) in ends
                known = get!(Set{Any}, origins, name)
                issubset(reached, known) && continue
                union!(known, reached)
                grew = true
            end
        end
    elseif ex.head === :break || ex.head === :continue
        push!(exits, Dict(k => copy(v) for (k, v) in origins))
    elseif _body_stores_entry(ex) && ex.head === :call
        # A list of kept values holds copies of its entries (`_store_entry`).
    elseif _nonalloc_program_call(ex)
        _nonalloc_program_retains(types, ops, ex) &&
            union!(escaped, _nonalloc_reached(origins, ops_length, holders, ex))
    elseif !(ex.head in (:inbounds, :meta, :line, :boundscheck))
        union!(escaped, _nonalloc_reached(origins, ops_length, holders, ex))
    end
    origins
end

# Whether `target` is an entry of an array that a comprehension's step made
# (`_CollectStep`): a number goes in there, which keeps no storage.
function _nonalloc_number_store(origins::Dict{Symbol,Set{Any}}, ops::Vector{Any}, target)
    Meta.isexpr(target, :ref) || return false
    reached = _symbol_get(origins, first(target.args), ())
    !isempty(reached) && all(j -> j isa Int && _unresized(ops[j]) isa _CollectStep, reached)
end

_nonalloc_program_call(ex) =
    Meta.isexpr(ex, :call) && !isempty(ex.args) && ex.args[1] isa _PlateProgram

# Whether `ex` calls a plate's program that may store a reference into one of
# its operands: one whose type is not known to hold none. An entry of the
# operation table, such as the plate's cell kernel, is an operation the
# program calls and never writes into, as the rule assumes of any call that
# is not a store (`_nonalloc_has_store`).
function _nonalloc_program_retains(types::Dict{Symbol,Any}, ops::Vector{Any}, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    _nonalloc_program_call(ex) && return !all(ex.args[2:end]) do operand
        _callable_slot(operand) !== nothing ||
            _nonalloc_holds_no_references(_nonalloc_expr_type(types, operand, ops))
    end
    any(a -> _nonalloc_program_retains(types, ops, a), ex.args)
end

# Whether no write into a value of type `T` can make it hold a reference to
# other storage: a bits value, an array or `Ref` of bits values, or an
# immutable struct whose fields all qualify. Unknown and abstract types may.
function _nonalloc_holds_no_references(@nospecialize(T), depth::Int = 0)
    T isa DataType && isconcretetype(T) && depth <= 8 || return false
    isbitstype(T) && return true
    (T <: Array || T <: BitArray || T <: Base.RefValue) && return isbitstype(eltype(T))
    @static if isdefined(Core, :GenericMemory)
        T <: Core.GenericMemory && return isbitstype(eltype(T))
    end
    ismutabletype(T) && return false
    all(F -> _nonalloc_holds_no_references(F, depth + 1), fieldtypes(T))
end

# The storage the value of `ex` may share: its own buffer for a step's call, the
# buffers it filled for a joined loop, everything its operands may share for any
# other expression. A step of `holders` gives a value that can hold references,
# such as the vector of arrays `fill(z, 1)`: its value may share its operands'
# storage as well.
function _nonalloc_reached(origins::Dict{Symbol,Set{Any}}, ops_length::Int,
                           holders::Set{Int}, ex)
    reached = Set{Any}()
    _nonalloc_reached!(reached, origins, ops_length, holders, ex)
    reached
end
function _nonalloc_reached!(reached::Set{Any}, origins, ops_length::Int,
                            holders::Set{Int}, ex)
    if ex isa Symbol
        union!(reached, get(origins, ex, ()))
    elseif ex isa Expr
        j = _nonalloc_step_index(ex, ops_length)
        j === nothing || push!(reached, j)
        operands = j === nothing ? something(_joined_buffers(ex), ex.args) : ex.args
        (j === nothing || j in holders) &&
            foreach(a -> _nonalloc_reached!(reached, origins, ops_length, holders, a), operands)
    end
    reached
end

# An indexed or dotted store. `s += v` gives the local `s` a new value.
_nonalloc_is_assignment(ex::Expr) = ex.head === :.= ||
    ex.head === :(=) && length(ex.args) == 2 && Meta.isexpr(ex.args[1], :ref) ||
    ex.head in (:+=, :-=, :*=, :/=) && !(ex.args[1] isa Symbol)
# Whether `ex` stores by an assignment, and not only through what it calls.
_nonalloc_assigns(ex) = ex isa Expr && (_nonalloc_is_assignment(ex) || any(_nonalloc_assigns, ex.args))
# Whether `ex` may store a value it reads: by such a store, or by a call of a
# function whose name ends in `!`. `!x` negates.
function _nonalloc_has_store(ex)
    ex isa Expr || return false
    _nonalloc_is_assignment(ex) && return true
    if ex.head === :call && _nonalloc_step_index(ex, typemax(Int)) === nothing
        f = first(ex.args)
        name = f isa Symbol ? f : f isa GlobalRef ? f.name : nothing
        name === nothing || name !== :! && endswith(String(name), "!") && return true
    end
    any(_nonalloc_has_store, ex.args)
end

function _nonalloc_bits_local(types::Dict{Symbol,Any}, name::Symbol)
    T = get(types, name, Any)
    T isa Type && isconcretetype(T) && isbitstype(T)
end

function _nonalloc_statement_steps!(prog::_StepProgram, recipes::Vector{Recipe},
                                    types::Dict{Symbol,Any}, stmt, value_names::Set{Symbol})
    if _is_plate_block(stmt)
        # The marked block includes work shared by the entire plate. Give its
        # straight-line statements the usual destinations inside the existing
        # nonempty guard. The cell loop keeps its own storage protocol.
        body = Expr(:block, first(stmt.args),
            _nonalloc_statements!(prog, recipes, types, stmt.args[2:end], value_names)...)
        return Any[body]
    end
    if Meta.isexpr(stmt, :if)
        arms = Any[]
        armtypes = Dict{Symbol,Any}[]
        for arm in stmt.args[2:end]
            localtypes = copy(types)
            statements = Meta.isexpr(arm, :block) ? arm.args : Any[arm]
            body = _nonalloc_statements!(prog, recipes, localtypes, statements, value_names)
            push!(arms, Expr(:block, body...))
            push!(armtypes, localtypes)
        end
        length(armtypes) == 1 && push!(armtypes, copy(types))
        _nonalloc_join_types!(types, armtypes[1], armtypes[2])
        return Any[Expr(:if, stmt.args[1], arms...)]
    end
    stmt isa Expr && stmt.head === :(=) && stmt.args[1] isa Symbol || return Any[stmt]
    _nonalloc_note_composed!(prog, stmt.args[1], stmt.args[2])
    stmt.args[2] isa Expr || return Any[stmt]
    # A plate's cell kernel may already have inlined the recipe in a let.
    # Its recorded slot and argument names identify the same source a recipe
    # call uses. Keep computed arguments in their original let, evaluated once.
    inlined = _inline_statement_call(stmt.args[2])
    if inlined !== nothing
        i, args = inlined
        if 1 <= i <= length(recipes) && !recipes[i].effectful &&
                recipes[i].op isa _KernelSourceOp && !(recipes[i].source isa _NoKernelSource) &&
                length(args) == length(recipes[i].inputs) && all(a -> a isa Symbol, args)
            lhs = stmt.args[1]
            dec = _decompose_fused_recipe!(prog, recipes[i], args,
                _nonalloc_argument_types(types, args), lhs)
            if dec !== nothing
                _nonalloc_type_decomposed!(prog, types, lhs, dec[2])
                return dec[1]
            end
        end
        return Any[stmt]
    end
    # Inlining a reader of a composed array can leave the entire right
    # hand side as A[rows] or A[rows, :]. Give an integer index array the
    # same destination as inside a call. A scalar row A[i, :] retains its
    # own read-only or copying choice.
    if stmt.args[2].head === :ref
        args = stmt.args[2].args
        source = first(args)
        source isa Symbol && source in prog.composed || return Any[stmt]
        T = get(types, source, Any)
        T isa Type && T <: Union{_CellArray,Array} || return Any[stmt]
        any(i -> i isa Symbol && get(types, i, Any) isa Type{<:Array{<:Base.BitInteger}},
            @view args[2:end]) || return Any[stmt]
        return _nonalloc_composed_reader!(prog, types, stmt)
    end
    stmt.args[2].head === :call || return Any[stmt]
    call = stmt.args[2]
    call.args[1] == GlobalRef(@__MODULE__, :_cell_array_broadcast) &&
        length(call.args) == 2 &&
        return _nonalloc_cell_broadcast!(prog, types, stmt.args[1], call.args[2])
    _nonalloc_declared_broadcast(call) &&
        return _nonalloc_declared_broadcast!(prog, types, stmt.args[1], call)
    prog.loop_depth > 0 && _nonalloc_plate_output(call) &&
        return _nonalloc_plate_output!(prog, types, stmt)
    i = _callable_slot(call.args[1])
    i === nothing && return _nonalloc_composed_reader!(prog, types, stmt)
    1 <= i <= length(recipes) && length(recipes[i].outputs) == 1 || return Any[stmt]
    _nonalloc_step!(prog, recipes[i], i, types, stmt.args[1],
                    call.args[2:end], stmt)
end

# A plate's output array inside a loop's body, `_plate_similar_output(marker,
# T, axes)`, becomes a step (`_PlateOutputStep`) whose slot keeps the array
# when the extension fills one of its type, so the loop rule can give it one
# buffer, two that alternate, or a fresh array at every iteration, as it does
# any other step. The element type must be known, as a value of `Type{T}`.
# Outside a loop the plate's output stays as the plate lowering allocates it:
# the plate lanes (`_PlateLanes`) cover those that a program can own.
_nonalloc_plate_output(call::Expr) =
    call.args[1] == GlobalRef(@__MODULE__, :_plate_similar_output) && length(call.args) == 4
function _nonalloc_plate_output!(prog::_StepProgram, types::Dict{Symbol,Any}, stmt::Expr)
    lhs, call = stmt.args
    _, marker, element_type, output_axes = call.args
    E = _nonalloc_expr_type(types, element_type, prog.ops)
    S = _type_value(E)
    S === nothing && return Any[stmt]
    op = _PlateOutputStep{S}()
    argtypes = Any[_nonalloc_expr_type(types, a, prog.ops) for a in (marker, output_axes)]
    T = _static_type(op, argtypes...)
    _nonalloc_destination(prog.cache_apply, op, T, argtypes) || return Any[stmt]
    _nonalloc_type_assigned!(prog, types, lhs, T)
    Any[Expr(:(=), lhs, _step_call(_step!(prog, op, _nonalloc_slot(T)), marker, output_axes))]
end

# The producers of composed values (`_lower_cell_arrays_native`), and the
# declaration that converts one (`_cell_array_as`).
const _CELL_ARRAY_PRODUCERS = (:_cell_array_broadcast, :_cell_array_hcat,
                               :_cell_array_fill, :_cell_array_gather, :_cell_array_as)

# Records whether `lhs = rhs` names a composed value: a producer's result, or
# a plain alias of a composed name. A composed value is assigned once (the
# cell-array lowering keeps a name assigned more than once), so any other
# assignment of `lhs` names a value of its own.
function _nonalloc_note_composed!(prog::_StepProgram, lhs::Symbol, rhs)
    composed = rhs isa Symbol ? rhs in prog.composed :
        Meta.isexpr(rhs, :call) && !isempty(rhs.args) && rhs.args[1] isa GlobalRef &&
        rhs.args[1].mod === (@__MODULE__) &&
        _symbol_in(rhs.args[1].name, _CELL_ARRAY_PRODUCERS)
    composed ? push!(prog.composed, lhs) : delete!(prog.composed, lhs)
    nothing
end

# A statement that reads a composed value is the source of the recipe it
# replaced: the cell-array lowering inlines it (`_lower_cell_arrays_native`),
# since the recipe's closure may declare a dense argument type that the
# composed value does not have. It takes the decomposition the step rule gives
# that recipe's call (`_decompose_fused_recipe!`), over the program's own
# names, so a running scan, a gather or a product in it fills a buffer of its
# own and reads the composed value where its loop reads entries. In a plate
# cell, `cumprod(u[g]; dims = 2)` over a composed `u = 1 .- p` is one scan
# loop through an index gather of `u` (`_IndexGather`), as it is when `u` is
# an input. Kept as written, it called Base's `cumprod` on a fresh selection
# of `u` (`_cell_array_select`): two arrays per call, and Base's scan pass,
# which native reverse Enzyme dispatches at run time (snag
# running-product-fa225a5f). A statement whose decomposition fills no buffer
# is kept as written, as is one that names a local of unknown type: the
# decomposition binds each typed local to itself, as a composed broadcast's
# does (`_nonalloc_cell_broadcast!`), and resolves any other name as a global.
function _nonalloc_composed_reader!(prog::_StepProgram, types::Dict{Symbol,Any},
                                    stmt::Expr)
    lhs, rhs = stmt.args
    _cell_array_has(rhs, prog.composed) || _nonalloc_authored_call(rhs) || return Any[stmt]
    all(name -> haskey(types, name), _nonalloc_value_names!(Set{Symbol}(), rhs)) ||
        return Any[stmt]
    ctx = _FusedDecomposition(@__MODULE__, Dict{Symbol,Any}(s => s for s in keys(types)),
                              types, Any[], Any[], Any[], length(prog.ops), prog.cache_apply)
    d = _decompose(ctx, rhs, false)
    (d === nothing || isempty(ctx.ops)) && return Any[stmt]
    append!(prog.ops, ctx.ops)
    append!(prog.caches, ctx.caches)
    _nonalloc_type_decomposed!(prog, types, lhs, d[2])
    # Leave the gather next to its reader, without an extra alias.
    if rhs.head === :ref && !isempty(ctx.stmts) && _assignment_symbol(last(ctx.stmts)) === d[1]
        last(ctx.stmts).args[1] = lhs
        return ctx.stmts
    end
    push!(ctx.stmts, Expr(:(=), lhs, d[1]))
    ctx.stmts
end

# A recipe that is one call of a function (`z = cumsum(c)`), as a scan's step
# spells it: the call itself, with no table entry. It takes the decomposition
# above too. In the scan's loop its array is filled again at every iteration.
# The step's statements that run before the loop, those that read only shared
# values (`_authored_scan_invariant_locals`) and a first step of its own, fill
# their arrays again at every call.
_nonalloc_authored_call(rhs) = Meta.isexpr(rhs, :call) && rhs.args[1] isa GlobalRef &&
    (rhs.args[1].mod !== (@__MODULE__) || _is_owned_copy(rhs))

# The bare names an expression reads as values: not a keyword's name
# (`dims` in `cumprod(x; dims = 2)`), nor indexing syntax (`end`, `begin`,
# the `:` of `A[:, j]`), which name no local.
function _nonalloc_value_names!(names::Set{Symbol}, node)
    if node isa Symbol
        node in (:end, :begin, :(:)) || push!(names, node)
    elseif Meta.isexpr(node, :kw, 2)
        _nonalloc_value_names!(names, node.args[2])
    elseif node isa Expr && !(node.head in (:quote, :inert))
        foreach(arg -> _nonalloc_value_names!(names, arg), node.args)
    end
    names
end

# A broadcast that plate cells only index is spelled `_cell_array_broadcast(bc)`
# (`_lower_cell_arrays_native`): lazy over total arithmetic on dense floating
# storage, otherwise materialized fresh, as `log.(w)` is. When its operand types
# make it materialize, it becomes a materialization step with a buffer of its
# own, which `copyto!`s the same elements.
function _nonalloc_cell_broadcast!(prog::_StepProgram, types::Dict{Symbol,Any},
                                   lhs::Symbol, bc)
    # This path receives native source rather than a recipe call. Decompose
    # its eager operands too: an inline product (and a materialized operand
    # of that product) needs the same destination as a named statement, even
    # when the outer broadcast stays lazy for its elementwise readers.
    ctx = _FusedDecomposition(@__MODULE__, Dict{Symbol,Any}(s => s for s in keys(types)),
                              types, Any[], Any[], Any[], length(prog.ops),
                              prog.cache_apply)
    d = _decompose(ctx, bc, false)
    if d !== nothing
        bc, BT = d
        append!(prog.ops, ctx.ops)
        append!(prog.caches, ctx.caches)
    else
        BT = _nonalloc_expr_type(types, bc)
    end
    T = BT isa Type ? _static_type(_cell_array_broadcast, BT) : Any
    stmts = d === nothing ? Any[] : ctx.stmts
    _nonalloc_type_assigned!(prog, types, lhs, T)
    # A recipe nested past `_CELL_RECIPE_DEPTH` is stored at its statement, in
    # one fresh array read through its operands' recipes. A buffer step would
    # instead materialize each of those operand recipes into an array of its
    # own (`_cell_array_materialize`), so the statement keeps its own store.
    stored = BT isa Type && !_cell_recipe_fits(1 + _cell_recipe_depth(BT))
    if !(T isa DataType && isconcretetype(T) && T <: Array) || stored
        push!(stmts, Expr(:(=), lhs, Expr(:call,
            GlobalRef(@__MODULE__, :_cell_array_broadcast), bc)))
        return stmts
    end
    j = _step!(prog, _MaterializeStep(), _nonalloc_slot(T))
    push!(stmts, Expr(:(=), lhs, _step_call(j,
        Expr(:call, GlobalRef(@__MODULE__, :_cell_array_materialize), bc))))
    stmts
end

# A declared value (`mu::AbstractVector = logistic.(eta)`) is spelled
# `_cell_array_as(T, _cell_array_broadcast(bc))` (`_lower_cell_arrays_native`):
# the declaration converts the broadcast's value as authored. Its broadcast
# takes the step an undeclared one takes, a buffer of its own where it
# materializes, and the declaration converts that step's value. A conversion
# the value already satisfies returns it; any other returns a converted copy,
# as the authored statement does.
_nonalloc_declared_broadcast(call::Expr) =
    call.args[1] == GlobalRef(@__MODULE__, :_cell_array_as) && length(call.args) == 3 &&
        Meta.isexpr(call.args[3], :call, 2) &&
        call.args[3].args[1] == GlobalRef(@__MODULE__, :_cell_array_broadcast)
function _nonalloc_declared_broadcast!(prog::_StepProgram, types::Dict{Symbol,Any},
                                       lhs::Symbol, call::Expr)
    value = gensym(:declared_broadcast)
    stmts = _nonalloc_cell_broadcast!(prog, types, value, call.args[3].args[2])
    rhs = Expr(:call, call.args[1], call.args[2], value)
    push!(stmts, Expr(:(=), lhs, rhs))
    _nonalloc_type_kept!(types, lhs, _nonalloc_expr_type(types, rhs))
    stmts
end

# The expression an `@inbounds` read (`_inbounds_value`) evaluates, such as a
# scan step's read of its sequence element: `nothing` for any other expression.
function _inbounds_read(ex::Expr)
    ex.head === :block || return nothing
    args = filter(a -> !(a isa LineNumberNode), ex.args)
    length(args) == 4 && Meta.isexpr(args[1], :inbounds) &&
        Meta.isexpr(args[3], :inbounds) && Meta.isexpr(args[2], :local, 1) &&
        Meta.isexpr(args[2].args[1], :(=), 2) &&
        args[2].args[1].args[1] === args[4] || return nothing
    args[2].args[1].args[2]
end

# The static type of a program expression over names of known value types:
# `Any` when a name, a callee or a call's result is unknown. Given the
# program's operation table `ops`, a read of its entry (`__callables__[k]`)
# has that entry's type: a plate passes its cell kernel's entry to
# `_promote_op`, which types the plate's element type and its output.
function _nonalloc_expr_type(types::Dict{Symbol,Any}, ex, ops = nothing)
    ex isa Symbol && return get(types, ex, Any)
    ex isa GlobalRef && return isdefined(ex.mod, ex.name) && isconst(ex.mod, ex.name) ?
        _nonalloc_constant_type(getglobal(ex.mod, ex.name)) : Any
    ex isa QuoteNode && return _nonalloc_constant_type(ex.value)
    ex isa Expr || return _nonalloc_constant_type(ex)
    read = _inbounds_read(ex)
    read === nothing || return _nonalloc_expr_type(types, read, ops)
    if ex.head === :ref
        slot = _callable_slot(ex)
        ops !== nothing && slot !== nothing && 1 <= slot <= length(ops) &&
            return _nonalloc_table_type(ops[slot])
        return _static_type(getindex,
            (_nonalloc_expr_type(types, a, ops) for a in ex.args)...)
    end
    ex.head === :tuple && !any(a -> a isa Expr && a.head in (:(=), :..., :parameters), ex.args) &&
        return _static_type(Core.tuple, (_nonalloc_expr_type(types, a, ops) for a in ex.args)...)
    ex.head === :call && ex.args[1] isa GlobalRef || return Any
    f = ex.args[1]
    isdefined(f.mod, f.name) && isconst(f.mod, f.name) || return Any
    # A `Val` of a literal, such as the positions a plate's marker skips
    # (`_authored_plate_marker`), has its value in its type.
    value = getglobal(f.mod, f.name)
    if value === Val && length(ex.args) == 2
        literal = ex.args[2]
        literal isa QuoteNode && isbits(literal.value) && return Val{literal.value}
        V = _literal_val_type(literal)
        V === nothing || return V
    end
    _static_type(value, (_nonalloc_expr_type(types, a, ops) for a in ex.args[2:end])...)
end
# The type of an operation table entry as the program reads it. A nested
# plate's entry becomes its plate when the step rule gives it its slot.
_nonalloc_table_type(op) = _nonalloc_constant_type(op)
_nonalloc_table_type(::_NonallocNestedPlate) = Any

# The step rule: fused captured sources decompose into destination-passing
# steps where the grammar allows; isbits results and identity-preserving
# wrappers are called directly; an operation whose result is fresh storage that
# a destination-passing method fills (`_nonalloc_destination`) keeps a cache
# slot at its own table index; every other operation is called directly.
function _nonalloc_step!(prog::_StepProgram, r::Recipe, i::Int,
                         types::Dict{Symbol,Any}, lhs::Symbol, callargs, stmt)
    r.op isa _ReadOnlySliceOp &&
        return _nonalloc_readonly_slice!(prog, r, i, types, lhs, callargs, stmt)
    op = prog.ops[i]
    if op isa _NonallocNestedPlate
        prog.ops[i] = op.plate
        prog.caches[i] = op.slot
        return Any[Expr(:(=), lhs, _step_call(i, callargs...))]
    end
    argtypes = _nonalloc_argument_types(types, callargs)
    T = _static_type(op, argtypes...)
    if !r.effectful
        wrap = _row_product_wrapper(op, argtypes)
        if wrap !== nothing
            j = _step!(prog, _row_product_parent, _nonalloc_slot(Vector{eltype(argtypes[1])}))
            return Any[Expr(:(=), lhs, Expr(:call, wrap, _step_call(j, callargs...)))]
        end
        # `a * x`, `x / a`, `a \ x` and `zero(x)` are broadcasts (`_scalar_array_op`). The
        # in-place layer's `/` and `\` instead require a pre-sized destination,
        # which a plate cell of another length does not have.
        scaled = _scalar_array_op(op, argtypes)
        if scaled !== nothing && T isa DataType && isconcretetype(T) && T <: Array
            prog.ops[i] = _MaterializeStep()
            prog.caches[i] = _nonalloc_slot(T)
            bc = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted),
                      GlobalRef(Base, _nameof(scaled)), callargs...)
            return Any[Expr(:(=), lhs, _step_call(i, bc))]
        end
        if r.op isa _KernelSourceOp && !(r.source isa _NoKernelSource)
            dec = _decompose_fused_recipe!(prog, r, callargs, argtypes, lhs)
            if dec !== nothing
                _nonalloc_type_decomposed!(prog, types, lhs, dec[2])
                return dec[1]
            end
        end
        if isconcretetype(T) && isbitstype(T)
            # A `@traceable` helper with a numeric result may still build
            # arrays in its body.
            if !(r.op isa _KernelSourceOp)
                dec = _decompose_traceable_recipe!(prog, op, callargs, argtypes, lhs)
                if dec !== nothing
                    _nonalloc_type_decomposed!(prog, types, lhs, dec[2])
                    return dec[1]
                end
            end
            return Any[stmt]
        end
        !(r.op isa _KernelSourceOp) && _nonalloc_is_lazy(op) && return Any[stmt]
    end
    slot_type = T isa Type && isconcretetype(T) ? T : valtype(only(r.outputs))
    dest_op = _nonalloc_destination_op(op, argtypes)
    if _nonalloc_destination(prog.cache_apply, dest_op, slot_type, argtypes)
        slot = _nonalloc_slot(dest_op, slot_type)
        slot === nothing && return Any[stmt]
        prog.ops[i] = dest_op
        prog.caches[i] = slot
        return Any[Expr(:(=), lhs, _step_call(i, callargs...))]
    end
    if !r.effectful && !(r.op isa _KernelSourceOp)
        dec = _decompose_traceable_recipe!(prog, op, callargs, argtypes, lhs)
        if dec !== nothing
            _nonalloc_type_decomposed!(prog, types, lhs, dec[2])
            return dec[1]
        end
    end
    Any[stmt]
end

# Read proved slices in place. Writing a row buffer in every cell can make
# reverse mode save the other arrays the cell reads, including a shared BLAS
# matrix. A strided row a SIMD loop reads chooses its read by its length where
# the statements that read it allow (`_nonalloc_row_choice!`). Elsewhere it
# keeps the buffer, where unit stride matters, only if the ordinary copy step
# can actually reuse storage.
function _nonalloc_readonly_slice!(prog::_StepProgram, r::Recipe, i::Int,
                                   types::Dict{Symbol,Any}, lhs::Symbol, callargs, stmt)
    authored = _readonly_authored_recipe(r)
    argtypes = _nonalloc_argument_types(types, callargs)
    if r.op.prefer_buffer
        count = length(prog.ops)
        prog.ops[i] = _recipe_table_entry(authored)
        _nonalloc_type_assigned!(prog, types, lhs, _static_type(authored.op, argtypes...))
        copied = _nonalloc_step!(prog, authored, i, types, lhs, callargs, stmt)
        (prog.caches[i] !== nothing || any(!isnothing, @view prog.caches[count+1:end])) &&
            return copied
        resize!(prog.ops, count)
        resize!(prog.caches, count)
    end
    prog.ops[i] = r.op
    _nonalloc_type_assigned!(prog, types, lhs, _static_type(r.op, argtypes...))
    _readonly_slice_statements!(Expr(:block), authored, callargs, lhs).args
end

# A strided row that a SIMD loop reads (`prefer_buffer`) is read in place when
# it is short and packed into the cell's reused buffer when it is long
# (`_readonly_row_in_place`). Its length is known only when the cell runs, so
# the program holds both reads: the statement `statements[k]` reads the row in
# place, a branch on its length follows, and each arm holds the statements
# through the last one that reads the row, the second arm over the packed row.
#
#     row = _readonly_slice(coefficients, b, :)
#     if _readonly_row_in_place(__caches__[i], length(row))
#         value = reader(row)
#     else
#         row_packed = <the copy step's statements>
#         value = reader(row_packed)
#     end
#
# `__caches__[i]` is the slot the copy fills. Over tables without one the
# condition is the constant `true`, and the same body is a program that only
# reads in place: a plate that can tell its rows' lengths before its loop runs
# its cells over such tables (`_nonalloc_row_extent`).
#
# Each arm calls the readers over one concrete type of row, and the readers
# infer one concrete result type over both (`_readonly_reader`), so every name
# an arm assigns has one type after the branch. The arms take the step rule
# one after the other from the same table, and keep a table entry both
# change only where both give it the same operation and the same type of slot,
# which the one of the two that runs fills. An entry only one changes must not
# be one the other reads.
#
# Anything else keeps the single read `_nonalloc_readonly_slice!` chooses:
# statements between the row and its last reader that are not plain calls, a
# row an argument expression would read twice, a copy step without a buffer,
# conflicting table entries, and choices nested more than
# `_NONALLOC_ROW_CHOICE_DEPTH` deep. Each nested choice doubles the
# statements of its arm; the bound keeps that a constant of the program.
const _NONALLOC_ROW_CHOICE_DEPTH = 2

function _nonalloc_row_choice!(prog::_StepProgram, recipes::Vector{Recipe},
                               types::Dict{Symbol,Any}, statements, k::Int,
                               value_names::Set{Symbol})
    prog.row_choice_depth < _NONALLOC_ROW_CHOICE_DEPTH || return nothing
    stmt = statements[k]
    Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Symbol &&
        Meta.isexpr(stmt.args[2], :call) || return nothing
    i = _callable_slot(stmt.args[2].args[1])
    i isa Int && 1 <= i <= length(recipes) && length(recipes[i].outputs) == 1 || return nothing
    r = recipes[i]
    r.op isa _ReadOnlySliceOp && r.op.prefer_buffer || return nothing
    lhs, call = stmt.args
    callargs = call.args[2:end]
    any(a -> a isa Expr, callargs) && return nothing
    final = findlast(s -> _mentions_symbol(s, lhs), statements)
    final !== nothing && final > k || return nothing
    tail = statements[k+1:final]
    all(_nonalloc_row_choice_statement, tail) || return nothing
    any(s -> s.args[1] === lhs, tail) && return nothing

    snapshot = (copy(prog.ops), copy(prog.caches), copy(prog.loop_steps),
                copy(prog.composed), copy(prog.row_choices), copy(types))
    function undo()
        ops, caches, loop_steps, composed, row_choices, entry = snapshot
        copy!(prog.row_choices, row_choices)
        copy!(prog.ops, ops)
        copy!(prog.caches, caches)
        copy!(prog.loop_steps, loop_steps)
        copy!(prog.composed, composed)
        empty!(types)
        merge!(types, entry)
        nothing
    end

    _nonalloc_forget_locals!(types, value_names, stmt)
    _nonalloc_note_composed!(prog, lhs, call)
    authored = _readonly_authored_recipe(r)
    argtypes = _nonalloc_argument_types(types, callargs)
    # The row in place, as `_nonalloc_readonly_slice!` reads it.
    prog.ops[i] = r.op
    _nonalloc_type_assigned!(prog, types, lhs, _static_type(r.op, argtypes...))
    viewed = _readonly_slice_statements!(Expr(:block), authored, callargs, lhs).args
    n0 = length(prog.ops)
    ops0, caches0 = prog.ops[1:n0], prog.caches[1:n0]
    in_place_types, packed_types = copy(types), copy(types)
    packed = gensym(Symbol(lhs, :_packed))
    prog.row_choice_depth += 1
    in_place, copied, packed_arm, ops1, caches1, slot = try
        in_place = _nonalloc_statements!(prog, recipes, in_place_types, tail, value_names)
        ops1, caches1 = prog.ops[1:n0], prog.caches[1:n0]
        prog.ops[1:n0] = ops0
        prog.caches[1:n0] = caches0
        # The packed row, as `_nonalloc_readonly_slice!` copies it.
        count = length(prog.ops)
        prog.ops[i] = _recipe_table_entry(authored)
        packed_types[packed] = _static_type(authored.op, argtypes...)
        copied = _nonalloc_step!(prog, authored, i, packed_types, packed, callargs,
                                 Expr(:(=), packed, call))
        filled = (i, count+1:length(prog.ops)...)
        at = findfirst(j -> prog.caches[j] !== nothing, filled)
        at === nothing && return undo()
        slot = filled[at]
        # The buffers the copy fills hold the row, which no reader returns.
        for j in filled
            prog.ops[j] === _GatherStep() && prog.caches[j] !== nothing &&
                (prog.ops[j] = _GatherStep{true}())
        end
        renamed = Any[_substitute_symbols(s, Dict(lhs::Symbol => packed)) for s in tail]
        packed_arm = _nonalloc_statements!(prog, recipes, packed_types, renamed, value_names)
        (in_place, copied, packed_arm, ops1, caches1, slot)
    finally
        prog.row_choice_depth -= 1
    end
    in_place_reads = _nonalloc_table_reads!(Set{Int}(), in_place)
    packed_reads = _nonalloc_table_reads!(Set{Int}(), Any[copied; packed_arm])
    for j in 1:n0
        o0, c0 = ops0[j], caches0[j]
        o1, c1 = ops1[j], caches1[j]
        o2, c2 = prog.ops[j], prog.caches[j]
        first_kept = o1 === o0 && c1 === c0
        second_kept = o2 === o0 && c2 === c0
        if first_kept
            second_kept || !(j in in_place_reads) || return undo()
        elseif second_kept
            j in packed_reads && return undo()
            prog.ops[j], prog.caches[j] = o1, c1
        elseif o1 === o2 && typeof(c1) === typeof(c2)
            prog.ops[j], prog.caches[j] = o1, c1
        else
            return undo()
        end
    end
    _nonalloc_join_types!(types, in_place_types, packed_types)
    push!(prog.row_choices, _nonalloc_row_extent(authored, callargs, argtypes))
    choose = Expr(:call, GlobalRef(@__MODULE__, :_readonly_row_in_place),
                  Expr(:ref, _CACHES_ARG, slot),
                  Expr(:call, GlobalRef(Base, :length), lhs))
    (; statements = Any[viewed...,
                        Expr(:if, choose, Expr(:block, in_place...),
                             Expr(:block, copied..., packed_arm...))],
       next = final + 1)
end

# The length of the row a slice `A[i...]` reads, where `A` alone decides it:
# `(A, dims)`, the dimensions read whole, when every other index is a number
# and the indices cover `A`'s dimensions one by one. `nothing` otherwise: a
# range or a vector of indices has a length of its own.
function _nonalloc_row_extent(authored::Recipe, callargs, argtypes)
    form = _readonly_slice_form(authored)
    array, T = callargs[form.array], argtypes[form.array]
    array isa Symbol && T isa Type && T <: AbstractArray && isconcretetype(T) &&
        ndims(T) == length(form.parts) || return nothing
    all(form.parts) do part
        P = _readonly_part_type(part, argtypes, form)
        P === Colon || P isa Type && P <: Integer
    end || return nothing
    (array, Tuple(findall(part -> part isa Colon, form.parts)))
end

# The rows of a cell program's read choices by the program's HAVE ports:
# `((port, dims), ...)`, or `nothing` when it has no choice or one whose length
# is not the size of a port. `ports` are the program's typed arguments.
function _nonalloc_row_ports(row_choices, ports)
    isempty(row_choices) && return nothing
    names = map(port -> Meta.isexpr(port, :(::), 2) ? port.args[1] : port, ports)
    rows = Tuple{Int,Tuple{Vararg{Int}}}[]
    for row in row_choices
        row === nothing && return nothing
        port = findfirst(name -> name === row[1], names)
        port === nothing && return nothing
        (port, row[2]) in rows || push!(rows, (port, row[2]))
    end
    Tuple(rows)
end

# A statement an arm of a row's read choice may repeat: a plain assignment of
# a call whose arguments are names, values or table entries.
function _nonalloc_row_choice_statement(s)
    Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol && Meta.isexpr(s.args[2], :call) ||
        return false
    all(a -> !(a isa Expr) || _nonalloc_table_ref(a), s.args[2].args)
end
_nonalloc_table_ref(a) = Meta.isexpr(a, :ref, 2) &&
    a.args[1] in (_CONSTANTS_ARG, _CALLABLES_ARG, _CACHES_ARG) && a.args[2] isa Int

# The operation table and cache entries statements read.
function _nonalloc_table_reads!(found::Set{Int}, node)
    if node isa AbstractVector
        foreach(s -> _nonalloc_table_reads!(found, s), node)
    elseif node isa Expr && node.head !== :quote
        j = something(_table_slot(node, _CALLABLES_ARG), _table_slot(node, _CACHES_ARG),
                      Some(nothing))
        j === nothing || push!(found, j)
        foreach(a -> _nonalloc_table_reads!(found, a), node.args)
    end
    found
end

# A pure recipe whose operation is a `@traceable` helper, such as RKPPL's
# gather of a ranged response operand, decomposes as the helper's source
# (`_decompose_traceable`), so its array results get steps with buffers of
# their own instead of a fresh result on every call.
function _decompose_traceable_recipe!(prog::_StepProgram, op, callargs,
                                      input_types, lhs)
    ctx = _FusedDecomposition(@__MODULE__, Dict{Symbol,Any}(), Dict{Symbol,Any}(),
                              Any[], Any[], Any[], length(prog.ops),
                              prog.cache_apply)
    d = _decompose_traceable(ctx, op, collect(Any, callargs), collect(Any, input_types))
    d === nothing && return nothing
    append!(prog.ops, ctx.ops)
    append!(prog.caches, ctx.caches)
    stmts = ctx.stmts
    push!(stmts, Expr(:(=), lhs, d[1]))
    (stmts, d[2])
end

# The cache slots a program reads.
function _nonalloc_cache_reads!(slots::Set{Int}, node)
    node isa Expr || return slots
    j = _table_slot(node, _CACHES_ARG)
    j === nothing ? foreach(arg -> _nonalloc_cache_reads!(slots, arg), node.args) :
        push!(slots, j)
    slots
end

# A lazy cell array (`_cell_array_broadcast`, `_lower_cell_arrays_native`)
# computes an entry each time something reads it. A shallow operand joins
# its reader's broadcast, saving a store. A deeper operand cannot join:
# a materializing reader makes a fresh array (`_cell_array_stored_operand`),
# and a lazy reader nests the two recipes' getindex calls, which can box
# both recipes at every entry. Give that operand its own step even for one
# reader. Keep direct entry reads (e.g. by a plate) lazy.
#
# With multiple readers, each computes every entry again, gathers included.
# BRM's one-formula predictor `eta = .+(a, b[g, 1], field[pos], m, d)`,
# read by the buffered
# inverse link `mu = logistic.(eta)` and by the stable complement
# `_rk_one_minus_of.(1, logistic, eta)` of the likelihood plate, ran its sum
# and both gathers twice per row (snag fused-row-operan-f914f8a0). Such a value
# fills a buffer of the step program instead, once per call: its readers read
# that buffer, and nothing is allocated after the first call. Its entries are
# total arithmetic over dense floating storage (`_cell_array_operand`), so
# computing all of them up front raises nothing a reader would not have
# raised. The buffer is filled from the value's own fused recipe (its
# `broadcast`). The readers are counted after the stable
# rewrites, which can add one (the complement above reads through `mu`'s
# buffer to `eta`), and through plain aliases. A plate's axis marker
# (`##plate_axis`, `_lower_authored_plate_native!`) is not a reader: it gives
# the plate's buffer only its container type and shape, so `plate(z)` over a
# composed `z` keeps computing each entry where it reads it. A value assigned
# more than once, one whose static type is not a concrete one-dimensional
# floating composed broadcast, and one of more than 32 operands, which Base's
# materialization would read through splatted tuples
# (`_native_broadcast_wide`), keep their statements.
function _nonalloc_store_shared_cells!(prog::_StepProgram, types::Dict{Symbol,Any},
                                       body::Expr)
    statements = body.args
    assigned = _cell_array_assignments(statements)
    operands = Set{Symbol}()
    _index_run_visit(body) do ex
        ex.head === :call && _rw_is_broadcasted(_cell_array_function(first(ex.args))) &&
            _cell_array_operand_names!(operands, ex)
    end
    stored = false
    for (i, stmt) in enumerate(statements)
        name = _assignment_symbol(stmt)
        name === nothing && continue
        rhs = stmt.args[2]
        assigned[name] == i && Meta.isexpr(rhs, :call, 2) &&
            rhs.args[1] == GlobalRef(@__MODULE__, :_cell_array_broadcast) || continue
        T = get(types, name, Any)
        # A preceding store can make this recipe shallow again. Propagate
        # its shorter type through the chain, including plain aliases.
        if stored
            inferred = _nonalloc_expr_type(types, rhs, prog.ops)
            inferred isa DataType && isconcretetype(inferred) && (T = inferred)
        end
        T isa DataType && T <: _CellBroadcast && isconcretetype(T) && ndims(T) == 1 &&
            eltype(T) in (Float32, Float64) && !_nonalloc_wide_type(T.parameters[3]) ||
            continue
        # The value's names: itself and every plain alias of it.
        names = Set([name::Symbol])
        aliases = _cell_array_statement_aliases!(names, statements, i, assigned)
        # A costly value that is only gathered (`_cell_array_gathered_source`).
        indices = _cell_costly(T) ?
            _cell_array_gather_indices(statements, i, names, aliases, assigned) : nothing
        if indices !== nothing && all(I -> get(types, I, Any) === Vector{Int}, indices)
            A = Array{eltype(T),1}
            j = _step!(prog, _GatheredSourceStep(), _nonalloc_slot(A))
            statements[i] = Expr(:(=), name, _step_call(j,
                Expr(:call, GlobalRef(@__MODULE__, :_cell_broadcast_recipe), rhs), indices...))
            stored = true
            for n in names
                types[n] = A
            end
            continue
        end
        if isdisjoint(names, operands) || _cell_broadcast_fits(T.parameters[3])
            for n in names
                types[n] = T
            end
            readers = 0
            for (k, other) in enumerate(statements)
                k == i || k in aliases || (readers += _nonalloc_entry_reads(other, names))
                readers >= 2 && break
            end
            readers >= 2 || _cell_costly(T) &&
                (_nonalloc_matrix_reads(body, names, types, prog.ops) ||
                 any(((_, (source, others)),) -> source in names &&
                     any(o -> _cell_array_matrix(get(types, o, Any)), others),
                     _plate_argument_sources(statements))) || continue
        end
        A = Array{eltype(T),1}
        j = _step!(prog, _MaterializeStep(), _nonalloc_slot(A))
        statements[i] = Expr(:(=), name, _step_call(j,
            Expr(:call, GlobalRef(@__MODULE__, :_cell_broadcast_recipe), rhs)))
        stored = true
        for n in names
            types[n] = A
        end
    end
    body
end
# Whether a matrix's broadcast reads one of `names`: it reads each entry of a
# vector once per column (`tau .* L`, of `tau = exp.(log_tau)`), as a plate over
# a matrix does.
function _nonalloc_matrix_reads(node, names::Set{Symbol}, types, ops)
    node isa Expr && !(node.head in (:quote, :inert)) || return false
    if node.head === :call && _rw_is_broadcasted(_cell_array_function(first(node.args))) &&
            _nonalloc_entry_reads(node, names) > 0
        return _spread_matrix(_nonalloc_expr_type(types, node, ops))
    end
    any(a -> _nonalloc_matrix_reads(a, names, types, ops), node.args)
end
# The name `_lower_authored_plate_native!` gives a plate's axis marker
# (`gensym(:plate_axis)`).
_nonalloc_plate_marker(name::Symbol) = startswith(String(name), "##plate_axis#")
# Whether a broadcast type has more than 32 operands at some level.
_nonalloc_wide_type(@nospecialize(B)) = B isa DataType && B <: Base.Broadcast.Broadcasted &&
    (fieldcount(B.parameters[4]) > 32 || any(_nonalloc_wide_type, fieldtypes(B.parameters[4])))
# The reads of `names` in `node` that take their entries: every mention except
# a shape or type query. A plate asks such queries of a lane it schedules by
# (`_cell_array_lane_reads` names the same ones): whether the lane is an axis,
# and whether its coordinate moved since the cell before, which is how a part
# of the cell that one lane decides is computed once per change of that lane
# (`a - 1` of a law given `a`). The plate's loop is a function called in
# place, which takes such a lane under its own name; that binding is no read
# either, and the body's mentions are counted where they stand.
function _nonalloc_entry_reads(node, names::Set{Symbol})
    node isa Symbol && return Int(node in names)
    node isa Expr || return 0
    node.head in (:quote, :inert) && return 0
    # A plate's axis marker, the argument itself or `_authored_plate_marker`'s
    # choice among the plate's arguments, reads no entry.
    Meta.isexpr(node, :(=), 2) && node.args[1] isa Symbol &&
        _nonalloc_plate_marker(node.args[1]) && return 0
    named(a) = a isa Symbol && a in names
    if node.head === :call && length(node.args) >= 2
        fn = _cell_array_function(node.args[1])
        if length(node.args) == 2 && named(node.args[2]) &&
                (_identical_in(fn, (size, axes, length, ndims, eltype, firstindex, lastindex, typeof)) ||
                 fn === _authored_plate_is_axis || fn === _plate_unconditional_root)
            return 0
        end
        if length(node.args) >= 3 && named(last(node.args)) &&
                (fn === _plate_dependency_changed || fn === _plate_total_seed ||
                 fn === _plate_spans_axis || fn === _plate_rows_inside)
            return _sum_of(a -> _nonalloc_entry_reads(a, names)::Int, node.args[2:end-1])
        end
        callee = node.args[1]
        if Meta.isexpr(callee, :function, 2) && Meta.isexpr(callee.args[1], :tuple) &&
                length(callee.args[1].args) == length(node.args) - 1
            reads = _nonalloc_entry_reads(callee.args[2], names)
            for (parameter, argument) in zip(callee.args[1].args, node.args[2:end])
                parameter === argument && named(argument) && continue
                reads += _nonalloc_entry_reads(argument, names)
            end
            return reads
        end
    end
    _sum_of(a -> _nonalloc_entry_reads(a, names)::Int, node.args)
end

function _nonalloc_mentions!(names::Set{Symbol}, node)
    if node isa Symbol
        push!(names, node)
    elseif node isa Expr
        foreach(arg -> _nonalloc_mentions!(names, arg), node.args)
    end
    names
end

# --- row-sweep chains --------------------------------------------------------

# A link of a row-sweep chain (`_nonalloc_sweeps!`): a statement `name = step`
# whose step fills a float matrix (`T`) with a running scan along `dims = 2`
# (`:scan`), an `hcat` (`:hcat`) or a broadcast (`:broadcast`).
struct _SweepLink
    step::Int
    kind::Symbol
    T::DataType
    args::Vector{Any}
    name::Symbol
    _SweepLink(step, kind, @nospecialize(T), args, name) =
        new(_field(Int, step), _field(Symbol, kind), _field(DataType, T), _field(Vector{Any}, args),
            _field(Symbol, name))
end
function _sweep_link(prog::_StepProgram, stmt)
    Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Symbol || return nothing
    j = _nonalloc_step_index(stmt.args[2], length(prog.ops))
    j === nothing && return nothing
    slot = prog.caches[j]
    slot isa Base.RefValue || return nothing
    T = _nonalloc_slot_value(eltype(slot))
    T isa DataType && isconcretetype(T) && T <: Matrix{<:Base.IEEEFloat} || return nothing
    op = prog.ops[j]
    args = stmt.args[2].args[4:end]
    kind = if op isa _AccumulateStep{<:Union{typeof(cumsum),typeof(cumprod)},2} &&
              length(args) == 1
        :scan
    elseif op isa _ConcatenateStep && (op.f === hcat || op.f === _native_hcat) &&
           !isempty(args)
        :hcat
    elseif op isa _MaterializeStep && length(args) == 1 && _sweep_broadcasted(only(args))
        :broadcast
    else
        return nothing
    end
    _SweepLink(j, kind, T, args::Vector{Any}, stmt.args[1]::Symbol)
end
_sweep_broadcasted(ex) = Meta.isexpr(ex, :call) && !isempty(ex.args) &&
    ex.args[1] == GlobalRef(Base.Broadcast, :broadcasted)

# Count entry reads once for the whole program, including reads outside the
# straight-line block being considered. Keep shape queries separate. Scans
# and hcats remain AbstractMatrices, but a lazy Broadcasted has no size(b, d)
# method on Julia 1.10 and its eltype is Any.
function _sweep_uses!(reads, queries, aliases, node, definitions, ops)
    if node isa Symbol
        reads[node] = get(reads, node, 0) + 1
        return
    end
    node isa Expr && !(node.head in (:quote, :inert)) || return
    if Meta.isexpr(node, :(=), 2) && node.args[1] isa Symbol
        lhs, rhs = node.args
        if rhs isa Symbol && _symbol_haskey(definitions, lhs)
            push!(get!(Vector{Symbol}, aliases, rhs), lhs)
        else
            _sweep_uses!(reads, queries, aliases, rhs, definitions, ops)
        end
        return
    end
    start = 1
    if node.head === :call && length(node.args) >= 2 && node.args[2] isa Symbol
        f = _nonalloc_callee(node.args[1], ops)
        if any(q -> f === q, (size, axes, length, ndims, eltype))
            push!(queries, node.args[2]::Symbol)
            start = 3
        end
    end
    for i in start:length(node.args)
        _sweep_uses!(reads, queries, aliases, node.args[i], definitions, ops)
    end
end

# Only singly assigned names can be aliases. Starting at a step definition
# (never itself an alias), their trees are disjoint.
function _sweep_names(aliases, name::Symbol)
    names = Symbol[name]
    for n in names
        haskey(aliases, n) && append!(names, aliases[n])
    end
    names
end

# Record a single-use input only at a position the loop reads in order.
function _sweep_reader!(reader, producers, k, arg)
    if arg isa Symbol
        producer = get(producers, arg, 0)
        producer != 0 && (reader[producer] = k)
    elseif _sweep_broadcasted(arg)
        for i in 3:length(arg.args)
            _sweep_reader!(reader, producers, k, arg.args[i])
        end
    end
end

# Whether a statement may write memory: anything but the assignment of a
# step's result (a step writes only its own buffer), of a plain name, or of
# calls of functions that are neither named with `!` nor an effect of the
# program. A row-sweep chain reads its operands at its last link, so none of
# its statements may lie between its first and its last.
_sweep_barrier(stmt, prog::_StepProgram, recipes) = !(stmt isa LineNumberNode) &&
    (!(Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Symbol) ||
     _sweep_effects(stmt.args[2], prog, recipes))
function _sweep_effects(ex, prog::_StepProgram, recipes)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    ex.head in (:call, :ref, :tuple, :., :parameters, :kw, :vect) || return true
    if ex.head === :call
        callee = ex.args[1]
        if _nonalloc_step_index(ex, length(prog.ops)) !== nothing
            return any(a -> _sweep_effects(a, prog, recipes), ex.args[4:end])
        end
        slot = _callable_slot(callee)
        if slot !== nothing
            slot <= length(recipes) && recipes[slot].effectful && return true
        elseif callee isa GlobalRef
            endswith(String(callee.name), "!") && return true
        elseif !(callee isa Expr)
            return true
        end
    end
    any(a -> _sweep_effects(a, prog, recipes), ex.args)
end

# The value a link computes, as a sweep value or a broadcast over them.
function _sweep_value_expr(link::_SweepLink, op)
    link.kind === :broadcast && return only(link.args)
    link.kind === :hcat && return Expr(:call, GlobalRef(@__MODULE__, :_SweepHcat), link.args...)
    Expr(:call, GlobalRef(@__MODULE__, :_SweepScan),
         GlobalRef(Base, _nameof(_rk_accumulate_op(op.f))), only(link.args))
end

# A sweep can reorder scalar calls, repeat one along a singleton axis, or
# skip one altogether when a later broadcast has an empty axis. For example,
# cumsum(log.(x); dims=2) must still throw on a negative x of size (1, n)
# before adding a (0, n) matrix. Check each scalar call on its element types.
# Dense arrays and validated gathers have one-based axes. Restrict their
# elements to primitive numbers so an entry read or hcat conversion cannot
# run user code. Cache the result for subtrees shared by successive links.
function _sweep_scalar_type(cache, @nospecialize(S))
    S isa DataType && isconcretetype(S) || return nothing
    get!(cache, S) do
        T = if S <: Base.Broadcast.Broadcasted
            F = fieldtype(S, :f)
            Base.issingletontype(F) || return nothing
            args = map(A -> _sweep_scalar_type(cache, A), fieldtypes(fieldtype(S, :args)))
            any(isnothing, args) && return nothing
            effects = try
                Base.infer_effects(F.instance, args)
            catch
                return nothing
            end
            Core.Compiler.is_foldable(effects) && Core.Compiler.is_nothrow(effects) ||
                return nothing
            _static_type(F.instance, args...)
        elseif S <: _SweepScan
            _sweep_scalar_type(cache, fieldtype(S, :arg)) === nothing && return nothing
            eltype(S)
        elseif S <: _SweepHcat
            all(A -> _sweep_scalar_type(cache, A) !== nothing,
                fieldtypes(fieldtype(S, :pieces))) || return nothing
            eltype(S)
        elseif S <: _IndexGather
            S.parameters[3] <: Array && S.parameters[4] <: Array &&
                eltype(S.parameters[4]) <: Base.BitInteger || return nothing
            eltype(S)
        elseif S <: Union{Array,Base.RefValue,_BroadcastConstant}
            eltype(S)
        else
            S
        end
        T isa DataType && isconcretetype(T) && T <: Union{Base.IEEEFloat,Base.BitInteger,Bool} ?
            T : nothing
    end
end

# Only reads of plain numerical data and scalar arithmetic may move
# through the gather. In particular, a call or an overloaded index could
# mutate the source before the lazy read. Match the lowered broadcast
# tree, preserving its nesting and the operand order of every call.
function _row_sum_operand(ex, rows, typed, definitions, constants, ops)
    if _sweep_broadcasted(ex)
        _nonalloc_callee(ex.args[2], ops) isa _NativeBroadcastArithmetic || return false
        return all(a -> _row_sum_operand(a, rows, typed, definitions, constants, ops),
                   @view ex.args[3:end])
    end
    ex === rows && return true
    f = Meta.isexpr(ex, :call, 2) ? _nonalloc_callee(ex.args[1], ops) : nothing
    row = f === adjoint || f === transpose
    arg = row ? ex.args[2] : ex
    arg isa Union{Symbol,Number} || return false
    T = _nonalloc_static_type(arg, typed, definitions, constants, ops)
    T isa DataType && isconcretetype(T) || return false
    row && return T <: Vector{<:Base.IEEEFloat}
    T <: Union{Base.IEEEFloat,Base.BitInteger,Vector{<:Base.IEEEFloat},Matrix{<:Base.IEEEFloat}}
end

# Fuse adjacent steps in the common body, before the primal-only row
# sweeps. The gather checks its indices in place. Both it and the
# broadcast stay lazy until the reduction. Retain the sum's original
# destination (including its cached vec header), so the AD program sees
# the same column order without either matrix or its shadow.
function _nonalloc_row_sums!(prog, typed, definitions, constants, stmts, uses)
    single(n) = haskey(definitions, n) && get(uses.reads, n, 0) == 1 &&
        !haskey(uses.aliases, n) && !(n in uses.queries)
    for (i, stmt) in pairs(stmts)
        if Meta.isexpr(stmt, :block)
            _nonalloc_row_sums!(prog, typed, definitions, constants, stmt.args, uses)
            continue
        end
        i >= 3 && Meta.isexpr(stmt, :(=), 2) || continue
        call = stmt.args[2]
        j = _nonalloc_step_index(call, length(prog.ops))
        j !== nothing && prog.ops[j] === _RowReduceStep(sum, 2) || continue
        gather, product = stmts[i-2], stmts[i-1]
        Meta.isexpr(gather, :(=), 2) && Meta.isexpr(product, :(=), 2) || continue
        rows, getrows = gather.args
        values = product.args[1]
        rows isa Symbol && values isa Symbol && call.args[4] === values &&
            single(rows) && single(values) || continue
        g = _nonalloc_step_index(getrows, length(prog.ops))
        link = _sweep_link(prog, product)
        g !== nothing && prog.ops[g] === _GatherStep() && length(getrows.args) == 6 &&
            link !== nothing && link.kind === :broadcast || continue
        x, idx, tail = getrows.args[4:end]
        kind(a) = _nonalloc_static_type(a, typed, definitions, constants, prog.ops)
        X = kind(x)
        X isa DataType && X <: _NativeMatrix && eltype(X) <: Base.IEEEFloat &&
            kind(idx) === Vector{Int} && kind(tail) === Colon || continue
        bc = only(link.args)
        _nonalloc_mentions(bc, rows) &&
            _row_sum_operand(bc, rows, typed, definitions, constants, prog.ops) || continue
        gather.args[2] = Expr(:call, GlobalRef(@__MODULE__, :_GatheredRows), x, idx, tail)
        product.args[2] = Expr(:call, GlobalRef(@__MODULE__, :_RowSumEntries),
                               Expr(:call, GlobalRef(Base.Broadcast, :instantiate), bc))
        prog.caches[g] = prog.caches[link.step] = nothing
    end
end

"""
    _nonalloc_sweeps!(prog, types, recipes, constants, body, expanded)

Fuse chains of steps that fill float matrices into row sweeps. A chain is made
of running scans along `dims = 2`, `hcat`s and broadcasts, as in
`U = cumprod(1 .- h[W]; dims = 2)`, `P = hcat(ones(n), cumprod(1 .- k .* U;
dims = 2))` and `Wt = (a .* P) .* r`.

A link becomes a sweep value (`_SweepScan`, `_SweepHcat`, or its lazy
broadcast) with no buffer of its own when all of the following hold:

- it is assigned once;
- one later link of the same straight-line block reads its entries, at a
  position that link's sweep reads in order;
- nothing else reads it, except for shape or element type queries on
  scans and `hcat`s, which remain matrices.

A broadcast joins only a chain it already reads. Each other link that reads
a sweep value becomes the chain's last link, a `_SweepStep` into its own
buffer. One loop nest then computes the whole chain, carrying each scan's
running value along its row, and writes only that last value.

The sweep reads its operands when the last link runs, so no statement that
may write memory (`_sweep_barrier`) may lie between a chain's first and last
links. Every value keeps its element type, and the last link's result keeps
its type. A chain that does not keep them, or that reads an operand not
indexed from 1, keeps its steps. Scalar calls must be safe to repeat or
skip during broadcast expansion (`_sweep_scalar_type`).

Keep the original body for differentiation. A gather can repeat an index
across rows, and a broadcast can expand a singleton or reuse a scalar. A
row sweep then changes the order of additions to one input's derivative,
even when every primal entry is identical. Neither indices nor singleton
axes are fixed by preparation.
"""
function _nonalloc_sweeps!(prog::_StepProgram, types::Dict{Symbol,Any}, recipes,
                           constants, body::Expr, expanded)
    # A broadcast only extends a sweep. Most programs have no starting link.
    sweeps = any(op -> op isa _AccumulateStep || op isa _ConcatenateStep, prog.ops)
    sums = any(op -> op === _RowReduceStep(sum, 2), prog.ops) &&
           any(op -> op === _GatherStep(), prog.ops)
    sweeps || sums || return body
    definitions = _nonalloc_table_definitions(body)
    step_types = Dict{Symbol,Any}()
    for (name, rhs) in definitions
        j = _nonalloc_step_index(rhs, length(prog.ops))
        j !== nothing && prog.caches[j] isa Base.RefValue || continue
        T = _nonalloc_slot_value(eltype(prog.caches[j]))
        T isa Type && isconcretetype(T) && (step_types[name] = T)
    end
    uses = (reads = Dict{Symbol,Int}(), queries = Set{Symbol}(),
            aliases = Dict{Symbol,Vector{Symbol}}())
    _sweep_uses!(uses..., body, definitions, prog.ops)
    typed = merge(step_types, types)
    sums && _nonalloc_row_sums!(prog, typed, definitions, constants, body.args, uses)
    sweeps || return body
    destinations = Dict{Int,Int}()
    swept = copy(body)
    _nonalloc_sweep_block!(prog, typed, recipes, constants, swept.args,
                           uses, definitions, expanded, destinations)
    isempty(destinations) && return body
    # A cached reshape must read its owner's slot. The sweep has its own
    # slot even in a nested cell whose driver allocates fresh tables.
    _index_run_visit(swept) do ex
        ex.head === :call && first(ex.args) == GlobalRef(@__MODULE__, :_array_header!) || return
        i = _table_slot(ex.args[4], _CACHES_ARG)
        haskey(destinations, i) && (ex.args[4] = Expr(:ref, _CACHES_ARG, destinations[i]))
    end
    swept
end

function _nonalloc_sweep_block!(prog, typed, recipes, constants,
                                statements, uses, definitions, expanded, destinations)
    links = Dict{Int,_SweepLink}()
    order = Int[]
    for (k, st) in pairs(statements)
        Meta.isexpr(st, :block) && _nonalloc_sweep_block!(prog, typed, recipes,
            constants, st.args, uses, definitions, expanded, destinations)
        link = _sweep_link(prog, st)
        link === nothing && continue
        links[k] = link
        push!(order, k)
    end
    length(order) >= 2 && any(k -> links[k].kind !== :broadcast, order) || return
    # Match each single-use definition to its reader in one forward walk.
    # A barrier ends the current run of available producers.
    names = Dict{Int,Vector{Symbol}}()
    producers = Dict{Symbol,Int}()
    reader = Dict{Int,Int}()
    previous = 0
    for k in order
        if !isempty(producers) &&
                any(i -> _sweep_barrier(statements[i], prog, recipes), previous+1:k)
            producers = Dict{Symbol,Int}()
        end
        previous = k
        link = links[k]
        for arg in link.args
            _sweep_reader!(reader, producers, k, arg)
        end
        haskey(definitions, link.name) || continue
        ns = _sweep_names(uses.aliases, link.name)
        sum(n -> get(uses.reads, n, 0), ns) == 1 || continue
        link.kind === :broadcast && any(in(uses.queries), ns) && continue
        names[k] = ns
        for n in ns
            producers[n] = k
        end
    end
    isempty(reader) && return

    # A candidate has just one consumer, so a failed chain can be left
    # untouched independently of the others. Group by the last link.
    reached = Set{Int}()
    for k in order
        haskey(reader, k) || continue
        if links[k].kind === :broadcast && !(k in reached)
            delete!(reader, k)
        else
            push!(reached, reader[k])
        end
    end
    isempty(reader) && return
    last = Dict{Int,Int}()
    for k in Iterators.reverse(order)
        haskey(reader, k) && (last[k] = get(last, reader[k], reader[k]))
    end
    # Infer in program order. A non-swept name keeps its original type.
    scalars = IdDict{DataType,Any}()
    exprs = Dict{Int,Any}()
    rejected = Set{Int}()
    for k in order
        haskey(reader, k) || k in reached || continue
        sink = get(last, k, k)
        sink in rejected && continue
        link = links[k]
        ex = _sweep_value_expr(link, prog.ops[link.step])
        S = _nonalloc_static_type(ex, typed, definitions, constants, prog.ops)
        keeps = _sweep_scalar_type(scalars, S) !== nothing && if k != sink
            M = S <: _SweepValue ? Matrix{eltype(S)} :
                _static_type(Base.Broadcast.materialize, S)
            M === link.T
        else
            _static_type(_SweepStep(), S) === link.T
        end
        if !keeps
            push!(rejected, sink)
            continue
        end
        exprs[k] = ex
        k != sink && foreach(n -> typed[n] = S, names[k])
    end
    for k in order
        haskey(exprs, k) && !(get(last, k, k) in rejected) || continue
        link = links[k]
        if haskey(reader, k)
            link.kind === :scan && any(_sweep_broadcasted, links[reader[k]].args) &&
                push!(expanded, link.step)
            statements[k] = Expr(:(=), link.name, exprs[k])
        else
            j = _step!(prog, _SweepStep(), _nonalloc_slot(link.T))
            destinations[link.step] = j
            statements[k] = Expr(:(=), link.name, _step_call(j, exprs[k]))
        end
    end
end

# --- exemplar-typed preparation ---------------------------------------------
# Cache slots and step selection are fixed at preparation from static types.
# A HAVE port without a concrete declared type leaves everything computed from
# it `Any`-typed, where the native kernel is specialized on the runtime
# argument types instead. Exemplar arguments supply those runtime types: they
# type the program exactly as the arguments of later calls will be typed.
Base.@nospecializeinfer function _nonalloc_exemplar_types(p::Plan, @nospecialize(exemplars::Tuple),
                                                           caller = :prepare_nonallocating)
    count = nfields(exemplars)
    count == 0 && return nothing
    count == length(p.have) || throw(ArgumentError(
        "$caller received $count exemplar " *
        "arguments for $(length(p.have)) HAVE ports " *
        "($(join((v.name for v in p.have), ", "))); pass one value per " *
        "positional HAVE port, in that order"))
    types = Any[]
    for (i, port) in enumerate(p.have)
        T = typeof(getfield(exemplars, i))
        T <: valtype(port) || throw(ArgumentError(
            "the exemplar for HAVE port `$(port.name)` has type " *
            "$T, which is not a $(valtype(port))"))
        push!(types, T)
    end
    Tuple(types)
end

# An exemplar-typed program only accepts arguments of the exemplars' types:
# its cache slots are typed for them, so annotate the HAVE signature with them.
function _nonalloc_exact_signature(ast::Expr, have_types::Tuple)
    signature = ast.args[1]
    ports = signature.args[5:end]
    length(ports) == length(have_types) || throw(ArgumentError(
        "non-allocating preparation produced $(length(ports)) HAVE arguments " *
        "for $(length(have_types)) exemplar types"))
    typed = map(ports, have_types) do port, T
        name = port isa Expr && port.head === :(::) ? port.args[1] : port
        Expr(:(::), name, T)
    end
    Expr(:function, Expr(:tuple, signature.args[1:4]..., typed...), ast.args[2])
end

# The names a program body assigns exactly once, with their right-hand sides:
# the definitions a table root's static type is read through. The variable of a
# loop is not one of them: it holds an element of what stands beside it.
function _nonalloc_table_definitions(body)
    definitions = Dict{Symbol,Any}()
    repeated = Set{Symbol}()
    loops = Base.IdSet{Expr}()
    _index_run_visit(body) do ex
        _nonalloc_loop_specs!(loops, ex)
        ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol && !(ex in loops) || return
        name = ex.args[1]::Symbol
        haskey(definitions, name) && push!(repeated, name)
        definitions[name] = ex.args[2]
    end
    foreach(name -> delete!(definitions, name), repeated)
    definitions
end

# Note the `variable = range` parts of a loop or a generator, which a walk
# through the program meets as assignments after it.
function _nonalloc_loop_specs!(loops, ex)
    specs = ex.head === :for ? @view(ex.args[1:1]) :
        ex.head === :generator || ex.head === :filter ? @view(ex.args[2:end]) : return
    for spec in specs, s in (Meta.isexpr(spec, :block) ? spec.args : (spec,))
        Meta.isexpr(s, :(=), 2) && push!(loops, s)
    end
end

# One element of what a loop goes over.
struct _LoopElement
    range::Any
end
# What each assignment of a name gives it, and their common type once asked for
# (`missing` before). It is the same wherever the question starts: a name read
# from its own value has no type from any of them.
mutable struct _AssignedValues
    const values::Vector{Any}
    type::Any
end

# `_nonalloc_table_definitions`, and the names it leaves out with the values of
# all their assignments. A scan assigns the names of its step, such as the element
# it reads from its sequence, in each copy of the step and not at all for an
# empty sequence. Their recorded type is then `Any` after the scan, but they have
# one if all these values do (`_nonalloc_static_type`). A name stays out when an
# assignment does not show its value or a declaration can convert it.
function _nonalloc_all_definitions(body)
    definitions = Dict{Symbol,Any}(_nonalloc_table_definitions(body))
    given, hidden = Dict{Symbol,Vector{Any}}(), Set{Symbol}()
    note!(name, @nospecialize(value)) = push!(get!(Vector{Any}, given, name), value)
    loops = Base.IdSet{Expr}()
    _index_run_visit(body) do ex
        _nonalloc_loop_specs!(loops, ex)
        ex.head === :local && foreach(a -> Meta.isexpr(a, :(::)) && _lhs_names!(hidden, a), ex.args)
        ex.head in _BODY_STORES && length(ex.args) == 2 || return
        lhs, rhs = ex.args
        if lhs isa Symbol && ex.head === :(=)
            note!(lhs, ex in loops ? _LoopElement(rhs) : rhs)
        elseif ex.head === :(=) && !(ex in loops) && Meta.isexpr(lhs, :tuple) &&
                Meta.isexpr(rhs, :tuple, length(lhs.args)) && all(a -> a isa Symbol, lhs.args) &&
                !any(a -> Meta.isexpr(a, :...), rhs.args)
            foreach(note!, lhs.args, rhs.args)
        else
            _lhs_names!(hidden, lhs)
        end
    end
    for (name, values) in given
        haskey(definitions, name) || name in hidden || (definitions[name] = _AssignedValues(values, missing))
    end
    definitions
end

function _nonalloc_callee(head, ops)
    slot = _callable_slot(head)
    slot === nothing || return ops[slot]
    head isa GlobalRef && isdefined(head.mod, head.name) && isconst(head.mod, head.name) ||
        return nothing
    getglobal(head.mod, head.name)
end

# The static type of `x` in a program body (`_nonallocating_program`): a
# value's inferred type, a constant's own type, or what Julia infers for a call
# of a constant function or operation on arguments of such types. A name with
# several values (`_nonalloc_all_definitions`) has the type they share. `nothing`
# when no concrete type follows.
function _nonalloc_static_type(x, types, definitions, constants, ops,
                               seen = Set{Symbol}())
    x isa Union{Number,Nothing,Colon} && return typeof(x)
    x isa QuoteNode && return _nonalloc_constant_type(x.value)
    x isa GlobalRef && return isdefined(x.mod, x.name) && isconst(x.mod, x.name) ?
        _nonalloc_constant_type(getglobal(x.mod, x.name)) : nothing
    Meta.isexpr(x, :tuple) && return _nonalloc_static_type(
        Expr(:call, GlobalRef(Core, :tuple), x.args...), types, definitions, constants, ops, seen)
    if x isa Symbol
        T = get(types, x, nothing)
        T isa Type && isconcretetype(T) && return T
        (x in seen || !haskey(definitions, x)) && return nothing
        return _nonalloc_static_type(definitions[x], types, definitions, constants, ops,
                                     push!(seen, x))
    end
    if x isa _LoopElement
        T = _nonalloc_static_type(x.range, types, definitions, constants, ops, seen)
        T === nothing || (T = eltype(T))
        return isconcretetype(T) ? T : nothing
    elseif x isa _AssignedValues
        x.type === missing || return x.type
        x.type = nothing
        T = nothing
        for (i, value) in pairs(x.values)
            S = _nonalloc_static_type(value, types, definitions, constants, ops, copy(seen))
            S !== nothing && (i == 1 || S === T) || return nothing
            T = S
        end
        return x.type = T
    end
    slot = _constant_slot(x)
    slot === nothing || return _nonalloc_constant_type(constants[slot])
    x isa Expr || return nothing
    read = _inbounds_read(x)
    read === nothing || return _nonalloc_static_type(read, types, definitions, constants, ops, seen)
    # `u[i]` calls the `getindex` that Julia calls, also one of the user's.
    x.head === :ref && return _nonalloc_static_type(
        Expr(:call, GlobalRef(Base, :getindex), x.args...), types, definitions, constants, ops, seen)
    x.head === :call || return nothing
    f = _nonalloc_callee(first(x.args), ops)
    f === nothing && return nothing
    argtypes = Any[]
    for argument in x.args[2:end]
        T = _nonalloc_static_type(argument, types, definitions, constants, ops, copy(seen))
        T === nothing && return nothing
        push!(argtypes, T)
    end
    T = Base.promote_op(f, argtypes...)
    isconcretetype(T) ? T : nothing
end

# `types` with those of the names that hold a step's array, which its buffer has. A
# local of a block (`w` in `z = begin w = W * q; ... end`) has its type only there.
function _nonalloc_step_types(prog::_StepProgram, types::Dict{Symbol,Any}, definitions)
    typed = copy(types)
    for (name, value) in definitions
        j = _nonalloc_step_index(value, length(prog.ops))
        j !== nothing && prog.caches[j] isa Base.RefValue || continue
        T = _nonalloc_slot_value(eltype(prog.caches[j]))
        T isa Type && isconcretetype(T) && (typed[name] = _nonalloc_local_type(prog, name, T))
    end
    typed
end

# Keep the literal dimension visible to inference when the operation is read
# from the callables table. Base.dropdims uses it to construct the axes tuple.
struct _DropDims{D} end
@inline (::_DropDims{D})(A) where {D} = dropdims(A; dims = D)

@inline function _same_array_start(A::Array, B::Array)
    @static if hasfield(Array, :ref)
        # The MemoryRef includes the offset. popfirst! can shift a vector
        # inside the same Memory, even for zero-size elements with union tags.
        return A.ref === B.ref
    else
        return Base.dataids(A) == Base.dataids(B)
    end
end
# A `reshape` of bits shares the vector of chunks.
@inline _same_array_start(A::BitArray, B::BitArray) = A.chunks === B.chunks

# The arrays whose reshape is a new array object over the same storage.
const _ReshapedByHeader = Union{Array,BitArray}

# A dense reshape has its own Array header on Julia 1.11+. Cache that header
# only over an array in the producer's own slot. In particular a HAVE array,
# and a view that merely borrows it, never become a preparation's destination.
@inline function _array_header!(slot, op, owner, A, args::Vararg{Any,N}) where {N}
    owner[] === A || return op(A, args...)
    entry = slot[]
    if entry !== nothing
        parent, shape, arguments, result = entry
        # A Vector can grow and shrink to the same length on new storage.
        # The returned vector header can also be resized by its caller.
        if parent === A && shape == size(A) && arguments == args &&
                length(result) == length(A) && _same_array_start(result, A)
            return result
        end
    end
    result = op(A, args...)
    slot[] = (A, size(A), args, result)
    result
end

# A header step without a slot reshapes on every call. A differentiated
# program has no header slots (`_ad_na_walk`, `_ad_na_owned_kernel`): the
# backend shadows a header cached before differentiation as an array of its
# own, not as a view of its parent's shadow.
@inline function _array_header!(::Nothing, op, owner, A, args::Vararg{Any,N}) where {N}
    op(A, args...)
end

# Look through one local assignment only when its consumer is adjacent. The
# declaration of the consumer's own typed local may stand between them.
function _nonalloc_next_call(stmts, i)
    i = findnext(st -> !Meta.isexpr(st, :local), stmts, i + 1)
    i === nothing && return nothing
    reader = stmts[i]
    Meta.isexpr(reader, :(=), 2) && reader.args[1] isa Symbol ? reader.args[2] : nothing
end

# Require a tree of Base numeric broadcasts down to the actual operands.
# A user-defined broadcasted method could inspect the array it receives.
function _nonalloc_numeric_broadcast(leaf, ex, @nospecialize(ops), F = _NativeBroadcastArithmetic)
    _sweep_broadcasted(ex) || return leaf(ex)
    length(ex.args) >= 3 || return false
    f = _nonalloc_callee(ex.args[2], ops)
    f isa F || (length(ex.args) == 3 && (f === sin || f === cos || f === exp)) || return false
    _all_of(a -> _nonalloc_numeric_broadcast(leaf, a, ops, F), @view ex.args[3:end])
end

# Scalar functions without a broadcasted method of their own for dense arrays:
# their broadcast reads an array by its entries, whatever holds them.
const _EntrywiseFunction = Union{map(typeof, (+, -, *, /, min, max, abs, abs2, inv, sqrt,
    exp, expm1, log, log1p, sin, cos, tanh, LogExpFunctions.logistic, LogExpFunctions.logit,
    LogExpFunctions.log1pexp))...}

_nonalloc_linear_type(T) =
    T isa DataType && T <: Union{_NativeBroadcastNumber,Vector{<:_NativeBroadcastNumber}}

# A broadcast also reads a dense matrix, a view or a transpose entry by entry.
_nonalloc_entries_type(T) = T isa DataType &&
    T <: Union{_NativeBroadcastNumber,StridedArray{<:_NativeBroadcastNumber},
               LinearAlgebra.AdjOrTrans{<:_NativeBroadcastNumber,<:StridedVecOrMat}}

# The type of a reader's operand. The generated temporary of a step, unlike a
# planned value, has no type of its own: it has the type of the step's buffer.
function _nonalloc_operand_type(prog, arg, types, definitions, constants, step_types = nothing)
    T = _nonalloc_static_type(arg, types, definitions, constants, prog.ops)
    T === nothing && arg isa Symbol || return T
    if haskey(definitions, arg)
        j = _nonalloc_step_index(definitions[arg], length(prog.ops))
        if j !== nothing && prog.caches[j] isa Base.RefValue
            T = _nonalloc_slot_value(eltype(prog.caches[j]))
            isconcretetype(T) && return T
        end
    end
    step_types === nothing ? nothing : get(step_types, arg, nothing)
end

# How often a broadcast tree reads a name as an operand.
_nonalloc_broadcast_reads(ex, name) = _sweep_broadcasted(ex) ?
    _sum_of(a -> _nonalloc_broadcast_reads(a, name), ex.args[3:end]) :
    Int(ex === name)

# Only an operand of these numeric readers can lose its dense array. `outer` is
# the call that reads the whole broadcast tree `reader` belongs to.
# Keep ordinary vectors at user dispatch boundaries, in lazy broadcasts that
# can escape, and anywhere the vector itself could be observed or mutated.
# A gather keeps its buffer beside a matrix, which would repeat its indexed
# reads for every column, and under a function that is not arithmetic.
function _nonalloc_linear_reader(prog, call, reader, outer, types, definitions, constants;
                                 gather = false, step_types = nothing)
    if Meta.isexpr(reader, :call) && last(reader.args) === call &&
            _nonalloc_callee(first(reader.args), prog.ops) === sum
        return length(reader.args) == 2 || length(reader.args) == 3 &&
            _nonalloc_callee(reader.args[2], prog.ops) === abs2
    end
    if _sweep_broadcasted(reader)
        j = _nonalloc_step_index(outer, length(prog.ops))
        j !== nothing && _unresized(prog.ops[j]) isa _MaterializeStep || return false
        gather && !(_nonalloc_callee(reader.args[2], prog.ops) isa _NativeBroadcastArithmetic) &&
            return false
        F, isentries = gather ? (_NativeBroadcastArithmetic, _nonalloc_linear_type) :
            (_EntrywiseFunction, _nonalloc_entries_type)
        return _nonalloc_numeric_broadcast(last(outer.args), prog.ops, F) do leaf
            leaf === call ||
                isentries(_nonalloc_operand_type(prog, leaf, types, definitions, constants, step_types))
        end
    end
    j = _nonalloc_step_index(reader, length(prog.ops))
    j === nothing && return false
    op = prog.ops[j]
    op isa _ConcatenateStep || return false
    columns = op.f === hcat || op.f === _native_hcat
    columns || op.f === vcat || op.f === _native_vcat || return false
    for i in 4:length(reader.args)
        reader.args[i] === call && continue
        T = _nonalloc_operand_type(prog, reader.args[i], types, definitions, constants)
        _nonalloc_linear_type(T) || columns && T isa DataType &&
            T <: Matrix{<:_NativeBroadcastNumber} || return false
    end
    true
end

function _nonalloc_product_step(prog, ex)
    j = _nonalloc_step_index(ex, length(prog.ops))
    j !== nothing && _unresized(prog.ops[j]) === _MatMulStep()
end

function _nonalloc_concatenate_step(prog, ex)
    j = _nonalloc_step_index(ex, length(prog.ops))
    j !== nothing && prog.ops[j] isa _ConcatenateStep
end

# Whether `reader` multiplies a reshaped vector `call` with a dense factor of
# the same element type. BLAS takes both by address and strides.
function _nonalloc_product_reader(prog, call, reader, E, types, definitions, constants)
    _nonalloc_product_step(prog, reader) && E <: LinearAlgebra.BlasReal || return false
    _all_of(@view reader.args[4:end]) do arg
        arg === call && return true
        T = _nonalloc_operand_type(prog, arg, types, definitions, constants)
        T isa DataType && T <: Union{StridedVecOrMat{E},LinearAlgebra.AdjOrTrans{E,<:StridedMatrix{E}}}
    end
end

# A numeric broadcast reads a reshaped vector by its entries alone, and a
# BLAS product by its address. Keep the parent and the two dimensions
# together on the stack, so reverse mode reads the same parent's shadow. Base
# resolves a missing dimension and handles invalid shapes, including products
# that would overflow Int.
@inline function _matrix_reader(x::Vector, m, n)
    dims = m isa Int && n isa Int ? (m, n) : Base._reshape_uncolon(x, (m, n))
    len, overflow = Base.Checked.mul_with_overflow(dims...)
    if overflow || len != length(x) || min(dims...) < 0
        dims = size(reshape(x, m, n))
    end
    Base.ReshapedArray(x, dims, ())
end

# The reader of the reshaped vector `name` and the call that reads the whole tree, as
# `_nonalloc_header_call!` takes them, when statements `i + 1` to the end read the name
# `reads` times and each of them in place. The last reader stands for the others,
# which are checked here. `E` is the vector's element type.
function _nonalloc_shared_reader(prog, stmts, i, name, reads, E, types, definitions, constants,
                                  step_types)
    for st in @view stmts[i+1:end]
        Meta.isexpr(st, :(=), 2) && Meta.isexpr(st.args[2], :call) || continue
        call = _nonalloc_header_reader(st.args[2])
        dotted = length(call.args) == 4 && _sweep_broadcasted(call.args[4])
        n = dotted ? _nonalloc_broadcast_reads(call.args[4], name) :
            _count_of(a -> a === name, call.args)
        n == 0 && continue
        reader, outer = dotted ? call.args[4] : call, call
        (dotted ? _nonalloc_linear_reader(prog, name, reader, outer, types, definitions, constants;
                                             step_types) :
            _nonalloc_product_reader(prog, name, reader, E, types, definitions, constants)) ||
            return nothing, nothing
        reads -= n
        reads == 0 && return reader, outer
    end
    nothing, nothing
end

# Whether `name` holds the buffer of step `j` itself once it is assigned. A declaration
# that converts gives it an array of its own: `v::Vector{Float32} = A * x` of `Float64`
# factors. The buffer's type would make a second one, `W::Matrix{Float64} = reshape(v, 2, :)`,
# look like no conversion at all.
function _nonalloc_holds_buffer(prog, name, j)
    slot = prog.caches[j]
    slot isa Base.RefValue || return true
    T = _nonalloc_slot_value(eltype(slot))
    _nonalloc_local_type(prog, name, T) === T
end

# The type of a named array: its step's buffer, or else its planned type.
function _nonalloc_array_type(prog, name, owners, types)
    name isa Symbol || return Any
    owner = get(owners, name, nothing)
    slot = owner === nothing ? nothing : prog.caches[owner]
    slot isa Base.RefValue ? _nonalloc_slot_value(eltype(slot)) : get(types, name, Any)
end

# A BLAS product reads a flattened matrix by its address too.
@inline _vector_reader(x::Matrix) = Base.ReshapedArray(x, (length(x),), ())

# `permutedims(x)` of a vector, also of bits, gives the vector itself as one row, so
# it is the `reshape` that Base makes of it. Any other call stays as it is, and so
# does one of a name in `unsettled`, which may hold a matrix at another place.
function _nonalloc_row_reshape(prog, call, owners, types, unsettled)
    Meta.isexpr(call, :call, 2) || return call
    name = call.args[2]
    name isa Symbol && !(name in unsettled) &&
        _nonalloc_callee(first(call.args), prog.ops) === permutedims || return call
    A = _nonalloc_array_type(prog, name, owners, types)
    A isa DataType && A <: Union{Vector,BitVector} || return call
    Expr(:call, GlobalRef(Base, :reshape), name, 1, Colon())
end

# Follow assignments, including aliases, through the whole program. The
# last step to assign a name need not describe every read. Conversely, the
# different steps of a peeled scan can all give a name the same array type.
# Do not infer this type through an input or a declaration that may convert.
function _nonalloc_header_facts(prog, body, ports)
    excluded = Set{Symbol}()
    for port in ports
        push!(excluded, Meta.isexpr(port, :(::), 2) ? first(port.args) : port)
    end
    held, aliases = Dict{Symbol,Vector{Any}}(), Tuple{Symbol,Symbol}[]
    note!(given, @nospecialize(x)) = _identical_in(x, given) || push!(given, x)
    _index_run_visit(body) do ex
        if ex.head === :local
            for target in ex.args
                Meta.isexpr(target, :(::), 2) && first(target.args) isa Symbol &&
                    push!(excluded, first(target.args))
            end
        end
        ex.head in _BODY_STORES && length(ex.args) == 2 || return
        lhs, rhs = ex.args
        j = ex.head === :(=) ? _nonalloc_step_index(rhs, length(prog.ops)) : nothing
        slot = j === nothing ? nothing : prog.caches[j]
        for target in (Meta.isexpr(lhs, :tuple) ? lhs.args : (lhs,))
            name = Meta.isexpr(target, :(::), 2) ? first(target.args) : target
            name isa Symbol || continue
            target === name || push!(excluded, name)
            given = get!(Vector{Any}, held, name)
            if ex.head === :(=) && target === lhs && rhs isa Symbol
                push!(aliases, (name, rhs))
            else
                note!(given, target === lhs && slot isa Base.RefValue ?
                    _nonalloc_slot_value(eltype(slot)) : ex)
            end
        end
    end
    changed = true
    while changed
        changed = false
        for (name, source) in aliases
            # A name the program does not assign is an input.
            if source in excluded && !(name in excluded)
                push!(excluded, name)
                changed = true
            end
            given, before = held[name], length(held[name])
            foreach(x -> note!(given, x), haskey(held, source) ? held[source] : Any[source])
            changed |= length(given) > before
        end
    end
    unsettled, step_types = Set{Symbol}(), Dict{Symbol,DataType}()
    for (name, given) in held
        length(given) > 1 && push!(unsettled, name)
        length(given) == 1 && !(name in excluded) || continue
        T = only(given)
        T isa DataType && isconcretetype(T) && T <: Array && (step_types[name] = T)
    end
    (; unsettled, step_types)
end

function _nonalloc_header_call!(prog, call, owners, types, definitions, constants,
                                reader, outer, operand, facts)
    unsettled = facts.unsettled
    Meta.isexpr(call, :call) || return call
    f = _nonalloc_callee(first(call.args), prog.ops)
    (f === reshape || f === vec || f === dropdims) || return call
    axis = nothing
    if f === dropdims
        length(call.args) == 3 && Meta.isexpr(call.args[2], :parameters, 1) || return call
        kw = only(call.args[2].args)
        Meta.isexpr(kw, :kw, 2) && kw.args[1] === :dims || return call
        dim = _nonalloc_dims_const(kw)
        dim === nothing && return call
        axis = something(dim)
        axis isa Int || return call
        parent, args = call.args[3], Any[]
    else
        length(call.args) >= 2 || return call
        parent, args = call.args[2], call.args[3:end]
    end
    parent isa Symbol || return call
    owner = get(owners, parent, nothing)
    slot = owner === nothing ? nothing : prog.caches[owner]
    A = _nonalloc_array_type(prog, parent, owners, types)
    A isa DataType && A <: _ReshapedByHeader && isconcretetype(A) || return call
    matrix = !(parent in unsettled) && f === reshape && length(args) == 2 && A <: Vector{<:Base.IEEEFloat} &&
        (_sweep_broadcasted(reader) ?
            _nonalloc_linear_reader(prog, operand, reader, outer, types, definitions, constants;
                                    step_types = facts.step_types) :
            _nonalloc_product_reader(prog, operand, reader, eltype(A), types, definitions, constants))
    matrix || slot isa Base.RefValue || return call
    if f === vec && isempty(args) && A <: Matrix{<:Base.IEEEFloat} && !(parent in unsettled)
        _nonalloc_linear_reader(prog, operand, reader, outer, types, definitions, constants;
                                step_types = facts.step_types) &&
            return Expr(:call, GlobalRef(@__MODULE__, :_LinearColumn), parent)
        Meta.isexpr(reader, :call, 5) && last(reader.args) === operand &&
            _nonalloc_product_reader(prog, operand, reader, eltype(A), types, definitions, constants) &&
            return Expr(:call, GlobalRef(@__MODULE__, :_vector_reader), parent)
    end
    shape_types = _runtime_map(a -> _nonalloc_static_type(a, types, definitions, constants, prog.ops), args)
    shape_type = Union{Int,Colon}
    all(T -> T isa DataType && isconcretetype(T) &&
        (T <: shape_type || T <: Tuple{Vararg{shape_type}}), shape_types) || return call
    if matrix && all(T -> T <: shape_type, shape_types) && Int in shape_types
        return Expr(:call, GlobalRef(@__MODULE__, :_matrix_reader), parent, args...)
    end
    slot isa Base.RefValue || return call
    f === dropdims && !(1 <= axis <= ndims(A)) && return call
    R = f !== dropdims ? _static_type(f, A, shape_types...) :
        A <: BitArray ? BitArray{ndims(A) - 1} : Array{eltype(A),ndims(A) - 1}
    R isa DataType && isconcretetype(R) && R <: _ReshapedByHeader && ndims(R) != ndims(A) ||
        return call
    entry = Tuple{A,NTuple{ndims(A),Int},Tuple{shape_types...},R}
    op = f === dropdims ? _DropDims{axis}() : f
    j = _step!(prog, op, Ref{Union{Nothing,entry}}(nothing))
    Expr(:call, GlobalRef(@__MODULE__, :_array_header!), Expr(:ref, _CACHES_ARG, j),
        Expr(:ref, _CALLABLES_ARG, j), Expr(:ref, _CACHES_ARG, owner), parent, args...)
end

# The typed locals a program body declares once, `local name::T`, with the block
# and position of each declaration. A name declared again elsewhere is left out
# of the rewrite: `T` is then `nothing`.
function _nonalloc_typed_locals(body)
    declared = Dict{Symbol,Tuple{Expr,Int,Any}}()
    _index_run_visit(body) do ex
        for (i, st) in pairs(ex.args)
            Meta.isexpr(st, :local) || continue
            for target in st.args
                name = Meta.isexpr(target, :(::), 2) ? first(target.args) : target
                name isa Symbol || continue
                T = length(st.args) == 1 && target isa Expr && !haskey(declared, name) ?
                    last(target.args) : nothing
                declared[name] = (ex, i, T)
            end
        end
    end
    declared
end

# The typed locals whose one assignment gives a value of the declared type already
# (`_rw_converts`).
function _nonalloc_plain_locals(prog::_StepProgram, types::Dict{Symbol,Any}, constants, body)
    declared = _nonalloc_typed_locals(body)
    definitions = _nonalloc_table_definitions(body)
    typed = _nonalloc_step_types(prog, types, definitions)
    plain = Set{Symbol}()
    for (name, declaration) in declared
        D = last(declaration)
        D isa Type && haskey(definitions, name) || continue
        T = _nonalloc_static_type(definitions[name], typed, definitions, constants, prog.ops)
        T isa Type && T <: D && push!(plain, name)
    end
    plain
end

# Whether assigning the `vec` or `reshape` call `rhs` to `name` stores the
# reshaped array itself: an undeclared local, or one whose declared type already
# holds it. Otherwise the assignment converts, and the conversion has to run.
function _nonalloc_keeps_declared(prog, declared, name, rhs, owners, types, definitions, constants)
    _symbol_haskey(declared, name) || return true
    D = last(declared[name::Symbol])
    A = _nonalloc_array_type(prog, rhs.args[2], owners, types)
    D isa Type && A isa DataType || return false
    shape = _runtime_map(a -> _nonalloc_static_type(a, types, definitions, constants, prog.ops),
                         rhs.args[3:end])
    all(T -> T isa Type, shape) || return false
    T = _static_type(_nonalloc_callee(first(rhs.args), prog.ops), A, shape...)
    isconcretetype(T) && T <: D
end

_nonalloc_in_place_reader(ex) = Meta.isexpr(ex, :call) &&
    first(ex.args) in (GlobalRef(@__MODULE__, :_LinearColumn), GlobalRef(@__MODULE__, :_matrix_reader),
                       GlobalRef(@__MODULE__, :_vector_reader))

# The lazy arrays of Base whose conversion to an `Array` copies their entries.
const _LazyArray = Union{SubArray,Base.ReshapedArray,LinearAlgebra.Adjoint,LinearAlgebra.Transpose,AbstractRange}

# A typed local of the program's own block that holds an `Array` and is assigned
# another one: Julia's assignment makes a new `Array` at every call. The copy goes
# into the buffer of a step instead, for
# - a lazy array with the same entries;
# - an `Array` of another float type, `p::Vector{Float32} = x + w`. The step that
#   computes `x + w` then has a name of its own, and the conversion of its entries
#   is a broadcast, which joins a loop as any other does (`_nonalloc_joined_loops!`).
#   A dotted `x .* w .+ 1` that no step has stored is converted in the same broadcast.
# Other conversions stay as they are: of other entries, which may throw, and those
# that a package's array defines itself.
function _nonalloc_convert_declared!(prog, types, constants, body)
    declared = _nonalloc_typed_locals(body)
    # The declaration of a broadcast is spelled out where it is assigned, and its local has
    # no type any more (`_lower_cell_arrays_native`, `_nonalloc_declared_broadcast!`).
    as = GlobalRef(@__MODULE__, :_cell_array_as)
    spelled(value) = Meta.isexpr(value, :call, 3) && first(value.args) == as
    any(d -> last(d) isa Type && last(d) <: Array, values(declared)) ||
        any(st -> Meta.isexpr(st, :(=), 2) && spelled(st.args[2]), body.args) || return body
    definitions = _nonalloc_table_definitions(body)
    assigned = Dict{Symbol,Int}()
    _index_run_visit(body) do ex
        for st in ex.args
            Meta.isexpr(st, :(=), 2) || continue
            # Read once: a lookup by a name without a type is another package's to extend.
            name = st.args[1]
            name isa Symbol && (assigned[name] = get(assigned, name, 0) + 1)
        end
    end
    # A step's value has the type of its buffer, also where the step has a name of its own.
    function value_type(x)
        call = x isa Symbol ? get(definitions, x, nothing) : x
        j = call isa Expr ? _nonalloc_step_index(call, length(prog.ops)) : nothing
        T = j !== nothing && prog.caches[j] isa Base.RefValue ? _nonalloc_slot_value(eltype(prog.caches[j])) :
            _nonalloc_static_type(x, types, definitions, constants, prog.ops)
        x isa Symbol ? _nonalloc_local_type(prog, x, T) : T
    end
    statements = Any[]
    assign!(name, value) = push!(statements, Expr(:(=), name, value))
    counts = _program_symbol_counts(body; declarations = false)
    # The broadcast `bc` of the statement before, `value = _cell_array_broadcast(bc)`, which
    # goes if nothing but the declaration reads `value`.
    function lazy!(value)
        before = isempty(statements) ? nothing : last(statements)
        value isa Symbol && Meta.isexpr(before, :(=), 2) && first(before.args) === value &&
            counts[value] == 2 && Meta.isexpr(before.args[2], :call, 2) &&
            first(before.args[2].args) == GlobalRef(@__MODULE__, :_cell_array_broadcast) || return nothing
        last(pop!(statements).args[2].args)
    end
    for st in body.args
        target, value = Meta.isexpr(st, :(=), 2) ? st.args : (nothing, nothing)
        D = nothing
        named = spelled(value)
        if target isa Symbol && get(assigned, target, 0) == 1
            D = named ? value.args[2] : _symbol_haskey(declared, target) ? last(declared[target]) : nothing
        end
        named && (value = last(value.args))
        T = D isa DataType && D <: Array && isconcretetype(D) && isbitstype(eltype(D)) &&
            (value isa Symbol || Meta.isexpr(value, :call)) ? value_type(value) : nothing
        if !(T isa DataType && isconcretetype(T) && T <: AbstractArray && ndims(T) == ndims(D))
            push!(statements, st)
        elseif T <: _LazyArray && eltype(T) === eltype(D) && value isa Expr && !named
            assign!(target, _step_call(_step!(prog, _ConvertStep{D}(), _nonalloc_slot(D)), value))
        elseif T <: Union{Array{<:Base.IEEEFloat},_CellBroadcast{<:Base.IEEEFloat}} &&
                D <: Array{<:Base.IEEEFloat} && eltype(T) !== eltype(D) && ndims(D) > 0
            if T <: _CellBroadcast
                # The broadcast was not stored: its entries are converted where they are computed.
                bc = named && !_nonalloc_wide_type(T.parameters[3]) ? lazy!(value) : nothing
                bc === nothing && (push!(statements, st); continue)
                value = bc
            elseif value isa Expr
                computed = gensym(:declared_value)
                types[computed] = T
                assign!(computed, value)
                value = computed
            end
            entries = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), GlobalRef(Core, nameof(eltype(D))), value)
            assign!(target, _step_call(_step!(prog, _MaterializeStep(), _nonalloc_slot(D)), entries))
        else
            push!(statements, st)
        end
    end
    copy!(body.args, statements)
    body
end

# What a matrix's broadcast would compute again for each column, such as the
# exponential of `(Y .- m) ./ exp.(u)`, gets a step of its own before it. The
# ordinary program stores the same operands where it fills the matrix
# (`_spread_operands`).
function _nonalloc_spread_operands!(prog, types, constants, body)
    definitions = _nonalloc_table_definitions(body)
    here(name) = GlobalRef(@__MODULE__, name)
    kind(x) = _nonalloc_static_type(x, types, definitions, constants, prog.ops)
    stored = Any[]
    # The name of the operand's array, or `nothing` where the cells keep it.
    function store(x)
        T = kind(Expr(:call, here(:_spread_operand), x, QuoteNode(_RwFn(nothing))))
        T isa DataType && T <: Array || return nothing
        name = gensym(:spread)
        push!(stored, Expr(:(=), name, _step_call(_step!(prog, _MaterializeStep(), _nonalloc_slot(T)), x)))
        types[name] = T
        name
    end
    broadcasted(x) = _sweep_broadcasted(x) || Meta.isexpr(x, :call) && first(x.args) == here(:_native_broadcasted)
    function spread(bc)
        T = broadcasted(bc) ? kind(bc) : nothing
        T !== nothing && _spread_matrix(T) || return bc
        args = copy(bc.args)
        operands = fieldtypes(T.parameters[4])
        length(args) == length(operands) + 2 || return bc
        for (i, A) in pairs(operands)
            args[i+2] = _spread_costly(A) && broadcasted(args[i+2]) ?
                something(store(args[i+2]), args[i+2]) : spread(args[i+2])
        end
        division = _spread_division(T.parameters[3])
        if division !== nothing && _spread_column(last(operands))
            part, helper = map(f -> here(nameof(f)), division)
            half = store(Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), part, args[4:end]...))
            half === nothing || (args[2] = helper; push!(args, half))
        end
        Expr(:call, args...)
    end
    statements = Any[]
    for statement in body.args
        if Meta.isexpr(statement, :(=), 2)
            call = statement.args[2]
            j = _nonalloc_step_index(call, length(prog.ops))
            j !== nothing && _unresized(prog.ops[j]) === _MaterializeStep() && length(call.args) == 4 &&
                (call.args[4] = spread(call.args[4]))
        end
        append!(statements, stored)
        empty!(stored)
        push!(statements, statement)
    end
    copy!((body::Expr).args, statements)
    body
end

# A broadcast reading a composed array may reach the step in its native
# spelling. For up to 32 operands _native_broadcasted forwards to Base, and
# _cell_array_materialize keeps the numeric operands the reader checks.
# Inspect it as an ordinary broadcast without changing the emitted calls.
function _nonalloc_header_reader(outer)
    Meta.isexpr(outer, :call, 4) || return outer
    wrapper = outer.args[4]
    Meta.isexpr(wrapper, :call, 2) &&
        first(wrapper.args) == GlobalRef(@__MODULE__, :_cell_array_materialize) || return outer
    bc = wrapper.args[2]
    _lane_broadcasted_call(bc) && length(bc.args) <= 34 || return outer
    plain = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), bc.args[2:end]...)
    Expr(:call, outer.args[1:3]..., plain)
end

# Only straight-line storage is shared between calls. A loop iteration may
# retain its own array results, and its body and nested lexical scopes stay
# intact, except in the body of a loop the loop rule rewrote, whose steps
# refill their buffers on every iteration (`_nonalloc_loop!`): there a header
# over a step's buffer is shared between iterations too. Its value lives as
# long as the buffer it reads, which the rule has already checked. A branch
# reaches such a loop through its arms.
function _nonalloc_headers!(prog, body, owners, types, definitions, constants,
                            counts, declared, facts)
    unsettled = facts.unsettled
    function rewrite(x, reader = nothing, outer = nothing, operand = x)
        if Meta.isexpr(x, :if)
            # The loop rule's choice between a carried step's two buffers.
            arms = _runtime_map(rewrite, x.args[2:end])
            all(splat(===), zip(arms, x.args[2:end])) && return x
            return Expr(:if, x.args[1], arms...)
        end
        Meta.isexpr(x, :call) || return x
        replacement = x
        # The operands of a nested broadcast are read where the whole tree is.
        whole = _sweep_broadcasted(x) && _sweep_broadcasted(reader) ? outer : reader
        for i in 2:length(x.args)
            child = rewrite(x.args[i], x, whole)
            child === x.args[i] && continue
            replacement === x && (replacement = Expr(:call, x.args...))
            replacement.args[i] = child
        end
        call = _nonalloc_row_reshape(prog, replacement, owners, types, unsettled)
        header = _nonalloc_header_call!(prog, call, owners, types, definitions, constants,
                                        reader, outer, operand, facts)
        header === call ? replacement : header
    end
    for (i, st) in pairs(body.args)
        # A branch stands alone, or gives a name its value: `x = if c … else … end`.
        branch = Meta.isexpr(st, :(=), 2) ? st.args[2] : st
        if Meta.isexpr(branch, :if) && !_has_plate_block(branch)
            for arm in branch.args[2:end]
                Meta.isexpr(arm, :block) &&
                    _nonalloc_headers!(prog, arm, copy(owners), types, definitions, constants, counts,
                                       declared, facts)
            end
            branch === st && continue
        elseif Meta.isexpr(st, :for, 2) && Meta.isexpr(st.args[2], :block) &&
                _nonalloc_step_loop(prog, st.args[2])
            _nonalloc_headers!(prog, st.args[2], copy(owners), types, definitions, constants, counts,
                               declared, facts)
            continue
        end
        Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol || continue
        name, rhs = st.args[1]::Symbol, _nonalloc_row_reshape(prog, st.args[2], owners, types, unsettled)
        # A named gather, reshape or vec can also be the operand. Its assignment
        # and the next reader must be its only occurrences in the program.
        reader = outer = nothing
        step = _nonalloc_step_index(rhs, length(prog.ops))
        gather = step !== nothing && _unresized(prog.ops[step]) === _GatherStep() && !haskey(declared, name) &&
            length(rhs.args) == 5 && rhs.args[4] isa Symbol && rhs.args[5] isa Symbol &&
            _symbol_get(types, rhs.args[4], Any) isa Type{<:_CellArray{<:Base.IEEEFloat,1}} &&
            _symbol_get(types, rhs.args[5], Any) === Vector{Int}
        header = counts[name] >= 2 && Meta.isexpr(rhs, :call) &&
                length(rhs.args) >= 2 && rhs.args[2] isa Symbol &&
                _nonalloc_callee(first(rhs.args), prog.ops) isa Union{typeof(vec),typeof(reshape)} &&
                _nonalloc_keeps_declared(prog, declared, name, rhs, owners, types, definitions, constants)
        if gather || header
            outer = _nonalloc_next_call(body.args, i)
            header && (outer = _nonalloc_header_reader(outer))
            if Meta.isexpr(outer, :call, 4) && _sweep_broadcasted(outer.args[4])
                bc = outer.args[4]
                # The same element can occur twice, e.g. x .* x. A read
                # outside this one broadcast still needs the stored array.
                reads = header ? _nonalloc_broadcast_reads(bc, name) :
                    _count_of(a -> a === name, @view bc.args[3:end])
                reads > 0 && counts[name] == 1 + reads && (reader = bc)
            elseif header && counts[name] == 2 && Meta.isexpr(outer, :call) && (last(outer.args) === name &&
                    _nonalloc_callee(first(outer.args), prog.ops) === sum ||
                    _any_of(a -> a === name, outer.args) && (_nonalloc_product_step(prog, outer) ||
                                           _nonalloc_concatenate_step(prog, outer)))
                reader = outer
            end
        end
        # A later product or several statements can read the vector in place.
        # Even a stored header would be rebuilt in the differentiated program.
        if header && reader === nothing && length(rhs.args) == 4 &&
                _nonalloc_callee(first(rhs.args), prog.ops) === reshape
            parent = rhs.args[2]::Symbol
            A = _nonalloc_array_type(prog, parent, owners, types)
            if A isa DataType && A <: Vector{<:Base.IEEEFloat}
                reader, shared = _nonalloc_shared_reader(prog, body.args, i, name, counts[name] - 1,
                                                         eltype(A), types, definitions, constants,
                                                         facts.step_types)
                reader === nothing || (outer = shared)
            end
        end
        # A single arithmetic broadcast can read the checked indices
        # itself. Avoid an intermediate array and its reverse pass.
        if gather && _sweep_broadcasted(reader) &&
                _nonalloc_linear_reader(prog, name, reader, outer, types, definitions, constants;
                                        gather = true)
            st.args[2] = Expr(:call, GlobalRef(@__MODULE__, :_IndexGather), rhs.args[4], rhs.args[5])
            prog.caches[step] = nothing
            continue
        end
        updated = rewrite(rhs, reader, outer, name)
        updated === rhs || (body.args[i] = Expr(:(=), name, updated))
        # An in-place reader is not the declared array, and its one consumer
        # does not need one: keep the declaration's scope without its type.
        if reader !== nothing && haskey(declared, name) && _nonalloc_in_place_reader(updated)
            block, at, _ = declared[name]
            block.args[at] = Expr(:local, name)
        end
        owner = step !== nothing ? step : rhs isa Symbol ? get(owners, rhs, nothing) : nothing
        if owner !== nothing
            _nonalloc_holds_buffer(prog, name, owner) ? (owners[name] = owner) : delete!(owners, name)
        end
    end
end

# Whether a loop's body holds a step the loop rule placed there.
function _nonalloc_step_loop(prog, body)
    found = false
    _nonalloc_map_steps!((j, call) -> (found |= j in prog.loop_steps; call), body,
                         length(prog.ops))
    found
end

"""
    _nonallocating_program(p::Plan; have_types, cache_apply, passes, bound, row_ports) -> (ast, constants, callables, caches, recipes, ordered)

The non-allocating step program of `p`. It is the native program ordinary
`prepare` compiles (`_lower_with_ops` over `_native_lowering_plan(p)`): plate
chains compose, summed plates fold their totals, scans stream into the plates
they feed, plate cells compute the rows they read, and a gathered row sum is
one loop. Its remaining allocation sites are routed to kernel-owned storage:

- each materialized authored plate or scan output, top-level dotted call,
  array slice or gathered row sum (`_GatheredRowSum`) fills a lane slot that
  keeps its buffer across calls (`_nonalloc_lanes`);
- each other top-level operation call takes the step rule
  (`_nonalloc_step!`);
- a plate whose cells return arrays stays one cache step
  (`_nonalloc_nested_plates`).

The tables are the native lowering's, so every inlined `__constants__[i]` and
`__callables__[i]` reference keeps its meaning; decomposition steps and lane
slots are appended to the callables and caches, which share one index.

`bound` holds the HAVE values that are bound data of an enclosing program, for
the cell kernel of a nested plate. `row_ports`, a `Ref`, receives the ports whose
sizes are the lengths of the rows the program reads in place or packs
(`_nonalloc_row_ports`).
"""
function _nonallocating_program(p::Plan; have_types = nothing,
                                cache_apply = nothing, passes = (),
                                bound = Set{ValueId}(),
                                row_ports::Union{Nothing,Base.RefValue{Any}} = nothing)
    lowered = _branch_regions(_native_lowering_plan(p))
    argument_types = have_types === nothing ?
        map(valtype, Tuple(lowered.have)) : have_types
    computed = Dict{ValueId,Any}()
    values = _nonalloc_value_types(lowered, argument_types, computed)
    lowered = _nonalloc_nested_plates(lowered, values, bound)
    recycle = _nonalloc_lanes(lowered, values)
    # Explicit typed locals retain Julia's assignment conversion, including
    # a copy when the authored contract requires one. Inferred matrix types
    # do not turn a lazy reshape/view into a declared Matrix. Declared plate
    # outputs also fix their buffers' element types. The steps read the names and
    # value types of `lowered`, so its cells outline nothing (`outline`), and
    # the step program keys its caches on the operation calls
    # (`_nonalloc_statement!`), so this emitter keeps every recipe's call in
    # the table rather than its inlined source. Tables of work reused across
    # an enclosing plate's cells (`_lower_indexed_invariants`) keep lane slots
    # too (`table_lanes`).
    # The plates inside the cells of plates and inside spliced prepared kernels
    # keep plate lanes (`plate_lanes`), typed from these value types.
    table_lanes = Pair{Symbol,Symbol}[]
    plate_lanes = _PlateLanes(Pair{Symbol,Type}[], values, lowered.graph)
    value_ids = Dict{Symbol,ValueId}()
    ast, constants, callables, recipes = _lower_with_ops(lowered;
                                        exemplar_types = have_types,
                                        value_ids,
                                        declare = false, recycle,
                                        pushdowns = true, outline = false,
                                        plate_element_types = true,
                                        plate_programs = true,
                                        inline_sources = false,
                                        indexed_lanes = table_lanes,
                                        plate_lanes)
    isempty(passes) || (ast = transform(ast, passes...))
    types = Dict{Symbol,Any}(name => values[cid] for (name, cid) in value_ids
                             if haskey(values, cid))
    prog = _StepProgram(Any[callables...], Any[nothing for _ in callables], cache_apply)
    body = Expr(:block)
    # The statement walker is shared across graph sizes; the executable tables
    # below still retain their exact tuple types.
    recipe_list = _append_items!(Recipe[], recipes)
    # The plan's values keep their planned types; the walker types every other
    # local by the statement that assigns it (`_nonalloc_statement!`).
    value_names = Set{Symbol}(keys(types))
    append!(body.args, _nonalloc_statements!(prog, recipe_list, types, ast.args[2].args,
                                             value_names))
    # The same stable forms as `prepare` (`stable_rewrites.jl`). After the step
    # rule, whose decomposition spells out the fused sources `prepare` inlines:
    # the pass reads a composition or a branch's arm only from its expression.
    if _simplify()
        plain = let body = body
            Ref{Any}(() -> _nonalloc_plain_locals(prog, types, constants, body))
        end
        body = _stable_rewrites(Expr(:function, ast.args[1], body),
            (recipes..., prog.ops[length(recipes)+1:end]...); vectorize_cells = true, plain).args[2]
        # A step it removed holds no buffer.
        read = _nonalloc_cache_reads!(Set{Int}(), body)
        for j in eachindex(prog.caches)
            j in read || (prog.caches[j] = nothing)
        end
    end
    # After the rewrites, which can add a reader (a stable complement reads
    # the operand of a buffered `mu = logistic.(eta)`), store shared values
    # and broadcast operands too deep to fuse.
    _nonalloc_store_shared_cells!(prog, types, body)
    _nonalloc_spread_operands!(prog, types, constants, body)
    _nonalloc_convert_declared!(prog, types, constants, body)
    body = _nonalloc_known_checks!(prog, types, constants, body)
    # A value the native lowering never materializes (a summed plate, a scan
    # streamed into its plate, a row computed in a cell) leaves its lane unused.
    mentioned = _nonalloc_mentions!(Set{Symbol}(), body)
    lanes = Any[]
    lane_slots = Dict{ValueId,Int}()
    for (cid, lane) in recycle
        lane in mentioned || continue
        j = _step!(prog, _NonallocLane(), _nonalloc_lane_slot(get(computed, cid, get(values, cid, Any))))
        lane_slots[cid] = j
        push!(lanes, Expr(:(=), lane, Expr(:ref, _CACHES_ARG, j)))
    end
    # A table's slot is typed by the array its allocation returns for the
    # root's static type, as a lane is by its value's type; a root whose type
    # is not inferred keeps a `Ref{Any}`.
    definitions = _nonalloc_all_definitions(body)
    owners = Dict(name => lane_slots[cid] for (name, cid) in value_ids
                  if haskey(lane_slots, cid) && _nonalloc_holds_buffer(prog, name, lane_slots[cid]))
    ports = ast.args[1].args[3:2 + length(lowered.have)]
    declared = _nonalloc_typed_locals(body)
    facts = _nonalloc_header_facts(prog, body, ports)
    counts = _program_symbol_counts(body; declarations = false)
    _nonalloc_headers!(prog, body, owners, types, definitions, constants, counts, declared, facts)
    for (lane, root) in table_lanes
        lane in mentioned || continue
        R = _nonalloc_static_type(root, types, definitions, constants, prog.ops)
        A = R === nothing ? Any : Base.promote_op(_indexed_table, R)
        j = _step!(prog, _NonallocLane(), _nonalloc_lane_slot(A))
        push!(lanes, Expr(:(=), lane, Expr(:ref, _CACHES_ARG, j)))
    end
    # A plate lane's slot is typed by its value's array type, so the program
    # reads it concretely (`_lane_reuse`).
    for (lane, A) in plate_lanes.lanes
        lane in mentioned || continue
        j = _step!(prog, _NonallocPlateLane(), Base.RefValue{Union{Nothing,A}}(nothing))
        push!(lanes, Expr(:(=), lane, Expr(:ref, _CACHES_ARG, j)))
    end
    # In the program that differentiation reads as well: a gradient of the
    # same sums runs one loop too.
    body = _nonalloc_joined_loops!(prog, types, recipe_list, constants, body)
    prepend!(body.args, lanes)
    # Sweep last, so both bodies keep the same linear reads and the
    # original steps occupy the same slots in both tables.
    steps = length(prog.ops)
    expanded = BitSet()
    swept = _nonalloc_sweeps!(prog, types, recipe_list, constants, body, expanded)
    row_ports === nothing || (row_ports[] = _nonalloc_row_ports(prog.row_choices, ports))
    program(stmts) = _extract_plate_programs(Expr(:function,
        Expr(:tuple, _CONSTANTS_ARG, _CALLABLES_ARG, _CACHES_ARG,
             _CACHE_APPLY_ARG, ports...), _nonalloc_broadcast_constants(_vector_steps(stmts, prog.ops))))
    native = program(swept)
    (native, constants, _shared_operands(native, Tuple(prog.ops)), Tuple(prog.caches), recipes,
     swept === body ? nothing : (; ast = program(body), steps, expanded))
end
