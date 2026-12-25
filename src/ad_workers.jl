"""
    prepare_workers(p::PreparedADKernel, n::Integer)

Prepare `n` independent callers of a scalar [`NonAllocatingKernel`](@ref)
and its reverse `AutoEnzyme` gradient from one [`prepare_ad`](@ref) result.
Each element `w` of the returned vector provides `w.kernel(args...)` and
`ad_value_and_gradient!(w.prepared, g, args...)`. Give each concurrent task
one element and a disjoint destination `g`. A task can migrate between
threads. Finish a call before reusing its worker. Concurrent calls need an
Enzyme build that supports concurrent garbage collection.

Keep `p` idle and bound data unchanged from preparation through this call.
The workers own a snapshot independent of the source. They share fixed
storage proven read-only and copy uncertain storage privately. Treat their
internals as read-only. As for the input kernel, use pure operations without
mutable global state or external side effects. Ordinary `deepcopy` semantics
must isolate any custom captured objects. Runtime inputs are still supplied
by the caller on every call.
"""
function prepare_workers(p::PreparedADKernel{I,K}, n::Integer) where {I,K<:NonAllocatingKernel}
    n > 0 || throw(ArgumentError("prepare_workers needs a positive worker count"))
    _ad_accumulation_supported(p.backend) || throw(ArgumentError(
        "prepare_workers supports ordinary reverse AutoEnzyme gradients"))
    shared, aliases = _worker_snapshot(p)
    map(1:Int(n)) do _
        # One memo per caller. Every reference to a shared array in the
        # kernel, its plan and the differentiated program resolves to the
        # same owned copy. All other state follows the usual deep copy.
        memo = copy(shared)
        for (parent, header) in aliases
            owned = Base.deepcopy_internal(parent, memo)
            memo[header] = reshape(owned, size(header))
        end
        prepared = Base.deepcopy_internal(p, memo)::typeof(p)
        (; kernel = prepared.kernel, prepared)
    end
end

# Dense multiplication and dot products. The LinearAlgebra wrappers pick
# among several BLAS routines at runtime (including symv! inside gemv!).
# Below this boundary a pointer escapes to a foreign call, which the ordinary
# slice proof correctly refuses. Only the inputs are read-only.
# Restrict the contract to built-in storage and scalar types: conversion of a
# user-defined operand could itself mutate a different operand.
function _worker_blas_read(@nospecialize(sig), position)
    sig isa DataType && isconcretetype(sig) || return false
    ts = sig.parameters
    f = first(ts)
    if f === typeof(BLAS.gemv!)
        length(ts) == 7 && position in (4, 5) || return false
    elseif f === typeof(BLAS.gemm!)
        length(ts) == 8 && position in (5, 6) || return false
    elseif isdefined(LinearAlgebra, :gemv!) && f === typeof(LinearAlgebra.gemv!)
        length(ts) in (5, 6, 7) && position in (4, 5) || return false
    elseif (isdefined(LinearAlgebra, :gemm_wrapper!) && f === typeof(LinearAlgebra.gemm_wrapper!)) ||
           (isdefined(LinearAlgebra, :_generic_matmatmul!) && f === typeof(LinearAlgebra._generic_matmatmul!))
        # The generic fallback copies A and B into local tiles and writes C.
        length(ts) in (6, 7) && position in (5, 6) || return false
    elseif f === typeof(mul!)
        length(ts) in (4, 6) && position in (3, 4) || return false
    elseif f === typeof(dot) || f === typeof(*)
        length(ts) == 3 && position in (2, 3) || return false
    else
        return false
    end
    for t in ts[2:end]
        t <: Union{Char,Bool,LinearAlgebra.BlasFloat,Array{<:LinearAlgebra.BlasFloat}} &&
            continue
        isdefined(LinearAlgebra, :MulAddMul) && t <: LinearAlgebra.MulAddMul &&
            all(s -> s <: Union{Bool,LinearAlgebra.BlasFloat}, fieldtypes(t)) || return false
    end
    method = Base._which(sig)
    method !== nothing && method.method.module in (LinearAlgebra, BLAS)
end

# Whether a new result is an array of the caller (`_keeps_result`). For dense arrays of
# numbers, and for transposes and views of them, this compares addresses, which the
# ordinary proof refuses to follow.
function _worker_result_read(@nospecialize(sig), position)
    sig isa DataType && isconcretetype(sig) && first(sig.parameters) === typeof(_keeps_result) ||
        return false
    plain(T) = _readonly_holds_no_reference(T) ||
        isconcretetype(T) && (T <: Array ? _readonly_holds_no_reference(eltype(T)) :
            T <: Union{Adjoint,Transpose,SubArray,Base.ReshapedArray} && all(plain, fieldtypes(T)))
    _, _, result, args = sig.parameters
    position in (3, 4) && plain(result) && args <: Tuple && all(plain, fieldtypes(args))
end

# Collect storage by identity, not by position in a table. In particular a
# view and its indices can have different owners. Look through closures and
# through private state too: write access via *any* path wins over a proof
# about a different path. Do not iterate a user container or run a getter.
function _worker_arrays!(arrays, @nospecialize(x), seen=Base.IdSet{Any}())
    x isa Union{Type,Symbol,Module,GlobalRef,Method,Core.MethodInstance,String,
                RuntimeGeneratedFunctions.RuntimeGeneratedFunction} && return
    T = typeof(x)
    if x isa Union{Ptr,Core.LLVMPtr,Task,IO,Channel,WeakRef}
        throw(ArgumentError("prepare_workers cannot isolate a captured $T"))
    end
    _readonly_holds_no_reference(T) && return
    if ismutable(x)
        x in seen && return
        push!(seen, x)
    end
    if x isa _ElementStorage
        push!(arrays, x)
        _readonly_holds_no_reference(eltype(x)) && return
        for i in eachindex(x)
            isassigned(x, i) && _worker_arrays!(arrays, x[i], seen)
        end
    else
        for i in 1:nfields(x)
            isdefined(x, i) && _worker_arrays!(arrays, getfield(x, i), seen)
        end
    end
    nothing
end

# A freshly constructed wrapper or derived reference can carry any of
# these operands. Unlike a constant field we do not know its value.
struct _WorkerDerived
    sources::Vector{Any}
end

# A recursive call can see a provisional verdict for an unfinished frame.
# Share only a completed root verdict across independent operands.
function _worker_operand!(memo, @nospecialize(sig), position)
    get!(memo.verdicts, (sig, position)) do
        _reads_only!(_ReadOnlyMemo(worker=true), sig, position)
    end
end

# The optimized bodies take the kernel and the packed contexts as aggregates.
# Follow constant field selections to the actual operands, so a write into a
# different field (in particular the adjacent cache tuple) does not taint the
# entire table. For each other use ask the same typed proof used for slices.
# An escaping value stays private. At a call prove reads separately for
# each input: a write to the destination says nothing about either factor.
function _worker_private_uses!(private, memo, @nospecialize(sig), roots)
    typed = Base.code_typed_by_type(sig; optimize=true)
    length(typed) == 1 || return false
    code = first(only(typed))
    code isa Core.CodeInfo || return false
    seen = Base.IdSet{Any}()
    for (i, stmt) in enumerate(code.code)
        # A callee can throw an operand into this frame. Its catch block
        # can then write through the exception without using an SSA alias.
        if Meta.isexpr(stmt, :enter) ||
           (isdefined(Core, :EnterNode) && stmt isa getglobal(Core, :EnterNode))
            return false
        end
        if stmt isa Expr && stmt.head === :call && length(stmt.args) in (3, 4) &&
           _readonly_callee(stmt.args[1]) === Core.getfield
            base, index = stmt.args[2], _readonly_callee(stmt.args[3])
            if haskey(roots, base) && index isa Union{Int,Symbol}
                parent = roots[base]
                if !(parent isa Union{Array,_WorkerDerived}) && isdefined(parent, index) &&
                   (!ismutable(parent) || isconst(typeof(parent), index))
                    child = getfield(parent, index)
                    _readonly_holds_no_reference(typeof(child)) ||
                        (roots[Core.SSAValue(i)] = child)
                    continue
                end
            end
        end
        if stmt isa Core.ReturnNode
            isdefined(stmt, :val) && haskey(roots, stmt.val) &&
                _worker_arrays!(private, roots[stmt.val], seen)
        elseif stmt isa Expr && stmt.head === :invoke
            mi = _readonly_method_instance(stmt.args[1])
            derived = Any[]
            for j in 2:length(stmt.args)
                arg = stmt.args[j]
                haskey(roots, arg) || continue
                verdict = _worker_operand!(memo, mi.specTypes, j - 1)
                verdict === :refuse && _worker_arrays!(private, roots[arg], seen)
                verdict === :returns && push!(derived, roots[arg])
            end
            isempty(derived) || (roots[Core.SSAValue(i)] = _WorkerDerived(derived))
        elseif stmt isa Expr
            uses = filter(arg -> haskey(roots, arg), stmt.args)
            isempty(uses) && continue
            verdict = _reads_only_statement!(memo, code, i, stmt, keys(roots))
            if verdict === :derived
                roots[Core.SSAValue(i)] = _WorkerDerived(Any[roots[arg] for arg in uses])
            elseif verdict === :refuse
                for arg in uses
                    _worker_arrays!(private, roots[arg], seen)
                end
            end
        elseif stmt isa Union{Core.PiNode,Core.UpsilonNode}
            isdefined(stmt, :val) && haskey(roots, stmt.val) &&
                _worker_arrays!(private, roots[stmt.val], seen)
        elseif haskey(roots, stmt)
            roots[Core.SSAValue(i)] = roots[stmt]
        end
    end
    # A loop can carry a value defined after its phi node.
    for stmt in code.code
        stmt isa Union{Core.PhiNode,Core.PhiCNode} || continue
        for j in eachindex(stmt.values)
            isassigned(stmt.values, j) || continue
            value = stmt.values[j]
            haskey(roots, value) && _worker_arrays!(private, roots[value], seen)
        end
    end
    true
end

# Infer the arguments of the exact call the backend differentiates. Do not
# evaluate the user program, retain the original point or replay preparation.
function _worker_ad_arguments(p::PreparedADOperator{I}, args) where {I}
    point, contexts = _ad_arguments(Val(I), (args..., p.external_values...))
    (point, map(DifferentiationInterface.unwrap, contexts)...)
end

function _worker_reads!(private, p::PreparedADKernel{I}, k::NonAllocatingKernel{
        F,K,O,C,A,IN,OUT,S}) where {I,F,K,O,C,A,IN,OUT,S}
    # Without a fixed call signature a later call can select another method.
    S === Nothing && return false
    p.call isa _ADNonAllocatingKernelCall && p.resolver === tuple || return false
    memo = _ReadOnlyMemo(worker=true)
    n = fieldcount(S)
    for kernel in (k, _ad_na_ordered(k))
        sig = Tuple{typeof(_nonallocating_call),typeof(kernel),S,Val{n}}
        roots = Dict{Any,Any}(Core.Argument(2) => kernel)
        _worker_private_uses!(private, memo, sig, roots) || return false
        kernel.f isa _SweptBody || break
    end
    args = Core.Compiler.return_type(_worker_ad_arguments, Tuple{typeof(p),S})
    isconcretetype(args) && args <: Tuple || return false
    sig = Tuple{typeof(p.call),args.parameters...}
    # The active argument and the leading inactive arguments are live inputs.
    # Only the trailing pack and caches belong to the operator. Contexts are
    # the vararg tuple (argument 3) of _ADNonAllocatingKernelCall.
    count = n - length(_ad_selector_indices(I))
    operands = map(p.external_values) do x
        x isa DifferentiationInterface.Context ? DifferentiationInterface.unwrap(x) : x
    end
    contexts = (ntuple(_ -> nothing, count)..., operands...)
    roots = Dict{Any,Any}(Core.Argument(1) => p.call, Core.Argument(3) => contexts)
    _worker_private_uses!(private, memo, sig, roots)
end

# Two dense Array headers can point at one allocation (reshape on Julia
# 1.10). deepcopy alone splits that alias. Group equal regions, and seed
# private header aliases in each worker as well. A partial overlap between
# dense headers has no common Julia parent to reconstruct, unlike a view.
function _worker_buffers(fixed, private, proven)
    arrays = Any[a for a in union(fixed, private)
                 if _readonly_holds_no_reference(eltype(a)) && !isempty(a)]
    shared = IdDict()
    aliases = Pair{Any,Any}[]
    GC.@preserve arrays begin
        sort!(arrays; by = a -> UInt(pointer(a)))
        i = 1
        while i <= length(arrays)
            a = arrays[i]
            share = proven && !(a in private)
            j = i + 1
            while j <= length(arrays) && _contiguous_storage_overlaps(a, arrays[j])
                b = arrays[j]
                # Only an `Array` can be a second header of the same storage.
                a isa Array && b isa Array &&
                    pointer(a) == pointer(b) && length(a) == length(b) &&
                    eltype(a) === eltype(b) || throw(ArgumentError(
                        "prepare_workers cannot isolate overlapping dense headers. " *
                        "Use views of one parent array to preserve the overlap."))
                share &= !(b in private)
                j += 1
            end
            if share
                shared[a] = copy(a)
                for k in i+1:j-1
                    b = arrays[k]
                    shared[b] = reshape(shared[a], size(b))
                end
            else
                for k in i+1:j-1
                    push!(aliases, a => arrays[k])
                end
            end
            i = j
        end
    end
    shared, aliases
end

_worker_backend_state(prep) = prep
_worker_backend_state(prep::_ADRenewing) =
    (prep.preparation, prep.original, prep.snapshot,
     prep.primal === nothing ? nothing : prep.primal.caches)

function _worker_snapshot(p::PreparedADKernel)
    k = p.kernel
    fixed = Base.IdSet{Any}()
    private = Base.IdSet{Any}()
    _worker_arrays!(fixed, (k.constants, k.callables, p.call, _ad_hidden_operands(p)))
    _worker_arrays!(private, (k.caches, k.cache_apply, p.resolver, p.storage,
                              p.backend, _ad_owned_storage(p),
                              _worker_backend_state(p.preparation)))
    _worker_buffers(fixed, private, !isempty(fixed) && _worker_reads!(private, p, k))
end
