# Deep copies of the objects that hold code.
#
# A recipe's authored source and a prepared object's generated program are
# expressions, and an expression may hold a module as a literal value: source
# that interpolates one, such as `Core.GlobalRef(<module>, :name)`, and a
# program that inlines that source calls it as written. `deepcopy` refuses a
# `Module`, so a per-chain deep copy of a prepared kernel failed (snag
# `prepared-query-h-b7bd890a`). A deep copy of these objects copies their
# expression trees and shares the modules in them, as the copy of a source
# operation shares its module (`Base.deepcopy_internal(::_KernelSourceOp, …)`).
# Everything else is copied as `deepcopy` copies it.
_deepcopy_code(@nospecialize(x), stackdict::IdDict) = Base.deepcopy_internal(x, stackdict)
_deepcopy_code(x::Module, ::IdDict) = x
# Code can also hold a kernel, as the callee of a call. It is copied unless
# the table already has an entry for it (`_build_sharing`).
_deepcopy_code(x::KernelSpec, stackdict::IdDict) =
    haskey(stackdict, x) ? stackdict[x]::KernelSpec : Base.deepcopy_internal(x, stackdict)
# A tuple entry by entry. Base compiles its copy once per tuple type, and a
# kernel's tables (operations, buffers, constants) are tuples as wide as the
# model has steps, each of a type of its own. Each entry is copied as this
# function copies it, so an expression or a module in a tuple is treated as one
# outside a tuple: `deepcopy` of such a tuple refuses the module.
Base.@nospecializeinfer function _deepcopy_code(@nospecialize(x::Tuple), stackdict::IdDict)
    entries = Vector{Any}(undef, nfields(x))
    for i in eachindex(entries)
        entries[i] = _deepcopy_code(getfield(x, i), stackdict)
    end
    Tuple(entries)
end
_deepcopy_code(x::QuoteNode, stackdict::IdDict) =
    QuoteNode(_deepcopy_code(x.value, stackdict))
function _deepcopy_code(x::Expr, stackdict::IdDict)
    haskey(stackdict, x) && return stackdict[x]::Expr
    copy = Expr(x.head)
    stackdict[x] = copy
    for arg in x.args
        push!(copy.args, _deepcopy_code(arg, stackdict))
    end
    return copy
end

# An immutable object whose fields are each copied as `_deepcopy_code` copies
# them; every field of these types is defined. `_ntuple`, not Base's `ntuple`:
# for a field count known only at run time Base collects the copies with
# `similar`, which CategoricalArrays extends (construction_iteration.jl).
Base.@nospecializeinfer _deepcopy_code_fields(@nospecialize(x), stackdict::IdDict) =
    _kernel_new_instance(typeof(x)::DataType,
        _ntuple(i -> _deepcopy_code(getfield(x, i), stackdict), nfields(x)))

# The types with authored source (`Recipe.source`) or a generated program
# (an `Expr` field). `test/test_execution_sources.jl` checks that every type of
# this package with an `Expr` field is listed.
for T in (Recipe, PreparedKernel, GraphReplicatedKernel, BorrowedBatchedKernel,
          NonAllocatingKernel, _SweptBody, _BoundTemplate, _NonallocTemplate, _RebindReplicated,
          _RebindBorrowed, _BuildRecipeSource, _PRIndexRun,
          _RebindPrepared, _CellEmitter, _ReactiveGetter, _ReactiveGetterInPlace,
          _ExactSource, _IntoJoined, _StatementLocals)
    # Not specialized on the object: each of these types has a concrete type
    # for every kernel, and the copy only reads fields by number.
    @eval Base.deepcopy_internal(@nospecialize(x::$T), stackdict::IdDict) =
        _deepcopy_code_fields(x, stackdict)
end
