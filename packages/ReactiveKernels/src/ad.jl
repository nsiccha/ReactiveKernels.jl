"""
    PreparedADOperator{I,K,R,F,B,P,E,O,S}

One prepared DifferentiationInterface operator over a ReactiveKernels
boundary. The parameter `O` names the operator: `:gradient`
([`PreparedADKernel`](@ref)),
`:pullback` ([`PreparedADPullback`](@ref)), `:pushforward`
([`PreparedADPushforward`](@ref)), `:hvp` ([`PreparedADHVP`](@ref)) or
`:third` ([`PreparedADThird`](@ref)). Every
operator shares the same boundary: one selected HAVE port or ordered tuple of
ports is active, every other selected HAVE is rebound on each call as a
`DifferentiationInterface.Constant` context, and the differentiated callable
is the exact primal kernel body. Only the DifferentiationInterface preparation
stored in the object differs.

The stored preparation is mutable and not thread-safe. Prepare one object per
concurrent caller.
"""
struct PreparedADOperator{I,K,R,F,B,P,E,O,S}
    kernel::K
    resolver::R
    call::F
    backend::B
    preparation::P
    external_values::E
    storage::S
end

"""
    PreparedADKernel

A prepared DifferentiationInterface gradient for a ReactiveKernels scalar
objective. Construct one with [`prepare_ad`](@ref), naming one selected HAVE
port or an ordered tuple of ports that remain active; every other selected
HAVE port is supplied to DifferentiationInterface as a
`DifferentiationInterface.Constant` context. A tuple selector is differentiated
as one structured point, so one reverse pass returns a tuple of gradients in
the selector's order.

The stored differentiation preparation is mutable and not thread-safe. Prepare
one `PreparedADKernel` per concurrent caller.
"""
const PreparedADKernel{I,K,R,F,B,P,E} = PreparedADOperator{I,K,R,F,B,P,E,:gradient}

"""
    PreparedADPullback

A prepared DifferentiationInterface reverse pullback for one selected
ReactiveKernels WANT port or several. Construct one with
[`prepare_ad_pullback`](@ref), providing an output cotangent exemplar (one per
port for several). Calls may then evaluate vector-Jacobian products with
[`ad_pullback`](@ref) or [`ad_value_and_pullback`](@ref).

Like [`PreparedADKernel`](@ref), the stored differentiation preparation is
mutable and not thread-safe. Prepare one object per concurrent caller.
"""
const PreparedADPullback{I,K,R,F,B,P,E} = PreparedADOperator{I,K,R,F,B,P,E,:pullback}

"""
    PreparedADPushforward

A prepared DifferentiationInterface pushforward (Jacobian-vector product) for
one selected ReactiveKernels WANT port, which may be non-scalar, or several.
Construct one with [`prepare_ad_pushforward`](@ref), providing a tuple of
input tangent exemplars. Calls evaluate one Jacobian-vector product per tangent
with [`ad_pushforward`](@ref) or [`ad_value_and_pushforward`](@ref).

Like [`PreparedADKernel`](@ref), the stored differentiation preparation is
mutable and not thread-safe. Prepare one object per concurrent caller.
"""
const PreparedADPushforward{I,K,R,F,B,P,E} =
    PreparedADOperator{I,K,R,F,B,P,E,:pushforward}

"""
    PreparedADHVP

A prepared DifferentiationInterface Hessian-vector product for one explicit
scalar ReactiveKernels WANT port. Construct one with
[`prepare_ad_hvp`](@ref), providing a tuple of input tangent exemplars. Calls
evaluate one Hessian-vector product per tangent with [`ad_hvp`](@ref),
[`ad_hvp!`](@ref) or [`ad_gradient_and_hvp`](@ref).

Like [`PreparedADKernel`](@ref), the stored differentiation preparation is
mutable and not thread-safe. Prepare one object per concurrent caller.
"""
const PreparedADHVP{I,K,R,F,B,P,E} = PreparedADOperator{I,K,R,F,B,P,E,:hvp}

"""
    PreparedADThird

A prepared third-order directional derivative of one explicit scalar
ReactiveKernels WANT port: for each input tangent `v`, the gradient of the
Hessian quadratic form, `∇(vᵀ H v)`, i.e. the contraction `D³f[v, v, ·]`.
Construct one with [`prepare_ad_third`](@ref), providing a tuple of input
tangent exemplars. Calls evaluate one such vector per tangent with
[`ad_third`](@ref), [`ad_third!`](@ref) or
[`ad_gradient_hvp_and_third`](@ref).

Like [`PreparedADKernel`](@ref), the stored differentiation preparation is
mutable and not thread-safe. Prepare one object per concurrent caller.
"""
const PreparedADThird{I,K,R,F,B,P,E} = PreparedADOperator{I,K,R,F,B,P,E,:third}

# Low-level prepared kernels AD accepts: the allocating dataflow kernel and
# the non-allocating step-program kernel. Both expose the same positional
# HAVE boundary, single-WANT outputs, and plan graph; only the differentiated
# call construction differs (see `_ad_kernel_call`).
const _ADKernel = Union{PreparedKernel,NonAllocatingKernel}

# DifferentiationInterface differentiates its first argument and requires every
# later argument to be a Context. RK kernels retain authored HAVE order, so this
# callable restores that order before entering the generated kernel. The active
# index is a type parameter and the generated call performs no Symbol lookup or
# runtime permutation.
struct _ADKernelCall{I,K}
    kernel::K
end

# Plated and embedding PreparedKernels carry their generated native body in an
# `_ArrayFunction`. AD differentiates that exact native callable and its live
# operations. No AD-specific kernel or AST is generated.
#
# The two tables are held behind one reference. An operation that carries
# data (a law's derivative rule, a branch with its arm graphs) makes them a
# by-value aggregate of a kilobyte or more, which the backend's compiled
# derivative receives with every call: a gradient of one cell then costs tens
# of nanoseconds more than its arithmetic. `call.constants` and
# `call.callables` read through the reference.
mutable struct _ADNativeTables{C,O}
    const constants::C
    const callables::O
end
struct _ADNativeKernelCall{I,F,C,O}
    native::F
    tables::_ADNativeTables{C,O}
    _ADNativeKernelCall{I,F,C,O}(native, constants, callables) where {I,F,C,O} =
        new{I,F,C,O}(native, _ADNativeTables{C,O}(constants, callables))
end
@inline function Base.getproperty(call::_ADNativeKernelCall, name::Symbol)
    name === :constants && return getfield(getfield(call, :tables), :constants)
    name === :callables && return getfield(getfield(call, :tables), :callables)
    getfield(call, name)
end
Base.propertynames(::_ADNativeKernelCall) = (:native, :constants, :callables)
# As `_kernel_new_instance`: no constructor is compiled for the tables' types.
Base.@nospecializeinfer function _ad_native_kernel_call(::Val{I}, @nospecialize(native),
        @nospecialize(constants), @nospecialize(callables)) where {I}
    C, O = typeof(constants), typeof(callables)
    tables = _kernel_new_instance(_ADNativeTables{C,O}, (constants, callables))
    _kernel_new_instance(_ADNativeKernelCall{I,typeof(native),C,O}, (native, tables))
end

# The differentiated call for a `NonAllocatingKernel`: the elided unbound step
# program (`_ad_na_program`) with the operation table and cache driver held
# constant. HAVE-free elided steps are folded to appended constants, so the
# gradient never recomputes bound-data-only work. The owned AD
# caches arrive as the trailing `Cache` context, so the backend shadows them
# itself; the kernel's borrowed primal caches are never exposed to
# differentiation. When the constants table holds bound or folded values
# (`H`), `f` is the packed externalized program
# (`_externalize_bound_array_call`), the tables are `nothing`, and those
# values arrive as one hidden `Constant` pack just before the caches, exactly
# as the dataflow call receives its bound operands.
struct _ADNonAllocatingKernelCall{I,H,F,C,O,A}
    f::F
    constants::C
    callables::O
    cache_apply::A
end

_ad_selector_indices(index::Int) = (index,)
_ad_selector_indices(indices::Tuple) = indices

# DifferentiationInterface's Enzyme extension cannot annotate a structured
# point that mixes duplicated storage (arrays) and active immutable values.
# Represent an immutable leaf as mutable `Ref` storage so the whole tuple is
# duplicated, then unwrap it at the RK callable boundary and restore its
# cotangent before returning to the caller. Immutable leaves are scalars and
# isbits arrays, such as a StaticArrays `SVector`, at the top level or as a
# field of a tuple or NamedTuple port. Left immutable, an accumulating reverse
# pass could neither zero nor add into their shadows (snags
# rkppl-zero-cell-a7c54028, rkppl-zero-cell-0a0880ea).
_ad_ref_leaf(::Type{T}) where {T} = T <: Number || (T <: AbstractArray && isbitstype(T))
_ad_active_point_component(value::Union{Tuple,NamedTuple}) =
    map(_ad_active_point_component, value)
_ad_active_point_component(value::T) where {T} = _ad_ref_leaf(T) ? Ref(value) : value

# Leaf normalization storage belongs to one prepared gradient, just like its
# backend preparation. Rebind every immutable leaf before evaluating; mutable
# arrays remain caller-owned inputs. Unsupported or changed component types
# keep the ordinary normalization path.
_ad_scalar_point_storage(x::Base.RefValue{T}) where {T} = _ad_ref_leaf(T) ? Ref(x[]) : nothing
_ad_scalar_point_storage(x::Union{Tuple,NamedTuple}) = map(_ad_scalar_point_storage, x)
_ad_scalar_point_storage(x) = nothing
@inline function _ad_stored_point_component(slot::Base.RefValue{T}, x::T) where {T}
    slot[] = x
    slot
end
@inline _ad_stored_point_component(slot::Tuple, x::Tuple) =
    length(slot) == length(x) ? map(_ad_stored_point_component, slot, x) :
                              _ad_active_point_component(x)
@inline _ad_stored_point_component(slot::NamedTuple{K}, x::NamedTuple{K}) where {K} =
    map(_ad_stored_point_component, slot, x)
@inline _ad_stored_point_component(slot, x) = _ad_active_point_component(x)

# The callers establish contiguous storage. Compare occupied byte ranges,
# including distinct headers that wrap overlapping storage.
# Subtract the smaller address so an end-address addition cannot overflow.
@inline function _contiguous_storage_overlaps(a, b)
    isempty(a) && return false
    isempty(b) && return false
    GC.@preserve a b begin
        pa, pb = UInt(pointer(a)), UInt(pointer(b))
        pa <= pb ? pb - pa < sizeof(a) : pa - pb < sizeof(b)
    end
end

_ad_gradient_buffer_storage(backend, point, contexts) = nothing
_ad_prepared_storage(op, backend, point, contexts) = nothing
_ad_prepared_storage(::Val{:pullback}, backend, point, contexts) = Dict{UInt,Nothing}()
_ad_prepared_storage(::Val{:gradient}, backend, point::Tuple, contexts) =
    (; point = _ad_scalar_point_storage(point),
       buffers = _ad_gradient_buffer_storage(backend, point, contexts))
_ad_active_value(value::Base.RefValue) = value[]
_ad_active_value(value::Union{Tuple,NamedTuple}) = map(_ad_active_value, value)
_ad_active_value(value) = value

_ad_restore_cotangent(::Base.RefValue, cotangent::Base.RefValue) = cotangent[]
function _ad_restore_cotangent(point::Tuple, cotangent::Tuple)
    map(_ad_restore_cotangent, point, cotangent)
end
function _ad_restore_cotangent(point::NamedTuple{N}, cotangent::NamedTuple{N}) where {N}
    map(_ad_restore_cotangent, point, cotangent)
end
_ad_restore_cotangent(point, cotangent) = cotangent

@generated function (call::_ADNativeKernelCall{I,F})(
        active, contexts::Vararg{Any,N}) where {I,F,N}
    indices = _ad_selector_indices(I)
    input_count = N + length(indices)
    all(index -> 1 <= index <= input_count, indices) || return :(throw(
        ArgumentError("invalid active input selector $I for an RK AD call " *
                      "with $input_count inputs")))
    positional = Any[]
    context_index = 1
    for input_index in 1:input_count
        active_position = findfirst(==(input_index), indices)
        if active_position !== nothing
            push!(positional, I isa Int ? :active :
                  :(_ad_active_value(getfield(active, $active_position))))
        else
            push!(positional, :(getfield(contexts, $context_index)))
            context_index += 1
        end
    end
    # Pass the original operands directly to the existing generated model body,
    # as externalized bound arrays do, without a warm wrapper's image-build
    # dispatch (`_differentiated_body_call_expr`).
    # Return the Expr explicitly to keep the program frame on Julia 1.14.
    return _differentiated_body_call_expr(F, :(getfield(call, :native)),
        Any[:(getfield(getfield(call, :tables), :constants)),
            :(getfield(getfield(call, :tables), :callables)), positional...])
end

function _ad_operation_slots!(used, node)
    node === _CALLABLES_ARG && return false
    node isa Expr || return true
    slot = _callable_slot(node)
    if slot !== nothing
        push!(used, slot)
        return true
    end
    all(child -> _ad_operation_slots!(used, child), node.args)
end

function _ad_native_callables(kernel::PreparedKernel)
    ops = kernel.callables
    any(op -> op isa Union{_AuthoredScanOp,_AuthoredPlateOp}, ops) || return ops
    native = kernel.f.native
    _native_generated_function(native) isa
        RuntimeGeneratedFunctions.RuntimeGeneratedFunction || return ops
    # Inspect the compiled callable's cached source, not the separately mutable
    # display AST exposed by code_expr(kernel).
    ast = _program_expression(native)
    used = Set{Int}()
    _ad_operation_slots!(used, ast.args[2]) || return ops
    # Native plate/scan bodies are inlined, but the callables table also holds
    # their complete prepared kernels. Keeping unused graph metadata beside the
    # bound arrays defeats Enzyme's readonly analysis. Keep every live entry
    # and the original positional ABI; remove only unused plate/scan metadata
    # from this internal native call. A transform that accesses the table
    # dynamically conservatively retains the whole table.
    _ntuple(length(ops)) do index
        op = ops[index]
        op isa Union{_AuthoredScanOp,_AuthoredPlateOp} && !(index in used) ? nothing : op
    end
end

# The kernel ordinary AD differentiates. A body whose plate loops run as plate
# programs (`_PlateProgram`, codegen.jl) is differentiated with those loops
# inline, as it was lowered. Differentiated as functions of their own, through
# `_PlateCall`'s positional operands, the programs' loops vectorized in the
# gradient too (two to eight Normal likelihoods over 2000 rows each: 28–33%
# faster per gradient), but every program call cost native Reverse a fixed
# amount: an RKPPL censored response over 10 rows, all censored, went 426 →
# 544 ns per gradient (snag `sampler-type-dif-ea945700`).
Base.@nospecializeinfer function _ad_inline_plate_programs(
        @nospecialize(kernel::PreparedKernel); active = ())
    ast = kernel.ast
    # A gradient that writes an adjoint per coordinate of a batched traversal
    # takes that traversal with its terminal branch decided, which saves the
    # reverse work for the unselected arm. A gradient in shared inputs alone
    # retains the traversal as written.
    kernel.f isa _ArrayFunction && (ast = _batched_decide_shared_branch(ast, active))
    _has_plate_programs(ast) && (ast = _inline_plate_programs(ast))
    ast === kernel.ast && return kernel
    native = _compile_as_written(ast)
    f = kernel.f isa _ArrayFunction ? _with_native(kernel.f, native) : native
    _executed_prepared_kernel(f, kernel.constants, kernel.callables, kernel.inputs,
        kernel.outputs, kernel.plan, ast, kernel.lowered_recipes,
        _exact_signature(kernel), kernel.rebinding, kernel.simplify)
end

# The operation table a gradient call carries: `callables`, each lazy branch
# without its arm graphs (`then_spec`, `else_spec`). Only lowering reads those,
# from the kernel's own table, which keeps them. A reverse backend may look at
# all memory its constant operands reach before each call: Enzyme compares it
# with the memory the call writes. One branch outside the plates, such as the
# support check of a scale's prior, then made every gradient visit the recipes,
# values and tables of both graphs: 72,000 of the 246,000 instructions of a
# Poisson model with 4,480 rows. The graphs are untyped fields, so the table
# keeps its type.
Base.@nospecializeinfer function _without_arm_graphs(@nospecialize(branch::_KernelBranch))
    then_arm = _without_arm_graphs(getfield(branch, :then_arm))
    else_arm = _without_arm_graphs(getfield(branch, :else_arm))
    _kernel_new_instance(typeof(branch), (getfield(branch, :call), getfield(branch, :condition),
                                          then_arm, else_arm, nothing, nothing))
end
Base.@nospecializeinfer _without_arm_graphs(@nospecialize(op)) = op
Base.@nospecializeinfer function _ad_call_table(@nospecialize(callables::Tuple))
    _any_of(op -> op isa _KernelBranch, callables) || return callables
    entries = Vector{Any}(undef, nfields(callables))
    for i in eachindex(entries)
        entries[i] = _without_arm_graphs(getfield(callables, i))
    end
    Tuple(entries)
end

# Building the adapter is preparation work. Inferring it for a program's
# complete constant/callable tables compiles another large native method
# before the backend ever sees the differentiated call.
Base.@nospecializeinfer function _ad_kernel_call(
        @nospecialize(kernel::PreparedKernel), @nospecialize(args::Tuple),
        ::Val{I}, splitting = nothing) where {I}
    kernel = _ad_inline_plate_programs(kernel, I)
    if kernel.f isa _ArrayFunction
        callables = _ad_call_table(_ad_native_callables(kernel))
        constants = kernel.constants
        # Bound views cross this Enzyme boundary as owning copies: a
        # `SubArray`-typed `Constant` operand defeats static activity
        # analysis, while identical owning contents differentiate cleanly.
        # Bound numeric fields likewise cross as inactive operands, so
        # reconstructing their table does not appear to mutate the callable.
        externalized, values = _externalize_bound_array_call(
            kernel.f.native, constants, callables; materialize_view_copies = true,
            externalize_scalars = true)
        if isempty(values)
            return _ad_native_kernel_call(Val(I), kernel.f.native, constants, callables), ()
        end
        packed, pack = _pack_hidden_operands(
            externalized, values, kernel.lowered_recipes, constants)
        return _kernel_new_instance(_ADKernelCall{I,typeof(packed)}, (packed,)), pack
    end
    callables = _ad_call_table(kernel.callables)
    externalized, values = _externalize_bound_array_call(
        kernel.f, kernel.constants, callables; materialize_view_copies = true,
        externalize_scalars = true)
    if externalized === nothing
        # As for plated bodies above, differentiation needs only the executable
        # and its operands. Repacking the whole PreparedKernel also stores its
        # mutable graph/Expr metadata beside active arguments, which defeats
        # ordinary Enzyme activity analysis through a nested prepared callback.
        return _ad_native_kernel_call(Val(I), kernel.f, kernel.constants, callables), values
    end
    isempty(values) &&
        return _kernel_new_instance(_ADKernelCall{I,typeof(externalized)}, (externalized,)), values
    packed, pack = _pack_hidden_operands(
        externalized, values, kernel.lowered_recipes, kernel.constants)
    _kernel_new_instance(_ADKernelCall{I,typeof(packed)}, (packed,)), pack
end

# Every hidden bound operand used to cross the backend as its own `Constant`
# context, so the differentiated call's arity grew with the model's bound
# arrays and scalars. Past Julia's 32-element tuple-splat limit that call stops
# inferring: Enzyme's reverse `autodiff` appends its return seed and re-splats
# 33 annotations at 32 arguments, and DifferentiationInterface's Enzyme
# extension maps over its contexts with Base's unspecialized `map` from 32
# contexts, so every call dispatches dynamically and boxes each annotation
# (snag `rk-ref-indexed-p-5d0a952e`: one more bound operand, a plate's
# `eachindex` domain, cost a BRM reader 13 KB per gradient). The backend now
# receives all of them as one `Constant` named tuple, keyed by the bound value
# each operand comes from, so the arity no longer depends on the model. The
# packed call reads each operand back by a literal field and passes the exact
# original operands to the unchanged externalized call: the generated model
# body and its hidden-operand ABI are untouched. (Homogeneous `Vector{T}`
# packs per type were tried first: a ragged operand loaded from such a heap
# vector inside the inlined body failed native Reverse with "Illegal cached
# pointer"; read from the immutable named tuple it differentiates cleanly.)
#
# The packed call holds the externalized call behind one reference
# (`_ADReference`), so the callable the backend receives is one pointer wide.
# A reverse backend's call paid for every byte the callable held inline, which
# is the operation table and the constants that stay in it. An endpoint called
# in place inside a lazy arm is a prepared child of 208 bytes wherever it is
# held, so a model whose density keeps a formula of its own for one arm
# carried 1072 bytes where its one-arm twin carried 16, and its gradient took
# 157 ns against 143 although the arm never ran; behind the reference both
# take 140 to 143. The reference's field is constant: what the body reads
# through it is as fixed as a field of the immutable call was. The operand
# pack still crosses by value, each operand a value of the call as before.
mutable struct _ADReference{T}
    const value::T
end

struct _PackedOperandCall{K}
    call::_ADReference{K}
end

Base.@nospecializeinfer function _pack_hidden_operands(
        @nospecialize(call), @nospecialize(values::Tuple),
        @nospecialize(recipes), @nospecialize(constants))
    _pack_named_hidden_operands(call, values,
                                _hidden_operand_names(recipes, constants, call), constants)
end

Base.@nospecializeinfer function _pack_named_hidden_operands(
        @nospecialize(call), @nospecialize(values::Tuple), slot_names::Tuple,
        @nospecialize(constants))
    names = _hidden_operand_leaf_names(call, slot_names, constants)
    length(names) == length(values) || throw(ArgumentError(
        "internal: $(length(values)) hidden operand(s) but $(length(names)) " *
        "name(s) derived from the bound slots"))
    packed = _kernel_new_instance(_PackedOperandCall{typeof(call)},
        (_kernel_new_instance(_ADReference{typeof(call)}, (call,)),))
    operands = _kernel_new_instance(NamedTuple{names,typeof(values)}, values)
    packed, (operands,)
end

# Each operand is named after the bound value it comes from (the output of its
# `_BoundConstant` recipe: a bound port, a cached `bound_plate_<name>`, a
# folded intermediate), with the field path appended for a leaf of a structured
# bound value. The leaf order mirrors `_bound_operand_leaves`.
# `recipes` is the kernel's flattened `lowered_recipes`, which matches its
# constants table one to one, nested plate and scan bodies included (the
# plan's own recipes cover only the top level).
function _hidden_operand_names(
        recipes, constants, ::_ExternalizedBoundArrayCall{F,C,O,P}) where {F,C,O,P}
    length(recipes) == length(constants) || throw(ArgumentError(
        "internal: $(length(constants)) constants table entries but " *
        "$(length(recipes)) lowered recipes"))
    map(P) do slot
        recipe = recipes[slot]
        recipe.op isa _BoundConstant && return only(recipe.outputs).name
        # A source's captured values sit at its recipe's position
        # (`_lowering_tables`); their array leaves cross as operands too.
        entry = recipe.op isa _KernelSourceOp ? getfield(recipe.op, :f) : recipe.op
        _source_constant(entry) === nothing &&
            throw(ArgumentError("internal: constants table entry $slot is neither " *
                                "the bound constant nor the captures of lowered recipe $slot"))
        Symbol(first(recipe.outputs).name, "#captures")
    end
end

_externalized_slots(::_ExternalizedBoundArrayCall{F,C,O,P}) where {F,C,O,P} = P

# One name per hidden operand from one name per externalized position.
function _hidden_operand_leaf_names(
        ::_ExternalizedBoundArrayCall{F,C,O,P,H}, slot_names::Tuple,
        constants) where {F,C,O,P,H}
    length(slot_names) == length(P) || throw(ArgumentError(
        "internal: $(length(P)) externalized slot(s) but " *
        "$(length(slot_names)) slot name(s)"))
    names = Symbol[]
    for (slot, name) in zip(P, slot_names)
        for path in (H ? _bound_leaf_paths(constants[slot]) : ((),))
            push!(names, isempty(path) ? name : Symbol(join((name, path...), "_")))
        end
    end
    # These names enter the backend context's type. Private lowering names
    # vary between otherwise identical builds; normalize them in the actual
    # operand pack, whose positional field reads and values are unchanged.
    canonical = _canonical_locals(Expr(:tuple, names...))
    _unique_symbols(canonical.args)
end

_bound_leaf_paths(value::NamedTuple) = _tuple(
    (key, path...) for (key, field) in pairs(value)
    for path in _bound_leaf_paths(field))
_bound_leaf_paths(value::Tuple) = _tuple(
    (index, path...) for (index, field) in enumerate(value)
    for path in _bound_leaf_paths(field))
_bound_leaf_paths(::AbstractArray) = ((),)
_bound_leaf_paths(value) =
    _bound_value_leaf(value) ? ((),) :
    _bound_record(value) ? _tuple(
        (name, path...) for (name, field) in
            _zip(_bound_record_fieldnames(value), _bound_record_fields(value))
        for path in _bound_leaf_paths(field)) : ()

function _unique_symbols(names)
    seen = Set{Symbol}()
    Tuple(_runtime_map(names) do name
        unique, suffix = name, 1
        while unique in seen
            suffix += 1
            unique = Symbol(name, "_", suffix)
        end
        push!(seen, unique)
        unique
    end)
end

@generated function (call::_PackedOperandCall)(args::Vararg{Any,N}) where {N}
    forwarded = Any[:(getfield(args, $index)) for index in 1:N-1]
    for field in 1:fieldcount(args[N])
        push!(forwarded, :(getfield(getfield(args, $N), $field)))
    end
    :(Base.@inline getfield(getfield(call, :call), :value)($(forwarded...)))
end

# The hidden operands in their original order, as the unpacked externalized
# call takes them.
_ad_hidden_operands(prepared) =
    _ad_hidden_operands(prepared.call, prepared.external_values)
_ad_hidden_operands(call, values) = values
_ad_hidden_operands(::_ADKernelCall{I,<:_PackedOperandCall}, pack) where {I} =
    Tuple(only(pack))

# AD-only plate application into an owned cache slot. The nonallocating cache
# path executes plates via `broadcast!(op.kernel, result, ...)` where the cell
# kernel is reached through the constant operation table; calling that
# closure-held nested RGF under reverse-mode Enzyme trips static activity
# analysis (`EnzymeRuntimeActivityError`), while the identical kernel passed
# as a direct constant differentiates cleanly — so tainted plate steps take
# this explicit scalar loop over the instantiated `Broadcasted` with the
# kernel hoisted to a direct literal (see `_ad_na_walk`). Buffer selection
# mirrors `ReactiveKernelsMutatingFunctionsExt._apply_authored_plate!`
# exactly; the coordinate loop mirrors the allocating fallback call method.
@inline function _ad_na_plate_array_cache(
        cache::Array{T}, combined_axes::Tuple{Vararg{Any,N}}) where {T,N}
    result = cache isa Array{T,N} && Base.axes(cache) == combined_axes ?
             cache : similar(cache, T, combined_axes)
    result::Array{T,N}
end

# Scalar-likes in an instantiated `Broadcasted` argument tuple are exactly
# Base's `_broadcast_getindex` scalar-likes: `Ref`s, zero-dimensional arrays,
# and numbers all ignore the index and deref themselves. Their values are
# index-invariant, so the AD scalar loops deref each one once per call
# instead of once per element; everything else (arrays, tuples) is read per
# element through `_broadcast_getindex`, exactly the per-element read
# `getindex` performs after its bounds check.
@inline _ad_na_hoist(x::Union{Ref,AbstractArray{<:Any,0},Number}) = x[]
@inline _ad_na_hoist(x) = x
@inline _ad_na_fetch(::Union{Ref,AbstractArray{<:Any,0},Number},
                     hoisted, index) = hoisted
@inline _ad_na_fetch(x, hoisted, index) =
    Base.Broadcast._broadcast_getindex(x, index)

# Hoist the element fetch out of the per-element `Broadcasted` dispatch: the
# instantiated descriptor re-derefs its `Ref` scalars and re-dispatches
# through its `f` field on every element, and under reverse-mode Enzyme on
# Julia 1.12 with `--check-bounds=yes` those per-element reads through the
# descriptor allocate (the same `Broadcasted` per-element work the plate loop
# below avoids). Deref each scalar-like once per call and apply the hoisted
# `f` directly; the per-element values are unchanged.
#
# The hoisted tuple (`_native_broadcast_map`) and the element call in
# `_ad_na_fill!` name every operand once, so they keep each operand's type at
# any operand count. `ntuple(f, n)` with a run-time `n` infers a concrete
# tuple only up to 10 elements, and a splat `f(t...)` of a longer tuple, or a
# `Base.tail` recursion over one, stays a run-time `Core._apply_iterate` past
# 32 (Julia 1.10.12): a mean of 11 to 31 operands that plate cells gathered
# left the prepared entry call and its reverse derivative dispatching at run
# time (snag `rk-ad-broadcast-10677923`).
@inline _ad_na_broadcast_hoisted(bc::Base.Broadcast.Broadcasted) =
    (bc.f, bc.args, _native_broadcast_map(_ad_na_hoist, bc.args))

# The element loop of the AD-only fills (`_ad_na_plate_loop!`,
# `_ad_na_materialize_loop!`, `_ad_na_arith_loop!`): `dest[index] =
# f(args at index...)` for every index of the instantiated `bc`, whose axes
# are `axes`. A broadcast over two or more axes runs one explicit loop per
# axis, first axis innermost, instead of iterating its `CartesianIndices`:
# Enzyme differentiates a `CartesianIndices` iteration over three or more axes
# many times slower than its primal (a 2 x 2 x 199 build with one extruded
# leaf: primal 2.3 us, reverse 62 us under the iteration, 7 us under nested
# loops; Julia 1.10.12, Enzyme 0.13.219; snag `hmm-per-step-tra-0e27954b`),
# which is why Enzyme's own broadcast override (`override_bc_copyto!`) also
# runs nested loops (EnzymeAD/Enzyme.jl#1434). The indices, their order and
# each element read are exactly those of `eachindex(bc)`, so values are
# unchanged; derivatives agree to rounding (the reverse may sum an extruded
# leaf's adjoint in another order). One axis or none keeps `eachindex(bc)`, a
# plain range (or the single zero-dimensional index). The element call passes
# each operand's element as its own argument, `f(_ad_na_fetch(args[1], …),
# …, _ad_na_fetch(args[K], …))`, never a splat (see
# `_ad_na_broadcast_hoisted`).
@generated function _ad_na_fill!(dest, f, args::Tuple, hoisted::Tuple,
                                 bc::Base.Broadcast.Broadcasted, axes::Tuple)
    N = length(axes.parameters)
    cell = :(f($((:(_ad_na_fetch(args[$k], hoisted[$k], index))
                  for k in 1:length(args.parameters))...)))
    if N <= 1
        return quote
            Base.@_inline_meta
            @inbounds for index in eachindex(bc)
                dest[index] = $cell
            end
            return dest
        end
    end
    loop_indices = [Symbol(:index_, d) for d in 1:N]
    loop = quote
        index = CartesianIndex($(loop_indices...))
        dest[index] = $cell
    end
    for d in 1:N
        loop = :(for $(loop_indices[d]) in axes[$d]
            $loop
        end)
    end
    return quote
        Base.@_inline_meta
        @inbounds $loop
        return dest
    end
end

# What a slot holds for a step whose first result is no plain array but a
# `Diagonal`, a triangular or sparse matrix, a range or the like. Filled again, a
# dense copy would reach the later statements as a `Matrix` or a `Vector`, and
# they could take another method. Such a step makes its result anew in every call.
struct _ADNoBuffer end

@inline function _ad_na_plate_loop!(
        slot::Base.RefValue, kernel, ::Val{A}, args...) where {A}
    wrapped = _authored_plate_arguments(Val(A), args...)
    combined_axes = Base.Broadcast.combine_axes(wrapped...)
    isempty(combined_axes) && return Base.broadcast(kernel, wrapped...)
    cache = slot[]
    output_type = eltype(cache)
    result = if cache isa Array{output_type}
        _ad_na_plate_array_cache(cache, combined_axes)
    elseif Base.axes(cache) == combined_axes && eltype(cache) == output_type
        cache
    else
        similar(cache, output_type, combined_axes)
    end
    batch = _authored_plate_broadcast(Val(A), args...)
    # `index` comes from `eachindex(batch)` and `result` carries exactly the
    # broadcast axes, so both subscripts are provably in range (the
    # instantiated descriptor's axes are the ordinary broadcast compatibility
    # check). Fetch the element through `_broadcast_getindex` instead of
    # `getindex`: Julia 1.12's `checkbounds(::Broadcasted, ::Integer)` builds
    # `eachindex(IndexLinear(), bc)` per call, and under reverse-mode Enzyme
    # that check allocates per gradient call (measured 256B at n=8 growing to
    # 1184B at n=64, where Julia 1.10's pure-arithmetic check stays
    # size-invariant), defeating this loop's zero-allocation contract — and
    # `@inbounds` does not elide the check when execution runs with
    # `--check-bounds=yes` (the nonallocating recipe's own flag). The helper
    # is exactly the per-element read `getindex` performs after its bounds
    # check, so the values and the differentiated form are unchanged; the only
    # remaining per-element check is the wrapped argument's own array bounds
    # check, pure arithmetic on every Julia version. Scalar-like arguments
    # and the applied kernel are hoisted out of the loop on top of that (see
    # `_ad_na_broadcast_hoisted`): the descriptor re-derefs its `Ref` scalars
    # and re-reads its fields per element, and under reverse-mode Enzyme on
    # Julia 1.12 with `--check-bounds=yes` that per-element work through the
    # descriptor allocates. The per-element values are unchanged. A plate
    # over several axes runs nested loops (`_ad_na_fill!`).
    _, args_tuple, hoisted = _ad_na_broadcast_hoisted(batch)
    _ad_na_fill!(result, kernel, args_tuple, hoisted, batch, Base.axes(batch))
    # The slot is read-only here (`_ad_na_cache_driver`): a fresh result for
    # another shape is returned, not kept.
    return result
end

# AD-only broadcast materialization into an owned cache slot. The
# nonallocating cache path executes `_MaterializeStep` via
# `materialize!(cache, instantiate(bc))`, which lands in
# `Base.Broadcast.copyto!` over an instantiated `Broadcasted` — the one shape
# reverse-mode Enzyme rewrites to its `override_bc_copyto!` loop. That loop's
# `preprocess` unaliases the destination against every source
# (`mightalias ? copy : identity`), and on Julia 1.12 the resulting
# fresh-or-`Const` array phi trips static activity analysis
# (`EnzymeRuntimeActivityError: Constant memory is stored to a differentiable
# variable`) whenever a source array is `Const` — a bound, folded, or
# inactive port — while the identical code differentiates cleanly on Julia
# 1.10 (snag `na-broadcast-act-38b42481`; upstream Enzyme behavior, see
# `reactivekernels-use` §7t). So tainted materialize steps take this explicit
# scalar loop over the instantiated `Broadcasted` instead (see `_ad_na_walk`).
# Same-index element reads feed same-index writes, so the destination itself may
# be an operand with no unalias copy. In a loop another operand can read the
# destination's memory at other places, and then the result is a new array
# (`_ad_na_shares_operand`); the guard and the allocating fallback mirror the
# extension's `apply!!` exactly.
@inline function _ad_na_materialize_loop!(slot::Base.RefValue,
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle})
    cache = slot[]
    instantiated = Base.Broadcast.instantiate(bc)
    if cache isa AbstractArray &&
       Base.axes(cache) == Base.axes(instantiated) &&
       Base.Broadcast.combine_eltypes(instantiated.f, instantiated.args) ===
       eltype(cache) && !_broadcast_reads_whole(cache, instantiated)
        # Index both sides with the `Broadcasted`'s own indices (the plate
        # loop's shape): a linear `Int` over `eachindex(cache)` is rejected
        # for N-D `Broadcasted` getindex on Julia 1.10, while the
        # `Broadcasted` indices subscript both sides on every version.
        # `axes(cache) == axes(instantiated)` keeps every subscript in
        # range. Fetch the element through `_broadcast_getindex` rather than
        # `getindex`, and apply the hoisted function and scalar-likes instead
        # of dispatching through the descriptor per element (see
        # `_ad_na_broadcast_hoisted`): the same 1.12 per-element `Broadcasted`
        # work the plate loop above avoids, which `@inbounds` cannot elide
        # when execution runs with `--check-bounds=yes`; the fetch helper is
        # exactly the per-element read `getindex` performs after its bounds
        # check, so the values and the differentiated form are unchanged.
        # Several axes run nested loops (`_ad_na_fill!`).
        _ad_na_direct(cache, instantiated) && return _ad_na_direct_fill!(cache, instantiated)
        _ad_na_shares_operand(cache, instantiated.args) ||
            return _ad_na_indexed_fill!(cache, instantiated)
    end
    # Read-only slot (`_ad_na_cache_driver`). Stop only at the allocating
    # arm. Even a numerically correct derivative has overwritten a Float32
    # buffer with a Float64 product when the axes agreed.
    if EnzymeCore.within_autodiff() && _AD_NEW_ARRAY_LOST[]
        _ad_refuse_new_array(cache, instantiated)
    end
    return Base.@noinline Base.Broadcast.materialize(bc)
end
# With another style than Julia's for plain arrays, Base decides in every call
# what the result is: `Diagonal(u) .+ c` is a `Matrix` for `c = 1.0` and a
# `Diagonal` for `c = 0.0`. The array of an earlier call cannot stand for it.
# A method of its own: a test of the style in the loop above ran in every call
# of the differentiated program and made the type it compares with each time.
@inline _ad_na_materialize_loop!(slot::Base.RefValue, bc::Base.Broadcast.Broadcasted) =
    Base.@noinline Base.Broadcast.materialize(bc)
# A slot that never had a buffer. There is no filling arm here that could stand in
# for the new array, so nothing is refused (`_ad_refuse_new_array`).
@inline _ad_na_materialize_loop!(slot::Base.RefValue{_ADNoBuffer},
        bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}) =
    Base.@noinline Base.Broadcast.materialize(bc)

# Set by the Enzyme extension at load time. An affected derivative can lose
# the allocating arm above and fill the stored array even when it cannot
# serve. See benchmark/repro_enzyme_new_or_filled_array.jl (Enzyme alone).
const _AD_NEW_ARRAY_LOST = Ref(false)

"""
    ReactiveKernels.NewArrayGradientError(stored, needed, reason)

On Julia 1.12 a broadcast in an Enzyme derivative needs a new array, and
Enzyme does not report the repair `noinline_replaced_calls`. The stored
size is `nothing` for an absent array (`:absent`). Otherwise the reason is
different axes (`:axes`), a different element type (`:eltype`), a read
of the whole array (`:whole`), or shared storage (`:shared`).
"""
struct NewArrayGradientError{S<:Union{Tuple,Nothing},N<:Tuple} <: Exception
    stored::S
    needed::N
    reason::Symbol
end
function Base.showerror(io::IO, e::NewArrayGradientError)
    print(io, "NewArrayGradientError: a broadcast in this derivative needs a new array of size ",
          e.needed, ". ")
    if e.stored === nothing
        print(io, "The step has no stored array. ")
    else
        print(io, "The stored array has size ", e.stored, ". ")
    end
    if e.reason === :axes
        print(io, "Its axes differ from the result's. ")
    elseif e.reason === :eltype
        print(io, "The result has a different element type from the stored array. ")
    elseif e.reason === :whole
        print(io, "An operand reads the stored array as a whole. ")
    elseif e.reason === :shared
        print(io, "Another operand shares the stored array's memory. ")
    end
    print(io, "On Julia 1.12 the loaded Enzyme does not report the repair ",
          "`noinline_replaced_calls`. Without it the derivative can silently give a ",
          "wrong result, overwrite a buffer or write past its end.")
end
@noinline _ad_refuse_new_array(cache, ready) =
    throw(NewArrayGradientError(cache isa AbstractArray ? size(cache) : nothing,
                                length.(Base.axes(ready)), _ad_new_array_reason(cache, ready)))
# The first condition of `_ad_na_materialize_loop!` that does not hold, in its order.
function _ad_new_array_reason(cache, ready)
    cache isa AbstractArray || return :absent
    Base.axes(cache) == Base.axes(ready) || return :axes
    Base.Broadcast.combine_eltypes(ready.f, ready.args) === eltype(cache) || return :eltype
    return _broadcast_reads_whole(cache, ready) ? :whole : :shared
end

# Whether an operand other than the destination itself shares its memory. In
# `v = view(v, n:-1:1) .+ 1` inside a loop, `v` is the array that the pass before
# filled, and the fill would read cells that it has already written.
@inline _ad_na_shares_operand(cache, ::Tuple{}) = false
@inline _ad_na_shares_operand(cache, args::Tuple) =
    _ad_na_shares_operand(cache, first(args)) || _ad_na_shares_operand(cache, Base.tail(args))
@inline _ad_na_shares_operand(cache, x::Base.Broadcast.Broadcasted) = _ad_na_shares_operand(cache, x.args)
@inline _ad_na_shares_operand(cache, x::AbstractArray) = x !== cache && _shares_storage(cache, x)
@inline _ad_na_shares_operand(cache, x) = false

# Keep the linear loop in its caller. The loops for other indexing and the
# allocating fallback above can each be compiled once per operand type,
# even when the program materializes many broadcasts of that type.
@noinline function _ad_na_indexed_fill!(cache, instantiated)
    _ad_na_columns(cache, instantiated) && return _ad_na_column_fill!(cache, instantiated)
    f, args_tuple, hoisted = _ad_na_broadcast_hoisted(instantiated)
    _ad_na_fill!(cache, f, args_tuple, hoisted, instantiated, Base.axes(instantiated))
end

# A broadcast none of whose array operands is extruded: each has the
# destination's axes (and does not share memory with it unless it is the
# destination, `_direct_operands`), and each reads fast by a linear index. Every
# cell then reads each operand at the destination's own linear index, so one
# loop over `eachindex(cache)` fills it (`_direct_fill!`, the loop the vector
# softplus takes outside AD). Base's per-element read instead derives each
# operand's index again on every element from whether its length along each
# axis is 1 (`Base.Broadcast.newindex`): under reverse-mode Enzyme, which
# cannot tell that no store of the program changes those lengths, that kept
# one comparison per element and operand on its tape (`Enzyme.API.printperf!`:
# `Caching instruction %… = icmp eq i64 %arraylen…, 1`). The values each cell
# computes are those of the loop it replaces.
@inline _ad_na_direct(cache, bc::Base.Broadcast.Broadcasted) =
    cache isa Array && _direct_operands(cache, Base.axes(cache), bc.args) &&
    _ad_na_linear_operands(bc.args)
@inline _ad_na_linear_operands(::Tuple{}) = true
@inline _ad_na_linear_operands(args::Tuple) =
    _ad_na_linear_operand(first(args)) && _ad_na_linear_operands(Base.tail(args))
@inline _ad_na_linear_operand(x::AbstractArray) = IndexStyle(x) isa IndexLinear
@inline _ad_na_linear_operand(x::Base.Broadcast.Broadcasted) = _ad_na_linear_operands(x.args)
@inline _ad_na_linear_operand(x) = true
@inline _ad_na_direct_fill!(cache::Array, bc::Base.Broadcast.Broadcasted) =
    _direct_fill!(cache, _direct_hoist(bc), eachindex(cache))

# A broadcast over two or more axes whose array operands are extruded only
# where their type says so: each is either an array of no more axes than the
# destination, with the destination's axes along its own (a vector against a
# matrix's columns, `x .* A`), read fast by a linear index; or a row of the
# destination's second axis (`v'`, `transpose(v)`, `A .* v'`). One loop per
# axis after the first visits the destination's columns; at each, a row's
# entry is read once, before the column's loop, and every other operand is
# read in that loop at its own linear index of the column's entry
# (`_ADColumn`). Base's per-element read reads a row again at every entry and
# derives every operand's index from whether its length along each axis is 1
# (`Base.Broadcast.newindex`). Reverse-mode Enzyme then also accumulated the
# row's adjoint in memory at every entry, a load and a store to the same
# address, each waiting on the one before, and kept the per-element length
# tests on its tape; here the row's adjoint
# is a sum over the column's loop and is added to the row's shadow once a
# column. Each cell's values are those of the loop it replaces; derivatives
# agree to rounding (the row's adjoint is summed in another order).
@inline _ad_na_columns(cache, bc::Base.Broadcast.Broadcasted) =
    cache isa Array && ndims(cache) >= 2 &&
    _ad_na_column_operands(cache, Base.axes(cache), bc.args)
@inline _ad_na_column_operands(cache, ax, ::Tuple{}) = true
@inline _ad_na_column_operands(cache, ax, args::Tuple) =
    _ad_na_column_operand(cache, ax, first(args)) &&
    _ad_na_column_operands(cache, ax, Base.tail(args))
@inline _ad_na_column_operand(cache, ax, ::Union{Number,Ref,AbstractArray{<:Any,0}}) = true
@inline _ad_na_column_operand(cache, ax, x::Base.Broadcast.Broadcasted) =
    _ad_na_column_operands(cache, ax, x.args)
@inline _ad_na_column_operand(cache, ax, x::LinearAlgebra.AdjOrTransAbsVec) =
    length(ax) == 2 && Base.axes(x, 2) == ax[2] && !_shares_storage(cache, x)
@inline _ad_na_column_operand(cache, ax, x::AbstractArray{<:Any,M}) where {M} =
    M <= length(ax) && IndexStyle(x) isa IndexLinear &&
    Base.axes(x) == ntuple(d -> ax[d], Val(M)) &&
    (x === cache || !_shares_storage(cache, x))
@inline _ad_na_column_operand(cache, ax, x) = false

# An operand's entries along one column: `x[offset + i]` is its entry at the
# column's `i`-th one.
struct _ADColumn{A}
    x::A
    offset::Int
end
Base.@propagate_inbounds _direct_at(c::_ADColumn, i) = c.x[c.offset + i]
# The column at `J` (its indices along the axes after the first) of each
# operand; `sizes` are the destination's.
@inline _ad_na_column(x::Base.Broadcast.Broadcasted, J, sizes) =
    _DirectCall(x.f, _ad_na_column_args(x.args, J, sizes))
@inline _ad_na_column_args(::Tuple{}, J, sizes) = ()
@inline _ad_na_column_args(args::Tuple, J, sizes) =
    (_ad_na_column(first(args), J, sizes), _ad_na_column_args(Base.tail(args), J, sizes)...)
@inline _ad_na_column(x::Union{Ref,AbstractArray{<:Any,0}}, J, sizes) = _direct_hoist(x)
@inline _ad_na_column(x::Number, J, sizes) = x
@inline _ad_na_column(x::LinearAlgebra.AdjOrTransAbsVec, J, sizes) =
    _DirectScalar(@inbounds x[1, J[1]])
@inline _ad_na_column(x::AbstractArray{<:Any,M}, J, sizes) where {M} =
    _ADColumn(x, _ad_na_column_offset(Val(M), J, sizes))
# The linear offset of entry `(1, J[1], …, J[M-1])` of an array with the first
# `M` of `sizes`: an operand with fewer axes than the destination repeats
# along the rest.
@inline _ad_na_column_offset(::Val{1}, J, sizes) = 0
@inline _ad_na_column_offset(::Val{M}, J, sizes) where {M} =
    _ad_na_column_offset(Val(M - 1), J, sizes) +
    (J[M - 1] - 1) * prod(ntuple(d -> sizes[d], Val(M - 1)))

# Inlined, as `_ad_na_fill!` is: called out of line, the `Broadcasted` would
# pass through a stack slot holding active and bound (`Const`) arrays together,
# and static activity analysis rejects the constant arrays stored into it
# (`EnzymeRuntimeActivityError`: constant memory stored to a differentiable
# variable; Enzyme.jl 0.13.225).
@generated function _ad_na_column_fill!(dest::Array{T,N},
        bc::Base.Broadcast.Broadcasted) where {T,N}
    outer = [Symbol(:j_, d) for d in 2:N]
    body = quote
        J = ($(outer...),)
        cell = _ad_na_column(bc, J, sizes)
        offset = _ad_na_column_offset(Val(N), J, sizes)
        @inbounds for i in 1:sizes[1]
            dest[offset + i] = _direct_at(cell, i)
        end
    end
    for d in 2:N     # the second axis innermost
        body = :(for $(outer[d - 1]) in 1:sizes[$d]
            $body
        end)
    end
    quote
        Base.@_inline_meta
        sizes = size(dest)
        $body
        dest
    end
end

# AD-only plain-`+`/`-` array application into an owned cache slot. The
# extension spells these steps `broadcast!` into the cache — the same
# instantiated-`copyto!` shape as above, failing the same way under
# reverse-mode Enzyme on Julia 1.12 with a `Const` array operand. Tainted
# steps whose operands are all exact-shape `Array`s take the scalar loop;
# anything else (scalars, ranges, structured arrays, shape changes) keeps the
# twin call `f(args...)`, which allocates through the non-instantiated
# `materialize` path Enzyme rewrites cleanly. The guard mirrors the
# extension's `_add_destination_matches` exactly.
@inline function _ad_na_arith_loop!(
        slot::Base.RefValue, f::Union{typeof(+),typeof(-)}, args...)
    cache = slot[]
    if _ad_na_arith_matches(cache, args)
        instantiated = Base.Broadcast.instantiate(
            Base.Broadcast.broadcasted(f, args...))
        # The `Broadcasted`'s own indices subscript both sides on every
        # Julia version (a linear `Int` is rejected for N-D `Broadcasted`
        # getindex on 1.10); the guard's exact-axes match keeps every
        # subscript in range. Fetch the element through `_broadcast_getindex`
        # and apply the hoisted function and scalar-likes instead of
        # dispatching through the descriptor per element, for the same reason
        # as the materialize loop above: the 1.12 per-element `Broadcasted`
        # allocation survives `@inbounds` under `--check-bounds=yes`. Several
        # axes run nested loops (`_ad_na_fill!`).
        _ad_na_direct(cache, instantiated) && return _ad_na_direct_fill!(cache, instantiated)
        f, args_tuple, hoisted = _ad_na_broadcast_hoisted(instantiated)
        return _ad_na_fill!(cache, f, args_tuple, hoisted, instantiated,
                            Base.axes(instantiated))
    end
    # Read-only slot (`_ad_na_cache_driver`): another shape's result is not kept.
    return f(args...)
end

# Filling the cache for a matrix plus a `UniformScaling` (`K + sigma * I`)
# avoids allocating the matrix and its shadow on every gradient.
@inline _ad_na_arith_loop!(slot::Base.RefValue, ::typeof(+), A::Matrix,
                           J::UniformScaling) = _uniform_add_into!(slot[], A, J)

@inline _ad_na_arith_matches(cache::Array{T,N}, args) where {T,N} =
    length(args) >= 2 && all(a -> a isa Array{T,N}, args) &&
    all(a -> Base.axes(a) == Base.axes(args[1]), args) &&
    Base.axes(cache) == Base.axes(args[1])
@inline _ad_na_arith_matches(cache, args) = false

# An untaken branch can still have a concrete array destination. Its AD slot
# starts with zero capacity, without evaluating that branch. Shape checks in
# the ordinary cache driver allocate if the branch later needs other axes.
# Rank-zero arrays have no empty shape and retain the unseeded fallback.
function _ad_na_cache_array_type(::Base.RefValue{S}) where {S}
    A = _nonalloc_slot_value(S)
    A isa DataType && isconcretetype(A) && A <: Array && ndims(A) > 0 ? A : nothing
end
_ad_na_cache_array_type(slot) = nothing
_ad_na_empty_array(::Type{A}) where {A<:Array} = A(undef, ntuple(_ -> 0, ndims(A)))

# Cache decisions shared by bindings of the same differentiated program.
# Cell ports are positional, including captured operands. Record which
# cannot depend on the active inputs at the plate call, before rebinding.
#
# A step's arguments do not show what is later written into its buffer: an
# opaque call `fill_blocks!(L, R, s)` or a store `L[i] = x[i]` writes active
# values into a `zeros(n)` whose only argument is a size. Such a step is
# active (`written`, `_ad_na_writes!`), and `writes` collects the steps a walk
# finds written, from which `_ad_na_program` walks the program again until no
# new one is found. `buffers` holds the steps whose buffers each local may be
# (`_ad_na_buffers`), and `stored` every step whose buffer some statement writes,
# with active values or not: its seeded value holds what those statements wrote.
# `effects` holds what the called functions were found to write (`_call_effect`).
struct _ADNASlots
    elided::Set{Int}
    inactive::Dict{Int,BitSet}
    written::Set{Int}
    writes::Set{Int}
    buffers::Dict{Symbol,Set{Int}}
    stored::Set{Int}
    effects::Any
end
_ADNASlots(written::Set{Int}, buffers::Dict{Symbol,Set{Int}}, stored::Set{Int}, effects) =
    _ADNASlots(Set{Int}(), Dict{Int,BitSet}(), written, Set{Int}(), buffers, stored, effects)
# A trial walk's own cache decisions, recording the same writes.
_ad_na_trial_slots(slots::_ADNASlots) =
    _ADNASlots(Set{Int}(), Dict{Int,BitSet}(), slots.written, slots.writes, slots.buffers,
               slots.stored, slots.effects)

# The steps whose buffers each local of a program may be, or share memory with,
# over all its assignments whatever their order: a step's own result, and for
# any other value those of everything its expression reads. A local bound in the
# arms of a branch, or to an entry of a tuple of arrays, reaches every one.
#
# These walks recurse as deep as the program's expressions nest. They take the
# number of operations, or loop over the arguments: a closure over the
# operation table holds a copy of that tuple in every frame, and a kernel of
# thousands of operations then runs out of stack.
function _ad_na_buffers(body, ops_length::Int)
    buffers = Dict{Symbol,Set{Int}}()
    while _ad_na_buffers!(buffers, body, ops_length)
    end
    buffers
end
function _ad_na_buffers!(buffers::Dict{Symbol,Set{Int}}, node, ops_length::Int)
    node isa Expr || return false
    changed = false
    if node.head === :(=) && length(node.args) == 2 &&
       (node.args[1] isa Symbol || Meta.isexpr(node.args[1], :tuple))
        reached = _ad_na_reached!(Set{Int}(), buffers, node.args[2], ops_length)
        for name in _lhs_names!(Set{Symbol}(), node.args[1])
            held = get!(Set{Int}, buffers, name)
            issubset(reached, held) && continue
            union!(held, reached)
            changed = true
        end
    end
    for arg in node.args
        changed |= _ad_na_buffers!(buffers, arg, ops_length)
    end
    changed
end
function _ad_na_reached!(reached::Set{Int}, buffers::Dict{Symbol,Set{Int}}, node,
                         ops_length::Int)
    if node isa Symbol
        haskey(buffers, node) && union!(reached, buffers[node])
    elseif node isa Expr
        step = _nonalloc_step_index(node, ops_length)
        if step === nothing
            for arg in node.args
                _ad_na_reached!(reached, buffers, arg, ops_length)
            end
        else
            push!(reached, step)
        end
    end
    reached
end
# Every step whose buffer a statement of the program may write.
Base.@nospecializeinfer function _ad_na_stored!(stored::Set{Int}, buffers::Dict{Symbol,Set{Int}},
        @nospecialize(node), @nospecialize(ops::Tuple), effects)
    node isa Expr || return stored
    for target in _ad_na_write_targets(node, ops, effects)
        _ad_na_reached!(stored, buffers, target, length(ops))
    end
    for arg in node.args
        _ad_na_stored!(stored, buffers, arg, ops, effects)
    end
    stored
end

# The steps whose buffers `node` may write, when the active input reaches it.
Base.@nospecializeinfer function _ad_na_writes!(slots::_ADNASlots, node::Expr,
        @nospecialize(ops::Tuple))
    for target in _ad_na_write_targets(node, ops, slots.effects)
        _ad_na_reached!(slots.writes, slots.buffers, target, length(ops))
    end
    slots
end
# What `node` itself may write: the arrays passed to a call named with `!`, as
# `_nonalloc_has_store` and `_sweep_effects` read such a call, those another
# function's recorded source writes (`_call_effect`), and the array an indexed or
# broadcast assignment writes. `x += y` of a name binds a new value.
Base.@nospecializeinfer function _ad_na_write_targets(node::Expr, @nospecialize(ops::Tuple), effects)
    if node.head === :call
        step = _nonalloc_step_index(node, length(ops))
        head, given = step === nothing ? (first(node.args), node.args[2:end]) : (node.args[3], node.args[4:end])
        slot = _callable_slot(head)
        f = slot !== nothing ? (1 <= slot <= length(ops) ? ops[slot] : nothing) :
            head isa Function ? head : _named_callee(@__MODULE__, head)
        name = head isa Symbol ? head : head isa GlobalRef ? head.name : f isa Function ? _nameof(f) : nothing
        step === nothing && name isa Symbol && endswith(String(name), "!") && return given
        f isa Function && !(f isa _KernelSource) && _function_may_store(f, effects) || return Any[]
        _any_of(a -> Meta.isexpr(a, (:parameters, :kw, :...)), given) && return given
        effect = _call_effect(f, Any[Any for _ in given], 0, (), effects)
        # A function among the arguments that writes may be called on the others.
        passed = _any_of(given) do a
            k = _callable_slot(a)
            k !== nothing && 1 <= k <= length(ops) && _callable_may_store(ops[k], effects)
        end
        return given[unique!(Int[first(place) for place in (passed ? _joined(effect.written, effect.maybe) : effect.written)])]
    elseif node.head in (:(=), :.=, :+=, :-=, :*=, :/=) && length(node.args) == 2
        lhs = node.args[1]
        Meta.isexpr(lhs, :ref) && return Any[lhs.args[1]]
        node.head === :.= && return Any[lhs]
    end
    Any[]
end
_ad_na_swept_cell(slot) = false

# Taint-walk one program node, rewriting cache steps whose arguments are all
# free of the active input into plain operation calls. Steps free of every
# HAVE input (bound-data-only) are folded instead: their seeded value is
# call-independent, so it is captured once into `fold_values` (appended to the
# operation table as `_BoundConstant`s by `_ad_na_program`) and the step
# becomes a zero-arg constant load. Returns the rewritten node, whether the
# active input reaches it, and whether it is free of every HAVE input. Unknown
# shapes stay tainted (kept as cache steps): elision is value-preserving either
# way, but keeping an active step preserves its buffer reuse while eliding one
# only costs it. Folding is the dual conservative choice: only positively
# proven HAVE-free steps fold, and zero-argument steps (already constant loads)
# keep their plain call.
#
# The walk and its helpers are not specialized on the program's tables. Each
# table is a tuple with a type of its own for every program, of as many entry
# types as the program has steps: compiled for it, every read of an entry by a
# step's number made Julia join all of those types.
Base.@nospecializeinfer function _ad_na_walk(@nospecialize(node), tainted::Set{Symbol},
        have_free::Set{Symbol}, @nospecialize(constants::Tuple), @nospecialize(ops::Tuple),
        @nospecialize(caches::Tuple), slots::_ADNASlots, fold_values::Vector{Any})
    if Meta.isexpr(node, :call) && first(node.args) == GlobalRef(@__MODULE__, :_array_header!)
        # Differentiate Base's reshape of the active parent. A header left
        # over from a primal evaluation has no independent adjoint.
        step = _table_slot(node.args[2], _CACHES_ARG)
        push!(slots.elided, step)
        return _ad_na_walk(_plain_call(step, node.args[5:end]...), tainted,
            have_free, constants, ops, caches, slots, fold_values)
    end
    step = _nonalloc_step_index(node, length(ops))
    # What the step of a derivative kernel or of a kernel keeps belongs to the
    # primal program.
    if step !== nothing && ops[step] isa Union{_KeptGradientStep,_KeptKernelStep}
        push!(slots.elided, step)
        return _ad_na_walk(_plain_call(step, node.args[4:end]...), tainted,
            have_free, constants, ops, caches, slots, fold_values)
    end
    if step !== nothing
        callargs = node.args[4:end]
        rewritten = Any[]
        step_tainted = step in slots.written
        step_free = true
        inactive = ops[step] isa _AuthoredPlateOp && _ad_na_swept_cell(caches[step]) ?
            BitSet() : nothing
        for (i, arg) in pairs(callargs)
            new_arg, arg_tainted, arg_free =
                _ad_na_walk(arg, tainted, have_free, constants, ops, caches, slots,
                            fold_values)
            push!(rewritten, new_arg)
            inactive !== nothing && !arg_tainted && push!(inactive, i)
            step_tainted = step_tainted || arg_tainted
            step_free = step_free && arg_free
        end
        step_tainted && _ad_na_writes!(slots, node, ops)
        if caches[step] isa Base.RefValue && caches[step][] === nothing &&
                !(step_tainted && _ad_na_cache_array_type(caches[step]) !== nothing)
            # An unseeded step without a concrete active array destination
            # keeps its ordinary call. In particular, never fold an untaken
            # bound-only step to a value it has not computed.
            push!(slots.elided, step)
            return Expr(:call, Expr(:ref, _CALLABLES_ARG, step), rewritten...),
                step_tainted, !step_tainted && step_free
        end
        if !step_tainted && caches[step] isa Base.RefValue
            if step_free && !isempty(callargs) && step in slots.stored
                # Later statements write into this step's array, and they run
                # again on every call: they need the array as the step makes it,
                # not its seeded value, which they already filled. What they
                # write is as free of the inputs as the step.
                return Expr(:call, _CACHE_APPLY_ARG, Expr(:ref, _CACHES_ARG, step),
                            Expr(:ref, _CALLABLES_ARG, step), rewritten...), false, true
            end
            if step_free && !isempty(callargs)
                # The step's seeded value, appended to the constants table.
                push!(slots.elided, step)
                push!(fold_values,
                      _ADFoldedStep(step, _ad_na_folded_value(caches[step], step, ops[step])))
                slot = length(constants) + length(fold_values)
                return Expr(:ref, _CONSTANTS_ARG, slot), false, true
            end
            push!(slots.elided, step)
            return Expr(:call, Expr(:ref, _CALLABLES_ARG, step), rewritten...),
                false, step_free
        end
        if inactive !== nothing
            slots.inactive[step] = haskey(slots.inactive, step) ?
                intersect(slots.inactive[step], inactive) : inactive
        end
        # An array-valued plate's slot holds its cell kernel and their arrays
        # (the MutatingFunctions extension's nested plate cache), not one
        # array: its own driver fills it, below.
        if step_tainted && ops[step] isa _AuthoredPlateOp &&
           caches[step] isa Base.RefValue &&
           (caches[step][] isa AbstractArray || _ad_na_cache_array_type(caches[step]) !== nothing)
            # Hoist the nested cell kernel out of the constant operation table
            # into a direct literal: calling a closure-held nested RGF under
            # reverse-mode Enzyme trips activity analysis, while the identical
            # kernel passed as a direct constant differentiates cleanly.
            op = ops[step]
            aval = Expr(:call, GlobalRef(Base, :Val),
                        QuoteNode(typeof(op).parameters[2]))
            return Expr(:call,
                        GlobalRef(@__MODULE__, :_ad_na_plate_loop!),
                        Expr(:ref, _CACHES_ARG, step), QuoteNode(op.kernel),
                        aval, rewritten...), true, false
        end
        if step_tainted && caches[step] isa Base.RefValue &&
           ((ops[step] isa _MaterializeStep && length(callargs) == 1) ||
            (ops[step] === Base.:+ && length(callargs) >= 2) ||
            (ops[step] === Base.:- && length(callargs) == 2))
            # Route the instantiated broadcast through an explicit scalar loop
            # instead of `materialize!`/`broadcast!`: on Julia 1.12 Enzyme's
            # `copyto!` override unaliases the shadowed destination against
            # every source, and the fresh-or-`Const` array phi trips static
            # activity analysis whenever a source array is `Const` (bound,
            # folded, or inactive). The loop reads and writes the same index, and
            # an operand that shares the destination's memory otherwise gets a
            # new result (`_ad_na_shares_operand`).
            if ops[step] isa _MaterializeStep
                return Expr(:call,
                            GlobalRef(@__MODULE__,
                                      :_ad_na_materialize_loop!),
                            Expr(:ref, _CACHES_ARG, step), rewritten...),
                    true, false
            end
            return Expr(:call,
                        GlobalRef(@__MODULE__, :_ad_na_arith_loop!),
                        Expr(:ref, _CACHES_ARG, step),
                        Expr(:ref, _CALLABLES_ARG, step), rewritten...),
                true, false
        end
        return Expr(:call, _CACHE_APPLY_ARG, Expr(:ref, _CACHES_ARG, step),
                    Expr(:ref, _CALLABLES_ARG, step), rewritten...),
            step_tainted, !step_tainted && step_free
    end
    # The tables are preparation-owned, not a HAVE input. Plain constant reads
    # and cacheless steps must propagate HAVE-freedom through their callee
    # just as cached steps do through their arguments.
    slot = _callable_slot(node)
    slot !== nothing && 1 <= slot <= length(ops) &&
        return node, false, true
    slot = _constant_slot(node)
    slot !== nothing && 1 <= slot <= length(constants) + length(fold_values) &&
        return node, false, true
    node isa Symbol && return node, node in tainted, node in have_free
    node isa GlobalRef && return node, false, true
    node isa LineNumberNode && return node, false, true
    node isa Expr || return node, false, true
    if node.head === :(=) && length(node.args) == 2 &&
            node.args[1] isa Symbol
        rhs = node.args[2]
        new_rhs, rhs_tainted, rhs_free =
            _ad_na_walk(rhs, tainted, have_free, constants, ops, caches,
                        slots, fold_values)
        if rhs_tainted
            push!(tainted, node.args[1])
        else
            delete!(tainted, node.args[1])
        end
        if rhs_free
            push!(have_free, node.args[1])
        else
            delete!(have_free, node.args[1])
        end
        return Expr(:(=), node.args[1], new_rhs), false, rhs_free
    end
    Meta.isexpr(node, :for, 2) &&
        return _ad_na_walk_loop(node, tainted, have_free, constants, ops, caches,
                                slots, fold_values)
    (Meta.isexpr(node, :if) || Meta.isexpr(node, :elseif)) && length(node.args) >= 2 &&
        return _ad_na_walk_branch(node, tainted, have_free, constants, ops, caches,
                                  slots, fold_values)
    node_tainted = false
    node_free = true
    new_args = Any[]
    for arg in node.args
        new_arg, arg_tainted, arg_free =
            _ad_na_walk(arg, tainted, have_free, constants, ops, caches, slots,
                        fold_values)
        push!(new_args, new_arg)
        node_tainted = node_tainted || arg_tainted
        node_free = node_free && arg_free
    end
    node_tainted && _ad_na_writes!(slots, node, ops)
    Expr(node.head, new_args...), node_tainted, node_free
end

# A conditional runs one of its arms (a lazy branch lowered from its arms,
# branch_regions.jl, or a statistics region's two plans). Read in sequence, an
# arm would start from the locals the other arm left, and after the conditional
# a local both arms assign would be tainted or free as the arm read last left
# it: a branch result that one arm computes from the active input and the other
# sets to a constant would read as free of the inputs, and a step reading only
# that result would be folded to the value of the seeding call. Each arm is
# walked from the state after the condition instead. After the conditional, a
# local an arm assigns is tainted if some arm leaves it tainted or the
# condition reads the active input, and free of the inputs only if the
# condition and every arm, and the state before when there is no else arm,
# leave it free: as for the branch's one operation over all its inputs.
Base.@nospecializeinfer function _ad_na_walk_branch(node::Expr, tainted::Set{Symbol},
        have_free::Set{Symbol}, @nospecialize(constants::Tuple), @nospecialize(ops::Tuple),
        @nospecialize(caches::Tuple), slots::_ADNASlots, fold_values::Vector{Any})
    condition, condition_tainted, condition_free =
        _ad_na_walk(node.args[1], tainted, have_free, constants, ops, caches,
                    slots, fold_values)
    assigned = Set{Symbol}()
    foreach(arm -> _ad_na_assigned!(assigned, arm), node.args[2:end])
    states = Tuple{Set{Symbol},Set{Symbol}}[]
    new_args = Any[condition]
    node_tainted, node_free = condition_tainted, condition_free
    for arm in node.args[2:end]
        arm_tainted, arm_free = copy(tainted), copy(have_free)
        new_arm, arm_value_tainted, arm_value_free =
            _ad_na_walk(arm, arm_tainted, arm_free, constants, ops, caches,
                        slots, fold_values)
        push!(new_args, new_arm)
        push!(states, (arm_tainted, arm_free))
        node_tainted = node_tainted || arm_value_tainted
        node_free = node_free && arm_value_free
    end
    length(node.args) == 2 && push!(states, (copy(tainted), copy(have_free)))
    for name in assigned
        if condition_tainted || any(state -> name in state[1], states)
            push!(tainted, name)
        else
            delete!(tainted, name)
        end
        if condition_free && all(state -> name in state[2], states)
            push!(have_free, name)
        else
            delete!(have_free, name)
        end
    end
    Expr(node.head, new_args...), node_tainted, node_free
end

# The locals `node` assigns, at any depth.
_ad_na_assigned!(names::Set{Symbol}, node) = names
function _ad_na_assigned!(names::Set{Symbol}, node::Expr)
    node.head === :(=) && node.args[1] isa Symbol && push!(names, node.args[1])
    node.head === :(=) && Meta.isexpr(node.args[1], :tuple) &&
        foreach(arg -> arg isa Symbol && push!(names, arg), node.args[1].args)
    foreach(arg -> _ad_na_assigned!(names, arg), node.args)
    names
end

# A loop runs its body once per iteration; the walk of `_ad_na_walk` reads it
# once. The value a local holds when an iteration begins (a scan's carry, the
# loop variable) can differ from one iteration to the next, so:
#
# - inside the body, a value the loop assigns is never free of the inputs: a
#   step reading it is never folded to the value its seeding call computed,
#   which is that of one iteration;
# - a local is tainted when an iteration begins if the active input reaches it
#   before the loop or at the end of some iteration, and free of the inputs
#   only if it is free before the loop and at the end of every iteration. Both
#   are found by walking the body until they no longer change, with the
#   rewrites of those walks discarded;
# - after the loop, each local is tainted or free as it is when an iteration
#   begins, since the loop may run any number of times.
#
# A loop variable is tainted or free as the collection it iterates is.
#
# The iteration specification of a loop: `i = collection`, or a block of them.
# The collections are evaluated once, before the first iteration, so they are
# walked with what holds before the loop (`tainted`, `have_free`), and each
# loop variable enters the first iteration (`t_in`, `f_in`) as its collection
# is. A function of its own and not a closure of `_ad_na_walk_loop`: a closure
# is compiled for the types of what it holds, and it would hold the tables.
Base.@nospecializeinfer function _ad_na_walk_iteration(@nospecialize(x),
        tainted::Set{Symbol}, have_free::Set{Symbol}, t_in::Set{Symbol}, f_in::Set{Symbol},
        @nospecialize(constants::Tuple), @nospecialize(ops::Tuple),
        @nospecialize(caches::Tuple), slots::_ADNASlots, fold_values::Vector{Any})
    if Meta.isexpr(x, :block)
        # A loop, not a comprehension: that is a closure too.
        block = Expr(:block)
        for arg in x.args
            push!(block.args, _ad_na_walk_iteration(arg, tainted, have_free, t_in, f_in,
                constants, ops, caches, slots, fold_values))
        end
        return block
    end
    Meta.isexpr(x, :(=), 2) || return x
    collection, collection_tainted, collection_free = _ad_na_walk(x.args[2],
        tainted, have_free, constants, ops, caches, slots, fold_values)
    for name in _lhs_names!(Set{Symbol}(), x.args[1])
        collection_tainted ? push!(t_in, name) : delete!(t_in, name)
        collection_free ? push!(f_in, name) : delete!(f_in, name)
    end
    Expr(:(=), x.args[1], collection)
end

Base.@nospecializeinfer function _ad_na_walk_loop(node::Expr, tainted::Set{Symbol},
        have_free::Set{Symbol}, @nospecialize(constants::Tuple), @nospecialize(ops::Tuple),
        @nospecialize(caches::Tuple), slots::_ADNASlots, fold_values::Vector{Any})
    spec, body = node.args
    assigned = _assigned_names!(Set{Symbol}(), node, _REBINDING_HEADS)::Set{Symbol}
    t_in, f_in = copy(tainted), copy(have_free)
    new_spec = _ad_na_walk_iteration(spec, tainted, have_free, t_in, f_in, constants, ops,
                                     caches, slots, fold_values)
    while true
        t, f = copy(t_in), copy(f_in)
        _ad_na_walk(body, t, f, constants, ops, caches, _ad_na_trial_slots(slots),
                    copy(fold_values))
        t_next = union(t_in, intersect(t, assigned))
        # Every set here is a `Set{Symbol}`, so Base's set code is compiled for
        # exactly that type. Asserted only as an `AbstractSet`, a difference was
        # iterated as any set might be, and a package's `iterate` method for the
        # keys of its own dictionary dropped this function and its callers from
        # the package image.
        f_next = setdiff(f_in, setdiff(assigned, f))
        t_next == t_in && f_next == f_in && break
        t_in, f_in = t_next, f_next
    end
    loop_free = setdiff(f_in, assigned)
    new_body, _, _ = _ad_na_walk(body, copy(t_in), loop_free, constants, ops, caches,
                                 slots, fold_values)
    copy!(tainted, t_in)
    copy!(have_free, f_in)
    Expr(:for, new_spec, new_body), false, false
end

# Owned value for one seeded primal slot: array contents are copied so the AD
# program never mutates (or aliases) the kernel's borrowed primal buffers.
# Views become owning vectors: the AD side only needs same-shaped reusable
# storage, not the caller's memory. Every step must execute once during the
# preparation seeding call.
#
# This and `_ad_na_concretize_cache` run once per slot while a gradient is
# prepared, and their results are only as precisely typed as each slot's value.
# Inferring them for a whole program's slot table followed every slot's copy,
# a nested plate's cell kernel included, and a plate inside a plate kept
# `prepare_ad` in type inference for more than twenty minutes. Each slot's copy
# is still compiled for its own type when it is made.
Base.@nospecializeinfer function _ad_na_seed_value(@nospecialize(slot::Base.RefValue),
        step::Int, @nospecialize(op))
    seeded = slot[]
    seeded === nothing && throw(ArgumentError(
        "AD preparation over a non-allocating kernel requires every retained " *
        "cache slot to be seeded by the exemplar primal call, but step " *
        "$step ($(_opname(op))) still holds `nothing`; every step must " *
        "execute once during preparation"))
    op === _owned_copy ? _owned_part(seeded) : _ad_na_owned_seed(seeded)
end

# The value of a step that no derivative reaches. Later statements read it in
# place of the step's result, so it keeps the type of that result. A view is
# copied to a plain array, as a bound one is (`_ad_kernel_call`).
Base.@nospecializeinfer function _ad_na_folded_value(@nospecialize(slot::Base.RefValue),
        step::Int, @nospecialize(op))
    seeded = slot[]
    seeded isa AbstractArray && !(seeded isa Union{_ADBufferArray,SubArray}) ? _owned_part(seeded) :
        _ad_na_seed_value(slot, step, op)
end

# Keep the primal's array type when copying and renewing a buffer. In
# particular, collect(::BitArray) would change dispatch on a comparison
# mask, even though its axes and element type stay the same.
const _ADBufferArray = Union{Array,BitArray}

# The fallbacks that return their argument are not specialized: called for a
# slot of unknown type, each was compiled again for every type of value a
# program's slots hold.
_ad_na_owned_seed(@nospecialize(x)) = x
_ad_na_owned_seed(x::_ADBufferArray) = copy(x)
_ad_na_owned_seed(@nospecialize(x::AbstractArray)) = _ADNoBuffer()
_ad_na_owned_seed(x::SubArray) = collect(x)
_ad_na_owned_seed(x::LinearAlgebra.Cholesky) = copy(x)
_ad_na_owned_seed(x::LinearAlgebra.LowerTriangular{T,Matrix{T}}) where {T} =
    LinearAlgebra.LowerTriangular(copy(parent(x)))

# Taking table[1:n] asks Julia for an element type for the entire tuple.
# Inferring that slice can overflow the stack on wide, heterogeneous step
# tables. Copy the original entries as-is, including the cache references.
Base.@nospecializeinfer function _ad_na_step_prefix(@nospecialize(table::Tuple), n::Int)
    entries = Vector{Any}(undef, n)
    for i in 1:n
        entries[i] = table[i]
    end
    Tuple(entries)
end

# Only the primal uses the appended sweeps.
# Seed and copy just the original steps for differentiation.
_ad_na_ordered(k::NonAllocatingKernel) = _ad_na_unresized(k)
function _ad_na_ordered(k::NonAllocatingKernel{F,K,O,C,A,IN,OUT,S}) where
        {F<:_SweptBody,K,O,C,A,IN,OUT,S}
    n = k.f.steps
    _ad_na_unresized(_nonallocating_kernel(S, k.f.ordered, k.constants,
        _ad_na_step_prefix(k.callables, n), _ad_na_step_prefix(k.caches, n),
        k.cache_apply, k.inputs, k.outputs, k.plan, k.f.ordered_ast))
end
# A buffer that changes its length has a derivative of another length.
function _ad_na_unresized(k::NonAllocatingKernel{F,K,O,C,A,IN,OUT,S}) where {F,K,O,C,A,IN,OUT,S}
    any(T -> T <: _ResizedStep, fieldtypes(O)) || return k
    _nonallocating_kernel(S, k.f, k.constants, _unresized(k.callables), k.caches,
        k.cache_apply, k.inputs, k.outputs, k.plan, k.ast)
end

# A plate whose cells return arrays keeps its cell kernel in its slot (the
# MutatingFunctions extension's nested plate cache), and the differentiated
# program runs that kernel's step program inside its own. The AD copy of such
# a cell kernel runs the same body over slots of its own, as the outer
# program's slots are, and without header slots: a reshape header the
# exemplar call cached is shadowed as a zeroed array of its own, not as a view
# of its parent's shadow, so an adjoint written through it never reached the
# active input and the gradient read zero (snag nonallocating-pr-c4018422).
function _ad_na_owned_kernel(
        kernel::NonAllocatingKernel{F,K,O,C,A,IN,OUT,S}, inactive = ()) where {F,K,O,C,A,IN,OUT,S}
    swept = kernel.f isa _SweptBody ? kernel.ast : nothing
    kernel = _ad_na_ordered(kernel)
    headers = _ad_na_header_slots!(Set{Int}(), getfield(kernel, :ast))
    primal = getfield(kernel, :caches)
    caches = ntuple(i -> i in headers ? nothing : _ad_na_owned_slot(primal[i]),
                    length(primal))
    ast, f = kernel.ast, kernel.f
    if swept !== nothing
        # The ordered fallback learns its initially empty slots in the plate loop.
        ports = _ad_na_ports(ast)
        stmts = copy(ast.args[2].args)
        _ad_ordered_columns!(stmts, swept.args[2].args, kernel.callables,
                             Set{Symbol}(ports[i] for i in inactive), (; ports))
        ast = Expr(:function, ast.args[1], Expr(:block, stmts...))
        f = _ColumnCell(_compile_as_written(_nonallocating_body(ast)))
    end
    driver = _ad_na_cache_driver(getfield(kernel, :cache_apply), f)
    NonAllocatingKernel{S}(f, getfield(kernel, :constants),
        getfield(kernel, :callables), caches, driver,
        getfield(kernel, :inputs), getfield(kernel, :outputs), getfield(kernel, :plan),
        ast)
end

# The cache slots a program's reshape headers keep, including those inside
# its extracted plate programs, which read the same table.
function _ad_na_header_slots!(slots::Set{Int}, node)
    if node isa _PlateProgram
        _ad_na_header_slots!(slots, node.ast)
    elseif node isa Expr && node.head !== :quote
        if node.head === :call && first(node.args) == GlobalRef(@__MODULE__, :_array_header!)
            step = _table_slot(node.args[2], _CACHES_ARG)
            step === nothing || push!(slots, step)
        end
        foreach(arg -> _ad_na_header_slots!(slots, arg), node.args)
    end
    slots
end

# A cell can seed an empty slot on first use, so an owned slot keeps the
# slot's declared type where the copy has it. A nested plate's copy has a
# cell kernel of another type.
_ad_na_owned_slot(@nospecialize(slot)) = slot
function _ad_na_owned_slot(slot::Base.RefValue{T}) where {T}
    owned = _ad_na_owned_cell_value(slot[])
    owned isa T ? Base.RefValue{T}(owned) : Base.RefValue{typeof(owned)}(owned)
end
_ad_na_owned_cell_value(@nospecialize(x)) = x
_ad_na_owned_cell_value(x::_ADBufferArray) = _ad_na_owned_seed(x)
_ad_na_owned_cell_value(x::Tuple) = map(_ad_na_owned_cell_value, x)
_ad_na_owned_cell_value(x::LinearAlgebra.Cholesky) = _ad_na_owned_seed(x)
_ad_na_owned_cell_value(x::LinearAlgebra.LowerTriangular{T,Matrix{T}}) where {T} =
    _ad_na_owned_seed(x)

# Re-wrap one seeded primal slot as a concretely-typed AD-owned slot.
Base.@nospecializeinfer function _ad_na_concretize_cache(
        @nospecialize(slot::Base.RefValue), step::Int, @nospecialize(op))
    if slot[] === nothing
        A = _ad_na_cache_array_type(slot)
        A === nothing || return Base.RefValue{A}(_ad_na_empty_array(A))
    end
    value = _ad_na_seed_value(slot, step, op)
    Base.RefValue{typeof(value)}(value)
end

Base.@nospecializeinfer _ad_na_concretize_cache(::Nothing, step::Int,
    @nospecialize(op)) = nothing

# A lane slot keeps an owned copy of its seeded buffer, typed by it, which the
# differentiated program only reads (`_lane_acquire(::Base.RefValue{<:Array},
# ...)`). A lane the exemplar call never filled (an untaken branch) has no
# buffer to offer: its producer allocates there, as the ordinary program does.
Base.@nospecializeinfer function _ad_na_concretize_cache(
        @nospecialize(slot::Base.RefValue), step::Int, ::_NonallocLane)
    seeded = slot[]
    seeded isa Array && return Base.RefValue{typeof(seeded)}(copy(seeded))
    # A history's named columns (`_scan_history_columns`), each copied.
    seeded isa NamedTuple && all(column -> column isa Array, values(seeded)) ||
        return nothing
    owned = map(copy, seeded)
    Base.RefValue{typeof(owned)}(owned)
end

# A plate lane (`_NonallocPlateLane`) is refilled by every cell of the plate
# whose cells compute it, and released by the value that leaves the cell. The
# differentiated program owns the same kind of slot: it can replace its
# buffer when a later cell has different axes, or release a retained result.
Base.@nospecializeinfer _ad_na_concretize_cache(@nospecialize(slot::Base.RefValue),
    step::Int, ::_NonallocPlateLane) = _ad_na_owned_slot(slot)

# The cache driver of the differentiated program. Its slots are the owned
# copies above, seeded by the exemplar call, and there they are read-only, as
# lane slots are (`_lane_acquire`): a step fills its slot's buffer in place
# when the result has that buffer's axes and element type, and returns any
# other result without keeping it. The primal driver (`cache_apply`) stores
# each result back into its slot, which is how a slot is seeded; in the
# differentiated program that store writes the same buffer back on every
# call, and reverse mode pays for it: an Enzyme-only matrix-vector product
# into a `Ref`-held buffer differentiated 1.5x slower with the store-back than
# without it, and diamonds' (5000 x 24 design) non-allocating gradient ran
# 1.3x the ordinary one. The MutatingFunctions extension supplies the
# read-only twin of its driver. Nested cells retain fresh broadcast buffers
# and column workspaces when shapes change, so the plate can group them.
_ad_na_cache_driver(cache_apply) = cache_apply
_ad_na_cache_driver(cache_apply, cell) = _ad_na_cache_driver(cache_apply)

# Name each externalized position after the variable its program reads it
# into (`X = __constants__[1]`: a bound port or a folded step's result),
# falling back to the position for a read that is not a whole statement.
function _ad_na_slot_names(stmts, positions::Tuple)
    loaded = Dict{Int,Symbol}()
    for stmt in stmts
        stmt isa Expr && stmt.head === :(=) && stmt.args[1] isa Symbol || continue
        slot = _constant_slot(stmt.args[2])
        slot === nothing || get!(loaded, slot, stmt.args[1])
    end
    map(slot -> get(loaded, slot, Symbol(:op, slot)), positions)
end

# A sweep reads a singleton scan across a larger broadcast without any
# intermediate allocation. The separate steps need a destination for each
# singleton shape even if the exemplar supplied a full matrix. Retain the
# normal shape fallback for changes to other dimensions.
struct _ADScanBuffers{T}
    full::Matrix{T}
    row::Matrix{T}
    column::Matrix{T}
    point::Matrix{T}
end

Base.@nospecializeinfer function _ad_na_cell_cache(@nospecialize(slot), inactive)
    Ref(_ad_na_owned_seed(slot[], inactive))
end

# Not specialized on the kernel, whose cache and operation tables are tuples
# with one entry type per step (as `_ad_na_walk`): a closure over the kernel
# that reads entry `i` of each was compiled for those tuples.
Base.@nospecializeinfer function _ad_na_caches(@nospecialize(kernel), slots::_ADNASlots,
                                               @nospecialize(expanded))
    caches = getfield(kernel, :caches)::Tuple
    callables = getfield(kernel, :callables)::Tuple
    entries = Vector{Any}(undef, nfields(caches))
    for i in eachindex(entries)
        entries[i] = if i in slots.elided
            nothing
        elseif haskey(slots.inactive, i)
            _ad_na_cell_cache(getfield(caches, i), slots.inactive[i])
        else
            slot = _ad_na_concretize_cache(getfield(caches, i), i, getfield(callables, i))
            i in expanded ? Ref(_ad_scan_buffers(slot[])) : slot
        end
    end
    Tuple(entries)
end

_ad_scan_buffers(a) = _ADScanBuffers(a, similar(a, 1, size(a, 2)),
                                     similar(a, size(a, 1), 1), similar(a, 1, 1))
# The buffer a scan fills for an operand of `m` rows and `n` columns, and the
# buffers with that one replaced by `a`.
@inline _ad_scan_destination(b::_ADScanBuffers, m, n) =
    m == 1 ? (n == 1 ? b.point : b.row) : (n == 1 ? b.column : b.full)
_ad_scan_with(b::_ADScanBuffers, m, n, a) =
    m == 1 ? (n == 1 ? _ADScanBuffers(b.full, b.row, b.column, a) :
                       _ADScanBuffers(b.full, a, b.column, b.point)) :
             (n == 1 ? _ADScanBuffers(b.full, b.row, a, b.point) :
                       _ADScanBuffers(a, b.row, b.column, b.point))

# A gradient prepared at one data shape and called at another finds buffers of
# the prepared shape in its cache table: a step whose result has another shape
# computes a fresh one on every call (`_ad_na_materialize_loop!`), since the
# differentiated program never stores into its table. A store there, even on a
# branch the call does not take, cost the reverse sweep up to 9 % at shapes
# that fit (CaptureMth): the backend can then no longer read the table as
# unchanged. The table is renewed outside the differentiated program instead.
# The preparation records the array sizes of the kernel's inputs (`_ad_shape`);
# its bound values and its own storage keep theirs. A call at other sizes than
# the table's counts the bytes it allocates (`Base.gc_bytes`, which also counts
# other threads' allocations meanwhile), and the next call, at the same sizes,
# renews the table if that call allocated: the kernel's steps run once at its
# inputs, over caches of their own, each slot whose buffer does not fit the new
# result takes a copy of it, and if any did, the backend prepares the gradient
# again over the same program, so its shadows match. A table that serves the
# new sizes as it is (a scan's buffers for its singleton shapes, steps whose
# sizes do not follow the inputs') is left alone; calls at the table's sizes
# count nothing. The prepared table and its preparation are kept: a call at
# the prepared sizes puts them back before it runs, which allocates nothing,
# so those sizes never wait for a renewal. Inputs whose sizes change on every
# call keep the allocating steps of an unrenewed table, without a renewal per
# call. A renewal runs only
# the steps its call reaches: a step on a branch that call does not take keeps
# its buffer, and computes a fresh result whenever a later call at the same
# sizes takes that branch, as preparation leaves the steps its exemplar does
# not reach (`_ad_na_seed!`). The counted bytes are a hint, and the kernel's
# run is the check. Bytes that no step allocated, such as those of a C
# callback's first call after a new definition on Julia 1.12, cost one renewal
# that finds every buffer to fit and keeps the table and the preparation.
mutable struct _ADRenewing{K,P,T}
    key::K
    previous::K
    preparation::P
    primal::Any
    # `Base.gc_bytes()` before a call at other sizes than the table's, else -1.
    mark::Int64
    # Whether the last call at other sizes allocated.
    allocated::Bool
    # The prepared sizes, preparation and buffers (`_ad_table_snapshot`).
    const origin::K
    const original::P
    const snapshot::T
end

@inline _ad_preparation(preparation) = preparation
@inline _ad_preparation(renewing::_ADRenewing) = renewing.preparation

_ad_renewing(op, kernel, preparation, args, contexts) = preparation
function _ad_renewing(::Val{:gradient}, ::NonAllocatingKernel, preparation, args, contexts)
    table = _ad_cache_table(contexts...)
    table === nothing && return preparation
    key = _ad_shape(args)
    _ADRenewing(key, key, preparation, nothing, -1, false, key, preparation,
                _ad_table_snapshot(table))
end

# The buffers a renewal may replace (`_ad_na_refill_slot!`), kept by reference,
# and their return to their slots. A slot that holds anything else, `nothing`
# or a value of any type included, is `_ADUnkept()`. Generated, as `_ad_shape`
# is: a table can hold more than 32 slots.
struct _ADKept{T}
    value::T
end
struct _ADUnkept end
@generated _ad_table_snapshot(table::Tuple) =
    Expr(:tuple, (:(_ad_slot_value(getfield(table, $i))) for i in 1:fieldcount(table))...)
_ad_slot_value(slot::Base.RefValue{T}) where {T<:Union{_ADBufferArray,_ADScanBuffers}} =
    _ADKept{T}(slot[])
_ad_slot_value(slot) = _ADUnkept()
@generated function _ad_restore_table!(table::Tuple, snapshot::Tuple)
    Expr(:block, (:(_ad_restore_slot!(getfield(table, $i), getfield(snapshot, $i)))
                  for i in 1:fieldcount(table))..., nothing)
end
_ad_restore_slot!(slot::Base.RefValue{T}, kept::_ADKept{T}) where {T} =
    (slot[] = kept.value; nothing)
_ad_restore_slot!(slot, ::_ADUnkept) = nothing

_ad_cache_table() = nothing
_ad_cache_table(context::DifferentiationInterface.Cache, rest...) =
    DifferentiationInterface.unwrap(context)
_ad_cache_table(context, rest...) = _ad_cache_table(rest...)

# The sizes of the arrays among a call's inputs. Built and compared field by
# field: over 32 or more entries, `map` and `==` on a tuple loop with a call
# dispatched per entry, and `Tuple` of a named tuple calls one dispatched at
# run time.
_ad_shape(x::AbstractArray) = size(x)
_ad_shape(x) = nothing
@generated _ad_shape(x::Union{Tuple,NamedTuple}) =
    Expr(:tuple, (:(_ad_shape(getfield(x, $i))) for i in 1:fieldcount(x))...)

_ad_same_shape(a, b) = a === b
@generated function _ad_same_shape(a::Tuple, b::Tuple)
    fieldcount(a) == fieldcount(b) || return false
    Expr(:&&, true, (:(_ad_same_shape(getfield(a, $i), getfield(b, $i)))
                     for i in 1:fieldcount(a))...)
end

@inline _ad_renew!(prepared, args, point, contexts) = nothing
@inline function _ad_renew!(prepared::PreparedADOperator{I,K,R,F,B,<:_ADRenewing{S}},
        args, point, contexts) where {I,K,R,F,B,S}
    renewing = getfield(prepared, :preparation)
    key = _ad_shape(args)
    # Other argument types: the backend's own check refuses the call.
    key isa S || return nothing
    previous = renewing.previous
    renewing.previous = key
    _ad_same_shape(key, renewing.key) && return nothing
    _ad_renew_other!(prepared, renewing, args, point, contexts, key, previous)
end

@noinline function _ad_renew_other!(prepared, renewing::_ADRenewing, args, point,
                                    contexts, key, previous)
    if _ad_same_shape(key, renewing.origin)
        _ad_restore_table!(_ad_cache_table(contexts...), renewing.snapshot)
        renewing.preparation = renewing.original
        renewing.key = key
        return nothing
    end
    if renewing.allocated && _ad_same_shape(key, previous)
        _ad_renew_table!(prepared, renewing, args, point, contexts, key)
        _ad_same_shape(key, renewing.key) && return nothing
    end
    # A call that throws leaves this unset.
    renewing.allocated = false
    renewing.mark = Base.gc_bytes()
    nothing
end

# After the backend's gradient call: records whether a call at other sizes
# than the table's allocated.
@inline _ad_renew_seen!(prepared) = nothing
@inline function _ad_renew_seen!(
        prepared::PreparedADOperator{I,K,R,F,B,<:_ADRenewing}) where {I,K,R,F,B}
    renewing = getfield(prepared, :preparation)
    renewing.mark < 0 || _ad_renew_measured!(renewing)
    nothing
end
@noinline function _ad_renew_measured!(renewing::_ADRenewing)
    renewing.allocated = Base.gc_bytes() > renewing.mark
    renewing.mark = -1
    nothing
end

@noinline function _ad_renew_table!(prepared::PreparedADOperator, renewing::_ADRenewing,
                                    args, point, contexts, key)
    if renewing.primal === nothing
        renewing.primal = _ad_na_private_primal(getfield(prepared, :kernel))
    end
    kernel = _ad_na_ordered(renewing.primal)
    try
        _ad_exemplar_run!(kernel, args)
    catch err
        err isa InterruptException && rethrow()
        # The gradient call raises the program's own error.
        return nothing
    end
    if _ad_na_refill!(_ad_cache_table(contexts...), getfield(kernel, :caches))
        renewing.preparation = _ad_operator_preparation(Val(:gradient),
            getfield(prepared, :call), getfield(prepared, :backend), point, (), contexts)
    end
    renewing.key = key
    nothing
end

# The kernel's own caches stay the kernel's: a gradient call never runs it.
function _ad_na_private_primal(
        kernel::NonAllocatingKernel{F,K,O,C,A,IN,OUT,S}) where {F,K,O,C,A,IN,OUT,S}
    NonAllocatingKernel{S}(getfield(kernel, :f), getfield(kernel, :constants),
        getfield(kernel, :callables), deepcopy(getfield(kernel, :caches)),
        getfield(kernel, :cache_apply), getfield(kernel, :inputs),
        getfield(kernel, :outputs), getfield(kernel, :plan), getfield(kernel, :ast))
end

# Whether any slot took a new buffer. The plate rules' tape slots follow the
# step slots in the table.
function _ad_na_refill!(table::Tuple, primal::Tuple)
    changed = false
    for i in 1:min(length(table), length(primal))
        changed |= _ad_na_refill_slot!(table[i], primal[i])
    end
    changed
end
_ad_na_refill_slot!(slot, primal) = false
function _ad_na_refill_slot!(slot::Base.RefValue{T}, primal::Base.RefValue) where {T<:_ADBufferArray}
    value = primal[]
    value isa AbstractArray && size(value) != size(slot[]) || return false
    owned = _ad_na_owned_seed(value)
    owned isa T || return false
    slot[] = owned
    true
end
function _ad_na_refill_slot!(slot::Base.RefValue{<:_ADScanBuffers},
                             primal::Base.RefValue)
    value = primal[]
    value isa AbstractMatrix || return false
    buffers = slot[]
    m, n = size(value)
    destination = _ad_scan_destination(buffers, m, n)
    size(destination) == size(value) && return false
    owned = _ad_na_owned_seed(value)
    owned isa typeof(destination) || return false
    slot[] = _ad_scan_with(buffers, m, n, owned)
    true
end

include("ad_column_scans.jl")
include("ad_split.jl")

_ad_na_ports(ast) = map(ast.args[1].args[5:end]) do arg
    arg isa Expr && arg.head === :(::) ? arg.args[1] : arg
end

# Only a typed input that the program never rebinds has the declared type
# at the gather. In particular, don't infer this from preparation exemplars.
function _ad_na_gather_ports(signature, body)
    rebound = _assigned_names!(Set{Symbol}(), body, _REBINDING_HEADS)
    ports = Dict{Symbol,DataType}()
    for arg in signature.args[5:end]
        Meta.isexpr(arg, :(::), 2) || continue
        name, T = arg.args
        name isa Symbol && name ∉ rebound && T isa DataType && (ports[name] = T)
    end
    ports
end

# The walk has turned a read of inactive runtime data into a plain gather.
# Keep the bounds check at that assignment, but read through the indices in
# the next materialization. A single use and a closed numeric broadcast rule
# out observing the vector, changing its inputs, or invoking custom dispatch
# between the check and the read. Active gathers retain their ordered scatter,
# and a folded gather is already a constant load.
Base.@nospecializeinfer function _ad_na_gather_views!(stmts, signature, @nospecialize(ops),
                                                      elided, active)
    any(i -> ops[i] isa _GatherStep, elided) || return
    body = Expr(:block, stmts...)
    counts = _program_symbol_counts(body)
    ports = _ad_na_gather_ports(signature, body)
    for i in eachindex(stmts)
        st = stmts[i]
        Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol || continue
        name, call = st.args
        Meta.isexpr(call, :call, 4) && counts[name] == 2 || continue
        j = _callable_slot(first(call.args))
        j !== nothing && j in elided && ops[j] isa _GatherStep || continue
        _, x, row, idx = call.args
        row isa Int && x isa Symbol && idx isa Symbol && x ∉ active && idx ∉ active &&
            get(ports, x, Any) <: Matrix{<:Base.IEEEFloat} &&
            get(ports, idx, Any) === Vector{Int} || continue
        fill = _nonalloc_next_call(stmts, i)
        Meta.isexpr(fill, :call, 3) &&
            first(fill.args) == GlobalRef(@__MODULE__, :_ad_na_materialize_loop!) || continue
        bc = fill.args[3]
        _sweep_broadcasted(bc) && _nonalloc_mentions(bc, name) || continue
        safe = _nonalloc_numeric_broadcast(bc, ops) do a
            a === name || a isa _NativeBroadcastNumber ||
                (a isa Symbol && _nonalloc_linear_type(get(ports, a, nothing))) ||
                (Meta.isexpr(a, :call, 2) && a.args[2] isa Symbol &&
                 first(a.args) == GlobalRef(@__MODULE__, :_LinearColumn))
        end
        safe || continue
        line = Expr(:call, GlobalRef(Base, :view), x, row, Colon())
        stmts[i] = Expr(:(=), name, Expr(:call, GlobalRef(@__MODULE__, :_IndexGather), line, idx))
    end
end

# Build the differentiated program for a `NonAllocatingKernel`: seed the
# primal caches with the preparation exemplars, elide the cache steps that
# cannot see the active input (storing caller-owned constant data into a
# backend-shadowed slot would be a static-activity error), fold the elided
# steps that cannot see any HAVE input (their seeded value is call-
# independent, so it is captured once as an appended constant), and compile
# the resulting unbound program alongside its owned AD caches and tables.
# Returns the rewritten statements too, which name the hidden operands.
# Compiled once: for a kernel's own type this large function was compiled
# again for every program, and what it calls does the work on the tables.
Base.@nospecializeinfer function _ad_na_program(
        @nospecialize(kernel::NonAllocatingKernel), @nospecialize(active_selector),
        @nospecialize(exemplars::Tuple))
    original = kernel
    expanded = kernel.f isa _SweptBody ? kernel.f.expanded : ()
    swept = kernel.f isa _SweptBody ? kernel.ast : nothing
    kernel = _ad_na_ordered(kernel)
    # Cache activity and ownership are analyzed with the whole program in
    # scope. Retain each plate's region so its generated reverse can be
    # installed after the cache rewrite, using the rewritten operands. Rules
    # are installed only for a preparation that verifies them (`_pr_marks`):
    # a one-shot derivative differentiates the plates inline.
    plate_reverse = _plate_reverse_enabled() && _pr_marks() !== nothing
    # The bindings of one bound template share their step program's AST
    # (`_NonallocTemplate`); a later one seeds its own caches into the program
    # an earlier one rewrote and compiled, when they seeded alike.
    programs = plate_reverse ? nothing : _ad_na_programs(getfield(kernel, :ast))
    seeded = false
    if programs !== nothing && !_ad_na_programs_empty(programs)
        _ad_na_seed!(kernel, exemplars)
        seeded = true
        program = _ad_na_program_entry(programs,
            (active_selector, _ad_na_seed_signature(getfield(kernel, :caches))))
        program === nothing || return _ad_na_rebound(kernel, program, expanded)
    end
    ast = _inline_plate_programs(kernel.ast;
        expand = plate_reverse ? _ad_na_plate_region : _ad_na_inline_plate)
    ast.head === :function && ast.args[1] isa Expr &&
        ast.args[1].head === :tuple &&
        length(ast.args[1].args) >= 4 &&
        ast.args[1].args[1] === _CONSTANTS_ARG &&
        ast.args[1].args[2] === _CALLABLES_ARG &&
        ast.args[1].args[3] === _CACHES_ARG &&
        ast.args[1].args[4] === _CACHE_APPLY_ARG || throw(ArgumentError(
            "AD preparation over a non-allocating kernel requires the " *
            "unbound step-program form; the kernel AST has an unexpected shape"))
    have_syms = _ad_na_ports(ast)
    length(have_syms) == length(inputs(kernel)) &&
        all(sym -> sym isa Symbol, have_syms) &&
        all(index -> 1 <= index <= length(have_syms),
            _ad_selector_indices(active_selector)) || throw(ArgumentError(
            "AD preparation over a non-allocating kernel requires the " *
            "active selector to name ports among the " *
            "$(length(inputs(kernel))) positional HAVE arguments"))
    # The plate calls of the exemplar run tell which plates take a rule.
    recording = plate_reverse ? _pr_marks().recording : nothing
    record = recording === nothing ? nothing : _PRPlateRecord()
    threw = seeded ? nothing : _ad_na_seed!(kernel, exemplars, record)
    recording === nothing || (recording.threw = threw)
    constants, ops, caches = kernel.constants, kernel.callables, kernel.caches
    length(ops)::Int == length(caches)::Int || throw(ArgumentError(
        "AD preparation over a non-allocating kernel requires aligned " *
        "callables and cache tables; got $(length(ops)) callables and " *
        "$(length(caches)) caches"))
    # Walked again while it finds a step written with active values that it
    # took as inactive; each walk marks more steps, of finitely many.
    active_ports = Set{Symbol}(have_syms[i] for i in _ad_selector_indices(active_selector))
    written = Set{Int}()
    buffers = _ad_na_buffers(ast.args[2], length(ops))
    effects = _StoreMemo()
    stored = _ad_na_stored!(Set{Int}(), buffers, ast.args[2], ops, effects)
    local cache_plan, fold_values, new_stmts
    while true
        tainted = copy(active_ports)
        have_free = Set{Symbol}()
        cache_plan = _ADNASlots(written, buffers, stored, effects)
        fold_values = Any[]
        new_stmts = Any[]
        for stmt in ast.args[2].args
            new_stmt, _, _ = _ad_na_walk(stmt, tainted, have_free, constants, ops, caches,
                                         cache_plan, fold_values)
            push!(new_stmts, new_stmt)
        end
        issubset(cache_plan.writes, written) && break
        union!(written, cache_plan.writes)
    end
    _ad_na_gather_views!(new_stmts, ast.args[1], ops, cache_plan.elided, active_ports)
    ad_caches = _ad_na_caches(kernel, cache_plan, expanded)
    if swept !== nothing && !plate_reverse
        inactive = _runtime_call(setdiff, Set(have_syms), active_ports)::Set
        _ad_ordered_columns!(new_stmts, swept.args[2].args, ops, inactive)
    end
    folded = Int[x.step for x in fold_values]
    fold_values = Any[x.value for x in fold_values]
    ad_constants = isempty(fold_values) ? constants : (constants..., fold_values...)
    rewritten = Expr(:function, deepcopy(ast.args[1]), Expr(:block, new_stmts...))
    # With the rule disabled, keep the original inline AD program without
    # another extraction pass. Only the rule needs plate boundaries after
    # the ownership rewrite.
    if plate_reverse
        # Each generated rule's one-pass tape slot follows the step caches in
        # the cache table, so the backend owns and shadows it with them.
        slots = _PlateTapeSlot[]
        sites = _pr_marks()
        steps = length(caches)::Int     # the closure's type must not name the table's
        function tape_slot(mark)
            slot = _PlateTapeSlot()
            push!(slots, slot)
            push!(sites.slots, mark.ordinal => slot)
            Expr(:ref, _CACHES_ARG, steps + length(slots))
        end
        rewritten = first(_pr_inline_plate_programs(_extract_plate_programs(rewritten),
            (; constants = ad_constants, callables = ops),
            have_syms[_runtime_collect(_ad_selector_indices(active_selector))]; tape_slot, record))
        # Under the `"vector"` setting, a program none of whose plates takes
        # a rule is the one prepared with the generated reverse disabled.
        # A build that found that itself prepares it once (`_pr_prepared_call`).
        isempty(slots) && _plate_reverse_setting() === :vector &&
            (sites.recording === nothing || sites.recording.eligible == 0) &&
            return _with_task_value(_ad_na_program, _PLATE_REVERSE_SCOPE, false,
                                    original, active_selector, exemplars)::NTuple{6,Any}
        ad_caches = (ad_caches..., slots...)
        ops = _pr_site_callables(ops, sites)
    end
    f = _compile_as_written(rewritten)
    program = programs === nothing ? nothing :
        _ad_na_program_store!(programs,
            (active_selector, _ad_na_seed_signature(caches)),
            _ADNAProgram(f, new_stmts, cache_plan, folded, _ExternalizedBodies()))
    f, ad_caches, ad_constants, ops, new_stmts, program
end

# A step folded into the constants table: its index and seeded value.
struct _ADFoldedStep
    step::Int
    value::Any
end

# A differentiated step program without one binding's seeded values: the
# compiled program, its statements, the elided steps, the folded steps in
# constants-table order, and the externalized bodies of its bound values.
struct _ADNAProgram
    f::Any
    stmts::Vector{Any}
    cache_plan::_ADNASlots
    folded::Vector{Int}
    externalized::_ExternalizedBodies
end

# The differentiated programs of the kernels sharing one step-program AST, by
# active selector and seeded cache state. A binding seeds its caches with its
# own data, so a cache its exemplar call did not reach, or reached with
# another type, selects another program. Also the body their exemplar runs
# evaluate (`_ad_exemplar_body`), once one has run.
mutable struct _ADNAPrograms
    const lock::ReentrantLock
    const entries::Dict{Any,_ADNAProgram}
    exemplar::Any
end

_ad_na_programs_empty(p::_ADNAPrograms) = @lock p.lock isempty(p.entries)
_ad_na_program_entry(p::_ADNAPrograms, key) = @lock p.lock get(p.entries, key, nothing)
_ad_na_program_store!(p::_ADNAPrograms, key, program::_ADNAProgram) =
    @lock p.lock get!(p.entries, key, program)

_ad_na_seed_state(slot::Base.RefValue) = (typeof(slot), Core.Typeof(slot[]))
_ad_na_seed_state(slot) = typeof(slot)
_ad_na_seed_signature(caches::Tuple) = Any[_ad_na_seed_state(c) for c in caches]

# The tables of one AST, held weakly: `objectid(ast) => [(weak AST, programs)]`,
# swept now and then as `_structural_cache`'s are.
const _AD_NA_PROGRAMS = Dict{UInt,Vector{Tuple{WeakRef,_ADNAPrograms}}}()
const _AD_NA_PROGRAMS_LOCK = ReentrantLock()
const _AD_NA_PROGRAMS_ADDED = Ref(0)

function _ad_na_programs(ast::Expr)
    id = objectid(ast)
    @lock _AD_NA_PROGRAMS_LOCK begin
        bucket = get!(Vector{Tuple{WeakRef,_ADNAPrograms}}, _AD_NA_PROGRAMS, id)
        for (ref, programs) in bucket
            ref.value === ast && return programs
        end
        programs = _ADNAPrograms(ReentrantLock(), Dict{Any,_ADNAProgram}(), nothing)
        push!(bucket, (WeakRef(ast), programs))
        if (_AD_NA_PROGRAMS_ADDED[] += 1) % 256 == 0
            for (k, b) in _AD_NA_PROGRAMS
                filter!(e -> e[1].value !== nothing, b)
                isempty(b) && delete!(_AD_NA_PROGRAMS, k)
            end
        end
        programs
    end
end

# A later binding's differentiated program: the shared one over this kernel's
# constants, its own copies of the seeded caches and its own folded values.
function _ad_na_rebound(kernel::NonAllocatingKernel, program::_ADNAProgram, expanded)
    constants, ops, caches = kernel.constants, kernel.callables, kernel.caches
    ad_caches = _ad_na_caches(kernel, program.cache_plan, expanded)
    fold_values = Any[_ad_na_folded_value(caches[step], step, ops[step])
                      for step in program.folded]
    ad_constants = isempty(fold_values) ? constants : (constants..., fold_values...)
    program.f, ad_caches, ad_constants, ops, program.stmts, program
end

# Prepared kernel types can encode an entire model. Keep function names and
# source locations without printing those types in every stack frame.
function _ad_exemplar_exception(err, bt)
    frames = [Base.StackTraces.StackFrame(f.func, f.file, f.line) for f in stacktrace(bt)]
    CapturedException(err, Base.process_backtrace(frames))
end

# An exemplar run: one evaluation of a non-allocating kernel for what its steps
# leave in their slots. Preparation and a table renewal (`_ad_renew_table!`)
# read the types, shapes and folded values from there. No later call enters this
# code, so it is made for little compile time, not for speed:
#
# - The interpreter runs the kernel's body (`_once_program`).
# - The body holds only the steps that fill a slot or that one of those reads
#   (`_ad_slot_statements!`). The kernel's value is not asked for: the sums of a
#   log density, say, run and compile no code here.
# - `fresh!` compiles each step without the code that refills an existing buffer,
#   which the kernel's own driver compiles beside the first evaluation
#   (`cache_apply`), and at a lower optimization level. Julia takes the level from
#   the module that defines the compiled code. The kernel itself is compiled as
#   usual when it is called.
#
# Every step stores a new result in its slot, whatever the slot held. A plate
# keeps the kernel's own driver: its slot holds the storage its cells run in,
# which that driver sets up and the differentiated program copies.
module _ADExemplarRun
Base.Experimental.@compiler_options optimize=1
using ..ReactiveKernels: RuntimeGeneratedFunctions, _AuthoredPlateOp,
    _native_body_call_expr, _operand_fields

struct Driver{A}
    cache_apply::A
    # Where the run notes the operands of the body's plate calls, if it does
    # (`_PRPlateRecord`).
    visits::Union{Nothing,Vector{Dict{UInt,Tuple}}}
end
# As in the kernel's driver, the operands are packed in the caller, which keeps
# the types of forwarded functions, and passed on one by one.
@inline (::Driver)(slot::Base.RefValue, op, args::Vararg{Any,N}) where {N} =
    fresh!(slot, op, args)
@generated (driver::Driver)(slot::Base.RefValue, op::_AuthoredPlateOp,
                            args::Vararg{Any,N}) where {N} = quote
    $(Expr(:meta, :inline))
    getfield(driver, :cache_apply)(slot, op, $((:(getfield(args, $i)) for i in 1:N)...))
end
@generated fresh!(slot::Base.RefValue, op::F, args::Tuple) where {F} = quote
    $(Expr(:meta, :noinline))
    slot[] = op($(_operand_fields(args)...))
end

# A step of an interpreted body. One method, compiled once, enters `fresh!`,
# which is compiled when the step is reached: the arm of a choice the exemplar
# does not take compiles nothing.
Base.@nospecializeinfer @noinline step!(
        @nospecialize(driver::Driver), @nospecialize(slot::Base.RefValue),
        @nospecialize(op), @nospecialize(args...)) =
    op isa _AuthoredPlateOp ? getfield(driver, :cache_apply)(slot, op, args...) :
    fresh!(slot, op, args)

# The rest is for a compiled body.
#
# Compiling both arms of a choice otherwise compiles the array loops of
# fresh! even for steps the exemplar never reaches. Let inference see the
# result type, but share the call site so fresh! compiles on first use.
# Pay that dispatch only in conditional steps of the sizing evaluation.
@inline branch!(::Driver, slot::Base.RefValue, op, args::Vararg{Any,N}) where {N} =
    deferred!(slot, op, args)
@noinline deferred!(slot::Base.RefValue, @nospecialize(op), @nospecialize(args::Tuple)) =
    fresh!(slot, op, args)
@inline branch!(driver::Driver, slot::Base.RefValue, op::_AuthoredPlateOp,
                args::Vararg{Any,N}) where {N} = driver(slot, op, args...)

@generated run(f::F, tables, args::Tuple) where {F} = quote
    $(Expr(:meta, :noinline))
    $(_native_body_call_expr(F, :f, Any[:tables, _operand_fields(args)...]))
end
end

# Instrument the sizing body in one pass. Keep the kernel's own function
# when no call changes, and leave the shared program and its guards intact.
# `enter` names the method of `_ADExemplarRun` that a step calls instead of the
# driver: `:step!` in an interpreted body, but not in its loops, which are
# compiled, and `:branch!` in a choice of compiled code.
Base.@nospecializeinfer function _ad_exemplar_expr!(
        calls::Vector{Vector{Any}}, @nospecialize(node), enter::Union{Nothing,Symbol})
    # Two statements: see "An `Expr` is rebuilt" in construction_iteration.jl.
    node isa Expr || return node
    node.head === :quote && return node
    call = node.head === :(=) ? node.args[2] : node
    if call isa Expr && call.head === :call && first(call.args) isa _PlateProgram
        return _pr_noting_plate!(calls, node, call)
    end
    enter === :step! && node.head in (:for, :while) && (enter = nothing)
    choice = node.head === :if || node.head === :elseif ||
             node.head === :&& || node.head === :||
    args = node.args
    for (i, arg) in enumerate(node.args)
        changed = _ad_exemplar_expr!(calls, arg, choice && i > 1 ? something(enter, :branch!) : enter)
        changed === arg && continue
        args === node.args && (args = copy(args))
        args[i] = changed
    end
    if enter !== nothing && node.head === :call && first(args) === _CACHE_APPLY_ARG
        return Expr(:call, GlobalRef(_ADExemplarRun, enter), args...)
    end
    args === node.args ? node : Expr(node.head, args...)
end

# The statements of `node` a sizing run needs, or `nothing`: those that reach a
# slot or may store into an array, those that assign a name such a statement
# reads, and those that assign none, such as a check of the arguments. `read`
# collects the names read by the statements after `node`, and `slots` holds the
# names of the slots. A `return` stays, without its value, since one before the
# end keeps the statements after it from running. A name a statement assigns may
# be assigned before it as well, so it stays in `read`.
_ad_slot_statements!(read::Set{Symbol}, node, slots::Set{Symbol}) = nothing
function _ad_slot_statements!(read::Set{Symbol}, node::Expr, slots::Set{Symbol})
    if node.head === :block
        kept = Any[]
        for arg in Iterators.reverse(node.args)
            statement = _ad_slot_statements!(read, arg, slots)
            statement === nothing || push!(kept, statement)
        end
        return isempty(kept) ? nothing : Expr(:block, reverse!(kept)...)
    end
    if node.head in (:if, :elseif) && !_ad_fills(node.args[1], slots)
        arms = Any[_ad_slot_statements!(read, arm, slots) for arm in node.args[2:end]]
        all(isnothing, arms) && return nothing
        _program_each_symbol(name -> push!(read, name), node.args[1])
        return Expr(node.head, node.args[1], Any[something(arm, Expr(:block)) for arm in arms]...)
    end
    if node.head in (:return, :(=)) && !_ad_fills(node, slots)
        node.head === :return && return Expr(:return, nothing)
        isdisjoint(_program_bound!(Set{Symbol}(), node), read) && return nothing
    end
    _program_each_symbol(name -> push!(read, name), node; declarations = false)
    node
end

# Whether `node` reaches one of `slots` or may store into an array, in a plate
# as well.
_ad_fills(node, slots::Set{Symbol}) =
    _nonalloc_has_store(node) || _ad_reaches_slot(node, slots)
_ad_reaches_slot(node, slots::Set{Symbol}) = false
_ad_reaches_slot(name::Symbol, slots::Set{Symbol}) = name in slots
_ad_reaches_slot(program::_PlateProgram, slots::Set{Symbol}) =
    _ad_fills(program.ast.args[2], slots)
_ad_reaches_slot(node::Expr, slots::Set{Symbol}) =
    node.head !== :quote && any(arg -> _ad_reaches_slot(arg, slots), node.args)

# `ast` without the statements only its value needs.
function _ad_sizing_program(ast::Expr)
    ast = _loops_apart(ast)
    slots = Set{Symbol}((_CACHES_ARG, _CACHE_APPLY_ARG))
    for statement in ast.args[2].args      # the lanes
        Meta.isexpr(statement, :(=), 2) && _cache_slot(statement.args[2]) !== nothing &&
            _program_bound_target!(slots, statement.args[1])
    end
    body = _ad_slot_statements!(Set{Symbol}(), ast.args[2], slots)
    Expr(ast.head, ast.args[1], something(body, Expr(:block)))
end

# The body every exemplar run of a kernel evaluates: the kernel's own steps for
# its slots, with a note of its operands before each plate call where a run asks
# for them. The runs that do not ask, a table renewal's among them, evaluate the
# same body. The kernel's plates are compiled as the kernel compiles them, and
# shared with it. A kernel whose code a package image keeps (`_compiles_here`),
# or whose body holds a loop that cannot leave it, has it compiled (`compiled`).
struct _ADExemplarBody
    f::Any
    calls::Vector{Vector{Any}}   # the operand expressions of each plate call
    compiled::Bool
end
Base.@nospecializeinfer function _ad_exemplar_body(@nospecialize(kernel::NonAllocatingKernel))
    ast = getfield(kernel, :ast)::Expr
    programs = _ad_na_programs(ast)
    @lock programs.lock begin
        programs.exemplar === nothing || return programs.exemplar::_ADExemplarBody
        f, calls, once = getfield(kernel, :f), Vector{Any}[], nothing
        if _compiles_here(f)
            body = _ad_sizing_program(_ad_exemplar_expr!(calls, ast, :step!))
            once = _once_program(_nonallocating_body(body))
        end
        if once === nothing && _native_generated_function(f) isa RuntimeGeneratedFunction
            body = _ad_exemplar_expr!(empty!(calls), ast, nothing)
            body === ast || (f = compile(_nonallocating_body(body)))
        end
        programs.exemplar = _ADExemplarBody(something(once, f), calls, once === nothing)
    end
end

# With a `record`, the run fills it with the plate calls it makes.
Base.@nospecializeinfer function _ad_exemplar_run!(
        @nospecialize(kernel::NonAllocatingKernel), @nospecialize(args::Tuple), record = nothing)
    length(args) == length(getfield(kernel, :inputs)) || throw(MethodError(kernel, args))
    S = last(typeof(kernel).parameters)
    S === Nothing || args isa S || _nonallocating_argument_types_error(kernel, S, args)
    body = _ad_exemplar_body(kernel)
    record === nothing || _pr_begin_record!(record, body.calls)
    driver = _ADExemplarRun.Driver(getfield(kernel, :cache_apply),
                                   record === nothing ? nothing : record.visits)
    entries = (getfield(kernel, :constants), getfield(kernel, :callables),
               getfield(kernel, :caches), driver)
    tables = _kernel_new_instance(_NonallocTables{map(typeof, entries)...}, entries)
    body.compiled ? _ADExemplarRun.run(body.f, tables, args) : _run_once(body.f, tables, args...)
    nothing
end

# Seed the primal caches with one call at the exemplars. Preparation needs the
# exemplars' types and shapes, not a point where the program evaluates: a call
# that throws (an ODE that does not integrate at the exemplar, a domain error)
# leaves the steps it did not reach unseeded, exactly as an untaken branch
# leaves its steps, and `_ad_na_walk` already gives those their allocating
# call, or a zero-capacity buffer the driver does not keep. Every step it did
# reach holds a result of the exemplars, and a step that threw stored nothing.
# Unreached steps may allocate on later calls. Where Enzyme can lose the
# allocating broadcast, the derivative stops there instead. What only the
# value needs is not evaluated, so a throw there does not warn.
# An interrupt is not the program's error: it is rethrown.
# Returns what the program threw, as `Some(error)`, or `nothing`.
Base.@nospecializeinfer function _ad_na_seed!(@nospecialize(kernel::NonAllocatingKernel),
                                              @nospecialize(exemplars::Tuple), record = nothing)
    try
        _ad_exemplar_run!(kernel, exemplars, record)
        return nothing
    catch err
        err isa InterruptException && rethrow()
        cost = _AD_NEW_ARRAY_LOST[] ?
            "The loaded Enzyme does not report the repair `noinline_replaced_calls`. " *
            "An Enzyme derivative stops with a `NewArrayGradientError` if a broadcast " *
            "needs a new array instead of filling its buffer." :
            "Operations that evaluation did not reach may allocate on each gradient call."
        @warn "Non-allocating AD preparation evaluates the program once at " *
              "the exemplar to give its operations reusable buffers, and the " *
              "program threw there. The preparation continues. " * cost *
              " Prepare at a point where the program evaluates for its buffers to be reused." exception = _ad_exemplar_exception(err, catch_backtrace())
        return Some{Any}(err)
    end
end

_ad_na_inline_plate(node, call, declared) = _inline_plate_program(call, declared)

function _ad_na_plate_region(node, call, declared)
    program = first(call.args)::_PlateProgram
    _plate_block(_inline_plate_program(call, declared), nothing, program.axes)
end

# Compiled once, as the method for a `PreparedKernel` is.
Base.@nospecializeinfer function _ad_kernel_call(
        @nospecialize(kernel::NonAllocatingKernel), @nospecialize(args::Tuple),
        ::Val{I}, @nospecialize(splitting = nothing)) where {I}
    f, ad_caches, ad_constants, ad_callables, stmts, program =
        _ad_na_program(kernel, I, args)
    ad_callables = _ad_call_table(ad_callables)
    driver = _ad_na_cache_driver(kernel.cache_apply)
    # A cacheless step program still carries the positional cache-table ABI,
    # but asking the backend to shadow `Tuple{Nothing,...}` marks a ghost-only
    # type differentiable. Keep that inert table Constant; any retained slot
    # still uses Cache so the backend owns and shadows its mutable storage.
    cache_context = all(isnothing, ad_caches) ?
        DifferentiationInterface.Constant(ad_caches) :
        DifferentiationInterface.Cache(ad_caches)
    # Bound and folded values cross as hidden operands, not as fields of the
    # differentiated callable: a callable holding them must be proven readonly
    # by a plain reverse backend, which fails once one reaches an opaque call
    # such as BLAS `gemv`. Views cross as owning copies and numbers leave the
    # table too, exactly as for the dataflow call.
    externalized, values = _externalize_bound_array_call(
        f, ad_constants, ad_callables; materialize_view_copies = true,
        externalize_scalars = true,
        body_memo = program === nothing ? nothing : program.externalized)
    # A large program is differentiated in pieces (ad_split.jl), whose sizes
    # are read from the body at the types the backend meets it with.
    memo = program === nothing ? nothing : program.externalized
    active = 4 .+ _ad_selector_indices(I)
    operands = (ad_caches, driver, args...)
    if externalized === nothing
        f = _ad_split_body!(memo, f, (ad_constants, ad_callables, operands...), active, splitting)
        return _ADNonAllocatingKernelCall{I,false,typeof(f),typeof(ad_constants),
                                          typeof(ad_callables),typeof(driver)}(
            f, ad_constants, ad_callables, driver), (cache_context,)
    end
    externalized = _ad_split_externalized(memo, externalized, values, operands, active, splitting)
    packed, pack = _pack_named_hidden_operands(
        externalized, values,
        _ad_na_slot_names(stmts, _externalized_slots(externalized)), ad_constants)
    _ADNonAllocatingKernelCall{I,true,typeof(packed),Nothing,Nothing,
                               typeof(driver)}(
        packed, nothing, nothing, driver), (pack..., cache_context)
end

@generated function (call::_ADKernelCall{I})(
        active, contexts::Vararg{Any,N}) where {I,N}
    indices = _ad_selector_indices(I)
    input_count = N + length(indices)
    all(index -> 1 <= index <= input_count, indices) || return :(throw(
        ArgumentError("invalid active input selector $I for an RK AD call " *
                      "with $input_count inputs")))
    arguments = Any[]
    context_index = 1
    for input_index in 1:input_count
        active_position = findfirst(==(input_index), indices)
        if active_position !== nothing
            push!(arguments, I isa Int ? :active :
                  :(_ad_active_value(getfield(active, $active_position))))
        else
            push!(arguments, :(getfield(contexts, $context_index)))
            context_index += 1
        end
    end
    # Inline the positional adapter as well as its generated body, so hidden
    # readonly operands do not get repacked beside the active point.
    :(Base.@inline call.kernel($(arguments...)))
end

# The trailing context is the owned AD cache tuple, preceded by the hidden
# operand pack when `H`; the leading contexts restore the inactive HAVE
# arguments around the active one, exactly as above.
@generated function (call::_ADNonAllocatingKernelCall{I,H,F})(
        active, contexts::Vararg{Any,N}) where {I,H,F,N}
    indices = _ad_selector_indices(I)
    input_count = N + length(indices) - (H ? 2 : 1)
    all(index -> 1 <= index <= input_count, indices) || return :(throw(
        ArgumentError("invalid active input selector $I for an RK " *
                      "non-allocating AD call with $input_count inputs")))
    arguments = Any[]
    context_index = 1
    for input_index in 1:input_count
        active_position = findfirst(==(input_index), indices)
        if active_position !== nothing
            push!(arguments, I isa Int ? :active :
                  :(_ad_active_value(getfield(active, $active_position))))
        else
            push!(arguments, :(getfield(contexts, $context_index)))
            context_index += 1
        end
    end
    # The packed externalized program forwards its operands to the generated
    # body without the RGF vararg wrapper itself; inline it as `_ADKernelCall`
    # inlines its kernel.
    H && return :(Base.@inline call.f(
        getfield(contexts, $N), call.cache_apply, $(arguments...),
        getfield(contexts, $(N - 1))))
    # Enter the program without the RGF vararg wrapper: once its operands (the
    # two tables, caches and driver plus every HAVE port) pass 32, the
    # wrapper's one-tuple splat stays a dynamic `Core._apply_iterate`, and
    # native Reverse rejects the constant HAVE arrays stored there beside the
    # shadowed caches (`_native_body_call_expr`).
    return _differentiated_body_call_expr(F, :(call.f),
        Any[:(call.constants), :(call.callables), :(getfield(contexts, $N)),
            :(call.cache_apply), arguments...])
end

# The hidden operands in their original order; the cache context follows them.
_ad_hidden_operands(::_ADNonAllocatingKernelCall{I,true}, values) where {I} =
    Tuple(first(values))

# The checks of a kernel's ports below read its plan and its ports, which have
# one type for every kernel. They are compiled once, not once per kernel type:
# the ports as a vector, the active ones as positions.
Base.@nospecializeinfer _ad_plan(@nospecialize(kernel::_ADKernel)) =
    getfield(kernel, :plan)::Plan
Base.@nospecializeinfer _ad_have_ports(@nospecialize(kernel::_ADKernel)) =
    _value_vector(getfield(kernel, :inputs))
Base.@nospecializeinfer _ad_want_ports(@nospecialize(kernel::_ADKernel)) =
    _value_vector(getfield(kernel, :outputs))
_ad_selector_positions(index::Int) = Int[index]
Base.@nospecializeinfer function _ad_selector_positions(@nospecialize(indices::Tuple))
    positions = Int[]
    for k in 1:nfields(indices)
        push!(positions, getfield(indices, k)::Int)
    end
    positions
end

Base.@nospecializeinfer function _ad_active_index(@nospecialize(kernel::_ADKernel), active::Symbol)
    ports = _ad_have_ports(kernel)
    matches = _positions_of(input -> input.name === active, ports)
    if isempty(matches)
        index = _have_alias_index(_ad_plan(kernel).graph, ports, active)
        index === nothing || return index
    end
    isempty(matches) && throw(ArgumentError(
        "active port :$active is not in the selected HAVE boundary " *
        "$(_tuple(input.name for input in ports))"))
    length(matches) == 1 || throw(ArgumentError(
        "active port name :$active is ambiguous in the selected HAVE boundary"))
    _ad_alias_index(kernel, only(matches))
end

Base.@nospecializeinfer function _ad_alias_index(@nospecialize(kernel::_ADKernel), index::Int)
    g = _ad_plan(kernel).graph
    ports = _ad_have_ports(kernel)
    id = canon_id(g, ports[index].id)
    representative = get(_alias_representatives(g), id, id)
    mapped = findfirst(v -> canon_id(g, v.id) == representative, ports)
    mapped === nothing ? index : mapped
end

function _ad_active_index(kernel::_ADKernel, active::Value)
    graph = kernel.plan.graph
    owned = get(graph.values, active.id, nothing)
    if owned === nothing || typeof(owned) !== typeof(active) ||
       owned.id != active.id || owned.name !== active.name
        throw(ArgumentError(
            "active Value $(active) does not belong to the selected kernel graph"))
    end
    active_id = canon_id(graph, only(_alias_bound_ports(kernel.plan, Value[active])).id)
    matches = _positions_of(input -> canon_id(graph, input.id) == active_id,
                            inputs(kernel))
    isempty(matches) && throw(ArgumentError(
        "active Value $(active) is not in the selected HAVE boundary"))
    length(matches) == 1 || throw(ArgumentError(
        "active Value $(active) is ambiguous in the selected HAVE boundary"))
    _ad_alias_index(kernel, only(matches))
end

function _ad_active_index(::_ADKernel, active)
    throw(ArgumentError(
        "active must identify a selected HAVE port by Symbol or Value; got " *
        string(typeof(active))))
end

Base.@nospecializeinfer function _ad_active_selector(
        @nospecialize(kernel::_ADKernel), @nospecialize(active::Tuple))
    nfields(active) == 0 && throw(ArgumentError(
        "active tuple must identify at least one selected HAVE port"))
    indices = Int[]
    for k in 1:nfields(active)
        push!(indices, _ad_active_index(kernel, getfield(active, k))::Int)
    end
    allunique(indices) || throw(ArgumentError(
        "active tuple names the same selected HAVE port more than once: " *
        string(active)))
    _tuple(indices)
end

Base.@nospecializeinfer _ad_active_selector(
        @nospecialize(kernel::_ADKernel), @nospecialize(active)) =
    _ad_active_index(kernel, active)

function _ad_validate_unique_haves(spec::KernelSpec)
    haves = inputs(spec)
    first_name = Dict{ValueId,Symbol}()
    aliases = Pair{Symbol,Symbol}[]
    for input in haves
        id = input.id
        if haskey(first_name, id)
            push!(aliases, first_name[id] => input.name)
        else
            first_name[id] = input.name
        end
    end
    isempty(aliases) || throw(ArgumentError(
        "AD preparation requires unique default HAVE ports; " *
        "duplicate boundaries: " *
        join((":$(left) aliases :$(right)" for (left, right) in aliases), ", ")))
    nothing
end

# Every value of the kernel's graph that some recipe reachable from the active
# HAVE ports produces, the active ports included. Include the selected plan's
# recipes: lowering can introduce intermediate values and producers absent
# from the source graph. Retain all graph recipes as well, so the closure
# conservatively covers alternate producers and active-derived HAVE cuts.
Base.@nospecializeinfer function _ad_active_downstream(
        @nospecialize(kernel::_ADKernel), @nospecialize(active_selector))
    plan = _ad_plan(kernel)
    graph = plan.graph
    ports = _ad_have_ports(kernel)
    downstream = Set{ValueId}()
    for index in _ad_selector_positions(active_selector)::Vector{Int}
        push!(downstream, canon_id(graph, ports[index].id))
    end
    changed = true
    while changed
        changed = false
        for recipe in Iterators.flatten((graph.recipes, plan.recipes))
            _any_of(in(downstream), _operand_ids(graph, recipe.inputs)) || continue
            for output in recipe.outputs
                id = canon_id(graph, output.id)
                if !(id in downstream)
                    push!(downstream, id)
                    changed = true
                end
            end
        end
    end
    downstream
end

# Positions, among `positions` of the kernel's WANT outputs, of the ports no
# active HAVE port reaches: bound data alone, inactive HAVE values alone, or
# an inactive HAVE port itself. Their derivative is identically zero.
function _ad_constant_outputs(kernel::_ADKernel, active_selector, positions)
    isempty(positions) && return ()
    graph = kernel.plan.graph
    downstream = _ad_active_downstream(kernel, active_selector)
    Tuple(position for position in positions
          if !(canon_id(graph, outputs(kernel)[position].id) in downstream))
end

# The values computable from `available` (canonical ids): a recipe of the
# kernel's graph or of its selected plan computes its outputs once every one of
# its inputs is available. One pass over the recipes and their readers.
function _ad_computable(plan::Plan, available::Set{ValueId})
    graph = plan.graph
    available = copy(available)
    recipes = collect(Recipe, Iterators.flatten((graph.recipes, plan.recipes)))
    missing_inputs = zeros(Int, length(recipes))
    readers = Dict{ValueId,Vector{Int}}()
    ready = Int[]
    for (position, recipe) in pairs(recipes)
        needed = Set{ValueId}(_operand_ids(graph, recipe.inputs))
        for id in needed
            id in available && continue
            missing_inputs[position] += 1
            push!(get!(Vector{Int}, readers, id), position)
        end
        missing_inputs[position] == 0 && push!(ready, position)
    end
    while !isempty(ready)
        recipe = recipes[pop!(ready)]
        for output in recipe.outputs
            id = canon_id(graph, output.id)
            id in available && continue
            push!(available, id)
            for position in get(readers, id, ())
                (missing_inputs[position] -= 1) == 0 && push!(ready, position)
            end
        end
    end
    available
end

# A HAVE value that the active value determines is not constant model data: it
# is an active-derived boundary cut. Marking it Constant would sever a real
# derivative. The caller must instead derive it inside the selected kernel or
# use DifferentiationInterface directly with an explicit Cache contract.
#
# Determined means computable, not reachable: the port can be computed from the
# other HAVE ports with an active one among them, and not from the inactive
# ones alone. A graph that holds two coordinates of one quantity links its
# inputs through recipes that need the port itself: a Beta law's `b` is
# `precision * (1 - mu)`, and both of those read `b`; a location-scale law's
# observation is `location + scale * z`, and `z` reads the observation. Such a
# port is reachable from the active one and is still an input of its own, so
# holding it constant severs nothing.
Base.@nospecializeinfer function _ad_validate_constant_boundary(
        @nospecialize(kernel::_ADKernel), @nospecialize(active_selector))
    plan = _ad_plan(kernel)
    graph = plan.graph
    have = _ad_have_ports(kernel)
    active_indices = _ad_selector_positions(active_selector)::Vector{Int}
    active_inputs = have[active_indices]
    # Reachability is the cheaper, wider test: only a port it names can be
    # computable from an active one.
    downstream = _ad_active_downstream(kernel, active_selector)
    ports = Dict{Int,ValueId}(index => canon_id(graph, input.id)
                              for (index, input) in pairs(have))

    derived = Symbol[]
    for (index, input) in pairs(have)
        index in active_indices && continue
        ports[index] in downstream || continue
        others = Set{ValueId}(id for (other, id) in ports if other != index)
        inactive = Set{ValueId}(id for (other, id) in ports
                                if other != index && !(other in active_indices))
        ports[index] in _ad_computable(plan, others) &&
            !(ports[index] in _ad_computable(plan, inactive)) &&
            push!(derived, input.name)
    end
    active_names = join((":" * string(input.name) for input in active_inputs), ", ")
    isempty(derived) || throw(ArgumentError(
        "inactive HAVE port$(length(derived) == 1 ? "" : "s") " *
        join((":" * string(name) for name in derived), ", ") *
        " $(length(derived) == 1 ? "is" : "are") transitively downstream of " *
        "active port$(length(active_indices) == 1 ? "" : "s") $active_names " *
        "and cannot be treated as " *
        "DifferentiationInterface.Constant; derive active-dependent values " *
        "inside the selected kernel, or use an explicit DI Cache boundary"))
    nothing
end

_ad_differentiable_value(::AbstractFloat) = true
_ad_differentiable_value(value::AbstractArray) =
    eltype(typeof(value)) <: AbstractFloat
_ad_differentiable_value(value::Tuple) =
    !isempty(value) && all(_ad_differentiable_value, value)
_ad_differentiable_value(value::NamedTuple) =
    !isempty(value) && all(_ad_differentiable_value, values(value))
_ad_differentiable_value(::Any) = false

# Positions, among a prepared kernel's WANT outputs, of the one differentiated
# scalar objective of a gradient, Hessian-vector product or third-order
# derivative and of the retained outputs named by `retain` (in that order).
# Without `retain` the kernel must have exactly one WANT, the objective.
# Pullbacks and pushforwards differentiate every selected WANT instead.
Base.@nospecializeinfer function _ad_output_positions(
        @nospecialize(kernel::_ADKernel), @nospecialize(retain::Tuple))
    names = _tuple(output.name for output in _ad_want_ports(kernel))
    if isempty(retain)
        length(names) == 1 || throw(ArgumentError(
            "a gradient, Hessian-vector product or third-order derivative " *
            "differentiates exactly one selected scalar WANT port; got " *
            string(names) * " (pullbacks and pushforwards accept several)"))
        return 1, ()
    end
    retained = map(retain) do name
        name isa Symbol || throw(ArgumentError(
            "retain entries must be WANT port names; got $(repr(name))"))
        position = findfirst(==(name), names)
        position === nothing && throw(ArgumentError(
            "retained port :$name is not a selected WANT port $names"))
        position
    end
    allunique(retained) || throw(ArgumentError(
        "retain names the same WANT port more than once: $retain"))
    objective = Tuple(i for i in eachindex(names) if !(i in retained))
    length(objective) == 1 || throw(ArgumentError(
        "AD preparation with retained outputs requires exactly one other " *
        "selected WANT port, the differentiated objective; got " *
        string(Tuple(names[i] for i in objective))))
    only(objective), retained
end

# The objective's type, inferred for the exemplar's argument types without
# running the kernel. Running a prepared kernel only to learn that type
# compiles its whole native primal, which a gradient-only caller never calls;
# for a large partition program that compile was about 30% of preparing its
# sampler (frozen Atlas, snag `frozen-atlas-fir-2d4269a6`). Inference is sound,
# so a `Number` it proves holds for every call with these argument types.
# Validation runs the exemplar for any other result, and always for a
# `NonAllocatingKernel`, whose first call seeds its caches. A call that throws
# falls back to inference (`_ad_exemplar_objective_type`).
Base.@nospecializeinfer function _ad_inferred_objective_type(
        @nospecialize(kernel::PreparedKernel), @nospecialize(args::Tuple),
        objective::Int, @nospecialize(retain::Tuple))
    T = Base._return_type(kernel, Tuple{Any[Core.Typeof(arg) for arg in args]...})
    isempty(retain) && return T
    T isa DataType && T <: Tuple && !Base.isvatuple(T) &&
        objective <= fieldcount(T) || return Any
    fieldtype(T, objective)
end
Base.@nospecializeinfer _ad_inferred_objective_type(
    @nospecialize(kernel), @nospecialize(args::Tuple), objective::Int,
    @nospecialize(retain::Tuple)) = Any

# The objective's type observed by one call at the exemplar. A program that
# throws there (an ODE that does not integrate at the exemplar) has no observed
# type, but the exemplar is a type/shape exemplar, not a point where the
# program must evaluate: inference over the exemplar types then decides, as it
# already does without a call for a `PreparedKernel`. Only when inference does
# not prove a `Number` either is the objective unchecked, and preparation
# refuses, naming both ways out; the program's own error is the cause.
function _ad_exemplar_objective_type(kernel::_ADKernel, args::Tuple,
                                     objective::Int, retain::Tuple)
    value = try
        kernel(args...)
    catch err
        err isa InterruptException && rethrow()
        T = Base._return_type(kernel, Tuple{Any[Core.Typeof(arg) for arg in args]...})
        isempty(retain) || (T = T isa DataType && T <: Tuple && !Base.isvatuple(T) &&
            objective <= fieldcount(T) ? fieldtype(T, objective) : Any)
        T !== Union{} && T <: Number && return T
        throw(ArgumentError(
            "AD gradient preparation checks that the objective :" *
            "$(outputs(kernel)[objective].name) is a scalar Number by " *
            "evaluating the kernel at the exemplar, because neither its " *
            "declared type nor inference proves one, and the kernel threw " *
            "there (the cause below). Declare the objective's type, for " *
            "example `$(outputs(kernel)[objective].name)::Float64`, or " *
            "prepare at a point where the program evaluates"))
    end
    isempty(retain) ? typeof(value) : typeof(value[objective])
end

Base.@nospecializeinfer function _ad_validate_kernel(
        @nospecialize(kernel::_ADKernel), @nospecialize(active_selector),
        @nospecialize(args::Tuple); scalar_output::Bool = true,
        @nospecialize(retain::Tuple = ()))
    have = _ad_have_ports(kernel)
    nfields(args) == length(have) || throw(ArgumentError(
        "selected HAVE boundary expects $(length(have)) values " *
        "$(_tuple(input.name for input in have)); got $(nfields(args))"))

    if scalar_output
        objective = first(_ad_output_positions(kernel, retain))::Int
        output = _ad_want_ports(kernel)[objective]
        output_type = valtype(output)
        if !(output_type <: Number)
            inferred = isconcretetype(output_type) ? Any :
                _ad_inferred_objective_type(kernel, args, objective, retain)
            observed_type = if isconcretetype(output_type)
                output_type
            elseif inferred !== Union{} && inferred <: Number
                inferred
            else
                _ad_exemplar_objective_type(kernel, args, objective, retain)
            end
            observed_type <: Number || throw(ArgumentError(
                "AD gradient preparation requires a scalar Number objective; " *
                ":$(output.name) has declared type $output_type and exemplar " *
                "result type $observed_type"))
        end
    end

    for active_index in _ad_selector_positions(active_selector)::Vector{Int}
        active = have[active_index]
        value = getfield(args, active_index)
        _ad_differentiable_value(value)::Bool || throw(ArgumentError(
            "active HAVE port :$(active.name) received non-differentiable " *
            "exemplar type $(typeof(value)); expected " *
            "floating-point scalar, array, tuple, or NamedTuple storage"))
    end

    _ad_validate_constant_boundary(kernel, active_selector)
    nothing
end

# Inactive operands that cross the backend as one `Constant` context each.
# Every inactive HAVE port is one, beside the packed hidden operands
# (`_PackedOperandCall`), so a kernel with many HAVE ports, such as an RKPPL
# cell that reads many shared values, reached 32 contexts. From 32,
# DifferentiationInterface maps its contexts with Base's unspecialized `map`
# and Enzyme's `autodiff` re-splats its annotations past Julia's 32-element
# limit. A nested derivative runs those calls inside the differentiated code
# (`_ADDirectionalDerivative` for reverse over forward, DI's inner gradient for
# forward over reverse), where the heap tuple stores the constant operands
# beside the active point: plain Enzyme refuses that
# (`EnzymeRuntimeActivityError`, snag `varyingsource3-b-82246291`). Past this
# many, the plain values cross as one `Constant` tuple instead, which
# `_ADPackedOperandsCall` unpacks. A third-order derivative prepends six
# contexts and the boxes of retained, seeded or constant ports up to two, so
# 16 keeps every call below the limit; below it the boundary is as before.
const _AD_UNPACKED_OPERANDS = 16

# The ordinals, among the inactive operands, of the plain values that cross
# packed, or `()` when there are at most `_AD_UNPACKED_OPERANDS`. Values that
# already carry a DifferentiationInterface context (an owned `Cache`, a box)
# always cross as themselves.
function _ad_packed_ordinals(I, types::Tuple)
    indices = _ad_selector_indices(I)
    inactive = Any[types[index] for index in eachindex(types) if !(index in indices)]
    plain = _tuple(ordinal for (ordinal, T) in enumerate(inactive)
                  if !(T <: DifferentiationInterface.Context))
    length(plain) > _AD_UNPACKED_OPERANDS ? plain : ()
end

# The context expressions of a differentiated call's inactive operands, for
# the generated functions that build them: `types` are the operand types and
# `operand(index)` reads operand `index`. Values that already carry a
# DifferentiationInterface context wrapper (the non-allocating path's owned
# `Cache`, a box) pass through untouched; raw boundary values become
# `Constant` contexts, or past `_AD_UNPACKED_OPERANDS` one `Constant` tuple.
# The pack leads and every other context keeps its order after it, so the
# boxes appended last stay last.
function _ad_context_exprs(I, types::Tuple, operand)
    indices = _ad_selector_indices(I)
    inactive = [index for index in eachindex(types) if !(index in indices)]
    packed = _ad_packed_ordinals(I, types)
    isempty(packed) && return Any[
        types[index] <: DifferentiationInterface.Context ? operand(index) :
            :(DifferentiationInterface.Constant($(operand(index))))
        for index in inactive]
    pack = Expr(:tuple, (operand(inactive[ordinal]) for ordinal in packed)...)
    Any[:(DifferentiationInterface.Constant($pack));
        Any[operand(inactive[ordinal])
            for ordinal in eachindex(inactive) if !(ordinal in packed)]]
end

_ad_arguments(selector, args) = _ad_arguments(selector, args, nothing)
@generated function _ad_arguments(::Val{I}, args::A, storage::S) where {I,A<:Tuple,S}
    N = fieldcount(A)
    indices = _ad_selector_indices(I)
    all(index -> 1 <= index <= N, indices) || return :(throw(ArgumentError(
        "invalid active input selector $I for $N kernel arguments")))
    contexts = _ad_context_exprs(I, Tuple(A.parameters),
                                 index -> :(getfield(args, $index)))
    point = I isa Int ? :(getfield(args, $I)) : S === Nothing ?
        Expr(:tuple, (:(
            _ad_active_point_component(getfield(args, $index)))
            for index in indices)...) :
        Expr(:tuple, (:(
            _ad_stored_point_component(getfield(storage, $ordinal), getfield(args, $index)))
            for (ordinal, index) in enumerate(indices))...)
    :(_ad_separate_shared_leaves($point), ($(contexts...),))
end

function _ad_resolve(resolver, args::Tuple, kwargs::NamedTuple)
    resolver(args...; kwargs...)
end

# The position of a partition kernel's plan port among its HAVE ports, or
# `nothing`. A differentiated call receives a named-tuple plan behind a
# `_PartitionPlanRef` (plate_partition.jl), never as a by-value aggregate. A body
# that plans reads the port through `_partition_plan_value`; one that does not
# never reads it.
_ad_plan_position(kernel) = nothing
function _ad_plan_position(kernel::PreparedKernel)
    p = getfield(kernel, :plan)::Plan
    for r in p.recipes
        r.op isa _AuthoredPlateCellOp && r.op.plan !== nothing || continue
        return findfirst(v -> v.name === r.op.plan, p.have)
    end
    nothing
end

# `args` with the plan at position `P` behind a reference, decided by type.
@generated function _ad_box_plan(args::A, ::Val{P}) where {A<:Tuple,P}
    P isa Int && 1 <= P <= fieldcount(A) && fieldtype(A, P) <: NamedTuple || return :args
    Expr(:tuple, (i == P ?
        :($(GlobalRef(@__MODULE__, :_PartitionPlanRef))(getfield(args, $i))) :
        :(getfield(args, $i)) for i in 1:fieldcount(A))...)
end

# A prepared operator's resolver: every evaluation boxes the plan as its
# preparation did, without searching the kernel again.
struct _ADPlanBoxing{P,R}
    resolver::R
end
(b::_ADPlanBoxing{P})(args...; kwargs...) where {P} =
    _ad_box_plan(getfield(b, :resolver)(args...; kwargs...), Val(P))

# The plan argument a prepared operator takes for a plan its caller holds behind
# a reference. An operator that boxes its plan takes the reference itself, which
# `_ad_box_plan` passes on unchanged, so a caller that keeps each label's plan in
# one reference (ReactiveKernelsPPL's `_LabelPlans`) copies no plan per call
# (snag `partition-gradie-38d830a4`). Any other operator takes the plan, and so
# does every operator for a plan `_ad_box_plan` never boxes: the `nothing` plan
# of a body with nothing to plan. The choice is by the operator's and the plan's
# types, so it folds at compile time.
_ad_plan_argument(op::PreparedADOperator, ref::_PartitionPlanRef{<:NamedTuple}) =
    getfield(op, :resolver) isa _ADPlanBoxing ? ref : getfield(ref, :plan)
_ad_plan_argument(op::PreparedADOperator, ref::_PartitionPlanRef) = getfield(ref, :plan)
_ad_plan_argument(op, ref::_PartitionPlanRef) = getfield(ref, :plan)
_ad_plan_argument(op, plan) = plan

# A pullback passes its cotangent exemplar `seed`: for array, tuple or NamedTuple
# outputs or several selected WANT ports it differentiates the seeded inner product
# (`_ADSeededCall`), whose port values are kept for `ad_value_and_pullback` when
# `keep_values`.
#
# Compiled once, as the frame of a preparation is (`_prepare_ad_operator`): what
# it calls does the work on the actual types.
Base.@nospecializeinfer function _ad_call(
        @nospecialize(kernel::_ADKernel), @nospecialize(resolved::Tuple), @nospecialize(active);
        scalar_output::Bool = true, @nospecialize(retain::Tuple = ()),
        @nospecialize(seed = nothing), keep_values::Bool = false,
        @nospecialize(splitting = nothing))
    active_selector = _ad_active_selector(kernel, active)
    _ad_validate_kernel(kernel, active_selector, resolved;
                        scalar_output, retain)
    # Looked up when it runs. Inferred here, for no kernel in particular, it
    # brought a version of the lowering it can reach into the image, and this
    # function with it depended on calls other packages add methods to.
    call, external_values = Base.inferencebarrier(_ad_kernel_call)(
        kernel, resolved, Val(active_selector), splitting)
    call = _ad_packed_operands_call(call, active_selector,
        (_ad_box_plan(resolved, Val(_ad_plan_position(kernel)))..., external_values...))
    constant = _ad_constant_outputs(
        kernel, active_selector, _ad_value_positions(kernel, scalar_output, retain))
    if !isempty(constant)
        call, external_values = _ad_constant_outputs_call(
            kernel, call, external_values, resolved, active_selector, constant)
    end
    if !isempty(retain)
        call, external_values = _ad_retaining_call(
            kernel, call, external_values, resolved, active_selector, retain)
    end
    if call isa _ADConstantCall
        seed === nothing || _ad_check_seed(kernel, seed, _ad_call_exemplar(
            call, resolved, external_values, active_selector))
    elseif seed !== nothing && (seed isa Union{AbstractArray,Tuple,NamedTuple} ||
                                length(outputs(kernel)) > 1)
        # A structured cotangent of one port is seeded too: DI's Enzyme
        # pullback broadcasts over the seed, which a NamedTuple refuses.
        call, external_values = _ad_seeded_call(
            kernel, call, external_values, resolved, active_selector, seed,
            keep_values)
    end
    point, contexts = _ad_arguments(Val(active_selector),
        (_ad_box_plan(resolved, Val(_ad_plan_position(kernel)))..., external_values...))
    call, point, contexts, active_selector, external_values
end

# Positions of the WANT outputs whose values leave the differentiated call: the
# retained ones beside a scalar objective, which is always differentiated, or
# every port of a pullback or pushforward.
function _ad_value_positions(kernel::_ADKernel, scalar_output::Bool, retain::Tuple)
    scalar_output || return Tuple(eachindex(outputs(kernel)))
    isempty(retain) ? () : last(_ad_output_positions(kernel, retain))
end

# One evaluation of the call the backend differentiates, at the preparation
# exemplars: the values it returns, of the types it returns them in (bound
# views cross it as owning copies, `_ad_kernel_call`).
function _ad_call_exemplar(call, resolved::Tuple, external_values::Tuple,
                           active_selector)
    point, contexts = _ad_arguments(
        Val(active_selector), (resolved..., external_values...))
    call(point, map(DifferentiationInterface.unwrap, contexts)...)
end

# The kernel call behind a boundary whose plain inactive operands cross as one
# `Constant` tuple (`_AD_UNPACKED_OPERANDS`). `P` are their ordinals among the
# inactive operands. The pack arrives first; this reads each value back by a
# literal field and passes every operand to the wrapped call in its original
# order, as `_PackedOperandCall` does for hidden operands. Outer adapters
# (constant, retained and seeded ports) strip their own boxes before calling it.
struct _ADPackedOperandsCall{P,F}
    call::F
end

@generated function (packed::_ADPackedOperandsCall{P})(
        active, pack, contexts::Vararg{Any,N}) where {P,N}
    operands = Any[]
    next = 1
    for ordinal in 1:(length(P) + N)
        slot = findfirst(==(ordinal), P)
        if slot === nothing
            push!(operands, :(getfield(contexts, $next)))
            next += 1
        else
            push!(operands, :(getfield(pack, $slot)))
        end
    end
    :(Base.@inline getfield(packed, :call)(active, $(operands...)))
end

function _ad_packed_operands_call(call, active_selector, args::Tuple)
    packed = _ad_packed_ordinals(active_selector, map(Core.Typeof, args))
    isempty(packed) && return call
    _kernel_new_instance(_ADPackedOperandsCall{packed,typeof(call)}, (call,))
end

_ad_hidden_operands(packed::_ADPackedOperandsCall, values) =
    _ad_hidden_operands(packed.call, values)

# WANT ports no active HAVE port reaches (`_ad_constant_outputs`). Bound partial
# evaluation folds a port that reads bound data alone into a constant, which
# reaches the differentiated call as one of its hidden `Constant` operands; a
# port that reads inactive HAVE values alone is computed from `Constant`
# contexts. Either way its derivative is identically zero. Returned from the
# differentiated call, it would present constant memory as a differentiable
# output: plain Enzyme Reverse refuses that statically
# (`EnzymeRuntimeActivityError`), and under runtime activity the pullback adds
# its seed into the constant, the prepared kernel's own bound data (snag
# prepare-ad-pullb-8ca897b0). So the differentiated call returns `nothing` in
# those positions, and stores their values, from the same sweep, in a box that
# crosses as its last `Constant` context. The operators fill them back in, with
# zero derivatives. `C` holds their positions among the call's `M` outputs.
struct _ADConstantOutputsCall{C,M,F}
    call::F
end

@generated function (split::_ADConstantOutputsCall{C,M})(
        active, contexts::Vararg{Any,N}) where {C,M,N}
    inner = [:(getfield(contexts, $index)) for index in 1:(N - 1)]
    constant = Expr(:tuple, (:(getfield(values, $index)) for index in C)...)
    varying = Expr(:tuple, (index in C ? :nothing : :(getfield(values, $index))
                            for index in 1:M)...)
    quote
        values = Base.@inline split.call(active, $(inner...))
        getfield(contexts, $N)[] = $constant
        $varying
    end
end

# Every selected WANT port is constant: the derivative is identically zero,
# and no backend runs. Calling it evaluates the port values.
struct _ADConstantCall{F}
    call::F
end

(constant::_ADConstantCall)(active, contexts::Vararg{Any,N}) where {N} =
    Base.@inline constant.call(active, contexts...)

function _ad_constant_outputs_call(kernel::_ADKernel, call, external_values,
                                   resolved::Tuple, active_selector,
                                   constant::Tuple)
    count = length(outputs(kernel))
    length(constant) == count &&
        return _ADConstantCall{typeof(call)}(call), external_values
    values = _ad_call_exemplar(call, resolved, external_values, active_selector)
    box = Ref(map(position -> values[position], constant))
    _ADConstantOutputsCall{constant,count,typeof(call)}(call),
        (external_values..., DifferentiationInterface.Constant(box))
end

# The box rides after the wrapped call's own hidden operands.
_ad_hidden_operands(split::_ADConstantOutputsCall, values) =
    _ad_hidden_operands(split.call, Base.front(values))
_ad_hidden_operands(constant::_ADConstantCall, values) =
    _ad_hidden_operands(constant.call, values)

# The WANT values from a differentiated call's output, with the constant ports'
# values filled back in from the box of that sweep. `external_values` ends
# with the call's own operands.
_ad_with_constants(call, external_values, values) = values
_ad_with_constants(::_ADConstantOutputsCall{C}, external_values, values) where {C} =
    _ad_fill_positions(values, Val(C),
                       DifferentiationInterface.unwrap(last(external_values))[])

# The output tangents of the differentiated call, with a zero tangent of each
# constant port's value filled in.
_ad_constant_tangents(call, external_values, tangents) = tangents
_ad_constant_tangents(::_ADConstantOutputsCall{C}, external_values, tangents) where {C} =
    _ad_fill_positions(tangents, Val(C), map(_ad_zero_tangent,
        DifferentiationInterface.unwrap(last(external_values))[]))

# `values` with its entries at positions `C` replaced, in order, by `fill`.
@generated function _ad_fill_positions(values::Tuple, ::Val{C},
                                       fill::Tuple) where {C}
    entries = map(1:fieldcount(values)) do position
        slot = findfirst(==(position), C)
        slot === nothing ? :(getfield(values, $position)) : :(getfield(fill, $slot))
    end
    Expr(:tuple, entries...)
end

_ad_zero_tangent(value::Union{Tuple,NamedTuple}) = map(_ad_zero_tangent, value)
_ad_zero_tangent(value) = zero(value)

# The active cotangent of a constant WANT, in the point's representation (a
# tuple selector's scalar components cross as `Ref`).
_ad_zero_cotangent(point::Base.RefValue) = Ref(_ad_zero_cotangent(point[]))
_ad_zero_cotangent(point::Union{Tuple,NamedTuple}) = map(_ad_zero_cotangent, point)
_ad_zero_cotangent(point) = zero(point)

# Retained WANT outputs. The kernel computes the objective and every retained
# WANT in one primal sweep. The differentiated target returns the objective to
# the backend and stores the retained values of that same sweep in an AD-owned
# box, threaded as the trailing `DifferentiationInterface.Cache` context, so a
# reverse gradient yields them without a second primal pass. `J` is the
# objective's output position, `R` the retained positions and `N` their names.
struct _ADRetainingCall{J,R,N,F}
    call::F
end

@generated function (retaining::_ADRetainingCall{J,R,N})(
        active, contexts::Vararg{Any,C}) where {J,R,N,C}
    inner = [:(getfield(contexts, $index)) for index in 1:(C - 1)]
    retained = Expr(:tuple, (:(getfield(values, $index)) for index in R)...)
    # Inline the wrapped adapter, as `_ADKernelCall` inlines its kernel, so
    # the hidden readonly operands reach the generated body unrepacked.
    quote
        values = Base.@inline retaining.call(active, $(inner...))
        getfield(contexts, $C)[] = NamedTuple{$N}($retained)
        getfield(values, $J)
    end
end

# The retained box rides after the wrapped call's own hidden operands.
_ad_hidden_operands(retaining::_ADRetainingCall, values) =
    _ad_hidden_operands(retaining.call, Base.front(values))

function _ad_retaining_call(kernel::_ADKernel, call, external_values,
                            resolved::Tuple, active_selector, retain::Tuple)
    objective, retained = _ad_output_positions(kernel, retain)
    # The differentiated call's exemplar sweep fixes the box's concrete type,
    # so the stored values stay type-stable inside that call.
    values = _ad_call_exemplar(call, resolved, external_values, active_selector)
    box = Ref(NamedTuple{retain}(map(index -> values[index], retained)))
    _ADRetainingCall{objective,retained,retain,typeof(call)}(call),
        (external_values..., DifferentiationInterface.Cache(box))
end

# The retained values of the last sweep, a constant retained port's value
# filled in from its own box.
function _ad_retained_values(prepared)
    retaining = prepared.call
    retained = _ad_retained_box(retaining, prepared)[]
    values = _ad_retained_with_constants(retaining, retaining.call,
                                         Base.front(prepared.external_values), retained)
    # The box borrows the step program's buffers. Snapshot the complete result
    # only when it escapes, outside AD. Ordinary gradient calls need no copy.
    prepared.kernel isa NonAllocatingKernel ? _replicated_snapshot(values) : values
end

_ad_retained_with_constants(retaining, call, external_values, retained) = retained

@generated function _ad_retained_with_constants(
        ::_ADRetainingCall{J,R,N}, ::_ADConstantOutputsCall{C},
        external_values, retained) where {J,R,N,C}
    fields = map(eachindex(R)) do index
        slot = findfirst(==(R[index]), C)
        slot === nothing ? :(getfield(retained, $index)) : :(getfield(constant, $slot))
    end
    quote
        constant = DifferentiationInterface.unwrap(last(external_values))[]
        NamedTuple{$N}(($(fields...),))
    end
end

# Array outputs or several selected WANT ports. The kernel returns them from one
# primal sweep, and a pullback seeds that tuple with one cotangent per port.
# The pullback at `seed` is the gradient of the seeded inner product
# `Σᵢ ⟨seedᵢ, yᵢ⟩`: one primal sweep computes every port and one reverse sweep
# accumulates every port's cotangent. DifferentiationInterface's pullback
# through Enzyme seeds only a scalar or writable array output (its reverse
# extension adds the seed into the output shadow with `.+=`). A returned view
# can have a read-only parent even when its elements depend on active inputs.
# The inner product reads that view without requiring a writable shadow for
# its array wrapper, so the seed crosses as the trailing `Constant` context of
# a gradient instead. When `V`, the port values of the sweep are stored in an
# AD-owned box, the `Cache` context before the seed, as `_ADRetainingCall`
# stores its retained values.
#
# On Julia 1.10 the box and the seed sit beside the `Constant` operands in one
# `Vararg` tuple in memory. Plain Enzyme `Reverse` differentiates that on
# Enzyme's `dogfood` line, without a per-call copy of the `Constant` operands
# from `dogfood` 82a88405; registered Enzyme raises
# `EnzymeRuntimeActivityError` there (Enzyme snag several-port-pul-46c52840).
struct _ADSeededCall{V,F}
    call::F
end

@generated function (seeded::_ADSeededCall{V})(
        active, contexts::Vararg{Any,C}) where {V,C}
    inner = [:(getfield(contexts, $index)) for index in 1:(C - (V ? 2 : 1))]
    store = V ? :(getfield(contexts, $(C - 1))[] = values) : nothing
    quote
        values = Base.@inline seeded.call(active, $(inner...))
        $store
        _ad_seed_dot(getfield(contexts, $C), values)
    end
end

_ad_seed_dot(seed::Number, value::Number) = seed * value
_ad_seed_dot(seed::AbstractArray, value::AbstractArray) = dot(seed, value)
# A constant port's position (`_ADConstantOutputsCall`) adds nothing.
_ad_seed_dot(seed, ::Nothing) = false
# Julia 1.10 maps tuples of 32 or more fields through a Vector{Any}, so
# sum(map(...)) loses the objective's type even with concrete port values.
# Fold the structural fields in order with sum's first-term promotion.
# Each array port still uses dot over its runtime extent.
@generated function _ad_seed_dot(seed::Tuple, value::Tuple)
    n = min(fieldcount(seed), fieldcount(value))
    n == 0 && return :(sum(()))
    body = Expr(:block)
    for i in 1:n
        term = :(_ad_seed_dot(getfield(seed, $i), getfield(value, $i)))
        step = i == 1 ? :(Base.reduce_first(Base.add_sum, $term)) :
                        :(Base.add_sum(total, $term))
        push!(body.args, :(total = $step))
    end
    body
end
_ad_seed_dot(seed::NamedTuple{N}, value::NamedTuple{N}) where {N} =
    _ad_seed_dot(values(seed), values(value))
_ad_seed_dot(seed, value) = throw(ArgumentError(
    "a WANT port's cotangent must have the port value's structure; got a " *
    "$(typeof(seed)) cotangent for a $(typeof(value)) value"))

# The exemplar sweep of the differentiated call checks the seed against the
# port values, so a missing or misshapen cotangent names the boundary before
# differentiation, and fixes the box's concrete type, as for retained values.
function _ad_seeded_call(kernel::_ADKernel, call, external_values,
                         resolved::Tuple, active_selector, seed,
                         keep_values::Bool)
    values = _ad_call_exemplar(call, resolved, external_values, active_selector)
    _ad_check_seed(kernel, seed, _ad_with_constants(call, external_values, values))
    keep_values || return _ADSeededCall{false,typeof(call)}(call), external_values
    _ADSeededCall{true,typeof(call)}(call),
        (external_values..., DifferentiationInterface.Cache(Ref(values)))
end

function _ad_check_seed(kernel::_ADKernel, seed, values)
    _ad_tangent_matches(values, seed) && return nothing
    names = Tuple(output.name for output in outputs(kernel))
    throw(ArgumentError(length(names) == 1 ?
        "a pullback of WANT port :$(only(names)) takes a cotangent with " *
        "the port value's structure ($(_ad_tangent_shape(values))); got " *
        _ad_tangent_shape(seed) :
        "a pullback over WANT ports $names takes one cotangent per port, " *
        "each with its port value's structure " *
        "($(_ad_tangent_shape(values))); got " * _ad_tangent_shape(seed)))
end

_ad_seeded_contexts(contexts::Tuple, seed) =
    (contexts..., DifferentiationInterface.Constant(seed))

# The port values of the differentiated sweep: stored in the box when the
# backend kept the sweep, otherwise one separate primal evaluation.
_ad_seeded_values(prepared, call::_ADSeededCall{true}, point, contexts) =
    _ad_with_constants(call.call, Base.front(prepared.external_values),
        DifferentiationInterface.unwrap(last(prepared.external_values))[])
_ad_seeded_values(prepared, call::_ADSeededCall{false}, point, contexts) =
    _ad_with_constants(call.call, prepared.external_values, Base.@inline call.call(
        point, map(DifferentiationInterface.unwrap, contexts)...))

"""
    ad_retains_primal_sweep(backend) -> Bool

Whether `backend`'s gradient evaluates the differentiated target once at the
requested point and keeps the target's writes, so WANT values retained during
that sweep (`prepare_ad(...; retain)`) are the primal values at the point.
Core RK knows no AD engine, so the default is `false`; the engine's package
extension declares its supporting modes (ReactiveKernels' Enzyme extension:
reverse-mode `AutoEnzyme`). A backend that perturbs the point (finite
differences), carries dual numbers, or restores mutated memory in its reverse
pass (Mooncake) must stay `false`.
"""
ad_retains_primal_sweep(::DifferentiationInterface.AbstractADType) = false

# Whether a non-allocating kernel's gradient (`prepare_ad` over a
# `NonAllocatingKernel`) is the one RKPPL's sampler selects by default for
# `backend` (`prepare_sampler(...; nonallocating = :auto)`). The engine's
# package extension declares it, as for `ad_retains_primal_sweep`: ReactiveKernels'
# Enzyme extension, for reverse-mode `AutoEnzyme`, the backend that default was
# measured with. A dual-number backend cannot run that gradient at all.
_nonallocating_ad_default(::DifferentiationInterface.AbstractADType) = false

function _ad_require_retaining_backend(
        backend::DifferentiationInterface.AbstractADType, retain::Tuple)
    isempty(retain) || ad_retains_primal_sweep(backend) || throw(ArgumentError(
        "retained WANT outputs $retain need a backend whose gradient " *
        "evaluates the objective once at the point and keeps its writes " *
        "(reverse-mode `AutoEnzyme`, its backend package loaded); " *
        "`$backend` is not declared to. Evaluate the retained WANT with a " *
        "separate primal call for this backend"))
    nothing
end

_ad_retained_box(prepared) = _ad_retained_box(prepared.call, prepared)
_ad_retained_box(::_ADRetainingCall, prepared) =
    DifferentiationInterface.unwrap(last(prepared.external_values))
_ad_retained_box(call, prepared) = throw(ArgumentError(
    "this AD preparation retains no WANT outputs; prepare it with " *
    "`prepare_ad(...; retain = (names...))`"))

# A gradient, Hessian-vector product or third-order derivative selects exactly
# one scalar WANT; a pullback or pushforward (`scalar_output = false`) selects
# one or several, differentiated together as the kernel's tuple result.
# `audited = true` says the caller audits the code of the callable its backend
# differentiates (`_prepare_ad_operator`), which runs this kernel, so this
# preparation checks only its values rather than infer the same code twice.
function _ad_spec_kernel(spec::KernelSpec, want, bound = NamedTuple();
                         retain::Tuple = (), scalar_output::Bool = true,
                         audited::Bool = false)
    _ad_validate_unique_haves(spec)
    selected_wants = _kernel_selection(spec, want, spec.want_names, :want)
    names = Tuple(output.name for output in selected_wants)
    if scalar_output
        length(selected_wants) == 1 || throw(ArgumentError(
            "a gradient, Hessian-vector product or third-order derivative " *
            "requires exactly one explicit WANT port; got $names " *
            "(pullbacks and pushforwards accept several)"))
    else
        isempty(selected_wants) && throw(ArgumentError(
            "a pullback or pushforward requires at least one explicit WANT port"))
    end
    wants = (selected_wants...,
             _kernel_selection(spec, retain, spec.want_names, :retain)...)
    selected = length(wants) == 1 ? only(wants) : wants
    _with_type_stability(nothing, audited ? :values : nothing) do
        isempty(bound) && return prepare(plan(spec; want = selected))
        prepare(plan(spec; want = selected);
                bound = _kernel_bound_pairs(spec, bound))
    end
end

# A partially-evaluated kernel is positional over the remaining HAVE ports;
# the authored keyword/default resolution layer maps the full signature and
# therefore does not apply.
function _ad_reject_bound_keywords(kwargs::NamedTuple)
    isempty(kwargs) || throw(ArgumentError(
        "a bound AD preparation is positional over the remaining HAVE ports; " *
        "authored keyword arguments do not apply"))
    kwargs
end

function _ad_resolver(spec::KernelSpec)
    _kernel_signature_callable(tuple, spec.call_signature)
end

# DifferentiationInterface provides each backend's preparation methods through
# the backend package's own extension (e.g. `using Enzyme` loads
# `DifferentiationInterfaceEnzymeExt`); constructing the backend value alone —
# `AutoEnzyme()` needs only ADTypes — is not enough. Without the extension,
# preparation dies inside DifferentiationInterface with a bare `MethodError`
# on an internal `_prepare_pullback_aux` / `_prepare_pushforward_aux` symbol,
# so every entry point that hands a caller backend to DifferentiationInterface
# checks first and names the missing `using` instead. The backend-type naming
# rule mirrors DifferentiationInterface's own `required_packages`; a backend
# shape this cannot derive fails open and DifferentiationInterface speaks.
function _ad_required_packages(backend::DifferentiationInterface.AbstractADType)
    packages = String[]
    _ad_required_packages!(packages, typeof(backend)) || return nothing
    return packages
end

function _ad_required_packages!(packages, ::Type{B}) where {B}
    parameters = B isa DataType ? B.parameters : ()
    if (nameof(B) === :SecondOrder || nameof(B) === :MixedMode) &&
            length(parameters) == 2 && parameters[1] isa DataType &&
            parameters[2] isa DataType
        return _ad_required_packages!(packages, parameters[1]) &&
            _ad_required_packages!(packages, parameters[2])
    elseif nameof(B) === :AutoSparse && length(parameters) == 1 &&
            parameters[1] isa DataType
        "SparseMatrixColorings" in packages ||
            push!(packages, "SparseMatrixColorings")
        return _ad_required_packages!(packages, parameters[1])
    end
    name = String(nameof(B))
    startswith(name, "Auto") || return false
    package = name[5:end]
    isempty(package) && return false
    package in packages || push!(packages, package)
    return true
end

function _ad_require_backend_packages(
        backend::DifferentiationInterface.AbstractADType)
    required = _ad_required_packages(backend)
    required === nothing && return nothing
    loaded = Set{String}()
    for loaded_module in values(Base.loaded_modules)
        push!(loaded, String(nameof(loaded_module)))
    end
    missing = filter(package -> !(package in loaded), required)
    isempty(missing) && return nothing
    imports = join(missing, ", ")
    throw(ArgumentError(
        "AD preparation with backend `$backend` requires the backend " *
        "package to be loaded (`using $imports`); constructing the " *
        "backend value alone does not load DifferentiationInterface's " *
        "backend extension, which provides the preparation methods"))
end

# The DifferentiationInterface preparation each operator stores. Gradients and
# Hessian-vector products need a scalar WANT; pullbacks and pushforwards accept
# any WANT. `seeds` is DI's direction tuple (empty for a gradient).
_ad_operator_scalar_output(::Val{:gradient}) = true
_ad_operator_scalar_output(::Val{:hvp}) = true
_ad_operator_scalar_output(::Val{:third}) = true
_ad_operator_scalar_output(::Val{:pullback}) = false
_ad_operator_scalar_output(::Val{:pushforward}) = false
# Whether the generated plate rules of an operator's program keep their
# one-pass tapes between calls (`_PlateTapeSlot`). A Hessian-vector or
# third-order operator differentiates those rules with an outer pass; there
# every call allocates its tape.
_ad_operator_retains_tapes(::Val{O}, backend) where {O} =
    !(O === :hvp || O === :third || backend isa DifferentiationInterface.SecondOrder)

_ad_operator_preparation(::Val{:gradient}, call, backend, point, ::Tuple{}, contexts) =
    DifferentiationInterface.prepare_gradient(call, backend, point, contexts...)
_ad_operator_preparation(::Val{:pullback}, call, backend, point, seeds, contexts) =
    DifferentiationInterface.prepare_pullback(call, backend, point, seeds, contexts...)
_ad_operator_preparation(::Val{:pullback}, call::_ADSeededCall, backend, point,
                         seeds, contexts) =
    DifferentiationInterface.prepare_gradient(
        call, backend, point, _ad_seeded_contexts(contexts, only(seeds))...)
# Every selected WANT port is constant: nothing is differentiated.
_ad_operator_preparation(::Val{:pullback}, ::_ADConstantCall, backend, point,
                         seeds, contexts) = nothing
_ad_operator_preparation(::Val{:pushforward}, ::_ADConstantCall, backend, point,
                         seeds, contexts) = nothing

# A pullback hands `_ad_call` its seed, which differentiates array, tuple or
# NamedTuple outputs or several WANT ports as their seeded inner product
# (`_ADSeededCall`).
_ad_operator_seeding(::Val{:pullback}, seeds, backend) =
    (; seed = only(seeds), keep_values = ad_retains_primal_sweep(backend))
_ad_operator_seeding(::Val, seeds, backend) = (;)
_ad_operator_preparation(::Val{:pushforward}, call, backend, point, seeds, contexts) =
    DifferentiationInterface.prepare_pushforward(call, backend, point, seeds, contexts...)
_ad_operator_preparation(::Val{:hvp}, call, backend, point, seeds, contexts) =
    _ad_prepare_hvp(call, backend, point, seeds, contexts, true)

# The Hessian-vector preparation of `f`. Under reverse over forward the
# Hessian-vector product along `v` is the outer backend's gradient of the
# directional derivative `x -> Df(x)[v]` that the inner backend computes, the
# gradient DifferentiationInterface's own `hvp` takes. RK prepares that
# gradient itself instead of calling `prepare_hvp`, which also prepares a
# gradient of `f` with the inner forward backend for its `gradient_and_hvp`
# (DifferentiationInterface 0.7.21): Enzyme's forward-mode gradient
# preparation holds `n` one-hot basis vectors of length `n`, 8n² bytes for `n`
# active coordinates (187 GiB at n = 158,343; snag prepare-ad-hvp-r-e5eb074c).
# `gradient = true` also prepares the gradient of `ad_gradient_and_hvp` with
# the outer backend. Every other backend keeps DifferentiationInterface's
# preparation.
struct _ADReverseOverForwardHVP{D,G}
    directional::D
    gradient::G
end

_ad_prepare_hvp(f, backend, point, seeds, contexts, gradient::Bool) =
    _ad_prepare_hvp(_ad_hvp_gradient_backend(backend), f, backend, point, seeds,
                    contexts, gradient)
_ad_prepare_hvp(::Nothing, f, backend, point, seeds, contexts, gradient::Bool) =
    DifferentiationInterface.prepare_hvp(f, backend, point, seeds, contexts...)
function _ad_prepare_hvp(outer, f, backend, point, seeds, contexts,
                         gradient::Bool)
    directional = DifferentiationInterface.prepare_gradient(
        _ADDirectionalDerivative(contexts), outer, point,
        _ad_directional_contexts(f, DifferentiationInterface.inner(backend),
                                 first(seeds), contexts)...)
    _ADReverseOverForwardHVP(directional, gradient ?
        DifferentiationInterface.prepare_gradient(f, outer, point, contexts...) :
        nothing)
end

# A reverse-over-forward Hessian-vector backend: its Hessian-vector products
# take RK's preparation above, and the gradient of `ad_gradient_and_hvp` its
# outer reverse backend, one sweep. DifferentiationInterface's own
# `gradient_and_hvp` takes it from the inner forward backend, ⌈n/16⌉ forward
# passes for n coordinates: 285 µs where the reverse gradient and the
# Hessian-vector product take 3.7 + 2.8 µs (302 coordinates, todo `017zu8v`).
_ad_hvp_gradient_backend(backend) = nothing
function _ad_hvp_gradient_backend(backend::DifferentiationInterface.SecondOrder)
    ADTypes = DifferentiationInterface.ADTypes
    outer = DifferentiationInterface.outer(backend)
    ADTypes.mode(outer) isa ADTypes.ReverseMode &&
        ADTypes.mode(DifferentiationInterface.inner(backend)) isa ADTypes.ForwardMode ?
        outer : nothing
end

# One Hessian-vector product of `f` per direction, from either preparation.
_ad_hvps(f, preparation::_ADReverseOverForwardHVP, backend, point,
         tangents::Tuple, contexts) =
    map(tangents) do tangent
        DifferentiationInterface.gradient(
            _ADDirectionalDerivative(contexts), preparation.directional,
            DifferentiationInterface.outer(backend), point,
            _ad_directional_contexts(f, DifferentiationInterface.inner(backend),
                                     tangent, contexts)...)
    end
_ad_hvps(f, preparation, backend, point, tangents, contexts) =
    DifferentiationInterface.hvp(f, preparation, backend, point, tangents,
                                 contexts...)

function _ad_hvps!(f, results::Tuple, preparation::_ADReverseOverForwardHVP,
                   backend, point, tangents::Tuple, contexts)
    _ad_check_destinations(results, tangents)
    foreach(results, tangents) do result, tangent
        DifferentiationInterface.gradient!(
            _ADDirectionalDerivative(contexts), result, preparation.directional,
            DifferentiationInterface.outer(backend), point,
            _ad_directional_contexts(f, DifferentiationInterface.inner(backend),
                                     tangent, contexts)...)
    end
    results
end
_ad_hvps!(f, results, preparation, backend, point, tangents, contexts) =
    DifferentiationInterface.hvp!(f, results, preparation, backend, point,
                                  tangents, contexts...)

function _ad_check_destinations(results::Tuple, tangents::Tuple)
    length(results) == length(tangents) || throw(DimensionMismatch(
        "$(length(results)) result destinations for $(length(tangents)) " *
        "directions"))
    results
end

_ad_gradient_and_hvp(call, preparation, backend, point, tangents, contexts) =
    DifferentiationInterface.gradient_and_hvp(
        call, preparation, backend, point, tangents, contexts...)
_ad_gradient_and_hvp(call, preparation::_ADReverseOverForwardHVP, backend,
                     point, tangents, contexts) =
    (DifferentiationInterface.gradient(call, preparation.gradient,
        DifferentiationInterface.outer(backend), point, contexts...),
     _ad_hvps(call, preparation, backend, point, tangents, contexts))

_ad_gradient_and_hvp!(call, gradient, results, preparation, backend, point,
                      tangents, contexts) =
    DifferentiationInterface.gradient_and_hvp!(
        call, gradient, results, preparation, backend, point, tangents, contexts...)
function _ad_gradient_and_hvp!(call, gradient, results,
                               preparation::_ADReverseOverForwardHVP, backend,
                               point, tangents, contexts)
    DifferentiationInterface.gradient!(call, gradient, preparation.gradient,
        DifferentiationInterface.outer(backend), point, contexts...)
    _ad_hvps!(call, results, preparation, backend, point, tangents, contexts)
    gradient, results
end

# A third-order operator is the Hessian-vector product of the directional
# derivative `x -> Df(x)[v]` in the same direction `v`: its gradient is
# `∇(vᵀ H v) = D³f[v, v, ·]`. The backend is
# `SecondOrder(hvp_backend, pushforward_backend)`: the Hessian-vector backend
# differentiates the pushforward backend's directional derivative, so reverse
# over forward over forward is
# `SecondOrder(SecondOrder(reverse, forward), forward)`. One preparation serves
# every direction, which crosses as the directional derivative's `Constant`
# context. The gradient and the Hessian-vector products of the combined verb
# take the outermost and the Hessian-vector backends on the kernel call.
function _ad_operator_preparation(::Val{:third}, call, backend, point, seeds,
                                  contexts)
    hvp_backend = backend.outer
    seed = first(seeds)
    (; third = _ad_prepare_hvp(
         _ADDirectionalDerivative(contexts), hvp_backend, point, (seed,),
         _ad_directional_contexts(call, backend.inner, seed, contexts), false),
     hvp = _ad_prepare_hvp(call, hvp_backend, point, seeds, contexts, false),
     gradient = DifferentiationInterface.prepare_gradient(
         call, hvp_backend.outer, point, contexts...))
end

# `x -> Df(x)[v]`, the scalar pushforward of `f` along `v` with `backend`.
# `f`, the backend and `v` cross as `Constant` contexts ahead of `f`'s own, as
# in DifferentiationInterface's reverse over forward, so the function a
# backend differentiates is this singleton. DifferentiationInterface hands a
# differentiated function its contexts unwrapped, so the derivative wraps
# `f`'s contexts again in their original context types (`Constant`, or a
# non-allocating kernel's `Cache`) before the pushforward. `C` is the type of
# those contexts.
struct _ADDirectionalDerivative{C} end

_ADDirectionalDerivative(contexts::Tuple) =
    _ADDirectionalDerivative{typeof(contexts)}()

_ad_directional_contexts(f, backend, direction, contexts) =
    (DifferentiationInterface.Constant(f),
     DifferentiationInterface.Constant(backend),
     DifferentiationInterface.Constant(direction), contexts...)

@generated function (::_ADDirectionalDerivative{C})(
        point, f, backend, direction, contexts::Vararg{Any,N}) where {C,N}
    fieldcount(C) == N || return :(throw(ArgumentError(
        "the directional derivative was prepared with $(fieldcount(C)) " *
        "contexts; got $N")))
    wrapped = [:($(Base.typename(fieldtype(C, index)).wrapper)(
                   getfield(contexts, $index))) for index in 1:N]
    :(only(DifferentiationInterface.pushforward(
        f, backend, point, (direction,), $(wrapped...))))
end

# The third-order backend's shape, checked before anything is prepared.
function _ad_check_third_backend(backend::DifferentiationInterface.AbstractADType)
    backend isa DifferentiationInterface.SecondOrder &&
        backend.outer isa DifferentiationInterface.SecondOrder ||
        throw(ArgumentError(
            "a third-order derivative takes `SecondOrder(hvp_backend, " *
            "pushforward_backend)`, with `hvp_backend` itself a SecondOrder, " *
            "e.g. SecondOrder(SecondOrder(AutoEnzyme(; mode = Enzyme.Reverse), " *
            "AutoEnzyme(; mode = Enzyme.Forward)), AutoEnzyme(; mode = " *
            "Enzyme.Forward)) for reverse over forward over forward; got " *
            "$backend"))
    backend
end

# Input tangents of a pushforward or Hessian-vector product are DI's direction
# tuple: one entry per direction, each shaped like the active point (a tuple of
# components for a tuple selector). Several directions run as one batched
# derivative call where the backend supports it.
function _ad_check_tangents(tangents)
    tangents isa Tuple && !isempty(tangents) || throw(ArgumentError(
        "input tangents are a nonempty tuple of directions, one entry per " *
        "direction (`(v,)` for one direction); got $(typeof(tangents))"))
    tangents
end

function _ad_check_tangents(point, tangents)
    _ad_check_tangents(tangents)
    for tangent in tangents
        _ad_tangent_matches(point, tangent) || throw(ArgumentError(
            "each input tangent must have the active point's structure " *
            "($(_ad_tangent_shape(point))); got $(_ad_tangent_shape(tangent))"))
    end
    tangents
end

_ad_tangent_matches(point::AbstractArray, tangent::AbstractArray) =
    size(point) == size(tangent)
_ad_tangent_matches(point::Number, tangent::Number) = true
_ad_tangent_matches(point::Base.RefValue, tangent) =
    _ad_tangent_matches(point[], _ad_active_value(tangent))
_ad_tangent_matches(point::Tuple, tangent::Tuple) =
    length(point) == length(tangent) &&
    all(map(_ad_tangent_matches, point, tangent))
_ad_tangent_matches(point::NamedTuple, tangent::NamedTuple) =
    keys(point) == keys(tangent) &&
    all(map(_ad_tangent_matches, values(point), values(tangent)))
_ad_tangent_matches(point, tangent) = false

_ad_tangent_shape(value::AbstractArray) = "$(typeof(value)) of size $(size(value))"
_ad_tangent_shape(value::Base.RefValue) = _ad_tangent_shape(value[])
_ad_tangent_shape(value::Tuple) = "(" * join(map(_ad_tangent_shape, value), ", ") * ")"
_ad_tangent_shape(value) = string(typeof(value))

# A tuple selector's immutable leaves cross DI as mutable `Ref` storage
# (`_ad_active_point_component`); tangents follow the same representation.
_ad_tangent_point(point::Tuple, tangent::Tuple) =
    map(_ad_tangent_point, point, tangent)
_ad_tangent_point(point::NamedTuple{N}, tangent::NamedTuple{N}) where {N} =
    map(_ad_tangent_point, point, tangent)
_ad_tangent_point(::Base.RefValue, tangent::Number) = Ref(tangent)
_ad_tangent_point(::Base.RefValue{T}, tangent::AbstractArray) where {T<:AbstractArray} =
    Base.RefValue{T}(tangent)
_ad_tangent_point(point, tangent) = tangent

_ad_tangents_point(point, tangents::Tuple) =
    map(tangent -> _ad_tangent_point(point, tangent), tangents)

# The backend a prepared operator stores and evaluates with. A prepared
# operator serves one caller at a time (its stored preparation is not
# thread-safe), so every shadow its derivative accumulates into is private to
# the running call: the caller's gradient buffer, the shadows of its own
# preparation and caches, and fresh intermediates. A backend extension may
# therefore drop the cross-thread safety a backend adds for shadows other
# threads could share; the Enzyme extension turns off atomic shadow
# accumulation where the loaded Enzyme offers that switch and the caller left
# it unset (snag prepared-rk-grad-788e46db), unless Enzyme refuses it for the
# program (`_ad_refuses_prepared_backend`). `op` names the operator, because
# a backend whose mode is left to DifferentiationInterface runs reverse mode
# only for gradients and pullbacks. A second-order backend applies the same
# choice to each of its parts.
_ad_prepared_backend(::Val, backend::DifferentiationInterface.AbstractADType) =
    backend
_ad_prepared_backend(::Val, backend::DifferentiationInterface.SecondOrder) =
    DifferentiationInterface.SecondOrder(
        _ad_prepared_backend(Val(:part), DifferentiationInterface.outer(backend)),
        _ad_prepared_backend(Val(:part), DifferentiationInterface.inner(backend)))

# The frame of a preparation, from here to `_ad_prepare_and_check`: these
# functions hand the kernel, its exemplars and the program to differentiate from
# one phase to the next, and what they call does the work on the actual types.
# They are compiled once. Compiled for a kernel's own types, each was compiled
# again for every kernel, with the operations over the kernel's whole argument
# list inlined into it, which made them some of the largest functions a
# preparation compiles. A closure here holds one call and nothing else, because
# a closure is compiled for the types of what it captures.
Base.@nospecializeinfer function _prepare_ad_operator(
        op::Val{O}, @nospecialize(kernel::_ADKernel), @nospecialize(resolver),
        @nospecialize(requested::DifferentiationInterface.AbstractADType),
        @nospecialize(seeds::Tuple), @nospecialize(args::Tuple),
        @nospecialize(kwargs::NamedTuple), @nospecialize(active);
        @nospecialize(retain::Tuple = ()), warm::Bool = false,
        @nospecialize(allowed_sites = nothing), @nospecialize(progress = nothing)) where {O}
    result = _ad_operator_attempt(op, kernel, resolver, requested, seeds, args,
                                  kwargs, active, retain, warm, allowed_sites, progress)
    result isa PreparedADOperator && return result
    # The retry's phases nest under one node of their own.
    Treebars.@progress_scope progress begin
        Treebars.@progress "retry with plate-wise reverse sweeps"
        retry = __progress__
        with_plate_reverse(_plate_reverse_retry(result)) do
            _prepare_ad_operator(op, kernel, resolver, requested, seeds, args,
                                 kwargs, active; retain, warm, allowed_sites = result,
                                 progress = retry)
        end
    end
end

# One preparation attempt, in the phases a `progress` node shows (see
# `prepare_ad`). Returns the prepared operator, or the call sites the
# preparation must avoid on a retry.
Base.@nospecializeinfer function _ad_operator_attempt(
        op::Val{O}, @nospecialize(kernel::_ADKernel), @nospecialize(resolver),
        @nospecialize(requested::DifferentiationInterface.AbstractADType),
        @nospecialize(seeds::Tuple), @nospecialize(args::Tuple),
        @nospecialize(kwargs::NamedTuple), @nospecialize(active),
        @nospecialize(retain::Tuple), warm::Bool, @nospecialize(allowed_sites),
        @nospecialize(progress)) where {O}
    Treebars.@progress_scope progress begin
    Treebars.@progress "build the program to differentiate"
    _ad_require_backend_packages(requested)
    _ad_require_retaining_backend(requested, retain)
    backend = _ad_prepared_backend(op, requested)
    _require_threaded_reverse_repairs(op, backend)
    resolved = _ad_resolve(resolver, args, kwargs)
    # The exemplars type the program exactly as the derivative will see it.
    values = _uninferred_values(kernel, map(Core.Typeof, resolved))
    attempt = _ad_split_attempt(backend, kernel)
    splitting = attempt.enabled ? attempt : nothing
    candidate, sites = _pr_prepared_call(allowed_sites, _ad_native_enzyme(backend),
                                         getfield(kernel, :ast), kernel isa NonAllocatingKernel) do
        _ad_call(kernel, resolved, active; scalar_output = _ad_operator_scalar_output(op),
                 retain, splitting, _ad_operator_seeding(op, seeds, backend)...)
    end
    call, point, contexts, active_selector, external_values = candidate
    # Before the backend makes its shadows of the cache table.
    _ad_operator_retains_tapes(op, backend) || _pr_release_tapes!(contexts)
    # The backend differentiates `call`: its code is what the level audits.
    Treebars.@progress "check its type stability"
    _report_type_stability(
        values,
        _level_code_findings(_type_stability_level(), call,
                             _ad_call_argument_types(point, contexts)),
        _type_stability())
    position = _ad_plan_position(kernel)
    prepared_resolver = position === nothing ? resolver : _ADPlanBoxing{position,typeof(resolver)}(resolver)
    Treebars.@progress "prepare, compile and check the derivative"
    chosen = backend !== requested
    # The kernel's inputs as the prepared resolver gives them to each call.
    given = _ad_box_plan(resolved, Val(position))
    result = try
        _ad_checked_preparation(op, kernel, prepared_resolver, call, backend, point,
                                seeds, contexts, active_selector, external_values,
                                warm, sites, chosen, given)
    catch err
        chosen && _ad_refuses_prepared_backend(err) || rethrow()
        # The backend refused what the preparation chose for its caller: prepare
        # the same program with the caller's own backend.
        _ad_checked_preparation(op, kernel, prepared_resolver, call, requested, point,
                                seeds, contexts, active_selector, external_values,
                                warm, sites, false, given)
    end
    result isa PreparedADOperator && _record_ad_split!(O, attempt)
    result
    end
end

# A setting `_ad_prepared_backend` chooses for its caller is a promise about the
# program that only the backend can check, when it compiles the derivative: the
# Enzyme extension's plain shadow updates do not hold for a function that starts
# or waits for a task, and Enzyme refuses them there (snag
# default-enzyme-r-d1359c2b). `_ad_refuses_prepared_backend(err)` says whether an
# error thrown while the derivative was compiled or evaluated is such a refusal;
# a backend extension defines it for its own. A preparation that evaluates its
# operator at the exemplar (the derivative check, `warm`, plate-rule
# verification) meets such a refusal and prepares again with the caller's
# backend. A cold preparation evaluates nothing (snag
# frozen-atlas-fir-2d4269a6), so there the first call raises the refusal. A
# refusal of a setting the caller chose is the caller's to see, as any other
# error.
_ad_refuses_prepared_backend(err) = false

const _AD_CHOSEN_BACKEND_SCOPE = :ReactiveKernels_chosen_backend

# Whether `err`, caught by an exemplar evaluation that otherwise keeps the
# preparation when the program throws, refuses a setting the running preparation
# chose. Such an evaluation rethrows it to `_ad_operator_attempt`.
_ad_refused_choice(err) =
    get(task_local_storage(), _AD_CHOSEN_BACKEND_SCOPE, false)::Bool &&
    _ad_refuses_prepared_backend(err)

# Prepare, compile and check the derivative of `call` with `backend`; `chosen`
# says the preparation chose a setting of `backend` for its caller. Returns as
# `_ad_operator_attempt` does.
Base.@nospecializeinfer function _ad_checked_preparation(
        op::Val{O}, @nospecialize(kernel), @nospecialize(prepared_resolver),
        @nospecialize(call), @nospecialize(backend), @nospecialize(point),
        @nospecialize(seeds), @nospecialize(contexts), @nospecialize(active_selector),
        @nospecialize(external_values), warm::Bool, @nospecialize(sites),
        chosen::Bool, @nospecialize(resolved::Tuple)) where {O}
    _with_task_value(_pr_checking_sites, _AD_CHOSEN_BACKEND_SCOPE, chosen,
                     _ad_prepare_and_check, sites,
                     op, kernel, prepared_resolver, call, backend, point,
                     seeds, contexts, active_selector, external_values,
                     warm, sites, resolved)
end

Base.@nospecializeinfer function _ad_prepare_and_check(
        op::Val{O}, @nospecialize(kernel), @nospecialize(prepared_resolver),
        @nospecialize(call), @nospecialize(backend), @nospecialize(point),
        @nospecialize(seeds), @nospecialize(contexts), @nospecialize(active_selector),
        @nospecialize(external_values), warm::Bool, @nospecialize(sites),
        @nospecialize(resolved::Tuple)) where {O}
    preparation = _ad_operator_preparation(op, call, backend, point, seeds, contexts)
    # Renewal can run a second primal at a new shape. Retention promises
    # one sweep even there. Keep the exemplar buffers and let steps
    # whose sizes differ use fresh storage for that call.
    if !(call isa _ADRetainingCall)
        preparation = _ad_renewing(op, kernel, preparation, resolved, contexts)
    end
    storage = _ad_prepared_storage(op, backend, point, contexts)
    # Built without compiling the constructor for this program's types.
    prepared = _kernel_new_instance(PreparedADOperator{
        active_selector,typeof(kernel),typeof(prepared_resolver),typeof(call),
        typeof(backend),typeof(preparation),typeof(external_values),O,typeof(storage),
    }, (kernel, prepared_resolver, call, backend, preparation, external_values, storage))::PreparedADOperator
    evaluated = _ad_check_derivative(op, prepared, point, seeds, contexts, warm)
    _pr_verified_preparation(op, prepared, point, seeds, contexts, evaluated, sites)
end

# Both derivative checking and explicit warming need inference before the
# first call, even after a method change. `return_types` asks Julia for the
# latest world's inference result, running inference on a miss. `code_typed`
# would rebuild optimized IR even on a hit. Neither the result nor the IR
# is needed here. Always evaluate the current binding via `invokelatest`.
function _ad_infer_evaluation(f, types)
    Base.return_types(f, types)
    nothing
end

# `warm = true` compiles the prepared gradient for the exemplar's argument
# types during preparation rather than at its first evaluation. Inferring the
# call runs a derivative that the backend builds during type inference
# (Enzyme's, from a generated function) outside the JIT codegen lock a first
# call holds while it compiles, so other threads keep compiling meanwhile
# (snag nested-enzyme-co-3b60d53e). One evaluation at a copy of the exemplar
# then compiles the remaining native callees. It is called through
# `invokelatest`: a direct call would be inferred, derivative included, while
# the caller of `prepare_ad` itself compiles, holding that lock. An array
# point warms the in-place call, any other point the out-of-place one. That
# evaluation only compiles: a program that throws at the exemplar leaves what
# follows the throw to compile at its first call, and the preparation is kept,
# as it is after the non-allocating seeding call (`_ad_na_seed!`).
function _ad_warm!(prepared::PreparedADKernel, point::AbstractArray, contexts)
    gradient = similar(point)
    _ad_infer_evaluation(_ad_prepared_value_and_gradient!, Tuple{
        typeof(prepared),typeof(gradient),typeof(point),typeof(contexts)})
    _ad_warm_evaluation() do
        Base.invokelatest(_ad_prepared_value_and_gradient!,
            prepared, gradient, copy(point), contexts)
    end
end

function _ad_warm!(prepared::PreparedADKernel, point, contexts)
    _ad_infer_evaluation(_ad_prepared_value_and_gradient,
        Tuple{typeof(prepared),typeof(point),typeof(contexts)})
    _ad_warm_evaluation() do
        Base.invokelatest(_ad_prepared_value_and_gradient,
            prepared, deepcopy(point), contexts)
    end
end

function _ad_warm_evaluation(evaluate)
    try
        evaluate()
        true
    catch err
        err isa Union{InterruptException,_PRDeclined} && rethrow()
        _ad_refused_choice(err) && rethrow()
        @warn "`warm = true` evaluates the gradient once at the exemplar to " *
              "compile it, and the program threw there. The preparation is " *
              "kept: whatever that evaluation did not reach compiles at its " *
              "first call instead." exception = err
        false
    end
end

# Only a gradient retains further WANT values from its primal sweep.
_prepare_ad(kernel::_ADKernel, resolver,
            backend::DifferentiationInterface.AbstractADType,
            args::Tuple, kwargs::NamedTuple, active; retain::Tuple = (),
            warm::Bool = false, progress = nothing) =
    _prepare_ad_operator(Val(:gradient), kernel, resolver, backend, (),
                         args, kwargs, active; retain, warm, progress)

# Native Enzyme can differentiate a small active vector in one forward sweep,
# with one tangent lane per coordinate. The optional Enzyme extension supplies
# this preparation; other backends retain the ordinary prepared gradient.
_native_forward_batch_eligible(backend, kernel, point) = false
function _prepare_native_forward_batch_ad(kernel, resolver, backend,
        args::Tuple, kwargs::NamedTuple, active; retain::Tuple = (),
        warm::Bool = false, progress = nothing)
    throw(ArgumentError("native forward batching requires AutoEnzyme() with no explicit mode and Enzyme loaded"))
end

# Native Enzyme differentiates some programs only with a repair that Enzyme's
# `dogfood` line carries and no registered release does (`enzyme-use`, "Stating
# a dogfood floor"). A caller whose program can need repairs names them here
# before it prepares the derivative, with the feature that can need them
# (`requester`) and the first dogfood commit that carries them (`floor`). The
# optional Enzyme extension checks an Enzyme backend on Julia 1.10, or where the
# keywords `applies`, `context` and `advice` say; without it nothing is checked.
_require_enzyme_repairs(backend, repairs::Tuple{Vararg{Symbol}},
    requester::AbstractString, floor::AbstractString; kwargs...) = nothing
# The same check for a derivative that native Enzyme is already computing, which
# has no backend to inspect: the differentiated code calls it when
# `EnzymeCore.within_autodiff()`, through a function Enzyme treats as inactive
# (the native ODE adapter, `ReactiveKernelsSciMLODEExt`).
_require_loaded_enzyme_repairs(repairs, requester, floor; kwargs...) = nothing
# Every operator preparation asks this of its backend: a native Enzyme reverse pass
# in a process with more than one thread needs Enzyme's concurrent-GC repair
# (the Enzyme extension, `concurrent_gc_safepoints`).
_require_threaded_reverse_repairs(op, backend; kwargs...) = nothing

# Whether a program reads a lazy view (`_cell_lazy_view`) at a cell's rows through
# `_cell_source_rows`: the view's own `_cell_lazy_rows` did not serve those rows,
# because its parts are not constant per label, so the program takes a `view` of
# the lazy array itself at them (`_cell_rows_view`). On Julia 1.10, native Enzyme
# can need a dogfood repair to differentiate that `view` of a struct held on the
# stack: in a large enough program it raises `EnzymeRuntimeActivityError` without
# one (`rkppl-use` §14, "Enzyme floor"). This finds the shape, not the size, so a
# program it names may still differentiate without the repair. The program read is
# the one AD differentiates, plate programs inline (`_ad_inline_plate_programs`).
_reads_lazy_view_rows(kernel::PreparedKernel) = _reads_lazy_view_rows(
    _has_plate_programs(kernel.ast) ? _inline_plate_programs(kernel.ast) : kernel.ast)
function _reads_lazy_view_rows(ast::Expr)
    lazy = _lazy_view_names!(Set{Symbol}(), ast)
    !isempty(lazy) && _reads_rows_of(lazy, ast)
end
_lazy_view_callee(@nospecialize(f)) = f isa GlobalRef && isdefined(f.mod, f.name) &&
    _runtime_call(_cell_lazy_view, getglobal(f.mod, f.name))::Bool
_is_ref_to(@nospecialize(f), name::Symbol) = f isa GlobalRef && f.mod === (@__MODULE__) &&
    f.name === name
# Names bound to a lazy view's result, and the names they are rebound to (`x = v`,
# `let x = v`). The program is straight-line, so a name is bound before it is read.
function _lazy_view_names!(lazy::Set{Symbol}, @nospecialize(x))
    x isa Expr || return lazy
    if x.head === :(=)
        lhs, rhs = x.args[1], x.args[2]
        lhs isa Expr && lhs.head === :(::) && (lhs = lhs.args[1])
        if lhs isa Symbol && (rhs isa Expr && rhs.head === :call && _lazy_view_callee(rhs.args[1]) ||
                              rhs isa Symbol && rhs in lazy)
            push!(lazy, lhs)
        end
    end
    for a in x.args
        _lazy_view_names!(lazy, a)
    end
    lazy
end
# `_cell_source_rows(source, rows)`, or `_partition_statement_call(_cell_source_rows,
# source, rows)` in a partition body, with `source` one of those names.
function _reads_rows_of(lazy::Set{Symbol}, @nospecialize(x))
    x isa Expr || return false
    if x.head === :call
        a = x.args
        source = if _is_ref_to(a[1], :_partition_statement_call) && length(a) >= 3 &&
                    _is_ref_to(a[2], :_cell_source_rows)
            a[3]
        elseif _is_ref_to(a[1], :_cell_source_rows) && length(a) >= 2
            a[2]
        else
            nothing
        end
        source isa Symbol && source in lazy && return true
    end
    any(a -> _reads_rows_of(lazy, a), x.args)
end

_prepare_ad_pullback(kernel::_ADKernel, resolver,
                     backend::DifferentiationInterface.AbstractADType,
                     seed, args::Tuple, kwargs::NamedTuple, active;
                     progress = nothing) =
    _prepare_ad_operator(Val(:pullback), kernel, resolver, backend, (seed,),
                         args, kwargs, active; progress)

# Tangent operators validate the exemplar directions against the resolved
# active point before DI sees them, so a direction count/shape mistake names
# the boundary instead of failing inside the backend.
function _prepare_ad_tangent_operator(op::Val, kernel::_ADKernel, resolver,
                                      backend::DifferentiationInterface.AbstractADType,
                                      tangents, args::Tuple, kwargs::NamedTuple,
                                      active; progress = nothing)
    _ad_check_tangents(tangents)
    resolved = _ad_resolve(resolver, args, kwargs)
    active_selector = _ad_active_selector(kernel, active)
    point, _ = _ad_arguments(Val(active_selector), resolved)
    _ad_check_tangents(point, tangents)
    _prepare_ad_operator(op, kernel, resolver, backend,
                         _ad_tangents_point(point, tangents), args, kwargs, active;
                         progress)
end

"""
    prepare_ad(spec, backend, args...; active, want, bound=(;), retain=(), warm=false, native_forward_batch=false, type_stability=nothing, type_stability_level=nothing, progress=nothing, kwargs...)

Prepare a reusable DifferentiationInterface gradient of the explicit scalar
`want` port in a [`KernelSpec`](@ref). `active` names one selected HAVE port or
an ordered tuple of ports that remain differentiable; all other selected HAVE
values are rebound on every call and passed as `Constant` contexts. A tuple
selector is differentiated as one structured point, and gradients are returned
in the same order.

`retain = (:name, ...)` names further WANT ports whose values the gradient's
own primal sweep also returns: [`ad_value_gradient_and_retained!`](@ref)
yields `(value, gradient, retained)` with `retained` a `NamedTuple` of those
values at the same point, with no second primal pass. Only the scalar `want`
is differentiated. Retention needs a backend that evaluates the objective
once at the point and keeps its writes ([`ad_retains_primal_sweep`](@ref);
reverse-mode `AutoEnzyme`); other backends are refused at preparation.

The ordinary authored call surface is preserved: positional defaults and
keyword HAVE ports are resolved exactly as they are by `prepare(spec)`. The
preparation arguments are type/shape exemplars, not frozen data. Some
preparations also evaluate the program at them: a
[`NonAllocatingKernel`](@ref) seeds its buffers with one primal call there
(see its method), `warm = true` runs one gradient there, and an objective
whose declared type is not a `Number` and whose inferred type is not one
either is checked by one call there. None needs a point where the program
evaluates. A program that throws at the exemplars is prepared anyway, with a
warning that names the error; the objective check then falls back to
inference, and only an objective that inference does not prove a `Number`
is refused, with the program's error as the cause.

The backend's package must be loaded in the calling session (`using Enzyme`
for `AutoEnzyme`); the backend value alone does not load
DifferentiationInterface's backend extension, and preparation without it
fails loudly naming the missing `using`.

A prepared operator serves one caller at a time, so no other thread updates
the shadows its derivative accumulates into. Where the loaded Enzyme has
`Enzyme.set_atomic_add`, a reverse-mode `AutoEnzyme` that leaves that setting
to Enzyme (`AutoEnzyme()`, `AutoEnzyme(; mode = Enzyme.Reverse)`, or the
reverse part of a `SecondOrder`) is prepared with `set_atomic_add(mode,
false)`: plain shadow updates, where Enzyme would otherwise compile atomic ones
in any process with several default-pool threads. A program that itself starts
or waits for a task (a `Threads.@spawn`, as in NNlib's `conv`) cannot take plain
updates, because a task's reverse pass runs beside its caller's; Enzyme refuses
them for it with an `EnzymeAtomicAddError`, so the preparation prepares that
program again with the mode as given, which leaves the setting to Enzyme. It
meets that refusal when it checks the derivative (`type_stability_level =
:all`, the default) or warms it; a preparation that does neither evaluates
nothing, and its first call raises the refusal: pass `warm = true` for such a
program. A mode that sets the switch either way is kept, and a mode's own
`false` still meets the refusal. Every `prepare_ad_*` preparation does the
same, and the prepared operator stores the backend it was prepared with.

A non-empty `bound` NamedTuple runs the [`partial_evaluation`](@ref) pre-pass
first: the named ports are fixed to the supplied values, their data-only
subgraph executes once during preparation, and both the differentiated call
and its `Constant` contexts cover only the remaining ports. `args` and
`active` then refer to those remaining ports positionally; authored keyword
arguments do not apply to a bound preparation. Array-valued residual constants
are passed to the backend as hidden `Constant` contexts rather than captured in
the differentiated callable; this does not change the public HAVE boundary.
Bound views cross as owning copies with identical contents, since a
prebuilt view operand defeats reverse-mode static activity analysis.

Like [`prepare`](@ref), preparation checks that the kernel is type stable for
the exemplar argument types: each value of the kernel at
`type_stability_level = :values`, and at `:rk` and `:all` (the default) also
the code of the callable the backend differentiates. It warns once per process
about each finding and continues. A non-concrete value makes every recipe and
plate cell that reads it dispatch dynamically, and native reverse mode may
refuse the derivative. `type_stability = :error` refuses such a kernel instead,
throwing a [`TypeInstabilityError`](@ref) that names every finding. Both
keywords default to the enclosing preparation's setting or the project's
preference, as for [`prepare`](@ref). Every `prepare_ad_*` preparation takes
the same keywords.

With native Enzyme (`AutoEnzyme`, or a `SecondOrder` with an `AutoEnzyme`
part), a gradient runs the derivative Enzyme compiles from that code. At
`type_stability_level = :all` preparation also checks that derivative: it
evaluates the prepared operator once at a copy of the exemplar, compiling it
as `warm = true` does, and reads Enzyme's report of the derivatives that
evaluation ran ([`ad_derivative_report`](@ref)). A call the derivative
dispatches at run time, a call Enzyme differentiates at run time, and a boxed
value, on a path that returns in the code Enzyme differentiates, are findings
of `type_stability`: warned once per process, or refused with
`type_stability = :error`. So are such calls in code the derivative runs
without differentiating it, outside Julia's own functions, where the loaded
Enzyme has the dogfood repair `derivative_report_reachability`; without it that
code is left to the check of the program's own code. `:rk` and `:values`
check the primal only. The derivative's allocations, on Julia's heap or native
(Enzyme's tape, which `@allocated` does not count), follow `ad_allocations`:
`:ignore`, the default, only lists them in [`ad_derivative_report`](@ref);
`:warn` warns once per process; `:error` refuses the preparation with a
[`DerivativeAllocationError`](@ref). A setting other than `:ignore` checks the
derivative at every level. `ad_allocations` is a keyword of every
`prepare_ad*` and a preference of the same name, scoped like
`type_stability`. Reading the report needs the Enzyme dogfood repair
`derivative_report` (dogfood 83ff174a or later); with another Enzyme the
derivative is not checked, and a preparation checked with
`type_stability = :error` or with `ad_allocations` warns once per process that
it is not. If the program throws at the exemplar, preparation warns and keeps
the prepared operator: the check covers the derivatives that evaluation
reached.

`warm = true` compiles the gradient during preparation for the exemplar's
argument types, so evaluations with those types run compiled code. It infers
the prepared call, which builds a backend derivative compiled during type
inference (`AutoEnzyme`) without stalling JIT compilation on other threads,
then evaluates the gradient once at a copy of the exemplar. An array active
input warms `ad_value_and_gradient!`; any other warms
[`ad_value_and_gradient`](@ref). The default compiles at the first evaluation,
except where the derivative check above evaluates the gradient at preparation.
If the program throws at the exemplar, preparation warns and returns the
prepared gradient: whatever that evaluation did not reach compiles at its
first call instead.

`progress` takes a Treebars node, on which the preparation shows its phases
with their elapsed times: "build the program to differentiate", "check its
type stability", and "prepare, compile and check the derivative" (where
native Enzyme compiles the derivative). The default `nothing` records nothing;
the result is the same either way.

With `AutoEnzyme()` (no explicit mode), `native_forward_batch = true` requests
one ordinary Enzyme forward sweep with one tangent lane per coordinate. It applies
to a single active `Vector{Float64}` of one to four entries and no retained
WANT values. The exemplar length fixes the batch width; calls with another
length use the stored ordinary reverse preparation. It does not rewrite the
kernel or attach a derivative rule. Explicit reverse mode stays reverse even
when this optimization hint is set. This is an explicit option for measured
small-width workloads; the default remains ordinary reverse preparation.
"""
function prepare_ad(spec::KernelSpec,
                    backend::DifferentiationInterface.AbstractADType,
                    args...; active, want, bound = NamedTuple(),
                    retain::Tuple = (), warm::Bool = false,
                    native_forward_batch::Bool = false, type_stability = nothing,
                    type_stability_level = nothing,
                    ad_allocations = nothing, simplify = nothing,
                    bound_statistics = nothing, progress = nothing, kwargs...)
    _with_settings(simplify, bound_statistics) do
        _with_type_stability(type_stability, type_stability_level, ad_allocations) do
            kernel, resolver, keywords =
                _ad_spec_boundary(spec, want, bound, kwargs; retain)
            native_forward_batch ?
                _prepare_native_forward_batch_ad(kernel, resolver, backend, args,
                    keywords, active; retain, warm, progress) :
                _prepare_ad(kernel, resolver, backend, args, keywords, active;
                            retain, warm, progress)
        end
    end
end

"""
    prepare_ad(kernel, backend, args...; active, retain=(), warm=false, native_forward_batch=false, progress=nothing)

Prepare a reusable gradient for a low-level [`PreparedKernel`](@ref) whose
boundary is already fully selected. Such kernels accept only their positional
HAVE values and must expose exactly one scalar WANT. `active` may be one port
identifier or an ordered tuple of identifiers. With `retain`, the kernel's
WANT ports are the scalar objective plus the retained ports named there, whose
values the gradient's primal sweep returns (see the `KernelSpec` method).
`warm = true` compiles the gradient during preparation, as for the `KernelSpec`
method. `native_forward_batch` has the same bounded native meaning as for the
`KernelSpec` method.

The backend's package must be loaded in the calling session (`using Enzyme`
for `AutoEnzyme`); the backend value alone does not load
DifferentiationInterface's backend extension, and preparation without it
fails loudly naming the missing `using`.
"""
function prepare_ad(kernel::PreparedKernel,
                    backend::DifferentiationInterface.AbstractADType,
                    args...; active, retain::Tuple = (), warm::Bool = false,
                    native_forward_batch::Bool = false, type_stability = nothing,
                    type_stability_level = nothing, ad_allocations = nothing,
                    progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        keywords = _ad_reject_low_level_keywords(kernel, kwargs)
        native_forward_batch ?
            _prepare_native_forward_batch_ad(kernel, tuple, backend, args,
                keywords, active; retain, warm, progress) :
            _prepare_ad(kernel, tuple, backend, args, keywords, active;
                        retain, warm, progress)
    end
end

"""
    prepare_ad(kernel, backend, args...; active, retain=(), warm=false, progress=nothing) -> PreparedADKernel

Prepare a reusable gradient for a low-level [`NonAllocatingKernel`](@ref)
whose boundary is already fully selected. Such kernels accept only their
positional HAVE values. `active` may be one port identifier or an ordered tuple
of identifiers. Leave one scalar objective and name all other WANT ports in
`retain`, as for a [`PreparedKernel`](@ref). Retention requires a backend
that keeps the primal sweep ([`ad_retains_primal_sweep`](@ref)).
[`ad_value_gradient_and_retained!`](@ref) returns an owned
snapshot of those values. [`ad_value_and_gradient!`](@ref) skips that copy.
Retention keeps the exemplar buffers to avoid a second primal sweep.
Steps that support changing sizes, such as broadcasts, may allocate
each time the size differs.

The preparation seeds the kernel's caches once with the exemplar arguments,
then differentiates the same step program through AD-owned concretely-typed
cache copies threaded as a `DifferentiationInterface.Cache` context, so the
backend shadows them itself. Cache steps that cannot see the active input
(bound constants in particular) run as plain operation calls inside the
differentiated program: storing caller-owned constant data into a shadowed
slot would be a static-activity error. The kernel's borrowed primal caches
are never exposed to the backend, and primal calls keep using them
independently of the prepared object. Bound values, and the steps that read
only bound values (computed once during preparation), reach the backend as
hidden `DifferentiationInterface.Constant` contexts, as for a dataflow kernel,
so the differentiated callable carries no bound data.

The seeding call evaluates the program's operations with a buffer, and what
those read, at the exemplar arguments. Their values therefore decide which
operations the gradient gives a reusable buffer: those that call reaches, which
excludes a branch it does not take. The exemplar
must allow evaluation when retaining outputs, to establish their types.
Otherwise, if one of these operations throws there
(an ODE that does not integrate at the exemplar, a domain error), preparation
warns, naming the error, and continues. Operations that call did not reach
may allocate on every gradient call, as an untaken branch's do. Prepare at
a point where the program evaluates. An `InterruptException` is rethrown.

On Julia 1.12, if Enzyme does not report the repair `noinline_replaced_calls`,
an Enzyme derivative throws `ReactiveKernels.NewArrayGradientError` when a
broadcast needs a new array. Its buffer may be missing, have different
axes or a different element type, be read as a whole or share storage
with another operand. Without the repair the derivative can silently give
a wrong answer, overwrite a buffer or write past its end.
This applies in both forward and reverse mode, even for a shorter
result. It can also happen at unchanged lengths when the call takes a
different branch or a loop reads the array it would fill. A refused call
does not renew the buffers. The kernel itself can still make a new array.

Result types must be stable across calls. A step whose result type changes
after preparation fails loudly. A materialized plate or scan that fills a
fixed buffer also requires the exemplar shape. Prepare the gradient again
for a different shape. Like every [`PreparedADKernel`](@ref), the stored
preparation is mutable and not thread-safe. Prepare one per concurrent caller.

Forward-mode backends that push dual numbers through the differentiated
arguments (e.g. `AutoForwardDiff`) are not supported: the cache slots cannot
carry duals, and preparation fails loudly inside the backend. Reverse-mode
(`AutoEnzyme`) and primal-call-based (finite-difference) backends work.
`warm = true` compiles the gradient during preparation, as for the `KernelSpec`
method.

The backend's package must be loaded in the calling session (`using Enzyme`
for `AutoEnzyme`); the backend value alone does not load
DifferentiationInterface's backend extension, and preparation without it
fails loudly naming the missing `using`.
"""
function prepare_ad(kernel::NonAllocatingKernel,
                    backend::DifferentiationInterface.AbstractADType,
                    args...; active, retain::Tuple = (), warm::Bool = false,
                    type_stability = nothing, type_stability_level = nothing,
                    ad_allocations = nothing, progress = nothing,
        kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        keywords = _ad_reject_low_level_keywords(kernel, kwargs)
        _prepare_ad(kernel, tuple, backend, args, keywords, active;
                    retain, warm, progress)
    end
end

# A batched gradient callable owns the scalar AD preparation plus the same
# trailing-axis metadata as `ReplicatedKernel`. The distinction matters: its
# scalar target takes an already-reordered DI point and Constant contexts, not
# the ordinary kernel ABI.
struct _ReplicatedADKernel{B,BT,AT,K,IN}
    prepared::K
    inputs::IN
end

@inline function (k::_ReplicatedADKernel{B})(args::Vararg{Any,N}) where {B,N}
    length(args) == length(k.inputs) || throw(MethodError(k, args))
    _replica_ad_call(k, args, getfield(args, first(B)))
end

inputs(k::_ReplicatedADKernel) = k.inputs
outputs(k::_ReplicatedADKernel) = outputs(k.prepared.kernel)
code_expr(k::_ReplicatedADKernel; kwargs...) = code_expr(k.prepared.kernel; kwargs...)

function Base.show(io::IO, k::_ReplicatedADKernel{B}) where {B}
    names = Tuple(k.inputs[i].name for i in B)
    print(io, "ReplicatedADKernel(batched=", names, ", target=")
    show(io, k.prepared)
    print(io, ")")
end

function replica(prepared::PreparedADKernel{I}; batched) where {I}
    boundary = inputs(prepared.kernel)
    indices = _replica_batch_indices(boundary, batched, prepared.kernel.plan.graph)
    input_types = Tuple{(valtype(boundary[i]) for i in indices)...}
    foreach(_replica_rank, input_types.parameters)
    active_type = I isa Int ? valtype(boundary[I]) :
        Tuple{(valtype(boundary[index]) for index in I)...}
    _ReplicatedADKernel{indices,input_types,active_type,
                        typeof(prepared),typeof(boundary)}(
        prepared, boundary)
end

function _replica_ad_validation(k::_ReplicatedADKernel{B}, args, marker) where {B}
    replica_count = size(marker, ndims(marker))
    for index in B
        arg = getfield(args, index)
        input = k.inputs[index]
        expected_rank = _replica_rank(valtype(input)) + 1
        ndims(arg) == expected_rank || throw(DimensionMismatch(
            "replica port :$(input.name) has rank $(ndims(arg)); " *
            "expected $expected_rank (scalar rank plus one trailing replica axis)"))
        size(arg, ndims(arg)) == replica_count || throw(DimensionMismatch(
            "replica port :$(input.name) has $(size(arg, ndims(arg))) " *
            "replicas; expected $replica_count"))
    end
    replica_count
end

@inline _replica_ad_native_arg(arg, ::Type{T}, replica_index) where {T<:Number} =
    arg[replica_index]
@inline _replica_ad_native_arg(arg, ::Type{T}, replica_index) where {T<:AbstractArray} =
    _replicated_admit(T, copy(selectdim(arg, ndims(arg), replica_index)))

function _replica_ad_scalar_args(
        ::_ReplicatedADKernel{B,BT}, args, replica_index) where {B,BT}
    ntuple(length(args)) do argument_index
        position = findfirst(==(argument_index), B)
        position === nothing ? getfield(args, argument_index) :
            _replica_ad_native_arg(
                getfield(args, argument_index),
                BT.parameters[position], replica_index)
    end
end

function _replica_ad_call(
        k::_ReplicatedADKernel{B,BT,AT}, args, marker) where {B,BT,AT}
    count = _replica_ad_validation(k, args, getfield(args, first(B)))
    results = map(1:count) do replica_index
        scalar_args = _replica_ad_scalar_args(k, args, replica_index)
        ad_value_and_gradient(k.prepared, scalar_args...)
    end
    _replica_ad_stack(first.(results), valtype(only(outputs(k)))),
        _replica_ad_stack(last.(results), AT)
end

function ad_value_and_gradient(
        k::_ReplicatedADKernel{B,BT,AT}, args::Vararg{Any,N}) where {B,BT,AT,N}
    _replica_ad_call(k, args, getfield(args, first(B)))
end

function ad_gradient(
        k::_ReplicatedADKernel{B}, args::Vararg{Any,N}) where {B,N}
    last(_replica_ad_call(k, args, getfield(args, first(B))))
end

_replica_ad_stack(values, ::Type{T}) where {T<:Number} = collect(values)
_replica_ad_stack(values, ::Type{T}) where {T<:AbstractArray} = stack(values)
function _replica_ad_stack(values, ::Type{T}) where {T<:Tuple}
    ntuple(length(T.parameters)) do component
        _replica_ad_stack(
            map(value -> getfield(value, component), values),
            T.parameters[component])
    end
end
_replica_ad_stack(values, ::Type{T}) where {T} = throw(ArgumentError(
    "replica AD active ports must be Numbers or AbstractArrays; got $T"))

"""
    prepare_ad_pullback(spec, backend, seed, args...;
                        active, want, kwargs...) -> PreparedADPullback
    prepare_ad_pullback(kernel, backend, seed, args...;
                        active) -> PreparedADPullback

Prepare a reusable reverse pullback (vector-Jacobian product) of the explicit
`want` port or ordered tuple of ports. `seed` is an exemplar output cotangent.
Unlike [`prepare_ad`](@ref), the selected WANT may be non-scalar. One HAVE port
or an ordered tuple of HAVE ports is active, and all other current HAVE values
are rebound as `Constant` contexts on every call.

Several WANT ports (`want = (:a, :b, ...)`, or a low-level kernel prepared
with several) are differentiated together as the kernel's tuple result, the
way `prepare(spec; want = (:a, :b, ...))` evaluates them in one sweep. `seed`
is then a tuple with one cotangent per port, in WANT order, each shaped like
its port's value, and the pullback returns the active cotangent of
`Σᵢ ⟨seedᵢ, yᵢ⟩`, the sum of every port's vector-Jacobian product, from one
primal and one reverse sweep (the gradient of that seeded inner product).
`ad_value_and_pullback` returns the tuple of port values; a backend that keeps
its primal sweep ([`ad_retains_primal_sweep`](@ref), reverse-mode `AutoEnzyme`)
yields them from the same sweep, any other with one separate primal
evaluation.

A selected port that no active HAVE port reaches (bound data alone, inactive
HAVE values alone, or an inactive HAVE port) has a zero derivative: it is left
out of the differentiated call and adds nothing to the pullback, and its value
comes from the same sweep. When no selected port depends on an active port,
the pullback is zero and no backend runs.

The backend's package must be loaded in the calling session (`using Enzyme`
for `AutoEnzyme`); the backend value alone does not load
DifferentiationInterface's backend extension, and preparation without it
fails loudly naming the missing `using`.
"""
function prepare_ad_pullback(
        spec::KernelSpec, backend::DifferentiationInterface.AbstractADType,
        seed, args...; active, want, type_stability = nothing,
        type_stability_level = nothing, ad_allocations = nothing,
        progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        kernel = _ad_spec_kernel(spec, want; scalar_output = false, audited = true)
        _prepare_ad_pullback(
            kernel, _ad_resolver(spec), backend, seed, args,
            NamedTuple(kwargs), active; progress)
    end
end

function prepare_ad_pullback(
        kernel::_ADKernel,
        backend::DifferentiationInterface.AbstractADType,
        seed, args...; active, type_stability = nothing,
        type_stability_level = nothing, ad_allocations = nothing,
        progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        keywords = _ad_reject_low_level_keywords(kernel, kwargs)
        _prepare_ad_pullback(kernel, tuple, backend, seed, args, keywords, active; progress)
    end
end

"""
    ad_gradient(spec, backend, args...; active, want, kwargs...)
    ad_gradient(kernel, backend, args...; active)
    ad_gradient(prepared, args...; kwargs...)

Compute a gradient with respect to one named active HAVE port or an ordered
tuple of ports. The `KernelSpec` form selects an explicit scalar `want` and
preserves authored defaults and keywords. The low-level `PreparedKernel` /
`NonAllocatingKernel` forms require an already selected, positional,
single-scalar boundary. The reusable form uses a [`PreparedADKernel`](@ref)
returned by [`prepare_ad`](@ref). Tuple selectors return tuple gradients in the
same order from one differentiation call.

The one-shot forms require the backend's package to be loaded in the calling
session (`using Enzyme` for `AutoEnzyme`); the backend value alone does not
load DifferentiationInterface's backend extension.
"""
function ad_gradient(spec::KernelSpec,
                     backend::DifferentiationInterface.AbstractADType,
                     args...; active, want, bound = NamedTuple(), kwargs...)
    _ad_require_backend_packages(backend)
    kernel = _ad_spec_kernel(spec, want, bound)
    if !isempty(bound)
        _ad_reject_bound_keywords(NamedTuple(kwargs))
        call, point, contexts, _, _ = _ad_call(kernel, args, active)
        gradient = DifferentiationInterface.gradient(
            call, backend, point, contexts...)
        return _ad_restore_cotangent(point, gradient)
    end
    resolver = _ad_resolver(spec)
    resolved = _ad_resolve(resolver, args, NamedTuple(kwargs))
    call, point, contexts, _, _ = _ad_call(kernel, resolved, active)
    gradient = DifferentiationInterface.gradient(
        call, backend, point, contexts...)
    _ad_restore_cotangent(point, gradient)
end

function ad_gradient(kernel::PreparedKernel,
                     backend::DifferentiationInterface.AbstractADType,
                     args...; active, kwargs...)
    _ad_require_backend_packages(backend)
    isempty(kwargs) || throw(ArgumentError(
        "a low-level PreparedKernel has a positional HAVE boundary and does " *
        "not accept keywords; use a KernelSpec to preserve authored keywords"))
    call, point, contexts, _, _ = _ad_call(kernel, args, active)
    gradient = DifferentiationInterface.gradient(
        call, backend, point, contexts...)
    _ad_restore_cotangent(point, gradient)
end

function ad_gradient(kernel::NonAllocatingKernel,
                     backend::DifferentiationInterface.AbstractADType,
                     args...; active, kwargs...)
    _ad_require_backend_packages(backend)
    isempty(kwargs) || throw(ArgumentError(
        "a low-level NonAllocatingKernel has a positional HAVE boundary and " *
        "does not accept keywords; use a KernelSpec to preserve authored " *
        "keywords"))
    call, point, contexts, _, _ = _ad_call(kernel, args, active)
    gradient = DifferentiationInterface.gradient(
        call, backend, point, contexts...)
    _ad_restore_cotangent(point, gradient)
end

# The argument types of the callable the backend differentiates.
_ad_call_argument_types(point, contexts) =
    (Core.Typeof(point),
     map(c -> Core.Typeof(DifferentiationInterface.unwrap(c)), contexts)...)

function _ad_prepared_arguments(
        prepared::PreparedADOperator{I}, args, kwargs::NamedTuple, storage=nothing) where {I}
    resolved = _ad_resolve(prepared.resolver, args, NamedTuple(kwargs))
    length(resolved) == length(inputs(prepared.kernel)) || throw(ArgumentError(
        "selected HAVE boundary expects $(length(inputs(prepared.kernel))) " *
        "values; got $(length(resolved))"))
    point, contexts =
        _ad_arguments(Val(I), (resolved..., prepared.external_values...), storage)
    _ad_renew!(prepared, resolved, point, contexts)
    point, contexts
end

function ad_gradient(prepared::PreparedADKernel, args::Vararg{Any,N}; kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    gradient = DifferentiationInterface.gradient(
        prepared.call, _ad_preparation(prepared.preparation), prepared.backend,
        point, contexts...)
    _ad_renew_seen!(prepared)
    _ad_restore_cotangent(point, gradient)
end

"""
    ad_value_and_gradient(prepared, args...; kwargs...)

Compute a scalar value and gradient without requiring caller-owned gradient
storage. This is the structured counterpart to `ad_value_and_gradient!`:
it preserves DifferentiationInterface's returned cotangent structure, including
`NamedTuple` active inputs supported by the backend.
"""
function ad_value_and_gradient(
        prepared::PreparedADKernel, args::Vararg{Any,N}; kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    _ad_prepared_value_and_gradient(prepared, point, contexts)
end

function _ad_prepared_value_and_gradient(prepared, point, contexts)
    value, gradient = DifferentiationInterface.value_and_gradient(
        prepared.call, _ad_preparation(prepared.preparation), prepared.backend,
        point, contexts...)
    _ad_renew_seen!(prepared)
    value, _ad_restore_cotangent(point, gradient)
end

"""
    ad_pullback(spec, backend, seed, args...; active, want, kwargs...)
    ad_pullback(kernel, backend, seed, args...; active)
    ad_pullback(prepared, seed, args...; kwargs...)

Evaluate a reverse pullback for one output cotangent `seed`, returning the
cotangent of the selected active HAVE port. For a vector-valued WANT this is the
vector-Jacobian product `J' * seed`; constructing a full Jacobian still requires
multiple seeds. Over several WANT ports, `seed` holds one cotangent per port
and the result is the sum of their vector-Jacobian products, from one primal
and one reverse sweep (see [`prepare_ad_pullback`](@ref)). A seed or argument
that shares memory with a value an earlier call on the same prepared
non-allocating pullback returned is copied first (see
[`ad_value_and_pullback`](@ref)).

The one-shot forms require the backend's package to be loaded in the calling
session (`using Enzyme` for `AutoEnzyme`); the backend value alone does not
load DifferentiationInterface's backend extension.
"""
function ad_pullback(spec::KernelSpec,
                     backend::DifferentiationInterface.AbstractADType,
                     seed, args...; active, want, kwargs...)
    _ad_require_backend_packages(backend)
    kernel = _ad_spec_kernel(spec, want; scalar_output = false)
    resolved = _ad_resolve(_ad_resolver(spec), args, NamedTuple(kwargs))
    _ad_unprepared_pullback(kernel, backend, seed, resolved, active)
end

function ad_pullback(kernel::_ADKernel,
                     backend::DifferentiationInterface.AbstractADType,
                     seed, args...; active, kwargs...)
    _ad_require_backend_packages(backend)
    _ad_reject_low_level_keywords(kernel, kwargs)
    _ad_unprepared_pullback(kernel, backend, seed, args, active)
end

function _ad_unprepared_pullback(kernel::_ADKernel, backend, seed,
                                 resolved::Tuple, active)
    call, point, contexts, _, _ =
        _ad_call(kernel, resolved, active; scalar_output = false, seed)
    _ad_restore_cotangent(point,
        _ad_unprepared_pullback_call(call, backend, point, seed, contexts))
end

_ad_unprepared_pullback_call(call, backend, point, seed, contexts) =
    only(DifferentiationInterface.pullback(
        call, backend, point, (seed,), contexts...))
_ad_unprepared_pullback_call(call::_ADSeededCall, backend, point, seed,
                             contexts) =
    DifferentiationInterface.gradient(
        call, backend, point, _ad_seeded_contexts(contexts, seed)...)
_ad_unprepared_pullback_call(::_ADConstantCall, backend, point, seed, contexts) =
    _ad_zero_cotangent(point)

# A NonAllocatingKernel pullback writes its port values into storage its
# preparation owns, the AD cache slots of its `Cache` context, and returns
# them from there: a returned value is borrowed until the next call on that
# preparation overwrites it. A caller can pass such a value, or storage
# overlapping it, back into a later call as an argument or the seed, and that
# call would overwrite the input while still reading it. Each prepared
# pullback therefore copies an input that shares memory with that storage
# before the call, so the call computes with the contents its inputs had when
# it was made. The box holding the last sweep's port values is left out: the
# call replaces its contents without writing into the arrays it held. An input
# disjoint from the owned storage is passed on unchanged, with no copy.
_ad_owned_storage(prepared) = _ad_cache_contents(
    _ad_without_value_box(prepared.call, prepared.external_values))
_ad_without_value_box(::_ADSeededCall{true}, values::Tuple) = Base.front(values)
_ad_without_value_box(call, values::Tuple) = values
_ad_cache_contents(::Tuple{}) = ()
_ad_cache_contents(values::Tuple) = (_ad_cache_content(first(values))...,
    _ad_cache_contents(Base.tail(values))...)
_ad_cache_content(context::DifferentiationInterface.Cache) =
    (DifferentiationInterface.unwrap(context),)
_ad_cache_content(context) = ()

# A value of such a type holds no array a caller's value could share memory
# with: isbits values (`nothing`, numbers, `Bool`s) and what the walks below
# never enter. Decided from the type, so the walks skip such fields and
# elements without visiting them.
_ad_holds_no_storage(::Type{T}) where {T} =
    isbitstype(T) || T <: Union{Function,Module,Type,Symbol,String}

# The fields of a `T` the walk over held storage reads. A nested plate calls
# the cell body over its runtime tables. The plan and syntax tree contain
# partially filled dictionaries and cycles.
_ad_walked_fields(::Type{T}) where {T} = ntuple(identity, fieldcount(T))
_ad_walked_fields(::Type{T}) where {T<:NonAllocatingKernel} =
    map(name -> Base.fieldindex(T, name), (:f, :tables))
_ad_walked_fields(::Type{T}) where {T<:PreparedKernel} =
    map(name -> Base.fieldindex(T, name), (:f, :constants, :callables))

# The walks below are generated from the types they read: one check per field
# that can hold storage, read in place through every tuple, named tuple or
# other immutable struct for which `inline` holds, and a call `leaf(value)` at
# any other value. Recursing through `Base.tail` instead lost the element
# types of a wide tuple (bound data with hundreds of fields) past Julia's
# tuple-length limit, so each step dispatched dynamically and copied the rest
# of the tuple: quadratic in its length. Passing an immutable value to a call
# that Julia 1.10 did not inline boxed it.
function _ad_fields_check(::Type{T}, value, leaf, inline) where {T}
    checks = Any[]
    for i in _ad_walked_fields(T)
        check = _ad_value_check(fieldtype(T, i), :(getfield($value, $i)),
                                leaf, inline)
        check === false && continue
        push!(checks, T <: Union{Tuple,NamedTuple} ? check :
                      :(isdefined($value, $i) && $check))
    end
    isempty(checks) ? false : foldr((a, b) -> Expr(:||, a, b), checks)
end
_ad_value_check(::Type{T}, value, leaf, inline) where {T} =
    _ad_holds_no_storage(T) ? false :
    inline(T) ? _ad_fields_check(T, value, leaf, inline) : leaf(value)
_ad_inline_tuple(::Type{T}) where {T} =
    isconcretetype(T) && T <: Union{Tuple,NamedTuple}
_ad_inline_immutable(::Type{T}) where {T} =
    isconcretetype(T) && isstructtype(T) && !ismutabletype(T) &&
    !(T <: AbstractArray)
_ad_held_leaf(value) = :(_ad_any_array(f, x, $value))

# Whether a caller's value `x` may share memory with what `held` holds.
# A conservative match (e.g. disjoint views of one parent) costs only a copy.
_ad_shares_memory(x, held, ids = nothing) = false
@generated _ad_shares_memory(x::X, held, ids) where {X<:Union{Tuple,NamedTuple}} =
    _ad_fields_check(X, :x, value -> :(_ad_shares_memory($value, held, ids)),
                     _ad_inline_tuple)
_ad_shares_memory(x::Base.RefValue, held, ids) =
    isassigned(x) && _ad_shares_memory(x[], held, ids)

function _ad_shares_memory(x::AbstractArray, held, ids)
    held === () && return false
    _ad_holds_no_storage(eltype(x)) &&
        return _ad_any_array(_shares_storage, x, held)
    # Comparing every row of a ragged seed with every cached row is quadratic.
    # Index the arrays' identities (`_storage_identities`), including the outer array
    # and view parents. Refill the index as rows can change per call.
    ids = ids === nothing ? Dict{UInt,Nothing}() : empty!(ids)
    _ad_any_array(_ad_record_storage!, ids, x)
    _ad_any_array(_ad_storage_match, ids, held)
end

function _ad_record_storage!(ids, a)
    for id in _storage_identities(a)
        ids[id] = nothing
    end
    false
end
_ad_storage_match(ids, a) = any(id -> haskey(ids, id), _storage_identities(a))

# Pass the array or dictionary separately. Julia 1.10 boxed a closure
# capturing it (or a Set wrapper) on each visit to a nested cell's tables.
function _ad_any_array(f::F, x, a::AbstractArray) where {F}
    f(x, a) && return true
    _hides_storage(typeof(a)) && return _ad_any_field(f, x, a)
    _ad_holds_no_storage(eltype(a)) && return false
    # A scratch slot can be empty until its cell first runs. Later slots
    # can already hold arrays that overlap an input.
    for i in eachindex(a)
        isassigned(a, i) && _ad_any_element(f, x, a, i) && return true
    end
    false
end
# An array type that hides what it stores (`_hides_storage`) holds what its fields do.
@generated _ad_any_field(f::F, x, a::A) where {F,A} =
    _ad_fields_check(A, :a, _ad_held_leaf, _ad_inline_immutable)
# Element `i` of `a`, read in place like a field.
@generated _ad_any_element(f::F, x, a::A, i) where {F,A} = Expr(:block,
    :(element = a[i]),
    _ad_value_check(eltype(A), :element, _ad_held_leaf, _ad_inline_immutable))
# References, mutable structs and dynamically typed values the generated
# checks reach, and the held values a walk starts from.
@generated _ad_any_array(f::F, x, held::H) where {F,H} =
    isstructtype(H) && !_ad_holds_no_storage(H) ?
        _ad_fields_check(H, :held, _ad_held_leaf, _ad_inline_immutable) : false

# `x` itself when it shares no memory with `held`, else a copy of the same type.
_ad_unshared(x, held, ids = nothing) =
    _ad_shares_memory(x, held, ids) ? _ad_snapshot(x) : x
# Keep wide seeds concrete through the alias check as well. Literal field
# indices also keep dissimilar inputs (e.g. a matrix and a vector) distinct.
@generated function _ad_unshared(x::Tuple, held, ids)
    entries = [:(_ad_unshared(getfield(x, $i), held, ids)) for i in 1:fieldcount(x)]
    Expr(:tuple, entries...)
end
_ad_unshared(x::NamedTuple{N}, held, ids) where {N} =
    NamedTuple{N}(_ad_unshared(values(x), held, ids))
_ad_unshared(x::Number, held, ids) = x
_ad_snapshot(x::Array) = isbitstype(eltype(x)) ? copy(x) : deepcopy(x)
_ad_snapshot(x) = deepcopy(x)

# The seed, active point and contexts of one prepared pullback call, with every
# caller input that shares memory with the preparation's owned storage copied.
# The prepared pullback entries take their arguments as `Vararg{Any,N}`: left
# to Julia's default, their keyword bodies were compiled for unspecialized
# trailing arguments once these checks joined them, boxing the argument tuple
# and reading its fields dynamically (624 B per call for two arguments).
function _ad_pullback_inputs(prepared, seed, args, kwargs::NamedTuple)
    owned = _ad_owned_storage(prepared)
    ids = prepared.storage
    point, contexts = _ad_prepared_arguments(
        prepared, _ad_unshared(args, owned, ids), _ad_unshared(kwargs, owned, ids))
    _ad_unshared(seed, owned, ids), point, contexts
end

# Caller-owned storage for an in-place pullback that overlaps anything the call
# reads or writes (the seed, the active point, an inactive argument, bound data
# or the owned storage) would be zeroed or overwritten while still in use. Such
# a call computes into an owned temporary of the destination's structure, then
# copies the cotangent into the destination; a returned value that overlaps the
# destination is copied first, so both results are those of the call.
_ad_destination_temporary(destination::AbstractArray) = similar(destination)
_ad_destination_temporary(destination::Base.RefValue{T}) where {T} =
    Base.RefValue{T}(destination[])
_ad_destination_temporary(destination::Union{Tuple,NamedTuple}) =
    map(_ad_destination_temporary, destination)
_ad_destination_temporary(destination) = destination

function ad_pullback(prepared::PreparedADPullback, seed,
                     args::Vararg{Any,N}; kwargs...) where {N}
    seed, point, contexts = _ad_pullback_inputs(
        prepared, seed, args, NamedTuple(kwargs))
    _ad_restore_cotangent(point,
        _ad_prepared_pullback(prepared.call, prepared, point, seed, contexts))
end

_ad_prepared_pullback(call, prepared, point, seed, contexts) =
    only(DifferentiationInterface.pullback(
        call, prepared.preparation, prepared.backend,
        point, (seed,), contexts...))
_ad_prepared_pullback(call::_ADSeededCall, prepared, point, seed, contexts) =
    DifferentiationInterface.gradient(
        call, prepared.preparation, prepared.backend,
        point, _ad_seeded_contexts(contexts, seed)...)
_ad_prepared_pullback(::_ADConstantCall, prepared, point, seed, contexts) =
    _ad_zero_cotangent(point)

"""
    ad_value_and_pullback(prepared, seed, args...; kwargs...)

Evaluate the selected WANT and its reverse pullback together. Returns
`(value, active_cotangent)`, unwrapping DifferentiationInterface's
one-direction tuple. A tuple active selector produces a tuple cotangent in the
selector's order; several WANT ports produce the tuple of their values. The
prepared object is reusable with new runtime arguments and seeds compatible
with its preparation exemplars.

A pullback prepared from a [`NonAllocatingKernel`](@ref) can return its values
in storage the preparation owns: such a value is borrowed, and the next call on
the same preparation overwrites it, so copy a value to keep it past that call. A later
call may take such a value, or storage overlapping it, as the seed or an
argument. That input is then copied before the call, so the call uses the
contents the input had when it was made; an input that shares no memory with
the preparation's storage is used as passed.
"""
function ad_value_and_pullback(
        prepared::PreparedADPullback, seed, args::Vararg{Any,N};
        kwargs...) where {N}
    seed, point, contexts = _ad_pullback_inputs(
        prepared, seed, args, NamedTuple(kwargs))
    value, cotangent = _ad_prepared_value_and_pullback(
        prepared.call, prepared, point, seed, contexts)
    value, _ad_restore_cotangent(point, cotangent)
end

function _ad_prepared_value_and_pullback(call, prepared, point, seed, contexts)
    value, pullbacks = DifferentiationInterface.value_and_pullback(
        call, prepared.preparation, prepared.backend,
        point, (seed,), contexts...)
    value, only(pullbacks)
end

function _ad_prepared_value_and_pullback(
        call::_ADSeededCall, prepared, point, seed, contexts)
    cotangent = _ad_prepared_pullback(call, prepared, point, seed, contexts)
    _ad_seeded_values(prepared, call, point, contexts), cotangent
end

_ad_prepared_value_and_pullback(
        call::_ADConstantCall, prepared, point, seed, contexts) =
    call(point, map(DifferentiationInterface.unwrap, contexts)...),
    _ad_zero_cotangent(point)

"""
    ad_value_and_pullback!(prepared, cotangent, seed, args...; kwargs...)

Evaluate the selected WANT and reverse pullback while writing the active-input
cotangent into caller-owned `cotangent` storage. Returns `(value, cotangent)`.
For a scalar active selector, the destination must satisfy the differentiation
backend's in-place pullback contract, and an array of another length than the
active array raises before anything is written. For a tuple selector, supply a matching
tuple of mutable arrays or `Ref` destinations; the structured cotangent is
copied into them after the one reverse pass. A tuple of another length, a named
tuple with other keys, an array of another length or an unsupported destination
raises before anything is written.

The destination may share memory with the seed, the active point, another
argument or a borrowed value of the same preparation (see
[`ad_value_and_pullback`](@ref)). The call then computes into an owned temporary
and copies the cotangent into the destination, and a returned value that
overlaps the destination is returned as a copy. A disjoint destination is
written directly.
"""
function ad_value_and_pullback!(
        prepared::PreparedADPullback, cotangent, seed, args::Vararg{Any,N};
        kwargs...) where {N}
    seed, point, contexts = _ad_pullback_inputs(
        prepared, seed, args, NamedTuple(kwargs))
    _ad_shares_memory(cotangent, (seed, point,
        map(DifferentiationInterface.unwrap,
            _ad_without_value_box(prepared.call, contexts))...), prepared.storage) ||
        return _ad_prepared_value_and_pullback!(
            prepared, cotangent, seed, point, contexts)
    value, computed = _ad_prepared_value_and_pullback!(
        prepared, _ad_destination_temporary(cotangent), seed, point, contexts)
    value = _ad_unshared(value, cotangent, prepared.storage)
    _ad_copy_cotangent!(cotangent, computed)
    value, cotangent
end

function _ad_prepared_value_and_pullback!(
        prepared, cotangent, seed, point::Tuple, contexts)
    value, derivative = _ad_prepared_value_and_pullback(
        prepared.call, prepared, point, seed, contexts)
    _ad_copy_cotangent!(cotangent, _ad_restore_cotangent(point, derivative))
    value, cotangent
end

function _ad_prepared_value_and_pullback!(prepared, cotangent, seed, point, contexts)
    _ad_check_direct_destination(cotangent, point)
    _ad_prepared_value_and_pullback_into!(
        prepared.call, prepared, cotangent, seed, point, contexts)
end

function _ad_prepared_value_and_pullback_into!(
        call, prepared, cotangent, seed, point, contexts)
    value, pullbacks = DifferentiationInterface.value_and_pullback!(
        call, (cotangent,), prepared.preparation, prepared.backend,
        point, (seed,), contexts...)
    value, only(pullbacks)
end

function _ad_prepared_value_and_pullback_into!(
        call::_ADSeededCall, prepared, cotangent, seed, point, contexts)
    DifferentiationInterface.gradient!(
        call, cotangent, prepared.preparation, prepared.backend,
        point, _ad_seeded_contexts(contexts, seed)...)
    _ad_seeded_values(prepared, call, point, contexts), cotangent
end

function _ad_prepared_value_and_pullback_into!(
        call::_ADConstantCall, prepared, cotangent, seed, point, contexts)
    value = call(point, map(DifferentiationInterface.unwrap, contexts)...)
    value, _ad_copy_cotangent!(cotangent, _ad_zero_cotangent(point))
end

# The authored-boundary resolution shared by every `KernelSpec` preparation:
# a bound preparation is positional over the remaining ports, otherwise the
# authored defaults and keywords resolve as `prepare(spec)` does.
function _ad_spec_boundary(spec::KernelSpec, want, bound, kwargs;
                           retain::Tuple = (), scalar_output::Bool = true)
    kernel = _ad_spec_kernel(spec, want, bound; retain, scalar_output, audited = true)
    isempty(bound) && return kernel, _ad_resolver(spec), NamedTuple(kwargs)
    kernel, tuple, _ad_reject_bound_keywords(NamedTuple(kwargs))
end

function _ad_reject_low_level_keywords(kernel::_ADKernel, kwargs)
    isempty(kwargs) || throw(ArgumentError(
        "a low-level $(nameof(typeof(kernel))) has a positional HAVE boundary " *
        "and does not accept keywords; use a KernelSpec to preserve authored " *
        "keywords"))
    NamedTuple()
end

"""
    prepare_ad_pushforward(spec, backend, tangents, args...;
                           active, want, bound=(;), kwargs...) -> PreparedADPushforward
    prepare_ad_pushforward(kernel, backend, tangents, args...;
                           active) -> PreparedADPushforward

Prepare a reusable forward pushforward (Jacobian-vector product) of the
explicit `want` port, which may be non-scalar (a vector, a `NamedTuple` of
arrays, …), or of an ordered tuple of ports. `tangents` is a nonempty tuple of
input-tangent exemplars, one per direction, each shaped like the active point:
`(v,)` for one direction, `(v1, v2, v3)` for three directions evaluated
together. A tuple `active` selector takes one tuple of component tangents per
direction. One HAVE port or an ordered tuple of HAVE ports is active, and all
other current HAVE values are rebound as `Constant` contexts on every call,
exactly as for [`prepare_ad`](@ref). `bound` runs the same partial-evaluation
pre-pass.

Several WANT ports (`want = (:a, :b, ...)`, or a low-level kernel prepared
with several) are differentiated together as the kernel's tuple result, the
way `prepare(spec; want = (:a, :b, ...))` evaluates them in one sweep: one
forward sweep carries every direction through the shared graph, and each
output tangent is a tuple with one tangent per port, in WANT order. Whether a
backend differentiates a tuple-valued function is the backend's own contract;
forward-mode `AutoEnzyme` does. A port that no active HAVE port reaches is
left out of the differentiated call and gets a zero tangent; when no selected
port depends on an active port, no backend runs.

Several directions with disjoint supports give a compressed Jacobian: for a
WANT whose entries each depend on one group of active coordinates, one
direction per coordinate within a group, summed across groups, recovers every
group's Jacobian block.

The backend's package must be loaded in the calling session (`using Enzyme`
for `AutoEnzyme(; mode = Enzyme.Forward)`); preparation without it fails
loudly naming the missing `using`.
"""
function prepare_ad_pushforward(
        spec::KernelSpec, backend::DifferentiationInterface.AbstractADType,
        tangents, args...; active, want, bound = NamedTuple(),
        type_stability = nothing, type_stability_level = nothing, ad_allocations = nothing,
        progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        kernel, resolver, keywords = _ad_spec_boundary(
            spec, want, bound, kwargs; scalar_output = false)
        _prepare_ad_tangent_operator(Val(:pushforward), kernel, resolver, backend,
                                     tangents, args, keywords, active; progress)
    end
end

function prepare_ad_pushforward(
        kernel::_ADKernel, backend::DifferentiationInterface.AbstractADType,
        tangents, args...; active, type_stability = nothing,
        type_stability_level = nothing, ad_allocations = nothing,
        progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        keywords = _ad_reject_low_level_keywords(kernel, kwargs)
        _prepare_ad_tangent_operator(Val(:pushforward), kernel, tuple, backend,
                                     tangents, args, keywords, active; progress)
    end
end

# Call-time tangents are checked against the current active point and take
# the point's representation (scalar tuple components cross as `Ref`).
_ad_prepared_tangents(point, tangents) =
    _ad_tangents_point(point, _ad_check_tangents(point, tangents))

"""
    ad_pushforward(prepared, tangents, args...; kwargs...) -> Tuple

Evaluate one Jacobian-vector product of the prepared WANT per input tangent in
`tangents`, returning a tuple of output tangents in the same order. Each output
tangent has the WANT's structure: over several WANT ports, a tuple with one
tangent per port. `tangents` must hold as many directions as the preparation
exemplar.
"""
function ad_pushforward(prepared::PreparedADPushforward, tangents, args::Vararg{Any,N};
                        kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    last(_ad_prepared_value_and_pushforward(
        prepared.call, prepared, point,
        _ad_prepared_tangents(point, tangents), contexts; values = false))
end

# `values = false` skips the port values a pushforward does not return.
_ad_prepared_value_and_pushforward(call, prepared, point, tangents, contexts;
                                   values::Bool = true) =
    _ad_backend_pushforward(call, prepared, point, tangents, contexts, values)

function _ad_backend_pushforward(call, prepared, point, tangents, contexts,
                                 values::Bool)
    values || return nothing, DifferentiationInterface.pushforward(
        call, prepared.preparation, prepared.backend, point, tangents, contexts...)
    DifferentiationInterface.value_and_pushforward(
        call, prepared.preparation, prepared.backend, point, tangents, contexts...)
end

function _ad_prepared_value_and_pushforward(
        split::_ADConstantOutputsCall, prepared, point, tangents, contexts;
        values::Bool = true)
    value, output_tangents = _ad_backend_pushforward(
        split, prepared, point, tangents, contexts, values)
    filled = map(output_tangents) do tangent
        _ad_constant_tangents(split, prepared.external_values, tangent)
    end
    values || return nothing, filled
    _ad_with_constants(split, prepared.external_values, value), filled
end

function _ad_prepared_value_and_pushforward(
        constant::_ADConstantCall, prepared, point, tangents, contexts;
        values::Bool = true)
    value = constant(point, map(DifferentiationInterface.unwrap, contexts)...)
    value, map(_ -> _ad_zero_tangent(value), tangents)
end

"""
    ad_value_and_pushforward(prepared, tangents, args...; kwargs...)

Evaluate the prepared WANT and one Jacobian-vector product per input tangent
together. Returns `(value, output_tangents)`; see [`ad_pushforward`](@ref).
"""
function ad_value_and_pushforward(
        prepared::PreparedADPushforward, tangents, args::Vararg{Any,N}; kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    _ad_prepared_value_and_pushforward(
        prepared.call, prepared, point,
        _ad_prepared_tangents(point, tangents), contexts)
end

"""
    prepare_ad_hvp(spec, backend, tangents, args...;
                   active, want, bound=(;), kwargs...) -> PreparedADHVP
    prepare_ad_hvp(kernel, backend, tangents, args...; active) -> PreparedADHVP

Prepare reusable Hessian-vector products of one explicit scalar `want` port
with respect to the active HAVE port. `tangents` is a nonempty tuple of
input-tangent exemplars, one per direction (`(v,)` for one direction); each
call then returns `H * v` for every direction. All other current HAVE values
are rebound as `Constant` contexts on every call, exactly as for
[`prepare_ad`](@ref), and `bound` runs the same partial-evaluation pre-pass.

Pass a second-order backend. Reverse over forward,
`DifferentiationInterface.SecondOrder(AutoEnzyme(; mode = Enzyme.Reverse),
AutoEnzyme(; mode = Enzyme.Forward))`, also differentiates objectives that
multiply a constant matrix by the active vector (a design-matrix linear
predictor), which native Enzyme forward over reverse cannot analyse
statically. Its preparation holds memory linear in the number of active
coordinates: RK prepares the reverse gradient of the directional derivative
`x -> Df(x)[v]` itself, without the forward-mode gradient that
DifferentiationInterface's own reverse-over-forward preparation adds, whose
Enzyme preparation holds `n` one-hot vectors of length `n`. A tuple `active`
selector works there too. Directions with disjoint supports give a
compressed Hessian: when active coordinates fall into groups that never
interact (per-subject effects of a population model, say), one direction per
coordinate within a group, summed across groups, recovers every group's
diagonal Hessian block.

The backend's packages must be loaded in the calling session (`using Enzyme`
for `AutoEnzyme`); preparation without them fails loudly naming the missing
`using`.
"""
function prepare_ad_hvp(
        spec::KernelSpec, backend::DifferentiationInterface.AbstractADType,
        tangents, args...; active, want, bound = NamedTuple(),
        type_stability = nothing, type_stability_level = nothing, ad_allocations = nothing,
        progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        kernel, resolver, keywords = _ad_spec_boundary(spec, want, bound, kwargs)
        _prepare_ad_tangent_operator(Val(:hvp), kernel, resolver, backend,
                                     tangents, args, keywords, active; progress)
    end
end

function prepare_ad_hvp(
        kernel::_ADKernel, backend::DifferentiationInterface.AbstractADType,
        tangents, args...; active, type_stability = nothing,
        type_stability_level = nothing, ad_allocations = nothing,
        progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        keywords = _ad_reject_low_level_keywords(kernel, kwargs)
        _prepare_ad_tangent_operator(Val(:hvp), kernel, tuple, backend,
                                     tangents, args, keywords, active; progress)
    end
end

_ad_restore_tangents(point, results::Tuple) =
    map(result -> _ad_restore_cotangent(point, result), results)

"""
    ad_hvp(prepared, tangents, args...; kwargs...) -> Tuple

Evaluate one Hessian-vector product of the prepared scalar WANT per input
tangent in `tangents`, returning a tuple of results in the same order.
`tangents` must hold as many directions as the preparation exemplar.
"""
function ad_hvp(prepared::PreparedADHVP, tangents, args::Vararg{Any,N}; kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    _ad_restore_tangents(point, _ad_hvps(
        prepared.call, prepared.preparation, prepared.backend,
        point, _ad_prepared_tangents(point, tangents), contexts))
end

"""
    ad_hvp!(prepared, results, tangents, args...; kwargs...) -> results

Evaluate the Hessian-vector products of [`ad_hvp`](@ref) into caller-owned
`results`, a tuple holding one destination array per direction. A destination
of another length than the active array raises before anything is written.
"""
function ad_hvp!(prepared::PreparedADHVP, results::Tuple, tangents, args::Vararg{Any,N};
                 kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    _ad_check_direct_destinations(results, point)
    _ad_hvps!(prepared.call, results, prepared.preparation, prepared.backend,
              point, _ad_prepared_tangents(point, tangents), contexts)
end

"""
    ad_gradient_and_hvp(prepared, tangents, args...; kwargs...)

Evaluate the gradient of the prepared scalar WANT and one Hessian-vector
product per input tangent at one point. Returns `(gradient, hvps)`. With a
reverse-over-forward backend (`SecondOrder(reverse, forward)`) the gradient
takes one sweep of the reverse backend and each Hessian-vector product one
sweep of the Hessian-vector backend.
"""
function ad_gradient_and_hvp(prepared::PreparedADHVP, tangents, args::Vararg{Any,N};
                             kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    gradient, results = _ad_gradient_and_hvp(
        prepared.call, prepared.preparation, prepared.backend,
        point, _ad_prepared_tangents(point, tangents), contexts)
    _ad_restore_cotangent(point, gradient), _ad_restore_tangents(point, results)
end

"""
    ad_gradient_and_hvp!(prepared, gradient, results, tangents, args...; kwargs...)

In-place form of [`ad_gradient_and_hvp`](@ref): writes the gradient into
`gradient` and the Hessian-vector products into `results`, a tuple holding one
destination array per direction. Returns `(gradient, results)`. A destination
of another length than the active array raises before anything is written.
"""
function ad_gradient_and_hvp!(prepared::PreparedADHVP, gradient,
                              results::Tuple, tangents, args::Vararg{Any,N}; kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    _ad_check_direct_destinations((gradient, results...), point)
    _ad_gradient_and_hvp!(
        prepared.call, gradient, results, prepared.preparation,
        prepared.backend, point, _ad_prepared_tangents(point, tangents),
        contexts)
end

"""
    prepare_ad_third(spec, backend, tangents, args...;
                     active, want, bound=(;), kwargs...) -> PreparedADThird
    prepare_ad_third(kernel, backend, tangents, args...; active) -> PreparedADThird

Prepare reusable third-order directional derivatives of one explicit scalar
`want` port with respect to the active HAVE port: for each input tangent `v`,
the gradient of the Hessian quadratic form, `∇(vᵀ H v) = D³f[v, v, ·]`, a
vector shaped like the active point. `tangents` is a nonempty tuple of
input-tangent exemplars, one per direction (`(v,)` for one direction). All
other current HAVE values are rebound as `Constant` contexts on every call,
exactly as for [`prepare_ad`](@ref), and `bound` runs the same
partial-evaluation pre-pass.

Pass `SecondOrder(hvp_backend, pushforward_backend)`: the Hessian-vector
backend differentiates the directional derivative `x -> Df(x)[v]` that the
pushforward backend computes. Reverse over forward over forward extends
[`prepare_ad_hvp`](@ref)'s reverse over forward by one forward layer
and also differentiates objectives that multiply a constant matrix by the
active vector. Each direction costs one reverse sweep over a doubly
forward-differentiated primal.

Higher-order backend support depends on the operators and backend version.
Dense products have exposed uninitialized tangent storage in Enzyme's nested
forward rules. Check the required operator against an analytical derivative;
`benchmark/repro_enzyme_forward_over_forward_view_matvec.jl` retains the
development reproducer.

Directions with disjoint supports compress, as for Hessian-vector products:
when active coordinates fall into groups that never interact (per-subject
effects), a direction summed across groups, `v = Σᵢ vᵢ`, returns
`Σᵢ D³f[vᵢ, vᵢ, ·]`, because every cross term `D³f[vᵢ, vⱼ, ·]` vanishes. A
bilinear contraction `D³f[w, v, ·]` follows by polarization,
`(D³f[w + v, w + v, ·] - D³f[w - v, w - v, ·]) / 4`.

The backend's packages must be loaded in the calling session (`using Enzyme`
for `AutoEnzyme`); preparation without them fails loudly naming the missing
`using`.
"""
function prepare_ad_third(
        spec::KernelSpec, backend::DifferentiationInterface.AbstractADType,
        tangents, args...; active, want, bound = NamedTuple(),
        type_stability = nothing, type_stability_level = nothing, ad_allocations = nothing,
        progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        _ad_check_third_backend(backend)
        kernel, resolver, keywords = _ad_spec_boundary(spec, want, bound, kwargs)
        _prepare_ad_tangent_operator(Val(:third), kernel, resolver, backend,
                                     tangents, args, keywords, active; progress)
    end
end

function prepare_ad_third(
        kernel::_ADKernel, backend::DifferentiationInterface.AbstractADType,
        tangents, args...; active, type_stability = nothing,
        type_stability_level = nothing, ad_allocations = nothing,
        progress = nothing, kwargs...)
    _with_type_stability(type_stability, type_stability_level, ad_allocations) do
        _ad_check_third_backend(backend)
        keywords = _ad_reject_low_level_keywords(kernel, kwargs)
        _prepare_ad_tangent_operator(Val(:third), kernel, tuple, backend,
                                     tangents, args, keywords, active; progress)
    end
end

_ad_third_tangent(prepared::PreparedADThird, point, tangent, contexts) =
    only(_ad_hvps(
        _ADDirectionalDerivative(contexts), prepared.preparation.third,
        prepared.backend.outer, point, (tangent,),
        _ad_directional_contexts(prepared.call, prepared.backend.inner, tangent,
                                 contexts)))

function _ad_third_tangent!(prepared::PreparedADThird, result, point, tangent,
                            contexts)
    _ad_hvps!(
        _ADDirectionalDerivative(contexts), (result,), prepared.preparation.third,
        prepared.backend.outer, point, (tangent,),
        _ad_directional_contexts(prepared.call, prepared.backend.inner, tangent,
                                 contexts))
    result
end

function _ad_third_results!(prepared::PreparedADThird, results::Tuple, point,
                            tangents, contexts)
    _ad_check_destinations(results, tangents)
    foreach(results, tangents) do result, tangent
        _ad_third_tangent!(prepared, result, point, tangent, contexts)
    end
    results
end

"""
    ad_third(prepared, tangents, args...; kwargs...) -> Tuple

Evaluate one third-order directional derivative `∇(vᵀ H v)` of the prepared
scalar WANT per input tangent `v` in `tangents`, returning a tuple of results
in the same order, each shaped like the active point. `tangents` must hold as
many directions as the preparation exemplar.
"""
function ad_third(prepared::PreparedADThird, tangents, args::Vararg{Any,N}; kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    _ad_restore_tangents(point, map(
        tangent -> _ad_third_tangent(prepared, point, tangent, contexts),
        _ad_prepared_tangents(point, tangents)))
end

"""
    ad_third!(prepared, results, tangents, args...; kwargs...) -> results

Evaluate the third-order directional derivatives of [`ad_third`](@ref) into
caller-owned `results`, a tuple holding one destination array per direction. A
destination of another length than the active array raises before anything is
written.
"""
function ad_third!(prepared::PreparedADThird, results::Tuple, tangents, args::Vararg{Any,N};
                   kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    _ad_check_direct_destinations(results, point)
    _ad_third_results!(prepared, results, point,
                       _ad_prepared_tangents(point, tangents), contexts)
end

"""
    ad_gradient_hvp_and_third(prepared, tangents, args...; kwargs...)

Evaluate, at one point, the gradient of the prepared scalar WANT and, per
input tangent `v`, the Hessian-vector product `H v` and the third-order
directional derivative `∇(vᵀ H v)`. Returns `(gradient, hvps, thirds)`. The
gradient takes one sweep of the outermost backend, each Hessian-vector product
one sweep of the Hessian-vector backend, and each third-order derivative one
sweep as in [`ad_third`](@ref).
"""
function ad_gradient_hvp_and_third(prepared::PreparedADThird, tangents, args::Vararg{Any,N};
                                   kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    gradient, hvps, thirds = _ad_gradient_hvp_and_third(
        prepared, point, _ad_prepared_tangents(point, tangents), contexts)
    _ad_restore_cotangent(point, gradient), _ad_restore_tangents(point, hvps),
        _ad_restore_tangents(point, thirds)
end

function _ad_gradient_hvp_and_third(prepared::PreparedADThird, point, directions,
                                    contexts)
    gradient = DifferentiationInterface.gradient(
        prepared.call, prepared.preparation.gradient,
        prepared.backend.outer.outer, point, contexts...)
    hvps = _ad_hvps(
        prepared.call, prepared.preparation.hvp, prepared.backend.outer,
        point, directions, contexts)
    thirds = map(
        tangent -> _ad_third_tangent(prepared, point, tangent, contexts),
        directions)
    gradient, hvps, thirds
end

"""
    ad_gradient_hvp_and_third!(prepared, gradient, hvps, thirds, tangents,
                               args...; kwargs...)

In-place form of [`ad_gradient_hvp_and_third`](@ref): writes the gradient into
`gradient`, and the Hessian-vector products and third-order derivatives into
`hvps` and `thirds`, tuples holding one destination array per direction.
Returns `(gradient, hvps, thirds)`. A destination of another length than the
active array raises before anything is written.
"""
function ad_gradient_hvp_and_third!(prepared::PreparedADThird, gradient,
                                    hvps::Tuple, thirds::Tuple, tangents,
                                    args::Vararg{Any,N}; kwargs...) where {N}
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs))
    _ad_check_direct_destinations((gradient, hvps..., thirds...), point)
    directions = _ad_prepared_tangents(point, tangents)
    DifferentiationInterface.gradient!(
        prepared.call, gradient, prepared.preparation.gradient,
        prepared.backend.outer.outer, point, contexts...)
    _ad_hvps!(
        prepared.call, hvps, prepared.preparation.hvp, prepared.backend.outer,
        point, directions, contexts)
    _ad_third_results!(prepared, thirds, point, directions, contexts)
    gradient, hvps, thirds
end

"""
    ad_value_and_gradient!(prepared, gradient, args...; kwargs...)

Compute the scalar value and gradient for a reusable [`PreparedADKernel`](@ref),
writing the gradient into `gradient`. Runtime arguments follow the original RK
HAVE boundary; the prepared active port or ordered tuple of ports is reordered
to DI position one, and every other current argument is rebound as a fresh
`DifferentiationInterface.Constant` context. For a tuple selector, `gradient`
is a matching tuple of mutable destinations. Reverse Enzyme can fill matching
tuples of disjoint dense arrays and scalar `Ref`s directly when the prepared
call has DI contexts, and also without contexts when Enzyme reports dogfood
repair `structured_gradient_inplace`. Other destination shapes and backends
copy the structured gradient after the same single reverse pass. Before that
copy writes anything,
a tuple of another length, a named tuple with other keys, an array of another
length or an unsupported destination raises. Scalar normalization storage is
owned by the preparation and reused by mutating calls.

Returns the `(value, gradient)` pair from
`DifferentiationInterface.value_and_gradient!`. The destination must be valid
for the active argument's gradient and is mutated in place. An array of another
length than the active array raises before anything is written. Like
[`ad_gradient`](@ref), this prepared object and its DI preparation are not
thread-safe; use one per concurrent caller.
"""
@generated function ad_value_and_gradient!(
        prepared::PreparedADKernel{I,K,typeof(tuple),F,B,P,E}, gradient,
        args::Vararg{Any,N}) where {I,K,F,B,P,E,N}
    indices = _ad_selector_indices(I)
    all(index -> 1 <= index <= N, indices) || return :(throw(ArgumentError(
        "prepared active input selector $I is invalid for $N arguments")))
    # The same contexts `_ad_prepared_arguments` builds from
    # `(args..., prepared.external_values...)`, without that splat.
    # In the generator, the vararg `args` is the tuple of argument types.
    contexts = _ad_context_exprs(I, (args..., fieldtypes(E)...),
        index -> index <= N ? :(getfield(args, $index)) :
            :(getfield(prepared.external_values, $(index - N))))
    point = I isa Int ? :(getfield(args, $I)) :
        Expr(:tuple, (:(
            _ad_stored_point_component(getfield(prepared.storage.point, $ordinal), getfield(args, $index)))
            for (ordinal, index) in enumerate(indices))...)
    quote
        length(inputs(prepared.kernel)) == $N || throw(ArgumentError(
            "selected HAVE boundary expects " *
            string(length(inputs(prepared.kernel))) *
            " values; got $N"))
        point = _ad_separate_shared_leaves($point)
        contexts = ($(contexts...),)
        _ad_renew!(prepared, args, point, contexts)
        _ad_prepared_value_and_gradient!(prepared, gradient, point, contexts)
    end
end

function ad_value_and_gradient!(
        prepared::PreparedADKernel, gradient, args::Vararg{Any,N}; kwargs...) where {N}
    storage = prepared.storage === nothing ? nothing : prepared.storage.point
    point, contexts = _ad_prepared_arguments(
        prepared, args, NamedTuple(kwargs), storage)
    _ad_prepared_value_and_gradient!(prepared, gradient, point, contexts)
end

function _ad_prepared_value_and_gradient!(prepared, gradient, point, contexts)
    _ad_check_direct_destination(gradient, point)
    result = DifferentiationInterface.value_and_gradient!(
        prepared.call, gradient, _ad_preparation(prepared.preparation), prepared.backend,
        point, contexts...)
    _ad_renew_seen!(prepared)
    result
end

"""
    ad_value_gradient_and_retained!(prepared, gradient, args...; kwargs...)

Like `ad_value_and_gradient!`, for a [`PreparedADKernel`](@ref)
prepared with `retain`: returns `(value, gradient, retained)`, where
`retained` is a `NamedTuple` of the retained WANT values computed by the same
primal sweep as `value`. No separate primal call runs. Each call stores fresh
retained values; a previously returned `retained` is not modified.
"""
function ad_value_gradient_and_retained!(
        prepared::PreparedADKernel, gradient, args::Vararg{Any,N}; kwargs...) where {N}
    _ad_retained_box(prepared)
    value, gradient = ad_value_and_gradient!(
        prepared, gradient, args...; kwargs...)
    value, gradient, _ad_retained_values(prepared)
end

"""
    ad_value_gradient_and_retained(prepared, args...; kwargs...)

Out-of-place counterpart of [`ad_value_gradient_and_retained!`](@ref):
returns `(value, gradient, retained)` from one reverse pass, preserving the
structured gradient as [`ad_value_and_gradient`](@ref) does.
"""
function ad_value_gradient_and_retained(
        prepared::PreparedADKernel, args::Vararg{Any,N}; kwargs...) where {N}
    _ad_retained_box(prepared)
    value, gradient = ad_value_and_gradient(prepared, args...; kwargs...)
    value, gradient, _ad_retained_values(prepared)
end

@inline function _ad_prepared_value_and_gradient!(
        prepared, gradient, point::Tuple, contexts)
    _ad_prepared_tuple_value_and_gradient!(
        prepared.backend, prepared, gradient, point, contexts)
end

_ad_prepared_tuple_value_and_gradient!(backend, prepared, gradient, point, contexts) =
    _ad_copy_value_and_gradient!(prepared, gradient, point, contexts)

function _ad_copy_value_and_gradient!(prepared, gradient, point, contexts)
    value, derivative = _ad_prepared_value_and_gradient(
        prepared, point, contexts)
    _ad_copy_cotangent!(gradient, derivative)
    value, gradient
end

# Copy a computed cotangent into caller-owned storage. The whole destination
# structure is checked against the cotangent before the first write, so these
# mismatches raise with nothing written: a tuple of another length or a named
# tuple with other keys (at any depth), an array whose length differs from its
# cotangent's, and a destination that is not an array, `Ref`, tuple or named
# tuple. A write that fails inside one component (an element conversion, an
# immutable array such as a range) is not covered: earlier components are
# written by then.
function _ad_copy_cotangent!(destination, source)
    _ad_check_cotangent_destination(destination, source)
    _ad_write_cotangent!(destination, source)
    destination
end

_ad_check_cotangent_destination(destination::AbstractArray, source) =
    length(destination) == length(source) ? nothing :
        _ad_destination_mismatch(length(destination), length(source))
# Apart from the comparison, whose caller would otherwise pay 1.5 ns per call
# for the message.
@noinline _ad_destination_mismatch(got, expected) = throw(DimensionMismatch(
    "gradient destination has $got elements; its cotangent has $expected"))
_ad_check_cotangent_destination(::Base.RefValue, source) = nothing
function _ad_check_cotangent_destination(destination::Tuple, source::Tuple)
    length(destination) == length(source) || throw(DimensionMismatch(
        "gradient destination has $(length(destination)) components; " *
        "the active tuple has $(length(source))"))
    _ad_cotangent_pairs(_ad_check_cotangent_destination, destination, source)
end
function _ad_check_cotangent_destination(destination::NamedTuple, source::NamedTuple)
    keys(destination) == keys(source) || throw(ArgumentError(
        "gradient destination fields $(keys(destination)) do not match " *
        "cotangent fields $(keys(source))"))
    _ad_cotangent_pairs(_ad_check_cotangent_destination,
        values(destination), values(source))
end
_ad_check_cotangent_destination(destination, source) = throw(ArgumentError(
    "structured active gradients require matching mutable array, Ref, " *
    "or tuple destinations; got $(typeof(destination)) for a " *
    "$(typeof(source)) cotangent. Use ad_value_and_gradient for an " *
    "out-of-place structured gradient."))

# A destination that the backend writes into directly. Enzyme takes it as the
# shadow of the active input and does not compare the lengths: a shorter one is
# written past its end, without an error.
_ad_check_direct_destination(destination::AbstractArray, point::AbstractArray) =
    _ad_check_cotangent_destination(destination, point)
_ad_check_direct_destination(destination, point) = nothing
_ad_check_direct_destinations(destinations::Tuple, point) =
    foreach(destination -> _ad_check_direct_destination(destination, point),
            destinations)

# Unchecked writes; `_ad_copy_cotangent!` has validated the structure.
_ad_write_cotangent!(destination::AbstractArray, source) = copyto!(destination, source)
_ad_write_cotangent!(destination::Base.RefValue, source) = (destination[] = source)
_ad_write_cotangent!(destination::Tuple, source::Tuple) =
    _ad_cotangent_pairs(_ad_write_cotangent!, destination, source)
_ad_write_cotangent!(destination::NamedTuple, source::NamedTuple) =
    _ad_cotangent_pairs(_ad_write_cotangent!, values(destination), values(source))

# Apply `f` to corresponding components of two tuples of equal length. A
# homogeneous pair keeps a runtime loop; heterogeneous components are visited
# structurally, so neither form dispatches at run time.
function _ad_cotangent_pairs(f::F, destination::NTuple{N,D},
        source::NTuple{N,S}) where {F,N,D,S}
    for i in 1:N
        f(destination[i], source[i])
    end
    nothing
end
@generated function _ad_cotangent_pairs(f::F, destination::D,
        source::S) where {F,D<:Tuple,S<:Tuple}
    calls = [:(f(getfield(destination, $i), getfield(source, $i)))
             for i in 1:min(fieldcount(D), fieldcount(S))]
    Expr(:block, Expr(:meta, :inline), calls..., nothing)
end

inputs(prepared::PreparedADOperator) = inputs(prepared.kernel)
outputs(prepared::PreparedADOperator) = outputs(prepared.kernel)
code_expr(prepared::PreparedADOperator; kwargs...) = code_expr(prepared.kernel; kwargs...)

function _show_ad_active(io::IO, boundary, index::Int)
    print(io, ":", boundary[index].name)
end

function _show_ad_active(io::IO, boundary, indices::Tuple)
    show(io, Tuple(boundary[index].name for index in indices))
end

_show_ad_want(io::IO, wants) = length(wants) == 1 ?
    print(io, ":", only(wants).name) :
    show(io, Tuple(want.name for want in wants))

_ad_operator_type_name(::Val{:gradient}) = "PreparedADKernel"
_ad_operator_type_name(::Val{:pullback}) = "PreparedADPullback"
_ad_operator_type_name(::Val{:pushforward}) = "PreparedADPushforward"
_ad_operator_type_name(::Val{:hvp}) = "PreparedADHVP"
_ad_operator_type_name(::Val{:third}) = "PreparedADThird"

_ad_operator(::PreparedADOperator{I,K,R,F,B,P,E,O}) where {I,K,R,F,B,P,E,O} = O

function Base.show(io::IO, prepared::PreparedADOperator{I}) where {I}
    print(io, _ad_operator_type_name(Val(_ad_operator(prepared))), "(active=")
    _show_ad_active(io, inputs(prepared.kernel), I)
    print(io, ", want=")
    _show_ad_want(io, outputs(prepared.kernel))
    print(io, ", kernel=")
    show(io, prepared.kernel)
    print(io, ")")
end
