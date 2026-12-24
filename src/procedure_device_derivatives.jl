# A derivative kernel (`ad_value_and_gradient_kernel`) in the device form of a method.
#
# Natively its call runs the adapter that DifferentiationInterface prepared, which
# allocates and which no graphics card can compile. In a slot the call is a
# `DeviceGradient` of the same sub-kernel instead: Enzyme's derivative again, in the
# slot's storage.

"""
A call of an `ad_value_and_gradient_kernel` in a slot. `A` names the active input or
inputs and `I` has their positions among the arguments. `gradient` takes the active
ones first and then the others.
"""
struct _SlotGradient{A,I,G<:ProceduresDevice.DeviceGradient}
    gradient::G
end
_SlotGradient{A,I}(gradient::G) where {A,I,G} = _SlotGradient{A,I,G}(gradient)

# The adapter gets `Array`s. From a slot's arrays the kernel would put its values in
# the slot's storage, for which the adapter has no derivatives: the derivative would
# lack those terms, and nothing would say so.
const _SlotArray = Union{ProceduresDevice.DeviceArray,ProceduresDevice.Wrapped}
_has_slot_array(@nospecialize(T)) = T <: _SlotArray ||
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && any(_has_slot_array, fieldtypes(T))
function _without_slot_arrays(@nospecialize(T), code)
    _has_slot_array(T) || return code
    T <: _SlotArray && return :(Array($code))
    parts = Expr(:tuple, (_without_slot_arrays(F, :(getfield($code, $k))) for (k, F) in enumerate(fieldtypes(T)))...)
    T <: NamedTuple ? :(NamedTuple{$(fieldnames(T))}($parts)) : parts
end
@generated _ad_without_slot_arrays(args::Tuple) = Expr(:block, Expr(:meta, :inline), _without_slot_arrays(args, :args))

"""
A call of any other derivative kernel in a slot: another member of the family, or one
with another backend. Only ordinary Julia runs it.
"""
struct _JuliaDerivative{G<:ADDerivativeKernel}
    derivative::G
end
(g::_JuliaDerivative)(arena::ProceduresDevice.Arena, arguments::Vararg{Any,N}) where {N} =
    ProceduresDevice._stored_in(arena, g.derivative(arguments...))

# What stands for a derivative kernel in a slot.
_slot_derivative(g::ADDerivativeKernel) = _JuliaDerivative(g)
function _slot_derivative(g::ADValueAndGradientKernel)
    g.backend isa DifferentiationInterface.AutoEnzyme || return _JuliaDerivative(g)
    active, names = _ad_kernel_active_names(g), Tuple(extract(g.spec; want = g.want).have_names)
    density = _device_binding(KernelCallee(g.spec; have = (active..., filter(!in(active), names)...), want = g.want))
    ProceduresDevice.takes_derivative(density) && throw(Procedures.ProcedureError(
        "the kernel that ", g, " differentiates takes a derivative itself; a method for many items takes first derivatives only"))
    _SlotGradient{_ad_kernel_active(g),map(n -> findfirst(==(n), names), active)}(ProceduresDevice.DeviceGradient(density))
end
_device_binding(g::ADDerivativeKernel) = _slot_derivative(g)
_arena_callable(g::ADDerivativeKernel, recipe) = _slot_derivative(g)
@inline _with_arena(arena, g::Union{_SlotGradient,_JuliaDerivative}) = _BoundToArena(g, arena)
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, g::Union{_SlotGradient,_JuliaDerivative}, arguments::Vararg{Any,N}) where {N} = g(arena, arguments...)

# The values that the code of a kernel took from around it are among its constants.
_slot_constant(x) = x
_slot_constant(x::Union{Tuple,NamedTuple}) = map(_slot_constant, x)
_slot_constant(g::ADDerivativeKernel) = _slot_derivative(g)
@inline _of_all_slots(arena, g::Union{_SlotGradient,_JuliaDerivative}) = _with_arena(arena, g)

ProceduresDevice.within(k::_DeviceKernel) = (k.constants, k.callables)
ProceduresDevice.within(f::_InArena) = f.derivatives
ProceduresDevice.within(g::_SlotGradient) = (g.gradient,)
ProceduresDevice.only_in_julia(g::_JuliaDerivative) = string(g.derivative, " runs as ordinary Julia only. In a method for the arrays of ",
    "a device a derivative is an `ad_value_and_gradient_kernel` with the backend `AutoEnzyme()`")
# A callable of a kernel with `move` applied to the data of its derivatives.
_with_moved(move, f) = f
_with_moved(move, f::_InArena) = _InArena(f.f, map(g -> _with_moved(move, g), f.derivatives))
_with_moved(move, g::_SlotGradient{A,I}) where {A,I} = _SlotGradient{A,I}(move(g.gradient))
ProceduresDevice.moved(to, g::_SlotGradient) = _with_moved(x -> ProceduresDevice.moved(to, x), g)

# --- the code that names one ------------------------------------------------------------

# A derivative kernel can stand anywhere in an expression of a kernel, also in a loop.
# The code then names it, and it is not one of the kernel's callables.
_derivative_named(g::ADDerivativeKernel, mod) = g
_derivative_named(x::GlobalRef, mod) =
    isdefined(x.mod, x.name) && (g = getglobal(x.mod, x.name); g isa ADDerivativeKernel) ? g : nothing
_derivative_named(x::Expr, mod) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol &&
    (within = _module_named(x.args[1], mod); within !== nothing) ? _derivative_named(GlobalRef(within, x.args[2].value), mod) : nothing
_derivative_named(x, mod) = nothing
# The code with `spelled(k)` for the `k`th of them, and what stands for each in a slot.
function _with_derivatives(ex, mod, spelled)
    found = Any[]
    function go(x)
        g = _derivative_named(x, mod)
        g === nothing && return x isa Expr && !(x.head in (:quote, :inert)) ? Expr(x.head, map(go, x.args)...) : x
        k = findfirst(h -> h === g, found)
        k === nothing && (push!(found, g); k = length(found))
        spelled(k)
    end
    code = go(ex)
    code, Tuple(map(_slot_derivative, found))
end
# In an expression with a function of its own a plain name can be a local. Each one is
# therefore an argument of that function, by the name it has there.
function _source_derivatives(source, params, captures, mod)
    source, named = _with_derivatives(source, mod, k -> Symbol("#derivative", k))
    names = Any[Symbol("#derivative", k) for k in eachindex(named)]
    held = Any[named...]
    for name in sort!(collect(_source_symbols!(Set{Symbol}(), source)))
        name in params && continue
        g = haskey(captures, name) ? captures[name] : isdefined(mod, name) ? getglobal(mod, name) : nothing
        g isa ADDerivativeKernel && (push!(names, name); push!(held, _slot_derivative(g)))
    end
    source, names, Tuple(held)
end

# --- a call -----------------------------------------------------------------------------

@generated _ad_constant_arguments(args::Tuple, ::Val{I}) where {I} =
    Expr(:tuple, (:(getfield(args, $k)) for k in 1:fieldcount(args) if !(k in I))...)
@inline (g::_SlotGradient{A,I})(arena::ProceduresDevice.Arena, args::Vararg{Any,N}) where {A,I,N} =
    _slot_gradient(g, arena, _ad_active_arguments(args, Val(I)), _ad_constant_arguments(args, Val(I)))
@generated _named_active(::Val{A}, parts::Tuple) where {A} = A isa Symbol ? :(getfield(parts, 1)) : :(NamedTuple{$A}(parts))

# One array has its derivative beside it.
@inline function _slot_gradient(g::_SlotGradient{A}, arena, points::Tuple{AbstractArray}, constants) where {A}
    _entry_type(points)
    value, slope = g.gradient(_of_slot(arena, first(points)), constants...)
    (value, _named_active(Val(A), (slope,)))
end
@inline _of_slot(arena, q::Union{ProceduresDevice.ArenaArray,ProceduresDevice.SharedArray}) = q
@inline _of_slot(arena, q) = ProceduresDevice._stored_in(arena, q)
# Several inputs, a number and a tuple are active as one vector of all their entries.
# Each has a derivative of its own then, also where one array is given twice.
@inline function _slot_gradient(g::_SlotGradient{A}, arena, points::Tuple, constants) where {A}
    leaves, before = _active_leaves(points), ProceduresDevice.mark(arena)
    q = ProceduresDevice._joined(arena, _entry_type(points), leaves)
    dimensions = ProceduresDevice._entries((_, x) -> size(x), nothing, leaves)
    one_vector = ProceduresDevice.DeviceGradient(_OfOneVector{typeof(points)}(g.gradient.density))
    value, slope = one_vector(q, dimensions, constants...)
    # The vector is done with, and its derivative takes its place.
    slope, = ProceduresDevice.compact(arena, before, (slope,))
    (value, _named_active(Val(A), _taken_apart(_derivative_part, slope, typeof(points), dimensions)))
end

# The kernel over the vector that holds the entries of its active inputs, which have the type `P`.
struct _OfOneVector{P,F}
    density::F
end
_OfOneVector{P}(density::F) where {P,F} = _OfOneVector{P,F}(density)
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, f::_OfOneVector{P}, q::ProceduresDevice.Unstored, dimensions, constants...) where {P} =
    _called_in_gradient(arena, f.density, _taken_apart(_active_part, q, P, dimensions)..., constants...)

# The numbers and arrays of a value of the type `T`, as code that reads them from `code`.
_leaf_codes(@nospecialize(T), code) = T <: Union{Tuple,NamedTuple} ?
    reduce(vcat, (_leaf_codes(F, :(getfield($code, $k))) for (k, F) in enumerate(fieldtypes(T))); init = Any[]) : Any[T => code]
@generated _active_leaves(points) = Expr(:block, Expr(:meta, :inline), Expr(:tuple, map(last, _leaf_codes(points, :points))...))
@generated function _entry_type(points)
    types = unique(Any[T <: Number ? T : eltype(T) for (T, _) in _leaf_codes(points, :points)])
    length(types) == 1 && only(types) <: AbstractFloat && return only(types)
    text = string("a method for many items takes a derivative in numbers of one floating-point type; the active inputs have entries of ",
        isempty(types) ? "no type" : join(types, " and "))
    :(throw(Procedures.ProcedureError($text)))
end
# The value of the type `P` whose numbers and arrays are, in their order, the parts
# `part(vector, before, size, is_number)` of a vector.
@generated function _taken_apart(part, vector, ::Type{P}, dimensions) where {P}
    leaf = Ref(0)
    function made(T)
        if T <: Union{Tuple,NamedTuple}
            parts = Expr(:tuple, Any[made(F) for F in fieldtypes(T)]...)
            return T <: NamedTuple ? :(NamedTuple{$(fieldnames(T))}($parts)) : parts
        end
        k = leaf[] += 1
        before = Expr(:call, :+, 0, Any[:(prod(getfield(dimensions, $j); init = 1)) for j in 1:k-1]...)
        :(part(vector, $before, getfield(dimensions, $k), Val($(T <: Number))))
    end
    Expr(:block, Expr(:meta, :inline), made(P))
end
@inline _active_part(q, before, dims, ::Val{true}) = ProceduresDevice._read(q, before + 1)
@inline _active_part(q::ProceduresDevice.Unstored{T}, before, dims, ::Val{false}) where {T} =
    ProceduresDevice.Unstored{T}(q.arena, dims, ProceduresDevice.Part(q, before))
# After a failure there are no entries.
@inline _derivative_part(g::ProceduresDevice.ArenaArray{T}, before, dims, ::Val{true}) where {T} =
    before < length(g) ? ProceduresDevice._read(g, before + 1) : zero(T)
@inline _derivative_part(g::ProceduresDevice.ArenaArray{T}, before, dims, ::Val{false}) where {T} =
    ProceduresDevice.ArenaArray{T}(g.arena, g.before + before, before + prod(dims; init = 1) <= length(g) ? dims : map(_ -> 0, dims))
