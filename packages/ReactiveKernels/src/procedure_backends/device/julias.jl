# Code that needs Julia's own arrays. One in an item's storage is an `AbstractVector` and
# no `Vector`. It would go into a `Vector{Vector{Float64}}` as a copy, which later writes
# do not reach, and `x isa Vector` would say no.

"""
    OnJulias(f, why)

A callee that gets each array as one of Julia's own and whose result goes into the item's
storage as a copy, so that it gives what it gives in Julia. `why` says which part of its
code needs that. It takes a heap, which a shader and a graphics card do not have.
"""
struct OnJulias{F}
    f::F
    why::String
end
@inline called(arena::Arena, c::OnJulias, arguments::Vararg{Any,N}) where {N} = _stored_in(arena, c.f(map(_given_to_julia, arguments)...))
# The conversion of argument `i`, unless it is one that is converted already: a write into
# either is then in both.
function _converted(names, pairs, i, code = :(_given_to_julia(arguments[$i])))
    for (j, k) in pairs
        k == i && (code = :(_is_same(arguments[$j], arguments[$i]) ? $(names[j]) : $code))
    end
    code
end
# One conversion for the arguments that are one array (positions.jl).
@inline _with_repetitions(c, ::Val...) = c
@inline _with_repetitions(c::OnJulias{F}, ::Val{I}, ::Val{P} = Val(())) where {F,I,P} = _RepeatedOperands{I,P,F}(c.f)
@inline @generated function called(arena::Arena, c::_RepeatedOperands{I,P}, arguments...) where {I,P}
    names = [Symbol("_given", i) for i in eachindex(I)]
    given = (:($(names[i]) = $(_converted(names, P, i))) for i in eachindex(I) if I[i] == i)
    :($(given...); _stored_in(arena, c.f($((names[i] for i in I)...))))
end
# Data that all slots share stays where it is.
@inline _given_to_julia(x) = _as_julias(x)
@inline _given_to_julia(x::SharedArray) = x.array isa Constant ? _as_julias(x) : x.array
@inline _as_julias(x) = x
@inline _as_julias(x::Union{DeviceArray,Wrapped}) = Array(x)
@inline _as_julias(x::Array{T}) where {T} = T <: Union{Wrapped,Array} || _has_arena(T) ? map(_as_julias, x) : x
@inline _as_julias(x::ArrayList) = Vector{_entry_type(x)}[Array(_read(x, k)) for k in 1:length(x)]
@inline _as_julias(x::ArrayList{<:ArrayList}) = [_as_julias(_read(x, k)) for k in 1:length(x)]
@inline _as_julias(x::Several) = _entries((_, y) -> _as_julias(y), nothing, x)
# A factorization, a triangle and the like keep their kind around the array that they hold.
const _ArrayOfArena = Union{DeviceArray,Wrapped}
for W in (:LowerTriangular, :UnitLowerTriangular, :UpperTriangular, :UnitUpperTriangular, :Diagonal)
    @eval @inline _as_julias(x::LinearAlgebra.$W{<:Any,<:_ArrayOfArena}) = LinearAlgebra.$W(_as_julias(parent(x)))
end
for W in (:Symmetric, :Hermitian)
    @eval @inline _as_julias(x::LinearAlgebra.$W{<:Any,<:_ArrayOfArena}) = LinearAlgebra.$W(_as_julias(parent(x)), Symbol(x.uplo))
end
@inline _as_julias(x::LinearAlgebra.Cholesky{<:Any,<:_ArrayOfArena}) = LinearAlgebra.Cholesky(_as_julias(x.factors), x.uplo, x.info)
@inline _as_julias(x::LinearAlgebra.LU{<:Any,<:_ArrayOfArena}) = LinearAlgebra.LU(_as_julias(x.factors), _as_julias(x.ipiv), x.info)

"""
    NeedsJulias

Thrown where an array of an item's storage would go into something for an `Array` as a
copy. On a processor the callees of the method then get Julia's own arrays.
"""
struct NeedsJulias <: Exception
    why::String
end
Base.showerror(io::IO, e::NeedsJulias) = print(io, "NeedsJulias: ", e.why, ". An array in an item's storage is an `AbstractArray` and no `Array`")
@noinline _needs_julias(why::String) = throw(NeedsJulias(why))
@noinline _needs_julias(T::Type) = _needs_julias(string("something for a `", T, "` would get a copy of an array, which later writes do not reach"))

# Why an error means that, or `nothing`. A function that is only for an `Array`, as
# `f(v::Vector{Float64})`, has no method for an array of the arena.
_why_julias(e) = nothing
_why_julias(e::NeedsJulias) = e.why
@noinline function _why_julias(e::MethodError)
    # A function that has a method for the arguments refuses them itself, as a kernel does
    # an input of another type. An error about types alone has no values.
    e.args isa Tuple && !hasmethod(e.f, Tuple{map(Core.Typeof, e.args)...}) || return nothing
    # The tests of a broadcast, `x .> 0`, are a `BitArray` in Julia.
    for bits in (false, true)
        given = map(a -> (j = _as_julias(a); bits && j isa Array{Bool} ? BitArray(j) : j), e.args)
        types = Tuple{map(Core.Typeof, given)...}
        # With keyword arguments, the function comes second.
        # Also one that something holds, as a `Symmetric` or a `Ref` of it.
        held = Tuple{map(a -> _has_in_julia(Core.Typeof(a), bits), e.args)...}
        any(t -> t !== Tuple{map(Core.Typeof, e.args)...} && hasmethod(e.f, t), (types, held)) && return string("`", _name_of(e.f === Core.kwcall ? e.args[2] : e.f), "` takes no others")
    end
    nothing
end
_has_in_julia(@nospecialize(T), bits) = something(_in_julia(T, bits), T)

# A type that is declared for a value, as for a keyword, takes no array of the arena either.
@noinline function _why_julias(e::TypeError)
    j = _as_julias(e.got)
    T = typeof(e.got)
    e.expected isa Type && (typeof(j) !== T && j isa e.expected || any(bits -> (J = _has_in_julia(T, bits); J !== T && J <: e.expected), (false, true))) ?
        string("`", e.expected, "` takes no others") : nothing
end

# Base says of any other array only in words that it has no address, as `pointer` and BLAS ask for one.
Base.unsafe_convert(::Type{Ptr{T}}, x::DeviceArray{T}) where {T} = _needs_julias("the code asks for the address of an array")

_name_of(f) = f isa Union{Function,DataType,UnionAll} ? nameof(f) : typeof(f)
# Every callee of a method like that, made when a run finds that one needs it. That run
# starts again from its inputs, as one does that gets more storage.
mutable struct OnJuliasLater
    const make::Any
    # The positions of the inputs that the method updates in place.
    const updated::Vector{Int}
    # Slots can run on several threads.
    const making::ReentrantLock
    @atomic callees::Any
    # What the first run that needed them has said.
    why::String
end
OnJuliasLater(make, updated::Vector{Int}) = OnJuliasLater(make, updated, ReentrantLock(), nothing, "")
OnJuliasLater(p::Procedure, externals::NamedTuple) = OnJuliasLater(() -> callees_on_julias(p, externals), findall(in(_updated_inputs(p)), collect(p.inputs)))
struct OrOnJulias{C<:Tuple}
    in_arena::C
    later::OnJuliasLater
end
OrOnJulias(callees::Tuple, p::Procedure, externals) = OrOnJulias(callees, OnJuliasLater(p, externals))
# For a measurement of storage: a launch also takes the run that finds the need, if none was found before.
_undecided(callees) = callees
_undecided(c::OrOnJulias) = (@atomic c.later.callees) !== nothing ? c : OrOnJulias(c.in_arena, OnJuliasLater(c.later.make, c.later.updated))
@inline _or_on_julias(m) = m.later === nothing ? m.callees : OrOnJulias(m.callees, m.later)
@inline _run_caught!(f::F, c::OrOnJulias, room, results, inputs, taken) where {F} = _run_or_on_julias!(f, c.in_arena, c.later, room, results, inputs, taken)
@inline function _run_or_on_julias!(f::F, in_arena, later::OnJuliasLater, room, results, inputs, taken) where {F}
    (@atomic later.callees) === nothing || return _run_on_julias!(f, later, room, results, inputs, taken)
    try
        _run_apart!(f, in_arena, room, results, inputs, taken)
    catch e
        why = _why_julias(e)
        if why !== nothing
            _made!(later, why)
            _changes_kept(later, results, inputs) && throw(KeptChanged(why))
            _no_failure!(room)
            return _run_on_julias!(f, later, room, results, inputs, taken)
        end
        _failed_before(room)
    end
end
# `invokelatest` keeps the second run out of what Julia compiles for the first. Seen from
# there it could be a call of `_run_caught!` for `OrOnJulias` again, and then every run allocates.
@noinline function _run_on_julias!(f::F, later::OnJuliasLater, room, results, inputs, taken) where {F}
    Base.invokelatest(_run_caught!, f, (@atomic later.callees), room, results, inputs, taken)::Tuple{Int,Int}
end
@noinline _made!(later::OnJuliasLater, why::String) = @lock later.making if (@atomic later.callees) === nothing
    later.why = why
    @atomic later.callees = later.make()
end
# Why a method allocates: the questions in its kernels, or the container that a run has met.
_whys(c) = _whys(within(c))
_whys(c::OnJulias) = isempty(c.why) ? String[] : [c.why]
_whys(xs::Several) = reduce(vcat, map(_whys, values(xs)); init = String[])
_whys(callees::Tuple, later) = unique(String[_whys(callees); later === nothing || (@atomic later.callees) === nothing ? String[] : later.why])
_show_whys(io, whys) = isempty(whys) || print(io, ", which allocates Julia's own arrays: ", join(whys, "; "))
# An array that a slot keeps and that the method updates where it is: the first run can have
# changed it, so a second one would not start from the same values.
_changes_kept(later::OnJuliasLater, results, inputs) = any(k -> _is_changed(inputs[k], results), later.updated)
_is_changed(x, results) = false
_is_changed(k::Kept, results) = _is_written(k, results)
_is_changed(::KeptNumber, results) = false
_is_changed(x::Several, results) = any(y -> _is_changed(y, results), Tuple(x))
struct KeptChanged <: Exception
    why::String
end
Base.showerror(io::IO, e::KeptChanged) = print(io, "KeptChanged: a launch found that the method needs Julia's own arrays (", e.why,
    ") after it may have changed arrays that the slots keep. Set those again; the next launch starts with Julia's own arrays")
# A shared array is given as it is, so a function that writes into it gets a copy.
callees_on_julias(p::Procedure, externals) = Tuple(on_julias(Procedures.by_value(Procedures.callable(c, externals), Procedures.argument_types(p, c))) for c in callees(p))
on_julias(f) = OnJulias(f, "")
on_julias(c::OnJulias) = c
on_julias(c::MappedFunction) = MappedFunction(on_julias(c.f), c.mapped)
# The same from the first step on, for callees that could start in the slot's storage.
_first_on_julias(c) = c
_first_on_julias(c::MappedFunction) = MappedFunction(_first_on_julias(c.f), c.mapped)
_first_on_julias(c::OnJulias) = isempty(c.why) ?
    OnJulias(c.f, "a number that a step gives can hold an array, beside a step that can keep state") : c

only_in_julia(c::OnJulias) = string("a kernel of this method needs Julia's own arrays, which only a processor has: ", c.why)
@noinline _no_heap(c::OnJulias) = throw(ProcedureError(only_in_julia(c)))
_on_processor(to) = to === identity || to(zeros(Int32, 1)) isa Array
moved(to, c::OnJulias) = _on_processor(to) ? c : _no_heap(c)

# What stands for an `Array`. Julia itself copies a view, and an array of other entries. The
# tests of a broadcast, `x .> 0`, are a `BitArray` there, and `reshape` of an `Array` is one.
const _Stands{T,N} = Union{StoredArray{T,N},SharedArray{T,N},Unstored{T,N},Row{T,N}}
const _AsArray{T,N} = Union{_Stands{T,N},Base.ReshapedArray{T,N,<:_Stands}}
@inline Base.convert(::Type{A}, x::_AsArray{T,N}) where {T,N,A<:Array} = Array{T,N} <: A ? _needs_julias(A) : A(x)::A
@inline Base.convert(::Type{A}, x::_AsArray{Bool,N}) where {N,A<:BitArray} = BitArray{N} <: A ? _needs_julias(A) : A(x)::A

# --- the types that Julia has -----------------------------------------------------------

# Whether a type names one of this module, as the type of an array of an arena does. The
# fields of a type can come back to it, as in a linked list; its parameters cannot.
_names_ours(@nospecialize(T)) = T isa Union ? any(_names_ours, Base.uniontypes(T)) : T isa UnionAll ? _names_ours(Base.unwrap_unionall(T)) :
    T isa DataType && (parentmodule(T) === ProceduresDevice || any(P -> P isa Type && _names_ours(P), T.parameters))
# A list whose entries have no type in common but an abstract one. That of an array of the
# arena and of one that all slots share is `AbstractVector{Float64}`, where Julia's two are `Vector{Float64}`.
_is_mixed(@nospecialize(T)) = T isa DataType && (T <: AbstractArray && !(parentmodule(T) === ProceduresDevice) &&
    (E = eltype(T); E !== Any && !isconcretetype(E) && typeintersect(E, ArenaArray) !== Union{}) || any(P -> P isa Type && _is_mixed(P), T.parameters))
# The type that Julia has in place of `T`, or `nothing` where this module does not say it. An
# array of `Bool` can be a `BitArray` there, as that of `x .> 0`: with `bits` it is one.
function _in_julia(@nospecialize(T), bits::Bool)
    _names_ours(T) || return _is_mixed(T) ? nothing : T
    T isa Union && return (parts = map(P -> _in_julia(P, bits), Base.uniontypes(T)); any(isnothing, parts) ? nothing : Union{parts...})
    T isa DataType || return nothing
    T <: Within && return _in_julia(T.parameters[3], bits)
    if T <: SharedArray
        # On a processor the data are what Julia has. Elsewhere they are an `Array` that has moved.
        D = T.parameters[3]
        (D <: Array || !_names_ours(D) && _on_processor_only(T.parameters[4])) && return D
    end
    T <: Unstored && T.parameters[3] <: Union{DeviceArray,Part} && return _source_in_julia(T, T.parameters[3], bits)
    T <: Union{DeviceArray,Constant} && return _array_in_julia(eltype(T), ndims(T), bits)
    T <: ArrayList && return bits && eltype(eltype(T)) === Bool ? Vector{BitVector} : Vector{Vector{eltype(eltype(T))}}
    parentmodule(T) === ProceduresDevice && return nothing
    parameters = map(P -> P isa Type ? _in_julia(P, bits) : P, collect(Any, T.parameters))
    any(isnothing, parameters) && return nothing
    T <: Base.ReshapedArray && return _reshaped_in_julia(eltype(T), ndims(T), parameters[3])
    T <: SubArray && !_is_same_view(T, parameters[3]) && return nothing
    # Of data that are no `Array`, as a view, Julia can make something else than of one.
    T <: AbstractArray && any(((P, J),) -> P isa Type && P <: SharedArray && !(J <: Array), zip(T.parameters, parameters)) && return nothing
    try
        T <: Tuple ? Tuple{parameters...} : T.name.wrapper{parameters...}
    catch
        nothing
    end
end
function _array_in_julia(@nospecialize(E), N::Int, bits::Bool)
    E = _in_julia(E, bits)
    E === nothing ? nothing : E === Bool && bits ? BitArray{N} : Array{E,N}
end
_on_processor_only(@nospecialize(A)) = all(B -> B <: Array, fieldtypes(fieldtype(A, :buffers)))
# In a density: what it was given, a view of that, or an array that Julia makes.
function _source_in_julia(@nospecialize(T), @nospecialize(S), bits::Bool)
    S <: DeviceArray && return _in_julia(S, bits)
    X, I = S.parameters
    I === Nothing && return _array_in_julia(eltype(T), ndims(T), bits)
    J = _in_julia(X, bits)
    J !== nothing && J <: Union{Array,BitArray} ? SubArray{eltype(T),1,J,Tuple{I},true} : nothing
end
# `reshape` of an array is an array, and one around any other keeps how to divide by its
# sides where that has no fast position for each entry.
function _reshaped_in_julia(@nospecialize(E), N::Int, @nospecialize(J))
    J <: Array && return Array{E,N}
    J <: BitArray && return BitArray{N}
    J isa DataType && !(J <: Base.ReshapedArray) || return nothing
    sides = IndexStyle(J) === IndexLinear() ? Tuple{} : NTuple{ndims(J) - 1,Base.MultiplicativeInverses.SignedMultiplicativeInverse{Int}}
    Base.ReshapedArray{E,N,J,sides}
end
# A view of a view is one of the array behind both, and only one of an array that Julia finds
# each entry of by its position is found so itself.
function _is_same_view(@nospecialize(T), @nospecialize(J))
    J isa DataType && !(J <: SubArray) || return false
    P, fast = T.parameters[3], T.parameters[5]
    IndexStyle(P) === IndexStyle(J) || !fast && IndexStyle(P) === IndexLinear()
end

# --- a density with Julia's own arrays --------------------------------------------------

# Here `q`, its derivative and the constants are arrays of Julia's own, as they are natively.
@inline (c::DeviceGradient{<:OnJulias})(q::ArenaArray, constants::Vararg{Any,N}) where {N} =
    _gradient_on_julias(c.density.f, q, (_given_once(constants, (), ())..., c.data...))
# A constant that the density gets twice stays one array. Empty ones look alike here, so they are made anew.
@inline _given_once(::Tuple{}, seen, made) = made
@inline _given_once(xs, seen, made) = _given_once(Base.tail(xs), (seen..., first(xs)), (made..., _given_before(first(xs), seen, made)))
@inline _given_before(x, ::Tuple{}, made) = _without_one_of_a_slot(_given_to_julia(x))
@inline _given_before(x, seen, made) = _is_same(x, first(seen)) ? first(made) : _given_before(x, Base.tail(seen), Base.tail(made))
@inline _is_same(x, y) = x isa Union{AbstractArray,Several} && x === y && !isempty(x)
function _gradient_on_julias(f, q::ArenaArray{T}, given) where {T}
    g = allocate(q.arena, T, q.dims)
    status(q.arena) == 0 || return (zero(T), g)
    x = Array(q)
    dq = zero(x)
    value = last(autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(x, dq), map(Const, given)...))
    for i in 1:length(g)
        _write!(g, dq[i], i)
    end
    (value, g)
end
