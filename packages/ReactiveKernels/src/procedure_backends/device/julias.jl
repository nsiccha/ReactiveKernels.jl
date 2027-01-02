# Code that needs Julia's own arrays. One in an item's storage is an `AbstractVector` and
# no `Vector`. It would go into a `Vector{Vector{Float64}}` as a copy, which later writes
# do not reach, and `x isa Vector` would say no.

"""
    OnJulias(f, why)

A callee that gets each array as one of Julia's own and whose result goes into the item's
storage as a copy, so that it gives what it gives in Julia. `why` says which part of its
code needs that. It takes a heap, which a shader and a graphics card do not have.
`by_place` says that two arguments are one array where they have one place in the slot, if
the steps do not settle it. That is what `===` says of the slot's own arrays, so it is for
a callee that could run on those too. It is no proof: two empty arrays, or `a` and
`vec(reshape(a, :, 1))`, can have one place as well.
For a density that uses a derivative rule, `rule_arrays` has the arrays that it holds or names.
"""
struct OnJulias{F}
    f::F
    why::String
    by_place::Bool
    rule_arrays::Union{Nothing,Vector{Any}}
end
OnJulias(f, why, by_place = false) = OnJulias(f, why, by_place, nothing)
@inline _check_form(f::OnJulias, reads) = nothing
@inline called(arena::Arena, c::OnJulias, arguments::Vararg{Any,N}) where {N} = _stored_in(arena, c.f(map(_given_to_julia, arguments)...))
# The conversion of argument `i`, unless it is one that is converted already.
function _converted(names, pairs, i, given = (), code = :(_given_to_julia(arguments[$i])), by_place = :(c.by_place))
    for (j, k) in pairs
        k == i && (code = :($by_place && arguments[$j] === arguments[$i] ? $(names[j]) : $code))
    end
    for (j, k) in given
        k == i && (code = :(arguments[$j] === arguments[$i] && !isempty(arguments[$i]) ? $(names[j]) : $code))
    end
    code
end
# One conversion for the arguments that are one array (positions.jl).
@inline _with_repetitions(c, ::Val...) = c
@inline _with_repetitions(c::OnJulias{F}, ::Val{I}, ::Val{P} = Val(()), ::Val{G} = Val(())) where {F,I,P,G} = _RepeatedOperands{I,P,G,F}(c.f, c.by_place)
@inline @generated function called(arena::Arena, c::_RepeatedOperands{I,P,G}, arguments...) where {I,P,G}
    names = [Symbol("_given", i) for i in eachindex(I)]
    given = (:($(names[i]) = $(_converted(names, P, i, G))) for i in eachindex(I) if I[i] == i)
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
# First in each `catch` of the code for a slot: an error that only an array of the arena gives
# is none of the code's own, and goes on to the run.
@noinline function not_caught(e)
    why = _why_julias(e)
    why === nothing || throw(NeedsJulias(why))
    nothing
end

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
    # A child reached through a value may be the first to ask, after the slot
    # has taken a copy. Start again with the caller's own kinds of array.
    Base.invokelatest(_run_caught!, f, (@atomic later.callees), room, results, _as_given(inputs), taken)::Tuple{Int,Int}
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
    OnJulias(c.f, "a number that a step gives can hold an array, beside a step that can keep state", true, c.rule_arrays) : c

only_in_julia(c::OnJulias) = string("a kernel of this method needs Julia's own arrays, which only a processor has: ", c.why)
@noinline _no_heap(c::OnJulias) = throw(ProcedureError(only_in_julia(c)))
_on_processor(to) = to === identity || to(zeros(Int32, 1)) isa Array
moved(to, c::OnJulias) = _on_processor(to) ? c : _no_heap(c)
# How the data of a kernel that asks for the type of an array move: elsewhere each one is told
# as an `Array`, so it has to be one.
struct OnlyArrays{F}
    to::F
end
only_arrays(to) = OnlyArrays(to)
only_arrays(to::Union{OnlyArrays,typeof(identity)}) = to
(m::OnlyArrays)(x::Array) = m.to(x)
(m::OnlyArrays)(x) = _on_processor(m.to) ? x : throw(ProcedureError(string("a kernel of this method asks for the type of an array and is bound to a `",
    nameof(typeof(x)), "`, which is another array on a graphics card; bind `Array(x)`")))

# What stands for an `Array`. Julia itself copies a view, and an array of other entries. The
# tests of a broadcast, `x .> 0`, are a `BitArray` there, and `reshape` of an `Array` is one.
const _Stands{T,N} = Union{StoredArray{T,N},SharedArray{T,N},Unstored{T,N},Row{T,N}}
const _AsArray{T,N} = Union{_Stands{T,N},Base.ReshapedArray{T,N,<:_Stands}}
@inline Base.convert(::Type{A}, x::_AsArray{T,N}) where {T,N,A<:Array} = Array{T,N} <: A ? _needs_julias(A) : A(x)::A
@inline Base.convert(::Type{A}, x::_AsArray{Bool,N}) where {N,A<:BitArray} = BitArray{N} <: A ? _needs_julias(A) : A(x)::A

# --- the types that Julia has -----------------------------------------------------------

# Whether a type names one of this module, as the type of an array of an arena does. The
# fields of a type can come back to it, as in a linked list; its parameters cannot.
_names_ours(@nospecialize(T)) = T isa Union ? _any_of(_names_ours, Base.uniontypes(T)) : T isa UnionAll ? _names_ours(Base.unwrap_unionall(T)) :
    T isa DataType && (parentmodule(T) === ProceduresDevice || _any_of(P -> P isa Type && _names_ours(P), T.parameters))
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
        # On a processor the data are what Julia has. Elsewhere they are an `Array` that has moved (`OnlyArrays`).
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
_one_in_julia(@nospecialize(T)) = (J = _in_julia(T, false); J === T || J === _in_julia(T, true) ? J : nothing)
@noinline _ask_type(x) = x isa Array && !any(k -> isassigned(x, k) && _names_ours(typeof(x[k])), eachindex(x)) ? typeof(x) :
    _needs_julias("the code asks for the type of a value that can have another one in Julia")

"""
    julias_type(x)

What `typeof(x)` is in Julia, for code that runs in a slot: `Vector{Float64}` for an array of
the arena, and a view of one is a view of that. Where that is not certain, as whether an array
of `Bool` is a `BitArray`, the callees of the method get Julia's own arrays ([`NeedsJulias`](@ref)).
"""
@inline @generated function julias_type(x)
    x <: Type && return :(typeof(x))
    J = _one_in_julia(x)
    J === nothing ? :(_ask_type(x)) : J === x ? :(typeof(x)) : J
end
@inline @generated function julias_isa(x, T)
    x <: Type && return :(isa(x, T))
    is, bits = _in_julia(x, false), _in_julia(x, true)
    is === x ? :(isa(x, T)) : is === nothing || bits === nothing ? :(_ask_type(x) <: T) : is === bits ? :($is <: T) :
        :(($is <: T) === ($bits <: T) ? $is <: T : _ask_type(x))
end
@inline julias_Typeof(x) = x isa Type ? Core.Typeof(x) : julias_type(x)
# A function of a type, asked of a value. The type of the entries is certain where that of the array is not.
@inline @generated _of_julias(f, x) = x <: Type || !_names_ours(x) && !_is_mixed(x) ? :(f(x)) :
    x <: DeviceArray && !_names_ours(eltype(x)) ? :(f(x)) : :(f(julias_type(x)))
@inline julias_eltype(x) = _of_julias(eltype, x)
@inline julias_valtype(x) = _of_julias(valtype, x)
@inline julias_keytype(x) = _of_julias(keytype, x)
@inline julias_promote_typeof(xs...) = promote_type(map(julias_type, xs)...)
# `hasmethod` itself is not answered at compile time for two arguments, from Julia 1.12 on.
@inline julias_applicable(f, xs::Vararg{Any,N}) where {N} = _gives_array(xs) ? Core._hasmethod(f, Tuple{map(julias_Typeof, xs)...}) : applicable(f, xs...)
# With types that an array of the arena has too, as `AbstractVector{Float64}`, the method is the same.
@inline julias_invoke(f, T, xs...; keywords...) = _gives_array(xs) && !(xs isa T) ? _needs_julias("the code calls a method for the types that arrays have in Julia") : invoke(f, T, xs...; keywords...)
@inline @generated function julias_ismutable(x)
    _names_ours(x) || return :(ismutable(x))
    J = _in_julia(x, false)
    J isa DataType ? ismutabletype(J) : :(_needs_julias("the code asks whether a value can change that can have another type in Julia"))
end
@inline julias_isimmutable(x) = !julias_ismutable(x)
@inline julias_isbits(x) = !(x isa DeviceArray || x isa ArrayList) && isbitstype(julias_type(x))
@inline @generated function julias_sizeof(x)
    (x <: Type || !_names_ours(x)) && return :(sizeof(x))
    J = _one_in_julia(x)
    J !== nothing && J <: Union{Array,SubArray} ? :(length(x) * Base.elsize($J)) : :(_needs_julias("the code asks for the size in memory of a value that can have another one in Julia"))
end
# The text of an array is that of its entries, and where a matrix has none, that of its type.
# That of a list, or of a `Ref`, has the type too.
Base.show(io::IO, x::Union{DeviceArray,Wrapped}) = ndims(x) > 1 && isempty(x) ? _text_with_type() : invoke(show, Tuple{IO,AbstractArray}, io, x)
# Julia 1.12 and later write `adjoint([1.0, 2.0])` for `x'` of a vector, by methods of their own.
for (F, E) in ((:Adjoint, :Real), (:Transpose, :Number))
    parentmodule(which(show, Tuple{IO,getglobal(LinearAlgebra, F){Float64,Vector{Float64}}})) === LinearAlgebra && @eval Base.show(io::IO, x::LinearAlgebra.$F{<:$E,<:DeviceArray{<:Any,1}}) =
        invoke(show, Tuple{IO,LinearAlgebra.$F{<:$E,<:AbstractVector}}, io, x)
end
Base.show(::IO, ::ArrayList) = _text_with_type()
Base.show(::IO, ::Base.RefValue{<:Union{DeviceArray,Wrapped,ArrayList}}) = _text_with_type()
_text_with_type() = _needs_julias("the code writes a text with the type of an array")
# A function that tells how an array is made, as in a text with its type: only Julia's own array can answer.
struct OfJulias{F} <: Function
    f::F
end
@inline (a::OfJulias)(xs::Vararg{Any,N}; keywords...) where {N} =
    _gives_array(xs) ? _needs_julias("the code asks how an array is made, or for a text that can tell it") : a.f(xs...; keywords...)
# A tuple has the same names and as many parts here, whatever they are.
@inline (a::OfJulias{<:Union{typeof(nfields),typeof(propertynames),typeof(hasproperty),typeof(isdefined)}})(x::Union{Tuple,NamedTuple}, names::Vararg{Any,N}) where {N} = a.f(x, names...)
const julias_summary, julias_repr, julias_show = OfJulias(summary), OfJulias(repr), OfJulias(show)
const julias_nfields, julias_propertynames, julias_hasproperty = OfJulias(nfields), OfJulias(propertynames), OfJulias(hasproperty)
const julias_isdefined, julias_own_size, julias_whole_size = OfJulias(isdefined), OfJulias(Core.sizeof), OfJulias(Base.summarysize)

"""
    unread(f, arguments...)

A call of a function that no code here has read, in a kernel that asks for types. A type that
it gives is the one that Julia has. With both an array and the type of one, `f` could compare
them, and gets Julia's own.
"""
@inline function unread(f::F, arguments::Vararg{Any,N}; keywords...) where {F,N}
    _gives_array(arguments) && (any(_is_array_type, arguments) || any(_is_array_type, values(values(keywords)))) && _needs_julias("a function that a kernel calls gets an array and the type of one")
    _julias_value(f(arguments...; keywords...))
end
@generated _gives_array(::A) where {A<:Tuple} = _names_ours(A)
@inline _is_array_type(x) = false
@inline _is_array_type(::Type{T}) where {T} = T !== Union{} && T <: AbstractArray
@inline _julias_value(x) = x
@inline @generated _julias_value(::Type{T}) where {T} = !_names_ours(T) ? T : (J = _one_in_julia(T); J === nothing ? :(_needs_julias("a function gives a type that can be another one in Julia")) : J)

# --- a density with Julia's own arrays --------------------------------------------------

"""
    OnCopies(f, held)

The function of an [`OnJulias`](@ref) density that calls one which no code here has read. That
one could write into what it is given, and the data of a kernel and the inputs of a method are the
caller's. So `f` gets a copy of them all, in which one array that several values hold is one array
again, and a copy that has changed is an error. `held` has the arrays and the other values which
can change that the functions of `f` captured or name, in one vector for each type. One of these
that is also given is an error before `f` runs: a copy of it would be another one for `f`.
"""
struct OnCopies{F}
    f::F
    held::Vector{Any}
end
# Here `q`, its derivative and the constants are arrays of Julia's own, as they are natively.
@inline (c::DeviceGradient{<:OnJulias})(q::ArenaArray, constants::Vararg{Any,N}) where {N} =
    _gradient_on_julias(c.density.f, q, (_given_constants(c.density, q, constants)..., c.data...))
function _gradient_on_julias(f, q::ArenaArray{T}, given) where {T}
    g = allocate(q.arena, T, q.dims)
    status(q.arena) == 0 || return (zero(T), g)
    x = Array(q)
    dq = zero(x)
    value = _taken_on_julias!(dq, f, x, q, given)
    for i in 1:length(g)
        _write!(g, dq[i], i)
    end
    (value, g)
end
_taken_on_julias!(dq, f, x, q, given) = last(autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(x, dq), map(Const, given)...))
function _taken_on_julias!(dq, c::OnCopies, x, q, given)
    (f, own), copies = _joint_copies((c.f, given), c.held)
    changed() = !(size(x) == size(q) && all(k -> x[k] === q[k], 1:length(q)) && all(p -> _is_as_given(last(p), first(p), copies), copies))
    value = try
        _taken_on_julias!(dq, f, x, q, own)
    catch
        # An array that has another length can stop the derivative first.
        changed() && _changes_given()
        rethrow()
    end
    changed() && _changes_given()
    value
end
@noinline _changes_given() = throw(ProcedureError("in the density of a gradient a function changes an array that it is given, which no call in a kernel may do; " *
    "let it make a new array, or change a `copy` of its own. It had a copy: the inputs of the method and the data of the kernel are as they were"))

# The copies of several values, and what is the copy of what. Values that share an array share its
# copy. On Julia 1.10 an array and its `reshape` are two arrays in one memory, which `deepcopy`
# parts, so the copies of such arrays are made first. What a density gets is then as it was, also
# where it asks whether two arrays share memory. That cannot be kept for what a function `held`.
function _joint_copies(given, held = ())
    copies = IdDict{Any,Any}()
    own = _on_copies(given, copies)
    isempty(held) || any(x -> any(same_type -> _is_one_of(x, same_type), held), keys(copies)) && _also_held()
    together = _in_one_memory(copies)
    isempty(together) && return own, copies
    copies = IdDict{Any,Any}()
    for arrays in together
        memory = similar(first(arrays))
        foreach(x -> copies[x] = _another_array(memory, size(x)), arrays)
    end
    for arrays in together
        x = first(arrays)
        for k in eachindex(x)
            isassigned(x, k) && (memory = copies[x]; memory[k] = isbits(x[k]) ? x[k] : Base.deepcopy_internal(x[k], copies))
        end
    end
    _on_copies(given, copies), copies
end
const _Memory = isdefined(Core, :GenericMemory) ? Union{Array,Core.GenericMemory} : Array
_is_one_of(x, same_type) = any(y -> _is_one_with(x, y), same_type)
# Whether a write into one can change the other: by where they are, also for a part of an array.
_is_one_with(x, y) = x === y
_is_one_with(x::AbstractArray, y::AbstractArray) = x === y || _shares_storage(x, y) || _overlap(x, y)
_overlap(x, y) = false
_overlap(x::_Memory, y::_Memory) = max(_first_byte(x), _first_byte(y)) < min(_first_byte(x) + sizeof(x), _first_byte(y) + sizeof(y))
@noinline _also_held() = throw(ProcedureError("the density of a gradient gets copies of its data and of the inputs of the method, because it calls a function that could write into them. " *
    "One of its functions also captured or names an array, or another value that can change, which is among these, and the copy would be another one for it. " *
    "So the density was not run; let the function get this value only as an argument"))
# A new array in the same memory, also for the size that `x` has, where `reshape` gives `x` itself.
_another_array(x, dims) = reshape(reshape(x, ntuple(k -> k == 1 ? length(x) : 1, max(ndims(x), length(dims)) + 1)), dims)
# What has a memory of its own: from Julia 1.11 on, an array and its `reshape` hold the same one.
const _HasMemory = isdefined(Core, :GenericMemory) ? Core.GenericMemory : Array
# The arrays that stand together in one memory. Others that overlap have no such copies.
function _in_one_memory(copies)
    together, places = Vector{Any}[], Tuple{UInt,UInt}[]
    for x in keys(copies)
        x isa _HasMemory && push!(places, (_first_byte(x), sizeof(x)))
    end
    length(places) > 1 || return together
    # Mostly each has its own.
    sort!(places)
    all(k -> first(places[k-1]) < first(places[k]) && sum(places[k-1]) <= first(places[k]), 2:length(places)) && return together
    arrays = sort!(Any[x for x in keys(copies) if x isa _HasMemory]; by = _first_byte)
    group, stop = Any[first(arrays)], _first_byte(first(arrays)) + sizeof(first(arrays))
    for x in Iterators.drop(arrays, 1)
        if x isa Array && _first_byte(x) == _first_byte(first(group)) && eltype(x) === eltype(first(group)) && length(x) == length(first(group))
            push!(group, x)
            continue
        end
        _first_byte(x) < stop && _overlaps()
        length(group) > 1 && push!(together, group)
        group, stop = Any[x], max(stop, _first_byte(x) + sizeof(x))
    end
    length(group) > 1 && push!(together, group)
    together
end
_first_byte(x) = UInt(pointer(x))
@noinline _overlaps() = throw(ProcedureError("the density of a gradient gets copies of the arrays that it is given, because it calls a function that could write into them. " *
    "Two of them overlap in memory and are no `reshape` of each other, as `unsafe_wrap` can make them, so the copies would not overlap; give a `view` of one array instead"))

# The copy of a value, and in `copies` that of each array and each other mutable part in it. A
# function keeps what it holds, as a count of its calls. A kernel gets its data (`_on_copies` of one).
_on_copies(x::Union{Tuple,NamedTuple}, copies) = map(y -> _on_copies(y, copies), x)
_on_copies(x::Union{_HoldsNone,Function,ADDerivativeKernel}, copies) = x
_on_copies(x, copies) = isbits(x) ? x : Base.deepcopy_internal(x, copies)::typeof(x)
# Whether a copy has what the given one has, bit by bit: `-0.0` is not `0.0`, and a `NaN` is itself.
# The parts that `copies` has as well are looked at on their own.
_is_as_given(own, given, copies) = own === given || all(k -> isdefined(own, k) === isdefined(given, k) && (!isdefined(given, k) || _is_same(getfield(own, k), getfield(given, k), copies)), 1:nfields(given))
_is_as_given(own::_Memory, given::_Memory, copies) = size(own) == size(given) && (isbitstype(eltype(given)) ? all(k -> own[k] === given[k], eachindex(given)) :
    all(k -> isassigned(own, k) === isassigned(given, k) && (!isassigned(given, k) || _is_same(own[k], given[k], copies)), eachindex(given)))
_is_as_given(own::AbstractDict, given::AbstractDict, copies) = length(own) == length(given) &&
    all(((key, value),) -> (k = haskey(own, key) ? key : get(copies, key, key); haskey(own, k) && _is_same(own[k], value, copies)), pairs(given))
# A number of many digits, and what else is reached by an address, has a new address in the copy.
# Another number can hold an array, so its fields are compared, as those of any value.
_is_as_given(own::_PlainNumber, given::_PlainNumber, copies) = isequal(own, given)
_is_same(own::Ptr, given::Ptr, copies) = true
_is_same(own, given, copies) = own === given || !isbits(given) && (haskey(copies, given) ? copies[given] === own :
    !ismutable(given) && typeof(own) === typeof(given) && _is_as_given(own, given, copies))
