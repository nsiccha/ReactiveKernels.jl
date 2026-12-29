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
# Data that all slots share stays where it is.
@inline _given_to_julia(x) = _as_julias(x)
@inline _given_to_julia(x::SharedArray{T,N,<:Array}) where {T,N} = x.array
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
Base.showerror(io::IO, e::NeedsJulias) = print(io, "NeedsJulias: ", e.why, ". An array in an item's storage is an `AbstractVector` and no `Vector`")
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
        types == Tuple{map(Core.Typeof, e.args)...} || !hasmethod(e.f, types) || return string("`", _name_of(e.f === Core.kwcall ? e.args[2] : e.f), "` takes no others")
    end
    nothing
end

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
# For a measurement of storage: a launch also takes the run that finds the need.
_undecided(callees) = callees
_undecided(c::OrOnJulias) = OrOnJulias(c.in_arena, OnJuliasLater(c.later.make, c.later.updated))
@inline _or_on_julias(m) = m.later === nothing ? m.callees : OrOnJulias(m.callees, m.later)
@inline function _run_caught!(f::F, c::OrOnJulias, arena, results, inputs, taken = map(_ -> 0, arena.buffers)) where {F}
    (@atomic c.later.callees) === nothing || return _run_on_julias!(f, c.later, arena, results, inputs, taken)
    try
        _run_apart!(f, c.in_arena, arena, results, inputs, taken)
    catch e
        why = _why_julias(e)
        if why !== nothing
            _made!(c.later, why)
            _changes_kept(c.later, results, inputs) && throw(KeptChanged(why))
            return _run_on_julias!(f, c.later, arena, results, inputs, taken)
        end
        status(arena) == 0 && rethrow()
        status(arena)
    end
end
# `invokelatest` keeps the second run out of what Julia compiles for the first. Seen from
# there it could be a call of `_run_caught!` for `OrOnJulias` again, and then every run allocates.
@noinline function _run_on_julias!(f::F, later::OnJuliasLater, arena, results, inputs, taken) where {F}
    Base.invokelatest(_run_caught!, f, (@atomic later.callees), arena, results, inputs, taken)::Int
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
