# A helper that no gradient flows through is called as it stands. It can read a field that its struct
# declares with an abstract type, and what is known when the gradient is written does not say whose
# methods read the array there. The gradient asks when it is called, for the type that stands in the field.

"""
The ways to the values in one of type `T` whose own type `T` leaves open, each as the numbers of the
fields that lead there. One way is empty where `T` itself is open. What an array or a dictionary
holds is not looked for, nor what stands in an object that is only found when the gradient is called.
"""
function ways_to_open(T, way = Int[], inside = Any[], found = Vector{Int}[])
    isconcretetype(T) || return leaves_open(T) ? push!(found, way) : found
    (T <: Union{Function,Type,Module,Symbol,String,Task,AbstractDict,IO} || isprimitivetype(T) || T in inside) && return found
    T <: Array && return found
    foreach(k -> ways_to_open(fieldtype(T, k), [way; k], Any[inside; T], found), 1:fieldcount(T))
    found
end

# The types that stood in the open places at one call and were taken, and those of the calls before.
struct Taken
    types::Core.SimpleVector
    before::Union{Nothing,Taken}
end
"""
A call of this gives `nothing`, or refuses the operands. `Ways` are the ways to the open places, the
number of the operand first. `ask(types)` says why the call may write into an operand where these
types stand there, or `nothing`. It is asked once for the same types.
"""
mutable struct LooksInside{Ways}
    const ask::Any
    const call::String
    @atomic taken::Union{Nothing,Taken}
end
LooksInside(ways, ask, call) = LooksInside{Tuple(map(Tuple, ways))}(ask, call, nothing)
Base.show(io::IO, x::LooksInside) = print(io, "look at the types in the open fields that `", x.call, "` reads")

# A field that has no value yet.
struct NothingThere end
@inline field_of(x, ::Val{k}) where {k} = isdefined(x, k) ? getfield(x, k) : NothingThere()
@inline field_of(x::NothingThere, ::Val) = x
@generated function (x::LooksInside{Ways})(args...) where {Ways}
    names = [Symbol(:v, i) for i in eachindex(Ways)]
    reads = [:($v = $(foldl((y, k) -> :(field_of($y, $(Val(k)))), Base.tail(way); init = :(args[$(first(way))])))) for (v, way) in zip(names, Ways)]
    same = foldr((i, rest) -> :(typeof($(names[i])) === types[$i] && $rest), eachindex(names); init = true)
    quote
        $(Expr(:meta, :inline))
        $(reads...)
        taken = @atomic :acquire x.taken
        while taken !== nothing
            types = taken.types
            $same && return nothing
            taken = taken.before
        end
        look_again(x, Core.svec($((:(typeof($v)) for v in names)...)))
    end
end
@noinline function look_again(x::LooksInside, types)
    # An array of Julia's own is not asked about.
    own = unique!(Any[T for T in types if T !== NothingThere && !isempty(own_data_in(T))])
    if !isempty(own)
        why = x.ask(own)::Union{Nothing,String}
        why === nothing || refuse("`", x.call, "`", why, ". In this call it is ", join(map(a_type, own), " or "),
            ". Put an array of Julia's there, or declare the field with its full type and call `gradient_kernel` again, which then reads that type's methods")
    end
    # Two calls at once can lose one of the two. It is asked again then.
    @atomic :release x.taken = Taken(types, @atomic :acquire x.taken)
    nothing
end

"""
The check of what stands in the open places of the operands `args`, or `nothing` where nothing that
could stand there would write into one of them. `ask(standing)` is `why_it_writes` for that call.
"""
function look_inside!(b::Builder, ask, call, args)
    b.forward || return nothing
    args = Any[a isa Each ? whole(a) : a for a in args]
    any(a -> a isa Union{Column,Parts}, args) && return nothing
    ways = Vector{Int}[[k; way] for (k, a) in enumerate(args) for way in ways_to_open(atom_type(b, a))]
    (isempty(ways) || ask(ANYTHING) === nothing) && return nothing
    looks = bound!(b, :types_that_stand_there, LooksInside(ways, ask, call))
    name = fresh!(b, :check)
    b.types[name] = Nothing
    push!(b.steps, Written(name, Expr(:call, looks, args...), false))
    name
end
function look_inside!(b::Builder, f, args, dotted::Bool)
    # What Julia's own functions are given has a type that is known, or the call is refused.
    f isa Function && is_read(Core.Typeof(f)) && !any(a -> is_active(b, a), args) || return nothing
    types = Type[atom_type(b, a) for a in args]
    callee, around = Tuple{Core.Typeof(f),(dotted ? map(entries_under_a_dot, types) : types)...}, code_around(b)
    look_inside!(b, standing -> why_it_writes(callee, around, standing), string(nameof(f)), args)
end
function look_inside!(b::Builder, r::Recipe, inputs)
    types, around = Type[atom_type(b, a) for a in inputs], code_around(b)
    look_inside!(b, standing -> why_it_writes(r, types, around, standing), string(only_name(r)), inputs)
end
