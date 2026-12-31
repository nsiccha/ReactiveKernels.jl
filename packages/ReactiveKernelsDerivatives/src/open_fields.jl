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
types stand there, or `nothing`. After a yes it is not asked again for the same types.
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
    standing = unique!(Any[T for T in types if T !== NothingThere])
    why = x.ask(standing)::Union{Nothing,String}
    if why !== nothing
        others = filter(T -> !by_convention(home_of(T)), standing)
        refuse("`", x.call, "`", why, ". It reads a field without a full type, where this call has ", join(map(a_type, isempty(others) ? standing : others), " or "),
            isempty(others) ? "" : ". Put an array or a number of Julia's there, or declare the field with its full type and call `gradient_kernel` again, which then reads that type's methods")
    end
    # Two calls at once can lose one of the two. It is asked again then.
    @atomic :release x.taken = Taken(types, @atomic :acquire x.taken)
    nothing
end

"""
The check of what stands in the open places of the operands `args`, or `nothing` where all types are
known. `ask(standing)` is `why_it_writes` for that call. It stands also where no method that would
write is there yet: a package that is loaded later can bring one with its type.
"""
function look_inside!(b::Builder, ask, call, args)
    atoms, ways = open_places(b, args)
    isempty(ways) && return nothing
    looks = bound!(b, :types_that_stand_there, LooksInside(ways, ask, call))
    name = fresh!(b, :check)
    b.types[name] = Nothing
    push!(b.steps, Written(name, Expr(:call, looks, atoms...), false))
    name
end
# The operands with an open place in them, and the ways to these. Of a tuple each part is one.
function open_places(b::Builder, args, atoms = Any[], ways = Vector{Int}[])
    b.forward || return atoms, ways
    for a in args
        a isa Parts && open_places(b, a.atoms, atoms, ways)
        a isa Union{Parts,Each,Column,Law,LawMethod} && continue
        found = ways_to_open(atom_type(b, a))
        isempty(found) || push!(atoms, a)
        foreach(way -> push!(ways, [length(atoms); way]), found)
    end
    atoms, ways
end
has_no_type(a) = a isa LawMethod || a isa Parts && any(has_no_type, a.atoms)
# Such a call stays one where no gradient flows through it. It may still get what moves, as a condition does.
function look_inside!(b::Builder, f, args, dotted::Bool)
    (isempty(last(open_places(b, args))) || any(has_no_type, args)) && return nothing
    types = Type[atom_type(b, a) for a in args]
    dotted && (types = Type[map(entries_under_a_dot, types)...])
    # What Julia's own functions are given has a type that is known, or the call is refused.
    is_read(f isa Type ? f : Core.Typeof(f)) || runs_an_own_method(b, f, types) || return nothing
    callee, around = Tuple{Core.Typeof(f),types...}, code_around(b)
    look_inside!(b, standing -> why_it_writes(callee, around, standing), string(f isa Function ? nameof(f) : f), args)
end
function look_inside!(b::Builder, r::Recipe, inputs)
    isempty(last(open_places(b, inputs))) && return nothing
    types, around = Type[atom_type(b, a) for a in inputs], code_around(b)
    look_inside!(b, standing -> why_it_writes(r, types, around, standing), string(only_name(r)), inputs)
end
