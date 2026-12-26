# Several values as one: a tuple or a named tuple. Its parts stay steps of their
# own, so that a gradient flows through each. Only where a call needs the tuple
# itself is one built.

struct Parts
    atoms::Vector{Any}
    # The names of a named tuple's parts, else nothing.
    names::Union{Nothing,Vector{Symbol}}
end
Parts(atoms) = Parts(atoms, nothing)
# The names of the two parts of a `Pair`. It is told from a named tuple by this very array.
const PAIR = [:first, :second]
"The tuple `p` with other values for its parts."
like(p::Parts, atoms) = Parts(atoms, p.names)

atom_type(b::Builder, p::Parts) = type_of_parts(p, Any[atom_type(b, a) for a in p.atoms])
function type_of_parts(p::Parts, types)
    T = Tuple{types...}
    p.names === nothing ? T : p.names === PAIR ? Pair{fieldtypes(T)...} : NamedTuple{Tuple(p.names),T}
end
is_active(b::Builder, p::Parts) = any(a -> is_active(b, a), p.atoms)

# The values a tuple holds, those of a tuple inside it included, in one list, and back.
leaves(a) = Any[a]
leaves(p::Parts) = reduce(vcat, map(leaves, p.atoms); init = Any[])
"What `a` is, with its leaves taken from the front of the list `new`."
relieved!(new::Vector{Any}, a) = popfirst!(new)
relieved!(new::Vector{Any}, p::Parts) = like(p, Any[relieved!(new, a) for a in p.atoms])
with_leaves(a, new) = relieved!(collect(Any, new), a)
same_parts(a, b) = !(a isa Parts) && !(b isa Parts)
same_parts(a::Parts, b::Parts) = a.names == b.names && (a.names === PAIR) == (b.names === PAIR) && length(a.atoms) == length(b.atoms) && all(splat(same_parts), zip(a.atoms, b.atoms))
"A name for each leaf of `a`, from the name of the whole."
leaf_names(base, a) = Any[base]
leaf_names(base, p::Parts) = reduce(vcat, map(leaf_names, part_names(base, p), p.atoms); init = Any[])
# The same from the names that a statement assigns, which can be fewer than the parts or more.
leaf_names(bases::Vector, a) = length(bases) == 1 ? leaf_names(only(bases), a) : Any[join(bases, "_")]
leaf_names(bases::Vector, p::Parts) = length(bases) == 1 ? leaf_names(only(bases), p) :
    reduce(vcat, (leaf_names(get(bases, k, :unread), a) for (k, a) in enumerate(p.atoms)); init = Any[])

"A name for each part of `p`, from the name of the whole."
part_names(base, p::Parts) = [string(base, "_", p.names === nothing ? k : p.names[k]) for k in eachindex(p.atoms)]

function part(p::Parts, k::Integer)
    1 <= k <= length(p.atoms) || refuse("part ", k, " of a tuple of ", length(p.atoms))
    p.atoms[k]
end
function part(p::Parts, name::Symbol)
    k = p.names === nothing ? nothing : findfirst(==(name), p.names)
    k === nothing ? refuse("part `", name, "` of a tuple without it") : p.atoms[k]
end

"The tuple itself, for a call that takes it whole."
whole!(b::Builder, a) = a
function whole!(b::Builder, p::Parts)
    is_active(b, p) && refuse("a tuple that the gradient flows through is handed on whole")
    any(a -> a isa Each, leaves(p)) && refuse("a tuple with a value of its own for each cell of a plate, handed on whole")
    parts = Any[whole!(b, a) for a in p.atoms]
    p.names === nothing && return write!(b, tuple, parts...; base = :parts)
    p.names === PAIR && return write!(b, Pair, parts...; base = :parts)
    call!(b, record_of(Tuple(p.names)), Record(p.names), parts; base = :parts)
end

"What a function gives for a tuple whose parts are known, or `nothing` where it takes the tuple itself."
function of_parts!(b::Builder, f, args)
    p = first(args)
    p isa Parts && !runs_an_own_call(b, f, args) || return nothing
    n = length(p.atoms)
    # `first(p, 2)` is an array of two parts.
    if length(args) == 1
        f === length && return n
        f === first && n > 0 && return part(p, 1)
        f === last && n > 0 && return part(p, n)
        f === values && return p.names === PAIR ? p : Parts(p.atoms)
    end
    f === getindex && length(args) == 2 && args[2] isa Int && return part(p, args[2])
    (f === getproperty || f === getindex && p.names !== PAIR) && length(args) == 2 && args[2] isa QuoteNode && return part(p, args[2].value)
    f === sum && length(args) == 1 && n > 0 && all(a -> is_number(atom_type(b, a)), p.atoms) || return nothing
    refuse_an_own_fold(b, sum, typeof(identity), p)
    refuse_an_own_way(b, sum, typeof(identity), Any[atom_type(b, p)])
    foldl((x, y) -> write!(b, +, x, y), p.atoms[2:end]; init = first_added!(b, p.atoms[1]))
end

"The first term `a` as Julia's `sum` adds the next to it: an `Int` for an `Int8` or a `Bool`."
function first_added!(b::Builder, a)
    T = atom_type(b, a)
    S = Core.Compiler.return_type(Tuple{typeof(Base.reduce_first),typeof(Base.add_sum),T})
    S === T ? a : isconcretetype(S) ? write!(b, convert, type_name(S), a) : refuse("a `sum` that starts with a ", T)
end

"A tuple as written: `(a, b)`, `(; a, b = 1, p.c)` or `(a = 1, b = 2)`."
function parts!(b::Builder, s::Scope, args)
    after_semicolon = length(args) == 1 && Meta.isexpr(args[1], :parameters)
    given = after_semicolon ? args[1].args : args
    any(a -> Meta.isexpr(a, :parameters), given) && refuse("a named tuple with `;` after its first part")
    any(a -> Meta.isexpr(a, :...), given) && refuse("a splat in a tuple")
    is_pair(a) = Meta.isexpr(a, (:(=), :kw), 2)
    after_semicolon || any(is_pair, given) || return Parts(Any[lower!(b, s, a) for a in given])
    named = map(given) do a
        is_pair(a) && a.args[1] isa Symbol ? (a.args[1], a.args[2]) :
            after_semicolon && a isa Symbol ? (a, a) :
            after_semicolon && Meta.isexpr(a, :., 2) && a.args[2] isa QuoteNode ? (a.args[2].value, a) :
            refuse("the part `", a, "` of a named tuple")
    end
    allunique(first.(named)) || refuse("a named tuple with one name twice")
    Parts(Any[lower!(b, s, x) for (_, x) in named], Symbol[name for (name, _) in named])
end

"What an assignment sets: the names on its left, without their types."
targets(x) = Any[x]
targets(x::Expr) = x.head === :tuple ? reduce(vcat, map(targets, x.args); init = Any[]) :
    x.head === :parameters ? collect(Any, x.args) : Any[x]

"`a, b = value` by position, and `(; a, b) = value` by name."
function assign_parts!(b::Builder, s::Scope, left, value)
    by_name = length(left) == 1 && Meta.isexpr(left[1], :parameters)
    left = by_name ? left[1].args : left
    T = atom_type(b, value)
    by_name || value isa Parts || T <: Union{Tuple,NamedTuple,Array} || refuse("a ", T, " assigned to several names")
    set = map(enumerate(left)) do (k, target)
        name = Meta.isexpr(target, :(::), 2) ? target.args[1] : target
        name isa Symbol || refuse("the assignment to `", target, "`")
        x = value isa Parts ? part(value, by_name ? name : k) :
            by_name ? write!(b, getproperty, value, QuoteNode(name)) : write!(b, getindex, value, k)
        (name, as_declared!(b, s, target, x))
    end
    # All parts are read before any name is set: `a, b = b, a`.
    foreach(((name, x),) -> s.names[name] = x, set)
    value
end

# --- types of names ---------------------------------------------------------------------------

# `x::T = a` and `local x::T` give `x` a type in the whole scope it belongs to: Julia converts
# what any assignment there sets, also one that stands before the declaration or in another arm.

"The names that `x` sets in its own scope, without those it sets only in a loop or a `let` in it."
set_here!(names, x) = names
function set_here!(names, x::Expr)
    x.head in OWN_SCOPES && return names
    x.head === :local && foreach(a -> union!(names, names_bound(a)), x.args)
    (x.head === :(=) || updates(x.head) !== nothing) && union!(names, names_bound(x.args[1]))
    # `(a = 1, b = 2)` names two entries and sets no name.
    foreach(a -> set_here!(names, x.head === :tuple && Meta.isexpr(a, :(=), 2) ? a.args[2] : a), x.args)
    names
end
const OWN_SCOPES = (:let, :for, :while, :->, :function, :quote, :generator, :comprehension, :typed_comprehension)

"The types that `body` declares for the names of its scope: those it sets there, and `known`."
declared_types(body, known) = declared_types!(Dict{Symbol,Any}(), body, set_here!(Set{Symbol}(known), body))
declared_types!(types, x, names) = types
function declared_types!(types, x::Expr, names)
    if x.head === :let || x.head === :for
        # A name of its own is another variable.
        names = setdiff(names, own_names(x))
        foreach(a -> declared_types!(types, a, names), x.args)
    elseif !(x.head in OWN_SCOPES)
        for target in (x.head === :(=) ? targets(x.args[1]) : x.head === :local ? x.args : ())
            Meta.isexpr(target, :(::), 2) && target.args[1] in names && (types[target.args[1]] = target.args[2])
        end
        foreach(a -> declared_types!(types, a, names), x.args)
    end
    types
end
"The names that a `let` or a loop has for itself: those in its head, and those its body calls `local`."
function own_names(x::Expr)
    own = local_names!(Set{Symbol}(), x.args[2])
    for head in (Meta.isexpr(x.args[1], :block) ? x.args[1].args : Any[x.args[1]])
        x.head === :for && Meta.isexpr(head, :(=), 2) ? variables!(own, head.args[1]) : union!(own, names_bound(head))
    end
    own
end

"In the scope of a `let` or a loop with the names `own`: the types its `body` declares, and none that `own` had outside."
function declare_own!(inside::Scope, own, body)
    foreach(name -> delete!(inside.declared, name), own)
    merge!(inside.declared, declared_types(body, own))
end

"What `target`, a name with or without a type, holds once `value` is assigned to it."
function as_declared!(b::Builder, s::Scope, target, value)
    name = bound_name(target)
    haskey(s.declared, name) && return converted!(b, value, lower!(b, s, s.declared[name]))
    Meta.isexpr(target, :(::)) && refuse("the type declared in `", target, "`: here it is not known which assignments it holds for")
    value
end

"An index with `end` for a tuple of `n` parts."
with_end(x, n::Int) = x === :end ? n : !(x isa Expr) ? x :
    x.head === :ref ? Expr(:ref, with_end(x.args[1], n), x.args[2:end]...) : Expr(x.head, (with_end(a, n) for a in x.args)...)

# A tuple as the tuple type `T`, one part at a time.
function with_type!(b::Builder, p::Parts, T::Type)
    T <: Union{Tuple,NamedTuple} && fieldcount(T) == length(p.atoms) && (T <: Tuple ? p.names === nothing :
        p.names !== nothing && p.names !== PAIR && fieldnames(T) == Tuple(p.names)) || refuse("a ", atom_type(b, p), " as a ", T)
    like(p, Any[with_type!(b, a, fieldtype(T, k)) for (k, a) in enumerate(p.atoms)])
end
with_type!(b::Builder, a, T::Type) = (has_another_type(b, a) ? is_as_declared(b, a, T) : atom_type(b, a) === T) ? a : is_a_copy(b, a, T) ? copied!(b, a) :
    (before = length(b.steps); type = is_number(T) ? GlobalRef(parentmodule(T), nameof(T)) : bound!(b, :declared_type, T);
        note_julias_type!(b, convert, Any[type, a], false, write!(b, convert, type, a), before))
"""
Whether Julia leaves `a`, which has another type there, as it is where it is declared to be a `T`. What is no `T` it converts, and that is a
value of its own, with the type `T`.
"""
function is_as_declared(b::Builder, a, T::Type)
    J = julias_type(b, a)
    J <: T && return true
    # Of one arm it can be the array itself, into which a later write shows, and of the other a new one.
    any(X -> X <: T, Base.uniontypes(J)) && refuse("a value that is a ", J, " in Julia as a ", T, ", which it may be already")
    a isa Parts || ask_as_julia_runs(b, convert, Any[Type{T}], Any[a])
    false
end
