# The steps run backwards. The cotangent of a value says how much the result
# moves when the value does. A step hands the cotangent of its result on to its
# operands; what several steps hand to one value adds up.
#
# The cotangent of an array may be one number: every entry then has that
# cotangent, as after a sum. It becomes an array only where one is needed.

struct Sweep
    b::Builder
    whole::Dict{Symbol,Vector{Any}}
    # Cotangents of single entries, each with the entries' index.
    entries::Dict{Symbol,Vector{Tuple{Any,Vector{Any}}}}
end
Sweep(b::Builder) = Sweep(b, Dict{Symbol,Vector{Any}}(), Dict{Symbol,Vector{Tuple{Any,Vector{Any}}}}())

give!(w::Sweep, x, ::Nothing) = nothing
function give!(w::Sweep, x, c)
    is_active(w.b, x) && push!(get!(Vector{Any}, w.whole, x), c)
    nothing
end
give_entry!(w::Sweep, x, c, index::Vector{Any}) =
    (is_active(w.b, x) && push!(get!(Vector{Tuple{Any,Vector{Any}}}, w.entries, x), (c, index)); nothing)

# --- numbers and products, with what is known left out --------------------------------

# A cotangent is a number written in the source or a floating-point value, never a
# whole-number value: those wrap around when they get too large. `T` is the number
# type of the value the derivative belongs to.

is_one(x) = x isa Number && isone(x)
# A small whole number stays whole, as it takes on the type of what it meets.
literal(T::Type, x::Number) = (y = Float64(x); isinteger(y) && abs(y) < 2.0^31 ? Int(y) : T(y))
floating!(b::Builder, T::Type, x::Number) = literal(T, x)
floating!(b::Builder, T::Type, x) = eltype(atom_type(b, x)) <: Integer ? over_entries!(b, *, one(T), x) : x

function negative!(b::Builder, T::Type, c)
    c isa Number && return literal(T, -Float64(c))
    s = get(b.definitions, c, nothing)
    s isa Statement && s.f === (-) && length(s.args) == 1 ? only(s.args) : over_entries!(b, -, c)
end
times!(b::Builder, T::Type, c::Number, p::Number) = literal(T, Float64(c) * Float64(p))
function times!(b::Builder, T::Type, c, p)
    p = floating!(b, T, p)
    is_one(p) ? c : is_one(c) ? p :
        p isa Number && p == -1 ? negative!(b, T, c) : c isa Number && c == -1 ? negative!(b, T, p) :
        over_entries!(b, *, c, p)
end
plus!(b::Builder, T::Type, c::Number, p::Number) = literal(T, Float64(c) + Float64(p))
plus!(b::Builder, T::Type, c, p) = over_entries!(b, +, c, p)
over!(b::Builder, T::Type, c::Number, y::Number) = literal(T, T(c) / T(y))
over!(b::Builder, T::Type, c, y) = over_entries!(b, /, c, floating!(b, T, y))

# A function in an expression of the table: named there, a name of Base, or the
# function itself.
table_name(x::GlobalRef) = x
function table_name(x::Function)
    mod, name = parentmodule(x), nameof(x)
    isdefined(mod, name) && getglobal(mod, name) === x || refuse("the derivative `", x, "`, a function without a name")
    GlobalRef(mod, name)
end
table_name(x::Symbol) = GlobalRef(Base, x)
table_name(x) = refuse("the derivative `", x, "`")
named(ref::GlobalRef) = getglobal(ref.mod, ref.name)

"An expression over numbers, as the table of derivatives gives it, over entries."
partial!(b::Builder, T::Type, x) = floating!(b, T, x)
function partial!(b::Builder, T::Type, ex::Expr)
    ex.head === :let && return partial!(b, T, ex.args[2])
    ex.head === :block && return partial!(b, T, only(a for a in ex.args if !(a isa LineNumberNode)))
    ex.head === :if && return over_entries!(b, ifelse, (partial!(b, T, a) for a in ex.args)...)
    ex.head === :call || refuse("the derivative `", ex, "`")
    ref = table_name(ex.args[1])
    args = Any[partial!(b, T, a) for a in ex.args[2:end]]
    named(ref) === (/) ? over!(b, T, args...) : call!(b, named(ref), ref, args; dotted = true)
end

"The cotangent `c` times the derivative `p` of a value with entries of type `T`."
function scaled!(b::Builder, T::Type, c, p)
    p isa Number && iszero(p) && return nothing
    while Meta.isexpr(p, :let, 2)
        p = p.args[2]
    end
    if Meta.isexpr(p, :call)
        f = named(table_name(p.args[1]))
        f === inv && return over!(b, T, c, partial!(b, T, p.args[2]))
        f === (/) && is_one(p.args[2]) && return over!(b, T, c, partial!(b, T, p.args[3]))
        # Two numbers in a row are one: `-0.5 * (2 * x)`.
        f === (*) && length(p.args) == 3 && c isa Number && p.args[2] isa Number &&
            return scaled!(b, T, times!(b, T, c, p.args[2]), p.args[3])
    end
    times!(b, T, c, partial!(b, T, p))
end

"The cotangent `c` of the array `x` as an array."
function filled!(b::Builder, x, c)
    is_array(atom_type(b, x)) && is_number(atom_type(b, c)) || return c
    over_entries!(b, of_kind, x, c)
end

# What has reached `x`, or `nothing`.
function total!(w::Sweep, x::Symbol)
    b = w.b
    whole = get(w.whole, x, Any[])
    sum_ = isempty(whole) ? nothing : foldl((a, c) -> plus!(b, eltype(b.types[x]), a, c), whole)
    entries = get(w.entries, x, nothing)
    entries === nothing && return sum_
    # One new array of the kind of `x`, then each entry's part added to it, in
    # one expression.
    new = sum_ === nothing ? Expr(:., GlobalRef(Base, :zero), Expr(:tuple, x)) :
        Expr(:., GlobalRef(@__MODULE__, :of_kind), Expr(:tuple, x, sum_))
    for (c, index) in entries
        new = Expr(:call, GlobalRef(@__MODULE__, :add_at!), new, c, index...)
    end
    name = fresh!(b, string(x, "_bar"))
    b.types[name] = b.types[x]
    b.parent[name] = size_name(b, x)
    push!(b.steps, Written(name, new, true))
    name
end

"Run `steps` backwards. The cotangents of their results are in `w` already."
function backwards!(w::Sweep, steps)
    for s in Iterators.reverse(steps)
        if s isa Choice
            any(n -> haskey(w.whole, n) || haskey(w.entries, n), s.names) && hand_back!(w, s)
        elseif s isa Statement && s.name in w.b.active
            c = total!(w, s.name)
            c === nothing || hand_back!(w, s, c)
        end
    end
end

function hand_back!(w::Sweep, s::Statement, c)
    types = Type[atom_type(w.b, a) for a in s.args]
    s.dotted || all(T -> is_number(T) || T <: Type, types) ? entry_rule!(w, s, c) : array_rule!(w, s.f, s, c)
    nothing
end

# --- one entry at a time ----------------------------------------------------------------

function entry_rule!(w::Sweep, s::Statement, c)
    b = w.b
    T = eltype(b.types[s.name])
    if s.f === ifelse
        condition, x, y = s.args
        c isa Number && (c = T(c))
        nought = c isa Number ? zero(c) : over_entries!(b, zero, c)
        is_active(b, x) && hand_entries!(w, s, x, over_entries!(b, ifelse, condition, c, nought))
        is_active(b, y) && hand_entries!(w, s, y, over_entries!(b, ifelse, condition, nought, c))
        return
    end
    # `Float64(x)` and its kind keep the value.
    s.f isa Type && s.f <: AbstractFloat && return hand_entries!(w, s, only(s.args), c)
    partials = scalar_partials(s.f, s.name, s.args)
    partials === nothing && refuse("no derivative is known for ", show_call(s.ref, s.dotted))
    for (x, p) in zip(s.args, partials)
        is_active(b, x) || continue
        p === nothing && refuse(show_call(s.ref, s.dotted), " has no derivative in `", x, "`")
        hand_entries!(w, s, x, scaled!(b, T, c, p))
    end
end

# A number that an elementwise step read for every entry collects all of them.
hand_entries!(w::Sweep, s::Statement, x, ::Nothing) = nothing
function hand_entries!(w::Sweep, s::Statement, x, c)
    b = w.b
    if is_number(atom_type(b, x)) && is_array(b.types[s.name])
        c = is_array(atom_type(b, c)) ? write!(b, sum, c) :
            times!(b, eltype(b.types[x]), c, write!(b, length, size_name(b, s.name)))
    end
    give!(w, x, c)
end

# --- calls that take whole arrays ----------------------------------------------------------

array_rule!(w::Sweep, f, s::Statement, c) = refuse("no reverse is written for ", show_call(s.ref, false),
    " of ", join((atom_type(w.b, a) for a in s.args), ", "))

array_rule!(w::Sweep, ::typeof(sum), s::Statement, c) =
    length(s.args) == 1 ? give!(w, s.args[1], c) : refuse("`sum` over some axes")
array_rule!(w::Sweep, ::Union{typeof(copy),typeof(identity),typeof(collect)}, s::Statement, c) = give!(w, s.args[1], c)
array_rule!(w::Sweep, ::typeof(convert), s::Statement, c) = give!(w, s.args[2], c)
array_rule!(w::Sweep, ::typeof(with_one_size), s::Statement, c) = give!(w, s.args[1], c)

function array_rule!(w::Sweep, ::typeof(dot), s::Statement, c)
    x, y = s.args
    all(a -> atom_type(w.b, a) <: AbstractVector, s.args) || refuse("`dot` of anything but two vectors")
    T = w.b.types[s.name]
    x === y && return give!(w, x, times!(w.b, T, times!(w.b, T, c, 2), x))
    is_active(w.b, x) && give!(w, x, times!(w.b, T, c, y))
    is_active(w.b, y) && give!(w, y, times!(w.b, T, c, x))
end

function array_rule!(w::Sweep, ::typeof(*), s::Statement, c)
    b = w.b
    A, x = s.args
    atom_type(b, A) <: AbstractMatrix && atom_type(b, x) <: AbstractVecOrMat ||
        return invoke(array_rule!, Tuple{Sweep,Any,Statement,Any}, w, *, s, c)
    c = filled!(b, s.name, c)
    is_active(b, x) && give!(w, x, atom_type(b, x) <: AbstractVector ?
        write!(b, transposed_times, A, c) : write!(b, *, write!(b, transpose, A), c))
    is_active(b, A) && give!(w, A, atom_type(b, x) <: AbstractVector ?
        over_entries!(b, *, c, write!(b, transpose, x)) : write!(b, *, c, write!(b, transpose, x)))
end

function array_rule!(w::Sweep, ::Union{typeof(adjoint),typeof(transpose)}, s::Statement, c)
    atom_type(w.b, s.args[1]) <: AbstractMatrix || refuse("a row vector outside a product with a vector")
    give!(w, s.args[1], is_number(atom_type(w.b, c)) ? c : write!(w.b, transpose, c))
end

function array_rule!(w::Sweep, ::Union{typeof(getindex),typeof(view)}, s::Statement, c)
    b = w.b
    x, index = s.args[1], s.args[2:end]
    is_active(b, x) || refuse("an array written as `T[…]`")
    types = Type[atom_type(b, i) for i in index]
    single = T -> T <: Integer && T !== Bool
    if types == [Colon]
        atom_type(b, x) <: AbstractVector || refuse("`x[:]` of a matrix")
        give!(w, x, c)
    elseif length(types) == ndims(atom_type(b, x)) <= 2 && all(single, types) ||
            length(types) == 1 && atom_type(b, x) <: AbstractVector &&
            types[1] <: AbstractVector{<:Integer} && eltype(types[1]) !== Bool
        give_entry!(w, x, c, index)
    else
        refuse("a read of ", atom_type(b, x), " at ", join(types, ", "))
    end
end

function array_rule!(w::Sweep, ::typeof(Base.vect), s::Statement, c)
    for (k, x) in enumerate(s.args)
        is_active(w.b, x) && give!(w, x, is_number(atom_type(w.b, c)) ? c : write!(w.b, getindex, c, k))
    end
end

# --- branches ---------------------------------------------------------------------------------

# The branch taken on the way forward is taken on the way back: it runs again and
# then backwards, and gives the cotangents of what it read from outside.
function hand_back!(w::Sweep, s::Choice)
    b = w.b
    c = total!(w, only(s.names))
    arms = map((s.yes, s.no)) do block
        inside = nested(b)
        append!(inside.steps, block.steps)
        arm = Sweep(inside)
        result = only(block.results)
        give!(arm, result, c)
        backwards!(arm, block.steps)
        made = Set{Symbol}(n for step in block.steps for n in results_of(step))
        arm, made
    end
    reached = sort!(unique(Symbol[x for (arm, made) in arms for d in (arm.whole, arm.entries)
                                  for x in keys(d) if !(x in made)]))
    isempty(reached) && return
    blocks = map(arms, (s.yes, s.no)) do (arm, _), block
        Block(arm.b.steps, Any[sized!(arm.b, of_type!(arm.b, x, total!(arm, x)), block.sizes) for x in reached])
    end
    names = Symbol[fresh!(b, string(x, "_bar")) for x in reached]
    for (x, n) in zip(reached, names)
        b.types[n] = b.types[x]
        is_array(b.types[x]) && (b.parent[n] = size_name(b, x))
    end
    push!(b.steps, Choice(names, s.condition, blocks...))
    foreach((x, n) -> give!(w, x, n), reached, names)
end

"The cotangent `c` of `x` with the type and the size of `x`."
of_type!(b::Builder, x::Symbol, ::Nothing) = over_entries!(b, zero, x)
of_type!(b::Builder, x::Symbol, c) = atom_type(b, c) == b.types[x] ? c : over_entries!(b, of_kind, x, c)
