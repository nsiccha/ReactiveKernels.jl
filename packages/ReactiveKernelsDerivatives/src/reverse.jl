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
    # What it knows of the statement with loops it stands in (`loops_reverse.jl`).
    inside::Any
end
Sweep(b::Builder, inside = nothing) =
    Sweep(b, Dict{Symbol,Vector{Any}}(), Dict{Symbol,Vector{Tuple{Any,Vector{Any}}}}(), inside)

give!(w::Sweep, x, ::Nothing) = nothing
function give!(w::Sweep, x, c)
    column = is_active(w.b, x) ? column_of(w.b, x) : nothing
    column === nothing || return give_entry!(w, column[1], c, column_index(w.b, x, column[2]))
    is_active(w.b, x) && w.inside !== nothing && x in w.inside.shadows.written && return give_written!(w, x, c)
    is_active(w.b, x) && push!(get!(Vector{Any}, w.whole, x), c)
    nothing
end
function give_entry!(w::Sweep, x, c, index::Vector{Any})
    is_active(w.b, x) || return
    w.inside !== nothing && is_update(c) && return update_now!(w, x, c, index)
    # Entries of a vector that a loop carries are entries of the matrix that all of them are in. A factorization has no axes.
    T = atom_type(w.b, x)
    column = is_array(T) && length(index) == ndims(T) ? column_of(w.b, x) : nothing
    column === nothing || return give_entry!(w, column[1], c, Any[index..., column[2]])
    is_array(T) && refuse_own_entries(w.b, is_structured(T) ? total_type(T) : Array{eltype(T),ndims(T)}, FOR_SLOPES)
    if is_shadowed(w, x)
        one = all(i -> atom_type(w.b, i) <: Integer, index)
        push!(w.b.steps, one ? Store(shadow!(w, x), c, index, true) : StoreAll(shadow!(w, x), c, index))
        return
    end
    push!(get!(Vector{Tuple{Any,Vector{Any}}}, w.entries, x), (c, index))
    nothing
end

# --- numbers and products, with what is known left out --------------------------------

# A cotangent is a number written in the source or a floating-point value, never a
# whole-number value: those wrap around when they get too large. `T` is the number
# type of the value the derivative belongs to.

is_one(x) = x isa Number && isone(x)
# A small whole number stays whole, as it takes on the type of what it meets.
literal(T::Type, x::Number) = (y = Float64(x); isinteger(y) && abs(y) < 2.0^31 ? Int(y) : T(y))
floating!(b::Builder, T::Type, x::Number) = literal(T, x)
floating!(b::Builder, T::Type, x) = eltype(atom_type(b, x)) <: Integer ? over_entries!(b, *, one(T), x) : x

# The step of the reverse that made `x`, one entry at a time, or `nothing`.
function made_by(b::Builder, x)
    s = x isa Symbol && !(x in b.own) ? get(b.definitions, x, nothing) : nothing
    s isa Statement && (s.dotted || is_number(b.types[x])) ? s : nothing
end
# A minus sign goes to the outside, where it meets others and is part of one sum.
function unsigned(b::Builder, x)
    s = made_by(b, x)
    s !== nothing && s.f === (-) && length(s.args) == 1 ? (true, only(s.args)) : (false, x)
end
function negative!(b::Builder, T::Type, c)
    c isa Number && return literal(T, -Float64(c))
    minus, x = unsigned(b, c)
    minus ? x : over_entries!(b, -, c)
end
# Two values with fewer bits than the derivative, such as data of 32 bits beside a
# parameter of 64, would be multiplied or added up in the fewer bits, and what is larger
# than those hold would be infinite. `x` gets the bits of `T` before it meets `y`.
function with_bits!(b::Builder, T::Type, x, y = x)
    S = promote_type(eltype(atom_type(b, x)), eltype(atom_type(b, y)))
    S <: AbstractFloat && S !== T && promote_type(S, T) === T || return x
    x isa Number ? T(x) : over_entries!(b, *, one(T), x)
end
times!(b::Builder, T::Type, c::Number, p::Number) = literal(T, Float64(c) * Float64(p))
function times!(b::Builder, T::Type, c, p)
    p = floating!(b, T, p)
    is_one(p) && return c
    is_one(c) && return p
    p isa Number && p == -1 && return negative!(b, T, c)
    c isa Number && c == -1 && return negative!(b, T, p)
    (minus, c), (other, p) = unsigned(b, c), unsigned(b, p)
    c, count = entries_behind(b, c, p)
    product = undone(b, T, c, p)
    product === nothing && (product = over_entries!(b, *, with_bits!(b, T, c, p), p))
    count === nothing || (product = counted!(b, T, product, count))
    minus == other ? product : negative!(b, T, product)
end
# `(x / y) * y` is `x`, also where `y` is 0 or infinite and the product is `NaN`.
# Where the value of the density is `NaN` too, its derivative can then be finite.
function undone(b::Builder, T::Type, c, p)
    x = without(b, T, c, p)
    x === nothing ? without(b, T, p, c) : x
end
# Whether `s` is `x * y` or `x / y`, entry by entry. The number `x' * y` has no factor `y`.
by_entries(b::Builder, s) = s isa Statement && is_one_of(s.f, (*, /)) && length(s.args) == 2 &&
    (s.dotted || all(a -> is_number(atom_type(b, a)), s.args))
# `x * y` where `x` is a quotient by `y`, or a product or a quotient of one: `((c / y) * z) * y`
# is `c * z`. `nothing` where it is none.
function without(b::Builder, T::Type, x, y)
    s = made_by(b, x)
    by_entries(b, s) || return nothing
    one, two = s.args
    is_y(a) = same_atom(a, y)
    if s.f === (/)
        is_y(two) && return floating!(b, T, one)
        # `one / (z * y)`, a product of the density: what is left is `one / z`.
        product = two isa Symbol ? get(b.definitions, two, nothing) : nothing
        if by_entries(b, product) && product.f === (*)
            k = findfirst(is_y, product.args)
            k === nothing || return over!(b, T, one, product.args[3-k])
        end
    end
    rest = without(b, T, one, y)
    rest === nothing || return s.f === (/) ? over!(b, T, rest, two) : times!(b, T, rest, two)
    s.f === (*) || return nothing
    rest = without(b, T, two, y)
    rest === nothing ? nothing : times!(b, T, one, rest)
end
same_atom(x, y) = x isa Number && y isa Number ? x == y : x === y
# A slope as the reverse writes it, `near`, and `far`, which equals it but for rounding, where `near` is 0
# or not finite because a number on the way to it left the range. Any other `near` stays as it is: a sum
# of slopes that nearly cancel depends on how each of them is rounded.
@inline unless_lost(near, far) = ifelse(isfinite(near) & (near != 0), near, far)
# A step on the way to `near`. Below the smallest normal number it has lost digits, and 0 in its place
# lets `unless_lost` take `far`.
@inline unless_tiny(x) = ifelse(abs(x) < floatmin(x), zero(x), x)
is_arithmetic(::Union{typeof(unless_lost),typeof(unless_tiny)}) = true
function where_lost!(b::Builder, T::Type, near, far)
    near isa Symbol && far !== nothing || return near
    s, other = made_by(b, near), made_by(b, far)
    if s !== nothing && s.f === unless_empty
        far = other !== nothing && other.f === unless_empty ? first(other.args) : far
        return counted!(b, T, where_lost!(b, T, first(s.args), far), s.args[2])
    end
    # One choice is enough: between what the reverse writes and what has lost the least.
    one, two = both_ways(b, near), both_ways(b, far)
    one === nothing || (near = first(one))
    two === nothing || (far = last(two))
    (minus, near), (opposite, far) = unsigned(b, near), unsigned(b, far)
    kind = eltype(atom_type(b, near))
    far isa Number ? (far = kind(far)) : eltype(atom_type(b, far)) === kind || return minus ? negative!(b, T, near) : near
    minus == opposite || (far = negative!(b, T, far))
    slope = over_entries!(b, unless_lost, near, far)
    minus ? negative!(b, T, slope) : slope
end
# `(near, far)` of a slope that `where_lost!` wrote. The next step of the reverse goes on with both, as
# a factor of its own can cancel in either, and chooses again.
function both_ways(b::Builder, c)
    minus, x = unsigned(b, c)
    s = made_by(b, x)
    s !== nothing && s.f === unless_lost || return nothing
    Tuple(minus ? negative!(b, eltype(atom_type(b, a)), a) : a for a in s.args)
end
# The cotangent `c` of `w / y` times its slope `1 / y` in `w`. Where `c` is `n / (w / y)`, as
# from `log(w / y)`, this is `n / w`, also if `w / y` is 0 or infinite.
function over_the_divisor!(b::Builder, T::Type, c, y)
    minus, x = unsigned(b, c)
    s = made_by(b, x)
    quotient = by_entries(b, s) && s.f === (/) && s.args[2] isa Symbol ? get(b.definitions, s.args[2], nothing) : nothing
    by_entries(b, quotient) && quotient.f === (/) && same_atom(quotient.args[2], y) || return over!(b, T, c, y)
    step = over_entries!(b, unless_tiny, over!(b, T, s.args[1], over_entries!(b, unless_tiny, s.args[2])))
    slope = where_lost!(b, T, over!(b, T, step, y), over!(b, T, s.args[1], quotient.args[1]))
    minus ? negative!(b, T, slope) : slope
end
# `ifelse.(condition, x, y)` of the reverse with a side that is the number 0, as
# `(condition, x, y)`. What it is multiplied by goes to the other side alone: a
# derivative that is infinite where it is not chosen does not make `0 * Inf`.
function selected(b::Builder, c)
    s = made_by(b, c)
    s !== nothing && s.f === ifelse && any(is_zero, s.args[2:3]) ? Tuple(s.args) : nothing
end
is_zero(x) = x isa Number && iszero(x)
function select!(b::Builder, T::Type, condition, x, y)
    # Both sides have one type. The 0 beside a name has that of the name's entries.
    x isa Number && (x = number_type(b, T, y)(x))
    y isa Number && (y = number_type(b, T, x)(y))
    x isa Number && y isa Number && x === y ? x : over_entries!(b, ifelse, condition, x, y)
end
number_type(b::Builder, T::Type, x) = x isa Symbol && eltype(b.types[x]) <: AbstractFloat ? eltype(b.types[x]) : T

plus!(b::Builder, T::Type, c::Number, p::Number) = literal(T, Float64(c) + Float64(p))
function plus!(b::Builder, T::Type, c, p)
    # The two sides of one `ifelse` meet again.
    one, two = selected(b, c), selected(b, p)
    if one !== nothing && two !== nothing && one[1] === two[1]
        alike(x, y) = number_type(b, T, x) === number_type(b, T, y)
        is_zero(one[3]) && is_zero(two[2]) && alike(one[2], two[3]) && return select!(b, T, one[1], one[2], two[3])
        is_zero(one[2]) && is_zero(two[3]) && alike(two[2], one[3]) && return select!(b, T, one[1], two[2], one[3])
    end
    (minus, x), (other, y) = unsigned(b, c), unsigned(b, p)
    x = with_bits!(b, T, x, y)
    other ? (minus ? negative!(b, T, over_entries!(b, +, x, y)) : over_entries!(b, -, x, y)) :
        minus ? over_entries!(b, -, y, x) : over_entries!(b, +, x, y)
end
over!(b::Builder, T::Type, c::Number, y::Number) = literal(T, T(c) / T(y))
function over!(b::Builder, T::Type, c, y)
    minus, x = unsigned(b, c)
    x, count = entries_behind(b, x, y)
    y = floating!(b, T, y)
    quotient = call!(b, /, ByReciprocal(), Any[with_bits!(b, T, x, y), y]; dotted = true)
    count === nothing || (quotient = counted!(b, T, quotient, count))
    minus ? negative!(b, T, quotient) : quotient
end

"The sum of the array `c`. Signs and numbers move out of it, and a product needs no array."
function summed!(b::Builder, T::Type, c)
    s = made_by(b, c)
    s === nothing && return write!(b, sum, with_bits!(b, T, c))
    s.f === (-) && length(s.args) == 1 && return negative!(b, T, summed!(b, T, only(s.args)))
    s.f === (/) && is_number(atom_type(b, s.args[2])) && return over!(b, T, summed!(b, T, s.args[1]), s.args[2])
    s.f === (*) && length(s.args) == 2 && return summed_product!(b, T, s.args...)
    write!(b, sum, with_bits!(b, T, c))
end
function summed_product!(b::Builder, T::Type, x, y)
    # A number stays with whole numbers, which it makes floating-point ones: a sum
    # of whole numbers can wrap around.
    leaves(n, rest) = is_number(atom_type(b, n)) && !(eltype(atom_type(b, rest)) <: Integer)
    leaves(x, y) && return times!(b, T, summed!(b, T, y), x)
    leaves(y, x) && return times!(b, T, summed!(b, T, x), y)
    for (a, other) in ((x, y), (y, x))
        s = made_by(b, a)
        s === nothing && continue
        s.f === (-) && length(s.args) == 1 && return negative!(b, T, summed_product!(b, T, only(s.args), other))
        s.f === (/) && is_number(atom_type(b, s.args[2])) &&
            return over!(b, T, summed_product!(b, T, s.args[1], other), s.args[2])
        s.f === (*) && length(s.args) == 2 || continue
        for (n, rest) in (s.args, reverse(s.args))
            leaves(n, rest) && return times!(b, T, summed_product!(b, T, rest, other), n)
        end
    end
    # The density often has the sum of the squares already.
    squares = x === y ? something(found(b, abs2, Any[x], true), found(b, ^, Any[x, 2], true), Some(nothing)) : nothing
    squares === nothing || is_a_square(b, x) || (squares = nothing)
    total = squares === nothing ? nothing : found(b, sum, Any[squares], false)
    # The density's own sum may have fewer bits than the derivative.
    total !== nothing && b.types[total] === T && return total
    types = Any[atom_type(b, x), atom_type(b, y)]
    all(S -> S <: AbstractVector{T}, types) && !runs_an_own_method(b, dot, types) ? write!(b, dot, x, y) : write!(b, sum, over_entries!(b, *, with_bits!(b, T, x, y), y))
end

"""
The derivatives of one call as the table gives them: `call` is the call for a
message, and `names` holds what the names in the table's expressions stand for.
The operands get names of their own there, as an expression can set a name, such
as `z`, that an operand of the kernel has too.
"""
struct Rule
    call::String
    names::Dict{Symbol,Any}
    # The step's own value among `names`, if the step is `x / y` or `inv(y)`.
    quotient::Union{Nothing,Symbol}
    Rule(call::String, names::Dict{Symbol,Any}, quotient::Union{Nothing,Symbol}) = new(call, names, quotient)
end
unknown(rule::Rule, x) = refuse("the derivative of ", rule.call, ", as it is written with `", x, "`")

function rule_of(s::Statement)
    names = Dict{Symbol,Any}()
    stand_in(x) = x
    stand_in(x::Symbol) = (name = Symbol("#", length(names) + 1); names[name] = x; name)
    result = stand_in(s.name)
    Rule(show_call(s.ref, s.dotted), names, is_one_of(s.f, (/, inv)) ? result : nothing), scalar_partials(s.f, result, Any[stand_in(a) for a in s.args])
end

# A function in an expression of the table: named there, a name of Base, or the
# function itself.
function table_name(rule::Rule, x::Function)
    mod, name = parentmodule(x), nameof(x)
    isdefined(mod, name) && getglobal(mod, name) === x || unknown(rule, x)
    table_name(rule, GlobalRef(mod, name))
end
# `logistic` branches, which keeps a loop from running several entries at a time.
table_name(::Rule, x::GlobalRef) = named(x) === logistic ? GlobalRef(@__MODULE__, :softplus_slope) : x
table_name(rule::Rule, x::Symbol) = isdefined(Base, x) ? GlobalRef(Base, x) : unknown(rule, x)
table_name(rule::Rule, x) = unknown(rule, x)
named(ref::GlobalRef) = getglobal(ref.mod, ref.name)

"An expression over numbers, as the table of derivatives gives it, over entries."
partial!(b::Builder, T::Type, x, rule::Rule) = floating!(b, T, x)
function partial!(b::Builder, T::Type, x::Symbol, rule::Rule)
    haskey(rule.names, x) && return floating!(b, T, rule.names[x])
    constant = isdefined(Base, x) ? getglobal(Base, x) : nothing
    constant isa Number ? literal(T, constant) : unknown(rule, x)
end
function partial!(b::Builder, T::Type, ex::Expr, rule::Rule)
    ex.head === :let && return partial!(b, T, ex.args[2], rule)
    if ex.head === :block
        steps, rule = filter(a -> !(a isa LineNumberNode), ex.args), Rule(rule.call, copy(rule.names), rule.quotient)
        for step in steps[1:end-1]
            Meta.isexpr(step, :(=), 2) && step.args[1] isa Symbol || unknown(rule, step)
            rule.names[step.args[1]] = partial!(b, T, step.args[2], rule)
        end
        return partial!(b, T, last(steps), rule)
    elseif ex.head === :comparison
        pairs = Expr[Expr(:call, ex.args[i+1], ex.args[i], ex.args[i+2]) for i in 1:2:length(ex.args)-2]
        return partial!(b, T, foldl((x, y) -> Expr(:&&, x, y), pairs), rule)
    end
    # Both sides are computed for every entry. A rule with a side that can throw is
    # a function of its own, like `by_exponent`.
    f = ex.head === :if ? ifelse : ex.head === :&& ? (&) : ex.head === :|| ? (|) : nothing
    f === nothing || return over_entries!(b, f, (partial!(b, T, a, rule) for a in ex.args)...)
    ex.head === :call || unknown(rule, ex)
    ref = table_name(rule, ex.args[1])
    args = Any[partial!(b, T, a, rule) for a in ex.args[2:end]]
    named(ref) === ifelse && (args[2:3] = [a isa Number ? T(a) : a for a in args[2:3]])
    # The square of a number of 32 bits, as in the slope of `atan(x, y)`.
    any(a -> eltype(atom_type(b, a)) === T, args) || (args[1] = with_bits!(b, T, args[1]))
    named(ref) === (/) ? over!(b, T, args...) : call!(b, named(ref), ref, args; dotted = true)
end

# Whether `p` is the step's own value `x / y` or `-(x / y)`: the table has the slope of a
# quotient with the quotient by name. What is known of that name may be another step, as
# where only a part of the quotient is read.
function is_quotient(p, rule::Rule)
    x = Meta.isexpr(p, :call, 2) && named(table_name(rule, p.args[1])) === (-) ? p.args[2] : p
    x isa Symbol && x === rule.quotient
end

"The cotangent `c` times the derivative `p` of a value with entries of type `T`."
function scaled!(b::Builder, T::Type, c, p, rule::Rule)
    p isa Number && iszero(p) && return nothing
    ways = both_ways(b, c)
    ways === nothing || return where_lost!(b, T, (scaled!(b, T, way, p, rule) for way in ways)...)
    choice = selected(b, c)
    if choice !== nothing
        condition, x, y = choice
        side = scaled!(b, T, is_zero(y) ? x : y, p, rule)
        return side === nothing ? nothing :
            is_zero(y) ? select!(b, T, condition, side, y) : select!(b, T, condition, x, side)
    end
    if Meta.isexpr(p, :call) && p.args[1] === unless_zero
        # Around the product, as `c` can be infinite there. Later factors meet it as a number.
        side = scaled!(b, T, c, p.args[2], rule)
        return side === nothing ? nothing :
            over_entries!(b, unless_zero, side isa Number ? T(side) : side, partial!(b, T, p.args[3], rule))
    end
    while Meta.isexpr(p, :let, 2)
        p = p.args[2]
    end
    if Meta.isexpr(p, :call)
        f = named(table_name(rule, p.args[1]))
        f === inv && return over!(b, T, c, partial!(b, T, p.args[2], rule))
        f === (/) && is_one(p.args[2]) && return over_the_divisor!(b, T, c, partial!(b, T, p.args[3], rule))
        # `x / y` has the slope `-(x / y) / y` in `y`, a quotient of a quotient. It can be 0
        # where its product with `c` is not. `c / y` is the slope in `x` already.
        f === (/) && !is_one(c) && is_quotient(p.args[2], rule) &&
            return times!(b, T, over!(b, T, c, partial!(b, T, p.args[3], rule)), partial!(b, T, p.args[2], rule))
        # `(c / 2) * (2 * x)`, as in the reverse of `x^2 / 2`, is `c * x`.
        half = made_by(b, c)
        f === (*) && length(p.args) == 3 && p.args[2] isa Number && half !== nothing && half.f === (/) &&
            half.args[2] isa Number && half.args[2] == p.args[2] && return scaled!(b, T, half.args[1], p.args[3], rule)
        # Two numbers in a row are one: `-0.5 * (2 * x)`.
        f === (*) && length(p.args) == 3 && c isa Number && p.args[2] isa Number &&
            return scaled!(b, T, times!(b, T, c, p.args[2]), p.args[3], rule)
    end
    times!(b, T, c, partial!(b, T, p, rule))
end

"The cotangent `c` of the array `x` as an array."
function filled!(b::Builder, x, c)
    is_array(atom_type(b, x)) && is_number(atom_type(b, c)) || return c
    is_structured(atom_type(b, x)) ? write!(b, all_entries, x, c) : over_entries!(b, of_kind, x, c)
end

same_place(one, other) = isequal(map(atom_key, one), map(atom_key, other))

# Whether a part is a call that adds to the whole array, and not a number for one place.
is_update(c) = false

# Parts for one place, such as `q[2]` read twice, are added up before they go there.
function by_place(b::Builder, T::Type, entries)
    places = Tuple{Any,Vector{Any}}[]
    for (c, index) in entries
        k = is_update(c) ? nothing : findfirst(((d, other),) -> !is_update(d) && same_place(other, index), places)
        k === nothing ? push!(places, (c, index)) : (places[k] = (plus!(b, T, places[k][1], c), index))
    end
    places
end

# An expression for an array of the kind of `x` with the entries of `c` that no
# other step holds. Arithmetic is written once more, and runs once if nothing
# else reads `c`.
function computed_anew(b::Builder, x::Symbol, c)
    s = c isa Symbol ? get(b.definitions, c, nothing) : nothing
    s isa Statement && s.dotted && is_cheap(s.f) && b.types[c] == b.types[x] ?
        spelled(b, s, Any[spelled(b, a) for a in s.args]) :
        Expr(:., GlobalRef(@__MODULE__, :of_kind), Expr(:tuple, x, c))
end

# What has reached `x`, or `nothing`.
function total!(w::Sweep, x::Symbol)
    b = w.b
    whole = get(w.whole, x, Any[])
    if w.inside !== nothing && w.inside.depth == 0 && haskey(w.inside.shadows.names, x)
        x in w.inside.shadows.handed_on && refuse("the gradient of `", x, "` handed back twice")
        push!(w.inside.shadows.handed_on, x)
        whole = Any[w.inside.shadows.names[x]; whole]
    end
    sum_ = isempty(whole) ? nothing : foldl((a, c) -> plus!(b, eltype(b.types[x]), a, c), whole)
    entries = get(w.entries, x, nothing)
    entries === nothing && return sum_
    # One new array of the kind of `x`, then each entry's part added to it, in
    # one expression.
    entries = copy(entries)
    new = start_of_total(b, x, sum_, entries)
    for (c, index) in by_place(b, eltype(b.types[x]), entries)
        new = added(new, c, index)
    end
    name = fresh!(b, string(x, "_bar"))
    b.types[name] = total_type(b.types[x])
    shaped_like!(b, name, x)
    push!(b.steps, Written(name, new, true))
    name
end

has_cotangent(w::Sweep, x) = haskey(w.whole, x) || haskey(w.entries, x) ||
    w.inside !== nothing && w.inside.depth == 0 && haskey(w.inside.shadows.names, x)

"Run `steps` backwards. The cotangents of their results are in `w` already."
function backwards!(w::Sweep, steps)
    # What gives the value of a rule is the rule's own step, of whatever kind.
    known = Set{Symbol}(s.name for s in steps if s isa KnownStep)
    for s in Iterators.reverse(steps)
        any(in(known), results_of(s)) && continue
        before = length(w.b.steps)
        if s isa Choice
            any(n -> has_cotangent(w, n), s.names) && hand_back!(w, s)
        elseif s isa KnownStep
            hand_back!(w, s)
        elseif s isa Statement && s.name in w.b.active
            hand_back_unfactored!(w, s) && continue
            hand_back_parts!(w, s) && continue
            c = total!(w, s.name)
            c === nothing || hand_back!(w, s, c)
        elseif s isa Union{Region,Loop,Store}
            hand_back!(w, s)
        end
        # (A loop looks at what its passes read itself.)
        w.inside !== nothing && s isa Union{Statement,Choice,KnownStep} && check_reads(w, s, before)
    end
end

# Where only parts of an elementwise matrix are read, as `A[:, j]` of `A = f.(X, q)`, its operands
# get theirs from `f.(X[:, j], q)`, and no matrix of zeros is made. With many parts, one matrix that
# collects them all is less code.
const MOST_PARTS = 8
function hand_back_parts!(w::Sweep, s::Statement)
    b = w.b
    w.inside === nothing && is_elementwise_matrix(b, s) && !haskey(w.whole, s.name) && haskey(w.entries, s.name) &&
        all(((c, index),) -> !is_update(c) && length(index) == 2, w.entries[s.name]) || return false
    places = by_place(b, eltype(b.types[s.name]), w.entries[s.name])
    length(places) <= MOST_PARTS || return false
    for (c, index) in places
        part, args = part_of!(b, s.name, index), Any[part_of!(b, a, index) for a in s.args]
        moving = unique((a, x) for (a, x) in zip(s.args, args) if is_active(b, a))
        foreach(((_, x),) -> push!(b.active, x), moving)
        # A sweep of its own: a part may also be a step that the author wrote.
        own = Sweep(b)
        hand_back!(own, Statement(part, s.f, s.ref, args, is_array(atom_type(b, part))), c)
        for (a, x) in moving
            is_number(atom_type(b, a)) && (foreach(p -> give!(w, a, p), get(own.whole, x, ())); continue)
            share = total!(own, x)
            share === nothing || give_entry!(w, a, share, index)
        end
    end
    keep_stored!(b, s)
    true
end
# Where parts are all that is read of the array `s` makes, it is written as `stored(...)`.
function keep_stored!(b::Builder, s)
    reads, parts = Dict{Symbol,Int}(), 0
    for step in b.steps
        count_names!(reads, step)
        parts += step isa Statement && step.f === getindex && !step.dotted && first(step.args) === s.name
    end
    reads[s.name] == parts || return
    made = fresh!(b, s.name)
    b.types[made] = b.types[s.name]
    b.definitions[made] = Statement(made, s.f, s.ref, s.args, s.dotted)
    push!(b.own, made)
    at = findfirst(step -> step === s, b.steps)
    splice!(b.steps, at:at, Any[b.definitions[made],
        Statement(s.name, stored, GlobalRef(@__MODULE__, :stored), Any[made], false)])
    nothing
end
# A dot over numbers and matrices that are known to have one size: Julia repeats a matrix of one row.
is_elementwise_matrix(b::Builder, s) = s isa Statement && s.dotted && b.types[s.name] <: Matrix &&
    all(a -> is_number(atom_type(b, a)) || a isa Symbol && b.types[a] <: Matrix, s.args) &&
    allequal(size_name(b, a) for a in s.args if a isa Symbol && b.types[a] <: Matrix)

# `a[index...]`. For an elementwise `a` it is computed from the same parts of the operands, so that
# nobody has to store `a`, unless it is read already or costs more to compute than to store. Only
# a call that gives the same again is made twice: not `rand`, and not one whose array was written to.
function part_of!(b::Builder, a, index)
    is_number(atom_type(b, a)) && return a
    s = get(b.definitions, a, nothing)
    is_elementwise_matrix(b, s) && s.f in ALWAYS_THE_SAME && found(b, getindex, Any[a, index...], false) === nothing &&
        (is_cheap(s.f) || any(i -> atom_type(b, i) <: Integer, index)) || return write!(b, getindex, a, index...)
    args = Any[part_of!(b, x, index) for x in s.args]
    arrays = filter(x -> is_array(atom_type(b, x)), args)
    part = call!(b, s.f, s.ref, args; dotted = !isempty(arrays))
    isempty(arrays) || size_name(b, part) !== part || size_name(b, first(arrays)) === part || shaped_like!(b, part, first(arrays))
    part
end

function hand_back!(w::Sweep, s::Statement, c)
    # What such an array holds at first does not move.
    any(f -> f === s.f, (zeros, ones, similar, columns)) && return
    s.f === fill && return give!(w, s.args[1], summed!(w.b, eltype(w.b.types[s.name]), filled!(w.b, s.name, c)))
    types = Type[atom_type(w.b, a) for a in s.args]
    # `Matrix(s * I, n, n)` makes an array of numbers alone.
    s.dotted || !is_array(w.b.types[s.name]) && all(T -> is_number(T) || T <: Type, types) ?
        entry_rule!(w, s, c) : array_rule!(w, s.f, s, c)
    nothing
end

# --- one entry at a time ----------------------------------------------------------------

function entry_rule!(w::Sweep, s::Statement, c)
    b = w.b
    T = eltype(b.types[s.name])
    if s.f === ifelse
        condition, x, y = s.args
        is_active(b, x) && hand_entries!(w, s, x, select!(b, T, condition, c, 0))
        is_active(b, y) && hand_entries!(w, s, y, select!(b, T, condition, 0, c))
        return
    end
    # `in_each.(like, value)` has the entries of `value`; of `like` it has only the size.
    # So has `of_kind.(like, value)`, which is what `x .= value` makes of one number.
    is_one_of(s.f, (in_each, of_kind)) && return hand_entries!(w, s, s.args[2], c)
    # `Float64(x)` and its kind keep the value.
    s.f isa Type && s.f <: AbstractFloat && return hand_entries!(w, s, only(s.args), c)
    kept = s.f === convert ? s.args[2] : is_one_of(s.f, (after, identity)) ? s.args[1] : nothing
    kept === nothing || return is_active(b, kept) ? hand_entries!(w, s, kept, c) : nothing
    rule, partials = rule_of(with_its_exponent(b, s))
    partials === nothing && refuse("no derivative is known for ", rule.call)
    for (x, p) in zip(s.args, partials)
        is_active(b, x) || continue
        p === nothing && refuse(rule.call, " has no derivative in `", x, "`")
        slope = scaled!(b, T, c, p, rule)
        s.f === logistic && (slope = where_lost!(b, T, slope, without_the_logistic!(b, T, s, c, rule)))
        hand_entries!(w, s, x, slope)
    end
end

# The slope of `p = logistic(x)` is `p * logistic(-x)`. A cotangent `n / p`, as from `log(3 * p)`, leaves
# `n * logistic(-x)`, also where `p` is so small that `1 / p` is infinite. `nothing` for any other cotangent.
function without_the_logistic!(b::Builder, T::Type, s::Statement, c, rule::Rule)
    ways = both_ways(b, c)
    minus, n = unsigned(b, ways === nothing ? c : last(ways))
    n = without(b, T, n, s.name)
    n === nothing && return nothing
    x = only(s.args)
    scaled!(b, T, minus ? negative!(b, T, n) : n, :($logistic(-x)), Rule(rule.call, Dict{Symbol,Any}(:x => x), nothing))
end

# A number that the elementwise step `s` read for every entry collects all of them.
# What has no gradient, such as a number written in the source, collects nothing.
hand_entries!(w::Sweep, s, x, ::Nothing) = nothing
function hand_entries!(w::Sweep, s, x, c)
    b = w.b
    is_active(b, x) || return
    is_array(b.types[s.name]) && (c = over_axes!(w, s, x, c))
    atom_type(b, x) <: RowVector && return give_row!(w, x, c)
    if is_number(atom_type(b, x)) && is_array(b.types[s.name])
        T, count = eltype(b.types[x]), write!(b, length, size_name(b, s.name))
        c = is_array(atom_type(b, c)) ? summed!(b, T, c) : times!(b, T, c, count)
        c = counted!(b, T, c, count)
    end
    give!(w, x, c)
end

# `c`, which comes from `count` entries, as a number that is 0 when there are none.
function counted!(b::Builder, T::Type, c, count)
    zero_without_entries(b, c, count) && return c
    minus, c = unsigned(b, c)
    c = write!(b, unless_empty, c isa Number ? T(c) : c, count)
    minus ? negative!(b, T, c) : c
end

# What comes from no entries is 0, whatever it meets later; any other 0 is an ordinary
# number. The number `c` meets the number `p` here, which can be infinite: `(c, count)`,
# with the check for no entries taken off `c`, as it belongs around what the two give.
# `count` is `nothing` where `c` does not come from entries alone.
function entries_behind(b::Builder, c, p)
    p isa Symbol && is_number(b.types[p]) && is_number(atom_type(b, c)) || return c, nothing
    s = made_by(b, c)
    s !== nothing && s.f === unless_empty ? Tuple(s.args) : (c, counted_by(b, c))
end

# Multiplication or division by a finite nonzero number preserves a zero sum.
# The seed of a mapped sum is still one after its check. Keep the check in
# the product so that asking for just the slope still throws on an empty input.
known_factor(b::Builder, x::Number) = isfinite(x) && !iszero(x)
function known_factor(b::Builder, x)
    s = made_by(b, x)
    s !== nothing && !s.dotted && s.f === after || return false
    seed, check = s.args
    seed isa Union{Float32,Float64} && isone(seed) || return false
    t = get(b.definitions, check, nothing)
    t isa Statement && !t.dotted && t.f === has_entries
end

# A count that is zero when all the contributions to `c` come from empty arrays.
# When combining contributions, a sum in the density itself is an ordinary number.
function counted_by(b::Builder, c, counts = nothing)
    counts !== nothing && c in b.own && return nothing
    s = c isa Symbol ? get(b.definitions, c, nothing) : nothing
    s isa Statement && !s.dotted || return nothing
    is_sum(s) && return write!(b, length, rows(b, last(s.args)))
    s.f === unless_empty && return s.args[2]
    s.f === (-) && length(s.args) == 1 && return counted_by(b, only(s.args), counts)
    s.f === unless_zero && return counted_by(b, first(s.args), counts)
    if is_one_of(s.f, (+, -)) && length(s.args) == 2 && !(c in b.own)
        all(a -> a isa Symbol, s.args) || return nothing
        # A partial sum can feed both sides. Visit each such sum once per search,
        # even when one of its terms has no count.
        seen = counts === nothing ? Dict{Symbol,Any}() : counts
        return get!(seen, c) do
            n = counted_by(b, s.args[1], seen)
            n === nothing && return nothing
            m = counted_by(b, s.args[2], seen)
            m === nothing && return nothing
            n === m ? n : write!(b, max, n, m)
        end
    end
    is_one_of(s.f, (*, /)) && length(s.args) == 2 || return nothing
    x, y = s.args
    known_factor(b, y) ? counted_by(b, x, counts) : s.f === (*) && known_factor(b, x) ? counted_by(b, y, counts) : nothing
end

# What `count` is the length of; another number, such as `size(A, 1)`, stands for itself.
function rows_counted(b::Builder, count)
    s = get(b.definitions, count, nothing)
    s isa Statement && s.f === length ? rows(b, only(s.args)) : count
end
# Whether it is by itself: a sum over these entries, or their number, times numbers in
# the source. A factor that can be infinite makes it `NaN`, and so does a division by 0.
zero_without_entries(b::Builder, c::Number, count) = iszero(c)
function zero_without_entries(b::Builder, c, count)
    c === count && return true
    s = get(b.definitions, c, nothing)
    s isa Statement && !s.dotted || return false
    is_sum(s) && return rows(b, last(s.args)) === rows_counted(b, count)
    s.f === unless_empty && return rows_counted(b, s.args[2]) === rows_counted(b, count)
    s.f === (-) && length(s.args) == 1 && return zero_without_entries(b, only(s.args), count)
    s.f === unless_zero && return zero_without_entries(b, first(s.args), count)
    is_one_of(s.f, (*, /)) && length(s.args) == 2 || return false
    x, y = s.args
    known_factor(b, y) && zero_without_entries(b, x, count) || s.f === (*) && known_factor(b, x) && zero_without_entries(b, y, count)
end
# The array that gives `x` its size. The elementwise steps of the reverse run over
# arrays of one size, so any operand of theirs will do.
function rows(b::Builder, x)
    x isa Symbol || return x
    x = size_name(b, x)
    s = get(b.definitions, x, nothing)
    s isa Statement && s.dotted && !(x in b.own) || return x
    k = findfirst(a -> a isa Symbol && is_array(b.types[a]), s.args)
    k === nothing ? x : rows(b, s.args[k])
end

# --- calls that take whole arrays ----------------------------------------------------------

array_rule!(w::Sweep, f, s::Statement, c) = refuse("no reverse is written for ", show_call(s.ref, false),
    " of ", join((atom_type(w.b, a) for a in s.args), ", "))

function array_rule!(w::Sweep, ::typeof(sum), s::Statement, c)
    length(s.args) == 1 || length(s.args) == 2 && atom_type(w.b, first(s.args)) === typeof(identity) ||
        refuse("`sum` over some axes")
    give!(w, last(s.args), c)
end
array_rule!(w::Sweep, ::Union{typeof(copy),typeof(identity),typeof(collect)}, s::Statement, c) = give!(w, s.args[1], c)
array_rule!(w::Sweep, ::typeof(convert), s::Statement, c) = give!(w, s.args[2], c)
array_rule!(w::Sweep, ::typeof(with_one_size), s::Statement, c) = give!(w, s.args[1], c)

function array_rule!(w::Sweep, ::typeof(dot), s::Statement, c)
    x, y = s.args
    all(a -> atom_type(w.b, a) <: AbstractVector, s.args) || all(a -> atom_type(w.b, a) <: AbstractMatrix, s.args) || refuse("`dot` of ", join((atom_type(w.b, a) for a in s.args), " and "))
    T = w.b.types[s.name]
    x === y && return give!(w, x, times!(w.b, T, times!(w.b, T, c, 2), x))
    is_active(w.b, x) && give!(w, x, times!(w.b, T, c, y))
    is_active(w.b, y) && give!(w, y, times!(w.b, T, c, x))
end

function array_rule!(w::Sweep, ::typeof(*), s::Statement, c)
    b = w.b
    A, x = s.args
    atom_type(b, A) <: AbstractVector && return give_outer_factors!(w, s, c)
    atom_type(b, A) <: AbstractMatrix && atom_type(b, x) <: AbstractVecOrMat ||
        return invoke(array_rule!, Tuple{Sweep,Any,Statement,Any}, w, *, s, c)
    c = with_bits!(b, eltype(b.types[s.name]), filled!(b, s.name, c))
    is_active(b, x) && give!(w, x, atom_type(b, x) <: AbstractVector ?
        write!(b, transposed_times, A, c) : write!(b, *, write!(b, transpose, A), c))
    is_structured(atom_type(b, A)) && return give_outer!(w, A, 1, c, x)
    is_active(b, A) && give!(w, A, atom_type(b, x) <: AbstractVector ?
        over_entries!(b, *, c, write!(b, transpose, x)) : write!(b, *, c, write!(b, transpose, x)))
end

function array_rule!(w::Sweep, ::Union{typeof(adjoint),typeof(transpose)}, s::Statement, c)
    atom_type(w.b, s.args[1]) <: AbstractMatrix || return give_row!(w, s.name, c)
    give!(w, s.args[1], is_number(atom_type(w.b, c)) ? c : write!(w.b, transpose, c))
end

function array_rule!(w::Sweep, ::Union{typeof(getindex),typeof(view),typeof(readonly_gather)}, s::Statement, c)
    b = w.b
    x, index = s.args[1], s.args[2:end]
    is_active(b, x) || refuse("an array written as `T[…]`")
    types = Type[atom_type(b, i) for i in index]
    single = T -> T <: Integer && T !== Bool
    if types == [Colon]
        atom_type(b, x) <: AbstractVector || refuse("`x[:]` of a matrix")
        give!(w, x, c)
    elseif is_columns(b, x) && length(types) == 3 || length(types) == ndims(atom_type(b, x)) <= 2 && all(single, types) ||
            length(types) == 1 && atom_type(b, x) <: AbstractVector &&
            types[1] <: AbstractVecOrMat{<:Integer} && eltype(types[1]) !== Bool ||
            length(types) == 2 && (T = atom_type(b, x); T <: Union{Matrix,SubArray{<:Any,2},Base.ReshapedArray{<:Any,2}} && is_plain(T) && counted_from_1(T)) &&
            all(T -> single(T) || T === Colon || T <: AbstractVector{<:Integer} && eltype(T) !== Bool, types)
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

"The cotangent `c` of `x` with the type and the size of `x`."
function of_type!(b::Builder, x::Symbol, c)
    is_structured(b.types[x]) && refuse("a gradient that has to be a ", b.types[x],
        ", as that of an input")
    c === nothing ? over_entries!(b, zero, x) : atom_type(b, c) == b.types[x] ? c : over_entries!(b, of_kind, x, c)
end
