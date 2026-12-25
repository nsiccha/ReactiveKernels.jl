# How the loop over the cells of a plate is written. A branch that all cells share
# comes out of it: one loop for each side, short enough for vector instructions. The
# cells do not depend on each other, so that their sums may add up in any order, as
# in the core's own loop for a plate.

"""
What `definitions` says of the position of a loop over all entries of `arrays`, whose
passes may run in any order.
"""
struct AnyOrder
    arrays::Vector{Symbol}
end
any_order(b::Builder, l::Loop) = get(b.definitions, l.position, nothing) isa AnyOrder
"""
Whether the step reads an entry that is there in every pass of such a loop. The `getindex` of
an array type of the author's or of a package's can throw for it all the same.
"""
reads_own_entry(b::Builder, s) = false
function reads_own_entry(b::Builder, s::Statement)
    s.f === getindex && !s.dotted && length(s.args) == 2 && s.args[2] isa Symbol || return false
    over = get(b.definitions, s.args[2], nothing)
    over isa AnyOrder && s.args[1] in over.arrays && !any(is_read, named_in(b.types[s.args[1]]))
end

"The expression `loop` that `l` has become, or what is written in its place."
arranged(b::Builder, l::Loop, loop::Expr) = any_order(b, l) ? sides_apart(loop) : loop

# Each condition doubles the loop, so that only the first two come out.
function sides_apart(loop::Expr, conditions = 2)
    c = conditions == 0 ? nothing : first_shared(loop, assigned_in!(Set{Symbol}(), loop))
    c === nothing || return Expr(:if, c,
        (Expr(:block, sides_apart(with_side(loop, c, side), conditions - 1)) for side in (true, false))...)
    # Around another loop the marker would do nothing.
    any_part(x -> x.head === :for, loop.args[2]) ? loop : Expr(:for, loop.args[1], Expr(:block, loop.args[2].args..., SIMD))
end
# What `@simd` leaves in its loop. A kernel's source may not contain a macro.
const SIMD = Expr(:loopinfo, Symbol("julia.simdloop"), nothing)

"""
The statement `x` of a region, without the marker if it writes into an array or makes
one: the core would then allocate that array in every call.
"""
marked(x::Expr) = any_part(uses_memory, x) ? unmarked(x) : x
# `a[i] = value`, `add_at!(a, row, k, :)`, and `sin.(row)`, `row .* row` or `copy(row)`, which are arrays of their own.
function uses_memory(x::Expr)
    x.head === :call || return x.head in (:(=), :(+=)) && Meta.isexpr(x.args[1], :ref) || x.head === :. && Meta.isexpr(x.args[end], :tuple)
    # A function stands there as a plain name if it means the same in the author's module.
    f = x.args[1]
    name = f isa GlobalRef ? f.name : f isa Function ? nameof(f) : f
    name isa Symbol || return false
    Base.isoperator(name) ? startswith(String(name), '.') : endswith(String(name), '!') || any(g -> nameof(g) === name, MAKES_ARRAY)
end
unmarked(x) = x
unmarked(x::Expr) = Expr(x.head, (unmarked(a) for a in x.args if a != SIMD)...)
any_part(f, x) = false
any_part(f, x::Expr) = f(x) || any(a -> any_part(f, a), x.args)

"The first condition of an `if` in `x` that is a name from outside, or `nothing`."
first_shared(x, assigned) = nothing
function first_shared(x::Expr, assigned)
    x.head === :if && x.args[1] isa Symbol && !(x.args[1] in assigned) && return x.args[1]
    for a in x.args
        c = first_shared(a, assigned)
        c === nothing || return c
    end
    nothing
end
assigned_in!(names, x) = names
function assigned_in!(names, x::Expr)
    x.head in (:(=), :(+=)) && variables!(names, x.args[1])
    foreach(a -> assigned_in!(names, a), x.args)
    names
end
"`x` where the name `c` is known to be `side`."
with_side(x, c::Symbol, side::Bool) = x
function with_side(x::Expr, c::Symbol, side::Bool)
    x.head === :if && x.args[1] === c || return Expr(x.head, (with_side(a, c, side) for a in x.args)...)
    with_side(side ? x.args[2] : length(x.args) == 3 ? x.args[3] : nothing, c, side)
end
