# How the loop over the cells of a plate is written. A branch that all cells share
# comes out of it: one loop for each side, short enough for vector instructions. The
# cells do not depend on each other, so that their sums may add up in any order, as
# in the core's own loop for a plate.

"""
What `definitions` says of the position of a loop over all entries of `arrays`, whose
passes may run in any order. `in_pairs` are arrays that the loop fills and whose `sum` Julia
adds up in pairs: it stays that `sum`, and is no running total in the loop. `computes` says
that a pass computes an entry that it would read from an array otherwise (`made_in_a_pass`).
"""
struct AnyOrder
    arrays::Vector{Symbol}
    in_pairs::Vector{Symbol}
    computes::Bool
end
AnyOrder(arrays, in_pairs = Symbol[]; computes = false) = AnyOrder(arrays, in_pairs, computes)
"""
What `definitions` says of an array of zeros that the gradient makes itself: it has an entry
for each one of the array `other`, or for each of `other` passes.
"""
struct AsLongAs
    other::Any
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
arranged(b::Builder, l::Loop, loop::Expr) = any_order(b, l) ? sides_apart(asked_in_front(b, l, loop)) : loop

"""
`loop`, which writes into arrays, with one check in front that all of its arrays have an entry
for each pass, and none in the passes, so that Julia runs several at a time. This takes all of
the following, and `loop` stays as it is where one does not show in its text, or where it only
reads, as Julia does so then without this. A loop that computes its means is asked in front
although it only reads: with bound data the number of passes is a constant from elsewhere, which
Julia cannot compare with the arrays, so that it would check every read and run one pass at a time.

  - Each array is a plain vector that is read and written at the loop's own position alone. At a
    position that is looked up, two passes may write one entry.
  - Each array that is read is one that the loop runs over, whose lengths have been compared
    by then, or one made as long. So the check does not fail for an array that the kernel was given.
  - Each array that is written is one that the gradient makes itself.
"""
function asked_in_front(b::Builder, l::Loop, loop::Expr)
    k, body = l.position, loop.args[2]
    # Another loop in a pass has a position of its own.
    l.counter === nothing && !any_part(x -> x.head in (:for, :while), body) || return loop
    getindex_here, setting = spelled(b, GlobalRef(Base, :getindex)), (:(=), :(+=))
    entry(x) = Meta.isexpr(x, :ref, 2) && x.args[2] === k ? x.args[1] :
        Meta.isexpr(x, :call, 3) && x.args[1] isa Union{Symbol,GlobalRef} && x.args[1] == getindex_here && x.args[3] === k ? x.args[2] : nothing
    is_an_array(x) = x isa Symbol && is_array(get(b.types, x, Any))
    asked, shown, writes = Symbol[], true, false
    ask(x, all_there) = x isa Symbol && has_positions_from_one(get(b.types, x, Any)) && all_there ? (x in asked || push!(asked, x)) : (shown = false)
    helper(name, args...) = Expr(:call, GlobalRef(@__MODULE__, name), args...)
    # An array by its name alone may be read anywhere, and one that is made here has another length.
    unasked(x) = (is_an_array(x) && (shown = false); x)
    function unasked(x::Expr)
        x.head in (:quote, :inert) && return x
        if x.head in setting && Meta.isexpr(x.args[1], :ref)
            array, writes = entry(x.args[1]), true
            ask(array, made_for_each_pass(b, l, array))
            return Expr(:(=), array, helper(x.head === :(=) ? :set_entry! : :add_entry!, array, k, unasked(x.args[2])))
        end
        array = entry(x)
        array === nothing && return Expr(x.head, map(unasked, x.args)...)
        ask(array, has_each_pass(b, l, array))
        helper(:entry_at, array, k)
    end
    body, (counter, range) = unasked(body), loop.args[1].args
    shown && (writes || b.definitions[k].computes) || return loop
    passes = foldl((n, x) -> helper(:passes_of, n, x), asked; init = last(range.args))
    Expr(:for, Expr(:(=), counter, Expr(:call, range.args[1:end-1]..., passes)), body)
end
# A view of a vector that is one piece counts from 1 as well.
has_positions_from_one(T) = T <: Vector || T <: SubArray{<:Any,1,<:Vector,<:Tuple{UnitRange{Int}}}
has_each_pass(b::Builder, l::Loop, x) = x in b.definitions[l.position].arrays || made_for_each_pass(b, l, x)
function made_for_each_pass(b::Builder, l::Loop, x)
    made = get(b.definitions, x, nothing)
    made isa Statement && return made.f === zeros && !made.dotted && length(made.args) == 2 && last(made.args) === l.passes
    made isa AsLongAs && (made.other === l.passes || made.other isa Symbol && has_each_pass(b, l, made.other))
end
# With an error that C++ can say as well.
@inline passes_of(n, x) = n == length(x) ? n : throw(DimensionMismatch("an array of a plate has not one entry for each row"))
@inline entry_at(x, k) = @inbounds x[k]
# These hand the array back, as JAX has to see in a loop which one changes. A write that keeps its check would
# do for the values, but Julia then looks up in every pass where the entries of a kept array are, and runs one
# pass at a time. A kernel's source may not contain a macro such as `@inbounds`.
@inline add_entry!(x, k, value) = (@inbounds x[k] += value; x)
@inline set_entry!(x, k, value) = (@inbounds x[k] = value; x)
keep_nothing!(add_entry!, set_entry!)
writes_first!(add_entry!, set_entry!)
is_asked_in_front(loop::Expr) = loop.head === :for &&
    any_part(x -> x.head === :call && x.args[1] isa GlobalRef && x.args[1] == GlobalRef(@__MODULE__, :passes_of), loop.args[1])

"""
`x`, a part of a source whose own parts are done, as an author would write it, where a gradient has one of the
four functions above or the marker of `@simd`. These say how fast its loop runs, and each entry is read
and written with a check again. So the gradient of a gradient is taken as that of any other loop.
"""
function in_plain_words(x::Expr)
    x == SIMD && return nothing
    if Meta.isexpr(x, :(=), 2) && Meta.isexpr(x.args[2], :call, 4) && x.args[2].args[2] === x.args[1]
        f, array, k, value = x.args[2].args
        f isa GlobalRef || return x
        f == GlobalRef(@__MODULE__, :add_entry!) && return Expr(:(+=), Expr(:ref, array, k), value)
        f == GlobalRef(@__MODULE__, :set_entry!) && return Expr(:(=), Expr(:ref, array, k), value)
    end
    Meta.isexpr(x, :call, 3) || return x
    f, a, k = x.args
    f isa GlobalRef || return x
    f == GlobalRef(@__MODULE__, :entry_at) ? Expr(:ref, a, k) : f == GlobalRef(@__MODULE__, :passes_of) ? a : x
end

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
The statement `x` of a region. If it writes into an array or makes one, only the loops keep the
marker that ask for all lengths in front: each other one has a check in its passes.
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
unmarked(x::Expr) = is_asked_in_front(x) ? x : Expr(x.head, (unmarked(a) for a in x.args if !(a isa Expr && a == SIMD))...)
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
