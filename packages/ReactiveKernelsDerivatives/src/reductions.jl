# A choice between a function and an error has the type of the function.
# Replacing the call on that evidence alone can lose the error.
reduction_function(b::Builder, a) = known_value(b, a)
reduction_function(::Builder, a::GlobalRef) =
    isdefined(a.mod, a.name) && isconst(a.mod, a.name) ? getglobal(a.mod, a.name) : nothing

# A reduction of an active dense vector. The caller has checked the outer
# method and writes. Julia implements reduce(op, x) by mapreduce(identity, op, x).
function reduce_vector!(b::Builder, f, ref, args, types)
    x, T = last(args), last(types)
    x isa Symbol && T === Vector{Float64} || return nothing
    g = f === reduce ? identity : reduction_function(b, first(args))
    op = reduction_function(b, args[end-1])
    add = op === (+) && (g === identity || g === abs2)
    multiply = op === (*) && (g === identity || g === sin)
    largest = op === max && g === identity
    add || multiply || largest || return nothing
    G, Op = typeof(g), typeof(op)
    refuse_an_own_method(b, mapreduce, Any[G, Op, T])
    refuse_an_own_way(b, mapreduce, G, Any[Op, T])
    refuse_an_own_method(b, g, Any[eltype(T)])
    refuse_an_own_method(b, op, Any[eltype(T), eltype(T)])
    # Both maximum and reduce(max, x) call mapreduce(identity, max, x).
    largest && return write_instead!(b, maximum, x)

    # Keep Julia's call for the value. In particular mapreduce(abs2, +, x)
    # splits at a different block length than a sum of the mapped vector.
    # mapreduce(sin, *, x) throws on empty input, unlike prod(sin.(x)).
    before = length(b.steps)
    value = call!(quiet(b), f, ref, args)
    value = own_name!(b, value, before)
    entries = g === identity ? x : apply!(b, g, first(args), Any[x], true)
    multiply && return product_of_entries!(b, entries, value)
    # Each mapped entry receives the full cotangent of the sum.
    known!(b, value, ref, Any[entries], Any[1])
end

# Julia joins a literal of dense vectors by column for stack and reduce(hcat, …),
# and end to end for reduce(vcat, …). Their lengths are known only at execution.
function literal_vectors!(b::Builder, s::Scope, f, ref, args)
    # Lower the operator first and each vector once, including on the ordinary path.
    op = f === reduce ? lower!(b, s, first(args)) : nothing
    b.in_an_arm && never(b, op) && return op
    literal = last(args)
    refuse_late_write(b, s, literal)
    any(a -> Meta.isexpr(a, :...), literal.args) && refuse("`", literal, "`: a splat")
    parts = Any[]
    for a in literal.args
        x = lower!(b, s, a)
        # An earlier operand may throw first, as in [q[1], error("later")].
        never(b, x) && refuse("an operand of `vect` always throws")
        push!(parts, x)
    end
    join = f === stack ? hcat : reduction_function(b, op)
    if !(join === hcat || join === vcat) || !any(a -> is_active(b, a), parts) ||
            !all(a -> a isa Symbol && atom_type(b, a) === Vector{Float64}, parts)
        vs = write_asked!(b, Base.vect, parts...)
        return apply!(b, f, ref, f === stack ? Any[vs] : Any[op, vs], false)
    end
    # The outer call and Base.vect disappear. Check their methods too,
    # including the methods Julia may use to traverse the literal.
    types = Any[atom_type(b, a) for a in parts]
    refuse_an_own_method(b, Base.vect, types)
    why = why_it_writes(b, Base.vect, parts, false)
    why === nothing || refuse("`vect`", why)
    V = Vector{Vector{Float64}}
    over = f === stack ? Any[V] : Any[typeof(join), V]
    refuse_an_own_method(b, f, over)
    refuse_an_own_way(b, f, f === stack ? typeof(identity) : typeof(join), Any[V])
    why = why_it_writes(Tuple{typeof(f),over...}, code_around(b))
    why === nothing || refuse("`", nameof(f), "`", why)
    write_instead!(b, join, parts...)
end
