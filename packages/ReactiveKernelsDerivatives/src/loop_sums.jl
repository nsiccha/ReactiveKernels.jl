# The sum of an array that a loop fills, one entry in each pass: a running total in
# that loop. It is the author's own `for` loop or the cells of a plate.

"""
`sum(x)` for an array that a loop fills, one entry in each pass, or `nothing`. The
loop adds the entries up as it goes. Where nothing else reads the array it is never
made, and the gradient needs no second one of its size.
"""
function sum_in_the_loop!(b::Builder, x::Symbol)
    region = get(b.definitions, x, nothing)
    region isa Region || return total_of!(b, b.steps, x, is_active(b, x))
    any(s -> s === region, b.steps) || return nothing
    final = total_of!(b, region.steps, region.results[findfirst(n -> n === x, (region::Region).names)], is_active(b, x))
    final === nothing && return nothing
    total = fresh!(b, :total)
    b.types[total] = b.types[final]
    final in b.active && push!(b.active, total)
    push!(region.names, total)
    push!(region.results, final)
    made_by!(b, region)
    total
end
function from_zero!(b::Builder, total)
    T = atom_type(b, total)
    total isa Symbol && T <: AbstractFloat ? write!(b, +, total, zero(T)) : total
end
# A name for the number `n` that is the same for `length(y)`, `length(eachindex(y))` and
# `length(1:length(y))`: the vector it counts, or `n` itself.
count_of(b::Builder, n) = n
function count_of(b::Builder, n::Symbol)
    d = get(b.definitions, n, nothing)
    d isa Statement && d.f === length && !d.dotted && length(d.args) == 1 && only(d.args) isa Symbol || return n
    x = only(d.args)
    b.types[x] <: AbstractVector || return n
    of = get(b.definitions, x, nothing)
    if of isa Statement && !of.dotted
        of.f === eachindex && length(of.args) == 1 && atom_type(b, only(of.args)) <: AbstractVector && (x = only(of.args))
        of.f === (:) && length(of.args) == 2 && first(of.args) === 1 && return count_of(b, last(of.args))
    end
    # An array that is a constant of the module has no name of its own here.
    x isa Symbol || return n
    (:length_of, size_name(b, x))
end
# The same for an array that one of `steps` fills, where each entry is written once:
# `x = zeros(T, passes)`, and one `x[k] = value` in every pass. `active`: whether the
# gradient flows through the sum.
total_of!(b::Builder, steps, x, active) = nothing
function total_of!(b::Builder, steps, x::Symbol, active::Bool)
    made, T = get(b.definitions, x, nothing), eltype(b.types[x])
    # One running total of `Float16` stands still at 2,048 ones, and `sum` has several. One of `Float32`
    # has fewer digits than `sum`, too: a million times `0.1f0` is 1 % off, random numbers typically 1e-5.
    made isa Statement && made.f === zeros && T <: AbstractFloat && T !== Float16 && b.types[x] <: AbstractVector || return nothing
    writers = filter(s -> x in stored_arrays((s,)), steps)
    length(writers) == 1 && only(writers) isa Loop || return nothing
    count_of(b, last(made.args)) === count_of(b, only(writers).passes) || return nothing
    l, writes = only(writers), Any[]
    over = get(b.definitions, l.position, nothing)
    over isa AnyOrder && x in over.in_pairs && return nothing
    each_step(s -> s isa Union{Store,StoreAll} && s.array === x && push!(writes, s), l.body.steps)
    length(writes) == 1 && any(s -> s === only(writes), l.body.steps) || return nothing
    write = only(writes)
    write isa Store && !write.adds && write.index == Any[l.position] || return nothing
    # Where a function's own rule gives the derivative, it belongs to the array: the loop
    # computes without a gradient, and so would its total.
    is_active(b, write.value) === active || return nothing
    sofar, final = fresh!(b, :sofar), fresh!(b, :total)
    for n in (sofar, final)
        b.types[n] = T
        x in b.active && push!(b.active, n)
    end
    # The array holds a value of its own type, also where the write leaves the conversion to Julia.
    pass, value = nested(b, l.body.steps), write.value
    atom_type(b, value) === T || (value = write!(pass, convert, type_name(T), value))
    push!(l.body.results, write!(pass, +, sofar, value))
    push!(l.carried, sofar)
    push!(l.finals, final)
    made_by!(b, l)
    # `sum` gives `-0.0` where every entry is that, and `0.0` where there is none.
    push!(l.seeds, -zero(T))
    rest = nested(b, steps)
    write!(rest, +, final, write!(rest, ifelse, write!(rest, ==, l.passes, 0), zero(T), -zero(T)))
end
