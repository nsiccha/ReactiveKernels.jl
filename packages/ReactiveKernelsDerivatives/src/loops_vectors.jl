# A vector that a loop carries from pass to pass. The way back reads what it was in every
# pass, so all of them stand in one matrix: a column for the start and one for each pass. A
# pass reads one column and writes the next one, so nothing is made anew for the next pass.
# The matrices that a loop carries stand in an array with three axes, one behind the other;
# what is called a column here is then one of these matrices.

"""
Room for `count` vectors of `n` numbers side by side, or for `count` matrices of `n` by `m`,
each written once and whole. A kernel says `zeros` for it: what prints it in another language
knows that name.
"""
columns(T, n, count) = zeros(T, n, count)
columns(T, n, m, count) = zeros(T, n, m, count)
function write!(b::Builder, f::typeof(columns), args...; kw...)
    name = call!(b, f, GlobalRef(Base, :zeros), Any[args...]; kw...)
    refuse_own_columns(b, b.types[name])
    name
end
"""
Refuse a loop that would keep its vectors, or its matrices, in the array type `T`, where the author has a method for what reads or
writes one of them there. The kernel has no such array and does not run that method.
"""
function refuse_own_columns(b::Builder, T)
    E, n = eltype(T), ndims(T)
    place = Any[(Colon for _ in 2:n)..., Int]
    keeps = string("for a loop or a scan with ", n == 2 ? "vectors" : "matrices", ", whose passes it keeps side by side there")
    refuse_own_calls(b, T, ((getindex, place), (setindex!, Any[AbstractArray{E,n - 1}, place...])), keeps)
    refuse_own_entries(b, T, keeps)
end

const ALL_ROWS = GlobalRef(Base, :(:))
is_columns(b::Builder, m) = m isa Symbol && (d = get(b.definitions, m, nothing); d isa Statement && d.f === columns)
"The index of the column `k` that the vector or matrix `x` takes in the array of `columns`."
column_index(b::Builder, x, k) = Any[(ALL_ROWS for _ in 1:ndims(atom_type(b, x)))..., k]
is_column(index::Vector{Any}) = length(index) > 1 && all(==(ALL_ROWS), index[1:end-1])
is_column(s::Store) = is_column(s.index)
"The array of `columns` and the place in it that the vector or matrix `x` was read from, or `nothing`."
function column_of(b::Builder, x)
    s = x isa Symbol ? get(b.definitions, x, nothing) : nothing
    s isa Statement && s.f === getindex && is_columns(b, s.args[1]) && is_column(s.args[2:end]) ? (s.args[1], last(s.args)) : nothing
end

function put_column!(b::Builder, m::Symbol, x::Symbol, k)
    is_active(b, x) && push!(b.active, m)
    push!(b.steps, Store(m, x, column_index(b, x, k), false))
    # The author's vector goes on under two names.
    shared!(b, x)
end
"Note that another value shows the memory of the array `x`, so that nobody may write into it any more."
function shared!(b::Builder, x::Symbol)
    mark = fresh!(b, :shares)
    b.types[mark] = Nothing
    b.definitions[mark] = Statement(mark, shares, GlobalRef(@__MODULE__, :shares), Any[x], false)
end
shares(x) = nothing

"""
Write the vector `x` that the pass `b` hands on into the column `k` of `m` in the step that
makes it. What reads `x` later in the pass reads the column, and its part of the gradient
goes there too, so neither way copies the vector once more. `false` if no step of the pass itself
makes it. The pass does not write into `x` after that: `loop_with_vectors!` refuses such a loop.
"""
function put_where_made!(b::Builder, m::Symbol, x::Symbol, k)
    at = findfirst(s -> s isa Statement && s.name === x, b.steps)
    (at === nothing || column_of(b, x) !== nothing) && return false
    s = b.steps[at]
    # `x .= w` copies `w`, and so does writing it into the column. A copy that nothing reads is not made.
    # The place of a matrix would also take one with its rows and columns changed over.
    before = at > 1 ? b.steps[at-1] : nothing
    if s.f === with_one_size && b.types[x] <: AbstractVector && is_copy(b, before) && s.args[1] === s.args[3] === before.name
        # The column takes only as many entries as it has, which is what the step checks. It must not
        # stay: it would hand on `w`, which could not be written into again.
        s = Statement(x, copy, before.ref, before.args, false)
    end
    if is_copy(b, s)
        value = only(s.args)
        deleteat!(b.steps, at)
    else
        value = fresh!(b, x)
        b.types[value] = b.types[x]
        haskey(b.axes, x) && (b.axes[value] = b.axes[x])
        b.parent[value] = x
        x in b.active && push!(b.active, value)
        push!(b.own, value)
        b.steps[at] = b.definitions[value] = Statement(value, s.f, s.ref, s.args, s.dotted)
        at += 1
    end
    x in b.active && push!(b.active, m)
    column = b.definitions[x] = Statement(x, getindex, GlobalRef(Base, :getindex), Any[m; column_index(b, x, k)], false)
    insert!(b.steps, at, Store(m, value, column_index(b, x, k), false))
    insert!(b.steps, at + 1, column)
    true
end
is_copy(b::Builder, s) = s isa Statement && s.f === copy && !s.dotted && length(s.args) == 1 && only(s.args) isa Symbol && does_as_named(b, s)

"""
Whether the array `x` of a pass is `like` with more entries behind or before it, `[x; y[t]]`,
also with elementwise steps around it. A window that moves, `[x[2:end]; y[t]]`, is not.
"""
function longer(b::Builder, x, like, asked = Set{Symbol}())
    x isa Symbol && is_array(atom_type(b, x)) || return false
    root = size_name(b, x)
    # After `g = [z; y[t]]` and `g .+ z`, which throws, `z` has the size of `g`, which is made of `z`.
    root in asked && return false
    push!(asked, root)
    s = get(b.definitions, root, nothing)
    s isa Statement && s.f === vcat && length(s.args) > 1 &&
        any(a -> a isa Symbol && is_array(atom_type(b, a)) && (size_name(b, a) === like || longer(b, a, like, asked)), s.args)
end

"Whether a copy of a `T` is a plain array of its entries. That of a range or a sparse vector is one again, and the author's can hold others."
copies_plainly(b::Builder, T::Type) = Base.promote_op(copy, T) <: Union{Array,BitArray} && does_as_named(b, copy, T)
"`loop!` where some of the `seeds` are vectors or matrices."
function loop_with_vectors!(body, b::Builder, passes, bases, seeds)
    of = findall(a -> is_array(atom_type(b, a)), seeds)
    numbers = Int[j for j in eachindex(seeds) if !(j in of)]
    kinds = Any[eltype(atom_type(b, seeds[j])) for j in of]
    # A range computes in another way than a vector of its entries: `r ./ 0.0` is `NaN` throughout.
    # So does a sparse vector: `x * Inf` leaves out its zeros. A copy of either is one again.
    only_plain(j, T) = T <: Array || !(T <: AbstractVector) || copies_plainly(b, T) ||
        refuse("a loop that carries ", T <: AbstractRange ? "the range `" : "`", bases[j], "`", T <: AbstractRange ? "" : string(", a ", T, ","),
            " from pass to pass; `collect` makes a vector of it")
    for (j, T) in zip(of, kinds)
        only_plain(j, atom_type(b, seeds[j]))
        atom_type(b, seeds[j]) <: Union{AbstractVector,Matrix} && T <: Number && isbitstype(T) ||
            refuse("a loop that carries `", bases[j], "`, a ", atom_type(b, seeds[j]), ", from pass to pass")
    end
    count = write!(b, +, passes, 1; base = :count)
    size_of(x) = atom_type(b, x) <: AbstractVector ? Any[write!(b, length, x; base = :n)] : Any[write!(b, size, x, 1; base = :n), write!(b, size, x, 2; base = :m)]
    rooms = Any[write!(b, columns, type_name(T), size_of(seeds[j])..., count; base = bases[j]) for (j, T) in zip(of, kinds)]
    foreach((m, j) -> put_column!(b, m, seeds[j], 1), rooms, of)
    function column!(inner, m, k, j)
        x = write!(inner, getindex, m, column_index(b, seeds[j], k)...; base = bases[j])
        like = size_name(inner, seeds[j])
        x === like || (inner.parent[x] = like)
        x
    end
    made = Any[]
    finals = loop!(b, passes, bases[numbers], seeds[numbers]) do inner, k, inside
        values = Vector{Any}(undef, length(seeds))
        values[numbers] = inside
        foreach((m, j) -> values[j] = column!(inner, m, k, j), rooms, of)
        after = write!(inner, +, k, 1; base = :next)
        next = body(inner, k, values)
        made = copy(next)
        foreach(j -> (keep_maker!(inner, values[j], seeds[j]); keep_maker!(inner, values[j], made[j])), of)
        # Asked before the first column is written: that changes what a name is made of.
        gets_longer = Bool[longer(inner, next[j], size_name(inner, values[j])) for j in of]
        for (m, j, T, more) in zip(rooms, of, kinds, gets_longer)
            x = next[j]
            V = atom_type(b, x)
            only_plain(j, V)
            V <: AbstractArray && eltype(V) === T && ndims(V) == ndims(atom_type(b, seeds[j])) && (V <: AbstractVector || V <: Matrix) ||
                refuse("a loop in which `", bases[j], "` is a ", atom_type(b, seeds[j]), " and then a ", V)
            # All of them stand in one matrix.
            more && refuse("a loop in which the vector `", bases[j], "` gets longer; fill an array that has its last length from the start")
            # The next pass would write into the vector that this one hands on.
            isdisjoint(memory(inner, x), stored_arrays(inner.steps)) || refuse("a loop that hands on `", x, "`, a vector it writes into; hand on a copy")
            # `m[:, :, k] = x` takes a row for a column. A vector has only its length, which the column asks for.
            V <: Matrix && size_name(inner, x) !== size_name(inner, values[j]) && (next[j] = x = write!(inner, with_one_size, x, x, values[j]; base = bases[j]))
            alone = length(findall(l -> next[l] === x, of)) == 1
            alone && put_where_made!(inner, m, x, after) || put_column!(inner, m, x, after)
        end
        next[numbers]
    end
    values = Vector{Any}(undef, length(seeds))
    values[numbers] = finals
    for (m, j) in zip(rooms, of)
        values[j] = column!(b, m, count, j)
        makes_a_pass(b, passes) || keep_maker!(b, values[j], seeds[j])
        keep_maker!(b, values[j], made[j])
    end
    values
end

"""
Put the check of each pair in `sizes` behind the elementwise step of the pass `b` that asks
for it: a loop hands on no value that all of its passes give, which could carry the check.
"""
function check_in_pass!(b::Builder, sizes)
    steps = b.steps
    same = Dict{Symbol,Symbol}()
    root(a) = haskey(same, a) ? root(same[a]) : a
    # What is known of the size of `a` without the pairs that are still to be checked.
    function size_of(a)
        while haskey(b.parent, a) && !((b.parent[a], a) in sizes)
            a = b.parent[a]
        end
        root(a)
    end
    for (x, y) in sizes
        at = findfirst(steps) do s
            s isa Statement && s.dotted && s.name in b.active && is_array(b.types[s.name]) || return false
            of = Symbol[size_of(a) for a in s.args if a isa Symbol && is_array(b.types[a])]
            root(x) in of && root(y) in of
        end
        at === nothing && refuse("a loop with elementwise expressions over arrays whose sizes cannot be compared")
        s = steps[at]
        raw = fresh!(b, s.name)
        b.types[raw] = b.types[s.name]
        push!(b.active, raw)
        shaped_like!(b, raw, s.name)
        b.definitions[raw] = Statement(raw, s.f, s.ref, s.args, s.dotted)
        check = size_check(b, x, y)
        b.definitions[s.name] = Statement(s.name, check, GlobalRef(@__MODULE__, nameof(check)), Any[raw, x, y], false)
        splice!(steps, at:at, Any[b.definitions[raw], b.definitions[s.name]])
        get(b.parent, y, nothing) === x && (same[root(y)] = root(x))
    end
end

"""
Tell `b` what the pass or the statement `inner` has found out about the sizes of its own
arrays, for the way back. What it has found out about arrays from outside may not hold there.
"""
function keep_sizes!(b::Builder, inner::Builder)
    made = Set{Symbol}()
    each_step(s -> union!(made, (n for n in results_of(s) if is_array(b.types[n]))), inner.steps)
    isempty(made) && return
    outside = sort!(Symbol[x for x in keys(b.types) if !(x in made) && is_array(b.types[x])])
    for n in made
        like = size_name(inner, n)
        k = like in made ? findfirst(x -> size_name(inner, x) === like, outside) : nothing
        k === nothing || (like = size_name(b, outside[k]))
        like === n || (b.parent[n] = like)
    end
end

# --- a column is read where it stands ------------------------------------------------------

"Whether `f` only reads an array it is given, and hands on nothing of it."
only_reads(f) = any(g -> g === f, (sum, prod, maximum, minimum, dot, logsumexp, length, isempty, size, eachindex, firstindex, lastindex,
    getindex, copy, +, -, *, as_row, as_column, entries_of, row_sums, column_sums, totals_of_rows, totals_of_columns,
    logsumexp_of_rows, logsumexp_of_columns))
"The names in the expression `x` whose arrays its value may be, or that a call in it gets hold of."
handed(x) = Symbol[]
handed(x::Symbol) = Symbol[x]
function handed(x::Expr)
    # What a dot makes is new, and so is an entry `x[i]`. `(x, y)[1]` is the array `x`.
    x.head === :. && Meta.isexpr(last(x.args), :tuple) && return Symbol[]
    x.head === :ref && return handed(first(x.args) isa Symbol ? nothing : first(x.args))
    x.head === :call || return reduce(vcat, map(handed, x.args); init = Symbol[])
    f = first(x.args)
    f isa Symbol && startswith(String(f), '.') && return Symbol[]
    # These write into their first argument and read the others.
    adds = f isa GlobalRef && f.mod === @__MODULE__() && f.name in (:add_in_order!, :add_all!, :add_at!)
    reduce(vcat, map(handed, adds ? x.args[2:2] : x.args[2:end]); init = Symbol[])
end
or_a_view(T) = T <: Array ? Union{T,SubArray{eltype(T),ndims(T)}} : T
"The type of the array `x'` for an `x` of type `T`, or of the one that `x` is the `y'` of."
turned(T) = T <: Union{Adjoint,Transpose} ? fieldtype(T, :parent) : Union{Adjoint{<:Any,<:T},Transpose{<:Any,<:T}}
"""
Whether the step `s` runs no method of the author's with a view for an array, or with the array itself where another function stands for the one that the
kernel calls. `own_way_for` asks about the functions of `Base` that Julia's code hands the view on to, and this about what the step calls itself:
- a sum or a `logsumexp` over an axis is a function of this package, which calls the kernel's with `dims`;
- a product hands its arrays to `mul!`, two at a time in an order that goes by their sizes, and a row from behind: `y' * A` as `(A' * y)'`;
- a function of a library, such as `dot`.
"""
function gets_no_own_view(b::Builder, s::Statement)
    types = Any[atom_type(b, a) for a in s.args]
    given = map(or_a_view, types)
    over_an_axis = findfirst(over -> is_one_of(s.f, over), OVER_AN_AXIS)
    over_an_axis === nothing || return !any(T -> runs_an_own_reduction(b, over_an_axis, T), (only(types), only(given)))
    arrays = filter(T -> T <: AbstractArray, given)
    if s.f === (*) && length(arrays) > 1
        made = Base.promote_op(*, types...)
        # Of three factors and more, a product of two can hold other numbers than the result, and a number in front is one that `mul!` multiplies by.
        between, by = length(types) == 2 && made !== Union{} && isconcretetype(eltype(made)) ? (Array{eltype(made)}, Bool) : (Array, Number)
        factor = Union{between,arrays...,map(turned, arrays)...}
        any(rest -> runs_an_own_method(b, mul!, Any[between; factor; factor; rest]), (Any[], Any[by, by])) && return false
    end
    may_be_julias(Core.Typeof(s.f)) || !runs_an_own_method(b, s.f, given)
end
"""
Whether the column `A[:, j]` of the step `s` is the same through a `view`: no method of the author's can get that, and none of theirs
reads the column, or the entries of `A`, by which Julia's own copy and view come to theirs. `at_hand` is for `own_way_for`.
"""
function reads_as_julia(b::Builder, s::Statement, at_hand)
    T, index... = Any[atom_type(b, a) for a in s.args]
    any(places -> runs_an_own_method(b, getindex, Any[T; places]), (index, Any[Int], Any[Int for _ in 1:ndims(T)])) && return false
    !runs_an_own_method(b, view, Any[T; index]) && own_way_for(b, Base.promote_op(view, T, index...), b.types[s.name], at_hand) === nothing
end
"""
Read a column of a matrix through a `view` where no other name gets hold of it and nothing
writes into it from then on: a copy would cost as much as the step that reads it.

The steps were checked for methods of the author's with the copy, which the kernel has too. Where a method can
get the view, the copy stays.
"""
function read_in_place!(b::Builder, steps, results)
    stored = stored_arrays(steps)
    # A column of `columns`, or of what is handed back to it, is written before it is read.
    rests(m) = m isa Symbol && (!(m in stored) || is_columns(b, m))
    handed_on = Set{Symbol}(a for a in results if a isa Symbol)
    also!(list) = union!(handed_on, Symbol[a for a in list if a isa Symbol])
    each_step(steps) do s
        if s isa Statement
            s.dotted || only_reads(s.f) && does_as_named(b, s) && gets_no_own_view(b, s) || also!(is_one_of(s.f, (with_one_size, with_rows_of, with_columns_of)) ? s.args[1:1] : s.args)
        elseif s isa Written
            union!(handed_on, handed(s.expression))
        elseif s isa Loop
            also!(s.seeds); also!(s.body.results)
        elseif s isa Region
            also!(s.results)
        elseif s isa Choice
            also!(s.yes.results); also!(s.no.results)
        end
    end
    at_hand = packages_at_hand(b, steps)
    function views!(steps, inside = false)
        for (k, s) in enumerate(steps)
            # Written as they are, these would take a new array each time.
            if inside && s isa Statement && s.f === vec && atom_type(b, only(s.args)) <: AbstractMatrix && axes_of(b, only(s.args)) !== :full
                steps[k] = Statement(s.name, entries_of, GlobalRef(@__MODULE__, :entries_of), s.args, false)
            elseif s isa Statement && s.dotted && s.f === (^) && s.args[2] === 2 && eltype(b.types[s.name]) <: Real &&
                    eltype(atom_type(b, s.args[1])) <: Real && is_a_square(b, s.args[1])
                steps[k] = Statement(s.name, abs2, GlobalRef(Base, :abs2), s.args[1:1], true)
            end
            s isa Statement && s.f === getindex && any(a -> atom_type(b, a) === Colon, s.args) && rests(s.args[1]) && !(s.name in handed_on) &&
                reads_as_julia(b, s, at_hand) && (steps[k] = Statement(s.name, view, GlobalRef(Base, :view), s.args, false))
            s isa Loop && views!(s.body.steps, true)
            s isa Choice && (views!(s.yes.steps, inside); views!(s.no.steps, inside))
        end
    end
    views!(steps)
end

# --- the arrays of a pass on the way back --------------------------------------------------

"Whether `f` gives the same array again from the same arguments."
makes_again(f) = any(g -> g === f, NEVER_THROWS) || any(g -> g === f, MAY_THROW) ||
    any(g -> g === f, (muladd, with_one_size, with_rows_of, with_columns_of, of_kind, ifelse, max, min, copy, identity, convert,
        vec, adjoint, transpose, logsumexp_of_rows, logsumexp_of_columns, totals_of_rows, totals_of_columns))
"The column of the pass that the array `a` was written into, as the step that reads it, or `nothing`."
function stored_column(steps, a::Symbol)
    k = findfirst(s -> s isa Store && s.value === a && is_column(s), steps)
    k === nothing ? nothing : Statement(a, getindex, GlobalRef(Base, :getindex), Any[steps[k].array; steps[k].index], false)
end

"""
The number of entries of `a`, an array of a pass with one for each row or column of a matrix,
or a vector, computed by `rooms` in front of the loop. `nothing` where nothing there has that size.
"""
function length_before(w::Sweep, rooms, a::Symbol)
    b, s = w.b, get(w.b.definitions, a, nothing)
    s isa Statement && s.f === vec && length(s.args) == 1 && b.types[only(s.args)] <: AbstractMatrix && axes_of(b, only(s.args)) !== :full &&
        return length_before(w, rooms, only(s.args))
    same(x, y) = haskey(b.types, x) && size_name(b, x) === size_name(b, y)
    # In an order of its own, so that a kernel is always written in the same way.
    outside = sort!(Symbol[x for x in w.inside.before if haskey(b.types, x) && is_array(b.types[x]) && !(x in w.inside.loop.carried)])
    if s isa Statement && haskey(TOTALS, s.f)
        k = findfirst(x -> ndims(b.types[x]) == 2 && axes_of(b, x) === :full && same(x, only(s.args)), outside)
        return k === nothing ? nothing : step!(b, rooms, :n, size, outside[k], TOTALS[s.f] === :row ? 2 : 1)
    end
    ndims(b.types[a]) == 1 || return nothing
    k = findfirst(x -> ndims(b.types[x]) == 1 && same(x, a), outside)
    k === nothing ? nothing : step!(b, rooms, :n, length, outside[k])
end

# `vec` and `reshape` make a new array over the same memory, which takes bytes in every pass.
"The entries of `A`, a matrix with one row or one column, as a vector of its own."
ReactiveKernels.@traceable entries_of(A) = copy_entries!(zeros(eltype(A), length(A)), A)
"The vector `x` as a matrix with one row, or with one column."
ReactiveKernels.@traceable as_row(x) = copy_entries!(zeros(eltype(x), 1, length(x)), x)
ReactiveKernels.@traceable as_column(x) = copy_entries!(zeros(eltype(x), length(x), 1), x)
function copy_entries!(out, x)
    for i in 1:length(x)
        out[i] = x[i]
    end
    out
end
writes_first!(copy_entries!)
"Whether `a`, an array that the steps `made` of a pass give, takes a function that costs more than to read it."
function is_costly(b::Builder, made, a)
    s = a isa Symbol ? get(made, a, nothing) : nothing
    s isa Statement && is_array(b.types[a]) || return false
    any(f -> f === s.f, AGAIN) || is_one_of(s.f, (getindex, view, readonly_gather, copy, identity, vec, of_kind, with_one_size, with_rows_of, with_columns_of, muladd)) ||
        return true
    any(x -> is_costly(b, made, x), s.args)
end
"The step for `f(args...)`, put at the end of `steps`."
function step!(b::Builder, steps, base, f, args...)
    own = nested(b)
    name = write!(own, f, args...; base)
    append!(steps, own.steps)
    name
end
"The whole number `a` of a pass, computed by `rooms` in front of the loop, or `nothing` where it may differ."
function before!(w::Sweep, rooms, a)
    b = w.b
    a isa Symbol && !(a in w.inside.before && !(a in w.inside.loop.carried) && a !== w.inside.loop.position) || return a
    s = get(b.definitions, a, nothing)
    s isa Statement && !s.dotted && any(f -> f === s.f, (length, size, eachindex, lastindex, firstindex, (:), +, -, min, max)) || return nothing
    args = Any[before!(w, rooms, x) for x in s.args]
    nothing in args && return nothing
    own = nested(b)
    name = call!(own, s.f, s.ref, args; base = a)
    append!(rooms, own.steps)
    name
end
"""
Keep the array `a` of every pass of the loop `l` in the columns of one matrix with `n` rows.
`rooms` get the steps that make it in front of the loop, the pass writes into it, and the
steps that read it are handed back. `nothing` where it stays as it was.
"""
function keep_column!(w::Sweep, rooms, l::Loop, a::Symbol, n)
    b, T = w.b, eltype(w.b.types[a])
    shape = ndims(b.types[a]) == 1 ? copy : axes_of(b, a) === :row ? as_row : axes_of(b, a) === :column ? as_column : nothing
    isbitstype(T) && w.inside.depth == 1 && n !== nothing && shape !== nothing || return nothing
    room = step!(b, rooms, string(a, "_all"), columns, type_name(T), n, l.passes)
    # The author's `vec(a)` is that vector already; nothing may write into it.
    there = findfirst(s -> s isa Statement && s.f === vec && s.args == Any[a], w.inside.forward)
    flat = ndims(b.types[a]) == 1 ? a : there !== nothing ? w.inside.forward[there].name :
        step!(b, w.inside.forward, string(a, "_flat"), entries_of, a)
    push!(w.inside.forward, Store(room, flat, Any[ALL_ROWS, l.position], false))
    flat === a && return Any[Statement(a, getindex, GlobalRef(Base, :getindex), Any[room, ALL_ROWS, l.position], false)]
    back = Any[]
    column = step!(b, back, string(a, "_flat"), getindex, room, ALL_ROWS, l.position)
    push!(back, Statement(a, shape, GlobalRef(@__MODULE__, nameof(shape)), Any[column], false))
end

# --- `x .= value` for a vector that the statement itself has made ------------------------

"The function of an update such as `x .+= y`, `identity` for `x .= y`, or `nothing`."
function updates_all(head::Symbol)
    head === :(.=) && return identity
    text = String(head)
    length(text) > 2 && startswith(text, '.') && endswith(text, '=') || return nothing
    f = Symbol(text[2:prevind(text, end)])
    f in (:+, :-, :*, :/) ? getglobal(Base, f) : nothing
end
"Whether `name` stands for Julia's `f` in the module `m`."
is_julias(m::Module, name::Symbol, f) = isdefined(m, name) && getglobal(m, name) === f
is_filled(x::Expr) = updates_all(x.head) !== nothing && length(x.args) == 2

"""
`x .= value` gives the name `x` another vector instead of writing into the one it has.
Nobody can tell the two apart as long as no other name has that one, which is checked.
"""
function lower_fill!(b::Builder, s::Scope, ex::Expr)
    target, source = ex.args
    target isa Symbol || refuse("`", target, " ", ex.head, " …`: only a whole vector can be written at once")
    array = lower!(b, s, target)
    not_shared(b, s, target, array)
    f = updates_all(ex.head)
    f === identity || is_julias(s.mod, nameof(f), f) ||
        refuse("`", target, " ", ex.head, " …` in ", s.mod, ", where `", nameof(f), "` is not Julia's; write `", target, " .= ", target, " .", nameof(f), " …`")
    f === identity || refuse_late_write(b, s, Expr(:tuple, target, source))
    value = lower!(b, s, source)
    never(b, value) && refuse("what is written into all of `", target, "` always throws")
    still_named(s, target, array)
    # What is written may have given the array a second name.
    has_one_name(b, s, target, array)
    refuse_read_while_written(b, s, target, array, f === identity ? source : Expr(:., f, Expr(:tuple, target, source)))
    f === identity && isempty(under_the_dots(source)) && shows_while_written(b, array, value) &&
        refuse("`$source` in a write into all of `", target, "`: Julia writes one entry after the other, and each reads those before it. Let it show `copy(", target, ")`, which nothing writes into")
    f === identity ? refuse_an_own_fill(b, b.types[array], atom_type(b, value)) :
        (value = apply!(b, f, reference!(b, f), Any[array, value], true))
    foreach(n -> refuse_an_own_write(b, setindex!, b.types[array], eltype(atom_type(b, value)), fill(Int, n)...), unique((1, ndims(b.types[array]))))
    T, V = b.types[array], atom_type(b, value)
    if is_number(V)
        value = over_entries!(b, of_kind, array, value)
    else
        V <: AbstractArray && ndims(V) == ndims(T) && eltype(V) === eltype(T) || refuse("a write of a ", V, " into all of `", target, "`, a ", T)
        # The entries of a triangle, a range or a row `v'`, which is still one after `copy` and
        # computes in another way: `x * Inf` leaves out the zeros of a `Diagonal`.
        value = only(plain!(b, Any[value]))
        V <: Union{AbstractRange,RowVector} && (value = copied!(b, value))
        # Any other type whose copy is no plain array, such as a `Tridiagonal`. A `Symmetric` stores each of its numbers.
        # Julia calls neither `copy` nor `collect` here, so a method that is not its own for one of them does not run.
        if !(Base.promote_op(copy, atom_type(b, value)) <: Array && does_as_named(b, copy, atom_type(b, value)))
            is_active(b, value) ? V <: Union{LinearAlgebra.Symmetric,LinearAlgebra.Hermitian} || refuse("a write of a ", V, " into all of `", target, "`, a ", T) :
                does_as_named(b, collect, atom_type(b, value)) ? (value = write_instead!(b, collect, value)) :
                refuse("a write of a ", V, " into all of `", target, "`: `copy` and `collect` run methods for it that are not Julia's")
        end
        # What a dot or `collect` has just made is new. What a name has, two names would have after this.
        d, one_size = get(b.definitions, value, nothing), size_name(b, value) === size_name(b, array)
        d isa Statement && (d.dotted || d.f === collect && does_as_named(b, d)) && !any(a -> value in memory(b, a), held(s)) || (value = write!(b, copy, value; base = target))
        one_size || (value = write!(b, with_one_size, value, array, value; base = target))
        root = size_name(b, array)
        value === root || (b.parent[value] = root)
    end
    # Julia writes into the array that is there, which keeps its type.
    keep_maker!(b, value, array)
    s.names[target] = value
end
"""
Refuse a write into an `X` that Julia does as `f(x, v, at...)`, for a `v` and `at` of the types `V` and `at`, if that runs
a method of the author's. It may write something else, or into another entry.
"""
refuse_an_own_write(b::Builder, f, types...) = runs_an_own_method(b, f, Any[types...]) &&
    refuse("a write of a ", types[min(2, end)], " into an array runs a method of yours for `", nameof(f), "` here, which the gradient does not take")
"Refuse `x .= v`, which Julia does as `fill!` for a number and as `copyto!` for an array, if a method of the author's runs for that or for the dot."
function refuse_an_own_fill(b::Builder, X, V)
    refuse_an_own_write(b, is_number(V) ? fill! : copyto!, X, V)
    is_number(V) || refuse_an_own_write(b, Base.broadcastable, V)
    why = why_not_by_julias_dots(identity, Any[V], [false], code_around(b))
    why === nothing || refuse("a write of a ", V, " into a ", X, " with a dot", why)
    # What `copyto!` calls inside Julia, such as `unalias`.
    way = is_number(V) ? nothing : own_way(b, copyto!, typeof(identity), Any[X, V]; inner = true)
    way === nothing || refuse("a write of a ", V, " into a ", X, " may come to a method of yours for `", name_of(way), "`, which the gradient does not take")
end
"""
Refuse `x .= f.(y, Ref(x))`. Julia computes it entry by entry into `x`, so each entry reads the ones written before it.
It copies an array that stands under the dots itself, but none that something there holds: a `Ref`, a tuple, a list, the
rows of a matrix, a function written in place. Here all entries are computed from the old `x`.
"""
function refuse_read_while_written(b::Builder, s::Scope, target::Symbol, array, x)
    for a in under_the_dots(x)
        # A name for what holds the array has been refused as another value that shares it.
        a isa Expr && target in named_within!(Set{Symbol}(), a) || continue
        refuse_read_while_written(b, s, target, array, a)
        isempty(under_the_dots(a)) && still_holds(b, s, target, array, a) || continue
        refuse(Meta.isexpr(a, (:parameters, :kw)) ? "a keyword" : "`$a`", " under the dots of a write into all of `", target, "`: Julia writes one entry after the other, ",
            "and each reads those before it. `", target, " = …` computes all of them from the old `", target, "`")
    end
end
"What Julia runs over together in `x`, with the function of `f.(xs...)`: nothing where `x` is computed first."
function under_the_dots(x)
    x isa Expr || return Any[]
    x.head in (Symbol(".&&"), Symbol(".||")) && return x.args
    x.head === :comparison && return any(op -> op isa Symbol && startswith(String(op), '.'), x.args[2:2:end]) ? x.args[1:2:end] : Any[]
    of = operands_of_dots(x)
    of === nothing ? Any[] : x.head === :. ? Any[x.args[1]; of] : of
end
"Whether the value of `x` shows `array`, known as `target`, while Julia writes into it. `held` is what stands in a `Ref`, a tuple or a list."
function still_holds(b::Builder, s::Scope, target::Symbol, array, x; held = false)
    if x isa Expr
        x.head === :-> && return target in named_within!(Set{Symbol}(), x.args[2]) && !(target in named_within!(Set{Symbol}(), x.args[1]))
        x.head in (:tuple, :vect, :parameters) && return any(a -> still_holds(b, s, target, array, a; held = true), x.args)
        # A keyword of a dotted call is handed on whole.
        x.head in (:kw, :(=)) && return still_holds(b, s, target, array, x.args[2]; held = true)
    end
    x isa Union{Symbol,Expr} || return false
    before, loop = mark(b), b.as_a_loop
    try
        Meta.isexpr(x, :call, 2) && operands_of_dots(x) === nothing && first(callee(b, copy(s), x.args[1])) === Ref && return still_holds(b, s, target, array, x.args[2]; held = true)
        a = lower!(b, copy(s), x)
        T = a isa LawMethod ? Any : atom_type(b, a)
        (is_number(T) || !held && T <: AbstractArray{<:Number} && (is_copied_first(T) || reads_above(b, a, array))) && return false
        !isdisjoint(memory(b, a), delete!(memory(b, array), :elsewhere))
    catch e
        # The call as a whole is taken, though this part of it alone is not: nothing tells that it is read before.
        e isa GradientError || rethrow()
        true
    finally
        take_back!(b, before)
        b.as_a_loop = loop
    end
end
# Julia asks `dataids` whether an array shows another one. Before 1.12 a `Symmetric` did not tell. Nor does a triangle, which
# reads in each place only what stands there.
is_copied_first(T) = T <: Array || T <: LinearAlgebra.AbstractTriangular && isconcretetype(T) && fieldtype(T, 1) <: Array || which(Base.dataids, Tuple{T}) !== which(Base.dataids, Tuple{AbstractArray}) &&
    all(X -> !(X isa Type && X <: AbstractArray) || is_copied_first(X), Base.unwrap_unionall(T).parameters)
"Whether `value` without a dot shows `array` in a way of its own while Julia writes it there. A `Symmetric` gives the same as one of the old array."
function shows_while_written(b::Builder, array, value)
    V = atom_type(b, value)
    V <: AbstractArray && !is_copied_first(V) && !(V <: Union{LinearAlgebra.Symmetric{<:Any,<:Array},LinearAlgebra.Hermitian{<:Any,<:Array}}) &&
        !isdisjoint(memory(b, value), delete!(memory(b, array), :elsewhere))
end
# `Symmetric(X)` reads what stands above the diagonal of `X`, and Julia writes that of a column after all that reads it.
function reads_above(b::Builder, a, array)
    d = get(b.definitions, a, nothing)
    d isa Statement && is_one_of(d.f, (LinearAlgebra.Symmetric, LinearAlgebra.Hermitian)) && first(d.args) === array && all(==(QuoteNode(:U)), d.args[2:end])
end
# Julia writes into the array that `name` had before it computed what is written.
still_named(s::Scope, name::Symbol, array) = s.names[name] === array ||
    refuse("a write into `", name, "` whose value sets `", name, "`; do that on a line of its own")
"""
`lower!` of each of `args`, in their order. What runs them has hold of the values of those before while the next
one runs, and of `held`, as of what a `let` hides: `x[(x .*= 2; 1)] = v` writes into the array that `x` named first.
"""
lower_each!(b::Builder, s::Scope, args, held = Any[]) = lower_each!(a -> lower!(b, s, a), s, args, held)
function lower_each!(lower_one!, s::Scope, args, held = Any[])
    before, lowered = length(s.hidden), Any[]
    append!(s.hidden, held)
    try
        for a in args
            push!(lowered, lower_one!(a))
            push!(s.hidden, last(lowered))
        end
    finally
        resize!(s.hidden, before)
    end
    lowered
end
"""
Refuse `x .* (x .= v)`: `x .= v` gives the name `x` another vector here, while in Julia the first
`x` is the same array and shows what is written after it was named. Julia computes `x .* 2` in
`(x .* 2) .+ y` with the sum, so there it reads what `y` has written into single entries as well.
"""
function refuse_late_write(b::Builder, s::Scope, ex::Expr)
    ex.head in (:call, :., :tuple, :vect, :vcat, :hcat, :ref, :row, :comparison, :string) || return
    dots = operands_of_dots(ex)
    args = something(dots, ex.args)
    args, by_position = in_order(args)
    if ex.head === :call
        one, other = args[1:by_position], args[by_position+1:end]
        (sets_what_is_read(b, s, one, other) || sets_what_is_read(b, s, other, one)) &&
            refuse("`", ex, "`, where an operand by position or by keyword sets or writes into what the other kind reads; do that on a line of its own")
    end
    for k in 2:length(args)
        written = written_by(written_names!, b, s, args[k], args[1:k-1])
        isempty(written) && continue
        late, written = shown(b, s, written_by(filled_names!, b, s, args[k], args[1:k-1])), shown(b, s, written)
        any(args[1:k-1]) do a
            !isdisjoint(shown(b, s, handed(a)), late) ||
                dots !== nothing && operands_of_dots(a) !== nothing && !isdisjoint(shown(b, s, read_with_dots(b, s, a)), written)
        end && refuse("`", ex, "`, which writes into an array that stands before the write as an operand; write into it on a line of its own")
    end
end
"The operands as they are lowered one after the other, those by keyword last, and how many stand by position."
function in_order(args)
    by_position, by_keyword = Any[], Any[]
    for a in args, x in (Meta.isexpr(a, :parameters) ? a.args : (a,))
        named = Meta.isexpr(x, :kw, 2)
        push!(named || Meta.isexpr(a, :parameters) ? by_keyword : by_position, named ? x.args[2] : x)
    end
    [by_position; by_keyword], length(by_position)
end
# The core's record of `f(k = a, b)`, where Julia takes `a` before `b`, reads `f(b; k = a)`.
function sets_what_is_read(b::Builder, s::Scope, some, others)
    set = Set{Symbol}()
    foreach(a -> (union!(set, written_by(written_names!, b, s, a)); union!(set, assigned_names!(Symbol[], a))), some)
    !isempty(set) && !isdisjoint(shown(b, s, set), shown(b, s, named_within!(Set{Symbol}(), others)))
end
named_within!(names, x) = names
named_within!(names, x::Symbol) = push!(names, x)
named_within!(names, x::Union{Expr,Vector}) = (foreach(a -> named_within!(names, a), x isa Expr ? x.args : x); names)
"The names of the source in `names`, each in a tuple of its own, and all arrays whose memory their values show: `z = x` is a second name for one."
function shown(b::Builder, s::Scope, names)
    all = Set{Any}((n,) for n in names)
    for n in names, part in pieces(get(s.names, n, nothing))
        union!(all, memory(b, part))
    end
    # Nothing writes into what no step here has made.
    delete!(all, :elsewhere)
end
"The operands of a call with a dot, `f.(a, b)` or `a .+ b`, or `nothing`."
operands_of_dots(x) = nothing
function operands_of_dots(x::Expr)
    x.head === :. && length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple) && return x.args[2].args
    f = x.head === :call ? first(x.args) : nothing
    f isa GlobalRef && (f = f.name)
    f isa Symbol && startswith(String(f), '.') && length(String(f)) > 1 ? x.args[2:end] : nothing
end
"The names whose arrays a call with dots reads when it is computed, with the dots that stand in it."
function read_with_dots(b::Builder, s::Scope, x)
    of = operands_of_dots(x)
    of === nothing || return reduce(vcat, Any[read_with_dots(b, s, a) for a in of]; init = Symbol[])
    # An entry of a tuple can be an array. One of an array of numbers is a number, read at once.
    n = Meta.isexpr(x, :ref) ? first(x.args) : nothing
    n isa Symbol && haskey(s.names, n) && !(s.names[n] isa Symbol && atom_type(b, s.names[n]) <: AbstractArray{<:Number}) ? Symbol[n] : handed(x)
end
"The names that `x` writes into, as a whole or by the entry."
written_names!(names, x) = names
function written_names!(names, x::Expr)
    x.head in (:->, :function, :quote) && return names
    if !isempty(x.args) && (is_filled(x) || (x.head === :(=) || updates(x.head) !== nothing) && is_entry(x.args[1]))
        to = x.args[1]
        while Meta.isexpr(to, (:ref, :(::)))
            to = to.args[1]
        end
        to isa Symbol && push!(names, to)
    end
    foreach(a -> written_names!(names, a), x.args)
    names
end
"""
The names that the operand `x` writes into, by `names!`. In `(y = z; y[1] = 2.0; 1.0)` it writes into a name that it gives
itself, or that one of the operands `before` it gives. What that one stands for is known only later, and it can be any array
that these operands name.
"""
function written_by(names!, b::Builder, s::Scope, x, before = Any[])
    names, parts = names!(Set{Symbol}(), x), Any[before..., x]
    any(a -> gives_one_of(names, a), parts) || return names
    shows_memory(n) = haskey(s.names, n) && any(part -> !isempty(memory(b, part)), pieces(s.names[n]))
    union!(names, filter!(shows_memory, named_within!(Set{Symbol}(), parts)))
end
gives_one_of(names, x) = false
function gives_one_of(names, x::Expr)
    x.head in (:->, :function, :quote) && return false
    x.head === :(=) && !isdisjoint(names_bound(x), names) || any(a -> gives_one_of(names, a), x.args)
end
"Refuse a write into all of `array`, known as `name`, unless the statement made it and no other value shows its memory."
function not_shared(b::Builder, s::Scope, name::Symbol, array)
    # An earlier `x .= w` may have checked the size of what it made: that is one array under two names.
    d = get(b.definitions, array, nothing)
    made = d isa Statement && d.f === with_one_size && first(d.args) isa Symbol ? first(d.args) : array
    column_of(b, array) === nothing && own_array(b, name, made; but = array)
    shows_nowhere(b, name, array)
    has_one_name(b, s, name, array)
end
function has_one_name(b::Builder, s::Scope, name, array, why = "which another value may share")
    mine = memory(b, array)
    count(part -> !isdisjoint(memory(b, part), mine), Iterators.flatten(map(pieces, held(s)))) == 1 || refuse("a write into `", name, "`, ", why)
end
"The values that the names have here, those that a `let` hides included."
held(s::Scope) = Any[collect(values(s.names)); s.hidden]
"""
The names of all arrays whose memory the value `a` may show: its own, what it is a view of, those
in a tuple or a law. `:elsewhere` stands for what no step here has made. A write into one of two
values can show in the other only if they have a name in common.
"""
function memory(b::Builder, a, found = Set{Symbol}())
    if !(a isa Symbol)
        foreach(x -> x !== a ? memory(b, x, found) : is_array(atom_type(b, a)) && push!(found, :elsewhere), pieces(a))
        return found
    end
    (isbitstype(get(b.types, a, Nothing)) || a in found) && return found
    push!(found, a)
    d = get(b.definitions, a, nothing)
    (d === nothing || makes_new(b, d)) && return found
    if d isa Union{Choice,Region}
        k = findfirst(==(a), d.names)
        foreach(x -> memory(b, x, found), d isa Choice ? (d.yes.results[k], d.no.results[k]) : (d.results[k],))
    elseif d isa Statement && is_one_of(d.f, (with_one_size, with_rows_of, with_columns_of))
        # What checks a size hands on its first argument.
        memory(b, first(d.args), found)
    else
        d isa Statement && any(f -> f === d.f, (vec, view, readonly_gather, reshape, adjoint, transpose, identity, getindex, getproperty)) && does_as_named(b, d) ||
            push!(found, :elsewhere)
        foreach(x -> memory(b, x, found), names_read((d,)))
    end
    found
end
"Whether the step `d` gives an array that shows nothing of what the step reads."
makes_new(::Builder, d) = false
makes_new(::Builder, d::Written) = d.new
function makes_new(b::Builder, d::Statement)
    only_numbers_in(b.types[d.name]) || return false
    d.dotted && return true
    # `+x` is `x`. So is `sum([x])`, and an entry of a list or a tuple of arrays is one of them.
    is_one_of(d.f, (+, *)) && length(d.args) == 1 && return false
    all(a -> holds_no_array(atom_type(b, a)), d.args) || return false
    (only_reads(d.f) || d.f in MAKES_NEW || any(f -> f === d.f, OWN_MEMORY) || any(f -> f === d.f, MAKES_ARRAY)) && does_as_named(b, d)
end
holds_no_array(T) = isbitstype(T) || only_numbers_in(T) || T <: Union{Type,LinearAlgebra.Factorization}
"""
Which of the values `of` are arrays whose memory another value may show: another one of them, one
of `beside`, what no step here has made, or one that `shared!` was told of.
"""
function not_alone(b::Builder, of, beside)
    each, rest = Any[memory(b, a) for a in of], Set{Symbol}((:elsewhere,))
    foreach(a -> memory(b, a, rest), beside)
    union!(rest, (only(d.args) for d in values(b.definitions) if d isa Statement && d.f === shares))
    Int[j for j in eachindex(of) if is_array(atom_type(b, of[j])) &&
        (!isdisjoint(each[j], rest) || any(k -> k != j && !isdisjoint(each[j], each[k]), eachindex(of)))]
end
"What `a` is made of: the parts of a tuple, the parameters of a law, or `a` itself."
pieces(a) = Any[a]
pieces(p::Parts) = reduce(vcat, map(pieces, p.atoms); init = Any[])
"The names that `x` writes into as a whole."
filled_names!(names, x) = names
function filled_names!(names, x::Expr)
    x.head in (:->, :function, :quote) && return names
    is_filled(x) && x.args[1] isa Symbol && push!(names, x.args[1])
    foreach(a -> filled_names!(names, a), x.args)
    names
end
