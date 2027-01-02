# Julia's map and folds make a Generator in their implementation. Instead of
# passing an active iterator from one step to the next, write what each step
# does with the entries. Only dense vectors have the indexing used here.
moving_vector(b, x) = x isa Symbol && is_active(b, x) && atom_type(b, x) <: Vector{<:Base.IEEEFloat}
# Even a value of type typeof(abs2) can come from a branch that throws.
# Only replace the operand if no step of the kernel computes it.
function mapper_or_operator(b, a)
    g = a isa GlobalRef ? (isconst(a.mod, a.name) ? getglobal(a.mod, a.name) : nothing) :
        a isa Symbol ? get(b.bindings, a, nothing) : a
    g isa Function && Base.issingletontype(typeof(g)) ? g : nothing
end
fold_mapping(g) = g === identity || g === abs || g === abs2

# A method on the generator or the zip can change which entries a map reads,
# even where neither the map nor the scalar function has a method of the author's.
function checked_generator(b, G, vectors)
    foreach(T -> steps_through(b, T), vectors)
    if length(vectors) > 1
        refuse_an_own_step(b, zip, vectors)
        object_of_julias(b, steps_through(b, Iterators.Zip{Tuple{vectors...}}), G)
    end
    refuse_an_own_step(b, Base.Generator, Any[G, vectors...])
    I = Base.promote_op(Base.Generator, G, vectors...)
    I <: Base.Generator && isconcretetype(I) || refuse("a Generator of unknown type in a map or fold")
    object_of_julias(b, steps_through(b, I), G)
end

function over_vector!(b, f, args, types)
    length(args) >= 2 && moving_vector(b, last(args)) || return nothing
    x, T = last(args), last(types)
    if f === map
        # A map stops at the shortest vector. A dot may repeat a short one.
        # With one vector, even in several positions, the axes agree by construction.
        vectors = args[2:end]
        all(a -> a === x, vectors) || return nothing
        G = first(types)
        g = mapper_or_operator(b, first(args))
        g === nothing && return nothing
        Base.moduleroot(parentmodule(g)) === Base || return nothing
        entries = eltype.(types[2:end])
        R = Base.promote_op(g, entries...)
        isconcretetype(R) && R <: Base.IEEEFloat && Base.promote_op(map, types...) === Vector{R} || return nothing
        has_reverse(b, g, vectors, entries, true) || return nothing
        refuse_an_own_method(b, g, entries)
        refuse_an_own_way(b, map, G, types[2:end])
        I = checked_generator(b, G, types[2:end])
        refuse_an_own_way(b, collect, G, Any[I, T])
        note_types!(b, f, args, false)
        return apply!(b, g, reference!(b, g), vectors, true)
    end

    mapped = f === mapfoldl || f === mapfoldr
    length(args) == (mapped ? 3 : 2) || return nothing
    g = mapped ? mapper_or_operator(b, first(args)) : identity
    op = mapper_or_operator(b, args[end-1])
    fold_mapping(g) && (op === (+) || op === (-) || op === (*)) || return nothing
    right = f === foldr || f === mapfoldr
    G, O = typeof(g), typeof(op)
    refuse_an_own_way(b, f, G, Any[T, O])
    refuse_an_own_step(b, right ? mapfoldr : mapfoldl, Any[G, O, T])
    impl = right ? Base.mapfoldr_impl : Base.mapfoldl_impl
    refuse_an_own_step(b, impl, Any[G, O, Base._InitialValue, T])
    if right
        # Julia 1.10 reverses after taking the Generator apart. Julia 1.12
        # wraps the reversed iterator in it. Both iterate over the Reverse.
        refuse_an_own_step(b, Base.FlipArgs, Any[O])
        refuse_an_own_step(b, Base._reverse_iter, Any[T])
        refuse_an_own_step(b, Iterators.reverse, Any[T])
        refuse_an_own_step(b, Iterators.Reverse, Any[T])
        R = Base.promote_op(Base._reverse_iter, T)
        R === Iterators.Reverse{T} || return nothing
        object_of_julias(b, R, G)
        checked_generator(b, G, Any[R])
    end
    checked_generator(b, G, Any[T])
    note_types!(b, f, args, false)
    ordered_fold!(b, x, g, op, right)
end

# Let Julia raise its own empty-reduction error, which differs across Julia versions.
@inline function subtraction_count(n, T)
    n == 0 && Base.reduce_empty(-, T)
    n
end
@inline function taken_count(n, k)
    k < 0 && throw(ArgumentError("Take length must be nonnegative"))
    min(n, k)
end

# Each pass combines exactly two numbers in the written order. The first
# passes its entry on by itself, even for -0.0, and a one-entry fold never
# runs the operator. The initial value is read only for an empty fold.
function ordered_fold!(b, x, g, op, right, limit = nothing)
    T = eltype(atom_type(b, x))
    refuse_an_own_method(b, g, Any[T])
    refuse_an_own_method(b, op, Any[T, T])
    refuse_an_own_inside(b, op, Any[T, T], false, true)
    region_of!(b, [:total]) do outer
        outer.apart = true
        n, entry = each_entry!(outer, x)
        limit === nothing || (n = write!(outer, taken_count, n, limit))
        op === (-) && (n = write!(outer, subtraction_count, n, type_name(T)))
        seed = op === (*) ? one(T) : zero(T)
        only(loop!(outer, n, [:total], Any[seed]) do inner, i, inside
            k = right ? write!(inner, +, write!(inner, -, n, i), 1) : i
            a = entry(inner, k, :entry)
            term = g === identity ? a : apply!(inner, g, reference!(inner, g), Any[a], false)
            scope = Scope(Dict(:term => term, :total => only(inside)), Base)
            rest = Expr(:call, reference!(inner, op), (right ? (:term, :total) : (:total, :term))...)
            Any[choice!(inner, scope, write!(inner, ==, i, 1), :term, rest)]
        end)
    end
end

# A directly summed iterator. A local binding can hide Iterators.map.
function sum_of_iterator!(b, s, ex)
    b.forward && Meta.isexpr(ex, :call) && length(ex.args) in (2, 3) || return nothing
    head = first(ex.args)
    f = if Meta.isexpr(head, :., 2) && head.args[2] isa QuoteNode
        owner = module_of(s, head.args[1])
        owner === nothing ? nothing : named_constant(s, GlobalRef(owner, head.args[2].value))
    else
        named_constant(s, head)
    end
    f === Iterators.map || f === Iterators.take || f === skipmissing || return nothing
    length(ex.args) == (f === skipmissing ? 2 : 3) || return nothing
    all(a -> a isa Union{Symbol,GlobalRef,Int,Function}, ex.args[2:end]) || return nothing
    args = Any[lower!(b, s, a) for a in ex.args[2:end]]
    x = f === Iterators.map ? last(args) : first(args)
    moving_vector(b, x) || return nothing
    types = Type[atom_type(b, a) for a in args]
    T = atom_type(b, x)
    g = f === Iterators.map ? mapper_or_operator(b, first(args)) : identity
    fold_mapping(g) || return nothing
    limit = f === Iterators.take ? last(args) : nothing
    limit === nothing || last(types) === Int || return nothing
    runs_an_own_method(b, f, types) && return nothing
    f === Iterators.take && refuse_an_own_step(b, Iterators.Take, types)
    f === skipmissing && refuse_an_own_step(b, Base.SkipMissing, types)
    I = Base.promote_op(f, types...)
    isconcretetype(I) && !runs_an_own_method(b, sum, Any[I]) || return nothing
    why = why_it_writes(b, f, args, false)
    why === nothing || refuse(show_call(head, false), why)
    refuse_an_own_way(b, sum, typeof(g), Any[I, T])
    object_of_julias(b, steps_through(b, I), typeof(g))
    steps_through(b, T)
    note_types!(b, f, args, false)
    # Base.mapreduce over SkipMissing delegates to the original array if
    # its element type excludes Missing. Keep its pairwise reduction.
    if f === skipmissing
        # SkipMissing goes straight to _mapreduce, bypassing sum(::Vector).
        refuse_an_own_method(b, sum, Any[T])
        return apply!(b, sum, GlobalRef(Base, :sum), Any[x], false)
    end
    f === Iterators.map && checked_generator(b, typeof(g), Any[T])
    ordered_fold!(b, x, g, +, false, limit)
end
