# Some values have another type here than in Julia, with the same numbers in them: `2.0 * S` of a symmetric matrix `S` is
# a plain matrix here, and the triangle of a factorization can lie over the other one, transposed. The rules need the numbers
# alone. Whoever asks for the type gets Julia's: `typeof(x)`, `x isa T`, and Julia itself, which picks a method by it.

"The type of the value `a` in Julia, or one above it where Julia's does not follow from the types of the operands."
julias_type(b::Builder, a) = atom_type(b, a)
julias_type(b::Builder, a::Symbol) = get(b.julias, a, b.types[a])
julias_type(b::Builder, p::Parts) = type_of_parts(p, Any[julias_type(b, a) for a in p.atoms])
has_another_type(b::Builder, a) = !isempty(b.julias) && any(x -> haskey(b.julias, x isa Column && is_its_own(b, x) ? x.each : x), pieces(a))
# The column that the cell of a plate is given. One that the cell makes of it is a vector.
julias_type(b::Builder, a::Column) = is_its_own(b, a) ? eltype(julias_type(b, a.each)) : a.T
is_its_own(b::Builder, a::Column) = a.T === eltype(b.types[a.each])

const OF_ARRAYS = Union{AbstractArray,LinearAlgebra.Factorization}
const NAMES_ITS_PARTS = Union{Symmetric,Hermitian,LinearAlgebra.AbstractTriangular,Diagonal,LinearAlgebra.Factorization}
"Note which type `value`, the result of the author's call `f(args...)`, has in Julia. `before` is the number of steps there were before that call."
function note_julias_type!(b::Builder, f, args, dotted::Bool, value, before::Int)
    # Such as an object of the author's that holds an array of another type.
    value isa Symbol || return value
    T, others = b.types[value], any(a -> has_another_type(b, a), args)
    T <: OF_ARRAYS || others || return value
    # The body of a function of the author's, which was read, has noted a type too.
    J = others || haskey(b.julias, value) || T <: NAMES_ITS_PARTS || any(a -> a isa Symbol && julias_type(b, a) <: NAMES_ITS_PARTS, args) ?
        type_in_julia(f, args, Any[julias_type(b, a) for a in args], dotted) : T
    J === Union{} && (J = T)
    known = get(b.julias, value, T)
    # Its steps can say more than Julia knows of the whole call.
    J === known || known <: J && !dotted && !runs_julias_code(f, Any[julias_type(b, a) for a in args]) && return value
    is_number(T) && J !== T && refuse("`", nameof_called(Any[Core.Typeof(f)]), "` gives a ", J, " in Julia, and a ", T, " for what the gradient keeps")
    # A step that was there before can stand for two calls whose results have different types in Julia.
    any(s -> value in results_of(s), @view b.steps[min(before, end)+1:end]) || (J = one_of(known, J))
    in_julia!(b, value, J)
end
"Note that `value` is a `J` in Julia."
in_julia!(b::Builder, value::Symbol, J) = (J === b.types[value] ? delete!(b.julias, value) : (b.julias[value] = J); value)
"Whether each method that a call of `f` with operands of the `types` can run is one of Julia's or of this package."
runs_julias_code(f, types) = all(Iterators.product(map(Base.uniontypes, types)...)) do each
    found = Base._methods_by_ftype(Tuple{Core.Typeof(f),each...}, -1, Base.get_world_counter())
    found isa Vector && all(m -> is_read_on(m.method.module), found)
end
"The type of what has the type `S` or `T`: one above both where there are many."
one_of(S, T) = (both = Union{S,T}; length(Base.uniontypes(both)) > 4 ? typejoin(S, T) : both)
type_in_julia(f, args, types, dotted) = dotted ? Base.promote_op(with_dots, Core.Typeof(f), types...) :
    f === getproperty && args[2] isa QuoteNode ? Base.promote_op(with_property, types[1], Val{args[2].value}) : Base.promote_op(f, types...)
with_property(x, ::Val{name}) where {name} = getproperty(x, name)
"The same for a value `name` that is one of `atoms`, as after a branch."
function note_julias_type!(b::Builder, name::Symbol, atoms)
    any(a -> has_another_type(b, a), atoms) || return
    b.julias[name] = mapreduce(a -> julias_type(b, a), one_of, filter(a -> !never(b, a), collect(Any, atoms)))
    nothing
end

"The answer to the author's call `f(args...)` where that is known from the types which `args` have in Julia, or `nothing`. Refuses it where another method runs with them."
function known_from_julias_types(b::Builder, f, args, dotted::Bool)
    any(a -> has_another_type(b, a), args) || return nothing
    here, types = Any[atom_type(b, a) for a in args], Any[julias_type(b, a) for a in args]
    if dotted
        # `2.0 * S` is made by dots here, and in Julia it is a matrix of its own.
        made = Bool[is_made_by_dots(b, a) && !has_another_type(b, a) for a in args]
        for each in Iterators.product(map(Base.uniontypes, types)...)
            why = why_its_dots_write(f, collect(Any, each), made, code_around(b))
            why === nothing || refuse("`", nameof_called(Any[Core.Typeof(f)]), ".` of a ", join(each, ", a "), why)
            refuse_an_own_way(b, broadcast, Core.Typeof(f), with_what_they_hold(collect(Any, each)))
        end
        return nothing
    end
    if f === typeof
        isconcretetype(types[1]) || refuse("`typeof` of a value whose type does not follow from the types of the operands")
        note_types!(b, f, args, dotted)
        return reference!(b, types[1])
    elseif f === isa && here[2] isa DataType && here[2] <: Type
        T = only(here[2].parameters)
        types[1] <: T && return answered!(b, true, args[1])
        typeintersect(types[1], T) === Union{} && return answered!(b, false, args[1])
        refuse("`isa` of a value whose type does not follow from the types of the operands")
    elseif f === eltype && length(args) == 1 && eltype(types[1]) !== eltype(here[1])
        # What `eachcol(X)` runs over.
        isconcretetype(types[1]) || refuse("`eltype` of a value whose type does not follow from the types of the operands")
        refuse_another_method(b, f, here, types)
        return reference!(b, eltype(types[1]))
    elseif f in (parent, getproperty, getfield) && !(isconcretetype(types[1]) && Base.typename(here[1]) === Base.typename(types[1]))
        refuse("a part of what is a ", types[1], " in Julia, which the gradient keeps as a ", here[1])
    end
    refuse_another_method(b, f, here, types)
    # Julia computes `x' * X` as `(X' * x)'`.
    f isa Function && foreach(g -> refuse_an_own_way(b, g, typeof(identity), with_what_they_hold(types)), f === (*) ? (f, adjoint, transpose) : (f,))
    nothing
end
"`name`, the result of a step that hands `value` on as it is, with the size and the type of `value`."
function handed_on!(b::Builder, name::Symbol, value)
    value isa Symbol && is_array(b.types[value]) && shaped_like!(b, name, value)
    note_julias_type!(b, name, (value,))
    name
end
"The `types` that operands have in Julia, with those that Julia's code comes to in them: the matrix under a triangle or a view, and the columns of `eachcol(X)`."
with_what_they_hold(types) = unique(Any[types; [N for T in types for N in (named_in(T)..., eltype(T)) if N isa DataType && N <: AbstractArray && any(P -> P isa Type && P <: NAMES_ITS_PARTS, named_in(N))]])
"The answer to a question about the type of `a`, once `a` is through: Julia computes `a` first, which can throw."
answered!(b::Builder, answer::Bool, a) = foldl((answer, x) -> can_have_thrown(b, whole(x)) ? write!(b, after, answer, x; base = :answer) : answer, leaves(a); init = answer)
"Whether a step that `a` needs can throw, also one that stands before the arm or the loop which `b` writes."
function can_have_thrown(b::Builder, a)
    throws(s) = can_throw(b, s) && !reads_own_entry(b, s)
    any(throws, live(Block(b.steps, Any[a]))) && return true
    open, seen = Any[a], Set{Symbol}()
    while !isempty(open)
        name = pop!(open)
        name isa Symbol && !(name in seen) || continue
        push!(seen, name)
        s = get(b.definitions, name, nothing)
        # What a loop carries, or comes out of the branch of a plate, has no step here. An input has none either, and Julia's type.
        s === nothing && haskey(b.julias, name) && return true
        (s === nothing || s isa AnyOrder) && continue
        throws(s) && return true
        append!(open, names_read((s,)))
    end
    false
end
"""
Refuse the call `f(xs...)` where the author has a method that runs with operands of one of the two lists of `types` alone, or
where Julia has none for a type that an operand can have there.
"""
function refuse_another_method(b::Builder, f, here, types)
    chosen(types) = (callee = Tuple{Core.Typeof(f),types...}; Base._methods_by_ftype(callee, -1, Base.get_world_counter()))
    ran = chosen(here)
    for each in Iterators.product(map(Base.uniontypes, types)...)
        runs = chosen(each)
        ran isa Vector && runs isa Vector || refuse("a call of `", nameof_called(Any[Core.Typeof(f), here...]), "` whose method does not follow from the types of its operands")
        same(m) = length(ran) == 1 && m.method === only(ran).method && (m.sparams == only(ran).sparams || !reads_its_parameters(m.method))
        any(m -> m.fully_covers, runs) && (all(same, runs) || all(m -> is_read_on(m.method.module), [ran; runs])) ||
            refuse("`", nameof_called(Any[Core.Typeof(f), here...]), "` is given a ", join(each, ", a "), " in Julia, which the gradient keeps as a ", join(here, ", a "),
                isempty(runs) ? ", for which Julia has no method" : ", for which another method runs")
    end
end
"Whether the code of `m` asks for one of its type parameters, as `f(x::T) where {T} = zero(T)` does."
reads_its_parameters(m::Method) = !isdefined(m, :source) || any(is_parameter_in, Base.uncompressed_ast(m).code)
is_parameter_in(x) = x isa Core.ReturnNode ? isdefined(x, :val) && is_parameter_in(x.val) : x isa Core.GotoIfNot ? is_parameter_in(x.cond) :
    x isa Expr && (x.head === :static_parameter || any(is_parameter_in, x.args))
"""
Ask about the call `f(first..., xs...; keywords...)` of the author's that the gradient writes as another one: refuse it where
Julia runs a method of the author's on its way, or another one than the types here show. `first` are types, `xs` values, and
`keywords` names with their values.
"""
function ask_as_julia_runs(b::Builder, f, first, xs; keywords = ())
    any(a -> has_another_type(b, a), Any[xs; map(last, collect(keywords))]) || return
    function whole_call(type)
        types = Any[first; Any[type(b, a) for a in xs]]
        isempty(keywords) ? types : Any[NamedTuple{map(k -> k.first, keywords),Tuple{(type(b, k.second) for k in keywords)...}}, Core.Typeof(f), types...]
    end
    here, types = whole_call(atom_type), whole_call(julias_type)
    g = isempty(keywords) ? f : Core.kwcall
    here == types || refuse_another_method(b, g, here, types)
    # A read of one entry or one column asks for each method on its way itself. One of several entries runs over them in Julia.
    f === getindex && all(T -> T <: Integer, @view types[2:end]) && return
    # Such as a `mapreduce` of the author's, which Julia's `sum` runs.
    G, xs = f in ADDING_UP && !isempty(first) ? (only(first), types[end-length(xs)+1:end]) : (typeof(identity), types)
    foreach(each -> refuse_an_own_way(b, f, G, with_what_they_hold(collect(Any, each))), Iterators.product(map(Base.uniontypes, xs)...))
end

# These ask an array for its size and the type of its entries alone, which the matrix that is kept has too.
const ASKS_FOR_THE_SIZE = Any[size, length, axes, ndims, isempty, firstindex, lastindex, eltype]
"""
`f(args...)` as one step. Its answer can follow from the type of an operand, as those of `issymmetric(X)` and `eachindex(X)` do.
So where no rule stands for the call, it gets the operands in the types that they have in Julia, and a function of the author's is
read, so that each of its steps is asked.
"""
function call_whole!(b::Builder, f, ref, args, dotted::Bool)
    entry(T) = dotted && T <: AbstractArray ? eltype(T) : T
    here, types = Any[entry(atom_type(b, a)) for a in args], Any[entry(julias_type(b, a)) for a in args]
    here == types || any(g -> g === f, ASKS_FOR_THE_SIZE) || any(a -> is_active(b, a), args) && !is_discrete(Base.promote_op(f, here...)) ||
        return with_julias_types!(b, f, ref, args, dotted, here, types)
    call!(b, f, ref, args; dotted)
end
function with_julias_types!(b::Builder, f, ref, args, dotted::Bool, here, types)
    dotted && refuse(show_call(ref, true), " is given a ", join(types, ", a "), " in Julia, which the gradient keeps as a ", join(here, ", a "))
    runs_julias_code(f, types) && return call!(b, f, ref, Any[in_its_julias_type!(b, f, a) for a in args])
    value = opened!(b, f, ref, args, false; whole_too = true)
    value === nothing && refuse(show_call(ref, false), " may ask for the type of what it is given, a ", join(types, ", a "),
        " in Julia, which the gradient keeps as a ", join(here, ", a "), ", and its code cannot be read here")
    value
end
in_its_julias_type!(b::Builder, f, a) = a
in_its_julias_type!(b::Builder, f, p::Parts) = like(p, Any[in_its_julias_type!(b, f, a) for a in p.atoms])
function in_its_julias_type!(b::Builder, f, a::Symbol)
    J = julias_type(b, a)
    # A column that Julia keeps as a view holds the same numbers.
    (J === b.types[a] || !any(T -> T isa Type && typeintersect(T, NAMES_ITS_PARTS) !== Union{}, named_in(J))) && return a
    isconcretetype(J) && any(W -> J <: W, WRAPPERS) || refuse("`", nameof_called(Any[Core.Typeof(f)]), "` of what is a ", J, " in Julia, which the gradient keeps as a ", b.types[a])
    in_julias_type!(b, a, Any)
end

"""
Refuse a write into `array`, of `value` into all of it or of a number into one entry, where it is a `Symmetric`, a triangle or a `Diagonal` in
Julia, which throws for some entries and keeps others twice. Of the same kind, all can be written.
"""
function refuse_a_write_into_a_kind(b::Builder, name, array, value = nothing)
    J = julias_type(b, array)
    J === b.types[array] || typeintersect(J, NAMES_ITS_PARTS) === Union{} || value !== nothing && isconcretetype(J) && julias_type(b, value) === J ||
        refuse("a write into `", name, "`, which is a ", J, " in Julia. Write into `Matrix(", name, ")`")
end

"""
The operands of a product or a solve with what is a triangle or a diagonal matrix in Julia, and a plain one here, in Julia's type
again: what stands beside the triangle takes no part, where `0 * Inf` would be `NaN`, also times a number and with a minus. A solve with a symmetric
matrix goes another way than one with a plain matrix.
"""
function in_julias_types!(b::Builder, f, args, dotted::Bool)
    !dotted && (f in (*, \, /, LinearAlgebra.dot) || f === (-) && length(args) == 1) && any(a -> has_another_type(b, a), args) || return args
    solved = f === (\) ? firstindex(args) : f === (/) ? lastindex(args) : 0
    Any[a isa Symbol && haskey(b.julias, a) ? in_julias_type!(b, a, k == solved ? Union{WRAPPERS...} : Union{WRAPPERS[1:5]...}) : a for (k, a) in enumerate(args)]
end
function in_julias_type!(b::Builder, a::Symbol, wanted)
    J = b.julias[a]
    typeintersect(J, wanted) === Union{} && return a
    k = findfirst(W -> J <: W, WRAPPERS)
    k === nothing && refuse("a product or a solve with what is a ", J, " in Julia, which computes it in another way for each")
    W = WRAPPERS[k]
    # Such as `C.L`, a triangle here too, over the transposed matrix.
    b.types[a] <: W && return a
    x = apply!(b, W, GlobalRef(LinearAlgebra, nameof(W)), Any[a], false)
    J === b.types[x] ? delete!(b.julias, x) : (b.julias[x] = J)
    x
end
const WRAPPERS = (Diagonal, LowerTriangular, UpperTriangular, UnitLowerTriangular, UnitUpperTriangular, Symmetric, Hermitian)

function nameof_called(types)
    F = first(types) === typeof(Core.kwcall) ? types[3] : first(types)
    F <: Type ? name_of_type(first(F.parameters)) : isdefined(F, :instance) ? nameof(F.instance) : name_of_type(F)
end
# Julia's own methods for two types of matrices give the same numbers for the same matrix, and so do those of this package.
is_read_on(m::Module) = m !== LinearAlgebra.BLAS && m !== LinearAlgebra.LAPACK && (by_convention(m) || Base.moduleroot(m) in (RK, @__MODULE__))
