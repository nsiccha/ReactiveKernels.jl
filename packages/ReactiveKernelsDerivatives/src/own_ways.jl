# The author's methods for Julia's functions. Where Julia runs over something, adds it up or collects it, a loop here
# computes what Julia's own code does, and a method of the author's can stand anywhere in that code. Which functions
# it goes through differs from version to version. So this starts at the other end, with every method that the
# author has for a function of Julia's, and mostly there is none. One of them counts as run, unless its own
# types say that it cannot be.

# The functions that Julia or its `Iterators` export are known by name: those that these calls go through, and those for
# what is run over. `zip`, `enumerate` and `Iterators.map` are asked about where they stand.
const ADDING_UP = identity_table(Any[sum, prod, maximum, minimum, extrema, count, Base.any, Base.all, reduce, foldl, foldr, mapreduce, mapfoldl, mapfoldr])
const COLLECTING = Set{Any}(Any[map, collect])
const RUNNING_OVER = Set{Any}(Any[iterate, length, size, axes, ndims, eltype, isempty, eachindex, firstindex, lastindex, keys,
    IndexStyle, LinearIndices, CartesianIndices, Iterators.rest, getindex, view, first, last, similar, setindex!, copyto!, push!])
# Its other functions count all, but for these, which only print an array, copy a whole object or say where it is in memory. The checks
# for the dots ask about the three for `broadcast` themselves. No code of Julia's that is meant here has a power such as
# `x^2`, so `literal_pow` is asked about where the author has one (`refuse_an_own_power`).
const APART = union(known_names(Base, (:unsafe_convert, :cconvert, :elsize, :dataids, :mightalias, :showarg, :show_vector, :print_array, :print_matrix, :alignment,
        :rtoldefault, :decompose, :isvalid, :parentmodule, :kwcall, :literal_pow, :deepcopy_internal)),
    known_names(Base.Broadcast, (:broadcastable, :broadcasted, :BroadcastStyle)), known_names(Core, (:kwcall,)))
"The exported functions by which Julia may come to a method, where it computes `f`."
ways_of(f) = f in ADDING_UP ? ADDING_UP : f in COLLECTING ? COLLECTING : (f,)

"A method of the author's for `f`, a function or a type of Julia's, or `nothing` for a call of an object. `is_inner` where `f` is not exported."
struct OwnWay
    f::Any
    method::Method
    is_inner::Bool
end
"What is known of the methods from one list of modules, those of the author, in the state `world` of the session."
mutable struct Answers
    # The ones for functions of `Base`, of the methods up to this one.
    upto::Int
    const ways::Vector{OwnWay}
    world::UInt
    # What `own_way` said of a call.
    const of_a_call::Dict{Any,Union{Nothing,OwnWay}}
end
Answers() = Answers(0, OwnWay[], 0, Dict{Any,Union{Nothing,OwnWay}}())
"""
The `Answers` for the modules that count as the author's here. After a definition only the new methods are looked at, and each question is worked
out once for a state of the session: the lines of one kernel can stand in several modules, and take turns.
"""
function answers(b::Builder)
    own, world = own_roots(b), Base.get_world_counter()
    last = get(task_local_storage(), :own_ways, nothing)
    if last === nothing || last.world !== world
        tables = tables_of_julias()
        goes_on = last !== nothing && last.tables == tables
        methods = goes_on ? last.methods : Tuple{Module,Method}[]
        each_method_in(tables, goes_on ? last.world : zero(world)) do m
            by_convention(m.module) || push!(methods, (Base.moduleroot(m.module), m))
        end
        last = (; world, tables, methods, found = goes_on ? last.found : Dict{Vector{Module},Answers}())
        task_local_storage(:own_ways, last)
    end
    known = get!(Answers, last.found::Dict{Vector{Module},Answers}, own)
    known.world === world && return known
    for (root, m) in @view last.methods[known.upto+1:end]
        root in own && add_ways!(known.ways, m)
    end
    known.upto, known.world = length(last.methods), world
    empty!(known.of_a_call)
    known
end
"The author's methods for the functions of `Base`, also those that `is_in_use` drops."
own_ways(b::Builder) = answers(b).ways
function add_ways!(ways, m::Method)
    Fs = filter(F -> has_parameters(F) && may_be_julias(F), called_types(Base.unwrap_unionall(m.sig).parameters[1]))
    (isempty(Fs) || any(only_on_a_device, Base.unwrap_unionall(m.sig).parameters)) && return
    for F in Fs
        f = named_by(F)
        any(g -> g === f, APART) || push!(ways, OwnWay(f, m, !is_exported(f)))
    end
end
# A type of Julia's own that no code of Julia's makes for a call on the CPU: a pointer into the memory of a device.
# `LLVM`, which comes with Enzyme, has `UInt64(::Core.LLVMPtr)`.
# `P` is what a method says of an argument, or of what is called: of a number or a pointer it can be the number.
only_on_a_device(P) = P isa TypeVar ? only_on_a_device(P.ub) : P isa UnionAll ? only_on_a_device(P.body) :
    P isa Union ? only_on_a_device(P.a) && only_on_a_device(P.b) :
    Base.isType(P) ? only_on_a_device(named_type(P)) : P isa DataType && P.name === Base.unwrap_unionall(Core.LLVMPtr).name
# One that has been deleted or defined again still stands in the table. Asked for those that may run alone: beside a
# line whose module is not known the methods of every package are in the list.
is_in_use(m::Method) = any(x -> x.method === m, something(Base._methods_by_ftype(m.sig, -1, Base.get_world_counter()), ()))
# The types that a method says of what is called. From Julia 1.12 on it can be for the objects of several types.
called_types(F) = F isa TypeVar ? called_types(F.ub) : F isa UnionAll ? called_types(Base.unwrap_unionall(F)) :
    F isa Union ? mapreduce(called_types, vcat, Base.uniontypes(F)) : Any[F]
"The function or the type that a method for the callee `F` is for, or `nothing` for one of several, or for an object."
function named_by(F)
    F <: Type || return isdefined(F, :instance) ? F.instance : nothing
    # `(::DataType)(x)` is for every type.
    T = Base.isType(F) ? Base.unwrap_unionall(named_type(F)) : nothing
    T isa Union{TypeVar,Union} ? nothing : T
end
# For `(::Type{T})(x) where {T<:Real}` the bound of `T` says it. A method for the type `Union{Int,Mine}` itself is
# for that one alone, which Julia's code cannot name.
function may_be_julias(F)
    has_parameters(F) && F <: Type || return Base.moduleroot(home_of(F)) in (Base, Core)
    Base.isType(F) || return true
    T = named_type(F)
    (T isa TypeVar ? any : all)(may_be_julias, called_types(T))
end
# These three are written as `Iterators.map`, and not exported. A number type such as `Float64` is exported by `Core`, and
# a method for it is one for `convert`, which `Base` exports.
is_exported(f) = f in (Iterators.map, Iterators.filter, Iterators.reverse) || f isa Type && f <: Number && Base.isexported(Core, nameof(f)) ||
        f !== nothing && any((Base, Iterators)) do from
    Base.isexported(from, nameof(f)) && isdefined(from, nameof(f)) || return false
    named = getglobal(from, nameof(f))
    named === f || f isa Type && named isa Type && Base.unwrap_unionall(named) === f
end
"Call `look` with each method in the `tables` that was defined after the state `world` of the session."
each_method_in(look, tables, world) = foreach(table -> Base.visit(m -> m isa Method && m.primary_world > world && look(m), table), tables)
"The tables that hold the methods of Julia's functions."
function tables_of_julias()
    # From Julia 1.12 on there is one table for all methods.
    hasfield(Core.TypeName, :mt) || return Any[isdefined(Core, :GlobalMethods) ? Core.GlobalMethods : Core.methodtable]
    get!(() -> tables_of(Base), task_local_storage(), :tables_of_julias)
end
function tables_of(library)
    tables, seen = Base.IdSet{Any}(), Set{Module}()
    function look_through(from)
        push!(seen, from)
        for n in names(from; all = true)
            isdefined(from, n) && !Base.isdeprecated(from, n) || continue
            x = getglobal(from, n)
            x isa Module && parentmodule(x) === from && !(x in seen) && look_through(x)
            T = Base.unwrap_unionall(x isa Type ? x : Core.Typeof(x))
            x isa Union{Function,Type} && T isa DataType && isdefined(T.name, :mt) && push!(tables, T.name.mt)
        end
    end
    look_through(library)
    # `Type` has the methods for all types, and `kwcall` those with keywords for all functions.
    push!(tables, Base.unwrap_unionall(Type).name.mt, typeof(Core.kwcall).name.mt)
    filter!(t -> t isa Core.MethodTable, collect(Any, tables))
end

# Whether a value of the author's type `P` can be called, though it is no `Function`.
can_be_called(P) = !isempty(something(Base._methods_by_ftype(Tuple{P.name.wrapper,Vararg{Any}}, -1, Base.get_world_counter()), ()))
"""
Whether what the type `P` names of the author's is also in a call with the types `inside` and the `functions`, or
`nothing` for these where they are not known. Then a type can be the function too, unless `is_last` says that nothing
stands behind it: `IteratorSize(::Type{Steps})` is asked about what is run over.
"""
function fits(P, functions, inside, is_last = false)
    P isa TypeVar && return fits(P.ub, functions, inside, is_last)
    P isa UnionAll && return fits(P.body, functions, inside, is_last)
    P isa Union && return fits(P.a, functions, inside, is_last) || fits(P.b, functions, inside, is_last)
    has_parameters(P) || return true
    # A constant of the author's, made by `Base.@irrational`, is a type of Julia's with a name that Julia's code never says.
    P <: Irrational && only(P.parameters) isa Symbol && !isdefined(MathConstants, only(P.parameters)) && return any(T -> T <: P, inside)
    P <: Type && functions === nothing && !is_last && return true
    # A rule such as `loggamma` is that one function, whatever its graph names.
    P <: OwnedRule && return functions === nothing || any(T -> T <: P || Base.has_free_typevars(P) && is_kin(Base.unwrap_unionall(T), P), functions)
    if !(P <: Type) && is_read(P)
        # A method for `Scale` or `Scale{T}` runs for a `Scale{Float64}`.
        is_among(types) = any(T -> (N = Base.unwrap_unionall(T); N isa DataType && (is_kin(N, P) || is_kin(P, N))), types)
        (P <: Function ? functions === nothing || is_among(functions) : is_among(inside) || functions === nothing && can_be_called(P)) || return false
    end
    all(X -> fits(X, functions, inside), parameters_of(P))
end
# An array type of the author's, or a `Type{<:P}` of one, as in `IndexStyle(::Type{<:P})`.
is_an_own_array(P) = P isa Union ? is_an_own_array(P.a) && is_an_own_array(P.b) :
    P <: Type ? (X = first(parameters_of(Base.unwrap_unionall(P))); is_an_own_array(X isa TypeVar ? X.ub : X)) : P <: AbstractArray && is_read(P)
# Whether the type `T` or one above it has the name of `P`.
is_kin(T, P) = T.name === P.name || T !== Any && is_kin(Base.unwrap_unionall(supertype(T)), P)
"""
Whether the method `way` may run where Julia computes something of the author's function `g` for what has the
`types`. The type `Function` stands for one that is not known.

A function that Julia does not export can get anything that these types name, also the array under a `Generator`, and
arrays that Julia makes. An exported one gets what the call gives it.
"""
function may_run(way::OwnWay, g, types)
    m = way.method
    given = Any[Base.unwrap_unionall(m.sig).parameters[2:end]...]
    # Of the last arguments, as in `f(x, ys::Mine...)`, there can be none.
    needed = length(given) - (!isempty(given) && last(given) isa Core.TypeofVararg)
    if needed < length(given)
        way.is_inner ? pop!(given) : (given[end] = isdefined(last(given), :T) ? last(given).T : Any)
    end
    bound(P) = P isa TypeVar ? bound(P.ub) : P
    given = map(bound, given)
    # `copyto!` and its like get an array that Julia has made, which is none of those in the call.
    fills = way.f isa Function && endswith(string(nameof(way.f)), "!")
    # `Any` stands for what the type leaves open, such as the function in a `Generator`.
    # The type of a rule such as `loggamma` names all that its graph computes with. Julia's functions get the rule alone.
    rules(T) = Any[N for N in named_in(T) if N isa DataType && N <: OwnedRule]
    names(T) = Any[N for N in named_in(T, rules(T)) if N !== Any && has_parameters(Base.unwrap_unionall(N))]
    named = names(Tuple{types...})
    met(k, T) = typeintersect(m.sig, Tuple{Any,ntuple(_ -> Any, k - 1)...,T,Vararg{Any}})
    takes(k, T) = met(k, T) !== Union{}
    # `Type{<:Steps}` and `Type{<:Vector}` always share `Type{Union{}}`, which no call has.
    takes_type(k, T) = (I = met(k, Type{<:T}); I !== Union{} && !(fieldtype(I, k + 1) <: Type{Union{}}))
    inside = Any[Base.unwrap_unionall(T) for T in named]
    # The author's function can be held in the called one, as in `cos ∘ twice` and `Fix2(times, 2.0)`.
    g === Function || append!(inside, Any[Base.unwrap_unionall(T) for T in names(g)])
    functions = g === Function || Function in inside ? nothing : Any[g, filter(T -> T <: Function, inside)...]
    # A method for an object of Julia's, such as `sin ∘ f`, runs where that object is called. Then `f` is in the call too.
    called = Base.unwrap_unionall(m.sig).parameters[1]
    functions === nothing || called <: Type || fits(called, inside, inside, true) || return false
    if way.is_inner
        # What a generator runs over is asked where its type is known, and then the function of the call is not.
        can_be(k, P) = P <: Base.Generator && Base.Generator in types || fits(P, functions, inside, k == length(given))
        all(splat(can_be), enumerate(given)) || return false
        arrays = findall(P -> P <: AbstractArray, given)
        return fills || isempty(arrays) || any(k -> any(T -> T <: AbstractArray && takes(k, T), named), arrays)
    end
    # Of these functions Julia calls `mapreduce` alone with something behind an array: `count(x::Matrix, k::Bool)` never runs.
    way.f !== mapreduce && any(h -> h === way.f, ADDING_UP) && any(P -> P <: AbstractArray, given[1:needed-1]) && return false
    is_met = false
    # Where the function is not known, it can be a type or an object of the author's too. What is run over is no function.
    may_be_it(P) = g === Function && !(way.f in RUNNING_OVER) && (P <: Type || (N = Base.unwrap_unionall(P); N isa DataType && is_read(N) && can_be_called(N)))
    for (k, P) in enumerate(given)
        P === Any && continue
        if !(Function <: P) && takes(k, g) || may_be_it(P) || any(T -> takes(k, T) || takes_type(k, T), types)
            # What makes the author's array type an array is asked for its entries here too.
            way.f in RUNNING_OVER && is_an_own_array(P) && return false
            is_met = true
        elseif P <: AbstractArray && !fills
            return false
        elseif any(is_read, named_in(P))
            # An entry, a state or a rest that Julia makes itself, such as a `Tuple{Mine,Int}`, can hold what is in the call.
            P <: Union{Tuple,Pair,Iterators.Rest} && fits(P, functions, inside) || return false
            is_met = true
        end
    end
    # One that says nothing about its arguments runs for all of them.
    is_met || all(P -> Function <: P, given)
end
"""
The function for which the author has a method that Julia may run where it computes `f(g, xs...)`, or `nothing`.
`types` are those of `xs`, and `g` is the type of the function: `Function` for one that is not known, and `identity`
for one written in place or for none. With `nothing` for `f`, whatever it computes. `inner` leaves out what Julia exports,
and `alone` those of the functions that add up which are neither `f` nor `mapreduce`. Only `scalar_sum` asks about
the sum of one ordinary vector, without a function or an axis, in an active step or its reverse.

Beside a line whose module is not known, every package that is loaded counts as the author's. One of its methods does not run
that needs an object which nothing in the call can be or give, as `similar(::Type{<:StructArray}, dims)` does (`packages_in_reach`).
"""
function own_way(b::Builder, f, g, types; inner = false, alone = false, scalar_sum = false)
    Union{} in types && return nothing
    known, call = answers(b), (f, g, Any[types...], inner, alone, scalar_sum)
    isempty(known.ways) && return nothing
    way = get!(() -> way_among(known.ways, call...), known.of_a_call, call)
    way === nothing && return nothing
    in_reach, of_lines = packages_in_reach(b, f, g, types), roots(code_around(b).modules)
    in_reach === nothing && return way
    get!(() -> way_among(filter(way -> !lacks_an_object(way.method, of_lines, in_reach), known.ways), call...), known.of_a_call, (call..., of_lines, in_reach))
end
function way_among(ways, f, g, types, inner, alone, scalar_sum)
    for way in ways
        alone && way.f in ADDING_UP && !(way.f in (f, mapreduce)) && continue
        # What runs the dots is of no concern elsewhere.
        of_dots = way.f !== nothing && parentmodule(way.f) === Base.Broadcast ||
            any(P -> P isa Type && P !== Any && P <: Base.Broadcast.Broadcasted, Base.unwrap_unionall(way.method.sig).parameters)
        of_dots && f !== broadcast && continue
        if way.is_inner
            # The dots ask `unalias` about each of their arrays.
            inner && f === broadcast && !of_dots && way.f !== Base.unalias && continue
        else
            inner && continue
            way.f in RUNNING_OVER || (f === nothing ? way.f in ADDING_UP || way.f in COLLECTING : way.f in ways_of(f)) || continue
        end
        may_run(way, g, types) && is_in_use(way.method) || continue
        scalar_sum && way.f === similar && similar_for_other_axes(way.method, lies_in(only(types))) && continue
        return way
    end
    nothing
end
"""
Whether `m` accepts both the size and the axes of an array of type `V` but Julia's own `similar` wins for both.
Julia's scalar `sum` of this array runs `mapreduce` over its entries, making no array with other axes. A method
that changes the reduction itself still counts. So does one that needs another object that the kernel holds.
"""
function similar_for_other_axes(m::Method, V)
    function julias(sig)
        sig <: m.sig || return false
        found = Base._which(sig; raise = false)
        found !== nothing && found.method.module === Base
    end
    shapes = (NTuple{ndims(V),Int}, NTuple{ndims(V),Base.OneTo{Int}})
    if m.sig <: Tuple{typeof(similar),Type,Tuple}
        return all(S -> julias(Tuple{typeof(similar),Type{V},S}), shapes)
    elseif m.sig <: Tuple{typeof(similar),AbstractArray,Type,Tuple}
        return all(S -> julias(Tuple{typeof(similar),V,Type{eltype(V)},S}), shapes)
    end
    false
end
"""
The type `N` out of a signature, with what it leaves open bound as there: the `T` of `SubArray{T,1,<:TheirArray} where {T<:Real}`. None of
these is a view of a `Matrix`, as the name `SubArray` alone would say. The `where` can stand at the method or at the argument.
"""
function closed(N)
    while Base.has_free_typevars(N)
        free = free_variables(N)
        # In `SubArray{S,1,P} where {S,P<:Matrix{S}}` the bound of `P` names `S`, so that `P` comes first.
        is_named(v) = any(w -> w !== v && v in free_variables(w.ub, free_variables(w.lb)), free)
        k = findfirst(!is_named, free)
        N = UnionAll(free[something(k, 1)], N)
    end
    N
end
function free_variables(N, found = TypeVar[], bound = ())
    if N isa TypeVar
        N in bound || N in found || push!(found, N)
    elseif N isa UnionAll
        foreach(X -> free_variables(X, found, bound), (N.var.lb, N.var.ub))
        free_variables(N.body, found, (bound..., N.var))
    elseif N isa Union
        foreach(X -> free_variables(X, found, bound), (N.a, N.b))
    elseif has_parameters(N)
        foreach(X -> free_variables(X, found, bound), parameters_of(N))
    elseif N isa Core.TypeofVararg
        isdefined(N, :T) && free_variables(N.T, found, bound)
        isdefined(N, :N) && free_variables(N.N, found, bound)
    end
    found
end
"""
A method of the author's for one of Julia's functions that can get a `V`, which the gradient has where the kernel has a `T`, or
`nothing`. Whichever function it is for: the steps were asked about with a `T`, and Julia's own code hands a `V` on to others.

Beside a line whose module is not known, every package that is loaded counts as the author's. All of them have methods that take
anything, as Compat's `Iterators.cycle(xs, n)`. Such a one takes the `T` too, so one of these packages needs a type that has the `V` alone.
Nor does one run that needs an object of a package of which the kernel has nothing, as `write(::Writer, ::SubArray)` in ZipFile does:
`at_hand` are those that it has something of, or `nothing` where that is not known (`packages_at_hand`).
"""
function own_way_for(b::Builder, V, T, at_hand)
    known, own, of_lines = answers(b), own_roots(b), roots(code_around(b).modules)
    is_open(P) = P === Any || P isa TypeVar && P.ub === Any || P isa Core.TypeofVararg && (!isdefined(P, :T) || is_open(P.T))
    # What a method says of an argument. In `f(::Type{P})` it is `P`, and what is left open in `P{T} where {T}` can be anything.
    said(P) = (U = Base.unwrap_unionall(P); Base.isType(U) ? named_type(U) : P)
    get!(known.of_a_call, (own_way_for, V, T, of_lines, at_hand)) do
        for (root, m) in task_local_storage(:own_ways).methods
            called, given... = Base.unwrap_unionall(m.sig).parameters
            # Julia runs `f(xs...; by = 1)` as `kwcall((; by = 1), f, xs...)`, so such a method is one for `f`: for Julia's `sum`, or for a function of the author's own.
            called === typeof(Core.kwcall) && length(given) > 1 && ((_, called, given...) = given)
            root in own && any(F -> has_parameters(F) && may_be_julias(F), called_types(called)) || continue
            lacks_an_object(m, of_lines, at_hand) && continue
            named = mapreduce(P -> named_in(said(P)), vcat, given; init = Any[])
            has(N, X) = N !== Any && typeintersect(closed(N), X) !== Union{}
            # One for an object of the author's and any array, such as `*(::Mine, ::AbstractVector)`, was asked about with the `T`.
            only_the_view = !(root in of_lines) || any(is_read, named)
            (any(N -> has(N, V) && !(only_the_view && has(N, T)), named) || !only_the_view && any(is_open, given)) && is_in_use(m) && return OwnWay(nothing, m, false)
        end
        nothing
    end
end
"""
Whether the method `m` is one of a package and needs an object of a package of which there is nothing `at_hand`, or nothing in the modules
`of_lines` of the kernel's own code. With `nothing` for `at_hand` that is not known.
"""
function lacks_an_object(m::Method, of_lines, at_hand)
    (at_hand === nothing || Base.moduleroot(m.module) in of_lines) && return false
    # In an extension the method is from one package, and the type from another.
    is_away(N) = (home = Base.moduleroot(parentmodule(N)); !(home in of_lines || home in at_hand || by_convention(home)))
    any(P -> needs(is_away, P), Base.unwrap_unionall(m.sig).parameters[2:end])
end
"""
Whether no value of the type `P`, out of a signature, gets by without a type that `is_away`: an object, a type or a function. An
`xs::Theirs...` can be empty, and a `Union{Theirs,Float64}` be a number.
"""
needs(is_away, P) = P isa TypeVar ? needs(is_away, P.ub) : P isa UnionAll ? needs(is_away, P.body) :
    P isa Union ? needs(is_away, P.a) && needs(is_away, P.b) :
    P isa Core.TypeofVararg ? isdefined(P, :N) && P.N isa Int && P.N > 0 && needs(is_away, P.T) :
    has_parameters(P) && (is_away(P) || any(X -> needs(is_away, X), parameters_of(P)))
"""
The packages that the kernel has something of: a value, a constant, or a function in one of its `steps`, also as a part of another.
`nothing` where a type leaves open what it holds, or where nobody asks.
"""
function packages_at_hand(b::Builder, steps)
    # Where the module of each line is known, no package counts only because it is loaded.
    issubset(own_roots(b), roots(code_around(b).modules)) && return nothing
    types = Set{Any}(values(b.types))
    foreach(x -> push!(types, Core.Typeof(x)), values(b.bindings))
    look(x) = x isa Expr ? foreach(look, x.args) : x isa Union{Symbol,LineNumberNode} ? nothing : push!(types, x isa QuoteNode ? Core.Typeof(x.value) : atom_type(b, x))
    each_step(steps) do s
        s isa Statement && (push!(types, Core.Typeof(s.f)); foreach(look, s.args))
        s isa Written && look(s.expression)
    end
    found = Set{Module}()
    all(T -> roots_named!(found, T), types) ? sort!(filter(!by_convention, collect(found)); by = string) : nothing
end
"""
Put the top modules of all types that `T` names into `found`, and of those above them: an object of one package can be an `AbstractTheirs`
of another. `false` where a value of the type can hold anything, as a `Vector{Any}` can. A type such as `Symmetric`, as a constant, holds nothing.
"""
function roots_named!(found, T, is_a_constant = false)
    is_known = true
    for N in named_in(T, Any[], true)
        N = Base.unwrap_unionall(N)
        # The two of a `Union` are in the list themselves.
        has_parameters(N) || continue
        if N <: Type
            X = Base.isType(N) ? named_type(N) : nothing
            X isa Type ? roots_named!(found, X, true) : (is_known = false)
            continue
        end
        is_known &= is_a_constant || !isabstracttype(N)
        while N !== Any
            push!(found, Base.moduleroot(parentmodule(N)))
            N = Base.unwrap_unionall(supertype(N))
        end
    end
    is_known
end
"""
The packages of which Julia's code can get an object where it computes `f(g, xs...)` for `xs` of the `types`: those that the kernel has something
of so far, and that of `g`. `nothing` where that is not known: the call has something in it that is not Julia's, or that can be anything, or `g`
gives such a thing for the entries. The kernel is not whole yet where this is asked, and no name in the call shows what `twice(x) = Num(2x)`
gives. What another value of the kernel leaves open does not get into this call.
"""
function packages_in_reach(b::Builder, f, g, types)
    # Where the module of each line is known, no package counts only because it is loaded.
    (g === Function || issubset(own_roots(b), roots(code_around(b).modules))) && return nothing
    # A dot takes a `zip` as one value, and a `sum` runs over its pairs.
    entries = Any[f === broadcast ? entries_under_a_dot(T) : eltype(T) for T in types]
    Union{} in entries && return nothing
    # A tuple of a `Float64` and an `Int` names them, and has the entry type `Real`.
    given = g === typeof(identity) ? Any[T <: Tuple ? T : E for (T, E) in zip(types, entries)] : Any[Core.Compiler.return_type(Tuple{g,entries...})]
    in_the_call, at_hand = Set{Module}(), Set{Module}()
    !(Union{} in given) && all(T -> roots_named!(in_the_call, T), Any[types; given]) && all(by_convention, in_the_call) || return nothing
    foreach(T -> roots_named!(at_hand, T), Set{Any}(Iterators.flatten((values(b.types), Iterators.map(Core.Typeof, values(b.bindings)), (g,)))))
    sort!(filter(!by_convention, collect(at_hand)); by = string)
end
name_of(way::OwnWay) = way.f === nothing ? string(name_of_type(Base.unwrap_unionall(way.method.sig).parameters[1])) : string(nameof(way.f))
"Refuse `f(g, xs...)`, as `own_way` has it, where Julia may run a method of the author's."
function refuse_an_own_way(b::Builder, f, g, types; scalar_sum = false)
    way = own_way(b, f, g, types; scalar_sum)
    way === nothing || refuse_a_way(f, way)
end
function refuse_a_way(f, way::OwnWay)
    way.f in ways_of(f) && refuse("`", nameof(f), "` runs a method of yours here, which the gradient does not take")
    refuse("`", nameof(f), "` may come to a method of yours for `", name_of(way), "` here, which the gradient does not take")
end
"""
Refuse the call `f(x)` for a `sum`, a `maximum` and the like, where Julia may run a method of the author's inside of it. Of
data in a line of the kernel Julia's own call stays, which runs what the author wrote.
"""
function refuse_own_ways_inside(b::Builder, f, args)
    f in ADDING_UP && length(args) == 1 || return
    b.forward && !is_active(b, only(args)) && return
    x = only(args)
    refuse_an_own_way(b, f, typeof(identity), Any[atom_type(b, x)]; scalar_sum = is_scalar_sum(b, f, x))
end
"""
Whether `f(x)` is the sum of one ordinary vector, of that vector lying down, of a matrix or of one of its rows or columns,
which a slope goes through or which the way back adds up. Of data on the way there it is not: Julia's own call stays for what
the author wrote.
"""
is_scalar_sum(b::Builder, f, x) = f === sum && (!b.forward || is_active(b, x)) &&
    any(T -> lies_in(atom_type(b, x)) in (Vector{T}, Matrix{T}, RowOf{T}, ColumnOf{T}), (Float64, Float32))
"A row of a matrix, as `eachrow` and `view(A, i, :)` give it."
const RowOf{T} = SubArray{T,1,Matrix{T},Tuple{Int,Base.Slice{Base.OneTo{Int}}},true}
"A column of one, as `eachcol` and `view(A, :, j)` give it."
const ColumnOf{T} = SubArray{T,1,Matrix{T},Tuple{Base.Slice{Base.OneTo{Int}},Int},true}
"The vector that `v'` and `transpose(v)` hold. Julia's `sum` of them runs over that one."
lies_in(V) = V <: RowVector && V !== Union{} ? fieldtype(V, :parent) : V
# The same question for `sum(x)`, before a loop that fills `x` adds it up instead (`sum_in_the_loop!`).
may_sum_in_an_own_way(b::Builder, x) = own_way(b, sum, typeof(identity), Any[atom_type(b, x)]; scalar_sum = is_scalar_sum(b, sum, x)) !== nothing
has_an_own_way(b::Builder, f, g, types) = own_way(b, f, g, types) !== nothing
"""
The type `T` of an object that Julia makes to run over something, such as a `Zip` or a `Filter`, for the function `G`. A
loop here makes none, so it is refused where the author has a method that takes one, whichever function it is for.
"""
function object_of_julias(b::Builder, T, G = typeof(identity))
    way = own_way(b, nothing, G, Any[T])
    way === nothing || refuse("Julia runs over a `", name_of_type(T), "` here, for which there is a method of yours for `", name_of(way), "`, which the gradient does not take")
    T
end
