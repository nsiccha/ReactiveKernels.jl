# The gradient holds some values under another type than Julia does: `cholesky(S).L` as the transpose of the other triangle, and `LowerTriangular(A) .* 2` as a
# plain matrix. The rules give the same numbers for both. A function without a rule can go by the type, and for another type it ran another method than the
# kernel does. So this file finds out which type Julia has, and refuses a gradient where such a function can tell the two apart.

"A call of the kernel, `f(args...)` or `f.(args...)`, which gives a value. A plate or a scan has its `Recipe` for `f`."
struct MadeBy
    f::Any
    args::Vector{Any}
    dotted::Bool
end
"A call that can go by the types of its operands. `ref` is how the kernel names `f`. A statement that is called whole has its `Recipe` for `f`."
struct GivenTo
    f::Any
    ref::Any
    args::Vector{Any}
    dotted::Bool
end
"Keep what gives the value `name` in the kernel: a call, or another value where a loop or a branch hands that on. One name can stand for several calls."
function keep_maker!(b::Builder, name, maker)
    b.forward && name isa Symbol && haskey(b.types, name) && !is_number(b.types[name]) || return
    empty!(b.held.types)
    b.held.makers[name] = push!(copy(get(Vector{Any}, b.held.makers, name)), maker)
end
"The call of `f` in the kernel is written and gave `value`. Where the gradient has `opened` the function, the calls in it say which type Julia has."
function keep_types!(b::Builder, f, ref, args, dotted::Bool, value, opened::Bool)
    b.forward || return
    (opened || goes_by_types(b, f, args, dotted)) && push!(b.held.asked, GivenTo(f, ref, copy(args), dotted))
    opened && value isa Symbol && haskey(b.held.makers, value) || keep_maker!(b, value, MadeBy(f, copy(args), dotted))
end
"The core says which type a plate, a scan or a statement that is called whole gives."
made_as_a_whole!(b::Builder, r::Recipe, inputs, value) = (keep_maker!(b, value, MadeBy(r, Any[inputs...], false)); value)
# The steps in a kernel and in a law are each asked about. A function of Julia's gives the same numbers for a matrix under two types, apart from these.
# One vector counts its entries from 1 on whatever it is. Two together go by how both are stored.
goes_by_types(b::Builder, f, args, dotted::Bool) = f === eachindex ? !(length(args) == 1 && atom_type(b, only(args)) <: AbstractVector) :
    any(g -> g === f, SEES_A_TYPE) || any(g -> g === f, TAKES_THE_REST) ||
    !(is_law(f) || kernel_plan(f) !== nothing || f isa OwnedRule) &&
    any(names_what_asks, Any[Core.Typeof(f); Any[atom_type(b, a) for a in args if !(a isa LawMethod)]]) && !has_a_rule(b, f, args, dotted)
"Whether there is a rule for this call of a function that is not Julia's, such as `logsumexp`. It gives the same numbers for an array of any type."
has_a_rule(b::Builder, f, args, dotted::Bool) = f isa Function && !any(a -> a isa LawMethod, args) &&
    !any(names_what_asks, Any[atom_type(b, a) for a in args]) && has_reverse(b, f, args, Any[atom_type(b, a) for a in args], dotted)
const ASKS_FOR_A_TYPE = Any[typeof, isa, ===, typeassert, isdefined, nfields, applicable, hasproperty, propertynames, string, repr, summary, show, print, sizeof,
    # They see how a matrix is stored: a `LowerTriangular` cannot be written into itself, and it does not store what is above its diagonal.
    ismutable, isimmutable, Base.summarysize, Base.isstored, strides, stride, IndexStyle,
    # These give other numbers, or the same in another order or with another sign.
    (getglobal(LinearAlgebra, name) for name in (:cond, :svd, :nullspace, :eigen, :eigvals, :eigvecs, :schur, :hessenberg, :bunchkaufman, :factorize))...]
const READS_WHAT_IS_STORED = Any[parent, getproperty, getfield]
# `eachindex` counts a `Matrix` from 1 on, and a `LowerTriangular` by row and column. It is asked beside these.
const SEES_A_TYPE = Any[ASKS_FOR_A_TYPE; READS_WHAT_IS_STORED]
"""
Whether the type `T` names a function that can go by a type: one that is not Julia's, or one of these, as in `map(parent, xs)`. An array of a type that is
not Julia's counts too, as it can have its own `sum`. For those of StaticArrays Julia's functions give the same numbers under each of their types, apart
from the ones named here, which are asked whatever they get.
"""
names_what_asks(T) = any(X -> is_read(X) && (X <: Function || !is_static_arrays(Base.moduleroot(home_of(X)))) || any(g -> X === Core.Typeof(g), Iterators.flatten((SEES_A_TYPE, (eachindex,)))), named_in(T, Any[], true))

"""
The type that Julia has in the kernel for the value `a`, a `Union` where it can have one of several, or `Any` where that is not known. The type that the
gradient has is not put in its place there. What a number can be besides is up to `may_be!`.
"""
julias_type(b::Builder, a) = atom_type(b, a)
julias_type(b::Builder, p::Parts) = each_type_of_parts(a -> julias_type(b, a), p)
"""
The type of the parts `p`, where `type_of` gives the one that Julia has for a part. The type of a named tuple or of a pair names those of its parts, so with a
part `M` that can have two types `(a = M,)` is one named tuple or another. It is `Any` where a part is not known, and where there are more than 16.
"""
function each_type_of_parts(type_of, p::Parts)
    types = Any[type_of(a) for a in p.atoms]
    Union{} in types && return Union{}
    p.names === nothing && return Tuple{types...}
    each = Any[Base.uniontypes(T) for T in types]
    Any in types || prod(length, each; init = 1) > 16 ? Any : one_of(Ts -> type_of_parts(identity, Parts(Any[Ts...], p.names)), Iterators.product(each...))
end
"The `Union` of what `f` gives for each of the `xs`."
one_of(f, xs) = foldl((T, x) -> Union{T,f(x)}, xs; init = Union{})
function julias_type(b::Builder, a::Symbol)
    (; types, open) = b.held
    own = b.types[a]
    is_number(own) || Base.issingletontype(own) || own <: Type || haskey(b.bindings, a) ? (return own) : nothing
    haskey(open, a) && (open[a] = true)
    haskey(types, a) && return types[a]
    makers = makers_of(b, a)
    T, known = Union{}, copy(types)
    # A loop makes a value of itself, so its type can take several rounds. What was found on the way came from a type that was too small.
    for _ in 1:8
        copy!(types, known)
        types[a], open[a] = T, false
        given = foldl((T, maker) -> Union{T,type_given(b, maker, own)}, makers; init = T)
        again = pop!(open, a) && given != T
        T = types[a] = given
        again || return T
    end
    copy!(types, known)
    types[a] = Any
end
"""
The `value` for a name that is declared as a `T`, which the gradient holds as one already. Where Julia has it under another type it converts, as in
`S::Matrix{Float64} = cholesky(K).L`. So the name gets a value of its own, with the type that this gives. Where Julia can have a `T` already, as for
`LowerTriangular(A) .+ 1.0`, it can hand back the array itself: a write into it shows under both names, so there is one value for both. Whether it does shows
only in the run, so a write into an array with two names is refused then (`lower_store!`).
"""
as_declared_in_julia!(b::Builder, value, T) = value
function as_declared_in_julia!(b::Builder, value::Symbol, T::Type)
    b.forward && T <: Array && b.types[value] <: T || return value
    J = julias_type(b, value)
    if J === Any || any(N -> N <: T, Base.uniontypes(J))
        J <: T || push!(b.held.perhaps_copied, value)
        return value
    end
    made = copied!(b, value)
    keep_maker!(b, made, MadeBy(convert, Any[T, value], false))
    made
end
function makers_of(b::Builder, a::Symbol)
    makers = get(Vector{Any}, b.held.makers, a)
    # `vec(v)` can hand back `v` itself, which says nothing of `v`. So does `(l = v,).l`, as a function with a keyword reads it.
    any(m -> !(m isa MadeBy && a in reduce(vcat, map(leaves, m.args); init = Any[])), makers) && return makers
    # What a rule writes on its way no function of the author's gets. This is a call that the kernel makes without a name for the function, as `[a, b]`.
    s = get(b.definitions, a, nothing)
    s isa Statement && Base.moduleroot(home_of(Core.Typeof(s.f))) !== (@__MODULE__) ? Any[MadeBy(s.f, s.args, s.dotted); makers] : Any[Any]
end
"The type that Julia has for what `maker` gives. The gradient holds that as an `own`."
type_given(b::Builder, T::Type, own) = T
type_given(b::Builder, a, own) = julias_type(b, a)
function type_given(b::Builder, m::MadeBy, own)
    types = Any[julias_type(b, a) for a in m.args]
    # A value that a loop makes of itself, on the first way round.
    any(==(Union{}), types) && return Union{}
    if m.f isa Recipe
        each = Any[Base.uniontypes(T) for T in types]
        prod(length, each; init = 1) <= 16 && all(Ts -> all(isconcretetype, Ts), each) || return Any
        return one_of(Ts -> type_as_a_whole(m.f, Any[Ts...], own), Iterators.product(each...))
    end
    f, over = by_julia(m.f, m.args, types)
    k = is_one_of(f, (getproperty, getfield, getindex)) && length(m.args) == 2 && !m.dotted ? last(m.args) : nothing
    called = m.dotted ? Tuple{typeof(with_dots),Core.Typeof(f),over...} :
        k isa QuoteNode || k isa Int && !is_array(types[1]) ? Tuple{ReadBy{k isa Int ? k : k.value},Core.Typeof(f),types[1]} : Tuple{Core.Typeof(f),over...}
    R = Core.Compiler.return_type(called)
    # What `f` gives for one entry Julia need not know. The array follows from those that the dots run over, and from the entries, which are known here.
    m.dotted && !is_known(R) && is_array(own) && is_number(eltype(own)) && (R = Core.Compiler.return_type(Tuple{typeof(with_dots),Gives{eltype(own)},over...}))
    type_if_known(R)
end
"A function that gives a number of the type `T`, and does not tell which."
struct Gives{T} end
(::Gives{T})(xs...) where {T} = Core.compilerbarrier(:const, zero(T))
"`x.data`, or `x[2]` of a tuple, with the name or the number `k` that stands in the text. The type follows from that."
struct ReadBy{k} end
(::ReadBy{k})(f, x) where {k} = f(x, k)
function type_as_a_whole(r::Recipe, types, own)
    # The core makes a plain array for the cells, and says so for some of Julia's arrays. A package can have its own arrays for that.
    recipe_kind(r) === :plate && own <: Array && all(T -> by_convention(home_of(T)), types) ? own : type_if_known(result_type(r, types))
end
type_if_known(R) = is_known(R) ? R : Any
is_known(R) = R isa Union ? is_known(R.a) && is_known(R.b) : R !== Union{} && (isconcretetype(R) || Base.isdispatchtuple(Tuple{R}))

"Refuse a kernel with a call that can go by a type which the gradient does not have."
function refuse_other_methods!(b::Builder)
    for asked in b.held.asked
        (; f, dotted) = asked
        args = Any[a for a in asked.args if !(a isa LawMethod)]
        # A dot hands the entries over. Numbers are the same out of any array.
        entry(T) = dotted && T <: Union{AbstractArray,Ref} ? eltype(T) : T
        ours = map(entry, Any[atom_type(b, a) for a in args])
        julias = Any[dotted && is_number(O) ? O : (T = julias_type(b, a); T isa Union ? Union{map(entry, Base.uniontypes(T))...} : entry(T)) for (O, a) in zip(ours, args)]
        k = findfirst(((T, J),) -> T != J, collect(zip(ours, julias)))
        # The method of a law has no type that its code could be read for.
        readable = length(args) == length(asked.args)
        if k === nothing
            j = dotted ? nothing : findfirst(a -> stored_by_a_rule(b, a), args)
            j === nothing || readable && !can_differ(f, ours, ours; halves = true) ||
                refuse(show_call(asked.ref, dotted), " can read what a `", ours[j], "` stores in the half that does not count, and Julia can store other numbers there")
            continue
        end
        unknown = findfirst(J -> J === Any || J === Union{}, julias)
        if unknown !== nothing
            (f isa Recipe && recipe_kind(f) in (:plate, :scan) ? can_differ(f, ours, julias) : goes_by_types(b, f isa Recipe ? f.op : f, args, dotted)) || continue
            refuse(show_call(asked.ref, dotted), " can go by the type of what it gets, and it is not known here which type Julia has where the gradient has a `", ours[unknown], "`")
        end
        each = Iterators.product(map(Base.uniontypes, julias)...)
        readable && f !== typeof && length(each) <= 16 && !any(some -> can_differ(f, ours, some), each) && continue
        refuse(show_call(asked.ref, dotted), " can go by the type of what it gets, and Julia has a ", join(string.("`", Base.uniontypes(julias[k]), "`"), " or a "),
            " where the gradient has a `", ours[k], "`", !dotted && ours[k] <: AbstractMatrix ? ". Where a plain matrix is meant, write `collect(…)` around it" : "")
    end
end
"Whether `f` can do something else for operands of the types `Bs` than for those of the types `As`. Of a plate and a scan the calls inside are asked."
can_differ(f, As, Bs; halves::Bool = false) = any(g -> g === f, TAKES_THE_REST) && Any[As...] != Any[Bs...] || tells_apart(Tuple{Core.Typeof(f),As...}, Tuple{Core.Typeof(f),Bs...}; halves)
function can_differ(r::Recipe, As, Bs; halves::Bool = false)
    recipe_kind(r) in (:plate, :scan) || return can_differ(r.op, As, Bs; halves)
    inside = recipe_kind(r) === :plate ? recipes_of_a_cell : recipes_of_a_step
    a, b = inside(r, As), inside(r, Bs)
    a === nothing || b === nothing || any((((q, S), (_, T)),) -> can_differ(q, S, T; halves), zip(a, b))
end
"As `recipes_of_a_cell`, of the step of a scan, or `nothing` where the carried value is no number or does not keep its type."
function recipes_of_a_step(r::Recipe, types)
    (; plan, want, each, shared, history) = scan_parts(r)
    recipes, known = history ? (nothing, Dict()) : recipes_inside(plan, Any[types[1], (eltype(types[k]) for k in each)..., (types[k] for k in shared)...])
    is_number(types[1]) && get(known, first(want), Any) === types[1] ? recipes : nothing
end
"""
Whether the call `B` can do something else than the call `A`, two signatures of one function. The code of both is read side by side, down to the first call that
differs. A function of Julia's gives the same numbers for a matrix under two types, and is read only where it is handed a function that is not Julia's.
A call that cannot be followed counts as one that differs. With `halves`, a read of what a triangle stores counts too, also of one type on both sides.
Two equal types are the same thing, but for one that says `Matrix` or `LowerTriangular`: either side can hold the other of the two.
"""
function tells_apart(A, B, seen = Set{Any}(); halves::Bool = false)
    # These give a type, as `typeof` does. What reads that is asked on its own.
    fieldcount(A) > 0 && (signature_function(A) === Core.Compiler.return_type || Base.isType(fieldtype(A, 1)) && named_type(fieldtype(A, 1)) in (UnionAll, TypeVar)) && return false
    known = all(is_known, fieldtypes(A)) && all(is_known, fieldtypes(B))
    same = A == B && !any(is_one_of_several, fieldtypes(A))
    same && known && !(halves && any(T -> has_a_half(T), fieldtypes(A))) && return false
    (A, B) in seen && return false
    push!(seen, (A, B))
    # A call on one side alone. Julia 1.12 crashes where it is asked for the method of that.
    known && length(seen) <= 1000 && fieldcount(A) > 0 && fieldcount(B) > 0 || return true
    f, As, Bs = signature_function(A), fieldtypes(A)[2:end], fieldtypes(B)[2:end]
    if any(g -> g === f, READS_WHAT_IS_STORED)
        same || return A == B || is_other_storage(first(As), first(Bs))
        return halves && first(As) <: HalfRead
    end
    f === a_state_by_hand && return !same
    same && f isa Core.Builtin && return false
    f isa Core.Builtin && return !flows_on(f, As, Bs)
    f === Base._mapreduce_dim && gets_the_same_entries(As, Bs) && return false
    a, b = Base._which(A; raise = false), Base._which(B; raise = false)
    a === nothing || b === nothing ? (return true) : nothing
    if by_convention(a.method.module) && by_convention(b.method.module)
        same || any(g -> g === f, ASKS_FOR_A_TYPE) && return true
        # The same only where one type is known for both: two that can each be either are not.
        same || f === eachindex && return !(isconcretetype(Core.Compiler.return_type(A)) && Core.Compiler.return_type(A) == Core.Compiler.return_type(B))
        # `eltype(T)` and the like can go by a type that they are handed.
        any(((S, T),) -> S != T && (S <: Type || T <: Type), zip(fieldtypes(A), fieldtypes(B))) || names_what_asks(B) || return false
    end
    a.method === b.method || return true
    codes = map((A, B)) do sig
        found = Base.code_typed_by_type(sig; optimize = false)
        length(found) == 1 ? first(only(found)) : nothing
    end
    all(c -> c isa Core.CodeInfo && c.ssavaluetypes isa Vector, codes) && length(codes[1].code) == length(codes[2].code) || return true
    # A generated function can write other code for another type. The core has one for each line of a kernel, which writes the same.
    Base.hasgenerator(a.method) && codes[1].code != codes[2].code && return true
    any(((x, y),) -> x === nothing || y === nothing || tells_apart(x, y, seen; halves),
        zip(map(code -> calls_in(code, is_an_authors(a.method.module)), codes)...))
end
"""
Whether a value can be one of several arrays, as after a branch that takes one of them, and one of these is of a type that the gradient can hold as another. An
`Array` and what only looks into one stay what they are, and so does a row. Of `-(A')` it has a `Matrix`, where Julia has an `Adjoint`.
"""
is_one_of_several(T) = T isa Union && (arrays = filter(X -> X <: AbstractArray, Base.uniontypes(T)); length(arrays) > 1 && !all(is_plain, arrays))
is_plain(T) = T <: Array || T <: Union{SubArray,Base.ReshapedArray,Adjoint{<:Any,<:AbstractVector},Transpose{<:Any,<:AbstractVector}} && is_plain(fieldtype(T, :parent))
"""
The state of an iteration is a number for a `Matrix` and a tuple for a `LowerTriangular`. A loop, and `(x, rest...) = A`, only hand it back, and in their code
stands Julia's function itself. A call that an author wrote names it through the module, and stands under this name in what `calls_in` gives. Julia's own code,
such as that of a sum with an `if`, hands it back too.
"""
function a_state_by_hand end
is_an_authors(m::Module) = !by_convention(m) && !is_known_package(Base.moduleroot(m))
const TAKES_THE_REST = Any[Base.rest, Base.split_rest]
const HANDS_OUT_A_STATE = Any[iterate, Base.indexed_iterate, TAKES_THE_REST...]
"""
Whether `f` and `op` of `Base._mapreduce_dim(f, op, init, A, dims)` get the same numbers for an `A` of either type. `sum(f, A)`, `maximum(f, A)`, `reduce` and the
like end in that. It hands each entry to them and nothing else of `A`, by one method for a triangle and by another for a `Matrix`. `init` goes to `op` as it is.
A type that is not settled, as of a function that a branch picks, is not looked into.
"""
gets_the_same_entries(As, Bs) = length(As) == length(Bs) == 5 && all(isconcretetype, (As..., Bs...)) && all(k -> As[k] == Bs[k] && holds_only_numbers(As[k]), (1, 2, 3, 5)) &&
    As[4] <: AbstractArray && Bs[4] <: AbstractArray && eltype(As[4]) === eltype(Bs[4]) && isbitstype(eltype(As[4])) && ndims(As[4]) == ndims(Bs[4])
"Whether a function, or what else stands beside the array, can hold no matrix under a type that differs: only numbers, plain arrays of these, and such functions."
holds_only_numbers(T) = isconcretetype(T) && (isbitstype(T) || T <: Array && isbitstype(eltype(T)) || T <: Function && all(holds_only_numbers, fieldtypes(T)))
"The signatures of the calls in the code of one function, statement by statement: `Tuple{}` for a statement without one, and `nothing` for one that cannot be followed."
function calls_in(code::Core.CodeInfo, authors::Bool)
    type_of, value_of = types_and_values(code)
    # Julia notes no type for the mark of a bounds check.
    is_mark(a) = Meta.isexpr(a isa Core.SSAValue ? code.code[a.id] : a, :boundscheck)
    # A call of something that is never there does not run.
    call(types) = any(==(Union{}), types) ? Tuple{} : Tuple{types...}
    throws = before_a_throw(code)
    map(eachindex(code.code), code.code) do k, s
        k in throws && return Tuple{}
        Meta.isexpr(s, :(=)) && (s = s.args[2])
        Meta.isexpr(s, (:foreigncall, :cfunction)) && return call(Any[Nothing; map(type_of, s.args[6:end])])
        Meta.isexpr(s, :call) || return Tuple{}
        types = Any[is_mark(a) ? Bool : type_of(a) for a in s.args]
        written = authors && !(s.args[1] isa GlobalRef && s.args[1].mod === Base)
        written && any(g -> g === value_of(s.args[1]), HANDS_OUT_A_STATE) && return call(Any[typeof(a_state_by_hand); types])
        value_of(s.args[1]) === Core._apply_iterate || return call(types)
        # `f(xs...)`, where it is known what stands in `xs`.
        all(T -> T <: Tuple && isconcretetype(T), types[4:end]) ? call(Any[types[3]; Any[T for each in types[4:end] for T in fieldtypes(each)]]) : nothing
    end
end
"""
The statements that run only on the way to an error, such as those that write its message. No value comes from them, and Julia 1.10 does not look for their
types. None in code with a `try`, which can go on after an error.
"""
function before_a_throw(code::Core.CodeInfo)
    any(s -> Meta.isexpr(s, :enter) || nameof(typeof(s)) === :EnterNode, code.code) && return Set{Int}()
    throws, targets = Set{Int}(), Set{Int}(s isa Core.GotoNode ? s.label : s.dest for s in code.code if s isa Union{Core.GotoNode,Core.GotoIfNot})
    for k in eachindex(code.code)
        code.ssavaluetypes[k] === Union{} && Meta.isexpr(code.code[k], :call) || continue
        push!(throws, k)
        while k > 1 && !(k in targets) && !(code.code[k-1] isa Union{Core.GotoNode,Core.GotoIfNot,Core.ReturnNode})
            push!(throws, k -= 1)
        end
    end
    throws
end
"Whether what the compiler has built in gives the same for operands of the types `As` and `Bs`, up to the type of what it hands on."
function flows_on(f, As, Bs)
    of(T) = Base.isType(T) ? named_type(T) : nothing
    if f in (isa, typeassert)
        S, T = of(As[2]), of(Bs[2])
        return S !== nothing && T !== nothing && (As[1] <: S) == (Bs[1] <: T) && all(isconcretetype, (As[1], Bs[1]))
    end
    # Julia asks so for the keywords that a function is given. A named tuple has each of its parts from the start.
    f === isdefined && return all(T -> T <: NamedTuple, (As[1], Bs[1])) && fieldnames(As[1]) == fieldnames(Bs[1])
    # `x === nothing` is asked of what `iterate` gives. Whether that can be `nothing` has to be the same.
    k = f === (===) ? findfirst(k -> As[k] === Bs[k] === Nothing, 1:2) : nothing
    k === nothing || return (Nothing <: As[3-k]) == (Nothing <: Bs[3-k])
    # Two things of types that share no value are never the same.
    f === (===) && all(((X, Y),) -> typeintersect(X, Y) === Union{}, (As, Bs)) && return true
    f in (===, <:) && return all(T -> of(T) !== nothing, (As..., Bs...)) && f(map(of, As)...) == f(map(of, Bs)...)
    f in ONLY_HAND_ON
end
const ONLY_HAND_ON = known_names(Core, (:typeof, :tuple, :svec, :apply_type, :ifelse, :fieldtype, :throw, :compilerbarrier, :donotdelete))

# --- what a matrix with a structure stores -------------------------------------------------
# Half of a triangle or of a `Symmetric` does not count. What stands there differs between the two, and between versions of Julia.

const HalfRead = Union{LinearAlgebra.AbstractTriangular,Symmetric,Hermitian}
has_a_half(T) = T <: HalfRead || has_parameters(T) && any(p -> p isa Type && has_a_half(p), parameters_of(T))
"Whether something of the type `A` can store other numbers than the same value as a `B`. `parent` of a `Diagonal` is its vector."
function is_other_storage(A, B)
    # What `iterate` gives is `nothing` or a tuple.
    A, B = Base.typesplit(A, Nothing), Base.typesplit(B, Nothing)
    A != B && (any(T -> T <: HalfRead, (A, B)) || !(A isa DataType && B isa DataType && A.name === B.name || Base.isType(A) && Base.isType(B)))
end
"Whether a rule has made the triangle or the `Symmetric` `a`, or one in `a`. A constructor in the kernel hands on what it was given."
stored_by_a_rule(b::Builder, a) = false
stored_by_a_rule(b::Builder, p::Parts) = any(a -> stored_by_a_rule(b, a), leaves(p))
stored_by_a_rule(b::Builder, a::Symbol) = has_a_half(b.types[a]) && is_active(b, a) &&
    any(m -> !(m isa Type) && !(m isa MadeBy && m.f isa Type && !any(x -> x !== a && stored_by_a_rule(b, x), m.args)), makers_of(b, a))
