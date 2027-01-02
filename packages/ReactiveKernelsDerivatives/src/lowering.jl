# From what the author wrote to steps. Only the forms listed here are taken
# apart. Anything else that the gradient flows through is refused by name.

"""
What names mean inside one recipe. `body` is all that is read there, and nothing else reads the
names in `only_here`. `hidden`: values that no name in sight tells of, such as that of a name
which a `let` binds anew. A write into a whole vector asks for them. `declared`: the types that
the names are declared with, as written.
"""
struct Scope
    names::Dict{Symbol,Any}
    mod::Module
    body::Any
    only_here::Vector{Symbol}
    hidden::Vector{Any}
    declared::Dict{Symbol,Any}
end
Scope(names, mod, body = nothing, only_here = Symbol[], hidden = Any[]) =
    Scope(names, mod, body, only_here, hidden, declared_types(body, keys(names)))
Base.copy(s::Scope) = Scope(copy(s.names), s.mod, s.body, s.only_here, copy(s.hidden), copy(s.declared))
"What a name holds that cannot be read here, and why."
struct Unreadable
    why::String
end
const NOT_SET = Unreadable("is read before it is set")
const ASSIGNED_AGAIN = Unreadable("is a variable of the code around the kernel that Julia keeps in a box, because it is assigned more than once, " *
    "in a branch alone, or after the kernel; give it another name in a `let` around the kernel, or make it an input")

bound_name(x) = nothing
bound_name(x::Symbol) = x
bound_name(x::Expr) = x.head in (:(=), :(::)) ? bound_name(x.args[1]) : nothing
"The names that `x` binds: an assignment, a part of the head of a `let` or of what stands behind `local`. `(a, b) = v` binds two."
names_bound(x) = Symbol[n for n in map(bound_name, targets(Meta.isexpr(x, :(=), 2) ? x.args[1] : x)) if n !== nothing]
# The names a `let` body declares with `local`. They are its own from its first
# line on; those of a `let` or a loop inside it are not. The same for the body of a loop.
local_names!(names, x) = names
function local_names!(names, x::Expr)
    x.head in (:let, :for, :while) && return names
    x.head === :local && foreach(a -> union!(names, names_bound(a)), x.args)
    foreach(a -> local_names!(names, a), x.args)
    names
end

# The function of an update such as `total += x`, or `nothing`.
function updates(head::Symbol)
    text = String(head)
    length(text) > 1 && endswith(text, '=') && Base.isoperator(Symbol(chop(text))) &&
        !(head in (:(==), :(<=), :(>=), :(!=), :(===), :(!==), :(:=), :(.=))) || return nothing
    startswith(text, '.') ? nothing : Symbol(chop(text))
end

const LOOPS = (:generator, :comprehension, :typed_comprehension, :flatten)

lower!(b::Builder, s::Scope, x) = x
lower!(b::Builder, s::Scope, ::LineNumberNode) = nothing
function lower!(b::Builder, s::Scope, x::Symbol)
    if haskey(s.names, x)
        s.names[x] isa Unreadable && refuse("`", x, "` ", s.names[x].why)
        return s.names[x]
    end
    isdefined(s.mod, x) || refuse("`", x, "` is not defined in ", s.mod)
    GlobalRef(s.mod, x)
end

function lower!(b::Builder, s::Scope, ex::Expr)
    head, args = ex.head, ex.args
    refuse_late_write(b, s, ex)
    if head === :block
        steps = filter(a -> !(a isa LineNumberNode), args)
        isempty(steps) && return nothing
        check = nothing
        for a in steps[1:end-1]
            check = both!(b, check, lower_statement!(b, s, a))
            never(b, check) && return check
        end
        checked!(b, lower!(b, s, last(steps)), check)
    elseif head === :(=) && is_entry(args[1])
        lower_store!(b, s, args[1], args[2])
    elseif head === :(=) && Meta.isexpr(args[1], :tuple)
        assign_parts!(b, s, args[1].args, lower!(b, s, args[2]))
    elseif head === :(=)
        name = args[1] isa Symbol ? args[1] : Meta.isexpr(args[1], :(::), 2) ? args[1].args[1] : nothing
        name isa Symbol || refuse("the assignment `", ex, "`: only a single name can be assigned")
        before = b.as_a_loop
        value = lower!(b, s, args[2])
        # A second name for the entries of an older dotted call, not the first of a new one.
        before !== nothing && before === b.as_a_loop && value === before.value && (b.as_a_loop = nothing)
        s.names[name] = as_declared!(b, s, args[1], value)
        # `a = (b::Float32 = x)` gives `a` the `x` that `b` was converted from.
        value
    elseif is_filled(ex)
        lower_fill!(b, s, ex)
    elseif length(args) == 2 && (args[1] isa Symbol || is_entry(args[1])) && updates(head) !== nothing
        lower!(b, s, Expr(:(=), args[1], Expr(:call, updates(head), args...)))
    elseif head === :local
        for a in args
            Meta.isexpr(a, :(=), 2) && lower!(b, s, a)
        end
        nothing
    elseif head === :let
        lower_let!(lower!, b, s, args)
    elseif head === :(::) && length(args) == 2
        asserted!(b, s, args...)
    elseif head === :if || head === :elseif
        length(args) == 3 || refuse("an `if` without `else`: `", ex, "`")
        choice!(b, s, lower!(b, s, args[1]), args[2], args[3])
    elseif head === :&&
        choice!(b, s, lower!(b, s, args[1]), length(args) == 2 ? args[2] : Expr(:&&, args[2:end]...), false)
    elseif head === :||
        choice!(b, s, lower!(b, s, args[1]), true, length(args) == 2 ? args[2] : Expr(:||, args[2:end]...))
    elseif head === :comparison
        # A chain with a dot goes entry by entry.
        written = RK.Emission.written_comparisons(ex)
        written === ex || return lower!(b, s, written)
        # An operand in the middle stands in two comparisons, and Julia computes it once.
        any(sets_or_writes, args[3:2:end-2]) &&
            refuse("`", ex, "`, which sets or writes in its middle; do that on a line of its own")
        # Before 1.14 Julia computes the second operand ahead of the first, unless it is a name.
        VERSION < v"1.14-" && length(args) > 3 && args[3] isa Expr && sets_or_writes(args[1]) &&
            refuse("`", ex, "`, which sets or writes at its start, and this Julia computes `", args[3], "` before that; do that on a line of its own")
        lower!(b, s, Expr(:&&, (Expr(:call, args[k], args[k-1], args[k+1]) for k in 2:2:length(args)-1)...))
    elseif head === :call
        lower_call!(b, s, args[1], args[2:end], false)
    elseif head === :. && length(args) == 2 && Meta.isexpr(args[2], :tuple)
        lower_call!(b, s, args[1], args[2].args, true)
    elseif head === :. && length(args) == 2 && args[2] isa QuoteNode
        owner = module_of(s, args[1])
        owner === nothing || return GlobalRef(owner, args[2].value)
        whole = lower!(b, s, args[1])
        whole isa Law && return law_part(whole, args[2].value)
        held = of_known!(b, getproperty, Any[whole, args[2]])
        held === nothing || return held
        whole isa Parts ? part(whole, args[2].value) : apply!(b, getproperty, GlobalRef(Base, :getproperty), Any[whole, args[2]], false)
    elseif head === :ref
        lower_read!(b, s, args)
    elseif head === :vect
        any(a -> Meta.isexpr(a, :...), args) && refuse("`", ex, "`: a splat")
        write_asked!(b, Base.vect, (lower!(b, s, a) for a in args)...)
    elseif (head === :vcat || head === :hcat) && !any(a -> Meta.isexpr(a, (:row, :..., :nrow)), args)
        f = head === :vcat ? vcat : hcat
        apply!(b, f, GlobalRef(Base, nameof(f)), Any[lower!(b, s, a) for a in args], false)
    elseif head === :tuple
        parts!(b, s, args)
    elseif head === Symbol("'")
        write_asked!(b, adjoint, lower!(b, s, args[1]))
    elseif head === :macrocall
        lower!(b, s, without_macro(s, ex))
    elseif head === :for || head === :while
        lower_loop!(b, s, ex)
    elseif head === :string
        write_asked!(b, string, (lower!(b, s, a) for a in args)...)
    elseif head === :meta || head === :inbounds
        nothing
    elseif head === :do
        lower!(b, s, without_do(ex))
    elseif head in LOOPS
        refuse("a loop (`", head, "`)")
    else
        refuse("`", ex, "` (", head, ")")
    end
end

# A `let`, whose body `lower_body!` lowers: for its value, or as a line of its own.
function lower_let!(lower_body!, b::Builder, s::Scope, args)
    inside = copy(s)
    bindings = Meta.isexpr(args[1], :block) ? args[1].args : Any[args[1]]
    check = nothing
    # What the head of the `let` binds or its body declares `local` is new.
    # Any other name of the outside is the same variable inside.
    declared = local_names!(Set{Symbol}(), args[2])
    own = union!(Set{Symbol}(), declared, map(names_bound, bindings)...)
    append!(inside.hidden, (s.names[name] for name in own if haskey(s.names, name)))
    declare_own!(inside, own, Expr(:block, bindings..., args[2]))
    bound = Set{Symbol}()
    for a in bindings
        # `let k = (k += 1; 5)` sets the `k` outside, and then gives its name to another value.
        Meta.isexpr(a, :(=), 2) && for n in assigned_names!(Symbol[], a.args[2])
            n in own && !(n in bound) && haskey(s.names, n) &&
                refuse("a `let` whose head sets `", n, "` of the outside and binds the same name; do that on a line of its own")
        end
        # `let k` binds a new name and gives it no value.
        a isa Symbol || Meta.isexpr(a, :(::), 2) ? (inside.names[bound_name(a)] = NOT_SET) : (check = both!(b, check, lower_statement!(b, inside, a)))
        union!(bound, names_bound(a))
    end
    foreach(name -> inside.names[name] = NOT_SET, declared)
    result = lower_body!(b, inside, args[2])
    for (name, value) in inside.names
        haskey(s.names, name) && !(name in own) && (s.names[name] = value)
    end
    checked!(b, result, check)
end

# `@inbounds` and `@simd` say how fast something may run, not what it does.
function is_about_speed(ex::Expr)
    name = ex.args[1] isa GlobalRef ? ex.args[1].name : Meta.isexpr(ex.args[1], :., 2) ? ex.args[1].args[2].value : ex.args[1]
    name in (Symbol("@inbounds"), Symbol("@simd"))
end
without_macro(s::Scope, ex::Expr) = is_about_speed(ex) ? last(ex.args) : macroexpand(s.mod, ex; recursive = false)
"""
A source with every macro in it written out but those two, so that all that looks at a source sees
what Julia runs: `@. x = 2x` writes into `x`. The loop of a gradient is `in_plain_words`.
"""
without_macros(mod::Module, x) = x
function without_macros(mod::Module, x::Expr)
    x.head in (:quote, :inert) && return x
    x.head === :macrocall && !is_about_speed(x) && return without_macros(mod, macroexpand(mod, x; recursive = false))
    args = Any[without_macros(mod, a) for a in x.args]
    in_plain_words(all(((a, b),) -> a === b, zip(args, x.args)) ? x : Expr(x.head, args...))
end

module_of(s::Scope, x) = nothing
module_of(s::Scope, x::Module) = x
module_of(s::Scope, x::GlobalRef) = isdefined(x.mod, x.name) && getglobal(x.mod, x.name) isa Module ? getglobal(x.mod, x.name) : nothing
module_of(s::Scope, x::Symbol) =
    !haskey(s.names, x) && isdefined(s.mod, x) && getglobal(s.mod, x) isa Module ? getglobal(s.mod, x) : nothing
function module_of(s::Scope, x::Expr)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode || return nothing
    owner = module_of(s, x.args[1])
    name = x.args[2].value
    owner isa Module && isdefined(owner, name) && getglobal(owner, name) isa Module ? getglobal(owner, name) : nothing
end

# To an array with the same entries, `convert` copies a view or a `reshape`. The core has a
# buffer for a dotted step, and none for that `convert` or a `copy`. Julia calls no `identity` there.
is_a_copy(b::Builder, a, T::Type) = a isa Symbol && T <: Array && (V = atom_type(b, a)) <: AbstractArray && eltype(V) === eltype(T) &&
    Base.promote_op(copy, V) === T && !any(is_read, named_in(V))
copied!(b::Builder, a) = (refuse_an_own_method(b, identity, Any[eltype(atom_type(b, a))]); write!(b, identity, a; dotted = true))
# `x::T` inside an expression converts nothing: Julia throws where `x` is no `T`. A type that is
# not known here, as `x::typeof(y)`, is passed over.
function asserted!(b::Builder, s::Scope, x, type)
    value = lower!(b, s, x)
    never(b, value) && return value
    T, X = type_in(b, s, type), atom_type(b, value)
    if !(T isa Type) || X <: T
        # A number that a loop starts as an `Int` is one here in its first pass.
        T isa Type && !(Real <: T) && note_types!(b, typeof, Any[value], false)
        b.forward && T isa Type && push!(b.held.asked, GivenTo(typeassert, GlobalRef(Core, :typeassert), Any[value, QuoteNode(T)], false))
        return value
    end
    # An arm that does not run throws nothing.
    b.in_an_arm && typeintersect(X, T) === Union{} || refuse("`", x, "::", type, "`, where `", x, "` is a ", X)
    write!(b, typeassert, value isa Parts ? whole!(b, value) : value, T isa DataType && is_number(T) ? type_name(T) : bound!(b, :asserted_type, T))
end
"The type or the module that `x` names in `s`, with its parameters, or `nothing` where that is not known here."
type_in(b::Builder, s::Scope, x) = named_constant(s, x)
function type_in(b::Builder, s::Scope, x::Symbol)
    haskey(s.names, x) || return named_constant(s, x)
    a = s.names[x]
    a isa Symbol ? get(b.bindings, a, nothing) : a isa GlobalRef ? named_constant(s, a) : a
end
type_in(::Builder, ::Scope, x::QuoteNode) = x.value
function type_in(b::Builder, s::Scope, x::Expr)
    if x.head === :. && length(x.args) == 2
        M, name = type_in(b, s, x.args[1]), type_in(b, s, x.args[2])
        return M isa Module && name isa Symbol ? named_constant(s, GlobalRef(M, name)) : nothing
    end
    x.head === :tuple && return (parts = Any[type_in(b, s, a) for a in x.args]; any(isnothing, parts) ? nothing : Tuple(parts))
    x.head === :curly || return nothing
    # `<:Real` stands for a parameter of its own.
    free = TypeVar[]
    parts = Any[Meta.isexpr(a, :<:, 1) ? (T = type_in(b, s, a.args[1]); T isa Type ? (push!(free, TypeVar(:T, T)); last(free)) : nothing) :
        type_in(b, s, a) for a in x.args]
    any(isnothing, parts) && return nothing
    try
        foldr(UnionAll, free; init = Core.apply_type(parts...))
    catch e
        e isa TypeError || e isa ErrorException || rethrow()
        nothing
    end
end
function converted!(b::Builder, value, type)
    T = type isa GlobalRef ? getglobal(type.mod, type.name) : type
    T isa Type && atom_type(b, value) <: T && return as_declared_in_julia!(b, value, T)
    value isa Parts && T isa Type && isconcretetype(T) && return with_type!(b, value, T)
    type isa Union{GlobalRef,Symbol} || refuse("a conversion to `", type, "`")
    T isa Type && is_a_copy(b, value, T) && return copied!(b, value)
    write_asked!(b, convert, type, value)
end

# --- calls -------------------------------------------------------------------------

# The function a call names, and how to name it.
function callee(b::Builder, s::Scope, x)
    # A loop may ask for its function once more in each pass.
    sets_or_writes(x) && refuse("the function `", x, "`, which sets or writes before it is known; do that on a line of its own")
    atom = x isa Expr ? lower!(b, s, x) : x isa Symbol ? lower!(b, s, x) : x isa QuoteNode ? x.value : x
    atom isa GlobalRef && return getglobal(atom.mod, atom.name), atom
    (atom isa LawMethod || is_law(atom)) && return atom, :law
    atom isa Symbol && haskey(b.bindings, atom) && return b.bindings[atom], atom
    atom isa Union{Function,Type} && return atom, reference!(b, atom)
    (destructured_element(atom) !== nothing || operation_source(atom) !== nothing) && return atom, :operation
    kernel_plan(atom) === nothing || return atom, :kernel
    refuse("a call of `", x, "`, which is not a function known when the gradient is written")
end

function lower_call!(b::Builder, s::Scope, head, args, dotted::Bool)
    summed = dotted ? nothing : over_one_axis!(b, s, head, args)
    summed === nothing || return summed
    args, keywords, given = by_keyword(head, args)
    any(a -> Meta.isexpr(a, :->), args) && return call_in_place!(b, s, head, args, keywords, dotted)
    in_place = !dotted && isempty(keywords) && length(args) == 1 && named_constant(s, head) === sum ? tuple_in_place(s, only(args)) : nothing
    in_place === nothing || return sum_of_tuple!(b, s, head, in_place)
    name = head isa Symbol ? head : head isa GlobalRef ? head.name : nothing
    if name isa Symbol && !(head isa Symbol && haskey(s.names, head))
        text = String(name)
        if startswith(text, ".") && length(text) > 1 && Base.isoperator(Symbol(text[2:end]))
            plain = Symbol(text[2:end])
            head, dotted = head isa GlobalRef ? GlobalRef(head.mod, plain) : plain, true
        end
    end
    if Meta.isexpr(head, :curly) && !dotted
        made = typed_matrix!(b, s, head, args)
        made === nothing || return made
    end
    f, ref = callee(b, s, head)
    if is_law(f)
        dotted && refuse("the law `", head, "` with a dot")
        return law!(b, f, head, Any[lower!(b, s, a) for a in args], keywords, Any[lower!(b, s, a) for a in given])
    end
    law = law_by_keywords!(b, s, f, args)
    law === nothing || return law
    f === sum && !dotted && keywords == [:init] && length(args) in (1, 2) &&
        return sum_from!(b, s, args, lower!(b, s, last(args)), lower!(b, s, only(given)))
    isempty(keywords) ||
        return with_keywords!(b, f, head, Any[lower!(b, s, a) for a in args], keywords, Any[lower!(b, s, a) for a in given], dotted)
    f isa LawMethod && return called_law!(b, f, Any[lower!(b, s, a) for a in args], dotted)
    p = kernel_plan(f)
    if p !== nothing
        dotted && refuse("a call of the kernel `", head, "` with a dot")
        return called_kernel!(b, p, head, Any[lower!(b, s, a) for a in args])
    end
    f in WRITTEN_BY_LOWERING && return written_by_lowering!(b, s, f, args)
    f isa Function && is_literal_power(head, args) && return power!(b, f, ref, head, lower!(b, s, args[1]), args[2], dotted)
    if ref === :operation
        dotted && refuse("an operation of a graph with a dot")
        return operation!(b, f, Any[lower!(b, s, a) for a in args])
    end
    # A vector of active vectors cannot itself carry a gradient. Keep the
    # operands apart until the call that joins them.
    if !dotted && (f === stack && length(args) == 1 || f === reduce && length(args) == 2) &&
            Meta.isexpr(last(args), :vect)
        return literal_vectors!(b, s, f, ref, args)
    end
    # `maximum(f, x)` is that of `f.(x)`. Of data it stays the call it is.
    if is_one_of(f, (maximum, minimum)) && !dotted && length(args) == 2
        x = lower!(b, s, args[2])
        is_active(b, x) || return apply!(b, f, ref, Any[lower!(b, s, args[1]), x], false)
        g, gref = callee(b, s, args[1])
        # As for `sum(f, x)` below.
        own = of_an_own_reduction!(() -> lower!(b, s, args[1]), b, f, ref, g, x)
        own === nothing || return own
        entries = apply!(b, g, gref, Any[x], true)
        refuse_an_own_method(b, f, Any[atom_type(b, entries)])
        return write!(b, largest_of(f, g), entries)
    end
    # `sum(f, x)` is `sum(f.(x))`.
    if f === sum && !dotted && length(args) == 2
        g, gref = callee(b, s, args[1])
        b.as_a_loop = nothing
        added = sum_over_steps!(b, s, g, gref, args[2])
        added === nothing || return added
        x = lower!(b, s, args[2])
        # Not where Julia runs a method of the author's for this function and this array.
        # Nor of data that is no array and no number: Julia adds up what it runs over, as for a `zip`.
        T = atom_type(b, x)
        own = of_an_own_reduction!(() -> lower!(b, s, args[1]), b, sum, ref, g, x)
        own === nothing || return own
        # Mapping into an ordinary array first changes the order in which Julia adds the entries.
        if g === identity && keeps_zeros(T) && is_active(b, x)
            refuse_an_own_method(b, identity, Any[eltype(T)])
            stored = sum_of_stored!(b, x)
            return stored === nothing ? apply!(b, sum, ref, Any[lower!(b, s, args[1]), x], false) : stored
        end
        x isa Parts && is_active(b, x) && return sum_over_parts!(b, g, gref, x)
        !is_active(b, x) && !is_array(T) && !is_number(T) && return apply!(b, sum, ref, Any[lower!(b, s, args[1]), x], false)
        # Julia calls `f` for each entry, also of a range whose `f.(x)` is a range.
        entries = apply!(b, g, gref, entries_of_ranges!(b, g, Any[x], Type[T]), true)
        # `abs2.(S)` of a `Symmetric` is a `Matrix` up to Julia 1.13, for which the author can have a `mapreduce` that Julia's `sum(abs2, S)` does not run. Over data that call stays.
        !is_active(b, x) && (own_fold(b, sum, typeof(identity), entries) !== nothing || has_an_own_way(b, sum, typeof(identity), Any[atom_type(b, entries)])) &&
            return apply!(b, sum, ref, Any[lower!(b, s, args[1]), x], false)
        added = for_a_sum!(b, entries)
        return if_it_has_entries!(b, g, x, added, write_instead!(b, sum, added))
    end
    if f === sum && !dotted && length(args) == 1
        total = sum_of_iterator!(b, s, only(args))
        total === nothing || return total
    end
    in_a_sum = f === sum && !dotted && length(args) == 1 && dotted_for_this(s, args[1])
    in_a_sum && args[1] isa Expr && (b.as_a_loop = nothing)
    atoms = Any[lower!(b, s, a) for a in args]
    in_a_sum && (atoms[1] = for_a_sum!(b, atoms[1]))
    if !dotted && b.forward && writes_fresh(f)
        value = on_fresh_array!(b, s, f, args, atoms)
        if value !== nothing
            # `apply!` keeps this for every other call: a later one can ask which type Julia has for the array.
            keep_types!(b, f, ref, atoms, dotted, value, false)
            return value
        end
    end
    apply!(b, f, ref, atoms, dotted)
end

"""
`total`, which is `sum(g, x)` as the sum of the array `added`, once that is known to have an entry. Of an array without one `sum(g.(x))` is 0,
and Julia's `sum(g, x)` throws, but for a `g` such as `abs2`, for which Julia has a rule. That gives 0 too.
"""
function if_it_has_entries!(b::Builder, g, x, added, total)
    T = atom_type(b, x)
    is_array(T) && Base.promote_op(Base.mapreduce_empty, Core.Typeof(g), typeof(Base.add_sum), Type{eltype(T)}) === Union{} || return total
    # Not the length of `x`: with a second reader `x` would be an array of its own, and not a part of the one loop that makes `added`.
    once_it_has_entries!(b, is_array(atom_type(b, added)) ? added : x, total)
end
"`total`, once the array `x` is known to have an entry."
function once_it_has_entries!(b::Builder, x, total)
    n = apply!(b, length, GlobalRef(Base, :length), Any[x], false)
    n isa Integer && n > 0 ? total : checked!(b, total, write!(b, has_entries, n; base = :check))
end

# A call that changes what it is given. The steps say what each value is, not when.
function changes_its_operands(f)
    f isa Function || return false
    name = String(nameof(f))
    endswith(name, '!') && name != "!"
end

"""
A part of a value that is known when the gradient is written, such as the data that
a function closed over: it is known too. `nothing` for any other call.
"""
function of_known!(b::Builder, f, args)
    is_one_of(f, (getfield, getproperty, getindex)) && length(args) == 2 || return nothing
    whole, k = known_value(b, args[1]), args[2] isa QuoteNode ? args[2].value : args[2]
    has_it = whole isa Function ? f !== getindex && k isa Symbol :
        whole isa Union{Tuple,NamedTuple} && k isa Union{Int,Symbol}
    has_it && (k isa Symbol ? hasfield(typeof(whole), k) : k in 1:nfields(whole)) || return nothing
    constant!(b, k isa Symbol ? k : :part, getfield(whole, k))
end

"""
A dot over no array is written as a plain call, `f(x)` for `f.(x)`. That is the same only where
Julia's dots take each operand as one value: a number, or what they put into a `Ref` themselves,
such as a function or a law. They run over a `zip`, a tuple or an `enumerate`, and take what is in
a `Ref` of the author's. `sum(maximum.(zip(w, x)))` had the value of `maximum(zip(w, x))`.
"""
function refuse_what_dots_run_over(b::Builder, ref, args)
    types = Type[atom_type(b, a) for a in args]
    any(T -> T === Union{} || is_array(T), types) && return nothing
    any(T -> T <: Union{Tuple,NamedTuple}, types) && refuse(show_call(ref, true), " runs over the parts of a tuple")
    for T in types
        over = under_a_dot(T)
        over === Base.RefValue{T} || over === T && T <: Union{Number,AbstractChar} ||
            refuse(show_call(ref, true), " runs over what is in a `", name_of_type(T), "`, which is no array. Write it over arrays, as in `sum(max.(w, x))` for `sum(maximum.(zip(w, x)))`")
    end
end

# The steps of `f(args...)`, or `nothing` if the call is not taken apart or one of its steps is refused.
function opened_or_nothing!(b::Builder, f, ref, args)
    before = mark(b)
    try
        opened!(b, f, ref, args, false)
    catch e
        e isa GradientError && !e.try_a_loop || rethrow()
        take_back!(b, before)
        nothing
    end
end

"The value of a call whose own code has been taken apart."
struct Opened
    value::Any
end
result_of(value) = value isa Opened ? value.value : value
"""
`x[i]` for `readonly_gather(x, i)` with one place `i`, or `nothing`. With several it stays a call. For a `Vector`, or for entries
of one that stand in a row, at an `Array` of whole numbers the core makes the view itself. Everything else goes through `view`,
for which the author can have a method.
"""
function gathered!(b::Builder, args)
    types = Type[atom_type(b, a) for a in args]
    length(types) == 2 && types[1] <: AbstractVector || return nothing
    types[2] <: Integer && return apply!(b, getindex, GlobalRef(Base, :getindex), args, false)
    is_active(b, args[1]) && hasmethod(readonly_gather, Tuple{types...}) && runs_an_own_method(b, view, types) &&
        which(readonly_gather, Tuple{types...}) === which(readonly_gather, Tuple{AbstractVector,AbstractVector{<:Integer}}) &&
        refuse("`view` runs a method of yours for ", join(types, ", "), " here, which the gradient does not take apart")
    nothing
end
"""
Whether `f` is LogExpFunctions' `logistic` by another name: in a gradient's own program, of which the gradient is taken again,
or in a package that writes its own and says so to the core, as ReactiveKernelsPPL does for the `logistic` of its models. Taken
apart, that one branches in a loop, and the core no longer finds `1 - logistic(x)`. Data keeps the call that the author wrote.
"""
function stands_for_logistic(b::Builder, f, args, dotted::Bool)
    f === flat_logistic && return true
    f !== logistic && length(args) == 1 && RK._runtime_call(RK._metadata_function, f) === logistic && is_active(b, only(args)) || return false
    T = atom_type(b, only(args))
    E = dotted ? entries_under_a_dot(T) : T
    # That package's function does not run a method of the author's for LogExpFunctions' one.
    E <: Union{Float32,Float64} && !runs_an_own_method(b, logistic, Any[E])
end
"Write the call `f(args...)` of the kernel, or `f.(args...)`, and return its value."
function apply!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool; in_the_text::Bool = false)
    f === native_mul && return apply!(b, *, GlobalRef(Base, :*), args, dotted)
    if f === readonly_gather && !dotted
        entry = gathered!(b, args)
        entry === nothing || return entry
    end
    stands_for_logistic(b, f, args, dotted) && return apply!(b, logistic, GlobalRef(RK.LogExpFunctions, :logistic), args, dotted)
    written = Base.inferencebarrier(written!)(b, f, ref, args, dotted, in_the_text)
    keep_types!(b, f, ref, args, dotted, result_of(written), written isa Opened)
    result_of(written)
end
# `*`, `+`, `-` and `/` of arrays that work entry by entry are written that way,
# and a product of several factors two at a time. A product that ends in a matrix
# times a vector starts there, as Julia's does: `A * B * x` is two products with
# a vector instead of one of two matrices.
function written!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool, in_the_text::Bool)
    # The exponent has a name in the code, as in `x^n`, and Julia calls `^` there.
    if !in_the_text && is_literal(f, args)
        refuse_an_own_power(b, f, :^, args[1], args[2], dotted)
        T = atom_type(b, args[1])
        refuse_an_own_method(b, ^, Any[dotted ? entries_under_a_dot(T) : T, Int])
        dotted && is_array(T) && refuse_dots_of_the_authors(b, ^, Any[T, Int])
        # Julia throws for `2^n` with an `n` that is -1, and has an `Int` for `1^n`. With the number in the text both are a `Float64`.
        args[2] < 0 && entries_under_a_dot(atom_type(b, args[1])) <: Integer &&
            refuse(show_call(ref, dotted), " raises a whole number to a negative power that has a name")
        # What a dot does with a number is asked further down.
        value = dotted ? nothing : worked_out(f, args; by_name = true)
        value === nothing || return value
        args = Any[args[1], exponent!(b, args[1], args[2], dotted)]
    end
    # A call with an operand that always throws does not run. The arm throws there.
    ends = b.in_an_arm ? findfirst(a -> never(b, a), args) : nothing
    ends === nothing || return args[ends]
    f === identity && !dotted && !runs_an_own_call(b, f, args) && return only(args)
    any(a -> never(b, a), args) && refuse("an operand of ", show_call(ref, dotted), " always throws")
    held = dotted ? nothing : something(of_known!(b, f, args), of_keywords(b, f, args), Some(nothing))
    held === nothing || return held
    changes_its_operands(f) && refuse(show_call(ref, dotted), " changes what it is given")
    joined = f === reduce && !dotted ? joined_columns!(b, args) : nothing
    joined === nothing || return joined
    dotted && any(a -> columns_in(b, a) !== nothing, args) &&
        !is_discrete(Base.promote_op(f, (is_array(T) ? eltype(T) : T for T in (atom_type(b, a) for a in args))...)) &&
        only_read_one_at_a_time(b, ref, dotted, args)
    why = why_it_writes(b, f, args, dotted)
    if why !== nothing && !(f isa OwnedArrayRule && !dotted && b.forward && reads_only(b, f, ref, args))
        # What is not known of a function of the author's from Julia's types can be known of
        # its steps, which have the types of their values and are each asked on their own.
        value = why !== SURELY_WRITES && !dotted && is_read(Core.Typeof(f)) ? opened_or_nothing!(b, f, ref, args) : nothing
        value === nothing && refuse(show_call(ref, dotted), why)
        return Opened(value)
    end
    if dotted
        refuse_what_dots_run_over(b, ref, args)
    else
        ismissing(packed_names(f)) || return Parts(args, packed_names(f))
        # `a => b`. One of data alone stays the call it is.
        f === Pair && length(args) == 2 && any(a -> is_active(b, a), args) && !runs_an_own_call(b, f, args) && return Parts(args, PAIR)
        any(a -> a isa Parts, args) && (result = of_parts!(b, f, args)) !== nothing && return result
    end
    !dotted && (f === eachindex || f === length) && length(args) == 1 && (args = Any[made_like(b, only(args))])
    types = Type[atom_type(b, a) for a in args]
    own_method = !dotted && b.forward && runs_an_own_method(b, f, types)
    # Julia hands back the number or the matrix itself, so a later write into it shows here too. (`+A` is a copy.)
    f === (*) && !dotted && !own_method && length(args) == 1 && only(types) <: Union{Number,AbstractMatrix{<:Number}} && return only(args)
    zeros_ = !dotted && !own_method && (f === similar || f === zero) && !isempty(args) ? zeros_like!(b, f, args[1], args[2:end]) : nothing
    zeros_ === nothing || return zeros_
    if (f === typeof || f === eltype && !own_method) && !dotted && length(args) == 1 && isconcretetype(types[1])
        # A field type can guide the reverse without telling us what the getter returned.
        # Ask the value already read, so a branch on typeof(h.weight) sees the same type as Julia.
        if f === typeof && uses_field_type(b, only(args))
            name = fresh!(b, :kind)
            b.types[name] = DataType
            push!(b.steps, Written(name, Expr(:call, GlobalRef(Core, :typeof), only(args)), false))
            made_by!(b, last(b.steps))
            return name
        end
        note_types!(b, f, args, dotted)
        return reference!(b, f === typeof ? types[1] : eltype(types[1]))
    end
    if own_method && any(a -> is_active(b, a), args)
        own = string(show_call(ref, false), " runs a method of yours here, whose steps the gradient follows. Write its result with dots, as in `2 .* (x .- p)`")
        value = try
            opened!(b, f, ref, args, false)
        catch e
            e isa GradientError || rethrow()
            refuse_inside(e, own, ": ")
        end
        value === nothing || return Opened(value)
        is_discrete(Base.promote_op(f, types...)) && return call!(b, f, ref, args; dotted)
        refuse(own, ": its types are not known")
    end
    # Julia adds A + B + s * I from the left. Only a binary sum knows
    # which matrix supplies the size of I and shifts just its diagonal.
    if f === (+) && !dotted && length(args) > 2 && any(T -> T <: LinearAlgebra.UniformScaling, types) &&
            any(T -> T <: AbstractMatrix, types) && any(a -> is_active(b, a), args)
        total = first(args)
        for i in 2:length(args)
            total = apply!(b, +, ref, Any[total, args[i]], false)
        end
        return total
    end
    if f === (*) && length(args) > 2 && any(a -> is_active(b, a), args)
        dotted || Base.promote_op(*, types...) !== Union{} || refuse("a product of a ", join(types, ", a "), ", which Julia does not have")
        ordered = dotted ? nothing : in_julias_order!(b, ref, args)
        ordered === nothing || return ordered
        if !dotted && types[end] <: AbstractVector && types[end-1] <: AbstractMatrix
            last_ones = apply!(b, f, ref, args[end-1:end], dotted)
            return apply!(b, f, ref, Any[args[1:end-2]..., last_ones], dotted)
        end
        first_ones = apply!(b, f, ref, args[1:end-1], dotted)
        return apply!(b, f, ref, Any[first_ones, args[end]], dotted)
    end
    # Some of these write another sum, such as that of `v` for that of `v'`.
    dotted || own_method || refuse_own_ways_inside(b, f, args)
    step = dotted || own_method ? nothing : matrix_call!(b, f, args)
    step === nothing || return step
    if !dotted && b.forward && !own_method &&
            (f === reduce && length(args) == 2 || f === mapreduce && length(args) == 3) && is_active(b, last(args))
        total = reduce_vector!(b, f, ref, args, types)
        total === nothing || return total
    end
    if !dotted && any(a -> is_active(b, a), args) && any(is_array, types)
        if f === (*) && length(args) == 2 && all(is_array, types)
            row = get(b.definitions, args[1], nothing)
            if row isa Statement && is_one_of(row.f, (adjoint, transpose)) && all(T -> T <: AbstractVector,
                    (atom_type(b, only(row.args)), types[2]))
                return write_instead!(b, dot, only(row.args), args[2])
            end
        elseif f === (+) || f === (-) || f === (*) || f === (/) && is_number(types[2])
            row = row_call!(b, f, ref, args)
            row === nothing || return row
            f === (+) || f === (-) ? without_dots!(b, f, ref, args) : nothing
            dotted = true
            # The method for these arrays was read above. The dots are another call. A method of
            # another package is taken to go entry by entry, as Julia's does.
            why = why_its_dots_write(b, f, args)
            why === nothing || refuse(show_call(ref, true), why)
        end
    end
    f isa OwnedRule && b.forward && any(a -> is_active(b, a), args) &&
        return ruled!(b, f, ref, dotted ? plain!(b, args) : args, dotted && any(is_array, types))
    f isa OwnedArrayRule && b.forward && any(a -> is_active(b, a), args) && return ruled!(b, f, ref, args, dotted)
    step = !dotted ? nothing : f === (+) ? plus_unit_matrix!(b, args) : f === (*) ? dotted_unit!(b, args) : nothing
    step === nothing || return step
    if !dotted && b.forward && !own_method && (f === map || f === foldl || f === foldr || f === mapfoldl || f === mapfoldr)
        value = over_vector!(b, f, args, types)
        value === nothing || return Opened(value)
    end
    result = opened!(b, f, ref, args, dotted)
    result === nothing || return Opened(result)
    looks = look_inside!(b, f, args, dotted)
    checked!(b, call!(b, f, ref, args; dotted), looks)
end

"""
Check the operands of `f`, `+` or `-` without a dot, before the same call with one. Only dots repeat
a number or an array along an axis that it does not have. So a number beside an array is refused,
and arrays with other axes must have one size: Julia takes them where those axes have length 1.
"""
function without_dots!(b::Builder, f, ref, args)
    types = Type[atom_type(b, a) for a in args]
    for T in types, S in types
        is_array(T) && is_number(S) && !hasmethod(f, Tuple{T,S}) &&
            refuse(show_call(ref, false), " of an array and a number is no method of Julia's. Write it with a dot, as in `x .+ 2.0`")
    end
    arrays = filter(a -> a isa Symbol && is_array(b.types[a]), args)
    for x in arrays
        y = first(arrays)
        axes_of(b, x) === axes_of(b, y) && continue
        # With the matrix in front, `size_check` would compare its rows or its columns alone.
        push!(b.sizes, axes_of(b, x) === :full ? (size_name(b, y), size_name(b, x)) : (size_name(b, x), size_name(b, y)))
    end
end

"""
`zero(x)`, `similar(x)` or `similar(x, n...)` of an array of numbers as `zeros` of that size, or
`nothing`: what stands in the last two is open, and ReactiveKernels uses the memory of `zeros` again.
"""
function zeros_like!(b::Builder, f, x, more)
    x isa Symbol && !any(a -> a isa Union{Each,Parts}, more) || return nothing
    types = Type[atom_type(b, a) for a in more]
    all(T -> T <: Integer || T <: Type, types) || return nothing
    T = Base.promote_op(f, atom_type(b, x), types...)
    T <: Array{<:Number} && isconcretetype(T) || return nothing
    # A type with parameters has no name that stands for it alone.
    E = eltype(T)
    E isa DataType && isempty(E.parameters) || return nothing
    given = Any[a for (a, S) in zip(more, types) if S <: Integer]
    isempty(given) || return write!(b, zeros, type_name(E), given...)
    sizes = ndims(T) == 1 ? Any[write!(b, length, x; base = :n)] : Any[write!(b, size, x, k; base = :n) for k in 1:ndims(T)]
    shaped_like!(b, write!(b, zeros, type_name(E), sizes...), x)
end
# The vector whose size `x` was made with, or `x`. A loop that needs only the sum of what it
# writes into `x` then leaves no array behind that is made to be counted.
made_like(b::Builder, x) = x
function made_like(b::Builder, x::Symbol)
    made = get(b.definitions, x, nothing)
    made isa Statement && made.f === zeros && b.types[x] <: Vector || return x
    n = get(b.definitions, last(made.args), nothing)
    n isa Statement && n.f === length && !n.dotted && only(n.args) isa Symbol || return x
    y = only(n.args)
    b.types[y] <: Vector && size_name(b, y) === size_name(b, x) ? y : x
end

# `x[i]`, with `end` and `:`. Each index is lowered once and in the scope of the read: what `x[k += 1]` sets
# holds from there on.
function lower_read!(b::Builder, s::Scope, args)
    array = lower!(b, s, args[1])
    index = nothing
    if array isa Parts
        index = length(args) == 2 ? Any[lower_index!(b, s, with_end(args[2], length(array.atoms)))] : nothing
        k = index === nothing ? nothing : only(index)
        k isa Union{Int,QuoteNode} && return part(array, k isa QuoteNode ? k.value : k)
        array = whole!(b, array)
    end
    known = known_value(b, array)
    if known isa Union{Tuple,NamedTuple} && length(args) == 2
        index === nothing && (index = Any[lower_index!(b, s, with_end(args[2], length(known)))])
        held = of_known!(b, getindex, Any[array, only(index)])
        held === nothing || return held
    end
    index === nothing && (index = lower_indices!(b, s, args[1], array, args[2:end]))
    why = why_an_index_writes(b, Any[array; index])
    why === nothing || refuse("an index", why)
    value = read_written!(b, array, index)
    keep_maker!(b, value, MadeBy(getindex, Any[array; index], false))
    value
end
function read_written!(b::Builder, array, index)
    just_written = written_there(b, array, index)
    just_written === nothing || return just_written
    # An entry of a vector that a loop carries is one of the matrix that all of them are in.
    column = column_of(b, array)
    column === nothing || length(index) != ndims(atom_type(b, array)) || !all(i -> (T = atom_type(b, i); T <: Integer && T !== Bool), index) ||
        return write!(b, getindex, column[1], index..., column[2])
    read_at!(b, array, index...)
end
lower_index!(b::Builder, s::Scope, i) = i === :(:) ? GlobalRef(Base, :(:)) : lower!(b, s, i)
# In `f(x)[end]` Julia has the array already when it comes to `end`. Of an array with a name it asks the name.
function lower_indices!(b::Builder, s::Scope, x, array, places)
    name = x isa Symbol ? x : gensym(:array)
    x isa Symbol || (s.names[name] = array)
    index = lower_each!(s, enumerate(places), Any[array]) do (k, i)
        lower_index!(b, s, with_end(i, name, k, length(places)))
    end
    x isa Symbol || delete!(s.names, name)
    index
end
with_end(x, array, k, n) = x
with_end(x::Symbol, array, k, n) = x !== :end ? x :
    n == 1 ? Expr(:call, GlobalRef(Base, :lastindex), array) : Expr(:call, GlobalRef(Base, :lastindex), array, k)
with_end(x::Expr, array, k, n) =
    x.head === :ref ? Expr(:ref, with_end(x.args[1], array, k, n), x.args[2:end]...) : Expr(x.head, (with_end(a, array, k, n) for a in x.args)...)
