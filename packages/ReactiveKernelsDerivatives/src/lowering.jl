# From what the author wrote to steps. Only the forms listed here are taken
# apart. Anything else that the gradient flows through is refused by name.

"What names mean inside one recipe."
struct Scope
    names::Dict{Symbol,Any}
    mod::Module
end
Base.copy(s::Scope) = Scope(copy(s.names), s.mod)
"What a name holds that cannot be read here, and why."
struct Unreadable
    why::String
end
const SET_IN_BRANCH = Unreadable("is assigned inside a branch and read after it")
const NOT_SET = Unreadable("is read before it is set")

bound_name(x) = nothing
bound_name(x::Symbol) = x
bound_name(x::Expr) = x.head in (:(=), :(::)) ? bound_name(x.args[1]) : nothing
# The names a `let` body declares with `local`. They are its own from its first
# line on; those of a `let` inside it are not.
local_names!(names, x) = names
function local_names!(names, x::Expr)
    x.head === :let && return names
    x.head === :local && union!(names, filter(!isnothing, map(bound_name, x.args)))
    foreach(a -> local_names!(names, a), x.args)
    names
end

const LOOPS = (:for, :while, :generator, :comprehension, :typed_comprehension, :flatten)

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
    if head === :block
        result = nothing
        for a in args
            a isa LineNumberNode || (result = lower!(b, s, a))
        end
        result
    elseif head === :(=)
        name = args[1] isa Symbol ? args[1] : Meta.isexpr(args[1], :(::), 2) ? args[1].args[1] : nothing
        name isa Symbol || refuse("the assignment `", ex, "`: only a single name can be assigned")
        value = lower!(b, s, args[2])
        Meta.isexpr(args[1], :(::), 2) && (value = converted!(b, value, lower!(b, s, args[1].args[2])))
        s.names[name] = value
    elseif head === :local
        foreach(a -> Meta.isexpr(a, :(=), 2) && lower!(b, s, a), args)
        nothing
    elseif head === :let
        inside = copy(s)
        bindings = Meta.isexpr(args[1], :block) ? args[1].args : Any[args[1]]
        foreach(a -> lower!(b, inside, a), bindings)
        # What the head of the `let` binds or its body declares `local` is new.
        # Any other name of the outside is the same variable inside.
        declared = local_names!(Set{Symbol}(), args[2])
        foreach(name -> inside.names[name] = NOT_SET, declared)
        own = union!(Set{Symbol}(filter(!isnothing, map(bound_name, bindings))), declared)
        result = lower!(b, inside, args[2])
        for (name, value) in inside.names
            haskey(s.names, name) && !(name in own) && (s.names[name] = value)
        end
        result
    elseif head === :(::) && length(args) == 2
        lower!(b, s, args[1])
    elseif head === :if || head === :elseif
        length(args) == 3 || refuse("an `if` without `else`: `", ex, "`")
        choice!(b, s, lower!(b, s, args[1]), args[2], args[3])
    elseif head === :&&
        choice!(b, s, lower!(b, s, args[1]), length(args) == 2 ? args[2] : Expr(:&&, args[2:end]...), false)
    elseif head === :||
        choice!(b, s, lower!(b, s, args[1]), true, length(args) == 2 ? args[2] : Expr(:||, args[2:end]...))
    elseif head === :comparison
        lower!(b, s, Expr(:&&, (Expr(:call, args[k], args[k-1], args[k+1]) for k in 2:2:length(args)-1)...))
    elseif head === :call
        lower_call!(b, s, args[1], args[2:end], false)
    elseif head === :. && length(args) == 2 && Meta.isexpr(args[2], :tuple)
        lower_call!(b, s, args[1], args[2].args, true)
    elseif head === :. && length(args) == 2 && args[2] isa QuoteNode
        owner = module_of(s, args[1])
        owner === nothing ? write!(b, getproperty, lower!(b, s, args[1]), args[2]) : GlobalRef(owner, args[2].value)
    elseif head === :ref
        lower_read!(b, s, args)
    elseif head === :vect
        any(a -> Meta.isexpr(a, :...), args) && refuse("`", ex, "`: a splat")
        write!(b, Base.vect, (lower!(b, s, a) for a in args)...)
    elseif head === :tuple && !any(a -> Meta.isexpr(a, (:(=), :parameters, :...)), args)
        write!(b, tuple, (lower!(b, s, a) for a in args)...)
    elseif head === Symbol("'")
        write!(b, adjoint, lower!(b, s, args[1]))
    elseif head === :macrocall
        lower!(b, s, macroexpand(s.mod, ex))
    elseif head === :meta || head === :inbounds
        nothing
    elseif head in LOOPS
        refuse("a loop (`", head, "`)")
    else
        refuse("`", ex, "` (", head, ")")
    end
end

module_of(s::Scope, x) = nothing
module_of(s::Scope, x::Symbol) =
    !haskey(s.names, x) && isdefined(s.mod, x) && getglobal(s.mod, x) isa Module ? getglobal(s.mod, x) : nothing
function module_of(s::Scope, x::Expr)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode || return nothing
    owner = module_of(s, x.args[1])
    name = x.args[2].value
    owner isa Module && isdefined(owner, name) && getglobal(owner, name) isa Module ? getglobal(owner, name) : nothing
end

function converted!(b::Builder, value, type)
    T = type isa GlobalRef ? getglobal(type.mod, type.name) : type
    T isa Type && atom_type(b, value) <: T && return value
    type isa Union{GlobalRef,Symbol} || refuse("a conversion to `", type, "`")
    write!(b, convert, type, value)
end

# Both blocks are written apart from each other, so that only one of them runs.
function choice!(b::Builder, s::Scope, condition, yes, no)
    condition isa Each && return choice_in_cells!(b, s, condition, yes, no)
    assigned = Set{Symbol}()
    arms = map((yes, no)) do ex
        arm, inside = nested(b), copy(s)
        result = lower!(arm, inside, ex)
        for (name, value) in inside.names
            haskey(s.names, name) && s.names[name] === value || push!(assigned, name)
        end
        arm, result
    end
    # In the cell of a plate, one side can be the same in every cell.
    cells = findfirst(((_, result),) -> result isa Each, collect(Any, arms))
    like = cells === nothing ? nothing : size_name(arms[cells][1], arms[cells][2].name)
    blocks = map(arms) do (arm, result)
        like === nothing || (result = in_all_cells!(arm, result, like))
        checked = sized!(arm, result, arm.sizes)
        # The way back through this side reads its arrays too.
        for step in arm.steps, name in results_of(step)
            size_name(arm, name) === name || (b.parent[name] = size_name(arm, name))
        end
        Block(arm.steps, Any[checked], arm.sizes)
    end
    # An `if` has no names of its own, so these are seen after it.
    foreach(name -> s.names[name] = SET_IN_BRANCH, assigned)
    types = Type[atom_type(b, only(block.results)) for block in blocks]
    allequal(types) || refuse("a branch gives ", join(types, " or "))
    name = fresh!(b, :chosen)
    b.types[name] = first(types)
    b.forward && carries(first(types)) &&
        any(block -> is_active(b, only(block.results)), blocks) && push!(b.active, name)
    push!(b.steps, Choice([name], condition, blocks...))
    like === nothing && return name
    b.parent[name] = like
    Each(name)
end

# --- calls -------------------------------------------------------------------------

# The function a call names, and how to name it.
function callee(b::Builder, s::Scope, x)
    atom = x isa Expr ? lower!(b, s, x) : x isa Symbol ? lower!(b, s, x) : x
    atom isa GlobalRef && return getglobal(atom.mod, atom.name), atom
    atom isa Symbol && haskey(b.bindings, atom) && return b.bindings[atom], atom
    atom isa Union{Function,Type} && return atom, GlobalRef(parentmodule(atom), nameof(atom))
    refuse("a call of `", x, "`, which is not a function known when the gradient is written")
end

function lower_call!(b::Builder, s::Scope, head, args, dotted::Bool)
    any(a -> Meta.isexpr(a, (:kw, :parameters, :...)), args) &&
        refuse("the call of `", head, "` with keyword arguments or a splat")
    any(a -> Meta.isexpr(a, :->), args) && refuse("the call of `", head, "` with a function written in place")
    name = head isa Symbol ? head : head isa GlobalRef ? head.name : nothing
    if name isa Symbol && !(head isa Symbol && haskey(s.names, head))
        text = String(name)
        if startswith(text, ".") && length(text) > 1 && Base.isoperator(Symbol(text[2:end]))
            plain = Symbol(text[2:end])
            head, dotted = head isa GlobalRef ? GlobalRef(head.mod, plain) : plain, true
        end
    end
    f, ref = callee(b, s, head)
    f isa KernelSpec && refuse("the kernel `", head, "` is called inside an expression or a branch; ",
        "give its result a name of its own")
    # `sum(f, x)` is `sum(f.(x))`.
    if f === sum && !dotted && length(args) == 2
        g, gref = callee(b, s, args[1])
        return write!(b, sum, call!(b, g, gref, Any[lower!(b, s, args[2])]; dotted = true))
    end
    apply!(b, f, ref, Any[lower!(b, s, a) for a in args], dotted)
end

# `*`, `+`, `-` and `/` of arrays that work entry by entry are written that way,
# and a product of several factors two at a time. A product that ends in a matrix
# times a vector starts there, as Julia's does: `A * B * x` is two products with
# a vector instead of one of two matrices.
function apply!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool)
    f === identity && !dotted && return only(args)
    types = Type[atom_type(b, a) for a in args]
    if f === (*) && length(args) > 2 && any(a -> is_active(b, a), args)
        if !dotted && types[end] <: AbstractVector && types[end-1] <: AbstractMatrix
            last_ones = apply!(b, f, ref, args[end-1:end], dotted)
            return apply!(b, f, ref, Any[args[1:end-2]; last_ones], dotted)
        end
        first_ones = apply!(b, f, ref, args[1:end-1], dotted)
        return apply!(b, f, ref, Any[first_ones, args[end]], dotted)
    elseif !dotted && any(a -> is_active(b, a), args) && any(is_array, types)
        if f === (*) && length(args) == 2 && all(is_array, types)
            row = get(b.definitions, args[1], nothing)
            if row isa Statement && row.f in (adjoint, transpose) && all(T -> T <: AbstractVector,
                    (atom_type(b, only(row.args)), types[2]))
                return write!(b, dot, only(row.args), args[2])
            end
        elseif f === (+) || f === (-) || f === (*) || f === (/) && is_number(types[2])
            dotted = true
        end
    end
    call!(b, f, ref, args; dotted)
end

# `x[i]`, with `end` and `:`.
function lower_read!(b::Builder, s::Scope, args)
    array = lower!(b, s, args[1])
    inside = copy(s)
    index = map(enumerate(args[2:end])) do (k, i)
        i === :(:) && return GlobalRef(Base, :(:))
        lower!(b, inside, with_end(i, args[1], k, length(args) - 1))
    end
    write!(b, getindex, array, index...)
end
with_end(x, array, k, n) = x
with_end(x::Symbol, array, k, n) = x !== :end ? x :
    n == 1 ? Expr(:call, GlobalRef(Base, :lastindex), array) : Expr(:call, GlobalRef(Base, :lastindex), array, k)
with_end(x::Expr, array, k, n) =
    x.head === :ref ? Expr(:ref, x.args[1], x.args[2:end]...) : Expr(x.head, (with_end(a, array, k, n) for a in x.args)...)
