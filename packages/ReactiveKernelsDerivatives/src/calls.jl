# A call that has no derivative of its own is taken apart into the steps of its
# body. ReactiveKernels reads that body, as it does for its printers.

# The calls being taken apart, so that one that comes back to itself ends.
const OPEN_CALLS = :ReactiveKernelsDerivatives_open_calls

# These read the bits of a number. What they give looks like a whole number,
# which has no derivative, but the number can be put together from it again.
const READS_BITS = Set{Any}(Any[reinterpret, Core.bitcast, Base.significand, Base.exponent, Base.frexp])

const FROM_BITS = Set{Any}(Any[reinterpret, Core.bitcast])

# A function may read the bits far inside, and what it gives is taken for a whole
# number. A number put together from computed bits may move with the inputs, and
# that cannot be told here. The bits of an input are data.
function refuse_computed_bits(b::Builder, ref, args, types, dotted::Bool)
    any(T -> T <: Type{<:AbstractFloat}, types) || return
    any(((a, T),) -> is_discrete(T) && haskey(b.definitions, a), zip(args, types)) &&
        refuse(show_call(ref, dotted), " makes a number from its bits, and those are computed")
end

reads_bits(mod::Module, x) = false
reads_bits(mod::Module, x::Symbol) = isdefined(mod, x) && getglobal(mod, x) in READS_BITS
reads_bits(mod::Module, x::GlobalRef) = isdefined(x.mod, x.name) && getglobal(x.mod, x.name) in READS_BITS
reads_bits(mod::Module, x::Expr) = any(a -> reads_bits(mod, a), x.args)

# Whether the reverse has a rule for a call of `f` with these operands.
function has_reverse(b::Builder, f, args, types, dotted::Bool)
    f isa Type || f === ifelse || f === getproperty || f in FLAT && return true
    if !dotted && any(is_array, types)
        return which(array_rule!, Tuple{Sweep,Core.Typeof(f),Statement,Any}) !==
            which(array_rule!, Tuple{Sweep,Any,Statement,Any})
    end
    partials = scalar_partials(f, :result, Any[Symbol("operand_", k) for k in eachindex(args)])
    partials !== nothing &&
        all(k -> !is_active(b, args[k]) || partials[k] !== nothing, eachindex(args))
end

"""
    opened!(builder, f, ref, args, dotted) -> the result's atom, or nothing

Take the call `f(args...)` apart where a gradient flows into it and the reverse has
no rule for it. `nothing` where the call stays one step.
"""
function opened!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool)
    b.forward || return nothing
    types = Type[atom_type(b, a) for a in args]
    if any(a -> a isa Each, args) && all(T -> is_number(T) || T <: Type, types)
        # In the cell of a plate: over the arrays that have an entry for each cell.
        value = opened!(b, f, ref, Any[whole(a) for a in args], true)
        return value === nothing ? nothing : one_per_cell!(b, value, args)
    end
    dotted = dotted && any(is_array, types)
    f in FROM_BITS && refuse_computed_bits(b, ref, args, types, dotted)
    any(a -> is_active(b, a), args) || return nothing
    has_reverse(b, f, args, types, dotted) && return nothing
    f in READS_BITS && refuse(show_call(ref, dotted), " reads the bits of a number")
    entries = dotted ? Type[is_array(T) ? eltype(T) : T for T in types] : types
    # Which method runs has to follow from the types alone.
    f isa Function && Base.isdispatchtuple(Tuple{Core.Typeof(f),entries...}) || return nothing
    source = source_of(f, entries)
    # A comparison, a length or a whole number does not move with the operands.
    if is_discrete(Base.promote_op(f, entries...))
        source isa NamedTuple && reads_bits(source.module_, source.body) &&
            refuse(show_call(ref, dotted), " reads the bits of a number")
        return nothing
    end
    source === nothing && return nothing
    source isa String && refuse("no derivative is known for ", show_call(ref, dotted), ": ", source)
    # The same function with other types is another method, such as the one that
    # fills in a default.
    key = (f, entries)
    open = get(task_local_storage(), OPEN_CALLS, ())
    key in open && refuse(show_call(ref, dotted), " calls itself")
    length(open) < 100 || refuse(show_call(ref, dotted), " is called from within 100 other calls")
    task_local_storage(OPEN_CALLS, (open..., key)) do
        try
            dotted ? each_entry!((cell, operands) -> opened_body!(cell, f, source, operands, entries), b, ref, args, entries) :
                opened_body!(b, f, source, args, types)
        catch e
            e isa GradientError || rethrow()
            refuse("in ", show_call(ref, dotted), ": ", e.message)
        end
    end
end

function opened_body!(b::Builder, f, source, args, types)
    names = Dict{Symbol,Any}(zip(source.names, args))
    if source.trailing !== nothing
        whole, rest = source.trailing
        names[whole] = Parts(Any[names[r] for r in rest])
    end
    scope = Scope(names, source.module_)
    result = has_loop(source.body) ? region!(b, scope, source.body, [:from_a_loop]) : lower!(b, scope, source.body)
    # A recorded body does not have the type that the function declares for its result.
    declared = Base.promote_op(f, types...)
    given = atom_type(b, result)
    given === declared && return result
    source.recorded && is_number(declared) && is_number(given) && isconcretetype(declared) ||
        refuse("the result is a ", declared, ", not a ", given)
    as_number!(b, declared, result)
end

"A call of a kernel inside an expression, as the steps of its graph `p`."
function called_kernel!(b::Builder, p::Plan, head, args::Vector{Any})
    length(p.have) == length(args) || refuse("the kernel `", head, "` is called with ", length(args), " of its ",
        length(p.have), " inputs")
    length(p.want) == 1 || refuse("the kernel `", head, "`, which has several results, inside an expression")
    values = Dict{Any,Any}()
    for (v, a) in zip(p.have, args)
        atom_type(b, a) <: valtype(v) || refuse("the input `", v.name, "` of the kernel `", head, "` is a ", valtype(v),
            ", not a ", atom_type(b, a))
        values[canon_id(p.graph, v.id)] = a
    end
    foreach(r -> recipe!(b, p, values, r), p.recipes)
    values[canon_id(p.graph, only(p.want).id)]
end

# --- how Julia's lowered code writes a dot --------------------------------------------

"""
What a call that Julia's lowering writes for syntax stands for, or `nothing`: a
dotted call is `materialize(broadcasted(f, x))` there, and `x^2` is
`literal_pow(^, x, Val(2))`.
"""
function written_by_lowering!(b::Builder, s::Scope, f, args)
    if f === Base.materialize && length(args) == 1
        return lower!(b, s, args[1])
    elseif f === Base.broadcasted && length(args) >= 1
        inner = args[1] isa Union{Symbol,Expr,GlobalRef} ? first(callee(b, s, args[1])) : args[1]
        inner === Base.literal_pow && return literal_power!(b, s, args[2:end], true)
        return lower_call!(b, s, args[1], args[2:end], true)
    elseif f === Base.literal_pow
        return literal_power!(b, s, args, false)
    end
    nothing
end
function literal_power!(b::Builder, s::Scope, args, dotted::Bool)
    length(args) == 3 || refuse("a power with ", length(args), " operands")
    power = args[3] isa QuoteNode ? args[3].value : args[3]
    power isa Val || (power = Meta.isexpr(power, :call) ? Val(last(power.args)) : refuse("the power `", power, "`"))
    apply!(b, ^, GlobalRef(Base, :^), Any[lower!(b, s, args[2]), typeof(power).parameters[1]], dotted)
end
const WRITTEN_BY_LOWERING = Set{Any}(Any[Base.materialize, Base.broadcasted, Base.literal_pow])
