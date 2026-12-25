# A rule that ReactiveKernels owns is one graph with a value and its derivatives.
# A call of it becomes the steps of that graph, so that value and derivatives
# share what they have in common, and `live` leaves out what nobody reads.

"""
A value whose derivatives are known: `partials[k]` is that in `args[k]`, or
`nothing` where none is needed. It stands behind the steps that compute them, and
writes nothing itself. The reverse stops here: the step that gives the value is the
rule's own, and is not run backwards.
"""
struct Known
    name::Symbol
    args::Vector{Any}
    partials::Vector{Any}
end
results_of(::Known) = ()
pure(::Known) = true
can_throw(::Builder, ::Known) = false
only_gives_its_result(::Builder, ::Known) = nothing

function hand_back!(w::Sweep, s::Known)
    b = w.b
    c = total!(w, s.name)
    c === nothing && return
    # The step beside it is not run backwards, but one elsewhere would be.
    w.inside === nothing || s.name in w.inside.own || refuse("the value `", s.name, "` of a rule apart from its derivatives")
    T = eltype(b.types[s.name])
    for (x, p) in zip(s.args, s.partials)
        is_active(b, x) && p !== nothing || continue
        p isa Number && iszero(p) && continue
        c_x = times!(b, T, c, p)
        if is_number(atom_type(b, x)) && is_array(b.types[s.name])
            c_x = is_array(atom_type(b, c_x)) ? summed!(b, eltype(b.types[x]), c_x) :
                times!(b, eltype(b.types[x]), c_x, write!(b, length, size_name(b, s.name)))
        end
        give!(w, x, c_x)
    end
end

# The same steps without a gradient in them.
quiet(b::Builder) = Builder(b.mod, b.types, Set{Symbol}(), b.bindings, b.definitions, b.own, b.used,
    b.calls, b.parent, b.sizes, b.steps, true, b.apart)

"The call `rule(args...)` of an owned rule into which a gradient flows, with a dot or without."
function ruled!(b::Builder, rule::OwnedRule, ref, args::Vector{Any}, dotted::Bool)
    # In the cell of a plate: over the arrays that have an entry for each cell.
    if any(a -> a isa Each, args)
        only_numbers(b, ref, args)
        return one_per_cell!(b, ruled!(b, rule, ref, Any[whole(a) for a in args], true), args)
    end
    types = Type[atom_type(b, a) for a in args]
    entries = dotted ? Type[is_array(T) ? eltype(T) : T for T in types] : types
    Base.promote_op(rule, entries...) === Union{} &&
        refuse(show_call(ref, dotted), " cannot be called with ", join(types, ", "))
    dotted || return ruled!(b, rule, ref, args)
    each_entry!((cell, operands) -> ruled!(cell, rule, ref, operands), b, ref, args, entries)
end

# The same for one entry, as the steps of the rule's graph.
function ruled!(b::Builder, rule::OwnedRule, ref, args::Vector{Any})
    flags = Tuple(is_active(b, a) for a in args)
    cut = rule_cut(rule, flags)
    before = length(b.steps)
    q = quiet(b)
    names, types = Dict{Symbol,Any}(zip(cut.names, args)), Dict{Symbol,Type}()
    for step in cut.steps
        if step.kind === :declare
            types[step.output] = step.what
        elseif step.kind === :check
            # The operands' types are known here, so the check is made here.
            Base.promote_op(step.what, (atom_type(b, names[a]) for a in step.args)...) === Nothing ||
                refuse(show_call(ref, false), " cannot be called with ", join((atom_type(b, a) for a in args), ", "))
        else
            outputs = step.output isa Symbol ? (step.output,) : step.output
            values = operation!(q, step.what, Any[a isa Symbol ? names[a] : a for a in step.args], length(outputs))
            for (name, x) in zip(outputs, values)
                T = get(types, name, nothing)
                names[name] = T === nothing ? x : as_number!(q, T, x)
            end
        end
    end
    results = Any[names[n] for n in cut.results]
    value, partials = results[1], results[2:end]
    known!(b, own_name!(b, value, before), ref, args, Any[flag ? popfirst!(partials) : nothing for flag in flags])
end

"`value` under a name that a step after the first `before` gave: not a number, an operand or a step of the author's."
own_name!(b::Builder, value, before::Int) =
    any(s -> value in results_of(s), @view b.steps[before+1:end]) ? value : over_entries!(quiet(b), identity, value)

"Let the gradient flow through `value` by its known derivatives, from here on."
function known!(b::Builder, value::Symbol, ref, args::Vector{Any}, partials::Vector{Any})
    push!(b.active, value)
    is_array(b.types[value]) && one_size!(b, value, ref, args, Type[atom_type(b, a) for a in args])
    push!(b.steps, Known(value, args, partials))
    value
end

"The `n` results of one operation of a graph: its source taken apart, or a call of the function it is."
function operation!(b::Builder, op, args::Vector{Any}, n::Int)
    source = operation_source(op)
    value = if source === nothing
        apply!(b, op, reference!(b, op), args, false)
    else
        names = Dict{Symbol,Any}(zip(source.names, args))
        for (name, captured) in pairs(source.captures)
            names[name] = bound!(b, name, captured)
        end
        inside = Scope(names, source.module_)
        body = source.body
        while Meta.isexpr(body, :block) && count(a -> !(a isa LineNumberNode), body.args) == 1
            body = only(a for a in body.args if !(a isa LineNumberNode))
        end
        n > 1 && Meta.isexpr(body, :tuple, n) && return Any[lower!(b, inside, a) for a in body.args]
        lower!(b, inside, body)
    end
    value isa Parts && n > 1 && return Any[part(value, k) for k in 1:n]
    n == 1 ? Any[value] : Any[write!(b, getindex, value, k) for k in 1:n]
end

"The number `x` as a `T`, as `convert` gives it."
as_number!(b::Builder, T::Type, x::Number) = convert(T, x)
as_number!(b::Builder, T::Type, x) =
    atom_type(b, x) === T ? x : write!(b, convert, GlobalRef(parentmodule(T), nameof(T)), x)

"How to name the function `f` in the steps."
function reference!(b::Builder, f)
    ref = function_name(f)
    ref === nothing ? bound!(b, f isa Function ? nameof(f) : :operation, f) : ref
end
