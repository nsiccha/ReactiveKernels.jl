# Laws and keywords. A law such as `normal(m, s)` or `poisson(; log_rate = r)` is
# only its parameters, which stay steps of their own. A call of one of its methods
# is the graph of that method, as ReactiveKernels gives it to its printers.

"A law whose parameters are values of the kernel."
struct Law
    object::Any
    parameters::Parts
end
"A method of a law, `normal(m, s).logpdf`, before it is called."
struct LawMethod
    law::Law
    name::Symbol
end
atom_type(b::Builder, l::Law) = law_type(l.object, atom_type(b, l.parameters))
atom_type(::Builder, m::LawMethod) = refuse("the method `", m.name, "` of a law as a value")
is_active(b::Builder, l::Law) = is_active(b, l.parameters)
whole!(::Builder, l::Law) = refuse("a law is handed on whole")
leaves(l::Law) = refuse("a law as the result of a statement with a loop")
pieces(l::Law) = pieces(l.parameters)
pieces(m::LawMethod) = pieces(m.law)

function law!(b::Builder, object, head, args::Vector{Any}, names, values)
    isempty(names) || isempty(args) || refuse("the law `", head, "` with some parameters by name and some by position")
    isempty(names) || return Law(object, Parts(values, names))
    positions = law_parameters(object)
    positions isa Tuple && length(positions) == length(args) ||
        refuse("the law `", head, "` with ", length(args), " parameters by position")
    Law(object, Parts(args, collect(Symbol, positions)))
end
"`law.name`: a parameter, or a method."
law_part(l::Law, name::Symbol) = name in l.parameters.names ? part(l.parameters, name) : LawMethod(l, name)

function called_law!(b::Builder, m::LawMethod, args::Vector{Any}, dotted::Bool)
    p = law_plan(m.law.object, Tuple(m.law.parameters.names), m.name)
    atoms = Any[m.law.parameters.atoms; args]
    if any(a -> a isa Column, atoms)
        # A law of a column: its steps are those of the cell.
        dotted || return called_kernel!(b, p, m.name, atoms)
        all(a -> is_number(atom_type(b, a)), m.law.parameters.atoms) ||
            refuse_without_loop("`", m.name, "` with a dot, of a law of a column, in the cell of a plate")
        arrays = beside_columns!(b, m.name, atoms)
        entries = Type[(T = atom_type(b, a); is_array(T) ? eltype(T) : T) for a in arrays]
        return column_like(b, for_each_entry!((cell, operands) -> called_kernel!(cell, p, m.name, operands), b, m.name, arrays, entries), atoms)
    end
    in_cells = any(a -> a isa Each, atoms)
    if !in_cells && !(dotted && any(a -> is_array(atom_type(b, a)), args))
        dotted && refuse_what_dots_run_over(b, m.name, args)
        return called_kernel!(b, p, m.name, atoms)
    end
    in_cells && only_numbers(b, m.name, atoms)
    arrays = Any[whole(a) for a in atoms]
    entries = Type[(T = atom_type(b, a); is_array(T) ? eltype(T) : T) for a in arrays]
    value = for_each_entry!((cell, operands) -> called_kernel!(cell, p, m.name, operands), b, m.name, arrays, entries)
    in_cells ? one_per_cell!(b, value, atoms) : value
end

# --- keywords -------------------------------------------------------------------------

"The arguments of a call by position, and the names and expressions of those by keyword."
function by_keyword(head, args)
    positional, names, given = Any[], Symbol[], Any[]
    for a in args, x in (Meta.isexpr(a, :parameters) ? a.args : (a,))
        Meta.isexpr(x, :...) && refuse("the call of `", head, "` with a splat")
        named = Meta.isexpr(x, :kw, 2) ? x.args : Meta.isexpr(a, :parameters) && x isa Symbol ? (x, x) : nothing
        named === nothing ? push!(positional, x) : (push!(names, named[1]); push!(given, named[2]))
    end
    allunique(names) || refuse("the call of `", head, "` with one keyword twice")
    positional, names, given
end

# Julia passes the keywords as one named tuple to a method of `Core.kwcall`, which
# fills in the defaults and calls the function's body. That method is taken apart like
# any other helper. What it asks about the names is known here.
function with_keywords!(b::Builder, f, head, args::Vector{Any}, names, values, dotted::Bool)
    f isa Function && !(parentmodule(f) in (Base, Core)) && !dotted ||
        refuse("the call of `", head, "` with keyword arguments")
    apply!(b, Core.kwcall, GlobalRef(Core, :kwcall), Any[Parts(values, names), f, args...], false)
end
"""
The law that `kwcall(t, normal)` makes, or `nothing` for another call. Julia 1.12 and later read a global such as `normal`
before the call, so `normal(; location = m)` in a function comes with its keywords in a variable `t`.
"""
function law_by_keywords!(b::Builder, s::Scope, f, args)
    f === Core.kwcall && VERSION >= v"1.12-" && length(args) == 2 && args[1] isa Symbol && args[2] isa Union{Symbol,GlobalRef} || return nothing
    given, law = lower!(b, s, args[1]), lower!(b, s, args[2])
    law isa GlobalRef && (law = getglobal(law.mod, law.name))
    is_law(law) && given isa Parts && given.names !== nothing || return nothing
    law!(b, law, args[2], Any[], given.names, given.atoms)
end
const NO_PAIRS = typeof(pairs(NamedTuple()))
"What Julia's keyword method asks about the names of the keywords, or `nothing` for another call."
function of_keywords(b::Builder, f, args)
    p = isempty(args) ? nothing : first(args)
    f === (!) && p isa Bool && return !p
    f === isempty && length(args) == 1 && p isa Symbol && atom_type(b, p) <: NO_PAIRS && return true
    # From Julia 1.11 on it asks `isempty(diff_names(keys(given), (:a, :b)))`, before that `structdiff` as below.
    # The names that the function has stand in its lowered code as a tuple that is already made.
    if f === Base.diff_names && length(args) == 2 && p isa Parts && all(n -> n isa QuoteNode, p.atoms) && args[2] isa Tuple{Vararg{Symbol}}
        left = Symbol[n.value for n in p.atoms if !(n.value in args[2])]
        # With names, as what `structdiff` leaves, so that `isempty` is answered for both by one line.
        return Parts(Any[QuoteNode(n) for n in left], left)
    end
    p isa Parts && p.names !== nothing || return nothing
    f === keys && VERSION >= v"1.11-" && length(args) == 1 && p.names !== PAIR && return Parts(Any[QuoteNode(n) for n in p.names])
    f === isdefined && length(args) == 2 && args[2] isa QuoteNode && return args[2].value in p.names
    f === getfield && length(args) == 2 && args[2] isa QuoteNode && return part(p, args[2].value)
    # Of names that are left over. What `pairs` gives holds `:a => p.a`, and is no named tuple.
    f === pairs && length(args) == 1 && isempty(p.atoms) && return write!(b, pairs, whole!(b, p))
    f === isempty && length(args) == 1 && return isempty(p.atoms)
    if f === Base.structdiff && length(args) == 2 && args[2] isa Type && args[2] <: NamedTuple
        left = findall(n -> !(n in fieldnames(args[2])), p.names)
        return Parts(p.atoms[left], p.names[left])
    end
    nothing
end
