# A function of arrays that ReactiveKernels owns with its reverse, such as `rk_symmetric_eigvecs`.
# The core splits its graph in two, and the gradient calls the halves: the first gives the value and
# what the second reads, the second the cotangents. Nothing is computed twice.

"`name`, which `stage_primal` gave together with `kept`. The gradient flows through the operands `args`."
struct KnownReverse <: KnownStep
    name::Symbol
    rule::Any
    mask::Any
    kept::Symbol
    args::Vector{Any}
end

# Its type follows from the position, which `x[k]` has as a number.
part_of_tuple!(b::Builder, x, k; base...) = (f = element_function(k); call!(b, f, reference!(b, f), Any[x]; base...))

"Refuse an owned rule one of whose operations may write into what it is given. Each is asked on its own, as those of a kernel. Those of the reverse are not asked."
function reads_only(b::Builder, rule::OwnedArrayRule, ref, args)
    before = mark(b)
    try
        cut_results!(quiet(b), value_cut(rule), ref, args)
    catch e
        e isa GradientError || rethrow()
        refuse_inside(e, "`", rule_name(rule), "`: ")
    finally
        take_back!(b, before)
    end
    true
end

function ruled!(b::Builder, rule::OwnedArrayRule, ref, args::Vector{Any}, dotted::Bool)
    name = string("`", rule_name(rule), "`")
    dotted && refuse(name, ": the reverse of this function is written for one call, not for a dot")
    any(a -> a isa Union{Column,Each,Parts}, args) && refuse(name, " of a value for each cell of a plate, or of a tuple")
    flags = Tuple(is_active(b, a) for a in args)
    length(flags) == length(rule_inputs(rule)) || refuse(name, " cannot be called with ", length(flags), " arguments")
    mask = array_rule_mask(rule, flags)
    mask === nothing && refuse(name, " has no reverse in ", join(("`$x`" for (x, flag) in zip(rule_inputs(rule), flags) if flag), " and "))
    # `false`: these are the rule's own steps, which the reverse does not run backwards.
    q = quiet(b)
    both = write!(q, stage_primal, ref, mask, args...; base = :staged)
    T = atom_type(b, both)
    T <: Tuple{Any,Tuple} && isconcretetype(T) || refuse(name, " cannot be called with ", join((atom_type(b, a) for a in args), ", "))
    value, kept = part_of_tuple!(q, both, 1), part_of_tuple!(q, both, 2; base = :kept)
    push!(b.active, value)
    push!(b.steps, KnownReverse(value, ref, mask, kept, Any[a for (a, flag) in zip(args, flags) if flag]))
    value
end

function hand_back!(w::Sweep, s::KnownReverse)
    b = w.b
    c = total!(w, s.name)
    c === nothing && return
    w.inside === nothing || s.name in w.inside.own || refuse("the value `", s.name, "` of a rule apart from its derivatives")
    # The reverse takes the cotangent as the value is: an array, not one number for all its entries.
    c = is_array(b.types[s.name]) ? of_type!(b, s.name, c) : as_number!(b, b.types[s.name], c)
    all_ = write!(b, stage_reverse, s.rule, s.mask, s.kept, c; base = :cotangents)
    for (k, x) in enumerate(s.args)
        give!(w, x, part_of_tuple!(b, all_, k; base = string(x, "_bar")))
    end
end
