# What stands under every gradient. A name that no line assigns would be looked up in the
# author's module, and a global of that name would give a wrong number without an error.
# `spelled` writes a function whose name is in `b.used` with its module, so such a name
# never means a global on purpose.

"""
Go through the line `x` of a gradient, and add to `there`, the names that have a value by
then, what it assigns. Each line becomes a statement of its own in the kernel, so a name
that is assigned inside its value ends with it.
"""
function only_assigned_line!(b::Builder, there, x)
    Meta.isexpr(x, :(=), 2) || return only_assigned!(b, copy(there), x)
    only_assigned!(b, copy(there), x.args[2])
    assign!(b, there, x.args[1])
end

# The same inside a line, as it runs: a read of a name of `b.used` without a value is refused.
only_assigned!(::Builder, there, x) = nothing
only_assigned!(b::Builder, there, x::Symbol) =
    x in b.used && !(x in there) && refuse("a line of the gradient reads `", x, "`, which no line before it assigns. ",
        "The mistake is in `gradient_kernel`, not in the kernel")
function only_assigned!(b::Builder, there, x::Expr)
    look(y, names = there) = only_assigned!(b, names, y)
    if x.head in (:quote, :inert)
        return
    elseif x.head === :kw
        look(x.args[2])
    elseif x.head === :tuple
        # `(; a = x)` names its parts and assigns nothing.
        foreach(y -> look(Meta.isexpr(y, :(=), 2) ? y.args[2] : y), x.args)
    elseif x.head === :(=)
        look(x.args[2])
        assign!(b, there, x.args[1])
    elseif x.head === :for
        inside = copy(there)
        foreach(y -> look(y, inside), x.args)
    elseif x.head === :if
        look(x.args[1])
        # Only what both arms assign has a value after them.
        arms = map(y -> (names = copy(there); look(y, names); names), x.args[2:end])
        length(arms) == 2 && union!(there, intersect(arms...))
    else
        foreach(y -> look(y), x.args)
    end
    nothing
end
assign!(::Builder, there, to::Symbol) = push!(there, to)
assign!(b::Builder, there, to::Expr) = to.head === :tuple ? foreach(y -> assign!(b, there, y), to.args) : only_assigned!(b, there, to)
