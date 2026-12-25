# The core computes some compositions as one function that keeps its digits, however
# they are written: `log1p(-logistic(x))` is `log1mlogistic(x)`. Taken apart as it is
# written, such a composition has a slope that loses what the value keeps: 3% of it at
# `x = 34`, and beyond 800 it is not a number. So these steps follow the core. It is
# asked how it computes a call that the gradient flows through, and that is taken apart.
#
# The value beside the gradient is then the core's, bit for bit, but for `log1pexp` of one
# number, also where the core puts it for something else, as for `log1p(-logistic(x))`.
# There the value shares the slope's exponential (`softplus_number!`) and is at most 2
# units in the last place from the exact one.
#
# What the core computes this way does not depend on the kernel being prepared with
# `simplify = false`: the density that comes with the gradient is this one then too.

# The core follows a name to the call that made it, but it reads the operands of these
# only where they stand in place, as in `1 / (1 + exp(-x))`.
const READ_IN_PLACE = (+, -, /)

"How the values a call reads were made, as the core reads it: `made` has the name of what stands in place."
struct Asked
    names::Set{Symbol}
    definitions::Dict{Symbol,Any}
    made::Dict{Expr,Symbol}
end
define!(::Asked, ::Builder, a, depth) = nothing
function define!(asked::Asked, b::Builder, a::Symbol, depth)
    a in asked.names && return
    push!(asked.names, a)
    s = depth == 0 ? nothing : get(b.definitions, a, nothing)
    s isa Statement && s.ref isa GlobalRef || return
    # Without a dot, a function of a matrix is not that of its entries: `log.(exp(A))` is not `A`.
    s.dotted || s.f === sum || !any(x -> is_array(atom_type(b, x)), s.args) || return
    foreach(x -> define!(asked, b, x, depth - 1), s.args)
    in_place(x) = x
    in_place(x::Symbol) = (call = get(asked.definitions, x, x); call isa Expr && (asked.made[call] = x); call)
    asked.definitions[a] = core_spelling(s.ref, s.f in READ_IN_PLACE ? map(in_place, s.args) : s.args, s.dotted)
    nothing
end

# `logaddexp` is taken apart in `softplus.jl`, with the values and the slopes of this one.
same_function(f, ref) = f, ref
same_function(::typeof(tie_exact_logaddexp), ref) = logaddexp, GlobalRef(RK.LogExpFunctions, :logaddexp)
# `log(sum(exp.(x)))`, and `logsumexp(x)` as the author may write it.
array_rule!(w::Sweep, ::Union{typeof(shifted_logsumexp),typeof(logsumexp)}, s::Statement, c) =
    give!(w, only(s.args), over_entries!(w.b, share_of, only(s.args), s.name, c))

"""
    as_the_core!(builder, f, ref, args, dotted; base) -> the result's atom, or nothing

The call `f(args...)` in the steps by which the core computes it together with the
calls that made `args`, or `nothing` where it computes it as it is written.
"""
function as_the_core!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool; base)
    # The slopes of arithmetic lose nothing as it is written.
    ref isa GlobalRef && !is_cheap(f) && f !== (/) && any(a -> is_active(b, a), args) || return nothing
    asked = Asked(Set{Symbol}(), Dict{Symbol,Any}(), Dict{Expr,Symbol}())
    foreach(a -> define!(asked, b, a, 6), args)
    isempty(asked.definitions) && return nothing
    form = stable_form(core_spelling(ref, args, dotted), asked.definitions, asked.names)
    form === nothing && return nothing
    operands = Any[operand!(b, asked, a) for a in form.operands]
    entry(a) = (T = atom_type(b, a); dotted && is_array(T) ? eltype(T) : T)
    source = recorded_source(form.f, map(entry, operands))
    source === nothing && return nothing

    # Its steps for one entry come first.
    cell = Builder(b.mod)
    cell.forward = false
    names, meaning = Dict{Symbol,Any}(pairs(source.constants)), Dict{Symbol,Any}()
    for (name, a) in zip(source.names, operands)
        names[name] = a
        a isa Symbol || continue
        x = names[name] = fresh!(cell, name)
        cell.types[x], meaning[x] = entry(a), a
    end
    result = lower!(cell, Scope(names, source.module_), source.body)
    steps = live(Block(cell.steps, Any[result]))
    all(s -> s isa Statement, steps) && atom_type(cell, result) === Base.promote_op(f, map(entry, args)...) || return nothing

    here(a) = a isa Symbol ? meaning[a] : a
    for s in steps
        T, x = cell.types[s.name], here(last(s.args))
        meaning[s.name] = !(s.f in (float, convert)) ? call!(b, same_function(s.f, s.ref)..., Any[here(a) for a in s.args];
                dotted, base = s.name === result ? base : :v, as_written = true) :
            entry(x) === T ? x : with_entries!(b, T, x)
    end
    x = here(result)
    # `log.(exp.(x))` is `x`, in an array of its own as the author wrote it: a write into
    # one of the two leaves the other as it is.
    dotted && x in operands ? call!(b, identity, GlobalRef(Base, :identity), Any[x]; dotted, base, as_written = true) : x
end

# What the core's form reads: a value of these steps, a number, a function, or `-x`.
operand!(::Builder, ::Asked, a) = a
function operand!(b::Builder, asked::Asked, a::Expr)
    haskey(asked.made, a) && return asked.made[a]
    f = getglobal(a.args[1].mod, a.args[1].name)
    operands = Any[operand!(b, asked, x) for x in a.args[2:end]]
    f === Val ? Val(only(operands)) : apply!(b, f, a.args[1], operands, false)
end
