# The core computes some compositions as one function that keeps its digits, however
# they are written: `log1p(-logistic(x))` is `log1mlogistic(x)`. Taken apart as it is
# written, such a composition has a slope that loses what the value keeps: 3% of it at
# `x = 34`, and beyond 800 it is not a number. So these steps follow the core. It is
# asked how it computes a call that the gradient flows through, and that is taken apart.
#
# The value beside the gradient is then the core's, bit for bit, with three exceptions.
# `log1pexp` of one number, also written as `log1p(exp(x))` or `log(1 + exp(x))`, shares the
# slope's exponential (`softplus_number!`) and is at most 2 units in the last place from
# the exact one. And `loggamma(a + m) - loggamma(a)` is not the core's one function in the
# same places: here also for a fractional `m` above 32 and where the sum or one of the calls
# has a name, there also where many entries share an `a` that is written with dots or made
# in the cell of a plate. The one function is the more exact for a large `a`. And a Student
# prior reads a `nu` of 32 bits in the type of its result, where the core takes `log(nu)`
# in 32 bits: the value here has the digits of 64.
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
    asked.definitions[a] = core_spelling(s.ref, is_one_of(s.f, READ_IN_PLACE) ? map(in_place, s.args) : s.args, s.dotted)
    nothing
end

# `logaddexp` is taken apart in `softplus.jl`, with the values and the slopes of this one.
same_function(f, ref) = f, ref
same_function(::typeof(tie_exact_logaddexp), ref) = logaddexp, GlobalRef(RK.LogExpFunctions, :logaddexp)
# `log(sum(exp.(x)))`, and `logsumexp(x)` as the author may write it.
array_rule!(w::Sweep, ::Union{typeof(shifted_logsumexp),typeof(logsumexp)}, s::Statement, c) =
    give!(w, only(s.args), over_entries!(w.b, share_of, only(s.args), s.name, c))

"The function by which the core computes the call, and its operands as atoms, or `nothing`."
function form_of_the_core!(b::Builder, ref, args::Vector{Any}, dotted::Bool)
    asked = Asked(Set{Symbol}(), Dict{Symbol,Any}(), Dict{Expr,Symbol}())
    foreach(a -> define!(asked, b, a, 6), args)
    isempty(asked.definitions) && return nothing
    form = stable_form(core_spelling(ref, args, dotted), asked.definitions, asked.names)
    form === nothing ? nothing : (; form.f, operands = Any[operand!(b, asked, a) for a in form.operands])
end

"""
    as_the_core!(builder, f, ref, args, dotted; base) -> the result's atom, or nothing

The call `f(args...)` in the steps by which the core computes it together with the
calls that made `args`, or `nothing` where it computes it as it is written.
"""
function as_the_core!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool; base)
    ref isa GlobalRef && any(a -> is_active(b, a), args) || return nothing
    # The slopes of arithmetic lose nothing as it is written, but for one difference.
    f === (-) && return gamma_difference!(b, ref, args, dotted; base)
    (is_cheap(f) || f === (/)) && return nothing
    form = form_of_the_core!(b, ref, args, dotted)
    form === nothing && return nothing
    operands = form.operands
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
    result = lower!(cell, Scope(names, source.module_, nothing, Symbol[], Any[], declared_types(source.body, keys(names))), source.body)
    steps = live(Block(cell.steps, Any[result]))
    all(s -> s isa Statement, steps) && atom_type(cell, result) === Base.promote_op(f, map(entry, args)...) || return nothing

    here(a) = a isa Symbol ? meaning[a] : a
    for s in steps
        T, x = cell.types[s.name], here(last(s.args))
        meaning[s.name] = !is_one_of(s.f, (float, convert)) ? call!(b, same_function(s.f, s.ref)..., Any[here(a) for a in s.args];
                dotted, base = s.name === result ? base : :v, as_written = true, by_entry = true) :
            entry(x) === T ? x : with_entries!(b, T, x)
    end
    x = here(result)
    # `log.(exp.(x))` is `x`, in an array of its own as the author wrote it: a write into
    # one of the two leaves the other as it is.
    dotted && x in operands ? call!(b, identity, GlobalRef(Base, :identity), Any[x]; dotted, base, as_written = true) : x
end

"""
The call `f(args..., z)` of `z = exp(x)`, or of `z = (exp(x) - 0.0) / s`, by the function of
`log(abs(z))` that `f` has for the core, or `nothing`. It is finite where `z` is not, as for a
Student prior on a scale `exp(x)`. The numbers are converted first, as the core does.
"""
function at_log_abs!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool)
    g = of_log_abs(f)
    g !== nothing && ref isa GlobalRef || return nothing
    form = form_of_the_core!(b, ref, args, dotted)
    form === nothing && return nothing
    call(h, xs...) = apply!(b, h, GlobalRef(parentmodule(h), nameof(h)), Any[xs...], dotted)
    entry(a) = is_array(atom_type(b, a)) ? eltype(atom_type(b, a)) : atom_type(b, a)
    # Whether a `c` from outside is 0 shows in the call only. Then `f` runs as it is written.
    x, over... = form.f === at_exp ? form.operands[3:3] :
        form.f === at_exp_over && form.operands[4] isa Number && iszero(form.operands[4]) ? form.operands[3:5] : return nothing
    more = form.operands[(form.f === at_exp ? 4 : 6):end]
    T, R = float(promote_type(entry(x), map(entry, over)...)), Base.promote_op(f, map(entry, args)...)
    R <: AbstractFloat && Base.promote_op(g, T, map(_ -> R, more)...) === R || return nothing
    as(S, a) = entry(a) === S ? a : a isa Number ? S(a) : with_entries!(b, S, a)
    x = as(T, x)
    isempty(over) || (x = call(-, no_range!(b, x), call(log, call(abs, as(T, last(over))))))
    # The core takes `log(nu)` of a `nu` of 32 bits in 32 bits, also where the result has 64.
    call(g, x, Any[as(R, a) for a in more]...)
end

# `loggamma(a + m) - loggamma(a)` goes to 0 beside its two terms where `a` is large, and so
# does its slope beside their slopes: at `a = 1e16` nothing is left of it. The core's
# function for the two has a rule with a slope of its own.
function gamma_difference!(b::Builder, ref, args, dotted; base)
    made(a) = a isa Symbol ? get(b.definitions, a, nothing) : nothing
    calls = map(made, args)
    length(args) == 2 && all(s -> s isa Statement && s.ref isa GlobalRef && is_loggamma(s.f), calls) || return nothing
    # Not where `loggamma(a)` runs once for many differences: made before a loop, or with one
    # number `a` for many entries. The one function took four times as long there for counts
    # above 32. The core takes the plain difference too if `a` comes from outside the plate.
    all(s -> any(x -> x === s, b.steps), calls) || return nothing
    is_array(atom_type(b, args[1])) == is_array(atom_type(b, args[2])) == dotted || return nothing
    # The core sees the two together where their calls stand in the difference, and the sum
    # in its call. The other operand keeps its name, also where it is a sum itself.
    names = Symbol[]
    noted(a) = (a isa Symbol && !(a in names) && push!(names, a); a)
    function spelled(s, open)
        x = only(s.args)
        sum = open ? made(x) : nothing
        inner = sum isa Statement && sum.f === (+) && sum.ref isa GlobalRef ? core_spelling(sum.ref, map(noted, sum.args), dotted) : noted(x)
        core_spelling(s.ref, Any[inner], dotted)
    end
    for open in ((true, false), (false, true))
        form = stable_form(core_spelling(ref, Any[spelled(s, o) for (s, o) in zip(calls, open)], dotted), Dict{Symbol,Any}(), names)
        form !== nothing && form.f === gamma_increment && return gamma_step!(b, form.operands, dotted; base)
    end
    nothing
end
function gamma_step!(b::Builder, operands, dotted; base)
    _, a, m, _, swapped = operands
    entry(x) = (T = atom_type(b, x); dotted && is_array(T) ? eltype(T) : T)
    # For other types the core computes the difference as it is written.
    entry(a) === Float64 && entry(m) <: Union{Float64,Base.BitInteger} || return nothing
    x = apply!(b, logrising, GlobalRef(RK, :_rk_logrising), Any[a, m], dotted)
    swapped ? call!(b, -, GlobalRef(Base, :-), Any[x]; dotted, base, as_written = true) : x
end

# What the core's form reads: a value of these steps, a number, a function, or `-x` with or without a dot.
operand!(::Builder, ::Asked, a) = a
function operand!(b::Builder, asked::Asked, a::Expr)
    haskey(asked.made, a) && return asked.made[a]
    dotted = a.args[1] == GlobalRef(RK, :_native_broadcasted)
    ref, rest... = dotted ? a.args[2:end] : a.args
    f = getglobal(ref.mod, ref.name)
    operands = Any[operand!(b, asked, x) for x in rest]
    f === Val && return Val(only(operands))
    x = f === (-) && length(operands) == 1 ? negated(b, only(operands)) : nothing
    x === nothing ? apply!(b, f, ref, operands, dotted) : x
end
# `x` for a step `v = -x` or `v = .-x` of floats: the core asks for `-v` where it reads `exp.(v)`.
negated(::Builder, v) = nothing
function negated(b::Builder, v::Symbol)
    s = get(b.definitions, v, nothing)
    s isa Statement && s.f === (-) && length(s.args) == 1 || return nothing
    x, T = only(s.args), atom_type(b, v)
    atom_type(b, x) === T && (is_array(T) ? eltype(T) : T) <: AbstractFloat ? x : nothing
end
