# A call that has no derivative of its own is taken apart into the steps of its
# body. ReactiveKernels reads that body, as it does for its printers.

# The calls being taken apart, so that one that comes back to itself ends.
const OPEN_CALLS = :ReactiveKernelsDerivatives_open_calls

# Whether the reverse has a rule for a call of `f` with these operands.
function has_reverse(b::Builder, f, args, types, dotted::Bool)
    (f isa Type || f === ifelse || f === getproperty || f in FLAT) && return true
    if !dotted && any(T -> is_array(T) || is_followed(T), types)
        return which(array_rule!, Tuple{Sweep,Core.Typeof(f),Statement,Any}) !==
            which(array_rule!, Tuple{Sweep,Any,Statement,Any})
    end
    partials = scalar_partials(f, :result, Any[Symbol("operand_", k) for k in eachindex(args)])
    partials !== nothing &&
        all(k -> !is_active(b, args[k]) || partials[k] !== nothing, eachindex(args))
end

# A number that is written into a text or an error can be shown and compared there. No
# gradient flows through either, so it must not come back out as a number.
const ONLY_TELLS = Union{Bool,AbstractString,Exception}
is_message(T) = T <: Union{AbstractString,AbstractChar,Symbol,Exception} || T <: AbstractArray && is_message(eltype(T)) ||
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && any(is_message, fieldtypes(T))
"Whether `a` is a text or an error, or holds one, that something moving went into."
tells_of_moving(b::Builder, a) = a isa Parts ? any(x -> tells_of_moving(b, x), a.atoms) :
    whole(a) isa Symbol && haskey(b.types, whole(a)) && is_message(atom_type(b, a)) && reads_active(b, whole(a))

"""
    opened!(builder, f, ref, args, dotted) -> the result's atom, or nothing

Take the call `f(args...)` apart where a gradient flows into it and the reverse has
no rule for it. `nothing` where the call stays one step.
"""
function opened!(b::Builder, f, ref, args::Vector{Any}, dotted::Bool)
    b.forward || return nothing
    types = Type[atom_type(b, a) for a in args]
    if any(a -> a isa Column, args)
        value = dotted ? opened!(b, f, ref, beside_columns!(b, ref, args), true) : nothing
        return value === nothing ? nothing : column_like(b, value, args)
    end
    if any(a -> a isa Each, args) && all(T -> is_number(T) || T <: Type, types)
        # In the cell of a plate: over the arrays that have an entry for each cell.
        value = opened!(b, f, ref, Any[whole(a) for a in args], true)
        return value === nothing ? nothing : one_per_cell!(b, value, args)
    end
    dotted = dotted && any(is_array, types)
    entries = dotted ? Type[is_array(T) ? eltype(T) : T for T in types] : types
    any(a -> tells_of_moving(b, a), args) && !(Base.promote_op(f, entries...) <: ONLY_TELLS) &&
        refuse(show_call(ref, dotted), " reads a text or an error made from a value that the gradient flows through")
    any(a -> is_active(b, a), args) || return nothing
    if !runs_an_own_method(b, f, entries)
        has_reverse(b, f, args, types, dotted) && return nothing
        value = at_log_abs!(b, f, ref, args, dotted)
        value === nothing || return value
    end
    f in READS_BITS && refuse(show_call(ref, dotted), " reads the bits of a number")
    # A comparison, a length or a whole number does not move with the operands.
    result = Base.promote_op(f, entries...)
    if is_discrete(result)
        result <: ONLY_TELLS || !takes_bits(Tuple{Core.Typeof(f),entries...}) ||
            refuse(show_call(ref, dotted), " may hand out the bits of a number; if a function of Julia's does the same, such as `length` or `size`, call that one")
        return nothing
    end
    # Which method runs has to follow from the types alone.
    f isa Function && Base.isdispatchtuple(Tuple{Core.Typeof(f),entries...}) || return nothing
    source = source_of(f, entries)
    source === nothing && return nothing
    # Whether `f` equals a function of Julia's is not asked: that would run a method of the author's.
    source isa String && refuse("no derivative is known for ", show_call(ref, dotted), ": ", source,
        "; to keep it as it is, wrap it in a `scalar_derivative_rule` with its derivative, or in a `derivative_rule` for arrays; ",
        "if a function of Julia's does the same, call that one")
    # Julia may leave the zeros of a triangle out; its entries as a plain matrix are the same.
    dotted && (args = plain!(b, args))
    note_types!(b, f, args, dotted)
    # The same function with other types is another method, such as the one that
    # fills in a default.
    key = (f, entries)
    open = get(task_local_storage(), OPEN_CALLS, ())
    any(k -> first(k) === f && last(k) == entries, open) && refuse(show_call(ref, dotted), " calls itself")
    length(open) < 100 || refuse(show_call(ref, dotted), " is called from within 100 other calls")
    task_local_storage(OPEN_CALLS, (open..., key)) do
        try
            dotted ? for_each_entry!((cell, operands) -> opened_body!(cell, f, source, operands, entries), b, ref, args, entries) :
                opened_body!(b, f, source, args, types)
        catch e
            e isa GradientError || rethrow()
            refuse_inside(e, "in ", show_call(ref, dotted), ": ")
        end
    end
end

function opened_body!(b::Builder, f, source, args, types)
    # A package extension writes a method for a function of another package.
    reads_on_in!(b, Any[source.module_, home_of(Core.Typeof(f))])
    names = Dict{Symbol,Any}(zip(source.names, args))
    if source.trailing !== nothing
        whole, rest = source.trailing
        names[whole] = Parts(Any[names[r] for r in rest])
    end
    refuse_late_dots(source.module_, source.body)
    # The caller hears of no write into what it hands in: neither `w .= x`, which gives `w`
    # another vector here alone, nor `w[i] = x`, whose slope its later reads would miss.
    scope, before = Scope(names, source.module_, source.body, Symbol[], Any[args...]), length(b.steps)
    result = has_loop(source.body) ? region!(b, scope, source.body, [:from_a_loop]) : lower!(b, scope, source.body)
    only_into_its_own(b, args, @view b.steps[before+1:end])
    # A recorded body does not have the type that the function declares for its result.
    declared = Base.promote_op(f, types...)
    given = atom_type(b, result)
    # Julia may know less about the result than the steps do, as for a law made inside.
    given <: declared && return result
    source.recorded && is_number(declared) && is_number(given) && isconcretetype(declared) ||
        refuse("the result is a ", declared, ", not a ", given)
    as_number!(b, declared, result)
end

"Refuse a statement or a function that is given `args` and whose steps, `steps`, write into an array that one of them shows."
function only_into_its_own(b::Builder, args, steps)
    written = stored_arrays(steps)
    isempty(written) || all(a -> isdisjoint(memory(b, a), written), args) || refuse("it writes into an array it is given")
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
    reads_on_in!(b, line_modules!(Any[], p.recipes))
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
"""
`literal_pow(f, x, Val(2))`, which Julia writes for `x^2`. It is `f(x, 2)`, unless the author has a method for `literal_pow`
itself. The `^` of a module can be a function of the author's.
"""
function literal_power!(b::Builder, s::Scope, args, dotted::Bool)
    length(args) == 3 || refuse("a power with ", length(args), " operands")
    power = args[3] isa QuoteNode ? args[3].value : args[3]
    power isa Val || (power = Meta.isexpr(power, :call) ? Val(last(power.args)) : refuse("the power `", power, "`"))
    p = typeof(power).parameters[1]
    f, ref = callee(b, s, args[1])
    f isa Function || refuse("a power by `", args[1], "`")
    power!(b, f, f === (^) ? GlobalRef(Base, :^) : ref, args[1], lower!(b, s, args[2]), p, dotted)
end
"Whether Julia writes a `literal_pow` for the call of `head` with `args`, as for `x^2`."
is_literal_power(head, args) = length(args) == 2 && args[2] isa Int && (head isa GlobalRef ? head.name : head) === :^
# The call `f(x, p)` with a `p` that stands in the code. `name` is how the author names `f`.
function power!(b::Builder, f, ref, name, x, p, dotted::Bool)
    # Julia writes a `literal_pow` for the gradient's own `x^2` too, so a power of data runs what the author wrote for it.
    if f !== (^) || is_active(b, x)
        refuse_an_own_power(b, f, name, x, p, dotted)
    elseif dotted && !is_array(atom_type(b, x))
        # A dot over a number is written as a plain call, also of data.
        refuse_the_dots_of_a_power(b, f, name, x, p)
    end
    apply!(b, f, ref, Any[x, p], dotted; in_the_text = true)
end
# Whether `x .^ 2` is `abs2.(x)`: the author can have a method for one of them, for the numbers of `x`.
function is_a_square(b::Builder, x)
    T = atom_type(b, x)
    E = entries_under_a_dot(T)
    !runs_an_own_method(b, Base.literal_pow, Any[typeof(^), E, Val{2}]) && !runs_an_own_method(b, ^, Any[E, Int]) && !runs_an_own_method(b, abs2, Any[E]) &&
        why_its_dots_write(b, Base.literal_pow, Any[^, x, Val(2)]) === nothing && why_its_dots_write(b, abs2, Any[x]) === nothing
end
"Refuse `f(x, p)` with a `p` that stands in the code, where the author has a method for the `literal_pow` that Julia calls for it."
function refuse_an_own_power(b::Builder, f, name, x, p, dotted::Bool)
    T = atom_type(b, x)
    refuse_an_own_method(b, Base.literal_pow, Any[Core.Typeof(f), dotted ? entries_under_a_dot(T) : T, Val{p}])
    dotted && refuse_the_dots_of_a_power(b, f, name, x, p)
end
# The author can have a method for the dots of a `literal_pow` too, which is not one for those of `f`.
function refuse_the_dots_of_a_power(b::Builder, f, name, x, p)
    why = why_its_dots_write(b, Base.literal_pow, Any[f, x, Val(p)])
    why === nothing || refuse("`", name, "` under a dot, with a power that stands in the code,", why)
end
"""
The exponent `p` of `x^p` or `x.^p` where it has a name in the code, as in `n = -1; x^n`. Julia calls `^` there, and `literal_pow` for a number in
the text. It keeps a name, by a step `power = identity(p)`, unless both do the same. The slope takes the number (`with_its_exponent`).
"""
function exponent!(b::Builder, x, p, dotted::Bool)
    T = atom_type(b, x)
    E = dotted ? entries_under_a_dot(T) : T
    is_as_in_the_text(b, x, E, p, dotted) && return p
    refuse_an_own_method(b, identity, Any[Int])
    write!(b, identity, p; base = :power)
end
"The step `s`, a power `x^n` where `n` has a name by `exponent!`, with the number in place of the name."
function with_its_exponent(b::Builder, s::Statement)
    s.f === (^) && length(s.args) == 2 && s.args[2] isa Symbol || return s
    named = get(b.definitions, s.args[2], nothing)
    named isa Statement && named.f === identity && only(named.args) isa Int || return s
    Statement(s.name, s.f, s.ref, Any[s.args[1], only(named.args)], s.dotted)
end
"Whether Julia gives the same for `x^p` with a name for `p` and with the number in the text. `E` is the type of `x`, or of an entry under a dot."
function is_as_in_the_text(b::Builder, x, E, p, dotted::Bool)
    E === Union{} && return true
    runs_an_own_method(b, Base.literal_pow, Any[typeof(^), E, Val{p}]) && return false
    dotted && why_its_dots_write(b, Base.literal_pow, Any[^, x, Val(p)]) !== nothing && return false
    # Data of any other type, such as a `Rational`, runs what the author's line runs.
    isconcretetype(E) && E <: Union{Base.IEEEFloat,Base.BitInteger,Bool} || return is_active(b, x)
    # `2^n` throws for an `n` that is -1, and `1^n` is an `Int`. With the number in the text both are a `Float64`.
    E <: Integer && return p >= 0
    # The power of these is computed in more digits, and comes to the same.
    E in (Float16, Float32) && isempty(replaced_in_julia()) && return true
    # `literal_pow` writes these out, as `x * x` and `inv(x)`, and calls `^` for the others. `^` computes with an error term: for `1.32e-153`
    # and an `n` that is 2 it gives another last digit, and for `-0.0` and an `n` that is 1 a `0.0` before Julia 1.12.
    !(p in -2:3)
end
const WRITTEN_BY_LOWERING = identity_table(Any[Base.materialize, Base.broadcasted, Base.literal_pow])

"""
Refuse code in which an array is written into after the dots that read it and before Julia works them out. For
`3 .* x .+ (x[1] = 2.0)` the lowered code of a function has `t = broadcasted(*, 3, x)`, then the write, and then
`materialize(broadcasted(+, t, 2.0))`. Here `t` is worked out where it stands.
"""
function refuse_late_dots(mod::Module, x)
    x isa Expr || return
    foreach(a -> refuse_late_dots(mod, a), x.args)
    late(t) = refuse("a write between `", t, "`, which reads arrays with dots, and the place where Julia works that out; write into the array on a line before or after it")
    is_call_of(mod, x, Base.broadcasted) && any(writes_somewhere, x.args) && late(x)
    x.head === :block || return
    kept = Set{Symbol}()
    for (k, a) in enumerate(x.args)
        names = kept_dots!(Set{Symbol}(), mod, a, kept)
        union!(kept, names)
        for t in names
            last_one = findlast(a -> t in named_within!(Set{Symbol}(), a), x.args)
            any(writes_somewhere, @view x.args[k+1:last_one]) && late(t)
        end
    end
end
"The function that `x` names in code of the module `mod`, or `nothing`."
function function_named(mod::Module, x)
    x isa GlobalRef && return isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : nothing
    x isa Symbol && return isdefined(mod, x) ? getglobal(mod, x) : nothing
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode || return x
    M, name = function_named(mod, x.args[1]), x.args[2].value
    M isa Module && name isa Symbol && isdefined(M, name) ? getglobal(M, name) : nothing
end
is_call_of(mod::Module, x, f) = Meta.isexpr(x, :call) && function_named(mod, first(x.args)) === f
"The names that `x` gives to dots that are not worked out yet, or to what holds one of `kept`."
kept_dots!(names, mod::Module, x, kept) = names
function kept_dots!(names, mod::Module, x::Expr, kept)
    holds(a) = a isa Symbol ? a in kept || a in names : a isa Expr && !is_call_of(mod, a, Base.materialize) && (is_call_of(mod, a, Base.broadcasted) || any(holds, a.args))
    foreach(a -> kept_dots!(names, mod, a, kept), x.args)
    x.head === :(=) && first(x.args) isa Symbol && holds(x.args[2]) && push!(names, first(x.args))
    names
end
"Whether `x` writes into an array, by a call such as `fill!(x, 1.0)` too."
function writes_somewhere(x)
    x isa Expr || return false
    any(writes_somewhere, x.args) || !isempty(written_names!(Set{Symbol}(), x)) && return true
    x.head === :call || return false
    f = first(x.args)
    name = f isa Function ? nameof(f) : f isa GlobalRef ? f.name : Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode ? f.args[2].value : f
    name isa Symbol && endswith(String(name), '!') && !(name in (:!, Symbol(".!")))
end

"""
What a refusal says about the recipe `r`, called as a whole with operands of these types,
if it writes into one of them. Of a plate the recipes of its cell are asked, not the
core's code around them.
"""
function why_it_writes(r::Recipe, types, around = NOWHERE, standing = (), meets = nothing)
    recipe_kind(r) === :plate || return why_it_writes(Tuple{Core.Typeof(called_function(r.op)),types...}, around, standing, meets)
    for (q, inputs) in recipes_of_a_cell(r, types)
        why = why_it_writes(q, inputs, around, standing, meets)
        why === nothing || return why
    end
    nothing
end
"The recipes of the cell of the plate `r`, each with the types of its inputs, where the plate gets operands of these types."
function recipes_of_a_cell(r::Recipe, types)
    (; cell, shared) = plate_parts(r)
    first(recipes_inside(cell, Any[k in shared || !(T <: Union{AbstractArray,Tuple,Ref}) ? T : eltype(T) for (k, T) in enumerate(types)]))
end
"The recipes of `p`, each with the types of its inputs, where the inputs of `p` have the types `types`, and the type of each value."
function recipes_inside(p::Plan, types)
    id(v) = canon_id(p.graph, v.id)
    known = Dict{Any,Any}()
    for (v, T) in zip(p.have, types)
        known[id(v)] = T
    end
    recipes = map(p.recipes) do q
        inputs = Type[get(known, id(v), valtype(v)) for v in q.inputs]
        for v in q.outputs
            known[id(v)] = isconcretetype(valtype(v)) || length(q.outputs) > 1 ? valtype(v) : result_type(q, inputs)
        end
        q, inputs
    end
    recipes, known
end
writes_into_operands(r::Recipe, types) = why_it_writes(r, types) !== nothing
