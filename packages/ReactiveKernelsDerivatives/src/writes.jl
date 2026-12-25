# Whether a called function writes into an array it is handed. The steps of a gradient
# say what each value is, not when, so such a write would be lost or come too late.

# Functions of Julia's that write only into the first of their operands.
const WRITES_FIRST = Set{Any}(Any[setindex!, setproperty!, Core.setfield!, copyto!, fill!, push!, pushfirst!, append!, prepend!,
    insert!, resize!, sizehint!, empty!, pop!, popfirst!, deleteat!, splice!, get!, delete!, merge!, union!, sort!, reverse!,
    Base.materialize!, Base.unsafe_store!, Base.unsafe_copyto!, LinearAlgebra.mul!, sum!, prod!, cumsum!, cumprod!])
# Functions of Julia's whose result is a new array. What it holds is not new.
const MAKES_NEW = Set{Any}(Any[copy, deepcopy, collect, similar, zeros, ones, fill, trues, falses, map, filter, Base.materialize,
    +, -, *, /, \, vcat, hcat, cat, repeat, sort, sortperm, unique, reverse, findall, cumsum, cumprod, diff, permutedims, inv,
    accumulate, mapslices, Base.vect, Base.collect_similar])
"Whether a call of Julia's function `f` gives, as its result of type `T`, an array that shares nothing with an operand."
is_new(f, types, T) = T <: Array && isbitstype(eltype(T)) && (f in MAKES_NEW || f isa Type ||
    f === getindex && types[2] <: AbstractArray && isbitstype(eltype(types[2])))
by_convention(m::Module) = by_convention(Base.moduleroot(m), nothing)
by_convention(root, _) = root in (Base, Core) || (path = pathof(root)) !== nothing && startswith(path, Sys.STDLIB)
home_of(F) = F <: Type && F isa DataType ? home_of(only(F.parameters)) : parentmodule(Base.unwrap_unionall(F))
# What can be written into through a value of type `T`, or what it holds.
can_be_written(T) = !(T <: Union{AbstractString,Symbol,Type,Module,Nothing}) && (T <: Ptr || !isbitstype(T))

"""
Whether the call with the signature `sig` writes into one of its operands or into what
one holds. A function of Julia's own, or of its standard library, is taken by its name:
there one that writes ends in `!`. Any other is read, with all that it calls, before
functions are inlined. What cannot be read counts as writing.
"""
function writes_into_operands(sig)
    types = Any[sig.parameters...]
    # What an object of the author's keeps for itself is not what the call is given.
    given = Bool[!of_the_author(types[1]) && can_be_written(types[1]); map(can_be_written, types[2:end])]
    any(given) || return false
    try
        first(call_writes(signature_function(sig), types, given, Any, Dict{Any,Tuple{Bool,Bool}}()))
    catch e
        e isa InterruptException && rethrow()
        true
    end
end

"Whether the call `f(args...)` in a kernel's statement writes into one of its operands."
function writes_into_operands(b::Builder, f, args, dotted::Bool)
    types = Any[atom_type(b, a) for a in args]
    all(T -> isempty(held_in(T)), Any[Core.Typeof(f); types]) && return false
    # A dot hands on the entries, and what a `Ref` holds.
    dotted && (types = Any[T <: Union{AbstractArray,Ref} ? eltype(T) : T for T in types])
    writes_into_operands(Tuple{Core.Typeof(f),types...})
end

# For a call whose operands `given` come from outside: whether it writes into one of
# them, and whether its result, of type `T`, may be one of them or hold one.
function call_writes(f, types, given, T, known)
    shares = any(given) && can_be_written(T)
    any(given) || return false, false
    if f === Core._apply_iterate
        # `f(xs...)`. Of what stands in `xs` the types are known for a tuple only.
        rest, held = Any[], Bool[]
        for (X, g) in zip(types[4:end], given[4:end])
            inside = X <: Tuple && isconcretetype(X) ? collect(Any, fieldtypes(X)) : Any[Any]
            append!(rest, inside); append!(held, [g && can_be_written(I) for I in inside])
        end
        F = types[3]
        return call_writes(isdefined(F, :instance) ? F.instance : nothing, Any[F; rest], [given[3]; held], T, known)
    end
    callee = Tuple{types...}
    method = Base._which(callee; raise = false)
    if method !== nothing ? by_convention(method.method.module) : f isa Function && by_convention(parentmodule(f))
        name = f isa Function ? String(nameof(f)) : ""
        f in STORES && return true, shares
        endswith(name, '!') && name != "!" && return f in WRITES_FIRST ? given[2] : any(given), shares
        f in ONLY_LOOKS && return false, shares
        # Julia's function calls the ones it is handed, with what else it is handed. One that
        # another holds, as `Base.Fix1(put, x)` does, is called with what stands beside it.
        for k in eachindex(types), F in held_in(types[k])
            by_convention(home_of(F)) && continue
            handed = F !== types[k] || any(j -> j != k && given[j], eachindex(types))
            for m in Base._methods_by_ftype(Tuple{F,Vararg{Any}}, -1, Base.get_world_counter())
                n = length(Base.unwrap_unionall(m.spec_types).parameters)
                first(code_writes(m.spec_types, Bool[given[k]; fill(handed, n - 1)], known)) && return true, shares
            end
        end
        return false, shares && !is_new(f, types, T)
    end
    method === nothing || return code_writes(callee, given, known)
    # Types that are not known here: every method that may be meant.
    found = Base._methods_by_ftype(callee, -1, Base.get_world_counter())
    f === nothing && !of_the_author(types[1]) || found === nothing || isempty(found) && return true, shares
    answers = [code_writes(m.spec_types, given, known) for m in found]
    any(first, answers), any(last, answers)
end

function code_writes(sig, given, known)
    key = (sig, given)
    haskey(known, key) && return known[key]
    # One that comes back to itself: its writes are found where they stand.
    known[key] = (false, true)
    found = Base.code_typed_by_type(sig; optimize = false)
    all(c -> first(c) isa Core.CodeInfo, found) || return known[key] = (true, true)
    answers = [body_writes(first(c), given, known) for c in found]
    known[key] = (any(first, answers), any(last, answers))
end

# One function's code, followed from step to step with the variables that hold something
# given. A variable can be given first and hold a copy later, as after `x = copy(x)`.
function body_writes(code::Core.CodeInfo, given, known)
    code.ssavaluetypes isa Vector || return !is_constant(code), true
    type_of, value_of = types_and_values(code)
    begins = BitSet(k for k in eachindex(given) if given[k])
    held = falses(length(code.code))
    before = Vector{Union{Nothing,BitSet}}(nothing, length(code.code))
    before[1] = begins
    stored = false
    hands_back = false
    todo = [1]
    while !isempty(todo)
        i = pop!(todo)
        now, s = copy(before[i]), code.code[i]
        is_given(x) = x isa Core.SSAValue ? held[x.id] : x isa Core.SlotNumber || is_typed_slot(x) ? x.id in now :
            x isa Core.Argument && x.n in now
        target = Meta.isexpr(s, :(=)) ? s.args[1] : nothing
        target === nothing || (s = s.args[2])
        from_outside = is_given(s)
        if Meta.isexpr(s, :call)
            types, marks = Any[type_of(a) for a in s.args], Bool[is_given(a) for a in s.args]
            f, T = value_of(s.args[1]), type_of(Core.SSAValue(i))
            is_input_check(f) && ((types, marks, f) = (types[2:end], marks[2:end], value_of(s.args[2])))
            writes, from_outside = call_writes(f, types, marks, T, known)
            writes && return true, true
            stored |= f in WRITES_FIRST && any(marks[3:end]) && !(types[2] <: AbstractArray && isbitstype(eltype(types[2])))
            # What was put into an array or an object can be taken out again.
            from_outside |= stored && can_be_written(T) && !is_new(f, types, T)
        elseif Meta.isexpr(s, (:new, :splatnew))
            from_outside = any(is_given, s.args)
        elseif Meta.isexpr(s, :foreigncall)
            any(is_given, s.args) && return true, true
        elseif s isa Core.ReturnNode
            hands_back |= isdefined(s, :val) && is_given(s.val)
            continue
        end
        from_outside && !held[i] && (held[i] = true; append!(todo, k for k in eachindex(before) if before[k] !== nothing))
        target isa Core.SlotNumber && (from_outside ? push!(now, target.id) : delete!(now, target.id))
        for next in steps_after(s, i)
            next <= length(before) || continue
            there = before[next]
            if there === nothing
                before[next] = copy(now)
            else
                issubset(now, there) && continue
                union!(there, now)
            end
            push!(todo, next)
        end
    end
    false, hands_back
end
steps_after(s, i) = s isa Core.GotoNode ? (s.label,) : s isa Core.GotoIfNot ? (i + 1, s.dest) :
    Meta.isexpr(s, :enter) ? (i + 1, s.args[1]::Int) :
    isdefined(Core, :EnterNode) && s isa Core.EnterNode ? (i + 1, s.catch_dest == 0 ? i + 1 : s.catch_dest) : (i + 1,)
