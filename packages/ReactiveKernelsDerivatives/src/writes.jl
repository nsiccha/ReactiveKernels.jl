# Whether a called function writes into an array it is handed. The steps of a gradient
# say what each value is, not when, so such a write would be lost or come too late.

# Functions of Julia's that write only into the first of their operands, see `written_by`.
const WRITES_FIRST = Set{Any}(Any[setindex!, setproperty!, Core.setfield!, copyto!, fill!, push!, pushfirst!, append!, prepend!,
    insert!, resize!, sizehint!, empty!, pop!, popfirst!, deleteat!, splice!, get!, delete!, merge!, union!, sort!, reverse!,
    Base.materialize!, Base.unsafe_store!, Base.unsafe_copyto!, LinearAlgebra.mul!, sum!, prod!, cumsum!, cumprod!])
"""
Which of its operands `f`, one of `WRITES_FIRST`, may write into. Four of them may be
handed a function before it, as in `sum!(abs, r, A)`. Where the type leaves open whether
the first operand is one, or which, each may be written into.
"""
function written_by(f, types)
    f in (sum!, prod!, get!, merge!) && length(types) > 2 || return 2:2
    types[2] <: Union{Function,Type} && isconcretetype(types[2]) ? (3:3) :
        typeintersect(types[2], Union{Function,Type}) === Union{} ? (2:2) : 2:length(types)
end
# Functions of Julia's whose result is a new array. What it holds is not new.
const MAKES_NEW = Set{Any}(Any[copy, deepcopy, collect, similar, zeros, ones, fill, trues, falses, map, filter,
    +, -, /, \, vcat, hcat, cat, sort, sortperm, unique, reverse, findall, cumsum, cumprod, diff, inv,
    accumulate, mapslices, Base.vect, Base.collect_similar])
"Whether a call of Julia's function `f` gives, as its result of type `T`, an array that shares nothing with an operand."
is_new(f, types, T) = T <: Array && only_numbers_in(T) && (f in MAKES_NEW || f isa Type ||
    # With one operand these hand it back, and `repeat` may with keywords.
    f in (*, repeat) && length(types) > 2 && !(types[end] <: NamedTuple) ||
    # Of a vector alone this is a `reshape`, the same memory.
    f === permutedims && (length(types) > 2 || typeintersect(types[2], AbstractVector) === Union{}) ||
    # This computes a dot, and hands back a plain array.
    f === Base.materialize && types[2] <: Base.Broadcast.Broadcasted || f === getindex && only_numbers_in(types[2]))
only_numbers_in(T) = T <: AbstractArray && isbitstype(eltype(T))
# These call a function they are handed with the entries of an array, not with the array.
const CALLS_WITH_ENTRIES = Set{Any}(Any[map, foreach, sum, prod, reduce, foldl, foldr, mapreduce, mapfoldl, mapfoldr, filter, any, all,
    count, findall, findfirst, findlast, maximum, minimum, extrema, argmax, argmin, accumulate, broadcast, Base.broadcasted, Base.Generator])
# These call nothing that they are handed.
const NEVER_CALLS = union(ONLY_PICKS, ONLY_LOOKS, Any[+, -, *, /, \, ^, ==, !=, <, <=, >, >=, isless, isequal, max, min, muladd, copy,
    deepcopy, collect, similar, zeros, ones, fill, trues, falses, vcat, hcat, cat, repeat, Base.vect, Base.materialize, iterate,
    Base.indexed_iterate, first, last, zero, one, oneunit, eltype, isempty, in, dot, convert, oftype, promote, vec, reshape, view,
    adjoint, transpose, zip, enumerate, haskey, string, throw])
"Whether Julia's function `f` hands what an operand of type `T` holds to a function so that it could be written into."
hands_on(f, T) = !((f isa Type && f <: Base.Generator || f in CALLS_WITH_ENTRIES) && only_numbers_in(T))
# By its name, or as one of the compiler's own.
writes_by_name(f) = f in STORES || f isa Function && (name = String(nameof(f)); endswith(name, '!') && name != "!")
"Whether a value of type `T` is or holds a function of Julia's that writes, as `Base.Fix2(fill!, 0)` does."
holds_a_writer(T) = any(N -> N isa DataType && isdefined(N, :instance) && writes_by_name(N.instance), named_in(T))
"Whether a value of type `T` may be a function that is not known here, or hold one, as a `Vector{Function}` does."
may_be_unknown(T) = !only_numbers_in(T) && any(U -> !isconcretetype(U) && !(U <: Type) && typeintersect(U, Function) !== Union{}, named_in(T))
by_convention(m::Module) = by_convention(Base.moduleroot(m), nothing)
by_convention(root, _) = root in (Base, Core) || (path = pathof(root)) !== nothing && startswith(path, Sys.STDLIB)
home_of(F) = F <: Type && F isa DataType ? home_of(only(F.parameters)) : parentmodule(Base.unwrap_unionall(F))
# What can be written into through a value of type `T`, or what it holds.
can_be_written(T) = !(T <: Union{AbstractString,Symbol,Type,Module,Nothing}) && (T <: Ptr || !isbitstype(T))
# What an array can be put into, to be taken out again.
can_hold(T) = can_be_written(T) && !(T <: Union{AbstractArray,Ref,AbstractDict,AbstractSet} && isbitstype(eltype(T)))

"""
Whether the call with the signature `sig` writes into one of its operands or into what
one holds. A function of Julia's own, or of its standard library, is taken by its name:
there one that writes ends in `!`, also where another function is handed it. Any other is
read, with all that it calls, before functions are inlined. What cannot be read counts as
writing, and so does a function that is not known.

Not found are writes by a method that the author adds to one of Julia's functions which
only read, such as `iterate`, `show`, `isless` or `getindex`, where Julia's code calls it,
as `sum` and `sort` do; by a function that is not known and stands in one list with
the array, or holds it; by a pointer made from a whole number; of bytes through an
`IOBuffer` over the array; and by `Core.eval`.
"""
function writes_into_operands(sig)
    types = Any[sig.parameters...]
    # What an object of the author's keeps for itself is not what the call is given.
    given = Bool[!of_the_author(types[1]) && can_be_written(types[1]); map(can_be_written, types[2:end])]
    any(given) || return false
    try
        first(call_writes(signature_function(sig), types, given, Any, Dict{Any,NTuple{3,Bool}}()))
    catch e
        e isa InterruptException && rethrow()
        true
    end
end

"Whether the call `f(args...)` in a kernel's statement writes into one of its operands."
function writes_into_operands(b::Builder, f, args, dotted::Bool)
    types = Any[atom_type(b, a) for a in args]
    # A dot hands on the entries, and what a `Ref` holds.
    dotted && (types = Any[T <: Union{AbstractArray,Ref,Tuple} && T !== Tuple{} ? eltype(T) : T for T in types])
    callee = Tuple{Core.Typeof(f),types...}
    # One without a method is refused further on, with its types.
    Base._methods_by_ftype(callee, -1, Base.get_world_counter()) != [] && writes_into_operands(callee)
end

# For a call whose operands `given` come from outside: whether it writes into one of
# them, whether its result, of type `T`, may be one of them or hold one, and whether it
# may put one into something else.
function call_writes(f, types, given, T, known)
    any(given) || return false, false, false
    shares = can_be_written(T)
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
        # A function with keywords is called through `kwcall`, which has another name.
        f === Core.kwcall && isdefined(types[3], :instance) &&
            return julias_writes(types[3].instance, Any[types[3:end]; types[2]], [given[3:end]; given[2]], T, known)
        return julias_writes(f, types, given, T, known)
    end
    method === nothing || return code_writes(method.method, callee, given, known)
    f === nothing && !of_the_author(types[1]) && return true, shares, true
    # Types that are not known here: every method that may be meant.
    found = Base._methods_by_ftype(callee, -1, Base.get_world_counter())
    found === nothing || isempty(found) ? (true, shares, true) : any_of(code_writes(m.method, m.spec_types, given, known) for m in found)
end
any_of(answers) = reduce((a, b) -> a .| b, answers; init = (false, false, false))

function julias_writes(f, types, given, T, known)
    shares = can_be_written(T) && !is_new(f, types, T)
    writes_by_name(f) && any(f in WRITES_FIRST ? given[written_by(f, types)] : given) && return true, shares, true
    # A dot is looked at where it is put together, in `broadcasted`.
    f in NEVER_CALLS && return false, shares, false
    # What Julia calls and does not know itself, such as one that a list of functions held.
    f === nothing && !isconcretetype(types[1]) && !(types[1] <: Type) && return true, shares, true
    beside(k) = any(j -> j != k && given[j] && hands_on(f, types[j]), eachindex(types))
    keeps = false
    for k in (writes_by_name(f) ? 2 : 1):length(types)
        holds_a_writer(types[k]) && return true, shares, true
        !(f isa Type && !(f <: Base.Generator)) && may_be_unknown(types[k]) && beside(k) && return true, shares, true
        # Julia's function calls the ones it is handed, with what else it is handed. One that
        # another holds, as `Base.Fix1(put, x)` does, is called with what stands beside it.
        for F in held_in(types[k])
            by_convention(home_of(F)) && continue
            handed = beside(k) || F !== types[k] && given[k]
            handed || given[k] || continue
            for m in Base._methods_by_ftype(Tuple{F,Vararg{Any}}, -1, Base.get_world_counter())
                n = length(Base.unwrap_unionall(m.spec_types).parameters)
                writes, _, kept = code_writes(m.method, m.spec_types, Bool[given[k]; fill(handed, n - 1)], known)
                writes && return true, shares, true
                keeps |= kept
            end
        end
    end
    false, shares, keeps
end

function code_writes(method::Method, sig, given, known)
    # All of `xs...` stands in the last variable.
    n = Int(method.nargs)
    method.isva && (given = [given[1:n-1]; any(given[n:end])])
    key = (sig, given)
    haskey(known, key) && return known[key]
    # One that comes back to itself: its writes are found where they stand.
    known[key] = (false, true, true)
    found = Base.code_typed_by_type(sig; optimize = false)
    known[key] = isempty(found) || !all(c -> first(c) isa Core.CodeInfo, found) ? (true, true, true) :
        any_of(body_writes(first(c), given, known) for c in found)
end

# One function's code, followed from step to step with the variables that hold something
# given. A variable can be given first and hold a copy later, as after `x = copy(x)`.
function body_writes(code::Core.CodeInfo, given, known)
    code.ssavaluetypes isa Vector || return !is_constant(code), true, true
    type_of, value_of = types_and_values(code)
    begins = BitSet(k for k in eachindex(given) if given[k])
    held = falses(length(code.code))
    before = Vector{Union{Nothing,BitSet}}(nothing, length(code.code))
    before[1] = begins
    stored = false
    hands_back = false
    of_a_module(x) = x isa GlobalRef || x isa Core.SSAValue && code.code[x.id] isa GlobalRef
    # An error in any step of a `try` leads to its `catch`.
    tries = [(i, last(steps_after(s, i))) for (i, s) in enumerate(code.code)
        if !(s isa Union{Core.GotoIfNot,Core.GotoNode}) && last(steps_after(s, i)) > i + 1]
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
            args = is_input_check(value_of(s.args[1])) ? s.args[2:end] : s.args
            types, marks = Any[type_of(a) for a in args], Bool[is_given(a) for a in args]
            f, T = value_of(args[1]), type_of(Core.SSAValue(i))
            writes, from_outside, keeps = call_writes(f, types, marks, T, known)
            writes && return true, true, true
            keepers = Any[a for (a, is_one, X) in zip(args, marks, types) if !is_one && can_hold(X)]
            # One that writes into an operand of its own may put a given one there.
            keeps |= f in WRITES_FIRST && any(marks[setdiff(2:end, written_by(f, types))])
            if keeps && !isempty(keepers)
                # What a module keeps can be written into by any function.
                any(of_a_module, keepers) && return true, true, true
                stored = true
            end
            # What was put into an array or an object can be taken out again.
            from_outside |= stored && can_be_written(T) && !is_new(f, types, T)
        elseif Meta.isexpr(s, (:new, :splatnew))
            from_outside = any(is_given, s.args)
        elseif Meta.isexpr(s, :foreigncall)
            any(is_given, s.args) && return true, true, true
        elseif s isa Core.ReturnNode
            hands_back |= isdefined(s, :val) && is_given(s.val)
            continue
        end
        from_outside && target isa GlobalRef && return true, true, true
        from_outside && !held[i] && (held[i] = true; append!(todo, k for k in eachindex(before) if before[k] !== nothing))
        target isa Core.SlotNumber && (from_outside ? push!(now, target.id) : delete!(now, target.id))
        for next in (steps_after(s, i)..., (to for (from, to) in tries if from < i < to)...)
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
    false, hands_back, stored
end
steps_after(s, i) = s isa Core.GotoNode ? (s.label,) : s isa Core.GotoIfNot ? (i + 1, s.dest) :
    Meta.isexpr(s, :enter) ? (i + 1, s.args[1]::Int) :
    isdefined(Core, :EnterNode) && s isa Core.EnterNode ? (i + 1, s.catch_dest == 0 ? i + 1 : s.catch_dest) : (i + 1,)
