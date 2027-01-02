# A plain Julia helper's lowered code, read as source.
#
# A helper with no recorded source (`@traceable`) and no provider's source
# (`register_source_provider!`) still has the code Julia lowers its method to.
# `jax_source` translates that code statement by statement
# (`_jax_lowered_call`); `cpp_source` reads it back as Julia source
# (`_lowered_source`) and translates that as it translates recorded source.
# Both take the same code (`_lowered_control`): every reachable jump goes
# forward and no exception handler is entered. A loop jumps back, so for these
# a helper with a loop needs recorded source, whose structured loop is kept.
# `_lowered_source(f, types; loops = true)` reads a `for` back as a `for`
# (`_lowered_loops`), and every other jump back is refused there too.

# Which statements of `ci` its first statement reaches; whether a reachable
# jump goes back or a reachable statement enters or leaves an exception
# handler; whether a reachable statement writes an array (`materialize!`).
# Lowering can leave a jump after a return, so only reachable statements count.
_lowered_control(ci::Core.CodeInfo) = _lowered_control(ci.code)
function _lowered_control(code::Vector{Any})
    pending, visited = [1], Set{Int}()
    cyclic_or_exceptional = false
    writes = false
    while !isempty(pending)
        i = pop!(pending)
        i in visited && continue
        1 <= i <= length(code) || continue
        push!(visited, i)
        st = code[i]
        call = Meta.isexpr(st, :(=)) ? st.args[2] : st
        writes |= Meta.isexpr(call, :call) && call.args[1] isa GlobalRef &&
                  call.args[1].name === :materialize!
        if st isa Core.GotoNode || st isa Core.GotoIfNot
            dest = Int(st isa Core.GotoNode ? st.label : st.dest)
            cyclic_or_exceptional |= dest <= i
            push!(pending, dest)
        end
        cyclic_or_exceptional |= _lowered_handler(st)
        st isa Core.ReturnNode || st isa Core.GotoNode || push!(pending, i + 1)
    end
    (; visited, cyclic_or_exceptional, writes)
end
_lowered_handler(st) = st isa Expr && st.head in (:enter, :leave, :pop_exception) ||
    isdefined(Core, :EnterNode) && st isa getfield(Core, :EnterNode)

# Statements that compute nothing a translation reads.
_lowered_noop(st) = st === nothing || st isa LineNumberNode || st isa Core.NewvarNode ||
    st isa Expr && st.head in (:meta, :code_coverage_effect, :inbounds, :aliasscope,
                               :popaliasscope, :loopinfo)

# A value lowered code names that is known while translating: a literal, a
# quoted value, a constant global holding a function, type or module, a
# static parameter or a bounds-check flag. Wrapped in `Some`; `nothing` for a
# value only running code knows. A global holding data is not one: it stays a
# global read, which a translation keeps a runtime input or refuses.
function _lowered_constant(x, sparams)
    x isa QuoteNode && return Some(x.value)
    if x isa GlobalRef
        isdefined(x.mod, x.name) && isconst(x.mod, x.name) || return nothing
        v = getglobal(x.mod, x.name)
        return v isa Union{Function,Type,Module} ? Some(v) : nothing
    end
    Meta.isexpr(x, :boundscheck) && return Some(true)
    if Meta.isexpr(x, :static_parameter)
        k = x.args[1]
        k <= length(sparams) && !(sparams[k] isa TypeVar) && return Some(sparams[k])
        return nothing
    end
    x isa Union{Expr,Symbol,Core.SSAValue,Core.SlotNumber,Core.Argument} && return nothing
    Some(x)
end
# A known value as source: a symbol is quoted, any other value stands for itself.
_lowered_embed(v) = v isa Symbol ? QuoteNode(v) : v

# Julia lowers `(a, b) = v` to one step per name, each passing its state on:
#
#     %2 = Base.indexed_iterate(v, 1);          a = getfield(%2, 1); s = getfield(%2, 2)
#     %5 = Base.indexed_iterate(v, 2, s);       b = getfield(%5, 1)
#
# Julia 1.11 and later copy the state before the step that reads it:
#
#     %6 = s;    %7 = Base.indexed_iterate(v, 2, %6)
#
# `code` with each name read as that element of `v` (`_KernelDestructureElement`)
# and the steps and states dropped. A step or a state that anything else reads,
# as `(a, rest...) = v` reads its last state, leaves the code as it is.
function _lowered_destructuring(code, sparams)
    known(x) = something(_lowered_constant(x isa Core.SSAValue ? code[x.id] : x, sparams), Some(nothing))
    called(st) = Meta.isexpr(st, :call) ? known(st.args[1]) : nothing
    steps = Dict{Int,Any}()
    for (k, st) in pairs(code)
        called(st) === Base.indexed_iterate && length(st.args) in (3, 4) && st.args[3] isa Int &&
            (steps[k] = st)
    end
    isempty(steps) && return code
    # The slots the states are kept in, the statements that copy such a slot,
    # and whether `x` reads a step or a state.
    states, copies = Set{Int}(), Set{Int}()
    reads(x) = x isa Core.SSAValue ? haskey(steps, x.id) || x.id in copies :
        x isa Core.SlotNumber ? x.id in states :
        x isa Core.ReturnNode ? isdefined(x, :val) && reads(x.val) :
        x isa Core.GotoIfNot ? reads(x.cond) :
        x isa Expr && any(reads, x.args)
    rewritten = copy(code)
    foreach(k -> rewritten[k] = nothing, keys(steps))
    # The reads `getfield(%k, 1)` and `getfield(%k, 2)` of a step, by themselves
    # or assigned to a slot.
    for (i, st) in pairs(code)
        target, call = Meta.isexpr(st, :(=)) ? (st.args[1], st.args[2]) : (nothing, st)
        called(call) === getfield && length(call.args) == 3 && call.args[2] isa Core.SSAValue &&
            haskey(steps, call.args[2].id) && call.args[3] in (1, 2) || continue
        step = steps[call.args[2].id]
        if call.args[3] == 1
            element = Expr(:call, _KernelDestructureElement{step.args[3]}(), step.args[2])
            rewritten[i] = target === nothing ? element : Expr(:(=), target, element)
        elseif target isa Core.SlotNumber
            push!(states, target.id)
            rewritten[i] = nothing
        end
    end
    for (i, st) in pairs(code)
        st isa Core.SlotNumber && st.id in states || continue
        push!(copies, i)
        rewritten[i] = nothing
    end
    any(reads, rewritten) ? code : rewritten
end

# The value of a `for` is `nothing`, unless a `break` gives another. From Julia 1.14 on, code that
# keeps the value has these statements behind the loop, where Julia 1.13 has `nothing`:
#
#     %a = (v = nothing);  goto %c                         the exit of the test behind a pass
#     %b = (v = nothing)                                   the exit of the test in front of the loop
#     %c = v;  w = %c
#     %d = $(Expr(:isdefined, w));  goto %e if not %d;  goto %f
#     %e = (w = nothing)
#     %f = w
#
# `code` where both tests leave the loop at `%b` and `%f` is `nothing`, as on Julia 1.13. A `break`
# goes to `%d`. Where another jump reaches one of these statements, or anything but a declaration
# (`NewvarNode`) names `v` or `w`, the code stays as it is, and `_lowered_loops` refuses it.
function _lowered_loop_values(code::Vector{Any})
    sets_nothing(st) = Meta.isexpr(st, :(=)) && st.args[1] isa Core.SlotNumber && st.args[2] === nothing
    jump(st) = st isa Core.GotoNode ? Int(st.label) : st isa Core.GotoIfNot ? Int(st.dest) : 0
    mentions(x, slot) = x === slot || x isa Expr && any(y -> mentions(y, slot), x.args) ||
        x isa Core.GotoIfNot && mentions(x.cond, slot) ||
        x isa Core.ReturnNode && isdefined(x, :val) && mentions(x.val, slot)
    rewritten = code
    for a in 1:length(code)-9
        b, c, d, e, f = a + 2, a + 3, a + 5, a + 8, a + 9
        sets_nothing(code[a]) && code[a] == code[b] && jump(code[a+1]) == c || continue
        v, set = code[a].args[1], code[c+1]
        code[c] === v && Meta.isexpr(set, :(=)) && set.args[2] === Core.SSAValue(c) || continue
        w = set.args[1]
        Meta.isexpr(code[d], :isdefined, 1) && code[d].args[1] === w && code[d+1] isa Core.GotoIfNot &&
            code[d+1].cond === Core.SSAValue(d) && jump(code[d+1]) == e && code[d+2] isa Core.GotoNode &&
            jump(code[d+2]) == f && sets_nothing(code[e]) && code[e].args[1] === w && code[f] === w || continue
        outside = [i for i in eachindex(code) if !(a <= i <= f)]
        into = [i for i in outside if a <= jump(code[i]) <= f]
        length(into) == 2 && all(i -> code[i] isa Core.GotoIfNot, into) &&
            sort!([jump(code[i]) for i in into]) == [a, b] || continue
        any(i -> mentions(code[i], v) || mentions(code[i], w), outside) && continue
        rewritten === code && (rewritten = copy(code))
        behind = only(i for i in into if jump(code[i]) == a)
        rewritten[behind] = Core.GotoIfNot(code[behind].cond, b)
        rewritten[a:f] .= nothing
    end
    rewritten
end

# Julia lowers `for x in xs … end` to
#
#          @s = Base.iterate(%xs);       %1 = @s === nothing;  %2 = Base.not_int(%1);  goto exit if not %2
#     %p = @s;  x = Core.getfield(%p, 1);  %t = Core.getfield(%p, 2)
#          …
#          @s = Base.iterate(%xs, %t);   %3 = @s === nothing;  %4 = Base.not_int(%3);  goto exit if not %4
#          goto %p
#
# and from Julia 1.11 on copies `@s` before each test. The names of a pass that
# may be read before they are set are declared before `%p`, and the inner loop of
# `for y in ys, x in xs` first copies `y` for its pass. `_lowered_loops` finds
# these loops in `code`, each by the statement that enters its first pass:
# `given` is `%p`, `item` reads `x`, `state` reads `%t`, `first:next - 1` is one
# pass and `next:last` goes to the next one. `own` are the statements that the
# loop's source does not have, and `slots` the variables that only they use.
#
# `@simd for x in xs … end` is such a loop with another one in it, a `while`
# that counts and whose jump back has a mark:
#
#     r = %xs;  for j in Base.simd_outer_range(r)
#         n = Base.simd_inner_length(r, j)
#         if zero(n) < n;  i = zero(n)
#             while i < n;  x = Base.simd_index(r, j, i);  …;  i += 1;  $(Expr(:loopinfo, …));  end
#
# `_lowered_simd` reads the two as `for x in r`, one of the orders that `@simd`
# allows. Any other `while` stays refused.
#
# From Julia 1.14 on, a loop whose value is kept (`@inbounds for …`, or a `for` that ends a
# function) has an exit for each of its two tests; `_lowered_loop_values` makes them one.
#
# It gives the variable's number where a pass sets a name that has to be set in
# front of the loop, and `nothing` where a reachable jump goes back in any other way, a
# handler is entered, a pass leaves its loop (`break`, `return`), or the loop
# written as source would have other variables: Julia gives a name that only a
# pass sets to each pass anew. So a name that is read behind the loop, or from
# one pass to the next, has to be set outside too, and the loop's variable must
# not be a name of the outside (`for outer x in xs`). `continue` leaves no
# trace: its code is that of an `if` with an `else`.
function _lowered_loops(code, reachable, sparams, nargs)
    called(st) = Meta.isexpr(st, :call) ?
        something(_lowered_constant(st.args[1], sparams), Some(nothing)) : nothing
    ssa(i) = Core.SSAValue(i)
    # The step `@s = iterate(…)` whose test ends in the jump at `k`.
    function step(k)
        k > 4 && code[k] isa Core.GotoIfNot && code[k].cond === ssa(k - 1) || return nothing
        negated, test = code[k - 1], code[k - 2]
        called(negated) === Base.not_int && negated.args[2] === ssa(k - 2) || return nothing
        called(test) === (===) && length(test.args) == 3 && test.args[3] === nothing || return nothing
        copied = test.args[2] === ssa(k - 3)
        slot, from = copied ? code[k - 3] : test.args[2], copied ? k - 4 : k - 3
        slot isa Core.SlotNumber && Meta.isexpr(code[from], :(=)) && code[from].args[1] === slot &&
            called(code[from].args[2]) === iterate || return nothing
        (; slot, from, args = code[from].args[2].args[2:end], exit = Int(code[k].dest))
    end
    reads_part(st, p, part) = called(st) === getfield && length(st.args) == 3 &&
        st.args[2] === ssa(p) && st.args[3] === part
    jump(st) = st isa Core.GotoNode ? Int(st.label) : st isa Core.GotoIfNot ? Int(st.dest) : 0
    loops, counted = Dict{Int,Any}(), Int[]
    for k in reachable
        _lowered_handler(code[k]) && return nothing
        first = jump(code[k])
        0 < first <= k || continue
        if k > 1 && Meta.isexpr(code[k - 1], :loopinfo) && code[k - 1].args[1] === Symbol("julia.simdloop")
            push!(counted, k)
            continue
        end
        code[k] isa Core.GotoNode && first > 1 && !haskey(loops, first - 1) || return nothing
        enter, again = step(first - 1), step(k - 1)
        (enter === nothing || again === nothing) && return nothing
        # In front of the step: declarations, and copies `%i = y; y2 = %i`, which may
        # have some between.
        given = findnext(st -> st === enter.slot, code, first)
        given === nothing && return nothing
        all(first:given - 1) do i
            st = code[i]
            st isa Union{Core.NewvarNode,Core.SlotNumber} ||
                Meta.isexpr(st, :(=)) && st.args[2] isa Core.SSAValue && first <= st.args[2].id < i
        end || return nothing
        enter.slot === again.slot && enter.exit == again.exit > k &&
            length(enter.args) == 1 && length(again.args) == 2 && enter.args[1] === again.args[1] &&
            enter.args[1] isa Core.SSAValue && again.args[2] isa Core.SSAValue || return nothing
        state, item = again.args[2].id, code[given + 1]
        # `for x in xs, x in ys`: the step sets the copy anew.
        Meta.isexpr(item, :(=)) && any(st -> Meta.isexpr(st, :(=)) && st.args[1] === item.args[1],
                                       view(code, first:given - 1)) && return nothing
        given + 1 < state < again.from && reads_part(code[state], given, 2) || return nothing
        reads_part(Meta.isexpr(item, :(=)) ? item.args[2] : item, given, 1) || return nothing
        own = BitSet(Iterators.flatten((enter.from:first - 1, given:given + 1, state, again.from:k)))
        loops[first - 1] = (; over = enter.args[1], slots = [enter.slot], first, given, item = given + 1,
                            next = again.from, last = k, enter.exit, own)
    end
    for k in counted
        at = findfirst(l -> l.next == k + 1, loops)
        both = at === nothing ? nothing : _lowered_simd(code, loops[at], Int(jump(code[k])), k, sparams)
        both === nothing && return nothing
        loops[at] = both
    end

    # The statements that only the loop has, and the loops that statement `i` is in a pass of.
    own(l, i) = i in l.own && i != l.item
    passes(i) = BitSet(k for (k, l) in loops if l.first <= i < l.next)
    mentions(x, y) = x === y || x isa Expr && any(a -> mentions(a, y), x.args) ||
        x isa Core.GotoIfNot && mentions(x.cond, y) ||
        x isa Core.ReturnNode && isdefined(x, :val) && mentions(x.val, y)
    for (_, l) in loops, i in reachable
        st, inside, to = code[i], l.first <= i < l.next, jump(code[i])
        own(l, i) && continue
        # Each pass runs to its end, and nothing enters one from elsewhere.
        inside && st isa Core.ReturnNode && return nothing
        to == 0 || (inside ? l.first < to <= l.next : !(l.first <= to <= l.last)) || return nothing
        i == l.item && continue
        any(slot -> mentions(st, slot), l.slots) && return nothing
        any(j -> j != l.item && mentions(st, ssa(j)), l.own) && return nothing
    end
    # Where each variable is set, and where it is set, read or declared: where a
    # variable may be read before it is set, a `NewvarNode` stands in its scope.
    set_in, seen_in = Dict{Int,Vector{BitSet}}(), Dict{Int,Vector{BitSet}}()
    see(x, i) = x isa Core.SlotNumber ? push!(get!(Vector{BitSet}, seen_in, x.id), passes(i)) :
        x isa Expr ? foreach(a -> see(a, i), x.args) :
        x isa Core.GotoIfNot ? see(x.cond, i) :
        x isa Core.ReturnNode && isdefined(x, :val) ? see(x.val, i) : nothing
    for i in reachable
        see(code[i] isa Core.NewvarNode ? code[i].slot : code[i], i)
        Meta.isexpr(code[i], :(=)) && code[i].args[1] isa Core.SlotNumber &&
            push!(get!(Vector{BitSet}, set_in, code[i].args[1].id), passes(i))
    end
    machinery = Set(slot.id for l in values(loops) for slot in l.slots)
    for (id, places) in set_in
        (id in machinery || all(isempty, places)) && continue
        # Set in the innermost scope that it is seen in, or an argument. If not, `id`: the
        # caller names the variable.
        id <= nargs || reduce(intersect, seen_in[id]) in places || return id
    end
    for (k, l) in loops
        item = code[l.item]
        Meta.isexpr(item, :(=)) && !(item.args[1] isa Core.SlotNumber && item.args[1].id > nargs &&
            all(in_these -> k in in_these, seen_in[item.args[1].id])) && return nothing
    end
    loops
end

# The loop `l` over `Base.simd_outer_range(r)` and the `while` in it, whose test starts at `test`
# and whose jump back is at `back`, as one loop over `r`; `nothing` if a step is not that of `@simd`.
# `@simd` reads the entries with `getindex` and a `for` with `iterate`: that differs for an array type
# with an `iterate` of its own that gives something else, as it does in recorded source.
function _lowered_simd(code, l, test, back, sparams)
    # What is computed at `x`, with the steps before it, `parts`, written into it.
    parts = BitSet()
    function written(x)
        x isa Core.SSAValue && return (push!(parts, x.id); written(code[x.id]))
        known = x isa Core.SlotNumber ? nothing : _lowered_constant(x, sparams)
        known === nothing || return something(known)
        Meta.isexpr(x, :call) || return x
        args = Any[written(a) for a in x.args]
        args[1] === Base.getproperty && length(args) == 3 && args[2] isa Module && args[3] isa Symbol &&
            isdefined(args[2], args[3]) && isconst(args[2], args[3]) && return getglobal(args[2], args[3])
        Expr(:call, args...)
    end
    sets(i) = Meta.isexpr(code[i], :(=)) && code[i].args[1] isa Core.SlotNumber
    call(f, args...) = Expr(:call, f, args...)
    over = written(l.over)
    Meta.isexpr(over, :call, 2) && over.args[1] === Base.simd_outer_range && over.args[2] isa Core.SlotNumber &&
        sets(l.item) || return nothing
    r, j = over.args[2], code[l.item].args[1]
    # In front of the body: what is set, and the two tests, in this order.
    steps = Int[]
    i = l.item + 1
    while length(steps) < 5
        i < back - 2 || return nothing
        st = code[i]
        (sets(i) || st isa Core.GotoIfNot || Meta.isexpr(st, :call) && written(st) isa Expr &&
            written(st).args[1] === Base.simd_index) && push!(steps, i)
        st isa Core.GotoNode && return nothing
        i += 1
    end
    count, some, start, more, item = steps
    sets(count) && sets(start) || return nothing
    n, k = code[count].args[1], code[start].args[1]
    leaves(i, condition) = code[i] isa Core.GotoIfNot && Int(code[i].dest) == back + 1 && written(code[i].cond) == condition
    next = back - 2
    written(code[count].args[2]) == call(Base.simd_inner_length, r, j) && leaves(some, call(<, call(zero, n), n)) &&
        written(code[start].args[2]) == call(zero, n) && start < test <= more && leaves(more, call(<, k, n)) &&
        written(sets(item) ? code[item].args[2] : code[item]) == call(Base.simd_index, r, j, k) &&
        sets(next) && code[next].args[1] == k && written(code[next].args[2]) == call(+, k, 1) || return nothing
    allunique((r, j, n, k)) || return nothing
    # Julia sets `r` in front of the loop alone. A `for` would not see it set in the body.
    any(i -> sets(i) && code[i].args[1] == r, l.first:l.last) && return nothing
    # All else there is a part of these.
    all(i -> !(code[i] isa Expr) || i in l.own || i in steps || i in parts, l.first:item) || return nothing
    own = union(l.own, l.over.id, l.first:item, next:back)
    (; l..., over = r, slots = [l.slots; j; n; k], item, next, own)
end

# The method of a closure of type `T`, as a function of the values the closure
# captured and then its arguments. A translation holds those values as its own
# operands, so it has no closure `T` to call.
struct _LoweredClosure{T} <: Function end
_lowered_name(f) = f
_lowered_name(::_LoweredClosure{T}) where {T} = T
_lowered_captures(f) = ()
_lowered_captures(::_LoweredClosure{T}) where {T} = fieldnames(T)
_lowered_signature(f, types) = Tuple{typeof(f), types...}
_lowered_signature(::_LoweredClosure{T}, types) where {T} = Tuple{T, types[fieldcount(T)+1:end]...}
_lowered_method(f, signature) = which(signature)
# Whether the last of `types` are the trailing arguments of a Vararg method, and not their tuple.
_lowered_isva(f, m) = m.isva
_lowered_code(f, types, m) = _runtime_call(Base.code_lowered, f, Tuple{types...})::Vector
_lowered_code(::_LoweredClosure, types, m) =
    Base.hasgenerator(m) ? Core.CodeInfo[] : [Base.uncompressed_ast(m)]

"""
    _lowered_source(f, types; loops = false, closures = false)

The method of `f` that `types` select, read from its lowered code as
recorded source is read: `(names, body, module, trailing)`, one argument name
for each of `types` (a Vararg method's trailing arguments get one each).
`trailing` is `(name, rest)` where the body reads those trailing arguments as
one tuple, `name`, which the caller binds to the tuple of the names `rest`,
and `nothing` where it does not; `args[k]` at a literal `k` reads the `k`th
name itself. `nothing`
where there is no single method body to read (no or an ambiguous method, a
generated method with no expansion, or argument types that do not fit). A
`String` says why the code is not read: a loop or an exception handler, or a
statement with no source form here. With `loops = true` a `for` loop is read as
one (`_lowered_loops`), and any other loop is refused as before.

The body's control flow is the lowered code's: a forward branch whose arms
join is an `if` statement followed by the code from the join, and one whose
arms do not join (each returns) is the body's value, an `if` with an `else`.
A forward jump reaches only code after it, and a branch's join comes after
every statement of its arms, so the code from a join is read once. A
statement's value read once, where no other statement runs between the two,
stays an expression at that read, as an authored body composes it; any other
value is bound to a local. The calls Julia's lowering writes for syntax
(`getindex`, `setindex!`, `tuple`, `getproperty` and `getglobal`, named
tuples, splats and keyword calls) are written as that syntax again, and a
destructuring assignment as one element read per name
(`_lowered_destructuring`).

A body that builds a closure is refused, unless `closures` asks for it: then
`Expr(:new, T, captured...)` stands for the closure, and the reader calls it as
`_LoweredClosure{T}()` with the captured values before the arguments. `T` is a
type, or the `Core.apply_type` call that makes it from the captured types. A
struct built field by field has the same form.
"""
function _lowered_source(f, types; loops::Bool = false, closures = false)
    name_of_f = _lowered_name(f)
    signature, m = try
        S = _lowered_signature(f, types)
        S, _lowered_method(f, S)
    catch
        return nothing
    end
    infos = try
        _lowered_code(f, types, m)
    catch
        return nothing
    end
    length(infos) == 1 || return nothing
    ci = only(infos)
    control = _lowered_control(ci)
    control.cyclic_or_exceptional && !loops &&
        return string("the function `", name_of_f, "` has loops or exception handlers, so its lowered ",
                      "code is not translated")
    captured = _lowered_captures(f)
    isva = _lowered_isva(f, m)
    nargs = length(types) - length(captured)
    nfixed = isva ? Int(m.nargs) - 2 : Int(m.nargs) - 1
    (isva ? nargs >= nfixed : nargs == nfixed) || return nothing
    sparams = try
        ccall(:jl_type_intersection_with_env, Any, (Any, Any), signature, m.sig)[2]
    catch
        Core.svec()
    end
    code = _lowered_destructuring(ci.code, sparams)
    control.cyclic_or_exceptional && (code = _lowered_loop_values(code))
    reachable = control.cyclic_or_exceptional ? _lowered_control(code).visited : control.visited
    fors = control.cyclic_or_exceptional ? _lowered_loops(code, reachable, sparams, Int(m.nargs)) :
        Dict{Int,Any}()
    fors === nothing &&
        return string("the function `", name_of_f, "` has loops or exception handlers, so its lowered ",
                      "code is not translated")
    fors isa Int &&
        return string("in the function `", name_of_f, "`, only a loop sets `", ci.slotnames[fors], "`, which is read ",
                      "behind the loop or in its next pass, so its lowered code is not translated; set `",
                      ci.slotnames[fors], "` in front of the loop")
    items = Dict(k => code[l.item] for (k, l) in fors)
    if !isempty(fors)
        code = copy(code)
        for (k, l) in fors
            foreach(i -> code[i] = nothing, l.own)
        end
        for (k, l) in fors
            code[k] = Expr(:for, l.over)
        end
    end
    refusal = Ref{Union{Nothing,String}}(nothing)
    refuse(parts...) = (refusal[] === nothing && (refusal[] = string(parts...)); :nothing)

    # Names: each slot keeps its authored name where that is an identifier,
    # each made distinct; a value bound to a local is a `t`.
    used = Set{Symbol}()
    function fresh(hint::Symbol)
        name, k = hint, 1
        while name in used
            k += 1
            name = Symbol(hint, :_, k)
        end
        push!(used, name)
        name
    end
    identifier(s, other) = occursin(r"^_*[A-Za-z][A-Za-z0-9_]*$", s) ? Symbol(s) : other
    slot_hint(id) = identifier(id <= length(ci.slotnames) ? String(ci.slotnames[id]) : "",
                               id <= nfixed + 1 ? :arg : :v)
    slots = Dict{Int,Symbol}()
    captures = Symbol[fresh(identifier(String(field), :captured)) for field in captured]
    names = Symbol[slots[i + 1] = fresh(slot_hint(i + 1)) for i in 1:nfixed]
    prepend!(names, captures)
    # A Vararg method's last slot holds its trailing arguments as a tuple.
    va = isva ? nfixed + 2 : 0
    rest = Symbol[]
    va_read = Ref(false)
    if isva
        hint = slot_hint(va)
        rest = Symbol[fresh(Symbol(hint, j)) for j in 1:(nargs - nfixed)]
        append!(names, rest)
        slots[va] = fresh(hint)
    end
    slot(id) = get!(() -> fresh(slot_hint(id)), slots, id)

    # How often, and where, each statement's value is read.
    uses, user = zeros(Int, length(code)), zeros(Int, length(code))
    read!(x, i) = x isa Core.SSAValue ? (uses[x.id] += 1; user[x.id] = i; nothing) :
        x isa Expr ? foreach(y -> read!(y, i), x.args) : nothing
    for i in reachable
        st = code[i]
        st isa Core.ReturnNode ? (isdefined(st, :val) && read!(st.val, i)) :
        st isa Core.GotoIfNot ? read!(st.cond, i) : read!(st, i)
    end
    # A call of known values that only builds a type or a singleton, or reads
    # a module's constant (`Val{2}()`, `NamedTuple{(:a, :b)}`, `Module.f`,
    # `getglobal(M, :f)` of static parameters) is that value. A tuple
    # of known values is one only where such a call alone reads it, as the
    # names of `NamedTuple{(:a, :b)}`; any other stays a tuple of the source.
    constants, tuples = Dict{Int,Any}(), Dict{Int,Any}()
    for i in sort!(collect(reachable))
        st = code[i]
        Meta.isexpr(st, :call) || continue
        parts = Any[x isa Core.SSAValue && haskey(constants, x.id) ? Some(constants[x.id]) :
                    x isa Core.SSAValue && haskey(tuples, x.id) ? Some(tuples[x.id]) :
                    _lowered_constant(x isa Core.SSAValue ? code[x.id] : x, sparams)
                    for x in st.args]
        all(!isnothing, parts) || continue
        g, args = something(parts[1]), Any[something(p) for p in parts[2:end]]
        if g === Core.tuple
            tuples[i] = Core.tuple(args...)
        elseif g === Core.apply_type
            constants[i] = Core.apply_type(args...)
        elseif g isa Type && isempty(args) && Base.issingletontype(g)
            constants[i] = g.instance
        elseif (g === Base.getproperty || g === Core.getglobal) && length(args) == 2 &&
               args[1] isa Module && args[2] isa Symbol && isdefined(args[1], args[2]) &&
               isconst(args[1], args[2]) && getglobal(args[1], args[2]) isa Union{Function,Type,Module}
            constants[i] = getglobal(args[1], args[2])
        end
    end
    for (i, v) in tuples
        uses[i] == 1 && haskey(constants, user[i]) && (constants[i] = v)
    end
    # A call read once stays inline when every statement between the two is
    # inline in the same read: then source order and evaluation order agree.
    inline = falses(length(code))
    for k in reachable
        st = code[k]
        inline[k] = uses[k] == 1 && user[k] > k &&
            (Meta.isexpr(st, :call) || st isa Union{Core.SlotNumber,Core.Argument})
    end
    function reaches(j, u)
        while inline[j]
            user[j] == u && return true
            user[j] < u || return false
            j = user[j]
        end
        false
    end
    changed = true
    while changed
        changed = false
        for k in findall(inline)
            u = user[k]
            all(j -> j in reachable && (_lowered_noop(code[j]) || reaches(j, u) ||
                                        haskey(constants, j) ||
                                        _lowered_constant(code[j], sparams) !== nothing),
                k + 1:u - 1) && continue
            inline[k] = false
            changed = true
        end
    end
    bound = Dict{Int,Symbol}()
    # What a pass of each loop is given: a variable, or a value the pass takes apart.
    given = Dict(k => Meta.isexpr(items[k], :(=)) ? slot(items[k].args[1].id) :
                      (bound[l.item] = fresh(:t)) for (k, l) in fors)

    function value(x)
        if x isa Core.SSAValue
            haskey(constants, x.id) && return _lowered_embed(constants[x.id])
            haskey(bound, x.id) && return bound[x.id]
            st = code[x.id]
            c = _lowered_constant(st, sparams)
            c === nothing || return _lowered_embed(something(c))
            inline[x.id] && return expression(x.id, st)
            st isa Union{Core.SlotNumber,Core.Argument,GlobalRef} && return value(st)
            return refuse("the lowered code of `", name_of_f, "` reads a value before it is computed")
        elseif x isa Union{Core.SlotNumber,Core.Argument}
            id = x isa Core.SlotNumber ? x.id : x.n
            id == 1 && f isa _LoweredClosure &&
                return refuse("the closure `", name_of_f, "` reads itself as a value")
            id == 1 && return f
            id == va && (va_read[] = true)
            return slot(id)
        elseif x isa GlobalRef
            # A constant function, type or module is the value itself; a
            # global holding data stays a read of that global.
            c = _lowered_constant(x, sparams)
            return c === nothing ? x : _lowered_embed(something(c))
        elseif Meta.isexpr(x, :new)
            closures && return Expr(:new, Any[value(a) for a in x.args]...)
            return refuse("the lowered code of `", name_of_f, "` constructs a `", x.args[1], "` (",
                          "a closure or a struct built field by field)")
        end
        c = _lowered_constant(x, sparams)
        c === nothing && return refuse("the lowered statement `", x, "` of `", name_of_f,
                                       "` has no source form")
        _lowered_embed(something(c))
    end
    # The source form of statement `i`'s right side; `used` when its value is read.
    function expression(i, st, used = uses[i] > 0)
        Meta.isexpr(st, :call) || return value(st)
        known = _lowered_constant(st.args[1], sparams)
        callee = known === nothing ? (st.args[1] isa Core.SSAValue &&
                                      haskey(constants, st.args[1].id) ?
                                      Some(constants[st.args[1].id]) : nothing) : known
        g = callee === nothing ? nothing : something(callee)
        raw = st.args[2:end]
        if g === Core._apply_iterate && length(raw) >= 2 &&
           something(_lowered_constant(raw[1], sparams), nothing) === iterate
            elements = Any[]
            for x in raw[3:end]
                id = x isa Core.SlotNumber ? x.id : x isa Core.Argument ? x.n : 0
                if id != 0 && id == va
                    append!(elements, rest)
                    continue
                end
                v = value(x)
                Meta.isexpr(v, :tuple) && !_lowered_named(v) ? append!(elements, v.args) :
                    push!(elements, Expr(:..., v))
            end
            return Expr(:call, value(raw[2]), elements...)
        end
        # `args[k]` of a Vararg method's trailing arguments at a literal `k`
        # is the `k`th of them: reading one builds no tuple.
        if g === Base.getindex && length(raw) == 2 && va != 0
            id = raw[1] isa Core.SlotNumber ? raw[1].id : raw[1] isa Core.Argument ? raw[1].n : 0
            c = _lowered_constant(raw[2], sparams)
            k = c === nothing ? nothing : something(c)
            id == va && k isa Int && 1 <= k <= length(rest) && return rest[k]
        end
        # A closure's body reads what it captured as a field of itself.
        if g === Core.getfield && length(raw) == 2 && f isa _LoweredClosure &&
           raw[1] in (Core.SlotNumber(1), Core.Argument(1)) && raw[2] isa QuoteNode
            return captures[findfirst(==(raw[2].value), captured)]
        end
        args = Any[value(x) for x in raw]
        if g === Core.tuple
            return Expr(:tuple, args...)
        elseif g === Base.getindex && !isempty(args)
            return Expr(:ref, args...)
        elseif g === Base.setindex! && length(args) >= 3
            assignment = Expr(:(=), Expr(:ref, args[1], args[3:end]...), args[2])
            return used ? Expr(:block, assignment, args[1]) : assignment
        elseif length(args) == 2 && args[2] isa QuoteNode &&
               (g === Base.getproperty || g === Core.getglobal && args[1] isa Module)
            # `getglobal(M, name)`, as a dispatcher selects its callee from
            # the module its static parameters name, reads that global.
            owner = args[1]
            owner isa Module && return value(GlobalRef(owner, args[2].value))
            return Expr(:., owner, args[2])
        elseif g === Core.typeassert && length(args) == 2
            return Expr(:(::), args...)
        elseif g === Core.kwcall && length(args) >= 2 && _lowered_named(args[1])
            keywords = Any[Expr(:kw, a.args...) for a in args[1].args]
            return Expr(:call, args[2], Expr(:parameters, keywords...), args[3:end]...)
        elseif g isa Type && g <: NamedTuple && length(args) == 1 &&
               Meta.isexpr(args[1], :tuple) && !_lowered_named(args[1])
            fields = fieldnames(g)
            length(fields) == length(args[1].args) &&
                return Expr(:tuple, (Expr(:(=), n, v) for (n, v) in zip(fields, args[1].args))...)
        end
        Expr(:call, callee === nothing ? value(st.args[1]) : _lowered_embed(g), args...)
    end
    function statement!(out, i, st)
        _lowered_noop(st) && return
        if Meta.isexpr(st, :(=))
            target = st.args[1]
            target isa Union{Core.SlotNumber,Core.Argument} ||
                return refuse("the lowered code of `", name_of_f, "` assigns `", target, "`")
            id = target isa Core.SlotNumber ? target.id : target.n
            name = slot(id)
            push!(out, Expr(:(=), name, expression(i, st.args[2], true)))
            return
        end
        haskey(constants, i) && return
        _lowered_constant(st, sparams) === nothing || return
        # A global is read where its value is read.
        (inline[i] || st isa GlobalRef) && return
        if uses[i] == 0
            st isa Union{Core.SlotNumber,Core.Argument,GlobalRef} && return
            push!(out, expression(i, st))
        else
            ex = expression(i, st)
            bound[i] = fresh(:t)
            push!(out, Expr(:(=), bound[i], ex))
        end
    end

    # Each reachable statement's post-dominators: the statements every path
    # from it to a return runs. All jumps go forward, so later statements come
    # first. A branch's nearest one is where its arms join.
    post = Dict{Int,BitSet}()
    # A loop goes on behind itself, and one pass of it ends where the next one starts.
    ends = Set(l.next for l in values(fors))
    successors(i, st) = st isa Core.ReturnNode || i in ends ? Int[] :
        haskey(fors, i) ? [fors[i].exit::Int] : st isa Core.GotoNode ? [Int(st.label)] :
        st isa Core.GotoIfNot ? [i + 1, Int(st.dest)] : [i + 1]
    for i in sort!(collect(reachable); rev = true)
        any(l -> l.next < i <= l.last, values(fors)) && continue
        next = successors(i, code[i])
        set = isempty(next) ? BitSet() : copy(post[first(next)])
        for j in next[2:end]
            intersect!(set, post[j])
        end
        post[i] = push!(set, i)
    end
    join_of(i) = (later = filter(>(i), post[i]); isempty(later) ? nothing : minimum(later))

    # The statements from `i` up to `stop`, the join of an enclosing branch,
    # or, with `stop === nothing`, up to the return the body's value comes from.
    function region!(out, i, stop)
        while i != stop && refusal[] === nothing
            st = code[i]
            if st isa Core.ReturnNode
                # A join post-dominates its branch, so no arm returns before it.
                stop === nothing ||
                    return refuse("the lowered code of `", name_of_f, "` returns before its branches join")
                isdefined(st, :val) && push!(out, value(st.val))
                return
            elseif haskey(fors, i)
                over, pass = value(only(st.args)), Any[]
                region!(pass, fors[i].first, fors[i].next)
                push!(out, Expr(:for, Expr(:(=), given[i], over), Expr(:block, pass...)))
                i = fors[i].exit
            elseif st isa Core.GotoNode
                i = Int(st.label)
            elseif st isa Core.GotoIfNot
                condition = value(st.cond)
                join = join_of(i)
                inner = join === nothing || (stop !== nothing && join > stop) ? stop : join
                yes, no = Any[], Any[]
                region!(yes, i + 1, inner)
                region!(no, Int(st.dest), inner)
                if inner === nothing
                    # Neither arm joins the other: each ends in a value.
                    push!(out, Expr(:if, condition, _lowered_block(yes), _lowered_block(no)))
                    return
                end
                push!(out, isempty(no) ? Expr(:if, condition, _lowered_block(yes)) :
                           isempty(yes) ? Expr(:if, Expr(:call, !, condition), _lowered_block(no)) :
                           Expr(:if, condition, _lowered_block(yes), _lowered_block(no)))
                inner == join || return
                i = join
            else
                statement!(out, i, st)
                i += 1
            end
        end
    end
    body = Any[]
    region!(body, 1, nothing)
    refusal[] === nothing || return refusal[]
    (Tuple(names), _lowered_block(body), m.module, va_read[] ? (slots[va], Tuple(rest)) : nothing)
end
_lowered_named(ex) = Meta.isexpr(ex, :tuple) && !isempty(ex.args) &&
    all(x -> Meta.isexpr(x, :(=)) || Meta.isexpr(x, :kw), ex.args)
_lowered_block(statements) = length(statements) == 1 ? only(statements) : Expr(:block, statements...)

# The type an exporter takes for the input `v` where its caller names none. A
# declaration such as `AbstractVector{Float64}` leaves only the storage open, and
# an exported program reads dense arrays: it stands for `Vector{Float64}`. Where
# the element type or the number of dimensions is open too, the caller must say.
_export_type(v::Value) = _export_type(valtype(v))
function _export_type(@nospecialize(T))
    T isa DataType && T <: AbstractArray && isabstracttype(T) && isconcretetype(eltype(T)) || return T
    dense = Array{eltype(T),ndims(T)}
    dense <: T ? dense : T
end

# The input types a plan is translated for: `types` by name or in order, else
# the graph's declared ones (`_export_type`). Each must be one the target holds
# (`concrete`).
function _translation_input_types(p::Plan, types, target; concrete = isconcretetype)
    names = [v.name for v in p.have]
    argtypes = if types === nothing
        Any[_export_type(v) for v in p.have]
    elseif types isa NamedTuple
        Any[get(types, v.name, _export_type(v)) for v in p.have]
    else
        length(types) == length(p.have) || throw(ArgumentError(
            "$target: $(length(types)) types for $(length(p.have)) HAVE values"))
        Any[types...]
    end
    for (n, T) in zip(names, argtypes)
        concrete(T) || throw(ArgumentError(
            "$target: the HAVE value `$n` has type `$T`; pass a concrete type with `types`"))
    end
    argtypes
end
