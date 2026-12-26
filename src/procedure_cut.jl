# A procedure cut at an open call. Where the procedure would call, the cut
# procedure returns with the arguments; entered again with the results, it
# continues behind the call. Whoever drives it makes the calls: for many
# chains at once, on another device, or with another tool's derivative.
#
# The steps keep their structure. One flag says whether steps run: it is off
# from the entry up to the call that is continued, and from a call that waits
# to the end. A branch around that call is entered again without its test, and
# a loop at the pass it was left in; a loop is left as soon as a call waits.

const CUT_ENTRY = ErrorSite(:argument, "a cut procedure was entered at a call it does not wait at")

"""
    CutCall

An open call that a [`Cut`](@ref) hands out: the `callee`, the names of the
arguments the procedure returns for it (`request`), and the names it takes the
results under (`supplied`).
"""
struct CutCall
    callee::External
    request::Vector{Symbol}
    supplied::Vector{Symbol}
end

"""
    Cut

What [`cut_at`](@ref) returns: `procedure`, and how to drive it.

`procedure` takes `phase`, the `supplied` results of each of the `calls`, the
`inputs` of the original, and the values it keeps between entries. It returns
`phase`, the `request` of each call (its arguments), the `results` of the
original, and the values it keeps. `carried` lists every name that is both
returned and taken, the requests among them: pass each one back as it was
returned. On the first entry such a value is not read; an array then only has
to have the type.

`phase` is 1 on the first entry. Returned, it is `finished` when the results
hold. Any other number `k` says that the procedure waits for
`calls[waits_for[k - 1]]`; there is one such number for every place that
calls. Entered when finished, the procedure does nothing, so that many can be
driven side by side until the last one has finished. [`run_cut`](@ref) is this
protocol as code.

A cut at one name also has that call's `callee`, `request` and `supplied` as
its own properties.
"""
struct Cut
    procedure::Procedure
    phase::Symbol
    calls::Vector{CutCall}
    waits_for::Vector{Int}
    carried::Vector{Symbol}
    inputs::Vector{Symbol}
    results::Vector{Symbol}
    result_names::Vector{Symbol}
    finished::Int
end
"The same cut with `procedure` transformed, for example by [`update_in_place`](@ref)."
Cut(c::Cut, procedure::Procedure) =
    Cut(procedure, c.phase, c.calls, c.waits_for, c.carried, c.inputs, c.results, c.result_names, c.finished)

function Base.getproperty(c::Cut, name::Symbol)
    name in fieldnames(CutCall) || return getfield(c, name)
    calls = getfield(c, :calls)
    length(calls) == 1 || throw(ArgumentError(string("a cut at ", _call_names(calls), " has a `", name,
        "` for each of them: read `calls`")))
    getfield(only(calls), name)
end
Base.propertynames(c::Cut) = (fieldnames(Cut)..., (length(getfield(c, :calls)) == 1 ? fieldnames(CutCall) : ())...)
_call_names(calls) = join((string("`", c.callee.name, "`") for c in calls), ", ", " and ")

mutable struct _Cutter
    procedure::Procedure
    calls::Vector{CutCall}
    used::Set{Symbol}
    types::Dict{Symbol,Type}
    added::Vector{Symbol}
    phase::Symbol
    running::Symbol
    waiting::Symbol
    # Per place that is cut: the call made there, its flag, and the flags of the
    # steps around it.
    waits_for::Vector{Int}
    continued::Vector{Symbol}
    around::Vector{Vector{Symbol}}
    entered::Vector{Symbol}
    open::Vector{Symbol}
end

_cut_refuse(x::_Cutter, parts...) = throw(ProcedureError("procedure `", x.procedure.name,
    "` cannot be cut at ", _call_names(x.calls), ": ", parts...))

function _fresh!(x::_Cutter, base, @nospecialize(T))
    name = Symbol(base)
    while name in x.used
        name = Symbol(name, :_)
    end
    push!(x.used, name)
    push!(x.added, name)
    x.types[name] = T
    name
end

_cuts(x::_Cutter, c::Callee) = any(call -> call.callee === c, x.calls)
_cuts(x::_Cutter, c::Mapped) = _cuts(x, c.callee) && _cut_refuse(x,
    "`", callee_name(c), "` calls it once for every slice; write that as a loop")
_is_cut(x::_Cutter, s::Step) = s isa Call && _cuts(x, s.callee)
_has_cut(x::_Cutter, s::Step) = _is_cut(x, s) || any(b -> any(t -> _has_cut(x, t), b), blocks(s))

# The steps of `block`, with every run of steps between two cut calls under
# the flag.
function _cut_block(x::_Cutter, block::Block)
    out, run = Step[], Step[]
    flush() = (isempty(run) || push!(out, If(x.running, copy(run))); empty!(run))
    for s in block
        if _is_cut(x, s)
            _cut_call!(x, out, run, s)
        elseif _has_cut(x, s)
            _cut_step!(x, out, run, s, flush)
        else
            push!(run, _without_hints(s))
        end
    end
    flush()
    out
end

# While steps run, a cut call hands out its arguments and waits. When the
# procedure is entered for this call, it takes the results and steps run on.
function _cut_call!(x::_Cutter, out, run, s::Call)
    j = findfirst(call -> call.callee === s.callee, x.calls)
    call = x.calls[j]
    push!(x.waits_for, j)
    continued = _fresh!(x, string("continued_", length(x.continued) + 1), Bool)
    push!(x.continued, continued)
    push!(x.around, copy(x.open))
    wait = Step[Assign(call.request, s.inputs), Literal(x.phase, length(x.continued) + 1),
        Literal(x.waiting, true), Literal(x.running, false)]
    take = Step[Assign(s.outputs, call.supplied), Literal(continued, false), Literal(x.running, true)]
    push!(out, If(x.running, [run; wait], Step[If(continued, take)]))
    empty!(run)
end

# A branch or loop around a cut call is entered when steps run, or when the
# call to continue is inside it. Its own flag says so. Otherwise nothing of it
# is read or written: what it reads may not have been computed yet, and what
# it writes may be a result.
function _inside!(build, x::_Cutter)
    enter = _fresh!(x, string("enter_", length(x.entered) + 1), Bool)
    push!(x.entered, enter)
    push!(x.open, enter)
    result = build(enter)
    pop!(x.open)
    result
end
function _enter!(build, x::_Cutter, out, run, flush)
    _inside!(x) do enter
        push!(run, Literal(enter, true))
        flush()
        push!(out, If(enter, [Literal(enter, false); build()]))
    end
end

# A name that is read where a step is entered again must still hold what it
# held the first time, so one that the step assigns is saved under a new name.
function _saved!(x::_Cutter, run, s::Step, name::Symbol, label)
    name in assigned_in(s) || return name
    saved = _fresh!(x, label, type_of(x.procedure, name))
    push!(run, Assign([saved], [name]))
    saved
end

function _cut_step!(x::_Cutter, out, run, s::If, flush)
    condition = _saved!(x, run, s, s.condition, :taken)
    _enter!(() -> If(condition, _cut_block(x, s.yes), _cut_block(x, s.no); mark = _cut_mark(s)), x, out, run, flush)
end

function _cut_step!(x::_Cutter, out, run, s::Switch, flush)
    selector = _saved!(x, run, s, s.selector, :selected)
    _enter!(() -> Switch(selector, [_cut_block(x, case) for case in s.cases]), x, out, run, flush)
end

# A counted loop around a cut call keeps its count and the number of the pass
# it is in, and is entered again in that pass. A loop that is itself left
# early ends a pass for either reason, and begins none while its own `until`
# holds, except the pass that is continued. An index that the body assigns has
# the number of the pass only where a pass begins, not where one is continued.
function _cut_step!(x::_Cutter, out, run, s::Repeat, flush)
    s.independent && _cut_refuse(x, "`", _step_label(s), "` is around a call; cut before batching")
    count = _saved!(x, run, s, s.count, :count)
    pass = _fresh!(x, :pass, type_of(x.procedure, s.count))
    push!(run, s.first isa Symbol ? Assign([pass], [s.first]) : Literal(pass, s.first))
    # The cut loop may be entered behind its last pass, so the count is checked ahead.
    # A negative one is then reported as negative.
    if s.at_least_once
        some = _fresh!(x, :some, Bool)
        append!(run, (Positive(some, count), Check(some, REPEAT_NONE)))
    end
    _enter!(x, out, run, flush) do
        index, steps = s.index, s.body
        if index !== nothing && any(t -> index in assigned_in(t), steps)
            index = _fresh!(x, :position, type_of(x.procedure, index))
            steps = [Assign([s.index], [index]); steps]
        end
        body, before, leave = _cut_block(x, steps), Step[], x.waiting
        if s.until !== nothing
            leave = _fresh!(x, :leave, Bool)
            own = If(x.running, Step[Assign([leave], [s.until])])
            append!(before, (Literal(leave, false), own))
            append!(body, (Assign([leave], [x.waiting]), own))
        end
        [before; Repeat(count, body; index, first = pass, until = leave, next = pass)]
    end
    s.next === nothing || push!(run, Assign([s.next], [pass]))
    nothing
end

# A `while` around a cut call: when the call to continue is inside it, the
# body is entered without the test, which ran before the procedure waited. The
# loop has a condition of its own, because the one of the original is read
# elsewhere and holds what the original's steps gave it.
#
# A call in the test: the steps of the test become the first steps of the body,
# and a flag of the loop says whether the rest of the pass runs. No step is
# written twice, so a call stays one place to continue at.
function _cut_step!(x::_Cutter, out, run, s::While, flush)
    if any(t -> _has_cut(x, t), s.test)
        more = _fresh!(x, :more, Bool)
        push!(run, Literal(more, true))
        body = [s.test; Assign([more], [s.condition]); If(more, s.body)]
        return _cut_step!(x, out, run, While(Step[], more, body), flush)
    end
    flush()
    again = _fresh!(x, :again, Bool)
    _inside!(x) do enter
        test = Step[If(x.running, [map(_without_hints, s.test); Assign([again], [s.condition])],
            Step[Assign([again], [enter])]), Literal(enter, false)]
        push!(out, While(test, again, _cut_block(x, s.body)))
    end
end

# What a branch joins and a loop threads changes with the cut.
_without_hints(s::Step) = with_blocks(s, (map(_without_hints, b) for b in blocks(s))...)
_without_hints(s::If) = If(s.condition, map(_without_hints, s.yes), map(_without_hints, s.no); mark = _cut_mark(s))
# What an arm that only saves work gives where the condition is false would be in
# the state a cut procedure returns, and a call in it would keep a lane waiting.
_cut_mark(s::If) = s.mark === :only_saves_work ? nothing : s.mark
_without_hints(s::Repeat) =
    Repeat(s.count, s.index, s.first, map(_without_hints, s.body), nothing, s.until, s.next, s.independent, s.at_least_once)
_without_hints(s::While) = While(map(_without_hints, s.test), s.condition, map(_without_hints, s.body))

function _has_storage(block::Block)
    any(block) do s
        s isa Copy || (s isa ReplaceSlice && s.in_place) || any(_has_storage, blocks(s))
    end
end

"""
    cut_at(procedure, names...; phase = :phase) -> Cut

`procedure` cut at its calls of the open calls `names`, one or several. The
cut procedure makes no such call. Where the original would, it returns the
arguments and a phase, which also says which call it waits for; entered again
with that phase and the results, it continues behind the call. See
[`Cut`](@ref) for what it takes and returns, and [`run_cut`](@ref) for a
driver.

Calls in branches, loops and the test of a `while` are cut where they stand,
any number of them. Refused: a mapped call. Cut before
[`update_in_place`](@ref): a procedure that already says where storage is
reused is refused, because the cut changes which names share storage. A branch
marked `:only_saves_work` becomes an ordinary one, because the cut procedure
returns its state.
"""
function cut_at(p::Procedure, name::Symbol, more::Symbol...; phase::Symbol = :phase)
    names = (name, more...)
    allunique(names) || throw(ProcedureError("procedure `", p.name, "` cannot be cut twice at one name: ", join(names, ", ")))
    x = _Cutter(p, [CutCall(_open_call(p, n), Symbol[], Symbol[]) for n in names], Set{Symbol}(v.name for v in p.variables),
        Dict{Symbol,Type}(), Symbol[], phase, :running, :waiting, Int[], Symbol[], Vector{Symbol}[], Symbol[], Symbol[])
    phase in x.used && _cut_refuse(x, "it already has a value named `", phase, "`; pass another name as `phase`")
    _has_storage(p.body) && _cut_refuse(x, "it already says where storage is reused; cut first")
    push!(x.used, phase)
    x.running, x.waiting = _fresh!(x, :running, Bool), _fresh!(x, :waiting, Bool)
    for (c, n) in zip(x.calls, names)
        append!(c.request, [_fresh!(x, string(n, "_argument_", j), T) for (j, T) in enumerate(c.callee.inputs)])
        append!(c.supplied, [_fresh!(x, string(n, "_result_", j), T) for (j, T) in enumerate(c.callee.outputs)])
    end
    supplied = reduce(vcat, (c.supplied for c in x.calls))
    filter!(n -> !(n in supplied), x.added)

    steps = _cut_block(x, p.body)
    for (j, c) in enumerate(x.calls)
        j in x.waits_for || _cut_refuse(x, "no step calls `", c.callee.name, "`")
    end
    # Entry: phase 1 runs from the top; the phases after it continue one call
    # each, inside the steps around it; the last phase is finished and idles.
    sites = length(x.continued)
    entry = [Step[Literal(x.running, k == 0); Literal(x.waiting, k > sites);
                  [Literal(c, j == k) for (j, c) in enumerate(x.continued)];
                  [Literal(l, 0 < k <= sites && l in x.around[k]) for l in x.entered]] for k in 0:sites+1]
    body = Step[Switch(phase, entry); steps;
        If(x.running, Step[Literal(phase, sites + 2)], Step[Check(x.waiting, CUT_ENTRY)])]

    assigned = Set{Symbol}()
    foreach(s -> assigned_in(s, assigned), body)
    order = [[v.name for v in p.variables]; x.added]
    fixed = Set{Symbol}([phase; supplied])
    outputs = [phase; reduce(vcat, (c.request for c in x.calls)); unique(p.outputs)]
    kept = Symbol[]
    while true
        live = _live_block(body, Set{Symbol}(outputs), nothing)
        kept = [n for n in order if n in live && !(n in fixed) && !(n in p.inputs)]
        more = [n for n in order if n in live && n in assigned && !(n in outputs)]
        isempty(more) && break
        append!(outputs, more)
    end
    type(n) = haskey(x.types, n) ? x.types[n] : type_of(p, n)
    inputs = [phase => Int; [n => type(n) for n in supplied]; [n => type(n) for n in p.inputs];
        [n => type(n) for n in kept]]
    taken = Set{Symbol}(first.(inputs))
    q = Procedure(Symbol(p.name, :_at_, join(names, "_and_")); inputs, outputs, body,
        types = Dict(n => type(n) for n in order if n in assigned && !(n in taken)))
    Cut(q, phase, x.calls, x.waits_for, [n for n in q.outputs if n in taken && n !== phase],
        copy(p.inputs), copy(p.outputs), copy(p.output_names), sites + 2)
end

function _open_call(p::Procedure, name::Symbol)
    found = [c for c in externals(p) if c.name === name]
    isempty(found) && throw(ProcedureError("procedure `", p.name, "` has no open call `", name,
        "`; its open calls are ", [c.name for c in externals(p)]))
    length(found) == 1 || throw(ProcedureError("procedure `", p.name, "` has ", length(found),
        " open calls named `", name, "`"))
    only(found)
end

"""
    run_cut(enter, cut, supply, arguments...; blank = blank_value) -> results

Drive a cut procedure to its end, and return what the original returns for
`arguments`. `enter(inputs...)` runs `cut.procedure` once; `supply(request...)`
makes the call that was cut. A cut at several names takes one function for
each, `(; slope = f, scale = g)`. `blank(T)` gives the value to pass, on the first
entry, for a value of type `T` that the procedure keeps between entries.

[`jax_driver`](@ref ReactiveKernelsJAX.ProceduresJAX.jax_driver) prints this loop in
Python, [`js_driver`](@ref ReactiveKernels.js_driver) in JavaScript.
"""
function run_cut(enter, c::Cut, supply, arguments...; blank = blank_value)
    values = drive!(enter, c, supply, first_values(c, arguments, blank))
    results = Tuple(values[n] for n in c.results)
    length(results) == 1 ? only(results) : NamedTuple{Tuple(c.result_names)}(results)
end

# What a cut procedure takes on its first entry, by name.
function first_values(c::Cut, arguments::Tuple, blank = blank_value)
    q = c.procedure
    length(arguments) == length(c.inputs) || throw(ArgumentError(
        "procedure `$(q.name)` continues a procedure of $(length(c.inputs)) arguments, not $(length(arguments))"))
    values = Dict{Symbol,Any}(zip(c.inputs, arguments))
    for n in q.inputs
        haskey(values, n) || (values[n] = blank(type_of(q, n)))
    end
    values[c.phase] = 1
    values
end

# Enter a cut procedure until it has finished, and make its calls between.
function drive!(enter, c::Cut, supply, values::Dict{Symbol,Any})
    q, suppliers = c.procedure, suppliers_of(c, supply)
    while true
        returned = enter((values[n] for n in q.inputs)...)
        foreach((n, v) -> values[n] = v, q.outputs, length(q.outputs) == 1 ? (returned,) : Tuple(returned))
        values[c.phase] == c.finished && return values
        j = c.waits_for[values[c.phase]-1]
        call = c.calls[j]
        supplied = suppliers[j]((values[n] for n in call.request)...)
        foreach((n, v) -> values[n] = v, call.supplied, length(call.supplied) == 1 ? (supplied,) : Tuple(supplied))
    end
end

# What makes each call of a cut, in the order of `calls`: one function, or a
# named tuple with one for each name.
function suppliers_of(c::Cut, supply)
    length(c.calls) == 1 && return (supply isa NamedTuple ? _supplier(c, supply, only(c.calls)) : supply,)
    supply isa NamedTuple || throw(ArgumentError(string("procedure `", c.procedure.name, "` waits for ",
        _call_names(c.calls), ": pass one function for each, as a named tuple")))
    Tuple(_supplier(c, supply, call) for call in c.calls)
end
_supplier(c::Cut, supply::NamedTuple, call::CutCall) = get(supply, call.callee.name) do
    throw(ArgumentError(string("procedure `", c.procedure.name, "` waits for `", call.callee.name, "`, which no function was given for")))
end

# What a printed driver needs besides the names in `Cut`: what the first entry
# takes that no argument gives, and the phases that wait for each call.
first_blanks(c::Cut) = [n for n in c.procedure.inputs if n !== c.phase && !(n in c.inputs)]
waiting_phases(c::Cut) = [[k + 1 for (k, call) in enumerate(c.waits_for) if call == j] for j in eachindex(c.calls)]

"""
    blank_value(T)

A value of type `T` to pass for a name that is written before it is read:
zero for a number, an empty array, and the same inside tuples.
"""
blank_value(::Type{T}) where {T<:Union{Bool,Integer,AbstractFloat}} = zero(T)
blank_value(::Type{A}) where {E,N,A<:Array{E,N}} = A(undef, ntuple(_ -> 0, Val(N)))
blank_value(::Type{T}) where {T<:Tuple} = map(blank_value, fieldtypes(T))
blank_value(::Type{NamedTuple{names,T}}) where {names,T<:Tuple} = NamedTuple{names}(map(blank_value, fieldtypes(T)))
