# The structured form of a method body: named, typed values and a block of
# steps. Arithmetic lives in the callees; a step only calls, moves, stores,
# branches or loops. The meaning is by value: no step changes a value another
# name holds. `Copy` and `ReplaceSlice(…; in_place = true)` state where the
# storage of a value may be reused; they never change what a procedure returns.

"""
    ProcedureError(message)

A procedure that cannot be built, checked, transformed or printed.
"""
struct ProcedureError <: Exception
    message::String
    # No default constructor for any value: it converts to `String`, which other
    # packages extend, and a caller with an untyped message is compiled again.
    ProcedureError(message::String) = new(message)
end
# The text is built at run time, for printing a tuple of names calls functions that
# other packages extend (`_text_of` in construction_iteration.jl).
ProcedureError(@nospecialize(parts...)) = ProcedureError(Base.inferencebarrier(string)(parts...)::String)
Base.showerror(io::IO, e::ProcedureError) = print(io, "ProcedureError: ", e.message)

"""
    Variable(name, type)

A named value of a procedure and its concrete Julia type.
"""
struct Variable
    name::Symbol
    type::Type
end

"""
    ErrorSite(kind, message)

A failure a step can report. `kind` is `:argument` (`ArgumentError`),
`:dimension` (`DimensionMismatch`) or `:failure` (`ErrorException`). A printer
that throws uses that exception with `message`; a printer that returns status
codes maps the kind.
"""
struct ErrorSite
    kind::Symbol
    message::String
    function ErrorSite(kind::Symbol, message::AbstractString)
        haskey(ERROR_KINDS, kind) || throw(ProcedureError(
            "unknown failure kind `", kind, "`; the kinds are ", join(keys(ERROR_KINDS), ", ")))
        new(kind, String(message))
    end
end
const ERROR_KINDS = (argument = ArgumentError, dimension = DimensionMismatch, failure = ErrorException)
exception(site::ErrorSite) = ERROR_KINDS[site.kind](site.message)

const REPEAT_COUNT = ErrorSite(:argument, "repeat count must be nonnegative")
const REPEAT_NONE = ErrorSite(:argument, "repeat count must be positive")
const SLICE_RANGE = ErrorSite(:argument, "indexed storage index is out of range")
const SLICE_AXES = ErrorSite(:dimension, "replacement slice axes")
const SWITCH_RANGE = ErrorSite(:argument, "switch selector is out of range")
const INDEPENDENT_PASSES = ErrorSite(:argument, "two passes of an independent loop touch the same slice")
const MAPPED_EMPTY = ErrorSite(:argument, "a mapped kernel needs at least one slice")
const MAPPED_LENGTHS = ErrorSite(:dimension, "mapped inputs differ in their last-axis lengths")
const MAPPED_RESULTS = ErrorSite(:dimension, "the results of a mapped kernel differ in size")

# --- callees ----------------------------------------------------------------------

"""
    Callee

What a [`Call`](@ref) calls. A callee has a name, and gives the types of its
results for the types of its arguments (`output_types`).
"""
abstract type Callee end

"""
    callee_name(callee) -> Symbol
"""
function callee_name end

"""
    output_types(callee, input_types::Tuple) -> Tuple

The concrete result types of `callee` for arguments of `input_types`, one per
output. Throws a [`ProcedureError`](@ref) when the callee does not take them.
"""
function output_types end

"""
    External(name; inputs, outputs, sizes = ())

A call left open: a typed signature with no kernel behind it. Whoever runs
the procedure supplies it, for example a model's value and gradient.

`sizes` are the positions of the integer inputs that set the size of a
result. A target with fixed shapes needs the values of those before the
procedure runs ([`static_names`](@ref)).
"""
struct External <: Callee
    name::Symbol
    inputs::Vector{Type}
    outputs::Vector{Type}
    sizes::Vector{Int}
    function External(name::Symbol, inputs, outputs, sizes = Int[])
        inputs = collect(Type, inputs)
        sizes = sizes isa Integer ? Int[sizes] : collect(Int, sizes)
        for k in sizes
            k in eachindex(inputs) && inputs[k] <: Integer && inputs[k] !== Bool || throw(ProcedureError(
                "the open call `", name, "` names input ", k, " as a size, which is no integer input"))
        end
        new(name, inputs, collect(Type, outputs), sizes)
    end
end
External(name::Symbol; inputs, outputs, sizes = ()) = External(name, inputs, outputs, sizes)
callee_name(c::External) = c.name
function output_types(c::External, inputs::Tuple)
    collect(Type, inputs) == c.inputs || throw(ProcedureError(
        "the open call `", c.name, "` takes ", Tuple(c.inputs), ", not ", inputs))
    Tuple(c.outputs)
end

"""
    FunctionCallee(name, f; outputs = 1)

A Julia function as a callee, for native Julia only. With several outputs `f`
returns a tuple of that length. A prepared method can call `f`
[more than once](@ref "One run in reused storage") for one step.
"""
struct FunctionCallee{F} <: Callee
    name::Symbol
    f::F
    outputs::Int
end
FunctionCallee(name::Symbol, f; outputs::Integer = 1) = FunctionCallee(name, f, Int(outputs))
callee_name(c::FunctionCallee) = c.name
function output_types(c::FunctionCallee, inputs::Tuple)
    T = Base.promote_op(c.f, inputs...)
    _split_outputs(c.name, T, c.outputs, inputs)
end

function _split_outputs(name, T, n, inputs)
    T === Union{} && throw(ProcedureError("`", name, "` does not return for arguments of ", inputs))
    if n == 1
        isconcretetype(T) || throw(ProcedureError(
            "the result of `", name, "` for arguments of ", inputs, " is not one concrete type: ", T))
        return (T,)
    end
    T isa DataType && T <: Tuple && isconcretetype(T) && fieldcount(T) == n || throw(ProcedureError(
        "`", name, "` has ", n, " outputs and must return a tuple of that many concrete values for ",
        "arguments of ", inputs, ", not ", T))
    Tuple(fieldtypes(T))
end

"""
    Mapped(callee; mapped)

`callee` applied to every slice along the last axis of the inputs flagged in
`mapped` (one flag per input), with every result stacked along a new last
axis. A flagged vector gives its entries. All flagged inputs have the same
last-axis length, which is at least one. A result that is a tuple gives a
tuple of stacked values.
"""
struct Mapped{C<:Callee} <: Callee
    callee::C
    mapped::Vector{Bool}
    function Mapped(callee::C, mapped) where {C<:Callee}
        flags = collect(Bool, mapped)
        any(flags) || throw(ProcedureError("`Mapped` maps no input of `", callee_name(callee), "`"))
        new{C}(callee, flags)
    end
end
Mapped(callee::Callee; mapped) = Mapped(callee, mapped)
callee_name(c::Mapped) = Symbol(:mapped_, callee_name(c.callee))

_slice_type(::Type{A}) where {E,A<:AbstractArray{E,1}} = E
_slice_type(::Type{A}) where {E,N,A<:AbstractArray{E,N}} = Array{E,N-1}
_stacked_type(::Type{A}) where {E,N,A<:AbstractArray{E,N}} = Array{E,N+1}
_stacked_type(::Type{T}) where {T} = Vector{T}
function output_types(c::Mapped, inputs::Tuple)
    length(inputs) == length(c.mapped) || throw(ProcedureError(
        "`", callee_name(c), "` has ", length(c.mapped), " flags for ", length(inputs), " inputs"))
    inner = map(inputs, Tuple(c.mapped)) do T, m
        m || return T
        T <: AbstractArray || throw(ProcedureError(
            "a mapped input of `", callee_name(c), "` must be an array, not ", T))
        _slice_type(T)
    end
    map(_mapped_type, output_types(c.callee, inner))
end
_mapped_type(::Type{T}) where {T} = _stacked_type(T)
_mapped_type(::Type{T}) where {T<:Tuple} = Tuple{map(_mapped_type, fieldtypes(T))...}

# --- steps ------------------------------------------------------------------------

"""
    Step

One step of a procedure. Every operand is the name of a value.
"""
abstract type Step end
const Block = Vector{Step}
const OptionalNames = Union{Nothing,Vector{Symbol}}

_names(x::Symbol) = Symbol[x]
_names(x) = collect(Symbol, x)
_optional_names(::Nothing) = nothing
_optional_names(x) = _names(x)
_block(x::Step) = Step[x]
_block(x) = collect(Step, x)

"""
    Call(outputs, callee, inputs)

Read all `inputs`, call `callee` once, assign all `outputs` together. A callee
with one output returns it; with several it returns them as a tuple.
"""
struct Call <: Step
    outputs::Vector{Symbol}
    callee::Callee
    inputs::Vector{Symbol}
    Call(outputs, callee::Callee, inputs) = new(_names(outputs), callee, _names(inputs))
end

"""
    Assign(destinations, sources)

A parallel assignment: every source is read before any destination changes.
"""
struct Assign <: Step
    destinations::Vector{Symbol}
    sources::Vector{Symbol}
    function Assign(destinations, sources)
        d, s = _names(destinations), _names(sources)
        length(d) == length(s) || throw(ProcedureError(
            "`Assign` has ", length(d), " destinations for ", length(s), " sources"))
        allunique(d) || throw(ProcedureError("`Assign` names a destination twice: ", d))
        new(d, s)
    end
end

"""
    Copy(destination, source)

The value of `source` in storage of its own: arrays of bits values are
copied, also inside tuples and named tuples. As a value this is
`Assign(destination, source)`. Other types are refused.
"""
struct Copy <: Step
    destination::Symbol
    source::Symbol
end

"""
    Literal(destination, value)

A `Bool`, `Int` or `Float64` constant, converted to the destination's type.
"""
struct Literal <: Step
    destination::Symbol
    value::Union{Bool,Int,Float64}
end

# One axis of a reserved array: a length, the name of an integer, or
# `array => axis` for an axis of another array.
const SizeEntry = Union{Int,Symbol,Pair{Symbol,Int}}

"""
    Reserve(destination; like = nothing, size = nothing)

Give `destination` a value of its type that is never read before it is
written again, so that a branch or loop can carry the name.

The value written later has the type and array sizes of `like`, or, for an
array, the sizes in `size`: one entry per axis, each a length, the name of an
integer, or `array => axis` for an axis of another array. With neither, the
name needs a declared type and its sizes are unknown. Ordinary Julia needs no
sizes; a target whose shapes are fixed refuses a reserve that has none.
"""
struct Reserve <: Step
    destination::Symbol
    like::Union{Symbol,Nothing}
    size::Union{Vector{SizeEntry},Nothing}
    function Reserve(destination::Symbol, like::Union{Symbol,Nothing}, size)
        like === nothing || size === nothing || throw(ProcedureError(
            "`Reserve` of `", destination, "` takes `like` or `size`, not both"))
        new(destination, like, size === nothing ? nothing : collect(SizeEntry, size))
    end
end
Reserve(destination::Symbol; like::Union{Symbol,Nothing} = nothing, size = nothing) =
    Reserve(destination, like, size)
_size_names(entry::Int) = ()
_size_names(entry::Symbol) = (entry,)
_size_names(entry::Pair{Symbol,Int}) = (first(entry),)

"""
    ReadSlice(destination, array, index; dimension, origin = 1)

The slice of `array` at `index - origin + 1` along `dimension`, in storage of
its own: an entry of a vector, a vector of a matrix. Fails with
`ArgumentError` when the index is out of range.
"""
struct ReadSlice <: Step
    destination::Symbol
    array::Symbol
    index::Symbol
    dimension::Int
    origin::Int
end
ReadSlice(destination::Symbol, array::Symbol, index::Symbol; dimension::Integer, origin::Integer = 1) =
    ReadSlice(destination, array, index, Int(dimension), Int(origin))

"""
    ReplaceSlice(destination, array, index, value; dimension, origin = 1, in_place = false, add = false)

`array` with the slice at `index - origin + 1` along `dimension` replaced by
`value`. Fails with `ArgumentError` when the index is out of range and with
`DimensionMismatch` when `value` does not have the slice's size.

`add = true` adds `value` to the slice instead. In a loop with `independent = true`
several passes may add to the same slice, so a target may make all additions at
once, in an order of its own.

`in_place = true` writes the storage of `array`, which is then `destination`
too. It gives the same result only where no name that is read later holds
that storage. [`update_in_place`](@ref) sets it where that holds; nothing
checks a step written by hand.
"""
struct ReplaceSlice <: Step
    destination::Symbol
    array::Symbol
    index::Symbol
    value::Symbol
    dimension::Int
    origin::Int
    in_place::Bool
    add::Bool
    function ReplaceSlice(destination::Symbol, array::Symbol, index::Symbol, value::Symbol,
                          dimension::Integer, origin::Integer, in_place::Bool, add::Bool)
        in_place && destination !== array && throw(ProcedureError(
            "`ReplaceSlice(…; in_place = true)` writes `", array, "` and cannot name `", destination, "` as its result"))
        new(destination, array, index, value, Int(dimension), Int(origin), in_place, add)
    end
end
ReplaceSlice(destination::Symbol, array::Symbol, index::Symbol, value::Symbol;
             dimension::Integer, origin::Integer = 1, in_place::Bool = false, add::Bool = false) =
    ReplaceSlice(destination, array, index, value, dimension, origin, in_place, add)

"""
    Positive(destination, count)

The test of a loop count: fails with `ArgumentError` when `count` is negative,
as a counted loop does, and assigns `count > 0`.
"""
struct Positive <: Step
    destination::Symbol
    count::Symbol
end

"""
    If(condition, yes, no = Step[]; merged = nothing, mark = nothing)

Run `yes` when the `Bool` named `condition` holds, else `no`. `merged` may
list the names the arms join; the procedure checks it against its own
liveness. `mark` tells the targets something about the branch, and changes no
result: `:seldom`, that `yes` is seldom taken
([`seldom`](@ref ReactiveKernels.seldom)), or `:only_saves_work`, that `yes`
may run where the condition is false
([`only_saves_work`](@ref ReactiveKernels.only_saves_work)).
"""
struct If <: Step
    condition::Symbol
    yes::Block
    no::Block
    merged::OptionalNames
    mark::Union{Nothing,Symbol}
end
const BRANCH_MARKS = (:seldom, :only_saves_work)
function If(condition::Symbol, yes, no = Step[]; merged = nothing, mark::Union{Nothing,Symbol} = nothing)
    mark === nothing || mark in BRANCH_MARKS ||
        throw(ArgumentError("If(:$condition): the mark of a branch is `:seldom` or `:only_saves_work`, not `:$mark`"))
    If(condition, _block(yes), _block(no), _optional_names(merged), mark)
end

"""
    Repeat(count, body; index = nothing, first = 1, carried = nothing, until = nothing, next = nothing,
           independent = false, at_least_once = false)

A counted loop. `count` is read once, before the first pass, and must not be
negative. `body` runs for `first`, `first + 1`, …, `count`, with `index`
assigned that number, in the type of `count`, at the start of each pass.
`carried` may list the names the loop threads; the procedure checks it against
its own liveness.

A loop that is left early and entered again later has three more parts.
`first` may name an integer. `until` names a `Bool`: no pass begins while it
holds, and a pass at whose end it holds is the last and is not counted.
`next` is assigned, after the loop, the number of the pass to continue with:
the pass that was left, or the count plus one. With `until` or `next` the
count must be below the largest number of its type.

`at_least_once = true` makes a count of zero fail as a negative one does. So
the body has run when the loop is left, and what every pass assigns may be
read after the loop, also where nothing assigned it before. Such a loop starts
at pass 1 and has no `until` and no `next`.

`independent = true` states that the passes do not depend on each other, so
that a target may run them in any order or all at once. What such a loop
hands on must be arrays that its body touches only by reading and replacing
slices; the procedure checks that. That no pass touches a slice which another
pass replaces or adds to is the promise of whoever builds the step. Passes
that all add to a slice keep it.
[`interpret`](@ref) checks it as it runs. Printed code that runs the passes in
order does not.
"""
struct Repeat <: Step
    count::Symbol
    index::Union{Symbol,Nothing}
    first::Union{Int,Symbol}
    body::Block
    carried::OptionalNames
    until::Union{Symbol,Nothing}
    next::Union{Symbol,Nothing}
    independent::Bool
    at_least_once::Bool
    function Repeat(count::Symbol, index, first, body, carried, until, next, independent::Bool, at_least_once::Bool)
        at_least_once && !(first === 1 && until === nothing && next === nothing) && throw(ProcedureError(
            "`Repeat(:", count, ", …; at_least_once = true)` starts at pass 1 and is not left early: ",
            "it takes no `first`, `until` or `next`"))
        new(count, index, first, body, carried, until, next, independent, at_least_once)
    end
end
Repeat(count::Symbol, body; index::Union{Symbol,Nothing} = nothing, first::Union{Integer,Symbol} = 1,
       carried = nothing, until::Union{Symbol,Nothing} = nothing, next::Union{Symbol,Nothing} = nothing,
       independent::Bool = false, at_least_once::Bool = false) =
    Repeat(count, index, first isa Symbol ? first : Int(first), _block(body), _optional_names(carried), until, next,
        independent, at_least_once)

"""
    While(test, condition, body; carried = nothing)

Run `test`; while the `Bool` named `condition` holds, run `body` and `test`
again. What `test` assigns is visible after the loop also when `body` never ran.
"""
struct While <: Step
    test::Block
    condition::Symbol
    body::Block
    carried::OptionalNames
end
While(test, condition::Symbol, body; carried = nothing) =
    While(_block(test), condition, _block(body), _optional_names(carried))

"""
    Switch(selector, cases)

Run the block `cases[selector]`. Fails with `ArgumentError` when the integer
named `selector` is not the number of a case.
"""
struct Switch <: Step
    selector::Symbol
    cases::Vector{Block}
    Switch(selector::Symbol, cases) = new(selector, Block[_block(c) for c in cases])
end

"""
    Check(condition, site)

Fail with `site` unless the `Bool` named `condition` holds.
"""
struct Check <: Step
    condition::Symbol
    site::ErrorSite
end

"""
    peeled_repeat(count; index = nothing, first = nothing, body, finish = Step[], empty = Step[],
                  captured, positive, carried = nothing, merged = nothing) -> Vector{Step}

A counted loop with steps of its own for a count of zero, and, if `first` is
given, for the first pass. The count is captured before anything else runs. A
positive count runs `first` with `index` 1, `body` for 2 to the count, then
`finish`. Without `first`, `body` runs for 1 to the count: its steps stand in
the procedure once, and `finish` may read what they assign. A count of zero
runs only `empty`. `captured` and `positive` are two fresh names for the
captured count and its test.
"""
function peeled_repeat(count::Symbol; index::Union{Symbol,Nothing} = nothing, first = nothing, body,
                       finish = Step[], empty = Step[], captured::Symbol, positive::Symbol,
                       carried = nothing, merged = nothing)
    taken = Step[]
    if first === nothing
        push!(taken, Repeat(captured, body; index, carried, at_least_once = true))
    else
        index === nothing || push!(taken, Literal(index, 1))
        append!(taken, _block(first))
        push!(taken, Repeat(captured, body; index, first = 2, carried))
    end
    append!(taken, _block(finish))
    Step[Assign(captured, count), Positive(positive, captured), If(positive, taken, empty; merged)]
end

# The nested blocks of a step, and the step with other blocks in their place.
blocks(::Step) = ()
blocks(s::If) = (s.yes, s.no)
blocks(s::Repeat) = (s.body,)
blocks(s::While) = (s.test, s.body)
blocks(s::Switch) = Tuple(s.cases)
with_blocks(s::Step) = s
with_blocks(s::Switch, cases...) = Switch(s.selector, cases)
with_blocks(s::If, yes, no) = If(s.condition, _block(yes), _block(no), s.merged, s.mark)
with_blocks(s::Repeat, body) =
    Repeat(s.count, s.index, s.first, _block(body), s.carried, s.until, s.next, s.independent, s.at_least_once)
with_blocks(s::While, test, body) = While(_block(test), s.condition, _block(body), s.carried)

# What a step itself reads and assigns, not counting its nested blocks. A
# counted loop also assigns its index, at the start of each pass, and reads
# `until` before each.
reads(s::Call) = s.inputs
reads(s::Assign) = s.sources
reads(s::Copy) = Symbol[s.source]
reads(::Literal) = Symbol[]
reads(s::Reserve) = s.like !== nothing ? Symbol[s.like] :
    s.size === nothing ? Symbol[] : Symbol[n for entry in s.size for n in _size_names(entry)]
reads(s::ReadSlice) = Symbol[s.array, s.index]
reads(s::ReplaceSlice) = Symbol[s.array, s.index, s.value]
reads(s::Positive) = Symbol[s.count]
reads(s::If) = Symbol[s.condition]
reads(s::Repeat) = Symbol[n for n in (s.count, s.first, s.until) if n isa Symbol]
reads(s::Switch) = Symbol[s.selector]
reads(::While) = Symbol[]
reads(s::Check) = Symbol[s.condition]
writes(s::Call) = s.outputs
writes(s::Assign) = s.destinations
writes(s::Union{Copy,Literal,Reserve,ReadSlice,ReplaceSlice,Positive}) = Symbol[s.destination]
writes(s::Repeat) = s.next === nothing ? Symbol[] : Symbol[s.next]
writes(::Union{If,While,Switch,Check}) = Symbol[]

# Steps compare by content; callees by identity.
function Base.:(==)(a::S, b::S) where {S<:Step}
    for field in fieldnames(S)
        x, y = getfield(a, field), getfield(b, field)
        (x isa Callee ? x === y : x == y) || return false
    end
    true
end
Base.:(==)(::Step, ::Step) = false
function Base.hash(s::S, h::UInt) where {S<:Step}
    h = hash(S, h)
    for field in fieldnames(S)
        x = getfield(s, field)
        h = x isa Callee ? hash(objectid(x), h) : hash(x, h)
    end
    h
end

"""
    Procedure(name; inputs, outputs, output_names = outputs, body, types = (;))

The structured form of a method body. `inputs` are ordered `name => Type`
pairs, `outputs` the names it returns in order: one output is returned bare,
several as a named tuple with `output_names`. `body` is a vector of steps.

Every name has one concrete type. The constructor finds it from the step that
assigns the name. `types` gives the type of a name nothing determines (a
[`Reserve`](@ref) without `like`, a [`Literal`](@ref) of another type), and
any other type given there is checked.

A procedure is checked when built: every name is assigned on every path
before it is read, conditions are `Bool`, counts and indices are integers,
and every assignment of a name has its type.
"""
struct Procedure
    name::Symbol
    variables::Vector{Variable}
    index::Dict{Symbol,Int}
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    output_names::Vector{Symbol}
    body::Block
end

type_of(p::Procedure, name::Symbol) = p.variables[p.index[name]].type

"""
    callees(procedure) -> Vector{Callee}

The distinct callees of a procedure, in the order their first calls appear.
"""
function callees(p::Procedure)
    found = Callee[]
    walk(block) = for s in block
        s isa Call && !any(c -> c === s.callee, found) && push!(found, s.callee)
        for inside in blocks(s)
            walk(inside)
        end
    end
    walk(p.body)
    found
end

"""
    argument_types(procedure, callee) -> Vector{Vector{Any}}

The types of the values a procedure passes to one of its [`callees`](@ref): for
each number of arguments it is called with, a type for each that covers all
those calls.
"""
function argument_types(p::Procedure, callee::Callee)
    found = Vector{Any}[]
    walk(block) = for s in block
        if s isa Call && s.callee === callee
            types = Any[type_of(p, n) for n in s.inputs]
            k = findfirst(known -> length(known) == length(types), found)
            k === nothing ? push!(found, types) : (found[k] = Any[typejoin(found[k][i], types[i]) for i in eachindex(types)])
        end
        for inside in blocks(s)
            walk(inside)
        end
    end
    walk(p.body)
    found
end

"""
    sites(step) -> Vector{ErrorSite}

The failures a step can report itself, in a fixed order: a count that is
negative, or not positive where a loop runs at least once; a slice index out
of range, then a replacement of the wrong size; a selector that is no case; a
mapped call without a slice, then with slices of different numbers, then with
results of different sizes; an author's check. A call of a callee that reports
failures of its own has one site for all of them.
"""
sites(::Step) = ErrorSite[]
sites(::Positive) = [REPEAT_COUNT]
sites(s::Repeat) = [_count_site(s)]
_count_site(s::Repeat) = s.at_least_once ? REPEAT_NONE : REPEAT_COUNT
# The least count that does not fail.
_least_count(s::Repeat) = s.at_least_once ? 1 : 0
sites(::ReadSlice) = [SLICE_RANGE]
sites(::ReplaceSlice) = [SLICE_RANGE, SLICE_AXES]
sites(::Switch) = [SWITCH_RANGE]
sites(s::Check) = [s.site]
sites(s::Call) = sites(s.callee)
sites(c::Callee) = [ErrorSite(:failure, string("the call of `", callee_name(c), "` failed"))]
sites(::FunctionCallee) = ErrorSite[]
sites(c::Mapped) = append!(ErrorSite[MAPPED_EMPTY, MAPPED_LENGTHS, MAPPED_RESULTS], sites(c.callee))

"""
    error_sites(procedure) -> Vector{ErrorSite}

Every failure a procedure can report, numbered once: for each step in the
order of the text, its own [`sites`](@ref), then those of its nested blocks.
A target that returns a status code returns 0, or the number of the first
site that failed; the host turns that number into the exception of the site.
"""
function error_sites(p::Procedure)
    found = ErrorSite[]
    walk(block) = for s in block
        append!(found, sites(s))
        for inside in blocks(s)
            walk(inside)
        end
    end
    walk(p.body)
    found
end

"""
    externals(procedure) -> Vector{External}

The open calls of a procedure, also inside [`Mapped`](@ref), in order.
"""
function externals(p::Procedure)
    found = External[]
    visit(c::External) = any(e -> e === c, found) || push!(found, c)
    visit(c::Mapped) = visit(c.callee)
    visit(::Callee) = nothing
    foreach(visit, callees(p))
    found
end
