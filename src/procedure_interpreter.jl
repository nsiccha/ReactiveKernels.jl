# The reference meaning of a procedure: an interpreter that keeps every value
# apart (a replaced slice is always written to a copy), and the few runtime
# functions that it shares with the printed Julia.

# The position of an origin-relative index along an axis of `extent` entries.
@inline function slice_position(index::Integer, origin::Int, extent::Int)
    position = index - (origin - 1)
    1 <= position <= extent || throw(exception(SLICE_RANGE))
    Int(position)
end
@inline read_slice(a::AbstractVector, position::Int, ::Val{1}) = a[position]
@inline read_slice(a::AbstractArray, position::Int, ::Val{D}) where {D} = copy(selectdim(a, D, position))
@inline function write_slice!(a::AbstractVector, position::Int, value, ::Val{1})
    a[position] = value
    a
end
@inline function write_slice!(a::AbstractArray, position::Int, value::AbstractArray, ::Val{D}) where {D}
    slice = selectdim(a, D, position)
    size(slice) == size(value) || throw(exception(SLICE_AXES))
    copyto!(slice, value)
    a
end
@inline add_slice!(a::AbstractArray, position::Int, value, dimension::Val) =
    write_slice!(a, position, read_slice(a, position, dimension) .+ value, dimension)
@inline slice_fits(a::AbstractArray, value::AbstractArray, ::Val{D}) where {D} =
    size(value) == ntuple(d -> size(a, d < D ? d : d + 1), Val(ndims(a) - 1))

@inline function loop_count(count::Integer)
    count < 0 && throw(exception(REPEAT_COUNT))
    count
end

# A value with storage of its own.
copy_value(x) = isbits(x) ? x : throw(ProcedureError("cannot copy a value of type ", typeof(x)))
copy_value(x::AbstractArray) = copy(x)
copy_value(x::Union{Tuple,NamedTuple}) = map(copy_value, x)

"""
    MappedFunction(f, mapped)

The Julia function of a [`Mapped`](@ref) callee: `f` on every slice along the
last axis of the flagged arguments, results stacked along a new last axis.
"""
struct MappedFunction{F,G<:Tuple} <: Function
    f::F
    mapped::G
end
MappedFunction(f, mapped::AbstractVector{Bool}) = MappedFunction(f, map(Val, Tuple(mapped)))

@inline _mapped_length(a, ::Val{false}) = -1
@inline _mapped_length(a::AbstractArray, ::Val{true}) = size(a, ndims(a))
@inline _mapped_argument(a, ::Val{false}, j) = a
@inline _mapped_argument(a::AbstractVector, ::Val{true}, j) = a[j]
@inline _mapped_argument(a::AbstractArray, ::Val{true}, j) = copy(selectdim(a, ndims(a), j))
@inline _mapped_count(::Tuple{}) = -1
@inline function _mapped_count(lengths::Tuple)
    n, rest = first(lengths), _mapped_count(Base.tail(lengths))
    n == -1 && return rest
    rest == -1 || rest == n || throw(exception(MAPPED_LENGTHS))
    n
end
_mapped_start(r, n) = (out = Vector{typeof(r)}(undef, n); out[1] = r; out)
function _mapped_start(r::AbstractArray{E,N}, n) where {E,N}
    out = Array{E,N+1}(undef, size(r)..., n)
    copyto!(selectdim(out, N + 1, 1), r)
    out
end
_mapped_start(r::Tuple, n) = map(x -> _mapped_start(x, n), r)
_mapped_store!(out::AbstractVector, r, j) = (out[j] = r; nothing)
function _mapped_store!(out::AbstractArray, r::AbstractArray, j)
    size(r) == Base.front(size(out)) || throw(exception(MAPPED_RESULTS))
    copyto!(selectdim(out, ndims(out), j), r)
    nothing
end
_mapped_store!(out::Tuple, r::Tuple, j) = (map((o, x) -> _mapped_store!(o, x, j), out, r); nothing)

# The number of arguments is a parameter so that Julia compiles the method for
# the argument types; a plain `args...` gives one version for all of them.
function (m::MappedFunction)(args::Vararg{Any,N}) where {N}
    n = _mapped_count(map(_mapped_length, args, m.mapped))
    n >= 1 || throw(exception(MAPPED_EMPTY))
    out = _mapped_start(m.f(map((a, flag) -> _mapped_argument(a, flag, 1), args, m.mapped)...), n)
    for j in 2:n
        _mapped_store!(out, m.f(map((a, flag) -> _mapped_argument(a, flag, j), args, m.mapped)...), j)
    end
    out
end

"""
    callable(callee, externals) -> function

The Julia function that runs `callee`. An open call takes it from
`externals`, a named tuple keyed by the call's name.
"""
callable(c::FunctionCallee, externals) = c.f
callable(c::Mapped, externals) = MappedFunction(callable(c.callee, externals), c.mapped)
function callable(c::External, externals)
    haskey(externals, c.name) || throw(ProcedureError(
        "the open call `", c.name, "` needs a function: pass `externals = (; ", c.name, " = f)`"))
    externals[c.name]
end

"""
    callables(procedure; externals = (;)) -> Tuple

The Julia functions of [`callees`](@ref)`(procedure)`, in that order: the
first argument of the function [`julia_function`](@ref) prints.
"""
callables(p::Procedure; externals = (;)) =
    Tuple(by_value(callable(c, externals), argument_types(p, c)) for c in callees(p))

"""
    by_value(f, calls) -> function

`f` for code that passes it a procedure's values themselves, not copies: the
same results, and no argument written into. `calls` are the types it is called
with ([`argument_types`](@ref)). A package that can tell that `f` writes into an
argument adds the method; any other `f` is returned as it is.
"""
by_value(f, calls) = f
by_value(f::MappedFunction, calls) = MappedFunction(by_value(f.f, Vector{Any}[
    Any[f.mapped[i] === Val(true) ? (isconcretetype(types[i]) ? _slice_type(types[i]) : Any) : types[i] for i in eachindex(types)]
    for types in calls]), f.mapped)

"""
    Reserved()

What [`interpret`](@ref) holds for a name that was reserved and not written
yet. It may be passed on and returned, never read: a target is free in what
it puts there.
"""
struct Reserved end

# What the passes of one independent loop did to the arrays the loop hands
# on: per array and slice, the pass that touched it (0 for several) and how:
# `:read`, `:add`, or `:replace` for anything else.
mutable struct _Passes
    arrays::Vector{Symbol}
    pass::Int
    dimension::Dict{Symbol,Int}
    touched::Dict{Tuple{Symbol,Int},Tuple{Int,Symbol}}
end

struct _Machine
    procedure::Procedure
    values::Dict{Symbol,Any}
    functions::IdDict{Callee,Any}
    independent::Vector{_Passes}
end

# Hold a slice access against the promise of every independent loop around it.
function _touch!(m::_Machine, array::Symbol, dimension::Int, position::Int, how::Symbol)
    for passes in m.independent
        array in passes.arrays || continue
        get!(passes.dimension, array, dimension) == dimension || throw(exception(INDEPENDENT_PASSES))
        pass, before = get(passes.touched, (array, position), (passes.pass, how))
        pass == passes.pass || how === before !== :replace || throw(exception(INDEPENDENT_PASSES))
        passes.touched[(array, position)] = (pass == passes.pass ? pass : 0, how === before ? how : :replace)
    end
end

function _value(m::_Machine, name::Symbol, step::Step)
    value = m.values[name]
    value isa Reserved && throw(ProcedureError("`", _step_label(step), "` reads `", name,
        "`, which is reserved and was not written"))
    value
end

function _run!(m::_Machine, block::Block)
    for step in block
        _run!(m, step)
    end
end

function _run!(m::_Machine, s::Call)
    result = m.functions[s.callee]((_value(m, n, s) for n in s.inputs)...)
    if length(s.outputs) == 1
        m.values[only(s.outputs)] = result
    else
        result isa Tuple && length(result) == length(s.outputs) || throw(ProcedureError(
            "`", _step_label(s), "` returned ", typeof(result), " for ", length(s.outputs), " outputs"))
        for (n, v) in zip(s.outputs, result)
            m.values[n] = v
        end
    end
end
function _run!(m::_Machine, s::Assign)
    values = [m.values[n] for n in s.sources]
    for (n, v) in zip(s.destinations, values)
        m.values[n] = v
    end
end
_run!(m::_Machine, s::Copy) =
    (v = m.values[s.source]; m.values[s.destination] = v isa Reserved ? v : copy_value(v))
_run!(m::_Machine, s::Literal) =
    m.values[s.destination] = convert(type_of(m.procedure, s.destination), s.value)
_run!(m::_Machine, s::Reserve) = m.values[s.destination] = Reserved()
function _run!(m::_Machine, s::ReadSlice)
    a = _value(m, s.array, s)
    position = slice_position(_value(m, s.index, s), s.origin, size(a, s.dimension))
    _touch!(m, s.array, s.dimension, position, :read)
    m.values[s.destination] = read_slice(a, position, Val(s.dimension))
end
function _run!(m::_Machine, s::ReplaceSlice)
    a, value = _value(m, s.array, s), _value(m, s.value, s)
    position = slice_position(_value(m, s.index, s), s.origin, size(a, s.dimension))
    ndims(a) == 1 || slice_fits(a, value, Val(s.dimension)) || throw(exception(SLICE_AXES))
    _touch!(m, s.array, s.dimension, position, s.add ? :add : :replace)
    m.values[s.destination] = (s.add ? add_slice! : write_slice!)(copy(a), position, value, Val(s.dimension))
end
_run!(m::_Machine, s::Positive) = m.values[s.destination] = loop_count(_value(m, s.count, s)) > 0
_run!(m::_Machine, s::Check) = _value(m, s.condition, s) || throw(exception(s.site))
_run!(m::_Machine, s::If) = _run!(m, _value(m, s.condition, s) ? s.yes : s.no)
function _run!(m::_Machine, s::Repeat)
    count = _value(m, s.count, s)
    count < _least_count(s) && throw(exception(_count_site(s)))
    pass = s.first isa Symbol ? _value(m, s.first, s) : oftype(count, s.first)
    left() = s.until !== nothing && _value(m, s.until, s)
    passes = s.independent ?
        _Passes(_sliced_arrays(s), 0, Dict{Symbol,Int}(), Dict{Tuple{Symbol,Int},Tuple{Int,Symbol}}()) : nothing
    s.independent && push!(m.independent, passes)
    while pass <= count && !left()
        s.index === nothing || (m.values[s.index] = pass)
        s.independent && (passes.pass = pass)
        _run!(m, s.body)
        left() && break
        # The last number of the type has no successor.
        s.next === nothing && pass == count && break
        pass += one(pass)
    end
    s.independent && pop!(m.independent)
    s.next === nothing || (m.values[s.next] = pass)
end
function _run!(m::_Machine, s::Switch)
    selector = _value(m, s.selector, s)
    1 <= selector <= length(s.cases) || throw(exception(SWITCH_RANGE))
    _run!(m, s.cases[selector])
end
function _run!(m::_Machine, s::While)
    while true
        _run!(m, s.test)
        _value(m, s.condition, s) || break
        _run!(m, s.body)
    end
end

"""
    interpret(procedure, arguments...; externals = (;))

Run `procedure` step by step. This is its reference meaning: values are kept
apart, so no storage directive has any effect. One output is returned bare,
several as a named tuple. A name that was reserved and never written comes
back as `Reserved()`. The promise of an independent loop is checked: two
passes that touch the same slice, one of them replacing it, fail with
`ArgumentError`.
"""
function interpret(p::Procedure, arguments...; externals = (;))
    length(arguments) == length(p.inputs) || throw(ArgumentError(
        "procedure `$(p.name)` takes $(length(p.inputs)) arguments, not $(length(arguments))"))
    values = Dict{Symbol,Any}()
    for (n, a) in zip(p.inputs, arguments)
        # A reserved value may be passed on; it fails where it is read.
        a isa Union{Reserved,type_of(p, n)} || throw(ArgumentError(
            "the input `$n` of procedure `$(p.name)` is $(type_of(p, n)), not $(typeof(a))"))
        values[n] = a
    end
    m = _Machine(p, values, IdDict{Callee,Any}(c => by_value(callable(c, externals), argument_types(p, c)) for c in callees(p)), _Passes[])
    _run!(m, p.body)
    results = Any[m.values[n] for n in p.outputs]
    length(results) == 1 ? only(results) : NamedTuple{Tuple(p.output_names)}(Tuple(results))
end
