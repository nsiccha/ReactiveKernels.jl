# Building a procedure: one forward pass over the steps gives every name its
# type and checks that it is assigned on every path before it is read.

mutable struct _Check
    const name::Symbol
    const types::Dict{Symbol,Type}
    const order::Vector{Symbol}
    const declared::Dict{Symbol,Type}
end

_refuse(c::_Check, parts...) = throw(ProcedureError("procedure `", c.name, "`: ", parts...))

function _read!(c::_Check, assigned, name::Symbol, step)
    name in assigned || _refuse(c, "`", name, "` is read by `", _step_label(step),
        "` before it is assigned on every path that reaches it")
    c.types[name]
end

function _assign!(c::_Check, assigned, name::Symbol, @nospecialize(T), step)
    T isa Type && isconcretetype(T) || _refuse(c, "`", _step_label(step), "` assigns `", name,
        "` the type ", T, ", which is not concrete")
    declared = get(c.declared, name, nothing)
    declared === nothing || declared === T || _refuse(c, "`", name, "` is declared ", declared,
        " and `", _step_label(step), "` assigns it ", T)
    known = get(c.types, name, nothing)
    if known === nothing
        c.types[name] = T
        push!(c.order, name)
    elseif known !== T
        _refuse(c, "`", name, "` has the type ", known, " and `", _step_label(step), "` assigns it ", T,
            "; a name has one type")
    end
    push!(assigned, name)
    nothing
end

_is_count(@nospecialize(T)) = T <: Integer && T !== Bool

function _array(c::_Check, name, @nospecialize(T), dimension, step)
    T <: AbstractArray || _refuse(c, "`", _step_label(step), "` slices `", name, "`, which is ", T, ", not an array")
    1 <= dimension <= ndims(T) || _refuse(c, "`", _step_label(step), "` slices `", name,
        "` along dimension ", dimension, "; it has ", ndims(T))
    T
end

function _check!(c::_Check, assigned, block::Block)
    for step in block
        _check!(c, assigned, step)
    end
    assigned
end

function _check!(c::_Check, assigned, s::Call)
    inputs = Tuple(Type[_read!(c, assigned, n, s) for n in s.inputs])
    outputs = try
        output_types(s.callee, inputs)
    catch err
        err isa ProcedureError || rethrow()
        _refuse(c, "`", _step_label(s), "`: ", err.message)
    end
    length(outputs) == length(s.outputs) || _refuse(c, "`", _step_label(s), "` names ",
        length(s.outputs), " outputs and `", callee_name(s.callee), "` has ", length(outputs))
    allunique(s.outputs) || _refuse(c, "`", _step_label(s), "` names an output twice")
    for (n, T) in zip(s.outputs, outputs)
        _assign!(c, assigned, n, T, s)
    end
end

function _check!(c::_Check, assigned, s::Assign)
    types = Type[_read!(c, assigned, n, s) for n in s.sources]
    for (n, T) in zip(s.destinations, types)
        _assign!(c, assigned, n, T, s)
    end
end

_check!(c::_Check, assigned, s::Copy) =
    _assign!(c, assigned, s.destination, (_copy_check(c, _read!(c, assigned, s.source, s), s)), s)
function _copy_check(c::_Check, @nospecialize(T), step)
    _copies(T) || _refuse(c, "`", _step_label(step), "` cannot copy a value of type ", T,
        "; bits values, arrays of bits values whose copy has the same type, and tuples and named tuples of ",
        "these are copied")
    T
end
# The types whose copy shares no storage with the original and has the type of
# the original: the copy of a view is an array of another type.
_copies(@nospecialize(T)) = isbitstype(T) ||
    (T <: AbstractArray && isbitstype(eltype(T)) && Base.promote_op(copy, T) === T) ||
    (T <: Union{Tuple,NamedTuple} && isconcretetype(T) && all(_copies, fieldtypes(T)))

function _check!(c::_Check, assigned, s::Literal)
    T = get(c.declared, s.destination, get(c.types, s.destination, typeof(s.value)))
    T <: Union{Bool,Integer,AbstractFloat} && isconcretetype(T) || _refuse(c, "`", _step_label(s),
        "` cannot give a literal the type ", T)
    (T === Bool) == (s.value isa Bool) || _refuse(c, "`", _step_label(s), "` gives ", T, " the literal ", s.value)
    converted = try
        convert(T, s.value)
    catch
        _refuse(c, "`", _step_label(s), "`: ", s.value, " is not a value of ", T)
    end
    # A float takes the nearest value; an integer must hold the literal exactly.
    T <: AbstractFloat || converted == s.value || _refuse(c, "`", _step_label(s), "`: ", s.value,
        " is not a value of ", T)
    _assign!(c, assigned, s.destination, T, s)
end

function _check!(c::_Check, assigned, s::Reserve)
    T = if s.like !== nothing
        _read!(c, assigned, s.like, s)
    else
        get(c.declared, s.destination, get(c.types, s.destination, nothing))
    end
    T === nothing && _refuse(c, "`", _step_label(s), "` needs `like` or a declared type for `", s.destination, "`")
    _reserves(T) || _refuse(c, "`", _step_label(s), "` cannot reserve a value of type ", T,
        "; arrays, numbers, and tuples and named tuples of these are reserved")
    s.size === nothing || _check_sizes!(c, assigned, s, T)
    _assign!(c, assigned, s.destination, T, s)
end
function _check_sizes!(c::_Check, assigned, s::Reserve, @nospecialize(T))
    T <: Array && ndims(T) == length(s.size) || _refuse(c, "`", _step_label(s), "` gives ",
        length(s.size), " sizes for a ", T)
    for entry in s.size
        if entry isa Int
            entry >= 0 || _refuse(c, "`", _step_label(s), "` gives the negative size ", entry)
        elseif entry isa Symbol
            _count!(c, assigned, entry, s)
        else
            array, axis = entry
            A = _read!(c, assigned, array, s)
            A <: AbstractArray && 1 <= axis <= ndims(A) || _refuse(c, "`", _step_label(s),
                "` takes axis ", axis, " of `", array, "`, which is ", A)
        end
    end
end
_reserves(@nospecialize(T)) = (T <: Union{Bool,Integer,AbstractFloat} && isconcretetype(T)) ||
    (T <: Array && isconcretetype(T)) ||
    (T <: Union{Tuple,NamedTuple} && isconcretetype(T) && all(_reserves, fieldtypes(T)))

function _slice_index!(c::_Check, assigned, s)
    I = _read!(c, assigned, s.index, s)
    _is_count(I) || _refuse(c, "`", _step_label(s), "` indexes with `", s.index, "`, which is ", I, ", not an integer")
end

function _check!(c::_Check, assigned, s::ReadSlice)
    A = _array(c, s.array, _read!(c, assigned, s.array, s), s.dimension, s)
    _slice_index!(c, assigned, s)
    _assign!(c, assigned, s.destination, _slice_type(A), s)
end

function _check!(c::_Check, assigned, s::ReplaceSlice)
    A = _array(c, s.array, _read!(c, assigned, s.array, s), s.dimension, s)
    _slice_index!(c, assigned, s)
    V = _read!(c, assigned, s.value, s)
    if ndims(A) == 1
        V === eltype(A) || _refuse(c, "`", _step_label(s), "` stores `", s.value, "`, which is ", V,
            ", in an entry of ", A)
    else
        V <: AbstractArray && eltype(V) === eltype(A) && ndims(V) == ndims(A) - 1 || _refuse(c, "`",
            _step_label(s), "` stores `", s.value, "`, which is ", V, ", in a slice of ", A)
    end
    s.add && eltype(A) === Bool && _refuse(c, "`", _step_label(s), "` adds to a slice of ", A)
    _assign!(c, assigned, s.destination, A, s)
end

function _count!(c::_Check, assigned, name, step)
    T = _read!(c, assigned, name, step)
    _is_count(T) || _refuse(c, "`", _step_label(step), "` counts with `", name, "`, which is ", T, ", not an integer")
    T
end
_check!(c::_Check, assigned, s::Positive) =
    (_count!(c, assigned, s.count, s); _assign!(c, assigned, s.destination, Bool, s))

function _condition!(c::_Check, assigned, name, step)
    T = _read!(c, assigned, name, step)
    T === Bool || _refuse(c, "`", _step_label(step), "` tests `", name, "`, which is ", T, ", not Bool")
end
_check!(c::_Check, assigned, s::Check) = _condition!(c, assigned, s.condition, s)

function _check!(c::_Check, assigned, s::If)
    _condition!(c, assigned, s.condition, s)
    yes = _check!(c, copy(assigned), s.yes)
    no = _check!(c, copy(assigned), s.no)
    union!(assigned, intersect(yes, no))
end

function _check!(c::_Check, assigned, s::Repeat)
    C = _count!(c, assigned, s.count, s)
    s.first isa Symbol && _read!(c, assigned, s.first, s) !== C && _refuse(c, "`", _step_label(s),
        "` starts at `", s.first, "`, which does not have the type of the count, ", C)
    s.until === nothing || _condition!(c, assigned, s.until, s)
    inside = copy(assigned)
    s.index === nothing || _assign!(c, inside, s.index, C, s)
    # Unless the loop runs at least once, the body may not run, and what only it
    # assigns is not assigned afterwards.
    _check!(c, inside, s.body)
    s.at_least_once && union!(assigned, inside)
    s.next === nothing || _assign!(c, assigned, s.next, C, s)
    assigned
end

function _check!(c::_Check, assigned, s::Switch)
    T = _read!(c, assigned, s.selector, s)
    _is_count(T) || _refuse(c, "`", _step_label(s), "` selects with `", s.selector, "`, which is ", T, ", not an integer")
    isempty(s.cases) && _refuse(c, "`", _step_label(s), "` has no case")
    union!(assigned, intersect((_check!(c, copy(assigned), case) for case in s.cases)...))
end

function _check!(c::_Check, assigned, s::While)
    _check!(c, assigned, s.test)
    _condition!(c, assigned, s.condition, s)
    _check!(c, copy(assigned), s.body)
    assigned
end

function Procedure(name::Symbol; inputs, outputs, output_names = outputs, body, types = (;))
    declared = Dict{Symbol,Type}(Symbol(k) => v for (k, v) in pairs(types))
    c = _Check(name, Dict{Symbol,Type}(), Symbol[], declared)
    assigned = Set{Symbol}()
    input_names = Symbol[]
    for (n, T) in inputs
        n isa Symbol || _refuse(c, "an input is named by a `Symbol`, not by `", n, "`")
        n in input_names && _refuse(c, "the input `", n, "` is named twice")
        T isa Type && isconcretetype(T) || _refuse(c, "the input `", n, "` needs a concrete type, not ", T)
        haskey(declared, n) && declared[n] !== T && _refuse(c, "the input `", n, "` is ", T,
            " and is declared ", declared[n])
        c.types[n] = T
        push!(c.order, n)
        push!(input_names, n)
        push!(assigned, n)
    end
    steps = _block(body)::Block
    _check!(c, assigned, steps)
    out = _names(outputs)::Vector{Symbol}
    isempty(out) && _refuse(c, "a procedure needs at least one output")
    for n in out
        n in assigned || _refuse(c, "the output `", n, "` is not assigned on every path")
    end
    names = _names(output_names)::Vector{Symbol}
    length(names) == length(out) && allunique(names) || _refuse(c,
        "`output_names` must give one distinct name for each output")
    for n in keys(declared)
        haskey(c.types, n) || _refuse(c, "`types` names `", n, "`, which no step assigns")
    end
    variables = Variable[Variable(n, c.types[n]) for n in c.order]
    p = Procedure(name, variables, Dict(v.name => i for (i, v) in enumerate(variables)),
        input_names, out, names, steps)
    _check_hints(p)
    _check_independent(p)
    p
end

"""
    with_body(procedure, body) -> Procedure

The procedure with other steps, checked again. Every name the new steps
assign keeps the type it had; a new name takes the type its step gives it.
"""
function with_body(p::Procedure, body)
    steps = _block(body)
    assigned = Set{Symbol}()
    foreach(s -> assigned_in(s, assigned), steps)
    Procedure(p.name; inputs = Pair{Symbol,Type}[n => type_of(p, n) for n in p.inputs], outputs = p.outputs,
        output_names = p.output_names, body = steps,
        types = Dict(v.name => v.type for v in p.variables if v.name in assigned && !(v.name in p.inputs)))
end
