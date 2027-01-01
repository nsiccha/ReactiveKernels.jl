# Inputs that the code of a callee compares: with each other, or with an array that it holds or names.

# A slot has a copy of each ordinary input. So `d === y` and `Base.mightalias(d, y)` could answer something
# else than in Julia, and a wrong value would follow without an error. An array that is given for two inputs is
# therefore loaded once. What a slot cannot keep is refused when such arrays are given, before the first step.
# All this is only for a method with a callee whose code compares arrays. Code that only asks whether two arrays
# are one gets the right answer from separate copies of two arrays that share memory, so nothing is refused there.

"""
    _Comparison(objects, memory, arrays, by_functions)

What the code of a callee asks of two arrays: with `objects` whether they are one, and with `memory` whether
they share memory. `arrays` has those that it holds, by type, and `by_functions` those among them that a function
captured or names. A slot gives a function these as they are, and a kernel its data as what all slots share.
"""
struct _Comparison
    objects::Bool
    memory::Bool
    arrays::Vector{Any}
    by_functions::Vector{Any}
end
# Of a callee as it was given, or `nothing` (procedure_device_rules.jl).
function _comparison end
_comparison_of(c::Mapped, externals) = _comparison_of(c.callee, externals)
_comparison_of(c::Callee, externals) = _comparison(Procedures.callable(c, externals))

"""
    _Compared

For a method whose callees compare arrays: the pairs `(j, i)` of inputs of which the second is loaded as the
first if one array is given for both, for each call the pairs of arguments that can then be one array, and
the `checks` of a call (`_check_compared`).
"""
struct _Compared
    loaded::Vector{Tuple{Int,Int}}
    given::IdDict{Call,Vector{Tuple{Int,Int}}}
    checks::Tuple
end
_checks(::Nothing) = ()
_checks(c::_Compared) = c.checks
_loaded_earlier(::Nothing, i) = ()
_loaded_earlier(c::_Compared, i) = [j for (j, k) in c.loaded if k == i]
DeviceTarget(c::_Compared) = DeviceTarget(c.given)
DeviceTarget(::Nothing) = DeviceTarget()
# The inputs at `I` and `J`. `Loaded`: one array that is given for both is loaded once. `Active`: the
# derivative is taken in the first, which the density always gets as an array of its own.
struct _ComparedInputs{I,J,Memory,Loaded,Active}
    names::Tuple{Symbol,Symbol}
end
# The input at `I` with arrays that the callee holds. With `AsGiven`, the callee gets a `Shared` array as it is.
struct _ComparedHeld{I,Memory,AsGiven}
    name::Symbol
    with::_Comparison
end
# The arrays in the input at `I` with each other.
struct _ComparedWithin{I,Memory}
    name::Symbol
end
# The derivative is taken in an array that the density also gets as a constant, at every call.
struct _ComparedAlways
    name::Symbol
end

# `forms` are what the method calls. Of an `updated` input the method has a copy from the start, in Julia too.
function _compared(p::Procedure, externals, forms; sliced = (), updated = _updated_inputs(p))
    with = IdDict{Callee,Any}(c => _comparison_of(c, externals) for c in callees(p))
    all(isnothing, values(with)) && return nothing
    _first_step(p) == 1 || (p = Procedures.with_body(p, p.body[_first_step(p):end]))
    own = _own_names(p)
    # A range is no array in memory, and two equal ones are one for `===`.
    calls, reaching = _reaching(p, updated; counts = T -> _holds_array(T) || T <: AbstractArray)
    read = Procedures._live_block(p.body, Set{Symbol}(p.outputs), nothing)
    observed = first(_observed_inputs(p, own, updated))
    is_array(i) = type_of(p, p.inputs[i]) <: AbstractArray
    # The steps write into no array that two inputs have, and no branch or loop joins it with another one.
    alone(i) = (n = p.inputs[i]; is_array(i) && n in read && !(n in own) && !(n in updated) && !(n in sliced))
    loaded_once(i, j) = alone(i) && alone(j) && type_of(p, p.inputs[i]) === type_of(p, p.inputs[j]) && (p.inputs[i] in observed) == (p.inputs[j] in observed)
    loaded, given, checks = Tuple{Int,Int}[], IdDict{Call,Vector{Tuple{Int,Int}}}(), Any[]
    for s in calls
        question, form = with[s.callee], forms[findfirst(c -> c === s.callee, callees(p))]
        # A gradient with a rule is checked in every call (rule_inputs.jl).
        question === nothing && continue
        memory, gradient, with_a_rule = question.memory, _takes_gradient(form), _rule_arrays(form) !== nothing
        reach = [reaching(s, a) for a in eachindex(s.inputs)]
        gradient && !with_a_rule && first(s.inputs) in s.inputs[2:end] && push!(checks, _ComparedAlways(first(s.inputs)))
        # `Shared` or not, the derivative is taken in a copy.
        of_a_copy = _Comparison(true, memory, question.arrays, question.arrays)
        for (a, from) in enumerate(reach), i in from
            active = gradient && a == 1
            is_array(i) && type_of(p, p.inputs[i]) <: AbstractArray{<:Number} || push!(checks, _ComparedWithin{i,memory}(p.inputs[i]))
            # These are refused with a rule whatever its density asks (rule_inputs.jl).
            with_a_rule && continue
            isempty(question.arrays) || push!(checks, _ComparedHeld{i,memory,!active && _gets_as_given(form)}(p.inputs[i], active ? of_a_copy : question))
            for b in a+1:length(reach), j in reach[b]
                (i == j || !question.objects && any(k -> isbitstype(type_of(p, p.inputs[k])), (i, j))) && continue
                # What a gradient is taken in is another array for its density than its constants.
                once = loaded_once(i, j) && !active
                push!(checks, _ComparedInputs{i,j,memory,once,active}((p.inputs[i], p.inputs[j])))
                once || continue
                push!(loaded, minmax(i, j))
                push!(get!(() -> Tuple{Int,Int}[], given, s), (a, b))
            end
        end
    end
    foreach(unique!, values(given))
    _Compared(sort!(unique!(loaded)), given, Tuple(unique!(checks)))
end
_takes_gradient(f) = false
_takes_gradient(::DeviceGradient) = true
_takes_gradient(f::MappedFunction) = _takes_gradient(f.f)
# Whether a function in the callee gets a `Shared` array itself, and not what stands for it in a slot.
_gets_as_given(f) = false
_gets_as_given(::Union{OnJulias,DeviceGradient{<:OnJulias}}) = true
_gets_as_given(f::MappedFunction) = _gets_as_given(f.f)

# --- loading ---------------------------------------------------------------------------

# By the object and not by its memory: `vec(reshape(d, :, 1)) === d` is false, and a slot could not tell them apart.
@inline _is_one_input(x, y) = false
@inline _is_one_input(x::A, y::A) where {A<:Union{AbstractArray,Whole}} = x === y
# A measurement of storage counts the copy that a launch with two arrays makes.
@inline _loaded_before(arena, loaded, x) = (arena.counters isa OwnCounters{true} && load_input(arena, x); loaded)

# --- the checks ------------------------------------------------------------------------

# An array of an input as the caller has it. `Shared`: each slot reads it where it is. `Sliced`: each slot
# has the part of its own along the last axis.
struct _GivenArray{Shared,Sliced,A}
    array::A
end
_GivenArray{Shared,Sliced}(x::A) where {Shared,Sliced,A} = _GivenArray{Shared,Sliced,A}(x)
@inline _arrays_given(x) = ()
@inline _arrays_given(x::AbstractArray) = (_GivenArray{false,true}(x),)
@inline _arrays_given(x::SlotLists) = (_GivenArray{false,true}(_before_packing(x)),)
@inline _arrays_given(x::Whole) = (_GivenArray{false,false}(_before_packing(x.array)),)
@inline _arrays_given(x::Shared) = (_GivenArray{!(x.array isa FlatLists),false}(_before_packing(x.array)),)
@inline _arrays_given(x::Several) = foldl((xs, ys) -> (xs..., ys...), map(_arrays_given, Tuple(x)); init = ())
@inline _before_packing(x) = x
@inline _before_packing(x::Union{FlatLists,SlotLists}) = something(x.given, x)

@inline _check_compared(::Tuple{}, inputs, slots = 1) = nothing
@inline _check_compared(checks::Tuple, inputs, slots = 1) = (_check_one(first(checks), inputs, slots); _check_compared(Base.tail(checks), inputs, slots))
@inline _check_one(c::_ComparedAlways, inputs, slots) = _cannot_keep((c.name,))
@inline function _check_one(c::_ComparedInputs{I,J,Memory,Loaded,Active}, inputs, slots) where {I,J,Memory,Loaded,Active}
    Loaded && _is_one_input(inputs[I], inputs[J]) && return
    _each_pair(_arrays_given(inputs[I]), _arrays_given(inputs[J])) do a, b
        # Each slot reads two `Shared` arrays where they are.
        !Active && _is_shared(a) && _is_shared(b) || _would_differ(a, b, Val(Memory), slots) && _cannot_keep(c.names)
    end
end
@inline function _check_one(c::_ComparedHeld{I,Memory,AsGiven}, inputs, slots) where {I,Memory,AsGiven}
    _each_pair(_arrays_given(inputs[I]), (nothing,)) do a, _
        # Where a `Shared` array is another object in the slot, it still says which memory it reads.
        _is_shared(a) && (AsGiven || !c.with.objects) && return
        # A kernel gets its data and a `Shared` input in the same form.
        for same_type in (_is_shared(a) ? c.with.by_functions : c.with.arrays)
            _would_meet(a, same_type, Val(Memory), slots)::Bool && _cannot_keep((c.name,))
        end
    end
end
_would_meet(a, same_type, memory, slots) = any(y -> _would_differ(a, _GivenArray{true,false}(y), memory, slots), same_type)
@inline function _check_one(c::_ComparedWithin{I,Memory}, inputs, slots) where {I,Memory}
    arrays = _arrays_given(inputs[I])
    _each_pair(arrays, (nothing,)) do a, _
        _has_twice(a, Val(Memory), slots) && _cannot_keep((c.name,))
    end
    _each_below(arrays) do a, b
        _is_shared(a) && _is_shared(b) || _would_differ(a, b, Val(Memory), slots) && _cannot_keep((c.name,))
    end
end
# Without a tuple of several types to go through at run time, which would allocate.
@inline _each_pair(f, ::Tuple{}, ys) = nothing
@inline _each_pair(f, xs::Tuple, ys) = (_with_each(f, first(xs), ys); _each_pair(f, Base.tail(xs), ys))
@inline _with_each(f, x, ::Tuple{}) = nothing
@inline _with_each(f, x, ys::Tuple) = (f(x, first(ys)); _with_each(f, x, Base.tail(ys)))
@inline _each_below(f, ::Tuple{}) = nothing
@inline _each_below(f, xs::Tuple) = (_with_each(f, first(xs), Base.tail(xs)); _each_below(f, Base.tail(xs)))
@inline _is_shared(::_GivenArray{Shared}) where {Shared} = Shared

# Whether code that compares the two in a slot, or an array in one with one in the other, would get another
# answer for copies of them.
@inline _would_differ(a::_GivenArray{<:Any,false}, b::_GivenArray{<:Any,false}, memory, slots) = _would_differ(a.array, b.array, memory)
@inline _would_differ(a::_GivenArray, b::_GivenArray, memory, slots) = a.array === b.array || _can_differ(a.array, b.array, memory) &&
    any(slot -> _would_differ(_part(a, slot), _part(b, slot), memory), 1:slots)
@inline _would_differ(a, b, ::Val{true}) = _holds_one(a, b) || _one_memory(a, b)
@inline _would_differ(a, b, ::Val{false}) = _holds_one(a, b)
# The parts of two arrays of numbers are no objects that the caller has.
const _Numbers = AbstractArray{<:Number}
@inline _can_differ(a, b, memory) = true
@inline _can_differ(a::_Numbers, b::_Numbers, ::Val{false}) = false
@inline _can_differ(a::_Numbers, b::_Numbers, ::Val{true}) = _one_memory(a, b)
@inline _part(a::_GivenArray{<:Any,false}, slot) = a.array
@inline _part(a::_GivenArray{<:Any,true,<:_Numbers}, slot) = selectdim(a.array, ndims(a.array), slot)
@inline _part(a::_GivenArray{<:Any,true}, slot) = a.array[slot]
@inline _holds_one(a, b) = a === b
@inline _holds_one(a::AbstractArray{<:AbstractArray}, b::_Numbers) = any(x -> _holds_one(x, b), a)
@inline _holds_one(a::_Numbers, b::AbstractArray{<:AbstractArray}) = _holds_one(b, a)
@inline _holds_one(a::AbstractArray{<:AbstractArray}, b::AbstractArray{<:AbstractArray}) = a === b || any(x -> _holds_one(x, b), a)
# Whether a list has one array in two places, or with `Memory` two that share memory. A range is the same
# one wherever its numbers are.
@inline _has_twice(a::_GivenArray{<:Any,<:Any,<:_Numbers}, memory, slots) = false
_has_twice(a::_GivenArray{<:Any,false}, memory, slots) = _has_twice(a.array, memory)
_has_twice(a::_GivenArray{<:Any,true}, memory, slots) = any(slot -> _has_twice(a.array[slot], memory), 1:slots)
function _has_twice(list::AbstractArray, ::Val{Memory}) where {Memory}
    found = _all_arrays!(Any[], list)
    seen = Base.IdSet{Any}()
    any(x -> x in seen || (push!(seen, x); false), found) && return true
    # Each one is compared with all others only where two name the same memory.
    Memory && !allunique(Iterators.flatten(Iterators.map(Base.dataids, found))) && any(((i, x),) -> any(y -> _one_memory(x, y), view(found, 1:i-1)), enumerate(found))
end
_all_arrays!(found, x) = found
_all_arrays!(found, x::_Numbers) = isbits(x) || isempty(x) ? found : push!(found, x)
_all_arrays!(found, x::AbstractArray{<:AbstractArray}) = (foreach(y -> (y isa _Numbers || isempty(y) || push!(found, y); _all_arrays!(found, y)), x); found)

@noinline _cannot_keep(names) = throw(ProcedureError("code of the method asks whether two arrays are one array or share memory, and the method could give it another answer than Julia: " *
    (length(names) == 2 ? "its inputs `$(names[1])` and `$(names[2])` have such arrays" : "its input `$(only(names))` has such an array twice, or one that the code also holds or names") *
    ". The method copies its inputs one by one. Pass arrays that stay as they are as `Shared`, let the code get an array only as an argument, or pass a separate `copy`"))
