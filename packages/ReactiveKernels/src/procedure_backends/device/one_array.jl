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
# The arrays that the code of a callee holds or names.
function _arrays_in_code end
_arrays_held(c::Mapped, externals) = _arrays_held(c.callee, externals)
_arrays_held(c::Callee, externals) = _arrays_in_code(Procedures.callable(c, externals))

"""
    _Compared

For a method whose callees compare arrays: the pairs `(j, i)` of inputs of which the second is loaded as the
first if one array is given for both, for each call the pairs of arguments that can then be one array, the
inputs of which each slot gets a copy also if they are `Shared`, and the `checks` of a call (`_check_compared`).
"""
struct _Compared
    loaded::Vector{Tuple{Int,Int}}
    given::IdDict{Call,Vector{Tuple{Int,Int}}}
    copied::Vector{Int}
    checks::Tuple
end
_checks(::Nothing) = ()
_checks(c::_Compared) = c.checks
_is_copied(::Nothing, i) = false
_is_copied(c::_Compared, i) = i in c.copied
_loaded_earlier(::Nothing, i) = ()
_loaded_earlier(c::_Compared, i) = [j for (j, k) in c.loaded if k == i]
DeviceTarget(c::_Compared) = DeviceTarget(c.given)
DeviceTarget(::Nothing) = DeviceTarget()
# The inputs at `I` are no `Shared` ones for the checks after this one.
struct _CopiedInputs{I} end
# The inputs at `I` and `J`. `Loaded`: one array that is given for both is loaded once. `Active`: the
# derivative is taken in the first, which the density always gets as an array of its own.
struct _ComparedInputs{I,J,Memory,Loaded,Active}
    names::Tuple{Symbol,Symbol}
end
# The input at `I` with arrays that the callee holds (`_Comparison`). With `AsGiven`, the callee gets a `Shared` array
# as it is. The arrays have their types, so that a launch that checks them allocates nothing.
struct _ComparedWithHeld{I,Memory,AsGiven,Objects,A<:Tuple,F<:Tuple}
    name::Symbol
    arrays::A
    by_functions::F
end
_ComparedWithHeld{I,Memory,AsGiven,Objects}(name, arrays::A, by_functions::F) where {I,Memory,AsGiven,Objects,A<:Tuple,F<:Tuple} =
    _ComparedWithHeld{I,Memory,AsGiven,Objects,A,F}(name, arrays, by_functions)
# The arrays in the input at `I` with each other.
struct _ComparedWithin{I,Memory}
    name::Symbol
end
# The derivative is taken in an array that the density also gets as a constant, at every call.
struct _ComparedAlways
    name::Symbol
end

# What a launch asks of the inputs, or `nothing` where no code compares arrays. `forms` are what the method calls. Of an
# `updated` input the method has a copy from the start, in Julia too. An ordinary method gets no further than this function,
# which is one for all methods: what follows is compiled only for a method whose code compares arrays.
function _compared(p::Procedure, @nospecialize(externals), @nospecialize(forms); sliced = (), updated = _updated_inputs(p))
    called = callees(p)
    asked = Any[_comparison_of(c, externals) for c in called]
    all(isnothing, asked) && return nothing
    Base.inferencebarrier(_asked_of_inputs)(p, forms, IdDict{Callee,Any}(zip(called, asked)), sliced, updated)
end
function _asked_of_inputs(p::Procedure, @nospecialize(forms), with, sliced, updated)
    _first_step(p) == 1 || (p = Procedures.with_body(p, p.body[_first_step(p):end]))
    own = _own_names(p)
    calls, reaching = _reaching(p, updated; counts = _can_be_compared)
    read = Procedures._live_block(p.body, Set{Symbol}(p.outputs), nothing)
    observed = first(_observed_inputs(p, own, updated))
    is_array(i) = type_of(p, p.inputs[i]) <: AbstractArray
    # The steps write into no array that two inputs have, and no branch or loop joins it with another one.
    alone(i) = (n = p.inputs[i]; is_array(i) && n in read && !(n in own) && !(n in updated) && !(n in sliced))
    loaded_once(i, j) = alone(i) && alone(j) && type_of(p, p.inputs[i]) === type_of(p, p.inputs[j]) && (p.inputs[i] in observed) == (p.inputs[j] in observed)
    # Where a branch or a loop gives a name an array that all slots share, the slot makes a copy (`owned`). If code
    # could compare that with the array itself, the slot has a copy from the start, so that both stay one.
    can_be = _can_be(p)
    copied = [i for i in eachindex(p.inputs) if any(s -> with[s.callee] !== nothing && any(a -> i in reaching(s, a) &&
        any(n -> n in own && p.inputs[i] in can_be(n), can_be(s.inputs[a])), eachindex(s.inputs)), calls)]
    loaded, given, checks = Tuple{Int,Int}[], IdDict{Call,Vector{Tuple{Int,Int}}}(), isempty(copied) ? Any[] : Any[_CopiedInputs{Tuple(copied)}()]
    for s in calls
        question, form = with[s.callee], forms[findfirst(c -> c === s.callee, callees(p))]
        # A gradient with a rule is checked in every call (rule_inputs.jl).
        question === nothing && continue
        memory, gradient, with_a_rule = question.memory, _takes_gradient(form), _rule_arrays(form) !== nothing
        reach = [reaching(s, a) for a in eachindex(s.inputs)]
        gradient && !with_a_rule && first(s.inputs) in s.inputs[2:end] && push!(checks, _ComparedAlways(first(s.inputs)))
        held, by_functions = Tuple(question.arrays), Tuple(question.by_functions)
        for (a, from) in enumerate(reach), i in from
            active = gradient && a == 1
            is_array(i) && type_of(p, p.inputs[i]) <: AbstractArray{<:Number} || push!(checks, _ComparedWithin{i,memory}(p.inputs[i]))
            # These are refused with a rule whatever its density asks (rule_inputs.jl), but for `Shared` ones.
            with_a_rule && isempty(copied) && continue
            # `Shared` or not, the derivative is taken in a copy.
            isempty(held) || push!(checks, _ComparedWithHeld{i,memory,!active && _gets_as_given(form),active || question.objects}(p.inputs[i], held, active ? held : by_functions))
            for b in a+1:length(reach), j in reach[b]
                (i == j || !question.objects && any(k -> isbitstype(type_of(p, p.inputs[k])), (i, j))) && continue
                # What a gradient is taken in is another array for its density than its constants.
                once = loaded_once(i, j) && !active && !with_a_rule
                push!(checks, _ComparedInputs{i,j,memory,once,active}((p.inputs[i], p.inputs[j])))
                once || continue
                push!(loaded, minmax(i, j))
                push!(get!(() -> Tuple{Int,Int}[], given, s), (a, b))
            end
        end
    end
    foreach(unique!, values(given))
    _Compared(sort!(unique!(loaded)), given, copied, Tuple(unique!(checks)))
end
# A range is no array in memory, and two equal ones are one for `===`.
_can_be_compared(T) = _holds_array(T) || T <: AbstractArray
# The names of the arrays that a name can stand for: what a call returns can be an array that it was given.
function _can_be(p)
    sources = filter!(((n, _),) -> _can_be_compared(type_of(p, n)), _sources(Returns(nothing), p))
    n -> (names = Set{Symbol}((n,)); _follow_sources!(p, names, sources); filter!(m -> _can_be_compared(type_of(p, m)), names))
end

# --- a cut method ----------------------------------------------------------------------

# A cut method keeps what it assigns in places of its own between two entries, so one array under two names before
# a call is two after it. Where code that compares arrays can get both, a step at the end of each entry asks whether
# they are one, and the slot fails if so. Nothing says so before: a call can return an array that it was given.
function _with_kept_apart(c::Cut, forgotten, externals)
    p, can_be = c.procedure, _can_be(c.procedure)
    from_calls = Set{Symbol}(n for call in c.calls for n in call.supplied)
    made = Dict{Symbol,Vector{Any}}()
    _sources(s -> foreach(n -> push!(get!(() -> Any[], made, n), s.callee), s.outputs), p)
    kept(n) = n in p.outputs ? !(n in forgotten) : !(n in c.inputs || n in from_calls)
    calls, reaching = _reaching(p, (), callee -> _comparison_of(callee, externals) !== nothing; counts = _can_be_compared)
    pairs = Dict{Tuple{Symbol,Symbol},Bool}()
    for s in calls
        # What a call between two entries gave is read at once, in a place of its own.
        question, reach = _comparison_of(s.callee, externals), [[p.inputs[i] for i in reaching(s, a) if !(p.inputs[i] in from_calls)] for a in eachindex(s.inputs)]
        for (a, names) in enumerate(reach), n in names
            kept(n) || continue
            type_of(p, n) <: AbstractArray{<:Number} || _cannot_keep_over_calls("`$n` can hold an array that the code also gets elsewhere")
            # What a call returned can be an array that its function holds.
            held = (x for m in can_be(n) for callee in get(made, m, ()) for x in _arrays_held(callee, externals))
            !isempty(question.arrays) && any(x -> any(y -> _would_differ(x, y, Val(question.memory)), Iterators.flatten(question.arrays)), held) &&
                _cannot_keep_over_calls("`$n` can be an array that the code also holds or names")
            for b in eachindex(reach), m in reach[b]
                (a == b || n == m || isdisjoint(can_be(n), can_be(m))) && continue
                pair = minmax(n, m)
                pairs[pair] = get(pairs, pair, false) || question.memory
            end
        end
    end
    isempty(pairs) && return c
    steps, used = copy(p.body), Set{Symbol}(Iterators.flatten((p.inputs, (v.name for v in p.variables))))
    for (k, ((n, m), memory)) in enumerate(sort!(collect(pairs)))
        apart = Symbol("apart_", k)
        while apart in used; apart = Symbol(apart, "_"); end
        push!(steps, Call((apart,), FunctionCallee(:apart, _KeptApart{c.finished,memory}()), (c.phase, n, m)),
            Check(apart, ErrorSite(:argument, _not_over_calls("`$n` and `$m` are one array between two calls"))))
    end
    Cut(c, Procedures.with_body(p, steps))
end
struct _KeptApart{Finished,Memory} <: Function end
@inline (::_KeptApart{Finished,false})(phase, x, y) where {Finished} = phase == Finished || isempty(x) || !(x === y)
@inline (::_KeptApart{Finished,true})(phase, x, y) where {Finished} = phase == Finished || isempty(x) || !(x === y || Base.mightalias(x, y))
# On the slot's own arrays in any case: copies for Julia would always be apart.
on_julias(f::_KeptApart) = f
_not_over_calls(what) = "$what, and code of the method compares arrays. A cut method keeps each array that it assigns in a place of its own " *
    "between its calls, so the code could get another answer than Julia. Give one of them a `Copy`, or do not cut the method"
@noinline _cannot_keep_over_calls(what) = throw(ProcedureError(_not_over_calls(what)))
# The checks for the inputs as the caller gives them. The method keeps those that it assigns in places of its own.
function _checks_of_cut(c::Cut, compared)
    kept(i) = c.procedure.inputs[i] in c.procedure.outputs
    Tuple(_as_kept(check, kept) for check in _checks(compared))
end
_as_kept(c, kept) = c
_as_kept(c::_ComparedInputs{I,J,Memory,Loaded,Active}, kept) where {I,J,Memory,Loaded,Active} =
    _ComparedInputs{I,J,Memory,Loaded && !kept(I) && !kept(J),Active}(c.names)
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
# A `Shared` array of which each slot has a copy.
struct _CopiedInput{A}
    array::A
end
@inline _as_copied(x) = x
@inline _as_copied(x::Shared) = _CopiedInput(x.array)
@inline _as_copied(x::Several) = map(_as_copied, Tuple(x))
@inline _arrays_given(x) = ()
@inline _arrays_given(x::AbstractArray) = (_GivenArray{false,true}(x),)
@inline _arrays_given(x::SlotLists) = (_GivenArray{false,true}(_before_packing(x)),)
@inline _arrays_given(x::Whole) = (_GivenArray{false,false}(_before_packing(x.array)),)
@inline _arrays_given(x::Shared) = (_GivenArray{!(x.array isa FlatLists),false}(_before_packing(x.array)),)
@inline _arrays_given(x::_CopiedInput) = (_GivenArray{false,false}(_before_packing(x.array)),)
@inline _arrays_given(x::Several) = foldl((xs, ys) -> (xs..., ys...), map(_arrays_given, Tuple(x)); init = ())

# `later` is what gives the callees Julia's own arrays (`OrOnJulias`), or `nothing` on a device, which has none.
@inline _check_compared(::Tuple{}, inputs, slots, later) = nothing
@inline _check_compared(checks::Tuple, inputs, slots, later) =
    (_check_one(first(checks), inputs, slots, later); _check_compared(Base.tail(checks), inputs, slots, later))
@inline _check_compared(checks::Tuple{_CopiedInputs,Vararg}, inputs, slots, later) =
    _check_compared(Base.tail(checks), _with_copied(first(checks), inputs), slots, later)
@inline @generated _with_copied(::_CopiedInputs{I}, inputs::Tuple) where {I} =
    Expr(:tuple, (i in I ? :(_as_copied(getfield(inputs, $i))) : :(getfield(inputs, $i)) for i in 1:fieldcount(inputs))...)
@inline _check_one(c::_ComparedAlways, inputs, slots, later) = _cannot_keep((c.name,))
@inline function _check_one(c::_ComparedInputs{I,J,Memory,Loaded,Active}, inputs, slots, later) where {I,J,Memory,Loaded,Active}
    Loaded && _is_one_input(inputs[I], inputs[J]) && return
    _each_pair(_arrays_given(inputs[I]), _arrays_given(inputs[J])) do a, b
        # Each slot reads two `Shared` arrays where they are.
        !Active && _is_shared(a) && _is_shared(b) || _would_differ(a, b, Val(Memory), slots) && _cannot_keep(c.names)
    end
end
@inline function _check_one(c::_ComparedWithHeld{I,Memory,AsGiven,Objects}, inputs, slots, later) where {I,Memory,AsGiven,Objects}
    _each_pair(_arrays_given(inputs[I]), (nothing,)) do a, _
        # Where a `Shared` array is another object in the slot, it still says which memory it reads.
        _is_shared(a) && (AsGiven || !Objects) && return
        # A kernel gets its data and a `Shared` input in the same form.
        _with_each(a, _is_shared(a) ? c.by_functions : c.arrays) do a, same_type
            _would_meet(a, same_type, Val(Memory), slots) && (_is_shared(a) ? _as_given_to_julia(later, c.name) : _cannot_keep((c.name,)))
        end
    end
end
# Julia's code gets a `Shared` array as it is, so the method runs on Julia's own arrays, from before its first step.
const _HELD_AND_GIVEN = "code that holds or names an array gets it as `Shared` and compares it"
@inline _as_given_to_julia(::Nothing, name) = _cannot_keep((name,))
@inline _as_given_to_julia(later::OnJuliasLater, name) = (@atomic later.callees) === nothing ? _made!(later, _HELD_AND_GIVEN) : nothing
@inline _as_given_to_julia(found::Ref{Bool}, name) = (found[] = true; nothing)
_would_meet(a, same_type, memory, slots) = any(y -> _would_differ(a, _GivenArray{true,false}(y), memory, slots), same_type)
@inline function _check_one(c::_ComparedWithin{I,Memory}, inputs, slots, later) where {I,Memory}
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
@inline _would_differ(a::_GivenArray, b::_GivenArray, memory, slots) = a.array === b.array || _can_differ(a, b, memory) &&
    any(slot -> _would_differ(_part(a, slot), _part(b, slot), memory), 1:slots)
@inline _would_differ(a, b, ::Val{true}) = _holds_one(a, b) || _one_memory(a, b)
@inline _would_differ(a, b, ::Val{false}) = _holds_one(a, b)
const _Numbers = AbstractArray{<:Number}
# The part that a slot has of an array of numbers is no object that the caller has.
@inline _can_differ(a, b, ::Val{false}) = !(_is_sliced_numbers(a) || _is_sliced_numbers(b))
@inline _can_differ(a, b, ::Val{true}) = !(_is_sliced_numbers(a) || _is_sliced_numbers(b)) || _one_memory(a.array, b.array)
@inline _is_sliced_numbers(a) = false
@inline _is_sliced_numbers(a::_GivenArray{<:Any,true,<:_Numbers}) = true
@inline _part(a::_GivenArray{<:Any,false}, slot) = a.array
@inline _part(a::_GivenArray{<:Any,true,<:_Numbers}, slot) = selectdim(a.array, ndims(a.array), slot)
@inline _part(a::_GivenArray{<:Any,true}, slot) = a.array[slot]
@inline _holds_one(a, b) = a === b
_holds_one(a::AbstractArray{<:AbstractArray}, b::_Numbers) = _in_a_list(a, b)
_holds_one(a::_Numbers, b::AbstractArray{<:AbstractArray}) = _in_a_list(b, a)
_holds_one(a::AbstractArray{<:AbstractArray}, b::AbstractArray{<:AbstractArray}) = a === b || _in_a_list(a, b)
# A list without a type for its arrays, as a kernel holds its data in, is no reason to allocate.
function _in_a_list(list, b)
    for x in list
        _holds_one(x, b)::Bool && return true
    end
    false
end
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
