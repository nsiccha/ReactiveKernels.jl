# A counted loop whose passes are independent, printed as one `jax.vmap` of
# its body.
#
# A pass touches an array in one of two ways. When every step that touches it
# does so at the loop's own index, each pass has a slice of its own: `jax.vmap`
# hands the slices in and stacks the new ones, and in the body the name of the
# array stands for the slice, so a branch or an inner loop threads it like any
# other value. Otherwise a pass reads the array as it was before the loop, at
# the index it has, and returns the position and the slice it writes; those of
# all passes are written at once, after the map. A pass that replaces a slice
# only in a branch it may skip returns a position behind the last slice then.
# Slices the passes add to are the second way too, and several passes may have
# the same position.

# A loop is one map when JAX knows the number of its passes.
_is_map(s::Step, known::Known) = s isa Repeat && s.independent && s.count in known.before

# Whether one map is all that can fail in a procedure. Its error value is then
# a result of the function: `checkify` around the function would find nothing
# else, and JAX refuses it around a map whose passes leave a loop at different
# times.
function _returns_error(p::Procedure, known)
    can_fail(s) = !isempty(sites(s)) || any(block -> any(can_fail, block), blocks(s))
    maps = map(_is_map, p.body, known)
    count(maps) == 1 && !any(can_fail, p.body[.!maps])
end

# One array whose slices the passes of a loop touch.
struct Sliced
    name::Symbol
    whole::String                      # its Python name outside the body
    steps::Vector{Tuple{Step,Bool}}    # what touches it, and whether as a step of the body itself
    own::Bool                          # each pass has one slice for itself
    written::Bool                      # the loop hands it on
end

# Every step in `block` that reads or assigns `name`, in the order of the text.
function _touching(block, name::Symbol, top::Bool = true, found = Tuple{Step,Bool}[])
    for s in block
        (name in reads(s) || name in writes(s)) && push!(found, (s, top))
        _each(inner -> _touching(inner, name, false, found), blocks(s))
    end
    found
end

# The names of the arrays that `block` touches by slices, in the order of the text.
function _sliced_names(block, found = Symbol[])
    for s in block
        s isa Union{ReadSlice,ReplaceSlice} && !(s.array in found) && push!(found, s.array)
        _each(inner -> _sliced_names(inner, found), blocks(s))
    end
    found
end

function _sliced(w::Printer, scope::Scope, s::Repeat, carried)
    assigned = Set{Symbol}()
    _each(t -> assigned_in(t, assigned), s.body)
    _vector(Sliced, filter(n -> n in carried || !(n in assigned), _sliced_names(s.body))) do name
        steps = _touching(s.body, name)
        at_index(t) = t isa Union{ReadSlice,ReplaceSlice} && t.array === name && t.index === s.index
        own = s.index !== nothing && !haskey(scope.own, name) && all(at_index ∘ first, steps) &&
            allequal((t.dimension, t.origin) for (t, _) in steps)
        Sliced(name, _id(w, name), steps, own, name in carried)
    end
end

# The step that replaces a slice of an array the passes write at indices of
# their own, and whether some passes may skip it. What all passes give is
# written after the map, so a pass replaces one slice at most, and the array it
# reads is the one before the loop: only the slice it replaced can be read back.
function _replacement(w::Printer, scope::Scope, s::Repeat, a::Sliced)
    refuse(parts...) = _refuse(w, "the passes of the loop over `", s.count,
        "` are independent and JAX runs them as one map, but a pass ", parts...,
        ". Without `independent` the passes run in order")
    haskey(scope.own, a.name) && refuse("replaces a slice of `", a.name, "`, which is one slice of the loop around it")
    steps = [t for (t, _) in a.steps if t isa ReplaceSlice]
    allequal(t.dimension for t in steps) || refuse("replaces slices of `", a.name, "` along two dimensions")
    allequal(t.add for t in steps) || refuse("replaces a slice of `", a.name, "` in one step and adds to one in another")
    first(steps), _after_replacing(refuse, a.name, s.body, NOT_YET, first(steps).add) === PERHAPS
end

# What `block` did to the array `name`: the index of the slice it replaced, or
# one of these.
const NOT_YET, PERHAPS = Symbol("not yet"), Symbol("perhaps")
function _after_replacing(refuse, name::Symbol, block, state::Symbol, adds::Bool)
    for s in block
        if s isa ReplaceSlice && s.array === name
            state === NOT_YET || refuse(s.add ? "adds to" : "replaces", " slices of `", name,
                "` in two steps that do not all use the index of the loop")
            state = s.index
        elseif s isa ReadSlice && s.array === name
            state === NOT_YET || state === s.index && !adds || refuse("reads a slice of `", name,
                adds ? "` after it added to one" : "` after it replaced one, and not the same slice by the same index")
        elseif s isa Union{If,Switch}
            states = _unique(_after_replacing(refuse, name, arm, state, adds) for arm in blocks(s))
            state = length(states) == 1 ? only(states) : PERHAPS
            continue
        else
            for inner in blocks(s)
                _any_of(t -> first(t) isa ReplaceSlice, _touching(inner, name)) && refuse(
                    adds ? "adds to" : "replaces", " a slice of `", name, "` in a loop inside it, and not every step that touches `", name, "` uses the index of the loop")
                _after_replacing(refuse, name, inner, state, adds)
            end
        end
        _symbol_in(state, assigned_in(s)) && (state = PERHAPS)    # the index moved on
    end
    state
end

# Whether a step in `block` reads the number of the pass, other than to take
# or replace the pass's own slice of an array in `own`.
_reads_number(block, index, own) = _any_of(block) do s
    slices = s isa Union{ReadSlice,ReplaceSlice} && s.array in own
    (slices ? s isa ReplaceSlice && s.value === index : index in reads(s)) ||
        _any_of(inner -> _reads_number(inner, index, own), blocks(s))
end

# The axis that slices along `dimension` are mapped over, the last one as -1;
# `nothing` for the numbers in a vector, which have no other.
_mapped_axis(w::Printer, s::Union{ReadSlice,ReplaceSlice}) = (rank = ndims(type_of(w.procedure, s.array));
    rank == 1 ? nothing : s.dimension == rank ? -1 : s.dimension - 1)
# The value of `in_axes` or `out_axes`, `nothing` where JAX's default says it.
function _axes(axes)
    fixed = unique(filter(!isnothing, axes))
    isempty(fixed) || fixed == [0] ? nothing : length(fixed) == 1 ? string(only(fixed)) :
        _packed([string(something(axis, 0)) for axis in axes])
end

# The positions, counted from zero, of the slices that the passes of `s` have
# at the loop's own index: the first one and the one behind the last.
function _pass_positions(w::Printer, s::Repeat, origin::Int)
    count, shift = _id(w, s.count), 1 - origin
    string(s.first - origin, ", ", count, shift == 0 ? "" : shift > 0 ? " + $shift" : " - $(-shift)")
end

# `left = head(arguments...)`, with the arguments on lines of their own where
# one line would be long.
function _emit_call!(out, indent, left, head, arguments)
    list = join(arguments, ", ")
    if length(indent) + length(left) + length(head) + length(list) < 110
        return _emit(out, indent, left, " = ", head, "(", list, ")")
    end
    _emit(out, indent, left, " = ", head, "(")
    length(indent) + length(list) < 105 || (list = join(arguments, ",\n" * indent * TAB))
    _emit(out, indent * TAB, list, ")")
end

function _print_map!(w::Printer, out, indent, scope::Scope, s::Repeat, live, known)
    carried, place, body = joined(s, live), "the loop over `$(s.count)`", s.body
    _sized(w, scope, carried, place)
    count, C = _id(w, s.count), type_of(w.procedure, s.count)
    _check_count!(w, out, indent, scope, s)
    arrays = _sliced(w, scope, s, carried)
    own = Symbol[a.name for a in arrays if a.own]
    replacements = Dict{Symbol,Tuple{ReplaceSlice,Bool}}(
        a.name => _replacement(w, scope, s, a) for a in arrays if a.written && !a.own)

    # The first steps that only take the pass's own slices are the parameters
    # of the mapped function, and the last ones that only replace them its
    # results: `taken` and `given` have the name of the slice by array.
    stop, given = length(body), Dict{Symbol,Symbol}()
    while stop >= 1 && body[stop] isa ReplaceSlice && !body[stop].add &&
            _symbol_in(body[stop].array, own) && !_symbol_haskey(given, body[stop].array)
        given[body[stop].array::Symbol] = body[stop].value
        stop -= 1
    end
    others(a::Sliced) = length(a.steps) - haskey(given, a.name)
    start, taken = 1, Dict{Symbol,Symbol}()
    while start <= stop && body[start] isa ReadSlice && !_any_of(name -> name === body[start].destination, values(taken)) &&
            any(a -> a.own && a.name === body[start].array && others(a) == 1, arrays)
        taken[body[start].array::Symbol] = body[start].destination
        start += 1
    end

    name = _fresh!(w, "each_" * (s.index === nothing ? count : _id(w, s.index)))
    inner = _inside(scope, ())
    parameters, arguments, in_axes = String[], String[], Union{Nothing,Int}[]
    function parameter!(spelled, argument, axis)
        push!(parameters, spelled)
        push!(arguments, argument)
        push!(in_axes, axis)
    end
    numbers = string("jnp.arange(", s.first, ", ", count, " + 1", C === Int ? "" : ", dtype=" * _dtype(w, C), ")")
    s.index !== nothing && _reads_number(body[start:end], s.index, own) && parameter!(_id(w, s.index), numbers, nothing)
    for a in arrays
        if a.own
            if others(a) > haskey(taken, a.name)
                inner.own[a.name] = a.whole
                w.names[a.name] = _fresh!(w, a.whole * "_slice")
            end
            # A slice that is replaced before it is read does not come in.
            step, top = first(a.steps)
            top && step isa ReplaceSlice && !step.add || parameter!(_id(w, get(taken, a.name, a.name)),
                string("_slices(", a.whole, ", ", step.dimension - 1, ", ", _pass_positions(w, s, step.origin), ")"),
                _mapped_axis(w, step))
        elseif a.written
            inner.written[a.name] = (_fresh!(w, a.whole * "_position"), _fresh!(w, a.whole * "_slice"))
        end
    end
    isempty(parameters) && parameter!("_", numbers, nothing)

    # The body, with the steps that became parameters and results numbered as if printed.
    _emit(out, indent, "def ", name, "(", join(parameters, ", "), "):")
    failing = w.failing
    w.numbered += _sum_of(t -> length(sites(t)), body[1:start-1])
    _print!(w, out, indent * TAB, inner, body[start:stop], only(live.inner)[start:stop], only(known.inner)[start:stop])
    w.numbered += _sum_of(t -> length(sites(t)), body[stop+1:end])
    fails = w.failing > failing
    results, stacked, out_axes, after = String[], String[], Union{Nothing,Int}[], String[]
    for a in arrays
        a.written || continue
        slices = _fresh!(w, a.whole * "_slices")
        if a.own
            step = first(first(a.steps))
            _sized(w, inner, (get(given, a.name, a.name),), place)
            push!(results, _id(w, get(given, a.name, a.name)))
            push!(after, string("_replace_slices(", a.whole, ", ", step.dimension - 1, ", ",
                _pass_positions(w, s, step.origin), ", ", slices, ")"))
        else
            (step, skipped), positions = replacements[a.name], _fresh!(w, a.whole * "_positions")
            append!(results, inner.written[a.name])
            push!(stacked, positions)
            push!(out_axes, nothing)
            push!(after, string(step.add ? "_add_to_slice(" : skipped ? "_replace_some_slices(" : "_replace_slice(", a.whole, ", ", step.dimension - 1, ", ", positions, ", ", slices, ")"))
        end
        push!(stacked, slices)
        push!(out_axes, _mapped_axis(w, step))
    end
    _emit(out, indent * TAB, "return ", _listed(results))
    _each(a -> (w.names[a.name] = a.whole), arrays)

    # A check inside the map has to be a value of its pass before JAX maps the
    # body: `checkify` around the map would also report the arm of a branch
    # that the pass does not take.
    into, from = _axes(in_axes), _axes(out_axes)
    left = isempty(stacked) ? "_" : _listed(stacked)
    # The error value of a map inside this one belongs to a pass of this one.
    returned = w.returns_error && !scope.traced
    checked = fails || returned
    if checked
        error = _fresh!(w, "error")
        left = string(error, ", ", isempty(stacked) ? "_" : _packed(stacked))
        from === nothing || (from = "(0, " * from * ")")
    end
    head = string("jax.vmap(", checked ? "checkify.checkify($name)" : name, into === nothing ? "" : ", in_axes=" * into,
        from === nothing ? "" : ", out_axes=" * from, ")")
    _emit_call!(out, indent, left, head, arguments)
    if returned
        w.error = error
    elseif fails
        _emit(out, indent, "_check_passes(", error, ")")
    end
    for (a, value) in _zip(filter(a -> a.written, arrays), after)
        _emit(out, indent, a.whole, " = ", value)
    end
    _written!(scope, carried)
end
