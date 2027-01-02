# What a view reads after a write to its parent.
#
# Julia's `view(v, I)` reads its parent in place, so it sees every later write
# to it. `view(v, a:b)` and a column `view(A, :, j)` are contiguous, and both
# runtimes hold them as a pointer into the parent's storage: they see those
# writes as Julia does. `view(v, I)` at integer positions has no contiguous
# storage. The translation copies its entries (`_cpp_gather`), which is the
# same value until the parent or the positions are written. So the emitter
# records each copy and the storage it was read from, and a read after such a
# write takes the view again, from the parent as it is then. Where that cannot
# be done, such as a copy that a tuple or an outer local keeps, the read is
# refused. A program that never writes the parent keeps one copy.
#
# The exception runtime's arrays are `std::vector`s, whose storage ends with
# their C++ scope, or where their name is assigned another array. Julia's view
# keeps its parent alive. There a view whose parent ends with a body is copied
# as it leaves the body, where no later write can reach the parent. Where the
# block that declares the parent assigns its name another array, the first one
# moves to a local of its own (`_cpp_keep_parent!`); where a loop or an arm does,
# a view read after that is refused. The portable runtime keeps every array
# until the call ends.
#
# All of this follows C++ names. Each local that the emitter declares records,
# as it is declared, what the code that initializes it holds (`_CppHeld`): the
# arrays it may share storage with and the views it may be. Recording it then,
# not looking it up when the local is read, keeps it right where a name in that
# code is assigned another value later. What is recorded may name an array that
# the value does not share, never leave out one that it does.
#
# A new list (`[view(w, I), x]`, a comprehension, a gather of one) has storage of
# its own, but its elements are the arrays and views it was made of, and a copied
# view among them misses a write as a local's does. The list records what its
# elements hold as it is made (`_cpp_note_elements!`), and a read of it after such
# a write is refused: its elements are not taken again one by one. Its length and
# axes stay what they were, so reading those is not.

# A view the emitted code took: whether it holds a copy of its entries, the
# arrays it reads, the parent and index to take it again from, or `nothing`,
# and whether it still reads as Julia's does.
mutable struct _CppTakenView
    order::Int
    copied::Bool
    roots::Set{String}
    source::Any
    current::Bool
    _CppTakenView(order, copied, roots, source, current) =
        new(_field(Int, order), _field(Bool, copied), _field(Set{String}, roots), source, _field(Bool, current))
end
# What a value may hold: the arrays whose storage it may share, the views it may
# be or be read from, the C++ names that a read of it goes through, and the
# recorded view that it is and nothing else, or `nothing`. Never changed once
# made, so that two locals may share one.
struct _CppHeld
    storage::Set{String}
    taken::Vector{_CppTakenView}
    names::Set{String}
    view::Union{Nothing,_CppTakenView}
    _CppHeld(storage, taken, names, view) =
        new(_field(Set{String}, storage), _field(Vector{_CppTakenView}, taken), _field(Set{String}, names),
            _field(Union{Nothing,_CppTakenView}, view))
end
_CppHeld(; storage = Set{String}(), taken = _CppTakenView[], names = Set{String}(), view = nothing) =
    _CppHeld(storage, taken, names, view)
# What one of `helds` holds, not known which.
function _cpp_either_held(helds)
    length(helds) == 1 && return only(helds)
    isempty(helds) && return _CppHeld()
    view = all(h -> h.view === first(helds).view, helds) ? first(helds).view : nothing
    _CppHeld(union((h.storage for h in helds)...), union((h.taken for h in helds)...),
             union((h.names for h in helds)...), view)
end
_cpp_named(held, names; view = held.view) = _CppHeld(held.storage, held.taken, names, view)

# A C++ local: its name, its place in the order of declarations, the lines of the block
# that declares it (`nothing` where no one block assigns it), the name of an
# array of its own, whether its C++ type is the exception runtime's
# `rk_cpp::view`, whether it is an input under another name, and what it holds.
# `latest` is the block that assigned it last, where that is not the one that
# declares it, with what it holds there.
mutable struct _CppBinding
    name::String
    order::Int
    block::Any
    own::String
    points::Bool
    port::Bool
    held::_CppHeld
    latest::Union{Nothing,Tuple{Any,_CppHeld}}
end
# Storage that a C++ function of its own receives: the parameter that holds it,
# its type, and whether only this call holds it (`_cpp_holds_alone`).
struct _CppParameter
    name::String
    T::Any
    sole::Bool
end
# An exact Julia array identity, where known. Unlike _CppHeld.storage,
# this does not follow a view to its parent or an incidental C++ copy.
# Different parameters may denote the same array. A fresh array, including
# an empty one, is distinct from every parameter and every other allocation.
struct _CppArrayOrigin
    name::String
    fresh::Bool
end
mutable struct _CppViews
    count::Int
    bindings::Dict{String,_CppBinding}
    origins::Dict{String,_CppArrayOrigin}
    # The place in the order of declarations of the local that holds an array.
    made::Dict{String,Int}
    # What the value of an expression holds, where its text does not say it.
    known::Dict{String,_CppHeld}
    # What the elements of a new list of arrays hold, or the fields of a new
    # tuple, by its code.
    elements::Dict{String,_CppHeld}
    # The exception runtime's codes whose C++ type is `rk_cpp::view`.
    pointers::Set{String}
    # The storage a C++ function of its own receives, by its name in a
    # `_CppHeld`, and the parameters whose storage it writes.
    parameters::Dict{String,_CppParameter}
    written::Set{String}
    # The views that read an array, those whose source a local's name leads to,
    # and the C++ references that go through a local's name.
    roots::Dict{String,Vector{_CppTakenView}}
    through::Dict{String,Vector{_CppTakenView}}
    references::Dict{String,Vector{_CppBinding}}
    # By a value's code, the block that last took its view again, and the
    # local there that holds it.
    again::Dict{String,Tuple{Any,_CppValue}}
    # In order: the views read, with the names each read went through; those that
    # a write passed; those that can be taken again no longer, with what they
    # were taken from; the locals that a block other than their own assigned,
    # with what they and their last such block held before; and the arrays written.
    reads::Vector{Tuple{_CppTakenView,Set{String}}}
    lost::Vector{_CppTakenView}
    cut::Vector{Tuple{_CppTakenView,Any}}
    assigned::Vector{Tuple{_CppBinding,_CppHeld,Any}}
    writes::Vector{String}
    # The copies of an expression's operands (`_cpp_keep!`), which are no views.
    kept::Vector{_CppTakenView}
    # What each C++ reference of the exception runtime refers to (`cpp_aliases.jl`).
    objects::Dict{String,Union{Nothing,String}}
end
_CppViews() = _CppViews(0, Dict{String,_CppBinding}(), Dict{String,_CppArrayOrigin}(),
    Dict{String,Int}(), Dict{String,_CppHeld}(), Dict{String,_CppHeld}(), Set{String}(),
    Dict{String,_CppParameter}(), Set{String}(), Dict{String,Vector{_CppTakenView}}(),
    Dict{String,Vector{_CppTakenView}}(),
    Dict{String,Vector{_CppBinding}}(), Dict{String,Tuple{Any,_CppValue}}(),
    Tuple{_CppTakenView,Set{String}}[], _CppTakenView[], Tuple{_CppTakenView,Any}[],
    Tuple{_CppBinding,_CppHeld,Any}[], String[], _CppTakenView[], Dict{String,Union{Nothing,String}}())

_cpp_holds_array(T) = _cpp_has_array(T) && !_cpp_lazy_range(T)
_cpp_borrows(v::_CppValue) = v.T isa Type && v.owned !== true && _cpp_holds_array(v.T)
# Whether a value of type `T` is a record or an array that holds arrays, and whether
# `v` is such an array of the call's own.
_cpp_nests_arrays(T) = T isa Type && _cpp_holds_array(T) && !(T <: AbstractArray && !_cpp_has_array(eltype(T)))
_cpp_lists_arrays(v::_CppValue) = v.owned === true && v.T isa Type && v.T <: AbstractArray && _cpp_nests_arrays(v.T)
_cpp_may_hold_views(v) = v isa _CppValue && (_cpp_borrows(v) || _cpp_lists_arrays(v))
_cpp_is_new_array(ctx, code) = code in ctx.ownership.fresh || code in ctx.ownership.built
_cpp_array_origin(ctx, code) = get(ctx.ownership.views.origins, code, nothing)
function _cpp_note_origin!(ctx, name, code)
    origins = ctx.ownership.views.origins
    origin = _cpp_is_new_array(ctx, code) ? _CppArrayOrigin(name, true) : _cpp_array_origin(ctx, code)
    origin === nothing ? delete!(origins, name) : (origins[name] = origin)
    nothing
end

# Records the local `name`, which holds one of `codes`, or an array of its own
# where there are none.
function _cpp_note_binding!(ctx, name, reference, codes; block = ctx.lines)
    views = ctx.ownership.views
    if block !== nothing && length(codes) == 1
        _cpp_note_origin!(ctx, name, only(codes))
    else
        delete!(views.origins, name)
    end
    delete!(views.known, name)
    _cpp_note_object!(ctx, name, reference, codes, block)
    order = views.made[name] = views.count += 1
    points = !isempty(codes) && _cpp_points(ctx, first(codes))
    port = block !== nothing && length(codes) == 1 && _cpp_is_port(ctx, only(codes))
    held = isempty(codes) ? _CppHeld(storage = Set([name]), names = Set([name])) :
        _cpp_either_held([_cpp_local_held(ctx, name, name, reference, code) for code in codes])
    # An element a loop binds is not the sequence it is read from.
    block === nothing && (held = _cpp_named(held, held.names; view = nothing))
    binding = views.bindings[name] = _CppBinding(name, order, block, name, points, port, held, nothing)
    for other in held.names
        other == name || push!(get!(() -> _CppBinding[], views.references, other), binding)
    end
    nothing
end
# Whether `code` allocates an array, `rk_cpp::filled<double>(rk_cpp::length(x), 0)`:
# it shares no storage with the arrays that its extents are read from.
_cpp_allocates(code) = startswith(code, "rk_cpp::filled") || startswith(code, "rk_cpp::uninitialized<")
# What the local `name` holds once it is initialized with, or assigned, `code`.
# `own` names an array of its own there.
function _cpp_local_held(ctx, name, own, reference, code)
    if _cpp_is_new_array(ctx, code) || _cpp_allocates(code)
        held = _cpp_element_held(ctx, code)
        return _CppHeld(; storage = union(Set([own]), held.storage), held.taken, names = Set([name]))
    end
    held = _cpp_trace(ctx, code)
    storage = if _cpp_is_portable(ctx)
        isempty(held.storage) ? Set([own]) : held.storage
    elseif _cpp_points(ctx, code) ||
           reference && (haskey(ctx.ownership.views.bindings, code) || startswith(code, "std::get<") ||
                         haskey(ctx.ownership.views.objects, code))
        held.storage
    else
        # A `std::vector` of its own, unless it is a reference to another.
        reference && !_cpp_computes_array(code) ? union(Set([own]), held.storage) : Set([own])
    end
    _CppHeld(storage, held.taken, reference ? union(Set([name]), held.names) : Set([name]), held.view)
end
# Records the parameter `name` of a C++ function of its own. `sole` tells whether
# only this call holds its storage. `fields` are the positions of the fields of
# a record that each hold storage no other name does.
function _cpp_note_parameter!(ctx, name, T; sole = false, fields = ())
    _cpp_holds_array(T) || return nothing
    views = ctx.ownership.views
    views.parameters[name] = _CppParameter(name, T, sole)
    _cpp_note_binding!(ctx, name, true, String[])
    T <: Array && (views.origins[name] = _CppArrayOrigin(name, false))
    isempty(fields) && return nothing
    storage, names = Set([name]), Set([name])
    for (i, F) in enumerate(_cpp_record_types(T))
        _cpp_holds_array(F) || continue
        code = _cpp_field_code(name, i)
        own = i in fields ? code : name
        views.known[code] = _CppHeld(; storage = Set([own]), names)
        own == code || continue
        views.parameters[code] = _CppParameter(name, F, true)
        views.made[code] = views.made[name]
        push!(storage, code)
    end
    views.bindings[name].held = _CppHeld(; storage, names)
    nothing
end
# Records `auto x = code;`, its `const` and reference forms, the element that a
# `for (auto& x : code) {` binds, and a declared `rk_cpp::array<T> x{…};`.
function _cpp_note_line!(ctx, line)
    s = lstrip(line)
    startswith(s, "const ") && (s = SubString(s, 7))
    if startswith(s, "auto") && endswith(s, ";")
        at = findfirst(" = ", s)
        at === nothing && return nothing
        head = split(SubString(s, 1, prevind(s, first(at))), ' ')
        length(head) >= 2 && _cpp_note_binding!(ctx, String(head[2]), endswith(head[1], "&"),
            String[SubString(s, nextind(s, last(at)), prevind(s, lastindex(s)))])
    elseif startswith(s, "for (") && endswith(s, ") {")
        at = findfirst(" : ", s)
        at === nothing && return nothing
        name = last(split(SubString(s, 1, prevind(s, first(at))), ' '))
        _cpp_note_binding!(ctx, String(name), true,
            String[SubString(s, nextind(s, last(at)), prevind(s, lastindex(s), 3))]; block = nothing)
    elseif startswith(s, "rk_cpp::array<")
        declared = match(r"^rk_cpp::array<[^>]*> (\w+)\{", s)
        declared === nothing || _cpp_note_binding!(ctx, String(declared[1]), false, String[])
    end
    nothing
end
# An array of its own that the exception runtime's local `name` holds. A name
# that shares another's array is a reference to it (`cpp_aliases.jl`).
function _cpp_note_own!(ctx, name, value)
    !_cpp_is_portable(ctx) && value.owned === true && _cpp_holds_array(value.T) || return nothing
    binding = get(ctx.ownership.views.bindings, name, nothing)
    binding === nothing || (binding.held = _CppHeld(storage = Set([binding.own]), names = Set([name])))
    nothing
end
# A local that the arms of a conditional assign first. No one block declares it:
# after the conditional it may hold what any arm gave it.
function _cpp_note_arm!(ctx, name, value)
    views = ctx.ownership.views
    before = get(views.bindings, name, nothing)
    _cpp_note_binding!(ctx, name, false, String[value.code])
    delete!(views.origins, name)
    _cpp_note_own!(ctx, name, value)
    binding = views.bindings[name]
    binding.block, binding.latest = nothing, (ctx.lines, binding.held)
    before === nothing && return nothing
    binding.order = views.made[name] = before.order
    binding.held = _cpp_either_held([before.held, binding.held])
    nothing
end
function _cpp_note_arms!(ctx, name, values, value)
    views = ctx.ownership.views
    delete!(views.origins, name)
    held = _cpp_either_held(_CppHeld[_cpp_trace(ctx, v.code) for v in values])
    haskey(views.bindings, name) || _cpp_note_binding!(ctx, name, false, String[]; block = nothing)
    binding = views.bindings[name]
    binding.held = _cpp_named(_cpp_either_held([binding.held, held]), Set([name]); view = nothing)
    binding.latest = nothing
    _cpp_note_own!(ctx, name, value)
end

# Whether `code` is a `rk_cpp::view` of the exception runtime. A C++ name keeps
# its type, whatever it is assigned.
function _cpp_points(ctx, code)
    views = ctx.ownership.views
    code in views.pointers && return true
    binding = get(views.bindings, code, nothing)
    binding !== nothing && binding.points
end
# Whether `code` names an input, or a local that does.
function _cpp_is_port(ctx, code)
    views = ctx.ownership.views
    binding = get(views.bindings, code, nothing)
    binding === nothing ? code in views.pointers && occursin(r"^\w+$", code) : binding.port
end

const _CPP_STORAGE_NAME = r"\x01n\d+\x02|\brk_[A-Za-z0-9_]+"
# What the value of `code` holds, read here: a local's record, what is known of
# an expression, or else what any name its text mentions holds.
function _cpp_trace(ctx, code)
    views = ctx.ownership.views
    binding = get(views.bindings, code, nothing)
    binding === nothing || return _cpp_held_here(ctx, binding)
    _cpp_is_new_array(ctx, code) && return _cpp_element_held(ctx, code)
    known = get(views.known, code, nothing)
    known === nothing ? _cpp_mentioned(ctx, code) : known
end
_cpp_held_here(ctx, binding) =
    binding.latest !== nothing && binding.latest[1] === ctx.lines ? binding.latest[2] : binding.held
function _cpp_mentioned(ctx, code)
    views = ctx.ownership.views
    helds = _CppHeld[]
    for m in eachmatch(_CPP_STORAGE_NAME, code)
        known = get(views.known, m.match, nothing)
        binding = known === nothing ? get(views.bindings, m.match, nothing) : nothing
        known === nothing && binding === nothing && continue
        push!(helds, known === nothing ? _cpp_held_here(ctx, binding) : known)
    end
    isempty(helds) && return _CppHeld()
    held = _cpp_either_held(helds)
    _cpp_named(held, held.names; view = nothing)
end
# What the elements of the new array `code` hold: nothing where they are numbers.
_cpp_element_held(ctx, code) = get(_CppHeld, ctx.ownership.views.elements, code)
# Records that the elements of the new `list`, or the fields of a new tuple, hold
# what one of `helds` does. An array of numbers holds nothing. The exception runtime
# has no list of arrays, and its tuple holds copies.
function _cpp_note_elements!(ctx, list::_CppValue, helds)
    _cpp_is_portable(ctx) && _cpp_nests_arrays(list.T) && !isempty(helds) || return list
    held = _cpp_either_held(helds)
    isempty(held.storage) && isempty(held.taken) ||
        (ctx.ownership.views.elements[list.code] = _cpp_named(held, held.names; view = nothing))
    list
end
# What `value` holds as an element of a new list, converted to `T` where the list
# is typed: Julia's conversion of a view to an `Array` copies its entries, as the
# translation of `view(v, I)` did.
function _cpp_as_element(ctx, value, T)
    held = _cpp_trace(ctx, value.code)
    T !== nothing && T <: Array && held.view !== nothing && held.view.copied ? _CppHeld() : held
end
# The arrays whose writes a view of `codes` sees: those they share storage with,
# and those that the views they are read.
function _cpp_view_roots(ctx, codes...)
    roots = Set{String}()
    for code in codes
        held = _cpp_trace(ctx, code)
        union!(roots, held.storage, (view.roots for view in held.taken)...)
    end
    roots
end

# Records the view that each of `codes` names, read from the arrays `roots`.
# One of an array that nothing here can write, an input, needs no record.
# `among`, what the value may hold where it may not be the view.
function _cpp_took_view!(ctx, codes, roots; copied, source = nothing, among = nothing)
    isempty(roots) && return nothing
    views = ctx.ownership.views
    view = _CppTakenView(views.count += 1, copied, roots, source, true)
    held = if among !== nothing
        _CppHeld(among.storage, _CppTakenView[among.taken; view], among.names, nothing)
    elseif copied
        _CppHeld(; taken = [view], view)
    else
        parent = _cpp_mentioned(ctx, first(codes))
        _CppHeld(parent.storage, _CppTakenView[parent.taken; view], parent.names, view)
    end
    _each(code -> views.known[code] = held, codes)
    _cpp_note_roots!(ctx, view)
    source === nothing || for x in source, name in _cpp_trace(ctx, x.code).names
        push!(get!(() -> _CppTakenView[], views.through, name), view)
    end
    nothing
end
function _cpp_note_roots!(ctx, view)
    # The portable runtime's pointer into an array is never lost.
    view.copied || !_cpp_is_portable(ctx) || return nothing
    for root in view.roots
        push!(get!(() -> _CppTakenView[], ctx.ownership.views.roots, root), view)
    end
end
function _cpp_lose!(views, view)
    view.current || return nothing
    view.current = false
    push!(views.lost, view)
    nothing
end

function _cpp_cut!(views, view)
    view.source === nothing && return nothing
    push!(views.cut, (view, view.source))
    view.source = nothing
end

# A write into the array `code`: the copies read from its storage are no longer
# what Julia's views are. Two arrays that a C++ function receives may be one
# array, or one a view of the other, in its caller, but not one that only the
# call holds.
function _cpp_wrote!(ctx, code)
    views = ctx.ownership.views
    storage = _cpp_trace(ctx, code).storage
    append!(views.writes, storage)
    isempty(views.roots) && isempty(views.parameters) && return nothing
    storage = copy(storage)
    for name in collect(storage)
        written = get(views.parameters, name, nothing)
        written === nothing && continue
        push!(views.written, written.name)
        written.sole && continue
        for (other, p) in views.parameters
            !p.sole && (_cpp_is_record(written.T) || _cpp_is_record(p.T) || eltype(p.T) == eltype(written.T)) &&
                push!(storage, other)
        end
    end
    for name in storage, view in get(views.roots, name, ())
        view.copied && _cpp_lose!(views, view)
    end
    nothing
end
# The local `name` is assigned another array. A view is taken again through its
# name no longer, and the exception runtime's view of the array it held points to
# storage that has ended, unless that was `kept`.
function _cpp_rebound!(ctx, name, own; kept = false)
    views = ctx.ownership.views
    _each(view -> _cpp_cut!(views, view), get(views.through, name, ()))
    filter!(entry -> !occursin(name, first(entry)), views.again)
    (kept || _cpp_is_portable(ctx)) && return nothing
    for view in get(views.roots, own, ())
        view.copied || _cpp_lose!(views, view)
    end
    nothing
end

# `value` as a read of it finds it now: itself, or where it is a view's copy
# that a write has passed, the view taken again, once in a block until the next
# write. `name` is the source local or port that a refusal names.
_cpp_current(ctx, value, name = nothing) = value
function _cpp_current(ctx, value::_CppValue, name = nothing)
    views = ctx.ownership.views
    isempty(views.roots) && return value
    _cpp_may_hold_views(value) || return value
    _cpp_read_current!(ctx, value.code) && return value
    block, held = get(views.again, value.code, (nothing, value))
    block === ctx.lines && _cpp_read_current!(ctx, held.code) && return held
    again = _cpp_retaken(ctx, value.code)
    if again === nothing
        !_cpp_is_portable(ctx) && _cpp_is_record(value.T) && _cpp_error(ctx,
            name isa Symbol ? "`" * _cpp_authored_name(name) * "`" : "a tuple", " holds an array and is read after a ",
            "write to that array through another name; the exception runtime's tuple holds a copy, which misses the ",
            "write. Read the tuple before the write, write before it is made, hold `copy(x)` in it to keep the old ",
            "entries, or use `runtime = :portable`, whose tuple shares the array")
        _cpp_stale_error(ctx, name, filter(view -> !view.current, _cpp_trace(ctx, value.code).taken))
    end
    local_name = _cpp_name!(ctx, :current_view)
    _cpp_line!(ctx, "auto&& $local_name = $(again.code);")
    held = _CppValue(local_name, value.T, value.owned)
    views.again[value.code] = (ctx.lines, held)
    held
end
# Whether `f` reads only an array's extents, which no write into an array changes,
# and whether `f(x)` so reads a local list of arrays.
_cpp_measures(f) = any(g -> g === f, (length, size, axes, eachindex, firstindex, lastindex, isempty, ndims))
function _cpp_measured_list(ctx, f, x)
    x isa Symbol && _cpp_measures(f) || return false
    value = get(ctx.locals, x, nothing)
    value isa _CppValue && _cpp_lists_arrays(value)
end
# Whether `code` reads no view that a write has passed; then it is read.
function _cpp_read_current!(ctx, code)
    held = _cpp_trace(ctx, code)
    all(view -> view.current, held.taken) || return false
    append!(ctx.ownership.views.reads, ((view, held.names) for view in held.taken))
    true
end
# The recorded view that `code` is and no other value, or `nothing`.
_cpp_one_view(ctx, code) = _cpp_trace(ctx, code).view
function _cpp_retaken(ctx, code)
    source = _cpp_view_source(ctx, code)
    source === nothing ? nothing : _cpp_view(ctx, source)
end
# The parent and index to take the view `code` again from, or `nothing`.
function _cpp_view_source(ctx, code)
    view = _cpp_one_view(ctx, code)
    (view === nothing || view.source === nothing) && return nothing
    push!(ctx.ownership.views.reads, (view, _cpp_trace(ctx, code).names))
    Any[_cpp_current(ctx, x) for x in view.source]
end
# `w[i]` of a view at integer positions whose parent was written: the parent's
# entry at position `i`, so a loop that writes the parent between two reads
# does not copy every entry for each. `nothing` for any other array.
function _cpp_current_entry(ctx, head, index)
    views = ctx.ownership.views
    isempty(views.lost) && return nothing
    value = head isa Symbol ? get(ctx.locals, head, nothing) : head
    value isa _CppValue && value.T <: AbstractVector && _cpp_borrows(value) || return nothing
    view = _cpp_one_view(ctx, value.code)
    view !== nothing && !view.current && view.copied && view.source !== nothing || return nothing
    source = _cpp_view_source(ctx, value.code)
    _cpp_is_gather_index(source[2]) || return nothing
    child = _cpp_subcontext(ctx)
    child.locals[:begin] = _cpp_literal(ctx, Int64(1))
    child.locals[:end] = _CppValue("rk_cpp::length(" * source[2].code * ")", Int64)
    i = _cpp_expr(child, index)
    append!(ctx.lines, child.lines)
    i isa _CppValue && i.T <: Integer && i.T !== Bool ||
        return _cpp_call(ctx, getindex, Any[_cpp_current(ctx, value, head), i])
    _cpp_call(ctx, getindex, Any[source[1], _cpp_call(ctx, getindex, Any[source[2], i])])
end
function _cpp_stale_error(ctx, name, views)
    any(in(ctx.ownership.views.kept), views) && _cpp_kept_error(ctx)
    shown = name isa Symbol ? "`" * _cpp_authored_name(name) * "`" : "a view"
    any(view -> view.copied, views) && _cpp_error(ctx, shown, " is a view, or holds one, read after a write to ",
        "its parent or its positions; this translation holds a copy of its entries here, which misses the write. ",
        "Read it before the write, take the view again after it, or copy it (`copy(view(…))`) to keep the old entries")
    _cpp_error(ctx, shown, " is read after a loop or an arm assigned the name of its parent another array; Julia's ",
        "view keeps the old array, which the exception runtime has freed. Copy the view (`copy(view(…))`), give ",
        "the new array another name, or use `runtime = :portable`, which keeps it")
end

# A loop's body runs any number of times, and each run starts with what held
# before the loop or with what an earlier run left. So what one run leaves is
# found by lowering the body, and the body is then lowered again, starting from
# that too, until nothing new is found. A loop nest settles in passes of its
# outermost loop, as its locals' ownership does (`_cpp_loop!`): each loop is
# lowered once in a pass, starting from what its earlier passes found.

# Arrays that a loop's body finds: those from outside the loop, by a key that
# names them in every pass, and whether there are any that a run makes.
struct _CppLoopArrays
    outside::Set{Any}
    inside::Bool
end
# What a run leaves in a local from outside the loop: the arrays it may share
# storage with, and the views it may be (whether each is a copy, whether it is
# current, and the arrays it reads).
struct _CppLoopHeld
    storage::_CppLoopArrays
    taken::Vector{Tuple{Bool,Bool,_CppLoopArrays}}
end
# What a loop's lowerings found: the locals from outside whose view a run reads
# and loses, those whose view it can then take again no longer, and what it
# leaves in those that it assigns. `made` names the arrays of earlier runs.
struct _CppLoopViews
    lost::Set{Any}
    cut::Set{Any}
    left::Dict{Any,_CppLoopHeld}
    made::String
end
_CppLoopViews() = _CppLoopViews(Set{Any}(), Set{Any}(), Dict{Any,_CppLoopHeld}(), string(gensym(:run)))

_cpp_covers(old::_CppLoopArrays, new::_CppLoopArrays) = new.outside ⊆ old.outside && (old.inside || !new.inside)
_cpp_covers(old::_CppLoopHeld, new::_CppLoopHeld) = _cpp_covers(old.storage, new.storage) &&
    all(x -> any(y -> x[1] == y[1] && x[2] == y[2] && _cpp_covers(y[3], x[3]), old.taken), new.taken)

_cpp_views_mark(ctx) = (views = ctx.ownership.views;
    (reads = length(views.reads), lost = length(views.lost), cut = length(views.cut),
     assigned = length(views.assigned), writes = length(views.writes), order = views.count))
# Lowers a loop's body once, starting from what its earlier lowerings `found`,
# and adds what this one finds. Returns the lowered body and whether anything was
# new. `block` gives the body's lines, `leaves` tells whether a run can end in
# the middle, and `stable` whether the C++ names from outside the loop stay in
# the next lowering, which names the rest by the source's locals.
function _cpp_lower_run(lower, ctx, found, stable, block, leaves)
    views = ctx.ownership.views
    entry = _cpp_views_mark(ctx)
    for key in found.lost, view in _cpp_key_views(ctx, key)
        _cpp_lose!(views, view)
    end
    for key in found.cut, view in _cpp_key_views(ctx, key)
        _cpp_cut!(views, view)
    end
    for (key, left) in found.left
        binding = _cpp_key_binding(ctx, key)
        binding === nothing && continue
        here = _cpp_entry_held(ctx, _cpp_held_here(ctx, binding), entry)
        push!(views.assigned, (binding, binding.held, binding.latest))
        binding.held = _cpp_either_held([here, _cpp_left_held(ctx, left, found.made, binding.name)])
        binding.latest = nothing
    end
    lowered = lower()
    isempty(views.roots) && return lowered, false
    new = false
    # The locals from outside that the body assigns, with what each held where the
    # loop is and in any block, and what a run leaves in it.
    before = Dict{_CppBinding,Tuple{_CppHeld,_CppHeld}}()
    for (binding, held, latest) in @view views.assigned[entry.assigned+1:end]
        binding.order <= entry.order || continue
        here = latest !== nothing && latest[1] === ctx.lines ? latest[2] : held
        get!(() -> (_cpp_entry_held(ctx, here, entry), held), before, binding)
    end
    left = Dict{_CppBinding,_CppHeld}(binding => !leaves && binding.latest !== nothing &&
        binding.latest[1] === block(lowered) ? binding.latest[2] : binding.held for binding in keys(before))
    # A view from outside that a run reads, through a local it does not assign,
    # and writes past: the next run takes it again, or finds that it cannot.
    lost = Set{_CppTakenView}(@view views.lost[entry.lost+1:end])
    cut = Set{_CppTakenView}(view for (view, _) in @view(views.cut[entry.cut+1:end]) if !view.current)
    for (view, names) in @view views.reads[entry.reads+1:end]
        view.order <= entry.order && (view in lost || view in cut) || continue
        holders = [views.bindings[name] for name in names if haskey(views.bindings, name)]
        filter!(b -> b.order <= entry.order && !haskey(before, b) && view in _cpp_held_here(ctx, b).taken, holders)
        isempty(holders) && continue
        found_keys = filter!(!isnothing, Any[_cpp_loop_key(ctx, b, stable) for b in holders])
        isempty(found_keys) && return lowered, nothing
        for (gone, keys) in ((lost, found.lost), (cut, found.cut))
            view in gone && !(first(found_keys) in keys) && (push!(keys, first(found_keys)); new = true)
        end
    end
    if !isempty(before)
        reach = stable ? nothing : _cpp_reach(ctx, before)
        for (binding, (here, _)) in before
            key = _cpp_loop_key(ctx, binding, stable)
            key === nothing && return lowered, nothing
            after = _cpp_loop_held(ctx, left[binding], entry.order, reach)
            old = get(found.left, key, nothing)
            if old === nothing
                here.view === nothing && _cpp_covers(_cpp_loop_held(ctx, here, entry.order, reach), after) && continue
                found.left[key] = after
            else
                _cpp_covers(old, after) && continue
                found.left[key] = _CppLoopHeld(_CppLoopArrays(union(old.storage.outside, after.storage.outside),
                    old.storage.inside || after.storage.inside), union(old.taken, after.taken))
            end
            new = true
        end
    end
    # After the loop: what held before it, or what its last run left.
    for (binding, (here, anywhere)) in before
        after = _cpp_either_held([here, left[binding]])
        declared = binding.block === ctx.lines
        binding.latest = declared ? nothing : (ctx.lines, after)
        binding.held = declared ? after : _cpp_either_held([anywhere, after])
    end
    lowered, new
end
# Undoes what lowering a body since `entry` recorded, before it is lowered again.
function _cpp_restore_views!(ctx, entry)
    views = ctx.ownership.views
    _each(view -> view.current = true, @view views.lost[entry.lost+1:end])
    for (view, source) in Iterators.reverse(@view views.cut[entry.cut+1:end])
        view.source = source
    end
    for (binding, held, latest) in Iterators.reverse(@view views.assigned[entry.assigned+1:end])
        binding.held, binding.latest = held, latest
    end
    for log in (:reads, :lost, :cut, :assigned, :writes)
        _runtime_call(resize!, getfield(views, log), getfield(entry, log))
    end
    # Those of a discarded lowering name locals that no line declares.
    filter!(entry_ -> get(views.made, last(last(entry_)).code, 0) <= entry.order, views.again)
    nothing
end
# `held`, what a local held before a loop, where no run has assigned it: no run
# has then written past its views either. One that the body loses since `entry`
# is a view of its own there, which is as it was.
function _cpp_entry_held(ctx, held, entry)
    views = ctx.ownership.views
    lost = @view views.lost[entry.lost+1:end]
    any(view -> !view.current && view in lost, held.taken) || return held
    taken = _CppTakenView[!view.current && view in lost ?
        _cpp_same_view(ctx, view.copied, view.roots, true) : view for view in held.taken]
    _CppHeld(held.storage, taken, held.names, nothing)
end
function _cpp_same_view(ctx, copied, roots, current)
    view = _CppTakenView(ctx.ownership.views.count += 1, copied, roots, nothing, current)
    _cpp_note_roots!(ctx, view)
    view
end

# The key of a local from outside a loop: its C++ name, or where that changes
# from one lowering to the next, the source's name for it, or `nothing`.
function _cpp_loop_key(ctx, binding, stable)
    stable && return binding.name
    names = Symbol[name for (name, value) in ctx.locals
                   if value isa _CppValue && value.code == binding.name && _cpp_lasting_name(name)]
    isempty(names) ? nothing : minimum(names)
end
_cpp_lasting_name(name) = !startswith(string(name), "##cpp_argument")
_cpp_key_binding(ctx, key::String) = get(ctx.ownership.views.bindings, key, nothing)
function _cpp_key_binding(ctx, key::Symbol)
    value = get(ctx.locals, key, nothing)
    value isa _CppValue ? _cpp_key_binding(ctx, value.code) : nothing
end
function _cpp_key_views(ctx, key)
    binding = _cpp_key_binding(ctx, key)
    binding === nothing ? _CppTakenView[] : _cpp_held_here(ctx, binding).taken
end
# The source's locals through which a loop's body reaches each array from
# outside, as they are before the loop. No other array can be written there.
function _cpp_reach(ctx, before)
    views = ctx.ownership.views
    reach = Dict{String,Vector{Symbol}}()
    for (name, value) in ctx.locals
        value isa _CppValue && value.T isa Type && _cpp_holds_array(value.T) && _cpp_lasting_name(name) || continue
        binding = get(views.bindings, value.code, nothing)
        held = haskey(before, binding) ? first(before[binding]) : _cpp_trace(ctx, value.code)
        _each(array -> push!(get!(() -> Symbol[], reach, array), name), held.storage)
    end
    reach
end
function _cpp_loop_held(ctx, held::_CppHeld, order, reach)
    made = ctx.ownership.views.made
    function arrays(names)
        outside = Set{Any}()
        for name in names
            get(made, name, 0) <= order || continue
            reach === nothing ? push!(outside, name) : union!(outside, get(reach, name, ()))
        end
        _CppLoopArrays(outside, any(name -> get(made, name, 0) > order, names))
    end
    storage, taken = arrays(held.storage), Tuple{Bool,Bool,_CppLoopArrays}[]
    for view in held.taken
        (view.copied || !_cpp_is_portable(ctx)) &&
            push!(taken, (view.copied, view.current, arrays(view.roots)))
    end
    _CppLoopHeld(storage, unique(taken))
end
# `left` as a record of the pass that starts from it.
function _cpp_left_held(ctx, left, run, name)
    views = ctx.ownership.views
    views.made[run] = typemax(Int)
    function arrays(x)
        names = Set{String}()
        x.inside && push!(names, run)
        for key in x.outside
            key isa String ? push!(names, key) : haskey(ctx.locals, key) &&
                union!(names, _cpp_trace(ctx, ctx.locals[key].code).storage)
        end
        names
    end
    _CppHeld(arrays(left.storage), _CppTakenView[_cpp_same_view(ctx, copied, arrays(roots), current)
                                                 for (copied, current, roots) in left.taken], Set([name]), nothing)
end

# The same for a body that is lowered once (a comprehension's element, a
# dotted call's cell), over the entries of `sequences`: a run that leaves
# anything for the next is refused.
function _cpp_repeated_once(lower, ctx, sequences = ())
    mark = _cpp_views_mark(ctx)
    lowered, new = _cpp_lower_run(lower, ctx, _CppLoopViews(), true, _ -> nothing, true)
    lost = @view ctx.ownership.views.lost[mark.lost+1:end]
    new === false || _cpp_repeated_error(ctx, isempty(lost) ? ctx.ownership.views.reads : lost)
    _each(sequence -> _cpp_check_iterated(ctx, sequence, mark), sequences)
    _cpp_check_run_views(ctx, lowered isa Tuple ? last(lowered) : lowered, mark)
    lowered
end
# A run's `value` may be kept past it, in a list or as a scan's carry. A view in
# it of an array from outside the body misses what the next run writes there.
function _cpp_check_run_views(ctx, value, mark)
    views = ctx.ownership.views
    length(views.writes) > mark.writes && value isa _CppValue && value.T isa Type && _cpp_holds_array(value.T) ||
        return nothing
    written = Set{String}(name for name in @view(views.writes[mark.writes+1:end]) if get(views.made, name, 0) <= mark.order)
    missed = filter(view -> view.copied && !isdisjoint(view.roots, written), _cpp_trace(ctx, value.code).taken)
    isempty(missed) || _cpp_repeated_error(ctx, missed)
    nothing
end
# The body of a generator sum or a comprehension, which `lower` lowers into
# subcontexts of `head`. As in a loop (`_cpp_loop!`), a local of the function
# around it that a step may leave holding an input is borrowed at the head of every
# step and after the last one, so no statement writes what an earlier step may have
# made an input. The body is lowered again from there, until no more locals are.
function _cpp_generator_body!(lower, ctx, head, sequences)
    entered = length(ctx.ownership.changes)
    while true
        mark, entry = length(ctx.ownership.changes), _cpp_views_mark(ctx)
        lowered = _cpp_repeated_once(lower, ctx, sequences)
        if !_cpp_settle_owned!(head, mark)
            _cpp_settle_owned!(ctx, entered)
            return lowered
        end
        _cpp_restore_views!(ctx, entry)
    end
end
_cpp_repeated_error(ctx, views) = _cpp_is_portable(ctx) || any(view -> view isa _CppTakenView && view.copied, views) ?
    _cpp_error(ctx, "a loop reads a view and writes its parent or its positions, and this translation holds a copy ",
        "of that view's entries, which misses the write; take the view where the loop reads it, or copy it ",
        "(`copy(view(…))`) to keep the old entries") :
    _cpp_error(ctx, "a loop reads a view and assigns its parent's name another array; Julia's view keeps the old ",
        "array, which the exception runtime has freed. Take the view where the loop reads it, or use ",
        "`runtime = :portable`, which keeps it")
# A loop over a view reads its entries as it goes.
function _cpp_check_iterated(ctx, iterable, mark)
    length(ctx.ownership.views.lost) == mark.lost && return nothing
    _cpp_may_hold_views(iterable) || return nothing
    lost = filter(view -> !view.current, _cpp_trace(ctx, iterable.code).taken)
    isempty(lost) || _cpp_repeated_error(ctx, lost)
    nothing
end

# The array `x` under a C++ name of its own, which a loop with this `body` reads
# until it ends. Julia's loop keeps the array it started with where the body
# assigns the array's name another one. So does the portable runtime. The
# exception runtime frees the first array there, so the loop then reads a copy,
# and `copied` gets the record that a write into `x` marks.
function _cpp_loop_array!(ctx, x, body, copied; name = _cpp_name!(ctx, :enumerated), reference = false)
    if _cpp_loses_array(ctx, x, body)
        push!(copied, _cpp_same_view(ctx, true, _cpp_view_roots(ctx, x.code), true))
        _cpp_line!(ctx, "const auto $name = rk_cpp::copy($(x.code));")
    else
        reference |= !(_cpp_is_portable(ctx) || _cpp_lazy_range(x.T))
        _cpp_line!(ctx, "const auto$(reference ? "&" : "") $name = $(x.code);")
    end
    _CppValue(name, x.T)
end
# The sequence `x` of a generator or comprehension with this element (and
# condition) `body`, under the C++ name `name`. Julia evaluates it once and runs
# over that value, also for an inner index's later passes, where the body
# assigns its name another one: a range, a number, a view or a portable array
# is then held by value, and the exception runtime's own array as a copy.
function _cpp_generator_sequence!(ctx, x, body, copied, name)
    if _cpp_loses_array(ctx, x, body)
        _cpp_loop_array!(ctx, x, body, copied; name)
    else
        held = (_cpp_is_portable(ctx) || !_cpp_holds_array(x.T) || _cpp_points(ctx, x.code)) &&
            any(name -> name isa Symbol && _cpp_assigns(body, name), keys(ctx.locals))
        _cpp_line!(ctx, "const auto$(held ? "" : "&") $name = $(x.code);")
    end
    _CppValue(name, x.T, x.owned)
end
function _cpp_loses_array(ctx, x, body)
    !_cpp_is_portable(ctx) && _cpp_holds_array(x.T) && !_cpp_points(ctx, x.code) || return false
    roots = _cpp_view_roots(ctx, x.code)
    !isempty(roots) && any(ctx.locals) do (name, value)
        value isa _CppValue && value.T isa Type && _cpp_holds_array(value.T) && _cpp_assigns(body, name) &&
            !isdisjoint(_cpp_trace(ctx, value.code).storage, roots)
    end
end
_cpp_check_loop_copies(ctx, copied) = all(view -> view.current, copied) ? nothing :
    _cpp_error(ctx, "a loop runs over an array, and its body both writes entries of that array and assigns its name ",
        "another array. The exception runtime frees the first array there. Give the new array another name, loop over ",
        "`copy(x)` for the entries before the loop, or use `runtime = :portable`, which keeps the array")

# The closure of a body's `lines` that returns an array of type `T`, one of
# `codes`. `order` is the count of locals before the body.
function _cpp_wrap_array(ctx, lines, T, owned, codes, order)
    _cpp_holds_array(T) || return _cpp_wrap(ctx, lines, T; owned)
    views = ctx.ownership.views
    helds = _CppHeld[_cpp_trace(ctx, code) for code in codes]
    held = _cpp_either_held(helds)
    if !_cpp_is_portable(ctx) && any(code -> _cpp_points(ctx, code), codes)
        inner(name) = views.made[name] > order
        if all(code -> _cpp_points(ctx, code), codes) && !any(inner, held.storage)
            code = _cpp_wrap(ctx, lines, T; owned)
            push!(views.pointers, code)
            views.known[code] = _cpp_named(held, held.names; view = nothing)
            return code
        end
        # The body returns an array of its own, or a view of one, which ends
        # with it: its value is a copy, taken as it returns.
        roots = _cpp_view_roots(ctx, codes...)
        code = _cpp_wrap(ctx, lines, T; owned, returned = _cpp_type(T))
        _cpp_took_view!(ctx, (code,), filter!(!inner, roots); copied = true)
        return code
    end
    code = _cpp_wrap(ctx, lines, T; owned)
    views.known[code] = _cpp_named(held, held.names; view = nothing)
    code
end
# The exception runtime's conditional of two arrays. Its C++ type is the
# arms', or a `std::vector` where one arm is a view and the other is not.
function _cpp_note_conditional!(ctx, code, left, right)
    _cpp_holds_array(left.T) || return nothing
    views = ctx.ownership.views
    held = _cpp_either_held([_cpp_trace(ctx, left.code), _cpp_trace(ctx, right.code)])
    views.known[code] = _cpp_named(held, held.names; view = nothing)
    _cpp_is_portable(ctx) && return nothing
    points = (_cpp_points(ctx, left.code), _cpp_points(ctx, right.code))
    all(points) && push!(views.pointers, code)
    any(points) && !all(points) &&
        _cpp_took_view!(ctx, (code,), _cpp_view_roots(ctx, left.code, right.code); copied = true)
    nothing
end

# The exception runtime's value for a new local that the body assigns again: a
# view there may have to hold a later array that is none, or a view of one
# that ends before the local does, so the local holds a copy of its entries.
function _cpp_reassigned_view(ctx, name, value)
    !_cpp_is_portable(ctx) && _cpp_holds_array(value.T) && _cpp_points(ctx, value.code) || return value
    (name in _cpp_last_read_names(ctx).assigned_once || _cpp_is_port(ctx, value.code)) && return value
    view = _cpp_one_view(ctx, value.code)
    code = "rk_cpp::copy(" * value.code * ")"
    _cpp_took_view!(ctx, (code,), _cpp_view_roots(ctx, value.code); copied = true,
                    source = view === nothing ? nothing : view.source)
    _CppValue(code, value.T, value.owned)
end

# The code that stores `value` in the existing local `old`: `text`, or a copy
# where the exception runtime's local is a vector and the value a view.
function _cpp_note_assigned!(ctx, name, old, value, text)
    _cpp_holds_array(old.T) || return text
    views = ctx.ownership.views
    delete!(views.origins, old.code)
    shown = _cpp_authored_name(name)
    binding = get(views.bindings, old.code, nothing)
    if !_cpp_is_portable(ctx)
        if _cpp_points(ctx, old.code)
            _cpp_points(ctx, value.code) || _cpp_error(ctx, "local `", shown, "` holds a view and is assigned an ",
                "array that is none; the exception runtime has no C++ local for both")
            order = binding === nothing ? 0 : binding.order
            all(array -> views.made[array] < order, _cpp_trace(ctx, value.code).storage) || _cpp_error(ctx,
                "local `", shown, "` is assigned a view of an array made after it, which may end before `", shown,
                "` does; assign it a copy (`copy(view(…))`) from the start, or use `runtime = :portable`")
        elseif text == value.code && _cpp_points(ctx, value.code)
            text = "rk_cpp::copy(" * value.code * ")"
        end
    end
    if text != value.code && _cpp_borrows(value)
        view = _cpp_one_view(ctx, value.code)
        _cpp_took_view!(ctx, (text,), _cpp_view_roots(ctx, value.code); copied = true,
                        source = view === nothing ? nothing : view.source)
    end
    binding === nothing && return (_cpp_rebound!(ctx, old.code, old.code); text)
    alone = !_cpp_is_portable(ctx) && value.owned === true
    holds(own) = alone ? _CppHeld(storage = Set([own]), names = Set([old.code])) :
        _cpp_local_held(ctx, old.code, own, false, text)
    before = binding.own
    kept = false
    if binding.block === ctx.lines
        # The block that declares the local assigns it: it holds another array.
        own = string(old.code, '#', views.count += 1)
        views.made[own] = binding.order
        held = holds(own)
        kept = _cpp_parent_read(ctx, before, name)
        kept && (text = _cpp_keep_parent!(ctx, old.code, text))
        binding.own, binding.held, binding.latest = own, held, nothing
        binding.port = false
    else
        # An arm or a loop's body, which may not run.
        push!(views.assigned, (binding, binding.held, binding.latest))
        held = holds(binding.own)
        binding.latest = (ctx.lines, held)
        binding.held = _cpp_either_held([binding.held, held])
        binding.port = false
    end
    for other in get(views.references, old.code, ())
        other.held = _cpp_named(_cpp_either_held([other.held, binding.held]), other.held.names; view = nothing)
    end
    _cpp_rebound!(ctx, old.code, before; kept)
    text
end
# Whether a local other than `name` holds a view that points into `array` in the
# exception runtime, which frees an array with the local that holds it.
function _cpp_parent_read(ctx, array, name)
    views = ctx.ownership.views
    pointing = filter(view -> view.current && !view.copied, get(views.roots, array, _CppTakenView[]))
    !_cpp_is_portable(ctx) && !isempty(pointing) && any(ctx.locals) do (other, value)
        other !== name && value isa _CppValue && _cpp_lasting_name(other) && value.T isa Type &&
            _cpp_holds_array(value.T) && !isdisjoint(_cpp_trace(ctx, value.code).taken, pointing)
    end
end
# Moves the array that `code` holds to a local of its own, which leaves its
# entries where they are, after the assigned value is computed. Returns that value.
function _cpp_keep_parent!(ctx, code, text)
    next, parent = _cpp_name!(ctx, :assigned), _cpp_name!(ctx, :viewed)
    _cpp_line!(ctx, "auto $next = $text;")
    _cpp_line!(ctx, "auto $parent = std::move($code);")
    "std::move($next)"
end

# What a call of a C++ function of its own does to its arguments' views: the
# positions of the arrays it writes, of those whose views its result copies, and
# of those that its result may share storage with.
function _cpp_function_views(ctx, params, values)
    views = ctx.ownership.views
    names = String[last(split(p, ' ')) for p in @view params[2:end]]
    roots, shared = Set{String}(), Set{String}()
    for value in values
        _cpp_may_hold_views(value) || continue
        held = _cpp_trace(ctx, value.code)
        _each(view -> view.copied && union!(roots, view.roots), held.taken)
        union!(shared, held.storage)
    end
    named(arrays) = Set{String}(p.name for (storage, p) in views.parameters if storage in arrays)
    copied, shared = named(roots), named(shared)
    # A helper can return an input unchanged, including via a local alias.
    result = length(values) == 1 ? only(values) : nothing
    origin = result isa _CppValue && result.T <: Array ? _cpp_array_origin(ctx, result.code) : nothing
    forwarded = origin === nothing || origin.fresh ? nothing : findfirst(==(origin.name), names)
    (; writes = findall(in(views.written), names), copies = findall(in(copied), names),
       shares = findall(in(shared), names), forwarded)
end
# An argument that is a view's copy misses what the function writes.
function _cpp_check_written_arguments(ctx, called, parameters)
    isempty(ctx.ownership.views.roots) && return nothing
    for i in called.writes
        storage = _cpp_trace(ctx, parameters[i].code).storage
        for (j, p) in enumerate(parameters)
            i != j && _cpp_may_hold_views(p) && any(view -> view.copied && !isdisjoint(view.roots, storage),
                _cpp_trace(ctx, p.code).taken) && _cpp_error(ctx, "a function that writes an array is also passed a ",
                "view of it at integer positions, whose entries this translation copies, so the function would ",
                "miss its own write; pass the array and the positions, or `copy(view(…))` to keep the old entries")
        end
    end
    nothing
end
function _cpp_note_called!(ctx, called, parameters, code)
    # A helper that always throws has no result to borrow storage, but it can write before failing.
    if called.T !== Union{} && _cpp_holds_array(called.T)
        result = _CppValue(code, called.T, called.owned)
        # A new list or tuple holds only what its elements or fields share.
        new = _cpp_lists_arrays(result) || called.fresh || called.built
        held = _cpp_either_held(_CppHeld[_cpp_trace(ctx, p.code) for p in (new ? parameters[called.shares] : parameters)
                                         if p.T isa Type && _cpp_holds_array(p.T)])
        views = ctx.ownership.views
        views.known[code] = _cpp_named(held, held.names; view = nothing)
        roots = _cpp_view_roots(ctx, (parameters[i].code for i in called.copies)...)
        # The view that the function took saw the writes before it, and no later one.
        _each(i -> _cpp_wrote!(ctx, parameters[i].code), called.writes)
        isempty(called.copies) || _cpp_took_view!(ctx, (code,), roots; copied = true, among = held)
        new && _cpp_note_elements!(ctx, result, [views.known[code]])
        return nothing
    end
    _each(i -> _cpp_wrote!(ctx, parameters[i].code), called.writes)
    nothing
end
