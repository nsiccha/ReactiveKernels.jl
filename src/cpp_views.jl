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
# as it leaves the body, where no later write can reach the parent, and a view
# read after its parent's name was assigned another array is refused. The
# portable runtime keeps every array until the call ends.
#
# All of this follows C++ names. Each local that the emitter declares records,
# as it is declared, what the code that initializes it holds (`_CppHeld`): the
# arrays it may share storage with and the views it may be. Recording it then,
# not looking it up when the local is read, keeps it right where a name in that
# code is assigned another value later. What is recorded may name an array that
# the value does not share, never leave out one that it does.

# A view the emitted code took: whether it holds a copy of its entries, the
# arrays it reads, the parent and index to take it again from, or `nothing`,
# and whether it still reads as Julia's does.
mutable struct _CppTakenView
    order::Int
    copied::Bool
    roots::Set{String}
    source::Any
    current::Bool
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

# A C++ local: its place in the order of declarations, the lines of the block
# that declares it (`nothing` where no one block assigns it), the name of an
# array of its own, whether its C++ type is the exception runtime's
# `rk_cpp::view`, whether it is an input under another name, and what it holds.
# `latest` is the block that assigned it last, where that is not the one that
# declares it, with what it holds there.
mutable struct _CppBinding
    order::Int
    block::Any
    own::String
    points::Bool
    port::Bool
    held::_CppHeld
    latest::Union{Nothing,Tuple{Any,_CppHeld}}
end
mutable struct _CppViews
    count::Int
    bindings::Dict{String,_CppBinding}
    # The place in the order of declarations of the local that holds an array.
    made::Dict{String,Int}
    # What the value of an expression holds, where its text does not say it.
    known::Dict{String,_CppHeld}
    # The exception runtime's codes whose C++ type is `rk_cpp::view`.
    pointers::Set{String}
    # The arrays a C++ function of its own receives, with their types, and
    # those of them it writes.
    parameters::Dict{String,Any}
    written::Set{String}
    # The views that read an array, those whose source a local's name leads to,
    # and the C++ references that go through a local's name.
    roots::Dict{String,Vector{_CppTakenView}}
    through::Dict{String,Vector{_CppTakenView}}
    references::Dict{String,Vector{_CppBinding}}
    # By a value's code, the block that last took its view again, and the
    # local there that holds it.
    again::Dict{String,Tuple{Any,_CppValue}}
    # The views read, with the names each read went through, those that a write
    # passed, those that can be taken again no longer, and the locals that a
    # block other than their own assigned, with what they and their last such
    # block held before.
    reads::Vector{Tuple{_CppTakenView,Set{String}}}
    lost::Vector{_CppTakenView}
    cut::Vector{_CppTakenView}
    assigned::Vector{Tuple{_CppBinding,_CppHeld,Any}}
end
_CppViews() = _CppViews(0, Dict{String,_CppBinding}(), Dict{String,Int}(), Dict{String,_CppHeld}(), Set{String}(),
    Dict{String,Any}(), Set{String}(), Dict{String,Vector{_CppTakenView}}(), Dict{String,Vector{_CppTakenView}}(),
    Dict{String,Vector{_CppBinding}}(), Dict{String,Tuple{Any,_CppValue}}(),
    Tuple{_CppTakenView,Set{String}}[], _CppTakenView[], _CppTakenView[], Tuple{_CppBinding,_CppHeld,Any}[])

_cpp_holds_array(T) = _cpp_has_array(T) && !(T <: AbstractUnitRange)
_cpp_borrows(v::_CppValue) = v.T isa Type && v.owned !== true && _cpp_holds_array(v.T)
_cpp_is_new_array(ctx, code) = code in ctx.ownership.fresh || code in ctx.ownership.built

# Records the local `name`, which holds one of `codes`, or an array of its own
# where there are none.
function _cpp_note_binding!(ctx, name, reference, codes; block = ctx.lines)
    views = ctx.ownership.views
    delete!(views.known, name)
    order = views.made[name] = views.count += 1
    points = !isempty(codes) && _cpp_points(ctx, first(codes))
    port = block !== nothing && length(codes) == 1 && _cpp_is_port(ctx, only(codes))
    held = isempty(codes) ? _CppHeld(storage = Set([name]), names = Set([name])) :
        _cpp_either_held([_cpp_local_held(ctx, name, name, reference, code) for code in codes])
    # An element a loop binds is not the sequence it is read from.
    block === nothing && (held = _cpp_named(held, held.names; view = nothing))
    binding = views.bindings[name] = _CppBinding(order, block, name, points, port, held, nothing)
    for other in held.names
        other == name || push!(get!(() -> _CppBinding[], views.references, other), binding)
    end
    nothing
end
# What the local `name` holds once it is initialized with, or assigned, `code`.
# `own` names an array of its own there.
function _cpp_local_held(ctx, name, own, reference, code)
    _cpp_is_new_array(ctx, code) && return _CppHeld(storage = Set([own]), names = Set([name]))
    held = _cpp_trace(ctx, code)
    storage = if _cpp_is_portable(ctx)
        isempty(held.storage) ? Set([own]) : held.storage
    elseif _cpp_points(ctx, code) ||
           reference && (haskey(ctx.ownership.views.bindings, code) || startswith(code, "std::get<"))
        held.storage
    else
        # A `std::vector` of its own, unless it is a reference to another.
        reference && !_cpp_computes_array(code) ? union(Set([own]), held.storage) : Set([own])
    end
    _CppHeld(storage, held.taken, reference ? union(Set([name]), held.names) : Set([name]), held.view)
end
function _cpp_note_parameter!(ctx, name, T)
    _cpp_holds_array(T) || return nothing
    ctx.ownership.views.parameters[name] = T
    _cpp_note_binding!(ctx, name, true, String[])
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
# An array of its own that the exception runtime's local `name` holds: its
# owned vectors are never two names' (`_cpp_assign!`).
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
    _cpp_is_new_array(ctx, code) && return _CppHeld()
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
    foreach(code -> views.known[code] = held, codes)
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

# A write into the array `code`: the copies read from its storage are no longer
# what Julia's views are. Two arrays that a C++ function receives may be one
# array, or one a view of the other, in its caller.
function _cpp_wrote!(ctx, code)
    views = ctx.ownership.views
    isempty(views.roots) && isempty(views.parameters) && return nothing
    storage = copy(_cpp_trace(ctx, code).storage)
    for name in collect(storage)
        haskey(views.parameters, name) || continue
        push!(views.written, name)
        T = views.parameters[name]
        for (other, S) in views.parameters
            (_cpp_is_record(T) || _cpp_is_record(S) || eltype(S) == eltype(T)) && push!(storage, other)
        end
    end
    for name in storage, view in get(views.roots, name, ())
        view.copied && _cpp_lose!(views, view)
    end
    nothing
end
# The local `name` is assigned another array. A view is taken again through its
# name no longer, and the exception runtime's view of the array it held points to
# storage that has ended.
function _cpp_rebound!(ctx, name, own)
    views = ctx.ownership.views
    for view in get(views.through, name, ())
        view.source === nothing && continue
        view.source = nothing
        # A loop may have taken it again before this assignment.
        view.current || push!(views.cut, view)
    end
    filter!(entry -> !occursin(name, first(entry)), views.again)
    _cpp_is_portable(ctx) && return nothing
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
    _cpp_borrows(value) || return value
    _cpp_read_current!(ctx, value.code) && return value
    block, held = get(views.again, value.code, (nothing, value))
    block === ctx.lines && _cpp_read_current!(ctx, held.code) && return held
    again = _cpp_retaken(ctx, value.code)
    again === nothing && _cpp_stale_error(ctx, name, filter(view -> !view.current, _cpp_trace(ctx, value.code).taken))
    local_name = _cpp_name!(ctx, :current_view)
    _cpp_line!(ctx, "auto&& $local_name = $(again.code);")
    held = _CppValue(local_name, value.T, value.owned)
    views.again[value.code] = (ctx.lines, held)
    held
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
    shown = name isa Symbol ? "`" * _cpp_authored_name(name) * "`" : "a view"
    any(view -> view.copied, views) && _cpp_error(ctx, shown, " is a view, or holds one, read after a write to ",
        "its parent or its positions; this translation holds a copy of its entries here, which misses the write. ",
        "Read it before the write, take the view again after it, or copy it (`copy(view(…))`) to keep the old entries")
    _cpp_error(ctx, shown, " is read after the name of its parent was assigned another array; Julia's view keeps ",
        "the old array, which the exception runtime has freed. Copy the view (`copy(view(…))`), give the new ",
        "array another name, or use `runtime = :portable`, which keeps it")
end

# Lowers a body that runs any number of times. Each run starts with what held
# before the loop, or with what an earlier run left. So the body is lowered
# again where one run changes what the next reads: it writes past a view from
# outside that it reads, which the next lowering takes again, or it assigns a
# local from outside another view. `block` gives the lines of the lowered body,
# and `leaves` tells whether a run can end in the middle.
function _cpp_repeated(lower, ctx, block, leaves)
    loops = ctx.ownership.loops
    node = isempty(loops) ? nothing : last(loops)
    next = node === nothing ? 0 : node.next
    entry = _cpp_views_mark(ctx)
    # What each local from outside that the body assigns held before the loop
    # (there, and in any block), and the state the run lowered last starts in.
    before, starts = Dict{_CppBinding,Tuple{_CppHeld,_CppHeld}}(), Dict{_CppBinding,Any}()
    while true
        mark = _cpp_views_mark(ctx)
        lowered = lower()
        assigned = _cpp_carried_locals(ctx, mark, entry.order)
        left = Dict{_CppBinding,_CppHeld}(binding => !leaves && binding.latest !== nothing &&
            binding.latest[1] === block(lowered) ? binding.latest[2] : binding.held for (binding, _) in assigned)
        again = !isempty(_cpp_carried_views(ctx, mark, entry.order, left))
        for (binding, held) in assigned
            first_held = _cpp_entry_held(ctx, first(get!(before, binding, held)), entry)
            start = _cpp_either_held([first_held, left[binding]])
            state = _cpp_held_state(ctx, start, entry.order)
            again |= state != get(() -> _cpp_held_state(ctx, first_held, entry.order), starts, binding)
            starts[binding] = state
            binding.held, binding.latest = start, nothing
        end
        if !again
            for (binding, (_, anywhere)) in before
                binding.latest = (ctx.lines, binding.held)
                binding.held = _cpp_either_held([anywhere, binding.held])
            end
            return lowered
        end
        node === nothing || (node.next = next)
    end
end
_cpp_views_mark(ctx) = (views = ctx.ownership.views;
    (reads = length(views.reads), lost = length(views.lost), cut = length(views.cut),
     assigned = length(views.assigned), order = views.count))
# The views from before `order` that one run of the body, lowered since `mark`,
# reads and writes past, or can take again no longer, and that the next run then
# reads: a name it read one through still leads to it when the run ends. `left`
# gives what the locals that the body assigns hold then.
function _cpp_carried_views(ctx, mark, order, left)
    views = ctx.ownership.views
    gone = Set{_CppTakenView}(@view views.lost[mark.lost+1:end])
    union!(gone, @view views.cut[mark.cut+1:end])
    isempty(gone) && return _CppTakenView[]
    function remains(view, names)
        outside = [views.bindings[name] for name in names
                   if haskey(views.bindings, name) && views.bindings[name].order <= order]
        isempty(outside) || any(binding -> view in get(() -> _cpp_held_here(ctx, binding), left, binding).taken, outside)
    end
    unique(view for (view, names) in @view(views.reads[mark.reads+1:end])
           if view.order <= order && view in gone && remains(view, names))
end
# The locals from before `order` that the body lowered since `mark` assigns,
# where that matters to a view: each with what it held where the loop is, and
# in any block, before.
function _cpp_carried_locals(ctx, mark, order)
    views = ctx.ownership.views
    carried = Dict{_CppBinding,Tuple{_CppHeld,_CppHeld}}()
    isempty(views.roots) && return carried
    for (binding, held, latest) in @view views.assigned[mark.assigned+1:end]
        binding.order <= order || continue
        here = latest !== nothing && latest[1] === ctx.lines ? latest[2] : held
        get!(carried, binding, (here, held))
    end
    carried
end
# `held`, what a local held before a loop, where no run has assigned it: no run
# has then written past its views either. One that the body loses since `entry`
# is a view of its own there, which is as it was.
function _cpp_entry_held(ctx, held, entry)
    views = ctx.ownership.views
    lost = @view views.lost[entry.lost+1:end]
    any(view -> !view.current && view in lost, held.taken) || return held
    taken = map(held.taken) do view
        !view.current && view in lost || return view
        same = _CppTakenView(views.count += 1, view.copied, view.roots, nothing, true)
        _cpp_note_roots!(ctx, same)
        same
    end
    _CppHeld(held.storage, taken, held.names, nothing)
end
# What of `held` decides how a run that starts with it is lowered: whether it is
# one view, the arrays from before `order` that it names, whether it names any
# made later, and the views it may be. The arrays and views of two lowerings of
# one body differ only in what was made later.
function _cpp_held_state(ctx, held, order)
    made = ctx.ownership.views.made
    arrays(names) = (Set(name for name in names if get(made, name, 0) <= order), any(name -> get(made, name, 0) > order, names))
    (held.view === nothing && !isempty(held.taken), arrays(held.storage),
     Set((view.copied, view.current, arrays(view.roots)) for view in held.taken
         if view.copied || !_cpp_is_portable(ctx)))
end
# The same for a body that is lowered once (a comprehension's element, a
# dotted call's cell), over the entries of `sequences`: it is refused.
function _cpp_repeated_once(lower, ctx, sequences = ())
    mark = _cpp_views_mark(ctx)
    lowered = lower()
    assigned = _cpp_carried_locals(ctx, mark, mark.order)
    left = Dict{_CppBinding,_CppHeld}(binding => binding.held for (binding, _) in assigned)
    carried = _cpp_carried_views(ctx, mark, mark.order, left)
    isempty(carried) || _cpp_repeated_error(ctx, carried)
    for (binding, (held, _)) in assigned
        taken = binding.held.taken
        all(in(held.taken), taken) || _cpp_repeated_error(ctx, taken)
    end
    foreach(sequence -> _cpp_check_iterated(ctx, sequence, mark), sequences)
    lowered
end
_cpp_repeated_error(ctx, views) = any(view -> view.copied, views) ?
    _cpp_error(ctx, "a loop reads a view and writes its parent or its positions, and this translation holds a copy ",
        "of that view's entries, which misses the write; take the view where the loop reads it, or copy it ",
        "(`copy(view(…))`) to keep the old entries") :
    _cpp_error(ctx, "a loop reads a view and assigns its parent's name another array; Julia's view keeps the old ",
        "array, which the exception runtime has freed. Take the view where the loop reads it, or use ",
        "`runtime = :portable`, which keeps it")
# A loop over a view reads its entries as it goes.
function _cpp_check_iterated(ctx, iterable, mark)
    length(ctx.ownership.views.lost) == mark.lost && return nothing
    iterable isa _CppValue && _cpp_borrows(iterable) || return nothing
    lost = filter(view -> !view.current, _cpp_trace(ctx, iterable.code).taken)
    isempty(lost) || _cpp_repeated_error(ctx, lost)
    nothing
end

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
    if binding.block === ctx.lines
        # The block that declares the local assigns it: it holds another array.
        own = string(old.code, '#', views.count += 1)
        views.made[own] = binding.order
        binding.own, binding.held, binding.latest = own, holds(own), nothing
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
    _cpp_rebound!(ctx, old.code, before)
    text
end

# What a call of a C++ function of its own does to its arguments' views: the
# positions of the arrays it writes, and of those whose views its result copies.
function _cpp_function_views(ctx, params, values)
    views = ctx.ownership.views
    names = String[last(split(p, ' ')) for p in @view params[2:end]]
    roots = Set{String}()
    for value in values
        value isa _CppValue && _cpp_borrows(value) || continue
        foreach(view -> view.copied && union!(roots, view.roots), _cpp_trace(ctx, value.code).taken)
    end
    (; writes = findall(in(views.written), names), copies = findall(in(roots), names))
end
# An argument that is a view's copy misses what the function writes.
function _cpp_check_written_arguments(ctx, called, parameters)
    isempty(ctx.ownership.views.roots) && return nothing
    for i in called.writes
        storage = _cpp_trace(ctx, parameters[i].code).storage
        for (j, p) in enumerate(parameters)
            i != j && _cpp_borrows(p) && any(view -> view.copied && !isdisjoint(view.roots, storage),
                _cpp_trace(ctx, p.code).taken) && _cpp_error(ctx, "a function that writes an array is also passed a ",
                "view of it at integer positions, whose entries this translation copies, so the function would ",
                "miss its own write; pass the array and the positions, or `copy(view(…))` to keep the old entries")
        end
    end
    nothing
end
function _cpp_note_called!(ctx, called, parameters, code)
    if _cpp_holds_array(called.T)
        held = _cpp_either_held(_CppHeld[_cpp_trace(ctx, p.code) for p in parameters if p.T isa Type && _cpp_holds_array(p.T)])
        ctx.ownership.views.known[code] = _cpp_named(held, held.names; view = nothing)
        isempty(called.copies) || _cpp_took_view!(ctx, (code,),
            _cpp_view_roots(ctx, (parameters[i].code for i in called.copies)...); copied = true, among = held)
    end
    foreach(i -> _cpp_wrote!(ctx, parameters[i].code), called.writes)
    nothing
end
