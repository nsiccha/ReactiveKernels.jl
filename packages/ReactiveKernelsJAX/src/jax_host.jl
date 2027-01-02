# Host NumPy code for `jax_source`: the module's `prepare_data` (decision
# `1ooufd4`, option 1).
#
# A program's data-only prefix, the recipes that read data alone (the part
# `prepare(...; bound)` folds at bind time, `_partial_split`), runs once per
# dataset in `prepare_data`, as NumPy on concrete values. The JAX functions
# then take its results. The prefix is translated by the same structural
# translation as the JAX code, with Python control flow throughout: values are
# concrete, so a condition on data is a Python `if`, a loop over data a Python
# `for`, and a value's length may depend on data (stage lanes, missing
# positions, level codes). Nothing is unrolled: a loop in the source is a loop
# in Python.
#
# Locals keep one Python name per frame, so loops, `break`, `continue` and an
# early `return` keep Julia's meaning. Arrays are written in place; an array
# the frame did not allocate is copied before its first write, so a source
# never writes its inputs. A vector built with `push!` is a Python list, read
# as an array wherever it is not appended to, indexed or measured. Ragged
# values are lists of arrays; `prepare_data` pads the ones the JAX functions
# take.

# A loop whose body is being translated. `owned`: the names that its header reads of arrays
# this frame may write (`:own`; `:deep`: their entries too, `:list`: a list, to grow), each with
# the name `held` gives the loop's array where the body asks for it (`_host_own_code!`).
# `names`: every array's name in the header, with the local it is. `wanted`: the locals that the
# body had to copy first. `inner`: what the loops in the body wanted, for its next translation.
struct _HostLoop
    names::Dict{String,Symbol}
    owned::Dict{String,Set{Symbol}}
    held::Dict{String,String}
    wanted::Set{Tuple{Symbol,Symbol}}
    inner::IdDict{Any,Any}
end

# The host state of one frame (a recipe's source, a helper's body).
mutable struct _HostState
    frame::Set{String}   # Python names of this frame's locals: rebinding them is safe
    safe::Set{String}    # names holding arrays this frame allocated: written in place
    deep::Set{String}    # names holding collections whose elements this frame
                         # allocated: their elements written in place
    lists::Set{String}   # names holding Python lists (`push!` targets)
    in_function::Bool    # a function body, where `return` is a statement
    depth::Int           # nesting in conditionals and loops
    returns::Vector{Any} # the translated values an explicit `return` returns
    jumped::Vector{Dict{Symbol,_PyVal}} # locals at each `break` and `continue` in the current loop
    growing::Set{Symbol} # locals a loop or conditional grows (`push!`): every
                         # binding of one is a list, so each pass appends to one
    maybe::Set{String}   # names that hold a list on some paths only (after a
                         # branch or loop): read as arrays, made lists to grow
    params::Set{String}  # a helper's parameters, which its caller owns
    copied::Dict{String,Symbol} # parameters the frame copied to write them in
                         # place (`:own`, `:deep`) or to grow them (`:list`)
    shares::Set{Tuple{String,String}} # names that may hold one value (`y = x`),
                         # both orders: a list conversion of one would split them
    enclosing::Set{String} # arrays that a frame around this one, or the caller
                         # of this one, allocated and may write in place
    views::Bool          # inside `@view` or `@views`: a slice shares its array
    view::String         # a writable expression awaiting a name, such as a view
                         # of an array this frame allocated
    apart::Set{Tuple{String,String}} # a vector of arrays and the name of one that
                         # Julia keeps in it, and of which NumPy put a copy there;
                         # `(name, "")`: a vector that may be one NumPy array
    missed::Vector{_JaxAddedStore} # the names of an array that the source
                         # reads after it stored through another one
    grown::Vector{_JaxAddedStore} # those of a vector that it reads after the vector
                         # grew under another name (`_jax_grown_names`)
    outside::Set{String} # in the function of a comprehension or do-block: the locals of
                         # the frame around it, whose names Python cannot rebind there
    spelled::Dict{Symbol,Any} # the names of `_host_named_arguments`: what each one stands for
    kept::Dict{String,Bool} # names that have held an argument's array, and whether this
                         # body writes it: every array bound to one is then its own
    unclear::Set{Symbol} # the names that an expression may have given an array of
                         # another name: NumPy may hold a copy of it (`_host_rebound`)
    loops::Vector{_HostLoop} # the loops around the statement, from the outside in
    replaced::Set{String} # parameters that get another array in a statement of the body itself,
                         # and through which no store reaches the caller's
    passed::Set{String}  # names that a loop around the statement stores into in its next pass:
                         # a new array bound to one is copied (`_host_made`)
    made::Set{Symbol}    # those of them that the assignment being translated gives a new array
    viewed::Set{String}  # the code of each `view`, and the names that may be one: `+v` is the view itself
    given::Dict{Symbol,Tuple{Symbol,String}} # what each of `spelled` has (`_host_given_kind`), and its code
    bound::Set{Symbol}   # the names that the source only ever gives another name, `alias = v`
end
_HostState(frame::Set{String} = Set{String}(); in_function::Bool = false) =
    _HostState(frame, Set{String}(), Set{String}(), Set{String}(), in_function, 0, Any[],
               Dict{Symbol,_PyVal}[],
               Set{Symbol}(), Set{String}(), Set{String}(), Dict{String,Symbol}(),
               Set{Tuple{String,String}}(), Set{String}(), false, "", Set{Tuple{String,String}}(),
               _JaxAddedStore[], _JaxAddedStore[], Set{String}(), Dict{Symbol,Any}(), Dict{String,Bool}(), Set{Symbol}(),
               _HostLoop[], Set{String}(), Set{String}(), Set{Symbol}(), Set{String}(), Dict{Symbol,Tuple{Symbol,String}}(), Set{Symbol}())
# What `h` knows, to go back to after a translation that is thrown away.
_host_remember(h::_HostState) = Any[(x = getfield(h, k); x isa Union{AbstractSet,AbstractDict,AbstractVector} ? copy(x) : x)
                                    for k in 1:fieldcount(_HostState)]
_host_go_back!(h::_HostState, kept) = _each(k -> setfield!(h, k, kept[k]), eachindex(kept))
# A message in a JAX function, `join(string(i) for i in xs)`, is made as on the host.
_host_remember(::Nothing) = nothing
_host_go_back!(::Nothing, ::Nothing) = nothing
# Whether the Python expression `code` reads an array that this frame, one around
# it or its caller writes in place.
_host_reads_written(h::_HostState, code::AbstractString) =
    any(m -> any(names -> m.match in names, (h.safe, h.deep, h.enclosing)) || any(l -> haskey(l.owned, m.match), h.loops),
        eachmatch(r"[A-Za-z_][A-Za-z_0-9]*", code))
# `name` was bound to `v`. It may be another name of an array written elsewhere or
# through another name, or of an entry of a list of them, and a record, a tuple or a
# list holds the arrays it is made of.
function _host_note_holder!(h::_HostState, name::AbstractString, v::_PyVal)
    outer = match(r"^([A-Za-z_][A-Za-z_0-9]*)(?:\[.*\])?$", v.code)
    (outer !== nothing && outer[1] in h.enclosing || !_jax_is_scalar(v.T) &&
        (!_host_is_numeric_array(v.T) || _host_may_share(v.code)) && _host_reads_written(h, v.code)) &&
        push!(h.enclosing, name)
    _host_note_rows!(h, name, v)
    nothing
end
# Whether an array of numbers may be an array that `code` reads, or a view of it, as
# `np.reshape(v, ...)`, `np.asarray(v)` and what a helper gives back can be.
_host_may_share(code::AbstractString) = !_host_fresh(code) &&
    (occursin(r"^[A-Za-z_][A-Za-z_0-9.]*\(", code) || occursin(" if ", code) || endswith(code, ".T"))
_py_names(code::AbstractString) = (m.match for m in eachmatch(r"[A-Za-z_][A-Za-z_0-9]*", code))
# `np.stack([r, s])` copies the rows of a Julia vector that holds `r` and `s` themselves,
# also where a list is made of its entries. A view of a list reads the list itself, whatever
# its positions are made of.
_host_stacks(code::AbstractString) = occursin(r"\b(?:j?np\.stack|_rk_array_rows_np)\(", code) &&
    !occursin(r"^_RKListView[A-Za-z_0-9]*\([A-Za-z_][A-Za-z_0-9]*, ", code)
# The names in `code` of arrays that NumPy copies there: those it stacks, and a Python list
# that is read as an array.
_host_copied(h::_HostState, code::AbstractString) = _host_stacks(code) ? String[_py_names(code)...] :
    String[m[1] for m in eachmatch(r"\bnp\.asarray\(([A-Za-z_][A-Za-z_0-9]*),", code) if m[1] in h.lists || m[1] in h.maybe]
# `name` was bound to `v`. The copy of such an array holds copies as well. A Python list
# holds the arrays it was given.
function _host_note_rows!(h::_HostState, name::AbstractString, v::_PyVal)
    (isempty(h.missed) || name == v.code) && return
    # Another name of an array is apart from what that one is.
    apart = Tuple{String,String}[(name, p[1] == v.code ? p[2] : p[1]) for p in h.apart if v.code in p]
    if _host_rows(v.T)
        copy = endswith(v.code, ".copy()") ? chopsuffix(v.code, ".copy()") : nothing
        array = !startswith(v.code, "[") && !startswith(v.code, "list(") &&
            !_host_row_list(h, copy === nothing ? v.code : copy)
        array && push!(apart, (name, ""))
        (_host_stacks(v.code) || copy !== nothing && array) &&
            append!(apart, ((name, String(m)) for m in _py_names(v.code)))
    elseif v.T isa Type && v.T <: AbstractDict && _host_stacks(v.code)
        append!(apart, ((name, String(m)) for m in _py_names(v.code)))
    end
    _host_stacks(v.code) || append!(apart, ((name, m) for m in _host_copied(h, v.code)))
    filter!(p -> !(name in p), h.apart)
    union!(h.apart, apart)
    nothing
end
# Whether the name `code` of a vector of arrays is known to be a Python list.
# One of records, `np.stack([(a,), (b,)])`, is an array although it is read by row.
_host_row_list(h::_HostState, code::AbstractString) =
    (code in h.lists || code in h.frame) && !((code, "") in h.apart)
_host_rows(@nospecialize(T)) = T isa Type && T <: AbstractArray && !_jax_is_scalar(_jax_eltype(T))
# A frame inside the one of `h` (`nothing`: no host frame) knows the arrays that one
# writes, so that what it slices from them is a copy (`_host_detached`).
_host_inside!(host::_HostState, ::Nothing) = host
_host_inside!(host::_HostState, h::_HostState) =
    (union!(host.enclosing, h.safe, h.deep, h.enclosing); union!(host.apart, h.apart); host)
# Which of the values `passed` to a function the caller writes in place. A function
# called both ways is emitted once for each.
_host_written_arguments(ctx, passed) =
    Tuple(!_jax_is_scalar(a.T) && _host_reads_written(ctx.host, a.code) for a in passed)
# `name` now holds what `from` holds (`nothing`: a value of its own).
function _host_share!(h::_HostState, name::AbstractString, from)
    filter!(p -> p[1] != name && p[2] != name, h.shares)
    from === nothing && return
    others = [p[2] for p in h.shares if p[1] == from]
    for o in (from, others...)
        o == name && continue
        push!(h.shares, (name, o), (o, name))
    end
end
# The vector that `ex` names, `code` here, is about to grow or shrink. Julia changes the one
# vector, which every name, record or list of it has. The host has a list of its own for `ex`,
# unless each of the names that lack the change (`_jax_grown_names`) is one of that list.
function _host_grows!(ctx::_JaxContext, ex, code::AbstractString,
                      lacking = filter(a -> _jax_grown_target(a) == ex, ctx.host.grown))
    for a::_JaxAddedStore in lacking
        any(((l, _),) -> _jax_link_apart(ctx, l, a.missed.through), a.missed.steps) && continue
        code in ctx.host.lists && _host_one_list(ctx, a) && continue
        name = Symbol(_host_missing_name(a))
        # The array that the caller gave: it gives a list then, as for `_host_listify!`.
        if a.name === _jax_caller_name(name) && haskey(ctx.locals, a.name) && all(((l, _),) -> l.kind === :same, a.missed.steps)
            given = ctx.locals[a.name].code
            given in ctx.host.params && !(given in ctx.host.lists) && (_host_copying!(ctx.host, given, :list); continue)
        end
        _jax_error("changing the length of `", ex, "`, a vector that ", haskey(ctx.locals, name) ?
                   string("`", name, "` names too") : "has another name", " and that is read there afterwards, has no host ",
                   "translation: Julia changes the one vector of both, and the host has a copy of it there ",
                   "(put a `copy` there)", _jax_where(ctx))
    end
end
# Whether the names that `a` joins have one Python list. A name that the source only gives the list
# further down, `alias = v`, gets this very list there.
function _host_one_list(ctx::_JaxContext, a::_JaxAddedStore)
    known(n) = haskey(ctx.locals, n) || n in ctx.host.bound
    all(((l, _),) -> l.kind === :same && known(l.part) && known(l.whole), a.missed.steps) &&
        all(_host_joined_names(ctx, a)) do (x, y)
            p, q = ctx.locals[x].code, ctx.locals[y].code
            p == q || (p, q) in ctx.host.shares
        end
end
# A parameter about to be copied for an in-place write: Julia writes the
# caller's value, so the caller owns this argument (`_host_function_call`). One that is
# grown and whose elements are written needs both, `:deep_list`.
_host_copy_kind(a::Symbol, b::Symbol) = a === b || b === :own ? a : a === :own ? b : :deep_list
function _host_copying!(h::_HostState, code::AbstractString, kind::Symbol)
    code in h.outside && _jax_error("a comprehension, generator or do-block changes `", code, "`, an array from outside it ",
        "that `prepare_data` may not change (an input, for one), which has no host translation: change a `copy` made before it")
    # `w = v` is another name of the parameter's array.
    for p in (code, (b for (a, b) in h.shares if a == code)...)
        p in h.params && (h.copied[p] = _host_copy_kind(get(h.copied, p, :own), kind))
    end
    nothing
end

# A name that may hold a list: read as the array it stands for.
_host_listed(ctx::_JaxContext, code::AbstractString) =
    code in ctx.host.lists || code in ctx.host.maybe

# What a frame knows of its names after one path, to join with another's at
# the end of a branch or loop: a name is a list after both only if it is one
# after each, and may be one if it may be after either. With `owned`, it is
# also its frame's allocation after both only if it is after each.
_host_facts(h::_HostState) =
    (copy(h.lists), copy(h.maybe), copy(h.safe), copy(h.deep), copy(h.shares), copy(h.apart))
function _host_join_facts!(h::_HostState, a, b; owned::Bool = false)
    lists = intersect(a[1], b[1])
    maybe = setdiff(union(a[1], b[1], a[2], b[2]), lists)
    empty!(h.lists); union!(h.lists, lists)
    empty!(h.maybe); union!(h.maybe, maybe)
    empty!(h.shares); union!(h.shares, a[5], b[5])
    empty!(h.apart); union!(h.apart, a[6], b[6])
    owned || return
    empty!(h.safe); union!(h.safe, intersect(a[3], b[3]))
    empty!(h.deep); union!(h.deep, intersect(a[4], b[4]))
end

# --- text -----------------------------------------------------------------------------

# The NumPy and SciPy spellings of the `jax.numpy` and `jax.scipy` names the
# translation writes: the array API the emitter uses is common to both.
const _HOST_NAMES = (r"\bjnp\." => "np.", r"\bjsp\." => "ssp.",
                     r"\bjax\.scipy\.linalg\." => "scipy.linalg.",
                     r"\bjax\.nn\.sigmoid\(" => "ssp.expit(",
                     r"\bjax\.nn\.log_sigmoid\(" => "ssp.log_expit(",
                     r"\bjax\.nn\.softplus\(" => "np.logaddexp(0.0, ")
const _PY_STRING = r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'"

# `text` with the substitutions applied outside its string literals.
function _host_text(text::AbstractString)
    out = IOBuffer()
    last = 1
    for m in eachmatch(_PY_STRING, text)
        print(out, _host_names(SubString(text, last, prevind(text, m.offset))), m.match)
        last = m.offset + ncodeunits(m.match)
    end
    print(out, _host_names(SubString(text, last)))
    String(take!(out))
end
# A JAX construct left in host text (outside its string literals): that text
# has no host translation.
_host_leftover(text::AbstractString) =
    occursin(r"\b(?:jax|lax)\.|\.at\[", replace(text, _PY_STRING => "\"\""))

# A helper's host text; a JAX construct left in it has no host translation.
function _host_helper_text(ctx::_JaxContext, text::AbstractString)
    text = _host_text(text)
    for line in split(text, '\n')
        _host_leftover(line) &&
            _jax_error("the line `", strip(line), "` has no host NumPy translation",
                       _jax_where(ctx))
    end
    text
end
_host_names(s::AbstractString) = foldl((t, r) -> replace(t, r), _HOST_NAMES; init = String(s))

# The NumPy spelling of an expression over static operands, or `nothing` when
# it has no host translation.
function _host_static_text(code::AbstractString)
    text = _host_text(code)
    _host_leftover(text) ? nothing : text
end

# Rewrite the lines a recipe emitted from `first` on; a JAX construct left in
# them has no host translation.
function _host_lines!(ctx::_JaxContext, first::Int)
    lines = ctx.scope.lines
    for i in first:length(lines)
        lines[i] = _host_text(lines[i])
        _host_leftover(lines[i]) &&
            _jax_error("the line `", strip(lines[i]), "` has no host NumPy translation",
                       _jax_where(ctx))
    end
end

# NumPy prepares integers at their Julia width, independently of JAX's x64 mode.
_host_dtype(@nospecialize(E)) = (E === Char ? "np.uint32" : E isa Type && E <: Bool ? "np.bool_" :
    E isa Type && E <: Union{Integer,AbstractFloat,ComplexF32,ComplexF64} ? "np." * _jax_dtype_name(E) :
    "object")::String
_host_is_numeric_array(@nospecialize(T)) = _stored_array(T) && !_jax_ragged(T) &&
    eltype(T) isa Type && eltype(T) <: Number

# A module-level helper's NumPy twin, `<name>_np`, which calls itself by that name too.
function _host_helper!(ctx::_JaxContext, name::AbstractString, text::AbstractString)
    host = name * "_np"
    key = (:helper, host)
    haskey(ctx.mod.helper_names, key) && return host
    ctx.mod.helper_names[key] = host
    push!(ctx.mod.used, host)
    renamed = replace(text, Regex("\\b" * name * "\\(") => host * "(")
    push!(ctx.mod.helpers, _host_helper_text(ctx, rstrip(renamed)))
    host
end

# Run `f`, taking the lines it emits out of the current scope.
function _host_capture(f, ctx::_JaxContext)
    n = length(ctx.scope.lines)
    v = f()
    v, splice!(ctx.scope.lines, n+1:length(ctx.scope.lines))
end
_host_emit_lines!(ctx::_JaxContext, lines, extra::Int = 0) =
    append!(ctx.scope.lines, ("    "^extra * line for line in lines))

# --- locals ---------------------------------------------------------------------------

# Host code holds every vector of tuples, named tuples or immutable structs as the
# sequence of its rows, each the tuple of its fields: raw data, a plate's records, a
# scan's outputs. The functions hold it as columns (`_jax_columns`, `_jax_nested_records`).
_host_tuple_vector(T) = T isa Type && T <: AbstractVector &&
    (eltype(T) <: Union{Tuple,NamedTuple} || _record_struct(eltype(T)))
# The literal `[a, b]` of arrays or records as the list of its entries (`nothing`: a
# literal of numbers, or one whose entries Julia converts otherwise). It holds `a` and
# `b` themselves, as Julia's vector does. One NumPy array would hold their numbers, and
# `e = rows[1]` be a view of it, which `rows[1] = c` overwrites.
function _host_literal_rows(values, @nospecialize(T))
    T isa Type && (T <: AbstractArray && _stored_array(T) || _host_tuple_vector(Vector{T})) || return nothing
    codes = _vector(Union{Nothing,String}, values) do v
        S = _jax_argument_type(v)
        S === T && return T <: AbstractRange ? "np.asarray(" * v.code * ")" : v.code
        _host_is_numeric_array(T) && _host_is_numeric_array(S) ?
            "np.array(" * v.code * ", dtype=" * _host_dtype(eltype(T)) * ")" : nothing
    end
    any(isnothing, codes) ? nothing : _PyVal("[" * join(codes, ", ") * "]", Vector{T}, true)
end
# A local read as a value: a list is read as an array.
function _host_read(ctx::_JaxContext, v::_PyVal)
    ctx.host !== nothing && (v.code == "[]" || _host_listed(ctx, v.code)) && !_host_tuple_vector(v.T) || return v
    E = _jax_eltype(v.T)
    # NumPy makes one array of Python numbers of the entries of arrays, where it is asked for objects.
    v.code != "[]" && E isa Type && E !== Union{} && E <: AbstractArray &&
        return _PyVal(_jax_helper!(ctx, "_rk_array_rows", _HOST_ARRAY_ROWS) * "(" * v.code * ")", v.T, true)
    _PyVal("np.asarray(" * v.code * ", dtype=" * _host_dtype(E) * ")", v.T, true)
end
const _HOST_ARRAY_ROWS = """
def _rk_array_rows(rows):
    rows = [r if isinstance(r, np.ndarray) else _rk_array_rows(r) if isinstance(r, list) and r and
            isinstance(r[0], (np.ndarray, list)) else np.asarray(r) for r in rows]
    if rows and all(r.shape == rows[0].shape for r in rows):
        return np.stack(rows)
    result = np.empty(len(rows), dtype=object)
    for i, row in enumerate(rows):
        result[i] = row
    return result
"""
# The arguments of a call, with what an anonymous function among them captured read as values.
function _host_read_captures(ctx::_JaxContext, a::_PyVal)
    a.T isa _JaxCallable && a.T.f isa _JaxLambda || return a
    f = a.T.f
    captures = _PyVal[_jax_translation_only(c) ? _host_read_captures(ctx, c) : _host_read(ctx, c) for c in f.captures]
    all(((c, d),) -> c === d, _zip(captures, f.captures)) && return a
    _PyVal(a.code, _JaxCallable(_JaxLambda(f.params, f.param_types, f.body, f.source_module, f.capture_names, captures,
                                           f.source_captures, f.write_error)), a.static)
end
# A local read in place (appended to, indexed, measured, iterated).
_host_raw(ctx::_JaxContext, ex) = ex isa Symbol && haskey(ctx.locals, ex) ? _jax_one_entry_type(ctx, ctx.locals[ex]) :
    _jax_expr(ctx, ex)
_host_list(ctx::_JaxContext, @nospecialize(T)) = _PyVal("[]", T, true)

# The frame's Python name for local `s`, allocated on its first assignment.
function _host_name!(ctx::_JaxContext, s::Symbol)
    current = get(ctx.locals, s, nothing)
    current !== nothing && current.code in ctx.host.frame && return current.code
    current !== nothing && current.code in ctx.host.outside &&
        _jax_error("a comprehension, generator or do-block gives `", s, "`, a local from outside it, another value, ",
                   "which has no host translation", _jax_where(ctx))
    name = _jax_fresh(ctx, s)
    push!(ctx.host.frame, name)
    name
end

# An allocation: its array may be written in place.
const _HOST_ALLOCATIONS = ("jnp.zeros(", "jnp.ones(", "jnp.full(", "np.zeros(", "np.ones(",
                           "np.full(", "np.empty(", "list(", "sorted(", "_RKDict(")
_host_fresh(code::AbstractString) = code in ("[]", "{}", "set()") ||
    endswith(code, ".copy()") || endswith(code, ".tolist()") ||
    startswith(code, "[") && _host_one_call(code) ||
    any(p -> startswith(code, p) && _host_one_call(code), _HOST_ALLOCATIONS)
# A list of allocations (`[np.zeros(n) for k in ...]`): each element is a
# fresh array (a list, a dictionary), so its elements may be written in place.
function _host_fresh_elements(written::AbstractString)
    code = String(written)::String
    startswith(code, "[") && _host_one_call(code) || return false
    clauses = findfirst(" for ", code)
    clauses === nothing && return false
    element = code[nextind(code, 1):prevind(code, first(clauses))]
    # The `for` of another list inside it, `[a, [v.copy() for v in b]]`, is not its own.
    count(in("([{"), element) == count(in(")]}"), element) && _host_fresh(element)
end
# Julia's `A[r]`, `permutedims(A)`, `collect(A)` and `diag(A)` are arrays of
# their own. NumPy's slices and transposes share the memory of `A`, and would
# change with a later write to it. The result itself may be written too, even
# when A is an input. It can reach the next pass of a loop in a tuple, as
# a row or through a helper whose caller is the first to write the slice.
function _host_detached(ctx::_JaxContext, x::_PyVal, v::_PyVal)
    h = ctx.host
    h !== nothing && _host_is_numeric_array(v.T) && !_host_listed(ctx, x.code) || return v
    endswith(v.code, ".copy()") && return v
    _PyVal(_py_atom(v.code) * ".copy()", v.T, v.static, v.extent, v.limit, v.padded, v.origin, v.field_extents)
end
# The same of the slice `v = x[...]`. An index array gathers a new array already.
function _host_slice(ctx::_JaxContext, x::_PyVal, v::_PyVal)
    ctx.host !== nothing && _host_is_numeric_array(x.T) || return v
    if ctx.host.views
        _host_is_numeric_array(v.T) && push!(ctx.host.viewed, v.code)
        return _host_view!(ctx, x, v)
    end
    occursin(':', v.code) || occursin("ravel(", v.code) ? _host_detached(ctx, x, v) : v
end
# And of `v = f.(x)`, where NumPy hands back `x` itself: `Float64.(x)` and
# `float.(x)` of numbers that are `Float64` already, `real.(x)`, `identity.(x)`.
Base.@nospecializeinfer function _host_dotted(ctx::_JaxContext, @nospecialize(f), args, v::_PyVal)
    ctx.host !== nothing && _host_is_numeric_array(v.T) || return v
    code = replace(v.code, r"^(?:jnp\.(?:asarray|real)\()+" => "")
    for a in args
        _host_is_numeric_array(a.T) && startswith(code, a.code) || continue
        rest = code[nextind(code, 0, length(a.code) + 1):end]
        isempty(rest) || rest[1] in ",)" || continue
        return _host_detached(ctx, a, v)
    end
    # Binary arithmetic makes a new array in NumPy. Keep it writable when
    # another name can reach it through either arm of a conditional.
    if length(args) == 2 && (f === (+) || f === (-) || f === (*) || f === (/))
        ctx.host.view = v.code
    end
    v
end
# `v`, a view of `x`. NumPy's view shares the memory of `x` where each index is
# a number or a slice, and an index array gathers a new array: each axis kept
# is then a slice. A store through a name of the first (`_host_bind!`) reaches `x`.
function _host_view!(ctx::_JaxContext, x::_PyVal, v::_PyVal)
    h = ctx.host
    _host_is_numeric_array(v.T) && (x.code in h.safe || !isempty(h.view) && x.code == h.view) &&
        startswith(v.code, x.code * "[") && endswith(v.code, "]") || return v
    parts = _host_index_parts(v.code[ncodeunits(x.code)+2:prevind(v.code, lastindex(v.code))])
    parts !== nothing && length(parts) == ndims(x.T) && count(last, parts) == ndims(v.T) && (h.view = v.code)
    v
end
# The indices between the brackets of `x[...]`, each with whether it is a slice;
# `nothing` if the text is not that of one pair of brackets.
function _host_index_parts(text::AbstractString)
    parts, depth, start, slice = Tuple{String,Bool}[], 0, firstindex(text), false
    for (k, c) in pairs(text)
        c in "([{" && (depth += 1)
        c in ")]}" && (depth -= 1)
        depth < 0 && return nothing
        c == ':' && depth == 0 && (slice = true)
        c == ',' && depth == 0 || continue
        push!(parts, (text[start:prevind(text, k)], slice))
        start, slice = nextind(text, k), false
    end
    push!(parts, (text[start:end], slice))
end
# `f()` with the slices of `@view` and `@views`, which share their array.
function _host_with_views(f, ctx::_JaxContext)
    h = ctx.host
    views, h.views = h.views, true
    try
        f()
    finally
        h.views = views
    end
end
# `code` is one call or one list, not one followed by more operations (`[a, b][0]`).
function _host_one_call(code::AbstractString)
    depth = 0
    for (k, c) in pairs(code)
        c in "([{" && (depth += 1)
        c in ")]}" && (depth -= 1; depth == 0 && return k == lastindex(code))
    end
    false
end

# A store on the host writes into the array, so every name of that array sees
# it, as in Julia. Two things part the names: the copy of an array this frame
# did not allocate (`_host_own!`), and a NumPy call that copies where Julia
# shares (`vec` of a matrix, a view by an index array). `h.missed` holds the
# names that `source` reads after a store through another one, as
# `_jax_complete_writes` finds them for the device. `live` are the names whose
# arrays the caller reads.
function _host_note_names!(ctx::_JaxContext, source, names; live = ())
    _host_note_spelled!(ctx.host.spelled, source)
    others = Set{Symbol}()
    _host_note_bound!(ctx.host.bound, others, source)
    setdiff!(ctx.host.bound, others)
    # NumPy gets a copy of an array that a record holds where it is written, so the caller lacks
    # each store into one that it may read.
    records = Symbol[n for n in live if haskey(ctx.locals, n) && _host_is_record(ctx.locals[n])]
    completed = _jax_complete_writes(source, names, head -> _jax_call_callee(ctx, head); live, records,
        memo = _jax_written_arguments(ctx), returned = _jax_frame_facts(ctx),
        followed = _jax_followed_stores!(ctx.mod))
    _jax_each_added(a -> (push!(ctx.host.missed, a); nothing), completed)
    # What the arguments of a call share, where the function reads one after a store through
    # another (`_host_check_call!`).
    _jax_each_shared(completed) do shared, call
        for path in shared.paths
            isempty(path) && continue
            name = first(path).part
            push!(ctx.host.missed, _JaxAddedStore(name, name, false, nothing,
                _JaxMissed(call, name, Tuple{_JaxLink,Bool}[(l, true) for l in path], true, nothing), false, call))
        end
    end
    append!(ctx.host.grown, _jax_grown_names(source, names, head -> _jax_call_callee(ctx, head), completed; live, records,
                                             memo = _jax_written_arguments(ctx)))
    # What a vector of arrays is that comes from outside, is not known here.
    isempty(ctx.host.missed) || _each(values(ctx.locals)) do v
        _host_rows(v.T) && !(v.code in ctx.host.lists) && push!(ctx.host.apart, (v.code, ""))
    end
end
# The body of `f = w -> begin w = 2 .* w; ...; end` is written where `f(v)` is called, and its
# `w` is `v` there. A new value of `w` is not one of `v`: an argument that the body gives a
# value has a Python name of its own.
function _host_rebound_arguments!(ctx::_JaxContext, f)
    assigned, _, _ = _host_targets((f.body,))
    for p in f.params
        v = ctx.locals[p]
        p in assigned && !_jax_translation_only(v) || continue
        name = _jax_fresh(ctx, p)
        _jax_emit!(ctx, name * " = " * v.code)
        h = ctx.host
        push!(h.frame, name)
        _host_share!(h, name, v.code)
        for names in (h.lists, h.maybe)
            v.code in names && push!(names, name)
        end
        ctx.locals[p] = _host_renamed(ctx, name, v)
    end
end
# Those of the locals `names` that `ex` stores into, in a function that it calls too.
function _host_written_names(ctx::_JaxContext, ex, names)
    isempty(names) && return Set{Symbol}()
    callee, memo = head -> _jax_call_callee(ctx, head), _jax_written_arguments(ctx)
    _jax_written_names(ex, names, callee, memo, _jax_local_writers(ex, callee, memo))
end
# Whether an anonymous function stores into an argument, or changes its length. It becomes a
# Python function then, whose caller owns the array (`_host_function_call`).
function _host_writes_arguments(ctx::_JaxContext, f, args)
    arrays = Set{Symbol}(p for (p, a) in _zip(f.params, args) if !_jax_translation_only(a) &&
                         (_jax_is_array(a.T) || a.T isa Type && a.T <: Union{Tuple,NamedTuple}))
    !isempty(arrays) && (!isdisjoint(_host_grown((f.body,)), arrays) || !isempty(_host_written_names(ctx, f.body, arrays)))
end
# Whether it stores into an array that it captured, through a function that it calls. That is an argument
# of the Python function too.
function _host_writes_captures(ctx::_JaxContext, f)
    arrays = Set{Symbol}(n for (n, a) in _zip(f.capture_names, f.captures) if !_jax_translation_only(a) &&
                         (_jax_is_array(a.T) || a.T isa Type && a.T <: Union{Tuple,NamedTuple}))
    isempty(arrays) && return false
    written = get!(ctx.mod.helper_names, (:written_captures, objectid(f.body), f.body, map(c -> c.T, f.captures))) do
        union!(_host_written_names(ctx, f.body, arrays), intersect(_host_grown((f.body,)), arrays))
    end
    for (n, a) in _zip(f.capture_names, f.captures)
        n in written || continue
        haskey(ctx.locals, n) && ctx.locals[n].code == a.code ||
            _jax_error("a function that is given to another one writes into `", n, "`, a local of the first: ",
                       "give it the array as an argument", _jax_where(ctx))
    end
    !isempty(written)
end
# Python reads a value where its text stands. A call that writes is a statement of its own, before
# the text, so what Julia reads before the call gets a name first: `v[1] + f(v)` is
# `a = v[1]; a + f(v)`, and `f(v, v[1:2])` is `a = v[1:2]; f(v, a)`. For the call the host makes
# `v` an array of its own, or a list, so what is written gets a name too, as in `f(2 .* v)`.
# A function that is not seen here, `h(v)` for an argument `h`, may write.
function _host_named_arguments(source, names, callee, memo)
    source isa Expr || return source
    assigned = _jax_named_values!(Dict{Symbol,Vector{Any}}(), source)
    outer, renamed = _jax_renamed_callee(source, names, callee)
    # A name that `source` gives a value is not the function of the module with that name.
    callee = head -> head isa Symbol && haskey(assigned, head) && !(head in renamed) ? nothing : outer(head)
    writers = _jax_local_writers(source, callee, memo)
    symbols = Emission.all_symbols!(Set{Symbol}(names), source)
    written_names(body, among) = _jax_written_names(body, among, callee, memo, writers)
    bare(head) = head isa Symbol && _jax_dotted_operator(head) ? Symbol(String(head)[2:end]) : head
    # The positions of the arguments that the function `head` writes into.
    written_places = IdDict{Any,Vector{Int}}()
    places(head) = get!(() -> places_of(head), written_places, head)
    function places_of(head)
        head isa Symbol && haskey(writers, head) && return writers[head]
        Meta.isexpr(head, (:->, :function), 2) &&
            return _jax_parameters_written(_jax_parameters(head.args[1]), head.args[2], callee, memo, writers)
        f = callee(head)
        f isa Union{_JaxLambda,_HostLocalFunction} && return findall(in(written_names(f.body, Set{Symbol}(f.params))), f.params)
        f isa Function || return Int[]
        sources = _jax_recorded_sources(f)
        isempty(sources) ? Int[] : filter(k -> _jax_may_write(f, k, memo; perhaps = true), 1:maximum(s -> length(first(s)), sources))
    end
    # The local functions, and those of them that may write into an array around them, or call
    # what may.
    bodies, outer_writers = Dict{Symbol,Vector{Any}}(), Set{Symbol}()
    _host_each_function((name, params, body) -> push!(get!(() -> Any[], bodies, name::Symbol), (params, body)), source)
    # Whether what the function `head` does is not known here.
    function unseen(head)
        (Meta.isexpr(head, (:->, :function), 2) || Meta.isexpr(head, :curly) || head isa Symbol && haskey(bodies, head)) && return false
        f = callee(head)
        f isa Union{Base.ComposedFunction,Base.Fix1,Base.Fix2} || !(f isa Union{Function,Type,_JaxLambda})
    end
    calls_unseen(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
        (ex.head === :call && !_host_dot_call(ex) && unseen(ex.args[1]) || _host_dot_call(ex) && ex.head === :. && unseen(ex.args[1]) ||
         any(calls_unseen, ex.args))
    changing = IdDict{Any,Bool}()
    function reaches_out(params, body)
        own = union(_jax_binder_names!(Set{Symbol}(), params), keys(_jax_named_values!(Dict{Symbol,Vector{Any}}(), body)))
        around = setdiff(Emission.all_symbols!(Set{Symbol}(), body), own)
        !isdisjoint(around, outer_writers) || !isempty(around) && !isempty(written_names(body, around)) ||
            calls_unseen(body) || _host_changes(body, callee, changing)
    end
    while true
        found = [name for (name, list) in bodies if !(name in outer_writers) && any(((params, body),) -> reaches_out(params, body), list)]
        isempty(found) && break
        union!(outer_writers, found)
    end
    writing = IdDict{Any,Bool}()
    writes(head) = get!(() -> writes_of(head), writing, head)
    function writes_of(head)
        head isa Symbol && (head in outer_writers || _host_named_writer(head)) && return true
        head isa GlobalRef && _host_named_writer(head.name) && return true
        isempty(places(head)) || return true
        head isa Symbol && haskey(bodies, head) && return false
        Meta.isexpr(head, (:->, :function), 2) && return reaches_out(head.args[1], head.args[2])
        f = callee(head)
        f isa Union{_JaxLambda,_HostLocalFunction} ? reaches_out(Expr(:tuple, f.params...), f.body) :
            f isa Function && _host_function_changes(f, changing)
    end
    returned = _AnyTable()
    keywords(ex) = Any[a for b in ex.args for a in (Meta.isexpr(b, :parameters) ? b.args : (b,))
                       if a isa Symbol && b !== a || Meta.isexpr(a, :kw, 2)]
    # Whether `f` may write into what it is given for the keyword `a`: one that is not seen may.
    function keyword_written(head, a)
        f = head isa Symbol && haskey(bodies, head) ? nothing : callee(head)
        !(f isa Function) || _jax_may_write_keyword(f, a isa Symbol ? a : a.args[1], memo)
    end
    # Whether `head` may call a function that it is given and that is not known here.
    function calls_given(head, args)
        f = callee(head)
        length(args) > 1 || !any(g -> g === f, _JAX_CALLING_FIRST) || return false
        hidden(a) = (a isa Symbol && !haskey(bodies, a) || Meta.isexpr(a, :., 2)) && callee(a) === nothing
        any(k -> k <= length(args) && hidden(args[k]), _jax_called_positions(returned, f))
    end
    known = IdDict{Any,Bool}()
    # Whether `ex` may write into an array that has a name.
    effects(ex) = ex isa Expr && get!(() -> effects_of(ex), known, ex)
    function effects_of(ex)
        ex.head in (:quote, :inert) && return false
        ex.head in (:->, :function) && return length(ex.args) == 2 && reaches_out(ex.args[1], ex.args[2])
        (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex)) &&
            (Meta.isexpr(ex.args[1], :ref) || _jax_dotted_store(ex)) && return true
        (ex.head === :call || _host_dot_call(ex)) && call_effects(ex) && return true
        ex.head === :do && any(given_writer, ex.args[2:2]) && return true
        any(effects, ex.args)
    end
    given_writer(a) = (a isa Symbol || Meta.isexpr(a, (:->, :function), 2)) && writes(a)
    function call_effects(ex)
        head = bare(ex.args[1])
        args = ex.head === :. ? ex.args[2].args : ex.args[2:end]
        head === :|> && length(args) == 2 && return effects(Expr(:call, args[2], args[1]))
        writes(head) || any(given_writer, args) || unseen(head) || calls_given(head, args) ||
            any(a -> keyword_written(head, a), keywords(Expr(:call, args...)))
    end
    # Whether `ex` gives the name `s` another value, or any name.
    renames(ex) = (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && (ex.args[1] isa Symbol || Meta.isexpr(ex.args[1], (:tuple, :(::))))
    # The name of an element in a generator is one of its own.
    parts(ex) = ex.head in (:generator, :filter) ? Any[k > 1 && Meta.isexpr(a, :(=), 2) ? a.args[2] : a for (k, a) in enumerate(ex.args)] :
        _jax_tuple_items(ex)
    given_names = IdDict{Any,Any}()    # Set{Symbol} for each `Expr`
    function assigns(ex, s)
        ex isa Expr || return false
        haskey(given_names, ex) || (given_names[ex] = _jax_rebound_names(ex)::Set{Symbol})
        s in given_names[ex]::Set{Symbol}
    end
    renaming = IdDict{Any,Bool}()
    assigns_any(ex) = ex isa Expr && !(ex.head in (:quote, :inert, :->, :function)) &&
        get!(() -> renames(ex) || any(assigns_any, parts(ex)), renaming, ex)
    # Whether a call in `ex` that is given the vector `s` may change its length: the host makes a
    # list of it then, and the text `2 * v` means another thing. So may a local function that
    # reads `s` around it, and one that is not seen.
    grows(ex, s, seen = Set{Symbol}()) = (s in names || haskey(assigned, s)) &&
        ex isa Expr && !(ex.head in (:quote, :inert, :->, :function)) &&
        (ex.head === :call && !_host_dot_call(ex) && (any(a -> a === s, ex.args) && may_grow(ex.args[1]) || grows_around(ex, s, seen)) ||
         any(a -> grows(a, s, seen), ex.args))
    function grows_around(ex, s, seen)
        head = ex.args[1]
        inside(params, body) = !(s in _jax_binder_names!(Set{Symbol}(), params)) && _jax_reads_name(body, s) && grows(body, s, seen)
        for a in ex.args
            Meta.isexpr(a, (:->, :function), 2) && inside(a.args...) && return true
            a isa Symbol && haskey(bodies, a) && !(a in seen) || continue
            push!(seen, a)
            any(((params, body),) -> inside(params, body) || grows_through(body, s, seen), bodies[a]) && return true
        end
        f = callee(head)
        f isa Union{_JaxLambda,_HostLocalFunction} ? inside(Expr(:tuple, f.params...), f.body) : unseen(head) && !private(s)
    end
    # Whether no function that is not seen here can have the vector `s`: `source` makes it, and
    # neither gives it to another function or value nor to another name.
    privates = Dict{Symbol,Bool}()
    private(s) = get!(privates, s) do
        !(s in names) && all(v -> v !== nothing && new_array(v), assigned[s]) && !given_away(source, s, true)
    end
    new_array(v) = v isa Expr && (v.head in (:vect, :comprehension, :typed_comprehension) || _host_dot_call(v) ||
        v.head === :ref && callee(v.args[1]) isa Type ||
        v.head === :call && (Meta.isexpr(v.args[1], :curly) || callee(v.args[1]) isa Type || any(g -> g === callee(v.args[1]), _HOST_NEW_ARRAYS)))
    # `read`: `ex` stands where a vector is only read, or where nothing takes its value.
    function given_away(ex, s, read)
        ex === s && return !read
        ex isa Expr && !(ex.head in (:quote, :inert)) || return false
        within(list, read) = any(a -> given_away(a, s, read), list)
        args = ex.args
        if ex.head in (:->, :function) || ex.head === :(=) && Meta.isexpr(args[1], (:call, :where))
            # A vector that the function makes, or one around it.
            inner = get(_jax_named_values!(Dict{Symbol,Vector{Any}}(), args[2]), s, ())
            return length(inner) == length(assigned[s]) ? given_away(args[2], s, true) : _jax_reads_name(ex, s)
        end
        ex.head in (:block, :if, :elseif, :&&, :||) && return within(args[1:end-1], ex.head !== :if && ex.head !== :elseif || read) ||
            !isempty(args) && given_away(last(args), s, read)
        ex.head === :for && return within((a.args[2] for a in (Meta.isexpr(args[1], :block) ? args[1].args : args[1:1]) if a isa Expr), true) ||
            given_away(args[2], s, true)
        ex.head in (:while, :return, :ref) && return within(args, true)
        (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex)) && length(args) == 2 &&
            return given_away(args[1], s, true) || given_away(args[2], s, ex.head !== :(=))
        ex.head in (:generator, :filter) && return given_away(args[1], s, ex.head === :filter) ||
            within((Meta.isexpr(a, :(=), 2) ? a.args[2] : a for a in args[2:end]), true)
        ex.head in (:kw, :macrocall) && return within(args[2:end], read)
        ex.head === :parameters && return within(args, read)
        _host_dot_call(ex) && return within(ex.head === :. ? args[2].args : args[2:end], true)
        if ex.head === :call
            f = callee(args[1])
            any(g -> g === f, _HOST_READERS) && return within(args[2:end], true)
            length(args) > 2 && any(g -> g === f, (+, -, *, /, ==, <, >, <=, >=)) && return within(args[2:end], true)
            length(args) > 1 && any(g -> g === f, _HOST_LENGTH_CHANGES) && return given_away(args[2], s, read) || within(args[3:end], false)
        end
        within(args, false)
    end
    # `more(t) = add!(t)` for a local `add!` that changes the length of `s`.
    grows_through(ex, s, seen) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
        (ex.head === :call && grows_around(ex, s, seen) || any(a -> grows_through(a, s, seen), ex.args))
    growing = IdDict{Any,Bool}()
    function may_grow(head, callee = callee, bodies = bodies)
        head isa Symbol && haskey(bodies, head) && return _host_reached!(growing, bodies[head]) do
            any(((_, body),) -> grows_within(body, callee, bodies), bodies[head])
        end
        Meta.isexpr(head, (:->, :function), 2) && return grows_within(head.args[2], callee, bodies)
        f = callee(head)
        any(g -> g === f, _HOST_LENGTH_CHANGES) && return true
        f isa Union{_JaxLambda,_HostLocalFunction} && return grows_within(f.body, callee, bodies)
        f isa Function || return !(f isa Type)
        _host_reached!(growing, f) do
            any(((_, body, mod, _, captures),) -> grows_within(body, _jax_source_callee(mod, captures), Dict{Symbol,Vector{Any}}()),
                _jax_recorded_sources(f))
        end
    end
    grows_within(ex, callee, bodies) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
        (ex.head === :call && !_host_dot_call(ex) && may_grow(ex.args[1], callee, bodies) ||
         any(a -> grows_within(a, callee, bodies), ex.args))
    # A generator computes its elements in the call that takes it, and `zip` hands them on.
    lazy(a) = Meta.isexpr(a, (:generator, :flatten)) || Meta.isexpr(a, :call) && any(f -> f === callee(a.args[1]), (zip, enumerate, pairs))
    made(a) = a isa Expr && !(a.head in (:->, :function, :quote, :inert, :$)) && !lazy(a) &&
        !(Meta.isexpr(a, :call, 2) && a.args[1] === :Ref && a.args[2] isa Symbol)
    # The blocks that this pass makes: names, and what they are for. Where one is an operand, its
    # names come first in the block of the whole.
    blocks = Base.IdSet{Any}()
    block(bindings, ex) = (b = Expr(:block, bindings..., ex); push!(blocks, b); b)
    # Takes the names of `a` out of it.
    function opened!(bindings, a, inside = identity)
        a in blocks || return a
        _each(b -> push!(bindings, Expr(:(=), b.args[1], inside(b.args[2]))), a.args[1:end-1])
        a.args[end]
    end
    range(a) = Meta.isexpr(a, :call) && _jax_colon_name(a.args[1])
    seen_through(f, a) = _jax_through_views(f, a, callee)
    bind!(bindings, a) = (push!(bindings, Expr(:(=), _jax_unused_name(symbols, _JAX_ARGUMENT_VALUE), a)); last(bindings).args[1])
    # `ex` with names for those of its operands that `needed` or a later one asks for.
    # `fused`: the operands of all the dotted calls in one loop.
    function ordered(ex, needed = _ -> false; fused = false, kept = ())
        operands, bindings, k = Any[], Any[], 0
        _host_operands(a -> (push!(operands, a); a), ex; fused)
        n = length(operands) - 1
        whole = nothing
        # An index outside the brackets has no `end`.
        inside(a, at) = ex.head === :ref && at > 1 ? _jax_without_end(a, whole, at - 1, n) : a
        function name(a, late, wanted, at)
            a isa Symbol && return any(b -> assigns(b, a) || !(a in kept) && grows(b, a), late) ? bind!(bindings, a) : a
            if lazy(a)
                # The host has one text for the function `h` in `sum(h(q) for q in x; init = (h = g; 0.0))`.
                f = findfirst(h -> any(b -> assigns(b, h), late) && _jax_reads_name(a, h), collect(keys(bodies)))
                f === nothing || _jax_error("`", ex, "` calls `", collect(keys(bodies))[f], "`, which another argument gives another value: name that argument first")
                return _jax_generator_sources(b -> seen_through(c -> name(c, late, wanted, at), b), a)
            end
            made(a) && wanted || return a
            range(a) ? Expr(:call, a.args[1], Any[name(inside(b, at), late, wanted, at) for b in a.args[2:end]]...) : bind!(bindings, inside(a, at))
        end
        result = _host_operands(ex; fused) do a
            k += 1
            late = operands[k+1:end]
            wanted = needed(a) || any(effects, late) || any(assigns_any, late)
            b = name(opened!(bindings, a, b -> inside(b, k)), late, wanted, k)
            k == 1 && (whole = b)
            b
        end
        isempty(bindings) ? ex : block(bindings, result)
    end
    function call(ex)
        f = ex.args[1]
        positional = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end])
        # `f(a, b...)`: which arguments those are is not known.
        several = something(findfirst(a -> Meta.isexpr(a, :...), positional), length(positional) + 1)
        value(a) = Meta.isexpr(a, :...) ? a.args[1] : Meta.isexpr(a, :kw, 2) ? a.args[2] : a
        written = Any[value(a) for (k, a) in enumerate(positional) if k < several ? k in places(f) : any(>=(several), places(f))]
        append!(written, Any[value(a) for a in keywords(ex) if keyword_written(f, a)])
        read = Emission.all_symbols!(Set{Symbol}(), Expr(:block, written...))
        given(a) = made(a) && (any(w -> w === a, written) || any(n -> _jax_reads_name(a, n), read))
        some = false
        isempty(written) || _host_operands(a -> (some |= given(a); a), ex)
        # A store in `init` can make a private copy on the host. Name the
        # store in order with the iterator inputs, before constructing a
        # Python iterator (such as zip) that holds the writable array.
        generator = length(positional) == 1 && Meta.isexpr(only(positional), :generator) &&
            haskey(_JAX_GENERATOR_REDUCTIONS, callee(f))
        needed(a) = generator && a !== only(positional) && effects(a) ||
            some && (any(w -> w === a, written) || !isempty(Emission.all_symbols!(Set{Symbol}(), a)))
        # `push!(v, h(x))` changes `v` after the call.
        longer = !isempty(positional) && any(g -> g === callee(f), _HOST_LENGTH_CHANGES) ? positional[1:1] : ()
        ordered(ex, needed; kept = Tuple(a for a in (written..., longer...) if a isa Symbol))
    end
    # Whether `ex` may put another value in place of `whole`, an entry `rows[1]` of a list, as
    # `rows[1] = q` does, itself or in a function that has the list. Where that is not known, it may:
    # the entry gets a name then. `direct`: the names of the list, `loose`: those of what may have
    # the list in it, or be a view of it. A store through one of these may be into the list.
    parameters = Set{Symbol}()
    _each(list -> _each(((params, _),) -> _jax_binder_names!(parameters, params), list), values(bodies))
    outermost = (; callee, bodies, assigned, own = union(Set{Symbol}(names), parameters))
    function list_names(whole)
        root, path = steps(whole, outermost)
        direct = Set{Symbol}(root isa Symbol ? (root,) : ())
        while !(root isa Symbol)
            Meta.isexpr(root, (:., :ref)) || return nothing
            root = root.args[1]
        end
        loose = Set{Symbol}(isempty(direct) ? (root,) : ())
        (path, more_names!(direct, loose, source, path)..., root in names)
    end
    function replaces(ex, whole)
        found = list_names(whole)
        found === nothing && return effects(ex)
        path, direct, loose, outside = found
        replaced(ex, direct, loose, path, outermost, outside, Set{Any}())
    end
    # `rows` and `[1, 2]` of `rows[1][2]`, `nothing` for an index whose number is not known here.
    fixed(i, place) = i isa Integer ? i : i isa Symbol && !(i in place.own) && length(get(place.assigned, i, ())) == 1 &&
        only(place.assigned[i]) isa Integer ? only(place.assigned[i]) : nothing
    function steps(ex, place = outermost)
        path = Any[]
        while Meta.isexpr(ex, :ref)
            pushfirst!(path, length(ex.args) == 2 ? fixed(ex.args[2], place) : nothing)
            ex = ex.args[1]
        end
        ex, path
    end
    # Whether the value `v` may have the list in it. `rows[1]` is an entry, and so is each `q` of `q in rows`.
    function has_list(v, direct, loose, path)
        again(a) = has_list(a, direct, loose, path)
        v isa Symbol && return v in direct || v in loose
        v isa Expr && !(v.head in (:quote, :inert, :->, :function)) || return false
        v.head === :ref && return !(v.args[1] isa Symbol && v.args[1] in direct && length(path) < 2) && again(v.args[1])
        v.head in (:generator, :filter) && return again(v.args[1])
        v.head === :call && _any_of(g -> g === callee(v.args[1]), _HOST_READERS) &&
            return _any_of(a -> a isa Expr ? again(a) : a in loose, v.args[2:end])
        _any_of(again, v.head in (:call, :kw) ? v.args[2:end] : _jax_tuple_items(v))
    end
    entries_only(v, direct, path) = length(path) < 2 && (v isa Symbol ? v in direct :
        Meta.isexpr(v, :call) && _any_of(g -> g === callee(v.args[1]), (zip, enumerate, pairs)) &&
            _all_of(a -> a isa Symbol && !(a in direct) || entries_only(a, direct, path), v.args[2:end]))
    function more_names!(direct, loose, body, path)
        given = Tuple{Vector{Symbol},Any,Bool}[]
        function collect!(ex)
            ex isa Expr && !(ex.head in (:quote, :inert)) || return
            over = ex.head in (:for, :generator, :filter)
            for (k, a) in enumerate(ex.args)
                iterated = over && (ex.head === :for ? k == 1 : k > 1)
                for b in (iterated && Meta.isexpr(a, :block) ? a.args : (a,))
                    if Meta.isexpr(b, :(=), 2) && !Meta.isexpr(b.args[1], (:ref, :call, :where)) && !(ex.head === :tuple)
                        push!(given, (sort!(collect(_jax_binder_names!(Set{Symbol}(), b.args[1]))), b.args[2], iterated))
                        iterated ? collect!(b.args[2]) : nothing
                    end
                    iterated && Meta.isexpr(b, :(=), 2) || collect!(b)
                end
            end
        end
        collect!(Expr(:block, body))
        while true
            n = length(direct) + length(loose)
            for (list, v, iterated) in given
                if !iterated && v isa Symbol && length(list) == 1 && (v in direct || only(list) in direct)
                    push!(direct, v, only(list))
                elseif !(iterated && entries_only(v, direct, path)) && has_list(v, direct, loose, path)
                    union!(loose, list)
                end
            end
            length(direct) + length(loose) == n && return direct, loose
        end
    end
    # `place`: the functions and values that names have where `ex` stands. `outside`: the list came from
    # the caller, whose functions may have it too.
    function replaced(ex, direct, loose, path, place, outside, seen)
        ex isa Expr && !(ex.head in (:quote, :inert)) || return false
        again(a) = replaced(a, direct, loose, path, place, outside, seen)
        has(a) = has_list(a, direct, loose, path)
        # The body of a function whose parameters `d` are the list and `l` may have it.
        function within(params, body, d = (), l = ())
            shadow = _jax_binder_names!(Set{Symbol}(), params)
            D, L = more_names!(union(Set{Symbol}(d), setdiff(direct, shadow)), union(Set{Symbol}(l), setdiff(loose, shadow)), body, path)
            key = (objectid(body), D, L)
            key in seen && return false
            push!(seen, key)
            replaced(body, D, L, path, place, outside, seen)
        end
        ex.head in (:->, :function) && return length(ex.args) == 2 && within(ex.args[1], ex.args[2])
        ex.head === :do && return again(Expr(:call, ex.args[1].args[1], ex.args[2], ex.args[1].args[2:end]...))
        if (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex)) && length(ex.args) == 2
            _any_of(t -> stored_above(t, has, direct, loose, path, _jax_dotted_store(ex), place), _jax_targets(ex.args[1])) && return true
        elseif ex.head === :call || _host_dot_call(ex)
            dotted = _host_dot_call(ex)
            head, args = bare(ex.args[1]), ex.head === :. ? ex.args[2].args : ex.args[2:end]
            given = filter(a -> !Meta.isexpr(a, (:parameters, :kw)), args)
            options = Tuple{Symbol,Any}[a isa Symbol ? (a, a) : (a.args[1], a.args[2]) for a in keywords(Expr(:call, args...))]
            # Whether an argument is the list, or may have it: `f.(rows)` gives `f` the entries.
            is_list(a) = !dotted && a isa Symbol && a in direct
            may(a) = !is_list(a) && !(dotted && entries_only(a, direct, path)) && has(a)
            any_list = _any_of(a -> is_list(a) || may(a), given) || _any_of(((_, a),) -> is_list(a) || may(a), options)
            any_list && _any_of(a -> Meta.isexpr(a, :...), args) && effects(ex) && return true
            # The parameters that are the list, and those that may have it, `nothing` where that is not known.
            function named(params, test)
                at = findall(test, given)
                _all_of(k -> k <= length(params) && params[k] isa Symbol, at) || return nothing
                Symbol[Symbol[params[k] for k in at]; Symbol[n for (n, a) in options if test(a)]]
            end
            function inside(params, body, names)
                d, l = named(names, is_list), named(names, may)
                d === nothing || l === nothing || within(params, body, d, l)
            end
            f, local_bodies = place.callee(head), place.bodies
            functions = head isa Symbol && haskey(local_bodies, head) ? local_bodies[head] :
                Meta.isexpr(head, (:->, :function), 2) ? [(head.args[1], head.args[2])] : ()
            if !isempty(functions)
                _any_of(((params, body),) -> inside(params, body, _jax_parameters(params)), functions) && return true
            elseif f isa Union{_JaxLambda,_HostLocalFunction}
                # Its body has the names of another place.
                around = setdiff(Emission.all_symbols!(Set{Symbol}(), f.body), f.params)
                outside && !isempty(written_names(f.body, around)) && return true
                d, l = named(f.params, is_list), named(f.params, may)
                any_list && (d === nothing || l === nothing || replaced_in(f, f isa _JaxLambda ? (f.params, f.body, f.source_module, nothing, f.source_captures) : (f.params, f.body, f.mod, nothing, nothing), d, l, path, seen)) && return true
            elseif f isa Function && any_list && !_any_of(g -> g === f, _HOST_READERS) && !_any_of(g -> g === f, (push!, append!, sizehint!))
                sources = collect(_jax_recorded_sources(f))
                isempty(sources) && (writes(head) || _host_named_writer(nameof(f))) && return true
                _any_of(sources) do s
                    d, l = named(collect(Any, s[1]), is_list), named(collect(Any, s[1]), may)
                    d === nothing || l === nothing || replaced_in(f, s, d, l, path, seen)
                end && return true
            elseif !(f isa Union{Function,Type})
                (any_list || outside) && return true
            end
            # A function that the call is given may get the list from it.
            any_list && calls_given(head, args) && return true
            for a in Any[given; last.(options)]
                if a isa Symbol && haskey(local_bodies, a) || Meta.isexpr(a, (:->, :function), 2)
                    _any_of(a isa Symbol ? local_bodies[a] : [(a.args[1], a.args[2])]) do (params, body)
                        within(params, body, (), any_list ? _jax_binder_names!(Set{Symbol}(), params) : ())
                    end && return true
                elseif any_list && a isa Symbol && !(a in direct) && !(a in loose) && place.callee(a) isa Function
                    isempty(places(a)) || return true
                end
            end
        end
        _any_of(again, _jax_tuple_items(ex))
    end
    # In a recorded source of `f`, whose parameters `d` are the list and `l` may have it.
    function replaced_in(f, (params, body, mod, _, captures), d, l, path, seen)
        isempty(d) && isempty(l) && return false
        D, L = more_names!(Set{Symbol}(d), Set{Symbol}(l), body, path)
        key = (objectid(body), D, L)
        key in seen && return false
        push!(seen, key)
        inside, own = Dict{Symbol,Vector{Any}}(), Set{Symbol}(n for n in params if n isa Symbol)
        _host_each_function(body) do name, inner, b
            push!(get!(() -> Any[], inside, name), (inner, b))
            _jax_binder_names!(own, inner)
        end
        place = (; callee = _jax_source_callee(mod, captures), bodies = inside, own,
                 assigned = _jax_named_values!(Dict{Symbol,Vector{Any}}(), body))
        replaced(body, D, L, path, place, false, seen)
    end
    # Whether a store into `target` replaces what is at `path`. `rows[1] .= a` fills the row that is there.
    function stored_above(target, has, direct, loose, path, dotted, place)
        Meta.isexpr(target, (:ref, :.)) || return dotted && target isa Symbol && (target in direct || target in loose)
        target.head === :. && return has(target.args[1])
        root, own = steps(target, place)
        root isa Symbol && !(root in direct) && return root in loose
        root isa Symbol || return has(root)
        n = length(own)
        n <= length(path) && !(dotted && n == length(path) && last(own) !== nothing) &&
            _all_of(k -> own[k] === nothing || path[k] === nothing || own[k] == path[k], 1:n)
    end
    # Whether `ex`, or a local function that it calls, puts an entry that is there into another
    # place of the list, as in `rows[1], rows[2] = rows[2], rows[1]`. The store after it would
    # be one into a copy of the entry.
    function moves_entry(ex, whole)
        found = list_names(whole)
        found === nothing && return false
        path, direct, loose = found
        of_list(a) = Meta.isexpr(a, :ref) ? of_list(a.args[1]) : a isa Symbol && (a in direct || a in loose)
        entries = Set{Symbol}()
        taken(v) = v isa Symbol ? v in entries : v isa Expr && !(v.head in (:quote, :inert, :->, :function)) && !new_array(v) &&
            (Meta.isexpr(v, :ref) && of_list(v) || _any_of(taken, v.head === :call ? v.args[2:end] : _jax_tuple_items(v)))
        while true
            n = length(entries)
            _each(((name, list),) -> _any_of(taken, list) && push!(entries, name), assigned)
            length(entries) == n && break
        end
        called = Set{Symbol}()
        puts(a) = a isa Expr && !(a.head in (:quote, :inert, :->, :function)) &&
            (Meta.isexpr(a, :(=), 2) && _any_of(t -> Meta.isexpr(t, :ref) && of_list(t), _jax_targets(a.args[1])) && taken(a.args[2]) ||
             Meta.isexpr(a, :call) && a.args[1] isa Symbol && haskey(bodies, a.args[1]) && !(a.args[1] in called) &&
             (push!(called, a.args[1]); _any_of(((_, body),) -> puts(body), bodies[a.args[1]])) ||
             _any_of(puts, a.args))
        puts(ex)
    end
    # What is written to: its indices are operands, and it is no value itself.
    target(ex) = Meta.isexpr(ex, (:ref, :tuple, :., :(::))) ? with_args(ex, map(target, ex.args)) : walk(ex)
    # Julia takes the right side of `v[i] = a` first, and the index of `v[i] += a` and `v[i] .= a`.
    # It takes `rows[i]` before `a` in `rows[i][end] = a` too.
    function store(ex)
        left, value = ex.args
        # `v .= (v = a; 1.0)` and `v[1:2] .= (v = a; 1.0)` store into the array that `v` was before.
        root = first(steps(left))
        if startswith(String(ex.head), '.') && root isa Symbol && assigns(value, root)
            before = Any[]
            kept = bind!(before, root)
            under(a) = a === root ? kept : Expr(:ref, under(a.args[1]), a.args[2:end]...)
            stored = store(Expr(ex.head, under(left), value))
            return Expr(:block, before..., (Meta.isexpr(stored, :block) ? stored.args : Any[stored])...)
        end
        Meta.isexpr(left, :ref) || return ex
        moving(a) = effects(a) || assigns_any(a)
        moving(left) || moving(value) || return ex
        # `rows[i][j] = a` has the index `i` before `j`.
        levels, whole = Expr[], left
        while Meta.isexpr(whole, :ref)
            pushfirst!(levels, whole)
            whole = whole.args[1]
        end
        bindings, head, plain = Any[], String(ex.head), ex.head === :(=)
        updated = !plain && ex.head !== Symbol(".=")
        early = plain && any(i -> _kernel_mentions(i, :end), left.args[2:end]) ? levels[1:end-1] : Expr[]
        late = Any[i for level in levels for i in level.args[2:end]]
        for (l, level) in enumerate(levels)
            indices = level.args[2:end]
            n = length(indices)
            first_here = !plain || l <= length(early)
            plain && l == length(early) + 1 && any(moving, late) && (made(value) || value isa Symbol) &&
                (value = bind!(bindings, opened!(bindings, value)))
            for k in 1:n
                popfirst!(late)
                after = first_here ? Any[late; value] : late
                i = opened!(bindings, indices[k], b -> _jax_without_end(b, whole, k, n))
                wanted = any(moving, after) || (updated || l <= length(early)) && effects(i)
                # `v[i] += a` reads the name `i` once more for the store.
                again = indices[k] isa Symbol && level === left && updated && !startswith(head, '.')
                index(a) = wanted && made(a) || a isa Symbol && !again && any(b -> assigns(b, a), after) ? bind!(bindings, a) : a
                wanted && (i = _jax_without_end(i, whole, k, n))
                indices[k] = range(i) ? Expr(:call, i.args[1], map(index, i.args[2:end])...) : index(i)
            end
            whole = Expr(:ref, whole, indices...)
            # `rows[1][2] += a` stores into the row that is there before `a`, which may put another one there.
            (l == length(levels) - 1 && (!plain || !isempty(early)) || l == length(levels) && startswith(head, '.') && last(last(steps(whole))) !== nothing) &&
                replaces(value, whole) && (moves_entry(value, whole) && _jax_error("`", ex, "` stores into an entry that its right side moves: compute the right side first");
                                           whole = bind!(bindings, whole))
        end
        left = whole
        if updated && moving(value)
            # `v[1] += f(v)` reads `v[1]` before the call.
            old = bind!(bindings, left)
            value = Expr(:call, Symbol(head[1:prevind(head, end)]), old, value)
            head = startswith(head, '.') ? ".=" : "="
        end
        isempty(bindings) ? ex : Expr(:block, bindings..., Expr(Symbol(head), left, value))
    end
    with_args(ex, args) = all(((a, b),) -> a === b, _zip(args, ex.args)) ? ex : Expr(ex.head, args...)
    function walked(ex; fused = false)
        operands, k = Any[], 0
        _host_operands(a -> (push!(operands, a); a), ex; fused)
        done = _vector(walk, Any, operands)
        all(((a, b),) -> a === b, _zip(done, operands)) ? ex : _host_operands(_ -> done[k += 1], ex; fused)
    end
    finished = Base.IdSet{Any}()
    function walk(ex)
        ex isa Expr || return ex
        (ex.head in (:quote, :inert) || ex in finished) && return ex
        if ex.head === :do && length(ex.args) == 2 && Meta.isexpr(ex.args[1], :call)
            # `f(a) do t; ...; end` is `f(t -> ..., a)`.
            inner, given = ex.args[1], walk(ex.args[2])
            push!(finished, given)
            options = filter(a -> Meta.isexpr(a, :parameters), inner.args)
            whole = walked(Expr(:call, inner.args[1], options..., given, filter(a -> !Meta.isexpr(a, :parameters), inner.args[2:end])...))
            named = call(whole)
            last_call = named === whole ? whole : last(named.args)
            back = Expr(:do, Expr(:call, filter(a -> a !== given, last_call.args)...), given)
            return named === whole ? back : block(named.args[1:end-1], back)
        elseif ex.head === :call
            head = walk(ex.args[1])
            head === ex.args[1] || (ex = Expr(:call, head, ex.args[2:end]...))
            _host_dot_call(ex) && return ordered(walked(ex; fused = true); fused = true)
            ex = walked(ex)
            # `v |> f` is `f(v)`.
            ex.args[1] === :|> && length(ex.args) == 3 && !_symbol_in(ex.args[3], names) && effects(ex) &&
                return call(Expr(:call, ex.args[3], ex.args[2]))
            return call(ex)
        elseif _host_dot_call(ex)
            head = walk(ex.args[1])
            return ordered(walked(head === ex.args[1] ? ex : Expr(:., head, ex.args[2]); fused = true); fused = true)
        elseif ex.head in _HOST_OPERANDS
            return ordered(walked(ex))
        elseif ex.head in (:->, :function) || ex.head === :(=) && Meta.isexpr(ex.args[1], (:call, :where, :(::)))
            # `f(w) = ...` is no call.
            return with_args(ex, Any[k == 1 ? a : walk(a) for (k, a) in enumerate(ex.args)])
        elseif (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head) || _jax_dotted_store(ex)) && length(ex.args) == 2
            return store(with_args(ex, Any[target(ex.args[1]), walk(ex.args[2])]))
        end
        viewed = ex.head === :macrocall && _jax_macro_name(ex) === Symbol("@view")
        with_args(ex, Any[viewed ? target(a) : walk(a) for a in ex.args])
    end
    walk(source)
end
const _HOST_LENGTH_CHANGES = (push!, append!, pushfirst!, prepend!, insert!, pop!, popfirst!, deleteat!, splice!, resize!, empty!,
                              filter!, unique!, keepat!)
const _HOST_OPERANDS = (:tuple, :vect, :ref, :vcat, :hcat, :typed_vcat, :typed_hcat, :hvcat, :string)
# `ex` with what `f` gives for each operand, which it is called with in the order in which Julia
# evaluates them (`_host_operand_places`). `fused`: with those of the dotted calls in it.
function _host_operands(f, ex; fused = false, dotted = false)
    keyword(a) = Meta.isexpr(a, ex.head === :tuple ? (:kw, :(=)) : :kw, 2)
    function operand(a)
        keyword(a) && return Expr(a.head, a.args[1], operand(a.args[2]))
        # `(; a)` is `(; a = a)`, and `(; r.a)` is `(; a = r.a)`.
        named(b, name) = (c = f(b); c === b ? b : Expr(:kw, name, c))
        Meta.isexpr(a, :parameters) && return Expr(:parameters, Any[b isa Symbol ? named(b, b) :
                                                                    Meta.isexpr(b, :., 2) && b.args[2] isa QuoteNode ? named(b, b.args[2].value) :
                                                                    Meta.isexpr(b, :kw, 2) ? Expr(:kw, b.args[1], operand(b.args[2])) :
                                                                    operand(b) for b in a.args]...)
        Meta.isexpr(a, (:row, :...)) && return Expr(a.head, map(operand, a.args)...)
        fused && _host_dot_call(a) ? _host_operands(f, a; fused) : f(a)
    end
    if ex.head === :. && fused
        inner = _host_operands(f, Expr(:call, ex.args[1], ex.args[2].args...); fused, dotted = true)
        return Expr(:., ex.args[1], Expr(:tuple, inner.args[2:end]...))
    end
    args = Any[ex.args...]
    _each(k -> args[k] = operand(ex.args[k]), _host_operand_places(ex; dotted))
    Expr(ex.head, args...)
end
# The places in `ex.args` of its operands, in the order in which Julia evaluates them. With a
# keyword a call reads last the arguments that are only names (`Emission.call_order`); of these a
# dotted call reads a field `p.a` with the others, and it takes its keywords after those. From
# Julia 1.14 on it also reads the splat `p.a...` with the others.
function _host_operand_places(ex; dotted = false)
    places = collect(Int, (ex.head === :call ? 2 : 1):length(ex.args))
    of(test) = filter(k -> test(ex.args[k])::Bool, places)
    parameters = of(a -> Meta.isexpr(a, :parameters))
    ex.head === :call || return Int[of(a -> !Meta.isexpr(a, :parameters)); parameters]
    keywords, positional = of(a -> Meta.isexpr(a, :kw)), of(a -> !Meta.isexpr(a, (:kw, :parameters)))
    isempty(keywords) && isempty(parameters) && return positional
    if dotted
        name(a) = a isa Symbol || Meta.isexpr(a, :..., 1) && (name(a.args[1]) ||
            VERSION < v"1.14-" && Meta.isexpr(a.args[1], :., 2) && a.args[1].args[1] isa Symbol)
        return Int[filter(k -> !name(ex.args[k]), positional); keywords; parameters; filter(k -> name(ex.args[k]), positional)]
    end
    listed = Int[positional; keywords]
    _each(k -> append!(listed, fill(k, length(ex.args[k].args))), parameters)
    unique(listed[Emission.call_order(ex.args[2:end])])
end
# `f.(a, b)` and `a .+ b`.
_host_dot_call(ex) = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) ||
    Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && _jax_dotted_operator(ex.args[1])
# Whether `body` may change something from outside it by a function of Julia without a recorded
# source, as `get!(d, k, v)` and `pop!(v)` do, or by a function that does.
function _host_changes(body, callee, memo)
    values = _jax_named_values!(Dict{Symbol,Vector{Any}}(), body)
    # What `body` makes is its own. Another call may return its argument. `around` are the names
    # in `body` whose value may come from outside.
    around, found = Set{Symbol}(), false
    function outside(a)
        a isa Symbol && return haskey(values, a) ? a in around : !(callee(a) isa Union{Function,Type,Module})
        a isa Expr && !(a.head in (:quote, :inert, :->, :function)) || return false
        a.head in (:ref, :.) && !isempty(a.args) && return outside(a.args[1])
        a.head === :call && (Meta.isexpr(a.args[1], :curly) || callee(a.args[1]) isa Type ||
                             any(g -> g === callee(a.args[1]), _HOST_NEW_ARRAYS)) && return false
        any(outside, a.head === :call ? a.args[2:end] : a.args)
    end
    function find_around!()
        found && return
        found = true
        while true
            more = Symbol[n for (n, list) in values if !(n in around) && any(v -> v === nothing || outside(v), list)]
            isempty(more) && return
            union!(around, more)
        end
    end
    function changes(ex)
        ex isa Expr && !(ex.head in (:quote, :inert)) || return false
        if ex.head === :call && !_host_dot_call(ex)
            head = ex.args[1]
            f, name = callee(head), head isa Symbol ? head : head isa GlobalRef ? head.name :
                Meta.isexpr(head, :., 2) && head.args[2] isa QuoteNode && head.args[2].value isa Symbol ? head.args[2].value : :other
            changing = f isa Function && !isempty(_jax_recorded_sources(f)) ? _host_function_changes(f, memo) :
                _host_named_writer(name) && (f === nothing || _jax_written_position(f) == 0)
            changing && (find_around!(); any(outside, ex.args[2:end])) && return true
        end
        any(changes, ex.args)
    end
    changes(body)
end
# Functions of a vector that neither keep nor return it.
const _HOST_READERS = (length, size, sum, prod, maximum, minimum, extrema, first, last, isempty, axes, eachindex, firstindex, lastindex,
                       argmax, argmin, findmax, findmin, copy, deepcopy, similar, collect, sort, reverse, cumsum)
const _HOST_NEW_ARRAYS = (copy, deepcopy, similar, zeros, ones, fill, trues, falses, collect)
_host_function_changes(f, memo) = _host_reached!(memo, f) do
    any(_jax_recorded_sources(f)) do (names, body, mod, _, captures, others)
        around = _jax_source_callee(mod, captures)
        _host_changes(body, head -> head isa Symbol && (head in names || head in others) ? nothing : around(head), memo)
    end
end
# `!flag` writes nothing.
_host_named_writer(name::Symbol) = name !== :! && endswith(String(name), '!')
# `memo[key]`, or else what `f()` finds, which may ask for `key` again: that is not found then. A
# function that was asked in between was told so too, so its `false` holds only where `key` is `false`.
function _host_reached!(f, memo::IdDict{Any,Bool}, key)
    haskey(memo, key) && return memo[key]
    memo[key] = false
    f() || return false
    filter!(last, memo)
    memo[key] = true
end
# Calls `f` with the name, the parameters and the body of each function that `ex` names.
function _host_each_function(f, ex)
    ex isa Expr || return
    ex.head in (:quote, :inert) && return
    if ex.head in (:(=), :function) && length(ex.args) == 2
        left, right = ex.args
        Meta.isexpr(left, :call) && left.args[1] isa Symbol ? f(left.args[1], Expr(:tuple, left.args[2:end]...), right) :
            left isa Symbol && Meta.isexpr(right, (:->, :function), 2) && f(left, right.args[1], right.args[2])
    end
    _each(a -> _host_each_function(f, a), ex.args)
end
# `lhs = a` or `lhs = view(a, ...)`, one of whose names is read after a store
# through the other: the frame owns `a` first, so that the store reaches both.
function _host_own_shared!(ctx::_JaxContext, lhs, rhs = nothing)
    h, returned = ctx.host, nothing
    # `begin a = v; b = g!(u); f(a, b) end` is the call `f(v, g!(u))` (`_host_named_arguments`),
    # and `a` is `v` in it.
    rhs = _jax_last_value(rhs)
    function outside(a, s)
        haskey(ctx.locals, s) && return s
        k = findfirst(((l, _),) -> l.part === s && l.kind === :same && haskey(ctx.locals, l.whole), a.missed.steps)
        k === nothing ? s : first(a.missed.steps[k]).whole
    end
    for a::_JaxAddedStore in h.missed, (l::_JaxLink, _) in a.missed.steps
        # `lhs = rows[1]`, given to a function together with `rows`, whose arrays it writes.
        if a.call !== nothing && l.part === lhs && l.whole !== lhs && l.kind === :entry && haskey(ctx.locals, l.whole)
            rows = ctx.locals[l.whole]
            _jax_translation_only(rows) || !_host_rows(rows.T) || rows.code in h.params || _host_own_deep!(ctx, l.whole)
            continue
        end
        # `lhs = f(v)` of a function that may give `v` back.
        if l.kind === :returned
            l.part === lhs && l.whole !== lhs && l.args[4] == objectid(rhs) || continue
            s = outside(a, l.whole)
            haskey(ctx.locals, s) || continue
            v = ctx.locals[s]
            _jax_translation_only(v) || !_host_is_numeric_array(v.T) || _host_listed(ctx, v.code) ||
                (returned = _host_own_together!(ctx, s))
            continue
        end
        # `lhs = (v, 1.0)` holds `v` itself.
        s = l.part === lhs && l.whole !== lhs && l.kind in (:same, :view, :flip, :shape) ? l.whole :
            l.whole === lhs && l.part !== lhs && l.kind === :field ? l.part : continue
        s = outside(a, s)
        haskey(ctx.locals, s) || continue
        v = ctx.locals[s]
        # NumPy copies a matrix that it reads as a vector.
        l.kind === :shape && !_host_flat(ctx, s) && continue
        _jax_translation_only(v) || !_host_is_numeric_array(v.T) || _host_listed(ctx, v.code) ||
            _host_own_together!(ctx, s)
    end
    returned
end
# A fresh Julia result can be a NumPy slice. Keep the actual argument
# itself, but give a replacement its own writable memory.
function _host_returned_array!(ctx, result, argument)
    _host_is_numeric_array(result.T) || return
    value = result.code
    _jax_emit!(ctx, value * " = " * value * " if " * value * " is " * argument.code *
               " else " * value * ".copy()")
    push!(ctx.host.safe, value)
end
# A store is about to go through local `s`, which is `owned` or else copied
# first. A name that shares its array and is read afterwards has to be one this
# frame writes through too. A parameter becomes one when the caller owns it
# (`_host_function_call` translates again); anything else has no host translation.
function _host_check_names!(ctx::_JaxContext, s::Symbol, owned::Bool)
    h = ctx.host
    for a::_JaxAddedStore in h.missed
        a.missed.written === s && a.call === nothing || continue
        name = _host_missing_name(a)
        haskey(ctx.locals, Symbol(name)) || continue
        # `v` itself, which a function writes that it is given to.
        a.name === s && isempty(a.missed.steps) && continue
        reader = get(ctx.locals, a.name, ctx.locals[Symbol(name)])
        _any_of(((l, _),) -> _jax_link_apart(ctx, l, a.missed.through), a.missed.steps) && continue
        # A function reads the array it captured, by the name that has it here.
        captured = isempty(a.missed.steps) ? nothing : first(last(a.missed.steps))
        captured !== nothing && captured.kind === :captured && haskey(ctx.locals, captured.part) && owned &&
            ctx.locals[captured.part].code in h.safe && !_host_apart(ctx, a) && continue
        if haskey(ctx.locals, a.name) && !(a.name === _jax_caller_name(name) && s in h.unclear)
            owned && (reader.code in h.safe || reader.T isa Type && reader.T <: Base.Iterators.Zip) &&
                !_host_apart(ctx, a) && continue
            if reader.code in h.params && !(reader.code in h.safe) && !_host_is_record(reader)
                _host_copying!(h, reader.code, :own)
                continue
            end
        end
        _jax_error("`", _host_shown(ctx, a.missed.site), "` writes into an array that `", name, "` shares, and `", name,
                   "` is read afterwards. NumPy keeps the two apart here, so this has no host translation",
                   _jax_where(ctx))
    end
end

# A store is about to go into an array that the collection `s` holds, after a copy of
# `s` and what it holds. An argument that has this array too is the caller's to own.
function _host_check_elements!(ctx::_JaxContext, s::Symbol)
    h = ctx.host
    for a::_JaxAddedStore in h.missed
        a.missed.written === s && a.missed.through && haskey(ctx.locals, a.name) || continue
        code = ctx.locals[a.name].code
        code in h.params || continue
        _any_of(((l, _),) -> _jax_link_apart(ctx, l, true), a.missed.steps) && continue
        code in h.deep || _host_is_record(ctx.locals[a.name]) || (_host_copying!(h, code, :deep); continue)
        a.name === _jax_caller_name(s) && _host_some_paths_error(ctx, s, a.missed.site)
        _jax_error("`", a.missed.site, "` writes into an array that the argument `", a.name, "` holds too. ",
                   "NumPy keeps the two apart here, so this has no host translation", _jax_where(ctx))
    end
end
_host_some_paths_error(ctx::_JaxContext, s::Symbol, site) =
    _jax_error("`", site, "` writes into the array that the caller gave as `", s, "` on some paths only: a loop, ",
               "branch or `let` before it gives `", s, "` another value, which NumPy keeps apart from that array ",
               "here. This has no host translation (rebind it once, before any write: `", s, " = copy(", s, ")`)",
               _jax_where(ctx))
# The array arguments among `names` that `body` gives another value on some of its paths
# only (in a loop, a branch or a `let`), or one that may be the array they have (`v =
# vec(v)`). The caller's array keeps a name of its own there, `_jax_caller_name`, by which
# the analysis of names finds the stores that reach it. An argument that `body` grows is a
# list on every path (`growing`).
#
# And the names that an expression other than a name gives an array which another name may
# have too, `r = l[1]`, with those that get it from them, `v = r`. A store behind each
# assignment (`_HOST_ASKING`) asks the analysis for them.
const _HOST_ASKING = QuoteNode(Symbol("a store that asks"))
function _host_rebound(names::Vector{Symbol}, inputs, body, callee, memo)
    rebound, unclear = Set{Symbol}(), Set{Symbol}()
    arrays = Set{Symbol}(n for (n, a) in _zip(names, inputs) if !_jax_translation_only(a) && _jax_is_array(a.T))
    # A list that grows after a rebinding can hold a row of the old list.
    # Keep the caller's name available for writes through that row.
    rows = Set{Symbol}(n for (n, a) in _zip(names, inputs) if n in arrays && _host_rows(a.T))
    setdiff!(arrays, setdiff(_host_grown((body,)), rows))
    given = Tuple{Symbol,Symbol}[]    # `v = r`
    symbols(target) = first(_host_targets((Expr(:(=), target, nothing),)))
    # Behind `r = l[1]`, on a path of its own: `l[1]` stays what it is on the other one.
    asking(targets) = Any[Expr(:if, _HOST_ASKING, Expr(:(=), Expr(:ref, s, 1), _HOST_ASKING)) for s in targets]
    assigned(ex) = ex.args[2] isa Symbol && ex.args[1] isa Symbol ? (push!(given, (ex.args[1], ex.args[2])); Any[]) :
        asking(symbols(ex.args[1]))
    ask(ex, path) = begin
        ex isa Expr && !(ex.head in (:quote, :inert, :->, :function, :generator, :comprehension)) || return ex
        Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :call) && return ex
        if ex.head in (:for, :let)
            stores = Any[]
            for b in (Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1])
                Meta.isexpr(b, :(=), 2) && _push_each!(stores, ex.head === :for ? asking(symbols(b.args[1])) : assigned(b))
            end
            return Expr(ex.head, ex.args[1], Expr(:block, stores..., ask(ex.args[2], true)))
        end
        inner = path || ex.head in (:if, :elseif, :while, :&&, :||)
        asked = Expr(ex.head, Any[ask(a, inner) for a in ex.args]...)
        length(ex.args) == 2 && (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) || return asked
        path && union!(rebound, intersect(symbols(ex.args[1]), arrays))
        # `v += y` makes a new array.
        stores = ex.head === :(=) ? assigned(ex) : Any[]
        isempty(stores) ? asked : Expr(:block, asked, stores..., ex.args[1])
    end
    asked = ask(body, false)
    # Only an argument's name that gets another value, or another name for its array, asks.
    changed, _, nested = _host_targets((body,))
    for n in intersect(changed, arrays)
        # A shallow copy owns the list but still shares the arrays. Keep
        # the caller's argument in scope when a nested store could reach it,
        # even if it is now an entry rather than the list itself.
        n in rows || n in nested || continue
        push!(rebound, n)
    end
    isdisjoint(arrays, changed) && !any(g -> last(g) in arrays, given) && return rebound, unclear
    types = Dict{Symbol,Any}()
    for (n, a) in _zip(names, inputs)
        types[_jax_caller_name(n)] = a.T
        n in changed || (types[n] = a.T)
    end
    type(ex) = ex isa Symbol ? get(types, ex, nothing) : nothing
    _jax_each_added(_jax_complete_writes(asked, names, callee; live = names, memo)) do a
        site = a.missed.site
        site isa Expr && site.args[end] == _HOST_ASKING || return
        _any_of(((l, _),) -> _jax_link_apart(type, l, a.missed.through), a.missed.steps) && return
        s = a.missed.written
        push!(unclear, s)
        s in arrays && a.name in (s, _jax_caller_name(s)) && push!(rebound, s)
        nothing
    end
    while true
        more = Symbol[s for (s, from) in given if from in unclear && !(s in unclear)]
        isempty(more) && return rebound, unclear
        union!(unclear, more)
    end
end
# Those of the arguments `names`, vectors and matrices of numbers, that a statement of `body` itself
# gives a new array, `a = 2 .* a`, and through which no store of `body` reaches the caller's. `shared`
# are the names that may get an array of another name (`_host_rebound`).
function _host_replaced(names::Vector{Symbol}, inputs, body, callee, memo, shared)
    statements = Meta.isexpr(body, :block) ? body.args : Any[body]
    renames(ex, n) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
        (Meta.isexpr(ex, :(=), 2) && ex.args[1] === n && ex.args[2] isa Symbol || any(a -> renames(a, n), ex.args))
    grown = _host_grown((body,))
    found = Set{Symbol}(n for (n, a) in _zip(names, inputs) if !(n in shared || n in grown) && !_jax_translation_only(a) &&
        _host_is_numeric_array(a.T) && any(s -> Meta.isexpr(s, :(=), 2) && s.args[1] === n, statements) && !renames(body, n))
    isempty(found) ? found : setdiff!(found, _jax_written_names(body, found, callee, memo, _jax_local_writers(body, callee, memo)))
end
# A store is about to go through `s`, which has held an array of the caller. Where NumPy
# may have a copy of what `s` got since, the store would not reach the other name of it.
function _host_check_unclear!(ctx::_JaxContext, s::Symbol)
    haskey(ctx.host.kept, ctx.locals[s].code) && s in ctx.host.unclear &&
        _jax_error("a store through `", s, "`, which has held the caller's array and gets one that another ",
                   "name may have too, has no host translation: NumPy may hold a copy of it (give `", s,
                   "` a copy, or store before it gets another array)", _jax_where(ctx))
end

function _host_bind!(ctx::_JaxContext, lhs::Symbol, v::_PyVal)
    view, ctx.host.view = ctx.host.view, ""
    v = _jax_closed_binding!(ctx, lhs, v)
    _jax_translation_only(v) && (ctx.locals[lhs] = v; return)
    v.T === Union{} && return
    h = ctx.host
    # A truth value known while emitting stays known, as on the device. A local that a
    # loop or branch assigns has a Python name by now (`_host_prepare!`): both paths set it.
    _jax_known_truth(v) && !(haskey(ctx.locals, lhs) && ctx.locals[lhs].code in h.frame) &&
        (ctx.locals[lhs] = v; return)
    haskey(h.spelled, lhs) && (v = _host_given_list(ctx, lhs, v))
    listed = v.code == "[]" || v.code in h.lists || _host_tuple_vector(v.T)
    # A local a loop grows stays a list whatever it is bound to: a fresh one. It is apart
    # from the array of another name.
    source = nothing
    if lhs in h.growing && !listed && _jax_is_array(v.T)
        _host_fresh(v.code) || (source = v.code)
        v = _PyVal("list(" * v.code * ")", v.T, true)
        listed = true
    end
    given = nothing
    if haskey(h.spelled, lhs)
        kind = _host_given_kind(ctx, lhs, v)
        if kind === :copy
            kind, v = :outer, _PyVal(v.code * ".copy()", v.T, true)
        end
        given = (kind, String(v.code))
    end
    name = _host_name!(ctx, lhs)
    v.code in h.viewed ? push!(h.viewed, name) : h.depth == 0 && delete!(h.viewed, name)
    flipped = match(r"^j?np\.transpose\(([A-Za-z_][A-Za-z_0-9]*)\)$", v.code)
    deep = _host_fresh_elements(v.code) || v.code in h.deep
    owned = deep || _host_fresh(v.code) || v.code in h.safe || !isempty(view) && v.code == view ||
        flipped !== nothing && flipped[1] in h.safe
    # A name of the caller's array takes only arrays that this frame may write, on every
    # path: a store after them is one into the caller's array where the name still has it.
    if (get(h.kept, name, false) && !(lhs in h.unclear) || lhs in h.made) && !owned && _jax_is_array(v.T) &&
            !(v.T isa Type && v.T <: AbstractRange)
        v = _PyVal(_py_atom(v.code) * ".copy()", v.T, true)
        owned = true
    end
    if haskey(h.kept, v.code) || v.code in h.params
        h.kept[name] = get(h.kept, name, false) || get(h.kept, v.code, false) || v.code in h.params && v.code in h.safe
    end
    if name != v.code
        _jax_emit!(ctx, name * " = " * v.code)
        _host_share!(h, name, any(l -> l.code == v.code, values(ctx.locals)) ? v.code : nothing)
        # What the name has from here on is not the caller's.
        h.depth == 0 && name in h.replaced && delete!(h.params, name)
    end
    listed ? push!(h.lists, name) : delete!(h.lists, name)
    !listed && v.code in h.maybe ? push!(h.maybe, name) : delete!(h.maybe, name)
    deep ? push!(h.deep, name) : delete!(h.deep, name)
    owned ? push!(h.safe, name) : delete!(h.safe, name)
    for (s, (kind, code)) in collect(h.given)
        (kind === :list || kind === :listed) && s !== lhs && _host_mentions(code, name) && (h.given[s] = (:unknown, code))
    end
    given === nothing || (h.given[lhs] = given)
    _host_note_holder!(h, name, v)
    source === nothing || _each(m -> m == name || push!(h.apart, (name, String(m))), _py_names(source))
    # `c = pi` is rounded where a call reads it, as `pi` is.
    origin = _jax_authored_has_types(v) ? v.origin : _host_value_origin(v)
    ctx.locals[lhs] = _PyVal(name, v.T, true, "", "", 0, origin)
    nothing
end

function _host_assign!(ctx::_JaxContext, lhs, v::_PyVal)
    lhs isa Symbol && return _host_bind!(ctx, lhs, v)
    _jax_translation_only(v) &&
        _jax_error("storing a callable or type in a collection has no host translation", _jax_where(ctx))
    lhs isa Expr && lhs.head === :ref && _symbol_haskey(ctx.locals, lhs.args[1]) &&
        return _host_write!(ctx, lhs, v)
    root = _host_ref_root(lhs)
    root === nothing || haskey(ctx.locals, root) && return _host_nested_write!(ctx, lhs, root, v)
    _jax_error("the assignment target `", lhs, "` has no host translation", _jax_where(ctx))
end

# The local an indexed target `A[i][j]` writes into (`A`), and how many
# indexings deep (2); `nothing` and 0 for any other target.
function _host_ref_depth(lhs)
    depth = 0
    while lhs isa Expr && lhs.head === :ref
        lhs = lhs.args[1]
        depth += 1
    end
    lhs isa Symbol ? (lhs, depth) : (nothing, 0)
end
_host_ref_root(lhs) = (r = _host_ref_depth(lhs); last(r) >= 2 ? first(r) : nothing)

# `copied`, the copy of `code` that this frame writes. A loop around the statement may run over
# this very array, `for q in v; f!(v); end`: that one is this frame's own from before the loop,
# and is written itself. The body may have given `v` another array, on some paths or in an
# earlier pass, so Python asks.
const _HOST_SAME_ARRAY = """
def _rk_same_array(a, *held):
    return any(a is b or isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.may_share_memory(a, b)
               for b in held)
"""
function _host_own_code!(ctx::_JaxContext, name::AbstractString, code::AbstractString, kind::Symbol, copied::AbstractString)
    held = String[]
    # A store through vec(q), where q may be an array we already own
    # (a loop over [f(y)] or a, b = [f(y), z]). Copying q in that case
    # would separate the two names just before the store.
    if kind === :own
        for a in ctx.host.missed::Vector{_JaxAddedStore}
            _host_vector_argument(ctx, a) || continue
            link = first(first(a.missed.steps))
            ctx.locals[link.whole].code == code || continue
            other = ctx.locals[a.name].code
            other != code && other in ctx.host.safe && !(other in held) && push!(held, other)
        end
    end
    for l in ctx.host.loops
        name == code && haskey(l.names, code) || continue
        if kind in get(l.owned, code, ())
            push!(held, get!(() -> _jax_fresh(ctx, :looped), l.held, code))
        else
            push!(l.wanted, (l.names[code], kind))
        end
    end
    isempty(held) && return copied
    code * " if " * _jax_helper!(ctx, "_rk_same_array", _HOST_SAME_ARRAY) * "(" * code * ", " * join(held, ", ") * ") else " * copied
end
function _host_vector_argument(ctx, a::_JaxAddedStore)
    isempty(a.missed.steps) && return false
    l, up = first(a.missed.steps)
    up && l.kind === :shape && _host_flat(ctx, l.whole) && _host_flat(ctx, a.name) &&
        all(((step, _),) -> step.kind in (:shape, :entry, :same), a.missed.steps)
end

# Make local `s` an array this frame may write: a copy, unless it allocated it.
# `stores`: a store through `s` follows.
function _host_own!(ctx::_JaxContext, s::Symbol; stores::Bool = true)
    v = ctx.locals[s]
    owned = v.code in ctx.host.safe
    stores && _host_check_unclear!(ctx, s)
    stores && _host_check_names!(ctx, s, owned)
    owned && return v
    _host_is_record(v) && !(v.T <: AbstractArray) && _jax_error("a store into an array that the record `", _host_shown(ctx, s), "` holds, by a function ",
        "that is given the record, has no host translation: give the function the array", _jax_where(ctx))
    _host_copying!(ctx.host, v.code, :own)
    name = _host_name!(ctx, s)
    _jax_emit!(ctx, name * " = " * _host_own_code!(ctx, name, v.code, :own, v.code * ".copy()"))
    _host_share!(ctx.host, name, nothing)
    _host_note_rows!(ctx.host, name, v)
    v.code in ctx.host.lists && push!(ctx.host.lists, name)
    v.code in ctx.host.maybe && push!(ctx.host.maybe, name)
    push!(ctx.host.safe, name)
    ctx.locals[s] = _host_renamed(ctx, name, v)
end
# `v` under a name of this frame.
_host_renamed(ctx::_JaxContext, name, v::_PyVal) =
    _PyVal(name, v.T, true, "", "", 0, _jax_typed_origin(ctx, v, _jax_known_array(v) ? v.origin : nothing))

# `v` as an array like `target` stores it. NumPy cuts off what an array of integers
# does not hold, where Julia throws an InexactError.
function _host_held(ctx::_JaxContext, target::_PyVal, v::_PyVal)
    E, S = _jax_eltype(target.T), _jax_eltype(v.T)
    if E isa Type && E <: Array && isconcretetype(E) && _host_is_numeric_array(v.T) &&
       ndims(E) == ndims(v.T) && eltype(E) !== S
        # A Python list has no dtype. Convert a row where Julia puts it
        # into the list, before an indexed assignment can use its old dtype.
        return _jax_stored(ctx, eltype(E), v)
    end
    E isa Type && S isa Type && isconcretetype(E) && isconcretetype(S) && E <: Integer && S <: Real &&
        !_host_holds(E, S) || return v
    _jax_is_scalar(v.T) ? _PyVal(_host_convert(ctx, v.code, S, E), E, true) : _jax_stored(ctx, E, v)
end

# The entries `indexed` of `target`, whose code is `name`, take `v`, which has as many.
function _host_store!(ctx::_JaxContext, target::_PyVal, name::AbstractString, lhs, indexed::_PyVal, v::_PyVal)
    position, stored = _jax_assigned(ctx, target, indexed.code[ncodeunits(name)+1:end], lhs, indexed,
                                     _host_held(ctx, target, v))
    _jax_emit!(ctx, name * position * " = " * stored.code)
end

# `A[i] = v`, `d[k] = v`: written in place.
function _host_write!(ctx::_JaxContext, lhs::Expr, v::_PyVal)
    s = lhs.args[1]::Symbol
    target = ctx.locals[s]
    if target.T isa Type && target.T <: AbstractDict
        length(lhs.args) == 2 || _jax_error("a dictionary key of several indices", _jax_where(ctx))
        key = _jax_expr(ctx, lhs.args[2])
        _jax_emit!(ctx, target.code * "[" * key.code * "] = " * v.code)
        isempty(ctx.host.missed) || _each(m -> push!(ctx.host.apart, (target.code, m)), _host_copied(ctx.host, v.code))
        return
    end
    target = _host_own!(ctx, s)
    indexed = _jax_index(ctx, target, lhs.args[2:end]; target = true)
    startswith(indexed.code, target.code * "[") ||
        _jax_error("the indexed write `", lhs, "` has no host translation", _jax_where(ctx))
    _host_store!(ctx, target, target.code, lhs, indexed, v)
    # An array of rows takes a copy of the row, a list the row itself.
    isempty(ctx.host.missed) || !_host_rows(target.T) || _host_row_list(ctx.host, target.code) ||
        _each(m -> push!(ctx.host.apart, (target.code, String(m))), _py_names(v.code))
    nothing
end

# `A .= x` and `A[:, j] .= x`: the value, computed whole and spread as Julia spreads
# it, is written in place into the array `A` names or into those entries.
function _host_broadcast_assign!(ctx::_JaxContext, ex, lhs, rhs)
    s = Meta.isexpr(lhs, :ref) ? lhs.args[1] : lhs
    s isa Symbol && haskey(ctx.locals, s) || _jax_error("`", ex, "` writes into the value of an ",
        "expression, which has no host translation; write into an array by its name", _jax_where(ctx))
    _host_is_numeric_array(ctx.locals[s].T) || _jax_error("`", ex, "` into a ", ctx.locals[s].T,
        ", which is no array of numbers, has no host translation", _jax_where(ctx))
    v = _jax_expr(ctx, _kernel_native_broadcasts(rhs; in_dotted = true))
    target = _host_own!(ctx, s)
    if _host_listed(ctx, target.code)
        # A slice of a list takes a list of any length: the value gets the list's own.
        lhs isa Symbol || _jax_error("`", ex, "` into entries of a list has no host translation", _jax_where(ctx))
        stored = _jax_broadcast_stored(ctx, target, v, ex)
        _jax_emit!(ctx, target.code * "[:] = np.broadcast_to(" * stored.code * ", (len(" * target.code * "),))")
        return target
    end
    entries = lhs isa Symbol ? target : _jax_index(ctx, target, lhs.args[2:end]; target = true)
    lhs isa Symbol || startswith(entries.code, target.code * "[") ||
        _jax_error("the indexed write `", ex, "` has no host translation", _jax_where(ctx))
    _jax_is_scalar(entries.T) && _jax_dotted_entry_error(ctx, ex)
    stored = _jax_broadcast_stored(ctx, entries, v, ex)
    _jax_emit!(ctx, entries.code * (lhs isa Symbol ? "[...]" : "") * " = " * stored.code)
    lhs isa Symbol ? target : _jax_expr(ctx, lhs)
end

# `x .^ n` for a literal `n`, numbers `x` of type `X` and powers of type `E`. Julia
# multiplies a square or a cube out, and the inverse for a negative `n`; NumPy's
# `x ** 3` rounds once, where `x * x * x` rounds twice.
function _host_literal_power(ctx::_JaxContext, x::_PyVal, X, E, n::Int)
    X <: AbstractFloat && n < -2 && return _PyVal(_py_infix("**", [x.code, "(" * string(n) * ")"]), E)
    base = X <: Integer && E <: AbstractFloat ?
        "np.asarray(" * x.code * ", dtype=" * _host_dtype(E) * ")" : x.code
    n < 0 && (base = _py_infix("/", ["1", base]))
    abs(n) == 1 && return _PyVal(base, E)
    abs(n) in (2, 3) || return _PyVal(_py_infix("**", [base, string(abs(n))]), E)
    name = _jax_fresh(ctx, :base)
    _jax_emit!(ctx, name * " = " * base)
    _PyVal(_py_infix("*", fill(name, abs(n))), E)
end

const _HOST_DEEPCOPY = """
def _rk_deepcopy(x):
    # A copy of a collection and of its elements, whose elements the source
    # then writes in place.
    import copy
    return copy.deepcopy(x)
"""
# Make local `s` a collection whose elements this frame may write: a copy of
# it and its elements, unless it allocated them (a list of allocations).
function _host_own_deep!(ctx::_JaxContext, s::Symbol)
    v = ctx.locals[s]
    _host_check_unclear!(ctx, s)
    owned = v.code in ctx.host.deep
    owned || _host_check_elements!(ctx, s)
    owned || !(v.code in ctx.host.params) || return _host_deep_copy!(ctx, s, v)
    _host_check_rows!(ctx, s; owned)
    owned ? v : _host_deep_copy!(ctx, s, v)
end
function _host_deep_copy!(ctx::_JaxContext, s::Symbol, v::_PyVal)
    _host_copying!(ctx.host, v.code, :deep)
    name = _host_name!(ctx, s)
    _jax_emit!(ctx, name * " = " * _host_own_code!(ctx, name, v.code, :deep,
        _jax_helper!(ctx, "_rk_deepcopy", _HOST_DEEPCOPY) * "(" * v.code * ")"))
    _host_note_rows!(ctx.host, name, v)
    v.code in ctx.host.lists && push!(ctx.host.lists, name)
    v.code in ctx.host.maybe && push!(ctx.host.maybe, name)
    push!(ctx.host.safe, name)
    push!(ctx.host.deep, name)
    # The copy is apart from every name that shared an array with `s`.
    for a in ctx.host.missed, (x, y) in _host_joined_names(ctx, a)
        (x === s) == (y === s) || push!(ctx.host.apart, (name, ctx.locals[x === s ? y : x].code))
    end
    ctx.locals[s] = _host_renamed(ctx, name, v)
end
# The local that lacks a store. "a before statement 2" is a name of the pass.
_host_missing_name(a::_JaxAddedStore) =
    startswith(String(a.name), _JAX_ARGUMENT_VALUE) ? String(a.name) : String(first(split(String(a.name), ' ')))
# A function is about to be given local `s`, which it writes into: an array that is `owned`,
# or else copied first. Another argument that Julia has share its memory has to share it in
# NumPy too, which copies for `vec(M)` and for the view of a list.
function _host_check_call!(ctx::_JaxContext, s::Symbol, owned::Bool)
    h = ctx.host
    v = ctx.locals[s]
    # The caller owns a parameter once it is known to be written.
    !owned && v.code in h.params && !(v.code in h.safe) && return
    for a::_JaxAddedStore in h.missed
        a.call === nothing && continue
        links, names = _JaxLink[l for (l, _) in a.missed.steps], _host_arguments_joined(ctx, a, s)
        # `rows = [r, r]`: a Python list has `r` twice, and a NumPy array two copies of it.
        twice = isempty(names) && !_host_joins_arguments(a, s) && any(l -> l.whole === s, links)
        twice && !any(l -> _jax_link_apart(ctx, l, true), links) && (!_host_row_list(h, v.code) || _host_apart(ctx, a)) &&
            _jax_error("`", _host_shown(ctx, a.call), "` gives the function `", _host_shown(ctx, s), "`, which holds one array ",
                       "twice, and the function writes into it. NumPy keeps the two apart here, so this has no host translation",
                       _jax_where(ctx))
        isempty(names) && continue
        any(l -> _jax_link_apart(ctx, l, true), links) && continue
        shared(n) = ctx.locals[n].code in h.safe || ctx.locals[n].code == v.code ||
            any(l -> l.part === n && (l.kind in (:entry, :field) || l.kind === :shape && _host_flat(ctx, l.whole)) ||
                     l.whole === n && l.kind === :field, links)
        owned && all(shared, names) && !_host_apart(ctx, a) && continue
        _jax_error("`", _host_shown(ctx, a.call), "` gives the function one array under two names, `",
                   join((_host_shown(ctx, n) for n in names), "` and `"), "`, and the function writes into it. ",
                   "NumPy keeps the two apart here, so this has no host translation: give it a copy of the array",
                   _jax_where(ctx))
    end
end
# Whether local `s` is a vector that `np.reshape` gives another shape in place.
_host_flat(ctx::_JaxContext, s) = haskey(ctx.locals, s) && _host_is_numeric_array(ctx.locals[s].T) &&
    _jax_rank(ctx.locals[s].T) == 1 && !_host_listed(ctx, ctx.locals[s].code)
# Whether the record of a call is about `s` and another argument, not about an array that `s`
# has twice.
_host_joins_arguments(a::_JaxAddedStore, s::Symbol) =
    count(((l, _),) -> s in (l.part, l.whole), a.missed.steps) == 1 &&
    !any(((l, _),) -> endswith(String(l.part), " has twice"), a.missed.steps)
# The arrays that lead from `s` to another argument of the call.
function _host_arguments_joined(ctx::_JaxContext, a::_JaxAddedStore, s::Symbol)
    array(n) = haskey(ctx.locals, n) && !_jax_translation_only(ctx.locals[n]) &&
        (_jax_is_array(ctx.locals[n].T) || ctx.locals[n].T isa Type && ctx.locals[n].T <: Union{Tuple,NamedTuple})
    names = Symbol[]
    _each(((l, _),) -> _each(n -> array(n) && !(n in names) && push!(names, n), (l.part::Symbol, l.whole::Symbol)), a.missed.steps)
    s in names && length(names) > 1 && _host_joins_arguments(a, s) ? names : Symbol[]
end
# `ex` as it was written: without the names of `_host_named_arguments`.
_host_shown(ctx::_JaxContext, ex) = ex isa Symbol ? (haskey(ctx.host.spelled, ex) ? _host_shown(ctx, ctx.host.spelled[ex]) : ex) :
    ex isa Expr && !isempty(ctx.host.spelled) ? Expr(ex.head, Any[_host_shown(ctx, a) for a in ex.args]...) : ex
# What a function that writes into the argument `s` of a call, whose value is `v`, may do with it:
# - `:new`, the array and its entries are new, or it is what a function gave: write into it, or a copy;
# - `:list`, a list written out, `[a, b]`: it has the arrays themselves, so write into those;
# - `:outer`, it is new and its entries may have other names: write into it, not into them;
# - `:same`, it is the array of another name: write into that one;
# - `:copy`, the same, and Julia makes a new one, `collect(a)`: write into a copy;
# - `:unknown`, it may share the array of another name: do not write.
# What it shares with the names around it is for the analysis of names to find, as far as that sees.
function _host_given_kind(ctx::_JaxContext, s::Symbol, v::_PyVal)
    h, ex, code = ctx.host, ctx.host.spelled[s], v.code
    new(entries) = !(h.views && _jax_reads_entries(ex)) && _jax_new_array(ex, head -> _jax_call_callee(ctx, head), entries)
    _any_of(((n, l),) -> n !== s && !_jax_translation_only(l) && l.code == code, collect(ctx.locals)) &&
        return new(false) && _host_is_numeric_array(v.T) && !_host_listed(ctx, code) ? :copy : :same
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", code) && return :new
    _host_fresh(code) && _host_lists_arrays(h, code) && return :list
    new(true) ? :new : _host_fresh(code) || new(false) ? :outer : :unknown
end
# A vector that grew is a Python list, which is read as an array. The argument `s` of a call that
# is this vector in Julia, `f!(vec(v))`, is the list itself.
function _host_given_list(ctx::_JaxContext, s::Symbol, v::_PyVal)
    h = ctx.host::_HostState
    startswith(v.code, "np.asarray(") && !_jax_new_array(h.spelled[s], head -> _jax_call_callee(ctx, head), false) || return v
    for (n, l) in ctx.locals
        n !== s && !_jax_translation_only(l) && l.code in h.lists && _host_read(ctx, l).code == v.code && return l
    end
    v
end
# Whether each entry of the list `code` is the array that Julia has there. NumPy's slice `a[0:2]`
# is a view, where Julia has one only for `view` and `@views`, and its transpose, or an array of
# another shape, may be a copy.
function _host_lists_arrays(h::_HostState, code::AbstractString)
    occursin(r"\.T\b|transpose\(|reshape\(|ravel\(|_rk_array_rows", code) && return false
    slices = eachmatch(r"[A-Za-z_][A-Za-z0-9_]*\[[^\[\]]*:[^\[\]]*\](?!\.copy\(\))", code)
    h.views || _all_of(m -> String(m.match) in h.viewed, collect(slices))
end
# What the host knows of each local, before a call that writes gets its arguments.
function _host_locals_held(ctx::_JaxContext)
    h, held = ctx.host::_HostState, Dict{Symbol,Tuple{String,Bool,Bool,Bool}}()
    for (s, l) in ctx.locals
        _jax_translation_only(l) || haskey(h.spelled, s) || (held[s] = (l.code, l.code in h.safe, l.code in h.deep, l.code in h.lists))
    end
    held
end
_host_mentions(code::AbstractString, name::AbstractString) =
    _any_of(m -> m.match == name, collect(eachmatch(r"(?<![A-Za-z0-9_.])[A-Za-z_][A-Za-z0-9_]*", code)))
# Local `t` gets an array that this frame may write, as with `_host_own!`. Julia has one array, so
# what has it gets the copy too: the arguments of the call that are named already, also a list
# written out, and with `all` every other name. `w = c ? v : u` may have it, so Python asks.
function _host_own_together!(ctx::_JaxContext, t::Symbol; stores::Bool = false, all::Bool = false)
    h, code = ctx.host::_HostState, ctx.locals[t].code::String
    code in h.safe && return _host_own!(ctx, t; stores)
    may_have(l) = !(l.code in h.safe) && !(l.code in h.params) && _host_is_numeric_array(l.T)
    names = Symbol[n for (n, l) in ctx.locals if n !== t && !_jax_translation_only(l) && l.code != code &&
                   ((l.code::String, code) in h.shares && (all || haskey(h.spelled, n)) || all && may_have(l))]
    held = ""
    if !isempty(names)
        held = _jax_fresh(ctx, :held)
        _jax_emit!(ctx, held * " = " * code)
    end
    own = _host_own!(ctx, t; stores)
    for n in names
        name = ctx.locals[n].code::String
        occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", name) && !(name in h.outside) || continue
        _jax_emit!(ctx, name * " = " * own.code * " if " * name * " is " * held * " else " * name)
        haskey(h.spelled, n) || (push!(h.shares, (name, own.code), (own.code, name)); continue)
        _host_share!(h, name, own.code)
        push!(h.safe, name)
    end
    for (s, (kind, list)) in collect(h.given)
        kind === :list && haskey(ctx.locals, s) && _host_mentions(list, code) && occursin(r"^\[[A-Za-z0-9_, \[\]]*\]$", list) || continue
        _jax_emit!(ctx, ctx.locals[s].code * " = " * list)
        h.given[s] = (:listed, list)
    end
    own
end
# An array that is copied for a call, so that the call may write into it, while another of the
# arguments `args` has it already, and still the one from before the copy.
function _host_check_held(ctx::_JaxContext, f, args::Vector{_PyVal}, before::Dict{Symbol,Tuple{String,Bool,Bool,Bool}})
    h, after = ctx.host::_HostState, _host_locals_held(ctx)
    moved = String[known[1] for (s, known) in before if haskey(after, s) && after[s] !== known]
    isempty(moved) && return
    for (s, (kind, code)) in h.given
        haskey(ctx.locals, s) && kind !== :new && kind !== :listed || continue
        l = ctx.locals[s]
        l.code in h.safe || kind === :outer && _host_is_numeric_array(l.T) && continue
        _any_of(a -> _host_mentions(a.code, l.code), args) && _any_of(m -> _host_mentions(code, m) && !((l.code, m) in h.shares), moved) &&
            _jax_error("`", f, "` is given one array twice, once in `", _host_shown(ctx, s), "`, and writes into it. NumPy keeps the two ",
                       "apart here, so this has no host translation: give it a copy of the array", _jax_where(ctx))
    end
end
_host_given(h::_HostState, s::Symbol) = haskey(h.given, s) ? (h.given[s][1] === :listed ? :list : h.given[s][1]) : :new
# The arrays that the list `code` has are about to be written: those of the caller are its own then.
function _host_own_listed!(ctx::_JaxContext, code::AbstractString)
    found = Set{String}(String(m[1]) for m in eachmatch(r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?=[,\])])", code))
    _each(l -> !_jax_translation_only(l) && l.code in found && !(l.code in ctx.host.safe) && _jax_is_array(l.T) &&
        _host_copying!(ctx.host, l.code, :own), collect(values(ctx.locals)))
end
# `s` has the array of another local: make that one an array this frame may write, which `s` gets too.
function _host_own_same!(ctx::_JaxContext, s::Symbol)
    h = ctx.host::_HostState
    code, other = ctx.locals[s].code::String, h.given[s][2]
    for (t, l) in collect(ctx.locals)
        (haskey(h.spelled, t) || _jax_translation_only(l) || l.code != other || !((code, other) in h.shares) || !_host_is_numeric_array(l.T)) && continue
        _host_own_together!(ctx, t; all = true)
        return ctx.locals[s].code::String in h.safe
    end
    false
end
# Whether `ex` reads `a[r]`, which `@views` makes a view.
_jax_reads_entries(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) && (ex.head === :ref || _any_of(_jax_reads_entries, ex.args))
function _host_note_spelled!(spelled, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return spelled
    _jax_names_argument(ex) && (spelled[ex.args[1]] = ex.args[2])
    _each(a -> _host_note_spelled!(spelled, a), ex.args)
    spelled
end

# The names that `ex` gives another name, `alias = v`, and the `others` that it gives anything else:
# NumPy may copy what Julia shares, as in `alias = float(v)`.
_host_note_bound!(bound::Set{Symbol}, others::Set{Symbol}, @nospecialize(ex)) = nothing
function _host_note_bound!(bound::Set{Symbol}, others::Set{Symbol}, ex::Expr)
    ex.head in (:quote, :inert, :->, :function) && return
    if ex.head === :for || ex.head === :generator
        for a in (ex.head === :for ? ex.args[1:1] : ex.args[2:end]), s in (Meta.isexpr(a, :block) ? a.args : Any[a])
            Meta.isexpr(s, :(=), 2) && _jax_write_target!(others, others, s.args[1])
        end
        return _host_note_bound!(bound, others, ex.args[ex.head === :for ? 2 : 1])
    end
    if ex.head === :(=) && length(ex.args) == 2 || haskey(_JAX_UPDATING, ex.head)
        name, value = ex.args[1], ex.args[2]
        ex.head === :(=) && name isa Symbol && value isa Symbol && return (push!(bound, name); nothing)
        _jax_write_target!(others, others, name)
    end
    _each(a -> _host_note_bound!(bound, others, a), ex.args)
end

# The pairs of locals that lead from the array a store wrote to the name that misses it.
function _host_joined_names(ctx::_JaxContext, a::_JaxAddedStore)
    a.call === nothing || return Tuple{Symbol,Symbol}[(l.part, l.whole) for (l, _) in a.missed.steps
                                                      if haskey(ctx.locals, l.part) && haskey(ctx.locals, l.whole)]
    names = Symbol[a.missed.written]
    for (l, up) in a.missed.steps
        push!(names, up ? l.whole : l.part)
    end
    filter!(n -> haskey(ctx.locals, n), names)
    _zip(names[1:end-1], names[2:end])
end
_host_apart(ctx::_JaxContext, a::_JaxAddedStore) =
    any(_host_joined_names(ctx, a)) do (x, y)
        p, q = ctx.locals[x].code, ctx.locals[y].code
        (p, q) in ctx.host.apart || (q, p) in ctx.host.apart
    end

# A store is about to go into an array that the collection `s` holds, `rows[1][1] = v`
# after `rows = [r, r]`. The copy of `s` is apart from `r`, and has two copies of it.
# One that is `owned` already shares what was put there since, unless NumPy copied it.
# `s = nothing`: the end of a loop's body, whose next pass may store.
function _host_check_rows!(ctx::_JaxContext, s; owned::Bool)
    for a::_JaxAddedStore in ctx.host.missed
        s === nothing || a.missed.written === s && a.missed.through || continue
        owned && !_host_apart(ctx, a) && continue
        # Two arguments of a call are for `_host_check_call!`.
        a.call !== nothing && _host_joins_arguments(a, a.missed.written) && continue
        # An argument is for `_host_check_elements!`.
        s === nothing || owned || !haskey(ctx.locals, a.name) || !(ctx.locals[a.name].code in ctx.host.params) || continue
        name = Symbol(_host_missing_name(a))
        haskey(ctx.locals, name) || continue
        any(((l, _),) -> _jax_link_apart(ctx, l, a.missed.through), a.missed.steps) && continue
        _jax_error("`", _host_shown(ctx, a.missed.site), "` writes into an array that ",
                   name === a.missed.written ? string("`", name, "` holds twice") : string("`", name, "` names too"),
                   ", and `", name, "` is read afterwards. NumPy keeps the two apart here, so this has ",
                   "no host translation", _jax_where(ctx))
    end
end

# `A[i][j] = v`: an element of an array that a collection holds (a list of
# arrays this source builds), written in place.
function _host_nested_write!(ctx::_JaxContext, lhs::Expr, root::Symbol, v::_PyVal)
    _host_own_deep!(ctx, root)
    inner = _jax_expr(ctx, lhs.args[1])
    if inner.T isa Type && inner.T <: AbstractDict
        length(lhs.args) == 2 || _jax_error("a dictionary key of several indices", _jax_where(ctx))
        key = _jax_expr(ctx, lhs.args[2])
        _jax_emit!(ctx, _py_atom(inner.code) * "[" * key.code * "] = " * v.code)
        return
    end
    indexed = _jax_index(ctx, inner, lhs.args[2:end])
    startswith(indexed.code, _py_atom(inner.code) * "[") ||
        _jax_error("the indexed write `", lhs, "` has no host translation", _jax_where(ctx))
    _host_store!(ctx, inner, _py_atom(inner.code), lhs, indexed, v)
end

# The locals `exs` assign, the arrays they write by index or whole
# (`A .= x`), and the collections whose elements they write by index
# (`A[i][j] = v`).
function _host_targets(exs)
    assigned, written, nested = Set{Symbol}(), Set{Symbol}(), Set{Symbol}()
    target!(target, names) = begin
        target isa Expr && target.head === :(::) && (target = target.args[1])
        if target isa Expr && target.head === :ref
            root, depth = _host_ref_depth(target)
            root === nothing || push!(written, root)
            depth >= 2 && push!(nested, root)
        elseif target isa Symbol
            push!(names, target)
        elseif target isa Expr && target.head === :tuple
            _each(t -> target!(t, names), _jax_target_parts(target))
        end
    end
    # `inner`: the variables of the loops, `let`s and generators around `ex`.
    walk(ex, inner) = begin
        ex isa Expr || return
        ex.head in (:quote, :inert, :->, :function) && return
        Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :call) && return
        if ex.head in (:for, :let, :generator)
            body, bindings = ex.head === :generator ? (ex.args[1], ex.args[2:end]) : (ex.args[2], ex.args[1:1])
            length(bindings) == 1 && Meta.isexpr(only(bindings), (:block, :filter)) && (bindings = only(bindings).args)
            for b in bindings
                binds = Meta.isexpr(b, (:(=), :in), 2) && !Meta.isexpr(b.args[1], (:outer, :call))
                walk(binds ? b.args[2] : b, inner)
                binds && (inner = _jax_binder_names!(copy(inner), b.args[1]))
            end
            return walk(body, inner)
        end
        if (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && length(ex.args) == 2 || _jax_dotted_store(ex)
            kept = isempty(inner) ? nothing : (copy(assigned), copy(written), copy(nested))
            target!(ex.args[1], _jax_dotted_store(ex) ? written : assigned)
            kept === nothing || _each(((now, before),) -> setdiff!(now, setdiff(inner, before)), _zip((assigned, written, nested), kept))
        end
        _each(a -> walk(a, inner), ex.args)
    end
    _each(ex -> walk(ex, Set{Symbol}()), exs)
    assigned, written, nested
end

# The locals `exs` grow in place (`push!(v, x)`, `append!(v, xs)`), also
# through a call that returns them (`push!(sizehint!(v, n), x)`).
const _HOST_GROWING = (:push!, :append!)
function _host_grown(exs, ctx = nothing)
    grown = Set{Symbol}()
    root(ex) = ex isa Symbol ? ex :
        ex isa Expr && ex.head === :call && ex.args[1] === :sizehint! && length(ex.args) >= 2 ?
            root(ex.args[2]) : nothing
    walk(ex) = begin
        ex isa Expr || return
        ex.head in (:quote, :inert, :->, :function) && return
        Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :call) && return
        if ex.head === :call && ex.args[1] in _HOST_GROWING && length(ex.args) >= 3
            s = root(ex.args[2])
            s === nothing || push!(grown, s)
        elseif ctx !== nothing && ex.head === :call && any(a -> _symbol_haskey(ctx.locals, a), ex.args[2:end])
            # A helper can turn the array into a list on the first pass.
            # Read the list as an array from the start of the loop.
            f = _jax_call_callee(ctx, ex.args[1])
            f isa Function || return _each(walk, ex.args)
            for (names, body) in _jax_recorded_sources(f)
                inner = _host_grown((body,))
                for (n, a) in _zip(names, ex.args[2:end])
                    a isa Symbol && n in inner && push!(grown, a)
                end
            end
        end
        _each(walk, ex.args)
    end
    _each(walk, exs)
    grown
end

# Make local `s` a Python list, which `push!` grows: a fresh one of its
# entries, unless it is one already. Julia's `push!` grows the vector in
# place; a list is the host's growable vector, and a fresh one keeps the
# source from writing a vector it did not allocate (an input).
function _host_listify!(ctx::_JaxContext, s::Symbol)
    v = ctx.locals[s]
    v.code in ctx.host.lists && return v
    _jax_is_array(v.T) && _jax_rank(v.T) == 1 ||
        _jax_error("growing `", s, "`, a `", v.T, "`, has no host translation", _jax_where(ctx))
    h = ctx.host
    for (t, l) in ctx.locals
        t === s && continue
        (v.code, l.code) in h.shares || continue
        t === _jax_caller_name(s) && !(l.code in h.lists) && (_host_copying!(h, l.code, :list); continue)
        _jax_error("growing `", s, "`, an array `", t, "` names too, has no host translation: ",
                   "Julia grows the one vector both name, and the host grows a list made of it ",
                   "(build it with `T[]` or `copy` to grow one alone)", _jax_where(ctx))
    end
    _host_copying!(ctx.host, v.code, :list)
    name = _host_name!(ctx, s)
    _jax_emit!(ctx, name * " = " * _host_own_code!(ctx, name, v.code, :list, "list(" * v.code * ")"))
    _host_share!(h, name, nothing)
    _host_note_rows!(h, name, v)
    delete!(h.apart, (name, ""))
    push!(ctx.host.lists, name)
    delete!(ctx.host.maybe, name)
    push!(ctx.host.safe, name)
    delete!(ctx.host.deep, name)
    ctx.locals[s] = _host_renamed(ctx, name, v)
end

# What `push!`/`append!` grows: a list or a set as it is; any other local
# vector made a list first (`_host_listify!`), also one a call returns as
# itself (`sizehint!(v, n)`); a temporary (`vcat(a, b)`, a slice), a fresh
# list of its entries, which the call returns grown.
function _host_grown_target!(ctx::_JaxContext, f, ex)
    s, c = _host_target(ctx, ex)
    c.T isa Type && c.T <: AbstractSet && return c
    # `push!(f(), 2.0)` with `f = () -> v`: a function returns a list as an array.
    read = match(r"^(?:np\.asarray|_rk_array_rows_np)\(([A-Za-z_][A-Za-z_0-9]*)(?:, [^()]*)?\)$", c.code)
    s === nothing && read !== nothing && _host_listed(ctx, read[1]) &&
        _jax_error("`", f, "` onto `", ex, "`, a vector that another name has too, has no host translation: use that name", _jax_where(ctx))
    _host_grows!(ctx, ex, c.code)
    c.code in ctx.host.lists && return c
    if s !== nothing
        push!(ctx.host.growing, s)
        return _host_listify!(ctx, s)
    end
    if ex isa Expr && ex.head in (:ref, :.)
        # Float64.(v) and v[v .> 0] produce their own vectors. A field
        # or an entry such as rows[1] can still name the caller's vector.
        numbers(a) = _symbol_haskey(ctx.locals, a) && _host_is_numeric_array(ctx.locals[a].T)
        fresh = ex.head === :ref ? !ctx.host.views && numbers(ex.args[1]) :
                _jax_dotted_call(ex) && any(numbers, ex.args[2].args)
        fresh || _jax_error("`", f, "` onto `", ex, "`, an element of a collection, has no host ",
                            "translation", _jax_where(ctx))
    end
    _jax_is_array(c.T) && _jax_rank(c.T) == 1 ||
        _jax_error("`", f, "` onto a `", c.T, "` has no host translation", _jax_where(ctx))
    name = _jax_fresh(ctx, :grown)
    push!(ctx.host.frame, name)
    _jax_emit!(ctx, name * " = list(" * c.code * ")")
    push!(ctx.host.lists, name)
    push!(ctx.host.safe, name)
    _PyVal(name, c.T, true)
end

# A `Set` on the host is a Python `set` of `isequal` keys (the `isless`
# order's places: one for every NaN, -0.0 apart from 0.0, 1 the same as
# 1.0), so membership is Julia's. It is read through `in`, `push!`,
# `append!`, `delete!`, `length` and `isempty`; its order is Julia's hash
# order, so it is never read as a sequence.
_host_set_key(ctx::_JaxContext, v::_PyVal) =
    _host_order_helper!(ctx, :isless) * "(" * v.code * ")"
function _host_set_keys(ctx::_JaxContext, v::_PyVal)
    x = _jax_fresh(ctx, :x)
    "(" * _host_order_helper!(ctx, :isless) * "(" * x * ") for " * x * " in " * v.code * ")"
end

# Before a loop or conditional: the outer locals its body assigns take names
# of this frame, so every pass assigns the same Python variable; arrays it
# writes are made this frame's own here, not on each pass. A conditional's new
# locals take their names here too, so both arms assign the same one. The
# outer vectors it grows become lists here, and stay lists through it.
function _host_prepare!(ctx::_JaxContext, bodies; conditional::Bool = false)
    for s in sort!(collect(_host_grown(bodies, ctx)))
        push!(ctx.host.growing, s)
        haskey(ctx.locals, s) || continue
        v = ctx.locals[s]
        _jax_translation_only(v) || v.T isa Type && v.T <: Union{AbstractSet,AbstractDict} ||
            _host_listify!(ctx, s)
    end
    assigned, written, nested = _host_targets(bodies)
    if conditional && any(s -> !haskey(ctx.locals, s), assigned)
        # Reserve new names only in the branch's own scope. A comprehension
        # can write an existing local and introduce temporaries of its own.
        scoped = Set{Symbol}()
        _each(body -> _jax_scope_assigned!(scoped, body), bodies)
        filter!(s -> haskey(ctx.locals, s) || s in scoped, assigned)
    end
    for s in sort!(collect(union(assigned, written)))
        if haskey(ctx.locals, s)
            v = ctx.locals[s]
            _jax_translation_only(v) && continue
            # `c = pi` and another number in a later pass: one text reads both.
            _jax_is_constant(v) && (v = ctx.locals[s] = _PyVal(v.code, v.T, v.static, "", "", 0, _JaxSometimesIrrational()))
            if s in nested
                _host_own_deep!(ctx, s)
            elseif s in written && !(v.T isa Type && v.T <: AbstractDict)
                _host_own!(ctx, s)
            elseif !(v.code in ctx.host.frame)
                name = _host_name!(ctx, s)
                _jax_emit!(ctx, name * " = " * v.code)
                v.code in ctx.host.lists && push!(ctx.host.lists, name)
                v.code in ctx.host.maybe && push!(ctx.host.maybe, name)
                # The frame's name holds the value the outer one did.
                _host_share!(ctx.host, name, v.code)
                _host_note_rows!(ctx.host, name, v)
                ctx.locals[s] = _jax_is_constant(v) ? _PyVal(name, v.T, true, "", "", 0, v.origin) : _host_renamed(ctx, name, v)
            end
        elseif conditional && s in assigned
            name = _jax_fresh(ctx, s)
            push!(ctx.host.frame, name)
            ctx.locals[s] = _PyVal(name, Union{}, true)
        end
    end
end

# The locals of `before`, as a body left them.
_host_outer_locals(ctx::_JaxContext, before) =
    Dict{Symbol,_PyVal}(s => get(ctx.locals, s, v) for (s, v) in before)
# Those a loop's body leaves: one it declares `local`, or that a header `i = 1:n` in `specs`
# gives its values, was another variable there. `jumped`: the locals where a step ended early.
function _host_loop_locals(ctx::_JaxContext, before, jumped, body, specs = ())
    after, own = _host_outer_locals(ctx, before), _jax_declared_locals!(Set{Symbol}(), body)
    _each(spec -> Meta.isexpr(spec.args[1], :outer) || _jax_binder_names!(own, spec.args[1]), specs)
    _each(n -> haskey(before, n) && (after[n] = before[n]), own)
    # `c = pi` before the loop or in it, which may take no step.
    for (n, v) in before
        v.origin === after[n].origin || (sometimes = _jax_sometimes(v, after[n])) === nothing ||
            (after[n] = _jax_with_origin(after[n], sometimes))
        _jax_keeps_types(ctx) || continue
        # The condition that chose the type belongs to a step, and there may be none.
        after[n] === v || (after[n] = _jax_without_choice(after[n]))
        for w in _PyVal[v; _PyVal[_jax_without_choice(left[n]) for left in jumped if haskey(left, n) && !(n in own)]]
            _jax_is_array(after[n].T) && (after[n] = _jax_array_join(after[n], after[n], w))
            _jax_types_within(w, after[n]) || (after[n] = _host_local_of_types(ctx, n, after[n], w))
        end
    end
    after
end
# The local `n`, which holds `v` or `other`, with the types of both (`_jax_keeps_types`).
_host_local_of_types(ctx::_JaxContext, n::Symbol, v::_PyVal, other::_PyVal) =
    _jax_local_of_types(ctx, n, v, other, _PyVal(v.code, _host_join(v.T, other.T), true, "", "", 0, v.origin))
# A loop whose step gives a local another type than it began with. Where types are compared, the
# body is translated again with the types of both.
function _host_settled_types(translate, ctx::_JaxContext)
    _jax_keeps_types(ctx) || return translate()
    while true
        locals, known, values = copy(ctx.locals), _host_remember(ctx.host), copy(ctx.scope.values)
        lines = length(ctx.scope.lines)
        result = translate()
        changed = Dict{Symbol,_PyVal}(n => ctx.locals[n] for (n, v) in locals if !_jax_types_within(ctx.locals[n], v))
        # Nor may a later step read the type of an array that this one replaces by another.
        replaced = Symbol[n for (n, v) in locals if _jax_array_type(v) !== nothing &&
                          _jax_array_type(ctx.locals[n]) !== _jax_array_type(v)]
        isempty(changed) && isempty(replaced) && return result
        empty!(ctx.locals); merge!(ctx.locals, locals)
        _host_go_back!(ctx.host, known)
        empty!(ctx.scope.values); merge!(ctx.scope.values, values)
        resize!(ctx.scope.lines, lines)
        for (n, left) in changed
            ctx.locals[n] = _host_local_of_types(ctx, n, locals[n], left)
        end
        _each(n -> ctx.locals[n] = _jax_without_array_type(ctx.locals[n]), replaced)
    end
end

# --- statements -----------------------------------------------------------------------

function _host_return(ctx::_JaxContext, ex)
    # A list returned (`return push!(v, x)`) leaves as the array it stands for.
    v = _host_read(ctx, _jax_expr(ctx, ex.args[1]))
    ctx.host.in_function || ctx.host.depth == 0 ||
        _jax_error("a `return` inside a conditional or loop of a recipe's source has no ",
                   "host translation", _jax_where(ctx))
    ctx.host.in_function || return v
    _jax_translation_only(v) &&
        _jax_error("returning a callable or type as a runtime value has no host translation",
                   _jax_where(ctx))
    v.T === Union{} || _jax_emit!(ctx, "return " * v.code)
    push!(ctx.host.returns, v)
    _PyVal("None", Union{}, true)
end
function _host_jump(ctx::_JaxContext, keyword)
    _jax_emit!(ctx, keyword)
    _jax_keeps_types(ctx) && push!(ctx.host.jumped, copy(ctx.locals))
    _PyVal("None", Union{}, true)
end

# One arm of a conditional: its statements one level in; `result`, when given,
# takes its value. Returns its value's type.
function _host_arm!(ctx::_JaxContext, build, result::AbstractString)
    ctx.scope.indent += 1
    ctx.host.depth += 1
    n = length(ctx.scope.lines)
    v = try
        v = build()
        !isempty(result) && _jax_translation_only(v) &&
            _jax_error("returning a callable or type from a conditional has no host translation",
                       _jax_where(ctx))
        if !isempty(result) && v.T !== Union{}
            _jax_emit!(ctx, result * " = " * v.code)
            # `w = c ? v : z` keeps the chosen array. The join intersects the
            # two sets, so w is writable only if both arms own their arrays.
            v.code in ctx.host.safe && _host_is_numeric_array(v.T) && push!(ctx.host.safe, result)
        end
        v
    finally
        length(ctx.scope.lines) == n && _jax_emit!(ctx, "pass")
        ctx.scope.indent -= 1
        ctx.host.depth -= 1
    end
    v
end
# What two arms leave under the name `code`.
function _host_joined(code, a::_PyVal, b::_PyVal, condition)
    a === b && a.code == code && _jax_authored_has_types(a) && return a
    value = _PyVal(code, _host_join(a.T, b.T), true, "", "", 0, _jax_sometimes(a, b))
    _jax_mixed_arms(a, b) || _jax_is_array(value.T) ? _jax_authored_branch_types(value, a, b, condition) : value
end

# Either arm can reassign even a plain local that held the predicate. Keep
# the value read by the if for a subsequent type test in prepare_data.
function _host_branch_condition!(ctx, condition)
    name = _jax_fresh(ctx, :condition)
    _jax_emit!(ctx, name * " = " * condition.code)
    _PyVal(name, Bool, true)
end

_host_join(A, B) = A === B ? A : A === Union{} ? B : B === Union{} ? A :
    promote_type(_jax_typeof_T(A), _jax_typeof_T(B))
_jax_typeof_T(@nospecialize(T)) = T isa Type ? T : Any

# An `if` (`value`: its value is used).
function _host_if(ctx::_JaxContext, ex, value::Bool)
    condition = _jax_expr(ctx, ex.args[1])
    condition.code in ("True", "False") && return _host_decided_if(ctx, ex, condition, value)
    condition = _host_branch_condition!(ctx, condition)
    _, made = _host_capture(() -> _host_prepare!(ctx, ex.args[2:end]; conditional = true), ctx)
    append!(ctx.scope.lines, made)
    before = copy(ctx.locals)
    values = Set(keys(ctx.scope.values))
    result = value ? _jax_fresh(ctx, :value) : ""
    arm(body) = value ? () -> _jax_expr(ctx, body) :
        () -> (_jax_effect(ctx, body); _PyVal("None", Nothing, true))
    facts = _host_facts(ctx.host)
    _jax_emit!(ctx, "if " * condition.code * ":")
    taken = _host_arm!(ctx, arm(ex.args[2]), result)
    after_then = copy(ctx.locals)
    facts_then = _host_facts(ctx.host)
    _host_restore!(ctx, before, values)
    _host_join_facts!(ctx.host, facts, facts; owned = true)
    other = _PyVal("None", Nothing, true)
    if length(ex.args) >= 3 || value
        _jax_emit!(ctx, "else:")
        other = length(ex.args) >= 3 ? _host_arm!(ctx, arm(ex.args[3]), result) :
            _host_arm!(ctx, () -> _PyVal("None", Nothing, true), result)
    end
    after_else = copy(ctx.locals)
    _host_join_facts!(ctx.host, facts_then, _host_facts(ctx.host); owned = true)
    _host_restore!(ctx, before, values)
    for (s, v) in before
        ctx.locals[s] = _host_joined(v.code, after_then[s], after_else[s], condition)
    end
    value ? _host_joined(result, taken, other, condition) : _PyVal("None", Nothing, true)
end
# An `if` whose condition is decided while emitting (`eltype(x) <: Integer`,
# `length(t) > 0` of a tuple) takes its arm alone, in line: Julia never runs
# the other, whose calls may have no method for these types. As in an arm, a
# recipe's `return` there has no host translation.
function _host_decided_if(ctx::_JaxContext, ex, condition::_PyVal, value::Bool)
    taken = condition.code == "True" ? ex.args[2] : length(ex.args) >= 3 ? ex.args[3] : nothing
    taken === nothing && return _PyVal("None", Nothing, true)
    ctx.host.depth += 1
    try
        value && return _jax_expr(ctx, taken)
        _jax_effect(ctx, taken)
        _PyVal("None", Nothing, true)
    finally
        ctx.host.depth -= 1
    end
end
function _host_restore!(ctx::_JaxContext, before, values)
    empty!(ctx.locals); merge!(ctx.locals, before)
    for id in collect(keys(ctx.scope.values))
        id in values || delete!(ctx.scope.values, id)
    end
end

# A conditional between two arms built by `then_build` and `else_build` (a
# lazy branch, a cell's branch called as a value).
function _host_conditional(ctx::_JaxContext, condition::_PyVal, then_build, else_build)
    condition.code in ("True", "False") &&
        return (condition.code == "True" ? then_build : else_build)()
    condition = _host_branch_condition!(ctx, condition)
    before = copy(ctx.locals)
    values = Set(keys(ctx.scope.values))
    result = _jax_fresh(ctx, :value)
    _jax_emit!(ctx, "if " * condition.code * ":")
    taken = _host_arm!(ctx, then_build, result)
    _host_restore!(ctx, before, values)
    _jax_emit!(ctx, "else:")
    other = _host_arm!(ctx, else_build, result)
    _host_restore!(ctx, before, values)
    _host_joined(result, taken, other, condition)
end

# Whether `ex` ends a loop around it, or a pass of one. What it did before is seen afterwards.
_host_leaves_loop(ex) = ex isa Expr && !(ex.head in (:quote, :inert, :->, :function, :for, :while)) &&
    (ex.head in (:break, :continue) || any(_host_leaves_loop, ex.args))
# `a && b`, `a || b`: the right side runs only when Julia's does.
function _host_short_circuit(ctx::_JaxContext, ex, is_or::Bool)
    # Its statements run on one path only, as those of an `if` do. Such a right side is
    # remembered: a chain of `||` would take twice the time for each term.
    stating = get!(() -> Base.IdSet{Any}(), ctx.mod.helper_names, :right_sides_with_statements)
    branch() = _host_if(ctx, Expr(:if, ex.args[1], (is_or ? (true, ex.args[2]) : (ex.args[2], false))...), true)
    ex.args[2] in stating && return branch()
    locals, known, values = copy(ctx.locals), _host_remember(ctx.host), copy(ctx.scope.values)
    a, before = _host_capture(() -> _jax_expr(ctx, ex.args[1]), ctx)
    # A left side decided while emitting is the value, or runs the right side
    # alone.
    if a.code in ("True", "False")
        append!(ctx.scope.lines, before)
        return a.code == (is_or ? "True" : "False") ? a : _jax_expr(ctx, ex.args[2])
    end
    left = copy(ctx.locals), _host_remember(ctx.host)
    b, lines = _host_capture(() -> _jax_expr(ctx, ex.args[2]), ctx)
    if !isempty(lines) && (b.T !== Union{} || _host_leaves_loop(ex.args[2]))
        empty!(ctx.locals); merge!(ctx.locals, locals)
        empty!(ctx.scope.values); merge!(ctx.scope.values, values)
        _host_go_back!(ctx.host, known)
        push!(stating, ex.args[2])
        return branch()
    end
    append!(ctx.scope.lines, before)
    _jax_translation_only(b) &&
        _jax_error("returning a callable or type from a conditional has no host translation",
                   _jax_where(ctx))
    b.T === Union{} || return _PyVal(_py_infix(is_or ? "or" : "and", [a.code, b.code]), _host_join(Bool, b.T), true)
    name = _jax_fresh(ctx, :condition)
    _jax_emit!(ctx, name * " = " * a.code)
    _jax_emit!(ctx, (is_or ? "if not " : "if ") * name * ":")
    _host_emit_lines!(ctx, lines, 1)
    isempty(lines) && _jax_emit!(ctx, "    pass")
    # `a && return b`: what follows runs only where `b` did not. A parameter that `b` had to
    # copy, and what it returned, stay noted.
    copied, returns = ctx.host.copied, ctx.host.returns
    empty!(ctx.locals); merge!(ctx.locals, left[1])
    _host_go_back!(ctx.host, left[2])
    ctx.host.copied, ctx.host.returns = copied, returns
    _PyVal(name, Bool, true)
end

# A domain check: raises when the program runs on values that fail it.
function _host_check(ctx::_JaxContext, valid::_PyVal, message::AbstractString)
    _jax_emit!(ctx, "if not np.all(" * valid.code * "):")
    _jax_emit!(ctx, "    raise ValueError(" * message * ")")
    _PyVal("None", Nothing, true)
end

function _host_let(ctx::_JaxContext, ex)
    bindings, body = ex.args
    before, unbound, growing = copy(ctx.locals), copy(ctx.unbound), copy(ctx.host.growing)
    shadowed = Set{Symbol}()
    # A let binding is a new local, whatever an outer one is called. `let v = v` is one array with that one.
    function hide!(s)
        push!(shadowed, s)
        haskey(ctx.locals, s) || return
        outer = Symbol(s, " outside the `let`")
        while haskey(ctx.locals, outer)
            outer = Symbol(outer, "'")
        end
        ctx.locals[outer] = pop!(ctx.locals, s)
        nothing
    end
    for binding in (bindings isa Expr && bindings.head === :block ? bindings.args : Any[bindings])
        binding isa LineNumberNode && continue
        if binding isa Symbol
            hide!(binding)
            _jax_unassigned!(ctx, (binding,))
            continue
        end
        binding isa Expr && binding.head === :(=) && binding.args[1] isa Symbol ||
            _jax_error("the let binding `", binding, "` has no host translation", _jax_where(ctx))
        s, given = binding.args
        # A name gives the list itself, as in `w = v`: one that grows is not read as an array.
        v = given isa Symbol && haskey(ctx.locals, given) ? ctx.locals[given] : _jax_expr(ctx, given)
        hide!(s)
        # One that grows elsewhere is another vector.
        delete!(ctx.host.growing, s)
        _host_bind!(ctx, s, v)
    end
    own = _jax_own_locals(ctx, body, shadowed)
    _each(hide!, own)
    _jax_unassigned!(ctx, own)
    result = _jax_bind!(ctx, :let_value, _jax_expr(ctx, body))
    assigned = _jax_newly_assigned(ctx, unbound, shadowed)
    ctx.unbound = unbound
    _each(s -> s in growing ? push!(ctx.host.growing, s) : delete!(ctx.host.growing, s), sort!(collect(shadowed)))
    for (s, v) in before
        ctx.locals[s] = s in shadowed ? v : get(ctx.locals, s, v)
    end
    for s in collect(keys(ctx.locals))
        haskey(before, s) || s in assigned || delete!(ctx.locals, s)
    end
    result
end

# --- loops ----------------------------------------------------------------------------

# A generator can take the iterable before any iteration targets are bound.
function _host_iteration_source(ctx::_JaxContext, spec; capture = false)
    spec isa Expr && spec.head in (:(=), :in) && length(spec.args) == 2 ||
        _jax_error("the iteration `", spec, "` has no host translation", _jax_where(ctx))
    iterable, E = _host_iterable(ctx, spec.args[2])
    written = ctx.host !== nothing && _host_reads_written(ctx.host, iterable)
    if capture
        name = _jax_fresh(ctx, :iterable)
        _jax_emit!(ctx, name * " = " * iterable)
        iterable = name
    end
    iterable, E, written
end
# The header of one iteration specification (`i = 1:n`, `(i, v) = enumerate(x)`),
# with its targets bound as locals.
function _host_iteration!(ctx::_JaxContext, spec, source = _host_iteration_source(ctx, spec))
    iterable, E, written = source
    targets = _host_targets!(ctx, spec.args[1], E; written)
    "for " * targets * " in " * iterable
end

# The Python iterable of `iter` and its element type.
function _host_iterable(ctx::_JaxContext, iter)
    if iter isa Expr && iter.head === :call
        f = _jax_iterator_callee(ctx, iter)
        args = iter.args[2:end]
        if f === Colon() && length(args) == 2
            lo, hi = _jax_expr(ctx, args[1]), _jax_expr(ctx, args[2])
            _each(v -> _jax_python_value(ctx, v), (lo, hi))
            E = _jax_unit_range_eltype(ctx, lo, hi)
            any(v -> v.T isa Type && v.T <: AbstractFloat, (lo, hi)) &&
                _jax_error("a floating-point range `", iter, "` cannot use Python's integer range", _jax_where(ctx))
            indices = "range(" * lo.code * ", " * _jax_plus_one(_jax_range_end(ctx, hi)) * ")"
            return E === Int ? indices : "map(" * _host_dtype(E) * ", " * indices * ")", E
        elseif f === Colon() && length(args) == 3
            lo, step, hi = _vector(a -> _jax_expr(ctx, a), _PyVal, args)
            _each(v -> _jax_python_value(ctx, v), (lo, step, hi))
            _jax_range_of_ints(ctx, lo, step, hi)
            any(v -> v.T isa Type && v.T <: AbstractFloat, (lo, step, hi)) &&
                _jax_error("a floating-point range `", iter, "` cannot use Python's integer range", _jax_where(ctx))
            stop = "(" * _jax_range_end(ctx, hi).code * ") + (1 if " * step.code * " > 0 else -1)"
            return "range(" * lo.code * ", " * stop * ", " * step.code * ")", Int
        elseif f === vec && length(args) == 1
            # The entries of the matrix itself, also those that the loop stores before it gets there.
            return _host_iterable(ctx, args[1])
        elseif f === eachindex && length(args) > 1
            n = _jax_eachindex_length(ctx, _vector(a -> _host_raw(ctx, a), _PyVal, args))
            return "range(1, " * _jax_plus_one(n) * ")", Int
        elseif (f === eachindex || f === keys || f === values || f === pairs) && length(args) == 1
            x = _host_raw(ctx, args[1])
            f in (eachindex, keys) || _jax_python_value(ctx, x)
            if x.T isa Type && x.T <: AbstractDict
                _jax_python_value(ctx, x)
                f === pairs && return x.code * ".items()", Tuple{Base.keytype(x.T),Base.valtype(x.T)}
                f === values && return x.code * ".values()", Base.valtype(x.T)
                return x.code * ".keys()", Base.keytype(x.T)
            end
            _host_one_type(ctx, x)
            f === values && return x.code, _jax_eltype(x.T)
            f === pairs && return "enumerate(" * x.code * ", 1)", Tuple{Int,_jax_eltype(x.T)}
            if f === eachindex && _jax_is_array(x.T)
                n = _jax_python_value(ctx, _jax_function_call(ctx, length, [x]))
                return "range(1, " * _jax_plus_one(n) * ")", Int
            end
            return "range(1, len(" * x.code * ") + 1)", Int
        elseif f === axes && length(args) == 2
            x = _host_raw(ctx, args[1])
            return "range(1, " * _jax_dim_code(ctx, x, parse(Int, string(args[2]))) * " + 1)", Int
        elseif f === enumerate && length(args) == 1
            x, E = _host_iterable(ctx, args[1])
            return "enumerate(" * x * ", 1)", Tuple{Int,E}
        elseif f === zip
            isempty(args) && return "iter(lambda: (), None)", Tuple{}
            parts = _vector(a -> _host_iterable(ctx, a), Any, args)
            return "zip(" * join(_vector(first, String, parts), ", ") * ")", Tuple{_vector(last, Any, parts)...}
        elseif f === reverse && length(args) == 1
            x, E = _host_iterable(ctx, args[1])
            return "reversed(list(" * x * "))", E
        end
    end
    x = _host_raw(ctx, iter)
    _host_iterable_value(ctx, x)
end

# Julia reads each element when the loop reaches it. ravel(order="F") can
# copy the array before the first store. Reverse the axes of a view instead,
# and make a fresh flat iterator for each pass (a saved zip can be reused).
const _HOST_COLUMN_MAJOR = """
class _RKColumnMajor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def __iter__(self):
        return self.array.T.flat

    def __len__(self):
        return self.array.size
"""

function _host_iterable_value(ctx::_JaxContext, x::_PyVal)
    _jax_python_value(ctx, x)
    T = x.T
    T isa Type && T <: Base.Iterators.Zip && return x.code, eltype(T)
    if T isa Type && T <: Iterators.ProductIterator
        helper = _jax_helper!(ctx, "_rk_product_rows", _HOST_PRODUCT_ROWS)
        return helper * "(" * x.code * ")", eltype(T)
    end
    T isa Type && T <: AbstractDict && return x.code * ".items()", Tuple{Base.keytype(T),Base.valtype(T)}
    T isa Type && T <: Tuple && return _host_one_type(ctx, x).code, promote_type(fieldtypes(T)...)
    if T isa Type && T <: AbstractArray && ndims(T) > 1
        helper = _jax_module_helper!(ctx.mod, "_RKColumnMajor", _HOST_COLUMN_MAJOR)
        return helper * "(" * x.code * ")", eltype(T)
    end
    T isa Type && T <: AbstractSet &&
        _jax_error("iterating a `", T, "` has no host translation: Julia iterates a set in ",
                   "its hash order, which a Python set does not follow", _jax_where(ctx))
    T isa Type && T <: AbstractArray || T isa Type && T <: AbstractRange ||
        _jax_error("iterating a `", T, "` has no host translation", _jax_where(ctx))
    x.code, eltype(T)
end

# A loop reads each entry of a tuple as one type, the promoted one.
function _host_one_type(ctx::_JaxContext, x::_PyVal)
    _jax_keeps_types(ctx) && _jax_is_tuple(x.T) || return x
    types = x.origin isa _JaxRecordLayout ? _unique(T for f in x.origin.fields for T in _jax_value_types(f)) :
        _unique(fieldtypes(x.T))
    length(types) > 1 && _jax_error("a loop over a tuple whose entries have several types, ",
                                    "in a program that compares types", _jax_where(ctx))
    x
end

# Host preparation may read all concrete data. A Python iterator in a JAX
# function may read only values available while tracing; converting a tracer
# to a string would otherwise silently print the tracer instead of its value.
function _jax_python_value(ctx::_JaxContext, v::_PyVal)
    _jax_translation_only(v) &&
        _jax_error("using a callable or type as a runtime value has no JAX translation",
                   _jax_where(ctx))
    ctx.host !== nothing || v.static ||
        _jax_error("a Python iterable or string operation needs values known while JAX traces", _jax_where(ctx))
    v
end

# Bind a loop's target (`i`, `(i, v)`) to fresh locals of element type `E`. `written`:
# the loop runs over what a store of this frame can change, as `for r in rows`.
function _host_targets!(ctx::_JaxContext, lhs, @nospecialize(E); written::Bool)
    if lhs isa Symbol
        name = _jax_fresh(ctx, lhs)
        ctx.host === nothing || push!(ctx.host.frame, name)
        ctx.locals[lhs] = _PyVal(name, E, true)
        written && !_jax_is_scalar(E) && push!(ctx.host.enclosing, name)
        return name
    end
    lhs isa Expr && lhs.head === :tuple ||
        _jax_error("the loop target `", lhs, "` has no host translation", _jax_where(ctx))
    parts = map(enumerate(lhs.args)) do (k, t)
        Ek = E isa Type && E <: Tuple && k <= fieldcount(E) ? fieldtype(E, k) : Any
        _host_targets!(ctx, t, Ek; written)
    end
    "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
end

_host_statements(body) = body isa Expr && body.head === :block ? body.args : Any[body]

function _host_body!(ctx::_JaxContext, body)
    ctx.host.depth += 1
    n = length(ctx.scope.lines)
    try
        _jax_statements(ctx, _host_statements(body); value = false)
    finally
        length(ctx.scope.lines) == n && _jax_emit!(ctx, "pass")
        ctx.host.depth -= 1
    end
end
# The names that a loop's `body` stores into: the next pass stores into what they get in this one.
# So it does into what `v` gets where the body has `w = v` for such a name `w`.
function _host_passed!(ctx::_JaxContext, body)
    held(s) = haskey(ctx.locals, s) && !_jax_translation_only(ctx.locals[s]) && ctx.locals[s].T !== Union{} &&
        _host_is_numeric_array(ctx.locals[s].T) && ctx.locals[s].code in ctx.host.safe
    names = filter!(held, first(_host_targets((body,))))
    found = _host_loop_writes(ctx, body, names, _host_given_names!(Tuple{Symbol,Symbol}[], body))
    _each(s -> push!(ctx.host.passed, ctx.locals[s].code), found)
end
# A later pass may write an array through a name it received on the
# previous pass. Own that array before entering the loop. Copying it
# inside the loop breaks the link with names kept by earlier passes.
function _host_loop_arrays!(ctx, body)
    given = _host_given_names!(Tuple{Symbol,Symbol}[], body)
    isempty(given) && return
    names = Set{Symbol}()
    for pair in given, s in pair
        v = get(ctx.locals, s, nothing)
        v === nothing || _jax_translation_only(v) || v.T === Union{} ||
            !_host_is_numeric_array(v.T) || _host_listed(ctx, v.code) || push!(names, s)
    end
    for s in sort!(collect(_host_loop_writes(ctx, body, names, given)))
        s in names && _host_own_together!(ctx, s)
    end
end
function _host_loop_writes(ctx, body, names, given)
    written = _host_written_names(ctx, body, names)
    isempty(written) && return written
    for _ in names
        count = length(written)
        for (s, from) in given
            s in written && from in names && push!(written, from)
        end
        length(written) == count && break
    end
    written
end
# Each `s = from` of two names in `ex`, also in `a, s = b, from`.
function _host_given_names!(given, ex)
    ex isa Expr || return given
    ex.head in (:quote, :inert, :->, :function) && return given
    if ex.head === :(=)
        to, from = ex.args
        together = Meta.isexpr(to, :tuple) && Meta.isexpr(from, :tuple) && length(to.args) == length(from.args)
        _each(((a, b),) -> a isa Symbol && b isa Symbol && push!(given, (a, b)), together ? _zip(to.args, from.args) : ((to, from),))
    end
    _each(a -> _host_given_names!(given, a), ex.args)
    given
end
# Those of `passed` that `lhs = rhs` gives a new array, such as `v` in `v[1] = 0.0; v = x[1:4]`. In
# NumPy that is a part of `x`, so `_host_bind!` copies it. `v = w` gives the array of `w`, which the
# store has to reach, and so may `v = f(w)`: what is not seen to be new is none of them.
function _host_made(ctx::_JaxContext, lhs, rhs)
    made, h = Set{Symbol}(), ctx.host
    isempty(h.passed) && return made
    named(s) = s isa Symbol && haskey(ctx.locals, s) && !_jax_translation_only(ctx.locals[s]) && ctx.locals[s].code in h.passed
    callee = head -> _jax_call_callee(ctx, head)
    known(a::Symbol) = haskey(ctx.locals, a) && !_jax_translation_only(ctx.locals[a]) && ctx.locals[a].T !== Union{} &&
        _host_is_numeric_array(ctx.locals[a].T)
    known(a) = _host_gives_new(ctx, callee(a.args[1]), 0)
    # A slice in `@views` is none, but that of a function called there is.
    new(a) = h.views ? Meta.isexpr(a, :call) && known(a) : _jax_new_array(a, callee, false, known)
    if !Meta.isexpr(lhs, :tuple)
        named(lhs) && new(rhs) && push!(made, lhs)
    elseif Meta.isexpr(rhs, :tuple)
        length(lhs.args) == length(rhs.args) && _each(((s, a),) -> named(s) && new(a) && push!(made, s), _zip(lhs.args, rhs.args))
    elseif Meta.isexpr(rhs, :call)
        f = callee(rhs.args[1])
        _each(((k, s),) -> named(s) && _host_gives_new(ctx, f, k) && push!(made, s), enumerate(lhs.args))
    end
    made
end
# Whether what the function `f` returns, or entry `k` of the tuple that it returns, is seen to be a
# new array: `part(x) = x[1:4]`.
function _host_gives_new(ctx::_JaxContext, f, k::Int)
    f isa Function || return false
    key = (:gives_new, objectid(f), f, k)
    haskey(ctx.mod.helper_names, key) && return ctx.mod.helper_names[key]::Bool
    # One that calls itself is not seen.
    ctx.mod.helper_names[key] = false
    sources = _jax_recorded_sources(f)
    ctx.mod.helper_names[key] = !isempty(sources) && _all_of(sources) do (names, body, mod, _, captures, others)
        around, own = _jax_source_callee(mod, captures), _jax_rebound_names!(union!(_symbol_set(names), _symbol_set(others)), body)
        # A function that the body defines has no name outside it.
        _jax_defines_function(body) && return false
        callee(head) = _symbol_in(head, own) ? nothing : around(head)
        known(a) = a isa Expr && _host_gives_new(ctx, callee(a.args[1]), 0)
        values = _jax_returned_values!(Any[], body)
        !isempty(values) && _all_of(values) do value
            k == 0 && return _jax_new_array(value, callee, false, known)
            Meta.isexpr(value, :tuple) && k <= length(value.args) || return false
            _all_of(a -> !Meta.isexpr(a, (:parameters, :...)), value.args) && _jax_new_array(value.args[k], callee, false, known)
        end
    end
end
_jax_defines_function(ex) = ex isa Expr && (ex.head === :function || ex.head === :(=) && Meta.isexpr(ex.args[1], (:call, :where)) ||
    ex.head === :(=) && Meta.isexpr(ex.args[2], :->) || _any_of(_jax_defines_function, ex.args))
# Returns the locals at each `break` and `continue` of this loop (`_host_jump`).
# `targets` are the names its header gives values.
function _host_loop_body!(ctx::_JaxContext, body, targets = ())
    outer, unbound = ctx.host.jumped, copy(ctx.unbound)
    ctx.host.jumped = Dict{Symbol,_PyVal}[]
    try
        _jax_hide_body_locals!(ctx, body, targets)
        _host_body!(ctx, body)
        _host_check_rows!(ctx, nothing; owned = true)
        ctx.host.jumped
    finally
        ctx.host.jumped = outer
        ctx.unbound = unbound
    end
end

# The arrays that the header of a loop reads and that its body writes into through a function,
# `for q in v; f!(v); end`, are this frame's own before the loop, which then runs over what is
# written. `wanted` are more of them, those that an earlier translation of the body copied.
function _host_loop!(ctx::_JaxContext, specs, body, wanted, inner)
    h, read = ctx.host, Set{Symbol}()
    _each(spec -> spec isa Expr && length(spec.args) == 2 && Emission.all_symbols!(read, spec.args[2]), specs)
    filter!(s -> haskey(ctx.locals, s) && !_jax_translation_only(ctx.locals[s]) && _jax_is_array(ctx.locals[s].T), read)
    # A list made of `s` holds its arrays, so those are copied after it.
    for s in sort!(collect(read))
        (s, :list) in wanted && _host_listify!(ctx, s)
        (s, :deep) in wanted && _host_own_deep!(ctx, s)
        (s, :own) in wanted && _host_own!(ctx, s)
    end
    numbers = filter(s -> _host_is_numeric_array(ctx.locals[s].T), read)
    for a in h.missed::Vector{_JaxAddedStore}
        a.name in numbers && any(((l, _),) -> l.kind === :entry, a.missed.steps) &&
            first(first(a.missed.steps)).kind === :shape && _host_own_together!(ctx, a.name)
    end
    for s in sort!(collect(_host_written_names(ctx, body, numbers)))
        s in numbers && _host_own!(ctx, s)
    end
    names = Dict{String,Symbol}(ctx.locals[s].code => s for s in sort!(collect(read)))
    kinds(code) = Set{Symbol}(k for (k, held) in ((:own, h.safe), (:deep, h.deep), (:list, h.lists)) if code in held)
    _HostLoop(names, Dict{String,Set{Symbol}}(c => kinds(c) for c in keys(names) if c in h.safe), Dict{String,String}(),
              Set{Tuple{Symbol,Symbol}}(), inner)
end
_host_for(ctx::_JaxContext, ex) = _host_settled_types(() -> _host_known_for(ctx, ex), ctx)
function _host_known_for(ctx::_JaxContext, ex)
    known = isempty(ctx.host.loops) ? nothing : get(last(ctx.host.loops).inner, ex, nothing)
    known === nothing ? _host_for(ctx, ex, Set{Tuple{Symbol,Symbol}}(), IdDict{Any,Any}()) : _host_for(ctx, ex, known...)
end
function _host_for(ctx::_JaxContext, ex, wanted::Set{Tuple{Symbol,Symbol}}, inner)
    binding, body = ex.args
    specs = binding isa Expr && binding.head === :block ?
        Any[a for a in binding.args if !(a isa LineNumberNode)] : Any[binding]
    _host_prepare!(ctx, Any[body])
    _host_loop_arrays!(ctx, body)
    start = copy(ctx.locals), _host_remember(ctx.host), copy(ctx.scope.values), length(ctx.scope.lines)
    loop = _host_loop!(ctx, specs, body, wanted, inner)::_HostLoop
    before, first_line = copy(ctx.locals), length(ctx.scope.lines) + 1
    facts = _host_facts(ctx.host)
    indent, copied = ctx.scope.indent, copy(ctx.host.passed)
    _host_passed!(ctx, body)
    jumped = try
        for spec in specs
            _jax_emit!(ctx, _host_iteration!(ctx, spec) * ":")
            ctx.scope.indent += 1
        end
        push!(ctx.host.loops, loop)
        targets = Set{Symbol}()
        _each(spec -> _jax_binder_names!(targets, spec.args[1]), specs)
        _host_loop_body!(ctx, body, targets)
    finally
        filter!(l -> l !== loop, ctx.host.loops)
        ctx.scope.indent, ctx.host.passed = indent, copied
    end
    tried, wanted = wanted, union(wanted, loop.wanted)
    isempty(ctx.host.loops) || (last(ctx.host.loops).inner[ex] = (wanted, inner))
    # What the header reads was not this frame's own, although the body writes into it.
    if !isempty(loop.wanted)
        issubset(loop.wanted, tried) &&
            _jax_error("the loop over `", first(first(loop.wanted)), "`, which its body writes into, has no host translation",
                       _jax_where(ctx))
        locals, known, values, lines = start
        empty!(ctx.locals); merge!(ctx.locals, locals)
        _host_go_back!(ctx.host, known)
        empty!(ctx.scope.values); merge!(ctx.scope.values, values)
        resize!(ctx.scope.lines, lines)
        return _host_for(ctx, ex, wanted, inner)
    end
    _each(((code, held),) -> insert!(ctx.scope.lines, first_line, "    "^indent * held * " = " * code),
          sort!(collect(loop.held); rev = true))
    # The outer locals keep their names; the body's own end with it. The
    # loop runs its body any number of times, none included.
    after = _host_loop_locals(ctx, before, jumped, body, specs)
    empty!(ctx.locals); merge!(ctx.locals, after)
    _host_join_facts!(ctx.host, facts, _host_facts(ctx.host); owned = true)
    _PyVal("None", Nothing, true)
end

_host_while(ctx::_JaxContext, ex) = _host_settled_types(() -> _host_repeated(ctx, ex), ctx)
function _host_repeated(ctx::_JaxContext, ex)
    condition_ex, body = ex.args
    _host_prepare!(ctx, Any[condition_ex, body])
    _host_loop_arrays!(ctx, Expr(:block, condition_ex, body))
    before = copy(ctx.locals)
    condition, lines = _host_capture(() -> _jax_expr(ctx, condition_ex), ctx)
    if isempty(lines)
        _jax_emit!(ctx, "while " * condition.code * ":")
    else
        # A condition with statements of its own is evaluated before each pass.
        _jax_emit!(ctx, "while True:")
        _host_emit_lines!(ctx, lines, 1)
        _jax_emit!(ctx, "    if not (" * condition.code * "):")
        _jax_emit!(ctx, "        break")
    end
    facts, copied = _host_facts(ctx.host), copy(ctx.host.passed)
    _host_passed!(ctx, Expr(:block, condition_ex, body))
    ctx.scope.indent += 1
    jumped = try
        _host_loop_body!(ctx, body)
    finally
        ctx.scope.indent -= 1
        ctx.host.passed = copied
    end
    after = _host_loop_locals(ctx, before, jumped, body)
    empty!(ctx.locals); merge!(ctx.locals, after)
    _host_join_facts!(ctx.host, facts, _host_facts(ctx.host); owned = true)
    _PyVal("None", Nothing, true)
end

# --- comprehensions, generators, do-blocks -------------------------------------------

# The state of a Python function inside this frame, whose own names are `names`.
function _host_nested_state(ctx::_JaxContext, names)
    # The lists and arrays of the frame around it stay what they are here.
    h, host = ctx.host, _HostState(Set{String}(names); in_function = true)
    union!(host.lists, h.lists); union!(host.maybe, h.maybe)
    _host_inside!(host, h)
    host.views = h.views
    host.missed, host.grown = h.missed, h.grown
    union!(host.viewed, h.viewed)
    # It stores into an array of that frame as the frame itself does.
    union!(host.safe, h.safe); union!(host.deep, h.deep)
    union!(host.outside, h.outside, (l.code for l in values(ctx.locals) if !_jax_translation_only(l)))
    host
end
# A nested function over `params` (Julia names, of `types`) whose body `build`
# translates, in a frame of its own. Returns its name and its value's type.
function _host_nested_function!(ctx::_JaxContext, hint, params::Vector{Symbol}, types, build)
    name = _jax_fresh(ctx, hint)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    names = [_jax_identifier(inner.used, p) for p in params]
    saved = (copy(ctx.locals), ctx.host)
    ctx.host === nothing || (ctx.host = _host_nested_state(ctx, names))
    ctx.scope = inner
    v = try
        for (p, n, T) in _zip(params, names, types)
            ctx.locals[p] = _PyVal(n, T, true)
        end
        _jax_one_type(ctx, _jax_python_value(ctx, _host_read(ctx, build())))
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved[1])
        ctx.host = saved[2]
    end
    push!(outer.lines, "    "^outer.indent * "def " * name * "(" * join(names, ", ") * "):")
    append!(outer.lines, inner.lines)
    v.T === Union{} || push!(outer.lines, "    "^inner.indent * "return " * v.code)
    name, v.T
end

# The clauses of a generator (`for i in r if c`), its element's Python
# expression and type. Iterables after the first must be expressions.
function _host_generator(ctx::_JaxContext, gen::Expr; column_major::Bool = false,
                         before_body = nothing, capture = false)
    gen.head === :flatten && return _host_flat_generator(ctx, gen)
    body = gen.args[1]
    specs = Any[gen.args[2:end]...]
    condition = nothing
    if length(specs) == 1 && specs[1] isa Expr && specs[1].head === :filter
        condition = specs[1].args[1]
        specs = Any[specs[1].args[2:end]...]
    end
    # Save the iterables before binding any targets. An assignment in
    # `init` can replace a name, while a store still changes the same array.
    sources = capture ? _vector(s -> _host_iteration_source(ctx, s; capture = true), Tuple{String,Any,Bool}, specs) :
        nothing
    before_body === nothing || before_body()
    before = copy(ctx.locals)
    clauses = String[]
    bound = Symbol[]
    try
        for (k, spec) in enumerate(specs)
            header, lines = _host_capture(ctx) do
                sources === nothing ? _host_iteration!(ctx, spec) : _host_iteration!(ctx, spec, sources[k])
            end
            k == 1 ? _host_emit_lines!(ctx, lines) : isempty(lines) ||
                _jax_error("a generator whose inner range needs statements has no host ",
                           "translation", _jax_where(ctx))
            push!(clauses, header)
            append!(bound, _host_target_symbols(spec.args[1]))
        end
        if (column_major || capture) && length(specs) > 1
            # Julia's product iterator varies its first index fastest. Python
            # product varies the last; reverse both inputs and yielded tuples.
            # Each input is evaluated once, in authored order.
            product = _jax_helper!(ctx, "_rk_product", raw"""
def _rk_product(*iterables):
    import itertools
    return (tuple(reversed(item)) for item in itertools.product(*reversed(iterables)))
""")
            parts = [split(c[5:end], " in "; limit = 2) for c in clauses]
            clauses = ["for (" * join(first.(parts), ", ") * ") in " * product *
                       "(" * join(last.(parts), ", ") * ")"]
        end
        element, E = _host_inline_or_function(ctx, :element, bound, body)
        if Meta.isexpr(body, :call) && _symbol_haskey(ctx.locals, body.args[1]) &&
                _host_given_writer(ctx, ctx.locals[body.args[1]::Symbol]) &&
                any(a -> _symbol_in(a, bound) && _jax_is_array(ctx.locals[a::Symbol].T), body.args[2:end])
            _jax_error("`", body, "` may change the array it receives in a generator. ",
                       "The generator passes a copy of that array to the callback", _jax_where(ctx))
        end
        if condition !== nothing
            test, _ = _host_inline_or_function(ctx, :keep, bound, condition)
            push!(clauses, "if " * test)
        end
        return element, join(clauses, " "), E, length(specs)
    finally
        empty!(ctx.locals); merge!(ctx.locals, before)
    end
end
# `[x for j in a for i in b]`: one iteration per level, outermost first, each
# level's range and filter over the targets of the levels before it, as
# Python's nested clauses read them. Its value is a flat vector.
function _host_flat_generator(ctx::_JaxContext, gen::Expr)
    levels = Any[]
    while gen isa Expr && gen.head === :flatten
        inner = only(gen.args)
        push!(levels, inner.args[2:end])
        gen = inner.args[1]
    end
    gen isa Expr && gen.head === :generator ||
        _jax_error("the generator `", gen, "` has no host translation", _jax_where(ctx))
    push!(levels, gen.args[2:end])
    before = copy(ctx.locals)
    clauses = String[]
    bound = Symbol[]
    try
        for (k, specs) in enumerate(levels)
            condition = nothing
            if length(specs) == 1 && specs[1] isa Expr && specs[1].head === :filter
                condition = specs[1].args[1]
                specs = specs[1].args[2:end]
            end
            length(specs) == 1 ||
                _jax_error("a nested generator level over ", length(specs), " ranges has no ",
                           "host translation", _jax_where(ctx))
            header, lines = _host_capture(() -> _host_iteration!(ctx, only(specs)), ctx)
            k == 1 ? _host_emit_lines!(ctx, lines) : isempty(lines) ||
                _jax_error("a generator whose inner range needs statements has no host ",
                           "translation", _jax_where(ctx))
            push!(clauses, header)
            append!(bound, _host_target_symbols(only(specs).args[1]))
            if condition !== nothing
                test, _ = _host_inline_or_function(ctx, :keep, bound, condition)
                push!(clauses, "if " * test)
            end
        end
        element, E = _host_inline_or_function(ctx, :element, bound, gen.args[1])
        return element, join(clauses, " "), E, 1
    finally
        empty!(ctx.locals); merge!(ctx.locals, before)
    end
end
_host_target_symbols(lhs) = lhs isa Symbol ? Symbol[lhs] :
    vcat((_host_target_symbols(t) for t in lhs.args)...)

# `ex` over the generator targets `bound`: an expression when it needs no
# statements, else a call of a nested function of the targets.
_host_inline_or_function(ctx::_JaxContext, hint, bound::Vector{Symbol}, ex) =
    _host_inline_or_function(() -> _jax_expr(ctx, ex), ctx, hint, bound, ex)
# `build` translates it: `ex`, or a call that has no expression of its own.
function _host_inline_or_function(build, ctx::_JaxContext, hint, bound::Vector{Symbol}, ex = nothing)
    locals, known, unbound = copy(ctx.locals), _host_remember(ctx.host), copy(ctx.unbound)
    own = _jax_own_locals(ctx, ex, bound)
    function element()
        _jax_unassigned!(ctx, own)
        build()
    end
    v, lines = _host_capture(element, ctx)
    ctx.unbound = unbound
    _each(n -> haskey(locals, n) && (ctx.locals[n] = locals[n]), own)
    _jax_one_type(ctx, _jax_python_value(ctx, v))
    isempty(lines) && return v.code, v.T
    empty!(ctx.locals); merge!(ctx.locals, locals)
    _host_go_back!(ctx.host, known)
    # What it changes belongs to this frame first: Python calls the function for each element.
    _, written, nested = _host_targets((ex,))
    grown = _host_grown((ex,))
    arrays = Set{Symbol}(s for (s, l) in ctx.locals if !(s in bound) && !_jax_translation_only(l) && _host_is_numeric_array(l.T))
    union!(written, _host_written_names(ctx, ex, arrays))
    for s in sort!(collect(union(written, grown)))
        !(s in bound) && haskey(ctx.locals, s) && _jax_is_array(ctx.locals[s].T) || continue
        s in grown ? _host_listify!(ctx, s) : s in nested ? _host_own_deep!(ctx, s) : _host_own!(ctx, s)
    end
    names = [ctx.locals[s].code for s in bound]
    types = Any[ctx.locals[s].T for s in bound]
    fname, T = _host_nested_function!(ctx, hint, bound, types, element)
    fname * "(" * join(names, ", ") * ")", T
end

# A list of `E` values as the Julia vector (or matrix, `rank` 2) it stands for.
function _host_collected(code::AbstractString, @nospecialize(E), rank::Int = 1)
    E isa Type && E <: Number || return _PyVal(code, Array{E,rank}, true)
    _PyVal("np.asarray(" * code * ", dtype=" * _host_dtype(E) * ")", Array{E,rank}, true)
end

# Product axes stay runtime sequences. Python's product advances its last
# axis first; reverse both the axes and each row to retain Julia's order.
const _HOST_PRODUCT_ROWS = """
def _rk_product_rows(axes):
    import itertools
    return (row[::-1] for row in itertools.product(
        *(np.ravel(a, order="F") for a in axes[::-1])))
"""

const _HOST_COLLECT_PRODUCT = """
def _rk_collect_product(axes):
    shape = tuple(n for a in axes for n in np.shape(a))
    result = np.empty(shape, dtype=object, order="F")
    flat = result.reshape(-1, order="F")
    for i, row in enumerate(_rk_product_rows(axes)):
        flat[i] = row
    return result
"""

function _jax_function_call(ctx::_JaxContext, ::typeof(Iterators.product), args::Vector{_PyVal})
    ctx.host === nothing &&
        _jax_error("`Iterators.product` needs host data preparation", _jax_where(ctx))
    # NumPy flattening preserves numerical array axes (including ranges).
    # Structured elements would be flattened into their fields instead.
    all(a -> _jax_is_array(a.T) && eltype(a.T) <: Number, args) ||
        _jax_error("`Iterators.product` with axes other than numerical arrays or ranges has no host translation",
                   _jax_where(ctx))
    _PyVal(_jax_tuple_code(args), _jax_return_type(Iterators.product, Any[a.T for a in args]), true)
end

function _host_collect_product(ctx::_JaxContext, x::_PyVal)
    rows = _jax_helper!(ctx, "_rk_product_rows", _HOST_PRODUCT_ROWS)
    text = replace(_HOST_COLLECT_PRODUCT, "_rk_product_rows(" => rows * "(")
    helper = _jax_helper!(ctx, "_rk_collect_product", text)
    _PyVal(helper * "(" * x.code * ")", _jax_return_type(collect, Any[x.T]), true)
end

# A comprehension; with `T`, a typed one (`T[f(x) for x in xs]`), whose
# elements are converted to `T` as Julia's `convert` does.
function _host_comprehension(ctx::_JaxContext, gen::Expr, T = nothing)
    element, clauses, E, n = _host_generator(ctx, gen)
    if T !== nothing
        element = _host_convert(ctx, element, E, T)
        E = T
    end
    if n == 2 && !occursin(" if ", clauses)
        # `[f(i, j) for i in a, j in b]` is the matrix of rows `i`.
        outer, inner = split(clauses, r" (?=for )"; limit = 2)
        return _host_collected("[[" * element * " " * inner * "] " * outer * "]", E, 2)
    end
    n == 1 || occursin(" if ", clauses) ||
        _jax_error("a comprehension over ", n, " ranges has no host translation", _jax_where(ctx))
    _host_collected("[" * element * " " * clauses * "]", E)
end

const _HOST_CONVERT = """
def _rk_convert(x, name, integer=False, low=None, high=None):
    # Julia's convert of one number to the type `name`: nothing (None) raises,
    # as Julia's MethodError does. An integer type takes a whole number from
    # `low` to `high` only, as Julia's InexactError says.
    if x is None:
        raise TypeError("MethodError: Cannot `convert` an object of type Nothing to an object of type " + name)
    if integer:
        whole = int(x) if x - x == 0 else None
        if whole is None or whole != x or low is not None and not low <= whole <= high:
            raise ValueError("InexactError: " + name + "(" + str(x) + ")")
        return whole
    return x
"""
# Whether the integer type `E` holds every number of the type `S`.
_host_holds(@nospecialize(E), @nospecialize(S)) = S <: Integer && isconcretetype(S) &&
    (E === BigInt || S !== BigInt && isconcretetype(E) && typemin(E) <= typemin(S) && typemax(S) <= typemax(E))
# The Python expression `code` (a value of type `E`) converted to `T`, as
# Julia's `convert(T, x)` for an element of a typed array literal: itself
# when NumPy's conversion to `T`'s dtype is Julia's, else through a check
# that raises where Julia's does.
function _host_convert(ctx::_JaxContext, code::AbstractString, @nospecialize(E), @nospecialize(T))
    T isa Type && E isa Type || _jax_error("converting a `", E, "` to `", T, "`", _jax_where(ctx))
    E <: T && return code
    S = Base.nonnothingtype(E)
    T <: Number && S <: Real && (S === E || Nothing <: E) ||
        _jax_error("converting a `", E, "` to `", T, "` has no host translation", _jax_where(ctx))
    T <: AbstractFloat || T <: Integer && isconcretetype(T) ||
        _jax_error("converting a `", E, "` to `", T, "` has no host translation", _jax_where(ctx))
    checked = T <: Integer && !_host_holds(T, S)
    S === E && !checked && return code
    helper = _jax_helper!(ctx, "_rk_convert", _HOST_CONVERT)
    bounds = !checked ? "" : T === BigInt ? ", True" :
        ", True, " * string(BigInt(typemin(T))) * ", " * string(BigInt(typemax(T)))
    helper * "(" * code * ", " * repr(string(T)) * bounds * ")"
end

const _HOST_SOME_ENTRIES = """
def _rk_some_entries(entries):
    if not entries:
        raise ValueError("ArgumentError: reducing over an empty collection is not allowed")
    return entries
"""
const _HOST_REDUCTIONS = Dict{Any,String}(sum => "sum", maximum => "max", minimum => "min",
                                          any => "any", all => "all")
function _host_generator_reduce(ctx::_JaxContext, f, element, clauses, E, init)
    R = f in (any, all) ? Bool : _jax_reduced_type(f, E)
    # Julia adds a `Bool` or a narrow integer as the wider integer it sums to;
    # Python's `sum` of NumPy's narrow integers would wrap around.
    f === sum && R !== E && (element = "int(" * element * ")")
    # As `sum(x; init)` of an array (`_jax_entries_beside_init`).
    f in (sum, prod) && init !== nothing && _jax_check_generator_init(ctx, init, E)
    _jax_float_type() === Float64 && E === Float32 && init !== nothing && init.T === Float64 &&
        (element = "np.float64(" * element * ")")
    entries = "[" * element * " " * clauses * "]"
    if f in (maximum, minimum) && init !== nothing
        return _jax_generator_extremum(ctx, f, entries, String[], E, init)
    end
    # Julia has no value for `sum` and `prod` of nothing; Python gives 0 and 1.
    some = f in (sum, prod) && init === nothing
    some && (entries = _jax_helper!(ctx, "_rk_some_entries", _HOST_SOME_ENTRIES) * "(" * entries * ")")
    # Python's `max` and `min` skip a NaN that is not their first entry.
    code = f === prod ? "np.prod(" * entries * ")" :
        f in (maximum, minimum) && E isa Type && E <: AbstractFloat ?
            (f === maximum ? "np.max(" : "np.min(") * entries * ")" :
        some ? "sum(" * entries * ")" :
        _HOST_REDUCTIONS[f] * "(" * element * " " * clauses * ")"
    result = _PyVal(code, R, true)
    if init !== nothing
        result = _PyVal(_py_infix(f === sum ? "+" : "*", [init.code, result.code]),
                        promote_type(_jax_typeof(init), R), true)
    end
    result
end

# `map(xs...) do args... body end`: the body as a function of one element of
# each collection, called on each. A `plate` over data (a binder's data-only
# column, such as a per-group step count) is the same map on the host.
function _host_do(ctx::_JaxContext, ex)
    call, lambda = ex.args
    call isa Expr && call.head === :call && lambda isa Expr && lambda.head === :-> ||
        _jax_error("the do-block `", ex, "` has no host translation", _jax_where(ctx))
    head = call.args[1]
    f = head isa Symbol && _jax_has_local(ctx, head) ? _jax_local_callable(ctx, head) :
        _jax_resolve(ctx, head)
    f in (map, plate) || return _jax_expr(ctx, _jax_desugar_do(call, lambda))
    params = lambda.args[1]
    params isa Symbol || Meta.isexpr(params, :tuple) && all(p -> p isa Symbol, params.args) ||
        _jax_error("a do-block that destructures its argument has no host translation. ",
                   "Name the argument and unpack it inside the body", _jax_where(ctx))
    names = params isa Symbol ? Symbol[params] : Symbol[p for p in params.args]
    assigned, written = _host_targets(Any[lambda.args[2]])
    any(s -> haskey(ctx.locals, s), union(assigned, written)) &&
        _jax_error("a do-block that assigns a local of its caller has no host translation",
                   _jax_where(ctx))
    collections = [_host_iterable(ctx, a) for a in call.args[2:end]]
    length(names) == length(collections) ||
        _jax_error("a do-block with ", length(names), " arguments over ", length(collections),
                   " collections", _jax_where(ctx))
    types = Any[last(c) for c in collections]
    fname, E = _host_nested_function!(ctx, :element, names, types, () -> _jax_expr(ctx, lambda.args[2]))
    targets = [_jax_fresh(ctx, n) for n in names]
    iterable = length(collections) == 1 ? first(only(collections)) :
        "zip(" * join(first.(collections), ", ") * ")"
    _host_collected("[" * fname * "(" * join(targets, ", ") * ") for " *
                    (length(targets) == 1 ? only(targets) : join(targets, ", ")) * " in " *
                    iterable * "]", E)
end

# `filter(f, v)`: the entries of the vector `v` that `f` keeps, in order.
# `filter!(f, v)` keeps them in `v` itself, a list shrunk in place, as
# Julia's shrinks the vector; of a temporary, it is `filter`.
function _host_filter(ctx::_JaxContext, f, positional)
    pred = _jax_expr(ctx, positional[1])
    s, c = f === filter! ? _host_target(ctx, positional[2]) : (nothing, _host_raw(ctx, positional[2]))
    _jax_is_array(c.T) && _jax_rank(c.T) == 1 ||
        _jax_error("`", f, "` of a `", c.T, "` has no host translation", _jax_where(ctx))
    f === filter! && (s === nothing ? _host_temporary!(ctx, f, positional[2]) : _host_grows!(ctx, positional[2], c.code))
    s === nothing || (c = _host_listify!(ctx, s))
    x, fs, vs = gensym(:x), gensym(:keep), gensym(:values)
    saved = copy(ctx.locals)
    element, clauses = try
        ctx.locals[fs] = pred
        ctx.locals[vs] = c
        e, cl, _, _ = _host_generator(ctx, Expr(:generator, x, Expr(:filter, :($fs($x)), :($x = $vs))))
        e, cl
    finally
        empty!(ctx.locals); merge!(ctx.locals, saved)
    end
    s === nothing && return _host_collected("[" * element * " " * clauses * "]", eltype(c.T))
    _jax_emit!(ctx, c.code * "[:] = [" * element * " " * clauses * "]")
    ctx.locals[s]
end

# --- calls ----------------------------------------------------------------------------

# `k => v` as the tuple `(k, v)`, where a block ends in it too.
_host_pair(ex) = Meta.isexpr(ex, :call, 3) && ex.args[1] === :(=>) ? Expr(:tuple, ex.args[2:end]...) :
    Meta.isexpr(ex, :block) && !isempty(ex.args) ? Expr(:block, ex.args[1:end-1]..., _host_pair(last(ex.args))) : ex
# Calls that read a collection in place; `nothing` for any other.
function _host_call(ctx::_JaxContext, f, positional, kwargs)
    if f in (sort, sort!, sortperm) && length(positional) == 1 && first.(kwargs) == [:by]
        return _host_sort_by(ctx, f, positional[1], _jax_expr(ctx, last(only(kwargs))))
    end
    isempty(kwargs) || return nothing
    if length(positional) == 1 && (f === collect || f isa Type && (f <: AbstractDict || f <: AbstractSet))
        ex = only(positional)
        if ex isa Expr && ex.head === :generator
            f isa Type && f <: AbstractDict && (ex = Expr(:generator, _host_pair(ex.args[1]), ex.args[2:end]...))
            element, clauses, E, _ = _host_generator(ctx, ex)
            v = _host_collected("[" * element * " " * clauses * "]", E)
            return f === collect ? v : _host_construct(ctx, f, [v])
        elseif f === collect && ex isa Expr && ex.head === :call &&
               _symbol_in(ex.args[1], (:keys, :values, :pairs))
            iterable, E = _host_iterable(ctx, ex)
            return _host_collected("list(" * iterable * ")", E)
        end
    end
    (f === sort! || f === unique!) && length(positional) == 1 &&
        return _host_rewrite!(ctx, f, positional[1])
    listed = _host_list_read(ctx, f, positional)
    listed === nothing || return listed
    (f === filter || f === filter!) && length(positional) == 2 &&
        return _host_filter(ctx, f, positional)
    # `sizehint!(v, n)` only reserves room: Julia returns `v` itself.
    if f === sizehint! && length(positional) == 2
        _jax_expr(ctx, positional[2])
        return _host_raw(ctx, positional[1])
    end
    if f === push! || f === append! || f === union!
        length(positional) >= 2 || return nothing
        c = _host_grown_target!(ctx, f, positional[1])
        f === union! && !(c.T isa Type && c.T <: AbstractSet) &&
            _jax_error("`union!` of a `", c.T, "` has no host translation", _jax_where(ctx))
        for a in positional[2:end]
            v = _jax_expr(ctx, a)
            _jax_translation_only(v) &&
                _jax_error("storing a callable or type in a collection has no host translation",
                           _jax_where(ctx))
            if f === push! && _host_rows(c.T)
                v.code == "[]" && _host_is_numeric_array(v.T) && (v = _host_read(ctx, v))
                v = _host_held(ctx, c, v)
            elseif f === append! && _host_rows(c.T) && _jax_ragged(v.T) &&
                   eltype(c.T) !== eltype(v.T) && _host_is_numeric_array(eltype(v.T))
                # append! converts each row on insertion just as push! does.
                name = _jax_fresh(ctx, :row)
                row = _PyVal(name, eltype(v.T), true)
                held = _host_held(ctx, c, row)
                held === row || (v = _PyVal("[" * held.code * " for " * name * " in " * v.code * "]", c.T))
            end
            code = c.T isa Type && c.T <: AbstractSet ?
                (f === push! ? ".add(" * _host_set_key(ctx, v) * ")" :
                 ".update(" * _host_set_keys(ctx, v) * ")") :
                (f === push! ? ".append(" : ".extend(") * v.code * ")"
            _jax_emit!(ctx, _py_atom(c.code) * code)
            isempty(ctx.host.missed) || !_host_rows(c.T) ||
                _each(m -> push!(ctx.host.apart, (c.code, m)), _host_copied(ctx.host, v.code))
        end
        return c
    end
    length(positional) == 1 && (f === length || f === isempty) || length(positional) == 2 &&
        f in (haskey, in, ∈) || length(positional) == 3 && f in (get, get!) ||
        length(positional) == 2 && f === delete! || return nothing
    c = _host_raw(ctx, positional[f in (in, ∈) ? 2 : 1])
    f === length && return _host_length(ctx, c)
    f === isempty && return _PyVal("(" * _host_length(ctx, c).code * " == 0)", Bool, true)
    key = _jax_expr(ctx, positional[f in (in, ∈) ? 1 : 2])
    f === get && _jax_is_array(c.T) &&
        return _jax_function_call(ctx, get, _PyVal[c, key, _jax_expr(ctx, positional[3])])
    if c.T isa Type && c.T <: AbstractSet
        (f === in || f === ∈) &&
            return _PyVal("(" * _host_set_key(ctx, key) * " in " * c.code * ")", Bool, true)
        f === delete! || _jax_error("`", f, "` of a `", c.T, "` has no host translation",
                                    _jax_where(ctx))
        _jax_emit!(ctx, _py_atom(c.code) * ".discard(" * _host_set_key(ctx, key) * ")")
        return c
    end
    (f === haskey || f === in || f === ∈) && return _PyVal("(" * key.code * " in " * c.code * ")", Bool, true)
    c.T isa Type && c.T <: AbstractDict ||
        _jax_error("`", f, "` of a `", c.T, "` has no host translation", _jax_where(ctx))
    if f === delete!
        _jax_emit!(ctx, c.code * ".pop(" * key.code * ", None)")
        return c
    end
    default = _jax_expr(ctx, positional[3])
    v = _PyVal(c.code * (f === get ? ".get(" : ".setdefault(") * key.code * ", " * default.code * ")",
               Base.valtype(c.T), true)
    # `get!` writes the dictionary: bind it where it runs, so the write
    # happens even when the source discards its value (a statement
    # `get!(d, k, v)`), and before any later read of `d`.
    f === get! ? _jax_bind!(ctx, :value, v) : v
end

function _host_length(ctx::_JaxContext, x::_PyVal)
    T = x.T
    T isa Type && T <: Iterators.ProductIterator &&
        return _PyVal("int(np.prod([np.size(a) for a in " * x.code * "], dtype=np.int64))", Int, true)
    T isa Type && T <: Tuple && return _PyVal(string(fieldcount(T)), Int, true)
    T isa Type && T <: AbstractArray && ndims(T) > 1 && !_host_listed(ctx, x.code) &&
        return _PyVal("np.size(" * x.code * ")", Int, true)
    _PyVal("len(" * x.code * ")", Int, true)
end

# Python and NumPy accept negative positions. Check the Julia lower bound
# before subtracting one, at the point the selected read or store executes.
const _HOST_POSITION = raw"""
def _rk_host_position(i):
    if np.isscalar(i):
        i = int(i)
        if i >= 1:
            return i - 1
    else:
        i = np.asarray(i)
        if not np.any(i < 1):
            return i - 1
    raise IndexError("BoundsError: array indices must be positive")
"""
function _host_position(ctx::_JaxContext, i::_PyVal)
    occursin(r"^[1-9][0-9]*$", i.code) && return _jax_minus_one(i)
    f = _jax_helper!(ctx, "_rk_host_position", _HOST_POSITION)
    f * "(" * i.code * ")"
end

# `view(rows, index)` of a list of arrays or records. A slice of a Python list is a list
# of its own; Julia's view reads and replaces the entries of `rows`.
const _HOST_LIST_VIEW = """
class _RKListView:
    # The entries of the list `rows` at `index`, its positions or a mask.
    def __init__(self, rows, index):
        index = np.asarray(index)
        if index.dtype == bool:
            if len(index) != len(rows):
                raise IndexError("BoundsError: the mask has %d entries, the vector %d" % (len(index), len(rows)))
            index = np.flatnonzero(index)
        self.rows, self.index = rows, [range(len(rows))[k] for k in index]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        if isinstance(k, slice):
            return [self.rows[i] for i in self.index[k]]
        return self.rows[self.index[k]]

    def __setitem__(self, k, value):
        self.rows[self.index[k]] = value

    def copy(self):
        return list(self)
"""
function _host_list_view(ctx::_JaxContext, x::_PyVal, index::AbstractString, @nospecialize(E))
    h = ctx.host
    v = _host_collected(_jax_module_helper!(ctx.mod, "_RKListView", _HOST_LIST_VIEW) *
                        "(" * x.code * ", " * index * ")", E)
    # As for NumPy's views (`_host_view!`): a store through a name of it reaches `x`.
    (x.code in h.safe || !isempty(h.view) && x.code == h.view) && (h.view = v.code)
    v
end

# `x[i]` of a dictionary, a list or a ragged list of arrays; `nothing` for an
# array, which indexes as JAX's does.
function _host_index(ctx::_JaxContext, x::_PyVal, indices)
    T = x.T
    if T isa Type && T <: AbstractDict
        length(indices) == 1 || _jax_error("a dictionary key of several indices", _jax_where(ctx))
        key = _jax_expr(ctx, indices[1])
        return _PyVal(_py_atom(x.code) * "[" * key.code * "]", Base.valtype(T), true)
    end
    _host_listed(ctx, x.code) || _jax_ragged(T) || _host_tuple_vector(T) || return nothing
    length(indices) == 1 || _jax_error("indexing a list with ", length(indices), " indices",
                                       _jax_where(ctx))
    E = _jax_eltype(T)
    views = ctx.host.views && !(E isa Type && E <: Number)
    indices[1] === :(:) && return _PyVal(views ? x.code : "list(" * x.code * ")", T, true)
    i = _jax_bound_expr(ctx, x, 1, indices[1])
    i.T === Bool && _jax_bool_index_error(ctx, indices[1])
    i.T isa Type && i.T <: Integer &&
        return _PyVal(_py_atom(x.code) * "[" * _host_position(ctx, i) * "]", E, true)
    _jax_is_array(i.T) || i.T isa Type && i.T <: AbstractRange ||
        _jax_error("the index of type `", i.T, "` into a list", _jax_where(ctx))
    if _jax_logical(i.T)
        # A mask keeps the entries where it is true; one of another length
        # fails, as Julia's `BoundsError` does.
        ndims(i.T) == 1 || _jax_error("a rank-", ndims(i.T), " `Bool` mask of a list",
                                      _jax_where(ctx))
        views && return _host_list_view(ctx, x, i.code, E)
        v, keep = _jax_fresh(ctx, :v), _jax_fresh(ctx, :keep)
        return _host_collected("[" * v * " for " * v * ", " * keep * " in zip(" * x.code * ", " *
                               i.code * ", strict=True) if " * keep * "]", E)
    end
    r = _jax_rank(i.T)
    if r > 1
        # Julia's `V[I]` has `I`'s shape: a number list reads as its array.
        (_jax_ragged(T) || !(E isa Type && E <: Number)) &&
            _jax_error("a rank-", r, " index array into a list of `", E, "`", _jax_where(ctx))
        return _PyVal(_host_collected(x.code, E).code * "[" * _host_position(ctx, i) * "]",
                      Array{E,r}, true)
    end
    views && return _host_list_view(ctx, x, _host_position(ctx, i), E)
    k = _jax_fresh(ctx, :k)
    _host_collected("[" * _py_atom(x.code) * "[" * k * "] for " * k * " in " *
                    _host_position(ctx, i) * "]", E)
end

# A Julia type called as a constructor; `nothing` where JAX's translation serves.
function _host_construct(ctx::_JaxContext, T::Type, args::Vector{_PyVal})
    if T <: Dict && isempty(args)
        name = _jax_module_helper!(ctx.mod, "_RKDict", _HOST_DICT)
        return _PyVal(name * "()", T isa UnionAll ? Dict{Any,Any} : T, true)
    end
    T <: Dict && length(args) == 1 && return _host_dict(ctx, T, only(args))
    if T <: AbstractSet && length(args) <= 1
        isempty(args) && return _PyVal("set()", T isa UnionAll ? Set{Any} : T, true)
        x = only(args)
        _jax_is_array(x.T) && _jax_rank(x.T) == 1 ||
            _jax_error("a `Set` of a `", x.T, "` has no host translation", _jax_where(ctx))
        return _PyVal("set(" * _host_set_keys(ctx, x) * ")",
                      T isa UnionAll ? Set{eltype(x.T)} : T, true)
    end
    T <: AbstractVector && isempty(args) &&
        return _host_list(ctx, T isa UnionAll ? Vector{Any} : T)
    if T <: AbstractArray && !isempty(args) && args[1].T === UndefInitializer
        dims = args[2:end]
        E = eltype(T)
        E isa TypeVar && (E = Float64)
        shape, N = _jax_dims(ctx, T, dims)
        N == 1 && E <: Tuple && return _PyVal("np.empty(" * shape * ", dtype=object).tolist()", Vector{E}, true)
        return _PyVal("np.zeros(" * shape * ", dtype=" * _host_dtype(E) * ")", Array{E,N}, true)
    end
    length(args) == 1 && !_jax_is_array(args[1].T) || return nothing
    if T <: Integer
        x, S = args[1], args[1].T
        cast = T === Bool ? "bool" : T === Int || !haskey(_JAX_INTEGER_DTYPES, T) ? "int" : _host_dtype(T)
        checked = isconcretetype(T) && S isa Type && S <: Real && !_host_holds(T, S)
        code = checked ? _host_convert(ctx, x.code, S, T) : x.code
        return _PyVal(checked && cast == "int" ? code : cast * "(" * code * ")", T, true)
    end
    T <: AbstractFloat && return _PyVal(_host_dtype(T) * "(" * args[1].code * ")", T, true)
    nothing
end

# Scalar predicates of the host's values.
const _HOST_ISEQUAL = """
def _rk_isequal(a, b):
    # Julia's isequal on scalars: NaN equals NaN, -0.0 differs from 0.0, and
    # missing (None) equals only missing.
    if a is None or b is None:
        return a is b
    if a != a and b != b:
        return True
    if not bool(a == b):
        return False
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)) and a == 0:
        return bool(np.signbit(a) == np.signbit(b))
    return True
"""

# --- order: sort, sortperm, unique, searchsortedfirst, invperm ---------------------------

# Julia's `isless` order on the host. A float array orders by integer keys:
# -0.0 before 0.0 and every NaN last, with equal keys exactly for the values
# `isequal` treats as equal, so `sort`, `sortperm`, `unique` and
# `searchsortedfirst` agree with Julia's on every value. Integer and string
# arrays are their own keys.
const _HOST_ORDER = Dict{Symbol,Pair{String,String}}(
    :sort => "_rk_sort_np" => """
def _rk_sort_np(x):
    # Julia's sort of a vector: ascending in isless order, equal values in
    # their order.
    x = np.asarray(x)
    return x[np.argsort(_rk_order_key_np(x), kind="stable")]
""",
    :sortperm => "_rk_sortperm_np" => """
def _rk_sortperm_np(x):
    # Julia's sortperm of a vector: the 1-based positions that sort it in
    # isless order, equal values in ascending position.
    x = np.asarray(x)
    return np.argsort(_rk_order_key_np(x), kind="stable").astype(np.int64) + 1
""",
    :invperm => "_rk_invperm_np" => """
def _rk_invperm_np(p):
    # Julia's invperm of a permutation p of 1..n: q with q[p[i]] = i, 1-based.
    # Anything else (an entry outside 1..n, a repeated entry) raises, as
    # Julia's ArgumentError does.
    p = np.asarray(p, dtype=np.int64)
    n = p.shape[0]
    q = np.zeros(n, dtype=np.int64)
    if n == 0:
        return q
    if p.min() < 1 or p.max() > n:
        raise ValueError("ArgumentError: argument is not a permutation")
    q[p - 1] = np.arange(1, n + 1, dtype=np.int64)
    if (q == 0).any():
        raise ValueError("ArgumentError: argument is not a permutation")
    return q
""",
    :unique => "_rk_unique_np" => """
def _rk_unique_np(x):
    # Julia's unique of a vector: the first value of each isequal class, in
    # order.
    x = np.asarray(x)
    _, first = np.unique(_rk_order_key_np(x), return_index=True)
    return x[np.sort(first)]
""",
    :isless => "_rk_isless_key_np" => """
def _rk_isless_key_np(a):
    # One value's place in Julia's isless order: every NaN last, missing
    # (None) after it, -0.0 before 0.0, equal places for values isequal
    # treats as equal.
    if isinstance(a, tuple):
        return tuple(map(_rk_isless_key_np, a))
    if a is None:
        return (2, 0.0, 0)
    if isinstance(a, (float, np.floating)):
        return (1, 0.0, 0) if a != a else (0, a, 0 if np.signbit(a) else 1)
    return (0, a, 1)
""",
    :issorted => "_rk_issorted_np" => """
def _rk_issorted_np(x):
    # Julia's issorted of a vector in isless order (-0.0 before 0.0, every
    # NaN last): no entry is isless than the one before it.
    k = _rk_order_key_np(x)
    return bool(np.all(k[1:] >= k[:-1]))
""",
    :search => "_rk_searchsorted_np" => """
def _rk_searchsorted_np(v, x, side):
    # The number of entries of the sorted vector v (an array or a list) before
    # x in isless order (side "left"), or before or equal to it ("right"):
    # Julia's searchsortedfirst(v, x) - 1 and searchsortedlast(v, x). A
    # bisection, so O(log n) comparisons.
    import bisect
    search = bisect.bisect_left if side == "left" else bisect.bisect_right
    return search(v, _rk_isless_key_np(x), key=_rk_isless_key_np)
""")
const _HOST_ORDER_KEYS = Dict(:sort => (:key, :sort), :unique => (:key, :unique),
                              :sortperm => (:key, :sortperm), :invperm => (:invperm,),
                              :search => (:isless, :search), :isless => (:isless,),
                              :issorted => (:key, :issorted))

# The host helper `which` (with the order key it calls), defined once.
function _host_order_helper!(ctx::_JaxContext, which::Symbol)
    name = ""
    for k in _HOST_ORDER_KEYS[which]
        if k === :key
            _host_helper!(ctx, "_rk_order_key", _JAX_ORDER_KEY)
            continue
        end
        name, text = _HOST_ORDER[k]
        key = (:helper, name)
        haskey(ctx.mod.helper_names, key) && continue
        ctx.mod.helper_names[key] = name
        push!(ctx.mod.used, name)
        push!(ctx.mod.helpers, rstrip(text))
    end
    name
end

# The element type of a vector `f` orders on the host: numbers and strings,
# which order as Julia's `isless` does.
function _host_ordered_eltype(ctx::_JaxContext, f, @nospecialize(T))
    E = T isa Type && T <: AbstractVector ? eltype(T) : nothing
    E isa Type && _host_orderable(E) && return E
    _jax_error("`", f, "` of a `", T, "` has no host translation (vectors of numbers, ",
               "strings or concrete tuples of them order on the host)", _jax_where(ctx))
end
_host_orderable(T) = T <: Real || T <: AbstractString ||
    T <: Tuple && isconcretetype(T) && all(_host_orderable, fieldtypes(T))

_host_uniqueable(T) = T <: Union{Missing,Real} || T <: Union{Missing,AbstractString} ||
    _host_orderable(T)
function _host_unique_eltype(ctx::_JaxContext, @nospecialize(T))
    E = T isa Type && T <: AbstractVector ? eltype(T) : nothing
    E isa Type && _host_uniqueable(E) && return E
    _host_ordered_eltype(ctx, unique, T)
end

# `sort(v)`, `unique(v)` and `sortperm(v)` in Julia's default order (no
# keywords); `sortperm` returns the positions, `Int`s.
function _host_order_call(ctx::_JaxContext, f, which::Symbol, args::Vector{_PyVal})
    length(args) == 1 ||
        _jax_error("`", f, "` with ", length(args), " arguments has no host translation",
                   _jax_where(ctx))
    E = which === :unique ? _host_unique_eltype(ctx, args[1].T) :
        _host_ordered_eltype(ctx, f, args[1].T)
    which === :unique && Missing <: E && return _host_unique_list(ctx, args[1])
    E <: Tuple && return _host_tuple_order(ctx, which, args[1])
    _PyVal(_host_order_helper!(ctx, which) * "(" * args[1].code * ")",
           which === :sortperm ? Vector{Int} : Vector{E}, true)
end
for (f, which) in ((sort, :sort), (unique, :unique))
    @eval function _jax_call_positional(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        ctx.host === nothing &&
            return invoke(_jax_call_positional, Tuple{_JaxContext,Function,Vector{_PyVal}},
                          ctx, $f, args)
        _host_order_call(ctx, $f, $(QuoteNode(which)), args)
    end
end
# `issorted` and `invperm` have host translations only. In the JAX functions
# they take the generic route (a `_jax_function_call` method, then recorded
# source, then lowered code), and its refusal names the function: Julia's own
# methods have loops and branches. `sortperm` has a translation in the
# functions too (`jax_order.jl`).
function _jax_host_only(ctx::_JaxContext, f, args::Vector{_PyVal})
    try
        invoke(_jax_call_positional, Tuple{_JaxContext,Function,Vector{_PyVal}}, ctx, f, args)
    catch e
        e isa JAXEmissionError || rethrow()
        _jax_error("`", f, "` has no translation in the JAX functions, only in the host ",
                   "`prepare_data` (compute it in a definition that reads data alone): ",
                   e.message)
    end
end
function _jax_call_positional(ctx::_JaxContext, ::typeof(sortperm), args::Vector{_PyVal})
    ctx.host === nothing &&
        return invoke(_jax_call_positional, Tuple{_JaxContext,Function,Vector{_PyVal}}, ctx, sortperm, args)
    _host_order_call(ctx, sortperm, :sortperm, args)
end
# `issorted(v)` in Julia's default order (no keywords).
function _jax_call_positional(ctx::_JaxContext, ::typeof(issorted), args::Vector{_PyVal})
    ctx.host === nothing && return _jax_host_only(ctx, issorted, args)
    length(args) == 1 ||
        _jax_error("`issorted` with ", length(args), " arguments has no host translation",
                   _jax_where(ctx))
    E = _host_ordered_eltype(ctx, issorted, args[1].T)
    E <: Tuple && return _host_tuple_issorted(ctx, args[1])
    _PyVal(_host_order_helper!(ctx, :issorted) * "(" * args[1].code * ")", Bool, true)
end
# `isless(a, b)` of two scalars: Julia's total order, -0.0 before 0.0 and
# every NaN last, then missing. The JAX functions compare numbers alike.
function _jax_call_positional(ctx::_JaxContext, ::typeof(isless), args::Vector{_PyVal})
    length(args) == 2 && all(a -> a.T isa Type && (a.T <: Real || a.T <: AbstractString ||
                                                   a.T === Missing), args) ||
        return _jax_function_call(ctx, isless, args)
    if ctx.host !== nothing
        key = _host_order_helper!(ctx, :isless)
        return _PyVal("(" * key * "(" * args[1].code * ") < " * key * "(" * args[2].code * "))",
                      Bool, true)
    end
    all(a -> a.T <: Real, args) || return _jax_function_call(ctx, isless, args)
    a, b = args
    all(a -> a.T <: Integer, args) && return _jax_call(ctx, <, [a, b])
    a, b = _jax_bind!(ctx, :a, a), _jax_bind!(ctx, :b, b)
    _PyVal("jnp.logical_and(jnp.logical_not(jnp.isnan(" * a.code * ")), jnp.isnan(" * b.code *
           ") | (" * a.code * " < " * b.code * ") | ((" * a.code * " == " * b.code *
           ") & jnp.signbit(" * a.code * ") & jnp.logical_not(jnp.signbit(" * b.code * "))))",
           Bool)
end
# `searchsortedfirst(v, x)` and `searchsortedlast(v, x)`, 1-based as Julia's:
# a bisection of `v` (an array, or a list searched in place).
function _host_search(ctx::_JaxContext, f, v::_PyVal, x::_PyVal)
    _host_ordered_eltype(ctx, f, v.T)
    X = x.T
    X isa Type && (X <: Real || X <: AbstractString) ||
        _jax_error("`", f, "` of a `", X, "` value has no host translation (a number or a ",
                   "string has)", _jax_where(ctx))
    _PyVal(_host_order_helper!(ctx, :search) * "(" * v.code * ", " * x.code *
           (f === searchsortedfirst ? ", \"left\") + 1" : ", \"right\")"), Int, true)
end
for f in (searchsortedfirst, searchsortedlast)
    @eval function _jax_call_positional(ctx::_JaxContext, ::typeof($f), args::Vector{_PyVal})
        ctx.host === nothing &&
            return invoke(_jax_call_positional, Tuple{_JaxContext,Function,Vector{_PyVal}},
                          ctx, $f, args)
        length(args) == 2 ||
            _jax_error("`", $f, "` with ", length(args), " arguments has no host translation ",
                       "(`", $f, "(v, x)` has)", _jax_where(ctx))
        _host_search(ctx, $f, args[1], args[2])
    end
end
# `invperm(p)` of a vector of integers: the inverse permutation, raising as
# Julia does when `p` is not a permutation of `1:length(p)`.
function _jax_call_positional(ctx::_JaxContext, ::typeof(invperm), args::Vector{_PyVal})
    ctx.host === nothing && return _jax_host_only(ctx, invperm, args)
    length(args) == 1 ||
        _jax_error("`invperm` with ", length(args), " arguments has no host translation",
                   _jax_where(ctx))
    T = args[1].T
    E = T isa Type && T <: AbstractVector ? eltype(T) : nothing
    E isa Type && E <: Integer && !(E <: Bool) ||
        _jax_error("`invperm` of a `", T, "` has no host translation (a vector of integers ",
                   "has)", _jax_where(ctx))
    _PyVal(_host_order_helper!(ctx, :invperm) * "(" * args[1].code * ")", Vector{E}, true)
end

# A local list read in place where Julia reads one entry or searches it, so a
# loop that reads it as it grows (`last(v)` of a run test) stays linear rather
# than converting the whole list on each pass; `nothing` for any other call.
function _host_list_read(ctx::_JaxContext, f, positional)
    c = isempty(positional) ? nothing : _symbol_get(ctx.locals, positional[1], nothing)
    c !== nothing && _host_listed(ctx, c.code) || return nothing
    if (f === first || f === last) && length(positional) == 1
        return _PyVal(_py_atom(c.code) * (f === last ? "[-1]" : "[0]"), _jax_eltype(c.T), true)
    elseif (f === searchsortedfirst || f === searchsortedlast) && length(positional) == 2
        return _host_search(ctx, f, c, _jax_expr(ctx, positional[2]))
    end
    nothing
end

# The local an argument names, or that a call rewriting a local in place
# returns (`sort!(v)` in `unique!(sort!(v))`), with its value; `nothing` and
# the value for any other expression (a temporary such as `copy(x)`).
function _host_target(ctx::_JaxContext, ex)
    ex isa Symbol && haskey(ctx.locals, ex) && return ex, ctx.locals[ex]
    v = _jax_expr(ctx, ex)
    for (s, l) in ctx.locals
        l.code == v.code && return s, l
    end
    nothing, v
end

# `f`, which rewrites its argument in place, is given `ex`, which is no local. Its value is
# rewritten, so it has to be a new array, and not one that `rows[1]`, `st.v` or a view shares.
function _host_temporary!(ctx::_JaxContext, f, ex)
    if Meta.isexpr(ex, :ref) && !ctx.host.views
        # `v[r]` of numbers is a copy.
        whole, _ = _host_capture(() -> _host_raw(ctx, ex.args[1]), ctx)
        _host_is_numeric_array(whole.T) && return
    end
    value = gensym(:rewritten)
    names = Symbol[s for (s, l) in ctx.locals if !_jax_translation_only(l) && !_jax_is_scalar(l.T)]
    made = ctx.host.views ? Expr(:macrocall, Symbol("@views"), nothing, ex) : ex
    source = Expr(:block, Expr(:(=), value, made), Expr(:(=), Expr(:ref, value, 1), 0), names...)
    shared = Symbol[]
    _jax_each_added(a -> (push!(shared, a.name); nothing),
        _jax_complete_writes(source, names, head -> _jax_call_callee(ctx, head); live = names, memo = _jax_written_arguments(ctx)))
    isempty(shared) || _jax_error("`", f, "` of `", ex, "`, which shares its array with `", first(split(String(first(shared)), ' ')),
        "`, has no host translation: give it a name, or store the changed copy back", _jax_where(ctx))
end
# `sort!(v)`, `unique!(v)`: Julia rewrites `v` and returns it. A vector this
# source builds with `push!` (a list) is rewritten in place and stays a list,
# so every name for it sees the result and it may grow on. An array is
# sorted in place, made this frame's own first as any write does; a NumPy
# array keeps its length, so `unique!` of one has no host translation. A
# temporary's rewritten value is the result.
function _host_rewrite!(ctx::_JaxContext, f, ex)
    s, c = _host_target(ctx, ex)
    E = _host_ordered_eltype(ctx, f, c.T)
    if E <: Tuple
        s === nothing ? _host_temporary!(ctx, f, ex) : f === unique! && _host_grows!(ctx, ex, c.code)
        value = _host_tuple_order(ctx, f === sort! ? :sort : :unique, c)
        return _host_rewrite_value!(ctx, s, c, value)
    end
    helper = _host_order_helper!(ctx, f === sort! ? :sort : :unique)
    s === nothing && _host_temporary!(ctx, f, ex)
    s === nothing && return _PyVal(helper * "(" * _host_read(ctx, c).code * ")", Vector{E}, true)
    f === unique! && _host_grows!(ctx, ex, c.code)
    if c.code in ctx.host.lists
        f === sort! && _host_check_names!(ctx, s, true)
        _jax_emit!(ctx, c.code * "[:] = " * helper * "(" * _host_read(ctx, c).code * ").tolist()")
        return c
    end
    f === unique! &&
        _jax_error("`unique!` of `", s, "`, an array that this source does not build with ",
                   "`push!` (`T[]`), has no host translation: a NumPy array keeps its length",
                   _jax_where(ctx))
    v = _host_own!(ctx, s)
    _jax_emit!(ctx, v.code * "[:] = " * helper * "(" * v.code * ")")
    v
end
function _jax_call_positional(ctx::_JaxContext, ::typeof(isequal), args::Vector{_PyVal})
    (ctx.host === nothing || length(args) != 2 || any(a -> _jax_eltype(a.T) === Char, args)) &&
        return _jax_function_call(ctx, isequal, args)
    name = _jax_helper!(ctx, "_rk_isequal", _HOST_ISEQUAL)
    _PyVal(name * "(" * _jax_args(args) * ")", Bool, true)
end

# Search concrete host data in order, stopping before evaluating any later
# predicate. The result is Julia's one-based index, or nothing when absent.
function _jax_function_call(ctx::_JaxContext, ::typeof(findfirst), args::Vector{_PyVal})
    if ctx.host === nothing || length(args) != 2 ||
       !(args[2].T isa Type && args[2].T <: AbstractVector)
        return _jax_traceable_or_lowered(ctx, findfirst, args)
    end
    _host_find(ctx, findfirst, _jax_function_of(args[1]), args[2])
end
function _jax_call_positional(ctx::_JaxContext, ::typeof(ismissing), args::Vector{_PyVal})
    ctx.host === nothing && return _jax_function_call(ctx, ismissing, args)
    _PyVal("(" * only(args).code * " is None)", Bool, true)
end
function _jax_function_call(ctx::_JaxContext, ::typeof(copy), args::Vector{_PyVal})
    x = only(args)
    ctx.host === nothing && return x
    _PyVal(_py_atom(x.code) * ".copy()", x.T, true)
end

# --- axes tuples --------------------------------------------------------------------------
#
# On the host an axes tuple, `axes(x)`, is a Python tuple of `range(1, n + 1)`,
# one per dimension: its lengths and entries are Julia's `Base.OneTo`s'. Data
# shapes computed from data (a shape per plate cell) take this form.

function _host_axes(ctx::_JaxContext, x::_PyVal)
    x.T isa Type && x.T <: Number && return _PyVal("()", Tuple{}, true)
    _jax_is_array(x.T) && !_jax_ragged(x.T) ||
        _jax_error("`axes` of a `", x.T, "` has no host translation", _jax_where(ctx))
    _PyVal("tuple(range(1, n + 1) for n in np.shape(" * x.code * "))",
           NTuple{ndims(x.T),Base.OneTo{Int}}, true)
end

const _HOST_BROADCAST_SHAPE = """
def _rk_broadcast_shape(*shapes):
    # Julia's Broadcast.broadcast_shape of axes tuples: a length-1 axis
    # stretches, the other lengths must agree.
    out = []
    for d in range(max([0] + [len(s) for s in shapes])):
        lengths = set(len(s[d]) for s in shapes if d < len(s)) - {1}
        if len(lengths) > 1:
            raise ValueError("DimensionMismatch: arrays could not be broadcast to a common size")
        out.append(range(1, (lengths.pop() if lengths else 1) + 1))
    return tuple(out)
"""
function _jax_function_call(ctx::_JaxContext, ::typeof(Base.Broadcast.broadcast_shape),
                            args::Vector{_PyVal})
    ctx.host === nothing &&
        return _jax_traceable_or_lowered(ctx, Base.Broadcast.broadcast_shape, args)
    T = _jax_return_type(Base.Broadcast.broadcast_shape, Any[a.T for a in args])
    T isa Type && T <: Tuple && isconcretetype(T) ||
        _jax_error("`Broadcast.broadcast_shape` of `", join((a.T for a in args), "`, `"),
                   "` has no host translation", _jax_where(ctx))
    name = _jax_helper!(ctx, "_rk_broadcast_shape", _HOST_BROADCAST_SHAPE)
    _PyVal(name * "(" * _jax_args(args) * ")", T, true)
end

# `f.(rows, x)` of a vector of arrays: Julia applies `f` to each array. On the list
# that holds them here, Python's `2 * rows` repeats the arrays, `rows + rows` appends
# them, and `np.vectorize` applies `f` to their numbers.
const _HOST_SPREAD = """
def _rk_spread(*columns):
    # The entries Julia's `f.(columns...)` takes together: a column of length 1
    # stretches, the other lengths must agree.
    lengths = set(len(c) for c in columns) - {1}
    if len(lengths) > 1:
        raise ValueError("DimensionMismatch: arrays could not be broadcast to a common size")
    n = lengths.pop() if lengths else 1
    return zip(*(c if len(c) == n else [c[0]] * n for c in columns))
"""
# Whether the argument `v` is a function that may write into what it is given.
function _host_given_writer(ctx::_JaxContext, v::_PyVal)
    v.T isa _JaxCallable || _jax_dataless(v) && v.T <: Function || return false
    f, memo = _jax_function_of(v), _jax_written_arguments(ctx)
    f isa _JaxLambda ? !isempty(_jax_lambda_writes(f, memo)) : f isa Function && _jax_writes_arguments(f, memo)
end
# Julia's `-rows`, `2rows` and `rows / 2` are such broadcasts.
_host_scales_rows(ctx::_JaxContext, args) = ctx.host !== nothing && count(a -> _jax_ragged(a.T), args) == 1 &&
    all(a -> _jax_ragged(a.T) || a.T isa Type && a.T <: Number, args)
function _host_row_broadcast(ctx::_JaxContext, f, args::Vector{_PyVal})
    ctx.host !== nothing && any(a -> _jax_ragged(a.T), args) || return nothing
    before = copy(ctx.locals)
    columns, bound, operands = _PyVal[], Symbol[], Union{Symbol,_PyVal}[]
    # A function or type, as in `sum.(abs2, rows)`, has no Python value.
    named(v) = _jax_translation_only(v) || _jax_dataless(v)
    for a in args
        if a.T isa Type && a.T <: AbstractVector
            # The names that `_jax_dotted_elements` gives them.
            push!(columns, a); push!(bound, Symbol("element ", length(columns))); push!(operands, last(bound))
            continue
        end
        whole = a.T isa _JaxAggregate && a.T.T <: Ref ? only(a.T.fields) : a
        whole !== a || named(whole) || a.T isa Type && a.T <: Union{Number,AbstractString} ||
            _jax_error("broadcasting `", f, "` over a vector of arrays and a `", _jax_argument_type(a),
                       "` has no host translation", _jax_where(ctx))
        # Every row reads it.
        push!(operands, named(whole) || _jax_atom(whole) ? whole : _jax_bind!(ctx, :operand, whole))
    end
    try
        for (s, c) in _zip(bound, columns)
            ctx.locals[s] = _PyVal(_jax_fresh(ctx, :entry), eltype(c.T), true)
        end
        names = [ctx.locals[s].code for s in bound]
        owned = Bool[c.code in ctx.host.deep || _host_fresh_elements(c.code) for c in columns]
        element, E = _host_inline_or_function(ctx, :element, bound) do
            # The function writes into an entry of a list whose arrays this frame may write.
            entry(s) = ctx.locals[s].code
            _each(((s, own),) -> own && push!(ctx.host.safe, entry(s)), _zip(bound, owned))
            v = _jax_call(ctx, f, _PyVal[o isa Symbol ? ctx.locals[o] : o for o in operands])
            # It gets a copy of any other. In a function's own source the analysis of names says
            # whether that matters (`_host_note_names!`). It sees no lowered code or recipe, and no
            # store of a function that is an argument, `f!.(rows)` in `each(f!, rows)` or `rows .|> f!`.
            given = !(f isa Function && Base.issingletontype(typeof(f))) || any(o -> o isa _PyVal && named(o), operands) ||
                any(v -> v.T isa _JaxCallable && v.T.f === f || v.T === typeof(f), values(before))
            seen = !given && ctx.host.in_function && isempty(_JAX_LOWERING_STACK)
            writes(s) = given || isempty(_jax_recorded_sources(f)) ||
                _jax_may_write(f, findfirst(==(s), operands), _jax_written_arguments(ctx); perhaps = true)
            # `sum.(f!, groups)` writes into the arrays that the entries hold.
            within = any(o -> o isa _PyVal && _host_given_writer(ctx, o), operands) ||
                f isa _JaxLambda && !isempty(_jax_lambda_writes(f, _jax_written_arguments(ctx)))
            seen || any(((s, own),) -> !own && (entry(s) in ctx.host.safe && writes(s) || within && _jax_ragged(ctx.locals[s].T)),
                        _zip(bound, owned)) &&
                _jax_error("broadcasting `", nameof_or(f), "`, which writes into the arrays of a vector, has no host ",
                           "translation: call it for each array in a loop", _jax_where(ctx))
            v
        end
        entries = length(columns) == 1 ? only(columns).code :
            _jax_helper!(ctx, "_rk_spread", _HOST_SPREAD) * "(" * _jax_args(columns) * ")"
        return _host_collected("[" * element * " for " * join(names, ", ") * " in " * _py_atom(entries) * "]", E)
    finally
        empty!(ctx.locals); merge!(ctx.locals, before)
    end
end

# `sum` of a vector of arrays on the host, such as a plate's cells: Julia's
# `+` of its entries in order, which need one shape. NumPy would broadcast
# a length-1 axis instead. A fresh total, so no entry is written.
const _HOST_SUM_ARRAYS = """
def _rk_sum_arrays(entries):
    if len(entries) == 0:
        raise ValueError("ArgumentError: reducing over an empty collection is not allowed")
    total = np.array(entries[0], copy=True)
    for entry in entries[1:]:
        entry = np.asarray(entry)
        if entry.shape != total.shape:
            raise ValueError("DimensionMismatch: dimensions must match")
        total = total + entry
    return total
"""
function _host_sum_arrays(ctx::_JaxContext, x::_PyVal)
    E = eltype(x.T)
    E isa Type && E <: AbstractArray && eltype(E) <: _JaxBranchReal && eltype(E) !== Bool ||
        _jax_error("`sum` of a `", x.T, "` has no host translation", _jax_where(ctx))
    name = _jax_helper!(ctx, "_rk_sum_arrays", _HOST_SUM_ARRAYS)
    _PyVal(name * "(" * x.code * ")", Array{eltype(E),ndims(E)}, true)
end

# Specialize only mixed tuple reads at the mapped position. Keep the
# position itself dynamic for conditions and other uses in the cell.
mutable struct _HostPlateIndex
    field::Int
    arity::Int
end

function _host_tuple_element(ctx, x, i, fields)
    n = length(fields)
    _host_check(ctx, _PyVal("(1 <= " * i.code * " <= " * string(n) * ")", Bool),
                repr("BoundsError: tuple index out of bounds"))
    if allequal(fields)
        # As on the device: one field is the only result the check admits,
        # and its own value keeps the shape and provenance metadata.
        n == 1 && return _jax_tuple_element(ctx, x, _jax_literal(1))
        code = x.T isa _JaxAggregate ? _jax_tuple_code(x.T.fields) : x.code
        return _PyVal(_py_atom(code) * "[" * _jax_minus_one(i) * "]", first(fields), x.static)
    end
    index = i.origin::_HostPlateIndex
    index.arity = max(index.arity, n)
    # A shorter tuple raises above if the read is reached. The expression
    # after that check still needs a field type for translation.
    _jax_tuple_element(ctx, x, _jax_literal(min(index.field, n)))
end

# --- plates and scans -------------------------------------------------------------------

_host_hoistable_type(T) = !(T isa Type && (T <: Function || T <: Type || T <: Base.RefValue))

# The function of a cell's plan and its results, as `_jax_plan_function!` gives
# them. A cell that reads a tuple at the plate's position `index` is one
# function per field, and the call selects among them.
# Only tuple arities determine how many versions of the cell exist.
# An out-of-range position uses the first version with its actual input:
# Julia raises only if control flow reaches the offending tuple read.
function _host_cell_function!(ctx, hint, plan, types, origins, index; kwargs...)
    # Translating the plan records in its own copy which tuple it reads.
    origins = Any[o === nothing ? nothing : _HostPlateIndex(o.field, o.arity) for o in origins]
    name, wants, extents = _jax_plan_function!(ctx, hint, plan, types; origins, kwargs...)
    at = findfirst(!isnothing, origins)
    at !== nothing && origins[at].arity > 0 || return name, wants, extents
    result = Any[_jax_typeof(w) for w in wants]
    names = String[name]
    arity = origins[at].arity
    while length(names) < arity
        origins[at] = _HostPlateIndex(length(names) + 1, arity)
        next, others, _ = _jax_plan_function!(ctx, hint, plan, types; origins, kwargs...)
        other = Any[_jax_typeof(w) for w in others]
        other == result ||
            _jax_error("a plate over a tuple's positions whose cells give `", join(result, "`, `"),
                       "` and `", join(other, "`, `"), "` has no host translation", _jax_where(ctx))
        push!(names, next)
    end
    table = _jax_fresh(ctx, :position_cells)
    _jax_emit!(ctx, table * " = (" * join(names, ", ") * ",)")
    table * "[" * index * " - 1 if 1 <= " * index * " <= " * string(length(names)) * " else 0]", wants, extents
end

# One recipe of a plate's cell. Shared work that the split leaves in the cell
# (`_source_first_cell_values`) runs in the first call alone: `first_cell.names`
# gives the local of the enclosing function that holds it, `None` until then.
function _host_cell_recipe!(ctx::_JaxContext, p::Plan, recipe::Recipe, first_cell)
    v = first(recipe.outputs)
    id = canon_id(p.graph, v.id)
    held = get(first_cell.names, id, nothing)
    held === nothing && return _jax_plan_recipe!(ctx, p, recipe)
    scope = ctx.scope
    start = length(scope.lines) + 1
    scope.indent += 1
    value = try
        _jax_plan_recipe!(ctx, p, recipe)
        _jax_lookup(ctx, p.graph, v)
    finally
        scope.indent -= 1
    end
    margin = "    "^scope.indent
    if _jax_translation_only(value) || !isempty(value.extent) || !isempty(value.limit)
        # No local holds a function, and an array with its length takes two.
        for k in start:length(scope.lines)
            scope.lines[k] = replace(scope.lines[k], r"^    "m => "")
        end
        return nothing
    end
    insert!(scope.lines, start, margin * "if " * held * " is None:")
    push!(scope.lines, margin * "    " * held * " = " * value.code)
    _join_first_cell_guards!(scope.lines, start, first_cell.closed; brace = false)
    push!(first_cell.used, held)
    scope.values[id] = _PyVal(held, value.T, value.static, "", "", value.padded, value.origin)
    nothing
end

# A plate over vectors: the cell as a function, called on each element.
# Uses the shared plate-invariant chokepoint (`plate_invariants.jl`) to evaluate
# invariant recipes once inside a nonempty guard before the comprehension.
Base.@nospecializeinfer function _host_plate(ctx::_JaxContext, recipe::Recipe,
                     @nospecialize(op::_AuthoredPlateOp), inputs; split = nothing)
    A = _jax_atomic(op)
    body = _jax_body(op)
    inputs = [i in A ? v : _jax_stored_entries(ctx, v) for (i, v) in enumerate(inputs)]
    inputs = [!(i in A) && _jax_numeric_tuple(v.T) ?
              _PyVal("np.stack(" * v.code * ")", Vector{eltype(v.T)}, true) : v
              for (i, v) in enumerate(inputs)]
    mapped = Bool[!(i in A) && _jax_is_array(v.T) for (i, v) in enumerate(inputs)]
    any(mapped) || _jax_error("a plate without a batched array argument", _jax_where(ctx))
    ranks = _unique(_jax_rank(inputs[i].T) for i in eachindex(inputs) if mapped[i])
    ranks == [1] || _jax_error("a plate over arrays of rank ", join(ranks, ", "),
                               " has no host translation yet", _jax_where(ctx))
    cell_types = Any[mapped[i] ? eltype(v.T) : _jax_unref(v.T) for (i, v) in enumerate(inputs)]
    closed = Any[!mapped[i] ? _jax_closed_callable(v) : nothing for (i, v) in enumerate(inputs)]
    if split === nothing
        all_types = Tuple(T isa Type ? T : Any for T in cell_types)
        shared_types = Tuple(!mapped[i] ? all_types[i] : nothing for i in eachindex(inputs))
        split = _source_plate_split(body, shared_types; all_types,
                                    output_allowed = _host_hoistable_type)
    end
    has_setup = split !== nothing && !isempty(split.shared.recipes)
    row_plan = split === nothing ? body : split.row
    at = findfirst(mapped)
    origins = Any[nothing for _ in inputs]
    if count(mapped) == 1 && cell_types[at] === Int
        origins[at] = _HostPlateIndex(1, 0)
    end
    setup_fn = ""
    setup_args = String[]
    setup_extents = Bool[]
    row_types = cell_types
    row_closed = closed
    row_origins = origins
    row_extents = fill(false, length(cell_types))
    if has_setup
        shared_pos = Int[findfirst(u -> u === v, body.have) for v in split.shared.have]
        setup_plan = Plan(body.graph, split.shared.have, split.outputs, split.shared.recipes,
                          body.producer, body.cost, body.candidates, split.shared.checks)
        # The first cell's own statements among them (`_source_plate_split`)
        # read its elements.
        first_cell(i) = mapped[i] ? _py_atom(inputs[i].code) * "[0]" : inputs[i].code
        setup_fn, setup_wants, setup_extents = _host_cell_function!(ctx, :plate_setup, setup_plan,
            Any[cell_types[i] for i in shared_pos], origins[shared_pos], first_cell(at);
            closed = Any[closed[i] for i in shared_pos])
        setup_args = String[first_cell(i) for i in shared_pos if closed[i] === nothing]
        row_types = Any[cell_types; Any[_jax_typeof(w) for w in setup_wants]]
        row_closed = Any[closed; fill(nothing, length(setup_wants))]
        row_origins = Any[origins; fill(nothing, length(setup_wants))]
        row_extents = Bool[fill(false, length(cell_types)); setup_extents]
    end
    targets = String[]
    args = String[]
    for (i, v) in enumerate(inputs)
        closed[i] === nothing || continue
        if mapped[i]
            t = _jax_fresh(ctx, :element)
            push!(targets, t); push!(args, t)
        else
            push!(args, v.code)
        end
    end
    # The cell is a nested function: it assigns the shared work that its first
    # call computes to locals of this one.
    held = Dict{ValueId,String}(id => "" for id in _source_first_cell_values(body, split))
    for r in body.recipes, v in r.outputs
        id = canon_id(body.graph, v.id)
        haskey(held, id) && (held[id] = _jax_fresh(ctx, v.name))
    end
    first_cell = (; names = held, used = Set{String}(), closed = Ref(0))
    start = length(ctx.scope.lines) + 1
    cell, wants, _ = _host_cell_function!(ctx, :cell, row_plan, row_types, row_origins,
                                          first(targets); closed = row_closed, extents = row_extents,
                                          first_cell)
    isempty(first_cell.used) ||
        insert!(ctx.scope.lines, start, "    "^ctx.scope.indent *
                join(sort!(collect(first_cell.used)), " = ") * " = None")
    E = _jax_typeof(only(wants))
    sources = String[inputs[i].code::String for i in eachindex(inputs) if mapped[i]]
    iterable = length(sources) == 1 ? only(sources) : "zip(" * join(sources, ", ") * ")"
    if !has_setup
        return [_host_collected("[" * cell * "(" * join(args, ", ") * ") for " * join(targets, ", ") *
                                " in " * iterable * "]", E)]
    end
    out_var = _jax_fresh(ctx, :plate_out)
    shared_vars = String[]
    for (o, has_ext) in _zip(split.outputs, setup_extents)
        push!(shared_vars, _jax_fresh(ctx, o.name))
        has_ext && push!(shared_vars, _jax_fresh(ctx, Symbol(o.name, :_n)))
    end
    append!(args, shared_vars)
    nonempty = join(("len(" * s * ") > 0" for s in sources), " and ")
    _jax_emit!(ctx, out_var * " = []")
    _jax_emit!(ctx, "if " * nonempty * ":")
    ctx.scope.indent += 1
    _jax_emit!(ctx, join(shared_vars, ", ") * " = " * setup_fn * "(" * join(setup_args, ", ") * ")")
    _jax_emit!(ctx, out_var * " = [" * cell * "(" * join(args, ", ") * ") for " *
                    join(targets, ", ") * " in " * iterable * "]")
    ctx.scope.indent -= 1
    [_host_collected(out_var, E)]
end

# A scan: the step called on each element of the sequences in turn.
Base.@nospecializeinfer function _host_scan(ctx::_JaxContext, recipe::Recipe,
                    @nospecialize(op::_AuthoredScanOp), inputs)
    A, (I, _) = _jax_atomic(op), _jax_scan_form(op)
    body = _jax_body(op)
    iterated = [i for i in 2:length(inputs) if !(i in A)]
    shared = [i for i in 2:length(inputs) if i in A]
    order = [1; iterated; shared]
    types = Any[inputs[1].T; [eltype(inputs[i].T) for i in iterated]; [inputs[i].T for i in shared]]
    closed = Any[nothing; fill(nothing, length(iterated));
                 [_jax_closed_callable(inputs[i]) for i in shared]]
    _each(v -> _jax_one_type(ctx, v), inputs)
    step, wants, _ = _jax_plan_function!(ctx, :step, body, types; closed)
    _each(v -> _jax_one_type(ctx, v), wants)
    _jax_one_carry_type(ctx, inputs[1], wants[1])
    E = _jax_typeof(wants[2])
    carry = _jax_fresh(ctx, :carry)
    outputs = _jax_fresh(ctx, :outputs)
    output = _jax_fresh(ctx, :output)
    targets = [_jax_fresh(ctx, :element) for _ in iterated]
    _jax_emit!(ctx, carry * " = " * inputs[1].code)
    _jax_emit!(ctx, outputs * " = []")
    sequences = [inputs[i].code for i in iterated]
    iterable = length(sequences) == 1 ? only(sequences) : "zip(" * join(sequences, ", ") * ")"
    shared_args = [inputs[i].code for (k, i) in enumerate(shared)
                   if closed[1 + length(iterated) + k] === nothing]
    _jax_emit!(ctx, "for " * join(targets, ", ") * " in " * iterable * ":")
    _jax_emit!(ctx, "    " * carry * ", " * output * " = " * step * "(" *
                    join([carry; targets; shared_args], ", ") * ")")
    _jax_emit!(ctx, "    " * outputs * ".append(" * output * ")")
    I && _jax_emit!(ctx, outputs * ".insert(0, " * inputs[1].code * ")")
    named = _jax_numeric_namedtuple(E)
    I && named && _jax_error("a scan that keeps its initial value and outputs `", E, "`", _jax_where(ctx))
    E <: Number || named || _jax_error("a scan whose step outputs `", E, "` has no host translation",
                              _jax_where(ctx))
    [_host_collected(outputs, E)]
end

# --- helpers called from host code ----------------------------------------------------

# Function identities and types belong to translation, not a Python argument
# list. A closure or aggregate can also carry runtime values: pass those leaves
# and rebuild its translation metadata using names in the helper's own scope.
# The representation of pi is a Python number. Keep its Julia identity
# across local names, tuple fields and calls, including the helper cache.
_host_value_origin(a) = _jax_has_constant(a) || _jax_known_array(a) ? a.origin : _jax_symbols(a)
function _host_function_input!(scope, params, passed, hint, v::_PyVal)
    _host_function_input!(scope, params, passed, hint, v, v.T)
end
function _host_function_input!(scope, params, passed, hint, v::_PyVal, T)
    _jax_holds_placeholder(v) &&
        _jax_error("a record containing a function has no NumPy argument type. Pass the function as a separate argument")
    if T isa Type && T <: Function && Base.issingletontype(T)
        return _PyVal(v.code, _JaxCallable(T.instance), true)
    end
    type = _jax_type_of_value(v)
    type === nothing || return _PyVal(v.code, _JaxCallable(type), true)
    name = _jax_identifier(scope.used, hint)
    push!(params, name)
    push!(passed, v)
    function predicate(code)
        param = _jax_identifier(scope.used, :condition)
        push!(params, param)
        push!(passed, _PyVal(code, Bool, true))
        param
    end
    origin = _jax_authored_has_types(v) ? _jax_map_choice(v.origin, predicate) : _host_value_origin(v)
    _PyVal(name, T, true, "", "", 0, origin)
end
Base.@nospecializeinfer function _host_function_input!(scope, params, passed, hint, v::_PyVal, @nospecialize(T::_JaxCallable))
    T.f isa _HostLocalFunction && !isempty(T.f.captures) && !T.f.given &&
        _jax_error("a local named function with captures, passed to another helper, ",
                   "has no host translation")
    if T.f isa _JaxClosure
        captures = [_host_function_input!(scope, params, passed, Symbol(hint, :_, i), a)
                    for (i, a) in enumerate(T.f.captures)]
        return _PyVal(v.code, _JaxCallable(_JaxClosure(T.f.F, captures)), true)
    elseif T.f isa _JaxLambda
        captures = [_host_function_input!(scope, params, passed, Symbol(hint, :_, n), a)
                    for (n, a) in _zip(T.f.capture_names, T.f.captures)]
        return _PyVal(v.code, _JaxCallable(_JaxLambda(
            T.f.params, T.f.param_types, T.f.body, T.f.source_module,
            T.f.capture_names, captures, T.f.source_captures, T.f.write_error)), true)
    end
    v
end
function _host_input_key(a::_PyVal)
    if a.T isa _JaxAggregate
        return (:aggregate, a.T.T, Tuple(_host_input_key(f) for f in a.T.fields))
    elseif a.T isa _JaxCallable && a.T.f isa _JaxClosure
        return (:closure, a.T.f.F, Tuple(_host_input_key(c) for c in a.T.f.captures))
    elseif a.T isa _JaxCallable && a.T.f isa _JaxLambda
        f = a.T.f
        return (:lambda, Tuple(f.params), Tuple(f.param_types), _jax_strip_lnns(f.body),
                f.source_module, Tuple(f.capture_names),
                Tuple(_host_input_key(c) for c in f.captures),
                _jax_source_captures_key(f.source_captures))
    end
    a.origin isa _JaxRecordLayout && _jax_has_constant(a) &&
        return (a.T, Tuple(_host_input_key(v) for v in a.origin.fields))
    (a.T, _jax_authored_has_types(a) ? a.origin : _host_value_origin(a))
end
function _host_function_input!(scope, params, passed, hint, v::_PyVal, T::_JaxAggregate)
    fields = _vector(((i, a),) -> _host_function_input!(scope, params, passed, Symbol(hint, :_, i), a),
                     _PyVal, enumerate(T.fields))
    _PyVal(v.code, _JaxAggregate(T.T, fields), true)
end

# During a JAX trace, Python can call a host helper on known values such as
# array dimensions. Emit the call in the same scope, but there are no host
# locals to own or alias. In prepare_data keep the caller's actual frame.
function _host_call_context(ctx::_JaxContext, f, args)
    ctx.host === nothing || return ctx
    _all_of(a -> a.static, args) ||
        _jax_error("the host call of `", f, "` needs arguments known while tracing", _jax_where(ctx))
    host = _JaxContext(ctx.mod, ctx.scope, ctx.recipe, ctx.source_module,
                       Dict{Symbol,_PyVal}(), nothing; caller = ctx)
    host.host = _HostState()
    host
end

function _host_function_call(ctx::_JaxContext, f, args::Vector{_PyVal})
    v = _jax_traceable_call(_host_call_context(ctx, f, args), f, args)
    v === nothing && _jax_error("the host call of `", f, "` needs recorded or provided Julia source", _jax_where(ctx))
    v
end

# What is known of the types of a call that gives one of the values `returned`, or `nothing`.
function _host_returned_types(ctx::_JaxContext, returned)
    v = foldl((a, b) -> _jax_types_within(b, a) ? a : _host_local_of_types(ctx, :returned, a, b), returned)
    _jax_typed_origin(ctx, v, nothing)
end

# A `@traceable` helper on the host: a module-level function of its body. The
# call's `args` select it; `inputs` are the values its formals `names` take
# (a Vararg formal's is the tuple of the trailing arguments).
#
# Julia passes arrays by reference: a helper that writes its argument in place
# (`rv[k] = x`, `push!(rv, x)`, `sort!(rv)`, also through a helper it calls)
# writes its caller's value, whether or not the caller reads its result. Such
# a parameter is the caller's to own: the helper writes it in place, and the
# caller passes a value it owns (`_host_mutable_argument!`). The helper's body
# is translated once, and again with the parameters it had to copy owned.
function _host_function_call(caller::_JaxContext, f, names::Vector{Symbol}, body, mod::Module,
                             args::Vector{_PyVal}, inputs::Vector{_PyVal} = args;
                             kw = Pair{Symbol,_PyVal}[], source_captures = nothing)
    ctx = _host_call_context(caller, f, args)
    formals, body, mod, captures = _jax_function_source(names, body, mod)
    names = formals::Vector{Symbol}
    unread, args = args, _PyVal[_host_read_captures(ctx, a) for a in args]
    inputs = inputs === unread ? args : _PyVal[_host_read_captures(ctx, a) for a in inputs]
    types = Any[_jax_authored_type(a) for a in args]
    inputs === args && length(names) == length(args) && ((names, inputs) = _host_given_functions(ctx, names, args, body)::Tuple{Vector{Symbol},Vector{_PyVal}})
    frame() = begin
        scope = _JaxScope()
        params, passed = String[], _PyVal[]
        locals = Dict{Symbol,_PyVal}(n => _host_function_input!(scope, params, passed, n, a)
                                    for (n, a) in _zip(names, inputs))
        scope, params, passed, locals
    end
    _, params, passed, _ = frame()
    written = _host_written_arguments(ctx, passed)
    # The Python name of the local that each one is, the first one that is the same local, and
    # whether that is a list: 1 where it is passed as an array made of the list, 2 as it is.
    locals_given = Any[_host_given_local(ctx, a) for a in passed]
    # `u = v` for a list is that list.
    for k in eachindex(locals_given)
        j = locals_given[k] === nothing ? nothing :
            findfirst(g -> g !== nothing && (g, locals_given[k]) in ctx.host.shares && _host_listed(ctx, g), locals_given[1:k-1])
        j === nothing || (locals_given[k] = locals_given[j])
    end
    same = Tuple(g === nothing ? k : findfirst(==(g), locals_given) for (k, g) in enumerate(locals_given))
    listed = Tuple(g === nothing || !_host_listed(ctx, g) ? 0 : _host_listed(ctx, a.code) ? 2 : 1 for (g, a) in _zip(locals_given, passed))
    captures === nothing && (captures = source_captures)
    viewed = _tuple(a.code in ctx.host.viewed for a in passed)
    key = (:host_traceable, objectid(f), Tuple(names),
           _tuple(_host_input_key(a) for a in inputs), written, same, listed, viewed)
    # One that writes no argument is the same for all of these but a list that is given as it is.
    plain = (:host_traceable_plain, key[2], key[3], key[4], key[5], map(==(2), listed), viewed)
    name = get(ctx.mod.helper_names, key, get(ctx.mod.helper_names, plain, nothing))
    if name === nothing
        callee(head) = head isa Symbol && head in (names::Vector{Symbol}) ? nothing :
            captures isa NamedTuple && head isa Symbol && haskey(captures, head) ? getfield(captures, head) :
            _jax_static_callee(mod, head, ())
        body = _jax_current_functions(_local_functions_filled(_jax_without_loop_marks(body)), names, callee, _jax_written_arguments(ctx); host = true)
        body = _host_named_arguments(body, names, callee, _jax_written_arguments(ctx))
        name = _jax_private_identifier(ctx.mod.used, Symbol("_rk_", nameof_or(f), "_np"))
        rebound, unclear = _host_rebound(names, inputs, body, callee, _jax_written_arguments(ctx))
        replaced = _host_replaced(names, inputs, body, callee, _jax_written_arguments(ctx), union(rebound, unclear))
        if !isempty(rebound)
            body = Expr(:block, Any[Expr(:(=), n, _jax_caller_name(n)) for n in names::Vector{Symbol} if n in rebound]..., body)
        end
        arguments = Symbol[n in rebound ? _jax_caller_name(n) : n for n in names::Vector{Symbol}]
        owned = Dict{String,Symbol}()
        scope, inner, v = nothing, nothing, nothing
        for pass in 1:6
            made = frame()
            scope, locals = made[1], made[4]::Dict{Symbol,_PyVal}
            for n in rebound
                locals[_jax_caller_name(n)] = pop!(locals, n)
            end
            inner = _JaxContext(ctx.mod, scope, ctx.recipe, mod, locals, captures; caller = ctx)
            h = inner.host = _HostState(Set{String}(params); in_function = true)
            union!(h.params, params)
            for n in names::Vector{Symbol}
                n in replaced && push!(h.replaced, locals[n].code)
            end
            union!(h.enclosing, params[collect(Bool, written)])
            union!(h.viewed, params[collect(Bool, viewed)])
            for (s, p) in locals
                kind = get(owned, p.code, nothing)
                # A caller's list may come for a vector of numbers it writes, and for a capture.
                k = findfirst(==(p.code), params)
                k !== nothing && listed[k] > (kind === nothing ? 1 : 0) && !_symbol_in(kind, (:list, :deep_list)) &&
                    _host_is_numeric_array(p.T) && _jax_rank(p.T) == 1 && push!(h.maybe, p.code)
                kind === nothing && continue
                push!(h.safe, p.code)
                _symbol_in(kind, (:deep, :deep_list)) && push!(h.deep, p.code)
                _symbol_in(kind, (:list, :deep_list)) || continue
                push!(h.lists, p.code); push!(h.growing, s)
                _each(n -> s === _jax_caller_name(n) && push!(h.growing, n), rebound)
            end
            _host_note_names!(inner, body, arguments; live = arguments)
            union!(h.unclear, unclear)
            # A list it ends with (`unique!(sort!(v))`) leaves as an array.
            _jax_unassigned!(inner, _jax_own_locals(inner, body, arguments))
            v = _host_read(inner, _jax_expr(inner, body))
            settled = copy(owned)
            for (p, k) in h.copied
                owned[p] = _host_copy_kind(get(owned, p, k)::Symbol, k::Symbol)
            end
            # Two parameters for one array of the caller are one array here, too.
            for (k, j) in enumerate(same), (p, q) in ((params[j], params[k]), (params[k], params[j]))
                haskey(owned, p) && (owned[q] = _host_copy_kind(get(owned, q, owned[p]), owned[p]))
            end
            owned == settled && break
            pass == 6 && _jax_error("the helper `", f, "` writes its arguments in ways that have ",
                                    "no host translation", _jax_where(ctx))
        end
        _jax_translation_only(v) &&
            _jax_error("returning a callable or type from the host helper `", f,
                       "` has no host translation", _jax_where(ctx))
        lines = String["def " * name * "(" * join(params, ", ") * "):"]
        append!(lines, scope.lines)
        if _jax_authored_has_types(v) && isempty(inner.host.returns)
            code, result, flat = _jax_function_result(inner, v)
            ctx.mod.helper_names[(:host_branch_result, name)] = (result, flat)
            push!(lines, "    return " * code)
        else
            v.T === Union{} || push!(lines, "    return " * v.code)
        end
        push!(ctx.mod.helpers, _host_helper_text(ctx, join(lines, "\n")))
        ctx.mod.helper_names[key] = name
        inferred = if isempty(kw)
            _jax_return_type(f, types)
        else
            KT = NamedTuple{Tuple(first.(kw)),Tuple{(_jax_authored_type(a) for (_, a) in kw)...}}
            _jax_return_type(Core.kwcall, Any[KT, typeof(f), types...])
        end
        T = inferred isa Type && inferred !== Union{} && isconcretetype(inferred) ? inferred :
            foldl((T, value) -> _host_join(T, value.T), inner.host.returns; init = v.T)
        ctx.mod.helper_names[(:host_traceable_type, name)] = T
        returned = v.T === Union{} ? inner.host.returns : [inner.host.returns; v]
        symbols = isempty(returned) ? nothing : _jax_symbols(first(returned))
        _all_of(value -> _jax_symbols(value) == symbols, returned) || (symbols = nothing)
        ctx.mod.helper_names[(:host_traceable_symbols, name)] = symbols
        # A `return` inside a branch gives one of several types.
        _jax_keeps_types(ctx) && !isempty(inner.host.returns) &&
            (ctx.mod.helper_names[(:host_returned_types, name)] = _host_returned_types(ctx, returned))
        ctx.mod.helper_names[(:host_traceable_owned, name)] = owned
        isempty(owned) && (ctx.mod.helper_names[plain] = name)
        # The key has the address of `f`, which nothing else may get.
        ctx.mod.helper_names[(:host_traceable_function, name)] = f
    end
    T = ctx.mod.helper_names[(:host_traceable_type, name)]
    owned = ctx.mod.helper_names[(:host_traceable_owned, name)]::Dict{String,Symbol}
    given, before = passed, _host_locals_held(ctx)
    passed = [haskey(owned, p) ? _host_mutable_argument!(ctx, f, a, owned[p]) : a
              for (p, a) in _zip(params, passed)]
    isempty(owned) || _host_check_held(ctx, f, given, before)
    symbols = ctx.mod.helper_names[(:host_traceable_symbols, name)]
    origin = something(get(ctx.mod.helper_names, (:host_returned_types, name), nothing), Some(symbols))
    call = _jax_bind!(ctx, :value, _PyVal(name * "(" * _jax_args(passed) * ")", T, true,
                                         "", "", 0, origin))
    branch = get(ctx.mod.helper_names, (:host_branch_result, name), nothing)
    branch === nothing ? call : _jax_function_return!(ctx, branch..., call.code)
end

# The Python name of the local whose value `v` is, also of a list that is read as an array.
function _host_given_local(ctx::_JaxContext, v::_PyVal)
    _jax_translation_only(v) || !_jax_is_array(v.T) && return nothing
    for l in values(ctx.locals)
        _jax_translation_only(l) && continue
        (l.code == v.code || _host_listed(ctx, l.code) && _host_read(ctx, l).code == v.code) && return l.code
    end
    nothing
end
# A local function among the arguments that reads locals around it, `g(t) = push!(out, t)`:
# those are given too, under their names, unless the function has another use for a name.
function _host_given_functions(ctx::_JaxContext, names::Vector{Symbol}, args::Vector{_PyVal}, body)
    any(a -> a.T isa _JaxCallable && a.T.f isa _HostLocalFunction && !isempty(a.T.f.captures), args) || return names, args
    names, args, k = copy(names), copy(args), 0
    symbols, bound = Emission.all_symbols!(Set{Symbol}(), body), keys(_jax_named_values!(Dict{Symbol,Vector{Any}}(), body))
    # Whether `s` is that local in the function, too.
    given(s) = haskey(ctx.locals, s) && (s in names ? !(s in bound) &&
        args[findfirst(==(s), names)].code in (ctx.locals[s].code, _host_read(ctx, ctx.locals[s]).code) : !(s in symbols))
    while (k += 1) <= length(args)
        g = args[k].T isa _JaxCallable ? args[k].T.f : nothing
        g isa _HostLocalFunction && !isempty(g.captures) || continue
        all_given = all(given, g.captures)
        for s::Symbol in (all_given ? g.captures : ())
            s in names || (push!(names, s); push!(args, ctx.locals[s]))
        end
        args[k] = _PyVal(args[k].code, _JaxCallable(_HostLocalFunction(g.name, g.params, g.body, g.captures, g.mod, all_given)), args[k].static)
    end
    names, args
end

# Whether `v` is a record, or a vector of records: the arrays in it are not the host's to write.
_host_is_record(v::_PyVal) = !_jax_translation_only(v) && v.T isa Type && v.T !== Union{} && _host_is_record(v.T)
_host_is_record(@nospecialize(T::Type)) = T <: AbstractArray ? isconcretetype(eltype(T)) && _host_is_record(eltype(T)) :
    isstructtype(T) && !(T <: Union{AbstractDict,AbstractSet,Number,AbstractString,Nothing,Function,Type})
# The caller's side of a helper that writes argument `v` in place (`kind`:
# `:own` by index, `:deep` its elements by index, `:list` grown, `:deep_list` both): a local is
# made the caller's own (a list, to grow) and passed itself, so the write
# reaches it as Julia's does; a fresh value is passed as it is, and a named
# one (a module constant, a value bound for the call) as a copy.
function _host_mutable_argument!(ctx::_JaxContext, f, v::_PyVal, kind::Symbol)
    for (s, l) in ctx.locals
        _jax_translation_only(l) && continue
        l.code == v.code || _host_listed(ctx, l.code) && _host_read(ctx, l).code == v.code ||
            continue
        given, deep = _host_given(ctx.host, s), kind in (:deep, :deep_list)
        if given === :list && deep
            _host_own_listed!(ctx, ctx.host.given[s][2])
            _host_check_call!(ctx, s, true)
            return kind === :deep ? l : _PyVal("list(" * l.code * ")", l.T, true)
        end
        given === :new || l.code in (deep ? ctx.host.deep : ctx.host.safe) || (given === :list || given === :outer) && !deep ||
            given === :same && kind === :own && _host_own_same!(ctx, s) ||
            _jax_error("the helper `", f, "` writes its argument `", _host_shown(ctx, s), "` in place, and it is not known here ",
                       "whether that is a new array (Julia writes the caller's value, which the expression may or may not share): ",
                       "give the array a name, or take a `copy`", _jax_where(ctx))
        _host_check_call!(ctx, s, l.code in ctx.host.safe && (!(kind in (:list, :deep_list)) || l.code in ctx.host.lists) &&
                                  (!(kind in (:deep, :deep_list)) || l.code in ctx.host.deep))
        if kind in (:list, :deep_list)
            _host_grows!(ctx, s, l.code)
            # For the analysis a call that grows its argument is a store into it.
            _host_grows!(ctx, s, l.code, filter(a -> a.missed.written === s && _jax_growth_reaches(a), ctx.host.missed))
            _host_listify!(ctx, s)
        end
        kind in (:deep, :deep_list) && _host_own_deep!(ctx, s)
        kind === :own && _host_own_together!(ctx, s; stores = true)
        return ctx.locals[s]
    end
    if _host_fresh(v.code)
        return kind in (:list, :deep_list) ? _PyVal("list(" * v.code * ")", v.T, true) : v
    elseif occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", v.code)
        code = kind === :list ? "list(" * v.code * ")" : kind === :own ? v.code * ".copy()" :
            _jax_helper!(ctx, "_rk_deepcopy", _HOST_DEEPCOPY) * "(" * v.code * ")"
        kind === :deep_list && (code = "list(" * code * ")")
        return _PyVal(code, v.T, true)
    end
    _jax_error("the helper `", f, "` writes its argument `", v.code, "` in place; its host ",
               "translation takes a local or a fresh value there (Julia writes the caller's ",
               "value, which a slice or another expression of it may or may not share)",
               _jax_where(ctx))
end

# --- prepare_data ---------------------------------------------------------------------

# The Python names `_jax_process_shared`'s blocks bind besides the ones they
# share, which no other name of a module takes.
const _JAX_PROCESS_SHARED_NAMES = ("_rk_shared", "_rk_sys", "_rk_types")

# The helper `text`, which defines the pytree node types `names` that a value
# of the prepared data, and so a function's result, can hold, run once per
# Python process. JAX compares pytree structures by node type, so when each
# module defined these classes itself, equal values that two modules
# prepared were different structures: `jax.lax.cond`, `scan` and
# `while_loop` refused to join them, and `jax.jit` cached them apart (snag
# `static-prepared-476eb0b9`, where ReactiveKernelMethods joins kernels of
# separately emitted modules in `jax.lax.cond`). The first module a process
# runs with this `text` defines `names` and keeps them in `sys.modules` under
# a key derived from `text`; every later module takes them from there, also
# one another `jax_source` call emitted or one run inside a function, as
# ReactiveKernelMethods runs each kernel's module. A different `text` (from a
# release that changed it) has another key, so its values stay a type of
# their own. The classes keep the first module's name, which pickle uses to
# find them.
function _jax_process_shared(name::AbstractString, text::AbstractString, names)
    key = repr("_reactivekernels_" * name * "_" * bytes2hex(SHA.sha256(text))[1:16])
    lines = String[
        "import sys as _rk_sys",
        "import types as _rk_types",
        "",
        "# Defined once per Python process, by the first module to run this block,",
        "# so that the values every module builds are one JAX pytree type.",
        "_rk_shared = _rk_sys.modules.get(" * key * ")",
        "if _rk_shared is None:"]
    for line in split(rstrip(text), '\n')
        push!(lines, isempty(line) ? "" : "    " * line)
    end
    append!(lines, [
        "",
        "    _rk_shared = _rk_types.ModuleType(" * key * ")",
        "    _rk_shared.__dict__.update(" * join((n * "=" * n for n in names), ", ") * ")",
        "    _rk_shared = _rk_sys.modules.setdefault(" * key * ", _rk_shared)"])
    append!(lines, [n * " = _rk_shared." * n for n in names])
    join(lines, "\n") * "\n"
end

# The host-side helper that pads a ragged value (a list of arrays) for the
# JAX functions.
# A prepared integer scalar (a parameter block's end, a scan length, a level
# count, a `Bool` that decides a branch) sets shapes or control flow in the
# functions, so JAX must know it while it traces, also when the prepared data
# are `jax.jit` arguments. `prepare_data` returns it as a `StaticInt`: an
# `int` that `jax.jit` treats as static (a pytree node without leaves),
# retracing only for a new value. An `int` reads as the default integer, so a
# `Bool` or a sized integer (`Int32`, `UInt8`) also records its declared
# dtype, which a declared-argument check reads (`_rk_static_array`).
const _JAX_STATIC_INT = _jax_process_shared("StaticInt", """
class StaticInt(int):
    \"\"\"An integer of the prepared data that sets a shape or decides a branch.

    It is an `int` everywhere, and `jax.jit` treats it as static, so the
    functions jit with the prepared data as arguments; a new value traces
    them again. `declared_dtype` is the dtype of the Bool or sized integer it
    was prepared from, converted to that dtype as a prepared array is, or
    None for the default integer.
    \"\"\"

    def __new__(cls, value, dtype=None):
        if dtype is not None:
            dtype = np.dtype(dtype)
            value = np.asarray(value, dtype=dtype).item()
        self = super().__new__(cls, value)
        self.declared_dtype = dtype
        return self

    def __repr__(self):
        if self.declared_dtype is None:
            return "StaticInt(%d)" % int(self)
        return "StaticInt(%d, %r)" % (int(self), self.declared_dtype.name)


jax.tree_util.register_pytree_node(StaticInt, lambda s: ((), (int(s), s.declared_dtype)),
                                   lambda aux, _: StaticInt(*aux))
""", ("StaticInt",))

function _host_static_int!(mod)
    haskey(mod.helper_names, (:helper, "StaticInt")) && return nothing
    mod.helper_names[(:helper, "StaticInt")] = "StaticInt"
    push!(mod.used, "StaticInt")
    push!(mod.helpers, rstrip(_JAX_STATIC_INT))
    nothing
end
# A value of the prepared data that no JAX array can hold: a string, or an
# array of strings, labels or other values that are not numbers (a NumPy
# array of the `object` dtype). It is host metadata, which the functions can
# read only while JAX traces, so `prepare_data` returns it as a static value
# (`_JAX_STATIC_HOST`), at the top level and as a record's field at any depth.
# As a leaf of the prepared data, `jax.jit` refused it before tracing, also
# where the functions never read it (snag `unused-string-fi-a281874d`).
# Ragged arrays and arrays of records cross in representations of their own, structs
# where they hold numbers alone.
_host_only(@nospecialize(T)) = T isa Type &&
    (T <: Union{AbstractString,Symbol,Missing,Nothing} && !(T <: Union{Missing,Nothing}) ||
     _stored_array(T) && !_jax_ragged(T) && eltype(T) isa Type &&
     !(eltype(T) <: Union{Number,Char,Tuple,NamedTuple,AbstractArray}) &&
     !_jax_columns(T) && !_jax_nested_records(T) && _host_dtype(eltype(T)) == "object")

# A string, or an array of strings or other host values, of the prepared
# data as `jax.jit` takes it: static, a pytree node without leaves, as a
# `StaticInt` is, compared by its contents.
const _JAX_STATIC_HOST_NAMES =
    ("StaticArray", "StaticStr", "_RKStaticKey", "_rk_static_view", "_rk_static_key", "_rk_static")
const _JAX_STATIC_HOST = _jax_process_shared("static_host", """
class StaticArray(np.ndarray):
    \"\"\"An array of the prepared data that no JAX array can hold (strings, labels).

    It is a read-only NumPy array everywhere, and `jax.jit` treats it as
    static (a pytree node without leaves), so the functions jit with the
    prepared data as arguments, which they read only while JAX traces; an
    array of other values traces them again.
    \"\"\"

    def __reduce__(self):
        return _rk_static, (np.asarray(self),)

    def __copy__(self):
        return self if not self.flags.writeable else np.ndarray.__copy__(self)

    def __deepcopy__(self, memo):
        return self if not self.flags.writeable else np.ndarray.__deepcopy__(self, memo)


class StaticStr(str):
    \"\"\"A string of the prepared data, which `jax.jit` treats as static.\"\"\"


class _RKStaticKey:
    # A static array as `jax.jit` compares it: by its shape and entries,
    # hashed once.
    __slots__ = ("value", "items", "hash")

    def __init__(self, value):
        self.value = value
        self.items = (value.shape, tuple(value.ravel(order="C").tolist()))
        try:
            self.hash = hash(self.items)
        except TypeError as e:
            raise TypeError("a prepared array of host values is static under jax.jit, "
                            "so its entries must be hashable (strings, numbers, None): " + str(e)) from None

    def __hash__(self):
        return self.hash

    def __eq__(self, other):
        return self is other or (isinstance(other, _RKStaticKey) and self.hash == other.hash
                                 and self.items == other.items)


def _rk_static_view(key):
    array = key.value.view(StaticArray)
    array._rk_key = key
    return array


def _rk_static_key(array):
    # Kept with a read-only array; a writable one (a result computed from
    # it) is compared by its entries now.
    key = array.__dict__.get("_rk_key")
    if key is None:
        value = np.array(array, dtype=object)
        value.flags.writeable = False
        key = _RKStaticKey(value)
        if not array.flags.writeable:
            array._rk_key = key
    return key


def _rk_static(value):
    # A prepared value no JAX array can hold, static under `jax.jit`: a
    # string as a `StaticStr`, an array as a read-only `StaticArray` copy of
    # it, `None` (`missing`) as it is.
    if value is None or isinstance(value, (StaticArray, StaticStr)):
        return value
    if isinstance(value, str):
        return StaticStr(value)
    value = np.array(value, dtype=object)
    value.flags.writeable = False
    return _rk_static_view(_RKStaticKey(value))


jax.tree_util.register_pytree_node(StaticArray, lambda a: ((), _rk_static_key(a)),
                                   lambda key, _: _rk_static_view(key))
jax.tree_util.register_pytree_node(StaticStr, lambda s: ((), str(s)), lambda s, _: StaticStr(s))
""", _JAX_STATIC_HOST_NAMES)

# The prepared value `code` of type `T` (`_host_only`) as `prepare_data`
# returns it, static.
function _host_static_value(mod, code::AbstractString)
    _jax_module_helper!(mod, "_rk_static", _JAX_STATIC_HOST)
    union!(mod.used, _JAX_STATIC_HOST_NAMES)
    "_rk_static(" * code * ")"
end

# Whether a record of type `T` that `prepare_data` returns as `key` has an
# integer leaf the functions read static (`_jax_prepared_field`) or a value
# no JAX array can hold (`_host_only`), at any depth.
_host_static_leaves(mod, key::AbstractString, @nospecialize(T)) =
    T isa Type && T <: Integer ? _jax_static_leaf(T, key, mod.static_scalars) :
    _host_only(T) ||
    _jax_is_tuple(T) && any(k -> _host_static_leaves(mod, key * "[" * string(k - 1) * "]",
                                                     fieldtype(T, k)), 1:fieldcount(T))
# The record `code` of type `T`, returned as `key`, with each such leaf a
# `StaticInt` or a static host value and every other field as it is.
function _host_static_record(mod, code::AbstractString, @nospecialize(T), key::AbstractString)
    _host_static_leaves(mod, key, T) || return code
    _host_only(T) && return _host_static_value(mod, code)
    if T <: Integer
        _host_static_int!(mod)
        return "StaticInt(" * code * _jax_static_dtype_argument(T) * ")"
    end
    fields = [_host_static_record(mod, code * "[" * string(k - 1) * "]", fieldtype(T, k),
                                  key * "[" * string(k - 1) * "]") for k in 1:fieldcount(T)]
    "(" * join(fields, ", ") * (length(fields) == 1 ? ",)" : ")")
end

# A value as a declared-argument check reads it: a `StaticInt` of a `Bool` or
# a sized integer is an array of its declared dtype, which `jnp.asarray` of an
# `int` subclass cannot give (it reads the default integer and ignores
# `__array__`); any other value is returned as it is.
const _JAX_STATIC_ARRAY = """
def _rk_static_array(value):
    # A prepared StaticInt as an array of the dtype it was declared with;
    # any other value unchanged.
    dtype = getattr(value, "declared_dtype", None)
    return value if dtype is None else np.asarray(int(value), dtype=dtype)
"""

# A prepared integer type whose `StaticInt` records its dtype: a `Bool` or a
# sized integer, not the default `Int`, which an `int` already reads as.
_jax_static_declared(@nospecialize(T)) =
    T isa Type && T !== Int && (T === Bool || haskey(_JAX_INTEGER_DTYPES, T))
# `StaticInt`'s dtype argument in `prepare_data` for a prepared integer of type `T`.
_jax_static_dtype_argument(@nospecialize(T)) =
    _jax_static_declared(T) ? ", " * repr(_jax_dtype_name(T)) : ""

# What `prepare_data` and the layout functions return: a read-only mapping
# whose JAX pytree is one flat array per dtype (`jax_prepared_data.py`). Passed
# to a jitted function as an argument it costs a few leaves, not one per
# prepared array, whose dispatch on every call is otherwise a measured part of
# a one-chain GPU gradient call (snag `data-as-argument-73d58747`).
Base.include_dependency(joinpath(@__DIR__, "jax_prepared_data.py"))
const _JAX_PREPARED_DATA = read(joinpath(@__DIR__, "jax_prepared_data.py"), String)

# `prepare_data`'s body `body` with its final `return <dict>` returning that
# dict as `PreparedData`. `scalars` names the prepared scalars of a numeric
# type with their dtypes, as `PREPARED` declares them: a Python number passed
# through as one is packed at that dtype instead of staying a leaf of its own
# (decision `1y10hhp`). Every `PreparedData` the module builds reads them from
# `_RK_PREPARED_SCALARS`, the layout functions' copies and `bind_gradient`'s
# included.
function _jax_packed_return(mod::_JaxModule, body::AbstractString, scalars::AbstractVector{<:Pair})
    lines = split(body, "\n")
    m = match(r"^    return (.+)$", lines[end])
    m === nothing && error("prepare_data does not end in its return")
    _jax_module_helper!(mod, "PreparedData", _JAX_PREPARED_DATA)
    _jax_module_helper!(mod, "_RK_PREPARED_SCALARS", "_RK_PREPARED_SCALARS = " * _jax_py_literal(scalars))
    lines[end] = "    return PreparedData(" * m.captures[1] * ")"
    join(lines, "\n")
end

# The prepared scalars a Python number can pack into: `PREPARED`'s entries of
# rank 0 whose type is a Julia `Bool`, integer or float, with their dtypes.
_jax_prepared_scalars(names, types) = Pair{String,String}[
    n => _jax_dtype_name(T) for (n, T) in _zip(names, types)
    if T isa Type && T <: Union{Bool,Integer,AbstractFloat} && _jax_dtype_name(T) != "object"]

# Static bounds of prepared integer arrays, for ranges whose ends are their
# entries (`_jax_trip_bound`): `prepare_data` returns them with the data. An
# array without entries gives 0 (no range over its entries runs) and a span
# of -1 (no steps).
const _JAX_MAP_SCHEDULE = ("_rk_map_schedule", """
def _rk_map_schedule(*operands, padded=False):
    if padded:
        operands, bound_columns = operands[::2], operands[1::2]
    lengths = tuple(x[0] if isinstance(x, tuple) else x for x in operands)
    if any(x is None for x in lengths):
        return None
    try:
        shapes = np.broadcast_arrays(*lengths)
    except ValueError:
        return None
    counts = shapes[0]
    for other in shapes[1:]:
        if np.any((counts != other) & (counts != 1) & (other != 1)):
            return None
        counts = np.where(counts == 1, other, counts)
    offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    tags = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    starts = offsets[:-1]
    local = np.arange(len(tags), dtype=np.int64) - starts[tags]
    indices = []
    for raw, sizes in zip(lengths, shapes):
        if np.array_equal(raw, counts):
            indices.append(None)
        elif padded:
            row = np.zeros_like(tags) if len(raw) == 1 else tags
            column = np.where(sizes[tags] == 1, 0, local)
            indices.append((row, column))
        else:
            base = np.cumsum(raw) - raw
            base = np.broadcast_to(base, counts.shape)
            index = base[tags] + np.where(sizes[tags] == 1, 0, local)
            # Of one row beside several, `_rk_map_rows` has to know that these are its positions.
            indices.append((index,) if len(raw) == 1 < len(counts) else index)
    if padded:
        # Bound observation columns are gathered once here. Computed columns
        # use the same coordinates when the model runs.
        bound = []
        for value, selection in zip(bound_columns, indices):
            row, col = (tags, local) if selection is None else selection
            bound.append(None if value is None else value[row, col])
        return counts, tags, local, tuple(indices), tuple(bound)
    return counts, offsets, StaticInt(int(counts.max(initial=0))), tags, tuple(indices)
""")

const _JAX_PREPARED_BOUNDS = Dict{Symbol,Tuple{String,String}}(
    # A plate cell's check on prepared data alone (`jax_cell_verdicts.jl`).
    :cell_verdict => ("_rk_cell_verdict", _JAX_CELL_VERDICT),
    :cell_index_bound => ("_rk_cell_index_bound", _JAX_CELL_INDEX_BOUND),
    :row_layout => ("_rk_prepare_row_layout", """
def _rk_prepare_row_layout(*operands):
    counts = None
    for lengths, selector in zip(operands[::2], operands[1::2]):
        if lengths is None:
            return None
        if isinstance(lengths, tuple):
            lengths = lengths[0]
        if selector is not None:
            # A plate can repeat one prepared row. The read checks its own index.
            if np.any(selector < 1) or np.any(selector > len(lengths)) and len(lengths) != 1:
                return None
            lengths = lengths[np.minimum(selector, len(lengths)) - 1]
        if counts is None:
            counts = lengths
        else:
            try:
                counts, lengths = np.broadcast_arrays(counts, lengths)
            except ValueError:
                return None
            if np.any((counts != lengths) & (counts != 1) & (lengths != 1)):
                return None
            counts = np.where(counts == 1, lengths, counts)
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts, dtype=np.int64)))
    return counts, offsets, StaticInt(int(counts.max(initial=0))), StaticInt(int(offsets[-1]))
"""),
    # Where the entries of rows with such a layout are, among rows padded to `width`,
    # which is 0 for rows that are missing or do not fit together.
    :row_positions => ("_rk_row_positions", """
def _rk_row_positions(layout, selector=None):
    if layout is None:
        return np.zeros(0, dtype=np.int64), StaticInt(0)
    if selector is not None:
        layout = _rk_prepare_row_layout(layout, selector)
        if layout is None:
            # The gather reports BoundsError if taken. A static shape error here
            # would preempt that check while tracing, even in an unused branch.
            return np.zeros(0, dtype=np.int64), StaticInt(1)
    counts, offsets, width, total = layout
    width = max(width, 1)
    # Shift each entry from the joined array to its padded row, without a
    # rows-by-longest-row mask.
    shift = np.arange(len(counts), dtype=np.int64) * width - offsets[:-1]
    return np.arange(total, dtype=np.int64) + np.repeat(shift, counts), StaticInt(width)
"""),
    :map_rows => _JAX_MAP_SCHEDULE,
    :padded_map_rows => _JAX_MAP_SCHEDULE,
    :record_rows => ("_rk_record_rows", """
def _rk_record_rows(lengths, positions):
    width = int(np.max(lengths, initial=0))
    if positions.size == 0 or positions.size == len(lengths) * width:
        return None
    offsets = np.cumsum(lengths) - lengths
    # Padding repeats the last entry of each nonempty row.
    rows = offsets[:, None] + np.minimum(np.arange(width), np.maximum(lengths[:, None] - 1, 0))
    return positions, positions // width, rows
"""),
    :scan_rows => ("_rk_scan_schedule", """
def _rk_scan_schedule(*lengths):
    # The sign marks a fresh carry; empty rows generate no events. Leave the
    # native equal-axis check to the branch which actually executes this scan.
    try:
        if any(x is None for x in lengths):
            return None
        counts, *rest = np.broadcast_arrays(*(x[0] if isinstance(x, tuple) else x for x in lengths))
    except ValueError:
        return None
    if any(not np.array_equal(counts, other) for other in rest):
        return None
    owners = np.repeat(np.arange(1, len(counts) + 1, dtype=np.int64), counts)
    starts = np.cumsum(counts) - counts
    owners[starts[counts != 0]] *= -1
    return owners
"""),
    :subject_scan => ("_rk_subject_scan_schedule", """
def _rk_subject_scan_schedule(lengths, tags, schedule):
    phases, restore = schedule
    lengths = np.asarray(lengths)
    offsets = np.cumsum(lengths) - lengths
    owners = np.abs(tags) - 1
    local = np.arange(len(tags)) - offsets[owners]
    width = int(lengths.max(initial=0))
    # Padding repeats the last entry of each nonempty row.
    columns = np.minimum(np.arange(width), np.maximum(lengths[:, None] - 1, 0))
    where = np.where(lengths[:, None] > 0, offsets[:, None] + columns, len(tags))
    return (tuple((owners[p], local[p], sends) for p, sends in phases),
            np.append(restore, len(tags))[where])
"""),
    :event_rounds => ("_rk_event_rounds", """
def _rk_event_rounds(tags):
    if tags is None or not tags.size:
        return (), np.empty(0, dtype=np.int64)
    owners = np.abs(tags) - 1
    counts = np.bincount(owners)
    height = int(counts.max())
    subjects = np.argsort(-counts, kind="stable")
    ordered = counts[subjects]
    local = np.arange(len(tags)) - (np.cumsum(counts) - counts)[owners]

    # Fill columns of height equal to the longest subject. A subject that
    # crosses a column boundary starts at the top of the column on its right
    # and finishes at the bottom of its original column, in causal order.
    starts = np.empty_like(counts)
    starts[subjects] = np.cumsum(ordered) - ordered
    lanes, begin = np.divmod(starts, height)
    prefix = np.maximum(begin + counts - height, 0)[owners]
    early = local < prefix
    rounds = np.where(early, local, begin[owners] + local - prefix)
    order = np.lexsort((lanes[owners] + early, rounds))
    # Save the carry after the prefix and resume it before the suffix.
    transfer = np.where(early & (local + 1 == prefix), -1,
                        np.where((prefix > 0) & (local == prefix), 1, 0)).astype(np.int8)
    width, wide = divmod(len(tags), height)
    split = wide * (width + 1)
    phases = (order[:split].reshape(wide, width + 1),
              order[split:].reshape(height - wide, width))
    return tuple((positions, transfer[positions]) for positions in phases if positions.size), np.argsort(order)
"""),
    :requested_rows => ("_rk_requested_rows", """
def _rk_requested_rows(tags, indices, lengths, target):
    if tags.ndim != 2 or tags.shape != indices.shape or lengths.shape != (len(tags),):
        return None
    width = tags.shape[1]
    live = np.arange(width) < lengths[:, None]
    valid = (indices >= 1) & (indices <= lengths[:, None]) & (indices <= width)
    owners, visits = np.nonzero((tags == target) & live & valid)
    rows = indices[owners, visits] - 1
    # One output per visit, even when several visits select the same row.
    restore = np.full(tags.shape, len(owners), dtype=np.int64)
    restore[owners, visits] = np.arange(len(owners))
    return owners, rows, restore
"""),
    :match_count => ("_rk_match_count", """
def _rk_match_count(values, lengths, target):
    matches = np.asarray(values) == target
    if lengths is not None and matches.ndim == 2:
        matches &= np.arange(matches.shape[-1]) < np.asarray(lengths)[:, None]
    return StaticInt(int(np.count_nonzero(matches, axis=-1).max(initial=0)))
"""),
    :row_groups => ("_rk_row_groups", _JAX_ROW_GROUPS),
    :partition_rows => ("_rk_partition_table", _JAX_PARTITION_TABLE),
    :sign_groups => ("_rk_sign_groups", """
def _rk_sign_groups(values):
    x = np.asarray(values)
    pos = np.flatnonzero(x > 0)
    neg = np.flatnonzero(x < 0)
    other = np.flatnonzero(~((x > 0) | (x < 0)))
    return pos, neg, other, np.argsort(np.concatenate((pos, neg, other)))
"""),
    :broadcast_total => ("_rk_broadcast_total", """
def _rk_broadcast_total(*operands):
    # One vector of row lengths and an optional one-based row selector per
    # operand. Defer an invalid selection or shape to the flatten's checked
    # branch: preparing shared data must also work when that branch is idle.
    result = None
    for lengths, indices in zip(operands[::2], operands[1::2]):
        if indices is not None:
            if np.any(indices < 1) or np.any(indices > lengths.size):
                return StaticInt(-1)
            lengths = lengths[indices - 1]
        if result is None:
            result = lengths
        else:
            if result.shape != lengths.shape or np.any(
                    (result != lengths) & (result != 1) & (lengths != 1)):
                return StaticInt(-1)
            result = np.where(result == 1, lengths, result)
    return StaticInt(int(np.sum(result, dtype=np.int64)))
"""),
    :ragged_counts => ("_rk_ragged_counts", """
def _rk_ragged_counts(bound, *operands):
    # Whether a ragged plate's prepared row lengths need no run-time checks:
    # `bound` holds the lengths of the data rows whose coordinates the
    # grouped sum covers, then come one vector of row lengths and an optional
    # one-based row selector per other mapped input. Rows that a plate
    # computed come as their prepared row layout, which is missing when the
    # rows it broadcasts are incompatible. 1 when every input's
    # rows match the merged lengths (or have length one), no length is
    # negative, and the merged lengths are `bound`, so the grouped sum needs
    # neither its checks nor its layout branch. 0 keeps both: invalid data
    # then raise in program order when the function runs, not here.
    try:
        bound = np.asarray(bound)
        sizes = [bound]
        for lengths, indices in zip(operands[::2], operands[1::2]):
            if lengths is None:
                return StaticInt(0)
            if isinstance(lengths, tuple):
                lengths = lengths[0]
            lengths = np.asarray(lengths)
            if indices is not None:
                indices = np.asarray(indices)
                if np.any(indices < 1) or np.any(indices > lengths.shape[0]):
                    return StaticInt(0)
                lengths = lengths[indices - 1]
            sizes.append(lengths)
        sizes = np.broadcast_arrays(*sizes)
    except (ValueError, IndexError, TypeError):
        return StaticInt(0)
    counts = sizes[0]
    for other in sizes[1:]:
        if np.any((counts != other) & (counts != 1) & (other != 1)):
            return StaticInt(0)
        counts = np.where(counts == 1, other, counts)
    exact = counts.shape == bound.shape and not np.any(counts != bound)
    return StaticInt(int(exact and not np.any(counts < 0)))
"""),
    :scan_index_bound => ("_rk_scan_index_bound", """
def _rk_scan_index_bound(index, index_lengths, live, table, table_lengths, tags, tags_lengths, target):
    # Whether a subject scan's guarded table reads need no run-time check.
    # Row s requests its first `live[s]` steps, only those with
    # `tags == target` when tags are given; each requested one-based `index`
    # must lie in 1:table_lengths[s]. Index and tag rows must have exactly
    # the live lengths (a step past them would read padding) and the table's
    # lengths must fit its stored rows. 1 drops the check; 0 keeps it, so
    # invalid data raise in program order when the function runs, not here.
    try:
        index, live = np.asarray(index), np.asarray(live)
        table_lengths = np.asarray(table_lengths)
        if (index.ndim != 2 or live.shape != index.shape[:1] or table_lengths.shape != live.shape
                or not np.array_equal(index_lengths, live) or np.any(live > index.shape[1])
                or np.any(table_lengths > np.shape(table)[1])):
            return StaticInt(0)
        requested = np.arange(index.shape[1]) < live[:, None]
        if tags is not None:
            tags = np.asarray(tags)
            if tags.ndim != 2 or not np.array_equal(tags_lengths, live):
                return StaticInt(0)
            width = min(index.shape[1], tags.shape[1])
            requested[:, :width] &= tags[:, :width] == target
        valid = (index >= 1) & (index <= table_lengths[:, None])
    except (ValueError, TypeError, IndexError):
        return StaticInt(0)
    return StaticInt(int(not np.any(requested & ~valid)))
"""),
    :integer_sum => ("_rk_prepared_sum", """
def _rk_prepared_sum(a, dtype):
    return StaticInt(np.sum(np.asarray(a), dtype=dtype), dtype)
"""),
    :integer_prod => ("_rk_prepared_prod", """
def _rk_prepared_prod(a, dtype):
    return StaticInt(np.prod(np.asarray(a), dtype=dtype), dtype)
"""),
    :min => ("_rk_bound_min", """
def _rk_bound_min(a):
    \"\"\"The least entry of a prepared integer array, static (0 without entries).\"\"\"
    a = np.asarray(a)
    return StaticInt(int(a.min()) if a.size else 0)
"""),
    :mask_positions => ("_rk_mask_positions", """
def _rk_mask_positions(mask):
    return np.flatnonzero(np.asarray(mask))
"""),
    :rest_positions => ("_rk_rest_positions", """
def _rk_rest_positions(mask):
    return np.flatnonzero(~np.asarray(mask))
"""),
    # The packed matrices of a list as one array, zeros below the rows of a shorter one,
    # or nothing where their column counts differ.
    :matrix_table => ("_rk_matrix_table", """
def _rk_matrix_table(blocks, sizes):
    rows, columns = sizes[:, :1, None], int(sizes[:, 1].max(initial=0))
    if not blocks.size or np.any(sizes[:, 1] != columns):
        return None
    i, j = np.ogrid[:int(rows.max()), :columns]
    valid = i < rows
    at = np.where(valid, i + rows * j, 0)
    entries = np.take_along_axis(blocks, at.reshape(len(blocks), -1), axis=1).reshape(at.shape)
    return np.where(valid, entries, np.zeros((), dtype=blocks.dtype))
"""),
    # The sizes of a list of matrices, one row per matrix.
    :max_rows => ("_rk_max_rows", """
def _rk_max_rows(sizes):
    return StaticInt(int(sizes[:, 0].max(initial=0)))
"""),
    :max_columns => ("_rk_max_columns", """
def _rk_max_columns(sizes):
    return StaticInt(int(sizes[:, 1].max(initial=0)))
"""),
    :max => ("_rk_bound_max", """
def _rk_bound_max(a):
    \"\"\"The largest entry of a prepared integer array, static (0 without entries).\"\"\"
    a = np.asarray(a)
    return StaticInt(int(a.max()) if a.size else 0)
"""),
    :span => ("_rk_bound_span", """
def _rk_bound_span(first, last):
    \"\"\"The largest `last - first` of two prepared integer arrays' entries at one
    position (over the positions both have), static: the steps of the longest
    range `first[i]:last[i]`, less one (-1 without entries).
    \"\"\"
    first, last = np.asarray(first), np.asarray(last)
    if first.ndim != last.ndim:
        return StaticInt((int(last.max()) if last.size else 0) -
                         (int(first.min()) if first.size else 0))
    block = tuple(slice(0, min(m, n)) for m, n in zip(first.shape, last.shape))
    d = last[block] - first[block]
    return StaticInt(int(d.max()) if d.size else -1)
"""),
    :shifted_span => ("_rk_bound_shifted_span", _JAX_SHIFTED_SPAN))

# Prepared field keys use the same fixed record paths as scalar demands
# (`d[0][1]`). Dictionary keys themselves are identifiers; only these
# structurally generated tuple indices are appended as Python source.
function _jax_prepared_access(result::String, key::String)
    at = findfirst('[', key)
    at === nothing && return result * "[" * repr(key) * "]"
    path = key[at:end]
    occursin(r"^(?:\[[0-9]+\])+$", path) || return result * "[" * repr(key) * "]"
    result * "[" * repr(key[1:prevind(key, at)]) * "]" * path
end

# `prepare_data`'s `lines` with the static bounds `bounds` (`(name, kind,
# keys)`, `_jax_prepared_bounds`) added to the dict it returns, computed from
# the prepared arrays they bound.
function _jax_prepare_bounds_lines(mod::_JaxModule, lines::Vector{String}, bounds)
    isempty(bounds) && return lines
    last_line = lines[end]
    prefix = "    return {"
    startswith(last_line, prefix) || error("prepare_data does not end in its dict")
    for helper in ("StaticInt" => _JAX_STATIC_INT, (_JAX_PREPARED_BOUNDS[k] for (_, k, _) in bounds if k !== :branch_choice)...)
        name, text = helper
        haskey(mod.helper_names, (:helper, name)) && continue
        mod.helper_names[(:helper, name)] = name
        push!(mod.used, name)
        push!(mod.helpers, rstrip(text))
    end
    result = "_rk_prepared"
    out = lines[1:end-1]
    push!(out, "    " * result * " = " * last_line[length("    return ")+1:end])
    # A table produced by an earlier prepared map can itself feed a map
    # or scan. Emit dependencies first even when their keys sort later.
    pending = copy(bounds)
    while !isempty(pending)
        remaining = Set(first(entry) for entry in pending)
        at = findfirst(entry -> all(k -> !(k in remaining), entry[3]), pending)
        at === nothing && error("circular prepared layout dependencies")
        name, kind, keys = popat!(pending, at)
        if kind === :branch_choice
            push!(out, "    " * result * "[\"" * name * "\"] = np.bool_(" * only(keys) * ")")
            continue
        end
        if kind in (:cell_verdict, :cell_index_bound)
            # The operands of the check read the prepared data as `P`.
            push!(out, "    " * result * "[\"" * name * "\"] = " * first(_JAX_PREPARED_BOUNDS[kind]) *
                       "(lambda P: " * only(keys) * ", " * result * ")")
            continue
        end
        args = [isempty(k) ? "None" : _jax_prepared_access(result, k) for k in keys]
        kind in (:integer_sum, :integer_prod) && (args[end] = last(keys))
        # Guarded read schedules use the comparison's integer literal.
        kind in (:match_count, :requested_rows, :shifted_span) && (args[end] = last(keys))
        kind === :scan_index_bound && !isempty(last(keys)) && (args[end] = last(keys))
        kind === :padded_map_rows && push!(args, "padded=True")
        if mod.layout === :chains && kind in (:min, :max, :span)
            _jax_module_helper!(mod, "_RKChainRows", _JAX_CHAIN_ROWS)
            if kind === :span
                x, y = args
                test = "isinstance(" * x * ", _RKChainRows) or isinstance(" * y * ", _RKChainRows)"
                push!(out, "    " * result * "[\"" * name * "\"] = (StaticInt(_rk_row_span(" *
                           x * ", " * y * ")) if " * test * " else _rk_bound_span(" * x * ", " * y * "))")
                continue
            end
            args = ["_rk_bound_values(" * only(args) * ")"]
        end
        push!(out, "    " * result * "[\"" * name * "\"] = " * first(_JAX_PREPARED_BOUNDS[kind]) * "(" *
                   join(args, ", ") * ")")
    end
    push!(out, "    return " * result)
    out
end

# Reuse the vector storage of a reshaped block. Padding both dimensions
# independently would turn a tall column and a wide row into two squares.
const _JAX_MATRIX_ROWS = """
def _rk_matrix_rows(matrices, dtype, store):
    matrices = [np.asarray(m, dtype=dtype) for m in matrices]
    if any(m.ndim != 2 for m in matrices):
        raise ValueError("matrix cells must have rank two")
    shapes = np.asarray([m.shape for m in matrices], dtype=np.int64).reshape(-1, 2)
    values, _, *rest = store([m.ravel(order="F") for m in matrices], dtype)
    return (values, shapes, *rest)
"""

# Emitted when an operation reads matrices padded to one column count.
const _JAX_COMMON_COLUMNS = """
def _rk_common_columns(matrices, name, reason):
    widths = sorted({np.shape(m)[1] for m in matrices if np.ndim(m) == 2})
    if len(widths) > 1:
        raise ValueError(f"`{name}`: the matrices have {widths[0]} to {widths[-1]} columns, but this "
                         f"module needs the same column count in each. Reason: {reason}")
    return matrices
"""

const _JAX_PAD_ROWS = """
def _rk_pad_rows(rows, dtype, rank=1):
    # A ragged value as the functions take it: the padded array (each row
    # repeats its last entry; an empty row is zeros), the lengths, and the
    # positions of the valid entries in the flattened padded array, whose
    # length is the total. `dtype` is the element type the program declares,
    # so an empty row (`[]`) keeps an integer column integer.
    rows = [np.asarray(r, dtype=dtype) for r in rows]
    # One length per cell describes its first axis. Other axes retain a
    # common shape; independently ragged axes need separate extents.
    tail = rows[0].shape[1:] if rows else (1,) * (rank - 1)
    if any(r.ndim != rank or r.shape[1:] != tail for r in rows):
        raise ValueError("ragged cells need their declared rank and common trailing dimensions")
    lengths = np.asarray([r.shape[0] for r in rows], dtype=np.int64)
    width = max([1 if rank > 1 and not rows else 0] + [int(n) for n in lengths])
    padded = np.stack([np.pad(r, ((0, width - r.shape[0]),) + ((0, 0),) * (rank - 1),
                             mode="edge") if r.shape[0] > 0
                       else np.zeros((width,) + tail, dtype=dtype) for r in rows]) if rows \
        else np.zeros((0, width) + tail, dtype=dtype)
    flat = np.flatnonzero(np.arange(width)[None, :] < lengths[:, None])
    return padded, lengths, flat
"""

# Each valid row is padded once. Missing rows have length zero; the group
# count distinguishes them from rows that exist and contain no entries.
const _JAX_PAD_NESTED = """
def _rk_pad_nested(groups, dtype=None):
    groups = [[np.asarray(row, dtype=dtype) for row in group] for group in groups]
    rows = [row for group in groups for row in group]
    if any(row.ndim != 1 for row in rows):
        raise ValueError("nested ragged rows must be vectors")
    if dtype is None:
        kinds = [row.dtype for row in rows if row.size] or [row.dtype for row in rows]
        dtype = np.result_type(*kinds) if kinds else np.float64
    group_lengths = np.asarray([len(group) for group in groups], dtype=np.int64)
    count = max(1, max(map(len, groups), default=0))
    width = max(1, max(map(len, rows), default=0))
    values = np.zeros((len(groups), count, width), dtype=dtype)
    row_lengths = np.zeros((len(groups), count), dtype=np.int64)
    for g, group in enumerate(groups):
        for i, row in enumerate(group):
            n = len(row)
            row_lengths[g, i] = n
            if n:
                values[g, i, :n] = row
                values[g, i, n:] = row[-1]
        if group:
            values[g, len(group):] = values[g, len(group) - 1]
    return values, (group_lengths, row_lengths)
"""

# A vector of records with vector fields crosses as the tuple of its
# columns, each vector field's column padded as a ragged value is, and the
# tuple of those fields' lengths (`_jax_record_lengths`).
const _JAX_RECORD_COLUMNS_NP = """
def _rk_record_columns_np(value, dtypes, vectors, pack=None):
    # The columns of a vector of records, from its columns or its rows; a
    # vector field's column is padded (`_rk_pad_rows`) and has its lengths,
    # a number field's is an array and has none.
    n = len(dtypes)
    if isinstance(value, np.ndarray) and value.dtype == object:
        columns = [[r[k] for r in value.ravel(order="F")] for k in range(n)]
    elif isinstance(value, tuple) and len(value) == n:
        columns = [list(c) if v else c for c, v in zip(value, vectors)]
    elif isinstance(value, list) and all(isinstance(r, tuple) and len(r) == n for r in value):
        columns = [[r[k] for r in value] for k in range(n)]
    else:
        raise TypeError("a vector of %d-field records is the tuple of its columns or a list of "
                        "its rows, not %r" % (n, type(value).__name__))
    stored, lengths = [], []
    for column, dtype, vector in zip(columns, dtypes, vectors):
        if vector:
            if pack is None:
                rows, counts, _ = _rk_pad_rows(column, dtype, 1)
            else:
                rows, counts = pack(column, dtype, 1)
            stored.append(rows)
            lengths.append(counts)
        else:
            stored.append(np.asarray(column, dtype=dtype))
            lengths.append(None)
    return tuple(stored), tuple(lengths)
"""

# An array of numeric tuples or a vector of named numbers crosses to the
# functions as the tuple of its columns (`_jax_columns`), the device form.
# Host code keeps a vector of them as a list of row tuples, and a collected
# product as an object array of tuples.
const _JAX_COLUMNS_NP = """
def _rk_columns_np(value, dtypes):
    # An array of tuples as the functions take it: the tuple of its columns,
    # one NumPy array per field, from its columns or from a list of its rows.
    n = len(dtypes)
    if isinstance(value, np.ndarray) and value.dtype == object:
        return tuple(np.asarray([r[k] for r in value.ravel(order="F")], dtype=d)
                     .reshape(value.shape, order="F") for k, d in enumerate(dtypes))
    if isinstance(value, tuple) and len(value) == n and \\
            not any(isinstance(c, (tuple, list)) for c in value):
        return tuple(np.asarray(c, dtype=d) for c, d in zip(value, dtypes))
    if isinstance(value, list) and all(isinstance(r, tuple) and len(r) == n for r in value):
        return tuple(np.asarray([r[k] for r in value], dtype=d) for k, d in enumerate(dtypes))
    raise TypeError("an array of %d-tuples is the tuple of its columns or an array/list of its rows, not %r"
                    % (n, type(value).__name__))
"""
# A vector of records that hold records (`_jax_nested_records`), from the list of its rows.
const _JAX_NESTED_COLUMNS_NP = """
def _rk_nested_columns_np(rows, dtypes):
    # A vector of records that hold records as the functions take it: the tuple of its
    # fields, each one NumPy array, or such a tuple where the field is a record.
    if isinstance(dtypes, tuple):
        return tuple(_rk_nested_columns_np([r[k] for r in rows], d) for k, d in enumerate(dtypes))
    return np.asarray(rows, dtype=dtypes)
"""
# The dtypes of the numbers in a record `E`, nested as its fields are.
_jax_nested_dtypes(dtype, @nospecialize(E)) = _jax_is_tuple(E) ?
    "(" * join(_vector(F -> _jax_nested_dtypes(dtype, F)::String * ", ", String, fieldtypes(E))) * ")" : String(dtype(E))::String
# The NumPy dtype of a column: a number field's, or a vector field's entries.
_host_column_dtype(@nospecialize(F)) = _host_dtype(F isa Type && F <: AbstractArray ? eltype(F) : F)

# --- plate cells' data-only recipes -------------------------------------------------
#
# A top-level plate whose cell reads data (a bound input, or a value
# `prepare_data` computes) runs whole in the functions. A data-only recipe of
# its cell that the functions cannot compute (a `@traceable` helper that builds
# a list, sorts, or loops to a data length) is computed by `prepare_data`
# instead, as native preparation with bound data evaluates a cell's data-only
# recipes once per cell (`_partial_plate_recipe`, partial_evaluation.jl): a
# host loop over the cells calls a function of the data-only recipes it needs,
# and the plate reads each cell's value as an input of its own. The values of
# every cell are a list, so a vector per cell is a ragged input (padded, with
# its lengths). A recipe the functions can compute stays in the cell, where a
# length read from a padded row keeps the static limit the row gives it.
#
# Only a top-level plate's own cell recipes are split, not those of a plate
# nested in the cell, a scan step or a branch arm.

# The cell recipes of a plate that `prepare_data` computes: `plan` (HAVE the
# plate's data inputs it reads, in order; WANT the values the rest of the
# cell reads), each input passed whole (`Ref`) or iterated, whether it runs
# per cell or once, the output positions that stay shared, the plate recipe's
# id, and the ids of the cell recipes split off (`targets`).
struct _JaxCellPrefix
    plan::Plan
    atomic::Vector{Bool}
    percell::Bool
    shared_outputs::Vector{Int}
    plate::Int
    targets::Vector{Int}
    _JaxCellPrefix(plan, atomic, percell, shared_outputs, plate, targets) =
        new(_field(Plan, plan), _field(Vector{Bool}, atomic), _field(Bool, percell),
            _field(Vector{Int}, shared_outputs), _field(Int, plate), _field(Vector{Int}, targets))
end

# The id of the `prepare_data` recipe of plate `plate`'s cell values: apart
# from every graph recipe's id.
const _JAX_CELL_PREFIX_BASE = -(Int(1) << 40)
_jax_cell_prefix_id(plate::Int) = _JAX_CELL_PREFIX_BASE - plate

# A data-only recipe of a plate's cell that the functions cannot compute
# (`plate` and `recipe` are recipe ids): the module is emitted again with
# `prepare_data` computing it.
struct _CellHostNeeded <: Exception
    plate::Int
    recipe::Int
    error::JAXEmissionError
end
# Cell recipes split off to `prepare_data` (`recipes`) whose computation
# there has no host translation (`error`): they stay in the cell.
struct _HostUnsupportedCell <: Exception
    plate::Int
    recipes::Vector{Int}
    error::JAXEmissionError
end

# A plate cell and a differentiated kernel choose different recipes to run
# in prepare_data. Both need the same cut through the chosen recipes: the
# inputs of the host computation, and the original inputs and computed values
# the remaining call reads, including those read only by its checks.
function _jax_split_body(body::Plan, bound, pre, targets)
    cg = body.graph
    isempty(targets) && return nothing
    target_ids = Set{Int}(x.id for x in targets)
    # The targets and the data-only recipes they read, transitively.
    selected = copy(target_ids)
    needed = Set{ValueId}(canon_id(cg, v.id) for x in targets for v in x.inputs)
    for x in Iterators.reverse(pre)
        x.id in selected && continue
        _any_of(o -> canon_id(cg, o.id) in needed, x.outputs) || continue
        push!(selected, x.id)
        _each(v -> push!(needed, canon_id(cg, v.id)), x.inputs)
    end
    computed = Recipe[x for x in pre if x.id in selected]
    # A size used only by a check may itself need recipes on either side.
    # A check of a bound input that needs a live argument is still owed even
    # when only the host recipes read that input.
    read = Set{ValueId}(canon_id(cg, v.id) for v in _partial_constants(body, bound, computed))
    known = union!(copy(bound), (canon_id(cg, o.id) for x in computed for o in x.outputs))
    body = _owe_checks(body, bound, known)
    need = Set{ValueId}(canon_id(cg, v.id) for v in _wanted_and_checked(body))
    rest = Recipe[]
    for x in Iterators.reverse(body.recipes)
        x.id in target_ids && continue
        _any_of(o -> canon_id(cg, o.id) in need, x.outputs) || continue
        push!(rest, x)
        _each(v -> push!(need, canon_id(cg, v.id)), x.inputs)
    end
    reverse!(rest)
    # Ask the same question about original inputs and target outputs. Only
    # the latter become new arguments, in the order of their first use.
    produced = Set{ValueId}(canon_id(cg, o.id) for x in targets for o in x.outputs)
    available = union!(copy(produced), (canon_id(cg, v.id) for v in body.have))
    boundary = _partial_constants(body, available, rest)
    frontier = Value[v for v in boundary if canon_id(cg, v.id) in produced]
    isempty(frontier) && return nothing
    needed_inputs = Set{ValueId}(canon_id(cg, v.id) for v in boundary)
    (; body, computed, read, rest, needed_inputs, frontier)
end

# Plate recipe `r` split so that `prepare_data` computes the cell recipes
# `hoisted` (ids in the cell's graph): `(; prefix, plate)`, the `prepare_data`
# recipe of their values and the plate reading them as inputs, or `nothing`
# when none of them reads only the plate's data inputs (those whose canonical
# id in `g` is in `dependent`).
function _jax_cell_split(g::Graph, r::Recipe, dependent::Set{ValueId}, hoisted::Set{Int}, mapped;
                         compact::Bool = false, complete_domain::Bool = false)
    op = r.op
    body = _jax_body(op)
    atomic_inputs = typeof(op).parameters[2]
    length(body.have) == length(r.inputs) || return nothing
    cg = body.graph
    data = Bool[canon_id(g, v.id) in dependent for v in r.inputs]
    bound = Set{ValueId}(canon_id(cg, body.have[i].id) for i in eachindex(data) if data[i])
    pre, _, _ = _partial_split(body, bound)
    targets = Recipe[x for x in pre if x.id in hoisted]
    split = _jax_split_body(body, bound, pre, targets)
    split === nothing && return nothing
    (; body, computed, read, rest, needed_inputs, frontier) = split
    # The plate's data inputs those recipes read: they run per cell when one
    # of them is iterated, else once, their values passed to every cell whole.
    # An otherwise unused bound axis can broadcast a singleton or make the
    # whole plate empty. Include it when preparation owns the complete domain.
    inputs = Int[i for i in eachindex(data) if data[i] && canon_id(cg, body.have[i].id) in read]
    percell = _any_of(i -> mapped[i], inputs)
    if complete_domain && percell
        inputs = Int[i for i in eachindex(data) if data[i] &&
                     (canon_id(cg, body.have[i].id) in read || mapped[i])]
    end
    # An invariant prefix still belongs to the plate. The remaining mapped
    # operands establish whether any cell visits it, without adding a batch
    # dimension to the value supplied to those cells.
    domain = complete_domain && !percell ? Int[i for i in eachindex(data) if data[i] && mapped[i]] : Int[]
    atomic = Bool[i in atomic_inputs for i in inputs]
    plan = _partial_subplan(body, Value[body.have[i] for i in inputs], frontier, computed)
    # Some results of a mapped prefix can still be functions of shared
    # inputs alone. The residual cell must receive those at their own rank.
    shared_outputs = if percell
        shared_inputs = Set{ValueId}(canon_id(cg, body.have[i].id) for i in inputs
                                     if !mapped[i])
        effects = Set{Int}(x.id for x in computed if x.effectful)
        _, _, invariant = _partial_split(plan, shared_inputs, effects)
        findall(v -> canon_id(cg, v.id) in invariant, frontier)
    else
        collect(eachindex(frontier))
    end
    values = Value[Value(v.name, Any) for v in frontier]
    prefix = Recipe(_jax_cell_prefix_id(r.id), _tuple(r.inputs[i] for i in (inputs..., domain...)),
                    Tuple(values),
                    _JaxCellPrefix(plan, atomic, percell, shared_outputs, r.id,
                                   Int[x.id for x in targets]),
                    0.0, nothing, false)
    # A cached per-cell result has the same axis as each iterated host
    # operand used to build it. Keep unused axes not represented by that
    # result, so the residual still checks their shape.
    has_mapped_output = length(shared_outputs) < length(frontier)
    kept = Int[i for i in eachindex(r.inputs) if !compact ||
               canon_id(cg, body.have[i].id) in needed_inputs ||
               !(i in atomic_inputs || has_mapped_output && i in inputs)]
    cell = _partial_subplan(body, Value[body.have[kept]; frontier], body.want, rest)
    kernel = (; plan = cell, host_domain = complete_domain)
    shared = Tuple(k for (k, i) in enumerate(kept) if i in atomic_inputs)
    added = Tuple(length(kept) .+ shared_outputs)
    plate = Recipe(r.id, (_tuple(r.inputs[i] for i in kept)..., values...), r.outputs,
                   _authored_plate_op(kernel, (shared..., added...), getfield(op, :axis_checks)),
                   r.cost, r.cse_key, r.effectful, r.source)
    (; prefix, plate)
end

const _JAX_PLATE_ROWS = raw"""
def _rk_plate_rows(*sources):
    sizes = [len(source) for source in sources]
    n, = np.broadcast_shapes(*[(size,) for size in sizes])
    return (tuple(source[0 if size == 1 else i] for source, size in zip(sources, sizes))
            for i in range(n))
"""

# The residual never reads a shared operand when the plate is empty, but its
# prepared representation still has the same rank and field structure.
function _jax_unvisited_shared(ctx, @nospecialize(T))
    T <: Number && return "np.zeros((), dtype=" * _host_dtype(T) * ")"
    T === Nothing && return "None"
    if _stored_array(T)
        shape = "(" * "0, "^ndims(T) * ")"
        return "np.empty(" * shape * ", dtype=" * _host_dtype(eltype(T)) * ")"
    end
    if _jax_is_tuple(T)
        parts = String[_jax_unvisited_shared(ctx, fieldtype(T, i)) for i in 1:(fieldcount(T)::Int)]
        return "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
    end
    _jax_error("a shared cell value of type ", T, " on an empty plate", _jax_where(ctx))
end

# A plate cell's data-only recipes in `prepare_data`: a function of them,
# called on each cell's data (or once, when they read no iterated input).
# Only results that vary by cell acquire a leading plate axis.
function _jax_recipe(ctx::_JaxContext, p::Plan, recipe::Recipe, op::_JaxCellPrefix, inputs)
    ctx.host === nothing && _jax_error("a plate cell's data-only recipes outside `prepare_data`",
                                       _jax_where(ctx))
    domain = inputs[length(op.plan.have) + 1:end]
    inputs = inputs[1:length(op.plan.have)]
    inputs = [!op.atomic[i] && _jax_numeric_tuple(v.T) ?
              _PyVal("np.stack(" * v.code * ")", Vector{eltype(v.T)}, true) : v
              for (i, v) in enumerate(inputs)]
    mapped = Bool[op.percell && !op.atomic[i] && _jax_is_array(v.T)
                  for (i, v) in enumerate(inputs)]
    op.percell && !any(mapped) && _jax_error("a plate cell's data-only recipes that read ",
        "no array of its cells", _jax_where(ctx))
    ranks = _unique(_jax_rank(inputs[i].T) for i in eachindex(inputs) if mapped[i])
    isempty(ranks) || ranks == [1] || _jax_error("a plate over arrays of rank ",
        join(ranks, ", "), " whose cell's data-only recipes have no host translation",
        _jax_where(ctx))
    types = Any[mapped[i] ? eltype(v.T) : _jax_unref(v.T) for (i, v) in enumerate(inputs)]
    cell, wants, _ = _jax_plan_function!(ctx, :cell_data, op.plan, types)
    targets = String[]
    args = String[]
    for (i, v) in enumerate(inputs)
        if mapped[i]
            t = _jax_fresh(ctx, :element)
            push!(targets, t); push!(args, t)
        else
            push!(args, v.code)
        end
    end
    call = cell * "(" * join(args, ", ") * ")"
    n = length(wants)
    if !op.percell
        if !isempty(domain)
            shapes = [_jax_rank(v.T) == 1 ? "(len(" * v.code * "),)" : "np.shape(" * v.code * ")"
                      for v in domain]
            empty = [_jax_unvisited_shared(ctx, _jax_typeof(w)) for w in wants]
            fallback = n == 1 ? only(empty) : "(" * join(empty, ", ") * ")"
            call = "(" * call * " if 0 not in np.broadcast_shapes(" * join(shapes, ", ") *
                   ") else " * fallback * ")"
        end
        n == 1 && return [_PyVal(call, _jax_typeof(only(wants)), true)]
        shared = _jax_bind!(ctx, :cell_data, _PyVal(call, Any, true))
        return [_PyVal(shared.code * "[" * string(j - 1) * "]", _jax_typeof(wants[j]), true)
                for j in 1:n]
    end
    sources = String[inputs[i].code::String for i in eachindex(inputs) if mapped[i]]
    iterable = if length(sources) == 1
        only(sources)
    else
        zipper = _jax_helper!(ctx, "_rk_plate_rows", _JAX_PLATE_ROWS)
        zipper * "(" * join(sources, ", ") * ")"
    end
    each = "[" * call * " for " * join(targets, ", ") * " in " * iterable * "]"
    n == 1 && isempty(op.shared_outputs) && return [_host_collected(each, _jax_typeof(only(wants)))]
    rows = _jax_bind!(ctx, :cell_data, _PyVal(each, Any, true))
    row = _jax_fresh(ctx, :row)
    map(eachindex(wants)) do j
        T = _jax_typeof(wants[j])
        field = n == 1 ? "" : "[" * string(j - 1) * "]"
        if j in op.shared_outputs
            # A name of its own: `empty` is one of the function around this closure.
            unvisited = _jax_unvisited_shared(ctx, T)::String
            _PyVal("(" * rows.code * "[0]" * field * " if " * rows.code * " else " * unvisited * ")", T, true)
        else
            _host_collected("[" * row * field * " for " * row * " in " * rows.code * "]", T)
        end
    end
end

# The cell recipes split off by `op` that its host translation's error `e`
# leaves to the functions: those reading the cell recipe that raised it,
# transitively, or all of them when it was raised outside the cell's recipes.
function _jax_cell_refused(mod::_JaxModule, op::_JaxCellPrefix, e::JAXEmissionError)
    path = get(mod.failure_paths, e, Tuple{Plan,Recipe}[])::Vector{Tuple{Plan,Recipe}}
    at = findfirst(step -> first(step) === op.plan, path)
    at === nothing && return copy(op.targets)
    g = op.plan.graph
    failed = Set{ValueId}(canon_id(g, o.id) for o in last(path[at]).outputs)
    refused = Set{Int}((last(path[at]).id,))
    for x in op.plan.recipes
        any(v -> canon_id(g, v.id) in failed, x.inputs) || continue
        push!(refused, x.id)
        _each(o -> push!(failed, canon_id(g, o.id)), x.outputs)
    end
    targets = Int[t for t in op.targets if t in refused]
    isempty(targets) ? copy(op.targets) : targets
end

# Remember data-only cell recipes even when their device translation works:
# a later loop may need their integer result as a prepared static bound.
function _jax_cell_data!(mod::_JaxModule, split, rp::Plan)
    prepared = Set{ValueId}(canon_id(rp.graph, v.id) for v in split.constants)
    for plate in rp.recipes
        # A partitioned plate's cell reads the original plate's inputs, gathered.
        inputs = plate.op isa _JaxLanePlate ? plate.op.recipe.inputs : plate.inputs
        op = plate.op isa _JaxLanePlate ? plate.op.plate : plate.op
        op isa _AuthoredPlateOp || continue
        cell = _jax_body(op)
        length(cell.have) == length(inputs) || continue
        bound = Set{ValueId}(canon_id(cell.graph, cell.have[i].id) for i in eachindex(inputs)
                             if canon_id(rp.graph, inputs[i].id) in prepared)
        pre, _, _ = _partial_split(cell, bound)
        union!(mod.cell_data, ((plate.id, r.id) for r in pre))
    end
end

# The error `e` of a module function `rp` (the residual plan of `split`)
# raised by a data-only recipe of a top-level plate's cell, or by a
# gathered row sum needing its data-only matrix prepared: a
# `_CellHostNeeded` for it, or, when `prepare_data` has no host translation
# of it either, the error naming both reasons. `nothing` for any other.
function _jax_cell_failure(mod::_JaxModule, split, rp::Plan, e::JAXEmissionError)
    path = get(mod.failure_paths, e, nothing)::Union{Nothing,Vector{Tuple{Plan,Recipe}}}
    (path === nothing || length(path) < 2) && return nothing
    (outer, plate), (emitted, recipe) = path[1], path[2]
    # Shared entries emit a union plan of the same graph. Its selected
    # recipe still identifies this residual plan's plate exactly.
    same_plan = outer === rp || (outer.graph === rp.graph &&
                                any(r -> r.id == plate.id, rp.recipes))
    # A partitioned plate (`jax_lanes.jl`) emits its original cell per pattern.
    plate_op = plate.op isa _JaxLanePlate ? plate.op.plate : plate.op
    same_plan && plate_op isa _AuthoredPlateOp || return nothing
    # Fusing a gathered row sum can give the emitted cell a new plan. It
    # keeps the graph and recipe ids. Check the id and its data dependencies
    # in the plan that _jax_cell_split will actually split.
    cell = _jax_body(plate_op)
    emitted.graph === cell.graph || return nothing
    plate.op isa _JaxLanePlate && (plate = plate.op.recipe)
    length(cell.have) == length(plate.inputs) || return nothing
    g = rp.graph
    prepared = Set{ValueId}(canon_id(g, v.id) for v in split.constants)
    cg = cell.graph
    bound = Set{ValueId}(canon_id(cg, cell.have[i].id) for i in eachindex(plate.inputs)
                         if canon_id(g, plate.inputs[i].id) in prepared)
    pre, _, _ = _partial_split(cell, bound)
    if !any(x -> x.id == recipe.id, pre)
        # A gathered row sum can mix a parameter table with a data matrix
        # padded along its columns. The product then needs both that width
        # and the index vector's row count. Prepare the matrix at its actual
        # shape so the gather and reduction can share the row axis.
        recipe.op isa _GatheredRowSum || return nothing
        matrix = get(cell.producer, canon_id(cg, first(recipe.inputs).id), nothing)
        matrix in pre || return nothing
        haskey(mod.cell_reasons, (plate.id, matrix.id)) && return nothing
        return _CellHostNeeded(plate.id, matrix.id, e)
    end
    reason = get(mod.cell_reasons, (plate.id, recipe.id), nothing)
    reason === nothing && return _CellHostNeeded(plate.id, recipe.id, e)
    JAXEmissionError(rstrip(e.message, '.') * ". The recipe reads data alone, and " *
                     "`prepare_data` does not compute it on the host either: " * reason.message)
end

# A recipe that reads no HAVE values normally stays in the JAX functions.
# If its device translation fails, the existing preparation boundary can
# compute it instead, including when prepare_data has no arguments.
struct _ConstantHostNeeded <: Exception
    recipe::Int
    error::JAXEmissionError
end

# `functions` is the graph of the module's functions, a copy of the plans' with the same ids.
function _jax_constant_failure(mod::_JaxModule, plans, excluded, e::JAXEmissionError, functions::Graph)
    path = get(mod.failure_paths, e, nothing)::Union{Nothing,Vector{Tuple{Plan,Recipe}}}
    (path === nothing || isempty(path)) && return nothing
    outer, recipe = first(path)
    for (_, (p, _)) in plans
        outer.graph === functions && _any_of(r -> r.id == recipe.id, p.recipes) || continue
        prefix, _, _ = _partial_split(p, Set{ValueId}(), excluded)
        _any_of(r -> r.id == recipe.id, prefix) && return _ConstantHostNeeded(recipe.id, e)
    end
    nothing
end

# ---------------------------------------------------------------------------
# The data-only parts of a statement.
#
# `sum(y .* eta .- exp.(eta) .- loggamma.(y .+ 1))` reads a parameter, so the statement
# stays in the functions, but `loggamma.(y .+ 1)` is the same at every call. It becomes a
# statement of its own, which `prepare_data` runs. `_kernel_split_nodes` finds the parts, as
# for native binding. A part of a lazy branch, which only some calls run, is none. Neither
# is arithmetic on data, a lookup or a new array (`_jax_part_works`): reading its values
# costs the functions as much as computing them. A whole number stays, since the functions
# may need it as a static size.

# The id of part `i` of statement `r`: the same in every attempt to emit the module, and
# apart from every graph recipe's id and the prefixes above.
const _JAX_PART_BASE = -(Int(1) << 43)
_jax_part_id(statement::Int, i::Int) = _JAX_PART_BASE - (statement << 8) - i
const _JAX_ARRAY_CALLS = Set{Symbol}((:ones, :zeros, :fill, :similar, :collect, :range, :size, :length, :axes,
    :eachindex, :firstindex, :lastindex, :getindex, :get, :view, :reshape, :vec, :Ref, :tuple, :transpose,
    :adjoint, :permutedims, :vcat, :hcat, :cat, :repeat, :copy, :identity, :first, :last, :convert, :float,
    :Float64, :Float32, :Int, :Int64, :Int32, :Bool, :Vector, :Matrix, :Array, :eltype, :materialize, :broadcasted))
function _jax_part_works(ex)
    ex isa Expr || return false
    ex.head in (:quote, :inert) && return false
    if ex.head === :call && !isempty(ex.args) || ex.head === :. && Meta.isexpr(get(ex.args, 2, nothing), :tuple)
        callee = first(ex.args)
        name = _kernel_split_callee_name(Meta.isexpr(callee, :curly) ? callee.args[1] : callee)
        name === nothing && return true
        base = Symbol(lstrip(String(name), '.'))
        base in _JAX_ARRAY_CALLS || _symbol_in(base, _KERNEL_SPLIT_CHEAP) ||
            base === :^ && length(ex.args) == 3 && ex.args[3] isa Integer || return true
    end
    any(_jax_part_works, ex.args)
end
_jax_prepared_part(T) = T isa Type && isconcretetype(T) &&
    (T <: AbstractFloat || T <: Array{<:AbstractFloat} && ndims(T) <= 2)

# `(; parts, rest)`: the recipes of the data-only parts of `r` and the statement reading
# their values, which are new values of `g`, or `nothing`. `owned` holds the values of data
# alone, `typeof_value` gives a value's type, and a part in `excluded` stays where it is.
# A part is named after the statement, or after `label` where that has no authored name.
function _jax_split_statement(g::Graph, r::Recipe, owned::Set{ValueId}, excluded::Set{Int}, typeof_value, label)
    (r.effectful || !(0 <= r.id < Int(1) << 32) ||
     all(v -> canon_id(g, v.id) in owned, r.inputs)) && return nothing
    found = _partial_split_parts(r)
    found === nothing && return nothing
    native, nodes = found.native, found.split.nodes
    record = getfield(native, :root)
    length(nodes) < 256 && record isa _KernelSource && _source_native(record) === nothing &&
        isempty(_source_captures(record)) || return nothing
    data = Bool[!isempty(node.own) && all(p -> canon_id(g, r.inputs[p].id) in owned, node.own)
                for node in nodes]
    for (i, node) in enumerate(nodes)
        data[i] && _each(k -> data[k] = false, node.kids)   # part of a larger one
    end
    any(data) || return nothing
    token, mod = kernel_sourceop_token(r.op), _kernel_endpoint_source_module(r.op)
    spelled = Emission.all_symbols!(Set{Symbol}(), r.source)
    union!(spelled, (v.name for v in values(g.values)))
    name = first(r.outputs).name
    label !== nothing && (name === _KERNEL_PLATE_VALUE_PORT || occursin('#', String(name))) || (label = name)
    parts, names, taken = Recipe[], Symbol[], IdDict{Any,Any}()
    for (i, node) in enumerate(nodes)
        id = _jax_part_id(r.id, i)
        data[i] && !(id in excluded) && _jax_part_works(node.expr) || continue
        op = _KernelSourceOp(Val(Symbol(token, :_data, i)), Val(:fused), getfield(native, :wholes)[i],
                             nothing, nothing, mod)
        T = _partial_prefix_type(op, Any[typeof_value(r.inputs[p]) for p in node.own])
        _jax_prepared_part(T) || continue
        name = Symbol(label, :_data, length(names) + 1)
        while name in spelled
            name = Symbol(name, :_)
        end
        push!(names, name)
        taken[node.expr] = name
        push!(parts, Recipe(id, Tuple(r.inputs[p] for p in node.own), (value!(g, name, T),), op,
                            r.cost, nothing, false, node.expr))
    end
    isempty(parts) && return nothing
    body = _kernel_split_replace(r.source, taken)
    ports = collect(Symbol, first(_kernel_split_spec(native)))::Vector{Symbol}
    reads = _symbol_set(_kernel_free_ports(body, Set(ports)))
    direct = Int[i for i in eachindex(ports) if ports[i] in reads]
    op = _partial_source_op(token, :_rest, [ports[direct]; names], body, mod; form = kernel_sourceop_form(r.op))
    op === nothing && return nothing
    rest = Recipe(r.id, (_slice(r.inputs, direct)..., (only(x.outputs) for x in parts)...), r.outputs, op,
                  r.cost, nothing, false, body)
    (; parts, rest)
end

# `p` with the data-only parts of its statements as statements of their own, or `p` itself.
# `split` holds the statements split for another function of the module, by recipe id.
function _jax_split_statements(p::Plan, owned::Set{ValueId}, excluded::Set{Int}, types, split; label = nothing)
    g = p.graph
    owned = last(_partial_split(p, owned, excluded))
    context = _bound_shape_context(p, types)
    typeof_value(v) = _bound_shape_type(context, v)
    recipes = Recipe[]
    for r in p.recipes
        s = r.op isa _KernelSourceOp && !(r.id in excluded) ?
            get!(() -> _jax_split_statement(g, r, owned, excluded, typeof_value, label), split, r.id) : nothing
        s === nothing ? push!(recipes, r) : append!(recipes, s.parts, (s.rest,))
    end
    length(recipes) == length(p.recipes) ? p : _partial_subplan(p, p.have, p.want, recipes)
end
_jax_on_graph(p::Plan, g::Graph) =
    Plan(g, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)

"""
    _jax_prepare_split(plans, data_ports) -> (; prefix, constants, residual)

The data-only part common to the module's plans (`plans`, function name =>
(plan, WANT)) over the HAVE ports named `data_ports`: the recipes that read
data alone (in an order that computes each after its inputs), the boundary
values the functions read from them, and each function's residual plan over
its remaining ports followed by those values. `checks` are the input checks
(`input_check!`) that `prepare_data` runs: it has all their arguments. A
function runs its others, so their arguments are boundary values too. A check
in `unhosted` (its position in the graph's checks) has no host translation and
stays with the functions.
"""
function _jax_prepare_split(plans, data_ports, excluded::Set{Int} = Set{Int}(); have_types, keep = Symbol[],
                            cells = Dict{Int,Set{Int}}(), host_constants = Set{Int}(),
                            layout = :default, cell_reasons = Dict{Tuple{Int,Int},JAXEmissionError}(),
                            helper_names = _AnyTable(), unhosted = Set{Int}())
    g = _emission_graph_copy(first(plans).second[1].graph)
    split = Dict{Int,Any}()
    plans = _JaxPlanEntry[_jax_plan_entry(fname, _jax_split_statements(_jax_on_graph(p, g),
                           Set{ValueId}(canon_id(g, v.id) for v in p.have if _symbol_in(v.name, data_ports)), excluded,
                           Dict(canon_id(g, v.id) => have_types[v.name] for v in p.have), split), w)
             for (fname, (p, w)) in plans]
    p1 = first(plans).second[1]
    prefix = Recipe[]
    seen_recipes = Set{Int}()
    constants = Value[]
    seen_values = Set{ValueId}()
    boundaries = Tuple{Symbol,Plan,Any,Any,Vector{InputCheck}}[]
    hosted_checks = InputCheck[]
    # Where a check stands in the graph: the order in which they run.
    place(c) = something(findfirst(==(c), g.checks), typemax(Int))
    # The plates whose cells `prepare_data` computes in part (`cells`), split
    # once for every function that has them.
    rewrites = Dict{Int,Any}()
    lane_rewrites = Dict{Int,Any}()
    ad_rewrites = Dict{Int,Any}()
    hosted = Dict{ValueId,Value}()
    for (fname, (p, w)) in plans
        bound = Value[v for v in p.have if _symbol_in(v.name, data_ports)]
        ids = Set{ValueId}(canon_id(g, v.id) for v in bound)
        # A gather on bound arrays can still be invalid at an unselected
        # position. Keep the row reads with the cell that requests them.
        omit = excluded
        if _has_plate_cells(p)
            p = _cell_row_plan(_jax_error, p, Any[have_types[v.name] for v in p.have])
            omit = union!(copy(excluded), (r.id for r in p.recipes
                                           if r.op isa Union{_CellProducer,_CellSelection,_CellSum,_PartitionOps}))
        end
        pre, residual, known = _partial_split(p, ids, omit)
        # As natively: a check of data runs with the data if its other arguments
        # are known there, else at each call (`_owe_checks`).
        given, called = InputCheck[], InputCheck[]
        for c in p.checks
            _authored_check(c.f) && continue
            here = canon_id(g, c.input) in known && _check_given(g, c, known) && !(place(c) in unhosted)
            push!(here ? given : called, c)
        end
        union!(hosted_checks, given)
        # The values `keep` names (no `w`) have no function that could run a check.
        if w === nothing
            for c in called
                any(entry -> c in last(entry), boundaries) || _jax_error("the input check `", c.f, "` of `",
                    g.values[c.input].name, "` has no host translation, and there is no function that reads ",
                    "the input and could run it: `keep` returns values computed from it")
            end
            empty!(called)
        end
        # A recipe of the prefix that reads no data (a literal, a prior's
        # scale) stays in the functions too, where JAX folds it, unless the
        # device translation needs the host. Such constants and their
        # downstream data-only work cross the same preparation boundary.
        dependent = copy(ids)
        independent = Recipe[]
        for r in pre
            if r.id in host_constants || any(v -> canon_id(g, v.id) in dependent, r.inputs)
                _each(o -> push!(dependent, canon_id(g, o.id)), r.outputs)
            else
                push!(independent, r)
            end
        end
        # Of those, the ones the functions read.
        needed = Set{ValueId}(canon_id(g, v.id) for v in p.want)
        for r in residual, v in r.inputs
            push!(needed, canon_id(g, v.id))
        end
        for c in called, a in c.args
            a isa Value && push!(needed, canon_id(g, a.id))
        end
        kept = Recipe[]
        for r in Iterators.reverse(independent)
            any(o -> canon_id(g, o.id) in needed, r.outputs) || continue
            push!(kept, r)
            _each(v -> push!(needed, canon_id(g, v.id)), r.inputs)
        end
        residual = [reverse!(kept); residual]
        # A derivative kernel's call whose constant arguments read data:
        # `prepare_data` computes the sub-kernel's recipes that read them
        # alone, and the call differentiates the rest (`_jax_ad_split`,
        # jax_value_and_gradient.jl). Without a host translation of those
        # recipes the call stays whole.
        for (k, r) in enumerate(residual)
            r.op isa ADDerivativeKernel || continue
            _jax_ad_prefix_id(r.id) in excluded && continue
            rewrite = get!(() -> _jax_ad_split(g, r, dependent, helper_names), ad_rewrites, r.id)
            rewrite === nothing && continue
            pre = [pre; rewrite.prefix]
            residual[k] = rewrite.call
            for v in rewrite.prefix.outputs
                push!(dependent, canon_id(g, v.id))
                hosted[v.id] = v
            end
        end
        # Generated models can declare a port as Any and supply its concrete
        # type at the emission boundary. Follow bound producers as well: a
        # plate can capture an index table computed from another data port.
        outer = nothing
        # A plate whose cell has data-only recipes the functions cannot
        # compute: `prepare_data` computes them for every cell (a recipe after
        # the producers of the plate's data inputs, which `pre` holds), and the
        # plate reads their values as inputs.
        for (k, r) in enumerate(residual)
            r.op isa _AuthoredPlateOp || continue
            _jax_cell_prefix_id(r.id) in excluded && continue
            atomic = typeof(r.op).parameters[2]
            if outer === nothing
                port_types = Dict(canon_id(g, v.id) => have_types[v.name] for v in p.have)
                outer = _bound_shape_context(p, port_types)
            end
            input_types = _vector(Any, r.inputs) do input
                cid = canon_id(g, input.id)
                T = get(outer.types, cid) do
                    cid in dependent ? _bound_shape_type(outer, input) : valtype(input)
                end
                T === Union{} ? Any : T
            end
            mapped = Bool[!(i in atomic) && !(input_types[i] <: Number) for i in eachindex(r.inputs)]
            complete_domain = all(i -> !mapped[i] || canon_id(g, r.inputs[i].id) in dependent,
                                         eachindex(r.inputs))
            if complete_domain
                # Follow the data-dependent cut inside the cell as well. A
                # shared structural constant belongs to the compiled program.
                body = _jax_body(r.op)
                bound = Set{ValueId}(canon_id(body.graph, port.id)
                    for (port, input) in _zip(body.have, r.inputs)
                    if canon_id(g, input.id) in dependent)
                refused = Set{Int}(id for ((plate, id), _) in cell_reasons if plate == r.id)
                types = Dict{ValueId,Any}()
                for (port, T, iterated) in _zip(body.have, input_types, mapped)
                    types[canon_id(body.graph, port.id)] = iterated ? eltype(T) : _jax_unref(T)
                end
                if layout !== :chains && isempty(body.checks)
                    whole = _jax_on_graph(body, _emission_graph_copy(body.graph))
                    parted = _jax_split_statements(whole, bound, refused, types, Dict{Int,Any}();
                                                   label = first(r.outputs).name)
                    if parted !== whole
                        body = parted
                        r = Recipe(r.id, r.inputs, r.outputs,
                                   _authored_plate_op((; plan = body), atomic, getfield(r.op, :axis_checks)),
                                   r.cost, r.cse_key, r.effectful, r.source)
                    end
                end
                pre_cell, _, _ = _partial_split(body, bound, refused)
                for producer in pre_cell
                    ins = [canon_id(body.graph, v.id) for v in producer.inputs]
                    outs = [canon_id(body.graph, v.id) for v in producer.outputs]
                    chain = layout === :chains
                    T = chain || length(outs) != 1 ? Any :
                        _partial_prefix_type(producer.op, Any[get(types, id, Any) for id in ins])
                    length(outs) == 1 && (types[only(outs)] = T)
                    any(in(bound), ins) || continue
                    # A range is not a table: built from its ends, such as a
                    # scan's `2:H` of a prepared `StaticInt`, it stays in the
                    # cell rather than crossing as a prepared copy (0.1.165).
                    if chain || (T !== Union{} && T <: AbstractVector{<:Integer} &&
                                 !(T <: AbstractRange)) ||
                       (T !== Union{} && T <: AbstractFloat && _has_source(producer) &&
                        _jax_part_works(producer.source))
                        push!(get!(Set{Int}, cells, r.id), producer.id)
                    end
                    union!(bound, outs)
                end
            end
            haskey(cells, r.id) || continue
            rewrite = get!(() -> _jax_cell_split(g, r, dependent, cells[r.id], mapped; compact = complete_domain || layout === :chains, complete_domain), rewrites, r.id)
            rewrite === nothing && continue
            pre = [pre; rewrite.prefix]
            residual[k] = rewrite.plate
            for v in rewrite.prefix.outputs
                push!(dependent, canon_id(g, v.id))
                hosted[v.id] = v
            end
        end
        # A plate whose cell branches on data alone: `prepare_data` computes
        # which cells take which arms, and the functions run each pattern's
        # plate over its cells (`jax_lanes.jl`). Without a host translation
        # of the conditions the plate stays whole.
        for (k, r) in enumerate(residual)
            layout === :chains && break  # A serial cell keeps its own lazy branches.
            r.op isa _AuthoredPlateOp || continue
            _jax_lane_prefix_id(r.id) in excluded && continue
            rewrite = get!(() -> _jax_lane_partition(g, r, dependent), lane_rewrites, r.id)
            rewrite === nothing && continue
            pre = [pre; rewrite.prefix]
            residual[k] = rewrite.plate
            for v in rewrite.prefix.outputs
                push!(dependent, canon_id(g, v.id))
                hosted[v.id] = v
            end
        end
        for r in pre
            r.id in seen_recipes && continue
            push!(seen_recipes, r.id)
            push!(prefix, r)
        end
        # Lane, cell and derivative rewrites add values outside the graph.
        # Resolve them here so the same walk still sees input-check arguments.
        reading = isempty(given) && isempty(called) ? p : _with_checks(p,
            InputCheck[(InputCheck(c.input, c.f, c.args, true, c.called) for c in called)...,
                       (c for c in p.checks if _authored_check(c.f))...])
        boundary = _partial_constants(reading, dependent, residual) do values, cid
            get(() -> values[cid], hosted, cid)
        end
        for v in boundary
            cid = canon_id(g, v.id)
            cid in seen_values && continue
            push!(seen_values, cid)
            push!(constants, v)
        end
        w === nothing || push!(boundaries, (fname, p, w, residual, [given; called]))
    end
    # The data values `keep` names are boundary values too, which
    # `prepare_data` returns although no function reads them (the layout's
    # data-derived positions, read by the caller).
    for name in keep
        cid = canon_id(g, _jax_keep_value(g, name).id)
        found = [o for r in prefix if !(r.op isa _JaxCellPrefix) for o in r.outputs
                 if canon_id(g, o.id) == cid]
        isempty(found) && append!(found, (v for v in p1.have
            if canon_id(g, v.id) == cid && _symbol_in(v.name, data_ports)))
        v = isempty(found) ? nothing : first(found)
        # The caller refuses it, unless a definition gives a value it reads
        # (`_jax_module_source`).
        v === nothing && throw(_KeepUnavailable(name))
        cid in seen_values && continue
        push!(seen_values, cid)
        push!(constants, v)
    end
    # Only the recipes the boundary values and its checks need run in `prepare_data`.
    needed = Set{ValueId}(canon_id(g, v.id) for v in constants)
    for c in hosted_checks, a in c.args
        a isa Value && push!(needed, canon_id(g, a.id))
    end
    kept = Recipe[]
    for r in Iterators.reverse(prefix)
        any(o -> canon_id(g, o.id) in needed, r.outputs) || continue
        push!(kept, r)
        _each(v -> push!(needed, canon_id(g, v.id)), r.inputs)
    end
    prefix = reverse!(kept)
    raw = Value[v for v in p1.have if _symbol_in(v.name, data_ports)]
    remaining = Value[v for v in p1.have if !_symbol_in(v.name, data_ports)]
    residuals = _JaxPlanEntry[]
    for (fname, p, w, residual, own) in boundaries
        q = _partial_subplan(p, [remaining; constants], p.want, residual)
        # The boundary is common to the functions, so the graph alone would also select
        # checks that `prepare_data` ran and those of another function's data.
        if !isempty(own)
            checks = InputCheck[c for c in q.checks if _authored_check(c.f)]
            append!(checks, (c for c in own if !(c in hosted_checks)))
            q = _with_checks(q, sort!(checks; by = place, alg = MergeSort))
        end
        push!(residuals, _jax_plan_entry(fname, q, w))
    end
    left = Recipe[]
    for (_, (p, _)) in plans, r in p.recipes
        r.id in excluded && !any(x -> x.id == r.id, left) && push!(left, r)
    end
    (; prefix, constants, raw, remaining, residuals, excluded = left,
       checks = sort!(hosted_checks; by = place, alg = MergeSort),
       plan = _partial_subplan(p1, raw, constants, prefix))
end

# A data-only recipe that has no host translation: the JAX functions compute
# it instead.
struct _HostUnsupported <: Exception
    recipe::Int
    error::JAXEmissionError
end
# An input check of data without one: the JAX functions run it. `check` is its
# position in the graph's checks, which every copy of the graph keeps.
struct _HostUnsupportedCheck <: Exception
    check::Int
    error::JAXEmissionError
end
# A data definition (`jax_source`'s `definitions`) without a host translation:
# `prepare_data` takes its value as an input instead.
struct _HostUnsupportedDefinition <: Exception
    name::Symbol
    error::JAXEmissionError
end

const _JAX_FIELDS = """
def _rk_fields(x, names):
    # A named tuple as the program reads it, the tuple of its fields, from what
    # a caller gives: a dict by field name, or the values in field order.
    if hasattr(x, "keys"):
        given = list(x.keys())
        missing = [n for n in names if n not in given]
        unknown = [str(k) for k in given if k not in names]
        if missing or unknown:
            raise ValueError("expected the fields (%s)%s%s" % (
                ", ".join(names),
                "; missing: " + ", ".join(missing) if missing else "",
                "; unknown: " + ", ".join(unknown) if unknown else ""))
        return tuple(x[n] for n in names)
    x = tuple(x)
    if len(x) != len(names):
        raise ValueError("expected the fields (%s), got %d values" % (", ".join(names), len(x)))
    return x
"""

const _JAX_RECORD_ROWS = """
def _rk_record_rows(rows, names, numbers=False):
    # A vector of named tuples or structs as a caller gives it: its rows, each read by
    # `_rk_fields`.
    # Its columns are refused: with as many fields as rows they would pass for rows. Where
    # the records hold `numbers` alone, at any depth, an array anywhere is a column.
    def column(c):
        return getattr(c, "ndim", 0) or numbers and isinstance(c, tuple) and any(column(f) for f in c)
    if hasattr(rows, "keys") or isinstance(rows, tuple) and any(column(c) for c in rows):
        raise TypeError("a vector of named tuples or structs is given as the list of its rows, each a dict "
                        "by field name or a tuple of the fields (%s), not as its columns" % ", ".join(names))
    return rows
"""

const _JAX_KEYWORD_INPUTS = """
def _rk_keyword_inputs(data, names):
    # The `prepare_data` inputs no parameter can be named for (`class`), which
    # it takes by their own names through `**data`: their values, in `names`
    # order. Another key, or a missing one, raises as a parameter would.
    unexpected = [k for k in data if k not in names]
    if unexpected:
        raise TypeError("prepare_data() got unexpected keyword arguments: " + ", ".join(map(repr, unexpected)))
    missing = [n for n in names if n not in data]
    if missing:
        raise TypeError("prepare_data() missing required arguments: " + ", ".join(map(repr, missing)))
    return tuple(data[n] for n in names)
"""

# Raw integers and `Bool`s are checked before they are cast. `path` names the entry in
# the error: a string, or a tuple of strings and row numbers (`("rows", 2)`).
const _HOST_INTEGER_NAMES =
    ("_rk_integers", "_rk_integer", "_rk_integer_range", "_rk_integer_holds", "_rk_integer_refused")
const _HOST_INTEGERS = """
def _rk_integers(value, path, type_name, dtype):
    # Raw data declared as an array of the integer type or Bool `type_name`, at its dtype.
    # Another width and whole floats are cast. A number the type does not hold raises:
    # NumPy's cast alone makes 1.5 a 1, and 300 a 44 in a UInt8.
    raw = np.asarray(value)
    if raw.dtype.kind not in "biu" and not hasattr(value, "dtype"):
        # A list with floats among its integers would round them all to float64.
        raw = np.asarray(value, dtype=object)
    if np.can_cast(raw.dtype, dtype, "safe"):
        return np.asarray(raw, dtype=dtype)
    low, high = _rk_integer_range(dtype)
    if raw.dtype.kind in "iuf":
        # A float holds the power of two `high + 1` exactly; `high` would round up to it.
        with np.errstate(all="ignore"):
            held = (raw >= low) & (raw < high + 1)
            if raw.dtype.kind == "f":
                held = held & (raw == np.trunc(raw))
    else:
        held = np.array([_rk_integer_holds(x, low, high) for x in raw.flat], dtype=bool).reshape(raw.shape)
    if not np.all(held):
        at = tuple(np.argwhere(~held)[0])
        _rk_integer_refused(raw[at], (*path, *at), type_name)
    return np.asarray(raw, dtype=dtype)


def _rk_integer(value, path, type_name, dtype):
    # One raw number, checked as `_rk_integers` checks an array. An integer stays the value
    # it was given as. `dtype` is None for a type without one (BigInt): any whole number.
    raw = value if hasattr(value, "dtype") else np.asarray(value)
    kinds = "b" if dtype is np.bool_ else "iu"
    if raw.ndim or raw.dtype.kind in kinds and (dtype is None or np.can_cast(raw.dtype, dtype, "safe")):
        return value
    x = raw.item()
    if not _rk_integer_holds(x, *_rk_integer_range(dtype)):
        _rk_integer_refused(x, path, type_name)
    return value if raw.dtype.kind in kinds else bool(x) if dtype is np.bool_ else int(x)


def _rk_integer_range(dtype):
    if dtype is None:
        return -np.inf, np.inf
    return (0, 1) if dtype is np.bool_ else (int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))


def _rk_integer_holds(x, low, high):
    # Text is left to the cast, which reads an integer from it or raises. As a Bool, any
    # text is true, also "0".
    if isinstance(x, (str, bytes)):
        return high != 1
    try:
        return bool(int(x) == x and low <= x <= high)
    except (OverflowError, TypeError, ValueError):
        return False


def _rk_integer_refused(x, path, type_name):
    name = "".join(p if isinstance(p, str) else "[%d]" % p for p in path)
    raise ValueError("`%s` is %r, which %s does not hold" % (
        name, x.item() if isinstance(x, np.generic) else x, type_name))
"""

# The path of an entry of the raw data: Python's name of the input, then `.m` for a field,
# `[0]` for a position and, as a `Symbol`, the local that counts the rows. Joined strings
# stay one string.
_host_path(path::Tuple, part::String) = !isempty(path) && last(path) isa String ?
    (Base.front(path)..., last(path) * part) : (path..., part)
_host_path(path::Tuple, row::Symbol) = (path..., row)
_host_path(::Nothing, _) = nothing
function _host_path_text(path::Tuple)
    # Julia escapes `$` in a string, Python does not.
    parts = [p isa Symbol ? String(p) : replace(repr(p), "\\\$" => "\$") for p in path]
    length(parts) == 1 ? only(parts) : "(" * join(parts, ", ") * ")"
end

# Whether raw data of type `T` hold integers to check. A struct counts as one that may.
_host_checked(@nospecialize(T)) = T isa Type && T !== Union{} &&
    (T <: Integer || _record_struct(T) || T <: AbstractArray && _host_checked(eltype(T)) ||
     T <: Union{Tuple,NamedTuple} && isconcretetype(T) && any(_host_checked, fieldtypes(T)))

# Raw data `code`, an array of the element type `E` or, with `scalar`, one value of it.
function _host_numbers!(ctx::_JaxContext, code::AbstractString, @nospecialize(E), path; scalar::Bool = false)
    dtype = _host_dtype(E)
    path !== nothing && E <: Integer ||
        return scalar ? code : "np.asarray(" * code * ", dtype=" * dtype * ")"
    _jax_module_helper!(ctx.mod, "_rk_integers", _HOST_INTEGERS)
    union!(ctx.mod.used, _HOST_INTEGER_NAMES)
    scalar && E !== Bool && !haskey(_JAX_INTEGER_DTYPES, E) && (dtype = "None")
    (scalar ? "_rk_integer(" : "_rk_integers(") * code * ", " * _host_path_text(path) * ", " *
        repr(string(E)) * ", " * dtype * ")"
end
# The list of the rows of `code`, each named `row` and read by `read(path)`. The rows are
# counted only where an error can name them.
function _host_input_rows(read, ctx::_JaxContext, code::AbstractString, row::AbstractString, path)
    path === nothing && return "[" * read(nothing) * " for " * row * " in " * code * "]"
    i = _jax_fresh(ctx, :i)
    "[" * read(_host_path(path, Symbol(i))) * " for " * i * ", " * row * " in enumerate(" * code * ")]"
end

# A raw `prepare_data` input as the host code reads it: a numeric array as a
# NumPy array of its element type, a ragged one as a list of them, and a named
# tuple (the value of a definition without a host translation, `g =
# prep(labels)`) as the tuple of its fields, each read the same way. Returns
# the expression; a named tuple's fields are read into a local first. `path`
# (`_host_path`) names the caller's data. A value that `prepare_data` computed
# has none, and its integers are cast unchecked.
_host_input!(ctx::_JaxContext, code::AbstractString, @nospecialize(T), path = nothing) = _host_input!(ctx, String(code), T, path)
function _host_input!(ctx::_JaxContext, code::String, @nospecialize(T), path)
    if T === Char || _stored_array(T) && T <: AbstractArray{Char}
        # The closure of the rows below reads `helper`, which is assigned once.
        char_input = _jax_helper!(ctx, "_rk_char_input", raw"""
def _rk_char_input(value):
    # Raw character data are single-character Python strings. UInt32 values
    # also accept Julia's packed storage, including malformed UTF-8.
    if isinstance(value, np.uint32):
        return value
    if not isinstance(value, str) or len(value) != 1:
        raise TypeError("a Char input must be one character or its np.uint32 storage")
    return np.uint32(int.from_bytes(value.encode("utf-8", errors="surrogatepass").ljust(4, b"\0"), "big"))
""")::String
        T === Char && return char_input * "(" * code * ")"
        return "(np.asarray(" * code * ") if np.asarray(" * code * ").dtype == np.uint32 else " *
               "np.vectorize(" * char_input * ", otypes=[np.uint32])(np.asarray(" * code * ", dtype=object)))"
    end
    _host_checked(T) || (path = nothing)
    if _jax_nested_rows(T)
        E = _jax_nested_eltype(T)
        return _host_input_rows(ctx, code, "group", path) do group_path
            _host_input_rows(at -> _host_numbers!(ctx, "row", E, at), ctx, "group", "row", group_path)
        end
    end
    _jax_ragged(T) &&
        return _host_input_rows(at -> _host_numbers!(ctx, "a", eltype(eltype(T)), at), ctx, code, "a", path)
    if _host_tuple_vector(T)
        # `code` stays assigned once: the closures below read it.
        records = String(_host_record_rows!(ctx, code, eltype(T)))::String
        E = eltype(T)
        counted = path === nothing ? Symbol[] : [:i]
        helper, _ = _host_nested_function!(ctx, :record, [:row; counted], Any[E; fill(Int, length(counted))], () -> begin
            at = isempty(counted) ? nothing : _host_path(path, Symbol(ctx.locals[:i].code))
            _PyVal(_host_input!(ctx, ctx.locals[:row].code, E, at), E, true)
        end)
        row = _jax_fresh(ctx, :row)
        return _host_input_rows(ctx, records, row, path) do at
            helper * "(" * row * (at === nothing ? "" : ", " * String(last(at))) * ")"
        end
    end
    _jax_is_array(T) && return _host_numbers!(ctx, code, eltype(T), path)
    if T isa Type && T <: Tuple && isconcretetype(T)
        parts = _vector(String, 1:(fieldcount(T)::Int)) do k
            _host_input!(ctx, _py_atom(code) * "[" * string(k - 1) * "]", fieldtype(T, k),
                         _host_path(path, "[" * string(k - 1) * "]"))
        end
        return "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
    end
    T isa Type && T <: Integer && return _host_numbers!(ctx, code, T, path; scalar = true)
    T isa Type && T <: NamedTuple && isconcretetype(T) || _record_struct(T) || return code
    fields = _jax_fresh(ctx, occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", code) ?
                             Symbol(code, :_fields) : :fields)::String
    _jax_emit!(ctx, fields * " = " * _jax_named_fields!(ctx.mod, code, T)::String)
    parts = _vector(String, 1:(fieldcount(T)::Int)) do k
        _host_input!(ctx, fields * "[" * string(k - 1) * "]", fieldtype(T, k),
                     _host_path(path, "." * String(fieldname(T, k)::Symbol)))
    end
    "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
end

# An input that `prepare_data` returns is checked where the functions take it, or where its
# rows are padded. One that only `prepare_data` reads is checked here: `sum(M)` of a vector
# given for a matrix would be a number.
function _host_input_rank!(ctx::_JaxContext, code::AbstractString, @nospecialize(T))
    wrong = if _jax_ragged(T) && eltype(eltype(T)) <: Number
        "any(a.ndim != " * string(ndims(eltype(T))) * " for a in " * code * ")"
    elseif _host_is_numeric_array(T)
        code * ".ndim != " * string(ndims(T))
    elseif T isa Type && T <: Number
        "np.ndim(" * code * ") != 0"
    else
        return
    end
    _jax_emit!(ctx, "if " * wrong * ": raise ValueError(" * repr("authored argument requires " * string(T)) * ")")
end

# The caller's vector of records `E`: those with field names are checked to be rows, not
# columns.
_host_record_rows!(ctx::_JaxContext, code::AbstractString, @nospecialize(E)) =
    E <: NamedTuple && isconcretetype(E) || _record_struct(E) ?
        _jax_module_helper!(ctx.mod, "_rk_record_rows", _JAX_RECORD_ROWS) *
        "(" * code * ", " * _jax_field_names_code(E) *
        (_jax_nested_records(Vector{E}) ? ", numbers=True)" : ")") : code

# The value `code` of type `T` as `prepare_data` returns it under `name`, for a type that
# takes one entry of its dict and is not kept as it is; else `nothing`.
function _jax_prepared_entry!(ctx::_JaxContext, name::AbstractString, code::AbstractString, @nospecialize(T))
    mod = ctx.mod
    if _host_is_numeric_array(T) || T isa Type && T <: AbstractArray{Char}
        return "np.asarray(" * code * ", dtype=" * _host_dtype(eltype(T)) * ")"
    elseif _jax_traceable_integer(T) && !(name in mod.static_scalars)
        # A prepared integer scalar the functions read only in arithmetic
        # is traced: a NumPy scalar of its dtype, which `PreparedData`
        # packs into that dtype's array (`_JaxPreparedScalar`).
        push!(mod.traced_entries, name)
        return "np.asarray(" * code * ", dtype=" * _host_dtype(T) * ")[()]"
    elseif T === Char
        return "np.uint32(" * code * ")"
    elseif T isa Type && T <: Integer
        _host_static_int!(mod)
        return "StaticInt(" * code * _jax_static_dtype_argument(T) * ")"
    elseif _host_only(T)
        # A string or an array of host values: static (`_host_only`).
        return _host_static_value(mod, code)
    elseif _jax_is_tuple(T) && _host_static_leaves(mod, name, T)
        # A record whose integer leaves a use needs while tracing returns
        # them as `StaticInt`s (`_JaxPreparedRecord`), and its strings
        # and arrays of host values static (`_host_only`).
        record = _jax_fresh(ctx, Symbol(name, :_record))
        _jax_emit!(ctx, record * " = " * code)
        return _host_static_record(mod, record, T, name)
    end
    nothing
end

# `prepare_data` over the raw data ports of `split`: the host code of its
# prefix, returning a `dict` of the boundary values under `names` (a ragged
# value padded, with its `<name>_lengths`). `types` are the boundary values'
# types, or `nothing` for the types the translation infers. Returns the
# function's lines and the boundary values' types.
function _jax_prepare_function!(mod::_JaxModule, split, raw_types, names, types;
                                params = split.plan.have, definitions = (),
                                untranslated = Dict{Symbol,JAXEmissionError}())
    p = split.plan
    scope = _JaxScope()
    ctx = _JaxContext(mod, scope, nothing, Main, Dict{Symbol,_PyVal}(), nothing)
    ctx.host = _HostState()
    # The caller passes the data by these names: each input's key is its own
    # name (`_jax_key_name`), held in a Python local of the same name. A name
    # Python reserves (`class`) is held in a respelled local (`class_`), and
    # `prepare_data` takes that input by its own name through `**data`.
    param_names = String[]
    input_locals = String[]
    keys_used = Set{String}()
    for v in params
        key = _jax_key_name(keys_used, v.name; stable = false)
        push!(param_names, key)
        push!(input_locals, _jax_param_name(scope.used, key; stable = false))
    end
    keyword = [k for k in eachindex(param_names) if param_names[k] != input_locals[k]]
    keyword_data = isempty(keyword) ? "" : _jax_identifier(scope.used, :data)
    if !isempty(keyword)
        if !haskey(mod.helper_names, (:helper, "_rk_keyword_inputs"))
            mod.helper_names[(:helper, "_rk_keyword_inputs")] = "_rk_keyword_inputs"
            push!(mod.used, "_rk_keyword_inputs")
            push!(mod.helpers, rstrip(_JAX_KEYWORD_INPUTS))
        end
        py_tuple(xs) = join(xs, ", ") * (length(xs) == 1 ? "," : "")
        _jax_emit!(ctx, py_tuple(input_locals[keyword]) * " = _rk_keyword_inputs(" * keyword_data *
                        ", (" * py_tuple(repr.(param_names[keyword])) * "))")
    end
    known = Dict{Symbol,_PyVal}()
    returned = Set{ValueId}(canon_id(p.graph, c.id) for c in split.constants)
    for (v, T, param, name) in _zip(params, raw_types, input_locals, param_names)
        known[v.name::Symbol] = _PyVal(param, T, true, "", "", 0, _jax_array_declaration(mod, p.graph, v, T))
        code = _host_input!(ctx, param, T, (name,))
        code == param || _jax_emit!(ctx, param * " = " * code)
        # A raw value that only the definitions read is no value of the program.
        v isa Value && canon_id(p.graph, v.id) in returned || _host_input_rank!(ctx, param, T)
    end
    # The data definitions, in order, over the parameters and the definitions
    # before them. A data value takes the type the binding's own value has; a
    # local of the definitions (`T0 === nothing`), the translation's. Their
    # globals resolve in the module the caller names (`definitions_module`),
    # never in whichever module called `jax_source`.
    ctx.source_module = mod.definitions_module
    for (name, ex, T0) in definitions
        # One reading a definition without a host translation that is no input
        # either (the caller gave no value of it) has none: it says why.
        for r in _jax_symbols_read!(Symbol[], ex)
            haskey(untranslated, r) && !haskey(known, r) &&
                throw(_HostUnsupportedDefinition(name, JAXEmissionError(
                    "it reads `" * string(r) * "`, which `prepare_data` neither computes " *
                    "nor takes as an input: " * untranslated[r].message)))
        end
        ctx.locals = copy(known)
        first_line = length(scope.lines) + 1
        T = T0
        local_val = try
            v = _jax_one_type(ctx, _jax_expr(ctx, ex))
            if _jax_translation_only(v)
                _host_lines!(ctx, first_line)
                v
            else
                T === nothing && (T = v.T)
                local_name = _jax_fresh(ctx, name)
                _jax_emit!(ctx, local_name * " = " * (_host_is_numeric_array(T) ?
                    "np.asarray(" * v.code * ", dtype=" * _host_dtype(eltype(T)) * ")" : v.code))
                # Host text, as each recipe's (`_host_lines!`).
                _host_lines!(ctx, first_line)
                _PyVal(local_name, T, true)
            end
        catch e
            e isa JAXEmissionError || rethrow()
            throw(_HostUnsupportedDefinition(name, e))
        finally
            ctx.locals = Dict{Symbol,_PyVal}()
        end
        known[name::Symbol] = local_val
    end
    ctx.source_module = Main
    for v in p.have
        scope.values[canon_id(p.graph, v.id)] = known[v.name::Symbol]
    end
    p = _hoist_plan_plates(p, Any[known[v.name::Symbol].T for v in p.have];
                           output_allowed = _host_hoistable_type)
    # Each check as soon as its arguments are known, as in the functions (`_jax_plan!`).
    pending = copy(split.checks)
    function run_check!(c)
        first_line = length(scope.lines) + 1
        try
            _jax_input_check!(ctx, p.graph, c)
            _host_lines!(ctx, first_line)
        catch e
            e isa JAXEmissionError || rethrow()
            throw(_HostUnsupportedCheck(findfirst(==(c), split.plan.graph.checks)::Int, e))
        end
    end
    run_checks!() = _emit_ready_checks!(run_check!, pending, c -> _jax_check_ready(ctx, p.graph, c))
    run_checks!()
    for recipe in p.recipes
        try
            _jax_plan_recipe!(ctx, p, recipe)
        catch e
            e isa JAXEmissionError || rethrow()
            recipe.op isa _JaxCellPrefix || throw(_HostUnsupported(recipe.id, e))
            throw(_HostUnsupportedCell(recipe.op.plate,
                                       _jax_cell_refused(mod, recipe.op, e), e))
        end
        run_checks!()
    end
    values = [_jax_lookup(ctx, p.graph, v) for v in split.constants]
    # A value without a binding's type (`types[i] === nothing`, one only
    # `prepare_data` computes) takes the translation's.
    types = types === nothing ? Any[v.T for v in values] :
        Any[T === nothing ? v.T : T for (v, T) in _zip(values, types)]
    entries = String[]
    for (constant, v, T, name) in _zip(split.constants, values, types, names)
        # A device-side type test may read the host's decision. Like other
        # auxiliary inputs the Bool crosses only if the device reads it.
        if _jax_authored_has_types(v)
            mod.helper_names[(:prepared_branch, name)] = _jax_map_choice(v.origin,
                code -> _jax_prepared_bound!(ctx, :branch_choice, code); prepared = true)
        end
        if _jax_translation_only(v)
            err = JAXEmissionError("returning a callable or reference from `prepare_data` has no host translation")
            producer = get(p.producer, canon_id(p.graph, constant.id), nothing)
            producer === nothing && throw(err)
            producer.op isa _JaxCellPrefix || throw(_HostUnsupported(producer.id, err))
            throw(_HostUnsupportedCell(producer.op.plate,
                                       _jax_cell_refused(mod, producer.op, err), err))
        end
        if _jax_nested_rows(T)
            helper = _jax_helper!(ctx, "_rk_pad_nested", _JAX_PAD_NESTED)
            padded = _jax_fresh(ctx, Symbol(name, :_padded))
            lengths = _jax_fresh(ctx, Symbol(name, :_lengths))
            _jax_emit!(ctx, padded * ", " * lengths * " = " * helper * "(" * v.code * ", " *
                            _host_dtype(_jax_nested_eltype(T)) * ")")
            push!(entries, repr(name) * ": " * padded, repr(name * "_lengths") * ": " * lengths)
        elseif _jax_ragged(T)
            chains = mod.layout === :chains
            store = if chains
                _jax_module_helper!(mod, "_RKChainRows", _JAX_CHAIN_ROWS)
                "_rk_pack_rows"
            else
                _jax_module_helper!(mod, "_rk_pad_rows", _JAX_PAD_ROWS)
            end
            dtype = _host_dtype(eltype(eltype(T)))
            matrices = T <: AbstractVector{<:AbstractMatrix{<:Number}}
            reason = get(mod.helper_names, :common_matrix_columns, nothing)
            call = if matrices && reason === nothing
                mod.helper_names[(:matrix_cells, name)] = _JaxMatrixCells(3, true, name * "_lengths")
                helper = _jax_module_helper!(mod, "_rk_matrix_rows", _JAX_MATRIX_ROWS)
                helper * "(" * v.code * ", " * dtype * ", " * (store::String) * ")"
            else
                rows = v.code
                if matrices
                    helper = _jax_module_helper!(mod, "_rk_common_columns", _JAX_COMMON_COLUMNS)
                    rows = helper * "(" * join((rows, repr(name), replace(repr(reason), "\\\$" => "\$")), ", ") * ")"
                end
                store * "(" * rows * ", " * dtype * ", " * string(ndims(eltype(T))::Int) * ")"
            end
            suffixes = chains ? ("", "_lengths") : ("", "_lengths", "_flat")
            label = chains ? "_rows" : "_padded"
            outputs = [_jax_fresh(ctx, Symbol(name, isempty(s) ? label : s)) for s in suffixes]
            _jax_emit!(ctx, join(outputs, ", ") * " = " * call)
            append!(entries, (repr(name * s) * ": " * out for (s, out) in _zip(suffixes, outputs)))
        elseif (entry = _jax_prepared_entry!(ctx, name, v.code, T)) !== nothing
            push!(entries, "\"" * name * "\": " * entry)
        elseif _jax_record_lengths(T)
            # Vector fields of one length per record: padded columns and the
            # tuple of their lengths (`_jax_record_lengths`).
            store = mod.layout === :chains ? ("_RKChainRows", _JAX_CHAIN_ROWS) : ("_rk_pad_rows", _JAX_PAD_ROWS)
            for (helper, text) in (store,
                                   ("_rk_record_columns_np", _JAX_RECORD_COLUMNS_NP))
                if !haskey(mod.helper_names, (:helper, helper))
                    mod.helper_names[(:helper, helper)] = helper
                    push!(mod.used, helper)
                    push!(mod.helpers, rstrip(text))
                end
            end
            F = fieldtypes(eltype(T))
            dtypes = join((_host_column_dtype(f) * ", " for f in F))
            vectors = join(((f <: AbstractVector ? "True" : "False") * ", " for f in F))
            columns = _jax_fresh(ctx, Symbol(name, :_columns))
            lengths = _jax_fresh(ctx, Symbol(name, :_lengths))
            _jax_emit!(ctx, columns * ", " * lengths * " = _rk_record_columns_np(" * v.code *
                            ", (" * dtypes * "), (" * vectors * ")" *
                            (mod.layout === :chains ? ", _rk_pack_rows)" : ")"))
            push!(entries, "\"" * name * "\": " * columns, "\"" * name * "_lengths\": " * lengths)
        elseif _jax_columns(T)
            if !haskey(mod.helper_names, (:helper, "_rk_columns_np"))
                mod.helper_names[(:helper, "_rk_columns_np")] = "_rk_columns_np"
                push!(mod.used, "_rk_columns_np")
                push!(mod.helpers, rstrip(_JAX_COLUMNS_NP))
            end
            dtypes = join((_host_column_dtype(F) * ", " for F in fieldtypes(eltype(T))))
            push!(entries, "\"" * name * "\": _rk_columns_np(" * v.code * ", (" * dtypes * "))")
        elseif _jax_nested_records(T)
            helper = _jax_module_helper!(mod, "_rk_nested_columns_np", _JAX_NESTED_COLUMNS_NP)
            push!(entries, "\"" * name * "\": " * helper * "(" * v.code * ", " *
                           _jax_nested_dtypes(_host_column_dtype, eltype(T)) * ")")
        else
            push!(entries, "\"" * name * "\": " * v.code)
        end
    end
    annotation(T) = _jax_ragged(T) ? "list" : T isa Type && T <: NamedTuple ? "dict" : _jax_annotation(T)
    signature = String[n * ": " * annotation(T) for (k, (n, T)) in enumerate(_zip(param_names, raw_types))
                       if !(k in keyword)]
    if !isempty(keyword)
        kinds = _unique(annotation(T) for T in raw_types[keyword])
        push!(signature, "**" * keyword_data * ": " * (length(kinds) == 1 ? only(kinds) : "Any"))
    end
    lines = String["def prepare_data(" * join(signature, ", ") * ") -> PreparedData:"]
    keyword_doc = isempty(keyword) ? "" :
        "\n    `**" * keyword_data * "` takes " * join(("`" * n * "`" for n in param_names[keyword]), ", ") *
        " by name, which no parameter can have:\n    pass the data by name, `prepare_data(**raw)`.\n"
    push!(lines, "    \"\"\"The functions' data inputs, computed from the raw data once per dataset.\n\n" *
                 "    Pass the data by the names the model reads them; a list of arrays is a ragged\n" *
                 "    column. Call the other functions with the result: `f(u, **prepared)`.\n" *
                 keyword_doc * "    \"\"\"")
    for r in split.excluded
        push!(lines, "    # Computed by the functions (no host translation): " * _recipe_line(r))
        reason = get(mod.host_reasons, r.id, nothing)
        reason === nothing ||
            push!(lines, "    #   " * replace(reason.message, r"\s*\n\s*" => " "))
    end
    append!(lines, scope.lines)
    push!(lines, "    return {" * join(entries, ", ") * "}")
    lines, types, param_names
end
