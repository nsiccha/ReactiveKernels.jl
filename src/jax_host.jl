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
    view::String         # the last view made of an array this frame allocated:
                         # a store through its name reaches that array
    apart::Set{Tuple{String,String}} # a vector of arrays and the name of one that
                         # Julia keeps in it, and of which NumPy put a copy there;
                         # `(name, "")`: a vector that may be one NumPy array
    missed::Vector{_JaxAddedStore} # the names of an array that the source
                         # reads after it stored through another one
    holds::Set{Tuple{String,String}} # a record or vector and the name of an array put
                         # there, of which it has what the array was then; `f(` and
                         # the name of an array that the local function `f` gives back
    carried::Set{String} # names that hold in a loop's body what the last pass left
    regrown::Set{String} # those of them that the body grew
end
_HostState(frame::Set{String} = Set{String}(); in_function::Bool = false) =
    _HostState(frame, Set{String}(), Set{String}(), Set{String}(), in_function, 0, Any[],
               Set{Symbol}(), Set{String}(), Set{String}(), Dict{String,Symbol}(),
               Set{Tuple{String,String}}(), Set{String}(), false, "", Set{Tuple{String,String}}(),
               _JaxAddedStore[], Set{Tuple{String,String}}(), Set{String}(), Set{String}())
# Whether the Python expression `code` reads an array that this frame, one around
# it or its caller writes in place.
_host_reads_written(h::_HostState, code::AbstractString) =
    any(m -> any(names -> m.match in names, (h.safe, h.deep, h.enclosing)),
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
# also where a list is made of its entries.
_host_stacks(code::AbstractString) = occursin(r"\bj?np\.stack\(", code)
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
    end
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
    filter!(p -> p[1] != name && p[2] != name, h.holds)
    delete!(h.carried, name)
    from === nothing && return
    union!(h.holds, [(String(name), i) for (n, i) in h.holds if n == from])
    others = [p[2] for p in h.shares if p[1] == from]
    for o in (from, others...)
        o == name && continue
        push!(h.shares, (name, o), (o, name))
    end
end
# The entries of the Python expression `code` for a tuple, list, dictionary or `np.stack` of them.
function _host_entries(code::AbstractString)
    stacked = match(r"^j?np\.stack\((\[.*\])\)$", code)
    stacked === nothing || return _host_entries(stacked[1])
    ncodeunits(code) > 2 && first(code) in "([{" && last(code) in ")]}" || return SubString{String}[]
    entries, depth, quoted, start = SubString{String}[], 0, false, 2
    inner = prevind(code, lastindex(code))
    for i in eachindex(code)
        c = code[i]
        c == '"' && (quoted = !quoted)
        (quoted || i == 1 || i > inner) && continue
        depth += c in "([{" ? 1 : c in ")]}" ? -1 : 0
        # `(a) + (b)` is no tuple.
        depth < 0 && return SubString{String}[]
        c == ',' && depth == 0 && (push!(entries, strip(SubString(code, start, prevind(code, i)))); start = nextind(code, i))
    end
    start <= inner && push!(entries, strip(SubString(code, start, inner)))
    map(e -> replace(e, r"^(\"[^\"]*\"\s*:|[A-Za-z_][A-Za-z_0-9]*=)\s*" => ""), entries)
end
# Where the bracket that `code` starts with closes.
function _host_closing(code::AbstractString)
    depth, quoted = 0, false
    for i in eachindex(code)
        c = code[i]
        c == '"' && (quoted = !quoted)
        quoted || (depth += c in "([{" ? 1 : c in ")]}" ? -1 : 0)
        depth == 0 && return i
    end
    lastindex(code)
end
# Where `word` stands in `code` outside of brackets and strings, or `nothing`.
function _host_outside(code::AbstractString, word::AbstractString)
    depth, quoted = 0, false
    for i in eachindex(code)
        c = code[i]
        c == '"' && (quoted = !quoted)
        quoted || (depth += c in "([{" ? 1 : c in ")]}" ? -1 : 0)
        depth == 0 && !quoted && startswith(SubString(code, i), word) && return i
    end
    nothing
end
# What stands inside the brackets around all of `code`, or `nothing`.
_host_inside_brackets(code::AbstractString, open::Char) =
    startswith(code, open) && _host_closing(code) == lastindex(code) ?
        SubString(code, 2, prevind(code, lastindex(code))) : nothing
# The element and the `for` clauses of a comprehension, or `nothing` for any other `code`.
function _host_comprehension(code::AbstractString)
    inner = _host_inside_brackets(code, '[')
    at = inner === nothing ? nothing : _host_outside(inner, " for ")
    at === nothing ? nothing : (SubString(inner, 1, prevind(inner, at)), SubString(inner, at + 5))
end
# The two values of `a if c else b`, or `nothing` for any other `code`.
function _host_arms(code::AbstractString)
    inner = _host_inside_brackets(code, '(')
    inner === nothing || return _host_arms(inner)
    at, other = _host_outside(code, " if "), _host_outside(code, " else ")
    at === nothing || other === nothing ? nothing :
        (SubString(code, 1, prevind(code, at)), SubString(code, other + 6))
end
# The names of the targets and the iterable of each of the clauses `q in rows if c for r in q`.
function _host_clauses(clauses::AbstractString)
    found = Tuple{Vector{String},String}[]
    while true
        next = _host_outside(clauses, " for ")
        one = next === nothing ? clauses : SubString(clauses, 1, prevind(clauses, next))
        at = _host_outside(one, " in ")
        if at !== nothing
            rest = SubString(one, at + 4)
            cut = _host_outside(rest, " if ")
            push!(found, (String[m for m in _py_names(SubString(one, 1, prevind(one, at)))],
                          cut === nothing ? rest : SubString(rest, 1, prevind(rest, cut))))
        end
        next === nothing && return found
        clauses = SubString(clauses, next + 5)
    end
end
# The names of the arrays that `code` is, or holds as a record or vector. With `entries`,
# only what it holds: `append!(rows, more)` puts the entries of `more` there.
function _host_held_names!(names, h::_HostState, code::AbstractString; entries::Bool = false)
    # A growing vector is put there as the array of its entries (`_host_read`).
    alone = match(r"^(?:np\.asarray\(([A-Za-z_][A-Za-z_0-9]*)(?:, dtype=[A-Za-z_0-9.]+)?\)|([A-Za-z_][A-Za-z_0-9]*))$", code)
    if alone !== nothing
        name = String(something(alone[1], alone[2]))
        return entries ? _host_held_by!(names, h, name) : push!(names, name)
    end
    made = _host_comprehension(code)
    if made !== nothing
        # `[(q, v) for q in rows]` holds `v` and what `rows` does, and not `rows` itself.
        # `[2 * q for q in rows]` holds neither. A name that is not of this frame stands for
        # what is iterated too: the parameter that a function gives back.
        given = _host_held_names!(Set{String}(), h, made[1])
        clauses = _host_clauses(made[2])
        targets = Set{String}(t for (all, _) in clauses for t in all)
        if any(n -> n in targets || !(n in h.frame), given)
            for (own, iterable) in clauses
                # `for part in (rows, [v]) for r in part` runs over the entries of each.
                nested = any(((_, i),) -> i in own, clauses)
                _each(i -> _host_held_names!(names, h, i; entries = true), nested ? _host_entries(iterable) : (iterable,))
            end
            _each(m -> _host_held_by!(names, h, m), _py_names(made[2]))
        end
        return union!(names, setdiff!(given, targets))
    end
    call = match(r"^([A-Za-z_][A-Za-z_0-9]*)\(", code)
    if call !== nothing && _host_one_call(code)
        call[1] in ("zip", "enumerate", "reversed", "list", "_RKDict") ||
            return _host_held_by!(names, h, call.match)
        _each(a -> _host_held_names!(names, h, a; entries = true),
              _host_entries(SubString(code, ncodeunits(call.match))))
        return names
    end
    _each(e -> _host_held_names!(names, h, e), _host_entries(code))
    names
end
_host_held_by!(names, h::_HostState, name) = union!(names, String[i for (n, i) in h.holds if n == name])
# `v` was put into the record or vector `name` of type `T`, or is what it is made of now. A
# vector or a set of numbers holds no array: `append!(name, v)` and `name[1:2] = v` copy.
function _host_note_held!(h::_HostState, name::AbstractString, @nospecialize(T), v::_PyVal; entries::Bool = false)
    (_jax_is_scalar(v.T) || _host_is_numeric_array(T) || T isa Type && T <: AbstractSet{<:Number}) && return
    for item in _host_held_names!(Set{String}(), h, v.code; entries)
        item != name && item in h.frame || continue
        push!(h.holds, (name, item))
        union!(h.holds, [(String(name), i) for (n, i) in h.holds if n == item])
    end
end
# The local of which `code`, of type `T`, is an entry or a field, as `rows` of `rows[0]`. A
# slice, `rows[0:2]` or `rows[0][idx]`, is a vector of its own.
function _host_entry_root(ctx::_JaxContext, @nospecialize(T), code::AbstractString)
    path = match(r"^([A-Za-z_][A-Za-z_0-9]*)((?:\[|\.[A-Za-z_]).*)$", code)
    path === nothing && return nothing
    for l in values(ctx.locals)
        l.code == path[1] && return _host_is_entry(l.T, T, path[2]) ? l.code : nothing
    end
    nothing
end
function _host_is_entry(@nospecialize(S), @nospecialize(T), path::AbstractString)
    while !isempty(path)
        _host_is_numeric_array(S) && return false
        last = startswith(path, "[") ? _host_closing(path) : lastindex(match(r"^\.\w+", path).match)
        key = SubString(path, 2, startswith(path, "[") ? prevind(path, last) : last)
        S = _host_entry_type(S, key)
        path = SubString(path, nextind(path, last))
        isempty(path) || startswith(path, "[") || occursin(r"^\.[A-Za-z_]", path) || return false
    end
    S isa Type && typeintersect(S, T) !== Union{}
end
function _host_entry_type(@nospecialize(S), key::AbstractString)
    S isa Type || return Any
    S <: AbstractDict && return valtype(S)
    S <: AbstractArray && return eltype(S)
    isconcretetype(S) && S <: Union{Tuple,NamedTuple} || return Any
    k = tryparse(Int, key)
    k === nothing || return 0 <= k < fieldcount(S) ? fieldtype(S, k + 1) : Any
    name = Symbol(strip(key, '"'))
    S <: NamedTuple && hasfield(S, name) ? fieldtype(S, name) : Any
end
# The records and vectors that hold the vector `code` of type `T`, which can grow. Of
# `v if c else rows[0]`, also the local `v`, which may be that vector.
function _host_owners(ctx::_JaxContext, @nospecialize(T), code::AbstractString)
    _jax_is_array(T) && _jax_rank(T) == 1 || return String[]
    arms = _host_arms(code)
    if arms !== nothing
        owners = String[a for a in arms if any(l -> l.code == a, values(ctx.locals))]
        _each(a -> append!(owners, _host_owners(ctx, T, a)), arms)
        return owners
    end
    owners = String[n for (n, i) in ctx.host.holds if i == code && !endswith(n, "(")]
    root = _host_entry_root(ctx, T, code)
    root === nothing || push!(owners, root)
    owners
end
# `for q in rows` gives `q` the arrays that `rows` holds.
function _host_note_elements!(ctx::_JaxContext, lhs, iterable::AbstractString)
    lhs isa Expr && return _each(t -> _host_note_elements!(ctx, t, iterable), lhs.args)
    q = ctx.locals[lhs]
    _jax_is_array(q.T) && _jax_rank(q.T) == 1 || return
    h = ctx.host
    # Of `[v, w]`, it is each of these.
    given = _host_held_names!(Set{String}(), h, iterable; entries = true)
    for l in values(ctx.locals)
        l.code == q.code && continue
        if l.code in given && _host_is_numeric_array(l.T)
            push!(h.holds, (l.code, q.code), (q.code, l.code))
        elseif !_jax_is_scalar(l.T) && !_host_is_numeric_array(l.T) && l.code in _py_names(iterable)
            push!(h.holds, (l.code, q.code))
        end
    end
end
# The name `s` with the code `code` is about to grow. Julia grows the one array, also
# where a record or a vector has it.
function _host_grows!(ctx::_JaxContext, s, code::AbstractString)
    h = ctx.host
    for name in [String(code); [o for (n, o) in h.shares if n == code]]
        name in h.carried && push!(h.regrown, name)
        for (holder, item) in h.holds
            item == name && !endswith(holder, "(") && _host_growth_error(ctx, s, holder)
        end
    end
end
function _host_growth_error(ctx::_JaxContext, s, holder)
    names = [String(n) for (n, l) in ctx.locals if l.code == holder]
    _jax_error("growing `", s, "`, an array that `", isempty(names) ? holder : first(names), "` holds too, has no ",
               "host translation: Julia grows the one vector of both, and the host has a copy of it there ",
               "(put a `copy` there)", _jax_where(ctx))
end
# The body of a loop: its next pass may grow what this one put into a record or vector.
function _host_growing_pass!(body, ctx::_JaxContext)
    h = ctx.host
    carried, regrown = copy(h.carried), copy(h.regrown)
    union!(empty!(h.carried), h.frame)
    empty!(h.regrown)
    body()
    for (holder, item) in h.holds
        item in h.regrown && !endswith(holder, "(") && _host_growth_error(ctx, item, holder)
    end
    intersect!(h.carried, carried)
    union!(intersect!(h.regrown, carried), regrown)
    nothing
end
# A parameter about to be copied for an in-place write: Julia writes the
# caller's value, so the caller owns this argument (`_host_function_call`). One that is
# grown and whose elements are written needs both, `:deep_list`.
_host_copy_kind(a::Symbol, b::Symbol) = a === b || b === :own ? a : a === :own ? b : :deep_list
function _host_copying!(h::_HostState, code::AbstractString, kind::Symbol)
    code in h.params || return
    h.copied[code] = _host_copy_kind(get(h.copied, code, :own), kind)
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
    (copy(h.lists), copy(h.maybe), copy(h.safe), copy(h.deep), copy(h.shares), copy(h.apart),
     copy(h.holds), copy(h.carried), copy(h.regrown))
function _host_join_facts!(h::_HostState, a, b; owned::Bool = false)
    lists = intersect(a[1], b[1])
    maybe = setdiff(union(a[1], b[1], a[2], b[2]), lists)
    empty!(h.lists); union!(h.lists, lists)
    empty!(h.maybe); union!(h.maybe, maybe)
    empty!(h.shares); union!(h.shares, a[5], b[5])
    empty!(h.apart); union!(h.apart, a[6], b[6])
    empty!(h.holds); union!(h.holds, a[7], b[7])
    empty!(h.carried); union!(h.carried, a[8], b[8])
    empty!(h.regrown); union!(h.regrown, a[9], b[9])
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
_host_dtype(@nospecialize(E)) = E === Char ? "np.uint32" : E isa Type && E <: Bool ? "np.bool_" :
    E isa Type && E <: Union{Integer,AbstractFloat,ComplexF32,ComplexF64} ? "np." * _jax_dtype_name(E) :
    "object"
_host_is_numeric_array(@nospecialize(T)) = _stored_array(T) && !_jax_ragged(T) &&
    eltype(T) isa Type && eltype(T) <: Number

# A module-level helper's NumPy twin, `<name>_np`.
function _host_helper!(ctx::_JaxContext, name::AbstractString, text::AbstractString)
    host = name * "_np"
    key = (:helper, host)
    haskey(ctx.mod.helper_names, key) && return host
    ctx.mod.helper_names[key] = host
    push!(ctx.mod.used, host)
    renamed = replace(text, Regex("\\bdef " * name * "\\(") => "def " * host * "(")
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

# Host code holds every vector of tuples or named tuples as the sequence of its rows,
# each the tuple of its fields: raw data, a plate's records, a scan's outputs. The
# functions hold it as columns (`_jax_columns`).
_host_tuple_vector(T) = T isa Type && T <: AbstractVector && eltype(T) <: Union{Tuple,NamedTuple}
# A local read as a value: a list is read as an array.
_host_read(ctx::_JaxContext, v::_PyVal) = ctx.host !== nothing &&
    (v.code == "[]" || _host_listed(ctx, v.code)) && !_host_tuple_vector(v.T) ?
    _PyVal("np.asarray(" * v.code * ", dtype=" * _host_dtype(_jax_eltype(v.T)) * ")", v.T, true) : v
# A local read in place (appended to, indexed, measured, iterated).
_host_raw(ctx::_JaxContext, ex) = ex isa Symbol && haskey(ctx.locals, ex) ? ctx.locals[ex] :
    _jax_expr(ctx, ex)
_host_list(ctx::_JaxContext, @nospecialize(T)) = _PyVal("[]", T, true)

# The frame's Python name for local `s`, allocated on its first assignment.
function _host_name!(ctx::_JaxContext, s::Symbol)
    current = get(ctx.locals, s, nothing)
    current !== nothing && current.code in ctx.host.frame && return current.code
    name = _jax_fresh(ctx, s)
    push!(ctx.host.frame, name)
    name
end

# An allocation: its array may be written in place.
const _HOST_ALLOCATIONS = ("jnp.zeros(", "jnp.ones(", "jnp.full(", "np.zeros(", "np.ones(",
                           "np.full(", "np.empty(", "list(", "sorted(", "_RKDict(")
_host_fresh(code::AbstractString) = code in ("[]", "{}", "set()") ||
    endswith(code, ".copy()") || endswith(code, ".tolist()") ||
    startswith(code, "[") && endswith(code, "]") ||
    any(p -> startswith(code, p) && _host_one_call(code), _HOST_ALLOCATIONS)
# A list of allocations (`[np.zeros(n) for k in ...]`): each element is a
# fresh array (a list, a dictionary), so its elements may be written in place.
function _host_fresh_elements(code::AbstractString)
    startswith(code, "[") && endswith(code, "]") || return false
    clauses = findfirst(" for ", code)
    clauses === nothing && return false
    _host_fresh(code[nextind(code, 1):prevind(code, first(clauses))])
end
# Julia's `A[r]`, `permutedims(A)`, `collect(A)` and `diag(A)` are arrays of
# their own. NumPy's slices and transposes share the memory of `A`, and would
# change with a later write to it. Only an array this frame, one around it or its
# caller allocated is written in place (`_host_own!`), so only `v` read from one
# of those is copied.
function _host_detached(ctx::_JaxContext, x::_PyVal, v::_PyVal)
    h = ctx.host
    h !== nothing && _host_is_numeric_array(v.T) && !_host_listed(ctx, x.code) || return v
    _host_reads_written(h, x.code) || return v
    endswith(v.code, ".copy()") && return v
    _PyVal(_py_atom(v.code) * ".copy()", v.T, v.static, v.extent, v.limit, v.padded, v.origin, v.field_extents)
end
# The same of the slice `v = x[...]`. An index array gathers a new array already.
function _host_slice(ctx::_JaxContext, x::_PyVal, v::_PyVal)
    ctx.host !== nothing && _host_is_numeric_array(x.T) || return v
    ctx.host.views && return _host_view!(ctx, x, v)
    occursin(':', v.code) || occursin("ravel(", v.code) ? _host_detached(ctx, x, v) : v
end
# And of `v = f.(x)`, where NumPy hands back `x` itself: `Float64.(x)` and
# `float.(x)` of numbers that are `Float64` already, `real.(x)`, `identity.(x)`.
function _host_dotted(ctx::_JaxContext, args, v::_PyVal)
    ctx.host !== nothing && _host_is_numeric_array(v.T) || return v
    code = replace(v.code, r"^(?:jnp\.(?:asarray|real)\()+" => "")
    for a in args
        _host_is_numeric_array(a.T) && startswith(code, a.code) || continue
        rest = code[nextind(code, 0, length(a.code) + 1):end]
        isempty(rest) || rest[1] in ",)" || continue
        return _host_detached(ctx, a, v)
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
# `code` is one call, not a call followed by more operations.
function _host_one_call(code::AbstractString)
    depth = 0
    for (k, c) in enumerate(code)
        c == '(' && (depth += 1)
        c == ')' && (depth -= 1; depth == 0 && return k == lastindex(code))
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
    completed = _jax_complete_writes(source, names, head -> _jax_call_callee(ctx, head); live,
        memo = _jax_written_arguments(ctx),
        followed = get!(() -> IdDict{Any,Set{Symbol}}(), ctx.mod.helper_names, :followed_stores))
    _jax_each_added(a -> (push!(ctx.host.missed, a); nothing), completed)
    # What a vector of arrays is that comes from outside, is not known here.
    isempty(ctx.host.missed) || _each(values(ctx.locals)) do v
        _host_rows(v.T) && !(v.code in ctx.host.lists) && push!(ctx.host.apart, (v.code, ""))
    end
end
# `lhs = a` or `lhs = view(a, ...)`, one of whose names is read after a store
# through the other: the frame owns `a` first, so that the store reaches both.
function _host_own_shared!(ctx::_JaxContext, lhs)
    for a in ctx.host.missed, (l, _) in a.missed.steps
        l.part === lhs && l.whole !== lhs && l.kind in (:same, :view, :flip) &&
            haskey(ctx.locals, l.whole) || continue
        v = ctx.locals[l.whole]
        _jax_translation_only(v) || !_host_is_numeric_array(v.T) || _host_listed(ctx, v.code) ||
            _host_own!(ctx, l.whole; stores = false)
    end
end
# A store is about to go through local `s`, which is `owned` or else copied
# first. A name that shares its array and is read afterwards has to be one this
# frame writes through too. A parameter becomes one when the caller owns it
# (`_host_function_call` translates again); anything else has no host translation.
function _host_check_names!(ctx::_JaxContext, s::Symbol, owned::Bool)
    h = ctx.host
    for a in h.missed
        a.missed.written === s || continue
        name = first(split(String(a.name), ' '))
        haskey(ctx.locals, Symbol(name)) || continue
        reader = ctx.locals[Symbol(name)]
        any(((l, _),) -> _jax_link_apart(ctx, l, a.missed.through), a.missed.steps) && continue
        # A function reads the array it captured, by the name that has it here.
        captured = isempty(a.missed.steps) ? nothing : first(last(a.missed.steps))
        captured !== nothing && captured.kind === :captured && haskey(ctx.locals, captured.part) && owned &&
            ctx.locals[captured.part].code in h.safe && !_host_apart(ctx, a) && continue
        if name == String(a.name)
            owned && reader.code in h.safe && !_host_apart(ctx, a) && continue
            if reader.code in h.params && !(reader.code in h.safe)
                _host_copying!(h, reader.code, :own)
                continue
            end
        end
        _jax_error("`", a.missed.site, "` writes into an array that `", name, "` shares, and `", name,
                   "` is read afterwards. NumPy keeps the two apart here, so this has no host translation",
                   _jax_where(ctx))
    end
end

function _host_bind!(ctx::_JaxContext, lhs::Symbol, v::_PyVal)
    view, ctx.host.view = ctx.host.view, ""
    v = _jax_closed_binding!(ctx, lhs, v)
    _jax_translation_only(v) && (ctx.locals[lhs] = v; return)
    v.T === Union{} && return
    h = ctx.host
    listed = v.code == "[]" || v.code in h.lists || _host_tuple_vector(v.T)
    owners = _host_owners(ctx, v.T, v.code)
    # A local a loop grows stays a list whatever it is bound to: a fresh one.
    if lhs in h.growing && !listed && _jax_is_array(v.T)
        any(l -> l.code == v.code, values(ctx.locals)) && push!(owners, v.code)
        v, listed = _PyVal("list(" * v.code * ")", v.T, true), true
    end
    name = _host_name!(ctx, lhs)
    if name != v.code
        _jax_emit!(ctx, name * " = " * v.code)
        _host_share!(h, name, any(l -> l.code == v.code, values(ctx.locals)) ? v.code : nothing)
        _host_note_held!(h, name, v.T, v)
        for o in owners, l in values(ctx.locals)
            l.code == o != name || continue
            push!(h.holds, (o, name))
            # `o` may be the same vector. It may grow too.
            _host_is_numeric_array(l.T) && push!(h.holds, (name, o))
        end
    end
    listed ? push!(h.lists, name) : delete!(h.lists, name)
    !listed && v.code in h.maybe ? push!(h.maybe, name) : delete!(h.maybe, name)
    deep = _host_fresh_elements(v.code) || v.code in h.deep
    deep ? push!(h.deep, name) : delete!(h.deep, name)
    flipped = match(r"^jnp\.transpose\(([A-Za-z_][A-Za-z_0-9]*)\)$", v.code)
    deep || _host_fresh(v.code) || v.code in h.safe || !isempty(view) && v.code == view ||
        flipped !== nothing && flipped[1] in h.safe ? push!(h.safe, name) : delete!(h.safe, name)
    _host_note_holder!(h, name, v)
    ctx.locals[lhs] = _PyVal(name, v.T, true, "", "", 0, _jax_symbols(v))
    nothing
end

function _host_assign!(ctx::_JaxContext, lhs, v::_PyVal)
    lhs isa Symbol && return _host_bind!(ctx, lhs, v)
    _jax_translation_only(v) &&
        _jax_error("storing a callable or type in a collection has no host translation", _jax_where(ctx))
    lhs isa Expr && lhs.head === :ref && lhs.args[1] isa Symbol && haskey(ctx.locals, lhs.args[1]) &&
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

# Make local `s` an array this frame may write: a copy, unless it allocated it.
# `stores`: a store through `s` follows.
function _host_own!(ctx::_JaxContext, s::Symbol; stores::Bool = true)
    v = ctx.locals[s]
    owned = v.code in ctx.host.safe
    stores && _host_check_names!(ctx, s, owned)
    owned && return v
    _host_copying!(ctx.host, v.code, :own)
    name = _host_name!(ctx, s)
    _jax_emit!(ctx, name * " = " * v.code * ".copy()")
    _host_share!(ctx.host, name, nothing)
    _host_note_rows!(ctx.host, name, v)
    v.code in ctx.host.lists && push!(ctx.host.lists, name)
    v.code in ctx.host.maybe && push!(ctx.host.maybe, name)
    push!(ctx.host.safe, name)
    ctx.locals[s] = _PyVal(name, v.T, true)
end

# `v` as an array like `target` stores it. NumPy cuts off what an array of integers
# does not hold, where Julia throws an InexactError.
function _host_held(ctx::_JaxContext, target::_PyVal, v::_PyVal)
    E, S = _jax_eltype(target.T), _jax_eltype(v.T)
    E isa Type && S isa Type && isconcretetype(E) && isconcretetype(S) && E <: Integer && S <: Real &&
        !_host_holds(E, S) || return v
    _jax_is_scalar(v.T) ? _PyVal(_host_convert(ctx, v.code, S, E), E, true) : _jax_stored(ctx, E, v)
end

# `A[i] = v`, `d[k] = v`: written in place.
function _host_write!(ctx::_JaxContext, lhs::Expr, v::_PyVal)
    s = lhs.args[1]
    target = ctx.locals[s]
    if target.T isa Type && target.T <: AbstractDict
        length(lhs.args) == 2 || _jax_error("a dictionary key of several indices", _jax_where(ctx))
        key = _jax_expr(ctx, lhs.args[2])
        _jax_emit!(ctx, target.code * "[" * key.code * "] = " * v.code)
        _host_note_held!(ctx.host, target.code, target.T, v)
        return
    end
    target = _host_own!(ctx, s)
    indexed = _jax_index(ctx, target, lhs.args[2:end]; target = true)
    startswith(indexed.code, target.code * "[") ||
        _jax_error("the indexed write `", lhs, "` has no host translation", _jax_where(ctx))
    _jax_emit!(ctx, indexed.code * " = " * _host_held(ctx, target, v).code)
    _host_note_held!(ctx.host, target.code, target.T, v)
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
    owned = v.code in ctx.host.deep
    owned || !(v.code in ctx.host.params) || return _host_deep_copy!(ctx, s, v)
    _host_check_rows!(ctx, s; owned)
    owned ? v : _host_deep_copy!(ctx, s, v)
end
function _host_deep_copy!(ctx::_JaxContext, s::Symbol, v::_PyVal)
    _host_copying!(ctx.host, v.code, :deep)
    name = _host_name!(ctx, s)
    _jax_emit!(ctx, name * " = " * _jax_helper!(ctx, "_rk_deepcopy", _HOST_DEEPCOPY) *
                    "(" * v.code * ")")
    _host_note_rows!(ctx.host, name, v)
    v.code in ctx.host.lists && push!(ctx.host.lists, name)
    v.code in ctx.host.maybe && push!(ctx.host.maybe, name)
    push!(ctx.host.safe, name)
    push!(ctx.host.deep, name)
    # The copy is apart from every name that shared an array with `s`.
    for a in ctx.host.missed, (x, y) in _host_joined_names(ctx, a)
        (x === s) == (y === s) || push!(ctx.host.apart, (name, ctx.locals[x === s ? y : x].code))
    end
    ctx.locals[s] = _PyVal(name, v.T, true)
end
# The pairs of locals that lead from the array a store wrote to the name that misses it.
function _host_joined_names(ctx::_JaxContext, a::_JaxAddedStore)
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
    for a in ctx.host.missed
        s === nothing || a.missed.written === s && a.missed.through || continue
        owned && !_host_apart(ctx, a) && continue
        name = Symbol(first(split(String(a.name), ' ')))
        haskey(ctx.locals, name) || continue
        any(((l, _),) -> _jax_link_apart(ctx, l, a.missed.through), a.missed.steps) && continue
        _jax_error("`", a.missed.site, "` writes into an array that ",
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
    _jax_emit!(ctx, indexed.code * " = " * _host_held(ctx, inner, v).code)
    nothing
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
    walk(ex) = begin
        ex isa Expr || return
        ex.head in (:quote, :inert, :->, :function) && return
        Meta.isexpr(ex, :(=), 2) && Meta.isexpr(ex.args[1], :call) && return
        if (ex.head === :(=) || haskey(_JAX_UPDATING, ex.head)) && length(ex.args) == 2 || _jax_dotted_store(ex)
            target!(ex.args[1], _jax_dotted_store(ex) ? written : assigned)
        end
        _each(walk, ex.args)
    end
    _each(walk, exs)
    assigned, written, nested
end

# The locals `exs` grow in place (`push!(v, x)`, `append!(v, xs)`), also
# through a call that returns them (`push!(sizehint!(v, n), x)`).
const _HOST_GROWING = (:push!, :append!)
function _host_grown(exs)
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
        _jax_error("growing `", s, "`, an array `", t, "` names too, has no host translation: ",
                   "Julia grows the one vector both name, and the host grows a list made of it ",
                   "(build it with `T[]` or `copy` to grow one alone)", _jax_where(ctx))
    end
    _host_copying!(ctx.host, v.code, :list)
    name = _host_name!(ctx, s)
    _jax_emit!(ctx, name * " = list(" * v.code * ")")
    # The list still is the array that a record has, and holds what it did.
    holds, carried = copy(h.holds), name in h.carried
    _host_share!(h, name, nothing)
    union!(h.holds, holds)
    carried && push!(h.carried, name)
    _host_note_rows!(h, name, v)
    delete!(h.apart, (name, ""))
    push!(ctx.host.lists, name)
    delete!(ctx.host.maybe, name)
    push!(ctx.host.safe, name)
    delete!(ctx.host.deep, name)
    ctx.locals[s] = _PyVal(name, v.T, true)
end

# What `push!`/`append!` grows: a list or a set as it is; any other local
# vector made a list first (`_host_listify!`), also one a call returns as
# itself (`sizehint!(v, n)`); a temporary (`vcat(a, b)`, a slice), a fresh
# list of its entries, which the call returns grown.
function _host_grown_target!(ctx::_JaxContext, f, ex)
    s, c = _host_target(ctx, ex)
    c.T isa Type && c.T <: AbstractSet && return c
    s === nothing || _host_grows!(ctx, s, c.code)
    c.code in ctx.host.lists && return c
    if s !== nothing
        push!(ctx.host.growing, s)
        return _host_listify!(ctx, s)
    end
    ex isa Expr && ex.head in (:ref, :.) &&
        _jax_error("`", f, "` onto `", ex, "`, an element of a collection, has no host ",
                   "translation", _jax_where(ctx))
    _jax_is_array(c.T) && _jax_rank(c.T) == 1 ||
        _jax_error("`", f, "` onto a `", c.T, "` has no host translation", _jax_where(ctx))
    # `push!(first(rows), x)` and `push!(get!(d, k, v), x)` grow what `rows` and `d` hold.
    owners = _host_owners(ctx, c.T, c.code)
    isempty(owners) || _host_growth_error(ctx, ex, first(owners))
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
    for s in sort!(collect(_host_grown(bodies)))
        push!(ctx.host.growing, s)
        haskey(ctx.locals, s) || continue
        v = ctx.locals[s]
        _jax_translation_only(v) || v.T isa Type && v.T <: Union{AbstractSet,AbstractDict} ||
            _host_listify!(ctx, s)
    end
    assigned, written, nested = _host_targets(bodies)
    for s in sort!(collect(union(assigned, written)))
        if haskey(ctx.locals, s)
            v = ctx.locals[s]
            _jax_translation_only(v) && continue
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
                ctx.locals[s] = _PyVal(name, v.T, true)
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
# Those a loop's body leaves: one it declares `local` was another variable there.
function _host_loop_locals(ctx::_JaxContext, before, body)
    after, own = _host_outer_locals(ctx, before), _jax_declared_locals!(Set{Symbol}(), body)
    _each(n -> haskey(before, n) && (after[n] = before[n]), own)
    after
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
_host_jump(ctx::_JaxContext, keyword) = (_jax_emit!(ctx, keyword); _PyVal("None", Union{}, true))

# One arm of a conditional: its statements one level in; `result`, when given,
# takes its value. Returns its value's type.
function _host_arm!(ctx::_JaxContext, build, result::AbstractString)
    ctx.scope.indent += 1
    ctx.host.depth += 1
    n = length(ctx.scope.lines)
    T = try
        v = build()
        !isempty(result) && _jax_translation_only(v) &&
            _jax_error("returning a callable or type from a conditional has no host translation",
                       _jax_where(ctx))
        isempty(result) || v.T === Union{} || _jax_emit!(ctx, result * " = " * v.code)
        v.T
    finally
        length(ctx.scope.lines) == n && _jax_emit!(ctx, "pass")
        ctx.scope.indent -= 1
        ctx.host.depth -= 1
    end
    T
end

_host_join(A, B) = A === B ? A : A === Union{} ? B : B === Union{} ? A :
    promote_type(_jax_typeof_T(A), _jax_typeof_T(B))
_jax_typeof_T(@nospecialize(T)) = T isa Type ? T : Any

# An `if` (`value`: its value is used).
function _host_if(ctx::_JaxContext, ex, value::Bool)
    condition = _jax_expr(ctx, ex.args[1])
    condition.code in ("True", "False") && return _host_decided_if(ctx, ex, condition, value)
    _host_prepare!(ctx, ex.args[2:end]; conditional = true)
    before = copy(ctx.locals)
    values = Set(keys(ctx.scope.values))
    result = value ? _jax_fresh(ctx, :value) : ""
    arm(body) = value ? () -> _jax_expr(ctx, body) :
        () -> (_jax_effect(ctx, body); _PyVal("None", Nothing, true))
    facts = _host_facts(ctx.host)
    _jax_emit!(ctx, "if " * condition.code * ":")
    T1 = _host_arm!(ctx, arm(ex.args[2]), result)
    after_then = copy(ctx.locals)
    facts_then = _host_facts(ctx.host)
    _host_restore!(ctx, before, values)
    _host_join_facts!(ctx.host, facts, facts; owned = true)
    T2 = Nothing
    if length(ex.args) >= 3 || value
        _jax_emit!(ctx, "else:")
        T2 = length(ex.args) >= 3 ? _host_arm!(ctx, arm(ex.args[3]), result) :
            _host_arm!(ctx, () -> _PyVal("None", Nothing, true), result)
    end
    after_else = copy(ctx.locals)
    _host_join_facts!(ctx.host, facts_then, _host_facts(ctx.host); owned = true)
    _host_restore!(ctx, before, values)
    for (s, v) in before
        ctx.locals[s] = _PyVal(v.code, _host_join(after_then[s].T, after_else[s].T), true)
    end
    # An arm may have bound a local to an input: it is no longer known to be
    # this frame's allocation or a list.
    for s in first(_host_targets(ex.args[2:end]))
        haskey(ctx.locals, s) || continue
        delete!(ctx.host.safe, ctx.locals[s].code)
        delete!(ctx.host.deep, ctx.locals[s].code)
    end
    value ? _PyVal(result, _host_join(T1, T2), true) : _PyVal("None", Nothing, true)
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
    before = copy(ctx.locals)
    values = Set(keys(ctx.scope.values))
    result = _jax_fresh(ctx, :value)
    _jax_emit!(ctx, "if " * condition.code * ":")
    T1 = _host_arm!(ctx, then_build, result)
    _host_restore!(ctx, before, values)
    _jax_emit!(ctx, "else:")
    T2 = _host_arm!(ctx, else_build, result)
    _host_restore!(ctx, before, values)
    _PyVal(result, _host_join(T1, T2), true)
end

# `a && b`, `a || b`: the right side runs only when Julia's does.
function _host_short_circuit(ctx::_JaxContext, ex, is_or::Bool)
    a = _jax_expr(ctx, ex.args[1])
    # A left side decided while emitting is the value, or runs the right side
    # alone.
    a.code == (is_or ? "True" : "False") && return a
    a.code == (is_or ? "False" : "True") && return _jax_expr(ctx, ex.args[2])
    b, lines = _host_capture(() -> _jax_expr(ctx, ex.args[2]), ctx)
    _jax_translation_only(b) &&
        _jax_error("returning a callable or type from a conditional has no host translation",
                   _jax_where(ctx))
    isempty(lines) && b.T !== Union{} &&
        return _PyVal(_py_infix(is_or ? "or" : "and", [a.code, b.code]), _host_join(Bool, b.T), true)
    name = _jax_fresh(ctx, :condition)
    _jax_emit!(ctx, name * " = " * a.code)
    _jax_emit!(ctx, (is_or ? "if not " : "if ") * name * ":")
    _host_emit_lines!(ctx, lines, 1)
    b.T === Union{} || _jax_emit!(ctx, "    " * name * " = " * b.code)
    isempty(lines) && b.T === Union{} && _jax_emit!(ctx, "    pass")
    _PyVal(name, b.T === Union{} ? Bool : _host_join(Bool, b.T), true)
end

# A domain check: raises when the program runs on values that fail it.
function _host_check(ctx::_JaxContext, valid::_PyVal, message::AbstractString)
    _jax_emit!(ctx, "if not np.all(" * valid.code * "):")
    _jax_emit!(ctx, "    raise ValueError(" * message * ")")
    _PyVal("None", Nothing, true)
end

function _host_let(ctx::_JaxContext, ex)
    bindings, body = ex.args
    before = copy(ctx.locals)
    shadowed = Set{Symbol}()
    for binding in (bindings isa Expr && bindings.head === :block ? bindings.args : Any[bindings])
        binding isa LineNumberNode && continue
        binding isa Symbol && continue
        binding isa Expr && binding.head === :(=) && binding.args[1] isa Symbol ||
            _jax_error("the let binding `", binding, "` has no host translation", _jax_where(ctx))
        s = binding.args[1]
        v = _jax_expr(ctx, binding.args[2])
        # A let binding is a new local, whatever an outer one is called.
        delete!(ctx.locals, s)
        push!(shadowed, s)
        _host_bind!(ctx, s, v)
    end
    result = _jax_bind!(ctx, :let_value, _jax_expr(ctx, body))
    for (s, v) in before
        ctx.locals[s] = s in shadowed ? v : get(ctx.locals, s, v)
    end
    for s in collect(keys(ctx.locals))
        haskey(before, s) || delete!(ctx.locals, s)
    end
    result
end

# --- loops ----------------------------------------------------------------------------

# The header of one iteration specification (`i = 1:n`, `(i, v) = enumerate(x)`),
# with its targets bound as locals.
function _host_iteration!(ctx::_JaxContext, spec)
    spec isa Expr && spec.head in (:(=), :in) && length(spec.args) == 2 ||
        _jax_error("the iteration `", spec, "` has no host translation", _jax_where(ctx))
    lhs, iter = spec.args
    iterable, E = _host_iterable(ctx, iter)
    written = ctx.host !== nothing && _host_reads_written(ctx.host, iterable)
    targets = _host_targets!(ctx, lhs, E; written)
    ctx.host === nothing || _host_note_elements!(ctx, lhs, iterable)
    "for " * targets * " in " * iterable
end

# The Python iterable of `iter` and its element type.
function _host_iterable(ctx::_JaxContext, iter)
    if iter isa Expr && iter.head === :call
        f = iter.args[1] isa Symbol && _jax_has_local(ctx, iter.args[1]) ? nothing :
            _jax_resolve(ctx, iter.args[1])
        args = iter.args[2:end]
        if f === Colon() && length(args) == 2
            lo, hi = _jax_expr(ctx, args[1]), _jax_expr(ctx, args[2])
            _each(v -> _jax_python_value(ctx, v), (lo, hi))
            return "range(" * lo.code * ", " * _jax_plus_one(hi) * ")", Int
        elseif f === Colon() && length(args) == 3
            lo, step, hi = (_jax_expr(ctx, a) for a in args)
            _each(v -> _jax_python_value(ctx, v), (lo, step, hi))
            stop = "(" * hi.code * ") + (1 if " * step.code * " > 0 else -1)"
            return "range(" * lo.code * ", " * stop * ", " * step.code * ")", Int
        elseif f === eachindex && length(args) > 1
            n = _jax_eachindex_length(ctx, [_host_raw(ctx, a) for a in args])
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
            parts = [_host_iterable(ctx, a) for a in args]
            return "zip(" * join(first.(parts), ", ") * ")", Tuple{last.(parts)...}
        elseif f === reverse && length(args) == 1
            x, E = _host_iterable(ctx, args[1])
            return "reversed(list(" * x * "))", E
        end
    end
    x = _host_raw(ctx, iter)
    _host_iterable_value(ctx, x)
end

function _host_iterable_value(ctx::_JaxContext, x::_PyVal)
    _jax_python_value(ctx, x)
    T = x.T
    T isa Type && T <: Base.Iterators.Zip && return x.code, eltype(T)
    if T isa Type && T <: Iterators.ProductIterator
        helper = _jax_helper!(ctx, "_rk_product_rows", _HOST_PRODUCT_ROWS)
        return helper * "(" * x.code * ")", eltype(T)
    end
    T isa Type && T <: AbstractDict && return x.code * ".items()", Tuple{Base.keytype(T),Base.valtype(T)}
    T isa Type && T <: Tuple && return x.code, promote_type(fieldtypes(T)...)
    T isa Type && T <: AbstractArray && ndims(T) > 1 &&
        return "np.ravel(" * x.code * ", order=\"F\")", eltype(T)
    T isa Type && T <: AbstractSet &&
        _jax_error("iterating a `", T, "` has no host translation: Julia iterates a set in ",
                   "its hash order, which a Python set does not follow", _jax_where(ctx))
    T isa Type && T <: AbstractArray || T isa Type && T <: AbstractRange ||
        _jax_error("iterating a `", T, "` has no host translation", _jax_where(ctx))
    x.code, eltype(T)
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
function _host_loop_body!(ctx::_JaxContext, body)
    _jax_hide_body_locals!(ctx, body)
    _host_growing_pass!(() -> _host_body!(ctx, body), ctx)
    _host_check_rows!(ctx, nothing; owned = true)
end

function _host_for(ctx::_JaxContext, ex)
    binding, body = ex.args
    specs = binding isa Expr && binding.head === :block ?
        Any[a for a in binding.args if !(a isa LineNumberNode)] : Any[binding]
    _host_prepare!(ctx, Any[body])
    before = copy(ctx.locals)
    facts = _host_facts(ctx.host)
    indent = ctx.scope.indent
    try
        for spec in specs
            _jax_emit!(ctx, _host_iteration!(ctx, spec) * ":")
            ctx.scope.indent += 1
        end
        _host_loop_body!(ctx, body)
    finally
        ctx.scope.indent = indent
    end
    # The outer locals keep their names; the body's own end with it. The
    # loop runs its body any number of times, none included.
    after = _host_loop_locals(ctx, before, body)
    empty!(ctx.locals); merge!(ctx.locals, after)
    _host_join_facts!(ctx.host, facts, _host_facts(ctx.host); owned = true)
    _PyVal("None", Nothing, true)
end

function _host_while(ctx::_JaxContext, ex)
    condition_ex, body = ex.args
    _host_prepare!(ctx, Any[condition_ex, body])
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
    facts = _host_facts(ctx.host)
    ctx.scope.indent += 1
    try
        _host_loop_body!(ctx, body)
    finally
        ctx.scope.indent -= 1
    end
    after = _host_loop_locals(ctx, before, body)
    empty!(ctx.locals); merge!(ctx.locals, after)
    _host_join_facts!(ctx.host, facts, _host_facts(ctx.host); owned = true)
    _PyVal("None", Nothing, true)
end

# --- comprehensions, generators, do-blocks -------------------------------------------

# A nested function over `params` (Julia names, of `types`) whose body `build`
# translates, in a frame of its own. Returns its name and its value's type.
function _host_nested_function!(ctx::_JaxContext, hint, params::Vector{Symbol}, types, build)
    name = _jax_fresh(ctx, hint)
    outer = ctx.scope
    inner = _JaxScope(outer)
    inner.indent = outer.indent + 1
    names = [_jax_identifier(inner.used, p) for p in params]
    saved = (copy(ctx.locals), ctx.host)
    if saved[2] !== nothing
        # The lists and arrays of the frame around it stay what they are here.
        h, host = saved[2], _HostState(Set{String}(names); in_function = true)
        union!(host.lists, h.lists); union!(host.maybe, h.maybe)
        _host_inside!(host, h)
        host.views = h.views
        host.missed = h.missed
        ctx.host = host
    end
    ctx.scope = inner
    v = try
        for (p, n, T) in _zip(params, names, types)
            ctx.locals[p] = _PyVal(n, T, true)
        end
        _jax_python_value(ctx, _host_read(ctx, build()))
    finally
        ctx.scope = outer
        empty!(ctx.locals); merge!(ctx.locals, saved[1])
        ctx.host = saved[2]
    end
    push!(outer.lines, "    "^outer.indent * "def " * name * "(" * join(names, ", ") * "):")
    append!(outer.lines, inner.lines)
    v.T === Union{} || push!(outer.lines, "    "^inner.indent * "return " * v.code)
    # `element(` stands for what the function gives back (`_host_held_names!`).
    ctx.host === nothing || _jax_is_scalar(v.T) || _host_is_numeric_array(v.T) && _jax_rank(v.T) != 1 ||
        _each(n -> push!(ctx.host.holds, (name * "(", n)), _host_held_names!(Set{String}(), ctx.host, v.code))
    name, v.T
end

# The clauses of a generator (`for i in r if c`), its element's Python
# expression and type. Iterables after the first must be expressions.
function _host_generator(ctx::_JaxContext, gen::Expr; column_major::Bool = false)
    gen.head === :flatten && return _host_flat_generator(ctx, gen)
    body = gen.args[1]
    specs = Any[gen.args[2:end]...]
    condition = nothing
    if length(specs) == 1 && specs[1] isa Expr && specs[1].head === :filter
        condition = specs[1].args[1]
        specs = Any[specs[1].args[2:end]...]
    end
    before = copy(ctx.locals)
    clauses = String[]
    bound = Symbol[]
    try
        for (k, spec) in enumerate(specs)
            header, lines = _host_capture(() -> _host_iteration!(ctx, spec), ctx)
            k == 1 ? _host_emit_lines!(ctx, lines) : isempty(lines) ||
                _jax_error("a generator whose inner range needs statements has no host ",
                           "translation", _jax_where(ctx))
            push!(clauses, header)
            append!(bound, _host_target_symbols(spec.args[1]))
        end
        if column_major && length(specs) > 1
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
function _host_inline_or_function(ctx::_JaxContext, hint, bound::Vector{Symbol}, ex)
    v, lines = _host_capture(() -> _jax_expr(ctx, ex), ctx)
    _jax_python_value(ctx, v)
    isempty(lines) && return v.code, v.T
    names = [ctx.locals[s].code for s in bound]
    types = Any[ctx.locals[s].T for s in bound]
    fname, T = _host_nested_function!(ctx, hint, bound, types, () -> _jax_expr(ctx, ex))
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
function _host_generator_reduce(ctx::_JaxContext, f, gen::Expr, kwargs)
    element, clauses, E, _ = _host_generator(ctx, gen)
    R = f in (any, all) ? Bool : _jax_reduced_type(f, E)
    # Julia adds a `Bool` or a narrow integer as the wider integer it sums to;
    # Python's `sum` of NumPy's narrow integers would wrap around.
    f === sum && R !== E && (element = "int(" * element * ")")
    # As `sum(x; init)` of an array (`_jax_entries_beside_init`).
    starts = Dict(k => _jax_expr(ctx, v) for (k, v) in kwargs if k === :init)
    _jax_float_type() === Float64 && E === Float32 && any(v -> v.T === Float64, values(starts)) &&
        (element = "np.float64(" * element * ")")
    entries = "[" * element * " " * clauses * "]"
    # Julia has no value for `sum` and `prod` of nothing; Python gives 0 and 1.
    some = f in (sum, prod) && !any(kw -> first(kw) === :init, kwargs)
    some && (entries = _jax_helper!(ctx, "_rk_some_entries", _HOST_SOME_ENTRIES) * "(" * entries * ")")
    # Python's `max` and `min` skip a NaN that is not their first entry.
    code = f === prod ? "np.prod(" * entries * ")" :
        f in (maximum, minimum) && E isa Type && E <: AbstractFloat ?
            (f === maximum ? "np.max(" : "np.min(") * entries * ")" :
        some ? "sum(" * entries * ")" :
        _HOST_REDUCTIONS[f] * "(" * element * " " * clauses * ")"
    result = _PyVal(code, R, true)
    for (k, v) in kwargs
        k === :init && f in (sum, prod) ||
            _jax_error("the keyword `", k, "` of `", f, "` over a generator", _jax_where(ctx))
        init = starts[k]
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
    s === nothing || (_host_grows!(ctx, s, c.code); c = _host_listify!(ctx, s))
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

# Calls that read a collection in place; `nothing` for any other.
function _host_call(ctx::_JaxContext, f, positional, kwargs)
    if f in (sort, sort!, sortperm) && length(positional) == 1 && first.(kwargs) == [:by]
        return _host_sort_by(ctx, f, positional[1], _jax_expr(ctx, last(only(kwargs))))
    end
    isempty(kwargs) || return nothing
    if length(positional) == 1 && (f === collect || f isa Type && (f <: AbstractDict || f <: AbstractSet))
        ex = only(positional)
        if ex isa Expr && ex.head === :generator
            body = ex.args[1]
            if f isa Type && f <: AbstractDict && body isa Expr && body.head === :call && body.args[1] === :(=>)
                ex = Expr(:generator, Expr(:tuple, body.args[2:end]...), ex.args[2:end]...)
            end
            element, clauses, E, _ = _host_generator(ctx, ex)
            v = _host_collected("[" * element * " " * clauses * "]", E)
            return f === collect ? v : _host_construct(ctx, f, [v])
        elseif f === collect && ex isa Expr && ex.head === :call &&
               ex.args[1] in (:keys, :values, :pairs)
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
            code = c.T isa Type && c.T <: AbstractSet ?
                (f === push! ? ".add(" * _host_set_key(ctx, v) * ")" :
                 ".update(" * _host_set_keys(ctx, v) * ")") :
                (f === push! ? ".append(" : ".extend(") * v.code * ")"
            _jax_emit!(ctx, _py_atom(c.code) * code)
            _host_note_held!(ctx.host, c.code, c.T, v; entries = f === append!)
            isempty(ctx.host.missed) || !_host_rows(c.T) || !_host_stacks(v.code) ||
                _each(m -> push!(ctx.host.apart, (c.code, String(m))), _py_names(v.code))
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
    f === get! || return v
    _host_note_held!(ctx.host, c.code, c.T, default)
    v = _jax_bind!(ctx, :value, v)
    _jax_is_scalar(v.T) || push!(ctx.host.holds, (c.code, v.code))
    v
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
    indices[1] === :(:) && return _PyVal("list(" * x.code * ")", T, true)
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
    s = isempty(positional) ? nothing : positional[1]
    s isa Symbol && haskey(ctx.locals, s) && _host_listed(ctx, ctx.locals[s].code) ||
        return nothing
    c = ctx.locals[s]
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
        value = _host_tuple_order(ctx, f === sort! ? :sort : :unique, c)
        return _host_rewrite_value!(ctx, s, c, value)
    end
    helper = _host_order_helper!(ctx, f === sort! ? :sort : :unique)
    s === nothing && return _PyVal(helper * "(" * _host_read(ctx, c).code * ")", Vector{E}, true)
    if c.code in ctx.host.lists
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
function _host_plate(ctx::_JaxContext, recipe::Recipe, op::_AuthoredPlateOp{K,A}, inputs;
                     split = nothing) where {K,A}
    body = op.kernel.plan
    inputs = [i in A ? v : _jax_stored_entries(ctx, v) for (i, v) in enumerate(inputs)]
    inputs = [!(i in A) && _jax_numeric_tuple(v.T) ?
              _PyVal("np.stack(" * v.code * ")", Vector{eltype(v.T)}, true) : v
              for (i, v) in enumerate(inputs)]
    mapped = Bool[!(i in A) && _jax_is_array(v.T) for (i, v) in enumerate(inputs)]
    any(mapped) || _jax_error("a plate without a batched array argument", _jax_where(ctx))
    ranks = _unique(_jax_rank(inputs[i].T) for i in eachindex(inputs) if mapped[i])
    ranks == [1] || _jax_error("a plate over arrays of rank ", join(string.(ranks), ", "),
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
    sources = [inputs[i].code for i in eachindex(inputs) if mapped[i]]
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
function _host_scan(ctx::_JaxContext, recipe::Recipe, op::_AuthoredScanOp{K,A,I,H},
                    inputs) where {K,A,I,H}
    body = op.kernel.plan
    iterated = [i for i in 2:length(inputs) if !(i in A)]
    shared = [i for i in 2:length(inputs) if i in A]
    order = [1; iterated; shared]
    types = Any[inputs[1].T; [eltype(inputs[i].T) for i in iterated]; [inputs[i].T for i in shared]]
    closed = Any[nothing; fill(nothing, length(iterated));
                 [_jax_closed_callable(inputs[i]) for i in shared]]
    step, wants, _ = _jax_plan_function!(ctx, :step, body, types; closed)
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
function _host_function_input!(scope, params, passed, hint, v::_PyVal)
    _host_function_input!(scope, params, passed, hint, v, v.T)
end
function _host_function_input!(scope, params, passed, hint, v::_PyVal, T)
    if T isa Type && T <: Function && Base.issingletontype(T)
        return _PyVal(v.code, _JaxCallable(T.instance), true)
    end
    type = _jax_type_of_value(v)
    type === nothing || return _PyVal(v.code, _JaxCallable(type), true)
    name = _jax_identifier(scope.used, hint)
    push!(params, name)
    push!(passed, v)
    _PyVal(name, T, true, "", "", 0, _jax_symbols(v))
end
function _host_function_input!(scope, params, passed, hint, v::_PyVal, T::_JaxCallable)
    T.f isa _HostLocalFunction && !isempty(T.f.captures) &&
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
    (a.T, _jax_symbols(a))
end
function _host_function_input!(scope, params, passed, hint, v::_PyVal, T::_JaxAggregate)
    fields = [_host_function_input!(scope, params, passed, Symbol(hint, :_, i), a)
              for (i, a) in enumerate(T.fields)]
    _PyVal(v.code, _JaxAggregate(T.T, fields), true)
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
function _host_function_call(ctx::_JaxContext, f, names::Vector{Symbol}, body, mod::Module,
                             args::Vector{_PyVal}, inputs::Vector{_PyVal} = args;
                             kw = Pair{Symbol,_PyVal}[])
    names, body, mod, captures = _jax_function_source(names, body, mod)
    types = Any[_jax_argument_type(a) for a in args]
    frame() = begin
        scope = _JaxScope()
        params, passed = String[], _PyVal[]
        locals = Dict{Symbol,_PyVal}(n => _host_function_input!(scope, params, passed, n, a)
                                    for (n, a) in _zip(names, inputs))
        scope, params, passed, locals
    end
    _, params, passed, _ = frame()
    written = _host_written_arguments(ctx, passed)
    key = (:host_traceable, objectid(f), Tuple(names),
           Tuple(_host_input_key(a) for a in inputs), written)
    name = get(ctx.mod.helper_names, key, nothing)
    if name === nothing
        body = _jax_current_functions(body, names, head -> head isa Symbol && head in names ? nothing :
            captures isa NamedTuple && head isa Symbol && haskey(captures, head) ? getfield(captures, head) :
            _jax_static_callee(mod, head, ()), _jax_written_arguments(ctx); host = true)
        name = _jax_private_identifier(ctx.mod.used, Symbol("_rk_", nameof_or(f), "_np"))
        owned = Dict{String,Symbol}()
        scope, inner, v = nothing, nothing, nothing
        for pass in 1:4
            scope, _, _, locals = frame()
            inner = _JaxContext(ctx.mod, scope, ctx.recipe, mod, locals, captures; caller = ctx)
            h = inner.host = _HostState(Set{String}(params); in_function = true)
            union!(h.params, params)
            union!(h.enclosing, params[collect(Bool, written)])
            for (s, p) in locals
                kind = get(owned, p.code, nothing)
                kind === nothing && continue
                push!(h.safe, p.code)
                kind in (:deep, :deep_list) && push!(h.deep, p.code)
                kind in (:list, :deep_list) && (push!(h.lists, p.code); push!(h.growing, s))
                # A caller's list may come for a vector of numbers it writes.
                kind === :own && _host_is_numeric_array(p.T) && _jax_rank(p.T) == 1 &&
                    push!(h.maybe, p.code)
            end
            _host_note_names!(inner, body, names; live = names)
            # A list it ends with (`unique!(sort!(v))`) leaves as an array.
            v = _host_read(inner, _jax_expr(inner, body))
            all(((p, k),) -> haskey(owned, p) && _host_copy_kind(owned[p], k) === owned[p], h.copied) && break
            pass == 4 && _jax_error("the helper `", f, "` writes its arguments in ways that have ",
                                    "no host translation", _jax_where(ctx))
            for (p, k) in h.copied
                owned[p] = _host_copy_kind(get(owned, p, :own), k)
            end
        end
        _jax_translation_only(v) &&
            _jax_error("returning a callable or type from the host helper `", f,
                       "` has no host translation", _jax_where(ctx))
        lines = String["def " * name * "(" * join(params, ", ") * "):"]
        append!(lines, scope.lines)
        v.T === Union{} || push!(lines, "    return " * v.code)
        push!(ctx.mod.helpers, _host_helper_text(ctx, join(lines, "\n")))
        ctx.mod.helper_names[key] = name
        inferred = if isempty(kw)
            _jax_return_type(f, types)
        else
            KT = NamedTuple{Tuple(first.(kw)),Tuple{(_jax_argument_type(a) for (_, a) in kw)...}}
            _jax_return_type(Core.kwcall, Any[KT, typeof(f), types...])
        end
        T = inferred isa Type && inferred !== Union{} && isconcretetype(inferred) ? inferred :
            foldl((T, value) -> _host_join(T, value.T), inner.host.returns; init = v.T)
        ctx.mod.helper_names[(:host_traceable_type, name)] = T
        returned = v.T === Union{} ? inner.host.returns : [inner.host.returns; v]
        symbols = isempty(returned) ? nothing : _jax_symbols(first(returned))
        all(value -> _jax_symbols(value) == symbols, returned) || (symbols = nothing)
        ctx.mod.helper_names[(:host_traceable_symbols, name)] = symbols
        ctx.mod.helper_names[(:host_traceable_owned, name)] = owned
    end
    T = ctx.mod.helper_names[(:host_traceable_type, name)]
    owned = ctx.mod.helper_names[(:host_traceable_owned, name)]::Dict{String,Symbol}
    passed = [haskey(owned, p) ? _host_mutable_argument!(ctx, f, a, owned[p]) : a
              for (p, a) in _zip(params, passed)]
    symbols = ctx.mod.helper_names[(:host_traceable_symbols, name)]
    _jax_bind!(ctx, :value, _PyVal(name * "(" * _jax_args(passed) * ")", T, true,
                                 "", "", 0, symbols))
end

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
        kind in (:list, :deep_list) && (_host_grows!(ctx, s, l.code); _host_listify!(ctx, s))
        kind in (:deep, :deep_list) && _host_own_deep!(ctx, s)
        kind === :own && _host_own!(ctx, s)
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
# Ragged arrays and arrays of records cross in representations of their own.
_host_only(@nospecialize(T)) = T isa Type &&
    (T <: Union{AbstractString,Symbol,Missing,Nothing} && !(T <: Union{Missing,Nothing}) ||
     _stored_array(T) && !_jax_ragged(T) && eltype(T) isa Type &&
     !(eltype(T) <: Union{Number,Char,Tuple,NamedTuple,AbstractArray}) &&
     _host_dtype(eltype(T)) == "object")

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
            indices.append(base[tags] + np.where(sizes[tags] == 1, 0, local))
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
            if np.any(selector < 1) or np.any(selector > len(lengths)):
                return None
            lengths = lengths[selector - 1]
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
def _rk_row_positions(layout):
    if layout is None:
        return np.zeros(0, dtype=np.int64), StaticInt(0)
    counts, _, width, _ = layout
    return np.flatnonzero(np.arange(max(width, 1)) < counts[:, None]), StaticInt(max(width, 1))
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
    columns = np.arange(width)
    where = np.where(columns < lengths[:, None], offsets[:, None] + columns, len(tags))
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
    for helper in ("StaticInt" => _JAX_STATIC_INT, (_JAX_PREPARED_BOUNDS[k] for (_, k, _) in bounds)...)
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

# Plate recipe `r` split so that `prepare_data` computes the cell recipes
# `hoisted` (ids in the cell's graph): `(; prefix, plate)`, the `prepare_data`
# recipe of their values and the plate reading them as inputs, or `nothing`
# when none of them reads only the plate's data inputs (those whose canonical
# id in `g` is in `dependent`).
function _jax_cell_split(g::Graph, r::Recipe, dependent::Set{ValueId}, hoisted::Set{Int}, mapped;
                         compact::Bool = false, complete_domain::Bool = false)
    op = r.op
    body = op.kernel.plan
    atomic_inputs = typeof(op).parameters[2]
    length(body.have) == length(r.inputs) || return nothing
    cg = body.graph
    data = Bool[canon_id(g, v.id) in dependent for v in r.inputs]
    bound = Set{ValueId}(canon_id(cg, body.have[i].id) for i in eachindex(data) if data[i])
    pre, _, _ = _partial_split(body, bound)
    targets = Recipe[x for x in pre if x.id in hoisted]
    isempty(targets) && return nothing
    target_ids = Set{Int}(x.id for x in targets)
    # The targets and the data-only recipes they read, transitively.
    selected = copy(target_ids)
    needed = Set{ValueId}(canon_id(cg, v.id) for x in targets for v in x.inputs)
    for x in Iterators.reverse(pre)
        x.id in selected && continue
        any(o -> canon_id(cg, o.id) in needed, x.outputs) || continue
        push!(selected, x.id)
        _each(v -> push!(needed, canon_id(cg, v.id)), x.inputs)
    end
    computed = Recipe[x for x in pre if x.id in selected]
    # The rest of the cell, without the recipes only the targets read.
    need = Set{ValueId}(canon_id(cg, v.id) for v in body.want)
    rest = Recipe[]
    for x in Iterators.reverse(body.recipes)
        x.id in target_ids && continue
        any(o -> canon_id(cg, o.id) in need, x.outputs) || continue
        push!(rest, x)
        _each(v -> push!(need, canon_id(cg, v.id)), x.inputs)
    end
    reverse!(rest)
    # The targets' values the rest reads, in order of first use.
    produced = Set{ValueId}(canon_id(cg, o.id) for x in targets for o in x.outputs)
    frontier = Value[]
    seen = Set{ValueId}()
    for v in Iterators.flatten(((v for x in rest for v in x.inputs), body.want))
        cid = canon_id(cg, v.id)
        cid in produced && !(cid in seen) || continue
        push!(seen, cid)
        push!(frontier, get(cg.values, cid, v))
    end
    isempty(frontier) && return nothing
    # The plate's data inputs those recipes read: they run per cell when one
    # of them is iterated, else once, their values passed to every cell whole.
    read = Set{ValueId}(canon_id(cg, v.id) for x in computed for v in x.inputs)
    # An otherwise unused bound axis can broadcast a singleton or make the
    # whole plate empty. Include it when preparation owns the complete domain.
    inputs = Int[i for i in eachindex(data) if data[i] && canon_id(cg, body.have[i].id) in read]
    percell = any(i -> mapped[i], inputs)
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
    prefix = Recipe(_jax_cell_prefix_id(r.id), Tuple(r.inputs[i] for i in (inputs..., domain...)),
                    Tuple(values),
                    _JaxCellPrefix(plan, atomic, percell, shared_outputs, r.id,
                                   Int[x.id for x in targets]),
                    0.0, nothing, false)
    # A cached per-cell result has the same axis as each iterated host
    # operand used to build it. Keep unused axes not represented by that
    # result, so the residual still checks their shape.
    has_mapped_output = length(shared_outputs) < length(frontier)
    kept = Int[i for i in eachindex(r.inputs) if !compact ||
               canon_id(cg, body.have[i].id) in need ||
               !(i in atomic_inputs || has_mapped_output && i in inputs)]
    cell = _partial_subplan(body, Value[body.have[kept]; frontier], body.want, rest)
    kernel = (; plan = cell, host_domain = complete_domain)
    shared = Tuple(k for (k, i) in enumerate(kept) if i in atomic_inputs)
    added = Tuple(length(kept) .+ shared_outputs)
    plate = Recipe(r.id, (Tuple(r.inputs[i] for i in kept)..., values...), r.outputs,
                   _authored_plate_op(kernel, (shared..., added...), op.axis_checks),
                   r.cost, r.cse_key, r.effectful, r.source)
    (; prefix, plate)
end

# `_partial_constants` that also knows the values only `prepare_data`
# computes (`hosted`, by id), which the program's graph does not hold.
function _jax_partial_constants(p::Plan, owned::Set{ValueId}, residual::Vector{Recipe},
                                hosted::Dict{ValueId,Value})
    isempty(hosted) && return _partial_constants(p, owned, residual)
    g = p.graph
    constants = Value[]
    seen = Set{ValueId}()
    for v in Iterators.flatten(((v for r in residual for v in r.inputs), p.want))
        cid = canon_id(g, v.id)
        cid in owned && !(cid in seen) || continue
        push!(seen, cid)
        push!(constants, get(() -> g.values[cid], hosted, cid))
    end
    constants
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
        parts = [_jax_unvisited_shared(ctx, fieldtype(T, i)) for i in 1:fieldcount(T)]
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
        join(string.(ranks), ", "), " whose cell's data-only recipes have no host translation",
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
    sources = [inputs[i].code for i in eachindex(inputs) if mapped[i]]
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
            empty = _jax_unvisited_shared(ctx, T)
            _PyVal("(" * rows.code * "[0]" * field * " if " * rows.code * " else " * empty * ")", T, true)
        else
            _host_collected("[" * row * field * " for " * row * " in " * rows.code * "]", T)
        end
    end
end

# The cell recipes split off by `op` that its host translation's error `e`
# leaves to the functions: those reading the cell recipe that raised it,
# transitively, or all of them when it was raised outside the cell's recipes.
function _jax_cell_refused(mod::_JaxModule, op::_JaxCellPrefix, e::JAXEmissionError)
    path = get(mod.failure_paths, e, Tuple{Plan,Recipe}[])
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
        cell = op.kernel.plan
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
    path = get(mod.failure_paths, e, nothing)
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
    cell = plate_op.kernel.plan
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
    path = get(mod.failure_paths, e, nothing)
    (path === nothing || isempty(path)) && return nothing
    outer, recipe = first(path)
    for (_, (p, _)) in plans
        outer.graph === functions && any(r -> r.id == recipe.id, p.recipes) || continue
        prefix, _, _ = _partial_split(p, Set{ValueId}(), excluded)
        any(r -> r.id == recipe.id, prefix) && return _ConstantHostNeeded(recipe.id, e)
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
    spelled = _kernel_collect_symbols!(Set{Symbol}(), r.source)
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
    ports = collect(Symbol, first(_kernel_split_spec(native)))
    reads = Set(_kernel_free_ports(body, Set(ports)))
    direct = Int[i for i in eachindex(ports) if ports[i] in reads]
    op = _partial_source_op(token, :_rest, [ports[direct]; names], body, mod; form = kernel_sourceop_form(r.op))
    op === nothing && return nothing
    rest = Recipe(r.id, (r.inputs[direct]..., (only(x.outputs) for x in parts)...), r.outputs, op,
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
_jax_graph_copy(g::Graph) = Graph(copy(g.values), copy(g.recipes), copy(g.producers), copy(g.aliases),
                                  g.version, nothing, copy(g.checks))
_jax_on_graph(p::Plan, g::Graph) =
    Plan(g, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)

"""
    _jax_prepare_split(plans, data_ports) -> (; prefix, constants, residual)

The data-only part common to the module's plans (`plans`, function name =>
(plan, WANT)) over the HAVE ports named `data_ports`: the recipes that read
data alone (in an order that computes each after its inputs), the boundary
values the functions read from them, and each function's residual plan over
its remaining ports followed by those values.
"""
function _jax_prepare_split(plans, data_ports, excluded::Set{Int} = Set{Int}(); have_types, keep = (),
                            cells = Dict{Int,Set{Int}}(), host_constants = Set{Int}(),
                            layout = :default, cell_reasons = Dict{Tuple{Int,Int},JAXEmissionError}(),
                            helper_names = Dict{Any,Any}())
    g = _jax_graph_copy(first(plans).second[1].graph)
    split = Dict{Int,Any}()
    plans = [fname => (_jax_split_statements(_jax_on_graph(p, g),
                           Set{ValueId}(canon_id(g, v.id) for v in p.have if v.name in data_ports), excluded,
                           Dict(canon_id(g, v.id) => have_types[v.name] for v in p.have), split), w)
             for (fname, (p, w)) in plans]
    p1 = first(plans).second[1]
    prefix = Recipe[]
    seen_recipes = Set{Int}()
    constants = Value[]
    seen_values = Set{ValueId}()
    boundaries = []
    # The plates whose cells `prepare_data` computes in part (`cells`), split
    # once for every function that has them.
    rewrites = Dict{Int,Any}()
    lane_rewrites = Dict{Int,Any}()
    ad_rewrites = Dict{Int,Any}()
    hosted = Dict{ValueId,Value}()
    for (fname, (p, w)) in plans
        bound = Value[v for v in p.have if v.name in data_ports]
        ids = Set{ValueId}(canon_id(g, v.id) for v in bound)
        # A gather on bound arrays can still be invalid at an unselected
        # position. Keep the row reads with the cell that requests them.
        omit = excluded
        if _has_plate_cells(p)
            p = _cell_row_plan(_jax_error, p, [have_types[v.name] for v in p.have])
            omit = union!(copy(excluded), (r.id for r in p.recipes
                                           if r.op isa Union{_CellProducer,_CellSelection,_CellSum,_PartitionOps}))
        end
        pre, residual, _ = _partial_split(p, ids, omit)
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
            input_types = map(r.inputs) do input
                cid = canon_id(g, input.id)
                T = get(outer.types, cid) do
                    cid in dependent ? _bound_shape_type(outer, input) : valtype(input)
                end
                T === Union{} ? Any : T
            end
            mapped = [!(i in atomic) && !(input_types[i] <: Number) for i in eachindex(r.inputs)]
            complete_domain = all(i -> !mapped[i] || canon_id(g, r.inputs[i].id) in dependent,
                                         eachindex(r.inputs))
            if complete_domain
                # Follow the data-dependent cut inside the cell as well. A
                # shared structural constant belongs to the compiled program.
                body = r.op.kernel.plan
                bound = Set{ValueId}(canon_id(body.graph, port.id)
                    for (port, input) in _zip(body.have, r.inputs)
                    if canon_id(g, input.id) in dependent)
                refused = Set{Int}(id for ((plate, id), _) in cell_reasons if plate == r.id)
                types = Dict{ValueId,Any}()
                for (port, T, iterated) in _zip(body.have, input_types, mapped)
                    types[canon_id(body.graph, port.id)] = iterated ? eltype(T) : _jax_unref(T)
                end
                if layout !== :chains && isempty(body.checks)
                    whole = _jax_on_graph(body, _jax_graph_copy(body.graph))
                    parted = _jax_split_statements(whole, bound, refused, types, Dict{Int,Any}();
                                                   label = first(r.outputs).name)
                    if parted !== whole
                        body = parted
                        r = Recipe(r.id, r.inputs, r.outputs,
                                   _authored_plate_op((; plan = body), atomic, r.op.axis_checks),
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
        boundary = _jax_partial_constants(p, dependent, residual, hosted)
        for v in boundary
            cid = canon_id(g, v.id)
            cid in seen_values && continue
            push!(seen_values, cid)
            push!(constants, v)
        end
        w === nothing || push!(boundaries, (fname, p, w, residual))
    end
    # The data values `keep` names are boundary values too, which
    # `prepare_data` returns although no function reads them (the layout's
    # data-derived positions, read by the caller).
    for name in keep
        cid = canon_id(g, _jax_keep_value(g, name).id)
        found = [o for r in prefix if !(r.op isa _JaxCellPrefix) for o in r.outputs
                 if canon_id(g, o.id) == cid]
        isempty(found) && append!(found, (v for v in p1.have
            if canon_id(g, v.id) == cid && v.name in data_ports))
        v = isempty(found) ? nothing : first(found)
        # The caller refuses it, unless a definition gives a value it reads
        # (`_jax_module_source`).
        v === nothing && throw(_KeepUnavailable(name))
        cid in seen_values && continue
        push!(seen_values, cid)
        push!(constants, v)
    end
    # Only the recipes the boundary values need run in `prepare_data`.
    needed = Set{ValueId}(canon_id(g, v.id) for v in constants)
    kept = Recipe[]
    for r in Iterators.reverse(prefix)
        any(o -> canon_id(g, o.id) in needed, r.outputs) || continue
        push!(kept, r)
        _each(v -> push!(needed, canon_id(g, v.id)), r.inputs)
    end
    prefix = reverse!(kept)
    raw = Value[v for v in p1.have if v.name in data_ports]
    remaining = Value[v for v in p1.have if !(v.name in data_ports)]
    residuals = [fname => (_partial_subplan(p, [remaining; constants], p.want, residual), w)
                 for (fname, p, w, residual) in boundaries]
    left = Recipe[]
    for (_, (p, _)) in plans, r in p.recipes
        r.id in excluded && !any(x -> x.id == r.id, left) && push!(left, r)
    end
    (; prefix, constants, raw, remaining, residuals, excluded = left,
       plan = _partial_subplan(p1, raw, constants, prefix))
end

# A data-only recipe that has no host translation: the JAX functions compute
# it instead.
struct _HostUnsupported <: Exception
    recipe::Int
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
def _rk_record_rows(rows, names):
    # A vector of named tuples as a caller gives it: its rows, each read by `_rk_fields`.
    # Its columns are refused: with as many fields as rows they would pass for rows.
    if hasattr(rows, "keys") or isinstance(rows, tuple) and any(getattr(c, "ndim", 0) for c in rows):
        raise TypeError("a vector of named tuples is given as the list of its rows, each a dict by "
                        "field name or a tuple of the fields (%s), not as its columns" % ", ".join(names))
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
function _host_input!(ctx::_JaxContext, code::AbstractString, @nospecialize(T), path = nothing)
    if T === Char || _stored_array(T) && T <: AbstractArray{Char}
        helper = _jax_helper!(ctx, "_rk_char_input", raw"""
def _rk_char_input(value):
    # Raw character data are single-character Python strings. UInt32 values
    # also accept Julia's packed storage, including malformed UTF-8.
    if isinstance(value, np.uint32):
        return value
    if not isinstance(value, str) or len(value) != 1:
        raise TypeError("a Char input must be one character or its np.uint32 storage")
    return np.uint32(int.from_bytes(value.encode("utf-8", errors="surrogatepass").ljust(4, b"\0"), "big"))
""")
        T === Char && return helper * "(" * code * ")"
        return "(np.asarray(" * code * ") if np.asarray(" * code * ").dtype == np.uint32 else " *
               "np.vectorize(" * helper * ", otypes=[np.uint32])(np.asarray(" * code * ", dtype=object)))"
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
        code = _host_record_rows!(ctx, code, eltype(T))
        E = eltype(T)
        counted = path === nothing ? Symbol[] : [:i]
        helper, _ = _host_nested_function!(ctx, :record, [:row; counted], Any[E; fill(Int, length(counted))], () -> begin
            at = isempty(counted) ? nothing : _host_path(path, Symbol(ctx.locals[:i].code))
            _PyVal(_host_input!(ctx, ctx.locals[:row].code, E, at), E, true)
        end)
        row = _jax_fresh(ctx, :row)
        return _host_input_rows(ctx, code, row, path) do at
            helper * "(" * row * (at === nothing ? "" : ", " * String(last(at))) * ")"
        end
    end
    _jax_is_array(T) && return _host_numbers!(ctx, code, eltype(T), path)
    if T isa Type && T <: Tuple && isconcretetype(T) || _record_struct(T)
        parts = [_host_input!(ctx, _py_atom(code) * "[" * string(k - 1) * "]", fieldtype(T, k),
                              _host_path(path, T <: Tuple ? "[" * string(k - 1) * "]" : "." * String(fieldname(T, k))))
                 for k in 1:fieldcount(T)]
        return "(" * join(parts, ", ") * (length(parts) == 1 ? ",)" : ")")
    end
    T isa Type && T <: Integer && return _host_numbers!(ctx, code, T, path; scalar = true)
    T isa Type && T <: NamedTuple && isconcretetype(T) || return code
    fields = _jax_fresh(ctx, occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", code) ?
                             Symbol(code, :_fields) : :fields)
    _jax_emit!(ctx, fields * " = " * _jax_named_fields!(ctx.mod, code, T))
    parts = [_host_input!(ctx, fields * "[" * string(k - 1) * "]", fieldtype(T, k),
                          _host_path(path, "." * String(fieldname(T, k))))
             for k in 1:fieldcount(T)]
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

# The caller's vector of tuples `E`: named ones are checked to be rows, not columns.
_host_record_rows!(::_JaxContext, code::AbstractString, @nospecialize(E)) = code
_host_record_rows!(ctx::_JaxContext, code::AbstractString, ::Type{E}) where {E<:NamedTuple} =
    isconcretetype(E) ? _jax_module_helper!(ctx.mod, "_rk_record_rows", _JAX_RECORD_ROWS) *
        "(" * code * ", " * _jax_field_names_code(E) * ")" : code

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
        known[v.name] = _PyVal(param, T, true)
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
            v = _jax_expr(ctx, ex)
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
        known[name] = local_val
    end
    ctx.source_module = Main
    for v in p.have
        scope.values[canon_id(p.graph, v.id)] = known[v.name]
    end
    p = _hoist_plan_plates(p, Any[known[v.name].T for v in p.have];
                           output_allowed = _host_hoistable_type)
    for recipe in p.recipes
        try
            _jax_plan_recipe!(ctx, p, recipe)
        catch e
            e isa JAXEmissionError || rethrow()
            recipe.op isa _JaxCellPrefix || throw(_HostUnsupported(recipe.id, e))
            throw(_HostUnsupportedCell(recipe.op.plate,
                                       _jax_cell_refused(mod, recipe.op, e), e))
        end
    end
    values = [_jax_lookup(ctx, p.graph, v) for v in split.constants]
    # A value without a binding's type (`types[i] === nothing`, one only
    # `prepare_data` computes) takes the translation's.
    types = types === nothing ? Any[v.T for v in values] :
        Any[T === nothing ? v.T : T for (v, T) in _zip(values, types)]
    entries = String[]
    for (constant, v, T, name) in _zip(split.constants, values, types, names)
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
                helper * "(" * v.code * ", " * dtype * ", " * store * ")"
            else
                rows = v.code
                if matrices
                    helper = _jax_module_helper!(mod, "_rk_common_columns", _JAX_COMMON_COLUMNS)
                    rows = helper * "(" * join((rows, repr(name), replace(repr(reason), "\\\$" => "\$")), ", ") * ")"
                end
                store * "(" * rows * ", " * dtype * ", " * string(ndims(eltype(T))) * ")"
            end
            suffixes = chains ? ("", "_lengths") : ("", "_lengths", "_flat")
            label = chains ? "_rows" : "_padded"
            outputs = [_jax_fresh(ctx, Symbol(name, isempty(s) ? label : s)) for s in suffixes]
            _jax_emit!(ctx, join(outputs, ", ") * " = " * call)
            append!(entries, (repr(name * s) * ": " * out for (s, out) in _zip(suffixes, outputs)))
        elseif _host_is_numeric_array(T) || T isa Type && T <: AbstractArray{Char}
            push!(entries, "\"" * name * "\": np.asarray(" * v.code * ", dtype=" *
                           _host_dtype(eltype(T)) * ")")
        elseif _jax_traceable_integer(T) && !(name in mod.static_scalars)
            # A prepared integer scalar the functions read only in arithmetic
            # is traced: a NumPy scalar of its dtype, which `PreparedData`
            # packs into that dtype's array (`_JaxPreparedScalar`).
            push!(mod.traced_entries, name)
            push!(entries, "\"" * name * "\": np.asarray(" * v.code * ", dtype=" *
                           _host_dtype(T) * ")[()]")
        elseif T === Char
            push!(entries, "\"" * name * "\": np.uint32(" * v.code * ")")
        elseif T isa Type && T <: Integer
            _host_static_int!(mod)
            push!(entries, "\"" * name * "\": StaticInt(" * v.code * _jax_static_dtype_argument(T) * ")")
        elseif _host_only(T)
            # A string or an array of host values: static (`_host_only`).
            push!(entries, "\"" * name * "\": " * _host_static_value(mod, v.code))
        elseif _jax_is_tuple(T) && _host_static_leaves(mod, name, T)
            # A record whose integer leaves a use needs while tracing returns
            # them as `StaticInt`s (`_JaxPreparedRecord`), and its strings
            # and arrays of host values static (`_host_only`).
            record = _jax_fresh(ctx, Symbol(name, :_record))
            _jax_emit!(ctx, record * " = " * v.code)
            push!(entries, "\"" * name * "\": " * _host_static_record(mod, record, T, name))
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
