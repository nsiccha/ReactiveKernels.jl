# Globals of Julia that are not `const`.
#
# Julia reads such a global at each call, so a module cannot hold its value. It is an
# input: a keyword of the functions whose code reads it, or, in a module with data, an
# input of `prepare_data`, which returns it with the prepared data. The function that reads
# it can be a helper, or a helper's helper. The translation writes a mark where the value is
# read (`_jax_global_code`), and once the module is complete `_jax_thread_globals!` gives
# each helper the parameters for the marks in it and in the helpers it calls.
#
# A `const` global is written as its value. A global that holds a function, a type, a
# module or a kernel decides what the module computes, and stays as it is.

const _PY_GLOBAL_MARK = r"__rk_global_(\w+?)__(?!\w)"
_jax_global_code(key::AbstractString) = "__rk_global_" * key * "__"
# The name of a global in a module's interface, where a function's text could also have a
# local of that name.
const _PY_GLOBAL_KEY = r"__rk_input_(\w+?)__(?!\w)"
_jax_global_key(key::AbstractString) = "__rk_input_" * key * "__"
# A message or a comment names the global.
_jax_without_marks(text::AbstractString) = occursin("__rk_global_", text) ?
    String(replace(text, _PY_GLOBAL_MARK => s"\1")) : String(text)

# A type that a function takes as an input: a number, an array of real numbers, or a tuple
# or named tuple of those.
Base.@nospecializeinfer function _jax_global_takes(@nospecialize(T))
    T isa Type && T !== Union{} || return false
    T <: Union{Tuple,NamedTuple} && return isconcretetype(T) && (fieldcount(T)::Int) > 0 &&
        _all_of(_jax_global_takes, fieldtypes(T))
    T <: AbstractArray && return eltype(T) <: Real
    T <: Number && !Base.issingletontype(T)
end
# A value that decides a method or a branch while the program is translated, and that
# Python cannot pass.
Base.@nospecializeinfer _jax_global_decides(@nospecialize(x)) =
    x isa Union{Nothing,Missing,AbstractString,Char,Symbol,Tuple,NamedTuple,LinearAlgebra.UniformScaling} ||
    !(x isa Union{Function,Type,Module}) && Base.issingletontype(typeof(x)) && isempty(methods(x))

# Whether the translation is to take the globals `_JAX_FIXED_GLOBALS` names as constants
# (`_jax_naming_globals`).
const _JAX_FIXED_GLOBALS = :reactivekernels_jax_fixed_globals
_jax_is_fixed(m::Module, name::Symbol) = _any_of(g -> g.mod === m && g.name === name,
    get(task_local_storage(), _JAX_FIXED_GLOBALS, _JaxGlobal[])::Vector{_JaxGlobal})

# The module whose binding `name` reads in `m`, where that is not `const`; else `nothing`.
function _jax_global_owner(m::Module, name::Symbol)
    _global_isconst(m, name) && return nothing
    owner = something(_binding_holder(m, name), m)
    _jax_is_fixed(owner, name) ? nothing : owner
end

# The global `name` of module `m`, read as a value. `callable` is how lowered code reads one
# (`_jax_global_value`).
function _jax_global_read(ctx::_JaxContext, m::Module, name::Symbol; callable::Bool = false)
    x = getglobal(m, name)
    owner = _jax_global_owner(m, name)
    if owner !== nothing
        _jax_global_takes(typeof(x)) && return _jax_global_input!(ctx, owner, name, typeof(x))
        _jax_global_decides(x) && _jax_error("the global `", name, "` is not `const` and holds a `", typeof(x),
            "`, which JAX cannot take as an input. Declare it `const`", _jax_where(ctx))
    end
    callable ? _jax_global_value(ctx, x, name) : _jax_value(ctx, x, name)
end
# The global where the translation needs its value, as a type's parameter or a callee.
function _jax_global_resolved(ctx::_JaxContext, m::Module, name::Symbol)
    x = getglobal(m, name)
    owner = _jax_global_owner(m, name)
    owner === nothing || !_jax_global_takes(typeof(x)) && !_jax_global_decides(x) ||
        _jax_error("the global `", name, "` is not `const`, and its value decides a type or a method. ",
                   "Declare it `const`", _jax_where(ctx))
    x
end

# The global that is not `const` and that `ex` is, or reads a field of: `P` in `P.a.b`.
function _jax_global_root(ctx::_JaxContext, ex)
    ex isa Symbol && return _jax_has_capture(ctx, ex) ||
        _jax_global_owner(ctx.source_module, ex) === nothing ? nothing : ex
    ex isa GlobalRef && return _jax_global_owner(ex.mod, ex.name) === nothing ? nothing : ex.name
    ex isa Expr && ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode || return nothing
    owner, name = _jax_resolve(ctx, ex.args[1]), ex.args[2].value
    owner isa Module || return _jax_global_root(ctx, ex.args[1])
    _jax_global_owner(owner, name) === nothing ? nothing : name
end
# The field `name` of `x`, the value of `owner`. A struct is no input, so a number in one that
# a global holds would be written as its value.
function _jax_resolved_field(ctx::_JaxContext, owner, x, name::Symbol)
    value = getproperty(x, name)
    _jax_global_takes(typeof(value)) || _jax_global_decides(value) || return value
    root = _jax_global_root(ctx, owner)
    root === nothing || _jax_error("the global `", root, "` is not `const`, and the program reads the field `", name,
        "` of the `", typeof(x), "` in it. Declare it `const`", _jax_where(ctx))
    value
end

function _jax_registered_global!(ctx::_JaxContext, owner::Module, name::Symbol, @nospecialize(T))
    mod = ctx.mod
    for g in mod.globals
        g.mod === owner && g.name === name && return g
    end
    # A function with a local of this name has another one for the global (`_jax_thread_globals!`).
    key = _jax_identifier(union(mod.used, mod.interface), name)
    push!(mod.used, key)
    g = _JaxGlobal(owner, name, key, T, _jax_static_global!(name, T))
    g.static && push!(mod.static_scalars, key)
    push!(mod.globals, g)
    g
end
function _jax_global_input!(ctx::_JaxContext, owner::Module, name::Symbol, @nospecialize(T))
    mod = ctx.mod
    g = _jax_registered_global!(ctx, owner, name, T)
    code = _jax_global_code(g.key)
    ctx.host === nothing || return _PyVal(code, g.T, true)
    if g.T <: Integer
        g.key in mod.static_scalars && return _PyVal(code, g.T, true)
        if mod.prepares && _jax_traceable_integer(g.T)
            push!(mod.dynamic_scalars, g.key)
            return _PyVal(code, g.T, false, "", "", 0, _JaxPreparedScalar([g.key]))
        end
    elseif mod.prepares && _jax_is_tuple(g.T) && _jax_integer_leaves(g.T)
        return _PyVal(code, g.T, false, "", "", 0,
                      _JaxPreparedRecord(g.key, "", mod.static_scalars, mod.dynamic_scalars, false))
    end
    _PyVal(code, g.T)
end

# --- names in `static` that are no input of the program ---------------------------------

const _JAX_STATIC_GLOBALS = :reactivekernels_jax_static_globals
# Whether `static` names the global of type `T`, an integer. The type is noted: the global is
# then known to be read.
Base.@nospecializeinfer function _jax_static_global!(name::Symbol, @nospecialize(T))
    named = get(task_local_storage(), _JAX_STATIC_GLOBALS, nothing)
    named isa Dict{Symbol,Any} && haskey(named, name) || return false
    # Another module's global of this name may be the integer.
    T <: Integer || named[name] !== nothing || (named[name] = T)
    T <: Integer || return false
    named[name] = Int
    true
end
function _jax_with_static_globals(f, names::Vector{Symbol})
    isempty(names) && return f()
    named = _symbol_dict(Any, (n => nothing for n in names))
    result = try
        task_local_storage(f, _JAX_STATIC_GLOBALS, named)
    catch e
        # A mistyped name leaves an integer traced, and the translation can stop for that.
        at = e isa JAXEmissionError ? findfirst(n -> named[n] === nothing, names) : nothing
        at === nothing && rethrow()
        throw(JAXEmissionError("`static` names `" * String(names[at]) * "`, which is not an input of the kernel, " *
            "and no global of that name was read before the translation stopped: " * e.message))
    end
    for n in names
        T = named[n]
        T === nothing && throw(ArgumentError("jax_source: `static` names `$n`, which is not an input of the module"))
        T <: Integer || throw(ArgumentError("jax_source: `static` names `$n`, a `$T`, not an integer"))
    end
    result
end

# --- the failure of a translation that needs a global's value ----------------------------

const _JAX_TRANSLATED_MODULE = :reactivekernels_jax_translated_module
# Note the module being translated, for `_jax_naming_globals`.
_jax_note_module!(mod::_JaxModule) = (noted = get(task_local_storage(), _JAX_TRANSLATED_MODULE, nothing);
    noted isa Base.RefValue{Any} && (noted[] = mod); nothing)

# Translate with `f`. Where that stops, and would not with a global as a constant, the
# message says so.
function _jax_naming_globals(f)
    outer = get(task_local_storage(), _JAX_TRANSLATED_MODULE, nothing)
    noted = outer isa Base.RefValue{Any} ? outer : Ref{Any}(nothing)
    noted[] = nothing
    try
        return task_local_storage(f, _JAX_TRANSLATED_MODULE, noted)
    catch e
        e isa JAXEmissionError && noted[] isa _JaxModule || rethrow()
        found = (noted[]::_JaxModule).globals
        (isempty(found) || occursin("not `const`", e.message)) && rethrow()
        exports(fixed) = try
            task_local_storage(f, _JAX_FIXED_GLOBALS, fixed)
            true
        catch again
            again isa Union{JAXEmissionError,ArgumentError} || rethrow()
            false
        end
        needed = filter(g -> exports([g]), found)
        isempty(needed) && exports(found) && (needed = found)
        isempty(needed) && rethrow()
        names = join(("`" * String(g.name) * "`" for g in needed), ", ", " and ")
        one = length(needed) == 1
        integers = _all_of(g -> g.T <: Integer, needed)
        throw(JAXEmissionError(rstrip(e.message, '.') * ". The global" * (one ? " " : "s ") * names *
            (one ? " is" : " are") * " not `const`, so " * (one ? "it is an input" : "they are inputs") *
            " of the module, and this needs " * (one ? "its value" : "their values") *
            " while JAX traces. Declare " * (one ? "it" : "them") * " `const`" *
            (integers && outer === nothing ? ", or name " * (one ? "it" : "them") * " in `static`" : "")))
    end
end

# `jax_source` of a kernel, with the globals that its one function takes.
function _jax_with_globals(spec; options...)
    noted = Ref{Any}(nothing)
    source = task_local_storage(() -> jax_source(spec; options...), _JAX_TRANSLATED_MODULE, noted)
    inputs = only(source.functions).inputs
    source, filter(g -> _any_of(io -> first(io) == g.key, inputs), (noted[]::_JaxModule).globals)
end

# --- the functions' inputs ---------------------------------------------------------------

_jax_is_global_input(mod::_JaxModule, name::AbstractString) = _any_of(g -> g.key == name, mod.globals)
_jax_marks(text::AbstractString) = Set{String}(m[1] for m in eachmatch(_PY_GLOBAL_MARK, text))
_py_defined(text::AbstractString) = String[m[1] for m in eachmatch(_PY_DEFINITION, _py_unquoted(text))]
# For each of the module's helpers that reads a global, itself or through another helper, the
# keys of those globals, by the names it defines.
function _jax_helper_globals(mod::_JaxModule)
    needs = [_jax_marks(text) for text in mod.helpers]
    pending = findall(!isempty, needs)
    while !isempty(pending)
        j = pop!(pending)
        names = _py_defined(mod.helpers[j])
        for (i, text) in enumerate(mod.helpers)
            i == j || needs[j] ⊆ needs[i] || isempty(_py_reads(text, names)) && continue
            i == j || needs[j] ⊆ needs[i] || (union!(needs[i], needs[j]); push!(pending, i))
        end
    end
    needs
end
# The globals that `text` reads, itself or through the module's helpers.
function _jax_globals_read(mod::_JaxModule, text::AbstractString)
    isempty(mod.globals) && return _JaxGlobal[]
    keys = _jax_marks(text)
    for (helper, needs) in _zip(mod.helpers, _jax_helper_globals(mod))
        needs ⊆ keys || isempty(_py_reads(text, _py_defined(helper))) || union!(keys, needs)
    end
    filter(g -> g.key in keys, mod.globals)
end

# The sentence of a function's docstring about the globals it takes.
function _jax_globals_doc(globals)
    isempty(globals) && return ""
    names = [g.key == String(g.name) ? "`" * g.key * "`" : "`" * g.key * "` (`" * String(g.name) * "` in Julia)"
             for g in globals]
    "\n\n" * join(names, ", ", " and ") * (length(names) == 1 ? " is a global" : " are globals") *
        " of the Julia program that " * (length(names) == 1 ? "is" : "are") * " not constant."
end

# The conversion of an input that is a record or a floating-point number.
function _jax_record_input!(ctx::_JaxContext, param::String, @nospecialize(T), keyed::Bool)
    if _jax_is_tuple(T)
        # A tuple or named-tuple input: its named tuples may be given by
        # field name (prepared data are the tuples `prepare_data` returned),
        # and its array fields, nested records' included, are converted as a
        # top-level input is.
        for depth in 0:(keyed ? -1 : _jax_named_depth(T))
            record = _jax_named_entry!(ctx.mod, param, T, depth)
            record === nothing || _jax_emit!(ctx, param * " = " * record)
        end
        record = _jax_record_entry(param, T)
        record === nothing || _jax_emit!(ctx, param * " = " * record)
    elseif T isa Type && T <: AbstractFloat && !isempty(_jax_input_dtype(T))
        _jax_emit!(ctx, param * " = jnp.asarray(" * param * _jax_input_dtype(T) * ")")
    end
end
# The lines that read the globals `globals` at the start of a function: from its keywords,
# or from the prepared data.
function _jax_global_lines(ctx::_JaxContext, globals, prepared::Bool)
    scope = _JaxScope()
    inner = _JaxContext(ctx.mod, scope, nothing, Main, Dict{Symbol,_PyVal}(), nothing)
    for g in globals
        code, key = _jax_global_code(g.key), _jax_global_key(g.key)
        read = prepared ? "prepared[\"" * g.key * "\"]" : key
        if _jax_is_array(g.T)
            read = "jnp.asarray(" * read * _jax_input_dtype(g.T) * ")"
        elseif g.static && !prepared
            read = _jax_helper!(inner, "_rk_static_input", _jax_static_input()) * "(" * read * ", \"" * g.key * "\")"
        end
        _jax_emit!(inner, code * " = " * read)
        _jax_record_input!(inner, code, g.T, prepared)
    end
    scope.lines
end
_jax_global_parameters(globals) = isempty(globals) ? String[] :
    String["*"; [_jax_global_key(g.key) * ": " * (g.static ? "int" : _jax_annotation(g.T)) for g in globals]]

# An exported function's parameters, and the arguments with which it calls the function that
# computes its value. `inputs` are that function's, of which the first `keyword_from` are
# not prepared data.
function _jax_entry_arguments(mod::_JaxModule, inputs, keyword_from)
    shown = keyword_from === nothing ? filter(io -> !_jax_is_global_input(mod, first(io)), inputs) : inputs[1:keyword_from]
    signature = String[pn * ": " * _jax_annotation(T) for (pn, T) in shown]
    args = String[first(io) for io in shown]
    if keyword_from !== nothing
        push!(signature, "**prepared: ArrayLike")
        push!(args, "**prepared")
    else
        globals = filter(g -> _any_of(io -> first(io) == g.key, inputs), mod.globals)
        append!(signature, _jax_global_parameters(globals))
        append!(args, (_jax_global_key(g.key) * "=" * _jax_global_key(g.key) for g in globals))
    end
    signature, args
end

# `prepare_data`'s `lines` with the globals that its code reads and those that the functions
# take from the prepared data (`returned`) as inputs. Returns the lines and all of them.
function _jax_prepare_globals(mod::_JaxModule, lines::Vector{String}, returned)
    read = _jax_globals_read(mod, join(lines, "\n"))
    globals = filter(g -> g in read || g in returned, mod.globals)
    isempty(globals) && return lines, globals
    head, last_line = lines[1], lines[end]
    prefix = "    return {"
    startswith(last_line, prefix) || error("prepare_data does not end in its dict")
    scope = _JaxScope()
    union!(scope.used, (String(m.match) for m in eachmatch(_PY_NAME, join(lines, "\n"))))
    ctx = _JaxContext(mod, scope, nothing, Main, Dict{Symbol,_PyVal}(), nothing)
    ctx.host = _HostState()
    entries = String[]
    for g in globals
        code = _jax_global_code(g.key)
        _jax_emit!(ctx, code * " = " * _jax_global_key(g.key))
        value = _host_input!(ctx, code, g.T, (g.key,))
        value == code || _jax_emit!(ctx, code * " = " * value)
        g in returned || (_host_input_rank!(ctx, code, g.T); continue)
        entry = _jax_prepared_entry!(ctx, g.key, code, g.T)
        push!(entries, "\"" * g.key * "\": " * something(entry, code))
    end
    parameters = [_jax_global_key(g.key) * ": " * _jax_annotation(g.T) for g in globals]
    inside = chopprefix(last_line, prefix)
    isempty(entries) || inside == "}" || (inside = ", " * inside)
    text = String[_py_with_parameters(head, parameters), lines[2] * _jax_globals_comment(globals)]
    append!(text, scope.lines)
    append!(text, lines[3:end-1])
    push!(text, prefix * join(entries, ", ") * inside)
    text, globals
end
_jax_globals_comment(globals) =
    "\n    # Not constant in the Julia program: " * join((g.key for g in globals), ", ")

# --- the finished module -----------------------------------------------------------------

# `text` with `added` after the arguments in the parentheses from `open` to `close`.
function _py_with_arguments(text::AbstractString, open::Int, close::Int, added)
    inside = rstrip(SubString(text, nextind(text, open), prevind(text, close)))
    separator = isempty(inside) ? "" : endswith(inside, ',') ? " " : ", "
    until = open + ncodeunits(inside)
    text[1:thisind(text, until)] * separator * join(added, ", ") * text[nextind(text, thisind(text, until)):end]
end
# A `def` with the parameters `added` after its own, and before a `**` one. After one with a
# default they are keywords.
function _py_with_parameters(text::AbstractString, added)
    code = _py_unquoted(text)
    open = findfirst('(', code)::Int
    depths = _py_depths(code)
    close = _py_closing(depths, code, open)
    has(c) = _any_of(i -> depths[i] == 1 && codeunit(code, i) == UInt8(c), open:close)
    has('=') && !has('*') && (added = ["*"; added])
    rest = findfirst(r"\*\*\w+", SubString(code, open, close))
    rest === nothing && return _py_with_arguments(text, open, close, added)
    at = open + first(rest) - 1
    text[1:prevind(text, at)] * join(added, ", ") * ", " * text[at:end]
end

# Give each helper the globals it needs, and pass them where it is called. A helper that is
# itself passed on, as to `jax.vmap`, is passed with them.
function _jax_thread_globals!(mod::_JaxModule, bodies::Vector{String}, constant_lines)
    isempty(mod.globals) && return false
    needed = Dict{String,Vector{_JaxGlobal}}()
    defined = map(_py_defined, mod.helpers)
    for (text, names, keys) in _zip(mod.helpers, defined, _jax_helper_globals(mod))
        globals = filter(g -> g.key in keys, mod.globals)
        isempty(globals) && continue
        length(names) == 1 && occursin(Regex("^def " * only(names) * "\\("), text) ||
            _jax_error("the global `", first(globals).name, "`, which is not `const`, in `", first(names),
                       "`, a function that takes no further inputs. Declare it `const`")
        needed[only(names)] = globals
    end
    # The parameters' names in each helper, before the texts change.
    locals(text, globals) = begin
        taken = Set{String}(String(m.match) for m in eachmatch(_PY_NAME, _py_unquoted(text)))
        names = Dict{String,String}()
        for g in globals
            names[g.key] = g.key in taken ? _jax_identifier(union(taken, mod.used), g.key) : g.key
            push!(taken, names[g.key])
        end
        names
    end
    parameters = Dict{String,Dict{String,String}}()
    for (names, text) in _zip(defined, mod.helpers)
        length(names) == 1 && haskey(needed, only(names)) &&
            (parameters[only(names)] = locals(text, needed[only(names)]))
    end
    partial = false
    function threaded(text, own)
        for r in Iterators.reverse(_py_reads(text, keys(needed)))
            name = text[r]
            passed = [parameters[name][g.key] * "=" * _jax_global_code(g.key) for g in needed[name]]
            code, after = _py_unquoted(text), last(r) + 1
            if after <= ncodeunits(code) && codeunit(code, after) == UInt8('(')
                text = _py_with_arguments(text, after, _py_closing(code, after), passed)
            else
                partial = true
                text = text[1:prevind(text, first(r))] * "functools.partial(" * name * ", " * join(passed, ", ") *
                    ")" * text[after:end]
            end
        end
        if own !== nothing
            annotated = occursin(") -> ", first(split(text, '\n'; limit = 2)))
            added = [own[g.key] * (annotated ? ": " * _jax_annotation(g.T) : "")
                     for g in needed[match(r"^def (\w+)", text)[1]]]
            text = _py_with_parameters(text, added)
        end
        text
    end
    named(text, names) = String(replace(text, _PY_GLOBAL_MARK => mark -> names[match(_PY_GLOBAL_MARK, mark)[1]]))
    for (i, names) in enumerate(defined)
        if length(names) == 1 && haskey(needed, only(names))
            own = parameters[only(names)]
            mod.helpers[i] = named(threaded(mod.helpers[i], own), own)
        end
    end
    for i in eachindex(bodies)
        own = locals(bodies[i], mod.globals)
        text = named(threaded(bodies[i], nothing), own)
        text = String(replace(text, _PY_GLOBAL_KEY => s"\1"))
        # A keyword that keeps its name needs no assignment.
        for g in mod.globals
            text = replace(text, "\n    " * g.key * " = " * g.key * "\n" => "\n")
        end
        bodies[i] = text
    end
    # A value computed as the module loads, or a decorator, cannot take an input.
    for text in Iterators.flatten((mod.helpers, bodies, constant_lines)), m in eachmatch(_PY_GLOBAL_MARK, text)
        name = only(g.name for g in mod.globals if g.key == m[1])
        _jax_error("the global `", name, "`, which is not `const`, decides a value that is computed as the module ",
                   "loads. Declare it `const`")
    end
    partial
end
