"""
    ReactiveKernels.Emission

What the source targets (JAX, C++, JavaScript, WebGPU, FlatPPL) share, and what the
core asks of them. A target uses the functions below instead of another
target's, and the core calls a target only through the functions declared
here. What this module exports is declared: it changes only with an entry in the
changelog. The targets still read private structures of the core besides (the
plan, its recipes and operations); those are not declared.

- The code of an operation: [`operation_body`](@ref), [`recorded_lambda`](@ref),
  [`written_operation`](@ref), [`written_generators`](@ref), [`translates_whole_branch`](@ref),
  [`captured_values`](@ref), [`record_module`](@ref), [`has_recorded_source`](@ref).
- Data represented by fields: [`is_record_type`](@ref).
- Reading expressions: [`desugar_do`](@ref), [`call_order`](@ref), [`dotted_keywords`](@ref),
  [`written_comparisons`](@ref), [`without_line_numbers`](@ref),
  [`splice_static_parameters`](@ref), [`binder_names!`](@ref), [`symbols_read!`](@ref).
- Running a translation: [`in_latest_world`](@ref), [`is_internal_function`](@ref),
  [`is_internal_module`](@ref).
- Asked of a target by the stable rewrites: [`translated_value`](@ref),
  [`enclosing_value`](@ref), [`translated_type`](@ref).
- Asked of a [`SplitJudge`](@ref) when a cut is split around its data:
  [`split_input!`](@ref), [`split_read!`](@ref), [`split_prepares`](@ref),
  [`split_bind!`](@ref), [`split_type`](@ref).
- Tables: [`BIT_COUNTS`](@ref), [`FOURIER_KINDS`](@ref).
- Copies: [`deepcopy_code_fields`](@ref).
- Names in written Python: [`python_identifier`](@ref), [`python_parameter`](@ref),
  [`PYTHON_RESERVED`](@ref).
- Requests: [`emit`](@ref) is the one place every request for code passes; a
  target answers it with methods of [`emission`](@ref) for its own
  [`Target`](@ref) and makes itself known with [`register_target!`](@ref);
  [`has_target`](@ref) says whether it is loaded.
"""
module Emission

import RuntimeGeneratedFunctions
import ..ReactiveKernels
import ..ReactiveKernels: _KernelSource, _KernelSourceOp, _KernelSplit, _KernelReduction, _KernelBranch, _NoKernelSource,
    _PrecompileWarmFunction, _program_expression, _has_generator, _source_symbols!, _spelled_parameter_name,
    _embedded_originals, _helper_unpack_scope, _kernel_endpoint_source_module, _rw_count!, _rw_substitute,
    _broadcast_operator_callee, _julia_own_module, _rk_repository_module, _stable_generated_name, _source_record, _source_native, _each, _lowering_gensym,
    _symbol_dict, _symbol_haskey, _tuple, _vector, _zip, _only_reads_a_name

export operation_body, recorded_lambda, written_operation, written_generators, translates_whole_branch, captured_values, record_module,
    is_record_type, has_recorded_source,
    desugar_do, call_order, dotted_keywords, written_comparisons, without_line_numbers,
    splice_static_parameters, binder_names!, symbols_read!,
    in_latest_world, is_internal_function, is_internal_module,
    translated_value, enclosing_value, translated_type,
    SplitJudge, split_input!, split_read!, split_prepares, split_bind!, split_type,
    BIT_COUNTS, FOURIER_KINDS, deepcopy_code_fields,
    PYTHON_RESERVED, python_identifier, python_parameter,
    Target, MissingTargetError, register_target!, has_target, emit, emission

# --- names --------------------------------------------------------------------

"""
    PYTHON_RESERVED

The Python keywords, builtins and module names a written identifier must not take.
"""
const PYTHON_RESERVED = Set{String}(split("""
    False None True and as assert async await break class continue def del elif
    else except finally for from global if import in is lambda nonlocal not or
    pass raise return try while with yield jax jnp jsp lax np math tuple list dict len
    range sum min max abs str int float bool print type object id iter next map zip
    all any round pow filter sorted set""" ))

"""
    python_identifier(used::Set{String}, hint) -> String

A Python identifier spelled after `hint` that is neither reserved nor in `used`,
and that is added to `used`. It follows the program's structure alone, so one
declaration gives one text.
"""
function python_identifier(used::Set{String}, hint)
    text = replace(_stable_generated_name(hint), r"[^A-Za-z0-9_]" => "_")
    text = replace(text, r"_+" => "_")
    text = strip(text, '_')
    isempty(text) && (text = "v")
    isdigit(first(text)) && (text = "v_" * text)
    text in PYTHON_RESERVED && (text *= "_")
    candidate = text
    n = 1
    while candidate in used
        n += 1
        candidate = string(text, "_", n)
    end
    # Always a `String`, never the `SubString` that `strip` returns.
    name = String(candidate)::String
    push!(used, name)
    name
end

"""
    python_parameter(used::Set{String}, name; stable = true) -> String

An input's Python name: its own when that is a free identifier, so that
`prepare_data(**data)` takes the data's own keys, else a
[`python_identifier`](@ref). `stable = false` takes `name` as it is spelled.
"""
function python_parameter(used::Set{String}, name; stable::Bool = true)
    text = stable ? _stable_generated_name(name) : String(Symbol(name))
    if occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", text) && !(text in PYTHON_RESERVED) && !(text in used)
        push!(used, text)
        return text
    end
    python_identifier(used, name)
end

# --- requests -----------------------------------------------------------------

"""
    Target

A language ReactiveKernels writes code for. The package that writes it owns a
subtype, answers requests with methods of [`emission`](@ref) for that subtype,
and calls [`register_target!`](@ref) when it loads.
"""
abstract type Target end

"""
    emission(target, request, program...; options...)

What `target` answers to `request`, a public function of ReactiveKernels such as
[`jax_source`](@ref ReactiveKernels.jax_source), for `program`. A target adds a
method for its own type, for example
`Emission.emission(::MyTarget, ::typeof(cpp_header), plan::Plan; name = :kernel)`.
Only [`emit`](@ref) calls it.
"""
function emission end

# The public targets, by the name `emit` takes: how a message names the target
# and the package that has it.
const PACKAGES = (jax = ("JAX", "ReactiveKernelsJAX"), cpp = ("C++", "ReactiveKernelsCpp"),
                  js = ("JavaScript", "ReactiveKernelsJS"),
                  wgsl = ("WebGPU", "ReactiveKernelsWGSL"), flatppl = ("FlatPPL", "ReactiveKernelsFlatPPL"))

"""
    MissingTargetError(name, request)

`request` needs the target `name`, whose package is not loaded.
"""
struct MissingTargetError <: Exception
    name::Symbol
    request::Symbol
end
function Base.showerror(io::IO, e::MissingTargetError)
    print(io, "MissingTargetError: `", e.request, "` needs the back end ")
    haskey(PACKAGES, e.name) || return print(io, "`", e.name, "`, which no loaded package provides")
    language, package = PACKAGES[e.name]
    print(io, "for ", language, ". Add the package ", package, " to this environment and load it with `using ", package, "`.")
end

const TARGETS = Dict{Symbol,Target}()

"""
    register_target!(name::Symbol, target::Target)

Make `target` answer the requests for `name`. A target's package calls it twice:
at top level, so that its own precompile workload finds the target, and from its
`__init__`, which Julia does not run while it precompiles that package and
without which a later session would not find it.
"""
register_target!(name::Symbol, target::Target) = (TARGETS[name] = target; nothing)

"""
    has_target(name::Symbol) -> Bool

Whether the back end for `name` (`:jax`, `:cpp`, `:js`, `:wgsl` or `:flatppl`) is loaded,
so that a caller can say what is missing before it starts work.
"""
has_target(name::Symbol) = haskey(TARGETS, name)

"""
    emit(name::Symbol, request, program...; options...)
    emit(target::Target, request, program...; options...)

The answer of the target to `request` for `program`. Every request for code
passes here, so what holds for all targets is checked in this one place. A
target that is not loaded raises a [`MissingTargetError`](@ref) that names its
package.

The answer is looked up when the request is made, in the latest world: a target
loaded after a caller was compiled answers it, and loading one invalidates no
compiled code.
"""
emit(target::Target, request, program...; options...) =
    Base.invokelatest(emission, target, request, program...; options...)
function emit(name::Symbol, request, program...; options...)
    target = get(TARGETS, name, nothing)
    target === nothing && throw(MissingTargetError(name, nameof(request)))
    Base.invokelatest(emission, target, request, program...; options...)
end

# --- the code of an operation ------------------------------------------------

# A record's type has its source in it, so it is one program's own: these methods are
# compiled once for all records (`@nospecialize`, `getfield`), not again per program.

"""
    operation_body(refuse, f) -> (parameters, body, captures)
    operation_body(refuse, f, source) -> (parameters, body, captures)

The code of the embedded operation `f`: its runtime-generated body. That
body's first parameter is the captures environment, which a leading `let`
unpacks (`name = Core.getfield(environment, :c)`, `_kernel_source_function`);
the result reads each such name as that capture instead.

With `source`, the recipe source `f` was compiled from, a call of a generator
whose native accumulator can be unseeded until a filter accepts an element
returns the recipe's own expression: that accumulator is Julia-specific.

`refuse(message...)` throws the target's error where `f` has no such body.
"""
Base.@nospecializeinfer function operation_body(@nospecialize(refuse), @nospecialize(f::_KernelSource))
    companion = getfield(f, :companion)
    companion === nothing &&
        refuse("an embedded operation whose source Julia owns has no generated body")
    ex = _program_expression(companion)
    ex isa Expr && ex.head === :-> || refuse("an unexpected generated body `", ex, "`")
    params = ex.args[1] isa Expr ? Symbol[a for a in ex.args[1].args] : Symbol[ex.args[1]]
    body, captures = unpack_captures(ex.args[2], first(params), getfield(f, :captures))
    params[2:end], body, captures
end
Base.@nospecializeinfer operation_body(@nospecialize(refuse), @nospecialize(f::Union{_KernelSplit,_KernelReduction})) =
    operation_body(refuse, getfield(f, :call))
Base.@nospecializeinfer operation_body(@nospecialize(refuse), @nospecialize(f)) = refuse("an embedded operation `", typeof(f), "` without its source")
Base.@nospecializeinfer function operation_body(@nospecialize(refuse), @nospecialize(f), source)
    record = _source_record(f)
    if source isa Expr && record !== nothing && getfield(record, :companion) === nothing
        # A source Julia owns has no generated body: its own text, under the
        # names of its native closure's parameters.
        native = _source_native(record)
        names = native isa _KernelSource ? first(operation_body(refuse, native)) :
            Base.method_argnames(only(methods(native)))[2:end]
        spelled = Set{Symbol}()
        _source_symbols!(spelled, source)
        return Symbol[_spelled_parameter_name(p, spelled) for p in names], source, getfield(record, :captures)
    end
    params, body, captures = operation_body(refuse, f)
    source isa _NoKernelSource && return params, body, captures
    if _has_generator(source) && has_unseeded_sum(body)
        spelled = Set{Symbol}()
        _source_symbols!(spelled, source)
        return [_spelled_parameter_name(p, spelled) for p in params], source, captures
    end
    params, _embedded_originals(body, source), captures
end
has_unseeded_sum(ex) = ex isa Expr && ex.head !== :quote &&
    (ex.head === :call && !isempty(ex.args) &&
     ex.args[1] === GlobalRef(ReactiveKernels, :_native_sum_value) ||
     any(has_unseeded_sum, ex.args))

Base.@nospecializeinfer function unpack_captures(body, environment::Symbol, @nospecialize(captures))
    inner = body
    while inner isa Expr && inner.head === :block &&
          count(a -> !(a isa LineNumberNode), inner.args) == 1
        inner = only(a for a in inner.args if !(a isa LineNumberNode))
    end
    inner isa Expr && inner.head === :let || return body, captures
    bindings = inner.args[1]
    list = bindings isa Expr && bindings.head === :block ?
        Any[b for b in bindings.args if !(b isa LineNumberNode)] : Any[bindings]
    reads = _vector(Any, list) do b
        b isa Expr && b.head === :(=) && b.args[1] isa Symbol || return nothing
        r = b.args[2]
        Meta.isexpr(r, :call, 3) && r.args[2] === environment && r.args[3] isa QuoteNode &&
            (r.args[1] === getfield || r.args[1] == GlobalRef(Core, :getfield) ||
             r.args[1] === :getfield) || return nothing
        b.args[1] => r.args[3].value::Symbol
    end
    any(isnothing, reads) && return body, captures
    names = _tuple(first(r) for r in reads)
    fields = NamedTuple{names}(_tuple(getfield(captures, last(r)) for r in reads))
    _helper_unpack_scope(inner.args[2], fields)
end

"""
    translates_whole_branch(branch, source) -> Bool

Whether a target reads the whole conditional instead of one arm at a time.
`source` is the recipe source, which a branch retains for the whole conditional
only; that expression keeps each arm lazy. An arm that holds a generator, or a
closure that Julia owns (a comprehension or a local function of a `@kernel`), is
written nowhere else: in the latter case no part has a generated body.
"""
Base.@nospecializeinfer function translates_whole_branch(@nospecialize(b::_KernelBranch), source)
    call = getfield(b, :call)
    source isa Expr && call isa _KernelSource || return false
    getfield(call, :companion) === nothing || _has_generator(source)
end

"""
    recorded_lambda(refuse, args) -> Union{Nothing,Tuple}

The function literal that `_KernelSource(args...)` records at the point where
Julia creates a closure, as `(lambda, captures, module)`, or `nothing` for
another use of the constructor. A target reads the captures in the outer
scope, then binds those values under the companion's hygienic names in a fresh
scope. `refuse` as in [`operation_body`](@ref).
"""
function recorded_lambda(@nospecialize(refuse), args)
    length(args) == 3 && args[2] isa QuoteNode && args[3] === nothing &&
        Meta.isexpr(args[1], :call, 2) && args[1].args[1] isa Type{<:NamedTuple} &&
        Meta.isexpr(args[1].args[2], :tuple) || return nothing
    fields, expressions = args[1].args
    record = _KernelSource(fields(Tuple(expressions.args)), args[2].value, nothing)
    params, body, captures = operation_body(refuse, record)
    lambda = Expr(:->, Expr(:tuple, params...), body)
    lambda, captures, record_module(record)
end

"""
    written_operation(refuse, op, source) -> Union{Nothing,Tuple}

The source operation `op` as its author wrote it, `(parameters, body, captures, module)`,
where its generated body makes a function of its own. `source` is the recipe source
that `op` was compiled from. `nothing` for any other operation, whose generated body
([`operation_body`](@ref)) a target reads.

A definition supplied as an expression (`KernelSpec(expr)`, a `Procedures.Procedure`'s
callee among them) is built without Julia's closure lowering. In its generated body
`[f(x) for x in xs]` is `collect(Base.Generator(record, xs))` and `x -> f(x)` a source
record, whose own body holds execution copies of the kernels and derivative rules it
calls. Those have no plan to translate. The recipe source has the written form and the
objects themselves, and a target lowers it as it does the same step of a `@kernel`,
whose closures Julia owns. `refuse` as in [`operation_body`](@ref).
"""
Base.@nospecializeinfer function written_operation(@nospecialize(refuse), @nospecialize(op::_KernelSourceOp), source)
    source isa Expr || return nothing
    f = getfield(op, :f)
    # The source of a branch, a split or a reduction is that of the whole computation.
    f isa Union{_KernelSplit,_KernelReduction,_KernelBranch} && (f = getfield(f, :call))
    f isa _KernelSource && getfield(f, :companion) !== nothing || return nothing
    params, body, _ = operation_body(refuse, f)
    makes_function(body) || return nothing
    spelled = Set{Symbol}()
    _source_symbols!(spelled, source)
    (Symbol[_spelled_parameter_name(p, spelled) for p in params], source, getfield(f, :captures),
     _kernel_endpoint_source_module(op))
end

# Whether a generated body makes a generator or a source record (`_constructor_lift`).
makes_function(ex) = ex isa Expr && !(ex.head in (:quote, :inert, :meta)) &&
    (ex.head === :call && (ex.args[1] == GlobalRef(Base, :Generator) || ex.args[1] == GlobalRef(ReactiveKernels, :_KernelSource)) ||
     any(makes_function, ex.args))

"""
    written_generators(refuse, body, mod) -> body

`body`, the code of a function built from an expression ([`operation_body`](@ref),
[`recorded_lambda`](@ref)), with its generators and comprehensions as Julia writes
them. `compile_helper` builds a function without Julia's closure lowering, so
`[2x for x in xs]` is `collect(Base.Generator(record, xs))` in it, the element a
source record of its own. A target that translates the written form in a `@kernel`
gets that form here. `mod` is the module of `body` ([`record_module`](@ref)). A
generator that was not built this way, or whose element belongs to another module,
stays a call. `refuse` as in [`operation_body`](@ref).
"""
function written_generators(@nospecialize(refuse), body, mod::Module)
    calls_generator(body) || return body
    _written(refuse, body, mod, all_symbols!(Set{Symbol}(), body))
end

calls_generator(ex) = ex isa Expr && !(ex.head in (:quote, :inert, :meta)) &&
    (ex.head === :call && ex.args[1] == GlobalRef(Base, :Generator) || any(calls_generator, ex.args))

all_symbols!(names, ex) = ex isa Symbol ? push!(names, ex) :
    (ex isa Expr && foreach(a -> all_symbols!(names, a), ex.args); names)

is_call(ex, mod::Module, name::Symbol, n::Int) = Meta.isexpr(ex, :call, n + 1) && ex.args[1] == GlobalRef(mod, name)
is_written_generator(ex) = Meta.isexpr(ex, (:generator, :flatten))

# `_constructor_lift` read backwards. `taken` holds the names in use so far.
function _written(refuse, ex, mod, taken)
    ex isa Expr && !(ex.head in (:quote, :inert, :meta)) || return ex
    if is_call(ex, Base, :Generator, 2)
        generator = _written_generator(refuse, ex.args[2], ex.args[3], mod, taken)
        generator === nothing || return generator
    end
    ex = Expr(ex.head, Any[_written(refuse, a, mod, taken) for a in ex.args]...)
    if is_call(ex, Base, :collect, 1) && is_written_generator(ex.args[2])
        return Expr(:comprehension, ex.args[2])
    elseif is_call(ex, Base, :collect, 2) && is_written_generator(ex.args[3])
        return Expr(:typed_comprehension, ex.args[2], ex.args[3])
    elseif is_call(ex, ReactiveKernels, :_constructor_collect, 2) && is_written_generator(ex.args[2])
        return Expr(:typed_comprehension, ex.args[3], ex.args[2])
    elseif is_call(ex, Base.Iterators, :flatten, 1) && Meta.isexpr(ex.args[2], :generator) &&
           is_written_generator(ex.args[2].args[1])
        return Expr(:flatten, ex.args[2])
    end
    ex
end

# `Base.Generator(f, sequence)` as `(element for x in xs, y in ys if keep)`.
function _written_generator(refuse, f, sequence, mod, taken)
    keep = nothing
    is_call(sequence, Base.Iterators, :filter, 2) && ((keep, sequence) = sequence.args[2:3])
    # Over several ranges, the function takes each one's entry (`splat`).
    several = is_call(f, Base, :splat, 1)
    several && !(Meta.isexpr(sequence, :call) && sequence.args[1] == GlobalRef(Base.Iterators, :product)) && return nothing
    sequences = several ? sequence.args[2:end] : Any[sequence]
    element = f == GlobalRef(Base, :identity) ? nothing : _written_element(refuse, f, mod, taken)
    kept = keep === nothing ? nothing : _written_element(refuse, keep, mod, taken)
    (element === missing || kept === missing) && return nothing
    names = element !== nothing ? first(element) : kept !== nothing ? first(kept) : Symbol[_untaken!(taken, Symbol("#entry"))]
    length(names) == length(sequences) || return nothing
    clauses = Any[Expr(:(=), n, _written(refuse, s, mod, taken)) for (n, s) in _zip(names, sequences)]
    if kept !== nothing
        length(first(kept)) == length(names) || return nothing
        condition = _rw_substitute(last(kept), _symbol_dict(Any, _zip(first(kept), names)))
        clauses = Any[Expr(:filter, condition, clauses...)]
    end
    Expr(:generator, element === nothing ? only(names) : last(element), clauses...)
end

# The parameters and code of the function of a generator, which reads its captures
# under their names in the code around it, or `missing` for one that is no record
# of `mod`.
function _written_element(refuse, f, mod, taken)
    is_call(f, Base, :splat, 1) && (f = f.args[2])
    Meta.isexpr(f, :call) && f.args[1] == GlobalRef(ReactiveKernels, :_KernelSource) || return missing
    lifted = recorded_lambda(refuse, f.args[2:end])
    lifted === nothing && return missing
    lambda, captures, home = lifted
    home === mod || return missing
    params, body = Symbol[lambda.args[1].args...], _single_statement(lambda.args[2])
    names = _symbol_dict(Any, pairs(captures))
    # A module or type travels as `Val(T)`, which a `let` reads (`_helper_scope`).
    if Meta.isexpr(body, :let, 2) && Meta.isexpr(body.args[1], :block) && all(b -> _reads_constant(b, names), body.args[1].args)
        for b in body.args[1].args
            names[b.args[1]] = names[b.args[2].args[2]].args[2]
        end
        body = _single_statement(body.args[2])
    end
    # A record numbers its generated names from one, as the code around it does:
    # one spelled as a name in use is another variable, and takes a new name.
    for s in sort!(collect(all_symbols!(Set{Symbol}(params), body)))
        _symbol_haskey(names, s) && continue
        _lowering_gensym(s) && s in taken ? (names[s] = _untaken!(taken, s)) : push!(taken, s)
    end
    Symbol[get(names, p, p) for p in params],
        _single_statement(_written(refuse, _rw_substitute(body, names), mod, taken))
end

_reads_constant(b, names) = Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol &&
    is_call(b.args[2], ReactiveKernels, :_helper_value, 1) && b.args[2].args[2] isa Symbol &&
    is_call(get(names, b.args[2].args[2], nothing), Base, :Val, 1)

function _untaken!(taken, name)
    base, k = replace(String(name), r"#\d+$" => ""), 1
    while Symbol(base, '#', k) in taken
        k += 1
    end
    push!(taken, Symbol(base, '#', k))
    Symbol(base, '#', k)
end

# A block of one statement is that statement.
function _single_statement(ex)
    while Meta.isexpr(ex, :block)
        statements = Any[a for a in ex.args if !(a isa LineNumberNode)]
        length(statements) == 1 || return ex
        ex = only(statements)
    end
    ex
end

"""
    captured_values(f)

The values an embedded operation captured, by name, or `nothing`.
"""
Base.@nospecializeinfer captured_values(@nospecialize(f::_KernelSource)) = getfield(f, :captures)
Base.@nospecializeinfer captured_values(@nospecialize(f::Union{_KernelSplit,_KernelReduction})) =
    captured_values(getfield(f, :call))
Base.@nospecializeinfer captured_values(@nospecialize(f)) = nothing

"""
    record_module(f) -> Module

The module whose names a record's generated body leaves unqualified: the
context its companion was compiled in, else the module of its authored code.
"""
Base.@nospecializeinfer record_module(@nospecialize(f::Union{_KernelSplit,_KernelReduction})) =
    record_module(getfield(f, :call))
Base.@nospecializeinfer record_module(@nospecialize(f::_KernelSource)) = companion_module(getfield(f, :companion), f)
Base.@nospecializeinfer record_module(@nospecialize(f)) = _kernel_endpoint_source_module(f)
Base.@nospecializeinfer companion_module(@nospecialize(c::_PrecompileWarmFunction), @nospecialize(f)) =
    companion_module(getfield(c, :f), f)
Base.@nospecializeinfer companion_module(@nospecialize(c::RuntimeGeneratedFunctions.RuntimeGeneratedFunction),
                                          @nospecialize(f)) = parentmodule(typeof(c).parameters[3])
Base.@nospecializeinfer companion_module(@nospecialize(c), @nospecialize(f)) = _kernel_endpoint_source_module(f)

"""
    is_record_type(T) -> Bool

Whether source targets represent a Julia struct of type `T` by its fields.
Apply this to each type of interest. For example, a vector of records gives
`false` for the vector and `true` for its element type. An immutable custom
array can itself be a record. Tuples, named tuples and numeric types have
their own representations. This does not check support for individual fields
or operations in a particular target.
"""
is_record_type(@nospecialize(T)) = ReactiveKernels._record_struct(T)

"""
    has_recorded_source(f, types; keywords = (;)) -> Union{Bool,Nothing}

Does the method Julia selects for `f` have a matching recorded formula
(`@traceable`)? Give positional argument types as a tuple, vector or tuple
type and the **supplied** keyword names and types as a named tuple. Test
`has_recorded_source(f, (Vector{Float64},); keywords = (scale = Int,)) === true`.
Omitting keywords asks about ordinary positional dispatch, which can select a
different method.

`false` means the selected method has no matching record for that call.
`nothing` means unknown, including missing or ambiguous dispatch, incomplete
types, an outdated record or a wrapper that dispatches again with defaults.
Only `true` identifies a matching source. The query uses the caller's world
and reads the source tables without running the function, its defaults or
external source providers. Query again after definitions change.

This checks method selection and keyword names. It does not check keyword
type assertions, prove that execution or translation will succeed, establish
purity or give permission to write.
"""
function has_recorded_source(@nospecialize(f), types; keywords::NamedTuple = (;))
    f isa Function && !(f isa Core.Builtin) || return nothing
    arguments = Base.to_tuple_type(types)
    Base.isdispatchtuple(arguments) || return nothing
    args = arguments.parameters
    supplied = !isempty(keywords)
    if supplied
        fields = Base.to_tuple_type(values(keywords))
        Base.isdispatchtuple(fields) || return nothing
        kwargs = NamedTuple{keys(keywords),fields}
        signature = Tuple{typeof(Core.kwcall),kwargs,typeof(f),args...}
    else
        signature = Tuple{typeof(f),args...}
    end
    ReactiveKernels._in_generator() && return nothing
    world = ReactiveKernels._task_world()
    selected = Base._which(signature; world, raise = false)
    selected === nothing && return nothing
    # A method with keyword defaults can also supply a positional call.
    # Each table sees only its own methods. Dispatch can be ambiguous in
    # the table even when an unrecorded overload resolves the actual call.
    answer = false
    for registry in (ReactiveKernels._traceable_source, ReactiveKernels._traceable_keyword_source)
        keyword = registry === ReactiveKernels._traceable_keyword_source
        supplied && !keyword && continue
        lookup = Tuple{typeof(registry),Type{typeof(f)},(Type{T} for T in args)...}
        record = Base._which(lookup; world, raise = false)
        record === nothing && return nothing
        source = registry(typeof(f), args...)
        source === nothing && continue
        length(source) >= (keyword ? 9 : 6) || return nothing
        selected.method.sig == source[supplied ? 8 : 4] || continue
        # A replacement with the same signature leaves the old record in
        # place. A fresh record of the other kind can still supersede it.
        if selected.method.primary_world > record.method.primary_world
            answer = nothing
            continue
        end
        keyword || return true
        isempty(source[9]) || return nothing
        return _recorded_keywords(source[7], keywords)
    end
    answer
end

function _recorded_keywords(formals, keywords)
    matched = 0
    for formal in formals
        Meta.isexpr(formal, :...) && return nothing
        name = ReactiveKernels._source_keyword_name(formal)
        if haskey(keywords, name)
            matched += 1
        elseif !Meta.isexpr(formal, :kw)
            return false
        end
    end
    matched == length(keywords)
end

# --- reading expressions ------------------------------------------------------

"""
    desugar_do(call, lambda) -> Expr

`f(args...) do x... body end` as `f(x -> body, args...)`, with any `;` keyword
parameters ahead of the lambda, as Julia's parser puts them.
"""
function desugar_do(call::Expr, lambda::Expr)
    callee, rest = call.args[1], Any[call.args[2:end]...]
    kw = !isempty(rest) && Meta.isexpr(rest[1], :parameters) ? Any[popfirst!(rest)] : Any[]
    Expr(:call, callee, kw..., lambda, rest...)
end

"""
    call_order(arguments) -> Vector{Int}

The order in which Julia computes the arguments of the call `f(arguments...)`, as
positions in the list of its positional arguments followed by its keywords, those
before the `;` first. It shows where one argument assigns a name that another reads.

Without a keyword that is the order as written. With one, Julia computes

1. the positional arguments and the keywords before the `;`, as written, but not
   those that only read a name: `k`, a field `p.a` of one, or a splat `t...` or
   `p.a...` of these. From Julia 1.14 on `p.a` and `p.a...` are computed here;
2. the keywords before the `;` that only read a name;
3. the keywords after the `;`;
4. the positional arguments that only read a name.

So `f(k; by = (k = 2.0; 1.0))` passes 2.0, and `f(2k; by = (k = 2.0; 1.0))` twice the
earlier `k`. In a dotted call a field `p.a` is not read last (`dotted_keywords`).
"""
function call_order(arguments)
    positional = count(a -> !Meta.isexpr(a, (:kw, :parameters)), arguments)
    computed, named, after, read = Int[], Int[], Int[], Int[]
    place, key = 0, positional
    for a in arguments
        if Meta.isexpr(a, :kw)
            key += 1
            push!(_only_reads_a_name(a.args[2]) ? named : computed, key)
        elseif !Meta.isexpr(a, :parameters)
            place += 1
            push!(_only_reads_a_name(a) ? read : computed, place)
        end
    end
    for a in arguments
        Meta.isexpr(a, :parameters) && append!(after, key+1:key+length(a.args))
    end
    isempty(named) && isempty(after) && key == positional ? collect(1:positional) : Int[computed; named; after; read]
end

"""
    dotted_keywords(refuse, ex) -> Union{Nothing,NamedTuple}

The dotted call `f.(args...; k = v)` in the parts Julia runs it in, and
`nothing` for any other expression. Only the positional arguments broadcast;
a keyword's value goes whole to every call. The parts are

- `operands`: the positional arguments;
- `keywords`: `name => value` for each keyword's value but a literal, computed
  once and bound to `name`, which `ex` does not contain;
- `order`: the positions in `[operands; keywords]` in the order Julia computes
  them. An argument that is a name is read last, so after a keyword's value
  that assigns the name;
- `lambda`: `(e1, e2) -> f(e1, e2; k = name)`, to broadcast over `operands`
  where the names of `keywords` are bound. A literal stands in it as written.

A splat has no number of arguments that the expression shows:
`refuse(parts...)` raises the target's error for one.
"""
function dotted_keywords(refuse, ex)
    Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) || return nothing
    arguments = ex.args[2].args
    named(a) = Meta.isexpr(a, (:kw, :(=)), 2)
    any(a -> named(a) || Meta.isexpr(a, :parameters), arguments) || return nothing
    taken = all_symbols!(Set{Symbol}(), ex)
    operands = Any[a for a in arguments if !named(a) && !Meta.isexpr(a, :parameters)]
    # Julia evaluates the keywords before the `;` first.
    given = Any[a for a in arguments if named(a)]
    for a in arguments
        Meta.isexpr(a, :parameters) && append!(given, a.args)
    end
    keywords, passed = Pair{Symbol,Any}[], Any[]
    for a in given
        # `(; k)` is `(; k = k)`.
        key, value = a isa Symbol ? (a, a) : named(a) ? (a.args[1], a.args[2]) :
            refuse("the keyword argument `", a, "` of the dotted call `", ex, "` is not translated yet")
        if value isa Union{Symbol,Expr}
            name = _untaken!(taken, key)
            push!(keywords, name => value)
            value = name
        end
        push!(passed, Expr(:kw, key, value))
    end
    any(a -> Meta.isexpr(a, :...), operands) &&
        refuse("a splat beside a keyword in the dotted call `", ex, "` is not translated yet")
    n = length(operands)
    order = Int[Int[j for j in 1:n if !(operands[j] isa Symbol)]; n .+ (1:length(keywords));
                Int[j for j in 1:n if operands[j] isa Symbol]]
    elements = Symbol[_untaken!(taken, :element) for _ in operands]
    lambda = Expr(:->, Expr(:tuple, elements...),
                  Expr(:call, ex.args[1], Expr(:parameters, passed...), elements...))
    (; operands, keywords, order, lambda)
end

"""
    written_comparisons(ex) -> ex

`ex` with each chain of comparisons that has a dotted one written out as Julia
runs it: `a .< b .< c` is `(a .< b) .& (b .< c)`. Unlike `a < b < c`, it computes
every operand. In a chain of both kinds, plain comparisons beside each other keep
their `&&`: `a < b < c .< d` is `(a < b < c) .& (c .< d)`, and those after the last
dotted one compute the next operand only where the one before holds. An operand
that is computed and stands in two comparisons gets a name, so that it is computed
once, and so does each one that Julia computes before it:

    begin
        m = f.(b)
        (a .< m) .& (m .< c)
    end

The names do not stand in `ex`. Quoted code and the arguments of a macro stay as
written, and so does `ex` itself where it has no such chain.

`f() < g() < h() .< c` and longer ones of this kind read a value that was never
set where the first comparison fails, in Julia 1.10 and 1.12. Here `&&` holds for
them as for the others.

Julia 1.14 computes the operands in another order, and this follows the version that
runs: `f() .< g() .< h()` begins with `f()` there, and with `g()` before 1.14.
"""
function written_comparisons(ex)
    has_dotted_chain(ex) || return ex
    _written_comparisons(ex, all_symbols!(Set{Symbol}(), ex))
end

is_dotted_chain(ex) = Meta.isexpr(ex, :comparison) &&
    any(op -> _broadcast_operator_callee(op) !== nothing, @view ex.args[2:2:end])
has_dotted_chain(ex) = ex isa Expr && !(ex.head in (:quote, :inert, :meta, :macrocall)) &&
    (is_dotted_chain(ex) || any(has_dotted_chain, ex.args))

function _written_comparisons(ex, taken)
    has_dotted_chain(ex) || return ex
    ex = Expr(ex.head, Any[_written_comparisons(a, taken) for a in ex.args]...)
    is_dotted_chain(ex) ? _written_chain(ex.args[1:2:end], ex.args[2:2:end], taken) : ex
end

function _written_chain(operands, operators, taken)
    VERSION >= v"1.14-" && return _written_chain_from_the_left(Any[operands...], operators, taken)
    dotted = Bool[_broadcast_operator_callee(op) !== nothing for op in operators]
    computed = something(findlast(dotted)) + 1
    # Julia computes an operand of two comparisons ahead of the first one's left side.
    order = collect(1:computed)
    if length(operators) > 2 && !dotted[1] && dotted[3] && operands[3] isa Expr
        order[1:3] = operands[2] isa Expr ? [2, 3, 1] : [3, 1, 2]
    elseif length(operators) > 1 && operands[2] isa Expr
        order[1:2] = [2, 1]
    end
    named = something(findlast(j -> 1 < j <= length(operators) && operands[j] isa Expr, order), 0)
    statements, operands = Any[], Any[operands...]
    for j in @view order[1:named]
        operands[j] isa Expr || continue
        name = _untaken!(taken, :compared)
        push!(statements, Expr(:(=), name, operands[j]))
        operands[j] = name
    end
    # Each dotted comparison, and each run of plain ones, is an operand of `.&`.
    parts, start = Any[], 1
    for k in eachindex(operators)
        k < length(operators) && !dotted[k] && !dotted[k+1] && continue
        push!(parts, start == k ? Expr(:call, operators[k], operands[k], operands[k+1]) :
            Expr(:comparison, operands[start], (x for j in start:k for x in (operators[j], operands[j+1]))...))
        start = k + 1
    end
    _joined_chain(statements, parts)
end

function _joined_chain(statements, parts)
    value = foldl((a, b) -> Expr(:call, :.&, a, b), parts)
    isempty(statements) ? value : Expr(:block, statements..., value)
end

# From Julia 1.14 on a chain runs comparison by comparison from the left. Only where plain
# comparisons lead to a dotted one is their last operand, which that one needs too, computed
# first. They then stop at the first that does not hold, as `a < b < c` does.
function _written_chain_from_the_left(operands, operators, taken)
    dotted = Bool[_broadcast_operator_callee(op) !== nothing for op in operators]
    n = length(operators)
    # Up to the last computed operand of two parts, everything needs a statement to keep its place.
    named = something(findlast(j -> 1 < j <= n && operands[j] isa Expr && (dotted[j-1] || dotted[j]), 1:n), 0)
    statements, parts = Any[], Any[]
    function name!(x)
        push!(statements, Expr(:(=), _untaken!(taken, :compared), x))
        last(statements).args[1]
    end
    # The comparison has read a name before a later operand gives it another value.
    changes(x, from) = x isa Symbol &&
        any(j -> _symbol_haskey(_rw_count!(Dict{Symbol,Int}(), operands[j]), x), from:named)
    k = 1
    while k <= n
        if dotted[k]
            a = k < named && operands[k] isa Expr || changes(operands[k], k + 1) ? name!(operands[k]) : operands[k]
            k + 1 <= named && operands[k+1] isa Expr && (operands[k+1] = name!(operands[k+1]))
            b = changes(operands[k+1], k + 2) ? name!(operands[k+1]) : operands[k+1]
            push!(parts, Expr(:call, operators[k], a, b))
            k += 1
        else
            stop = something(findnext(dotted, k), n + 1)
            stop <= n && operands[stop] isa Expr && (operands[stop] = name!(operands[stop]))
            part = stop == k + 1 ? Expr(:call, operators[k], operands[k], operands[stop]) :
                Expr(:comparison, operands[k], (x for j in k:stop-1 for x in (operators[j], operands[j+1]))...)
            push!(parts, stop < named ? name!(part) : part)
            k = stop
        end
    end
    _joined_chain(statements, parts)
end

"""
    without_line_numbers(ex)

A copy of `ex` without its `LineNumberNode`s, so that structurally identical
function literals on different lines (or a `do` block and an arrow) compare
equal.
"""
function without_line_numbers(ex)
    ex isa Expr || return ex
    if ex.head === :block
        args = Any[without_line_numbers(a) for a in ex.args if !(a isa LineNumberNode)]
        return length(args) == 1 ? only(args) : Expr(:block, args...)
    end
    Expr(ex.head, Any[without_line_numbers(a) for a in ex.args if !(a isa LineNumberNode)]...)
end

"""
    splice_static_parameters(body, statics)

`body` with the `where` parameters its method's call binds (`statics`, from
`_traceable_source`) spliced in as values: `exp(k * float(x))` of a `::Val{k}`
argument reads the literal `k`. A name the body assigns stays.
"""
function splice_static_parameters(body, statics)
    isempty(statics) && return body
    assigned = _rw_count!(Dict{Symbol,Int}(), body)
    subst = Dict{Symbol,Any}(k => v for (k, v) in pairs(statics)
                             if v !== nothing && !_symbol_haskey(assigned, k))
    isempty(subst) ? body : _rw_substitute(body, subst)
end

"""
    binder_names!(names, target)

Add to `names` the symbols bound by an assignment or parameter target (`x`,
`x::T`, `(a, b)`, `(; a, b)`), ignoring field labels and type annotations.
"""
function binder_names!(out::Set{Symbol}, target)
    if target isa Symbol
        push!(out, target)
    elseif target isa Expr
        if target.head === :(::) && length(target.args) == 2
            binder_names!(out, target.args[1])
        elseif target.head === :tuple
            _each(t -> binder_names!(out, t), target.args)
        elseif target.head === :parameters
            _each(t -> binder_names!(out, t isa Expr && t.head in (:(=), :kw) ? t.args[1] : t),
                    target.args)
        elseif target.head === :kw && length(target.args) == 2
            binder_names!(out, target.args[1])
        elseif target.head === :... && length(target.args) == 1
            binder_names!(out, target.args[1])
        end
    end
    out
end

"""
    symbols_read!(names, ex, bound = Set{Symbol}())

Add to `names` the free symbols `ex` reads, in order of first appearance (a
call's function included; callers keep the ones they know). Respects Julia
scopes: anonymous functions (`->`, anonymous `function`), `let`, `for`,
generators, `local`, sequential assignments, keyword names, named-tuple labels,
and field reads (`g.n` reads `g` only).
"""
function symbols_read!(out::Vector{Symbol}, ex, bound::Set{Symbol} = Set{Symbol}())
    if ex isa Symbol
        ex in bound || ex in out || push!(out, ex)
    elseif ex isa Expr
        ex.head in (:quote, :inert, :meta, :line) && return out
        if ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
            return symbols_read!(out, ex.args[1], bound)
        elseif ex.head === :kw && length(ex.args) == 2
            return symbols_read!(out, ex.args[2], bound)
        elseif ex.head in (:tuple, :parameters)
            for a in ex.args
                symbols_read!(out,
                    a isa Expr && a.head in (:(=), :kw) && length(a.args) == 2 ? a.args[2] : a,
                    bound)
            end
            return out
        elseif (ex.head === :-> && length(ex.args) == 2) ||
               (ex.head === :function && length(ex.args) == 2 &&
                !(Meta.isexpr(ex.args[1], :call) || Meta.isexpr(ex.args[1], :where)))
            target_type_reads!(out, ex.args[1], bound)
            inner = binder_names!(copy(bound), ex.args[1])
            return symbols_read!(out, ex.args[2], inner)
        elseif ex.head === :function && length(ex.args) == 2
            sig = Meta.isexpr(ex.args[1], :where) ? ex.args[1].args[1] : ex.args[1]
            if Meta.isexpr(sig, :call) && !isempty(sig.args)
                sig.args[1] isa Symbol && push!(bound, sig.args[1])
                inner = copy(bound)
                for p in sig.args[2:end]
                    target_type_reads!(out, p, inner)
                    binder_names!(inner, p)
                end
                return symbols_read!(out, ex.args[2], inner)
            end
        elseif ex.head === :let && length(ex.args) == 2
            inner = copy(bound)
            list = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
            for b in list
                b isa LineNumberNode && continue
                if Meta.isexpr(b, :(=), 2)
                    symbols_read!(out, b.args[2], inner)
                    target_type_reads!(out, b.args[1], inner)
                    binder_names!(inner, b.args[1])
                else
                    binder_names!(inner, b)
                end
            end
            return symbols_read!(out, ex.args[2], inner)
        elseif ex.head === :for && length(ex.args) == 2
            inner = copy(bound)
            specs = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
            for sp in specs
                sp isa LineNumberNode && continue
                if Meta.isexpr(sp, :(=), 2)
                    symbols_read!(out, sp.args[2], inner)
                    binder_names!(inner, sp.args[1])
                else
                    symbols_read!(out, sp, inner)
                end
            end
            return symbols_read!(out, ex.args[2], inner)
        elseif ex.head === :generator
            inner = copy(bound)
            for sp in ex.args[2:end]
                generator_spec_reads!(out, sp, inner)
            end
            return symbols_read!(out, ex.args[1], inner)
        elseif ex.head === :flatten && length(ex.args) == 1
            return symbols_read!(out, ex.args[1], bound)
        elseif ex.head === :local
            for a in ex.args
                if Meta.isexpr(a, :(=), 2)
                    symbols_read!(out, a.args[2], bound)
                    target_type_reads!(out, a.args[1], bound)
                    binder_names!(bound, a.args[1])
                else
                    binder_names!(bound, a)
                end
            end
            return out
        elseif ex.head === :(=) && length(ex.args) == 2
            lhs, rhs = ex.args
            if Meta.isexpr(lhs, :call) && !isempty(lhs.args)
                lhs.args[1] isa Symbol && push!(bound, lhs.args[1])
                inner = copy(bound)
                for p in lhs.args[2:end]
                    target_type_reads!(out, p, inner)
                    binder_names!(inner, p)
                end
                return symbols_read!(out, rhs, inner)
            elseif Meta.isexpr(lhs, :ref)
                symbols_read!(out, lhs, bound)
                return symbols_read!(out, rhs, bound)
            end
            symbols_read!(out, rhs, bound)
            target_type_reads!(out, lhs, bound)
            binder_names!(bound, lhs)
            return out
        elseif ex.head in (:if, :elseif)
            symbols_read!(out, ex.args[1], bound)
            b1 = copy(bound)
            symbols_read!(out, ex.args[2], b1)
            if length(ex.args) >= 3
                b2 = copy(bound)
                symbols_read!(out, ex.args[3], b2)
                union!(bound, b1, b2)
            else
                union!(bound, b1)
            end
            return out
        end
        _each(a -> symbols_read!(out, a, bound), ex.args)
    end
    out
end
function target_type_reads!(out::Vector{Symbol}, target, bound::Set{Symbol})
    target isa Expr || return out
    if target.head === :(::)
        symbols_read!(out, target.args[end], bound)
        length(target.args) == 2 && target_type_reads!(out, target.args[1], bound)
    elseif target.head in (:tuple, :parameters)
        _each(t -> target_type_reads!(out, t, bound), target.args)
    elseif target.head === :kw && length(target.args) == 2
        target_type_reads!(out, target.args[1], bound)
        symbols_read!(out, target.args[2], bound)
    elseif target.head === :... && length(target.args) == 1
        target_type_reads!(out, target.args[1], bound)
    end
    out
end
function generator_spec_reads!(out::Vector{Symbol}, sp, inner::Set{Symbol})
    if Meta.isexpr(sp, :filter)
        for sub in sp.args[2:end]
            generator_spec_reads!(out, sub, inner)
        end
        symbols_read!(out, sp.args[1], inner)
    elseif Meta.isexpr(sp, :(=), 2)
        symbols_read!(out, sp.args[2], inner)
        binder_names!(inner, sp.args[1])
    else
        symbols_read!(out, sp, inner)
    end
    out
end

# --- running a translation ----------------------------------------------------

"""
    in_latest_world(f, T)

`f()::T` in the latest world. A translation reads the program through
reflection (`Core.Compiler.return_type`, `hasmethod`, `which`, `methods`,
`code_lowered`) and through dispatch (the `_traceable_source` records, a
package's translation methods), and each sees only the methods of the world it
runs in. A program's helpers, `@traceable` records and kernels may be newer
than its caller's world, as when a driver builds a program and translates it in
one function call: a helper then read as a function with no method (snag
jax-source-world-4606dd56). So every target translates in the latest world, as
construction reads a fresh program from any world, and its caller needs no
`invokelatest`.
"""
in_latest_world(f, ::Type{T}) where {T} = Base.invokelatest(f)::T

"""
    is_internal_function(f) -> Bool

Whether the function `f` belongs to an internal module
([`is_internal_module`](@ref)). A target translates such a function in place,
or, with recorded source (a stable rewrite's `_rk_div_by_of`), as a private
helper.
"""
is_internal_function(f) = is_internal_module(parentmodule(typeof(f)))
"""
    is_internal_module(m) -> Bool

Whether `m` belongs to Julia (Base, Core, the standard libraries) or to
ReactiveKernels' packages and their extensions.
"""
is_internal_module(m::Module) = _julia_own_module(m) || _rk_repository_module(m)

# --- asked of a target ----------------------------------------------------------

# The stable rewrites (`stable_recipes.jl`) run while a target translates a
# recipe, and look up its translated values through that target's scope type. A
# target adds one method of each function for its own scope.

"""
    translated_value(scope, graph, value)

The target's translated value of the graph value `value`, or `nothing` where
its current scope does not hold it.
"""
function translated_value end

"""
    enclosing_value(scope, graph, value)

The `(plan, value)` of an enclosing plan that a nested plan's input `value` is
(a branch arm's, a plate cell's unmapped argument), or `nothing`. A target that
does not link nested plans answers `nothing`.
"""
function enclosing_value end

"""
    translated_type(scope, x)

The Julia type of the target's translated value `x`, or `Any` where it is not
known, as in a scope that only finds which values a recipe reads.
"""
translated_type(scope, x) = Any

# --- asked of a target by the data-versus-varying split -----------------------

"""
    SplitJudge

Decides which values a split of a cut around its data inputs computes once per
data set. `ReactiveKernels.data_split` has a judge that reads Julia's code; a
target that has rules of its own (`cpp_data_split`) defines a subtype and the
five functions below for it. Values are named by their canonical `ValueId`.
"""
abstract type SplitJudge end

"""
    split_input!(judge, id, name, T)

The value `id` is a data input called `name` of the concrete type `T`.
"""
function split_input! end

"""
    split_read!(judge, plan, bound)

Look at the recipes of `plan` that read the values `bound` alone, directly or
through each other, and remember what the judge needs to know of their results.
Called again for each later plan, which may select other recipes.
"""
function split_read! end

"""
    split_prepares(judge, id) -> Bool

Whether the data kernel computes the value `id`. Otherwise the varying kernel
does, from what the value's recipe reads.
"""
function split_prepares end

"""
    split_bind!(judge, id)

From now on the value `id` is an input of the varying kernel.
"""
function split_bind! end

"""
    split_type(judge, id) -> Union{Type,Nothing}

The type the value `id` arrives as in the varying kernel, or `nothing` if it is
no value of data.
"""
function split_type end

# --- tables ---------------------------------------------------------------------

"The integer bit counts of Julia that a target translates itself."
const BIT_COUNTS = (count_ones, count_zeros, trailing_ones, trailing_zeros)

"The AbstractFFTs functions a target has a Fourier transform for."
const FOURIER_KINDS = (:rfft, :irfft, :brfft, :fft, :ifft, :bfft)

# --- copies ---------------------------------------------------------------------

"""
    deepcopy_code_fields(x, stackdict)

A deep copy of `x`, a value of a target's own type that holds source: it copies
the expressions and shares the modules in them, which `deepcopy` refuses. A
target gives such a type `Base.deepcopy_internal(x::T, stackdict::IdDict) =
deepcopy_code_fields(x, stackdict)`.
"""
Base.@nospecializeinfer deepcopy_code_fields(@nospecialize(x), stackdict::IdDict) =
    ReactiveKernels._deepcopy_code_fields(x, stackdict)

end
