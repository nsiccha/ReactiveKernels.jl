# Preparation-time check for names nothing defines.
#
# Julia looks a global name up when the code that reads it runs, so a kernel
# whose recipe calls a misspelled or missing function was authored, planned and
# prepared without a word, and its first call threw `UndefVarError` (snag
# `native-prepare-a-71e05f3e`; `jax_source` refuses such a name when it
# translates it). Preparation reports each such name with its module and its
# recipe: `unbound_names = :warn`, the default, logs it once per process and
# continues, and `:error` refuses the preparation (user decision
# `ReactiveKernels:snag.native-prepare-a-71e05f3e/decisions/2026-12-24T12-04-10-152-0vzjy36`).
# A warning, because the kernel can still be right: the name may be defined
# before the first call, or stand in an arm no call takes.
#
# The check reads the code each recipe already holds and evaluates none of it:
# the source compiled as its companion, whose globals `_canonical_globals`
# qualified, or the lowered code of the closure Julia owns (`_KernelSource`).
# An ordinary function a recipe calls is not read.

# A name the kernel's code reads that `mod` does not define. `kind` and `text`
# show where: a "recipe", a plate's "cell", or an "expression" of a child kernel
# spliced into a recipe. `path` names the plate, scan or child-kernel values
# that enclose it, outermost first.
struct _UnboundName
    mod::Module
    name::Symbol
    kind::String
    text::String
    path::Vector{Symbol}
end

# The global names one recipe's code reads, in order of appearance. `settled`
# holds those it tests (`@isdefined`) or assigns itself: reading one of them is
# not an oversight. `closures` are the closure types already read.
struct _NameReads
    read::Vector{Tuple{Module,Symbol}}
    settled::Set{Tuple{Module,Symbol}}
    closures::Vector{Any}
end
_NameReads() = _NameReads(Tuple{Module,Symbol}[], Set{Tuple{Module,Symbol}}(), Any[])

_read_name!(reads::_NameReads, m::Module, name::Symbol) =
    ((m, name) in reads.read || push!(reads.read, (m, name)); nothing)

# `code` is the statement list of the lowered code `x` belongs to, through which
# an operand Julia 1.12 loads in a statement of its own is read; a source
# expression has none.
_loaded_operand(@nospecialize(x), code) =
    x isa Core.SSAValue && code !== nothing ? code[x.id] : x

# The module `x` denotes in code, or `nothing`: a module, a global holding one,
# or a module's module (`A.B`).
Base.@nospecializeinfer function _denoted_module(@nospecialize(x), code)
    x = _loaded_operand(x, code)
    x isa QuoteNode && (x = x.value)
    x isa Module && return x
    read = x isa GlobalRef ? (x.mod, x.name) : _qualified_name(x, code)
    read === nothing && return nothing
    value = _global_value(read...)
    value !== nothing && something(value) isa Module ? something(value) : nothing
end

_reads_property(@nospecialize(callee)) =
    callee isa GlobalRef && callee.mod === Base && callee.name === :getproperty

# `(module, name)` when `x` reads a name through its module: `M.name` in a
# source, `getproperty(M, :name)` in lowered code.
Base.@nospecializeinfer function _qualified_name(@nospecialize(x), code)
    x isa Expr || return nothing
    if x.head === :. && length(x.args) == 2
        owner, name = x.args
    elseif x.head === :call && length(x.args) == 3 &&
           _reads_property(_loaded_operand(x.args[1], code))
        owner, name = x.args[2], x.args[3]
    else
        return nothing
    end
    name isa QuoteNode && name.value isa Symbol || return nothing
    m = _denoted_module(owner, code)
    m === nothing ? nothing : (m, name.value)
end

# The name a call tests or assigns in a module: `isdefined(M, :name)`, and the
# calls Julia 1.12 lowers `@isdefined name` and `global name = value` to.
const _NAME_SETTLING_CALLS = Tuple(getglobal(Core, name)
    for name in (:isdefined, :isdefinedglobal, :setglobal!) if isdefined(Core, name))
Base.@nospecializeinfer function _settled_name(x::Expr, code)
    x.head === :call && length(x.args) >= 3 || return nothing
    callee, name = _loaded_operand(x.args[1], code), x.args[3]
    name isa QuoteNode && name.value isa Symbol && callee isa GlobalRef || return nothing
    value = _global_value(callee.mod, callee.name)
    value !== nothing && _any_of(f -> f === something(value), _NAME_SETTLING_CALLS) ||
        return nothing
    m = _denoted_module(x.args[2], code)
    m === nothing ? nothing : (m, name.value)
end

Base.@nospecializeinfer function _read_names!(reads::_NameReads, @nospecialize(x), code)
    if x isa GlobalRef
        # A source calls `GlobalRef(M, :.+)` for `x .+ y`, which Julia reads as the
        # broadcast of `M.+`. Lowered code holds `M.+` itself.
        operator = _broadcast_operator_callee(x)
        operator === nothing || (x = operator)
        _read_name!(reads, x.mod, x.name)
        # Julia names the type of a nested function `#…`, and lowered code
        # reads it as a global of the module.
        startswith(String(x.name), '#') && !_julia_own_module(x.mod) || return nothing
        value = _global_value(x.mod, x.name)
        value === nothing || _read_closure_names!(reads, something(value))
    elseif x isa Core.ReturnNode
        isdefined(x, :val) && _read_names!(reads, x.val, code)
    elseif x isa Core.GotoIfNot
        _read_names!(reads, x.cond, code)
    elseif x isa Expr
        x.head in (:quote, :inert, :meta) && return nothing
        if x.head === :isdefined
            for arg in x.args
                arg isa GlobalRef && push!(reads.settled, (arg.mod, arg.name))
            end
            return nothing
        end
        if x.head === :(=) && x.args[1] isa GlobalRef
            push!(reads.settled, (x.args[1].mod, x.args[1].name))
        end
        settled = _settled_name(x, code)
        settled === nothing || push!(reads.settled, settled)
        qualified = _qualified_name(x, code)
        qualified === nothing || _read_name!(reads, qualified...)
        for arg in x.args
            _read_names!(reads, arg, code)
        end
    end
    nothing
end

# The names in the methods of a function Julia lowered: a recipe's own closure,
# or one nested in it.
Base.@nospecializeinfer function _read_closure_names!(reads::_NameReads, @nospecialize(f))
    T = f isa Type ? f : typeof(f)
    T <: Function && !_any_of(seen -> seen === T, reads.closures) || return nothing
    push!(reads.closures, T)
    matches = Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, Base.get_world_counter())
    matches isa Vector || return nothing
    for match in matches
        method = (match::Core.MethodMatch).method
        Base.hasgenerator(method) && continue
        isdefined(method, :source) && method.source !== nothing || continue
        lowered = Base.uncompressed_ast(method)
        lowered isa Core.CodeInfo || continue
        for statement in lowered.code
            _read_names!(reads, statement, lowered.code)
        end
    end
    nothing
end

# The record of the source operation `op` runs, or `nothing`.
Base.@nospecializeinfer _operation_record(@nospecialize(op)) =
    op isa _GuardedOp ? _operation_record(getfield(op, :f)) :
    _source_record(op isa _KernelSourceOp ? getfield(op, :f) : op)

# The names the code of operation `op` reads.
Base.@nospecializeinfer function _read_operation_names!(reads::_NameReads, @nospecialize(op))
    if op isa _GuardedOp
        # A bound preparation keeps an arm's node behind the arm's conditions.
        for guard in getfield(op, :guards)
            _read_operation_names!(reads, getfield(guard, :condition))
        end
        return _read_operation_names!(reads, getfield(op, :f))
    end
    record = _operation_record(op)
    record === nothing && return nothing
    native = _source_native(record)
    native isa _KernelSource && return _read_operation_names!(reads, native)
    native === nothing || return _read_closure_names!(reads, native)
    _read_names!(reads, _stored_expression(getfield(record, :companion)), nothing)
end

# The plan of the kernel operation or value `x` runs, or `nothing`.
Base.@nospecializeinfer function _enclosed_plan(@nospecialize(x))
    x isa _GuardedOp && return _enclosed_plan(getfield(x, :f))
    x isa _AuthoredPlateCellOp && return _enclosed_plan(getfield(x, :plate))
    x isa _KernelSignatureCallable && return _enclosed_plan(getfield(x, :target))
    x isa Union{_AuthoredPlateOp,_AuthoredScanOp,_KernelPreparedChild} &&
        return _enclosed_plan(getfield(x, :kernel))
    x isa PreparedKernel ? getfield(x, :plan)::Plan : nothing
end

# Append the names operation `op` reads that nothing defines to `found`.
# `place()` gives the kind and text to report them with.
Base.@nospecializeinfer function _unbound_operation_names!(place, found::Vector{_UnboundName},
                                                          @nospecialize(op), path)
    reads = _NameReads()
    _read_operation_names!(reads, op)
    for (m, name) in reads.read
        ((m, name) in reads.settled || _global_value(m, name) !== nothing) && continue
        # Inference does not know that the text is a `String`. Without the
        # assertion the constructor would convert it, and a package's method
        # `convert(::Type{String}, x)`, as LLVM's, would drop `prepare` and what
        # calls it from the image (`test_image_invalidation.jl`).
        kind, text = place()::Tuple{String,String}
        push!(found, _UnboundName(m, name, kind, text, path))
    end
    found
end

# The same for what a recipe's source embeds as values: the operations of a
# child kernel spliced into it, and a child it applies as a kernel of its own.
# They are read from the source because the compiled body holds copies of them
# without their plans.
Base.@nospecializeinfer function _unbound_embedded_names!(found::Vector{_UnboundName},
                                                         @nospecialize(x), path)
    if x isa QuoteNode
        value = x.value
        if value isa _KernelSourceOp
            source = getfield(value, :source)
            _unbound_operation_names!(found, value, path) do
                "expression", source isa Expr ? _display_line(source) : ""
            end
            _unbound_captured_names!(found, value, path)
            return _unbound_embedded_names!(found, source, path)
        end
        _unbound_child_names!(found, value, path)
    elseif x isa Expr
        x.head in (:quote, :inert) && return found
        for arg in x.args
            _unbound_embedded_names!(found, arg, path)
        end
    end
    found
end

# The same for the kernel `child` runs, when it is one.
Base.@nospecializeinfer function _unbound_child_names!(found::Vector{_UnboundName},
                                                      @nospecialize(child), path)
    plan = _enclosed_plan(child)
    plan === nothing && return found
    _unbound_names!(found, plan, child isa _KernelPreparedChild ? [path; child.name] : path)
end

# The same for the kernels the source of `op` closed over: an object's method
# reads a sibling it calls in a lazy arm from a local (`_kernel_endpoint_arm_child`).
Base.@nospecializeinfer function _unbound_captured_names!(found::Vector{_UnboundName},
                                                         @nospecialize(op), path)
    record = _operation_record(op)
    record === nothing && return found
    native = _source_native(record)
    captures = native isa Union{Nothing,_KernelSource} ? _source_captures(record) : native
    for i in 1:nfields(captures)
        isdefined(captures, i) && _unbound_child_names!(found, getfield(captures, i), path)
    end
    found
end

# Append the undefined names of plan `p`, and of every plate cell, scan step
# and child kernel it runs, to `found`.
function _unbound_names!(found::Vector{_UnboundName}, p::Plan, path::Vector{Symbol})
    for recipe in p.recipes
        _unbound_operation_names!(found, recipe.op, path) do
            _recipe_place(recipe)
        end
        inner = [path; first(recipe.outputs).name]
        plan = _enclosed_plan(recipe.op)
        plan === nothing || _unbound_names!(found, plan, inner)
        _unbound_captured_names!(found, recipe.op, inner)
        _unbound_embedded_names!(found, recipe.source, inner)
    end
    found
end

# The kind and text a recipe is reported with. A cell's result has no authored
# name, so its expression stands for it.
function _recipe_place(recipe::Recipe)
    _has_source(recipe) || return "recipe", _recipe_line(recipe)
    text = _display_line(recipe.source)
    first(recipe.outputs).name === _KERNEL_PLATE_VALUE_PORT && return "cell", text
    "recipe", "$(_join_text(_vector(v -> string(v.name), String, recipe.outputs), ", ")) = $text"
end

# `summarized` as for the type-stability messages: `nothing` keeps the whole
# recipe text, a `Ref{Bool}` shortens a very long one in a warning.
function _unbound_name_message(u::_UnboundName, summarized = nothing)
    place = isempty(u.text) ? "an $(u.kind)" :
        "the $(u.kind) `$(_diagnostic_text(u.text, summarized))`"
    enclosing = isempty(u.path) ? "" :
        " in the body of `" * join(string.(reverse(u.path)), "` within `") * "`"
    "ReactiveKernels: `$(u.name)` is not defined in module `$(_kernel_scope_origin(u.mod))`; " *
    "$place$enclosing will throw unless it is defined before it runs."
end

"""
    UnboundNameError(messages)

Thrown by a preparation with `unbound_names = :error` when the kernel's own
code reads a name its module does not define. `messages` names each one with
its module and its recipe, as the warnings of the default
`unbound_names = :warn` do.
"""
struct UnboundNameError <: Exception
    messages::Vector{String}
end

function Base.showerror(io::IO, e::UnboundNameError)
    n = length(e.messages)
    print(io, "UnboundNameError: the kernel's code reads undefined names (",
          n, n == 1 ? " finding" : " findings",
          "), and this preparation is checked with `unbound_names = :error`.")
    foreach(message -> print(io, "\n\n", message), e.messages)
end

# Kernels prepared while a definition is evaluated: a scan's step, and a child
# its caller applies as a value. Names defined further down the file are not
# missing yet, and the preparation of the enclosing kernel reads the same
# recipes, so it reports for them.
const _UNBOUND_NAMES_DEFERRED = :ReactiveKernels_unbound_names_deferred
_deferring_unbound_names(f) = task_local_storage(f, _UNBOUND_NAMES_DEFERRED, true)

# Report the undefined names of plan `p` under the setting of the preparation in
# progress: warn once per process for each, or refuse the preparation.
function _check_unbound_names(p::Plan)
    get(task_local_storage(), _UNBOUND_NAMES_DEFERRED, false)::Bool && return nothing
    found = _unbound_names!(_UnboundName[], p, Symbol[])
    isempty(found) && return nothing
    _unbound_names() === :error &&
        throw(UnboundNameError(unique!(String[_unbound_name_message(u) for u in found])))
    for u in found
        message = _unbound_name_message(u, Ref(false))
        @warn message _group = :unbound_names maxlog = 1 _id = (:unbound_name, message)
    end
    nothing
end
