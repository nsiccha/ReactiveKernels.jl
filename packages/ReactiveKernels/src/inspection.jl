"""
    recipe_source(recipe::Recipe)
    recipe_source(operation, nargs::Int)

Read the stored right-hand side of a recipe from [`recipe_inventory`](@ref).
Return `nothing` if it has no source. Otherwise the result has six fields.

- `body` is the stored expression or literal. It can include names introduced
  during graph construction. For executable code see [`code_expr`](@ref).
- `names` gives the names in that text in the order of `recipe.inputs`. A
  child can spell an input `x` that goes by a different name in its caller.
- `mod` is the module in which the equation reads globals, even when it came
  from a child. It is `nothing` when no scope was retained. In particular a
  bare call can keep the callable itself as `recipe.op`, without its local name.
- `captures` is a named tuple of the assigned local bindings recorded with
  the equation, read at the time of this query.
- `unassigned` lists captured names that have no value yet. They still hide
  globals of the same name.
- `reassigned` lists captured names, with or without a value, that Julia lets
  the code around the kernel assign again. The equation reads the value that
  such a name has when it runs, which `captures` may no longer show. Julia
  decides this from the text, so a name that in fact keeps its value can be
  listed too.

An equation in a lazy arm can call a child equation directly. For a call
with a quoted operation as its callee, pass the value of the quote and
the number of positional arguments. This form returns `nothing` unless the
operation retains both the equation and that many parameter names.

The syntax and captured values are borrowed. Leave them unchanged. A source
supplied by hand is metadata and need not describe what the operation does.
"""
function recipe_source(recipe::Recipe)
    _has_source(recipe) || return nothing
    _recipe_bindings(recipe.op, recipe.source, _recipe_source_names(recipe))
end

function recipe_source(@nospecialize(op), nargs::Int)
    op isa _KernelSourceOp || return nothing
    body = getfield(op, :source)
    body isa _NoKernelSource && return nothing
    params = _source_parameter_names(op, body, nargs)
    params === nothing && return nothing
    spelled = _source_symbols!(Set{Symbol}(), body)
    _recipe_bindings(op, body, _spelled_parameter_names(params, spelled, ()))
end

function _recipe_bindings(@nospecialize(op), body, names)
    while op isa _GuardedOp
        op = getfield(op, :f)
    end
    mod = op isa _KernelSourceOp ? getfield(op, :mod) : nothing
    record = _operation_record(op)
    captured = record === nothing ? (;) : _source_captures(record)
    assigned, values, unassigned, reassigned = Symbol[], Any[], Symbol[], Symbol[]
    for (name, value) in pairs(captured)
        if value isa Core.Box
            push!(reassigned, name)
            if !isdefined(value, :contents)
                push!(unassigned, name)
                continue
            end
            value = getfield(value, :contents)
        end
        push!(assigned, name)
        push!(values, value)
    end
    (; body, names, mod, captures = NamedTuple{Tuple(assigned)}(Tuple(values)), unassigned, reassigned)
end

"""
    call_bindings(spec::KernelSpec, call::Expr)

Inspect a nested call such as `call_bindings(child, :(child(x; scale = s)))`.
The caller identifies the kernel. Its name in `call` is for diagnostics.
Use the same argument checks as [`@kernel`](@ref) without running arguments,
defaults or the kernel. Checks that need the values, such as a type check,
remain for execution.

Return a vector in formal order. Each entry gives `name`, whether it is a
`keyword`, and whether it was `omitted`. A supplied argument has its borrowed
`expression` and a `nothing` provider. An omitted one has a `nothing`
expression and its default `provider`, a callable taking the values of **all**
preceding entries in order. Inspecting it does not call it. Formal order
describes the binding, not the order of evaluation in the caller.

A statically invalid call raises the kernel's `ArgumentError`. A splat whose
length or keys depend on execution leaves the binding unknown (`nothing`).
Object endpoints also return `nothing` because they need the owner's inputs.
"""
function call_bindings(spec::KernelSpec, call::Expr)
    Meta.isexpr(call, :call) && !isempty(call.args) ||
        throw(ArgumentError("call_bindings expects a call expression such as `:(f(x))`"))
    getfield(spec, :call_signature) isa _KernelEndpointCallSignature && return nothing
    bound, complete = _kernel_bind_call(call, spec, call, true; for_inspection = true)
    complete || return nothing
    formals = _kernel_call_formals(spec)
    names = [formals.positional; formals.keywords]
    length(names) + 1 == length(bound.args) || return nothing
    map(eachindex(names)) do i
        arg = bound.args[i + 1]
        omitted = arg isa _KernelOmittedArgument
        (; name = names[i], keyword = i > length(formals.positional), omitted,
           expression = omitted ? nothing : arg, provider = omitted ? arg.provider : nothing)
    end
end

"""
    statement_writes(statement, mod::Module, names, counters = ()) -> Vector{Symbol}

Which of the caller's `names` does the [`@kernel`](@ref) statement check see
writes into? Give the syntax and its module, and optionally the names of
indices known to select one entry. The result lists a name once, at its first
detected write on any path. It follows aliases and views. For example,
`a[:] .= x` writes into `a`, while `b = a[:]` gives `b` a copy.

This is a check of syntax. It uses conventions such as a trailing `!` and
can both count a read as a write and miss writes or aliases hidden in opaque
calls. An empty answer does not establish purity or authorize a write.
"""
statement_writes(statement, mod::Module, names, counters = ()) =
    _written_values(statement, mod, names, counters)
