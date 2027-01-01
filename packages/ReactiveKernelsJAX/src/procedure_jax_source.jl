# A method made of kernels as one Python module: each kernel emitted by
# `jax_source` in a scope of its own, and the method's function bound to them.

# How a callee is called: the types of its arguments, and which of them are
# integers JAX knows while it traces. A mapped callee gets one slice of what is mapped.
struct _CalleeUse
    types::Tuple
    known::Tuple{Vararg{Bool}}
end
_unmapped(c::Procedures.Callee, use::_CalleeUse) = (c, use)
_unmapped(c::Procedures.Mapped, use::_CalleeUse) = _unmapped(c.callee, _CalleeUse(
    Tuple(m ? Procedures._slice_type(T) : T for (T, m) in zip(use.types, c.mapped)), use.known))

function _callee_uses(p::Procedures.Procedure, static)
    found = IdDict{Procedures.Callee,_CalleeUse}()
    walk(block, known) = for (s, k) in zip(block, known)
        if s isa Procedures.Call
            types = _tuple(Procedures.type_of(p, n) for n in s.inputs)
            c, use = _unmapped(s.callee, _CalleeUse(types, Tuple(T <: Integer && n in k.before for (T, n) in zip(types, s.inputs))))
            earlier = get(found, c, use)
            earlier.types === use.types || throw(Procedures.ProcedureError("procedure `", p.name, "` calls `",
                Procedures.callee_name(c), "` with ", earlier.types, " and with ", use.types, "; give each its own callee"))
            found[c] = _CalleeUse(use.types, map(&, earlier.known, use.known))
        end
        foreach(walk, Procedures.blocks(s), k.inner)
    end
    walk(p.body, Procedures.static_names(p, static))
    found
end

# The kernel a callee stands for, or `nothing` for a call that stays open.
_callee_spec(c::Procedures.Callee, externals) = nothing
function _callee_spec(c::KernelCallee, externals)
    isempty(c.bound) || throw(Procedures.ProcedureError("the kernel `", c.name,
        "` has bound data, which has no JAX translation; make its data inputs of the method"))
    c.spec
end
function _callee_spec(c::Procedures.External, externals)
    given = get(externals, c.name, nothing)
    given === nothing || given isa KernelSpec || throw(Procedures.ProcedureError(
        "`externals` gives the open call `", c.name, "` a ", typeof(given), "; a Python module takes a `KernelSpec`"))
    given
end

# Whether a kernel's module checks nothing but reductions of arrays without
# entries (`_jax_empty_reduction!`).
function _checks_only_reductions(source::AbstractString)
    empties = rstrip(_JAX_EMPTY_REDUCTION)
    occursin(empties, source) && !_jax_text_checks(replace(source, empties => "", "def _rk_check(" => ""))
end
# Such a module with a report that raises the exception `raised` instead, where
# its scope is made for a branch that runs both arms (`ProceduresJAX.SELECTED_HELPER`).
_by_arms_source(source::AbstractString, raised::AbstractString) = replace(source, rstrip(_JAX_EMPTY_REDUCTION) =>
    replace(rstrip(_JAX_EMPTY_REDUCTION), "    _rk_check(valid, message)\n" =>
        "    if _rk_both_arms:\n        raise " * raised * "\n    _rk_check(valid, message)\n"))

"""
    jax_source(procedure::Procedures.Procedure; name = procedure.name, externals = (;),
               static, runtime_checks = :debug_check, doc = nothing) -> JAXSource

A method made of kernels as one Python module with the function
`name(inputs...)`, for `jax.jit` and `jax.vmap`. The method's loops and
branches are those of [`ProceduresJAX.jax_function`](@ref
ReactiveKernelsJAX.ProceduresJAX.jax_function), and each kernel it calls is what
`jax_source` makes of it.

`externals` holds a `KernelSpec` for each open call, by name. An open call
that has none, or a callee that is a function, is a Python callable the caller
passes: the function is then `name(callees, inputs...)`, with a tuple of those
in the order of their first calls.

`static` names the integer inputs that are Python integers while JAX traces,
as for `jax_function`. A kernel that is only ever called with such an integer
takes it as fixed too, so it can size an array with it. `runtime_checks` is that
of the kernels. By default their checks are as the method's own: an ordinary
run is compiled without them, and `jax.experimental.checkify.checkify` of the
function returns the first failure beside the results. Where the map of a
batch is the only step that can fail, the function returns `(error, results)`
itself, and `outputs` in the source's `functions` begins with `"error"`.

A global that is not `const` and that a kernel reads is a keyword of the function.
"""
jax_source(p::Procedures.Procedure)

function Emission.emission(::JAXTarget, ::typeof(jax_source), p::Procedures.Procedure; name = p.name, externals::NamedTuple = NamedTuple(),
                    static = ProceduresJAX.jax_static(p), runtime_checks = :debug_check, doc = nothing)
    static = static isa Symbol ? [static] : collect(Symbol, static)
    uses = _callee_uses(p, static)
    out = IOBuffer()
    println(out, _jax_docstring(_jax_module_docstring(doc, nothing), ""))
    kernels = Tuple{Int,Procedures.Callee,String,Bool}[]
    passed, open_calls, total, reducing = String[], String[], Procedures.Callee[], Procedures.Callee[]
    # The globals that the kernels take as inputs (jax_globals.jl), with their Python names here.
    globals = Pair{_JaxGlobal,String}[]
    taken_names = _push_each!(Symbol[v.name for v in p.variables],
                              Procedures.callee_name(c)::Symbol for c in Procedures.callees(p))
    used = Set{String}(ProceduresJAX._spelling(n) for n in taken_names)
    for (k, callee) in enumerate(Procedures.callees(p))
        c, use = _unmapped(callee, _CalleeUse((), ()))
        use = uses[c]
        spec = _callee_spec(c, externals)
        if spec === nothing
            push!(passed, "callees[$(length(open_calls))]")
            push!(open_calls, String(Procedures.callee_name(c)))
            continue
        end
        source, taken = _in_module_function(spec, use, runtime_checks)
        loops = occursin(r"\bjax\.lax\.(while_loop|fori_loop|scan|map)\(", source)
        reduces = !loops && _checks_only_reductions(source)
        reduces && push!(reducing, callee)
        loops || !reduces && _jax_text_checks(source) || push!(total, callee)
        push!(kernels, (k, c, source, reduces))
        arguments = map(taken) do g
            known = findfirst(x -> first(x).mod === g.mod && first(x).name === g.name, globals)
            known === nothing && (push!(globals, g => _jax_identifier(used, g.name)); known = length(globals))
            ", " * g.key * "=" * last(globals[known])
        end
        push!(passed, isempty(taken) ? "_callee_$k" : "functools.partial(_callee_$k" * join(arguments) * ")")
    end
    doc = "Compute " * join(("`$n`" for n in p.output_names), ", ") * "." *
        (isempty(open_calls) ? "" : " `callees` holds " * join(("`$n`" for n in open_calls), ", ") * ".") *
        replace(_jax_globals_doc([_JaxGlobal(g.mod, g.name, n, g.T, g.static) for (g, n) in globals]), "\n\n" => " ")
    text, names, returns_error = ProceduresJAX.printed_function(p; name, static, bound = passed, doc, total, reducing, keywords = last.(globals))
    helpers(code) = ProceduresJAX.selected_names(code, name)
    selected = occursin(helpers(" = _selected("), text)
    selected && print(out, "from contextvars import ContextVar as _ContextVar\n")
    isempty(globals) || print(out, "import functools\n")
    print(out, ProceduresJAX.jax_prelude())
    selected && print(out, "\n", helpers(ProceduresJAX.SELECTED_HELPER))
    for (k, c, source, reduces) in kernels
        both = selected && reduces
        println(out, "\n\ndef _kernel_$k(", both ? "_rk_both_arms=False" : "", "):\n    \"\"\"The kernel `",
                Procedures.callee_name(c), "`, in a scope of its own.\"\"\"")
        for line in split(chomp(both ? _by_arms_source(source, helpers("_NoEntries")) : source), '\n')
            println(out, isempty(line) ? "" : "    " * line)
        end
        println(out, "\n    return kernel\n\n\n_callee_$k = ",
                both ? helpers("_by_arms") * "(_kernel_$k(), _kernel_$k(True))" : "_kernel_$k()")
    end
    print(out, "\n\n", text)
    inputs = Pair{String,Any}[_named_type(i, Procedures.type_of(p, n)) for (i, n) in zip(names, p.inputs)]
    _push_each!(inputs, _named_type(n, g.T) for (g, n) in globals)
    JAXSource(String(take!(out)), [JAXFunction(String(name), inputs,
        [returns_error ? _named_types("error" => Any) : Pair{String,Any}[];
            Pair{String,Any}[String(f) => Procedures.type_of(p, n) for (f, n) in zip(p.output_names, p.outputs)]])], Dict{Symbol,String}())
end
function _in_module_function(spec::KernelSpec, use::_CalleeUse, runtime_checks)
    have = Tuple(spec.have_names)
    length(have) == length(use.types) || throw(Procedures.ProcedureError("a kernel with the inputs ", have, " is called with ", length(use.types), " values"))
    fixed = Tuple(n for (n, k) in zip(have, use.known) if k)
    want = Tuple(spec.want_names)
    source, globals = task_local_storage(_JAX_METHOD_KERNEL_KEY, true) do
        _jax_with_globals(spec; types = use.types, want = length(want) == 1 ? only(want) : want, runtime_checks, static = fixed)
    end
    # A `from __future__` line is legal only at the start of a file.
    replace(source.text, r"^from __future__ import .*\n"m => ""), globals
end
