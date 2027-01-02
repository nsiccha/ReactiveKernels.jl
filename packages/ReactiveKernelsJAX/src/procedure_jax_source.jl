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

function _callee_uses(p::Procedures.Procedure, static, @nospecialize(results))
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
    walk(p.body, Procedures.static_names(p, static; results))
    found
end

# A kernel of a method as a module: its text, the globals it takes, and which
# of its results are integers that JAX knows while it traces.
struct _KernelModule
    text::String
    globals::Vector{_JaxGlobal}
    known::Vector{Bool}
end

# The kernels of a method that are translated already, each with the arguments
# that were integers JAX knows.
struct _MethodKernels
    externals::NamedTuple
    runtime_checks::Any
    made::IdDict{Procedures.Callee,Dict{Tuple{Vararg{Bool}},_KernelModule}}
end
_MethodKernels(externals, runtime_checks) = _MethodKernels(externals, runtime_checks, IdDict{Procedures.Callee,Dict{Tuple{Vararg{Bool}},_KernelModule}}())
_kernel_module!(kernels::_MethodKernels, c::Procedures.Callee, spec::KernelSpec, use::_CalleeUse) =
    get!(() -> _in_module_function(spec, use, kernels.runtime_checks),
         get!(Dict{Tuple{Vararg{Bool}},_KernelModule}, kernels.made, c), use.known)

# How every callee is called, and the `results` of `static_names` that say so:
# a kernel may read a length from an array, and JAX knows it. Each kernel is one
# module for all its calls, so an argument is known in it where every call knows
# it. That depends on what other kernels return. The search starts where
# every integer a kernel returns is known, and takes back what the modules do
# not confirm. A value is known only if those it is computed from are, so what
# is left when nothing changes holds from the first step of the method on.
function _known_uses(p::Procedures.Procedure, static, kernels::_MethodKernels)
    answers = IdDict{Procedures.Callee,Vector{Bool}}()
    note(block) = for s in block
        foreach(note, Procedures.blocks(s))
        s isa Procedures.Call && _callee_spec(s.callee, kernels.externals) !== nothing || continue
        integer = Bool[Procedures._is_count(Procedures.type_of(p, n)) for n in s.outputs]
        any(integer) && (answers[s.callee] = integer)
    end
    note(p.body)
    results(callee, known) = get(answers, callee, ())
    uses = _callee_uses(p, static, results)
    while !isempty(answers)
        for c in collect(keys(answers))
            answers[c] = _known_results!(kernels, c, uses[c])
        end
        again = _callee_uses(p, static, results)
        changed = false
        for (c, use) in uses
            known = map(&, use.known, again[c].known)
            changed |= known != use.known
            again[c] = _CalleeUse(use.types, known)
        end
        uses = again
        changed || break
    end
    uses, results
end
# A kernel that has no translation is refused where its module is printed.
function _known_results!(kernels::_MethodKernels, c::Procedures.Callee, use::_CalleeUse)
    try
        _kernel_module!(kernels, c, _callee_spec(c, kernels.externals), use).known
    catch e
        e isa JAXEmissionError || rethrow()
        Bool[]
    end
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
takes it as fixed too, so it can size an array with it. An integer that a
kernel computes from these and from the sizes of arrays, as `n = length(x)`
does, is a Python integer as well: a later kernel or a `Reserve` can take a size
from it. One that depends on the entries of an array is not. A loop with
independent passes is one map only if `static` or a literal gives their number.
`runtime_checks` is that of the kernels. By default their checks are as the method's own: an ordinary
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
    translated = _MethodKernels(externals, runtime_checks)
    uses, results = _known_uses(p, static, translated)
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
        made = _kernel_module!(translated, c, spec, use)
        source, taken = made.text, made.globals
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
    text, names, returns_error = ProceduresJAX.printed_function(p; name, static, bound = passed, doc, total, reducing, keywords = last.(globals), results)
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
    known = Bool[]
    source, globals = task_local_storage(_JAX_METHOD_KERNEL_KEY, known) do
        _jax_with_globals(spec; types = use.types, want = length(want) == 1 ? only(want) : want, runtime_checks, static = fixed)
    end
    # A `from __future__` line is legal only at the start of a file.
    _KernelModule(replace(source.text, r"^from __future__ import .*\n"m => ""), globals, known)
end
