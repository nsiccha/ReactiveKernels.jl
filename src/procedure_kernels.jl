# Where the structured method form and kernels meet: a kernel as a callee of a
# procedure, and a procedure as one kernel. `Procedures` itself needs only
# `Base`; this file is the part that knows both.

"""
    KernelCallee(spec::KernelSpec; have, want, bound = (;), name)

A kernel as a callee of a [`Procedures.Procedure`](@ref): the cut of `spec`
from the ports `have` to the ports `want`, by default its own boundary. A
`Procedures.Call` gives the HAVE values in order and takes one output per WANT
name in order. The result types are those of the prepared kernel for the
types of the arguments. `bound` gives inputs their values once and for all, as
in [`prepare`](@ref): a model with its data.
"""
struct KernelCallee <: Procedures.Callee
    name::Symbol
    spec::KernelSpec
    prepared::Any
    inputs::Tuple{Vararg{Symbol}}
    bound::NamedTuple
end
function KernelCallee(spec::KernelSpec; bound::NamedTuple = NamedTuple(),
                      have = Tuple(n for n in spec.have_names if !haskey(bound, n)), want = Tuple(spec.want_names),
                      name::Union{Symbol,Nothing} = nothing)
    view = extract(spec; have = (have..., keys(bound)...), want)
    isempty(view.want_names) && throw(Procedures.ProcedureError("a kernel callee needs at least one WANT name"))
    free = Tuple(n for n in view.have_names if !haskey(bound, n))
    prepared = prepare(view; have = Tuple(view.have_names), bound,
        want = length(view.want_names) == 1 ? only(view.want_names) : Tuple(view.want_names))
    KernelCallee(something(name, Symbol(join(view.want_names, "_"))), view, prepared, free, bound)
end
Base.show(io::IO, c::KernelCallee) = print(io, "KernelCallee(", c.name, ": ", c.spec, ")")

Procedures.callee_name(c::KernelCallee) = c.name
Procedures.callable(c::KernelCallee, externals) = c.prepared
function Procedures.output_types(c::KernelCallee, inputs::Tuple)
    length(inputs) == length(c.inputs) || throw(Procedures.ProcedureError("the kernel `", c.name,
        "` takes ", length(c.inputs), " values (", join(c.inputs, ", "), "), not ", length(inputs)))
    Procedures._split_outputs(c.name, Base.promote_op(c.prepared, inputs...), length(c.spec.want_names), inputs)
end

# What a kernel's statement calls for a callee: a child kernel is spliced as
# any kernel call is, a function is captured, and so is a kernel with bound data.
_procedure_binding(c::KernelCallee, externals) = isempty(c.bound) ? c.spec : c.prepared
_procedure_binding(c::Procedures.FunctionCallee, externals) = c.f
_procedure_binding(c::Procedures.Mapped, externals) = Procedures.MappedFunction(
    _mapped_binding(_procedure_binding(c.callee, externals)), c.mapped)
_mapped_binding(spec::KernelSpec) = KernelCallee(spec).prepared
_mapped_binding(f) = f
function _procedure_binding(c::Procedures.External, externals)
    haskey(externals, c.name) || throw(Procedures.ProcedureError("the open call `", c.name,
        "` needs a kernel or a function: pass `externals = (; ", c.name, " = …)`"))
    externals[c.name]
end

"""
    KernelSpec(procedure::Procedures.Procedure; externals = (;))

A procedure as one kernel: its HAVE ports are the inputs, in order and under
their names, and its one WANT port `result` is the output, or a named tuple of
several. The steps become one statement of ordinary array code, so every
generator that takes a kernel takes the method. Building it evaluates no
Julia code.

A [`KernelCallee`](@ref) is a child kernel of that statement. An open call
takes a `KernelSpec` or a function from `externals`, keyed by its name. A
function is native Julia only, and so is a mapped call for now.
"""
function KernelSpec(p::Procedures.Procedure; externals::NamedTuple = NamedTuple())
    called = Procedures.callees(p)
    names = [Symbol(:callee_, k) for k in eachindex(called)]
    target = Procedures.JuliaTarget(k -> names[k], [names; :result])
    arguments, body, result = Procedures.julia_parts(target, p)
    for (n, a) in zip(p.inputs, arguments)
        first(a.args) === n || throw(Procedures.ProcedureError("the input `", n, "` of procedure `", p.name,
            "` cannot name a kernel port; give it a plain identifier that is not `result` or `callee_<k>`"))
    end
    statement = Expr(:(=), :result, Expr(:block, body..., result))
    KernelSpec(Expr(:(=), Expr(:call, Procedures.spelling(target, p.name), arguments...), Expr(:block, statement));
        mod = @__MODULE__,
        bindings = NamedTuple{Tuple(names)}(Tuple(_procedure_binding(c, externals) for c in called)))
end
