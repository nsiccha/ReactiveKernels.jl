# The steps of a kernel, one by one, for `ProceduresWGSL.refusal`.

"""
    wgsl_refusals(kernel::KernelSpec, inputs...; have, want) -> WGSLRefusals

Everything in a kernel that [`wgsl_source`](@ref) refuses, which itself stops at the
first. The kernel runs natively for `inputs`, step by step, and each step is tried
alone with the values that it really gets, also when a step before it was refused.
The result lists the refused steps in their order, each with its code. It is empty
when the whole kernel prints as a shader.

A `plate` or a `scan` is one step, and its message names the first thing in it. When
every step prints alone and the kernel does not, its refusal stands last, as the step
`the whole kernel`.
"""
function ProceduresWGSL.wgsl_refusals(spec::KernelSpec, arguments...; have = spec.have_names, want = spec.want_names)
    have, want = map(names -> names isa Symbol ? (names,) : Tuple(names), (have, want))
    p = plan(extract(spec; have, want))
    length(p.have) == length(arguments) || throw(Procedures.ProcedureError("the kernel takes ", length(p.have),
        " inputs (", join((v.name for v in p.have), ", "), "), not ", length(arguments)))
    id(v) = canon_id(p.graph, v.id)
    values = Dict{ValueId,Any}(id(v) => x for (v, x) in zip(p.have, arguments))
    refusals = ProceduresWGSL.WGSLRefusal[]
    for r in p.recipes
        reads = unique(id, r.inputs)
        given = Tuple(values[id(v)] for v in reads)
        made = r.op((values[id(v)] for v in r.inputs)...)
        results = length(r.outputs) == 1 ? (made,) : Tuple(made)
        foreach((v, x) -> values[id(v)] = x, r.outputs, results)
        message = _step_refusal(p, r, reads, given, results)
        message === nothing || push!(refusals, ProceduresWGSL.WGSLRefusal(_step_name(r), _step_source(r), _step_line(r.source), message))
    end
    if isempty(refusals)
        message = try
            ProceduresWGSL.wgsl_source(spec, arguments...; have, want)
            nothing
        catch e
            ProceduresWGSL.refusal_message(e)
        end
        message === nothing || push!(refusals, ProceduresWGSL.WGSLRefusal("the whole kernel", "", nothing, message))
    end
    ProceduresWGSL.WGSLRefusals(refusals, length(p.recipes))
end
# One step as a method whose one call is that step.
function _step_refusal(p::Plan, r::Recipe, reads, given, results)
    names = Symbol[]
    for v in (reads..., r.outputs...)
        name = _generated_name(v.name) ? :value : v.name
        while name in names
            name = Symbol(name, "_")
        end
        push!(names, name)
    end
    inputs, outputs = names[1:length(reads)], Tuple(names[length(reads)+1:end])
    ids = Set(canon_id(p.graph, v.id) for v in reads)
    try
        # The checks of an input that the step does not read belong to other steps.
        alone = Plan(p.graph, collect(Value, reads), collect(Value, r.outputs), Recipe[r],
            Dict{ValueId,Recipe}(canon_id(p.graph, o.id) => r for o in r.outputs), r.cost, Recipe[],
            filter(c -> canon_id(p.graph, c.input) in ids && all(x -> !(x isa Value) || canon_id(p.graph, x.id) in ids, c.args), p.checks))
        callee = Procedures.FunctionCallee(:step, prepare(alone); outputs = length(outputs))
        step = Procedures.Call(length(outputs) == 1 ? only(outputs) : outputs, callee, Tuple(inputs))
        method = Procedures.Procedure(:step; inputs = [n => typeof(x) for (n, x) in zip(inputs, given)], outputs,
            types = NamedTuple{outputs}(map(typeof, results)), body = [step])
        ProceduresWGSL.refusal(method, given)
    catch e
        ProceduresWGSL.refusal_message(e)
    end
end
_generated_name(name::Symbol) = startswith(string(name), "##")
function _step_name(r::Recipe)
    names = String[string(v.name) for v in r.outputs if !_generated_name(v.name)]
    isempty(names) ? "a value without a name" : join(names, ", ")
end
_step_source(r::Recipe) = r.source isa Expr ? string(Base.remove_linenums!(copy(r.source))) : r.source isa Union{Symbol,Number} ? string(r.source) : ""
_step_line(ex) = nothing
_step_line(line::LineNumberNode) = line.file === nothing || line.line == 0 ? nothing : line
function _step_line(ex::Expr)
    for a in ex.args
        found = _step_line(a)
        found === nothing || return found
    end
    nothing
end
