# The steps of a kernel, one by one, for `refusal`.

"""
    wgsl_refusals(kernel::KernelSpec, inputs...; have, want) -> WGSLRefusals

Everything in a kernel that [`wgsl_source`](@ref ReactiveKernels.wgsl_source) refuses, which itself stops at the
first. The result is empty when the whole kernel prints as a shader. Otherwise the
kernel runs natively for `inputs`, step by step, and each step is tried alone with the
values that it really gets, also when a step before it was refused. The result lists
the refused steps in their order, each with its code.

A step that reads a view, or another value that never leaves an item, is tried together
with the steps that make it. A `plate` or a `scan` is one step, and its message names
the first thing in it. When every step prints alone and the kernel does not, its refusal
stands last, as the step `the whole kernel`.
"""
wgsl_refusals

function Emission.emission(target::WGSLTarget, ::typeof(wgsl_refusals), spec::KernelSpec, arguments...; have = spec.have_names, want = spec.want_names)
    have, want = map(names -> names isa Symbol ? (names,) : Tuple(names), (have, want))
    p = plan(extract(spec; have, want))
    length(p.have) == length(arguments) || throw(ProcedureError("the kernel takes ", length(p.have),
        " inputs (", join((v.name for v in p.have), ", "), "), not ", length(arguments)))
    whole = try
        Emission.emission(target, wgsl_source, spec, arguments...; have, want)
        nothing
    catch e
        refusal_message(e)
    end
    refusals = WGSLRefusal[]
    whole === nothing && return WGSLRefusals(refusals, length(p.recipes))
    id(v) = canon_id(p.graph, v.id)
    values = Dict{ValueId,Any}(id(v) => x for (v, x) in zip(p.have, arguments))
    wanted = Set{ValueId}(id(v) for v in p.want)
    # The steps that make a value and print, for those that read it.
    makers = Dict{ValueId,Vector{Recipe}}()
    for r in p.recipes
        made = r.op((values[id(v)] for v in r.inputs)...)
        foreach((v, x) -> values[id(v)] = x, r.outputs, length(r.outputs) == 1 ? (made,) : Tuple(made))
        steps, reads = _step_with_makers(id, r, values, makers)
        message = _step_refusal(p, steps, reads, values)
        message === nothing && foreach(v -> makers[id(v)] = steps, r.outputs)
        # What the kernel returns has to leave the shader.
        for v in r.outputs
            message === nothing && id(v) in wanted && (message = result_refusal(string(v.name), typeof(values[id(v)])))
        end
        if message !== nothing
            push!(refusals, WGSLRefusal(_step_name(r), _step_source(r), _step_line(r.source), message))
        end
    end
    isempty(refusals) && push!(refusals, WGSLRefusal("the whole kernel", "", nothing, whole))
    WGSLRefusals(refusals, length(p.recipes))
end
# Step `r` as the last of the steps to try, and what they read. A value that no shader
# gets from outside, such as a view, comes from its own steps where these print.
function _step_with_makers(id, r::Recipe, values, makers)
    joined = Recipe[]
    for v in r.inputs
        takes_input(typeof(values[id(v)])) || append!(joined, get(makers, id(v), Recipe[]))
    end
    steps = push!(unique(s -> s.id, joined), r)
    made = Set{ValueId}(id(v) for s in steps for v in s.outputs)
    steps, Value[v for v in unique(id, Value[v for s in steps for v in s.inputs]) if !(id(v) in made)]
end
# These steps as a method whose one call they are, with the results of the last.
function _step_refusal(p::Plan, steps, reads, values)
    r = last(steps)
    id(v) = canon_id(p.graph, v.id)
    # The entries of a view that a refused step made.
    given = Tuple(_as_input(values[id(v)]) for v in reads)
    names = Symbol[]
    for v in (reads..., r.outputs...)
        name = _generated_name(v.name) ? :value : v.name
        while name in names
            name = Symbol(name, "_")
        end
        push!(names, name)
    end
    inputs, outputs = names[1:length(reads)], Tuple(names[length(reads)+1:end])
    ids = Set(id(v) for v in reads)
    made_here = Set(id(o) for s in steps for o in s.outputs)
    try
        # The checks of an input that the step does not read belong to other steps.
        alone = Plan(p.graph, collect(Value, reads), collect(Value, r.outputs), collect(Recipe, steps),
            Dict{ValueId,Recipe}(id(o) => s for s in steps for o in s.outputs), sum(s -> s.cost, steps), Recipe[],
            filter(c -> (canon_id(p.graph, c.input) in ids || c.called && canon_id(p.graph, c.input) in made_here) &&
                        all(x -> !(x isa Value) || id(x) in ids || id(x) in made_here, c.args), p.checks))
        kinds = [typeof(values[id(v)]) for v in r.outputs]
        # A view goes on as an array with its entries, for which the item has storage.
        own = findall(T -> _owned_type(T) !== T, kinds)
        made = Symbol[k in own ? Symbol(n, "_made") : n for (k, n) in enumerate(outputs)]
        callee = Procedures.FunctionCallee(:step, prepare(alone); outputs = length(outputs))
        body = Any[Procedures.Call(length(made) == 1 ? only(made) : Tuple(made), callee, Tuple(inputs))]
        append!(body, Procedures.Call(outputs[k], Procedures.FunctionCallee(:entries, _entries), made[k]) for k in own)
        types = merge(NamedTuple{Tuple(made)}(Tuple(kinds)), NamedTuple{outputs}(Tuple(map(_owned_type, kinds))))
        method = Procedures.Procedure(:step; inputs = [n => typeof(x) for (n, x) in zip(inputs, given)], outputs, types, body)
        refusal(method, given)
    catch e
        refusal_message(e)
    end
end
_as_input(x) = takes_input(typeof(x)) || !(_owned_type(typeof(x)) <: Array) ? x : convert(_owned_type(typeof(x)), x)
_entries(x::AbstractArray) = copy(x)
_entries(x::AbstractVector{<:AbstractArray}) = [copy(v) for v in x]
# The type of the array that holds the entries of a view, a reshaped one, or a list of them.
_owned_type(@nospecialize(T)) = T <: AbstractArray && !isbitstype(T) && isconcretetype(eltype(T)) ? Array{_owned_type(eltype(T)),ndims(T)} : T
_generated_name(name::Symbol) = startswith(string(name), "##")
function _step_name(r::Recipe)
    names = String[string(v.name) for v in r.outputs if !_generated_name(v.name)]
    isempty(names) ? "a value without a name" : join(names, ", ")
end
# The statement as it was written: one written with `@.` is recorded as calls with a dot
# and shows as the dotted operators again.
_step_source(r::Recipe) = r.source isa Expr ? _display_text(Base.remove_linenums!(copy(r.source))) : r.source isa Union{Symbol,Number} ? string(r.source) : ""
_step_line(ex) = nothing
_step_line(line::LineNumberNode) = line.file === nothing || line.line == 0 ? nothing : line
function _step_line(ex::Expr)
    for a in ex.args
        found = _step_line(a)
        found === nothing || return found
    end
    nothing
end
