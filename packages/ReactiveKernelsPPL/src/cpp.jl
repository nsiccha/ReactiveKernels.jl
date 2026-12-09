# Portable C++ of built `@rkppl` programs (snag `rkppl-portable-c-480e6ade`,
# decision `0iahc5y`). As `jax_source(built, plan)` does for JAX, the program
# is translated over the sampler boundary (`_query_have`) and the data stay
# inputs, so one source serves every binding of the program. An entry takes the
# model's own data names. What the binding derives from them, the data-only
# definitions it evaluates, and the likelihoods' data-only normalizer sums,
# which native preparation folds, are computed in the graph by the
# `want = :data` entry, once per data set, and every other entry takes them as
# inputs.

"""
    cpp_source(built, plan; want = :sampler, name = :kernel, runtime = :portable,
               gradient = (), have = ()) -> String

C++17 source of one entry of the `build_kernel` output `built`, through
`ReactiveKernels.cpp_source`. `plan` is a binding of the same program, as for
[`prepare_query`](@ref); its values only type the inputs, and the data stay
run-time inputs, so one source serves every data set of the program.

`want` selects what the entry computes:

- a preset of [`WORKFLOW_WANTS`](@ref): `:sampler` (the log density a sampler
  targets: prior, likelihood and log Jacobian), `:prior`, `:likelihood`,
  `:log_jacobian`;
- any other value of the program by name: a parameter, or a definition such
  as a trajectory `traj = exp.(eta)`;
- a tuple of those, or a named tuple, whose names then name the fields of the
  output record;
- `:data`, the data entry (below).

The entry takes `unconstrained`, the packed unconstrained parameters in the
order of `coordinate_names(built.layout)`, then the model's data by the names
the model reads them, in sorted order; the declarations
`ReactiveKernels.cpp_header` returns name them. Lengths and extents stay
run-time values: a declared array `b[1:K]` reads `K` from its argument, and the
length of `unconstrained` must be the layout's total for that data, else the
entry returns status 2, the length error, as native evaluation throws.

What binding computes from the data, the model's data-only definitions such as
`lnrm = log(sum(cases) / length(cases))`, every entry takes as inputs too,
after the data. So does the data-only part of a likelihood's log density that
native preparation folds to one constant: a count law's (Poisson, binomial,
negative binomial: the sum of `-loggamma(y + 1)` and the like) or the
`lognormalizer` sum of a law whose `observation_logdensity_split` holds, such
as LogNormal. It comes after those, under its generated name such as
`_ppl_lnorm_y_resp`. The data entry, `want = :data`,
computes them all in the graph from the data alone: call it once per data set
and pass what it returns to the other entries, which then compute only what
reads the parameters. A model with neither has no data entry.

`have` cuts the program: it names values of the program the entry takes as
given instead of computing them, such as a parameter, a definition or a
submodel's value by its path (`have = (:R, Symbol("delays.delay_params"))`).
The entry then computes `want` from them, the data and `unconstrained`, as
`ReactiveKernels.cpp_source(built.spec; have, want)` would, but it still takes
the data by the model's names: the given values follow the data entry's
values, in the order `have` names them, each under the name `have` gives it,
and with the type the program declares for it or else the type of its value at
the binding, an array dense. `unconstrained` stays the first input; a cut that
reads none of its coordinates leaves it unread, and its length is then not
checked.
`have` may not name `unconstrained`, a datum or a value the data entry
computes, and the data entry takes none.

`runtime = :portable` (the default) returns an integer status and writes its
result through caller-owned pointers; `runtime = :exceptions` returns the
value and throws. See `ReactiveKernels.cpp_source` for both C ABIs: one scalar
or vector output takes plain arguments, while several outputs, or a matrix,
use the input and output records `cpp_header` declares.

`gradient = :unconstrained` adds the entry's value-and-gradient function
`name_gradient`, as `ReactiveKernels.cpp_source`'s `gradient` does: it takes
the entry's inputs, writes the value, and writes the derivative of the value
with respect to `unconstrained`, a buffer of its length. Static Enzyme
computes it, so the source then compiles only with the Enzyme plugin. It
needs `runtime = :portable` and one scalar `want`, such as `:sampler`. The
derivative is with respect to the packed parameters only: naming a data input,
or asking a gradient of the data entry, is refused.

`cpp_entry(built, plan; ...)` returns the portable entry with its argument
layout, from which ReactiveKernels writes its R and WebAssembly bindings.

Not translated yet, each refused naming it: integer parameters, a response
with missing entries, and a definition whose
computation in the graph reads a function with no C++ translation.
"""
ReactiveKernels.cpp_source(built::NamedTuple, plan::StructuralPlan; want = :sampler,
                           name = :kernel, runtime = :portable, gradient = (), have = ()) =
    # In the latest world, as `ReactiveKernels.cpp_source` translates: a
    # program built in the caller's own function call has methods its world
    # does not see.
    ReactiveKernels._translate_in_latest_world(String) do
        _cpp_source_of(built, plan, want, name, runtime, gradient, have)
    end

"""
    cpp_header(built, plan; kwargs...) -> String

The C declarations of `cpp_source(built, plan; kwargs...)`.
"""
ReactiveKernels.cpp_header(built::NamedTuple, plan::StructuralPlan; kwargs...) =
    ReactiveKernels.cpp_header(ReactiveKernels.cpp_source(built, plan; kwargs...))

"""
    cpp_entry(built, plan; want = :sampler, name = :kernel, gradient = (), have = ()) -> CppEntry

The portable C++ entry `cpp_source(built, plan; want, name, gradient, have)` writes,
translated once and returned as a `ReactiveKernels.CppEntry`: its `source` is
that source, and `cpp_header(entry)`, `cpp_r_bindings`, `cpp_r_registration`
and `cpp_wasm_bindings` write its header and its R and WebAssembly bindings
from the argument layout the translation recorded, as for a kernel's entry.
`want`, `name`, `gradient` and `have` are `cpp_source`'s, with its refusals;
the runtime is the portable one. A cut's entry, `have = (…)`, takes the
model's data names and the given values' own names, so its R and WebAssembly
bindings take them too.

`cpp_r_bindings(built, plan; kwargs...)` and
`cpp_wasm_bindings(built, plan; kwargs...)` bind the one entry these keywords
select. To bind several entries of a program in one file, such as the data
entry and the density, pass their entries together.
"""
ReactiveKernels.cpp_entry(built::NamedTuple, plan::StructuralPlan; want = :sampler,
                          name = :kernel, gradient = (), have = ()) =
    ReactiveKernels._translate_in_latest_world(ReactiveKernels.CppEntry) do
        entry, types, ports = _cpp_entry_plan(built, plan, want, gradient, have)
        ReactiveKernels.cpp_entry(entry; types, name, gradient = ports)
    end

# A binding, or a model with nothing to bind, is the plan `bind_data` lowers it
# to, as for every other entry point that reads a bound plan (`_bound_plan`).
ReactiveKernels.cpp_source(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_source(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_header(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_header(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_entry(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_entry(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_r_bindings(built::NamedTuple, plan::Union{StructuralPlan,_PlanSource}; kwargs...) =
    ReactiveKernels.cpp_r_bindings(ReactiveKernels.cpp_entry(built, plan; kwargs...))
ReactiveKernels.cpp_wasm_bindings(built::NamedTuple, plan::Union{StructuralPlan,_PlanSource}; kwargs...) =
    ReactiveKernels.cpp_wasm_bindings(ReactiveKernels.cpp_entry(built, plan; kwargs...))

"""
    entry_data(plan; derived = true) -> NamedTuple
    entry_data(built, plan; derived = true) -> NamedTuple

The data of the binding `plan` as one record, as the entries of
[`cpp_source`](@ref) and [`entry_kernel`](@ref) take them: a `NamedTuple` of
the model's data under the names the model reads them, in sorted order, then
what binding computed from them (data-only definitions, presence masks, plate
extents and response ranges), in sorted order, then the data-only normalizer
sums of the model's likelihoods, in sorted order. These are the inputs
`cpp_header` declares after `unconstrained`, in its order. `derived = false`
leaves out what binding computed and the normalizer sums: the record the data
entry (`want = :data`) takes.

`plan` is a bound plan, a model bound to its data, or a model with nothing to
bind, as for `cpp_source`. The values are the binding's. A normalizer sum is a
value of the program, not of the binding: its value is the one native
preparation folds (`prepare_query`), on `built`, the `build_kernel` output of
the program. Without `built`, a model whose program has a normalizer sum is
built (a retained `@rkppl` model reuses its last build); pass the build you
already have to skip that. Values from another binding of the same program
form that binding's record, so one kernel or C++ entry serves both. Integer
parameters are refused, as `cpp_source` refuses them.
"""
entry_data(m::_PlanSource; kwargs...) = entry_data(_bound_plan(m); kwargs...)
entry_data(built::NamedTuple, m::_PlanSource; kwargs...) =
    entry_data(built, _bound_plan(m); kwargs...)
function entry_data(plan::StructuralPlan; derived::Bool = true)
    isbound(plan) || throw(ContractValidationError(
        "[cpp] entry_data requires a bound plan (bind_data first)"))
    derived && _emits_normalizer(plan) &&
        return entry_data(build_kernel(plan), plan)
    inputs, computed = _cpp_boundary(plan, _query_have(plan))
    _entry_record(nothing, plan, inputs, computed, derived)
end
function entry_data(built::NamedTuple, plan::StructuralPlan; derived::Bool = true)
    built, _, inputs, computed = _entry_boundary(built, plan, "entry_data")
    _entry_record(built, plan, inputs, computed, derived)
end

# The record of `inputs` and, with `derived`, the `computed` ports: the
# binding's values, and native preparation's of a normalizer sum, which the
# binding does not hold, on `built`.
function _entry_record(built, plan, inputs, computed, derived)
    raw = [p for p in inputs if first(p) !== :unconstrained]
    ports = Symbol[first.(raw); derived ? computed : Symbol[]]
    names = Symbol[last.(raw); derived ? computed : Symbol[]]
    bound = _query_bound(plan)
    sums = Symbol[p for p in ports if !haskey(bound, p)]
    folded = Dict{Symbol,Any}(zip(sums, _folded_values(built, plan, sums)))
    NamedTuple{Tuple(names)}(Tuple(haskey(bound, p) ? bound[p] : folded[p] for p in ports))
end

# The values preparation folds the data-only `names` to, at the binding's
# data. They read no parameter, so any point of the layout's length gives them.
_folded_values(built, plan, names) = isempty(names) ? () : let
    q = prepare_query(built, plan, Tuple(names))
    value = Base.invokelatest(q, zeros(built.layout.total))
    length(names) == 1 ? (value,) : value
end

# Whether the program `plan` generates sums a likelihood's normalizer
# (`_normalizer_names`), so that its record needs the program's build.
function _emits_normalizer(plan::StructuralPlan)
    names = Set{Symbol}(n for r in plan.responses for n in _normalizer_names(r.label))
    !isempty(names) && _assigns_any(kernel_expr(plan, assign_layout(plan)), names)
end
_assigns_any(x, names) = false
function _assigns_any(ex::Expr, names)
    if ex.head === :(=)
        lhs = Meta.isexpr(ex.args[1], :(::)) ? ex.args[1].args[1] : ex.args[1]
        lhs in names && return true
    end
    any(a -> _assigns_any(a, names), ex.args)
end

"""
    entry_kernel(built, plan; want = :sampler, record = :data, have = ()) -> KernelSpec

The entry `cpp_entry(built, plan; want)` translates, as a kernel. Its inputs
are `unconstrained`, the packed unconstrained parameters in the order of
`coordinate_names(built.layout)`, and `data`, a record such as
[`entry_data`](@ref) returns. Its outputs are the selection `want`, read as
`cpp_source` reads it: a preset of [`WORKFLOW_WANTS`](@ref) such as `:sampler`,
a value of the program by name, or a tuple or named tuple of those. The
outputs are their ports, in that order (`workflow_wants(:sampler)` for
`:sampler`). `want = :data` is the data entry: its only input is the record of
the data alone (`entry_data(plan; derived = false)`), and it returns what
binding computes from them and the likelihoods' normalizer sums, in
`entry_data`'s order.

The kernel reads each datum from the record by its name, and the record is a
run-time input, so one kernel serves every data set of the program, as one
C++ source does. Prepare it, differentiate it with respect to `unconstrained`,
or call it from another kernel, whose `cpp_source` then translates it as
`cpp_entry` does:

    data = entry_data(bound)
    k = entry_kernel(built, bound)
    prepare(k)(u, data)       # the log density a sampler targets, at u
    ReactiveKernels.ad_value_and_gradient_kernel(k, AutoEnzyme();
        active = :unconstrained, want = workflow_wants(:sampler))

`have` is `cpp_entry`'s cut: the given values are inputs of their own after
the record, in the order `have` names them, and are not fields of it:

    k = entry_kernel(built, bound; have = (:k,), want = :traj)
    prepare(k)(u, data, k_value)

It is built with `ReactiveKernels.record_input` and evaluates no source.
`plan` is as for `cpp_entry`, and so are the refusals. `record` names the
record's input; a program value of that name is refused, naming the keyword.
"""
entry_kernel(built::NamedTuple, m::_PlanSource; kwargs...) =
    entry_kernel(built, _bound_plan(m); kwargs...)
function entry_kernel(built::NamedTuple, plan::StructuralPlan; want = :sampler,
                      record::Symbol = :data, have = ())
    _, spec, inputs, derived = _entry_boundary(built, plan, "entry_kernel")
    haskey(getfield(spec, :ports), record) && throw(ContractValidationError(
        "[cpp] the program has a value `$record`, the name of the data record's input; " *
        "name the record another way with `record`"))
    given = _entry_given(spec, inputs, derived, want, have)
    have, wants, _ = _entry_selection(plan, spec, inputs, derived, want, given)
    # Each datum by the caller's name, each derived value by its own; the
    # given values stay inputs of their own.
    labels = Dict{Symbol,Symbol}(inputs)
    fields = [get(labels, port, port) => port for port in have
              if port !== :unconstrained && !(port in given)]
    k = ReactiveKernels.extract(spec; have, want = Tuple(first.(wants)))
    ReactiveKernels.record_input(k, record => fields)
end

# The entries' boundary, from the sampler boundary `base`. `inputs` pairs each
# input port with the name the caller passes it by: a scalar datum `s` reaches
# the program as its bound copy `_rkppl_value_s` (`s = _bound_value(...)` is a
# definition the graph computes), and the observed value of a conditioned
# declaration `y` as `_rkppl_conditioned_y`. `derived` are the ports binding
# computes from the data: data-only definitions, presence masks, plate extents
# and response ranges. Frozen values stay inputs by their own names: they come
# from another binding. `_entry_boundary` adds the normalizer sums.
function _cpp_boundary(plan::StructuralPlan, base)
    exprs, _ = _definition_exprs(plan)
    frozen = Set{Symbol}(_frozen_graph_names(plan))
    conditioned = _conditioned_inputs(plan)
    internal = Set{Symbol}(_observed_mask_name(nm) for nm in base)
    for (_, iterator) in _value_plate_iterators(plan)
        push!(internal, _value_extent_input(iterator))
    end
    for r in plan.responses
        _response_indexed_range(r) && push!(internal, _response_range_input(r.label))
    end
    inputs = Pair{Symbol,Symbol}[]
    derived = Symbol[]
    for nm in base
        str = String(nm)
        authored = startswith(str, "_rkppl_value_") ? Symbol(chopprefix(str, "_rkppl_value_")) :
            startswith(str, "_rkppl_conditioned_") ? Symbol(chopprefix(str, "_rkppl_conditioned_")) :
            nothing
        if nm === :unconstrained || nm in frozen
            push!(inputs, nm => nm)
        elseif nm === :_ppl_discrete
            throw(ContractValidationError("[cpp] a model with integer parameters has no " *
                "C++ entry yet; its continuous parameters' queries do (`prepare_query`)"))
        elseif authored !== nothing && startswith(str, "_rkppl_value_") &&
                _is_bound_value_call(get(exprs, authored, nothing))
            push!(inputs, nm => authored)
        elseif authored !== nothing && authored in conditioned &&
                _conditioned_input(authored) === nm && !(authored in base)
            push!(inputs, nm => authored)
        elseif haskey(exprs, nm)
            # A bound value's own definition reads its copy above.
            _is_bound_value_call(exprs[nm]) || push!(derived, nm)
        elseif nm in internal
            push!(derived, nm)
        else
            push!(inputs, nm => nm)
        end
    end
    # `unconstrained` first, then the data by the names the caller passes,
    # then what the data entry computes, each in sorted order.
    sort!(inputs; by = p -> (first(p) !== :unconstrained, last(p)))
    inputs, sort!(derived)
end

# A selection's value ports, with the name each takes in an output record.
_cpp_want(w::Symbol) = get(WORKFLOW_WANTS, w, w)
_cpp_wants(w::Symbol) = [_cpp_want(w) => w]
_cpp_wants(w::Tuple) = [_cpp_want(x) => x for x in w]
_cpp_wants(w::NamedTuple) = [_cpp_want(x) => k for (k, x) in pairs(w)]
_cpp_wants(w) = throw(ArgumentError("[cpp] `want` is a value's name, a preset, " *
    "`:data`, or a tuple or named tuple of names and presets; got $(repr(w))"))

_cpp_relabel(v::ReactiveKernels.Value{T}, labels) where {T} =
    ReactiveKernels.Value{T}(v.id, get(labels, v.name, v.name), v.declaration)

function _cpp_source_of(built, plan, want, name, runtime, gradient, have)
    entry, types, ports = _cpp_entry_plan(built, plan, want, gradient, have)
    ReactiveKernels.cpp_source(entry; types, name, runtime, gradient = ports)
end

# The one cut `cpp_source`, `cpp_entry` and `entry_kernel` take: RK's plan of
# the entry, its inputs and outputs named by the caller's names, the types of
# its inputs, and the gradient ports.
function _cpp_entry_plan(built, plan, want, gradient, have)
    built, spec, inputs, derived = _entry_boundary(built, plan, "cpp_source")
    given = _entry_given(spec, inputs, derived, want, have)
    # RK's own reading of `gradient`: a name or a tuple of names, none twice.
    ports = ReactiveKernels._cpp_gradient_ports(gradient)
    _cpp_check_gradient(ports, want, inputs, derived)
    data = _query_bound(plan)
    types = merge((; unconstrained = Vector{Float64}),
                  NamedTuple{keys(data)}(map(typeof, Tuple(data))))
    have, wants, p = _entry_selection(plan, spec, inputs, derived, want, given)
    # A normalizer sum has no binding value: its port declares its type.
    input_types = Any[haskey(types, v.name) ? types[v.name] : _declared_type(v) for v in p.have]
    # The entry's C names are the caller's: the model's data names, the
    # selection's names for the output record, and the given values' names.
    labels = Dict{Symbol,Symbol}(inputs)
    # `plan` keeps one input per value asked for, in order, under the value's
    # own name: a given value reached through an alias (`sigma`, a submodel's
    # return `sigma.scale`) arrives under its alias class's name. A given
    # value's port takes its declared type when concrete, else the type the
    # caller passes its value as (`_entry_type`), which one native evaluation
    # gives, as it gives `entry_data` the normalizer sums.
    length(p.have) == length(have) || throw(ContractValidationError("[cpp] `have` " *
        "names a value the entry already takes as another input; name each value once"))
    slots = [i for (i, nm) in enumerate(have) if nm in given]
    untyped = [i for i in slots if !isconcretetype(input_types[i])]
    for (i, value) in zip(untyped, _folded_values(built, plan, [have[i] for i in untyped]))
        input_types[i] = _entry_type(value)
    end
    for i in slots
        labels[p.have[i].name] = have[i]
    end
    outputs = Dict{Symbol,Symbol}(wants)
    entry = ReactiveKernels.Plan(p.graph, [_cpp_relabel(v, labels) for v in p.have],
        [_cpp_relabel(v, outputs) for v in p.want], p.recipes, p.producer, p.cost,
        p.candidates, p.checks)
    entry, input_types, ports
end

# The build of a bound `plan` and the entries' boundary over it
# (`_cpp_boundary`), checked as every entry checks it; `what` names the caller
# in the refusal of an unbound plan.
function _entry_boundary(built, plan, what)
    built = _binding_build(built, plan)
    isbound(plan) || throw(ContractValidationError(
        "[cpp] $what requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    inputs, derived = _cpp_boundary(plan, _query_have(plan))
    built, built.spec, inputs, [derived; _entry_normalizers(built.spec, plan)]
end

_declared_type(::ReactiveKernels.Value{T}) where {T} = T

# The type an entry's caller passes a given value as: an array dense, as the
# C ABI takes it (a value the program computes may be a view), a tuple
# elementwise, anything else as it is.
_entry_type(x) = typeof(x)
_entry_type(::AbstractArray{T,N}) where {T,N} = Array{T,N}
_entry_type(x::Tuple) = Tuple{map(_entry_type, x)...}

# The likelihoods' data-only normalizer sums the program computes
# (`_normalizer_names`), sorted: native preparation folds them to constants,
# so the entries take them as inputs, after what binding computes, and the
# data entry computes them once per data set. Each reads the response and its
# trials and weights, which are data (`weighted` refuses a weight that is not).
function _entry_normalizers(spec, plan::StructuralPlan)
    ports = getfield(spec, :ports)
    sort!(Symbol[n for r in plan.responses for n in _normalizer_names(r.label)
                 if haskey(ports, n)])
end

# The values a cut's caller gives (`have`), checked against the entries'
# boundary: the data, under their ports' names and the caller's, and what the
# data entry computes are inputs already, and the data entry takes nothing else.
function _entry_given(spec, inputs, derived, want, have)
    taken = Set{Symbol}(Iterators.flatten((first.(inputs), last.(inputs), derived)))
    given = _given_values("[cpp]", spec, taken, have)
    want === :data && !isempty(given) && throw(ContractValidationError("[cpp] the data " *
        "entry (`want = :data`) computes from the data alone, so it takes no given " *
        "values (`have`)"))
    given
end

# The values a cut's caller gives instead of the program computing them
# (`have`): values of the program by name, in the order named. `taken` names
# what the boundary takes already (the packed point, the data under every name,
# what binding computes from them); `what` prefixes a refusal.
function _given_values(what, spec, taken, have)
    given = have isa Symbol ? (have,) : Tuple(have)
    ports = getfield(spec, :ports)
    for nm in given
        nm isa Symbol || throw(ArgumentError("$what `have` names values of the " *
            "program by their names, Symbols; got $(repr(nm))"))
        nm === :unconstrained && throw(ContractValidationError("$what `have` names " *
            "`unconstrained`, which a query or an entry already takes first"))
        nm in taken && throw(ContractValidationError("$what `have` names `$nm`, which " *
            "comes from the data; give values the program computes, such as a " *
            "parameter or a definition"))
        haskey(ports, nm) || throw(ContractValidationError("$what `have` names `$nm`, " *
            "which is not a value of the program"))
    end
    allunique(given) || throw(ContractValidationError("$what `have` names `" *
        string(first(n for n in given if count(==(n), given) > 1)) * "` twice"))
    given
end

# An entry's HAVE ports, its WANT (port => name in an output record) and RK's
# plan of the cut, refused as every entry refuses it.
function _entry_selection(plan, spec, inputs, derived, want, given = ())
    data_inputs = Tuple(first(p) for p in inputs if first(p) !== :unconstrained)
    # The data entry's cut: every derived input from the data alone. A derived
    # input the graph cannot compute from the data (the presence mask of a
    # response with missing entries) has no C++ entry yet, also for the
    # entries that read it.
    if !isempty(derived)
        try
            _absent_refusal(plan, spec, data_inputs, Tuple(derived)) do
                ReactiveKernels.plan(spec; have = data_inputs, want = Tuple(derived))
            end
        catch e
            e isa ReactiveKernels.PlanningError || rethrow()
            missing_ = [d for d in derived if !_cpp_plans(spec, data_inputs, d)]
            throw(ContractValidationError("[cpp] the program cannot compute " *
                join(("`$d`" for d in missing_), ", ") * " from the data in the graph, " *
                "so it has no C++ entry yet; binding computes it on the host"))
        end
    end
    if want === :data
        isempty(derived) && throw(ContractValidationError("[cpp] this model computes " *
            "nothing from its data before its entries: they take the data as given, " *
            "so it has no `want = :data` entry"))
        have, wants = data_inputs, [d => d for d in derived]
    else
        have, wants = (first.(inputs)..., derived..., given...), _cpp_wants(want)
    end
    p = _absent_refusal(plan, spec, have, Tuple(first.(wants))) do
        ReactiveKernels.plan(spec; have, want = Tuple(first.(wants)))
    end
    have, wants, p
end

# A gradient entry differentiates with respect to the packed parameters. The
# data, what the data entry computes from them, and frozen values (data-only
# definitions of another binding) stay constant, so naming one is refused
# here. RK checks every other name against the entry's inputs, which carry the
# caller's names (`labels` above), so an internal port is not an input, and
# refuses a runtime, WANT or port type its gradient entry does not support.
function _cpp_check_gradient(ports, want, inputs, derived)
    isempty(ports) && return nothing
    want === :data && throw(ContractValidationError("[cpp] the data entry " *
        "(`want = :data`) computes from the data alone, so it has no gradient entry; " *
        "ask `gradient = :unconstrained` of an entry that reads the parameters, " *
        "such as `want = :sampler`"))
    data = Set{Symbol}(last(p) for p in inputs if first(p) !== :unconstrained)
    union!(data, derived)
    for port in ports
        port in data && throw(ContractValidationError("[cpp] `gradient` names `$port`, " *
            "a data input: a gradient entry differentiates with respect to " *
            "`unconstrained`, the packed parameters, and keeps the data constant"))
    end
    nothing
end

_cpp_plans(spec, have, want) =
    try
        ReactiveKernels.plan(spec; have, want = (want,))
        true
    catch e
        e isa ReactiveKernels.PlanningError || rethrow()
        false
    end

# A per-element bound whose size differs from its declared array's
# (`_array_prior_cells`): the dimension error, status 1
# (`std::invalid_argument` in the exception runtime), where native evaluation
# throws a `DimensionMismatch`. The message names no sizes, which the C++
# message does not format.
ReactiveKernels._cpp_external_call(ctx, ::typeof(_array_prior_cells_mismatch), args) =
    ReactiveKernels._cpp_throw!(ctx, Any[ReactiveKernels._cpp_exception(ctx, DimensionMismatch,
        Any[ReactiveKernels._cpp_literal(ctx, "a per-element prior argument does not match " *
            "the size of its array")])])

# The length check of a multivariate slice prior's vector argument
# (`_check_slice_vector_arg`), such as a Dirichlet's concentration: a vector
# shared by every slice must have the slices' length, else the dimension error
# as above. An argument given per slice is not translated yet.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_check_slice_vector_arg), args)
    length(args) == 4 || ReactiveKernels._cpp_error(ctx, "`_check_slice_vector_arg` takes four operands")
    a = ReactiveKernels._cpp_value(ctx, args[2])
    a.T <: AbstractVector || ReactiveKernels._cpp_error(ctx, "a multivariate slice prior's ",
        "argument given per slice (", a.T, ") is not translated yet; a vector shared by every slice is")
    k = ReactiveKernels._cpp_value(ctx, args[4])
    message = ReactiveKernels._cpp_string_literal("a slice prior's vector argument does not " *
        "have the length of its slices")
    ReactiveKernels._cpp_guard!(ctx, "rk_cpp::length($(a.code)) != $(k.code)", 1,
        "std::invalid_argument($message)")
    ReactiveKernels._CppValue("", Nothing)
end

# The simplex of `u[lo:hi]` and its log-Jacobian, Stan's transform step for
# step as `_simplex_constrain_logjac_native!` (`layout.jl`) and `_JAX_SIMPLEX`
# compute them: the log weights relative to the first into the result, their
# `logsumexp` from the largest, then the simplex in place. Both are named
# before the tuple reads them, so reading the tuple twice computes them once.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_simplex_constrain_logjac_kernel), args)
    length(args) == 3 || ReactiveKernels._cpp_error(ctx, "`_simplex_constrain_logjac_kernel` takes three operands")
    u, lo, hi = (ReactiveKernels._cpp_value(ctx, a) for a in args)
    u.T <: AbstractVector{Float64} && lo.T === Int64 && hi.T === Int64 || ReactiveKernels._cpp_error(ctx,
        "the simplex transform of ", (u.T, lo.T, hi.T), " is not translated; of a Float64 vector and two Int64 is")
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    line(s) = ReactiveKernels._cpp_line!(ctx, s)
    point, first, n, p, jac, total, top, r, j, w, z, l = name.((:simplex_point, :simplex_first,
        :simplex_free, :simplex, :simplex_logjac, :simplex_total, :simplex_top, :simplex_log_norm,
        :simplex_position, :simplex_step, :simplex_log_weight, :simplex_log_entry))
    line("auto&& $point = $(u.code);")
    line("const int64_t $first = $(lo.code);")
    line("const int64_t $n = $(hi.code) - $first + 1;")
    line("auto $p = rk_cpp::filled<double>($n + 1, 0.0);")
    line("double $total = 0.0;")
    line("double $top = 0.0;")
    line("for (int64_t $j = 1; $j <= $n; ++$j) {")
    line("  const double $w = rk_cpp::at($point, $first + $j - 1) / " *
         "rk_cpp::sqrt(static_cast<double>($j) * static_cast<double>($j + 1));")
    line("  $total += $w;")
    line("  const double $z = -($total + static_cast<double>($j) * $w);")
    ReactiveKernels._cpp_store!(ctx, p, "$j + 1", z)
    line("  $top = std::max($top, $z);")
    line("}")
    line("double $r = 0.0;")
    line("for (int64_t $j = 1; $j <= $n + 1; ++$j) {")
    line("  $r += std::exp(rk_cpp::at($p, $j) - $top);")
    line("}")
    line("$r = $top + rk_cpp::log($r);")
    line("double $jac = 0.5 * rk_cpp::log(static_cast<double>($n + 1));")
    line("for (int64_t $j = 1; $j <= $n + 1; ++$j) {")
    line("  const double $l = rk_cpp::at($p, $j) - $r;")
    line("  $jac += $l;")
    ReactiveKernels._cpp_store!(ctx, p, j, "std::exp($l)")
    line("}")
    ReactiveKernels._CppValue("std::make_tuple($p, $jac)", Tuple{Vector{Float64},Float64}, (true, false))
end

# The ordered vector of `u[lo:hi]`, step for step as `_ordered_constrain_native!`
# (`layout.jl`) and `_JAX_ORDERED` compute it: `y[1] = u[lo]`, then
# `y[i] = y[i - 1] + exp(u[lo + i - 1])`. Its length is read when the entry
# runs, so one source serves every length, 0 and 1 included. The
# log-Jacobian, `sum(u[lo + 1:hi])`, is the graph's own sum over the tail.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ordered_constrain_kernel), args)
    length(args) == 3 || ReactiveKernels._cpp_error(ctx, "`_ordered_constrain_kernel` takes three operands")
    u, lo, hi = (ReactiveKernels._cpp_value(ctx, a) for a in args)
    u.T <: AbstractVector{Float64} && lo.T === Int64 && hi.T === Int64 || ReactiveKernels._cpp_error(ctx,
        "the ordered transform of ", (u.T, lo.T, hi.T), " is not translated; of a Float64 vector and two Int64 is")
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    line(s) = ReactiveKernels._cpp_line!(ctx, s)
    point, first, n, y, i = name.((:ordered_point, :ordered_first, :ordered_length,
        :ordered, :ordered_position))
    line("auto&& $point = $(u.code);")
    line("const int64_t $first = $(lo.code);")
    line("const int64_t $n = $(hi.code) - $first + 1;")
    line("auto $y = rk_cpp::filled<double>($n, 0.0);")
    line("if ($n >= 1) {")
    ReactiveKernels._cpp_store!(ctx, y, "1", "rk_cpp::at($point, $first)")
    line("}")
    line("for (int64_t $i = 2; $i <= $n; ++$i) {")
    ReactiveKernels._cpp_store!(ctx, y, i,
        "rk_cpp::at($y, $i - 1) + std::exp(rk_cpp::at($point, $first + $i - 1))")
    line("}")
    ReactiveKernels._CppValue(y, Vector{Float64}, true)
end

# A bound copy is its value (`_bound_value(_rkppl_value_s)` reads `s`).
ReactiveKernels._cpp_external_call(ctx,
        ::Union{typeof(_bound_value),typeof(_bound_array_value)}, args) =
    ReactiveKernels._cpp_value(ctx, only(args))

# The program's check of its packed point (`_ppl_check_packed`): the length of
# `unconstrained` is the binding's packed total, else the length error
# (status 2; `std::length_error` in the exception runtime), where native
# evaluation throws a `ContractValidationError`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_check_packed), args)
    point, total = (ReactiveKernels._cpp_value(ctx, a) for a in args)
    ReactiveKernels._cpp_guard!(ctx, "rk_cpp::length($(point.code)) != $(total.code)", 2,
        "std::length_error(\"[layout] packed length differs from the layout total\")")
    ReactiveKernels._CppValue("", Nothing)
end

# The broadcast row count of bound values (`_observation_rows`), read when the
# entry runs, so one source serves every binding: a number has one row, an
# array the length of its first axis, and the rows of several values combine
# as `Base.Broadcast.broadcast_shape` combines their first axes. One row
# yields to the other count and equal counts agree; two different counts,
# neither one, are the dimension error (status 1; `std::invalid_argument` in
# the exception runtime), where native evaluation throws a `DimensionMismatch`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_observation_rows), args)
    isempty(args) && ReactiveKernels._cpp_error(ctx, "`_observation_rows` of no values")
    rows = map(args) do a
        v = ReactiveKernels._cpp_value(ctx, ReactiveKernels._cpp_literal(ctx, a))
        v.T <: Union{Bool,Integer,AbstractFloat} && return "int64_t(1)"
        v.T <: AbstractVector && return "rk_cpp::length($(v.code))"
        v.T <: AbstractMatrix && return ReactiveKernels._cpp_call(ctx, size,
            Any[v, ReactiveKernels._cpp_literal(ctx, Int64(1))]).code
        ReactiveKernels._cpp_error(ctx, "the rows of a ", v.T, " are not translated yet; ",
            "of numbers, vectors and matrices they are")
    end
    length(rows) == 1 && return ReactiveKernels._CppValue(only(rows), Int64)
    n = ReactiveKernels._cpp_name!(ctx, :observation_rows)
    ReactiveKernels._cpp_line!(ctx, "int64_t $n = $(first(rows));")
    for r in rows[2:end]
        m = ReactiveKernels._cpp_name!(ctx, :observation_rows_operand)
        ReactiveKernels._cpp_line!(ctx, "const int64_t $m = $r;")
        ReactiveKernels._cpp_guard!(ctx, "$n != $m && $n != 1 && $m != 1", 1,
            "std::invalid_argument(\"arrays could not be broadcast to a common size\")")
        ReactiveKernels._cpp_line!(ctx, "$n = ($n == 1 ? $m : $n);")
    end
    ReactiveKernels._CppValue(n, Int64)
end

# An undotted constructor's argument, or the value an undotted univariate
# factor scores, is a number (`_one_distribution_argument`): a number passes
# unchanged. The emitter reads the value's type, so anything else is refused
# here with the message lowering wrote for the statement, as `jax_source`
# refuses it and native evaluation throws it.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_one_distribution_argument), args)
    value = ReactiveKernels._cpp_value(ctx, ReactiveKernels._cpp_literal(ctx, first(args)))
    value.T <: Number && return value
    refusal = length(args) == 2 ? args[2] : nothing
    refusal isa Symbol && throw(ContractValidationError(string(refusal, " (it is a `", value.T, "`)")))
    throw(ContractValidationError(
        "an undotted distribution constructor is one distribution for every " *
        "element, and its arguments are numbers; this one is a `$(value.T)`. " *
        "Broadcast the constructor (`D.(args...)`) to read it per element"))
end

# A location of unknown shape over its `n` observation rows (`_ppl_rows`), as
# Julia's `ones(n) .* x` gives it: a fresh vector of `Float64`s. A number fills
# the rows; a vector of `n` entries gives its entries, and one of one entry
# fills the rows with it; a vector of another length is the dimension error
# (status 1; `std::invalid_argument` in the exception runtime), where native
# evaluation throws a `DimensionMismatch`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_rows), args)
    length(args) == 2 || ReactiveKernels._cpp_error(ctx, "`_ppl_rows` takes two operands")
    x, n = (ReactiveKernels._cpp_value(ctx, ReactiveKernels._cpp_literal(ctx, a)) for a in args)
    n.T === Int64 || ReactiveKernels._cpp_error(ctx, "`_ppl_rows` of ", n.T, " rows is not translated")
    numerical = Union{Bool,Integer,AbstractFloat}
    if x.T <: numerical
        value = x.T === Float64 ? x : ReactiveKernels._cpp_call(ctx, Float64, Any[x])
        return ReactiveKernels._cpp_call(ctx, fill, Any[value, n])
    end
    x.T <: AbstractVector{<:numerical} || ReactiveKernels._cpp_error(ctx,
        "the rows of a ", x.T, " location are not translated yet; of a number or a numerical vector they are")
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    line(s) = ReactiveKernels._cpp_line!(ctx, s)
    v, m, k, r, i = name.((:rows_value, :rows, :rows_value_length, :rows_located, :rows_position))
    line("auto&& $v = $(x.code);")
    line("const int64_t $m = $(n.code);")
    line("const int64_t $k = rk_cpp::length($v);")
    ReactiveKernels._cpp_guard!(ctx, "$k != $m && $k != 1", 1,
        "std::invalid_argument(\"arrays could not be broadcast to a common size\")")
    line("auto $r = rk_cpp::filled<double>($m, 0.0);")
    line("for (int64_t $i = 1; $i <= $m; ++$i) {")
    ReactiveKernels._cpp_store!(ctx, r, i,
        "static_cast<double>(rk_cpp::at($v, $k == 1 ? int64_t(1) : $i))")
    line("}")
    ReactiveKernels._CppValue(r, Vector{Float64}, true)
end
