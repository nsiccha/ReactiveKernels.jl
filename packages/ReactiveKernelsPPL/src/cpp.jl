# Portable C++ of built `@rkppl` programs (snag `rkppl-portable-c-480e6ade`,
# decision `0iahc5y`). As `jax_source(built, plan)` does for JAX, the program
# is translated over the sampler boundary (`_query_have`) and the data stay
# inputs, so one source serves every binding of the program. An entry takes the
# model's own data names. What the binding derives from them, the data-only
# definitions it evaluates, is computed in the graph by the `want = :data`
# entry, once per data set, and every other entry takes it as an input.

"""
    cpp_source(built, plan; want = :sampler, name = :kernel, runtime = :portable,
               gradient = ()) -> String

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
after the data. The data entry, `want = :data`, computes them in the graph
from the data alone: call it once per data set and pass what it returns to the
other entries, which then compute only what reads the parameters. A model with
no such definition has no data entry.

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
                           name = :kernel, runtime = :portable, gradient = ()) =
    # In the latest world, as `ReactiveKernels.cpp_source` translates: a
    # program built in the caller's own function call has methods its world
    # does not see.
    ReactiveKernels._translate_in_latest_world(String) do
        _cpp_source_of(built, plan, want, name, runtime, gradient)
    end

"""
    cpp_header(built, plan; kwargs...) -> String

The C declarations of `cpp_source(built, plan; kwargs...)`.
"""
ReactiveKernels.cpp_header(built::NamedTuple, plan::StructuralPlan; kwargs...) =
    ReactiveKernels.cpp_header(ReactiveKernels.cpp_source(built, plan; kwargs...))

"""
    cpp_entry(built, plan; want = :sampler, name = :kernel, gradient = ()) -> CppEntry

The portable C++ entry `cpp_source(built, plan; want, name, gradient)` writes,
translated once and returned as a `ReactiveKernels.CppEntry`: its `source` is
that source, and `cpp_header(entry)`, `cpp_r_bindings`, `cpp_r_registration`
and `cpp_wasm_bindings` write its header and its R and WebAssembly bindings
from the argument layout the translation recorded, as for a kernel's entry.
`want`, `name` and `gradient` are `cpp_source`'s, with its refusals; the
runtime is the portable one.

`cpp_r_bindings(built, plan; kwargs...)` and
`cpp_wasm_bindings(built, plan; kwargs...)` bind the one entry these keywords
select. To bind several entries of a program in one file, such as the data
entry and the density, pass their entries together.
"""
ReactiveKernels.cpp_entry(built::NamedTuple, plan::StructuralPlan; want = :sampler,
                          name = :kernel, gradient = ()) =
    ReactiveKernels._translate_in_latest_world(ReactiveKernels.CppEntry) do
        entry, types, ports = _cpp_entry_plan(built, plan, want, gradient)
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

# The entries' boundary, from the sampler boundary `base`. `inputs` pairs each
# input port with the name the caller passes it by: a scalar datum `s` reaches
# the program as its bound copy `_rkppl_value_s` (`s = _bound_value(...)` is a
# definition the graph computes), and the observed value of a conditioned
# declaration `y` as `_rkppl_conditioned_y`. `derived` are the ports binding
# computes from the data: data-only definitions, presence masks, plate extents
# and response ranges. Frozen values stay inputs by their own names: they come
# from another binding.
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

function _cpp_source_of(built, plan, want, name, runtime, gradient)
    entry, types, ports = _cpp_entry_plan(built, plan, want, gradient)
    ReactiveKernels.cpp_source(entry; types, name, runtime, gradient = ports)
end

# The one cut both `cpp_source` and `cpp_entry` translate: RK's plan of the
# entry, its inputs and outputs named by the caller's names, the types of its
# inputs, and the gradient ports.
function _cpp_entry_plan(built, plan, want, gradient)
    built = _binding_build(built, plan)
    isbound(plan) || throw(ContractValidationError(
        "[cpp] cpp_source requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    spec = built.spec
    inputs, derived = _cpp_boundary(plan, _query_have(plan))
    # RK's own reading of `gradient`: a name or a tuple of names, none twice.
    ports = ReactiveKernels._cpp_gradient_ports(gradient)
    _cpp_check_gradient(ports, want, inputs, derived)
    data = _query_bound(plan)
    types = merge((; unconstrained = Vector{Float64}),
                  NamedTuple{keys(data)}(map(typeof, Tuple(data))))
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
        have, wants = (first.(inputs)..., derived...), _cpp_wants(want)
    end
    p = _absent_refusal(plan, spec, have, Tuple(first.(wants))) do
        ReactiveKernels.plan(spec; have, want = Tuple(first.(wants)))
    end
    input_types = Any[types[v.name] for v in p.have]
    # The entry's C names are the caller's: the model's data names, and the
    # selection's names for the output record.
    labels = Dict{Symbol,Symbol}(inputs)
    outputs = Dict{Symbol,Symbol}(wants)
    entry = ReactiveKernels.Plan(p.graph, [_cpp_relabel(v, labels) for v in p.have],
        [_cpp_relabel(v, outputs) for v in p.want], p.recipes, p.producer, p.cost,
        p.candidates, p.checks)
    entry, input_types, ports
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
