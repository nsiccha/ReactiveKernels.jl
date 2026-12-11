# JAX modules of built `@rkppl` programs (todo `1l3nni7`). The program is
# translated over the sampler boundary, the packed unconstrained parameters
# followed by the bound data columns (`_query_have`), so the Python module's
# functions take the same inputs as the native queries. Data stay inputs:
# one module serves every binding of the same program.

"""
    jax_source(built, plan; values = (), doc = nothing, float_type = Float64, plate_layout = nothing,
               cells = nothing, structure = false) -> JAXSource

A Python module for the `build_kernel` output `built`, evaluating the program
with `jax.numpy` over the sampler boundary: the packed unconstrained
parameters, then the prepared data. Its functions:

- `prepare_data(data...)`: the functions' data inputs, computed in host NumPy
  from the data the model is bound with, by the names the model reads them
  (sorted, or by name; a name Python reserves, such as `class`, only by name,
  through `**data`), including the data-only definitions `bind_data`
  evaluates; frozen definitions are inputs too;

- `log_density(unconstrained, data...)`: the `:sampler` value (prior,
  likelihood and log Jacobian), the log density a NumPyro or BlackJAX
  sampler targets as `-log_density` potential;
- `log_prior`, `log_likelihood` and `log_jacobian`: its parts;
- `constrain(unconstrained, data...)`: a `dict` of every declared
  parameter's constrained value (an empty parameter has none), plus each value
  named in `values` (a definition such as `:mu`; a parameter named there is
  returned once). A submodel's values are nested under its name, as native
  `constrain(layout, u)` nests them, and the value of a submodel call `e` whose
  name holds other values is under `return` there: `constrain(u, **p)["e"]["return"]`.

`cells` makes a model's partial centering a runtime argument. It takes the
cells of `adaptive_centering_problem` (`(z = (location = :z_location,
log_scale = :z_log_scale, target = 0.0),)`, without `source`), and every
function then takes `(q, chart, **prepared)`, where `chart` is a dict of one
chart value `c` per cell. The cells' packed coordinates are chart
coordinates `q = c·loc + exp(c·ls)·(m − t·loc)·exp(−t·ls)` of their model
values `m`, with the cell's location `loc`, log-scale `ls` and authored
target `t`. The density adds `Σ (t − c)·ls` over each cell's elements, so
`c = t` gives the module without `cells`. The chart is computed in the
program: the endpoints are evaluated once and shared with the model's own
terms, nested cells read their parents' model values, and one compiled
function serves every chart value. `to_model` returns the packed model
coordinates, `endpoints` each cell's location and log-scale at the model
point, and the constant `CELLS` the cells' names, targets and levels.

`structure = true` adds the model's structure read-out, and leaves the module
otherwise as it is. The constant `STRUCTURE` lists, under `statements`, each
observed statement by its observed name with its family, link and, per role
(`location`, `scale`, `trials`, ...), what feeds it (`parameter`, `data`,
`constant` or `computed`), the parameters it reads, those it is linear in, and
per parameter array the form of each read term; under `values`, each named
value the read-out found linear in some parameter (a linear predictor).
`observation_reads(prepared)` returns the terms' tables, which `prepare_data`
computes from the data: `index` (observation `i` reads element `index[i]`,
1-based in the array's column-major order, with weight `weight[i]`), `shared`
(observation `i` reads every element `j` with weight `rows[i] * columns[j]`: a
scalar parameter, or a sum over an array), `matrix` (weight `matrix[i, j]`) and
`everything` (a dependence the read-out did not follow). A weight that is not
data is `None`, and `STRUCTURE` names the parameters it reads.
Every observed statement is listed, and its roles together read every
parameter its density depends on. A statement of a caller-owned law
(`y .~ LogDensity.(f, x)`, a caller's own distribution type) has the law's
name as its family, no link (`None`) and one role per argument that is a
value of the model, named by its position as written (`argument_2` is `x`
above) or by its keyword. A parameter the density reads through no such role
(the cutpoints of an ordinal family, a zero-inflation probability) is read by
the statement's role `other`, which has no value and is not followed
(`everything` for an array, `shared` without weights for a scalar); a
statement the read-out does not describe (a declaration given an observed
value) has no family (`None`) and that role alone.
`structure_values(u, **prepared)` (with `cells`, `(q, chart, **prepared)`)
returns the role values at a point under `statements`, and the linear named
values under `values`. The read-out follows broadcast arithmetic, gathers by a
data index (one index, or one per axis of a declared matrix, as in `b[g, 2]`),
sums, products with a data matrix and elementwise functions (which keep the
index and drop the weight).

`plate_layout = :groups` lets the Python caller group a plate's prepared
ragged rows by length. In a module with eligible plates, pass
`prepare_plate_layout(prepared, groups=4)` to the density functions in place
of `prepared`.

For independent chains, `plate_layout = :chains` selects sequential plate evaluation
and packed variable-length vector rows at export time. Prepare the data once
and batch gradients over the unconstrained parameter vectors, for example
`jax.vmap(jax.grad(lambda u: log_density(u, **prepared)))`. Row-local
variable-length loops use Equinox for reverse-mode differentiation.

With explicit integer parameters, each function takes their named state
between `unconstrained` and the data: `log_density(u, {"k": 2}, **prepared)`.
Nested parameters use nested dictionaries. Integer arrays retain their
declared shape; these values occupy no continuous coordinates. Differentiate
with respect to `u`, keeping the integer state fixed.

Where a numerical method cannot evaluate the model (a
`ReactiveKernels.NumericalFailure` natively, such as an ODE solve that fails
or exceeds its step budget), the density functions answer `-inf`, as the
native sampler targets answer `-Inf`, also from a plate cell, a scan step or a
branch, under `jax.jit`, `jax.grad` and `jax.vmap`; their gradient there is
unspecified. `constrain` raises there. Any other runtime check still raises.

Module constants describe the inputs: `DIMENSION` (the length of
`unconstrained`), `PARAMETERS` (each parameter's 0-based `start`/`stop` in
`unconstrained`, its transform and dimensions), `INPUTS` (the parameter names
in order), `DATA` (each `prepare_data` parameter's dtype and rank) and
`UNTRANSLATED` (each data-only definition `prepare_data` takes as an input
instead of computing it, with the reason; `{}` when none).

`float_type = Float32` emits floating-point values in float32
(`ReactiveKernels.jax_source`'s `float_type`), and the module does not turn on
JAX's 64-bit mode. Integer state and index data retain integer dtypes. The
default `Float64` module is its reference.

The module docstring starts with the generated line naming
`ReactiveKernelsPPL.jax_source`, then `Data:` (the names `prepare_data` takes)
and `Model documentation:` (each statement's docstring, by name). `doc` adds
the author's description of the model between the generated line and `Data:`:
a string, or a Julia docstring such as `@doc TOY_MODEL` (its Markdown text). A
docstring written above `const TOY_MODEL = @rkppl …` belongs to the binding,
not to the model value, so the caller passes it.

`plan` is any binding that generates the same program as `built`, as for
[`prepare_query`](@ref); its values only type the inputs. Data arrays keep
Julia's dimension order and integer index data stay 1-based. See
`ReactiveKernels.jax_source` for the translation. Like it, this method reads
the program in Julia's latest world: a function that builds a model and
translates it needs no `Base.invokelatest`.
"""
ReactiveKernels.jax_source(built::NamedTuple, plan::StructuralPlan; values = (), doc = nothing,
                           float_type = Float64, plate_layout = nothing, cells = nothing,
                           structure::Bool = false) =
    # In the latest world, as `ReactiveKernels.jax_source` translates: a
    # program built in the caller's own function call has methods its world
    # does not see.
    ReactiveKernels._translate_in_latest_world(ReactiveKernels.JAXSource) do
        ReactiveKernels._jax_with_float_type(float_type) do
            _jax_module_of(built, plan; values, doc, float_type, plate_layout, cells, structure)
        end
    end
# A binding is the plan `bind_data` lowers it to (`_bound_plan`), here and for
# the partitioned form in `jax_partition.jl`.
ReactiveKernels.jax_source(built::NamedTuple, m::_PlanSource, args...; kwargs...) =
    ReactiveKernels.jax_source(built, _bound_plan(m), args...; kwargs...)
function _jax_module_of(built, plan; values, doc, float_type, plate_layout = nothing, events = (;),
                        cells = nothing, structure::Bool = false)
    built = _binding_build(built, plan)
    isbound(plan) || throw(ContractValidationError(
        "[jax] jax_source requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    _refuse_integer_conditional_values(plan, built.spec, values)
    # A charted program (`chart.jl`): the packed coordinates of the selected
    # latents are chart coordinates, and the chart is a runtime argument.
    chart = cells === nothing ? nothing : _chart_program(built, plan, cells)
    isempty(events) || chart === nothing || throw(ContractValidationError(
        "[jax] a partitioned module has no charted form yet"))
    spec = chart === nothing ? built.spec : chart.spec
    have = chart === nothing ? _query_have(plan) : chart.have
    # The structure read-out (`structure.jl`): read tables `prepare_data`
    # computes and keeps, and the role and curve values at a point.
    readout = structure ? _structure_readout(built, plan, spec) : nothing
    isempty(events) || readout === nothing || throw(ContractValidationError(
        "[jax] a partitioned module has no structure read-out yet"))
    readout === nothing || (spec = readout.spec)
    data = _query_bound(plan)
    types = merge((; unconstrained = Vector{Float64}),
                  NamedTuple{keys(data)}(map(typeof, Tuple(data))))
    chart === nothing || (types = merge(types, (; _ppl_chart = chart.chart_type)))
    integers = filter(e -> e.kind === :integer, built.layout.entries)
    if !isempty(integers)
        tree = _scope_namedtuple(Any[(get(built.layout.name_paths, e.name, (e.name,)),
            isempty(e.dims) ? Int : Array{Int,length(e.dims)}) for e in integers])
        types = merge(types, (; _ppl_discrete = _integer_namedtuple_type(tree)))
    end
    # Every parameter the program has a value of, also an empty one whose size
    # reads data (`b[axes(X, 2)]` with no columns), so one module serves every
    # binding; a structurally empty one (the thresholds of a two-category
    # ordinal response) has no value in the program.
    # A joint cell latent packs free coordinates under an internal name. The
    # authored plate output holds the constrained values, one per cell.
    geometries = built.layout.cell_geometries
    parameters = [haskey(geometries, entry.name) ? geometries[entry.name].name : entry.name
                  for entry in built.layout.entries
                  if entry.size > 0 || haskey(built.spec.ports, entry.name)]
    # A name in `values` that is a parameter (`:mu`, `Symbol("lv.sigma")`)
    # is returned once, as the parameter.
    returned = unique!(Symbol[parameters; collect(Symbol, values)])
    # `constrain` returns what native `constrain(layout, u)` does: a value in
    # a submodel's scope (`lv.sigma`) nested under the submodel (`lv`), and
    # the call's own value under `return` there (`_jax_value_paths`).
    paths = _jax_value_paths([get(built.layout.name_paths, name, (name,)) for name in returned])
    constrained = _scope_namedtuple(Any[(p, n) for (p, n) in zip(paths, returned)])
    functions = chart === nothing ?
        (log_density = workflow_wants(:sampler),
         log_prior = workflow_wants(:prior),
         log_likelihood = workflow_wants(:likelihood),
         log_jacobian = workflow_wants(:log_jacobian),
         constrain = constrained, events...) :
        (log_density = chart.wants.log_density,
         log_prior = chart.wants.log_prior,
         log_likelihood = chart.wants.log_likelihood,
         log_jacobian = chart.wants.log_jacobian,
         constrain = constrained,
         to_model = chart.wants.to_model,
         (chart.wants.from_model === nothing ? (;) :
          (; from_model = chart.wants.from_model))...,
         endpoints = chart.wants.endpoints)
    readout === nothing || (functions = merge(functions, (; structure_values = readout.want)))
    # The layout's data-derived positions and axis lengths (`_layout_reads`):
    # `prepare_data` returns them, and `dimension`/`parameters` read them, so
    # the module states no binding's sizes. A layout that reads no data is
    # also stated as the constants `DIMENSION` and `PARAMETERS`.
    sizes = _jax_layout_names(built.layout)
    data_meta = (DATA = [String(name) => (dtype = ReactiveKernels._jax_dtype_name(typeof(value)),
                                          ndim = value isa AbstractArray ? ndims(value) : 0,
                                          ragged = ReactiveKernels._jax_ragged(typeof(value)))
                         for (name, value) in pairs(data)],)
    constants = !isempty(sizes) ? data_meta : (
        DIMENSION = built.layout.total,
        PARAMETERS = [String(entry.name) => (
            start = entry.offset - 1, stop = entry.offset - 1 + entry.size,
            transform = String(entry.transform), dims = Tuple(entry.dims))
            for entry in built.layout.entries],
        data_meta...)
    # The charted cells by level, then packed order: the name `chart` keys, the
    # authored target and the level. Packed positions are `PARAMETERS`' (or
    # `parameters(prepared)`'s when sizes read data).
    chart === nothing || (constants = merge(constants, (CELLS = [
        (name = String(c.name), target = c.target, level = c.level) for c in chart.cells],)))
    readout === nothing || (constants = merge(constants, (STRUCTURE = readout.constant,)))
    # The binding's values of the data-only definitions the program computes,
    # so the definitions below and the values typing them are this binding's,
    # whichever queries ran on it before.
    _hold_data_definitions!(plan, spec, keys(data))
    definitions = _jax_data_definitions(plan, keys(data))
    # The authored value behind a bound copy only the program reads
    # (`_rkppl_value_r => :r`): the caller passes it, and `jax_source` types
    # that parameter by this binding's value.
    for (nm, ex) in definitions
        ex isa Symbol && !haskey(data, ex) && haskey(data, nm) &&
            (data = merge(data, NamedTuple{(ex,)}((data[nm],))))
    end
    # A definition that is no data value of the program (`g = prep(labels)`,
    # read as `g.n`) and has no host translation is an input of `prepare_data`
    # in its place: the binding's own value types it.
    for (nm, _) in definitions
        haskey(data, nm) || !_holds_bound_value(plan, plan.columns, nm) ||
            (data = merge(data, NamedTuple{(nm,)}((_bound_value(plan, plan.columns, nm),))))
    end
    defined = Set{Symbol}(first.(definitions))
    # The model's own docstrings (`rkppl_documentation`), by author path.
    authored = rkppl_documentation(plan)
    documented(path) = join((d.markdown for d in authored if d.path == path), "\n")
    # A call's value under `return` is documented by the call's statement.
    entry(path) = (text = documented(last(path) === :return ? path[1:end-1] : path);
                   "- `" * join(String.(path), ".") * "`" *
                   (isempty(text) ? "" : ": " * replace(strip(text), "\n" => "\n  ")))
    model_docs = isempty(authored) ? "" : "Model documentation:\n\n" *
        join(("- `" * join(String.(d.path), ".") * "`: " * replace(strip(d.markdown), "\n" => "\n  ")
              for d in authored if !isempty(d.path)), "\n")
    # The caller's description of the model (`doc`) follows the generated
    # line; the data names and the statements' docstrings stay.
    module_doc = ReactiveKernels._jax_compose_docstring(
        "Generated by ReactiveKernelsPPL.jax_source from a built @rkppl program; do not edit.",
        doc,
        "Data: " * join(string.(_jax_data_name.(k for k in keys(data) if !(k in defined))), ", ") * ".",
        model_docs)
    call = "f(u, " * (isempty(integers) ? "" : "discrete, ") *
        (chart === nothing ? "" : "chart, ") * "**prepared)"
    over = (chart === nothing ?
            " at `unconstrained`, the packed unconstrained parameters (length " *
            "`dimension(prepared)`), for the data `prepare_data` returned: `" * call * "`." :
            " at `unconstrained`, the packed chart coordinates (length " *
            "`dimension(prepared)`; the charted cells' coordinates are " *
            "`q = c·loc + exp(c·ls)·(m − t·loc)·exp(−t·ls)` of their model values `m`), " *
            "under `chart`, a dict of one chart value `c` per cell in `CELLS`, for the " *
            "data `prepare_data` returned: `" * call * "`. One compiled function serves " *
            "every chart value.") *
        (isempty(integers) ? "" :
         " The `discrete` argument is a nested dictionary of integer parameter values; " *
         "array values retain their declared shapes. Differentiate with respect to `u`.")
    function_docs = merge((
        log_density = "The log density a sampler targets" * over *
            "\n\nThe sum of `log_prior`, `log_likelihood` and `log_jacobian`.",
        log_prior = "The log prior density of the constrained parameters" * over,
        log_likelihood = "The log likelihood of the observations" * over,
        log_jacobian = "The log Jacobian of the constraining transforms" * over,
        constrain = "The constrained value of each parameter, and of each requested value," *
            over * " Returns a dict, a submodel's values nested under its name (a " *
            "submodel call's own value under `return` there):\n\n" *
            join(map(entry, paths), "\n")),
        chart === nothing ? (;) :
        (to_model = "The packed model coordinates of the parameters" * over *
             " The same layout as the module without `cells` takes.",
         (chart.wants.from_model === nothing ? (;) : (; from_model =
             "The packed chart coordinates of the model coordinates " *
             "`unconstrained` (in the layout of the module without `cells`) under `chart`: " *
             "the inverse of `to_model`. Emitted when no cell's location or log-scale " *
             "reads another charted latent."))...,
         endpoints = "The location and log-scale of each charted cell at the model point" *
             over * " Returns a dict by cell name of dicts with `location` and `log_scale`, " *
             "scalars or arrays of the latent's shape as authored."),
        readout === nothing ? (;) :
        (structure_values = "The structure read-out's values" * over * " Returns a dict: " *
             "under `statements`, each observed statement's role values (its location, its " *
             "scale, ...) by role, as `STRUCTURE` lists them, constants excepted; under " *
             "`values`, each named value `STRUCTURE` lists as linear in some parameter.",))
    src = _absent_refusal(plan, spec, have, :posterior) do
        # The definitions' callees resolve as `bind_data` resolves them
        # (`_eval_callee`): in the generated scope, whatever the caller imported.
        # The density functions answer -inf where a numerical method fails,
        # as the native sampler targets answer -Inf; `constrain` raises.
        jax_source(spec; have, functions, types, constants, module_docstring = module_doc, data,
                   definitions, definitions_module = PPLGeneratedModels,
                   keep = readout === nothing ? Tuple(sizes) : (sizes..., readout.tables...),
                   function_docs, float_type, plate_layout,
                   source_regions = _jax_submodel_regions(built, plan),
                   rejecting = (:log_density, :log_prior, :log_likelihood, :log_jacobian))
    end
    src = _jax_with_layout(src, built.layout)
    readout === nothing ? src : _jax_with_structure(src, readout.reads)
end

# A charted cell's chart value (`chart.jl`): the caller's dict by cell name,
# or RK's positional form of the chart's named tuple.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_chart_value), args::Vector{ReactiveKernels._PyVal})
    chart, name = args
    key = ReactiveKernels._jax_static_symbol(ctx, name)
    i = findfirst(==(key), fieldnames(chart.T))
    i === nothing && ReactiveKernels._jax_error("the chart has no cell `", key, "`")
    positional = ReactiveKernels._jax_call(ctx, getproperty,
        [chart, ReactiveKernels._jax_literal(key)])
    code = "(" * chart.code * "[" * repr(String(key)) * "] if isinstance(" *
        chart.code * ", dict) else " * positional.code * ")"
    ReactiveKernels._jax_bind!(ctx, :chart_value,
        ReactiveKernels._PyVal(code, fieldtype(chart.T, i), chart.static))
end

_integer_namedtuple_type(T::Type) = T
_integer_namedtuple_type(fields::NamedTuple) =
    NamedTuple{keys(fields),Tuple{map(_integer_namedtuple_type, Tuple(fields))...}}

# Shape reads remain static while tracing. An empty element axis skips every
# shared component, including components that would index an empty table.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_integer_used_support), args::Vector{ReactiveKernels._PyVal})
    s, sizes = args
    code = "(" * ReactiveKernels._py_atom(s.code) * "[:0] if 0 in " * sizes.code *
        " else " * s.code * ")"
    return ReactiveKernels._PyVal(code, s.T, s.static)
end

# Julia broadcasts missing trailing axes. Preserve that order before the
# matrix (or higher-rank array) becomes a column-major vector of elements.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_integer_flat_operand), args::Vector{ReactiveKernels._PyVal})
    v, dims = args
    ReactiveKernels._jax_is_array(v.T) || return v
    rank = fieldcount(dims.T)
    api = ctx.host === nothing ? "jnp" : "np"
    a = ReactiveKernels._jax_bind!(ctx, :operand, v).code
    shape = api * ".shape(" * a * ") + (1,) * " * string(max(0, rank - ndims(v.T)))
    code = api * ".ravel(" * api * ".broadcast_to(" * api * ".reshape(" * a * ", " *
        shape * "), " * dims.code * "), order='F')"
    return ReactiveKernels._PyVal(code, Vector{eltype(v.T)}, v.static)
end

# Both array overloads apply the scalar support rule to each set of bounds.
# Keep Julia's trailing singleton axes when broadcasting the bounds.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_binomial_support),typeof(_discrete_uniform_support)},
        args::Vector{ReactiveKernels._PyVal})
    rank(a) = ReactiveKernels._jax_is_array(a.T) ? ndims(a.T) : 0
    dims = maximum(rank, args)
    dims > 0 && ctx.host !== nothing ||
        return ReactiveKernels._jax_traceable_or_lowered(ctx, f, args)
    items = [ReactiveKernels._jax_fresh(ctx, :bound_at_element) for a in args]
    operands = map(args) do a
        code = ReactiveKernels._jax_bind!(ctx, :bound, a).code
        0 < rank(a) < dims || return code
        return "np.reshape(" * code * ", np.shape(" * code * ") + (1,) * " *
            string(dims - rank(a)) * ")"
    end
    domain = "np.broadcast_arrays(" * join(operands, ", ") * ")"
    rows = ReactiveKernels._jax_fresh(ctx, :supports)
    ReactiveKernels._jax_emit!(ctx, rows * " = []")
    ReactiveKernels._jax_emit!(ctx, "for (" * join(items, ", ") *
        ",) in zip(*(np.ravel(a, order='F') for a in " * domain * ")):")
    ctx.scope.indent += 1
    try
        cells = [ReactiveKernels._PyVal(item, eltype(a.T), true) for (item, a) in zip(items, args)]
        row = ReactiveKernels._jax_traceable_or_lowered(ctx, f, cells)
        ReactiveKernels._jax_emit!(ctx, rows * ".append(" * row.code * ")")
    finally
        ctx.scope.indent -= 1
    end
    return ReactiveKernels._PyVal(rows, Vector{UnitRange{Int}}, true)
end

function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_categorical_support), args::Vector{ReactiveKernels._PyVal})
    weights = only(args)
    ctx.host !== nothing && ReactiveKernels._jax_ragged(weights.T) ||
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _categorical_support, args)
    code = "[np.arange(1, len(w) + 1, dtype=np.int64) for w in " * weights.code * "]"
    return ReactiveKernels._PyVal(code, Vector{UnitRange{Int}}, true)
end

# A host plate holds rows. Transpose the fixed tuple schema, stacking each
# numeric column along its trailing state axis. The number of rows is data.
function _integer_host_stack(T, path, rows)
    if T <: Union{Tuple,NamedTuple}
        fields = [_integer_host_stack(fieldtype(T, k), path * "[" * string(k - 1) * "]", rows)
            for k in 1:fieldcount(T)]
        return "(" * join(fields, ", ") * (length(fields) == 1 ? "," : "") * ")"
    end
    return "np.stack([cell" * path * " for cell in " * rows * "], axis=-1)"
end

# Native conditional records append a joint-state axis to every numeric leaf.
# A host plate holds rows of records. vmap already stacked the leaves, with
# its mapped axis first. Both keep the authored record structure.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_integer_conditional_columns), args::Vector{ReactiveKernels._PyVal})
    cells = only(args)
    T = ReactiveKernels._jax_return_type(_integer_conditional_columns, Any[cells.T])
    code = if ctx.host === nothing
        "jax.tree_util.tree_map(lambda a: jnp.moveaxis(a, 0, -1), " * cells.code * ")"
    else
        _integer_host_stack(eltype(cells.T), "", cells.code)
    end
    return ReactiveKernels._PyVal(code, T, ctx.host !== nothing)
end

# The bound supports are host-side arrays of ranges in column-major order.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_integer_checked_support), args::Vector{ReactiveKernels._PyVal})
    support, dims = args
    support.T <: AbstractRange && return support
    ctx.host === nothing && ReactiveKernels._jax_error(
        "per-element integer supports require host data preparation")
    rows = ReactiveKernels._jax_bind!(ctx, :supports, support)
    ReactiveKernels._jax_emit!(ctx, "if len(" * rows.code * ") != np.prod(" * dims.code *
        "): raise ValueError('integer array dimensions and number of element supports differ')")
    ReactiveKernels._jax_emit!(ctx, "if any(len(r) == 0 for r in " * rows.code *
        ") and any(len(r) > 0 for r in " * rows.code *
        "): raise ValueError('an element of a marginalized integer array has an empty support')")
    return rows
end

# A shared support already is the candidate axis. For individual supports,
# prepare their sorted union on the host, preserving holes between ranges.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_integer_array_values), args::Vector{ReactiveKernels._PyVal})
    support = only(args)
    support.T <: AbstractRange && return support
    ctx.host === nothing && ReactiveKernels._jax_error(
        "per-element integer support values require host data preparation")
    rows = ReactiveKernels._jax_bind!(ctx, :supports, support).code
    code = "np.unique(np.concatenate([np.empty(0, dtype=np.int64), *" * rows * "]))"
    return ReactiveKernels._PyVal(code, Vector{Int}, true)
end

function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_integer_value), args::Vector{ReactiveKernels._PyVal})
    values, name, dims = args
    path = if name.T === Symbol
        (ReactiveKernels._jax_static_symbol(ctx, name),)
    else
        literal = Meta.parse(name.code)
        name.static && Meta.isexpr(literal, :tuple) && all(x -> x isa String, literal.args) ||
            ReactiveKernels._jax_error("integer parameter paths must be structural names")
        Tuple(Symbol.(literal.args))
    end
    value = values
    for key in path
        i = findfirst(==(key), fieldnames(value.T))
        i === nothing && ReactiveKernels._jax_error("missing integer parameter field ", key)
        # Public Python state may use named dictionaries. Also retain RK's
        # tuple representation for a state frozen into a prepared graph.
        positional = ReactiveKernels._jax_call(ctx, getproperty,
            [value, ReactiveKernels._jax_literal(key)])
        code = "(" * value.code * "[" * repr(String(key)) * "] if isinstance(" *
            value.code * ", dict) else " * positional.code * ")"
        value = ReactiveKernels._jax_bind!(ctx, :integer_value,
            ReactiveKernels._PyVal(code, fieldtype(value.T, i), value.static))
    end
    dtype = "jnp.asarray(" * value.code * ").dtype"
    ReactiveKernels._jax_emit!(ctx, "if not (jnp.issubdtype(" * dtype *
        ", jnp.integer) or jnp.issubdtype(" * dtype *
        ", jnp.bool_)): raise TypeError('integer parameters require an integer dtype')")
    if ReactiveKernels._jax_is_array(value.T) && dims.T <: Tuple && Nothing in fieldtypes(dims.T)
        # An extent the program does not read (`_entry_reads!`): the rank only.
        ReactiveKernels._jax_emit!(ctx, "if jnp.ndim(" * value.code * ") != " *
            string(fieldcount(dims.T)) *
            ": raise ValueError('integer parameter has a different rank than its declaration')")
    elseif ReactiveKernels._jax_is_array(value.T)
        shape = ReactiveKernels._jax_call(ctx, size, [value])
        same = ReactiveKernels._jax_call(ctx, ==, [shape, dims])
        message = ReactiveKernels._PyVal(repr("integer parameter has a different shape than its declaration"),
            ArgumentError)
        ReactiveKernels._jax_call(ctx, ReactiveKernels._runtime_check, [same, message])
    else
        ReactiveKernels._jax_emit!(ctx, "if jnp.ndim(" * value.code *
            ") != 0: raise ValueError('scalar integer parameters require a scalar')")
    end
    return value
end

# Authored scope provenance, translated to RK's generic region boundary. The
# constrained coordinates stay outside a submodel's value/density function;
# the native graph, its layout and all ordinary queries remain transparent.
function _jax_submodel_regions(built, plan)
    regions = ReactiveKernels._JaxSourceRegion[]
    ports = built.spec.ports
    for scope in plan.submodel_scopes
        scope.source === nothing && continue
        sm = scope.source.definition
        names = Dict{Symbol,Symbol}(v => k for (k, v) in scope.locals)
        names[scope.binding] = :value
        locals = copy(scope.locals)
        for child in plan.submodel_scopes
            length(child.path) > length(scope.path) && child.path[1:length(scope.path)] == scope.path || continue
            for (local_name, identifier) in child.locals
                relative = Symbol(join(String.((child.path[length(scope.path)+1:end]..., local_name)), "."))
                locals[relative] = identifier
                names[identifier] = relative
            end
        end
        inputs = Symbol[]
        for (formal, actual) in scope.source.arguments
            actual isa Symbol && (names[actual] = formal)
            append!(inputs, (s for s in _value_symbols(actual) if haskey(ports, s)))
        end
        for entry in built.layout.entries
            path = get(built.layout.name_paths, entry.name, (entry.name,))
            length(path) > length(scope.path) && path[1:length(scope.path)] == scope.path || continue
            push!(inputs, entry.name)
        end
        # Conditioned coordinates are data, but still own an authored local.
        append!(inputs, (n for n in values(locals) if n in plan.conditioned))
        outputs = Symbol[scope.binding; collect(values(locals))]
        for local_name in values(locals), prefix in
                (:_ppl_prior_, :_ppl_pw_prior_, :_ppl_lik_, :_ppl_pw_)
            density = Symbol(prefix, local_name)
            haskey(ports, density) && push!(outputs, density)
        end
        # Name generated intermediates by their relative authored local. This
        # is emission metadata, never a rewrite of a printed native program.
        substitutions = sort!(collect(locals); by = kv -> -length(String(last(kv))))
        for n in keys(ports)
            haskey(names, n) && continue
            label = String(n)
            for (local_name, identifier) in substitutions
                label = replace(label, String(identifier) => String(local_name))
            end
            label == String(n) || (names[n] = Symbol(label))
        end
        documentation = join((isempty(d.path) ? d.markdown :
            "`" * join(String.(d.path), ".") * "`: " * d.markdown for d in sm.documentation), "\n\n")
        isempty(documentation) && (documentation = "Values and density terms of `$(sm.name)`.")
        push!(regions, ReactiveKernels._JaxSourceRegion(sm.name, unique(inputs),
            unique(filter(n -> haskey(ports, n), outputs)), names, documentation))
    end
    regions
end

# The author paths of `constrain`'s values, nested as native `constrain`
# nests them (`_scope_namedtuple`). A submodel call's value (`e` in
# `e ~ shared(…)`) whose path also holds other values (its parameters
# `e.spread`, `e.z`) goes under `return` in that namespace: `return` is a
# keyword, so no authored local, parameter or call takes that key. A call
# whose namespace holds nothing else keeps its own key.
_jax_value_paths(paths) = map(paths) do p
    any(q -> length(q) > length(p) && q[1:length(p)] == p, paths) ? (p..., :return) : p
end

# The names of the data values a layout reads its positions and axis lengths
# from (`LayoutEntry.positions`, `.axes`; literals need none).
function _jax_layout_names(layout::LayoutTable)
    names = Symbol[]
    for e in layout.entries
        e.positions === nothing || append!(names, (x for x in e.positions if x isa Symbol))
        e.axes === nothing || append!(names, (x for x in e.axes if x isa Symbol))
    end
    unique!(names)
end

# `dimension(prepared)` and `parameters(prepared)`: the length of
# `unconstrained` and each parameter's 0-based `start`/`stop`, transform and
# dimensions, for the data `prepare_data` returned.
function _jax_with_layout(src::ReactiveKernels.JAXSource, layout::LayoutTable)
    # A layout name in a submodel's scope (`_ppl_last_b_g.z`) has another key.
    function read(x)
        x isa Int && return string(x)
        haskey(src.prepared, x) || throw(ContractValidationError(
            "[jax] the layout reads `$x`, which `prepare_data` does not return"))
        "int(prepared[\"" * src.prepared[x] * "\"])"
    end
    start(e) = e.positions === nothing ? string(e.offset - 1) :
        e.positions[1] isa Int ? string(e.positions[1] - 1) : read(e.positions[1]) * " - 1"
    stop(e) = e.positions === nothing ? string(e.offset - 1 + e.size) : read(e.positions[2])
    tuple(xs) = isempty(xs) ? "()" : "(" * join(xs, ", ") * (length(xs) == 1 ? ",)" : ")")
    # An integer axis the program does not read (`nothing`) has this binding's
    # extent.
    dims(e) = e.axes === nothing ? tuple(string.(e.dims)) :
        tuple(map((x, n) -> x === nothing ? string(n) : read(x), e.axes, e.dims))
    entries = ["\"" * String(e.name) * "\": {\"start\": " * start(e) * ", \"stop\": " * stop(e) *
               ", \"transform\": \"" * String(e.transform) * "\", \"dims\": " * dims(e) * "}"
               for e in layout.entries]
    total = isempty(layout.entries) ? "0" : stop(last(layout.entries))
    text = """


def dimension(prepared: dict) -> int:
    \"\"\"The length of `unconstrained` for the data `prepared` (what `prepare_data` returned).\"\"\"
    return $total


def parameters(prepared: dict) -> dict:
    \"\"\"Each parameter's 0-based `start`/`stop` in `unconstrained`, its transform and dimensions,
    for the data `prepared` (what `prepare_data` returned).\"\"\"
    return {$(join(entries, ", "))}
"""
    ReactiveKernels.JAXSource(src.text * text,
        [src.functions;
         ReactiveKernels.JAXFunction("dimension", ["prepared" => Dict], ["dimension" => Int]);
         ReactiveKernels.JAXFunction("parameters", ["prepared" => Dict], ["parameters" => Dict])],
        src.prepared)
end

# Each data-only definition the program `spec` computes that the binding does
# not hold yet, evaluated from the binding's data as `frozen_values` evaluates
# it; the binding then holds its value. `bind_data` leaves a definition a
# parameter-dependent call reads to a query's preparation
# (`_preparation_data_names`; BRM's `calibration = opaque(x_fit)` read through
# `X_mu` by `pop_mu ~ brm_population_effects(X_mu, …)`), so without this it was
# one of `jax_source`'s definitions after a query but not before one: a recipe
# of it neither side translates then raised instead of becoming a
# `prepare_data` input (snag jax-source-raise-32cad379). A definition reading
# an input this binding leaves absent (a rebinding's frozen fit data) has no
# value here.
function _hold_data_definitions!(plan::StructuralPlan, spec, names)
    plan.data_values === nothing && return nothing
    exprs, vector_defs = _definition_exprs(plan)
    known = _all_name_set(plan)
    absent = _absent_definition_sources(plan, plan.columns;
        supplied = keys(plan.frozen.values))
    pending = Symbol[nm for nm in sort!(collect(keys(exprs)))
        if _symbol_haskey(spec.ports, nm) && !(nm in names) && !haskey(absent, nm) &&
            !_is_bound_value_call(exprs[nm]) && !_holds_bound_value(plan, plan.columns, nm) &&
            _reads_data_only(plan, nm, known, Set{Symbol}())]
    isempty(pending) && return nothing
    lookup = _definition_lookup(plan, plan.columns, exprs, vector_defs)
    for nm in pending
        try
            lookup(nm)
        catch e
            e isa ContractValidationError && rethrow()
            throw(ContractValidationError("[jax] data definition $nm failed to " *
                "evaluate: " * sprint(showerror, e)))
        end
    end
    return nothing
end

# The data-only definitions `bind_data` evaluated, as `prepare_data`
# computes them on the host from the data the caller binds (decision of the
# downstream JAX handoff: a Python caller rebinds raw data without Julia). A scalar
# data value `s` reaches the program as the definition
# `s = _bound_value(_rkppl_value_s)`: the caller passes `s`, and
# `_rkppl_value_s` is that value; likewise the observed value of a
# conditioned declaration `y`, `_rkppl_conditioned_y`, is the `y` the caller
# passes. A response whose type admits `missing` is passed as the caller has
# it, its missing entries `None`: `prepare_data` computes its presence mask
# `_rkppl_present_<y>` from it and then the stored values, as binding does
# (`_prepare_missing_responses!`). A derived definition whose binding guards
# missing observations is computed as guarded, reading that mask.
# Frozen definitions (`frozen_values`) stay inputs, as their values come from
# another binding.
function _jax_data_definitions(plan::StructuralPlan, names)
    exprs, derived = _definition_exprs(plan)
    available = Set{Symbol}(names)
    found = Dict{Symbol,Any}()
    definition(nm) = _bound_extent_indices(nm, nm in derived ?
        _guard_missing_observation_argument(nm, exprs[nm], plan, plan.columns) : exprs[nm], plan)
    # The native binder supplies these cell counts without evaluating a
    # sampled value. Export the same shape calculation over the raw data so
    # Python callers do not have to supply an internal binding column.
    for (_, iterator) in _value_plate_iterators(plan)
        input = _value_extent_input(iterator)
        input in available || continue
        shape = _value_axes(plan, iterator.args[2]; symbolic_data = true)
        shape === nothing && continue
        sizes = map(_array_axis_read, shape)
        found[input] = length(iterator.args) == 2 ? foldl(_read_mul, sizes; init = 1) :
            iterator.args[3] <= length(sizes) ? sizes[iterator.args[3]] : 1
    end
    # Binding holds a response's own indices so native queries can reuse the
    # selected range. A Python caller supplies the raw response; reconstruct
    # those indices on the host instead of exposing the internal column.
    for r in plan.responses
        _response_indexed_range(r) || continue
        input = _response_range_input(r.label)
        input in available || continue
        found[input] = :(collect($(_range_index_expr(r))))
    end
    # Each response with a presence mask: its mask from the raw value, then
    # its stored values, ahead of every definition that reads them.
    missing_responses = Pair{Symbol,Any}[]
    missing_names = Set{Symbol}()
    for nm in sort!(collect(available))
        mask = _observed_mask_name(nm)
        haskey(plan.columns, mask) || continue
        push!(missing_names, nm)
        mask in available &&
            push!(missing_responses, mask => :($_rkppl_presence($nm)))
        push!(missing_responses,
              nm => :($_rkppl_fill_missing($nm, $(one(eltype(plan.columns[nm]))))))
    end
    for nm in available
        str = String(nm)
        if startswith(str, "_rkppl_value_")
            # The bound copy of a data value is that value, which the caller
            # passes by its authored name, also when the program reads it
            # only through the copy (`v = a .* r`).
            authored = Symbol(chopprefix(str, "_rkppl_value_"))
            _is_bound_value_call(get(exprs, authored, nothing)) && (found[nm] = authored)
        elseif startswith(str, "_rkppl_conditioned_")
            # The observed value of a conditioned declaration
            # (`y ~ LogDensity(f, …)` bound `| (; y)`), which the program
            # reads as `y = _rkppl_conditioned_y`: the caller passes it by
            # its authored name, as it passes a response.
            authored = Symbol(chopprefix(str, "_rkppl_conditioned_"))
            authored in _conditioned_inputs(plan) && _conditioned_input(authored) === nm &&
                !(authored in available) && (found[nm] = authored)
        elseif haskey(exprs, nm) && !_is_bound_value_call(exprs[nm])
            found[nm] = definition(nm)
        end
    end
    # The data-only values the program computes from a definition and the
    # binding holds no column of (`g = prep(labels)`, whose fields `g.n` and
    # `g.pos` the program reads): when the program's recipe of one has no
    # translation, `jax_source` takes the value from its definition instead
    # (and `prepare_data` drops one nothing reads). A frozen value is never
    # recomputed from its expression.
    held = plan.data_values === nothing ? Symbol[] :
        lock(() -> collect(Symbol, keys(plan.data_values.values)), plan.data_values.lock)
    for nm in held
        nm in available || haskey(found, nm) || haskey(plan.frozen.values, nm) ||
            !haskey(exprs, nm) || _is_bound_value_call(exprs[nm]) ||
            (found[nm] = definition(nm))
    end
    # The definitions those read that are not data values of the program
    # (`angle = x ./ period` read only by a definition `cos.(angle)`): host
    # locals of `prepare_data`, so a name never resolves to a global function.
    queue = collect(keys(found))
    while !isempty(queue)
        ex = found[pop!(queue)]
        ex isa ReactiveKernels.JAXEmissionError && continue
        for r in (ex isa Symbol ? (ex,) : _definition_reads(ex))
            (r in available || haskey(found, r) || !haskey(exprs, r)) && continue
            _is_bound_value_call(exprs[r]) && continue
            found[r] = definition(r)
            push!(queue, r)
        end
    end
    # Dependency order: a definition after the definitions it reads.
    order = Symbol[]
    state = Dict{Symbol,Int}()
    function visit(nm)
        get(state, nm, 0) == 2 && return
        get(state, nm, 0) == 1 && throw(ContractValidationError(
            "[jax] the data definitions of `$nm` read each other"))
        state[nm] = 1
        ex = found[nm]
        reads = ex isa Symbol ? Set{Symbol}([ex]) :
            ex isa ReactiveKernels.JAXEmissionError ? Set{Symbol}() : _definition_reads(ex)
        for r in sort!(collect(reads))
            haskey(found, r) && visit(r)
        end
        state[nm] = 2
        push!(order, nm)
    end
    foreach(visit, sort!(collect(keys(found))))
    # A definition reading a response only through its presence or its values
    # with absent entries filled (a marginalized recurrence's filter) reads
    # the raw value, as binding does: it goes ahead of the stored values.
    raw_read(ex) = _is_presence_read(ex) && ex.args[2] in missing_names &&
        all(a -> !(a isa Symbol || a isa Expr), ex.args[3:end])
    raw = [nm for nm in order if raw_read(found[nm])]
    # `jax_source` resolves their callees in the generated scope, as binding
    # does, where the value vocabulary's `logistic` is `_ppl_logistic`.
    Pair{Symbol,Any}[[nm => _argument_value_calls(found[nm]) for nm in raw];
                     missing_responses;
                     [nm => _argument_value_calls(found[nm]) for nm in order if !(nm in raw)]]
end
_jax_data_name(nm::Symbol) = nm

# A response whose type admits `missing`, as `prepare_data` reads the raw
# value the caller passes (missing entries `None`): its presence, and its
# values with each missing entry `filler`, as binding stores them
# (`_prepare_missing_responses!`, which fills with `one(T)`).
_rkppl_presence(y::AbstractArray) = Array(.!ismissing.(y))
_rkppl_fill_missing(y::AbstractArray, filler) = map(x -> ismissing(x) ? filler : x, y)
const _JAX_PRESENCE = "np.vectorize(lambda v: v is not None, otypes=[bool])"
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_rkppl_presence), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing && ReactiveKernels._jax_error(
        "a response's presence mask outside `prepare_data`", ReactiveKernels._jax_where(ctx))
    ReactiveKernels._PyVal(_JAX_PRESENCE * "(np.asarray(" * only(args).code * ", dtype=object))",
                           Any, true)
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_rkppl_fill_missing), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing && ReactiveKernels._jax_error(
        "a response's stored values outside `prepare_data`", ReactiveKernels._jax_where(ctx))
    y, filler = args
    raw = "np.asarray(" * y.code * ", dtype=object)"
    ReactiveKernels._PyVal("np.where(" * _JAX_PRESENCE * "(" * raw * "), " * raw * ", " *
                           filler.code * ")", Any, true)
end

# The events of a marginalized recurrence observed through rows at their
# steps (`_rkppl_marginal_event_rows` and kin, marginalize.jl), as
# `prepare_data` computes them from the raw steps: 1-based, as in Julia.
function _jax_marginal_events(ctx, what, args)
    ctx.host === nothing && ReactiveKernels._jax_error(
        "a marginalized recurrence's events outside `prepare_data`", ReactiveKernels._jax_where(ctx))
    step, T = args
    s = "np.asarray(" * step.code * ", dtype=np.int64)"
    rank = "(np.argsort(np.argsort(" * s * ", kind=\"stable\"), kind=\"stable\") + 1)"
    row_events = "(" * s * " + " * rank * ")"
    n = "int(" * T.code * ")"
    event_rows = "np.bincount(" * row_events * ", weights=np.arange(1, len(" * s *
        ") + 1), minlength=" * n * " + len(" * s * ") + 1)[1:].astype(np.int64)"
    code = what === :row_events ? row_events :
        what === :event_rows ? event_rows :
        what === :event_steps ? "np.cumsum(" * event_rows * " == 0).astype(np.int64)" :
        "(np.arange(1, " * n * " + 1) + np.searchsorted(np.sort(" * s *
            "), np.arange(1, " * n * " + 1), side=\"right\")).astype(np.int64)"
    return ReactiveKernels._PyVal(code, Vector{Int}, true)
end
for (f, what) in ((:_rkppl_marginal_event_rows, :event_rows),
        (:_rkppl_marginal_event_steps, :event_steps),
        (:_rkppl_marginal_row_events, :row_events), (:_rkppl_marginal_step_ends, :step_ends))
    @eval ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof($f), args::Vector{ReactiveKernels._PyVal}) = _jax_marginal_events(ctx, $(QuoteNode(what)), args)
end

# The positions of a merge of observed data with other values
# (`_rkppl_merged_rows` and kin, merged_observations.jl), as `prepare_data`
# computes them from the raw index and the parts' lengths: 1-based, as in Julia.
function _jax_merged_positions(ctx, what, args)
    ctx.host === nothing && ReactiveKernels._jax_error(
        "a merge's positions outside `prepare_data`", ReactiveKernels._jax_where(ctx))
    lengths(a) = "np.asarray([" * join(("int(" * x.code * ")" for x in a), ", ") *
        "], dtype=np.int64)"
    what === :identity && return ReactiveKernels._PyVal(
        "np.arange(1, int(np.sum(" * lengths(args) * ")) + 1, dtype=np.int64)", Vector{Int}, true)
    order, key, n = args[1], args[2], lengths(args[3:end])
    o = "(np.asarray(" * order.code * ", dtype=np.int64) - 1)"
    k = "int(" * key.code * ")"
    code = if what === :rows
        "(np.argsort(" * o * ", kind=\"stable\")[int(np.sum(" * n * "[:" * k * " - 1])):" *
            "int(np.sum(" * n * "[:" * k * "]))] + 1).astype(np.int64)"
    else
        part = "np.searchsorted(np.cumsum(" * n * "), " * o * " + 1, side=\"left\")"
        rest = "(((" * k * " >> " * part * ") & 1) == 0)"
        rows = "(np.nonzero(" * rest * ")[0] + 1).astype(np.int64)"
        what === :rest_rows ? rows : begin
            c = "(" * o * "[" * rest * "] + 1)"
            observed = "((" * k * " >> np.arange(len(" * n * "))) & 1)"
            starts = "(np.cumsum(" * n * ") - " * n * ")"
            "(" * c * " - np.sum(np.clip(" * c * "[:, None] - 1 - " * starts *
                "[None, :], 0, " * n * "[None, :]) * " * observed *
                "[None, :], axis=1)).astype(np.int64)"
        end
    end
    return ReactiveKernels._PyVal(code, Vector{Int}, true)
end
for (f, what) in ((:_rkppl_merged_identity, :identity), (:_rkppl_merged_rows, :rows),
        (:_rkppl_merged_rest_rows, :rest_rows), (:_rkppl_merged_rest_parts, :rest_parts))
    @eval ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof($f), args::Vector{ReactiveKernels._PyVal}) =
            _jax_merged_positions(ctx, $(QuoteNode(what)), args)
end

# --- translations of RKPPL's own functions ---------------------------------------

# A law constructed in a cell (`y[g] ~ MvNormal(mu, Sigma)` lowers to
# `sampling_logdensity(LogDensity(f, args...), y[g])`): a value whose only use
# is its log density, `f(y[g], args...)`, translated where it is read.
struct _JaxLogDensity
    f::Any
    args::Vector{ReactiveKernels._PyVal}
end
ReactiveKernels._jax_call_positional(ctx::ReactiveKernels._JaxContext, ::Type{LogDensity},
        args::Vector{ReactiveKernels._PyVal}) =
    ReactiveKernels._PyVal("None", _JaxLogDensity(ReactiveKernels._jax_function_of(args[1]),
                                                  args[2:end]), true)
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(sampling_logdensity), args::Vector{ReactiveKernels._PyVal})
    d = args[1].T
    d isa _JaxLogDensity && length(args) == 2 ||
        return ReactiveKernels._jax_traceable_or_lowered(ctx, sampling_logdensity, args)
    ReactiveKernels._jax_call(ctx, d.f, ReactiveKernels._PyVal[args[2]; d.args])
end

# A preconstructed observation carries the same law marker as a cell law.
# Its Julia wrapper only reverses the arguments; that marker is not a Julia
# type that the ordinary lowered-code fallback can infer through.
ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_preconstructed_logdensity), args::Vector{ReactiveKernels._PyVal}) =
    ReactiveKernels._jax_call(ctx, sampling_logdensity, reverse(args))

function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_mvnormal_observation), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing || ReactiveKernels._jax_error(
        "`_ppl_mvnormal_observation` in host code", ReactiveKernels._jax_where(ctx))
    length(args) == 2 && all(a -> ReactiveKernels._jax_is_array(a.T), args) ||
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_mvnormal_observation, args)
    mu, S = args
    k = ReactiveKernels._jax_call(ctx, length, [mu])
    F = ReactiveKernels._jax_call(ctx, _covariance_cholesky, [S, k])
    ReactiveKernels._PyVal("None", _JaxLogDensity(_ppl_mvnormal_cholesky_logdensity, [mu, F]), true)
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_mvnormal_cholesky_observation), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing || ReactiveKernels._jax_error(
        "`_ppl_mvnormal_cholesky_observation` in host code", ReactiveKernels._jax_where(ctx))
    length(args) == 2 && all(a -> ReactiveKernels._jax_is_array(a.T), args) ||
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_mvnormal_cholesky_observation, args)
    mu, F = args
    k = ReactiveKernels._jax_call(ctx, length, [mu])
    ReactiveKernels._jax_call(ctx, _cholesky_factor_logdet, [F, k])
    ReactiveKernels._PyVal("None", _JaxLogDensity(_ppl_mvnormal_cholesky_logdensity, [mu, F]), true)
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_ppl_broadcast_shape_and_width),
                 typeof(_ppl_shared_shape_and_width),
                 typeof(_ppl_broadcast_present_info),
                 typeof(_ppl_prepare_mvnormal_broadcast_cov),
                 typeof(_ppl_prepare_mvnormal_cholesky_broadcast_cov)},
        args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing || ReactiveKernels._jax_error(
        "`", nameof(f), "` in host code", ReactiveKernels._jax_where(ctx))
    ReactiveKernels._PyVal("None", Nothing, true)
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_ppl_prepare_mvnormal_shared),
                 typeof(_ppl_prepare_mvnormal_cholesky_shared)},
        args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing || ReactiveKernels._jax_error(
        "`", nameof(f), "` in host code", ReactiveKernels._jax_where(ctx))
    args[3]
end

# These helpers allocate in their inputs' dtype, so a float32 module
# (`float_type = Float32`) stays float32 where 64-bit mode is on.
#
# A multivariate normal log density through the lower Cholesky factor, with
# a validity flag the caller checks at run time, as native execution checks
# the covariance. `n` is the count of entries a padded (ragged) vector holds,
# or `None`: the padding then reads as an identity block with zero residual,
# which adds nothing to the density.
const _JAX_MVNORMAL = """
def _rkppl_mvnormal_logpdf(x, mu, S, n, factor):
    d = x - mu
    k = d.shape[0]
    if n is not None:
        m = jnp.arange(k) < n
        d = jnp.where(m, d, 0.0)
        S = jnp.where(m[:, None] & m[None, :], S, jnp.eye(k, dtype=S.dtype))
    else:
        n = k
    L = jnp.tril(S) if factor else jnp.linalg.cholesky(S)
    diag = jnp.diagonal(L)
    ok = jnp.all(jnp.isfinite(L)) & jnp.all(diag > 0)
    safe = jnp.where(ok, L, jnp.eye(k, dtype=L.dtype))
    z = jax.scipy.linalg.solve_triangular(safe, d, lower=True)
    value = (-0.5 * jnp.dot(z, z) - jnp.sum(jnp.log(jnp.diagonal(safe)))
             - 0.5 * n * jnp.log(2 * jnp.pi))
    return value, ok
"""
function _jax_mvnormal(ctx::ReactiveKernels._JaxContext, args, factor::Bool, what)
    if length(args) == 4 && args[4].T === Nothing
        args = args[1:3]
    end
    length(args) == 3 && all(a -> ReactiveKernels._jax_is_array(a.T), args) ||
        return nothing
    x, mu, S = args
    ctx.host === nothing || ReactiveKernels._jax_error("`", what, "` in host code",
                                                        ReactiveKernels._jax_where(ctx))
    ReactiveKernels._jax_helper!(ctx, "_rkppl_mvnormal_logpdf", _JAX_MVNORMAL)
    n = something(findfirst(!isempty, (x.extent, mu.extent, S.extent)), 0)
    count = n == 0 ? "None" : (x.extent, mu.extent, S.extent)[n]
    pair = ReactiveKernels._jax_bind!(ctx, :mvnormal, ReactiveKernels._PyVal(
        "_rkppl_mvnormal_logpdf(" * x.code * ", " * mu.code * ", " * S.code * ", " * count *
        ", " * (factor ? "True" : "False") * ")", Tuple{Float64,Bool}))
    ReactiveKernels._jax_call(ctx, ReactiveKernels._runtime_check,
        [ReactiveKernels._PyVal(pair.code * "[1]", Bool),
         ReactiveKernels._PyVal(repr(what * ": the " * (factor ? "factor" : "covariance") *
                                     " is not positive definite"), DomainError)])
    ReactiveKernels._PyVal(pair.code * "[0]", Float64)
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_mvnormal_logdensity), args::Vector{ReactiveKernels._PyVal})
    v = _jax_mvnormal(ctx, args, false, "MvNormal")
    v === nothing ? ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_mvnormal_logdensity, args) : v
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_mvnormal_cholesky_logdensity), args::Vector{ReactiveKernels._PyVal})
    v = _jax_mvnormal(ctx, args, true, "MvNormalCholesky")
    v === nothing ?
        ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_mvnormal_cholesky_logdensity, args) : v
end

const _JAX_MVNORMAL_BROADCAST_SUM = """
def _rkppl_mvnormal_broadcast_sum(obs, mu, cov, present, lengths, factor):
    obs = jnp.asarray(obs)
    mu = jnp.asarray(mu)
    cov = jnp.asarray(cov)
    k = obs.shape[-1]
    b_obs, b_mu, b_cov = obs.shape[:-1], mu.shape[:-1], cov.shape[:-2]
    bs = [b_obs, b_mu, b_cov]
    if present is not None:
        present = jnp.asarray(present, dtype=bool)
        bs.append(present.shape)
    if lengths is not None:
        lengths = jnp.asarray(lengths)
        bs.append(lengths.shape)
    R = max((len(b) for b in bs), default=0)
    pad = lambda b: b + (1,) * (R - len(b))
    bshape = jnp.broadcast_shapes(*(pad(b) for b in bs))
    n = int(np.prod(bshape)) if bshape else 1
    if n == 0:
        return jnp.asarray(0.0, dtype=jnp.result_type(obs, mu, cov, 0.0)), jnp.asarray(True)
    obs_b = jnp.broadcast_to(obs.reshape(pad(b_obs) + (k,)), bshape + (k,)).reshape((n, k))
    mu_b = jnp.broadcast_to(mu.reshape(pad(b_mu) + (k,)), bshape + (k,)).reshape((n, k))
    cov_b = jnp.broadcast_to(cov.reshape(pad(b_cov) + (k, k)), bshape + (k, k)).reshape((n, k, k))
    if lengths is not None:
        len_b = jnp.broadcast_to(lengths.reshape(pad(lengths.shape)), bshape).reshape((n,))
        vals, oks = jax.vmap(lambda x, m, s, l: _rkppl_mvnormal_logpdf(x, m, s, l, factor))(obs_b, mu_b, cov_b, len_b)
    else:
        vals, oks = jax.vmap(lambda x, m, s: _rkppl_mvnormal_logpdf(x, m, s, None, factor))(obs_b, mu_b, cov_b)
    if present is not None:
        pres_b = jnp.broadcast_to(present.reshape(pad(present.shape)), bshape).reshape((n,))
        vals = jnp.where(pres_b, vals, 0.0)
        oks = jnp.where(pres_b, oks, True)
    return jnp.sum(vals), jnp.all(oks)
"""
function _jax_mvnormal_broadcast_sum(ctx::ReactiveKernels._JaxContext, args, factor::Bool, what)
    length(args) in (4, 5) || return nothing
    obs, mu, cov = args[1], args[2], args[3]
    pres = length(args) == 5 ? args[5] : nothing
    all(a -> ReactiveKernels._jax_is_array(ReactiveKernels._jax_unref(a.T)),
        pres === nothing ? (obs, mu, cov) : (obs, mu, cov, pres)) || return nothing
    pres === nothing || isempty(pres.extent) || return nothing
    ctx.host === nothing || ReactiveKernels._jax_error("`", what, "` in host code",
                                                        ReactiveKernels._jax_where(ctx))
    ReactiveKernels._jax_helper!(ctx, "_rkppl_mvnormal_logpdf", _JAX_MVNORMAL)
    ReactiveKernels._jax_helper!(ctx, "_rkppl_mvnormal_broadcast_sum", _JAX_MVNORMAL_BROADCAST_SUM)
    pres_code = pres === nothing ? "None" : pres.code
    n_idx = something(findfirst(!isempty, (obs.extent, mu.extent, cov.extent)), 0)
    len_code = n_idx == 0 ? "None" : (obs.extent, mu.extent, cov.extent)[n_idx]
    pair = ReactiveKernels._jax_bind!(ctx, :mvnormal_sum, ReactiveKernels._PyVal(
        "_rkppl_mvnormal_broadcast_sum(" * obs.code * ", " * mu.code * ", " * cov.code *
        ", " * pres_code * ", " * len_code * ", " * (factor ? "True" : "False") * ")",
        Tuple{Float64,Bool}))
    ReactiveKernels._jax_call(ctx, ReactiveKernels._runtime_check,
        [ReactiveKernels._PyVal(pair.code * "[1]", Bool),
         ReactiveKernels._PyVal(repr(what * ": the " * (factor ? "factor" : "covariance") *
                                     " is not positive definite"), DomainError)])
    ReactiveKernels._PyVal(pair.code * "[0]", Float64)
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_mvnormal_broadcast_sum), args::Vector{ReactiveKernels._PyVal})
    v = _jax_mvnormal_broadcast_sum(ctx, args, false, "MvNormal")
    v === nothing ? ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_mvnormal_broadcast_sum, args) : v
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_mvnormal_cholesky_broadcast_sum), args::Vector{ReactiveKernels._PyVal})
    v = _jax_mvnormal_broadcast_sum(ctx, args, true, "MvNormalCholesky")
    v === nothing ?
        ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_mvnormal_cholesky_broadcast_sum, args) : v
end

const _JAX_MVN_CHOLESKY_INV = """
def _rkppl_mvn_cholesky_inv(L):
    L = jnp.asarray(L)
    return jax.scipy.linalg.solve_triangular(L, jnp.eye(L.shape[0], dtype=L.dtype), lower=True)
"""
const _JAX_MVN_MATRIX_POINTWISE = """
def _rkppl_mvn_matrix_pointwise(Y, M, G, logdet):
    Y = jnp.asarray(Y)
    M = jnp.asarray(M)
    G = jnp.asarray(G)
    Z = (Y - M) @ G.T
    return (-0.5 * Y.shape[1] * jnp.log(2.0 * jnp.pi) - logdet) - 0.5 * jnp.sum(Z * Z, axis=1)
"""
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_ppl_mvn_cholesky_inv_row),typeof(_ppl_mvn_cholesky_inv_col),
                 typeof(_ppl_mvn_cholesky_inv_scalar),typeof(_ppl_mvn_cholesky_inv_unit)},
        args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing || ReactiveKernels._jax_error("`", nameof(f), "` in host code",
                                                        ReactiveKernels._jax_where(ctx))
    ReactiveKernels._jax_helper!(ctx, "_rkppl_mvn_cholesky_inv", _JAX_MVN_CHOLESKY_INV)
    L_code = if f === _ppl_mvn_cholesky_inv_unit
        "jnp.asarray(" * args[1].code * ")"
    elseif f === _ppl_mvn_cholesky_inv_scalar
        "jnp.asarray(" * args[1].code * ") * jnp.asarray(" * args[2].code * ")"
    elseif f === _ppl_mvn_cholesky_inv_col
        "jnp.asarray(" * args[2].code * ") * jnp.asarray(" * args[1].code * ")[None, :]"
    else
        "jnp.asarray(" * args[1].code * ")[:, None] * jnp.asarray(" * args[2].code * ")"
    end
    return ReactiveKernels._PyVal("_rkppl_mvn_cholesky_inv(" * L_code * ")", Matrix{Float64})
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_ppl_mvn_cholesky_logdet_vec),typeof(_ppl_mvn_cholesky_logdet_scalar),
                 typeof(_ppl_mvn_cholesky_logdet_unit)},
        args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing || ReactiveKernels._jax_error("`", nameof(f), "` in host code",
                                                        ReactiveKernels._jax_where(ctx))
    code = if f === _ppl_mvn_cholesky_logdet_unit
        "jnp.sum(jnp.log(jnp.diag(jnp.asarray(" * args[1].code * "))))"
    else
        "jnp.sum(jnp.log(jnp.asarray(" * args[1].code * ") * jnp.diag(jnp.asarray(" * args[2].code * "))))"
    end
    return ReactiveKernels._PyVal(code, Float64)
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_ppl_mvn_matrix_pointwise),typeof(_ppl_mvn_matrix_sum)},
        args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing || ReactiveKernels._jax_error("`", nameof(f), "` in host code",
                                                        ReactiveKernels._jax_where(ctx))
    ReactiveKernels._jax_helper!(ctx, "_rkppl_mvn_matrix_pointwise", _JAX_MVN_MATRIX_POINTWISE)
    pw = "_rkppl_mvn_matrix_pointwise(" * args[1].code * ", " * args[2].code * ", " *
         args[3].code * ", " * args[4].code * ")"
    return f === _ppl_mvn_matrix_sum ?
        ReactiveKernels._PyVal("jnp.sum(" * pw * ")", Float64) :
        ReactiveKernels._PyVal(pw, Vector{Float64})
end

ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::Union{typeof(_bound_value),typeof(_bound_array_value)},
        args::Vector{ReactiveKernels._PyVal}) = only(args)

# An undotted constructor's argument, or the value an undotted univariate
# factor scores, is a number (`_one_distribution_argument`). The emitter reads
# the value's type, so an array is refused here, by the message lowering wrote
# for the statement.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_one_distribution_argument), args::Vector{ReactiveKernels._PyVal})
    value = first(args)
    value.T isa Type && value.T <: Number && return value
    refusal = length(args) == 2 ? ReactiveKernels._jax_symbols(args[2]) : nothing
    refusal !== nothing && refusal.value isa Symbol && throw(ContractValidationError(
        string(refusal.value, " (it is a `", value.T, "`)")))
    throw(ContractValidationError(
        "an undotted distribution constructor is one distribution for every " *
        "element, and its arguments are numbers; this one is a `$(value.T)`. " *
        "Broadcast the constructor (`D.(args...)`) to read it per element"))
end

ReactiveKernels._jax_elementwise(::typeof(PPLGeneratedModels._ppl_logistic)) = "jax.nn.sigmoid"
ReactiveKernels._jax_elementwise(::typeof(PPLGeneratedModels._ppl_normcdf)) = "jsp.ndtr"

# The packed-coordinate transforms, as vector expressions (`layout.jl`). `lo`
# and `hi` are 1-based literal bounds of the block.
const _JAX_ORDERED = """
def _rk_ordered_constrain(u, lo, hi):
    # RKPPL ordered transform: y[1] = u[lo], y[i] = y[i - 1] + exp(u[lo + i - 1]).
    v = u[lo - 1:hi]
    return jnp.cumsum(jnp.concatenate([v[:1], jnp.exp(v[1:])]))
"""
# Row remainders are sums of log(sech(u)). Exponentiate only when building
# factor entries, keeping the prior and Jacobian in log space even when a
# representable coordinate's factor diagonal underflows. The triangular
# coordinates come from the shape; one cumulative sum handles every row.
const _JAX_LKJ_ROWS = """
def _ppl_lkj_rows(u, K):
    row, col = np.tril_indices(K, -1)
    grid = jnp.zeros((K, K - 1), dtype=u.dtype).at[row, col].set(u)
    remainders = jnp.cumsum(jnp.concatenate([jnp.zeros((K, 1), dtype=u.dtype),
                                             -_rk_logcosh(grid)], axis=1), axis=1)
    return remainders[:, -1], jnp.pad(jnp.exp(remainders[:, :-1]) * jnp.tanh(grid), ((0, 0), (0, 1)))
"""

function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_ppl_lkj_lower),typeof(_ppl_lkj_upper),typeof(_ppl_lkj_logdiagonal)},
        args::Vector{ReactiveKernels._PyVal})
    K = args[end - 1]
    (ctx.host !== nothing || !K.static) &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, f, args)
    ReactiveKernels._jax_helper!(ctx, "_rk_logcosh", ReactiveKernels._JAX_PRELUDE["_rk_logcosh"])
    rows = ReactiveKernels._jax_helper!(ctx, "_ppl_lkj_rows", _JAX_LKJ_ROWS)
    if f === _ppl_lkj_logdiagonal
        expr = rows * "(" * args[1].code * ", " * K.code * ")[0]"
        return ReactiveKernels._PyVal(expr, Vector{Float64})
    end
    name = string(nameof(f))
    body = "def " * name * "(z, diagonal, K, P):\n" *
           "    lower = " * rows * "(z, K)[1] + jnp.diag(jnp.exp(jnp.asarray(diagonal)).at[0].set(1.0))\n" *
           "    return " * (f === _ppl_lkj_upper ? "lower.T" : "lower")
    helper = ReactiveKernels._jax_helper!(ctx, name, body)
    ReactiveKernels._PyVal(helper * "(" * ReactiveKernels._jax_args(args) * ")", Matrix{Float64})
end

function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::typeof(_ppl_lkj_weights), args::Vector{ReactiveKernels._PyVal})
    (ctx.host !== nothing || !all(a -> a.static, args)) &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, f, args)
    # A submodel can build the weights inside log_density. Both dimensions
    # are available to Python here, so run the authored recipe on the host
    # while tracing instead of recording its triangular loops on the device.
    names, body, mod, inputs = ReactiveKernels._jax_traceable_body(ctx, f, args)
    weights = ReactiveKernels._host_function_call(ctx, f, names, body, mod, args, inputs)
    ReactiveKernels._PyVal("jnp.asarray(" * weights.code * ")", weights.T)
end

function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::typeof(_ppl_lkj_logjac), args::Vector{ReactiveKernels._PyVal})
    ctx.host !== nothing && return ReactiveKernels._jax_traceable_or_lowered(ctx, f, args)
    u, weights = (ReactiveKernels._py_atom(v.code) for v in args)
    lc = ReactiveKernels._jax_helper!(ctx, "_rk_logcosh", ReactiveKernels._JAX_PRELUDE["_rk_logcosh"])
    ReactiveKernels._PyVal("jnp.sum(-2 * " * weights * " * " * lc * "(" * u * "))", Float64)
end

function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::typeof(_ppl_lkj_logdiagonal_logprior), args::Vector{ReactiveKernels._PyVal})
    diagonal, K, eta = args
    (ctx.host !== nothing || !K.static) &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, f, args)
    terms = "(" * K.code * " - jnp.arange(2, " * K.code * " + 1) + 2 * " *
            ReactiveKernels._py_atom(eta.code) * " - 2) * " *
            ReactiveKernels._py_atom(diagonal.code) * "[1:" * K.code * "]"
    ReactiveKernels._PyVal("jnp.sum(" * terms * ")", Float64)
end

const _JAX_SIMPLEX = """
def _rk_simplex_constrain_logjac(u, lo, hi):
    # Stan's simplex of u[lo:hi] and its log-Jacobian, as RKPPL's
    # simplex_constrain: the softmax of the isometric sum-to-zero map,
    # taken relative to its first entry. The normalizer is RK's
    # _rk_logsumexp, of plain primitives: JAX's own is a custom_jvp, which
    # the partitioned (indexed) evaluation has no row rule for.
    v = u[lo - 1:hi]
    K = hi - lo + 2
    j = jnp.arange(1, K).astype(v.dtype)
    w = v / jnp.sqrt(j * (j + 1))
    z = jnp.concatenate([jnp.zeros(1, dtype=v.dtype), -(jnp.cumsum(w) + j * w)])
    lp = z - _rk_logsumexp(z)
    return (jnp.exp(lp), jnp.sum(lp) + 0.5 * jnp.log(jnp.asarray(K, dtype=v.dtype)))
"""
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ordered_constrain_kernel), args::Vector{ReactiveKernels._PyVal})
    name = ReactiveKernels._jax_helper!(ctx, "_rk_ordered_constrain", _JAX_ORDERED)
    ReactiveKernels._PyVal(name * "(" * ReactiveKernels._jax_args(args) * ")", Vector{Float64})
end
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_simplex_constrain_logjac_kernel), args::Vector{ReactiveKernels._PyVal})
    ReactiveKernels._jax_helper!(ctx, "_rk_logsumexp", ReactiveKernels._JAX_PRELUDE["_rk_logsumexp"])
    name = ReactiveKernels._jax_helper!(ctx, "_rk_simplex_constrain_logjac", _JAX_SIMPLEX)
    ReactiveKernels._PyVal(name * "(" * ReactiveKernels._jax_args(args) * ")",
                           Tuple{Vector{Float64},Float64})
end

ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_range_values), args::Vector{ReactiveKernels._PyVal}) =
    ReactiveKernels._jax_is_array(args[1].T) ?
    ReactiveKernels._jax_index_values(ctx, args[1], args[2:end]) : args[1]

# The labels of a level axis (`_ppl_levels`, `_ppl_unique`, `_ppl_values`;
# `preprocessing.jl`), as host NumPy over a plain column: a `jax_source`
# module's `prepare_data` computes them from the column it is given, and a
# categorical pool's own order does not reach a JAX module. `_rk_levels` is
# `DataAPI.levels` of a plain vector: the distinct values in sorted order,
# missing (`None`) left out.
const _JAX_LEVELS = """
def _rk_levels(x):
    arr = np.asarray(x)
    values = sorted(set(v for v in arr.tolist() if v is not None))
    return np.array(values, dtype=object if arr.dtype == object else arr.dtype)
"""
const _JAX_UNIQUE = """
def _rk_unique(x):
    arr = np.asarray(x)
    return np.array(list(dict.fromkeys(arr.tolist())),
                    dtype=object if arr.dtype == object else arr.dtype)
"""
for (f, helper, code) in ((_ppl_levels, "_rk_levels", _JAX_LEVELS),
                          (_ppl_unique, "_rk_unique", _JAX_UNIQUE))
    @eval function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
            ::typeof($f), args::Vector{ReactiveKernels._PyVal})
        name = ReactiveKernels._jax_helper!(ctx, $helper, $code)
        ReactiveKernels._PyVal(name * "(" * ReactiveKernels._jax_args(args) * ")",
                               only(args).T, only(args).static)
    end
end
ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_values), args::Vector{ReactiveKernels._PyVal}) =
    ReactiveKernels._PyVal("np.array(" * only(args).code * ")", only(args).T,
                           only(args).static)

# `_ppl_rows(x, n)`: a number filled over `n` rows, or a vector broadcast
# against them, as Julia's `ones(n) .* x` (a vector of the rows' length is
# itself; a mismatched one fails the broadcast while JAX traces).
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_rows), args::Vector{ReactiveKernels._PyVal})
    x, n = args
    np = ctx.host === nothing ? "jnp" : "np"
    # The module's float type (`float_type`): float64 unless it is float32.
    dtype = ctx.host === nothing ? ReactiveKernels._jax_dtype(Float64) :
        ReactiveKernels._host_dtype(Float64)
    ones = ReactiveKernels._jax_float_type() === Float64 ? "" : ", dtype=" * dtype
    code = ReactiveKernels._jax_is_array(x.T) ?
        np * ".ones(" * n.code * ones * ") * " * ReactiveKernels._py_atom(x.code) :
        np * ".full((" * n.code * ",), " * x.code * ", dtype=" * dtype * ")"
    ReactiveKernels._PyVal(code, Vector{Float64}, false, x.extent)
end

# A cell scan's step count (`_ppl_cell_scan_nsteps`): the steps after its `m`
# seeds, none when the bound is below them. Its bound is an integer by type.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_scan_nsteps), args::Vector{ReactiveKernels._PyVal})
    T, m = args
    T.T isa Type && T.T <: Integer || ReactiveKernels._jax_error(
        "a cell scan's upper bound of type `", T.T, "` has no JAX translation",
        ReactiveKernels._jax_where(ctx))
    steps = ReactiveKernels._py_infix("-", [T.code, m.code])
    ReactiveKernels._PyVal((ctx.host === nothing ? "jnp.maximum(" : "max(") * steps * ", 0)",
                           Int, T.static && m.static)
end

# A cell's position in the plate's domain (`_ppl_cell_scan_position`): in a
# unit range, the index's offset from its first entry, plus one.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_scan_position), args::Vector{ReactiveKernels._PyVal})
    r, i = args
    r.T isa Type && r.T <: AbstractUnitRange || ReactiveKernels._jax_error(
        "a cell position in a domain of type `", r.T, "` has no JAX translation",
        ReactiveKernels._jax_where(ctx))
    first_entry = ReactiveKernels._py_atom(r.code) * "[0]"
    ReactiveKernels._PyVal(ReactiveKernels._py_infix("+",
        [ReactiveKernels._py_infix("-", [i.code, first_entry]), "1"]), Int, false)
end

# The bound of a cell's observed `@scan`: the cell's series must hold one
# entry per scan index, checked when the module runs (a `DimensionMismatch`
# natively, a raising runtime check here); the bound itself is `hi`.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_observed_scan_cell_bound), args::Vector{ReactiveKernels._PyVal})
    name, _, value, hi = args
    value.T isa Type && value.T <: _Absent && return hi
    n = ReactiveKernels._jax_call(ctx, length, [value])
    same = ReactiveKernels._jax_call(ctx, ==, [n, hi])
    message = ReactiveKernels._PyVal(repr("observed `@scan` array " * strip(name.code, ['"', '\'']) *
        " has a different number of entries than the scan writes"), DimensionMismatch)
    ReactiveKernels._jax_call(ctx, ReactiveKernels._runtime_check, [same, message])
    hi
end

# A dotted seed or step of a cell's observed `@scan` (`_observed_scan_margins`).
# An entry that is a number, under a law whose arguments are numbers, has one
# density: the closure's body in line, the stated scalar density an undotted
# statement translates to. An entry holding one value per margin has no JAX
# translation yet.
function ReactiveKernels._jax_lambda_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_observed_scan_margins), positional)
    length(positional) >= 3 && Meta.isexpr(positional[1], :->) || return nothing
    lambda, what = positional[1], positional[2]
    params = lambda.args[1]
    names = Symbol[p for p in (Meta.isexpr(params, :tuple) ? params.args : Any[params])]
    values = ReactiveKernels._PyVal[ReactiveKernels._jax_expr(ctx, _observed_scan_margin_operand(a))
        for a in positional[3:end]]
    all(v -> v.T isa Type && v.T <: Real, values) || ReactiveKernels._jax_error(
        "@scan: ", what isa QuoteNode ? what.value : what, " observes an entry holding ",
        "one value per margin, which has no JAX translation yet", ReactiveKernels._jax_where(ctx))
    return ReactiveKernels._jax_inline_lambda(ctx, names, lambda.args[2], values)
end
# A shared law's argument is `Ref(a)` for the broadcast: `a` itself here.
_observed_scan_margin_operand(a) =
    Meta.isexpr(a, :call, 2) && a.args[1] == GlobalRef(Base, :Ref) ? a.args[2] : a

# A top-level observed `@scan` array (`_observed_scan_values`): the scan reads
# it entry by entry, so its value passes through. With the scan's length, the
# array holds one entry per scan index, or one entry (an absent array's
# stand-in), checked when the module runs as the native check does.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_observed_scan_values), args::Vector{ReactiveKernels._PyVal})
    name, value = args[1], args[2]
    length(args) == 3 || return value
    value.T isa Type && value.T <: _Absent && return value
    n = ReactiveKernels._jax_call(ctx, length, [value])
    one = ReactiveKernels._PyVal("1", Int, true)
    held = ReactiveKernels._jax_call(ctx, |, [ReactiveKernels._jax_call(ctx, ==, [n, args[3]]),
        ReactiveKernels._jax_call(ctx, ==, [n, one])])
    message = ReactiveKernels._PyVal(repr("observed `@scan` array " * strip(name.code, ['"', '\'']) *
        " has a different number of entries than the scan writes"), DimensionMismatch)
    ReactiveKernels._jax_call(ctx, ReactiveKernels._runtime_check, [held, message])
    value
end

# The program's check of its packed point (`_ppl_check_packed`): the
# `unconstrained` input holds the binding's packed total, checked when the
# module runs.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_check_packed), args::Vector{ReactiveKernels._PyVal})
    point, total = args
    n = ReactiveKernels._jax_call(ctx, length, [point])
    same = ReactiveKernels._jax_call(ctx, ==, [n, total])
    message = ReactiveKernels._PyVal(repr("[layout] packed length ≠ layout total: a " *
        "packed point holds the coordinates of the binding whose layout packed it"),
        ContractValidationError)
    ReactiveKernels._jax_call(ctx, ReactiveKernels._runtime_check, [same, message])
end

# The broadcast row count of bound columns: their first-axis lengths are
# shapes, known while JAX traces, and compatible (one, or a common length).
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_observation_rows), args::Vector{ReactiveKernels._PyVal})
    rows = [ReactiveKernels._jax_is_array(a.T) ?
        ReactiveKernels._py_atom(a.code) * ".shape[0]" : "1" for a in args]
    ReactiveKernels._PyVal(length(rows) == 1 ? only(rows) : "max(" * join(rows, ", ") * ")",
                           Int, true)
end

# --- dotted cell latents (`cell_latent.jl`) ----------------------------------------
#
# A dotted `@plate` cell latent, `v[i] .~ D.(args…)`, adds data-only values to
# the program: each index's dimensions, the packed offsets and block table,
# and the arguments' entries in packed order. `prepare_data` computes them in
# host NumPy from the data (snag jax-source-of-a-30375424). The functions read
# a cell's block through the table, padded rows of packed positions, as a
# gather that reductions mask by the row's length.
#
# On the host a vector of dimension tuples is a list of its rows, one tuple of
# integers per index, as host code indexes a vector of numeric tuples; the
# functions take it as the tuple of its columns (`ReactiveKernels._jax_columns`,
# which `prepare_data`'s `_rk_columns_np` builds from the rows). With no
# dimensions (a number at every index) it is a `cells × 0` array. An axes
# tuple is a tuple of `range(1, n + 1)` (`ReactiveKernels._host_axes`).

_jax_cell_dims_rank(ctx, @nospecialize(D), what) =
    D isa Type && D <: Tuple && isconcretetype(D) && all(T -> T === Int, fieldtypes(D)) ?
    fieldcount(D) : ReactiveKernels._jax_error(what, " of dimensions `", D,
        "` has no host translation", ReactiveKernels._jax_where(ctx))

# sampling_geometry selects code from the constructor and its authored
# argument expressions. These are the same literals used for source replay.
# The singleton endpoints have no runtime state. Their types select the two
# calls in the cell, while its shape and packed coordinates remain inputs.
function ReactiveKernels._jax_structural_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_joint_endpoints), positional)
    length(positional) == 2 && Meta.isexpr(positional[2], :tuple) || return nothing
    constructor = ReactiveKernels._jax_resolve(ctx, positional[1])
    arguments = _sampling_read_literal(positional[2], ctx.source_module)
    endpoints = _ppl_cell_joint_endpoints(constructor, arguments)
    all(f -> Base.issingletontype(typeof(f)), endpoints) || return nothing
    return ReactiveKernels._PyVal("(None, None)", typeof(endpoints), true)
end

function ReactiveKernels._jax_call_keywords(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_ppl_cell_joint_constrain),typeof(_ppl_cell_joint_logjac)},
        args::Vector{ReactiveKernels._PyVal}, kw)
    endpoints, block, shape, pos = args
    constrain = f === _ppl_cell_joint_constrain
    field = ReactiveKernels._jax_literal(constrain ? 1 : 2)
    endpoint = ReactiveKernels._jax_function_of(
        ReactiveKernels._jax_tuple_element(ctx, endpoints, field))
    value = ReactiveKernels._jax_call(ctx, endpoint, [block, shape, args[5:end]...], kw)
    return constrain ? ReactiveKernels._jax_call(ctx, _ppl_cell_joint_checked,
        [value, shape, pos]) : value
end

const _JAX_JOINT_EXTENTS = """
def _rk_cell_extent(n, name, position):
    if (isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
            or not 0 <= int(n) <= np.iinfo(np.intp).max):
        raise ValueError(f"cell latent {name}: invalid geometry extent {n} at index {position}")
    return int(n)
"""

# Validate each authored extent while binding, before padding or converting
# the rows. A joint law declares its packed size separately from its shape.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        f::Union{typeof(_ppl_cell_joint_shapes),typeof(_ppl_cell_joint_offsets)},
        args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing && return ReactiveKernels._jax_traceable_or_lowered(ctx, f, args)
    name, cells = args
    extent = ReactiveKernels._jax_helper!(ctx, "_rk_cell_extent", _JAX_JOINT_EXTENTS)
    rows = " for k, row in enumerate(" * cells.code * ", 1)"
    if f === _ppl_cell_joint_offsets
        sizes = "[" * extent * "(row, " * name.code * ", k)" * rows * "]"
        code = "np.cumsum([0] + " * sizes * ", dtype=np.int64)"
        return ReactiveKernels._jax_bind!(ctx, :offsets, ReactiveKernels._PyVal(code, Vector{Int}, true))
    end
    D = ReactiveKernels._jax_eltype(cells.T)
    D isa DataType && D <: Tuple && isconcretetype(D) ||
        return ReactiveKernels._jax_traceable_or_lowered(ctx, f, args)
    rank = fieldcount(D)
    code = "[tuple(" * extent * "(n, " * name.code * ", k) for n in row)" * rows * "]"
    return ReactiveKernels._jax_bind!(ctx, :shapes,
        ReactiveKernels._PyVal(code, Vector{NTuple{rank,Int}}, true))
end

function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_joint_checked), args::Vector{ReactiveKernels._PyVal})
    value, shape, _ = args
    rank = _jax_cell_dims_rank(ctx, shape.T, "a joint cell latent")
    rank_matches = rank == 0 ? ReactiveKernels._jax_is_scalar(value.T) :
        ReactiveKernels._jax_is_array(value.T) && ndims(value.T) == rank
    matches = ReactiveKernels._jax_literal(rank_matches)
    if rank_matches
        for axis in 1:rank
            d = ReactiveKernels._jax_literal(axis)
            actual = ReactiveKernels._jax_call(ctx, size, [value, d])
            expected = ReactiveKernels._jax_tuple_element(ctx, shape, d)
            same = ReactiveKernels._jax_call(ctx, ==, [actual, expected])
            matches = ReactiveKernels._jax_call(ctx, &, [matches, same])
        end
    end
    message = ReactiveKernels._PyVal(repr("cell latent geometry constrained a value to the wrong shape"), ArgumentError)
    ReactiveKernels._jax_call(ctx, ReactiveKernels._runtime_check, [matches, message])
    return value
end

# One index's dimensions, `map(length, axes)`.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_latent_dims), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_latent_dims, args)
    a = only(args)
    a.T isa Type && a.T <: Tuple && isconcretetype(a.T) || ReactiveKernels._jax_error(
        "the dimensions of axes `", a.T, "` have no host translation",
        ReactiveKernels._jax_where(ctx))
    ReactiveKernels._PyVal("tuple(len(a) for a in " * a.code * ")",
                           NTuple{fieldcount(a.T),Int}, true)
end

# Every index's dimensions, as rows.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_latent_shapes), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_latent_shapes, args)
    cells = args[2]
    # Different ranks at different indices (warned about natively) have no
    # common columns.
    N = _jax_cell_dims_rank(ctx, ReactiveKernels._jax_eltype(cells.T),
                            "a cell latent whose indices hold arrays")
    code = N == 0 ? "np.zeros((len(" * cells.code * "), 0), dtype=np.int64)" :
        "[tuple(int(n) for n in d) for d in " * cells.code * "]"
    ReactiveKernels._jax_bind!(ctx, :dims, ReactiveKernels._PyVal(code, Vector{NTuple{N,Int}}, true))
end

# `[0; cumsum(prod.(dims))]`.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_latent_offsets), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_latent_offsets, args)
    dims = only(args)
    N = _jax_cell_dims_rank(ctx, ReactiveKernels._jax_eltype(dims.T), "the offsets of cells")
    code = N == 0 ? "np.arange(len(" * dims.code * ") + 1, dtype=np.int64)" :
        "np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(np.asarray(" *
        "[int(np.prod(d, dtype=np.int64)) for d in " * dims.code * "], dtype=np.int64))])"
    ReactiveKernels._jax_bind!(ctx, :offsets, ReactiveKernels._PyVal(code, Vector{Int}, true))
end

# The block table: each index's packed positions, a ragged integer column the
# functions take padded.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_blocks), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_blocks, args)
    o = ReactiveKernels._jax_bind!(ctx, :offsets, only(args)).code
    code = "[np.arange(" * o * "[k] + 1, " * o * "[k + 1] + 1, dtype=np.int64) " *
        "for k in range(len(" * o * ") - 1)]"
    ReactiveKernels._jax_bind!(ctx, :blocks, ReactiveKernels._PyVal(code, Vector{UnitRange{Int}}, true))
end

# The axes of an earlier array latent of the cell at its position.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_latent_axes), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_latent_axes, args)
    dims, pos = args
    N = _jax_cell_dims_rank(ctx, ReactiveKernels._jax_eltype(dims.T), "the axes of cells")
    k = ReactiveKernels._jax_minus_one(pos)
    code = N == 0 ? "()" :
        "tuple(range(1, int(n) + 1) for n in " * ReactiveKernels._py_atom(dims.code) * "[" * k * "])"
    ReactiveKernels._PyVal(code, NTuple{N,Base.OneTo{Int}}, true)
end

# The axes of an array read at indices: the indices' axes in order.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_index_axes), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_index_axes, args)
    all(a -> a.T isa Type && a.T <: Tuple && isconcretetype(a.T), args) ||
        ReactiveKernels._jax_error("index axes `", join((a.T for a in args), "`, `"),
            "` have no host translation", ReactiveKernels._jax_where(ctx))
    T = Tuple{(fieldtype(a.T, k) for a in args for k in 1:fieldcount(a.T))...}
    ReactiveKernels._PyVal("(" * join(("*" * a.code for a in args), ", ") * ",)", T, true)
end

# The shape of an undotted `+`, `-`, `*` or `/` with an array operand. Which
# operands are arrays is known from their types: one array beside numbers
# keeps its axes, and several are a sum (`*` and `/` of several arrays fail
# when the binding evaluates the shape, before any module is emitted).
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_latent_call_axes), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_latent_call_axes, args)
    axes = args[2:end]
    all(a -> a.T isa Type && a.T <: Tuple && isconcretetype(a.T), axes) ||
        ReactiveKernels._jax_error("operand axes `", join((a.T for a in axes), "`, `"),
            "` have no host translation", ReactiveKernels._jax_where(ctx))
    arrays = [a for a in axes if fieldcount(a.T) > 0]
    isempty(arrays) && return ReactiveKernels._PyVal("()", Tuple{}, true)
    length(arrays) == 1 && return only(arrays)
    ReactiveKernels._jax_function_call(ctx, Base.Broadcast.broadcast_shape, arrays)
end

# A model value read at an index holds numbers: the binding checks the data
# it reads (`_ppl_cell_number_entries`); its axes are the read's.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_number_entries), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing &&
        return ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_number_entries, args)
    last(args)
end

# Entries of a cell latent's argument that read sampled per-index arrays are
# computed by the functions, per cell, and joined in packed order: that has
# no JAX translation yet (an argument of data and scalar parameters has).
_jax_cell_entries_unsupported(ctx) = ReactiveKernels._jax_error(
    "a dotted cell latent whose argument reads a sampled array at the index ",
    "(`b[i] .~ Normal.(a[i], 1)` with `a[i]` a cell latent, `Normal.(m[rows[i]], 1)` ",
    "with `m` sampled) has no JAX translation yet; arguments computed from data alone, ",
    "beside scalar parameters, translate", ReactiveKernels._jax_where(ctx))

# One index's entries of an argument, broadcast to its dimensions, in
# column-major order (NumPy broadcasts trailing dimensions, Julia leading
# ones, so the value takes trailing singleton dimensions first).
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_latent_entries), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing && _jax_cell_entries_unsupported(ctx)
    x, dims = args
    N = _jax_cell_dims_rank(ctx, dims.T, "a cell latent argument")
    shape = N == 0 ? "()" : dims.code
    if ReactiveKernels._jax_is_array(x.T) && !ReactiveKernels._jax_ragged(x.T)
        E = eltype(x.T)
        k = N - ndims(x.T)
        k >= 0 || ReactiveKernels._jax_error("a cell latent argument of rank ", ndims(x.T),
            " in a ", N, "-dimensional value", ReactiveKernels._jax_where(ctx))
        v = ReactiveKernels._jax_bind!(ctx, :argument, x).code
        code = "np.broadcast_to(np.reshape(np.asarray(" * v * "), np.shape(" * v * ")" *
            (k == 0 ? "" : " + (1,) * " * string(k)) * "), " * shape * ").ravel(order=\"F\")"
    elseif x.T isa Type && x.T <: Number
        E = x.T
        code = "np.full(int(np.prod(" * shape * ", dtype=np.int64)), " * x.code * ")"
    else
        ReactiveKernels._jax_error("a cell latent argument of type `", x.T,
            "` has no host translation", ReactiveKernels._jax_where(ctx))
    end
    ReactiveKernels._PyVal(code, Vector{E}, true)
end

# Every index's entries, in plate order, in one vector.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_latent_flatten), args::Vector{ReactiveKernels._PyVal})
    ctx.host === nothing && _jax_cell_entries_unsupported(ctx)
    cells = only(args)
    C = ReactiveKernels._jax_eltype(cells.T)
    E = C isa Type && C <: AbstractArray && eltype(C) <: Number ? eltype(C) : Float64
    dtype = ReactiveKernels._host_dtype(E)
    code = "np.concatenate([np.zeros(0, dtype=" * dtype * ")] + [np.ravel(np.asarray(c, dtype=" *
        dtype * ")) for c in " * cells.code * "])"
    ReactiveKernels._jax_bind!(ctx, :entries, ReactiveKernels._PyVal(code, Vector{E}, true))
end

# A cell's value of its latent from its block. A padded block (the table's
# row) is a vector or a number at each index; an array of higher rank per
# index has no JAX translation yet.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_ppl_cell_latent_block), args::Vector{ReactiveKernels._PyVal})
    block, dims = args
    D = dims.T
    ctx.host === nothing && !isempty(block.extent) && D isa Type && D <: Tuple &&
        fieldcount(D) >= 2 && ReactiveKernels._jax_error("a dotted cell latent holding a ",
            "rank-", fieldcount(D), " array at each index (`M[i] .~ Normal.(A[i], 1)` with ",
            "matrices) has no JAX translation yet; a vector or a number per index translates",
            ReactiveKernels._jax_where(ctx))
    ReactiveKernels._jax_traceable_or_lowered(ctx, _ppl_cell_latent_block, args)
end
