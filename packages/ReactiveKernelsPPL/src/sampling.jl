"""
    sampling_logdensity(rhs, value)

The constrained-value log density of a sampling RHS. Extend this function on
caller-owned types. A density includes its normalization and support checks;
it must be pure and support ordinary backend AD. Model-sized iteration belongs
in a visible submodel fragment or an authored plate/scan, not an opaque density.
No random generation is performed by this interface.
"""
function sampling_logdensity(rhs, value)
    throw(ArgumentError("sampling RHS $(typeof(rhs)) has no sampling_logdensity method"))
end

"""
    sampling_distribution_graph(constructor, arguments::Tuple)

Return a function-shaped `KernelSpec`, a Julia expression constructing an owned
RK distribution object, or `nothing` when this constructor/arity has no graph
mapping. A density `KernelSpec` receives the sampled value first, then the
constructor's positional and keyword arguments. Its complete explicit call
boundary composes directly, including keyword ports in declaration order;
omitted/default or splatted arguments retain the numerical RHS path.
`constructor` is the resolved Julia binding; `arguments` contains authored expressions, not
evaluated parameter values (keyword syntax is an `Expr(:parameters, ...)`).
An object expression can be composed with `.logpdf(value)` or with the object's
CDF/log-tail endpoints. This structural hook does not choose parameter
geometry or evaluate a statistical constructor.

The Distributions extension supplies mappings for supported base families.
Caller-owned types may extend this hook with their own graphs, including a
locally constructed spec reconstructed by calling the same structural hook;
ordinary numerical RHS values retain [`sampling_logdensity`](@ref).
"""
sampling_distribution_graph(constructor, arguments::Tuple) = nothing

"""
    LogDensity(f, args...)

Convenience sampling RHS whose density is `f(value, args...)`. Observed use
requires no geometry or random generator. Parameter use also needs a
[`sampling_geometry`](@ref) method, as for any other external RHS.
When `f` names a module-visible function-shaped `KernelSpec` (including an
extracted object endpoint), lowering emits its direct call, so the numerical
graph composes inside the density's observation plate. Ordinary Julia
callables retain the numerical callback path.
"""
struct LogDensity{F,A,K}
    f::F
    args::A
    kwargs::K
    @inline LogDensity(f::F, args::A, kwargs::K, ::Val{:packed}) where {F,A,K} = new{F,A,K}(f, args, kwargs)
end
@inline LogDensity(f, args...; kwargs...) =
    LogDensity(f, args, isempty(kwargs) ? NamedTuple() : (; kwargs...), Val(:packed))
@inline sampling_logdensity(d::LogDensity{F,A,@NamedTuple{}}, value) where {F,A} =
    d.f(value, d.args...)
@inline sampling_logdensity(d::LogDensity, value) = d.f(value, d.args...; d.kwargs...)
# RK's own law as a value (`d = Normal(mu, s); y ~ d`, `_law_value_definitions`):
# the density of its `logpdf` endpoint.
sampling_logdensity(d::KernelObjectValue, value) = d.logpdf(value)

# A reference-coded categorical over one observation's K−1 non-reference
# logits (class 1 the zero reference), observed from a plate cell:
# `y[i] ~ CategoricalLogit(E[i, :])`. It is RK's `categorical_logit_ref`
# law, the observed logit minus `logaddexp(0, logsumexp(logits))`; a class
# beyond the slice is outside the support. Its source is recorded so a JAX
# module translates it; the logits are Float64, as the response's are.
@traceable _ppl_categorical_logit_logdensity(value::Integer,
        nonreference::AbstractVector) =
    1 <= value && value <= length(nonreference) + 1 ?
        _ppl_categorical_logit_ref_logpdf(nonreference, value) : -Inf

# The reference-coded log-softmax of class `value` (in `1:length + 1`) over
# its K−1 non-reference logits: the observed logit minus
# `m + log(exp(-m) + Σ exp(x - m))` with `m` the largest logit and 0, as the
# positional emitter's cell computes it, with the class loop kept at run
# time. Two passes over the slice and no temporary, so a cell over a row view
# allocates nothing in either direction; the shift cancels from the value
# and the derivative. Its source is recorded so a JAX module translates it.
@traceable function _ppl_categorical_logit_ref_logpdf(nonreference::AbstractVector,
        value::Integer)
    m = 0.0
    for j in eachindex(nonreference)
        m = max(m, nonreference[j])
    end
    total = exp(-m)
    for j in eachindex(nonreference)
        total += exp(nonreference[j] - m)
    end
    observed = value == 1 ? 0.0 : nonreference[value - 1]
    return observed - (m + log(total))
end

# A categorical probability vector computed in a plate cell is an ordinary
# sampling RHS. Keep its matrix product or gather in the RK graph; only the
# scalar observation lookup belongs in this density. The vector is checked
# where it is computed (`_ppl_categorical_probabilities`), so one check
# serves every observation that shares it.
function _ppl_categorical_probabilities(probabilities::AbstractVector)
    return DistributionKernelSources._checked_categorical_probabilities(probabilities)
end
function _ppl_categorical_logdensity(value::Integer, probabilities::AbstractVector)
    # An unsupported category has zero probability; log(0) keeps the
    # element type of an in-support result.
    1 <= value <= length(probabilities) ||
        return log(zero(eltype(probabilities)))
    return log(probabilities[value])
end

# A dense matrix column used only as a categorical law need not escape as
# a copied vector. Validate its view once and retain its column index; the
# density reads the observed entry from that same matrix. Other array
# implementations retain their ordinary getindex result and its semantics.
@inline function _ppl_categorical_column(P::Matrix{<:Real}, j::Integer)
    @inline DistributionKernelSources._checked_categorical_probabilities(view(P, :, j))
    return j
end
_ppl_categorical_column(P, j) = _ppl_categorical_probabilities(P[:, j])
function _ppl_categorical_logdensity(value::Integer, P::Matrix{<:Real}, j::Integer)
    1 <= value <= size(P, 1) || return log(zero(eltype(P)))
    return log(P[value, j])
end
_ppl_categorical_logdensity(value::Integer, P, probabilities::AbstractVector) =
    _ppl_categorical_logdensity(value, probabilities)

# A categorical vector written as a matrix times a column, `A * B[:, j]` (a
# mixture of the categorical columns of `A` with the weights in column `j` of
# `B`, as in topic models), is scored one observed entry at a time,
# `log(dot(A[y, :], B[:, j]))`, without forming the vector: O(size(A, 2)) per
# observation instead of O(length(A)) per vector. The observation reads `A`
# and `B` in place as shared values; its plate value is only the column `j`,
# returned by `_ppl_categorical_column` once the vector is checked. That check
# uses the column sums and sign of `A` (`_ppl_categorical_columns`), which
# read `A` only: a plate invariant.
_ppl_nonnegative(a) = a >= zero(a)
@traceable _ppl_categorical_columns(A::AbstractMatrix) =
    (sum(A; dims=1), all(_ppl_nonnegative, A))
_ppl_categorical_columns(A) = nothing
# The check `_ppl_categorical_probabilities(A * B[:, j])` makes, and `j`.
function _ppl_categorical_column(columns::Tuple, A::AbstractMatrix,
        B::AbstractVecOrMat, j::Integer)
    Base.require_one_based_indexing(A, B)
    # The errors `A * B[:, j]` raises, in its order.
    checkbounds(B, :, j)
    size(A, 2) == size(B, 1) || throw(DimensionMismatch(
        "matrix A has dimensions $(size(A)), vector B[:, j] has length $(size(B, 1))"))
    sums, nonnegative = columns
    total = zero(promote_type(eltype(sums), eltype(B)))
    for k in axes(B, 1)
        nonnegative &= B[k, j] >= zero(B[k, j])
        total += sums[k] * B[k, j]
    end
    # A nonnegative mixture of nonnegative columns is nonnegative, and its
    # sum is the weighted sum of the column sums. Otherwise (a negative entry
    # or a sum off one) only the vector itself decides.
    nonnegative && isapprox(total, one(total)) ||
        _ppl_categorical_probabilities(A * B[:, j])
    return j
end
# Other operands keep the computed vector.
function _ppl_categorical_column(columns, A, B, j)
    _ppl_categorical_probabilities(A * B[:, j])
    return j
end
function _ppl_categorical_logdensity(value::Integer, A::AbstractMatrix,
        B::AbstractVecOrMat, j::Integer)
    total = zero(promote_type(eltype(A), eltype(B)))
    1 <= value <= size(A, 1) || return log(total)
    for k in axes(A, 2)
        total += A[value, k] * B[k, j]
    end
    return log(total)
end
_ppl_categorical_logdensity(value::Integer, A, B, j) =
    _ppl_categorical_logdensity(value, A * B[:, j])

"""
    ParameterGeometry(shape, unconstrained; support, constrain, unconstrain,
                      logjac, coordinate_names=nothing)

Caller-owned parameter geometry. `shape` is the constrained shape (empty for a
scalar); `unconstrained` is the packed dimension, independently of that shape.
They may contain data-only Julia expressions, evaluated when binding data,
never by evaluating sampled values. `support` describes the support; the density
and inverse must enforce it. Endpoints are ordinary pure Julia callables:
`constrain(u, shape, args...)`, `unconstrain(value, shape, args...)` and
`logjac(u, shape, args...)`. The first returns the constrained value, the second
a packed vector, and the third the log absolute Jacobian. Host and kernel
execution call these same endpoints. `coordinate_names`, when supplied, has
one Symbol per packed coordinate. Draw generation uses [`sampling_draw`](@ref).

Endpoints may also be function-shaped `@kernel` graphs. The descriptor prepares
their host callables once; generated transforms compose the graph when every
argument is explicitly supplied (including keywords). Thus supported row
operations retain their locality and actual coordinate dependencies. Calls with
omitted defaults or splatted arguments retain the prepared numerical path, as
do ordinary Julia callbacks. A local transform does not factorize its density.
"""
struct ParameterGeometry{S,N,P,C,U,J,L}
    shape::S
    unconstrained::N
    support::P
    constrain::C
    unconstrain::U
    logjac::J
    coordinate_names::L
end

# Keep the authored graph for composition and prepare its host callable once,
# when the structural descriptor is built, never in a transform evaluation.
struct _SamplingGraphEndpoint{F}
    graph::KernelSpec
    prepared::F
end
# Specialized and inlined as the endpoint wrappers (`_sampling_constrain`).
@inline (endpoint::_SamplingGraphEndpoint)(args::Vararg{Any,N}; kwargs...) where {N} =
    @inline endpoint.prepared(args...; kwargs...)
_sampling_endpoint(f) = f
_sampling_endpoint(f::KernelSpec) = _SamplingGraphEndpoint(f, prepare(f))

function ParameterGeometry(shape, unconstrained; support, constrain, unconstrain,
        logjac, coordinate_names=nothing)
    return ParameterGeometry(Tuple(shape), unconstrained, support,
        _sampling_endpoint(constrain), _sampling_endpoint(unconstrain),
        _sampling_endpoint(logjac), coordinate_names)
end

"""
    sampling_geometry(constructor, argument_expressions::Tuple, declared_shape::Tuple)

Return `ParameterGeometry` for parameter use of an external RHS. This is a
structural method: its arguments are the authored Julia expressions, not active
parameter values. It must not evaluate the constructor or statistical arguments.
Observed and generated-only uses of the RHS do not call this method.
"""
function sampling_geometry(constructor, args, shape)
    throw(ArgumentError("sampling RHS $constructor needs sampling_geometry for parameter use"))
end

"""
    sampling_fragment(binding) -> RKPPLSubmodel or nothing

Public structural expansion adapter for an external sampling RHS binding.
Return an `RKPPLSubmodel(name, argument_names, body_ast, defining_module)` whose
ordinary sampling/definition/plate/scan statements express the external model.
The body need not originate in `@rkppl`. Return a stable fragment, without
executing the model or mutating a StructuralPlan. Scope, nesting, conditioning
and loop handling are shared with authored RKPPL submodels.
"""
sampling_fragment(binding) = nothing

# Builtin spellings select existing optimized lowerings. Everything else
# follows ordinary module resolution and the open protocol, not an allow-list.
function _external_rhs(rhs)
    if _is_ref_call(rhs) && Meta.isexpr(rhs.args[2], :call)
        inner = rhs.args[2]
        (inner.args[1] === :Categorical || _mv_head(inner) !== nothing) && return false
    end
    rhs isa Union{Symbol,GlobalRef} && return true
    rhs isa Expr || return false
    rhs.head === :. && length(rhs.args) == 2 && rhs.args[2] isa QuoteNode && return true
    head = rhs.head === :call ? first(rhs.args) :
        _is_dotted_call(rhs) ? first(rhs.args) : nothing
    head === nothing && return false
    head isa Symbol || return true
    return !_builtin_rhs_head(head)
end

# The built-in sampling spellings: families and wrappers. The removed fused
# GLM heads stay listed so their statements reach the refusal that names the
# per-observation statement (`_refuse_fused_glm_statement`).
_builtin_rhs_head(head::Symbol) =
    head in union(keys(_PARAM_FAMILIES), _REMOVED_GLM_HEADS,
        (:BernoulliLogit, :PoissonLog, :BinomialLogit,
         :NegativeBinomial2Log, :GammaLog, :BetaLogit,
         :HalfNormal, :HalfCauchy, :Flat, :flat, :positive, :truncated, :restricted,
         :weighted, :censored, :interval_censored, :Ordered, :Dirichlet,
         :LKJCholesky, :MixtureModel, :ICAR,
         :Gaussian, :Bernoulli, :Poisson, :Binomial, :NegativeBinomial,
         :NegativeBinomial2, :Gamma, :Beta, :BetaBinomial2, :BetaKappa,
         :CircularVonMises, :Categorical, :CategoricalLogit, :OrderedLogistic, :Ordinal,
         :Multinomial, :MvNormal, :MvNormalCholesky, :MvTDist,
         :MvTDistCholesky, :VonMises,
         :InverseGaussian, :HurdlePoisson, :ZeroInflatedPoisson,
         :ZeroInflatedBinomial))
_builtin_rhs_head(head) = false

function _external_parameter(name, rhs, shape, mod, names; observed=false,
        broadcast=false)
    bare = rhs isa Union{Symbol,GlobalRef} ||
        (Meta.isexpr(rhs, :., 2) && rhs.args[2] isa QuoteNode)
    resolved = bare ? (rhs isa Symbol && rhs in names ? rhs :
        _resolve_call_head(rhs, mod, names, "sampling RHS $name")) :
        _resolve_module_calls(rhs, mod, names, "sampling RHS $name")
    call = _is_dotted_call(resolved) ?
        Expr(:call, resolved.args[1], resolved.args[2].args...) : resolved
    # `~` scores one RHS value. Broadcasting the constructor does not turn
    # that statement into `.~`: an array of laws remains an array of laws.
    if observed && !broadcast && _is_dotted_call(resolved)
        return (rhs=resolved, geometry=nothing, broadcast=false,
            constructor_broadcast=false)
    end
    (bare || call isa Expr && call.head === :call) || _sfail("sampling RHS $name needs a callable or RHS value")
    arguments = bare ? Any[] : call.args[2:end]
    geometry = if observed
        nothing
    else
        head = bare ? call : call.args[1]
        _is_constructor_head(head) || _sfail("external RHS $name needs a module-visible constructor")
        g = sampling_geometry(_call_head_value(head), Tuple(deepcopy(arguments)), Tuple(shape))
        g isa ParameterGeometry || _sfail("sampling_geometry for $name must return ParameterGeometry")
        Tuple(shape) == g.shape || _sfail("sampling geometry for $name has shape $(g.shape), " *
            "but its declaration has shape $(Tuple(shape)); declare its constrained dimensions")
        g
    end
    return (rhs=call, geometry=geometry, broadcast=broadcast,
        constructor_broadcast=_is_dotted_call(rhs))
end

function _validate_external_parameter(plan, p; observation=false)
    p.support_override === nothing || _fail(p.label, "external RHS supplies its own support")
    g = p.args.geometry
    (observation || p.name in plan.conditioned || g isa ParameterGeometry) ||
        _fail(p.label, "external parameter needs ParameterGeometry")
    known = union(_all_names(plan), Set(keys(plan.columns)))
    values = (p.args.rhs, get(p.args, :observation, p.name))
    for ref in union((_value_symbols(value) for value in values)...)
        (ref in known || !isbound(plan)) || _fail(p.label, "external RHS references unknown name $ref")
    end
    return nothing
end

function _bound_data_value(plan, ex, name, what)
    expressions = Dict(a.name=>a.expr for a in _definitions(plan))
    active = Set{Symbol}()
    function lookup(n)
        _holds_bound_value(plan, plan.columns, n) && return _bound_value(plan, plan.columns, n)
        (haskey(expressions, n) && n ∉ active) || _fail(name,
            "$what must depend only on bound data; unavailable $n")
        push!(active, n)
        v = _memoized_data(plan, n) do
            expr = _bound_extent_indices(n, expressions[n], plan)
            _eval_value_expr(_resolve_extent_levels(expr), lookup, name)
        end
        delete!(active, n)
        return v
    end
    return try
        _eval_value_expr(_resolve_extent_levels(ex), lookup, name)
    catch e
        e isa ContractValidationError && rethrow()
        _fail(name, "$what failed in Julia: " * sprint(showerror, e))
    end
end

function _sampling_extent(plan, ex, name; what = "sampling geometry dimension")
    ex isa Int && ex >= 0 && return ex
    (_is_axis_dim(ex) || _is_levels_dim(ex) || _levels_count(ex) !== nothing) &&
        return _array_dim_size(plan, name, name, ex)
    value = _bound_data_value(plan, ex, name, what)
    value isa Integer && !(value isa Bool) && value >= 0 || _fail(name,
        "$what must be a nonnegative integer, got $(repr(value))")
    return try
        Int(value)
    catch e
        _fail(name, "$what does not fit an Int: " * sprint(showerror, e))
    end
end

function _external_array_lhs(lhs, rhs, data, names)
    _external_rhs(rhs) && Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol &&
        !_symbol_in(lhs.args[1], data) || return nothing
    target = lhs.args[1]
    dims = Any[]
    for axis in lhs.args[2:end]
        if Meta.isexpr(axis, :call, 3) && first(axis.args) === :(:) && axis.args[2] === 1
            push!(dims, axis.args[3])
        else
            push!(dims, _array_axis(target, axis, data, names))
        end
    end
    return target, dims
end

function _external_layout_entry(plan, p, offset, dims)
    g = p.args.geometry
    n = _sampling_extent(plan, g.unconstrained, p.name)
    labels = g.coordinate_names === nothing ?
        (isempty(dims) && n == 1 ? [p.name] : [Symbol(p.name, ".", i) for i in 1:n]) :
        Symbol[Symbol(p.name, ".", label) for label in g.coordinate_names]
    length(labels) == n || _fail(p.label, "sampling coordinate names must match packed dimension $n")
    return LayoutEntry(:external, nothing, p.name, labels, offset, n, :external,
        NaN, NaN, dims, LayoutEntry[], p.args)
end

_external_call(args) = Meta.isexpr(args.rhs, :call)
_external_authored_arguments(args) = _external_call(args) ? args.rhs.args[2:end] : Any[]
_external_arguments(args) = filter(a->!Meta.isexpr(a, :parameters), _external_authored_arguments(args))
_external_keywords(args) = Any[k for a in _external_authored_arguments(args)
    if Meta.isexpr(a, :parameters) for k in a.args]
# Lowering marker: a mixture keyword explicitly indexed by its enclosing
# plate. It is removed into argument metadata before emitting numerical code.
_ppl_keyword_row(value) = value
_external_constructor(args) = _external_call(args) ? args.rhs.args[1] : args.rhs
_sampling_rhs_broadcast(rhs::Union{AbstractArray,Tuple,Ref}) = rhs
_sampling_rhs_broadcast(rhs) = Ref(rhs)
# The packed coordinates an endpoint receives, a fresh owned vector. A composed
# graph endpoint and a plate read `unconstrained[a:b]`, whose rows the cell and
# partition analyses follow.
_external_u(e) = :(unconstrained[$(_entry_range(e))])
# A host callback's coordinates, opaque to those analyses. A range the program
# reads from data copies through `collect(view(...))`: when it is empty at run
# time, Enzyme's ReverseWithPrimal returns a wrong primal (never a wrong
# gradient) for `unconstrained[2:last]` and `copy(view(...))` passed to such a
# call, so a sampler would report a wrong density (Enzyme snag
# `enzyme-autodiff-e13097c4`). A literal range keeps `getindex`.
_external_host_u(e) = e.positions === nothing ? _external_u(e) :
    Expr(:call, GlobalRef(Base, :collect), _entry_view(e))
_external_geometry_name(e) = Symbol(:_ppl_geometry_, e.name)
# The authored argument expressions, rebuilt as source that evaluates to them.
# That source reaches every object holding the program, the layout and the plan
# among them, so it holds no module: `deepcopy` refuses one, and so does a cell
# definition's validation. A module is read through its own binding instead,
# which a module made with default names has. A resolved binding is rebuilt by
# a call, because a quoted `GlobalRef` prints as `$(QuoteNode(...))`, which does
# not parse back into the source that printed it.
_sampling_ast_literal(x) = x
_sampling_ast_literal(x::Symbol) = QuoteNode(x)
_sampling_ast_literal(m::Module) =
    isdefined(m, nameof(m)) && getglobal(m, nameof(m)) === m ? GlobalRef(m, nameof(m)) : m
_sampling_ast_literal(x::Expr) = Expr(:call, GlobalRef(Core, :Expr), QuoteNode(x.head),
    (_sampling_ast_literal(a) for a in x.args)...)
_sampling_ast_literal(x::QuoteNode) = Expr(:call, GlobalRef(Core, :QuoteNode), _sampling_ast_literal(x.value))
_sampling_ast_literal(x::GlobalRef) = Expr(:call, GlobalRef(Core, :GlobalRef),
    _sampling_ast_literal(x.mod), QuoteNode(x.name))
function _external_geometry_expr(e)
    # Reconstruct the same structural descriptor through the public method.
    # Quoted authored expressions are constants, never active model values.
    # This also keeps kernel_expr printable/replayable with closure endpoints.
    return Expr(:call, GlobalRef(@__MODULE__, :sampling_geometry),
        _external_constructor(e.sampling), Expr(:tuple, (_sampling_ast_literal(a) for a in _external_authored_arguments(e.sampling))...),
        Expr(:tuple, (_sampling_ast_literal(d) for d in e.sampling.geometry.shape)...))
end
# The shape the program passes the endpoints: the axes it reads from data
# (`_layout_reads`), else this binding's literal axes.
_external_shape(e) = Expr(:tuple, something(e.axes, e.dims)...)
function _external_edge(e, edge)
    endpoint = edge === :_sampling_constrain ? :constrain : :logjac
    graph = _sampling_graph_call(e.sampling.geometry, endpoint,
        _external_geometry_expr(e),
        Any[_external_u(e), _external_shape(e), _external_arguments(e.sampling)...],
        _external_keywords(e.sampling))
    graph === nothing || return graph
    return _external_endpoint_call(GlobalRef(@__MODULE__, edge),
        Any[_external_geometry_name(e), _external_host_u(e), _external_shape(e),
            _external_arguments(e.sampling)...], _external_keywords(e.sampling))
end

# A source-level constructor for the same graph held by ParameterGeometry.
# Its arguments are the structural sampling_geometry arguments, not sampled
# values. The positional view also allows explicitly supplied keyword ports
# to be composed in the graph's declared order.
function _sampling_graph_endpoint(constructor, arguments::Tuple, shape::Tuple, edge::Symbol)
    geometry = sampling_geometry(constructor, arguments, shape)
    return extract(getproperty(geometry, edge).graph)
end

# Decode only the literal syntax emitted by _sampling_ast_literal. Do not
# evaluate arbitrary expressions or look up model-local values here.
_sampling_read_literal(x::Union{Number,AbstractString,Char,Nothing,Module}, mod) = x
_sampling_read_literal(x::QuoteNode, mod) = x.value
_sampling_read_literal(x::Union{Symbol,GlobalRef}, mod) =
    ReactiveKernels._kernel_resolve_binding(mod, x)
function _sampling_read_literal(x::Expr, mod)
    x.head === :tuple && return Tuple(_sampling_read_literal(a, mod) for a in x.args)
    x.head === :. && return ReactiveKernels._kernel_resolve_binding(mod, x)
    x.head === :curly && return _eval_type_application(x,
        a -> _sampling_read_literal(a, mod))
    f = x.head === :call ? ReactiveKernels._kernel_resolve_binding(mod, first(x.args)) : nothing
    # Julia prints a quoted generated symbol as Symbol("##name#..."). Decode
    # that literal constructor too, so the printed source reconstructs it.
    if f in (Core.Expr, Core.QuoteNode, Core.GlobalRef, Core.Symbol)
        return f((_sampling_read_literal(a, mod) for a in x.args[2:end])...)
    end
    throw(ArgumentError("expected literal sampling graph constructor syntax, got $x"))
end
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(_sampling_graph_endpoint), arguments, mod::Module)
    length(arguments) == 4 || return nothing
    return _sampling_graph_endpoint((_sampling_read_literal(a, mod) for a in arguments)...)
end

function _sampling_graph_arguments(spec, arguments, keywords)
    any(a -> Meta.isexpr(a, :...), arguments) && return nothing
    ordered = Any[arguments...]
    signature = spec.call_signature
    if signature isa ReactiveKernels._KernelCallSignature
        positional, named = typeof(signature).parameters[1:2]
        # Ordinary callbacks and graph calls with omitted/default or splatted
        # arguments retain their prepared host semantics. Full boundaries
        # compose, including keyword ports independent of call-site order.
        length(positional) == length(arguments) || return nothing
        all(k -> Meta.isexpr(k, :kw, 2) && k.args[1] isa Symbol, keywords) || return nothing
        supplied = Dict(k.args[1] => k.args[2] for k in keywords)
        length(supplied) == length(keywords) || return nothing
        Set(keys(supplied)) == Set(named) || return nothing
        append!(ordered, (supplied[name] for name in named))
    else
        isempty(keywords) || return nothing
    end
    return ordered
end
function _sampling_graph_call(g, edge, geometry_expr, arguments, keywords)
    endpoint = getproperty(g, edge)
    endpoint isa _SamplingGraphEndpoint || return nothing
    ordered = _sampling_graph_arguments(endpoint.graph, arguments, keywords)
    ordered === nothing && return nothing
    callee = Expr(:call, GlobalRef(@__MODULE__, :_sampling_graph_endpoint),
        geometry_expr.args[2:end]..., QuoteNode(edge))
    return Expr(:call, callee, ordered...)
end

# Reconstruct a caller's density spec from static authored syntax, just as for
# geometry endpoints. No runtime constructor or active model value is evaluated.
function _sampling_distribution_endpoint(constructor, arguments::Tuple)
    return extract(sampling_distribution_graph(constructor, arguments))
end
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(_sampling_distribution_endpoint), arguments, mod::Module)
    length(arguments) == 2 || return nothing
    return _sampling_distribution_endpoint((_sampling_read_literal(a, mod) for a in arguments)...)
end
function _external_endpoint_call(head, args, keywords)
    return isempty(keywords) ? Expr(:call, head, args...) :
        Expr(:call, head, Expr(:parameters, keywords...), args...)
end
# The wrappers that call a geometry's endpoints from a program. A call Julia
# does not inline runs the callee compiled for a signature of Julia's choosing:
# its second and later trailing `args...` are widened to `Vararg{Any}` and an
# argument that is a type to `Type`. Such a call passes boxed arguments, and
# native Enzyme differentiates it at run time (`runtime_generic_augfwd`), in
# every evaluation of the program. So the wrappers take `Vararg{Any,N}`, are
# inlined, and inline the endpoint call too: an endpoint written
# `(u, shape, args...)`, or given a type such as a family, would otherwise
# meet the same widening at its own call.
@inline _sampling_constrain(g, u, shape, args::Vararg{Any,N}; kwargs...) where {N} =
    @inline g.constrain(u, shape, args...; kwargs...)
@inline _sampling_logjac(g, u, shape, args::Vararg{Any,N}; kwargs...) where {N} =
    @inline g.logjac(u, shape, args...; kwargs...)

@inline function _sampling_scalar_constrain(g, u, args::Vararg{Any,N}; kwargs...) where {N}
    value = @inline g.constrain([u], (), args...; kwargs...)
    return _sampling_scalar_check(value)
end
function _sampling_scalar_check(value)
    value isa Number || throw(ArgumentError("scalar sampling geometry must constrain to a number"))
    return value
end
@inline function _sampling_scalar_unconstrain(g, value, args::Vararg{Any,N}; kwargs...) where {N}
    u = @inline g.unconstrain(value, (), args...; kwargs...)
    u isa AbstractVector && length(u) == 1 ||
        throw(ArgumentError("scalar sampling geometry must invert to one packed coordinate"))
    return only(u)
end
@inline _sampling_scalar_logjac(g, u, args::Vararg{Any,N}; kwargs...) where {N} =
    @inline g.logjac([u], (), args...; kwargs...)

function _external_host_cells(e, edge, values, args; kwargs...)
    endpoint = getglobal(@__MODULE__, Symbol(:_sampling_scalar_, edge))
    cells = broadcast((x, a...)->endpoint(e.sampling.geometry, x, a...; kwargs...), values, args...)
    cells isa AbstractVector && length(cells) == e.size ||
        throw(ContractValidationError("[layout] external plate $(e.name) arguments have incompatible axes"))
    # An empty plate keeps the input's number type rather than `Any`.
    return isempty(cells) ? Vector{_host_eltype(values)}() : _host_real.(cells)
end
function _external_cells_expr(e, edge)
    inputs = Any[_external_u(e)]
    arguments = Any[]
    for a in _external_arguments(e.sampling)
        if a isa Number || a isa QuoteNode || a isa GlobalRef
            push!(arguments, a)
        else
            push!(inputs, a)
            push!(arguments, _dovar(length(inputs)))
        end
    end
    endpoint = GlobalRef(@__MODULE__, Symbol(:_sampling_scalar_, edge))
    keywords = _external_cell_keywords!(inputs, e.sampling)
    graph = _sampling_graph_call(e.sampling.geometry, edge, _external_geometry_expr(e),
        Any[Expr(:vect, _dovar(1)), Expr(:tuple), arguments...], keywords)
    cell = if graph === nothing
        _external_endpoint_call(endpoint,
            Any[_external_geometry_expr(e), _dovar(1), arguments...], keywords)
    elseif edge === :constrain
        value = ReactiveKernels._kernel_gensym(:_ppl_constrained)
        Expr[:($value = $graph), :($(GlobalRef(@__MODULE__, :_sampling_scalar_check))($value))]
    else
        graph
    end
    # Same retained plate body for transforms and log-Jacobians; only the
    # endpoint changes. Host broadcasting calls these identical endpoints.
    return first(_plate_sum_stmts(:unused, :unused_sum, inputs, cell)).args[2]
end

function _external_host_args(layout, e, values)
    lookup = _layout_lookup(layout, values)
    return map(x->_eval_value_expr(x, lookup, e.name), Tuple(_external_arguments(e.sampling)))
end
function _external_host_kwargs(layout, e, values)
    lookup = _layout_lookup(layout, values)
    pairs = Pair{Symbol,Any}[]
    for keyword in _external_keywords(e.sampling)
        if Meta.isexpr(keyword, :kw, 2)
            push!(pairs, keyword.args[1] => _eval_value_expr(keyword.args[2], lookup, e.name))
        elseif Meta.isexpr(keyword, :..., 1)
            append!(pairs, collect(Base.pairs(_eval_value_expr(keyword.args[1], lookup, e.name))))
        else
            _fail(e.name, "invalid Julia keyword argument $(repr(keyword))")
        end
    end
    return (; pairs...)
end
function _external_cell_keywords!(inputs, args)
    keywords = Any[]
    for (index, keyword) in enumerate(_external_keywords(args))
        value = keyword.args[end]
        push!(inputs, index in get(args, :keyword_rows, ()) ? value :
            Expr(:call, GlobalRef(Base, :Ref), value))
        push!(keywords, Expr(keyword.head, keyword.args[1:end-1]..., _dovar(length(inputs))))
    end
    return keywords
end

function _external_graph_density(args)
    constructor = _external_constructor(args)
    _is_constructor_head(constructor) || return nothing
    binding = _call_head_value(constructor)
    if binding !== LogDensity
        authored = Tuple(_external_authored_arguments(args))
        object = sampling_distribution_graph(binding, authored)
        if object isa KernelSpec
            # Check before selecting the graph path. Incomplete calls keep the
            # constructor's ordinary defaults and splat behavior.
            ordered = _sampling_graph_arguments(object,
                Any[:_value, _external_arguments(args)...], _external_keywords(args))
            ordered === nothing && return nothing
            endpoint = Expr(:call, GlobalRef(@__MODULE__, :_sampling_distribution_endpoint),
                constructor, Expr(:tuple, (_sampling_ast_literal(a) for a in authored)...))
            return (endpoint=endpoint, constructor=nothing, first_argument=1, graph=object)
        end
        isempty(_external_keywords(args)) || return nothing
        return object === nothing ? nothing :
            (endpoint=nothing, constructor=binding, first_argument=1, graph=nothing)
    end
    positional = _external_arguments(args)
    isempty(positional) && return nothing
    endpoint = first(positional)
    # A retained @plate cell broadcasts its RHS constructor when an argument
    # varies by outer cell. The graph endpoint is invariant in that broadcast
    # and `_dotify_external_cell_call` wraps it in Ref; it is still the same
    # direct graph call, now inside one whole-event observation cell.
    if Meta.isexpr(endpoint, :call, 2) &&
            endpoint.args[1] == GlobalRef(Base, :Ref)
        endpoint = endpoint.args[2]
    end
    endpoint isa GlobalRef && getglobal(endpoint.mod, endpoint.name) isa KernelSpec ||
        return nothing
    return (endpoint=endpoint, constructor=nothing, first_argument=2, graph=nothing)
end

# Direct nested-kernel calls consume graph ports. Preserve literal and computed
# arguments as visible assignments before that call, including inside a plate.
function _external_graph_density_call(graph_density, arguments, keywords)
    if graph_density.graph !== nothing
        arguments = _sampling_graph_arguments(graph_density.graph, arguments, keywords)
        keywords = Any[]
    end
    statements = Expr[]
    ports = Any[]
    for argument in arguments
        if argument isa Symbol
            push!(ports, argument)
        else
            port = ReactiveKernels._kernel_gensym(:_ppl_density_arg)
            push!(statements, :($port = $argument))
            push!(ports, port)
        end
    end
    call = if graph_density.constructor === nothing
        _external_endpoint_call(graph_density.endpoint, ports, keywords)
    else
        object = sampling_distribution_graph(graph_density.constructor, Tuple(ports[2:end]))
        Expr(:call, Expr(:., object, QuoteNode(:logpdf)), first(ports))
    end
    push!(statements, call)
    return statements
end

# One external observation can read several authored outcome columns, such
# as eachrow(hcat(y1, y2)). The first name labels its density; every outcome
# still belongs to the observation for rebinding and absent-value checks.
function _external_observation_names(p)
    names = _sampled_lhs_names!(Set{Symbol}(),
        get(p.args, :observation, p.name))
    isempty(names) && push!(names, p.name)
    return sort!(collect(names))
end

function _external_density_statements(p; observation = p.name, present = nothing,
        node = Symbol(:_ppl_prior_, p.name), pointwise = Symbol(:_ppl_pw_prior_, p.name))
    density = GlobalRef(@__MODULE__, :sampling_logdensity)
    graph_density = _external_graph_density(p.args)
    # Only an entry-wise observation has presence; binding refuses missing
    # entries of every other one.
    present === nothing || p.args.broadcast || throw(ContractValidationError(
        "[generator] observation $(p.name) scores its array whole and has no presence lanes"))
    if !p.args.broadcast
        if graph_density !== nothing
            statements = _external_graph_density_call(graph_density,
                Any[p.name, _external_arguments(p.args)[graph_density.first_argument:end]...],
                _external_keywords(p.args))
            statements[end] = :($node::Float64 = $(statements[end]))
            return statements
        end
        return Expr[:($node::Float64 = $density($(p.args.rhs), $(p.name)))]
    end
    pre = Expr[]
    inputs = Any[observation]
    args = Any[]
    ext_args = _external_arguments(p.args)
    cov_input_idx = 0
    mu_input_idx = 0
    for (i, arg) in enumerate(ext_args)
        # Function values and literal scalars are invariant; array/value
        # operands participate in Julia broadcasting through the RK plate.
        if arg isa Number || arg isa QuoteNode || arg isa GlobalRef
            push!(args, arg)
        else
            input = p.args.constructor_broadcast ? arg :
                Expr(:call, GlobalRef(Base, :Ref), arg)
            if _is_shared_input(input) && input.args[2] isa Expr
                # Evaluate an authored shared argument before the plate.
                # Closing over its expression would skip construction and
                # its validation when the observation collection is empty.
                shared = Symbol(:_ppl_shared_rhs_, p.name, :_, i)
                push!(pre, :($shared = $(input.args[2])))
                input = Expr(:call, GlobalRef(Base, :Ref), shared)
            end
            push!(inputs, input)
            i == 2 && (mu_input_idx = length(inputs))
            i == 3 && (cov_input_idx = length(inputs))
            push!(args, _dovar(length(inputs)))
        end
    end
    # Hoist shared covariance factorization / Cholesky validation once before
    # the observation plate for dotted `MvNormal.(...)` / `MvNormalCholesky.(...)`.
    # Only pure-integer `(axes, width)` tuples from observations and means (and
    # `(axes, has_any)` from presence masks) enter preparation, keeping active
    # mean floats and bound `RowSlices` out of covariance preparation.
    mv_bcast_sum = nothing
    if p.args.constructor_broadcast && isempty(_external_keywords(p.args)) &&
            length(ext_args) == 3 && cov_input_idx > 0 &&
            (ext_args[1] == GlobalRef(@__MODULE__, :_ppl_mvnormal_logdensity) ||
             ext_args[1] == GlobalRef(@__MODULE__, :_ppl_mvnormal_cholesky_logdensity))
        is_chol = ext_args[1] == GlobalRef(@__MODULE__, :_ppl_mvnormal_cholesky_logdensity)
        obs_arg = inputs[1]
        if !(obs_arg isa Symbol)
            obs_sym = Symbol(node, :_obs)
            push!(pre, :($obs_sym = $obs_arg))
            inputs[1] = obs_sym
            obs_arg = obs_sym
        end
        shape_fn = GlobalRef(@__MODULE__, :_ppl_broadcast_shape_and_width)
        shared_shape_fn = GlobalRef(@__MODULE__, :_ppl_shared_shape_and_width)
        obs_shape_sym = Symbol(node, :_obs_shape)
        mu_shape_sym = Symbol(node, :_mu_shape)
        push!(pre, present === nothing ?
            :($obs_shape_sym = $shape_fn($obs_arg)) :
            :($obs_shape_sym = $shape_fn($obs_arg, $present)))
        mu_for_sum = if mu_input_idx > 0
            mi = inputs[mu_input_idx]
            if mi isa Symbol
                push!(pre, present === nothing ?
                    :($mu_shape_sym = $shape_fn($mi)) :
                    :($mu_shape_sym = $shape_fn($mi, $present)))
                mi
            elseif _is_shared_input(mi) || _is_mv_ref_expr(mi)
                inner_mu = mi.args[2]
                if !(inner_mu isa Symbol)
                    mu_inner_sym = Symbol(node, :_mu)
                    push!(pre, :($mu_inner_sym = $inner_mu))
                    inner_mu = mu_inner_sym
                end
                ref_mu = Expr(:call, GlobalRef(Base, :Ref), inner_mu)
                inputs[mu_input_idx] = ref_mu
                push!(pre, :($mu_shape_sym = $shared_shape_fn($inner_mu)))
                ref_mu
            else
                mu_sym = Symbol(node, :_mu)
                push!(pre, :($mu_sym = $mi))
                inputs[mu_input_idx] = mu_sym
                push!(pre, present === nothing ?
                    :($mu_shape_sym = $shape_fn($mu_sym)) :
                    :($mu_shape_sym = $shape_fn($mu_sym, $present)))
                mu_sym
            end
        else
            push!(pre, present === nothing ?
                :($mu_shape_sym = $shape_fn($(ext_args[2]))) :
                :($mu_shape_sym = $shape_fn($(ext_args[2]), $present)))
            ext_args[2]
        end
        pres_info_sym = nothing
        if present !== nothing
            pres_info_sym = Symbol(node, :_pres_info)
            pres_fn = GlobalRef(@__MODULE__, :_ppl_broadcast_present_info)
            push!(pre, :($pres_info_sym = $pres_fn($present)))
        end
        cov_in = inputs[cov_input_idx]
        prep_sym = Symbol(node, :_cov)
        if _is_shared_input(cov_in) || _is_mv_ref_expr(cov_in)
            inner_cov = cov_in.args[2]
            if !(inner_cov isa Symbol)
                raw_sym = Symbol(node, :_cov_raw)
                push!(pre, :($raw_sym = $inner_cov))
                inner_cov = raw_sym
            end
            prep_fn = GlobalRef(@__MODULE__, is_chol ?
                :_ppl_prepare_mvnormal_cholesky_shared : :_ppl_prepare_mvnormal_shared)
            push!(pre, pres_info_sym === nothing ?
                :($prep_sym = $prep_fn($obs_shape_sym, $mu_shape_sym, $inner_cov)) :
                :($prep_sym = $prep_fn($obs_shape_sym, $mu_shape_sym, $inner_cov, $pres_info_sym)))
            inputs[cov_input_idx] = Expr(:call, GlobalRef(Base, :Ref), prep_sym)
        else
            cov_arg = if cov_in isa Symbol
                cov_in
            else
                raw_sym = Symbol(node, :_cov_raw)
                push!(pre, :($raw_sym = $cov_in))
                inputs[cov_input_idx] = raw_sym
                raw_sym
            end
            prep_fn = GlobalRef(@__MODULE__, is_chol ?
                :_ppl_prepare_mvnormal_cholesky_broadcast_cov :
                :_ppl_prepare_mvnormal_broadcast_cov)
            push!(pre, pres_info_sym === nothing ?
                :($prep_sym = $prep_fn($obs_shape_sym, $mu_shape_sym, $cov_arg)) :
                :($prep_sym = $prep_fn($obs_shape_sym, $mu_shape_sym, $cov_arg, $pres_info_sym)))
            push!(inputs, Expr(:call, GlobalRef(Base, :Ref), prep_sym))
            push!(args, _dovar(length(inputs)))
            sum_fn = GlobalRef(@__MODULE__, is_chol ?
                :_ppl_mvnormal_cholesky_broadcast_sum : :_ppl_mvnormal_broadcast_sum)
            mv_bcast_sum = present === nothing ?
                :($node::Float64 = $sum_fn($obs_arg, $mu_for_sum, $cov_arg, $prep_sym)) :
                :($node::Float64 = $sum_fn($obs_arg, $mu_for_sum, $cov_arg, $prep_sym, $present))
        end
    end
    keywords = _external_cell_keywords!(inputs, p.args)
    cell = if graph_density !== nothing
        _external_graph_density_call(graph_density,
            Any[_dovar(1), args[graph_density.first_argument:end]...], keywords)
    else
        rhs = if _external_call(p.args)
            _external_endpoint_call(_external_constructor(p.args), args,
                keywords)
        elseif p.args.rhs isa GlobalRef
            p.args.rhs
        else
            push!(inputs, Expr(:call, GlobalRef(@__MODULE__, :_sampling_rhs_broadcast), p.args.rhs))
            _dovar(length(inputs))
        end
        Expr(:call, density, rhs, _dovar(1))
    end
    if present !== nothing
        # A missing entry contributes nothing, and its law is never evaluated:
        # RK's plate branch lowering runs the density only on present lanes,
        # exactly as for a response (`_mask_response_stmts`).
        push!(inputs, present)
        cell = Expr(:if, _dovar(length(inputs)),
            cell isa Expr ? cell : Expr(:block, cell...), 0.0)
    end
    stmts = _plate_sum_stmts(pointwise, node, inputs, cell)
    mv_bcast_sum === nothing || (stmts[end] = mv_bcast_sum)
    return vcat(pre, stmts)
end
