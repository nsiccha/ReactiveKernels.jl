# Summed location-scale cells. On positive scales, express the scalar cell
# in the residual (y-m), scale s and log(s). A quadratic in (y-m)/s has a
# weighted least-squares statistic for any separable scale s = sigma*w(data).
# This is a preparation-time proof; the authored plate remains the other arm.
struct _LSUnsupported <: Exception end
_ls_unknown() = throw(_LSUnsupported())
const _LSCellForm = Dict{Symbol,Float64}
_ls_isconstant(p::_LSCellForm) = _all_of(k -> k === :constant, keys(p))
_ls_monomial(p) = _LSCellForm(p => 1.0)
_ls_prune!(p) = filter!(kv -> !iszero(last(kv)), p)
function _ls_polyadd(a::_LSCellForm, b::_LSCellForm)
    # Never prove independence of an input by cancelling approximate coefficients.
    any(p -> p !== :constant && _symbol_haskey(b, p), keys(a)) && _ls_unknown()
    _ls_prune!(mergewith(+, a, b))
end
function _ls_polymul(a::_LSCellForm, b::_LSCellForm)
    # Do not cancel scale powers or chains of large and small coefficients
    # across floating-point operations. The only product of varying terms
    # needed here squares the standardized residual.
    if length(a) == 1 && haskey(a, :standardized) && length(b) == 1 && haskey(b, :standardized) &&
            (abs(a[:standardized]) == 1 || abs(b[:standardized]) == 1)
        return _LSCellForm(:square => a[:standardized] * b[:standardized])
    end
    if !_ls_isconstant(a)
        a, b = b, a
    end
    _ls_isconstant(a) || _ls_unknown()
    multiplier = _ls_number(a)
    if abs(multiplier) != 1 && !_ls_isconstant(b)
        !iszero(multiplier) && all(kv -> first(kv) === :constant ||
            (first(kv) in (:logscale, :square, :standardized) && abs(last(kv)) == 1), b) || _ls_unknown()
    end
    _ls_prune!(_LSCellForm(k => multiplier * x for (k, x) in b))
end
_ls_scalar(x) = _LSCellForm(:constant => Float64(x))
_ls_number(p::_LSCellForm) = _ls_isconstant(p) ? get(p, :constant, 0.0) : _ls_unknown()

# Local type declarations govern every assignment in their lexical scope,
# including assignments textually before the declaration. A nested let owns
# a separate scope, which its recursive interpretation collects separately.
function _ls_poly_declarations!(declarations::Dict{Symbol,Any}, ex, mod)
    ex isa Expr && !(ex.head in (:let, :function, :->, :quote, :inert)) || return
    if ex.head === :local
        for declaration in ex.args
            # A bare name declares no type (`_ls_scope` gives it its scope).
            declaration isa Symbol && continue
            Meta.isexpr(declaration, :(::), 2) && declaration.args[1] isa Symbol || _ls_unknown()
            annotation = declaration.args[2]
            T = annotation isa Type ? annotation : _rw_resolve(annotation, mod)
            T isa Type || _ls_unknown()
            name = declaration.args[1]::Symbol
            _symbol_haskey(declarations, name) && declarations[name] !== T && _ls_unknown()
            declarations[name] = T
        end
        return
    end
    for a in (ex::Expr).args
        _ls_poly_declarations!(declarations, a, mod)
    end
end

# The names a scope's `local` statements declare, outside its nested scopes.
function _ls_own_names!(own::Set{Symbol}, ex)
    ex isa Expr && !(ex.head in (:let, :function, :->, :quote, :inert)) || return own
    for a in ex.args
        name = ex.head === :local && Meta.isexpr(a, :(::), 2) ? a.args[1] : a
        ex.head === :local && name isa Symbol ? push!(own, name) : _ls_own_names!(own, a)
    end
    own
end
# The value of the body of a `let` or a function, whose own names are `own`. A
# name the body declares is a new variable: it has neither the value nor the
# declared type of a variable of that name around it, and no value (`nothing`)
# before the body assigns one.
#
# `own` is declared: this function and `_ls_poly` call each other, and there
# Julia widens an undeclared argument of a recursive call to `Set`. A loop over
# a `Set` of unknown element type is compiled against whatever `iterate` methods
# exist for a key set, so a package that adds one (DataStructures does) dropped
# both functions from the package image.
function _ls_scope(body, env::Dict{Symbol,Any}, mod, depth, types::Dict{Symbol,Any},
        declarations::Dict{Symbol,Any},
        own::Set{Symbol} = _ls_own_names!(Set{Symbol}(), body))
    for name in own
        env[name], types[name] = nothing, Any
        delete!(declarations, name)
    end
    _ls_poly(body, env, mod, depth, types, declarations)
end

# Interpret only pure, supported operations. A guard must be decidable under
# the same positive-scale assumption used at evaluation. Never enter its
# inactive arm, even while analyzing the program. Carry each expression's
# actual inferred type beside its algebra: source checks require a proven
# compatible value, and local declarations require a proven identity assignment.
# These proofs do not remove anything from the authored fallback program.
function _ls_poly(ex, env::Dict{Symbol,Any}, mod, depth, types::Dict{Symbol,Any},
        declarations::Dict{Symbol,Any})
    depth < 100 || _ls_unknown()
    sub(a) = _ls_poly(a, env, mod, depth + 1, types, declarations)
    if ex isa Symbol && haskey(env, ex)
        env[ex] === nothing && _ls_unknown()
        return (env[ex], get(types, ex, Any))
    end
    if ex isa Union{GlobalRef,Symbol,Real}
        x = ex isa Real ? ex : _rw_resolve(ex, mod)
        x isa Union{Int,Float64,Irrational} && isfinite(x) || _ls_unknown()
        return (_ls_scalar(x), typeof(x))
    end
    ex isa Expr || _ls_unknown()
    if ex.head === :(=) && first(ex.args) isa Symbol
        name = first(ex.args)
        form, T = sub(last(ex.args))
        if _symbol_haskey(declarations, name)
            isconcretetype(T) && T <: declarations[name] || _ls_unknown()
        end
        env[name], types[name] = form, T
        return (form, T)
    elseif ex.head === :local
        _ls_poly_declarations!(declarations, ex, mod)
        return (nothing, Nothing)
    elseif ex.head === :block
        _ls_poly_declarations!(declarations, ex, mod)
        value = (nothing, Nothing)
        for a in ex.args
            a isa LineNumberNode || (value = sub(a))
        end
        return value
    elseif ex.head === :let
        inner, inner_types, inner_declarations = copy(env), copy(types), copy(declarations)
        header, body = ex.args
        _ls_poly(header, inner, mod, depth + 1, inner_types, inner_declarations)
        own = _ls_own_names!(Set{Symbol}(), body)
        value = _ls_scope(body, inner, mod, depth + 1, inner_types, inner_declarations, own)
        for b in (Meta.isexpr(header, :block) ? header.args : Any[header])
            name = Meta.isexpr(b, :(=), 2) ? b.args[1] : b
            name isa Symbol && push!(own, name)
        end
        # Any other name the body assigns is the variable around the `let`.
        for name in keys(env)
            name in own || (env[name] = inner[name]; types[name] = get(inner_types, name, Any))
        end
        return value
    elseif ex.head === :if
        flag, _ = sub(ex.args[1])
        flag isa Bool || _ls_unknown()
        return sub(ex.args[flag ? 2 : 3])
    elseif ex.head === :&& || ex.head === :||
        flag, _ = sub(ex.args[1])
        flag isa Bool || _ls_unknown()
        return flag == (ex.head === :||) ? (flag, Bool) : sub(ex.args[2])
    elseif ex.head === :return
        return sub(only(ex.args))
    end
    Meta.isexpr(ex, :call) || _ls_unknown()
    head = first(ex.args)
    f = head isa QuoteNode ? head.value : _rw_resolve(head, mod)
    if f === _input_check
        length(ex.args) >= 3 && ex.args[2] isa QuoteNode || _ls_unknown()
        check = ex.args[2].value
        _authored_check(check) || _ls_unknown()
        required = _plate_check_signature(check)
        actuals = ex.args[3:end]
        length(required) == length(actuals) || _ls_unknown()
        # Only already evaluated bindings/literals: the proof must not erase
        # evaluation of an unused computed argument before the endpoint body.
        for (a, D) in zip(actuals, required)
            T = a isa Symbol ? get(types, a, Any) : a isa Number ? typeof(a) : Any
            isconcretetype(T) && T <: D || _ls_unknown()
        end
        return (nothing, Nothing)
    end
    arguments = _runtime_collect(sub(a) for a in ex.args[2:end])
    isempty(arguments) && _ls_unknown()
    args, argument_types = _runtime_broadcast(first, arguments), _runtime_broadcast(last, arguments)
    f === identity && length(arguments) == 1 && return only(arguments)
    result(form) = (form, _promote_op(f, argument_types...))
    if f isa _KernelSourceOp
        rec = _source_record(f.f)
        rec isa _KernelSource && _source_native(rec) === nothing &&
            isempty(_source_captures(rec)) || _ls_unknown()
        prog = _program_expression(_native_generated_function(rec.companion))
        names = _source_params(rec, length(args))
        names === nothing && _ls_unknown()
        body = _pr_tail_value(prog.args[2])
        _inline_contains_return(body) && _ls_unknown()
        return _ls_scope(body, _dict_from(Dict{Symbol,Any}, _zip(names, args)),
            _kernel_endpoint_source_module(f), depth + 1,
            _dict_from(Dict{Symbol,Any}, _zip(names, argument_types)), Dict{Symbol,Any}())
    end
    if f === (-) && length(args) == 2
        a, b = args
        a === :observation && b === :location && return result(_ls_monomial(:residual))
        a === :location && b === :observation && return result(_LSCellForm(:residual => -1.0))
    end
    # RKPPL's `1.0 * v` port adapters: a unit coefficient keeps the observation
    # or the location, as `1.0 * v === v` for every `Float64`, the only cell
    # type the law reads.
    if _identical_in(f, ((*), _native_mul)) && length(args) == 2
        a, b = args
        a == _ls_scalar(1.0) && b isa Symbol && return result(b)
        b == _ls_scalar(1.0) && a isa Symbol && return result(a)
    end
    _all_of(a -> a isa _LSCellForm, args) || _ls_unknown()
    f === (+) && return result(reduce(_ls_polyadd, args))
    if f === (-) && length(args) in (1, 2)
        neg = _ls_polymul(_ls_scalar(-1), last(args))
        return result(length(args) == 1 ? neg : _ls_polyadd(first(args), neg))
    end
    if _identical_in(f, ((*), _native_mul))
        constants = _LSCellForm[a for a in args if _ls_isconstant(a)]
        varying = _LSCellForm[a for a in args if !_ls_isconstant(a)]
        product = isempty(varying) ? _ls_scalar(1.0) : reduce(_ls_polymul, varying)
        for c in constants
            product = _ls_polymul(c, product)
        end
        return result(product)
    end
    if f === (/) && length(args) == 2 && length(args[2]) == 1
        p, x = only(args[2])
        if p === :scale && x == 1 && length(args[1]) == 1
            degree, sign = only(args[1])
            degree === :residual && abs(sign) == 1 || _ls_unknown()
            return result(_LSCellForm(:standardized => sign))
        end
        p === :constant && isfinite(inv(x)) || _ls_unknown()
        return result(_ls_polymul(_ls_scalar(inv(x)), args[1]))
    elseif f === abs2 && length(args) == 1
        return result(_ls_polymul(args[1], args[1]))
    elseif f === (^) && length(args) == 2 && _ls_number(args[2]) == 2
        return result(_ls_polymul(args[1], args[1]))
    elseif f === log && length(args) == 1
        only(args) == _ls_monomial(:scale) && return result(_ls_monomial(:logscale))
        x = _ls_number(only(args))
        x > 0 || _ls_unknown()
        return result(_ls_scalar(log(x)))
    elseif _identical_in(f, ((==), (!=), (>), (<), (>=), (<=))) && length(args) == 2
        # Only comparisons whose truth is fixed for every positive scale.
        a, b = args
        scale = _ls_monomial(:scale)
        a == scale && iszero(_ls_number(b)) && return result(f(1.0, 0.0))
        b == scale && iszero(_ls_number(a)) && return result(f(0.0, 1.0))
    end
    _ls_unknown()
end

# The cell form of a summed location-scale plate, as `(law, runtime)`, or
# `nothing`. Its authored checks must pass for the cells it reads, so the law
# needs their types: `Float64` throughout. A cell of unknown static type whose
# value has no declaration, or only abstract ones (RKPPL's undeclared ports,
# its `y::AbstractVector{Float64}` responses, and the values computed from
# them), is read as `Float64` with `runtime = true`: the binding and the guard
# then take the statistics arm only when the actual response, bound columns and
# live values make every cell a `Float64` (`_ls_runtime_cells`,
# `_ls_runtime_live`, which read native arrays only), and otherwise the
# authored rows run with their checks. A concretely declared container whose
# cells only its broadcast protocol knows keeps the static refusal.
function _ls_scale_law(parent::Plan, r::Recipe, y, m, s)
    inner = r.op.kernel
    ast = inner.ast
    length(r.inputs) == 3 && isempty(r.op.axis_checks) || return nothing
    _any_of(q -> q.effectful, inner.plan.recipes) && return nothing
    names = _vector(_pr_param_name, Any, ast.args[1].args[3:end])
    _all_of(a -> a isa Symbol, names) && length(names) == 3 || return nothing
    evidence = _plate_contract_value_types(parent)
    atomic = typeof(r.op).parameters[2]
    cell_types = Any[_plate_contract_argument_type(get(evidence, canon_id(parent.graph, v.id), Any),
        i in atomic) for (i, v) in enumerate(r.inputs)]
    runtime = false
    if !_all_of(==(Float64), cell_types)
        declared = _authored_declarations(parent.graph)
        isempty(atomic) && _all_of(eachindex(cell_types)) do i
            cell_types[i] === Float64 || cell_types[i] === Any &&
                all(d -> !isconcretetype(d.type),
                    get(declared, canon_id(parent.graph, r.inputs[i].id), ()))
        end || return nothing
        cell_types = Any[Float64 for _ in cell_types]
        runtime = true
    end
    _plate_guards_proven(inner.plan, cell_types) || return nothing
    env = Dict{Symbol,Any}(names[y] => :observation, names[m] => :location,
                           names[s] => _ls_monomial(:scale))
    body = _pr_tail_value(ast.args[2])
    _inline_contains_return(body) && return nothing
    poly = try
        first(_ls_scope(body, env, @__MODULE__, 0,
            _dict_from(Dict{Symbol,Any}, _zip(names, cell_types)), Dict{Symbol,Any}()))
    catch err
        err isa _LSUnsupported || rethrow()
        return nothing
    end
    poly isa _LSCellForm && haskey(poly, :square) && _all_of(isfinite, values(poly)) &&
        _all_of(p -> p in (:constant, :logscale, :square), keys(poly)) || return nothing
    law = (; constant = get(poly, :constant, 0.0), logscale = get(poly, :logscale, 0.0),
           square = poly[:square])
    (law, runtime)
end

# The actual values a runtime-typed law (`_ls_scale_law`) needs: a response of
# `Float64` cells, and bound columns of `Float64` values or `Int` indices, read
# as the plate guards read a container (`_plate_guard_argument_type`: native
# arrays only, never a broadcast protocol). With `Float64` live values
# (`_ls_runtime_live`) every location and scale row is then a `Float64`.
@inline _ls_runtime_cells(response, data::Tuple) =
    _plate_guard_argument_type(typeof(response)) === Float64 && _ls_runtime_columns(data)
@inline _ls_runtime_columns(::Tuple{}) = true
@inline function _ls_runtime_columns(data::Tuple)
    T = _plate_guard_argument_type(typeof(first(data)))
    (T === Float64 || T === Int) && _ls_runtime_columns(Base.tail(data))
end
@inline _ls_runtime_live(::Tuple{}) = true
@inline _ls_runtime_live(live::Tuple) =
    _plate_guard_argument_type(typeof(first(live))) === Float64 && _ls_runtime_live(Base.tail(live))

struct _LSWeightedStatistics{F}
    fit::F
    logsum::Float64
    logsize::Float64
    smallest::Float64
    largest::Float64
    # Conservative bounds for the triangular product and its squared norm.
    factor_norm::Float64
    centre::Float64
end
# `R`: the law assumed `Float64` cells (`_ls_scale_law`), so a binding whose
# values do not give them binds no usable fit.
struct _LSWeightedBind{S,W,R} end
@generated function (::_LSWeightedBind{S,W,R})(response, args...) where {S,W,R}
    missing = _ls_missing_fit(S)
    quote
        data = args
        n = response isa AbstractVector ? length(response) : 0
        if $R && !_ls_runtime_cells(response, data)
            return _LSWeightedStatistics($missing, NaN, NaN, NaN, NaN, NaN, NaN)
        end
        scales = $(_ls_column_expr(W))
        if scales === nothing || isempty(scales) || !all(_ls_positive_scale, scales)
            return _LSWeightedStatistics($missing, NaN, NaN, NaN, NaN, NaN, NaN)
        end
        fit = _ls_bind(Val($(QuoteNode(S))), response, data, scales)
        _ls_weighted_statistics(fit, scales)
    end
end
_ls_positive_scale(x) = isfinite(x) && x > 0
_ls_rss0(fit::_LSStatistics) = fit.rss0
_ls_rss0(fit::Union{_LSMixedStatistics,_LSMixedBlockStatistics}) = fit.shared.rss0
# A kept row adds `√W |a's - ȳ| ≤ √W (‖a‖₁ + 1) (m + |ȳ|)` for live values of
# magnitude at most `m` (`_LSStatistics`); its centre is bounded with the fit's.
_ls_factor_bound(fit::_LSStatistics) = norm(fit.factor)*sqrt(fit.k) +
    sqrt(sum(j -> fit.rowweight[j] * (sum(abs, view(fit.rowcoef, j, :)) + 1)^2,
             eachindex(fit.rowweight); init = 0.0))
_ls_centre_bound(hi, lo) = maximum(abs, hi; init=0.0) + maximum(abs, lo; init=0.0)
_ls_centre_bound(fit::_LSStatistics) = max(_ls_centre_bound(fit.hi, fit.lo),
    _ls_centre_bound(fit.rowhi, fit.rowlo))
_ls_centre_bound(fit::_LSMixedStatistics) = max(_ls_centre_bound(fit.hi, fit.lo), _ls_centre_bound(fit.shared))
_ls_centre_bound(fit::_LSMixedBlockStatistics) = max(_ls_centre_bound(fit.grouped), _ls_centre_bound(fit.shared))
_ls_factor_bound(fit::_LSMixedBlockStatistics) = _ls_factor_bound(fit.shared) +
    _ls_factor_bound(fit.grouped) + sqrt(fit.shared.k) * norm(fit.cross)
_ls_factor_bound(fit::_LSMixedStatistics) = _ls_factor_bound(fit.shared) +
    norm(fit.norms) + sqrt(fit.shared.k) * (
        norm(view(fit.cross, :, fit.projected)) +
        norm(fit.norms .* view(fit.cross, :, fit.folded)))
function _ls_weighted_statistics(fit, scales)
    lo, hi = extrema(scales)
    centre = _ls_centre_bound(fit)
    _LSWeightedStatistics(fit, sum(log, scales), sum(abs ∘ log, scales),
                          lo, hi, _ls_factor_bound(fit), centre)
end

_ls_magnitude(x) = Inf
_ls_magnitude(x::Float64) = abs(x)
_ls_magnitude(x::AbstractVector{Float64}) = maximum(abs, x; init=0.0)
@inline _ls_magnitude(::Tuple{}) = 0.0
@inline function _ls_magnitude(xs::Tuple)
    if _ls_long_scalars(xs)
        m = 0.0
        for i in length(xs):-1:1
            m = max(abs(xs[i]), m)
        end
        return m
    end
    max(_ls_magnitude(first(xs)), _ls_magnitude(Base.tail(xs)))
end
# The ordinary plate handles extreme scales and nonfinite inputs. Bound the
# norms before doing live arithmetic, so reverse never traverses a discarded
# overflowing product. The k bound accounts for all entries in one block.
@generated function _ls_scalar_slots(::Val{I}, xs::Tuple) where {I}
    foldr((i, tail) -> :(xs[$i] isa Float64 && $tail), I; init = true)
end
@inline @generated function _ls_product_arguments(::Val{P}, args::Tuple) where {P}
    foldr((i, tail) -> :(_ls_product_argument(args[$i]) && $tail), P; init = true)
end
# `R`: the law assumed `Float64` cells (`_ls_scale_law`), so every live value
# must be a `Float64` or a native array of them (`_ls_runtime_live`).
struct _LSScaleGuard{I,P,R}
    maxnorm::Float64
    maxrows::Float64
    square::Float64
end
# Inlined: as a call, ordinary reverse paid for the guard's active arguments on
# every evaluation (about 5 ns of a 40 ns gradient), although it returns a Bool.
@inline function (guard::_LSScaleGuard{I,P,R})(w::_LSWeightedStatistics, sigma::Float64, live::Vararg{Any,N}) where {I,P,R,N}
    w.fit.usable && sigma > 0 && _ls_scalar_slots(Val(I), live) || return false
    R && !_ls_runtime_live(live) && return false
    _ls_product_arguments(Val(P), (sigma, live...)) || return false
    w.fit.rows <= guard.maxrows || return false
    small, large = sigma*w.smallest, sigma*w.largest
    floatmin(Float64) <= small && isfinite(large) || return false
    # Reverse traverses the divisions with the coefficient as its seed.
    # Even where inv(sigma)^2 is normal, this multiplier can overflow.
    _plate_factor_usable(guard.square / sigma / sigma) || return false
    m = _ls_magnitude(live)
    radius = w.factor_norm * (m + w.centre) + sqrt(_ls_rss0(w.fit))
    isfinite(radius * w.largest) && radius < sqrt(floatmax(Float64)) &&
        radius / sigma < guard.maxnorm && _plate_factor_usable(inv(sigma)^2)
end

struct _LSWeightedTotal{S,ND}
    constant::Float64
    logscale::Float64
    square::Float64
end
# Normal log densities can be close to zero throughout the neighbourhood
# of a fit (e.g. at residual scale 0.242). Keep those calls. At this limit
# perturbing each of the four parts by eps(Float64) times its magnitude
# costs at most 4 * eps(Float64) * 2^20 = 2^-30 of the total. This limits
# amplification, not the error of the fit.
@inline _ls_weighted_retains(total, largest) =
    isfinite(total) && abs(total) >= largest * 2.0^-20

# Test the sum before either division. A square rounded to zero can stand
# for a large answer after scaling. Share the log term, whose derivative is
# finite under the entry guard. Keep the divisions in the accepted arm so
# reverse never multiplies a zero seed by a discarded overflowing quotient.
@inline function _ls_weighted_square(f, w, sigma, loc)
    n = w.fit.rows
    rss = _ls_rss(loc)
    # A proven zero at the centre is exact. The authored mean can itself
    # round away a term there, which a small sigma would magnify.
    # Inlined: as a call it takes the location, so every call would copy the
    # whole record to the stack for a check that only a zero `rss` reaches.
    exact = iszero(rss) && _ls_proven(w.fit) && iszero(@inline _ls_farthest(loc))
    exact || _plate_square_sum_usable(rss, n) || return false, rss, 0.0
    scaled = rss / sigma / sigma
    exact || _plate_square_sum_usable(scaled, n) || return false, rss, 0.0
    constant = f.constant * n
    logs = n * log(sigma)
    quadratic = f.square * scaled
    total = constant + f.logscale * (logs + w.logsum) + quadratic
    # Opposite row logs can cancel even before the shared scale enters.
    largest = max(abs(constant), abs(f.logscale) * max(abs(logs), w.logsize), abs(quadratic))
    _ls_weighted_retains(total, largest), rss, logs
end
@inline function (f::_LSWeightedTotal{S,ND})(w::_LSWeightedStatistics, sigma, response,
                                             args::Vararg{Any,N}) where {S,ND,N}
    loc = _ls_location_from_args(_LSLocationCall(S, ND, N - ND, ()), w.fit, response, args)
    usable, rss, logs = _ls_weighted_square(f, w, sigma, loc)
    usable || return NaN   # the region takes the authored cells
    f.constant * w.fit.rows + f.logscale * (logs + w.logsum) + f.square * (rss / sigma / sigma)
end

function _ls_weighted_rewrite(p, plate, total, dataonly, wanted, next_start, proof)
    length(plate.inputs) == 3 && isempty(typeof(plate.op).parameters[2]) || return nothing
    ids = [canon_id(p.graph, v.id) for v in plate.inputs]
    length(unique(ids)) == 3 && count(in(dataonly), ids) == 1 || return nothing
    y = findfirst(in(dataonly), ids)
    response = plate.inputs[y]
    for s in eachindex(ids)
        s == y && continue
        scale = _ls_location(p, plate.inputs[s], dataonly, true)
        scale === nothing && continue
        length(scale.terms) == 1 && isempty(scale.offsets) || continue
        (c, shared, mat, group) = only(scale.terms)
        mat === nothing && group === nothing && shared isa ValueId || continue
        sigma = p.graph.values[shared]
        valtype(sigma) === Float64 || continue
        m = only(setdiff(eachindex(ids), (s, y)))
        loc = _ls_location(p, plate.inputs[m], dataonly, true)
        loc === nothing && continue
        scaled = _ls_scale_law(p, plate, y, m, s)
        scaled === nothing && continue
        law, runtime = scaled
        data, live = _ls_inputs(loc)
        # A location narrower than Float64 keeps its rows (`_ls_rows_narrower`).
        # The guard would refuse its live values in every call, so this only
        # saves the fit at binding.
        _ls_rows_narrower(p, proof, plate.inputs[m],
            (p.graph.values[i] for i in Iterators.flatten((data, live)))) === true && continue
        append!(data, _ls_data_ids(c))
        unique!(data)
        kept = union(wanted, Set(data), Set(live), Set([shared]))
        drop = union(_ls_exclusive(p, ids[m], plate, kept, dataonly),
                     _ls_exclusive(p, ids[s], plate, kept, dataonly))
        earliest = findfirst(q -> q.id in drop || q === plate, p.recipes)
        start = max(earliest, next_start)
        stop = findfirst(==(total), p.recipes)
        # Begin after every input to the guard and bound fit is available.
        required = push!(Set{ValueId}(), shared, ids[y])
        union!(union!(required, live), data)
        lastinput = findlast(q -> _any_of(v -> canon_id(p.graph, v.id) in required, q.outputs), p.recipes)
        # A common scale already factors out of the authored row reduction.
        # If an exclusive producer must run before the guard, the fit would
        # pay for that location twice. Keep the factored reduction in this case.
        lastinput === nothing || (start = max(start, lastinput + 1))
        isempty(_ls_data_ids(c)) && earliest < start && continue
        start <= findfirst(==(plate), p.recipes) || continue
        selected = p.recipes[start:stop]
        # Keep all intervening definitions in their original order in both
        # arms. Escape values (e.g. coefficient tuples shared with a prior)
        # remain ordinary outputs. Other summed regions keep their own guard.
        checked = Set(canon_id(p.graph, a.id) for check in p.checks for a in check.args if a isa Value)
        _any_of(q -> _any_of(v -> canon_id(p.graph,v.id) in checked, q.outputs), selected) && continue
        _any_of(q -> q.effectful || (q !== plate && q.op isa _AuthoredPlateOp &&
            _authored_plate_sum_recipe(p, q) !== nothing), selected) && continue
        slot(l) = something(findfirst(==(_ls_read_owner(l)), live))
        scalars = Tuple(slot(l) for (_, l, matrix, index) in loc.terms if l isa ValueId &&
                        matrix === nothing && index === nothing && valtype(p.graph.values[l]) === Any)
        product_slots = unique!(Int[slot(t[2]) + 1 for t in loc.terms if _ls_has_live_product(t[1].tree)])
        _ls_has_live_product(c.tree) && pushfirst!(product_slots, 1)
        products = Tuple(product_slots)
        factor = _ls_row_factor(isempty(_ls_data_ids(c)),
            _all_of(t -> t[3] === nothing && t[4] === nothing, loc.terms))
        return (; plate, total, selected, response, sigma, law, runtime, data, live, scalars, products,
            factor, S = _ls_structure(loc, data, live), W = _ls_slots(c.tree, data))
    end
    nothing
end

# The statistics alternative of one summed plate, until a binding decides.
#
# The port-level pass leaves the authored plate, its total and their producers
# where they are, so every later pass (index runs, the data-only prefix, class
# narrowing, plate fusion, and per binding the cell caches, branch partitions
# and duplicate-row grouping) treats them as it treats a plate without
# statistics. It adds the bound fit and this marker in front of them. The
# marker reads the fit and one live value, which keeps it in the residual; it
# holds the statistics arm's own recipes, so it is no reader of anything else.
#
# Per binding, the inner-plate pass closes the marker at the plate's total
# (`_ls_pending_close!`): the recipes between them are then that binding's own
# row program. Where the statistics cost less than those rows
# (`_ls_prefers_statistics`), they become the authored arm of a region whose
# other arm is `fast`. Otherwise the marker and the unread fit are removed,
# and what remains is the plan without the rewrite.
struct _LSPendingStatistics
    # The scale guard whose Bool selects the arm; `nothing` where the fit's
    # own `usable` does.
    guard::Union{Nothing,Recipe}
    # The statistics arm: recipes that compute `output` from the fit.
    fast::Vector{Recipe}
    output::ValueId
    # What one authored row costs, as a multiple of a row of a vectorized
    # loop over bound columns (`_ls_row_factor`).
    factor::Int
    # Live values whose rearranged products must be magnitude-checked at region
    # entry (`_ls_product_argument`, bound_statistics.jl).
    guarded::Vector{Value}
    _LSPendingStatistics(guard, fast, output, factor, guarded) =
        new(_field(Union{Nothing,Recipe}, guard), _field(Vector{Recipe}, fast),
            _field(ValueId, output), _field(Int, factor), _field(Vector{Value}, guarded))
end
_LSPendingStatistics(guard, fast, output, factor) =
    _LSPendingStatistics(guard, fast, output, factor, Value[])
# A marker no binding closed computes nothing the program reads.
(::_LSPendingStatistics)(stats, rest...) = false

function _ls_weighted_recipes(g, w, id)
    output = only(w.total.outputs)
    stats = value!(g, Symbol(output.name, :_weighted_statistics), _LSWeightedStatistics{_ls_fit_type(w.S)})
    usable = value!(g, Symbol(output.name, :_weighted_usable), Bool)
    data = _vector(i -> g.values[i], Value, w.data)
    live = _vector(i -> g.values[i], Value, w.live)
    a = Recipe(id, (w.response, data...), (stats,), _LSWeightedBind{w.S,w.W,w.runtime}(), 0.0, nothing, false)
    headroom = floatmax(Float64) / 4
    # |log(s)| is at most about 745 on positive finite Float64 scales,
    # including subnormals. Budget this much log-scale contribution per row.
    guard = _LSScaleGuard{w.scalars,w.products,w.runtime}(sqrt(headroom / max(1.0, abs(w.law.square))),
        headroom / max(1.0, abs(w.law.constant), 750 * abs(w.law.logscale)), w.law.square)
    check = Recipe(id-1, (stats, w.sigma, live...), (usable,), guard, 0.0, nothing, false)
    fast = Recipe(id-2, (stats, w.sigma, w.response, data..., live...), (output,),
        _LSWeightedTotal{w.S,length(data)}(w.law...), 0.0, nothing, false)
    pending = _LSPendingStatistics(check, Recipe[fast], canon_id(g, output.id), w.factor)
    b = Recipe(id-1, (stats, w.sigma), (usable,), pending, 0.0, nothing, false)
    (a, b)
end

# The lazy location's rewrite (`_ls_plate_rewrite`) as a pending alternative:
# its statistics arm is the plate reading the fit's location, as
# `_ls_class_residual` builds it for a location with a matrix product or a
# gather. `nothing` where that arm cannot start after its inputs and before
# the plate, or the recipes between hold what a region may not.
function _ls_location_pending(p::Plan, g::Graph, r::Recipe, total::Recipe, rewrite,
                              next_start::Int, id::Int)
    (; S, response, location, position, data, live, drop, products) = rewrite
    at = findfirst(==(r), p.recipes)
    stop = findfirst(==(total), p.recipes)
    earliest = minimum((i for (i, q) in enumerate(p.recipes) if q.id in drop); init = at)
    required = push!(Set{ValueId}(), canon_id(g, response.id))
    _push_each!(_push_each!(required, live), data)
    lastinput = findlast(q -> any(v -> canon_id(g, v.id) in required, q.outputs), p.recipes)
    start = max(earliest, next_start, lastinput === nothing ? 1 : lastinput + 1)
    # An exclusive producer in front of the region would run beside the fit.
    earliest < start && return nothing
    start <= at || return nothing
    selected = p.recipes[start:stop]
    checked = Set(canon_id(g, a.id) for check in p.checks for a in check.args if a isa Value)
    any(q -> any(v -> canon_id(g, v.id) in checked, q.outputs), selected) && return nothing
    any(q -> q.effectful || (q !== r && q.op isa _AuthoredPlateOp &&
        _authored_plate_sum_recipe(p, q) !== nothing), selected) && return nothing
    stem = Symbol(location.name)
    stats = value!(g, Symbol(stem, :_least_squares), _ls_fit_type(S))
    datavalues = Value[g.values[i] for i in data]
    livevalues = Value[g.values[i] for i in live]
    loc = value!(g, Symbol(stem, :_least_squares_location),
        _ls_location_type(datavalues, livevalues))
    flag = value!(g, Symbol(stem, :_least_squares_pending), Bool)
    a = Recipe(id, (response, datavalues...), (stats,), _LSStatisticsOp{S}(), 0.0, nothing, false)
    recipes = Recipe[a]
    bounds = _ls_integer_bounds!(recipes, g, stem, S, datavalues, id-3)
    read = Recipe(id-2, (stats, response, datavalues..., livevalues..., bounds...), (loc,),
        _LSLocationCall(S, length(data), length(live), ()), 0.0, nothing, false)
    inputs = collect(Value, r.inputs)
    inputs[position] = loc
    plate = Recipe(r.id, Tuple(inputs), r.outputs, r.op, r.cost, r.cse_key, r.effectful, r.source)
    guarded = Value[livevalues[i] for i in products]
    pending = _LSPendingStatistics(nothing, Recipe[read, plate, total],
        canon_id(g, only(total.outputs).id), 1, guarded)
    b = Recipe(id-1, (stats, bounds..., first(livevalues)), (flag,), pending, 0.0, nothing, false)
    push!(recipes, b)
    (; first = first(selected), recipes)
end

# --- one binding's choice -----------------------------------------------------
#
# Measured per value-and-gradient call (ordinary Enzyme reverse, one core;
# `benchmark/near_miss/repeated_rows.jl` repeats the measurement):
#
# - The statistics arm costs about 6 ns for its guard and region, about 2.8 ns
#   per entry of a dense block's triangular factor, and for a grouped
#   coefficient beside a shared design about 1 ns per level plus 0.26 ns per
#   level and shared column.
# - An authored row costs about 0.05 ns plus 0.05 ns per term where the plate
#   is one vectorized loop over bound columns: a common scale, and every term
#   a live number times bound per-row data. Other rows cost a multiple of
#   that: the grouped loop over distinct rows, which weights each cell by its
#   row count, about 3 times (0.46 ns per row at two coefficients); a row
#   that reads a gather or a matrix product at least 6 times; a row with its
#   own scale, which takes a logarithm and a division, 50 to 60 times (7.7 to
#   9.2 ns per row; 40 is used).
#
# The costs below are those, in units of 0.05 ns. A binding runs its
# statistics when they cost less than the rows its authored arm would visit:
# the distinct rows where the duplicate-row grouping applied, else every row.
#
# A row is priced as the loop's vector blocks run it, its cheapest. A loop of
# a few dozen rows or fewer runs mostly its scalar remainder, at about 1.2 ns
# per row: there the statistics would already cost less from 12 rows (one
# coefficient) to 20 rows (three), and those bindings keep their rows. So a
# binding's statistics cost less than its rows however the loop splits them,
# and some that would pay do not run.
const _LS_REGION_COST = 120
const _LS_ENTRY_COST = 56
const _LS_LEVEL_COST = 20
const _LS_LEVEL_COLUMN_COST = 5
const _LS_GROUPED_ROW_FACTOR = 3
const _LS_INDIRECT_ROW_FACTOR = 6
const _LS_SCALED_ROW_FACTOR = 40

# The row factor a plan fixes: `common` scale or one per row, and whether
# every term reads bound `columns`.
_ls_row_factor(common::Bool, columns::Bool) =
    !common ? _LS_SCALED_ROW_FACTOR : columns ? 1 : _LS_INDIRECT_ROW_FACTOR

# Whether one block per index value costs less than the `n` gathered rows it
# replaces, for a location with a derived coefficient
# (`_ls_statistics_grouped`). A location whose coefficients are bound columns
# has run blocks from the admission minimum since before derived coefficients
# were read, and its rows can cost several times an RKPPL plate's (a kernel
# that gathers four vectors in a broadcast: 2.6 ns per row and density), so
# that minimum stays. A derived coefficient reaches the blocks only through
# this rewrite; before it the plate ran its rows, and it must not run slower.
#
# Measured on RKPPL models with one to six coefficients per index value, each
# arm forced, 30 index values, 2 to 64 rows per value, and paired against the
# plain rows (`benchmark/near_miss/repeated_rows.jl` repeats the first two):
#
# - One coefficient: with two or three rows per value the blocks cost a
#   density 12 to 22% more than the rows and a gradient up to 11% more; with
#   four the density still costs up to 6% more. From five both cost less.
# - Two coefficients: with four rows per value the density is within 4%
#   either way and the gradient costs 10% less; from five (the Rats
#   regression) both cost less, at every size measured.
# - Three coefficients: both cost less from the admission minimum of six.
# - Four to six coefficients: a block's gradient costs far more than its few
#   products suggest. It is slower than the rows at most sizes from 8 to 32
#   rows per value (by up to 65%) and faster at 64 (by 15 to 28%).
#
# Seven and more coefficients, and 33 to 63 rows per value at four and more,
# are not measured. A binding that fails this keeps its rows through the
# region's authored arm, like any other unusable fit, so the compiled program
# does not depend on it.
_ls_block_rows(k::Int) = k <= 2 ? 5 : k == 3 ? 6 : 64
_ls_blocks_pay(n::Int, k::Int, blocks::Int) = n >= _ls_block_rows(k) * blocks

_ls_fit(w::_LSWeightedStatistics) = w.fit
_ls_fit(fit::Union{_LSStatistics,_LSMixedStatistics,_LSMixedBlockStatistics}) = fit
_ls_fit(x) = nothing
# A kept row is priced as a factor row of `k + 1` entries: its coefficients
# and its weighted square.
_ls_statistics_cost(fit::_LSStatistics) =
    _LS_ENTRY_COST * (fit.blocks * (fit.k * (fit.k + 1) ÷ 2) + length(fit.rowgroups) * (fit.k + 1))
_ls_statistics_cost(fit::_LSMixedStatistics) = _ls_statistics_cost(fit.shared) +
    length(fit.norms) * (_LS_LEVEL_COST + _LS_LEVEL_COLUMN_COST * size(fit.cross, 2))
_ls_row_terms(fit::_LSStatistics) = fit.k
_ls_row_terms(fit::_LSMixedStatistics) = fit.shared.k + 1
_ls_statistics_cost(fit::_LSMixedBlockStatistics) = _ls_statistics_cost(fit.shared) +
    _ls_statistics_cost(fit.grouped) + _LS_LEVEL_COLUMN_COST * length(fit.cross)
_ls_row_terms(fit::_LSMixedBlockStatistics) = fit.shared.k + fit.grouped.k

# Whether a binding's statistics arm costs less than its `rows` authored
# rows. A fit that can never be used (`usable = false`) never does.
function _ls_prefers_statistics(fit, rows::Int, grouped::Bool, factor::Int)
    fit.usable || return false
    grouped && (factor = max(factor, _LS_GROUPED_ROW_FACTOR))
    rows * (1 + _ls_row_terms(fit)) * factor >= _LS_REGION_COST + _ls_statistics_cost(fit)
end

# Whether the duplicate-row grouping rewrote this plate: its cell ends in the
# row-count weight (`_cell_group_kernel`).
_ls_grouped_plate(r::Recipe) = any(q -> q.op === _cell_multiplicity_weighted,
    (_plate_cell_kernel(r.op).plan::Plan).recipes)

# Rows the authored arm visits at this binding, and whether a grouped plate
# visits them: the longest bound vector of each plate between the marker and
# the total. A grouped plate reads its compacted vectors, one entry per
# distinct row.
function _ls_pending_rows(g::Graph, cold::Vector{Recipe}, known)
    rows, grouped = 0, false
    for r in cold
        r.op isa _AuthoredPlateOp || continue
        rows += _ls_plate_rows(g, r, known)
        grouped |= _ls_grouped_plate(r)
    end
    rows, grouped
end
# The rows one plate visits at this binding: its longest bound vector.
function _ls_plate_rows(g::Graph, r::Recipe, known)
    longest = 0
    for v in r.inputs
        data = get(known, canon_id(g, v.id), nothing)
        data isa AbstractVector && (longest = max(longest, length(data)))
    end
    longest
end

# A recipe between a marker and its total that a region can hold.
_ls_pending_admits(r::Recipe) = r.op isa _BoundConstant ||
    !(r.effectful || r.op isa Union{_LSRegion,_LSPendingStatistics})

# The values the statistics arm of the marker at `recipes[at]` reads that
# nothing in front of the marker provides, each to be bound again from this
# binding's data (a bound vector the grouping replaced); `nothing` where one
# of them is not bound.
function _ls_pending_unready(g::Graph, have, recipes::Vector{Recipe}, known, at::Int,
                             op::_LSPendingStatistics)
    ready = Set{ValueId}(canon_id(g, v.id) for v in have)
    for r in view(recipes, 1:at-1), v in r.outputs
        push!(ready, canon_id(g, v.id))
    end
    arm = op.guard === nothing ? op.fast : Recipe[op.guard; op.fast]
    made = _output_ids(g, arm)
    unready = ValueId[]
    for r in arm, v in r.inputs
        id = canon_id(g, v.id)
        (id in made || id in ready) && continue
        haskey(known, id) || return nothing
        push!(unready, id)
        push!(ready, id)
    end
    unready
end

# Whether the open `marker` takes the statistics whatever the duplicate-row
# grouping makes of `plate`: the plate's `total` is the total the marker waits
# for, the fit costs less than the plate's rows as written and less than its
# `groups` weighted rows, and nothing between the marker and that total makes
# the close abandon it (`_ls_pending_close!`). Such a plate is the arm that
# runs only where the fit is refused, so the grouping leaves it as written.
# Grouped, it would bind its compacted columns and its row counts beside the
# columns the statistics arm reads, and an ordinary reverse pays for each
# bound operand it is handed, whether or not the arm that reads it runs. A
# regression of 1,192 rows on two columns whose rows barely repeat
# (PosteriorDB `earnings-logearn_logheight_male`) bound nine constants with
# its unused rows grouped and binds five with them as written; its value with
# gradient took 65.3 ns against 62.5, its density 27.8 against 27.6 (median
# batches of one process taking turns).
function _ls_pending_replaces(g::Graph, have, recipes::Vector{Recipe}, pending::Vector{Recipe},
                              known, marker::Recipe, plate::Recipe, total::Recipe, groups::Int)
    _ls_pending_closes(g, marker, total) || return false
    op = marker.op::_LSPendingStatistics
    fit = _ls_fit(get(known, canon_id(g, first(marker.inputs).id), nothing))
    fit === nothing && return false
    _ls_prefers_statistics(fit, _ls_plate_rows(g, plate, known), false, op.factor) &&
        _ls_prefers_statistics(fit, groups, true, op.factor) || return false
    at = findfirst(r -> r === marker, recipes)
    stop = findfirst(r -> r === total, pending)
    (at === nothing || stop === nothing) && return false
    all(_ls_pending_admits, view(recipes, at+1:length(recipes))) &&
        all(_ls_pending_admits, view(pending, 1:stop)) || return false
    _ls_pending_unready(g, have, recipes, known, at, op) !== nothing
end

# Remove an open marker and the fit only it read: the plan without the rewrite.
function _ls_pending_abandon!(g::Graph, recipes::Vector{Recipe}, pending::Vector{Recipe},
                              want, marker::Recipe)
    at = findfirst(r -> r === marker, recipes)
    at === nothing || deleteat!(recipes, at)
    # The marker reads the bound fit, any column endpoints, any table whose rows
    # were joined (`_keep_fitted_tables`) and one live input. Keep the latter and
    # drop unread binding data.
    stale = Set{ValueId}(canon_id(g, v.id) for v in Base.front(marker.inputs))
    _cell_group_drop_unread!(g, recipes, pending, want, stale)
    :rows
end

# Whether recipe `r` produces the total the open `marker` waits for.
_ls_pending_closes(g::Graph, marker::Recipe, r::Recipe) =
    any(v -> canon_id(g, v.id) == (marker.op::_LSPendingStatistics).output, r.outputs)

# Settle the open `marker`: close it against the total just emitted (`found`),
# or abandon it. The binding's choice joins the pass's signature, since the
# two choices are different plans.
function _ls_pending_settle!(g::Graph, p::Plan, recipes::Vector{Recipe}, pending::Vector{Recipe},
                             known, signature::Vector{Any}, marker::Recipe, opened::Int,
                             rewrites, fresh, found::Bool)
    at = findfirst(r -> r === marker, recipes)
    at === nothing && (found = false)
    # The plates rewritten since the marker fix the region up to its bind-time
    # constants, as they fix the plan.
    key = (:pending_statistics, marker.id, Tuple(signature[opened+1:end]))
    choice = found ?
        _ls_pending_close!(g, p, recipes, pending, known, at::Int, rewrites, key, fresh) :
        _ls_pending_abandon!(g, recipes, pending, p.want, marker)
    push!(signature, (:pending_statistics, marker.id, choice))
    nothing
end

# Close the marker at `recipes[at]` against the total just emitted, the last
# of `recipes`. Returns `:statistics` or `:rows`, this binding's choice.
function _ls_pending_close!(g::Graph, p::Plan, recipes::Vector{Recipe}, pending::Vector{Recipe},
                            known, at::Int, rewrites, @nospecialize(key), fresh)
    marker = recipes[at]
    op = marker.op::_LSPendingStatistics
    abandon() = _ls_pending_abandon!(g, recipes, pending, p.want, marker)
    fit = _ls_fit(get(known, canon_id(g, first(marker.inputs).id), nothing))
    fit === nothing && return abandon()
    inside = recipes[at+1:end]
    constants = Recipe[r for r in inside if r.op isa _BoundConstant]
    cold = Recipe[r for r in inside if !(r.op isa _BoundConstant)]
    all(_ls_pending_admits, cold) || return abandon()
    rows, grouped = _ls_pending_rows(g, cold, known)
    _ls_prefers_statistics(fit, rows, grouped, op.factor) || return abandon()
    # Every value the statistics arm reads is ready in front of the marker: a
    # HAVE port, or the output of an earlier recipe. A bound vector the
    # grouping replaced is bound again from this binding's data.
    unready = _ls_pending_unready(g, p.have, recipes, known, at, op)
    unready === nothing && return abandon()
    restored = Recipe[Recipe(fresh(), (), (g.values[id],), _BoundConstant(known[id]),
                             0.0, nothing, false) for id in unready]
    region = rewrites === nothing ? nothing : _plate_rewrite(rewrites, key)
    if region === nothing
        region = _ls_pending_region(g, p, pending, marker, cold)
        rewrites === nothing || (region = _plate_rewrite!(rewrites, key, region))
    end
    resize!(recipes, at - 1)
    append!(recipes, restored)
    append!(recipes, constants)
    op.guard === nothing || push!(recipes, op.guard)
    push!(recipes, region)
    :statistics
end

# The two-arm region of one closed marker. `cold` is the binding's row program
# between the marker and the total, in order. The statistics arm keeps what
# something outside the region reads and replaces the rest, the plate and its
# exclusive producers, by the marker's own recipes.
function _ls_pending_region(g::Graph, p::Plan, pending::Vector{Recipe}, marker::Recipe,
                            cold::Vector{Recipe})
    op = marker.op::_LSPendingStatistics
    statistics = Value[op.guard === nothing ? first(marker.inputs) : only(op.guard.outputs)]
    made = _output_ids(g, op.fast)
    produced = _output_ids(g, cold)
    have = unique(v -> canon_id(g, v.id), Value[statistics...,
        (v for r in op.fast for v in r.inputs if !(canon_id(g, v.id) in made))...,
        (v for r in cold for v in r.inputs if !(canon_id(g, v.id) in produced))...])
    outside = _input_ids(g, pending)
    union!(outside, (canon_id(g, v.id) for v in p.want))
    union!(outside, (canon_id(g, a.id) for c in p.checks for a in c.args if a isa Value))
    push!(outside, op.output)
    want = unique(v -> canon_id(g, v.id),
                  Value[v for r in cold for v in r.outputs if canon_id(g, v.id) in outside])
    # What the statistics arm still computes of the rows: the producers of
    # every region output other than the total.
    needed = Set(canon_id(g, v.id) for v in want)
    delete!(needed, op.output)
    kept = falses(length(cold))
    for index in reverse(eachindex(cold))
        r = cold[index]
        any(v -> canon_id(g, v.id) in needed, r.outputs) || continue
        kept[index] = true
        union!(needed, _operand_ids(g, r.inputs))
    end
    hot = Recipe[cold[index] for index in eachindex(cold) if kept[index]]
    append!(hot, op.fast)
    template = Plan(g, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
    literal = _lowering_plan(_partial_subplan(template, have, want, cold))
    quick = _lowering_plan(_partial_subplan(template, have, want, hot))
    _ls_make_region(last(cold).id, quick, literal, statistics,
                    sum(r.cost for r in cold; init = 0.0), false; guarded = op.guarded)
end
