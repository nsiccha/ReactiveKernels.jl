# A scalar call inside a mapped conditional would otherwise receive its
# operands broadcast over the condition's axes by lax.cond's batching rule.
# Reduce demand only along axes on which every operand is shared. The
# original conditional still selects which cells consume the result.
# The barrier keeps the any-row reduction separate from elementwise
# derivatives that consume the same mask.
const _JAX_SCALAR_DEMAND = raw"""
@jax.custom_batching.custom_vmap
def _rk_scalar_demand(active, *parameters):
    return active

@_rk_scalar_demand.def_vmap
def _rk_scalar_demand_batch(size, batched, active, *parameters):
    if batched[0] and not any(batched[1:]):
        return _rk_scalar_demand(jnp.any(jax.lax.optimization_barrier(active), axis=0), *parameters), False
    return active, batched[0]
"""

# A guarded scalar's tangent is shared by the cells while its coefficients are
# selected per cell, so reverse mode sums the cells' products. Broadcasting
# the tangent to the cells behind a barrier makes that sum read one stored
# product; otherwise the GPU compiler can put the cells' other elementwise
# derivatives inside the summing kernel, which runs them slower.
const _JAX_CELL_TANGENT = raw"""
def _rk_cell_tangent(selected, tangent):
    return jax.lax.optimization_barrier(jnp.where(selected, tangent, jnp.zeros_like(tangent)))
"""

# `masked`: the cut of a masked scalar rule (`_jax_scalar_rule_masked`), which
# takes the activity its checks hold for last: the demand for the value, each
# cell's selection for its derivatives.
function _jax_selected_cut_source(masked::Bool)
    name = masked ? "_rk_selected_masked_cut" : "_rk_selected_cut"
    value = masked ? "cut(*args, demand)" : "cut(*args)"
    column = masked ? "jax.jacfwd(lambda *a: cut(*a, active), argnums=i)(*args)" :
                      "jax.jacfwd(cut, argnums=i)(*args)"
    """
# A cut returns a tuple of scalar outputs. Select each coefficient before
# its cell multiplies a tangent or a cotangent, including at a singularity.
def $name(cut):
    @jax.custom_jvp
    def selected(active, demand, *args):
        values = _rk_if_nonempty(demand, lambda: $value)
        return tuple(jnp.where(active, v, jnp.zeros_like(v)) for v in values)

    def selected_jvp(primals, tangents):
        active, demand, *args = primals
        values = selected(*primals)
        # Differentiate the actual cut locally for higher derivatives. A
        # shared pullback would fold a zero from an independent inactive call
        # into an active call with a nonfinite derivative.
        columns = []
        for i, tangent in enumerate(tangents[2:]):
            if (isinstance(tangent, jax.custom_derivatives.SymbolicZero) or
                    not jnp.issubdtype(jnp.result_type(args[i]), jnp.inexact)):
                continue
            column = _rk_if_nonempty(active, lambda: $column)
            columns.append((column, tangent))

        def product(k, value):
            if not jnp.issubdtype(value.dtype, jnp.inexact):
                return jnp.zeros(value.shape, dtype=jax.dtypes.float0)
            terms = [column[k] * tangent for column, tangent in columns]
            if not terms:
                return jnp.zeros_like(value)
            return sum(terms[1:], terms[0]).astype(value.dtype)

        dots = tuple(product(k, value) for k, value in enumerate(values))
        return values, dots

    selected.defjvp(selected_jvp, symbolic_zeros=True)
    return selected
"""
end
const _JAX_SELECTED_CUT = _jax_selected_cut_source(false)

# The right-hand side bound to the Python local `name` by its one statement in
# `scope`, or `nothing` (an argument, a function, one name of a tuple).
function _jax_scope_definition(scope::_JaxScope, name)
    prefix = "    "^scope.indent * string(name) * " = "
    found = findall(startswith(prefix), scope.lines)
    length(found) == 1 ? scope.lines[only(found)][nextind(prefix, lastindex(prefix)):end] : nothing
end

# `code`, which `scope` may read, as an expression the enclosing plate `cell`
# can read before its branches, or `nothing`. The cell's scalar inputs it
# depends on are added to `reads`. A name an arm binds is replaced by its
# definition, so a guard `scale > 0` on an arm's copy `scale = 1.0 * s` of an
# input is read as `1.0 * s > 0`. `guard`: a guard may also read any other
# value the cell has computed by then, since nothing differentiates it.
#
# Recognize only the common Julia/Python scalar expression grammar emitted
# for arithmetic and comparisons. An index or a helper call must stay at its
# original program point. Both operands and guards are evaluated before the
# original guards, so both must be total on the original cell inputs.
function _jax_cell_scalar!(reads, code::AbstractString, scope, cell, guard::Bool, dtype)
    ex = _jax_py_expr(code)
    definitions = Dict{Symbol,String}()
    ex === nothing && return nothing
    _jax_cell_scalar!(reads, definitions, ex, scope, cell, guard, dtype) || return nothing
    for (name, definition) in definitions
        atom = occursin(r"^[\w.]+$", definition) ? definition : "(" * definition * ")"
        code = replace(code, Regex("(?<![\\w.])" * string(name) * "(?!\\w)") => atom)
    end
    code
end
function _jax_cell_scalar!(reads, definitions, ex, scope, cell, guard, dtype)
    ex isa Real && return true
    if ex isa Symbol
        (ex in (:True, :False) || haskey(definitions, ex)) && return true
        if ex in cell.scalar_parameters
            push!(reads, ex)
            return true
        end
        definition = _jax_scope_definition(scope, ex)
        while definition === nothing && scope !== cell
            scope = scope.parent
            definition = _jax_scope_definition(scope, ex)
        end
        inner = Set{Symbol}()
        resolved = definition === nothing ? nothing :
            _jax_cell_scalar!(inner, definition, scope, cell, guard, dtype)
        if resolved !== nothing
            union!(reads, inner)
            # A name the cell itself binds is read as it is.
            scope === cell || (definitions[ex] = resolved)
            return true
        end
        guard && scope === cell && string(ex) in cell.used || return false
        push!(reads, ex)
        return true
    end
    ex isa Expr || return false
    ex in (:(jnp.inf), :(jnp.nan), :(np.inf), :(np.nan)) && return true
    ex.head === :call || return false
    op = first(ex.args)
    allowed = op in (:<, :<=, :>, :>=, :(==), :(!=), :&, :|,
                     :(jnp.logical_and), :(jnp.logical_or), :(jnp.logical_not),
                     :(jnp.isfinite), :(jnp.isinf), :(jnp.isnan))
    if !allowed
        terms = ex.args[2:end]
        # These terms are read before the original guard. Admit affine
        # expressions with finite slopes, never a potentially singular
        # division or a product whose Jacobian depends on another operand.
        literal(x) = x isa Real && isfinite(dtype(x))
        (op in (:+, :-) || op === :* && length(terms) == 2 && any(literal, terms) ||
         op === :/ && length(terms) == 2 && literal(last(terms)) &&
         !iszero(dtype(last(terms))) && isfinite(inv(dtype(last(terms))))) || return false
    end
    all(arg -> _jax_cell_scalar!(reads, definitions, arg, scope, cell, guard, dtype), ex.args[2:end])
end

function _jax_selected_cut!(ctx, cut; masked::Bool = false)
    get!(ctx.mod.helper_names, (:selected_cut, cut)) do
        name = _jax_private_identifier(ctx.mod.used, Symbol(cut, "_selected"))
        helper = masked ?
            _jax_helper!(ctx, "_rk_selected_masked_cut",
                         _jax_custom_jvp!(ctx.mod, rstrip(_jax_selected_cut_source(true)))) :
            _jax_helper!(ctx, "_rk_selected_cut", _JAX_SELECTED_CUT)
        push!(ctx.mod.helpers, name * " = " * helper * "(" * cut * ")")
        name
    end
end

function _jax_guarded_scalar(ctx, owner, args, value, N, cuts; masked::Bool = false)
    ctx.scope.conditional_arm && value.T isa Type && value.T <: Real || return nothing
    cell = ctx.scope
    while cell.conditional_arm
        isempty(cell.carried) || return nothing
        cell = cell.parent
    end
    cell.scalar_parameters === nothing && return nothing

    operands = Set{Symbol}()
    codes = String[]
    for arg in args
        dtype = arg.T === Float32 ? Float32 : _jax_float_type()
        code = _jax_cell_scalar!(operands, arg.code, ctx.scope, cell, false, dtype)
        code === nothing && return nothing
        push!(codes, code)
    end
    isempty(operands) && return nothing
    guards = String[]
    controls = Set{Symbol}()
    readable = true
    for (scope, guard) in _JAX_GUARDS
        _jax_scope_within(scope, cell) || continue
        code = _jax_cell_scalar!(controls, guard, scope, cell, true, _jax_float_type())
        readable &= code !== nothing
        code === nothing || code in guards || push!(guards, code)
    end
    # The same call, already computed for every cell that reaches this one: its
    # guards are among the guards here, also where another guard here reads
    # what only an arm computes.
    call = owner * "(" * join(codes, ", ") * ")"
    for shared in cell.shared_scalars
        shared.call == call && issubset(shared.guards, guards) &&
            _jax_scope_definition(cell, shared.name) !== nothing &&
            return _PyVal(shared.name, value.T)
    end
    readable && !isempty(guards) || return nothing
    issubset(controls, operands) && return nothing
    demand = _jax_helper!(ctx, "_rk_scalar_demand", _JAX_SCALAR_DEMAND)
    active = foldl((a, b) -> "jnp.logical_and(" * a * ", " * b * ")", guards)
    refs = join(("jax.lax.stop_gradient(" * string(n) * ")" for n in sort!(collect(operands))), ", ")
    guarded = get!(ctx.mod.helper_names, (:guarded_scalar, owner)) do
        f = _jax_private_identifier(ctx.mod.used, Symbol(owner, "_guarded"))
        # A masked rule's checks hold where no cell demands its value.
        primal = _jax_if_nonempty(ctx, "demand", "lambda: " * owner * (masked ? "(*args, demand)" : "(*args)"))
        push!(ctx.mod.helpers, _jax_custom_jvp!(ctx.mod, "def " * f *
              "(selected, demand, *args):\n    value = " * primal *
              "\n    return jnp.where(selected, value, jnp.zeros_like(value))"))
        _jax_scalar_jvp!(ctx, f, N, cuts, ctx.mod.helper_names[(:scalar_cuts, owner)];
                         guarded = true, masked)
        f
    end
    name = _jax_fresh(ctx, :shared_value)
    selected = _jax_fresh(ctx, :selected_cell)
    prefix = "    "^cell.indent
    push!(cell.lines, prefix * selected * " = " * active,
          prefix * name * " = " * guarded * "(" * selected * ", " *
          demand * "(" * selected * ", " * refs * "), " * join(codes, ", ") * ")")
    push!(cell.shared_scalars, (; call, guards, name))
    scope = ctx.scope
    while scope !== cell
        scope = scope.parent
        push!(scope.used, name, selected)
    end
    _PyVal(name, value.T)
end
