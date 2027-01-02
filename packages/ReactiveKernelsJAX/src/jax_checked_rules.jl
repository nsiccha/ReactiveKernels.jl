# Custom derivative rules that run runtime checks, in a module whose functions
# run through `checkify` (`_jax_checkified`).
#
# `checkify` adds no checks to a custom derivative rule: a `checkify.check` in
# one is an error where the rule is traced, and where a call is differentiated
# even a failed check of the function itself is forgotten, because the rule
# passes on the error from before the call. So such a function and its rule
# return their first failed check beside their value, and the call fails that
# check, outside the rule. Nothing is evaluated twice, and a derivative whose
# own check fails is reported as well.

# Shared by `_rk_first_failure_rejects` (`_JAX_IN_BAND`) and the rules below.
const _JAX_FIRST_FAILURE = """
def _rk_first_failure(error):
    # The code of the first failed check: the lowest failing one, as
    # Error.get_exception reads it. The largest int32 where none failed.
    none = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    first = none
    for effect, failed in error._pred.items():
        first = jnp.minimum(first, jnp.where(failed, error._code[effect], none))
    return first


def _rk_failure_kinds(error):
    # Each check's code and its exception, without the run-time values.
    return [(code, jax.tree_util.tree_unflatten(tree, [None] * tree.num_leaves))
            for code, tree in error._metadata.items()]
"""

const _JAX_RULE_CHECKS = """
def _rk_with_failure(checks, f, *args):
    # f's value and its first failed check: 0 where none failed, else twice
    # the check's position in `checks` (from 1; the list gains the checks it
    # lacks), plus 1 for a numerical failure (_rk_reject).
    error, value = checkify.checkify(f)(*args)
    first = _rk_first_failure(error)
    failure = jnp.zeros((), dtype=jnp.int32)
    for code, e in _rk_failure_kinds(error):
        check = (e.fmt_string, _rk_is_rejection(e))
        if check not in checks:
            checks.append(check)
        failure = jnp.where(first == code, 2 * checks.index(check) + 2 + check[1], failure)
    return value, failure


def _rk_fail(checks, name, value, failure):
    # Fails the failed check of a rule's call, outside the rule. One that only
    # the derivative runs is not in `checks` yet: its rule is named instead.
    position, unknown = failure // 2, "a runtime check in the derivative of " + name + " failed"
    for i, (message, rejects) in enumerate(checks, 1):
        checkify.check(_rk_all_cells(position != i), message,
                       **({"_rk_rejection": ()} if rejects else {}))
    known = position <= len(checks)
    checkify.check(_rk_all_cells(known | (failure % 2 == 1)), unknown)
    checkify.check(_rk_all_cells(known | (failure % 2 == 0)), unknown, _rk_rejection=())
    return value
"""

const _JAX_CHECKED_JVP = """
@jax.custom_batching.custom_vmap
def _rk_per_lane(failure, args):
    return failure


@_rk_per_lane.def_vmap
def _rk_per_lane_batch(axis_size, in_batched, failure, args):
    # A function and its derivative rule must map alike, but one may check
    # only shared operands, or nothing, where the other checks each lane, and
    # _rk_all_cells reduces a plate's cells in the function alone. So a
    # failure has a lane for each of the call's arguments.
    if not in_batched[0]:
        failure = jnp.broadcast_to(failure, (axis_size, *failure.shape))
    return _rk_per_lane(failure, args), True


class _RKCheckedJVP:
    # jax.custom_jvp for a function that runs runtime checks, itself or in its
    # rule. checkify adds no checks to a custom rule and forgets the
    # function's own where a call is differentiated, so both return their
    # first failed check beside the value, and the call fails it.
    def __init__(self, f):
        self.f = f

    def defjvp(self, jvp, symbolic_zeros=False):
        self.jvp, self.symbolic_zeros = jvp, symbolic_zeros

    def __call__(self, *args):
        checks = []

        @jax.custom_jvp
        def call(*xs):
            value, failure = _rk_with_failure(checks, self.f, *xs)
            return value, _rk_per_lane(failure, jax.lax.stop_gradient(xs))

        def call_jvp(primals, tangents):
            (value, tangent), failure = _rk_with_failure(checks, self.jvp, primals, tangents)
            failure = _rk_per_lane(failure, jax.lax.stop_gradient(primals))
            return (value, failure), (tangent, jnp.zeros(failure.shape, dtype=jax.dtypes.float0))
        call.defjvp(call_jvp, symbolic_zeros=self.symbolic_zeros)
        return _rk_fail(checks, self.f.__name__, *call(*args))
"""

# The same for a module whose checks report in their order (`jax_check_order.py`). JAX traces a rule
# apart from its caller, so a rule that captured the caller's flag would leak it under `jit`.
const _JAX_ORDERED_JVP = """
class _RKOrderedJVP:
    # jax.custom_jvp for a function that runs runtime checks, itself or in its
    # rule. The flag that says whether all preceding checks passed is an
    # argument and a result of the call, so that the rule captures no tracer.
    def __init__(self, f):
        self.f = f

    def defjvp(self, jvp, symbolic_zeros=False):
        self.jvp, self.symbolic_zeros = jvp, symbolic_zeros

    def __call__(self, *args):
        @jax.custom_jvp
        def call(prior, *xs):
            value, passed = _rk_run_checks(self.f, prior, xs, {})
            return value, _rk_all_passed(jnp.asarray(passed))

        def call_jvp(primals, tangents):
            (value, tangent), passed = _rk_run_checks(
                self.jvp, primals[0], (primals[1:], tangents[1:]), {})
            passed = _rk_all_passed(jnp.asarray(passed))
            return (value, passed), (tangent, jnp.zeros(passed.shape, dtype=jax.dtypes.float0))
        call.defjvp(call_jvp, symbolic_zeros=self.symbolic_zeros)
        value, passed = call(jnp.asarray(_rk_passed()), *args)
        _rk_record(passed)
        return value
"""

const _JAX_ORDERED_RULE = """
def _rk_ordered_derivative_rule(primal, forward, stages, differentiable, layouts, out_layout,
                                back_layouts, args):
    # The call of a _RKDerivativeRule whose branches run runtime checks, as
    # _RKOrderedJVP makes a custom_jvp's. The flag travels beside the last
    # argument, and in the residuals of a reverse branch.
    def ordered_primal(*xs):
        *xs, (active, prior) = xs
        return _rk_run_checks(primal, prior, (*xs, active), {})

    def ordered_forward(*xs):
        *xs, (active, prior) = xs
        (value, tangent), passed = _rk_run_checks(forward, prior, (*xs, active), {})
        passed = jnp.asarray(passed)
        return (value, passed), (tangent, _rk_hijax.Zero(jax.typeof(passed).to_tangent_aval()))

    def ordered_stage(stage, back):
        def ordered(*xs):
            *xs, (active, prior) = xs
            (value, *residuals), passed = _rk_run_checks(stage, prior, (*xs, active), {})
            return ((value, passed), *residuals, passed)

        def ordered_back(*xs):
            *residuals, passed, (covector, _), (active, _) = xs
            return _rk_run_checks(back, passed, (*residuals, covector, active), {})[0]
        return ordered, ordered_back

    args = (*args[:-1], (args[-1], jnp.asarray(_rk_passed())))
    rule = _RKDerivativeRule(
        ordered_primal, forward and ordered_forward,
        stages and tuple(branches and ordered_stage(*branches) for branches in stages),
        differentiable, layouts, (out_layout, None), back_layouts, args)
    value, passed = rule(*args)
    _rk_record(_rk_all_passed(passed))
    return value
"""

# How a reverse branch reports its failed check besides the NaN cotangents.
# In a `runtime_checks = :checkify` module the caller's checkify around the
# gradient receives it.
const _JAX_REVERSE_CARRIES = """
            checkify.check_error(error)
"""
const _JAX_REVERSE_DIAGNOSES = """
            # Only the checked gradient has a second checkify pass to
            # receive the error. Keep ordinary gradients effect-free.
            if _RK_DIAGNOSING.get():
                checkify.check_error(error)
"""
_jax_checked_rule(report::AbstractString) = """
def _rk_checked_derivative_rule(primal, forward, stages, differentiable, layouts, out_layout,
                                back_layouts, args):
    # The call of a _RKDerivativeRule whose branches run runtime checks, as
    # _RKCheckedJVP makes a custom_jvp's. A failed check of a reverse branch
    # has no value to fail: its cotangents are NaN.
    checks = []

    def checked_primal(*xs):
        return _rk_with_failure(checks, primal, *xs)

    def checked_forward(*xs):
        (value, tangent), failure = _rk_with_failure(checks, forward, *xs)
        return (value, failure), (tangent, _rk_hijax.Zero(jax.typeof(failure).to_tangent_aval()))

    def checked_stage(stage, back):
        def checked(*xs):
            (value, *residuals), failure = _rk_with_failure(checks, stage, *xs)
            return ((value, failure), *residuals)

        def checked_back(*xs):
            *residuals, (covector, _), active = xs
            error, cotangents = checkify.checkify(back)(*residuals, covector, active)
$report            failed = error.has_error()
            return jax.tree.map(
                lambda c: jnp.where(failed, jnp.nan, c)
                if jnp.issubdtype(jnp.result_type(c), jnp.inexact) else c, cotangents)
        return checked, checked_back

    rule = _RKDerivativeRule(
        checked_primal, forward and checked_forward,
        stages and tuple(branches and checked_stage(*branches) for branches in stages),
        differentiable, layouts, (out_layout, None), back_layouts, args)
    return _rk_fail(checks, primal.__name__, *rule(*args))
"""

# `plain`, a module-level helper defining a custom derivative rule, whose text
# is `checked` in a checkified module where the rule runs a runtime check.
function _jax_rule_helper!(mod, plain::AbstractString, checked::AbstractString)
    mod.helper_names[(:checked_rule, String(plain))] = String(checked)
    plain
end
# The same for the function `definition` (its `def` line and body) that is a
# `jax.custom_jvp`, or a helper whose text decorates one itself.
function _jax_custom_jvp!(mod, definition::AbstractString)
    plain = startswith(definition, "def ") ? "@jax.custom_jvp\n" * definition : definition
    _jax_rule_helper!(mod, plain, replace(plain, "@jax.custom_jvp\n" => "@_RKCheckedJVP\n"))
end
# Reserved in every module: a rule's own name makes its helpers' names.
const _JAX_CHECKED_RULE_NAMES = ("_rk_first_failure", "_rk_failure_kinds", "_rk_with_failure",
    "_rk_fail", "_rk_per_lane", "_rk_per_lane_batch", "_RKCheckedJVP", "_RKOrderedJVP",
    "_rk_checked_derivative_rule", "_rk_ordered_derivative_rule")

const _PY_DEFINITION = r"^(?:def |class )?([A-Za-z_]\w*)(?:\(|:| = )"m
const _PY_RULE_DEFINITION = r"^([A-Za-z_]\w*)\.defjvp\("m
const _PY_NAME = r"[A-Za-z_]\w*"

# For each module-level helper, whether a call of what it defines runs a
# runtime check: in its own code, in a helper it names, or in the rule of a
# `custom_jvp` function. The counts of emitted checks (`_JAX_EFFECTS`) cannot
# say: a helper emitted earlier for another caller is not counted again.
function _jax_checking_helpers(helpers)
    defining = Dict{SubString{String},Vector{Int}}()
    for (i, text) in enumerate(helpers), pattern in (_PY_DEFINITION, _PY_RULE_DEFINITION)
        for m in eachmatch(pattern, text)
            push!(get!(Vector{Int}, defining, m[1]), i)
        end
    end
    readers = [Int[] for _ in helpers]
    checking = falses(length(helpers))
    pending = Int[]
    reach!(i) = checking[i] || (checking[i] = true; push!(pending, i))
    for (i, text) in enumerate(helpers)
        for name in unique(m.match for m in eachmatch(_PY_NAME, text))
            name in _JAX_CHECKING_NAMES && reach!(i)
            for j in get(defining, name, ())
                j == i || push!(readers[j], i)
            end
        end
        # A `custom_jvp` function runs its rule's checks too.
        for m in eachmatch(_PY_RULE_DEFINITION, text), j in defining[m[1]]
            j == i || push!(readers[i], j)
        end
    end
    while !isempty(pending)
        _each(reach!, readers[pop!(pending)])
    end
    checking
end
# `_rk_selected_masked_cut` wraps only the cuts of rules that run checks.
const _JAX_CHECKING_NAMES = ("_rk_check", "_rk_reject", "_rk_selected_masked_cut")

# Where the checks report in their order: gives each rule that runs one its other text, and returns the
# definitions this text uses and their place, before the first use.
function _jax_order_rules!(mod, checking)
    rules = [i for (i, text) in enumerate(mod.helpers)
             if checking[i] && haskey(mod.helper_names, (:checked_rule, text))]
    for i in rules
        mod.helpers[i] = replace(mod.helper_names[(:checked_rule, mod.helpers[i])],
            "@_RKCheckedJVP\n" => "@_RKOrderedJVP\n",
            "_rk_checked_derivative_rule(" => "_rk_ordered_derivative_rule(")
    end
    uses(name) = any(i -> occursin(name, mod.helpers[i]), rules)
    needed = String[]
    uses("@_RKOrderedJVP\n") && push!(needed, rstrip(_JAX_ORDERED_JVP))
    uses("_rk_ordered_derivative_rule(") && push!(needed, rstrip(_JAX_ORDERED_RULE))
    isempty(rules) ? 1 : first(rules), needed
end

# A module whose only checks are those of `first`, `last` and a computed row
# (`_jax_end_access_report!`) reaches one only while JAX traces an array without
# entries. A JAX without our fork therefore imports it and runs its functions as
# they are, without `checkify`, which that JAX differentiates wrongly after a
# check. A check that is reached asks for the fork, in an arm that is not taken
# too: JAX traces both arms, and nothing else could report it. With the fork
# the module is the one that refuses other JAX on import (`_JAX_CHECKIFY_NEEDED`).
const _JAX_WITHOUT_FORK = """
$_JAX_CHECKIFY_GUARD
    # A JAX release's checkify differentiates a custom_vjp wrongly or not at
    # all after a check, and has no has_error. This module reaches a check only
    # for an array without entries, so its functions run without checkify here.
    def _rk_check(valid: ArrayLike, message: str) -> None:
        raise ImportError(
            message + ": to trace this access, the module needs a JAX whose checkify has "
            "Error.has_error and differentiates custom_jvp and custom_vjp after a check: "
            "pip install '$_JAX_FORK'")

    def _rk_unchecked(f, /, *args, **kwargs):
        return f(*args, **kwargs)
"""
const _JAX_WITHOUT_FORK_CHAINS = """
def _rk_checked_chains(gradient, positions):
    return False, None, jax.vmap(gradient)(positions)
"""
const _JAX_WITHOUT_FORK_STATUS_CHAINS = """
def _rk_status_chains(density, positions):
    return jax.vmap(jax.value_and_grad(density))(positions)
"""
# A kernel of a method is emitted with this set to a list. A method has checks of its own beside its
# kernels', so it keeps the refusal. And its next kernel may size an array by an integer that this one
# reads from the shape of an array: such a result stays the number it is while JAX traces, of its
# Julia type, and the list says for each result whether it is one.
const _JAX_METHOD_KERNEL_KEY = :reactivekernels_jax_method_kernel
_jax_method_kernel() = get(task_local_storage(), _JAX_METHOD_KERNEL_KEY, nothing)::Union{Nothing,Vector{Bool}}
_jax_known_result(v::_PyVal) = v.static && v.T isa Type && v.T <: Integer && v.T !== Bool && _jax_method_kernel() !== nothing
function _jax_note_known_results!(values::Vector{_PyVal})
    known = _jax_method_kernel()
    known === nothing || append!(empty!(known), (_jax_known_result(v) for v in values))
    nothing
end
function _jax_without_fork!(mod, bodies)
    _jax_checks_ends(mod) && _jax_method_kernel() === nothing || return nothing
    # No other text may call a check, wherever it came from.
    calls = r"(?<!def )\b_rk_(?:check|reject)\(|\bcheckify\.(?:debug_)?check\("
    own = rstrip.((_JAX_CHECK_CHECKIFIED, _JAX_EMPTY_ACCESS, _JAX_EMPTY_REDUCTION))
    any(text -> !(text in own) && occursin(calls, text), Iterators.flatten((mod.helpers, bodies))) && return nothing
    has(name) = haskey(mod.helper_names, (:helper, name))
    runs(name) = any(h -> occursin("def " * name * "(", h), mod.helpers)
    text = rstrip(_JAX_WITHOUT_FORK)
    for name in ("_rk_rejecting", "_rk_raising", "_rk_in_band", "_rk_carrying", "_rk_carrying_rejecting")
        runs(name) && (text *= "\n    " * name * " = _rk_unchecked")
    end
    for (name, plain) in (("_rk_checked_gradient", _JAX_UNCHECKED_GRADIENT), ("_rk_checked_chains", _JAX_WITHOUT_FORK_CHAINS),
                          ("_rk_status_chains", _JAX_WITHOUT_FORK_STATUS_CHAINS))
        runs(name) && (text *= "\n\n" * replace(rstrip(plain), r"^(?=.)"m => "    "))
    end
    if has("_rk_checkify_needed")
        filter!(!=(rstrip(_JAX_CHECKIFY_NEEDED)), mod.helpers)
    else
        map!(h -> chopprefix(h, _JAX_CHECKIFY_NEEDED * "\n\n"), mod.helpers, mod.helpers)
    end
    push!(mod.helpers, text)
    nothing
end

# The helpers of a module whose functions run through `checkify`: its checks
# are checkify's, and a custom derivative rule that runs one reports it
# through its value.
function _jax_checkify_helpers!(mod, bodies)
    replace!(mod.helpers, rstrip(_JAX_CHECK) => rstrip(_JAX_CHECK_CHECKIFIED))
    any(k -> k isa Tuple && first(k) === :checked_rule, keys(mod.helper_names)) || return _jax_without_fork!(mod, bodies)
    checking = _jax_checking_helpers(mod.helpers)
    rules = [i for (i, text) in enumerate(mod.helpers)
             if checking[i] && haskey(mod.helper_names, (:checked_rule, text))]
    isempty(rules) && return _jax_without_fork!(mod, bodies)
    for i in rules
        mod.helpers[i] = mod.helper_names[(:checked_rule, mod.helpers[i])]
    end
    # The decorator runs as the module loads, so it comes before its uses.
    needed = [_JAX_RULE_CHECKS]
    any(i -> occursin("@_RKCheckedJVP\n", mod.helpers[i]), rules) && push!(needed, _JAX_CHECKED_JVP)
    any(i -> occursin("_rk_checked_derivative_rule(", mod.helpers[i]), rules) &&
        push!(needed, _jax_checked_rule(_jax_runtime_checks() === :checkify ?
            _JAX_REVERSE_CARRIES : _JAX_REVERSE_DIAGNOSES))
    splice!(mod.helpers, first(rules):first(rules)-1, rstrip.(needed))
    _jax_module_helper!(mod, "_rk_first_failure", _JAX_FIRST_FAILURE)
    nothing
end
