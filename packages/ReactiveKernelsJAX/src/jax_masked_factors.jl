# The factor beside a truth value, `(y .== 0) .* log.(p)`.
#
# Julia's `false * x` is a zero whatever `x` is (`_rk_bool_times`), and Julia's
# derivative of an expression written in the product is zero there too: at
# `p = 0` nothing of the infinite slope of `log` arrives. JAX multiplies the zero
# it carries back through `where` with that slope, and `0 * inf` is NaN.
#
# So the numbers the expression reads go through `_rk_read_where`: the same
# values, whose derivative is zero where the flag is false. This is what JAX
# does itself with the inputs of the arm that a mapped `lax.cond` does not take.
# A factor that is a name (`lp = log.(p)` before) is left as it is: Julia's
# derivative of that `log` is `0 * inf` too.

const _JAX_READ_WHERE_CODE = """
def _rk_read_where(flag, x):
    # x, with no derivative where flag is false: 0 * inf would be NaN there.
    return jnp.where(flag, x, jax.lax.stop_gradient(x))
"""
# `Expr(:read_where, flag, x)`, which only this file writes.
function _jax_expr(ctx::_JaxContext, ::Val{:read_where}, ex)
    flag, x = ctx.locals[ex.args[1]], _jax_expr(ctx, ex.args[2])
    E = x.T isa Type ? _jax_eltype(x.T) : nothing
    E isa Type && E <: AbstractFloat && (x.T <: Number || _host_is_numeric_array(x.T)) &&
        !x.static && !_jax_adjoint_vector(x.T) || return x
    R, S = _jax_rank(flag.T), _jax_rank(x.T)
    # Named, as a rule's domain check reads its operand again.
    read(T, v) = _jax_bind!(ctx, :read, _PyVal(_jax_helper!(ctx, "_rk_read_where", _JAX_READ_WHERE_CODE) *
        "(" * flag.code * ", " * x.code * ")", T, false, v.extent, v.limit, v.padded, x.origin, v.field_extents))
    R == 0 && return S == 0 || isempty(x.extent) && (x.origin === nothing || _jax_known_array(x)) ? read(x.T, x) : x
    S == 0 && return read(Array{x.T,R}, _PyVal("", x.T, false, flag.extent, "", flag.padded))
    R == S && x.extent == flag.extent && x.padded == flag.padded ? read(x.T, x) : x
end

# The callee and the positions of the operands of a dotted call, `f.(x, y)`,
# `x .+ y` and the lazy form a dotted store takes; `nothing` for another expression.
function _jax_dotted_operands(ex)
    ex isa Expr || return nothing
    if ex.head === :call
        callee = _broadcast_operator_callee(ex.args[1])
        callee === nothing || return callee, ex.args[2:end]
        lazy = GlobalRef(ReactiveKernels, :_native_broadcasted)
        return ex.args[1] == lazy && length(ex.args) >= 2 ? (ex.args[2], ex.args[3:end]) : nothing
    end
    ex.head === :. && Meta.isexpr(ex.args[end], :tuple) ? (ex.args[1], ex.args[2].args) : nothing
end
function _jax_with_operands(ex, operands)
    ex.head === :. && return Expr(:., ex.args[1], Expr(:tuple, operands...))
    Expr(:call, ex.args[1:end-length(operands)]..., operands...)
end
# `ex` is a call of numbers whose operands are read here: no closure, keyword or splat.
_jax_plain_call(ex) = Meta.isexpr(ex, :call) && _broadcast_operator_callee(ex.args[1]) === nothing &&
    !any(a -> Meta.isexpr(a, (:parameters, :kw, :..., :->, :do, :generator, :flatten)), ex.args[2:end])

# `ex`, the factor beside `flag`, with the numbers it reads taken where the
# flag holds; `ex` itself where no slope of it can be infinite.
function _jax_factor_where(ctx::_JaxContext, ex, flag::Symbol, dotted::Bool)
    steep = false
    walk(a) = begin
        a isa Expr || a isa Symbol && haskey(ctx.locals, a) || return a
        node = dotted ? _jax_dotted_operands(a) : _jax_plain_call(a) ? (a.args[1], a.args[2:end]) : nothing
        if node !== nothing
            callee, operands = node
            f = _jax_static_callee(ctx.source_module, callee, keys(ctx.locals))
            if !(f !== nothing && _jax_is_indexing(f)) && !any(o -> Meta.isexpr(o, (:parameters, :kw, :...)), operands)
                steep |= !(f === (+) || f === (-) || f === sum)
                return _jax_with_operands(a, Any[walk(o) for o in operands])
            end
        end
        Expr(:read_where, flag, a)
    end
    taken = walk(ex)
    steep ? taken : ex
end

# Whether `ex` may be a truth value or an array of them, before it is translated.
const _JAX_TRUTHS = (==, !=, <, <=, >, >=, ===, !==, !, &, |, xor, in, isnan, isinf, isfinite, iszero, isone,
                     iseven, isodd, isequal, isless)
function _jax_perhaps_flag(ctx::_JaxContext, ex)
    ex isa Expr || return ex isa Symbol && _jax_eltype(_jax_source_type(ctx, ex)) === Bool
    ex.head in (:comparison, :&&, :||, Symbol(".&&"), Symbol(".||")) && return true
    ex.head === :ref && return _jax_perhaps_flag(ctx, ex.args[1])
    node = _jax_dotted_operands(ex)
    callee, operands = node !== nothing ? node : ex.head === :call ? (ex.args[1], ex.args[2:end]) : return false
    f = _jax_static_callee(ctx.source_module, callee, keys(ctx.locals))
    # Two flags multiply to one: `(y .== 0) .* (y .< 5)`.
    f === (*) ? all(o -> _jax_perhaps_flag(ctx, o), operands) : any(g -> g === f, _JAX_TRUTHS)
end

# The values of the operands of a product, `nothing` where none of them is a
# flag beside an expression. Julia multiplies from the left: the flag is the
# product of the leading ones, or the second factor.
function _jax_flagged_factors(ctx::_JaxContext, factors, dotted::Bool)
    ctx.host === nothing && length(factors) >= 2 &&
        !any(a -> Meta.isexpr(a, (:..., :parameters, :kw)), factors) || return nothing
    k = something(findfirst(a -> !_jax_perhaps_flag(ctx, a), factors), length(factors) + 1)
    flags = k > 1 ? (1:k-1) : _jax_perhaps_flag(ctx, factors[2]) ? (2:2) : return nothing
    k <= length(factors) && factors[k] isa Expr || return nothing
    name = gensym(:flag)
    taken = _jax_factor_where(ctx, factors[k], name, dotted)
    taken === factors[k] && return nothing
    values = Dict{Int,_PyVal}(i => _jax_expr(ctx, factors[i]) for i in flags)
    truths = [values[i] for i in flags]
    if all(_jax_is_bool, truths) && allequal(_jax_rank(v.T) for v in truths) &&
            allequal((v.extent, v.padded) for v in truths)
        v = first(truths)
        for (i, _) in _zip(flags, truths)
            values[i] = _jax_bind!(ctx, :flag, values[i])
        end
        code = join((values[i].code for i in flags), " & ")
        flag = length(flags) == 1 ? values[only(flags)] :
            _PyVal("(" * code * ")", v.T, false, v.extent, v.limit, v.padded)
        saved = ctx.locals
        ctx.locals = copy(saved)
        ctx.locals[name] = flag
        values[k] = try
            _jax_expr(ctx, taken)
        finally
            ctx.locals = saved
        end
    end
    _PyVal[haskey(values, i) ? values[i] : _jax_expr(ctx, factors[i]) for i in eachindex(factors)]
end
