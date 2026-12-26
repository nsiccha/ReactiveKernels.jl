# Array reads inside an arm. FlatPPL's ifelse evaluates both arms, so the
# read of an unselected arm needs a valid index of its own. Emission first
# proves from the binding that every index which can be selected is inside
# the array. The emitted read then uses element one where the arm is not
# selected, and the selection discards that value and its derivative.

# The integers and conditions of one scope, evaluated for the binding. Each
# has one value per lane (a plate cell or a scan step) or one shared value.
# `missing` is a value that emission does not know, or one that Julia never
# computes because its arm is not selected. Only a read asks for them.
mutable struct Deferred
    const f::Function
    const args::Tuple
    value::Any
end
# The result has one value per cell if an operand has, also as a part of a longer sum.
function defer!(ctx, result, f, args)
    ctx.values[mapped(result, false)] = Deferred(f, Tuple(args), nothing)
    mapped(result, any(x -> x isa Term && x.mapped, args))
end
know!(ctx, formal, value) = (ctx.values[mapped(formal, false)] = value; formal)

function known(ctx, x::Term)
    if x.element === Float64
        # Real data that the caller fixed, or a literal of the source.
        value = get(ctx.values, mapped(x, false), nothing)
        value isa Union{Float64,Vector{Float64}} && return value
        return something(literal_value(ctx, x), missing)
    end
    x.element === Int || x.element === Bool || return missing
    x.element === Bool && x.code in ("true", "false") && return x.code == "true"
    x.bounds !== nothing && first(x.bounds) == last(x.bounds) && return first(x.bounds)
    key = mapped(x, false)
    value = get(ctx.values, key, nothing)
    if value isa Deferred
        value.value === nothing && (value.value = evaluate(ctx, value.f, value.args))
        return value.value
    end
    value === nothing || return value
    raw = get(ctx.indices, key, nothing)
    raw === nothing || return raw
    x.julia_type <: AbstractUnitRange{Int} && x.bounds !== nothing &&
        last(x.bounds) - first(x.bounds) + 1 == x.n && return first(x.bounds):last(x.bounds)
    missing
end

function evaluate(ctx, f, args)
    if f === getindex
        x, i = args
        raw = get(ctx.indices, mapped(x, false), nothing)
        raw === nothing && return missing
        return broadcast(j -> j !== missing && checkbounds(Bool, raw, j) ? raw[j] : missing, known(ctx, i))
    end
    values = map(x -> known(ctx, x), args)
    # The entries of a whole vector and the values of the lanes are different axes.
    whole = map((x, v) -> v isa AbstractVector ? x.n !== nothing && !x.mapped : missing, args, values)
    any(isequal(true), whole) && any(isequal(false), whole) && return missing
    broadcast(lane(f), values...)
end
# Julia's & and | already give the three-valued results. A comparison of
# reals has unknown operands, and so has an unknown result.
lane(f) = f === (&) || f === (|) ? f :
          f === ifelse ? select_lane :
          f === div ? divide_lane : (xs...) -> any(ismissing, xs) ? missing : f(xs...)
select_lane(c, a, b) = c === missing ? (a === b ? a : missing) : c ? a : b
divide_lane(a, b) = a === missing || b === missing || b == 0 || (b == -1 && a == typemin(Int)) ?
    missing : div(a, b)

# A real that is never a negative number, for every value of the inputs. It can
# be NaN or infinite: then the calculation failed, or left the range of reals.
# A real input is an argument of the target, so only an operation or the caller
# settles this.
struct NeverNegative end
function never_negative(ctx, x)
    x isa Term || return false
    x.element === Int && return x.bounds !== nothing && first(x.bounds) >= 0
    x.element === Float64 || return false
    get(ctx.values, mapped(x, false), nothing) === NeverNegative() && return true
    value = known(ctx, x)
    value !== missing && all(v -> v >= 0 || !isfinite(v), value)
end
function keeps_nonnegative(ctx, f, args)
    any(g -> g === f, (exp, RK._native_exp, abs, abs2, sqrt)) && return true
    (f === (*) || f === RK._native_mul) && length(args) == 2 && args[1] === args[2] && return true
    f === ifelse && return length(args) == 3 && all(x -> never_negative(ctx, x), args[2:3])
    any(g -> g === f, (+, *, RK._native_mul, /, inv, min, max, float)) &&
        all(x -> never_negative(ctx, x), args)
end
# A known value says more than its sign, so keep it.
nonnegative!(ctx, y) = y isa Term && y.element === Float64 && known(ctx, y) === missing ?
    know!(ctx, y, NeverNegative()) : y
# What a function may know of its argument.
function fact(ctx, x)
    value = known(ctx, x)
    value === missing && x.element === Float64 && never_negative(ctx, x) ? NeverNegative() : value
end

# Whether x is computed from array sizes alone, for every binding.
function is_size(ctx, x)
    x.element === Int && x.n === nothing || return false
    startswith(x.code, r"\d+\z|lengthof\(|sizeof\(") && return true
    source = get(ctx.values, x, nothing)
    source isa Deferred && source.f in (+, *, div, min, max) && all(y -> is_size(ctx, y), source.args)
end

# Whether 1 <= i <= n wherever `active` can be true. The interval of i covers
# all lanes. The values settle a read which is valid only under its guard.
function selected_inside(ctx, i, n, active=nothing)
    i.bounds !== nothing && 1 <= first(i.bounds) <= last(i.bounds) <= n && return true
    selected = active === nothing ? true : known(ctx, active)
    all(broadcast((c, j) -> c === false || j !== missing && 1 <= j <= n, selected, known(ctx, i)))
end

scalar_index(i) = i isa Term && i.element === Int && branch_scalar(i)
# The text never depends on whether this binding needs the substitute. Only
# the literal 1 is always inside, because inputs are never empty.
function guarded_index(i, active)
    (active === nothing || i.code == "1") && return i
    # An index shared by all lanes needs one condition for all of them.
    shared = i.n === nothing && active.n !== nothing
    selection(shared ? Term("lany($active)", Bool) : active, i, Term("1", Int, nothing, (1, 1)))
end

guarded_read(ctx, x::Tuple, i, active) = gather(x, i)
function guarded_read(ctx, x, i, active)
    x isa Term && !x.mapped && x.n !== nothing && x.element in (Float64, Int) ||
        unsupported("lazy branch: read of an array that is not a plain vector")
    scalar_index(i) || unsupported("lazy branch: expected a scalar integer index")
    selected_inside(ctx, i, x.n, active) || unsupported(
        "lazy branch: read $x[$i] is not proven inside 1:$(x.n) where its branch is selected")
    at = guarded_index(i, active)
    result = Term("$x[$at]", x.element, at.n, x.bounds, at.n !== nothing)
    x.element === Int && defer!(ctx, result, getindex, (x, i))
    result
end

# A position in a vector of the outer cell counts only where its arm is selected.
# Every cell has a first entry in the target, be it a padding one.
function guarded_read(ctx, x::CellReads, i, active)
    scalar_index(i) || unsupported("lazy branch: expected a scalar integer index")
    selected = active === nothing ? true : known(ctx, active)
    inside(c, flag, j) = flag === false || j !== missing && 1 <= j <= x.lengths[c]
    all(broadcast(inside, x.ids, selected, known(ctx, i))) || throw(NeedsWholeCell())
    position_read(ctx, x, guarded_index(i, active))
end

function guarded_read(ctx, x, i, j, active)
    x isa MatrixTerm || unsupported("lazy branch: expected a matrix read")
    scalar_index(i) && scalar_index(j) || unsupported("lazy branch: expected scalar integer indices")
    for (k, n) in ((i, x.rows), (j, x.cols))
        selected_inside(ctx, k, n, active) || unsupported(
            "lazy branch: index $k of $x is not proven inside 1:$n where its branch is selected")
    end
    a, b = guarded_index(i, active), guarded_index(j, active)
    a.n === nothing && b.n === nothing && return Term("$x[$a, $b]", Float64)
    # Two index vectors would select a rectangular block in the target.
    a.n === nothing || b.n === nothing || unsupported("lazy branch: paired row and column indices")
    code = a.n === nothing ? "$x[$a, :][$b]" : "$x[:, $b][$a]"
    Term(code, Float64, something(a.n, b.n), nothing, true)
end

# Selection between the results of two arms, field by field for tuples.
function select!(ctx, c, a::Tuple, b::Tuple)
    length(a) == length(b) || unsupported("lazy branch: arms with different tuple lengths")
    map((x, y) -> select!(ctx, c, x, y), a, b)
end
function select!(ctx, c, a::Term, b::Term)
    if a.element === b.element === Bool
        both(x, y) = predicate!(ctx, &, (x, y))
        return predicate!(ctx, |, (both(c, a), both(predicate!(ctx, !, (c,)), b)))
    end
    y = selection(c, a, b)
    # Two whole vectors stay one, where two scalars of a cell are one per cell.
    is_vector(a) && is_vector(b) && (y = mapped(y, false))
    y.element === Int && defer!(ctx, y, ifelse, (c, a, b))
    keeps_nonnegative(ctx, ifelse, (c, a, b)) ? nonnegative!(ctx, y) : y
end
select!(ctx, c, a, b) = unsupported("lazy branch: arms with different results")
# Julia returns one of the arms, but FlatPPL's ifelse repeats a scalar along
# the axis of a vector beside it, or a vector's entries along the cells.
function arm_select!(ctx, c, a, b)
    same_shape(x::Term, y::Term) = !(is_vector(x) || is_vector(y)) ||
        is_vector(x) && is_vector(y) && x.n == y.n && c.n === nothing
    same_shape(x::Tuple, y::Tuple) = length(x) != length(y) || all(map(same_shape, x, y))
    same_shape(x, y) = true
    same_shape(a, b) || unsupported("lazy branch: arms with different shapes")
    select!(ctx, c, a, b)
end
# Julia branches on one flag. A cell of a plate has a flag of its own.
condition(c) = c isa Term && c.element === Bool && branch_scalar(c) ? c :
    unsupported("non-Boolean branch condition")
predicate!(ctx, f, args) = defer!(ctx, predicate(f, args), f, args)
