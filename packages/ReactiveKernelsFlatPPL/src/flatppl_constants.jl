# Julia values the source fixes. They select a method, choose an arm or fold
# into a number, so they need no FlatPPL text of their own.

# A singleton such as Val(:exp) or nothing, an irrational such as π or the
# loghalf of IrrationalConstants, a Float32 bound, or the words of an error
# message.
struct Constant
    value::Any
end
is_constant(v) = v isa Union{AbstractIrrational,Float32,String} ||
    !(v isa Union{Function,Type,Module}) && Base.issingletontype(typeof(v))
# What a call can take beside FlatPPL expressions.
const Static = Union{Function,Constant,Type}

# Real numbers become a field of the bound data. The other values are exact
# in FlatPPL text or stay Julia values.
constant_term(ctx, v::Float64) = constant!(ctx, v)
constant_term(ctx, v::Bool) = Term(string(v), Bool)
constant_term(ctx, v::Int) = Term(string(v), Int, nothing, (v, v))
constant_term(ctx, v) = is_constant(v) ? Constant(v) : unsupported("constant $v")

# The number or flag that the source spells for an operand, or `nothing`. The
# value of a bound input is not one: the text must serve every binding.
literal_value(ctx, x) = nothing
literal_value(ctx, x::Constant) = x.value isa Real ? x.value : nothing
function literal_value(ctx, x::Term)
    x.n === nothing || return nothing
    x.element === Float64 || return tryparse(x.element, x.code)
    x.code == "inf" && return Inf
    x.code == "(-inf)" && return -Inf
    startswith(x.code, "bound.") || return tryparse(Float64, strip(x.code, ('(', ')')))
    i = findfirst(c -> "bound.$(first(c))" == x.code, ctx.constants)
    i === nothing ? nothing : last(ctx.constants[i])
end

# Julia's value of a call whose operands are all spelled in the source, such
# as log(2), log(π) or a comparison of two bounds. Other arithmetic on literals
# keeps its text.
const FOLDED = (+, -, *, /, inv, float, abs, exp, log, log1p, sqrt)
function fold(ctx, f, args)
    isempty(args) && return nothing
    comparison = is_predicate(f)
    comparison || any(g -> g === f, FOLDED) || return nothing
    values = map(x -> literal_value(ctx, x), args)
    any(isnothing, values) && return nothing
    comparison || any(x -> x isa Constant, args) ||
        any(x -> x.element === Int, args) && any(g -> g === f, (exp, log, log1p, sqrt)) ||
        return nothing
    constant_term(ctx, f(values...))
end

# Julia converts an irrational or a Float32 beside a Float64 to Float64.
function promote_constants(ctx, args)
    any(x -> x isa Constant, args) || return args
    real = any(x -> x isa Term && x.element === Float64, args)
    map(args) do x
        x isa Constant && x.value isa Union{AbstractIrrational,Float32} || return x
        real || x.value isa AbstractIrrational && all(y -> y isa Term || y === x, args) ||
            unsupported("arithmetic on the $(typeof(x.value)) $(x.value)")
        constant!(ctx, Float64(x.value))
    end
end

# FlatPPL's integers are reals, so the conversion only changes the declared
# type. A literal is spelled as a real.
function to_real(x::Term)
    x.element === Float64 && return x
    x.element === Int || unsupported("conversion of a $(x.element) to a real")
    y = real_literal(x)
    y.element === Float64 && return y
    Term("(1.0 $(x.n === nothing ? "" : ".")* $x)", Float64, x.n, nothing, x.mapped)
end

# Calls that depend on the types of scalars, or that take a tuple apart.
# Returns nothing for any other call.
function value_call!(ctx, f, args)
    # A bound such as oftype(float(x), loghalf) takes the type of x.
    if f === oftype && length(args) == 2 && operand_type(first(args)) === Float64
        return to_real(last(promote_constants(ctx, args)))
    end
    # Julia converts two scalars to one type before it compares them.
    if f === promote && length(args) > 1
        args = promote_constants(ctx, args)
        all(x -> branch_scalar(x) && x.element in (Int, Float64), args) || return nothing
        return Tuple(any(x -> x.element === Float64, args) ? map(to_real, args) : args)
    end
    # Membership in a tuple compares with its entries, one after the other.
    if f === in && length(args) == 2 && last(args) isa Tuple && !isempty(last(args)) &&
       all(x -> branch_scalar(x) && x.element in (Int, Float64), (first(args), last(args)...))
        return foldl((a, b) -> mapped(predicate!(ctx, |, (a, b)), true),
                     [mapped(predicate!(ctx, ==, (first(args), x)), true) for x in last(args)])
    end
    if (f === (==) || f === (!=)) && length(args) == 2 && all(x -> x isa Tuple, args)
        equal = equal_tuples(ctx, args...)
        return f === (==) ? equal : mapped(predicate!(ctx, !, (equal,)), true)
    end
    if f === (===) && length(args) == 2 && any(x -> x isa Constant, args)
        return constant_term(ctx, args[1] === args[2])
    end
    # Both limits depend only on the floating-point type, even in a guarded arm.
    limit = f === floatmin || f === floatmax
    limit && isempty(args) && return constant_term(ctx, f())
    if length(args) == 1
        x = only(args)
        if x isa Tuple
            f === first && return first(x)
            f === last && return last(x)
            f isa RK._KernelDestructureElement && return tuple_entry(f, x)
        elseif x isa Type
            (limit || f in (zero, one)) && x in (Float64, Float32) && return constant_term(ctx, f(x))
            f in (zero, one) && return number(ctx, f, x)
        elseif branch_scalar(x) && x.element in (Int, Float64)
            limit && x.element === Float64 && return constant_term(ctx, f(x.element))
            (f === one || f === zero) && return Term(string(f(x.element)), x.element, nothing,
                x.element === Int ? (f(Int), f(Int)) : nothing)
            f === Float64 && return to_real(x)
            f === x.element && return x
            f === float && x.element === Int && return to_real(x)
            f === floor && return x.element === Int ? x :
                Term("floor$(x.n === nothing ? "" : ".")($x)", Float64, x.n, nothing, x.mapped)
            f === isfinite && x.element === Int && return constant_term(ctx, true)
        end
    end
    fold(ctx, f, args)
end

function tuple_entry(::RK._KernelDestructureElement{K}, x) where {K}
    K <= length(x) || unsupported("entry $K of a tuple of $(length(x))")
    x[K]
end

# Questions about the type of an operand, which this binding fixes. The answer
# chooses an arm, so the text belongs to operands of these types.
function type_query(ctx, f, args)
    if f === typeof && length(args) == 1
        return operand_type(only(args))
    elseif f === ndims && length(args) == 1
        return constant_term(ctx, ndims(operand_type(only(args))))
    elseif f === isa && length(args) == 2 && last(args) isa Type
        return constant_term(ctx, operand_type(first(args)) <: last(args))
    elseif (f === (<:) || f === (>:)) && length(args) == 2
        return subtype_test(ctx, nameof(f), args...)
    end
end
operand_type(x) = has_contract_type(x) ? contract_type(x) : unsupported("the type of an operand is not known")
function subtype_test(ctx, head, a, b)
    a isa Type && b isa Type || unsupported("$head requires two types")
    constant_term(ctx, head === :<: ? a <: b : b <: a)
end

# A call that builds a singleton: Val{:exp}(), or Val(:exp) of a literal.
function singleton_call(ex, env, mod, captures)
    head = first(ex.args)
    Meta.isexpr(head, (:curly, :., :where)) || head isa Union{Symbol,GlobalRef,Type,QuoteNode} || return nothing
    T = julia_type(head, env, mod, captures)
    T === nothing && return nothing
    if T === Val && length(ex.args) == 2
        p = type_parameter(ex.args[2], env, mod, captures)
        return p === nothing ? nothing : Constant(Val(something(p)))
    end
    length(ex.args) == 1 && isconcretetype(T) && Base.issingletontype(T) || return nothing
    Constant(T.instance)
end
# A module can parameterize a type, but cannot itself be a declared type
# or the head of a type application.
function julia_type(ex, env, mod, captures)
    T = type_binding(ex, env, mod, captures)
    T isa Type ? T : nothing
end
function type_binding(ex, env, mod, captures)
    ex isa Type && return ex
    if Meta.isexpr(ex, :curly)
        T = julia_type(first(ex.args), env, mod, captures)
        T === nothing && return nothing
        parameters = [type_parameter(p, env, mod, captures) for p in ex.args[2:end]]
        any(isnothing, parameters) && return nothing
        return Core.apply_type(T, something.(parameters)...)
    end
    root = ex
    while Meta.isexpr(root, :., 2)
        root = first(root.args)
    end
    root isa Symbol && haskey(env, root) && return nothing
    RK._helper_binding(ex, mod, captures)
end
function type_parameter(ex, env, mod, captures)
    ex isa QuoteNode && ex.value isa Symbol && return Some(ex.value)
    ex isa Union{Int,Bool,Function} && return Some(ex)
    p = type_binding(ex, env, mod, captures)
    p isa Union{Type,Module,Function} ? Some(p) : nothing
end
