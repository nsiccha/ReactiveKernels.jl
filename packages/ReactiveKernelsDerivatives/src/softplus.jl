# `log(1 + exp(x))`, the loss of a yes-or-no observation. Taken apart as it is
# written, its slope `exp(x) / (1 + exp(x))` is `Inf / Inf` for a large `x`, and
# neither of the two loops over a vector is one the processor runs several entries
# at a time. As one call it has a slope that is finite everywhere, and the core has
# a loop for `log1pexp` over a vector. The core computes the density by this call
# too, however it is written.

const log1pexp = RK.LogExpFunctions.log1pexp
const logaddexp = RK.LogExpFunctions.logaddexp
const logistic = RK.LogExpFunctions.logistic

"The slope of `log1pexp`, with the exponential written out where it is called."
@inline function softplus_slope(x)
    q = RK._native_scalar_exp(-abs(x))
    ifelse(x >= 0, one(q), q) / (1 + q)
end

"The `x` of `log1p(exp(x))`, `log(1 + exp(x))` or `log(exp(x) + 1)`, or `nothing`."
function softplus_operand(b::Builder, f, args::Vector{Any}, dotted::Bool)
    e = f === log1p ? only(args) : f === log ? one_plus(b, args, dotted) : nothing
    s = step_of(b, e, exp, dotted)
    s === nothing && return nothing
    x = only(s.args)
    eltype(atom_type(b, x)) <: Union{Float32,Float64} ? x : nothing
end
function one_plus(b::Builder, args::Vector{Any}, dotted::Bool)
    s = length(args) == 1 ? step_of(b, only(args), +, dotted) : nothing
    s !== nothing && length(s.args) == 2 || return nothing
    x, y = s.args
    is_one(x) ? y : is_one(y) ? x : nothing
end
# The call of `f` that made `x`, over entries where `dotted` says so.
function step_of(b::Builder, x, f, dotted::Bool)
    s = x isa Symbol ? get(b.definitions, x, nothing) : nothing
    s isa Statement && s.f === f && s.dotted === dotted ? s : nothing
end

# Alone in its loop, a call of these runs several entries at a time.
const OWN_LOOP = (log1pexp, RK.LogExpFunctions.loglogistic, RK.LogExpFunctions.log1mlogistic)

# `logaddexp.(x, y)` as the larger of the two and a `log1pexp` in a loop of its own.
# Two equal ones are nothing apart, also where both are infinite.
function larger_and_rest!(assignments, b::Builder, s::Statement, args)
    T = eltype(b.types[s.name])
    x, y = map(args) do a
        a isa Expr || return a
        name = fresh!(b, :v)
        push!(assignments, Expr(:(=), name, a))
        name
    end
    call(f, args...) = Expr(:., GlobalRef(Base, f), Expr(:tuple, args...))
    apart = call(:abs, call(:ifelse, call(:(==), x, y), zero(T), call(:-, x, y)))
    rest = fresh!(b, :rest)
    push!(assignments, Expr(:(=), rest, Expr(:., GlobalRef(RK.LogExpFunctions, :log1pexp), Expr(:tuple, call(:-, apart)))))
    call(:+, call(:max, x, y), rest)
end
is_softplus_sum(b::Builder, s::Statement) = s.f === logaddexp && s.dotted && eltype(b.types[s.name]) <: Union{Float32,Float64}
