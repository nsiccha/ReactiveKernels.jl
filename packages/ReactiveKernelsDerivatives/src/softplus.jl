# `log(1 + exp(x))`, the loss of a yes-or-no observation. Taken apart as it is
# written, its slope `exp(x) / (1 + exp(x))` is `Inf / Inf` for a large `x`, and
# neither of the two loops over a vector is one the processor runs several entries
# at a time. As one call it has a slope that is finite everywhere, and the core has
# a loop for `log1pexp` over a vector. The core computes the density by this call
# too, however it is written, unless it is prepared with `simplify = false`: then the
# kernel's own value is `Inf` where `exp(x)` is, and the value beside the gradient is not.

"""
The slope of `log1pexp`: `partial` in the core's `_vector_softplus_joint_graph`, which
takes `Float64` only, for any floating-point number.
"""
@inline function softplus_slope(x)
    q = native_exp(-abs(x))
    ifelse(x >= 0, one(q), q) / (1 + q)
end

# One number has no loop to gain, so its value and its slope share the exponential `q`
# of `-abs(x)`, which is never infinite. The core would compute it again if it saw the
# `log1p` of it.
@inline softplus_from(x, q) = max(x, zero(x)) + log1p(q)
scalar_partials(::typeof(softplus_from), result::Symbol, (x, q)::Vector{Any}) =
    Any[:(ifelse($x >= 0, 1, $q) / (1 + $q)), 0]
function softplus_number!(b::Builder, x; base)
    # As in the reverse: nothing here is a `log1p(exp(...))` of the author.
    steps = quiet(b, false)
    q = write!(steps, exp, write!(steps, -, write!(steps, abs, x)))
    write!(b, softplus_from, x, q; base)
end

"The `x` of `log1p(exp(x))`, `log(1 + exp(x))` or `log(exp(x) + 1)`, or `nothing`."
function softplus_operand(b::Builder, f, args::Vector{Any}, dotted::Bool)
    e = f === log1p ? only(args) : f === log ? one_plus(b, args, dotted) : nothing
    s = step_of(b, e, exp, dotted)
    s === nothing && return nothing
    x, T = only(s.args), eltype(atom_type(b, only(args)))
    # `1.0 .+ exp.(x)` has 64 bits also where `x` has 32, and so has its logarithm.
    T <: Union{Float32,Float64} && eltype(atom_type(b, x)) === T ? x : nothing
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

# Alone in its loop, a call of these runs several entries at a time in 64 bits. In 32
# bits the core has no such loop, but then the rest of the loop it was in is one.
runs_alone(f) = f in (log1pexp, loglogistic, log1mlogistic)

# `logaddexp.(x, y)` as the larger of the two and a `log1pexp` in a loop of its own.
# The value and both slopes depend on how far `x` and `y` are apart, which is computed
# once. Two equal ones are nothing apart, also where both are infinite.
raised(x, y, rest, apart) = max(x, y) + rest
# These are `softplus_slope(apart)` and `softplus_slope(-apart)`, bit for bit, and the
# exponential is the same in both.
function scalar_partials(::typeof(raised), result::Symbol, args::Vector{Any})
    apart = last(args)
    share(is_larger) = :(ifelse($is_larger($apart, 0), 1, exp(-abs($apart))) / (1 + exp(-abs($apart))))
    Any[share(:>=), share(:<=), 0, 0]
end

is_arithmetic(::Union{typeof(raised),typeof(softplus_slope)}) = true

# The same of two numbers, one pair at a time, as in a loop. `q` is `exp(-abs(apart))`: a
# step of its own, which the value reads and both slopes.
joined(x, y, q, apart) = max(x, y) + log1p(q)
function scalar_partials(::typeof(joined), result::Symbol, args::Vector{Any})
    q, apart = args[3], args[4]
    share(is_larger) = :(ifelse($is_larger($apart, 0), 1, $q) / (1 + $q))
    Any[share(:>=), share(:<=), 0, 0]
end

function softplus_sum!(b::Builder, x, y; dotted::Bool, base)
    T = promote_type(eltype(atom_type(b, x)), eltype(atom_type(b, y)))
    # From here on `x` and `y` have one size.
    dotted && over_entries!(b, -, x, y)
    # The last step has all of the derivative. The author may have written one of the
    # others too, and what is found again keeps the gradient it has.
    q = quiet(b)
    apart = over_entries!(q, ifelse, over_entries!(q, ==, x, y), zero(T), over_entries!(q, -, x, y))
    below = over_entries!(q, -, over_entries!(q, abs, apart))
    dotted || return write!(b, joined, x, y, write!(q, exp, below), apart; base)
    over_entries!(b, raised, x, y, over_entries!(q, log1pexp, below), apart; base)
end
function is_softplus_sum(b::Builder, f, args::Vector{Any}, dotted::Bool)
    f === logaddexp && length(args) == 2 || return false
    types = Type[atom_type(b, a) for a in args]
    # Without a dot, `logaddexp` takes no arrays.
    all(T -> eltype(T) <: Union{Float32,Float64}, types) && (dotted || all(is_number, types))
end
