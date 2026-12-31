# Julia can split a long product in blocks, and mapreduce can throw on
# an empty array even when prod has an identity. Keep the actual call for
# the value. The reverse reads the factors that call multiplies together.
struct ProductOfEntries <: KnownStep
    name::Symbol
    args::Vector{Any}
end

# The caller checks dispatch, writes the original call in quiet(b) and uses
# own_name! for the result, so that only this step hands back its gradient.
# x contains the factors, after any mapping, in the same order as the input.
function product_of_entries!(b::Builder, x, value)
    atom_type(b, x) === Vector{Float64} && atom_type(b, value) === Float64 ||
        refuse("a product whose entries or result are not Float64")
    value isa Symbol && !(value in b.active) || refuse("a product that shares its result with another step")
    push!(b.active, value)
    push!(b.steps, ProductOfEntries(value, Any[x]))
    value
end

function hand_back!(w::Sweep, s::ProductOfEntries)
    c = total!(w, s.name)
    c === nothing && return
    w.inside === nothing || s.name in w.inside.own ||
        refuse("the value of a product apart from its factors")
    x = only(s.args)
    is_active(w.b, x) || return
    # Keep an empty mapreduce that throws even if only the slope is read.
    weight = write!(w.b, after, as_number!(w.b, Float64, c), s.name)
    give_update!(w, x, add_product_entries!, x, weight)
end

# Keep one more term for a product on the boundary of the Float64 range.
# Even when x[i] is ordinary, rounding before division can turn floatmax
# into Inf. Correct the quotient before restoring the exponent.
@inline function scaled_partial(fraction, tail, power, a)
    q = fraction / a
    error = (fma(-q, a, fraction) + tail) / a
    value = q + error
    if -1075 <= power <= -1022
        # A subnormal has a second rounding. At a tie in units of the
        # smallest subnormal, use the unrounded side of the midpoint.
        units = ldexp(value, power + 1074)
        whole = trunc(units)
        rest = (q - value) + error
        if abs(units - whole) == 0.5 && !iszero(rest)
            away = signbit(rest) == signbit(units)
            return ldexp(away ? whole + copysign(1.0, units) : whole, -1074)
        end
    end
    ldexp(value, power)
end

# The partial for i is the product without x[i]. A rounded total can
# underflow even when its partials are normal. Keep the power of two
# apart, and leave zero and nonfinite factors out of the division.
function add_product_entries!(out, x, c)
    # Scale the incoming weight with the factors. The product without
    # x[i] may itself overflow or underflow before multiplication by c.
    fraction, power = iszero(c) || !isfinite(c) ? (copysign(1.0, c), 0) : frexp(c)
    tail = 0.0
    zeros, infinities, nans = Int(iszero(c)), Int(isinf(c)), Int(isnan(c))
    for v in x
        if iszero(v) || !isfinite(v)
            zeros += iszero(v)
            infinities += isinf(v)
            nans += isnan(v)
            fraction = flipsign(fraction, v)
            tail = flipsign(tail, v)
        else
            a, n = frexp(v)
            product = fraction * a
            error = fma(fraction, a, -product) + tail * a
            value = product + error
            fraction, k = frexp(value)
            tail = ldexp((product - value) + error, -k)
            power += n + k
        end
    end
    for i in eachindex(x)
        v = x[i]
        z, inf = zeros - iszero(v), infinities - isinf(v)
        part = if nans > isnan(v) || (z > 0 && inf > 0)
            NaN
        elseif z > 0
            copysign(0.0, flipsign(fraction, v))
        elseif inf > 0
            copysign(Inf, flipsign(fraction, v))
        elseif iszero(v) || !isfinite(v)
            scaled_partial(fraction, tail, power, copysign(1.0, v))
        else
            a, n = frexp(v)
            scaled_partial(fraction, tail, power - n, a)
        end
        out[i] += part
    end
    out
end
writes_first!(add_product_entries!)
