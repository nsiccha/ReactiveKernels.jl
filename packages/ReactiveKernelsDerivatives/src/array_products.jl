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

# The partial for i is the product without x[i]. A rounded total can
# underflow even when its partials are normal. Keep the power of two
# apart, and leave zero and nonfinite factors out of the division.
function add_product_entries!(out, x, c)
    # Scale the incoming weight with the factors. The product without
    # x[i] may itself overflow or underflow before multiplication by c.
    fraction, power = iszero(c) || !isfinite(c) ? (copysign(1.0, c), 0) : frexp(c)
    zeros, infinities, nans = Int(iszero(c)), Int(isinf(c)), Int(isnan(c))
    for v in x
        if iszero(v) || !isfinite(v)
            zeros += iszero(v)
            infinities += isinf(v)
            nans += isnan(v)
            fraction = flipsign(fraction, v)
        else
            a, n = frexp(v)
            fraction, k = frexp(fraction * a)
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
            ldexp(flipsign(fraction, v), power)
        else
            a, n = frexp(v)
            ldexp(fraction / a, power - n)
        end
        out[i] += part
    end
    out
end
writes_first!(add_product_entries!)
