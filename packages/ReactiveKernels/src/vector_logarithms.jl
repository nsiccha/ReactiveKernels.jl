# The functions in this file follow SLEEFPirates.jl (https://github.com/JuliaSIMD/SLEEFPirates.jl), a fork of
# SLEEF.jl (https://github.com/musm/SLEEF.jl), which holds code ported from SLEEF by Naoki Shibata (public domain).
# Both packages are under the MIT license:
#
# Copyright (c) 2019 Chris Elrod
# Copyright (c) 2016: Mustafa Mohamad and other contributors:
# https://github.com/musm/SLEEF.jl/graphs/contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
    VectorLogarithms

`log` and `log1p` of one `Float64` in straight-line arithmetic, so that a loop over them
runs as vector code. Base's functions choose among ranges and keep a loop scalar.

They give the values of `SLEEFPirates.log` and `SLEEFPirates.log1p` (Copyright (c) 2019
Chris Elrod, MIT license) without loading that package. It loads packages that add methods
of `>`, `!=` and `getindex` for every caller, and with those Julia 1.12 throws away the
compiled code of packages loaded later: Enzyme then compiles itself again for more than a
minute, in every process.
"""
module VectorLogarithms

const LOG2 = (0.693147180559945286226764, 2.319046813846299558417771e-17)

# A number is a pair `(hi, lo)`, the sum of both. `two_mul` and `less_product` are exact
# before their one rounding, with or without the processor's fused multiply-add.
@inline less_product(c, a, b) = Core.Intrinsics.have_fma(Float64) ? fma(-a, b, c) :
    ((p, e) = Base.Math.two_mul(a, b); (c - p) - e)
@inline scaled(x, s) = (s * x[1], s * x[2])
# `|x| >= |y|` in `add_smaller`.
@inline add_smaller(x, y::Float64) = (s = x[1] + y; (s, ((x[1] - s) + y) + x[2]))
@inline add_smaller(x, y) = (s = x[1] + y[1]; (s, (((x[1] - s) + y[1]) + y[2]) + x[2]))
@inline add(x::Float64, y::Float64) = (s = x + y; v = s - x; (s, (x - (s - v)) + (y - v)))
@inline add(x::Float64, y) = (s = x + y[1]; v = s - x; (s, (x - (s - v)) + (y[1] - v) + y[2]))
@inline less(x, y::Float64) = (s = x[1] - y; v = s - x[1]; (s, ((x[1] - (s - v)) - (y + v)) + x[2]))
@inline times(x, y::Float64) = ((z, e) = Base.Math.two_mul(x[1], y); (z, e + x[2] * y))
@inline times(x, y) = ((z, e) = Base.Math.two_mul(x[1], y[1]); (z, e + x[1] * y[2] + x[2] * y[1]))
@inline square(x) = ((z, e) = Base.Math.two_mul(x[1], x[1]); (z, e + x[1] * (x[2] + x[2])))
@inline function divided(x, y)
    inverse = inv(y[1])
    z = x[1] * inverse
    (z, (less_product(x[1], z, y[1]) + less_product(x[2], z, y[2])) * inverse)
end

@inline exponent_bits(x) = ((reinterpret(Int64, x) >> 52) & 0x7ff) - 1023

@inline function log(d::Float64)
    small = d < floatmin(Float64)
    x = ifelse(small, d * 0x1p64, d)
    e = exponent_bits(x * (1 / 0.75))
    m = reinterpret(Float64, reinterpret(Int64, x) - (e << 52))
    power = Float64(ifelse(small, e - 64, e))
    r = divided(add(-1.0, m), add(1.0, m))
    r2 = r[1] * r[1]
    t = evalpoly(r2, (0.6666666666667333541, 0.3999999999635251990, 0.2857142932794299317, 0.2222214519839380009,
        0.1818605932937785996, 0.1525629051003428716, 0.1532076988502701353))
    s = add_smaller(add_smaller(times(LOG2, power), scaled(r, 2.0)), r2 * r[1] * t)
    y = s[1] + s[2]
    y = ifelse(isinf(d), Inf, y)
    y = ifelse((d < 0) | isnan(d), NaN, y)
    ifelse(d == 0, -Inf, y)
end

@inline function log1p(a::Float64)
    d = add(a, 1.0)
    x = d[1] * (1 / 0.75)
    small = x < 0x1p-300
    e = exponent_bits(ifelse(small, x * 0x1p300, x))
    e = ifelse(small, e - 300, e)
    m = scaled(d, reinterpret(Float64, (1023 - e) << 52))
    r = divided(less(m, 1.0), add(1.0, m))
    r2 = square(r)
    t = evalpoly(r2[1], (0.666666666666664853302393, 0.400000000000914013309483, 0.285714285511134091777308,
        0.22222224632662035403996, 0.181816523941564611721589, 0.153914168346271945653214,
        0.131699838841615374240845, 0.13860436390467167910856))
    s = add_smaller(add_smaller(times(LOG2, Float64(e)), scaled(r, 2.0)), times(times(r2, r), t))
    y = s[1] + s[2]
    y = ifelse(a > 1e307, Inf, y)
    y = ifelse(a < -1, NaN, y)
    ifelse(a == -1, -Inf, y)
end

end
