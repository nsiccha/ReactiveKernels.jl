# Standalone CPU reproducer: only Enzyme is required.
#
# Native Enzyme reverse mode copies a `Const` array on every call when a dotted
# expression combines it with an active value. The gradient is right; the
# zero-filled copy is waste that grows with the array. The same expression
# written as an element loop makes no copy.
#
# Enzyme's constant-field proof (`constant_field_uses_safe` in
# `src/compiler/constant_fields.jl`) stops at a phi that merges the constant
# array with other pointers. It comes from Base's alias guard, which reads
# either the array or, if it may overlap the destination, a fresh copy of it.
#
# ReactiveKernels' `.=` steps have this shape: a constant matrix beside a
# gathered or scaled active value costs its size on each gradient call.
#
# Recorded on a Linux fleet host, Julia 1.10.12, Enzyme `dogfood` 53b9a1d3,
# 2026-12-23 (Enzyme snag const-array-copi-81aa45fc), n=24 and n=1024:
#   scaled! apart 512 B, 16640 B   scaled! together 256 B, 8320 B
#   column! apart 0 B, 0 B         column! together 256 B, 8320 B
#   loop!   0 B in all four
using Enzyme

# A lazy view of an active vector as a one-column matrix.
struct Column{X} <: AbstractMatrix{Float64}
    x::X
end
Base.size(c::Column) = (length(c.x), 1)
Base.IndexStyle(::Type{<:Column}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(c::Column, i::Int) = c.x[i]

scaled!(out, W, a) = (out .= W .* a[1]; nothing)
column!(out, W, a) = (out .= W .* Column(a); nothing)
loop!(out, W, a) = (for i in eachindex(out, W, a); out[i] = W[i] * a[i]; end; nothing)

function loss(f!::F, x, arrays::T) where {F, T <: Tuple}
    W, a, out = arrays
    for i in eachindex(x, a)
        a[i] = 2 * x[i]
    end
    f!(out, W, a)
    sum(abs2, out)
end
# Constant and active arrays reach `loss` in one tuple, or `W` by itself.
together(f!::F, x, W, a, out) where {F} = loss(f!, x, (W, a, out))
function apart(f!::F, x, W, a, out) where {F}
    for i in eachindex(x, a)
        a[i] = 2 * x[i]
    end
    f!(out, W, a)
    sum(abs2, out)
end

function gradient!(g::G, f!::F, dx, da, dout, x, W, a, out) where {G, F}
    foreach(shadow -> fill!(shadow, 0), (dx, da, dout))
    autodiff(Reverse, Const(g), Active, Const(f!), Duplicated(x, dx), Const(W),
             Duplicated(a, da), Duplicated(out, dout))
    nothing
end
bytes(args::Vararg{Any, N}) where {N} = @allocated gradient!(args...)

for f! in (scaled!, column!, loop!), g in (apart, together), n in (24, 1024)
    x, W, a, out = sin.(1.0:n), reshape(cos.(1.0:n), n, 1), zeros(n), zeros(n, 1)
    shadows = zero(x), zero(a), zero(out)
    bytes(g, f!, shadows..., x, W, a, out)
    b = bytes(g, f!, shadows..., x, W, a, out)
    expected = f! === scaled! ? [i == 1 ? 8 * x[1] * sum(abs2, W) : 0.0 for i in 1:n] : 8 .* x .* vec(W) .^ 2
    println("REPRO ", f!, " ", g, " n=", n, ": ", b, " B, gradient ", first(shadows) ≈ expected ? "right" : "WRONG")
end
