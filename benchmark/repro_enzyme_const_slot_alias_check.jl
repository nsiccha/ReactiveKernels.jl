# Standalone CPU reproducer: only Enzyme is required.
#
# Without its repair `constant_inactive_reads`, native Enzyme reverse mode copies
# a `Const` array on every call when a tuple or a lazy `Broadcasted` holds it
# beside active data and `Base.mightalias` checks another member of that tuple.
# The gradient is right; the zero-filled copy is waste that grows with the array.
# Without the check there is no copy.
#
# Without the repair, Enzyme's constant-field proof (`walk_constant_field_call!` in
# `src/compiler/constant_fields.jl`) follows a pointer into the tuple only into
# functions without a handler of their own. `mightalias` has one, `inactive_noinl`,
# so the call counts as letting the whole tuple escape, though it only reads. The
# proof does accept such a call when it receives the array itself
# (`inactive_call_arguments`).
#
# ReactiveKernels fills the buffer of `W .* g[J]` this way under differentiation
# (`_ad_na_indexed_fill!`), with `W` constant and `g` active.
#
# Recorded on a Linux fleet host, Julia 1.10.12, Enzyme `dogfood` f794d8eb, which
# has the repair `constant_broadcast_copies`, 2026-12-23:
#   checked!   256 B at n=24, 8320 B at n=1024
#   unchecked! 0 B, 0 B
# Recorded on a Linux fleet host (x86_64), Julia 1.10.12, Enzyme `dogfood`
# ae40227f, which has `constant_inactive_reads` too, 2026-12-25: 0 B in every row.
using Enzyme

# A lazy `x[idx]`, as an operand of a dotted expression. Its `dataids` name both
# arrays; with Base's default method Julia removes the check before Enzyme runs.
struct Gather{X,I} <: AbstractMatrix{Float64}
    x::X
    idx::I
end
Base.size(g::Gather) = size(g.idx)
Base.IndexStyle(::Type{<:Gather}) = IndexLinear()
Base.dataids(g::Gather) = (Base.dataids(g.x)..., Base.dataids(g.idx)...)
Base.@propagate_inbounds Base.getindex(g::Gather, i::Int) = g.x[g.idx[i]]

@noinline function fill_product!(out, (W, a), ::Val{Check}) where {Check}
    Check && Base.mightalias(out, a) && return nothing
    for i in eachindex(out, W, a)
        out[i] = W[i] * a[i]
    end
    return nothing
end
checked!(out, W, g, J) = fill_product!(out, (W, Gather(g, J)), Val(true))
unchecked!(out, W, g, J) = fill_product!(out, (W, Gather(g, J)), Val(false))

function loss(f!::F, x, W, J, g, out) where {F}
    for i in eachindex(x, g)
        g[i] = exp(x[i])
    end
    f!(out, W, g, J)
    sum(abs2, out)
end
function gradient!(f!::F, dx, dg, dout, x, W, J, g, out) where {F}
    foreach(shadow -> fill!(shadow, 0), (dx, dg, dout))
    autodiff(Reverse, Const(loss), Active, Const(f!), Duplicated(x, dx), Const(W),
             Const(J), Duplicated(g, dg), Duplicated(out, dout))
    nothing
end
bytes(args::Vararg{Any,N}) where {N} = @allocated gradient!(args...)

for f! in (checked!, unchecked!), n in (24, 1024)
    x, W, J = collect(range(0.1, 0.9; length = 5)), reshape(cos.(1.0:n), n, 1), reshape(mod1.(1:n, 5), n, 1)
    g, out = zeros(5), zeros(n, 1)
    shadows = zero(x), zero(g), zero(out)
    bytes(f!, shadows..., x, W, J, g, out)
    b = bytes(f!, shadows..., x, W, J, g, out)
    expected = [sum(2 * (W[i] * exp(x[k]))^2 for i in 1:n if J[i] == k) for k in 1:5]
    println("REPRO ", f!, " n=", n, ": ", b, " B, gradient ", first(shadows) ≈ expected ? "right" : "WRONG")
end
