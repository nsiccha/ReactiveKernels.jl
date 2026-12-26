# Standalone CPU reproducer: only Enzyme is required.
#
# Without its repair `constant_equal_pointers`, native Enzyme reverse mode copies
# a `Const` array on every call when the program compares it with the active
# destination (`dest === src`) and LLVM then merges the data pointers of the two.
# The gradient is right; the zero-filled copy is waste that grows with the array.
#
# Base's `copyto!` of a lazy `Broadcasted` makes that comparison for each
# operand (`broadcast_unalias`). Where the two are equal LLVM may read the
# pointer of `dest` through `src`, so the merge "pointer of `dest`" has the
# constant array on one side:
#
#     %same = icmp eq %out, %W
#     %p    = phi i8** [ address of %out, not equal ], [ address of %W, equal ]
#
# Enzyme's constant-field proof (`constant_field_uses_safe` in
# `src/compiler/constant_fields.jl`) refuses a merge of constant and active data.
# `restore_unaliased_operands!` puts the right array back in a merge of arrays,
# not in one of pointers read from them; the repair does that for the pointers.
#
# ReactiveKernels asks `x === dest || !Base.mightalias(dest, x)` before it fills
# a buffer (`_direct_operand`, `_ad_na_column_operand`).
#
# Recorded on Julia 1.10.12, Enzyme `dogfood` 8b649930, which has the repairs
# `constant_broadcast_copies` and `constant_inactive_reads`, 2026-12-23:
#   broadcast! 256 B at n=24, 8320 B at n=1024
#   loop!      0 B, 0 B
# Recorded on a Linux fleet host (x86_64), Julia 1.10.12, Enzyme `dogfood`
# ae40227f, which has `constant_equal_pointers` too, 2026-12-25: 0 B in every row.
using Enzyme

# A lazy `x[idx]`, as an operand of a dotted expression.
struct Gather{X,I} <: AbstractMatrix{Float64}
    x::X
    idx::I
end
Base.size(g::Gather) = size(g.idx)
Base.IndexStyle(::Type{<:Gather}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(g::Gather, i::Int) = g.x[g.idx[i]]

function broadcast!(out, W, a)
    copyto!(out, Base.Broadcast.instantiate(Base.Broadcast.broadcasted(*, W, a)))
    return nothing
end
function loop!(out, W, a)
    for i in eachindex(out, W, a)
        out[i] = W[i] * a[i]
    end
    return nothing
end

loss(f!::F, x, W, J, g, out) where {F} = unpacked(f!, x, (W, J, g, out))
function unpacked(f!::F, x, arrays::T) where {F,T<:Tuple}
    W, J, g, out = arrays
    for i in eachindex(x, g)
        g[i] = exp(x[i])
    end
    f!(out, W, Gather(g, J))
    sum(abs2, out)
end
function gradient!(f!::F, dx, dg, dout, x, W, J, g, out) where {F}
    foreach(shadow -> fill!(shadow, 0), (dx, dg, dout))
    autodiff(Reverse, Const(loss), Active, Const(f!), Duplicated(x, dx), Const(W),
             Const(J), Duplicated(g, dg), Duplicated(out, dout))
    nothing
end
bytes(args::Vararg{Any,N}) where {N} = @allocated gradient!(args...)

for f! in (broadcast!, loop!), n in (24, 1024)
    x, W, J = collect(range(0.1, 0.9; length = 5)), reshape(cos.(1.0:n), n, 1), reshape(mod1.(1:n, 5), n, 1)
    g, out = zeros(5), zeros(n, 1)
    shadows = zero(x), zero(g), zero(out)
    bytes(f!, shadows..., x, W, J, g, out)
    b = bytes(f!, shadows..., x, W, J, g, out)
    expected = [sum(2 * (W[i] * exp(x[k]))^2 for i in 1:n if J[i] == k) for k in 1:5]
    println("REPRO ", f!, " n=", n, ": ", b, " B, gradient ", first(shadows) ≈ expected ? "right" : "WRONG")
end
