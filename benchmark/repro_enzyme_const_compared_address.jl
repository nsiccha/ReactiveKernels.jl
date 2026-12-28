# Standalone CPU reproducer: only Enzyme is required.
#
# Native Enzyme reverse mode copies a `Const` array on every call when a varargs
# function holds it in one tuple with a `Duplicated` buffer, and a function that
# is not inlined compares the addresses of the two arrays' data. The gradient is
# right; the zero-filled copy is waste that grows with the array. Of several
# arrays compared, only the last one is copied.
#
# ReactiveKernels asks this before it fills a buffer again
# (`_replicated_aliases`): on Julia 1.10 `Base.mightalias` of two `Array`s
# compares their addresses. A gradient of a non-allocating kernel gets the
# kernel's data and its buffers in one tuple of contexts
# (`_ADNonAllocatingKernelCall`), so a helper that fills an array beside a
# named tuple of data copies the last array of the named tuple per gradient.
#
# Recorded on a Linux fleet host (x86_64), Julia 1.10.12, Enzyme `dogfood`
# 09ef422c with its declared libEnzyme, 2026-12-28:
#   called    144 B at n=10, 8128 B at n=1000
#   inlined   0 B, 0 B (the same comparison, inlined)
#   separate  0 B, 0 B (the data and the buffers as arguments of their own)
using Enzyme

@noinline apart(c, data) = pointer(c) != pointer(data[1]) && pointer(c) != pointer(data[2])
@inline apart_inlined(c, data) = pointer(c) != pointer(data[1]) && pointer(c) != pointer(data[2])
@noinline reuse(check::F, c, data) where {F} = check(c, data) ? c : zero(c)

function score(check::F, x, data, c) where {F}
    y = reuse(check, c, data)
    for i in eachindex(x)
        y[i] = data[1][i] + x[i]
    end
    sum(abs2, y)
end
called(x, contexts::Vararg{Any,N}) where {N} = score(apart, x, contexts[1], contexts[2][1])
inlined(x, contexts::Vararg{Any,N}) where {N} = score(apart_inlined, x, contexts[1], contexts[2][1])
separate(x, data, buffers) = score(apart, x, data, buffers[1])

function gradient!(f::F, dx, x, data, buffers, shadows) where {F}
    fill!(dx, 0)
    fill!(shadows[1], 0)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx), Const(data), Duplicated(buffers, shadows))
    nothing
end
bytes(f::F, dx, x, data, buffers, shadows) where {F} =
    @allocated gradient!(f, dx, x, data, buffers, shadows)

for f in (called, inlined, separate), n in (10, 1000)
    x, w = 2.0 .+ sin.(1:12), cos.(1:12)
    dx, data, buffers, shadows = zero(x), (w, ones(n)), (zeros(12),), (zeros(12),)
    bytes(f, dx, x, data, buffers, shadows)
    b = bytes(f, dx, x, data, buffers, shadows)
    println("REPRO ", f, " n=", n, ": ", b, " B, gradient ", dx ≈ 2 .* (w .+ x) ? "right" : "WRONG")
end
