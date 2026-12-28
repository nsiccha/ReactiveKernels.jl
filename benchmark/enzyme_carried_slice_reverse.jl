# Enzyme-only reproducer: Reverse through a loop that carries a vector, takes a slice of it and
# joins the slice and a number by a loop. On Julia 1.12.7 with forced bounds checks, as `Pkg.test`
# has them, the process ends with signal 11 once there are two passes: inside of the derivative,
# in the `memmove` of the slice, or at a later request for memory. It can also hang after that.
#
#     julia --check-bounds=yes --project=<environment with Enzyme> benchmark/enzyme_carried_slice_reverse.jl
#
# Dies with registered Enzyme 0.13.234 and 0.13.235 and with `dogfood` 6fc9e4db (0.13.228) and
# 450d6d98 (0.13.234). Without the flag, and on Julia 1.10.14 with it, no run died and every
# slope was right. With the flag on 1.12.7 these are right as well: Julia's `vcat` in place of
# `joined`, a slice that a loop copies, a loop that fills a vector of the slice's length, a slice
# of the input `q` in every pass, and two passes without a loop.
# Enzyme report julia-1-12-rever-a8a92e5a.
using Enzyme, Test

function joined(a, b)
    n = length(a)
    out = Vector{Float64}(undef, n + 1)
    for i in 1:n
        @inbounds out[i] = a[i]
    end
    @inbounds out[n + 1] = b
    out
end

function carried(q, y)
    x = copy(q)
    for t in eachindex(y)
        x = joined(x[2:end], q[1] * y[t])
    end
    sum(x)
end

# Damage that the derivative leaves shows at a later request for memory: ask for many small arrays.
function ask_for_memory()
    kept = [zeros(UInt8, 8k) for k in 0:48 for _ in 1:150]
    GC.gc(false)
    all(v -> all(iszero, v), kept)
end

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), " from ", pkgdir(Enzyme))
@testset "$(length(y)) passes, $(length(q)) entries" for q in ([0.7], [0.7, 0.2, -0.1]),
    y in ([0.5], [0.5, 0.3], [0.5, 0.3, 0.2])
    # The vector shifts by one entry per pass, so entry k of `q` remains if k > length(y).
    new = min(length(y), length(q))
    right = [Float64(k > length(y)) for k in eachindex(q)]
    right[1] += sum(y[end-new+1:end])
    for _ in 1:20
        slope = zero(q)
        autodiff(Reverse, Const(carried), Active, Duplicated(q, slope), Const(y))
        @test ask_for_memory()
        @test slope ≈ right
    end
end
