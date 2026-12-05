# Column softmax of a dense matrix (`softmax(x; dims=1)`) at row counts from
# 2 to 64: the core package's one contiguous exponential pass against a loop
# per column, the loop it took before 0.1.527 for every row count but 4. Value,
# and reverse gradient of `sum(softmax(x; dims=1) .* w)` through Enzyme. Seven
# interleaved rounds per shape; the ratio columns are medians of per-round
# column-loop time over contiguous-pass time, above 1 where the pass is faster.
#   julia --project=<benchmark environment> benchmark/near_miss/softmax_rows.jl
# A caller that has defined its own `@b` (one that reads CPU time on a loaded
# host, say) is used as it is; otherwise Chairmarks provides it.
using ReactiveKernels, Enzyme, Printf, Random, Statistics
isdefined(@__MODULE__, Symbol("@b")) || @eval using Chairmarks
const RK = ReactiveKernels

# The per-column loop: one exponential loop per column, summed as it goes.
function column_loop(x::Matrix{T}) where {T}
    out = similar(x)
    rows, columns = size(x)
    for j in 1:columns
        m = @inbounds x[1, j]
        @inbounds for i in 2:rows
            m = max(m, x[i, j])
        end
        total = zero(T)
        @inbounds @simd for i in 1:rows
            value = RK._native_scalar_exp(x[i, j] - m)
            out[i, j] = value
            total += value
        end
        @inbounds @simd for i in 1:rows
            out[i, j] /= total
        end
    end
    out
end
contiguous(x) = RK._native_softmax(x; dims = 1)
function objective(f::F, x, w) where {F}
    p = f(x)
    s = zero(eltype(x))
    @inbounds @simd for i in eachindex(p, w)
        s += p[i] * w[i]
    end
    s
end
function gradient!(dx, f::F, x, w) where {F}
    fill!(dx, 0)
    Enzyme.autodiff(Enzyme.Reverse, Const(objective), Active, Const(f), Duplicated(x, dx), Const(w))
    nothing
end

println("type\trows\tentries\tcolumn loop value ns\tvalue ratio\tcolumn loop gradient ns\tgradient ratio\tsame")
for T in (Float64, Float32), entries in (2^10, 2^14, 2^17, 2^20), rows in (2, 3, 4, 5, 8, 16, 32, 64)
    x = T.(randn(MersenneTwister(rows), rows, entries ÷ rows))
    w = cos.(x)
    fs = (column_loop, contiguous)
    ds = (zero(x), zero(x))
    V = zeros(7, 2); G = zeros(7, 2)
    for r in 1:7, k in (isodd(r) ? (1, 2) : (2, 1))
        f, dx = fs[k], ds[k]
        V[r, k] = (@b $f($x) seconds = 0.01).time * 1e9
        G[r, k] = (@b gradient!($dx, $f, $x, $w) seconds = 0.01).time * 1e9
    end
    foreach((f, dx) -> gradient!(dx, f, x, w), fs, ds)
    same = contiguous(x) ≈ column_loop(x) && isapprox(ds[1], ds[2]; rtol = 100eps(T))
    @printf("%s\t%d\t%d\t%.0f\t%.2f\t%.0f\t%.2f\t%s\n", T, rows, entries, minimum(V[:, 1]),
        median(V[:, 1] ./ V[:, 2]), minimum(G[:, 1]), median(G[:, 1] ./ G[:, 2]), same)
    flush(stdout)
end
println("SOFTMAX-END")
