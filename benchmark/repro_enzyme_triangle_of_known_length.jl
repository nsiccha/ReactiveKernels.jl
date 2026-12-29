# Standalone CPU reproducer: only Enzyme is required.
#
# A sum of squares over the rows of a triangle: for r in 1:k, the square of the
# sum over c in r:k of one term for each number `x[p[c]]` of a tuple. Its slopes are
# known exactly. The first three functions compare the length of the tuple with `k`
# first, so the compiler knows how often the loops run and writes them out.
#
# With registered Enzyme 0.13.240 and 0.13.242:
# - on Julia 1.12.7 the slopes are wrong without an error for 6 numbers in
#   `differences`, for 5 in `weighted` and for 4 in `stored_fit`: exactly the products
#   with `c >= r + 2` are missing. All other lengths from 1 to 10 are right, and so are
#   `unchecked` and `looked_up_once`;
# - on Julia 1.12.7 with `--check-bounds=yes` everything is right (0.13.242). `Pkg.test`
#   sets that flag, so a test that it runs does not find the fault;
# - on Julia 1.10 everything is right (0.13.240 on 1.10.12, 0.13.242 on 1.10.14).
# Enzyme's `dogfood` line gives everything right on Julia 1.10.12 and 1.12.7 (`450d6d98`).
#
#   julia --project=<environment with Enzyme> repro_enzyme_triangle_of_known_length.jl
using Enzyme

struct Triangle
    k::Int
    M::Matrix{Float64}      # weights, upper triangular
    p::Vector{Int}          # the order of the numbers
    h::Vector{Float64}
    l::Vector{Float64}
end
checked(a, x) = length(x) == a.k || error("another length")

function differences(a, x)
    checked(a, x)
    total = 0.0
    for r in 1:a.k
        u = 0.0
        for c in r:a.k
            p = @inbounds a.p[c]
            u += @inbounds x[p] - a.h[p]
        end
        total += u * u
    end
    total
end
function weighted(a, x)
    checked(a, x)
    total = 0.0
    for r in 1:a.k
        u = 0.0
        for c in r:a.k
            p = @inbounds a.p[c]
            u += @inbounds a.M[r, c] * (x[p] - a.h[p])
        end
        total += u * u
    end
    total
end
# As ReactiveKernels had it for a stored least-squares fit up to 0.2.444: a number of
# the tuple is found by walking through it.
walk(x::Tuple{Any}, j) = first(x)
walk(x::Tuple, j) = j <= 1 ? first(x) : walk(Base.tail(x), j - 1)
@inline function rows(a, entry::F) where {F}
    k = a.k
    total = 0.0
    for r in 1:k
        u = 0.0
        for c in r:k
            p = @inbounds a.p[c]
            d = (entry(p) - @inbounds(a.h[p])) - @inbounds(a.l[p])
            u += @inbounds(a.M[r, c]) * d
        end
        total += u * u
    end
    total
end
stored_fit(a, x) = (checked(a, x); rows(a, j -> walk(x, j)))
# The same without the comparison in front, and with each number looked up once.
unchecked(a, x) = rows(a, j -> walk(x, j))
function looked_up_once(a, x::NTuple{K,Float64}) where {K}
    checked(a, x)
    d = ntuple(c -> (p = a.p[c]; (x[p] - a.h[p]) - a.l[p]), Val(K))
    total = 0.0
    for r in 1:K
        u = 0.0
        for c in r:K
            u += @inbounds a.M[r, c] * d[c]
        end
        total += u * u
    end
    total
end

# The exact slopes of the products that `keep` holds.
function slopes(a, x, weights, l; keep = (r, c) -> true)
    k = a.k
    d = [big(x[p]) - a.h[p] - l[p] for p in a.p]
    g = zeros(BigFloat, k)
    for r in 1:k
        u = sum(weights[r, c] * d[c] for c in r:k)
        for c in r:k
            keep(r, c) && (g[a.p[c]] += 2u * weights[r, c])
        end
    end
    g
end
same(g, w) = all(i -> isfinite(g[i]) && abs(g[i] - w[i]) <= 1e-10 * max(1, abs(w[i])), eachindex(w))

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), " from ", pathof(Enzyme))
for f in (differences, weighted, stored_fit, unchecked, looked_up_once)
    wrong, two_right_missing, example = Int[], true, ""
    for k in 1:10
        M = [r <= c ? 0.6 + sin(1.3r + 2.1c) : 0.0 for r in 1:k, c in 1:k]
        h, l = [0.1j - 0.05j^2 for j in 1:k], [1e-3j for j in 1:k]
        x = ntuple(j -> 0.41 - 0.17j + 0.05j^2, k)
        weights = f === differences ? [Float64(r <= c) for r in 1:k, c in 1:k] : M
        left = f in (differences, weighted) ? zeros(k) : l
        for p in unique([collect(1:k), collect(k:-1:1), collect(circshift(1:k, 1))])
            a = Triangle(k, M, p, h, l)
            g = collect(autodiff(Reverse, Const(f), Active, Const(a), Active(x))[1][2])
            w = slopes(a, x, weights, left)
            same(g, w) && continue
            k in wrong || push!(wrong, k)
            two_right_missing &= same(g, slopes(a, x, weights, left; keep = (r, c) -> c < r + 2))
            isempty(example) && (example = string(round.(g; digits = 3), " for ", round.(Float64.(w); digits = 3)))
        end
    end
    println(rpad(nameof(f), 15), isempty(wrong) ? "right at 1 to 10" :
        "WRONG at $(join(wrong, ", ")): $example; " *
        (two_right_missing ? "exactly the products with c >= r + 2 are missing" : "other slopes are wrong too"))
end
