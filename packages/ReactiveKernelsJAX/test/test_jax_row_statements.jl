module JAXRowStatementTests
# A plate over rows of different lengths that sums an inner plate runs only the entries
# that exist. One more statement per row, `mu = a + b * w`, made every row as long as
# the longest.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const Rows = Vector{V}
const X = [[0.5, 1.5, -0.25], [2.0], [0.75, 1.25]]
const Y = [[1.0, 0.5, 0.25], [-1.0], [0.0, 2.0]]
const W = [0.3, -0.6, 1.2]
const U = [0.4, -0.7]
const CASES = NamedTuple[]
check(name, kernel, args, have; data = have[2:end], grad = true) =
    push!(CASES, (; name, kernel, args, have, data, want = :total, grad))

@kernel offsets(u::V, x::Rows, y::Rows, w::V) = begin
    totals = plate(x, y, w, Ref(u)) do xs, ys, wi, u
        mu = u[1] + u[2] * wi
        terms = plate(xs, ys, mu) do xi, yi, m
            -0.5 * (yi - m * xi)^2
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
# Statements that read each other, and one that the inner plate does not read.
@kernel chained(u::V, x::Rows, y::Rows, w::V) = begin
    totals = plate(x, y, w, Ref(u)) do xs, ys, wi, u
        s = exp(u[2] * wi)
        twice = 2s
        mu = u[1] + twice
        terms = plate(xs, ys, mu, s) do xi, yi, m, s
            -0.5 * ((yi - m * xi) / s)^2 - log(s)
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
# A statement over the row itself.
@kernel centred(u::V, x::Rows, y::Rows) = begin
    totals = plate(x, y, Ref(u)) do xs, ys, u
        centre = u[1] * sum(xs)
        terms = plate(xs, ys, centre, u[2]) do xi, yi, c, b
            abs2(yi - b * (xi - c))
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
# A branch, which one row takes.
@kernel branched(u::V, x::Rows, w::V) = begin
    totals = plate(x, w, Ref(u)) do xs, wi, u
        mu = wi > 0 ? u[1] * log(wi) : u[2]
        terms = plate(xs, mu) do xi, m
            exp(m * xi)
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
# Statements that may throw.
@kernel logs(u::V, x::Rows, w::V) = begin
    totals = plate(x, w, Ref(u)) do xs, wi, u
        mu = u[1] * log(wi)
        terms = plate(xs, mu) do xi, m
            m * xi
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
# A row for each row: no number.
@kernel scaled_rows(u::V, x::Rows, w::V) = begin
    totals = plate(x, w, Ref(u)) do xs, wi, u
        scaled = (u[1] * wi) .* xs
        terms = plate(xs, scaled) do xi, s
            s * xi
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
for (name, k) in ("offsets" => offsets, "chained" => chained)
    check(name, k, (U, X, Y, W), (:u, :x, :y, :w))
    check("$name, an empty row", k, (U, [X; [V()]], [Y; [V()]], [W; 0.1]), (:u, :x, :y, :w))
    check("$name, rows of one length", k, (U, [[1.0, 2.0], [0.5, -1.0]], [[0.0, 1.0], [1.0, 2.0]], [0.2, 0.4]), (:u, :x, :y, :w))
    check("$name, one weight", k, (U, X, Y, [0.3]), (:u, :x, :y, :w))
    check("$name, weights that do not fit", k, (U, X, Y, [0.3, 0.1]), (:u, :x, :y, :w))
    check("$name, rows that do not fit", k, (U, X, [[1.0, 0.5, 0.25], [-1.0], [0.0, 2.0, 1.0]], W), (:u, :x, :y, :w))
end
check("a statement over the row", centred, (U, X, Y), (:u, :x, :y))
check("a branch", branched, (U, X, W), (:u, :x, :w))
check("logarithms", logs, (U, X, abs.(W)), (:u, :x, :w))
check("a negative weight", logs, (U, X, W), (:u, :x, :w))
check("a row per row", scaled_rows, (U, X, W), (:u, :x, :w))

@testset "statements of a row give Julia's results" begin
    rk_jax_test_cases(CASES)
end

@testset "$name runs only the entries of its rows" for (name, k, have) in (
        ("offsets", offsets, (:u, :x, :y, :w)), ("chained", chained, (:u, :x, :y, :w)),
        ("a branch", branched, (:u, :x, :w)))
    @test occursin("_rk_padded_row_sums(", split(jax_source(k; have, want = :total, data = have[2:end]).text, "\ndef kernel(")[2])
end

end
