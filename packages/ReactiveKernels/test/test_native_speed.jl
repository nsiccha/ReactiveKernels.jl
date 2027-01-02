module NativeSpeedTests
# A kernel is not clearly slower than the same expression in plain Julia. One
# case for each kind of expression the stable rewrites change (log, log1p, exp,
# division, powers, square roots), of one number and of every entry, and one
# for each slow kernel found so far. Values are compared as well.
#
# Both sides run on this machine in turn, and the least of many short samples
# counts, so other work on the machine slows neither side alone. A case fails
# only if every one of several attempts finds it slower than `LIMIT` times.
using ReactiveKernels, MutatingFunctions, LogExpFunctions, LinearAlgebra, Test

const LIMIT = 1.6
const SINK, ARRAY_SINK = Ref(0.0), Ref{Any}(nothing)
keep(x::Float64) = (SINK[] = x; nothing)
keep(x) = (ARRAY_SINK[] = x; nothing)
# Not inlined: the compiler takes work that every call repeats out of a loop.
@noinline called(f::F, args::Vararg{Any,N}) where {F,N} = f(args...)
@noinline function sample(f::F, args::Vararg{Any,N}) where {F,N}
    start = time_ns()
    for _ in 1:10
        keep(called(f, args...))
    end
    time_ns() - start
end
function ratio(f, plain, args...)
    a = b = typemax(UInt64)
    for _ in 1:60
        a = min(a, sample(f, args...))
        b = min(b, sample(plain, args...))
    end
    a / b
end
least_ratio(f, plain, args...) = begin
    r = Inf
    for _ in 1:8
        r = min(r, ratio(f, plain, args...))
        r <= LIMIT && break
    end
    r
end

const CASES = Tuple{String,Any,Any}[]
# `ex` of the numbers `s`, `t` and the vectors `x` (both signs), `y` (positive).
macro case(ex)
    k, f = gensym(:kernel), gensym(:plain)
    esc(quote
        @kernel $k(s::Float64, t::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
            r = $ex
            total::Float64 = sum(r)
            return total
        end
        $f(s, t, x, y) = sum($ex)
        push!(CASES, ($(string(ex)), $k, $f))
    end)
end
# One number beside a vector: its function runs once.
@case x ./ exp(s)
@case x ./ (3 * exp(s))
@case x ./ exp(s) .^ 2
@case x ./ sqrt(exp(s))
@case x .* exp(s) .^ -1
@case x .* inv.(exp(s))
@case x .* sqrt.(exp(s))
@case x .* (exp(s) .- 1)
@case logistic(s) .* x .+ (1 .- logistic(s)) .* y
@case x .* log.(logistic(s)) .+ y .* log1p.(.-logistic(s))
@case x .- log(1 + exp(s))
@case x .- log(exp(s) + exp(t))
# Every entry its own.
@case log.(exp.(x))
@case log1p.(exp.(x))
@case log.(1 .- exp.(.-y))
@case log.(exp.(x) .+ exp.(y))
@case y ./ exp.(x)
@case exp.(x) .- 1
@case 1 .- logistic.(x)
@case y .* (1 .- exp.(x))
@case exp.(x) .^ 2
@case sqrt.(exp.(x))
@case x ./ (2 .* exp.(y))

# Plates: a cell over matrices, and one that reads a group's entry.
@kernel plate_matrices(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    cells = plate(A, B) do a, b
        (a - b)^2
    end
    total = sum(cells)
    return total
end
function plain_matrices(A, B)
    total = 0.0
    @inbounds @simd for i in eachindex(A, B)
        total += (A[i] - B[i])^2
    end
    total
end

# A whole-number exponent.
@kernel whole_number(s::Int, x::Vector{Float64}) = begin
    r = x ./ exp(s)
    total = sum(r)
    return total
end
@kernel whole_number_plate(s::Int, x::Vector{Float64}) = begin
    scale = exp(s)
    r = plate(x) do xi
        xi / scale
    end
    total = sum(r)
    return total
end
plain_whole_number(s, x) = sum(x ./ exp(s))

@testset "a whole-number exponent" begin
    x = [sin(3i) for i in 1:1000]
    for kernel in (whole_number, whole_number_plate)
        for k in (prepare(kernel), prepare_nonallocating(kernel, 2, x))
            @test k(2, x) ≈ plain_whole_number(2, x) rtol = 1e-12
            @test least_ratio(k, plain_whole_number, 2, x) < LIMIT
        end
    end
end

# A scan whose steps divide by one scale.
@kernel scan_scale(y::Vector{Float64}, phi::Float64, u::Float64) = begin
    sigma = exp(u)
    z = scan(y; init = 0.0) do previous, yt
        r = (yt - phi * previous) / sigma
        (yt, r)
    end
    total = sum(abs2, z)
    return total
end
function plain_scan_scale(y, phi, u)
    sigma = exp(u)
    previous = total = 0.0
    for yt in y
        total += abs2((yt - phi * previous) / sigma)
        previous = yt
    end
    total
end

@testset "a scan with one scale" begin
    y = [sin(3i) for i in 1:1000]
    for k in (prepare(scan_scale), prepare_nonallocating(scan_scale, y, 0.5, 0.1))
        for u in (0.1, -3.0, 700.0, -300.0)
            @test k(y, 0.5, u) ≈ plain_scan_scale(y, 0.5, u) rtol = 1e-12
        end
        @test k(Float64[], 0.5, 0.1) == 0.0
        @test least_ratio(k, plain_scan_scale, y, 0.5, 0.1) < LIMIT
    end
end

# A scale per group: one exponential per group, not one per observation.
@kernel group_scale(y::Vector{Float64}, g::Vector{Int}, u::Vector{Float64}) = begin
    sigma = exp.(u)
    s = sigma[g]
    cells = plate(y, s) do yi, si
        -abs(yi) * si
    end
    total = sum(cells)
    return total
end
function plain_group_scale(y, g, u)
    sigma = exp.(u)
    total = 0.0
    @inbounds @simd for i in eachindex(y, g)
        total += -abs(y[i]) * sigma[g[i]]
    end
    total
end
@testset "a scale per group, $groups groups" for groups in (3, 50, 2000)
    y, u = [sin(3i) for i in 1:1000], [cos(i) / 2 for i in 1:groups]
    g = [mod1(7i, groups) for i in 1:1000]
    for k in (prepare(group_scale), prepare_nonallocating(group_scale, y, g, u))
        @test k(y, g, u) ≈ plain_group_scale(y, g, u) rtol = 1e-12
        @test least_ratio(k, plain_group_scale, y, g, u) < LIMIT
        @test_throws BoundsError k(y, fill(groups + 1, 1000), u)
    end
    k = prepare_nonallocating(group_scale, y, g, u)
    k(y, g, u)
    @test (@allocated k(y, g, u)) <= 16
end

# A law whose arguments each row reads from its group.
@kernel row_law(y::Float64, mu::Float64, s::Float64) = begin
    ls = log(s)
    return -ls - 0.5 * ((y - mu) / s)^2
end
@kernel row_location(y::Vector{Float64}, g::Vector{Int}, a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    cells = plate(y, g) do yi, gi
        row_law(yi, a[gi], s)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel row_line(y::Vector{Float64}, g::Vector{Int}, a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    cells = plate(y, g) do yi, gi
        row_law(yi, a[gi] + b[gi] * yi, s)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel row_named(y::Vector{Float64}, g::Vector{Int}, a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    mu = a[g]
    cells = plate(y, mu) do yi, mi
        row_law(yi, mi, s)
    end
    total::Float64 = sum(cells)
    return total
end
plain_law(y, mu, s, ls) = -ls - 0.5 * ((y - mu) / s)^2
function plain_rows(f::F, y, g, a, b, s) where {F}
    ls, total = log(s), 0.0
    @inbounds @simd for i in eachindex(y, g)
        total += plain_law(y[i], f(a, b, y[i], g[i]), s, ls)
    end
    total
end
plain_location(args...) = plain_rows((a, b, y, g) -> @inbounds(a[g]), args...)
plain_line(args...) = plain_rows((a, b, y, g) -> @inbounds(a[g] + b[g] * y), args...)
@testset "a law over the rows' groups: $name" for (name, spec, plain) in (
        ("location", row_location, plain_location), ("line", row_line, plain_line),
        ("location gathered first", row_named, plain_location))
    y, a, b, s = [sin(3i) for i in 1:1000], cos.(1.0:20), sin.(1.0:20), 0.7
    g = [mod1(7i, 20) for i in 1:1000]
    for k in (prepare(spec), prepare_nonallocating(spec, y, g, a, b, s))
        @test k(y, g, a, b, s) ≈ plain(y, g, a, b, s) rtol = 1e-12
        @test least_ratio(k, plain, y, g, a, b, s) < LIMIT
    end
end

# The same law with a Boolean column.
@kernel row_flags(y::Vector{Float64}, x::Vector{Bool}, a::Float64, b::Float64, s::Float64) = begin
    cells = plate(y, x) do yi, xi
        row_law(yi, a + b * xi, s)
    end
    total::Float64 = sum(cells)
    return total
end
function plain_flags(y, x, a, b, s)
    ls, total = log(s), 0.0
    @inbounds @simd for i in eachindex(y, x)
        total += plain_law(y[i], a + b * x[i], s, ls)
    end
    total
end
@testset "a law over a Boolean column" begin
    args = ([sin(3i) for i in 1:1000], [isodd(i ÷ 3) for i in 1:1000], 0.1, 0.2, 0.7)
    for k in (prepare(row_flags), prepare_nonallocating(row_flags, args...))
        @test k(args...) ≈ plain_flags(args...) rtol = 1e-12
        @test least_ratio(k, plain_flags, args...) < LIMIT
    end
end

# A matrix with one scale per row: one exponential per row.
@kernel matrix_divided(Y::Matrix{Float64}, m::Float64, u::Vector{Float64}) = begin
    sigma = exp.(u)
    Z = (Y .- m) ./ sigma
    total = sum(abs2, Z)
    return total
end
@kernel matrix_scaled(Y::Matrix{Float64}, m::Float64, u::Vector{Float64}) = begin
    sigma = exp.(u)
    Z = sigma .* (Y .- m)
    total = sum(abs2, Z)
    return total
end
plain_divided(Y, m, u) = (sigma = exp.(u); sum(abs2, (Y .- m) ./ sigma))
plain_scaled(Y, m, u) = (sigma = exp.(u); sum(abs2, sigma .* (Y .- m)))
@testset "a matrix with one scale per row: $name" for (name, spec, plain) in (
        ("divided", matrix_divided, plain_divided), ("multiplied", matrix_scaled, plain_scaled))
    Y, u = [sin(i + 7j) for i in 1:40, j in 1:50], [cos(i) for i in 1:40]
    for k in (prepare(spec), prepare_nonallocating(spec, Y, 0.3, u))
        @test k(Y, 0.3, u) ≈ plain(Y, 0.3, u) rtol = 1e-12
        @test k(Y[1:1, :], 0.3, u) ≈ plain(Y[1:1, :], 0.3, u) rtol = 1e-12
        @test k(Y[:, 1:0], 0.3, u) == 0
        @test_throws DimensionMismatch k(Y, 0.3, u[1:39])
        @test least_ratio(k, plain, Y, 0.3, u) < LIMIT
    end
    k = prepare_nonallocating(spec, Y, 0.3, u)
    k(Y, 0.3, u)
    @test (@allocated k(Y, 0.3, u)) <= 16
end

# Running sums and products along the rows of a table, in one loop with `hcat`:
# ordered vectors, one in each row, and what is left of an effect by start day
# (row) and lag (column). Plain Julia goes down the columns of tables it reuses.
@kernel ordered_rows(U::Matrix{Float64}, y::Vector{Float64}) = begin
    v = cumsum(hcat(U[:, 1:1], exp.(U[:, 2:end])); dims = 2)
    r = v .- y
    total = sum(r)
    return total
end
@kernel left_by_lag(h::Vector{Float64}, k::Float64, W::Matrix{Int}, w::Matrix{Float64}) = begin
    S = cumprod(1.0 .- h[W]; dims = 2)
    P = hcat(ones(size(W, 1)), cumprod(1.0 .- k .* S; dims = 2))
    t = w .* P
    total = sum(t)
    return total
end
function running!(op::F, b, a) where {F}
    @inbounds for j in axes(a, 2)
        @simd for i in axes(a, 1)
            b[i, j] = j == 1 ? a[i, j] : op(b[i, j-1], a[i, j])
        end
    end
    b
end
struct PlainRunning
    a::Matrix{Float64}
    b::Matrix{Float64}
    c::Matrix{Float64}
end
PlainRunning(m, n) = PlainRunning(zeros(m, n), zeros(m, n), zeros(m, n + 1))
function (plain::PlainRunning)(U, y)
    (; a, b) = plain
    @views a[:, 1] .= U[:, 1]
    @views a[:, 2:end] .= exp.(U[:, 2:end])
    running!(+, b, a)
    b .-= y
    sum(b)
end
function (plain::PlainRunning)(h, k, W, w)
    (; a, b, c) = plain
    @inbounds for i in eachindex(a, W)
        a[i] = 1.0 - h[W[i]]
    end
    running!(*, b, a)
    a .= 1.0 .- k .* b
    running!(*, b, a)
    @views c[:, 1] .= w[:, 1]
    @views c[:, 2:end] .= w[:, 2:end] .* b
    sum(c)
end
# Counted inside a function: a call whose arguments change type from one case to
# the next makes an object of the number among them on Julia 1.10.
bytes_of(f::F, args::Vararg{Any,N}) where {F,N} = @allocated f(args...)
@testset "running sums and products along rows, $m rows" for m in (8, 295, 1024)
    U, y = [sin(3i + j) for i in 1:m, j in 1:4], [cos(5i) for i in 1:m]
    h = [0.01 + 0.002d for d in 1:9]
    W, w = [mod1(i + j, 9) for i in 1:m, j in 1:27], [1.0 + cos(i * j) / 4 for i in 1:m, j in 1:28]
    for (spec, plain, args) in ((ordered_rows, PlainRunning(m, 4), (U, y)),
                                (left_by_lag, PlainRunning(m, 27), (h, 0.3, W, w)))
        k = prepare_nonallocating(spec)
        @test any(op -> op isa ReactiveKernels._SweepStep, k.callables)
        @test k(args...) ≈ plain(args...) rtol = 1e-13
        @test least_ratio(k, plain, args...) < 2
        @test bytes_of(k, args...) <= 16
    end
end

# What the cells share in a branch's condition or under an adjoint runs once.
@kernel shared_condition(y::Vector{Float64}, theta::Vector{Float64}) = begin
    cells = plate(y) do yi
        yi > sum(abs2, theta) ? log(yi) : yi
    end
    total::Float64 = sum(cells)
    return total
end
plain_condition(y, theta) = (c = sum(abs2, theta); sum(yi > c ? log(yi) : yi for yi in y))
@kernel shared_adjoint(X::Matrix{Float64}, raw::Vector{Float64}, s::Float64) = begin
    cells::Vector{Float64} = plate(eachcol(X)) do x
        (raw .* exp(s))' * x
    end
    total = sum(cells)
    return total
end
plain_adjoint(X, raw, s) = (w = raw .* exp(s); t = 0.0; (for x in eachcol(X); t += dot(w, x); end); t)
# A vector's plate read by a matrix's plate runs once per entry of the vector.
@kernel plate_scales(u::Vector{Float64}, Y::Matrix{Float64}) = begin
    s = plate(u) do ui
        exp(ui)
    end
    cells = plate(Y, s) do yi, si
        yi / si
    end
    total::Float64 = sum(cells)
    return total
end
plain_plate_scales(u, Y) = (s = exp.(u); t = 0.0; for j in axes(Y, 2); @inbounds @simd for i in axes(Y, 1); t += Y[i, j] / s[i]; end; end; t)
@testset "work the cells share: $name" for (name, spec, plain, args) in (
        ("condition", shared_condition, plain_condition, ([1.5 + sin(3i) for i in 1:500], [cos(i) / 10 for i in 1:100])),
        ("adjoint", shared_adjoint, plain_adjoint, ([sin(i + 7j) for i in 1:50, j in 1:100], cos.(1.0:50), 0.3)),
        ("vector plate", plate_scales, plain_plate_scales, (cos.(1.0:40), [sin(i + 7j) for i in 1:40, j in 1:50])))
    for k in (prepare(spec), prepare_nonallocating(spec, args...))
        @test k(args...) ≈ plain(args...) rtol = 1e-12
        @test least_ratio(k, plain, args...) < 2
    end
end

# The cells' product runs once, not once for each strip of the scan.
@kernel weighted_path(x::Vector{Float64}, M::Matrix{Float64}, v::Vector{Float64}) = begin
    xs = plate(x) do xi
        w = sum(M * v)
        xi * w
    end
    path = scan(xs; init = 0.0) do c, u
        n = 0.9c + u
        (n, n)
    end
    return path
end
function plain_path(x, M, v)
    w, c, out = sum(M * v), 0.0, similar(x)
    for i in eachindex(x)
        c = 0.9c + x[i] * w
        out[i] = c
    end
    out
end
@testset "a plate that feeds a scan" begin
    args = (sin.(1.0:2000), [cos(i + 3j) for i in 1:100, j in 1:100], cos.(1.0:100))
    for k in (prepare(weighted_path), prepare_nonallocating(weighted_path, args...))
        @test k(args...) ≈ plain_path(args...) rtol = 1e-12
        @test least_ratio(k, plain_path, args...) < 2
    end
end

# Shared work inside a statement runs once for all positions and all cells.
@kernel shared_solve(S::Matrix{Float64}, b::Vector{Float64}) = begin
    y::Vector{Float64} = cholesky(Symmetric(S)) \ b
end
@kernel shared_terms(x::Float64, s::Float64) = begin
    y::Float64 = x * exp(-s) + log1p(exp(s))
end
@testset "shared work of a vectorized kernel" begin
    S = [(i == j) * 60 + sin(i * j) + sin(j * i) for i in 1:60, j in 1:60]
    b = [cos(i + 3j) for i in 1:60, j in 1:64]
    k = vectorize(prepare(shared_solve); batched = :b)
    plain(S, b) = cholesky(Symmetric(S)) \ b
    @test k(S, b) ≈ plain(S, b) rtol = 1e-12
    @test isempty(k(S, b[:, 1:0]))
    @test least_ratio(k, plain, S, b) < 4
    x = sin.(1.0:1000)
    summed = plate(shared_terms; have = (:x, :s), want = :y, batched = :x)
    terms(x, s) = (a = exp(-s); c = log1p(exp(s)); t = 0.0; (@inbounds @simd for i in eachindex(x); t += x[i] * a + c; end); t)
    @test summed(x, 0.3) ≈ terms(x, 0.3) rtol = 1e-12
    @test least_ratio(summed, terms, x, 0.3) < LIMIT
    cells = plate(shared_terms; have = (:x, :s), want = :y, batched = :x, reduce = nothing)
    @test cells(x, 0.3) ≈ x .* exp(-0.3) .+ log1p(exp(0.3)) rtol = 1e-12
    # Arguments of any other shape broadcast as before.
    both = plate(shared_terms; have = (:x, :s), want = :y, batched = (:x, :s), reduce = nothing)
    want(x, s) = x .* exp.(.-s) .+ log1p.(exp.(s))
    X = [sin(i + 5j) for i in 1:4, j in 1:3]
    for (a, b) in ((X, X), (X, X[:, 1]), (X, 0.3), (X[:, 1:1], X[1:1, :]), (0.2, X), (view(X, 1:2:3, :), X[1:2, :]),
                   (Tuple(X[:, 1]), X[:, 2]), (X[:, 1:0], 0.3), (fill(0.2), fill(0.3)))
        @test size(both(a, b)) == size(want(a, b)) && all(isapprox.(both(a, b), want(a, b); rtol = 1e-12))
        @test plate(shared_terms; have = (:x, :s), want = :y, batched = (:x, :s))(a, b) ≈ sum(want(a, b)) rtol = 1e-12
    end
end

# A child kernel in `mapreduce` was looked up again for every element.
@kernel folded_child(x::Float64) = exp(-x) + x^2
@kernel folded_terms(xs::Vector{Float64}) = begin
    total = mapreduce(folded_child, +, xs)
    return total
end
@testset "a kernel in mapreduce" begin
    xs = [sin(3i) for i in 1:1000]
    plain(xs) = mapreduce(x -> exp(-x) + x^2, +, xs)
    for k in (prepare(folded_terms), prepare_nonallocating(folded_terms, xs))
        @test k(xs) ≈ plain(xs) rtol = 1e-12
        @test least_ratio(k, plain, xs) < LIMIT
    end
end

# A matrix joined from columns is written down its columns. The kernel adds up
# the matrix it keeps, which `plain_joined!` does as well.
@kernel joined_columns(X::Matrix{Float64}, w::Vector{Float64}) = begin
    P = hcat(ones(size(X, 1)), X)
    Z = P .* w
    total = sum(Z)
    return total
end
function plain_joined!(Z, X, w)
    @inbounds for j in axes(Z, 2)
        @simd for i in axes(Z, 1)
            Z[i, j] = (j == 1 ? 1.0 : X[i, j - 1]) * w[i]
        end
    end
    sum(Z)
end
@testset "a matrix joined from columns, $n rows" for n in (300, 10_000)
    X, w = [sin(i + 7j) for i in 1:n, j in 1:8], [cos(i) for i in 1:n]
    Z = zeros(n, 9)
    plain(X, w) = plain_joined!(Z, X, w)
    k = prepare_nonallocating(joined_columns, X, w)
    @test k(X, w) == plain(X, w) == prepare(joined_columns)(X, w)
    @test least_ratio(k, plain, X, w) < LIMIT
end

# With its matrix bound, a solve inside an expression runs once.
@kernel bound_solve(theta::Vector{Float64}, K::Matrix{Float64}, y::Vector{Float64}) = begin
    v = dot(theta, K \ y)
end
@kernel bound_products(theta::Vector{Float64}, K::Matrix{Float64}, y::Vector{Float64}) = begin
    v = dot(theta, (K' * K) * theta) - 2 * dot(theta, K' * y)
end
@testset "bound matrix work inside an expression" begin
    K, y, theta = [sin(i * j) + 50 * (i == j) for i in 1:50, j in 1:50], cos.(1.0:50), sin.(1.0:50)
    solved, gram, moment = K \ y, K' * K, K' * y
    plain_solve(theta) = dot(theta, solved)
    plain_products(theta) = dot(theta, gram * theta) - 2 * dot(theta, moment)
    for (spec, plain) in ((bound_solve, plain_solve), (bound_products, plain_products))
        k = prepare(spec; bound = (; K, y))
        @test k(theta) ≈ plain(theta) rtol = 1e-10
        @test prepare(spec)(theta, K, y) ≈ plain(theta) rtol = 1e-10
        # The solve took thousands of times as long as the product with its result.
        @test least_ratio(k, plain, theta) < 5
    end
end

# A costly vector that is read again for each row of a plate or each column of
# a matrix is computed once, and a mapped sum over one axis makes no matrix.
@kernel nested_weights(x::Vector{Float64}, logw::Vector{Float64}, c::Vector{Float64}) = begin
    w = exp.(logw)
    rows = plate(x) do xi
        parts = plate(w, c) do wk, ck
            wk * abs2(xi - ck)
        end
        sum(parts)
    end
    total = sum(rows)
end
@kernel nested_dotted(x::Vector{Float64}, logw::Vector{Float64}, c::Vector{Float64}) = begin
    w = exp.(logw)
    rows = plate(x) do xi
        sum(w .* abs2.(xi .- c))
    end
    total = sum(rows)
end
@kernel nested_given(x::Vector{Float64}, w::Vector{Float64}, c::Vector{Float64}) = begin
    rows = plate(x) do xi
        sum(w .* abs2.(xi .- c))
    end
    total = sum(rows)
end
plain_weights(x, logw, c) = (w = exp.(logw); s = 0.0; for xi in x, k in eachindex(w); s += w[k] * abs2(xi - c[k]); end; s)
@kernel scaled_rows(Y::Matrix{Float64}, L::Matrix{Float64}, logs::Vector{Float64}) = begin
    tau = exp.(logs)
    r = tau .* L
    lp = plate(Y, r) do yi, ri
        abs2(yi - ri)
    end
    total = sum(lp)
end
plain_scaled(Y, L, logs) = (r = exp.(logs) .* L; s = 0.0; for i in eachindex(Y); s += abs2(Y[i] - r[i]); end; s)
@kernel row_scales(Y::Matrix{Float64}, logs::Vector{Float64}) = begin
    s = exp.(logs)
    lp = plate(Y, s) do yi, si
        abs2(yi) * si
    end
    total = sum(lp)
end
plain_row_scales(Y, logs) = (s = exp.(logs); t = 0.0; for j in axes(Y, 2), i in axes(Y, 1); t += abs2(Y[i, j]) * s[i]; end; t)
@kernel row_squares(X::Matrix{Float64}) = begin
    s = sum(abs2, X; dims = 2)
end
@kernel column_distances(X::Matrix{Float64}, m::Vector{Float64}) = begin
    s = sum(abs2, X .- m; dims = 1)
end
@kernel centered_rows(X::Matrix{Float64}, m::Matrix{Float64}) = begin
    s = sum(abs2, X .- m; dims = 2)
end
@kernel matrix_column_distances(X::Matrix{Float64}, m::Matrix{Float64}) = begin
    s = sum(abs2, X .- m; dims = 1)
end
# Count the returned matrix on the allocating side, but no matrix of differences.
function plain_matrix_column_distances(X, m)
    out = Matrix{Float64}(undef, 1, size(X, 2))
    @inbounds for j in axes(X, 2)
        s = 0.0
        @simd for i in axes(X, 1)
            s += abs2(X[i, j] - m[i, j])
        end
        out[1, j] = s
    end
    out
end
function plain_column_distances(X, m)
    out = Matrix{Float64}(undef, 1, size(X, 2))
    @inbounds for j in axes(X, 2)
        s = 0.0
        @simd for i in axes(X, 1)
            s += abs2(X[i, j] - m[i])
        end
        out[1, j] = s
    end
    out
end
function plain_centered_rows(X, m)
    out = zeros(size(X, 1), 1)
    @inbounds for j in axes(X, 2)
        @simd for i in axes(X, 1)
            out[i] += abs2(X[i, j] - m[1, j])
        end
    end
    out
end
# Timed only with normal bounds checks. With --check-bounds=yes the time depends
# on which checks the compiler can settle before a loop. It settles those of
# the plain column loop on Julia 1.10, but not those of Base's reduction, which
# the kernel calls to add in Julia's order.
@testset "squared differences along an axis: $name" for (name, spec, plain, (n, c), m, d) in (
        ("columns", column_distances, plain_column_distances, (1000, 50), cos.(1:1000), 1),
        ("short columns of two matrices", matrix_column_distances, plain_matrix_column_distances, (3, 400),
         [cos(i + 2j) for i in 1:3, j in 1:400], 1),
        ("short columns and one column of offsets", matrix_column_distances, plain_column_distances, (3, 400),
         reshape(cos.(1:3), 3, 1), 1),
        ("rows", centered_rows, plain_centered_rows, (1000, 50), [cos(j) for _ in 1:1, j in 1:50], 2))
    X = [sin(i * j) for i in 1:n, j in 1:c]
    expected = sum(abs2, X .- m; dims = d)
    @test plain(X, m) ≈ expected rtol = 1e-12
    @testset "$preparation" for (preparation, k) in (
            ("prepare", prepare(spec)),
            ("prepare_nonallocating", prepare_nonallocating(spec, X, m)))
        @test k(X, m) == expected
        if Base.JLOptions().check_bounds != 1
            @test least_ratio(k, plain, X, m) < LIMIT
        end
        @test (@allocated Base.donotdelete(called(k, X, m))) < sizeof(X)
    end
end

@testset "a vector read again and again: $name" for (name, spec, plain, args) in (
        ("inner plate", nested_weights, plain_weights, (sin.(1:1000), cos.(1:20) ./ 3, sin.(1:20))),
        ("few rows", scaled_rows, plain_scaled, ([sin(i * j) for i in 1:10, j in 1:1000],
                                                 [cos(i + j) for i in 1:10, j in 1:1000], cos.(1:10) ./ 3)),
        ("one column", scaled_rows, plain_scaled, ([sin(i) for i in 1:1000, _ in 1:1],
                                                   [cos(i) for i in 1:1000, _ in 1:1], cos.(1:1000) ./ 3)),
        ("a scale per row, wide", row_scales, plain_row_scales, ([sin(i * j) for i in 1:50, j in 1:200], cos.(1:50) ./ 3)),
        ("a scale per row, long", row_scales, plain_row_scales, ([sin(i * j) for i in 1:1000, j in 1:10], cos.(1:1000) ./ 3)),
        ("a sum over one axis", row_squares, X -> sum(abs2, X; dims = 2), ([sin(i * j) for i in 1:2000, j in 1:50],)))
    na = prepare_nonallocating(spec, args...)
    for k in (prepare(spec), na)
        @test k(args...) ≈ plain(args...) rtol = 1e-12
        @test least_ratio(k, plain, args...) < LIMIT
    end
end
@testset "weights of a dotted sum in a cell" begin
    x, logw, c = sin.(1:1000), cos.(1:20) ./ 3, sin.(1:20)
    w = exp.(logw)
    for make in (prepare, spec -> prepare_nonallocating(spec, x, w, c))
        k, given = make(nested_dotted), make(nested_given)
        @test k(x, logw, c) ≈ plain_weights(x, logw, c) rtol = 1e-12
        # As fast as with the weights given: they are computed once.
        @test least_ratio((x, logw, w, c) -> k(x, logw, c), (x, logw, w, c) -> given(x, w, c), x, logw, w, c) < LIMIT
    end
end

# A plate of a reactive state whose cells also read a whole operand.
@kernel shares(x::Vector{Float64}, logs::Float64) = begin
    p::Vector{Float64} = plate(x) do xi
        xi * exp(logs) / sum(x)
    end
    total::Float64 = sum(p)
    return total
end
plain_shares!(p, x, logs) = (c = exp(logs); s = sum(x); p .= x .* c ./ s; sum(p))
@testset "a plate of a reactive state" begin
    x = [1.5 + sin(3i) for i in 1:10_000]
    p = similar(x)
    # `prepare_reactive` makes a new array for `p`, and so does its plain form.
    for (state, plain) in ((prepare_reactive(shares)(x, 0.3), (x, logs) -> plain_shares!(similar(x), x, logs)),
                           (prepare_reactive_nonallocating(shares)(x, 0.3), (x, logs) -> plain_shares!(p, x, logs)))
        update(x, logs) = (set!(state, shares.logs, logs); get!(state, shares.total))
        @test update(x, 0.4) ≈ plain(x, 0.4) rtol = 1e-12
        # The state's own bookkeeping, about a microsecond, counts too.
        @test least_ratio(update, plain, x, 0.5) < 3
        # A longer input, and one that lies in the slot's own memory.
        set!(state, shares.x, [x; x])
        @test get!(state, shares.total) ≈ exp(0.5) rtol = 1e-12
        previous = get!(state, shares.p)
        expected = copy(previous)
        set!(state, shares.x, previous)
        @test get!(state, shares.p) ≈ expected .* exp(0.5) ./ sum(expected) rtol = 1e-12
    end
end

@testset "a plate over matrices against a plain loop, $m rows" for (m, n) in ((100, 20), (4, 500))
    A, B = [sin(i * j) for i in 1:m, j in 1:n], [cos(i + j) for i in 1:m, j in 1:n]
    for k in (prepare(plate_matrices), prepare_nonallocating(plate_matrices, A, B))
        @test k(A, B) ≈ plain_matrices(A, B) rtol = 1e-12
        @test least_ratio(k, plain_matrices, A, B) < LIMIT
    end
end

@testset "speed against plain Julia" begin
    args = (0.3, 0.6, [sin(3i) for i in 1:1000], [1.5 + sin(5i) for i in 1:1000])
    @testset "$name" for (name, kernel, plain) in CASES
        want = plain(args...)
        for k in (prepare(kernel), prepare_nonallocating(kernel, args...))
            @test k(args...) ≈ want rtol = 1e-10
            @test least_ratio(k, plain, args...) < LIMIT
        end
    end
end
end
