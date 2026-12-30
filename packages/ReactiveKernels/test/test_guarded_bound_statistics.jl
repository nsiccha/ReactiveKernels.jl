module GuardedBoundStatisticsTests
using ReactiveKernels, LinearAlgebra, Random, SparseArrays, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
import Enzyme
const RK = ReactiveKernels

@kernel guarded_rows(X::Matrix{Float64}, y::Vector{Float64},
                     beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        identity(normal(mi, sigma).logpdf(yi))
    end
    total::Float64 = sum(lp)
    return total
end
@kernel runtime_guarded_rows(X, y, beta, sigma) = begin
    mu = X * beta
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total = sum(lp)
    return total
end

function native_rows(X, y, beta, sigma)
    mu = X * beta
    sum(i -> -0.5 * log(2pi) - 0.5 * ((y[i] - mu[i]) / sigma)^2 - log(sigma),
        eachindex(y); init = 0.0)
end
nodes(ex::Expr) = 1 + sum(nodes, ex.args; init = 0)
nodes(ex::RK._PlateProgram) = nodes(ex.ast)
nodes(ex::RK._PlateCall) = nodes(RK._program_expression(ex.program))
nodes(ex) = 1

# A design matrix that counts its element reads.
struct CountingMatrix <: AbstractMatrix{Float64}
    data::Matrix{Float64}
    reads::Base.RefValue{Int}
end
Base.size(m::CountingMatrix) = size(m.data)
Base.getindex(m::CountingMatrix, i::Int, j::Int) = (m.reads[] += 1; m.data[i, j])

# A lazy design, `x * w' .+ c'` (`ones(n) * c'`), that computes its product from
# its vectors and refuses entrywise reads, as a basis operator may. It has full
# rank with two columns, so densified it would have usable statistics.
struct LowRankOperator <: AbstractMatrix{Float64}
    x::Vector{Float64}
    w::Vector{Float64}
    c::Vector{Float64}
end
Base.size(A::LowRankOperator) = (length(A.x), length(A.w))
Base.getindex(::LowRankOperator, ::Int, ::Int) = error("entrywise read of a LowRankOperator")
function LinearAlgebra.mul!(out::AbstractVector, A::LowRankOperator, v::AbstractVector)
    sw = sc = zero(promote_type(Float64, eltype(v)))
    for j in eachindex(A.w, A.c, v)
        sw += A.w[j] * v[j]
        sc += A.c[j] * v[j]
    end
    for i in eachindex(out, A.x)
        out[i] = A.x[i] * sw + sc
    end
    out
end
function LinearAlgebra.mul!(out::AbstractVector, At::Adjoint{Float64,LowRankOperator},
                            v::AbstractVector)
    A = parent(At)
    sx = s1 = zero(promote_type(Float64, eltype(v)))
    for i in eachindex(A.x, v)
        sx += A.x[i] * v[i]
        s1 += v[i]
    end
    for j in eachindex(out, A.w, A.c)
        out[j] = A.w[j] * sx + A.c[j] * s1
    end
    out
end
Base.:*(A::Union{LowRankOperator,Adjoint{Float64,LowRankOperator}}, v::AbstractVector) =
    mul!(Vector{promote_type(Float64, eltype(v))}(undef, size(A, 1)), A, v)

@testset "checked identity forwarding preserves collapsed statistics" begin
    p = plan(guarded_rows)
    r = only(r for r in p.recipes if r.op isa RK._AuthoredPlateOp)
    @test !isempty(r.op.kernel.plan.checks)
    @test count(q -> q.op === identity, r.op.kernel.plan.recipes) >= 2
    @test RK._ls_squared_ports(p, r, RK._authored_plate_sum_recipe(p, r)) == (1, 2)
    sizes = Int[]
    for n in (40, 160)
        x = collect(range(-1.0, 1.0; length = n))
        X = [ones(n) x]
        y = 0.2 .+ 0.5 .* x .+ 0.1 .* sin.(1:n)
        k = prepare(guarded_rows; bound = (; X, y))
        literal = prepare(guarded_rows; bound = (; X, y), bound_statistics = false)
        @test count(op -> op isa RK._LSLocationCall, RK._kernel_ops(k)) == 1
        @test count(v -> v isa RK._LSStatistics, k.constants) == 1
        @test occursin("_ls_rss", string(code_expr(k)))
        @test !occursin("_ls_rss", string(code_expr(literal)))
        push!(sizes, nodes(code_expr(k)))
        for (beta, sigma) in (([0.3, 0.4], 0.8), ([-0.2, 0.9], 1.7))
            expected = zeros(2)
            expected_sigma = Enzyme.autodiff(Enzyme.Reverse, native_rows, Enzyme.Active,
                Enzyme.Const(X), Enzyme.Const(y), Enzyme.Duplicated(beta, expected),
                Enzyme.Active(sigma))[1][4]
            actual = zeros(2)
            result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, k, Enzyme.Active,
                Enzyme.Duplicated(beta, actual), Enzyme.Active(sigma))
            @test result[2] ≈ native_rows(X, y, beta, sigma) rtol = 1e-12
            @test actual ≈ expected rtol = 1e-10
            @test result[1][2] ≈ expected_sigma rtol = 1e-10
        end
        for sigma in (0.0, 1e-160, Inf)
            @test isequal(k([0.3, 0.4], sigma), literal([0.3, 0.4], sigma))
        end
        @test_throws MethodError k([0.3, 0.4], 1)
    end
    @test sizes[1] == sizes[2]
    empty = prepare(guarded_rows; bound = (X = zeros(0, 2), y = Float64[]))
    @test empty([0.3, 0.4], -1.0) == 0.0
end

@testset "runtime types select checked or collapsed rows" begin
    sizes = Int[]
    for n in (40, 160)
        X = [ones(n) collect(range(-1.0, 1.0; length = n))]
        y = sin.(1:n)
        k = prepare(runtime_guarded_rows; bound = (; X, y))
        @test occursin("_ls_rss", string(code_expr(k)))
        @test occursin("_AuthoredCallCheck", string(code_expr(k)))
        @test isempty(RK._level_code_findings(:all, k, (Vector{Float64}, Float64)))
        push!(sizes, nodes(code_expr(k)))
        beta, sigma = [0.2, -0.1], 0.8
        expected, actual = zeros(2), zeros(2)
        expected_sigma = Enzyme.autodiff(Enzyme.Reverse, native_rows, Enzyme.Active,
            Enzyme.Const(X), Enzyme.Const(y), Enzyme.Duplicated(beta, expected),
            Enzyme.Active(sigma))[1][4]
        result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, k, Enzyme.Active,
            Enzyme.Duplicated(beta, actual), Enzyme.Active(sigma))
        @test result[2] ≈ native_rows(X, y, beta, sigma) rtol = 1e-12
        @test actual ≈ expected rtol = 1e-10
        @test result[1][2] ≈ expected_sigma rtol = 1e-10
        @test_throws MethodError k(beta, 1)
        @test k([1, 2], sigma) ≈ native_rows(X, y, [1, 2], sigma) rtol = 1e-12
    end
    @test sizes[1] == sizes[2]
    empty = prepare(runtime_guarded_rows; bound = (X = zeros(0, 2), y = Float64[]))
    @test empty([0.3, 0.4], 1) == 0.0
end

# A response declared an abstract vector and a location another plate computes
# (an unknown type to the planner), each read through `1.0 * x` as a front end
# converts its ports: no row type is proved, yet the squared ports are found on
# the vectors a usable binding passes, and every size takes the same lazy
# location instead of a per-binding choice that grows the program with its rows.
@kernel abstract_response_rows(X::Matrix{Float64}, y::AbstractVector{Float64}, a::Float64,
                               beta::Vector{Float64}, sigma::Float64) = begin
    product = X * beta
    mu = plate(product, a) do t, c
        c + t
    end
    lp = plate(y, mu) do yi, mi
        normal(1.0 * mi, sigma).logpdf(1.0 * yi)
    end
    total::Float64 = sum(lp)
    return total
end

@testset "an abstract response and a computed location keep the lazy location" begin
    p = plan(abstract_response_rows)
    r = only(r for r in p.recipes if r.op isa RK._AuthoredPlateOp &&
             RK._authored_plate_sum_recipe(p, r) !== nothing)
    @test RK._ls_squared_ports(p, r, RK._authored_plate_sum_recipe(p, r)) == (1, 2)
    sizes = Int[]
    for n in (7, 73)
        x = collect(range(-1.0, 1.0; length = n))
        X = [x sin.(1:n)]
        y = 0.2 .+ 0.5 .* x .+ 0.1 .* cos.(1:n)
        k = prepare(abstract_response_rows; bound = (; X, y))
        literal = prepare(abstract_response_rows; bound = (; X, y), bound_statistics = false)
        @test count(op -> op isa RK._LSLocationCall, RK._kernel_ops(k)) == 1
        @test count(c -> c isa RK._LSStatistics && c.usable, k.constants) == 1
        @test !any(op -> op isa RK._LSLocationCall, RK._kernel_ops(literal))
        push!(sizes, nodes(code_expr(k)))
        for (a, beta, sigma) in ((0.3, [0.3, 0.4], 0.8), (-0.1, [-0.2, 0.9], 1.7))
            @test k(a, beta, sigma) ≈ native_rows(X, y .- a, beta, sigma) rtol = 1e-12
            @test k(a, beta, sigma) ≈ literal(a, beta, sigma) rtol = 1e-12
        end
    end
    @test sizes[1] == sizes[2]
end

# The runtime guard reads a bound location's rows as their type, so a call whose
# rows pass the law's `location::Float64` takes the collapsed residual and
# reads no row of the bound design: its value does not change when the design's
# entries are overwritten after binding, while the per-row preparation bound to
# the same array reads them. Rows of another type keep the checked loop.
@testset "a bound location's rows pass the runtime guard" begin
    n = 40
    data = [ones(n) collect(range(-1.0, 1.0; length = n))]
    X = copy(data)
    y = sin.(1:n)
    k = prepare(runtime_guarded_rows; bound = (; X, y))
    literal = prepare(runtime_guarded_rows; bound = (; X, y), bound_statistics = false)
    @test occursin("_ls_rss", string(code_expr(k)))
    sigma = 0.8
    for beta in ([0.2, -0.1], [1, 2], Float32[0.2, -0.1])
        expected = native_rows(data, y, beta, sigma)
        @test k(beta, sigma) ≈ expected rtol = 1e-12
        @test literal(beta, sigma) ≈ expected rtol = 1e-12
        X .= NaN
        @test k(beta, sigma) ≈ expected rtol = 1e-12
        @test isnan(literal(beta, sigma))
        X .= data
    end
    call = only(op for op in RK._kernel_ops(k) if op isa RK._LSLocationCall)
    stats = only(c for c in k.constants if c isa RK._LSStatistics)
    @test RK._plate_guard_argument_type(typeof(call(stats, y, data, [0.2, -0.1]))) === Float64
    @test RK._plate_guard_argument_type(typeof(call(stats, y, data, big.([0.2, -0.1])))) === Any
    @test_throws MethodError k(big.([0.2, -0.1]), sigma)
end

# Generic Julia multiplication can read entries. Opt in both supported
# orientations explicitly, leaving CountingMatrix on the ordinary path.
RK.bound_design_product!(out, X::Union{LowRankOperator,Adjoint{Float64,LowRankOperator}}, v) =
    mul!(out, X, v)

# Instrument the two stages separately. The production method of the
# underlying operator is also exercised without these counters under AD.
struct RecordedDesign <: AbstractMatrix{Float64}
    design::LowRankOperator
    probes::Base.RefValue{Int}
    products::Base.RefValue{Int}
end
RecordedDesign(X) = RecordedDesign(X, Ref(0), Ref(0))
Base.size(A::RecordedDesign) = size(A.design)
Base.getindex(::RecordedDesign, ::Int, ::Int) = error("operator entry read")
function Base.:*(A::RecordedDesign, v::AbstractVector)
    A.products[] += 1
    A.design * v
end
function RK.bound_design_product!(out, A::RecordedDesign, v)
    A.probes[] += 1
    mul!(out, A.design, v)
end

function reverse_rows(k, beta, sigma)
    db = zero(beta)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
        Enzyme.Duplicated(beta, db), Enzyme.Active(sigma))
    (result[2], db, result[1][2])
end

@kernel inline_coefficients(X, y::Vector{Float64}, s, z, sigma::Float64) = begin
    mu = X * (s .* z)
    points = plate(y, mu) do yi, m
        normal(m, sigma).logpdf(yi)
    end
    total::Float64 = sum(points)
    return total
end
@kernel named_coefficients(X, y::Vector{Float64}, s, z, sigma::Float64) = begin
    w = s .* z
    mu = X * w
    points = plate(y, mu) do yi, m
        normal(m, sigma).logpdf(yi)
    end
    total::Float64 = sum(points)
    return total
end
@kernel nonlinear_coefficients(X::Matrix{Float64}, y::Vector{Float64}, s::Vector{Float64},
                               z::Vector{Float64}, sigma::Float64) = begin
    mu = 1.0 .+ X * exp.(s .+ z)
    points = plate(y, mu) do yi, m
        normal(m, sigma).logpdf(yi)
    end
    total::Float64 = sum(points)
    return total
end

function reverse_coefficients(k, s, z, sigma)
    ds, dz = zero(s), zero(z)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
        Enzyme.Duplicated(s, ds), Enzyme.Duplicated(z, dz), Enzyme.Active(sigma))
    (result[2], ds, dz, result[1][3])
end

@testset "a bound design reads a computed vector whole" begin
    rng = Xoshiro(7)
    cache = PreparationCache()
    sizes = Int[]
    for (n, k, deficient) in ((24, 4, false), (24, 4, true), (24, 4, false),
                               (0, 4, false), (180, 6, false))
        X, y = randn(rng, n, k), randn(rng, n)
        deficient && (X[:, 2] .= X[:, 1])
        bound = (; X, y)
        inline = prepare!(cache, inline_coefficients; bound)
        named = prepare(named_coefficients; bound)
        rows = prepare(inline_coefficients; bound, bound_statistics = false)
        usable = n > 0 && !deficient
        for q in (inline, named)
            @test only(c for c in q.constants if c isa RK._LSStatistics).usable == usable
            @test occursin("_ls_rss", string(code_expr(q)))
        end
        @test isempty(RK._level_code_findings(:all, inline,
            (Vector{Float64}, Vector{Float64}, Float64)))
        push!(sizes, nodes(code_expr(inline)))
        for _ in 1:5
            s, z, sigma = exp.(randn(rng, k)), randn(rng, k), exp(randn(rng))
            @test isequal(inline(s, z, sigma), named(s, z, sigma))
            result = reverse_coefficients(inline, s, z, sigma)
            @test isequal(result, reverse_coefficients(named, s, z, sigma))
            @test first(result) ≈ native_rows(X, y, s .* z, sigma)
            reference = reverse_coefficients(rows, s, z, sigma)
            for (a, b) in zip(result, reference)
                # Without the statistics both run the same loops, whose sums the compiler may
                # still add in another order.
                @test isapprox(a, b; rtol = usable ? 1e-10 : 1e-13, atol = 1e-12)
            end
        end
        @test isequal(inline(ones(k), ones(k), 0.0), rows(ones(k), ones(k), 0.0))
    end
    @test allequal(sizes)

    X, y = randn(rng, 24, 4), randn(rng, 24)
    s, z = randn(rng, 4), randn(rng, 4)
    q = prepare(nonlinear_coefficients; bound = (; X, y))
    @test only(c for c in q.constants if c isa RK._LSStatistics).usable
    @test q(s, z, 0.8) ≈ native_rows(X, y .- 1.0, exp.(s .+ z), 0.8)

    # The same untyped inputs may produce a scalar or a matrix at runtime.
    q = prepare!(cache, inline_coefficients; bound = (; X, y))
    rows = prepare(inline_coefficients; bound = (; X, y), bound_statistics = false)
    for (a, b) in ((0.8, 1.3), (ones(4, 2), ones(4, 2)))
        # Both run the same statements, but the sum is a `@simd` loop, which the compiler may
        # add in another order in each of two functions.
        @test q(a, b, 1.0) ≈ rows(a, b, 1.0) rtol = 1e-14
    end

    X = CountingMatrix(randn(rng, 24, 4), Ref(0))
    y = randn(rng, 24)
    q = prepare!(cache, inline_coefficients; bound = (; X, y))
    @test !any(c -> c isa RK._LSStatistics && c.usable, q.constants)
    @test X.reads[] == 0
    @test q(ones(4), ones(4), 1.0) ≈ native_rows(X.data, y, ones(4), 1.0)
    @test X.reads[] > 0
end

@testset "a bound product supplies columns and the selected fallback only" begin
    n = 40
    x = collect(range(-1.0, 1.0; length = n))
    y = sin.(1:n)
    beta, sigma = [0.3, -0.2], 0.8
    X = RecordedDesign(LowRankOperator(x, [0.5, 0.9], [0.1, -0.3]))
    k = prepare(runtime_guarded_rows; bound = (; X, y))
    literal = prepare(runtime_guarded_rows; bound = (; X, y), bound_statistics = false)
    @test only(c for c in k.constants if c isa RK._LSStatistics).usable
    @test (X.probes[], X.products[]) == (2, 0)
    @test k(beta, sigma) ≈ native_rows(X.design, y, beta, sigma) rtol = 1e-12
    @test X.products[] == 0
    # Failed factor guard, rejected nonfinite total, or incompatible live input.
    for (v, s) in ((beta, 0.0), (beta, 1e-160), ([1e200, -1e200], sigma),
                   (Float32.(beta), sigma), ([1, 2], sigma), ([Inf, 1.0], sigma))
        expected = literal(v, s)
        X.products[] = 0
        actual = k(v, s)
        @test X.products[] == 1
        if eltype(v) in (Float32, Int)
            # The two fallback loops can add the 40 negative terms in different
            # orders. Compare each to a high-precision sum of the same rows.
            reference = native_rows(X.design, big.(y), v, big(s))
            @test isfinite(reference)
            @test actual ≈ reference rtol = n * eps(Float64)
            @test expected ≈ reference rtol = n * eps(Float64)
        else
            @test isequal(actual, expected)
        end
    end
    for f in (literal, k)
        X.products[] = 0
        @test_throws MethodError f(beta, 1)
        @test X.products[] == 1
        X.products[] = 0
        @test_throws DimensionMismatch f([1.0], sigma)
        @test X.products[] == 1
    end
    @test X.probes[] == 2

    counting = CountingMatrix([ones(n) x], Ref(0))
    ordinary = prepare(runtime_guarded_rows; bound = (X = counting, y = y))
    @test !any(c -> c isa RK._LSStatistics && c.usable, ordinary.constants)
    @test counting.reads[] == 0
    @test ordinary(beta, sigma) ≈ native_rows(counting.data, y, beta, sigma) rtol = 1e-12
    @test counting.reads[] > 0
end

@testset "design products under ordinary reverse" begin
    n = 40
    x = collect(range(-1.0, 1.0; length = n))
    y = sin.(1:n)
    beta = [0.3, -0.2]
    A = sparse([ones(n) x])
    B = sparse(permutedims([ones(n) x]))
    lazy = (LowRankOperator(x, [0.5, 0.9], [0.1, -0.3]),
            LowRankOperator([0.2, -0.5], x, cos.(1:n))')
    deficient = sparse([x x])
    for X in (lazy..., A, B', transpose(B), deficient, Matrix(A))
        k = prepare(runtime_guarded_rows; bound = (; X, y))
        literal = prepare(runtime_guarded_rows; bound = (; X, y), bound_statistics = false)
        @test only(c for c in k.constants if c isa RK._LSStatistics).usable == (X !== deficient)
        @test isempty(RK._level_code_findings(:all, k, (Vector{Float64}, Float64)))
        @test k(beta, 0.8) ≈ native_rows(X, y, beta, 0.8) rtol = 1e-12
        for (v, sigma) in ((beta, 0.8), (beta, 0.0), (beta, 1e-160), (beta, Inf),
                           ([1e200, -1e200], 0.8), (Float32.(beta), 0.8))
            actual = reverse_rows(k, v, sigma)
            expected = reverse_rows(literal, v, sigma)
            for (a, b) in zip(actual, expected)
                @test isapprox(a, b; rtol = 1e-11, atol = 1e-12, nans = true)
            end
        end
    end
end

@testset "probe budgets precede allocation and keep emission independent of sizes" begin
    S = Val(RK._LS_DIRECT_PRODUCT)
    sizes = Int[]
    types = DataType[]
    cache = PreparationCache()
    for (n, k, eligible) in ((40, 2, true), (160, 4, true), (5, 2, false),
                             (5000, 65, false), (130_000, 64, false), (0, 2, false))
        # Only the two-column, 40-row case is both eligible and full rank.
        intercept = zeros(k)
        intercept[1] = 1.0
        X = RecordedDesign(LowRankOperator(sin.(1:n), ones(k), intercept))
        y = zeros(n)
        usable = eligible && k == 2
        @test RK._ls_bind(S, y, (X,)).usable == usable
        @test X.probes[] == (eligible ? k : 0)
        if n == 130_000
            @test @allocated(RK._ls_bind(S, y, (X,))) < 8 * n
            @test X.probes[] == 0
        end
        f = prepare!(cache, runtime_guarded_rows; bound = (; X, y))
        push!(sizes, nodes(f.ast))
        push!(types, typeof(f))
        @test f(ones(k), 1.0) ≈ native_rows(X.design, y, ones(k), 1.0) rtol = 1e-12
        @test X.products[] == (usable ? 0 : 1)
    end
    @test allequal(sizes)
    @test allequal(types)
end

@testset "conditioning and accuracy of columns from products" begin
    n = 256
    z = repeat([1.0, -1.0], n ÷ 2)
    beta = [2.0^30 + 0.125, -2.0^30 - 0.25]
    for (δ, usable) in ((2.0^-8, true), (2.0^-10, false), (2.0^-30, false), (0.0, false))
        A = [ones(n) ones(n) + δ * z]
        y = A * beta + sin.(1:n)
        fit = RK._ls_bind(Val(RK._LS_DIRECT_PRODUCT), y, (sparse(A),))
        @test fit.usable == usable
        if usable
            exact = setprecision(256) do
                sum(abs2, BigFloat.(y) - BigFloat.(A) * BigFloat.(beta))
            end
            @test RK._ls_rss_dense(fit, (beta,)) ≈ exact rtol = 1e-12
        end
    end
    A = [ones(n) z]
    A[1, 2] = Inf
    @test !RK._ls_bind(Val(RK._LS_DIRECT_PRODUCT), z, (sparse(A),)).usable
end

# Views, adjoints and transposes of an array are read as the array is.
@testset "a design stored in an array keeps its statistics" begin
    n = 40
    stored = [ones(2n) collect(range(-1.0, 1.0; length = 2n))]
    rows = collect(1:2:2n)
    y = sin.(1:n)
    beta, sigma = [0.3, -0.2], 0.8
    for X in (view(stored, rows, :), permutedims(stored[rows, :])',
              transpose(permutedims(stored[rows, :])))
        k = prepare(runtime_guarded_rows; bound = (; X, y))
        @test count(c -> c isa RK._LSStatistics && c.usable, k.constants) == 1
        @test k(beta, sigma) ≈ native_rows(X, y, beta, sigma) rtol = 1e-12
    end
end
end
