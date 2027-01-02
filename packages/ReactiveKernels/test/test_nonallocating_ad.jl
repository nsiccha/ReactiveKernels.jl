# `prepare_ad` (and pullbacks) over `NonAllocatingKernel`. Runs only through
# `test/run_nonallocating_integration.jl`, not the default suite, because it
# needs the unregistered MutatingFunctions weak dependency.
using ReactiveKernels
using MutatingFunctions
using DifferentiationInterface
using DifferentiationInterface: Cache
using LinearAlgebra
import Enzyme
using Test

include(joinpath(@__DIR__, "fixtures", "nonallocating_called_ops.jl"))
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))

# Ordinary reverse mode, with no function annotation: bound and folded values
# reach the differentiated program as hidden `Constant` operands, so the
# callable holds no data a plain backend must prove readonly.
const NA_AD_BACKEND = AutoEnzyme(mode = Enzyme.Reverse)

# Central differences: a reference that does not depend on Enzyme.
function naad_findiff(kb, qq)
    h = 1e-6
    g = similar(qq)
    for i in eachindex(qq)
        qp = copy(qq)
        qm = copy(qq)
        qp[i] += h
        qm[i] -= h
        g[i] = (kb(qp) - kb(qm)) / (2h)
    end
    g
end

@testset "dropdims keeps a literal axis in the non-allocating reverse" begin
    spec = @kernel stream_score(x::Array{Float64,3}) = begin
        totals = dropdims(sum(x; dims = 3); dims = 3)
        score = sum(abs2, totals)
    end
    kernel = prepare_nonallocating(spec; have = :x, want = :score)
    for shape in ((2, 3, 1), (5, 3, 4), (0, 3, 2))
        x = reshape(sin.(1:prod(shape)), shape)
        totals = sum(x; dims = 3)
        @test kernel(x) ≈ sum(abs2, totals)
        reverse = prepare_ad(kernel, NA_AD_BACKEND, x; active = :x,
                             type_stability = :error, type_stability_level = :all)
        gradient = similar(x)
        value, _ = ad_value_and_gradient!(reverse, gradient, x)
        @test value ≈ sum(abs2, totals)
        @test all(gradient .≈ 2 .* totals)
    end
end

@testset "reverse through a dotted square allocates nothing" begin
    spec = @kernel squared_sum(x::Vector{Float64}) = begin
        y = x .^ 2
        total::Float64 = sum(y)
    end
    x = [1.0, 2.0, -3.0]
    kernel = prepare_nonallocating(spec, x; want = :total)
    reverse = prepare_ad(kernel, NA_AD_BACKEND, x; active = :x)
    bytes(p::P, g, v) where {P} = @allocated ad_value_and_gradient!(p, g, v)
    gradient = similar(x)
    for v in (x, 2 .* x)
        value, _ = ad_value_and_gradient!(reverse, gradient, v)
        @test value == sum(v .^ 2)
        @test gradient == 2 .* v
        @test bytes(reverse, gradient, v) == 0
    end
end

# The array that a typed local or recipe makes of a view is a buffer of the
# kernel (`_ConvertStep`), and its derivative reaches the view's parent.
@kernel _ad_converted_local(u::Vector{Float64}, x::Vector{Float64}) = begin
    n::Int = length(x)
    W::Matrix{Float64} = reshape(view(u, 1:(2n)), 2, n)
    total::Float64 = sum(abs2, W * x)
end
@kernel _ad_converted_recipe(u::Vector{Float64}, W::Matrix{Float64}, x::Vector{Float64}) = begin
    n::Int = length(x)
    @recipe W::Matrix{Float64} = reshape(view(u, 1:(2n)), 2, n)
    @recipe u::Vector{Float64} = vec(W)
    total::Float64 = sum(abs2, W * x)
end
@testset "a converted view keeps its derivative in the non-allocating reverse" begin
    points(n) = (sin.(1:2n), cos.(1:n))
    bytes(p::P, g, args::Vararg{Any,N}) where {P,N} = @allocated ad_value_and_gradient!(p, g, args...)
    for spec in (_ad_converted_local, _ad_converted_recipe)
        kernel = prepare_nonallocating(spec; have = (:u, :x), want = :total)
        reverse = prepare_ad(kernel, NA_AD_BACKEND, points(3)...; active = :u)
        for n in (3, 40, 3), scale in (1.0, 2.0)
            u, x = scale .* first(points(n)), last(points(n))
            product = reshape(u, 2, n) * x
            gradient = fill(NaN, 2n)
            value, _ = ad_value_and_gradient!(reverse, gradient, u, x)
            @test value ≈ sum(abs2, product)
            @test gradient ≈ vec(2 .* product * x')
        end
        u, x = points(40)
        gradient = similar(u)
        ad_value_and_gradient!(reverse, gradient, u, x)
        bytes(reverse, gradient, u, x)
        @test bytes(reverse, gradient, u, x) == 0
    end
end

# A vector's running sum or product is one destination step in both spellings,
# so its derivative allocates no array. `cumprod` allocates nothing at all.
# `cumsum` costs what Base's `cumsum!` costs under Enzyme, whichever spelling.
# That is nothing where Enzyme carries `:ignored_call_primals`. Without it,
# Enzyme keeps one value per node of Base's pairwise recursion
# (`benchmark/enzyme_recursive_prefix_tape.jl`, snag nonalloc-1d-cums-e804f1ed).
@testset "reverse through a running sum or product of a vector" begin
    gradient_bytes(prepared::P, gradient, v) where {P} =
        @allocated ad_value_and_gradient!(prepared, gradient, v)
    sums = @kernel(vector_cumsum(v::Vector{Float64}) = (s = sum(abs2, cumsum(v)))),
        @kernel(vector_cumsum_dims(v::Vector{Float64}) = (s = sum(abs2, cumsum(v; dims = 1))))
    products = @kernel(vector_cumprod(v::Vector{Float64}) = (s = sum(cumprod(v)))),
        @kernel(vector_cumprod_dims(v::Vector{Float64}) = (s = sum(cumprod(v; dims = 1))))
    function measured(spec, v)
        kernel = prepare_nonallocating(spec; have = :v, want = :s)
        prepared = prepare_ad(kernel, NA_AD_BACKEND, v; active = :v, warm = true,
                              type_stability = :error)
        gradient = similar(v)
        for _ in 1:2
            ad_value_and_gradient!(prepared, gradient, v)
        end
        (; value = kernel(v), gradient, bytes = gradient_bytes(prepared, gradient, v))
    end
    tape_free = isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:ignored_call_primals)
    for n in (5, 300)
        v = [1 + 0.1 * sin(i) for i in 1:n]
        plain, keyword = map(spec -> measured(spec, v), sums)
        @test plain.value === keyword.value === sum(abs2, cumsum(v))
        @test plain.gradient == keyword.gradient
        @test keyword.gradient ≈ 2 .* reverse(cumsum(reverse(cumsum(v))))
        @test keyword.bytes == plain.bytes
        @test keyword.bytes == 0 skip = !tape_free # needs Enzyme's repair :ignored_call_primals
        plain, keyword = map(spec -> measured(spec, v), products)
        @test plain.value === keyword.value === sum(cumprod(v))
        @test plain.gradient == keyword.gradient
        @test keyword.gradient ≈ reverse(cumsum(reverse(cumprod(v)))) ./ v
        @test keyword.bytes == plain.bytes == 0
    end
end

# A vector result keeps the cell's buffers in nested plate slots that can hold
# either a vector or nothing. On Julia 1.10, Reverse used to dispatch and box
# integers when cumsum called resize! on a vector from such a slot.
@testset "reverse through cumsum in a vector-valued plate cell" begin
    if isdefined(Enzyme, :has_dogfood_repair) &&
            Enzyme.has_dogfood_repair(:array_grow_dispatch_free_slots)
        spec = @kernel cumulative_scores(x::Vector{Float64}, scale::Matrix{Float64},
                                         rows::Vector{Vector{Float64}}) = begin
            scores = plate(eachindex(rows), Ref(x), Ref(scale), rows) do i, x, scale, row
                weights = x .* scale[i, :]
                share = weights ./ sum(weights)
                prediction = 4 .* cumsum(share)[1:(length(x) - 1)]
                -0.5 .* (row .- prediction) .^ 2
            end
            total::Float64 = sum(sum, scores)
            return total
        end
        args = (ones(3), [1.0 2.0 1.0; 2.0 1.0 1.0], [[0.0, 4.0], [1.0, 1.0]])
        kernel = prepare_nonallocating(prepare(spec; want = :total), args...)
        prepared = prepare_ad(kernel, NA_AD_BACKEND, args...; active = :x,
                              type_stability = :error)
        report = ad_derivative_report(prepared, args...)
        @test any(d -> d.func === typeof(prepared.call) && d.findings !== nothing,
                  report.derivatives)
        @test isempty(report.unstable)
        # Predictions [1, 3] and [2, 3] give row gradients [-0.5, 1, -0.5] and [-2, 0, 2].
        value, gradient = report.value
        @test value ≈ -3.5
        @test gradient ≈ [-2.5, 1.0, 1.5]
    else
        @test_skip false # needs Enzyme's repair :array_grow_dispatch_free_slots
    end
end

# A gather by an index matrix and the running product beside it are
# destination steps; the derivative calls neither Base's `cumprod` pass, which
# native Enzyme differentiates at run time, nor anything else unstable.
@testset "reverse through an index-matrix gather and a running product" begin
    spec = @kernel index_matrix_scan_reverse(h::Vector{Float64}, W::Matrix{Int},
            D::Matrix{Int}) = begin
        U = cumprod(1 .- h[W]; dims = 2)
        S = cumsum(U .* h[W]; dims = 1)
        R = sum(S[D]; dims = 2)
        score = sum(abs2, R)
    end
    reference(h, W, D) = sum(abs2,
        sum(cumsum(cumprod(1 .- h[W]; dims = 2) .* h[W]; dims = 1)[D]; dims = 2))
    n, m = 12, 5
    W = [min(c + j - 1, n) for c in 1:n, j in 1:m]
    D = [t - l >= 1 ? l * n + t - l : 1 for t in 1:n, l in 0:(m - 1)]
    kernel = prepare_nonallocating(spec; have = (:h, :W, :D), want = :score)
    h = [0.1 + 0.05 * sin(t) for t in 1:n]
    reverse = prepare_ad(kernel, NA_AD_BACKEND, h, W, D; active = :h,
                         type_stability = :error, type_stability_level = :all)
    for h in (h, h .+ 0.01)
        gradient = similar(h)
        value, _ = ad_value_and_gradient!(reverse, gradient, h, W, D)
        @test value ≈ reference(h, W, D)
        @test gradient ≈ Enzyme.gradient(Enzyme.Reverse, x -> reference(x, W, D), h)[1]
    end
end

# A running scan that reads its broadcast operand in its own loop, with a
# column and a row extruded along the matrix and an index gather inside:
# Enzyme reverses the one loop, and the gradient is the ordinary program's.
@testset "reverse through a running scan of a lazy operand" begin
    spec = @kernel lazy_scan_reverse(p::Vector{Float64}, A::Matrix{Float64},
            W::Matrix{Int}, r::Matrix{Float64}) = begin
        s = p[1]
        P = cumprod(1 .- s .* A .* p[W]; dims = 2)
        Q = cumsum(exp.(P) .* p .+ r; dims = 1)
        score = sum(abs2, Q)
    end
    reference(p, A, W, r) = sum(abs2,
        cumsum(exp.(cumprod(1 .- p[1] .* A .* p[W]; dims = 2)) .* p .+ r; dims = 1))
    m, n = 6, 4
    A = [0.1 * sin(i + 2j) for i in 1:m, j in 1:n]
    W = [mod1(i + j, m) for i in 1:m, j in 1:n]
    r = [0.3 * j for _ in 1:1, j in 1:n]
    kernel = prepare_nonallocating(spec; have = (:p, :A, :W, :r), want = :score)
    reverse = prepare_ad(kernel, NA_AD_BACKEND, ones(m), A, W, r; active = :p,
                         type_stability = :error, type_stability_level = :all)
    # Behind a function barrier, so the preparation's type is known where it
    # is called.
    warm_bytes(prep, g, p) = (ad_value_and_gradient!(prep, g, p, A, W, r);
                              @allocated ad_value_and_gradient!(prep, g, p, A, W, r))
    for p in ([0.2 + 0.1 * cos(i) for i in 1:m], fill(0.3, m))
        gradient = similar(p)
        value, _ = ad_value_and_gradient!(reverse, gradient, p, A, W, r)
        # Base's `sum` adds under `@simd`, which leaves the order to the compiler, and
        # Enzyme compiles its own copy of that loop. On Julia 1.13 with bounds checks
        # the plain sum is one unit off in the last digit and Enzyme's is exact.
        @test value ≈ reference(p, A, W, r) rtol = 1e-14
        @test gradient ≈ Enzyme.gradient(Enzyme.Reverse, x -> reference(x, A, W, r), p)[1]
        @test warm_bytes(reverse, gradient, p) == 0
    end
end

@testset "reverse through a row sweep" begin
    # Two running products, a leading column and a broadcast against a column
    # and a row: one sweep step (`_nonalloc_sweeps!`). `x` has one row or
    # several: one row is extruded across `M`'s rows, which the sweep's
    # general loop reads.
    spec = @kernel sweep_reverse(h::Vector{Float64}, W::Matrix{Int}, x::Matrix{Float64},
            a::Vector{Float64}, M::Matrix{Float64}) = begin
        k = h[1]
        U = cumprod(1 .- h[W]; dims = 2)
        P = hcat(ones(size(U, 1)), cumprod(1 .- k .* U; dims = 2))
        Z = (a .* P) .* M .+ cumsum(x .* k; dims = 2)
        score = sum(abs2, Z)
    end
    function reference(h, W, x, a, M)
        U = cumprod(1 .- h[W]; dims = 2)
        P = hcat(ones(size(U, 1)), cumprod(1 .- h[1] .* U; dims = 2))
        sum(abs2, (a .* P) .* M .+ cumsum(x .* h[1]; dims = 2))
    end
    n, m = 6, 3
    W = [min(c + j - 1, n) for c in 1:n, j in 1:m]
    a = collect(range(1.0, 2.0; length = n))
    M = [0.5 + 0.1 * sin(i + 2j) for i in 1:n, j in 1:(m + 1)]
    kernel = prepare_nonallocating(spec; have = (:h, :W, :x, :a, :M), want = :score)
    @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(kernel)) == 1
    h = [0.1 + 0.05 * sin(t) for t in 1:n]
    reverse = prepare_ad(kernel, NA_AD_BACKEND, h, W, ones(n, m + 1), a, M; active = :h,
                         type_stability = :error, type_stability_level = :all)
    warm_bytes(prep, g, h, x) = (ad_value_and_gradient!(prep, g, h, W, x, a, M);
                                 @allocated ad_value_and_gradient!(prep, g, h, W, x, a, M))
    # On Julia 1.12 under forced bounds checks, registered Enzyme (0.13.223 and
    # 0.13.224) caches a Julia reference for each iteration of the second
    # running product's loop (`_rk_accumulate!`). That is an `NTuple` of
    # rows × (columns - 1) slots and its type per gradient: 176, 2080 and
    # 19456 B at 6, 60 and 600 rows. Enzyme dogfood `21ff6dbd` makes no such
    # cache and allocates nothing (RK todo `1ttesgw`).
    zero_bytes = VERSION < v"1.11-" || isdefined(Enzyme, :require_dogfood_repairs)
    for x in ([0.2 * i - 0.1 * j for i in 1:n, j in 1:(m + 1)],
              [0.3 - 0.1 * j for _ in 1:1, j in 1:(m + 1)])
        gradient = similar(h)
        value, _ = ad_value_and_gradient!(reverse, gradient, h, W, x, a, M)
        # Not `==`: the derivative program's `sum(abs2, Z)` may vectorize
        # differently from Base's native one and so round differently (one
        # ulp, measured on another host). `test_nonallocating.jl` pins the
        # sweep's own values bit for bit.
        @test value ≈ reference(h, W, x, a, M)
        @test gradient ≈ Enzyme.gradient(Enzyme.Reverse, p -> reference(p, W, x, a, M), h)[1]
        if zero_bytes
            @test warm_bytes(reverse, gradient, h, x) == 0
        else
            @test_skip warm_bytes(reverse, gradient, h, x) == 0 # needs Enzyme dogfood
        end
    end
end

# A plate cell that composes a broadcast (`u = 1 .- p`) and reads it through
# an index gather into a running product. The cell-array lowering rewrites the
# reading statement to its source; that statement still takes the gather and
# scan steps it takes when `u` is an input (`input`) or when the cell writes
# the broadcast into the gather (`written`), so it calls neither Base's
# `cumprod` pass nor a fresh selection of `u` (snag running-product-fa225a5f).
module NaadComposedScan
using ReactiveKernels
function score(cells, y)
    total = 0.0
    for i in eachindex(cells), k in eachindex(cells[i])
        total += -0.5 * (y[i][k] - cells[i][k])^2
    end
    total
end
@kernel composed(q::Vector{Float64}, x::Vector{Float64}, grid::Vector{Matrix{Int}},
                 w::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    p = 1 ./ (1 .+ exp.(-(q[1] .* x)))
    cells = plate(grid, w) do g, wi
        u = 1 .- p
        features = cumprod(u[g]; dims = 2)
        features * wi
    end
    total = score(cells, y)
end
@kernel input(q::Vector{Float64}, x::Vector{Float64}, grid::Vector{Matrix{Int}},
              w::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    p = 1 ./ (1 .+ exp.(-(q[1] .* x)))
    u = 1 .- p
    cells = plate(grid, w) do g, wi
        features = cumprod(u[g]; dims = 2)
        features * wi
    end
    total = score(cells, y)
end
@kernel written(q::Vector{Float64}, x::Vector{Float64}, grid::Vector{Matrix{Int}},
                w::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    p = 1 ./ (1 .+ exp.(-(q[1] .* x)))
    cells = plate(grid, w) do g, wi
        features = cumprod(1 .- p[g]; dims = 2)
        features * wi
    end
    total = score(cells, y)
end
reference(q, x, grid, w, y) = score(
    [cumprod((1 .- 1 ./ (1 .+ exp.(-(q[1] .* x))))[g]; dims = 2) * wi
     for (g, wi) in zip(grid, w)], y)
end

@testset "reverse through a gather of a composed cell value into a running product" begin
    C = NaadComposedScan
    ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
    cell_kernel(k) = only(c[] for c in k.caches
                          if c isa Base.RefValue && c[] isa ext._NestedPlateCache).kernel
    warm_bytes(prep, g, q, args) = (ad_value_and_gradient!(prep, g, q, args...);
                                    @allocated ad_value_and_gradient!(prep, g, q, args...))
    for (n, d, groups) in ((12, 5, 1), (40, 7, 3))
        x = [0.3 * sin(t) for t in 1:n]
        grid = [[min(c + j - 1 + k, n) for c in 1:n, j in 1:d] for k in 0:(groups - 1)]
        w = [[0.2 * cos(j + k) for j in 1:d] for k in 1:groups]
        y = [[0.1 * t - k for t in 1:n] for k in 1:groups]
        args = (x, grid, w, y)
        kernels = map(s -> prepare_nonallocating(s), (C.composed, C.input, C.written))
        for k in kernels
            k([0.2], args...)
        end
        cell = cell_kernel(first(kernels))
        @test any(op -> op isa ReactiveKernels._AccumulateStep, called_ops(cell))
        @test !occursin("cumprod", string(code_expr(cell)))
        reverses = map(k -> prepare_ad(k, NA_AD_BACKEND, [0.2], args...; active = :q,
                                       type_stability = :error, type_stability_level = :all),
                       kernels)
        for q in ([-0.4], [0.2])
            results = map(reverses) do r
                gradient = zeros(1)
                value, _ = ad_value_and_gradient!(r, gradient, q, args...)
                (value, gradient)
            end
            @test results[1] == results[2] == results[3]
            @test results[1][1] ≈ C.reference(q, args...)
            # Enzyme's ordinary gradient of this function was zero in five runs
            # of 17 and 18 December 2026, so the reference is independent of it.
            @test results[1][2] ≈ naad_findiff(v -> C.reference(v, args...), q) rtol = 1e-5
            @test warm_bytes(reverses[1], zeros(1), q, args) == 0
        end
    end
    # Every index is checked before an entry is read, as `u[g]` checks it.
    x, w, y = [0.1, 0.2, 0.3], [[1.0, 2.0]], [[0.0, 0.0, 0.0]]
    @test_throws BoundsError prepare_nonallocating(C.composed)([0.2], x, [[1 2; 3 4; 4 1]], w, y)
end

@testset "reverse owns its Cholesky factor storage" begin
    standard = @kernel stock_factor_entry(A) = begin
        L = cholesky(Symmetric(A)).L
        score = L[1, 1] + L[2, 1] + L[2, 2]
    end
    hermitian = @kernel hermitian_factor_entry(A) = begin
        L = cholesky(Hermitian(A)).L
        score = L[1, 1] + L[2, 1] + L[2, 2]
    end
    lower = @kernel lower_factor_entry(A) = begin
        L = rk_cholesky_lower(A)
        score = L[1, 1] + L[2, 1] + L[2, 2]
    end
    A = [6.0 1.0; 2.0 8.0]
    for spec in (standard, hermitian, lower)
        plain = prepare(spec; have=:A, want=:score)
        buffered = prepare_nonallocating(plain, A)
        expected = prepare_ad(plain, NA_AD_BACKEND, A; active=:A)
        actual = prepare_ad(buffered, NA_AD_BACKEND, A; active=:A)
        factor = only(s[] for s in buffered.caches if s isa Ref &&
                      s[] isa Union{Cholesky,LowerTriangular})
        storage = factor isa Cholesky ? factor.factors : parent(factor)
        before = copy(storage)
        grad, reference = similar(A), similar(A)
        for B in (2.5 .* A, A)
            input = copy(B)
            value, _ = ad_value_and_gradient!(actual, grad, B)
            oracle, _ = ad_value_and_gradient!(expected, reference, B)
            @test value == oracle
            @test grad ≈ reference
            @test isequal(storage, before)
            @test B == input
        end
    end
end

# A traceable helper that fills a fresh `zeros` array by indexed stores keeps
# one buffer in the non-allocating program; the reverse pass through it gives
# the ordinary program's gradient and allocates nothing.
@traceable function naad_running_factor(z, K, P)
    out = zeros(Float64, K, K)
    out[1, 1] = 1.0
    i, j, w = 1, 2, 1.0
    for p in 1:P
        out[j, i] = z[p] * w
        w = w * sqrt(1 - z[p]^2)
        if i + 1 < j
            i = i + 1
        else
            out[j, j] = w
            i, j, w = 1, j + 1, 1.0
        end
    end
    out
end

@testset "reverse through a fill-and-store traceable helper" begin
    spec = @kernel naad_fill_factor(z::Vector{Float64}, K::Int, P::Int) = begin
        F = naad_running_factor(z, K, P)
        score = sum(F .* F) + 3.0 * F[K, 1]
    end
    z = [0.3, -0.2, 0.5]
    plain = prepare(spec; have = (:z, :K, :P), want = :score)
    buffered = prepare_nonallocating(plain, z, 3, 3)
    @test any(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables)
    expected = prepare_ad(plain, NA_AD_BACKEND, z, 3, 3; active = :z)
    actual = prepare_ad(buffered, NA_AD_BACKEND, z, 3, 3; active = :z)
    grad, reference = similar(z), similar(z)
    for point in (z, [-0.6, 0.1, 0.45], z)
        value, _ = ad_value_and_gradient!(actual, grad, point, 3, 3)
        oracle, _ = ad_value_and_gradient!(expected, reference, point, 3, 3)
        @test value ≈ oracle rtol = 1e-14
        @test grad ≈ reference
    end
    # Behind a function barrier, so the preparation's type is known where it
    # is called.
    warm_bytes(prep, g, x) = (ad_value_and_gradient!(prep, g, x, 3, 3);
                              @allocated ad_value_and_gradient!(prep, g, x, 3, 3))
    @test warm_bytes(actual, grad, z) == 0
    @test warm_bytes(actual, grad, [-0.6, 0.1, 0.45]) == 0
end

# The same updates written in a `@kernel` body, as a statement whose value is a
# `begin … end` block: the array is owned storage too, for the primal and for
# its reverse shadow (snag `zeros-buffers-fi-1bd9d2e4`: an epidemiological
# model's convolution, renewal and delay kernels allocated their `zeros`
# results, and their shadows, on every gradient). A size may be a scalar
# expression, and scalar statements may come before the array is made, in a
# block as in a `@traceable` helper.
@traceable function naad_centred_levels(x, w, n)
    centre = 0.0
    for t in 1:n
        centre += x[t]
    end
    centre /= n
    path = zeros(length(w) > 0 ? n + 1 : 0)
    for t in eachindex(path)
        path[t] = (t <= n ? x[t] : x[n]) - centre + w[1]
    end
    path
end

const NAAD_KEPT = Vector{Float64}[]
naad_keep(v) = (push!(NAAD_KEPT, v); 0.0)

@testset "reverse through @kernel block statements that fill zeros by stores" begin
    convolution = @kernel naad_block_convolution(x::Vector{Float64},
            w::Vector{Float64}, n::Int) = begin
        reports = begin
            out = zeros(n)
            for day in 1:n
                total = 0.0
                for lag in 0:min(length(w) - 1, day - 1)
                    total += x[day - lag] * w[length(w) - lag]
                end
                out[day] = total
            end
            out
        end
        score = sum(abs2, reports)
    end
    centred = @kernel naad_block_centred(x::Vector{Float64},
            w::Vector{Float64}, n::Int) = begin
        levels = begin
            # Scalar statements first, then a size computed from the inputs.
            centre = 0.0
            for t in 1:n
                centre += x[t]
            end
            centre /= n
            path = zeros(length(w) > 0 ? n + 1 : 0)
            for t in eachindex(path)
                path[t] = (t <= n ? x[t] : x[n]) - centre + w[1]
            end
            path
        end
        score = sum(abs2, levels) + levels[1]
    end
    helper = @kernel naad_helper_centred(x::Vector{Float64},
            w::Vector{Float64}, n::Int) = begin
        levels = naad_centred_levels(x, w, n)
        score = sum(abs2, levels) + levels[1]
    end
    weights = @kernel naad_block_weights(x::Vector{Float64},
            w::Vector{Float64}, n::Int) = begin
        spectrum = begin
            # Constants (`pi`, `NaN`), a call outside the update's own
            # arithmetic (`sin`) on scalars, and a power that is not a
            # literal integer.
            out = zeros(n)
            rho = w[1] + w[2]
            for j in 1:n
                scaled = sin(j * pi * rho / n) * x[j]
                out[j] = n > 0 ? rho * scaled + abs(scaled)^1.5 : NaN
            end
            out
        end
        score = sum(abs2, spectrum)
    end
    # `helper` is the function of `centred`, whose reference gradient it shares.
    ordinary(spec) = prepare(spec; have = (:x, :w, :n), want = :score)
    x, w = 2.0 .+ sin.(1:6), [0.2, 0.3, 0.5]
    @testset "$(join(keys(specs), " and "))" for specs in ((; convolution), (; centred, helper), (; weights))
        expected = prepare_ad(ordinary(first(specs)), NA_AD_BACKEND, x, w, 6; active = :x)
        @testset "$name" for (name, spec) in pairs(specs)
            plain = ordinary(spec)
            buffered = prepare_nonallocating(plain, x, w, 6)
            @test count(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables) == 1
            actual = prepare_ad(buffered, NA_AD_BACKEND, x, w, 6; active = :x)
            grad, reference = similar(x), similar(x)
            for point in (x, 1.0 .- cos.(1:6), x)
                @test buffered(point, w, 6) == plain(point, w, 6)
                value, _ = ad_value_and_gradient!(actual, grad, point, w, 6)
                oracle, _ = ad_value_and_gradient!(expected, reference, point, w, 6)
                @test value == oracle
                @test grad ≈ reference
            end
            # A changed size makes a fresh array of that size.
            y = 1.5 .+ cos.(1:9)
            @test buffered(y, w, 9) == plain(y, w, 9)
            @test buffered(x, w, 6) == plain(x, w, 6)
            warm_value(k, x) = (k(x, w, 6); @allocated k(x, w, 6))
            warm_bytes(prep, g, x) = (ad_value_and_gradient!(prep, g, x, w, 6);
                                      @allocated ad_value_and_gradient!(prep, g, x, w, 6))
            @test warm_value(buffered, x) == 0
            @test warm_bytes(actual, grad, x) == 0
        end
    end
    # Over structured bound data, as a sampler binds it, the gradient's
    # program is rewritten to load the bound arrays directly, from a copy of
    # the program; the copy holds the module `^` is read from (`x^1.5`), which
    # `deepcopy` refuses. (`x .* data.v` keeps `data` structured; its own
    # broadcast allocates, so warm bytes are checked above, not here.)
    bound_weights = @kernel naad_block_weights_bound(x::Vector{Float64}, data,
            n::Int) = begin
        w = data.w
        spectrum = begin
            out = zeros(n)
            rho = w[1] + w[2]
            for j in 1:n
                scaled = sin(j * pi * rho / n) * x[j]
                out[j] = n > 0 ? rho * scaled + abs(scaled)^1.5 : NaN
            end
            out
        end
        score = sum(abs2, spectrum) + sum(x .* data.v)
    end
    let x = 2.0 .+ sin.(1:6), data = (; w = [0.2, 0.3, 0.5], v = collect(1.0:6.0))
        plain = prepare(bound_weights; want = :score, bound = (; data))
        buffered = prepare_nonallocating(plain, x, 6)
        @test count(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables) == 1
        expected = prepare_ad(plain, NA_AD_BACKEND, x, 6; active = :x)
        actual = prepare_ad(buffered, NA_AD_BACKEND, x, 6; active = :x)
        grad, reference = similar(x), similar(x)
        for point in (x, 1.0 .- cos.(1:6))
            value, _ = ad_value_and_gradient!(actual, grad, point, 6)
            oracle, _ = ad_value_and_gradient!(expected, reference, point, 6)
            @test value == oracle
            @test grad ≈ reference
        end
    end
    # Only an integer is a dimension, as for `zeros` itself: a size that is not
    # one fails rather than being converted.
    halves = @kernel naad_block_halves(x::Vector{Float64}, n::Int) = begin
        filled = begin
            out = zeros(n > 0 ? n : 0.5)
            for t in 1:n
                out[t] = x[t]
            end
            out
        end
        score = sum(filled)
    end
    plain = prepare(halves; have = (:x, :n), want = :score)
    buffered = prepare_nonallocating(plain, [1.0, 2.0], 2)
    @test any(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables)
    @test buffered([1.0, 2.0], 2) == plain([1.0, 2.0], 2) == 3.0
    @test_throws MethodError plain([1.0, 2.0], 0)
    @test_throws MethodError buffered([1.0, 2.0], 0)
    # A call that is passed an array may keep it. Were that array the reused
    # buffer, the next call would overwrite what the callee kept, so such an
    # update keeps its fresh array.
    kept = @kernel naad_block_kept(x::Vector{Float64}, n::Int) = begin
        filled = begin
            out = zeros(n)
            for t in 1:n
                out[t] = x[t] + naad_keep(out)
            end
            out
        end
        score = sum(filled)
    end
    plain = prepare(kept; have = (:x, :n), want = :score)
    buffered = prepare_nonallocating(plain, [1.0, 2.0], 2)
    @test !any(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables)
    empty!(NAAD_KEPT)
    @test buffered([1.0, 2.0], 2) == plain([1.0, 2.0], 2) == 3.0
    @test buffered([5.0, 7.0], 2) == 12.0
    @test NAAD_KEPT[1] == [1.0, 2.0] && NAAD_KEPT[end] == [5.0, 7.0]
end

# The same helpers with `fill(v, n)`: every entry starts as the number `v`, a
# literal, an argument or computed from the inputs. It is read once, before the
# array is made. Entries the stores leave alone carry its derivative.
@traceable function naad_fill_literal(x, s)
    out = fill(0.0, length(x))
    for i in eachindex(x)
        out[i] = s * x[i]
    end
    out
end
@traceable function naad_fill_computed(x, s)
    out = fill(x[1] * s, length(x) + 1)
    for i in 2:length(x)
        out[i] += x[i]^2
    end
    out
end
# The stores read the number and the size again.
@traceable function naad_fill_argument(x, s)
    n = length(x)
    out = fill(s, (n,))
    for i in 1:2:n
        out[i] = out[i] * x[i] + s / n
    end
    out
end
@traceable function naad_fill_local(x, s)
    total = 0.0
    for i in eachindex(x)
        total += x[i]
    end
    out = fill(total / 2, length(x), 2)
    for i in eachindex(x)
        total -= s
        out[i, 2] = total * x[i]
    end
    out
end
# A size of an author's own type, with a method of its own for `fill`.
struct NaadCount <: Integer
    n::Int
end
Base.fill(v::Float64, c::NaadCount) = fill(v + 1, c.n)
@traceable function naad_fill_counted(x, c)
    out = fill(0.0, c)
    for i in 2:length(x)
        out[i] = x[i]
    end
    out
end
@traceable function naad_fill_counted_total(x, c)
    out = fill(0.0, c)
    for i in 2:length(x)
        out[i] = x[i]
    end
    out[1] + out[end]
end
# A function of an author's own named `fill`, and one array in every entry.
module NaadOwnFill
using ReactiveKernels
fill(v, n) = [v + i for i in 1:n]
@traceable function filled(x)
    out = fill(0.5, length(x))
    for i in 2:length(x)
        out[i] *= x[i]
    end
    out
end
end
@traceable function naad_fill_vectors(x)
    out = fill([0.5], length(x))
    for i in 2:length(x)
        out[i] = [x[i]]
    end
    out[1][1] + out[2][1]
end

@testset "reverse through helpers that fill a vector with a number and then store" begin
    literal = @kernel naad_fill_literal_kernel(x::Vector{Float64}, s::Float64) = begin
        y = naad_fill_literal(x, s)
        score = sum(abs2, y)
    end
    computed = @kernel naad_fill_computed_kernel(x::Vector{Float64}, s::Float64) = begin
        y = naad_fill_computed(x, s)
        score = sum(abs2, y)
    end
    argument = @kernel naad_fill_argument_kernel(x::Vector{Float64}, s::Float64) = begin
        y = naad_fill_argument(x, s)
        score = sum(abs2, y)
    end
    local_number = @kernel naad_fill_local_kernel(x::Vector{Float64}, s::Float64) = begin
        y = naad_fill_local(x, s)
        score = sum(abs2, y)
    end
    block = @kernel naad_fill_block_kernel(x::Vector{Float64}, s::Float64) = begin
        y = begin
            out = fill(x[1] * s, length(x))
            for i in 2:length(x)
                out[i] += x[i]
            end
            out
        end
        score = sum(abs2, y)
    end
    warm_value(k, x, s) = (k(x, s); @allocated k(x, s))
    warm_bytes(prep, g, x, s) = (ad_value_and_gradient!(prep, g, x, s);
                                 @allocated ad_value_and_gradient!(prep, g, x, s))
    x, s = 2.0 .+ sin.(1:6), 0.7
    @testset "$name" for (name, spec) in pairs((; literal, computed, argument, local_number, block))
        plain = prepare(spec; have = (:x, :s), want = :score)
        buffered = prepare_nonallocating(plain, x, s)
        @test count(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables) == 1
        # Another number, another length, and back.
        for (point, t) in ((x, s), (x, -0.3), (1.5 .+ cos.(1:9), 0.4), (x, s))
            @test buffered(point, t) == plain(point, t)
            @test warm_value(buffered, point, t) == 0
        end
        expected = prepare_ad(plain, NA_AD_BACKEND, x, s; active = :x)
        actual = prepare_ad(buffered, NA_AD_BACKEND, x, s; active = :x)
        grad, reference = similar(x), similar(x)
        for (point, t) in ((x, s), (1.0 .- cos.(1:6), -0.3), (x, s))
            value, _ = ad_value_and_gradient!(actual, grad, point, t)
            oracle, _ = ad_value_and_gradient!(expected, reference, point, t)
            @test value == oracle
            @test grad ≈ reference
        end
        @test warm_bytes(actual, grad, x, s) == 0
        # The slope of the number itself.
        expected = prepare_ad(plain, NA_AD_BACKEND, x, s; active = :s)
        actual = prepare_ad(buffered, NA_AD_BACKEND, x, s; active = :s)
        for t in (s, -0.3, s)
            value, slope = ad_value_and_gradient(actual, x, t)
            oracle, reference_slope = ad_value_and_gradient(expected, x, t)
            @test value == oracle
            @test slope ≈ reference_slope
        end
    end
    # A previous result passed back in is never the array the next one is written to.
    let plain = prepare(computed; have = (:x, :s), want = :y)
        k = prepare_nonallocating(plain, x[1:5], s)
        old = k(x[1:5], s)
        saved = copy(old)
        result = k(old, s)
        @test result == plain(saved, s)
        @test old == saved
        same = prepare(argument; have = (:x, :s), want = :y)
        k = prepare_nonallocating(same, x, s)
        old = k(x, s)
        saved = copy(old)
        result = k(old, 0.2)
        @test result == same(saved, 0.2)
        @test !Base.mightalias(result, old)
        @test old == saved
    end
    # An author's own method and own function run, and so does `fill` of an array.
    counted = @kernel naad_fill_counted_kernel(x::Vector{Float64}, c::NaadCount) = begin
        y = naad_fill_counted(x, c)
    end
    k = prepare_nonallocating(counted, x, NaadCount(6))
    for _ in 1:3
        @test k(x, NaadCount(6)) == [1.0; x[2:end]]
    end
    # Also where the array does not leave the helper.
    total = @kernel naad_fill_counted_total_kernel(x::Vector{Float64}, c::NaadCount) = begin
        score = naad_fill_counted_total(x, c)
    end
    k = prepare_nonallocating(total, x, NaadCount(6))
    for _ in 1:3
        @test k(x, NaadCount(6)) == 1.0 + x[6]
    end
    own = @kernel naad_fill_own_kernel(x::Vector{Float64}) = begin
        y = NaadOwnFill.filled(x)
    end
    k = prepare_nonallocating(own, x)
    @test k(x) == k(x) == [1.5; (0.5 .+ (2:6)) .* x[2:end]]
    vectors = @kernel naad_fill_vectors_kernel(x::Vector{Float64}) = begin
        score = naad_fill_vectors(x)
    end
    k = prepare_nonallocating(vectors, x)
    @test k(x) == k(x) == 0.5 + x[2]
    @test !any(op -> op isa ReactiveKernels._FillForUpdate, k.callables)
end

# A number, or a size, whose call changes something: it counts how often it runs. The
# array `w` keeps its buffer, so the helper is lowered also where `out` gets no step.
const NAAD_DRAWS = Ref(0)
naad_draw(a) = (NAAD_DRAWS[] += 1; a + NAAD_DRAWS[])
@traceable function naad_fill_drawn(x, other)
    w = x .* 2
    out = fill(naad_draw(x[1]), length(x))
    for i in 2:length(x)
        out[i] += w[i]
    end
    out
end
@traceable function naad_fill_drawn_tuple(x, other)
    w = x .* 2
    out = fill(naad_draw(x[1]), (length(x), 2))
    for i in 2:length(x)
        out[i, 2] += w[i]
    end
    out
end
@traceable function naad_fill_drawn_total(x, other)
    w = x .* 2
    out = fill(naad_draw(x[1]), length(x))
    for i in 2:length(x)
        out[i] += w[i]
    end
    sum(out)
end
@traceable function naad_fill_drawn_size(x, other)
    w = x .* 2
    out = fill(0.5, (length(x) + Int(naad_draw(0)),))
    for i in 2:length(x)
        out[i] += w[i]
    end
    out
end

@testset "a helper computes the number and the sizes of its fill once per call" begin
    # Beside an input whose declared type is not concrete, no step can make the array and
    # the call runs as written. With example arguments, their own types count.
    @testset "$f, $O" for f in (:naad_fill_drawn, :naad_fill_drawn_tuple, :naad_fill_drawn_total,
                                :naad_fill_drawn_size),
                          O in (Vector{Float64}, StridedVector{Float64}, Array{Float64}, AbstractVector)
        spec = @eval @kernel $(Symbol(f, :_kernel))(x::Vector{Float64}, other::$O) = begin
            y = $f(x, other)
        end
        plain = prepare(spec; have = (:x, :other), want = :y)
        other = [0.5, 1.0]
        points = ([1.0, 2.0, 3.0], [2.0, 1.0, 4.0, 5.0], [3.0, 2.0], [1.0, 2.0, 3.0])
        NAAD_DRAWS[] = 0
        wanted = [copy(plain(x, other)) for x in points]
        @test NAAD_DRAWS[] == length(points)
        for k in (prepare_nonallocating(plain), prepare_nonallocating(plain, first(points), other))
            NAAD_DRAWS[] = 0
            @test [copy(k(x, other)) for x in points] == wanted
            @test NAAD_DRAWS[] == length(points)
        end
        concrete = isconcretetype(O)
        @test count(op -> op isa ReactiveKernels._FillForUpdate,
                    prepare_nonallocating(plain).callables) == concrete
    end
end

# A helper may take its index data whole, as a named tuple or an immutable
# struct of sizes and integer vectors, read its fields (`D.n`, `D.ro[g]`), and
# put its loops and reads under `@inbounds`: the array stays owned storage, for
# the primal and its shadow (snag `traceable-helper-670ed675`: a whole `D`
# argument, even one the helper never read, and any `@inbounds` made a model's
# Gaussian helpers allocate their results and shadows on every gradient).
@traceable function naad_bundle_unused(D, x)
    out = zeros(length(x))
    for i in eachindex(x)
        out[i] = 2 * x[i]
    end
    out
end
@traceable function naad_bundle_groups(D, x)
    out = zeros(D.n)
    for g in 1:length(D.K)
        for k in 1:D.K[g]
            i = D.ro[g] + k
            out[i] = x[i] * g + length(D.rows)
        end
    end
    out
end
@traceable function naad_bundle_inbounds(D, x)
    out = zeros(length(D.rows))
    @inbounds for i in eachindex(out)
        # A value read under `@inbounds` keeps its type: `sin` takes only bits
        # values in an update.
        t = @inbounds x[D.rows[i]]
        out[i] = sin(t) * D.scale.s
    end
    out
end
struct NaadIndexBundle
    n::Int
    ro::Vector{Int}
    K::Vector{Int}
    rows::Vector{Int}
    scale::@NamedTuple{s::Float64}
end
@traceable function naad_bundle_shift(D, x)
    out = zeros(length(x))
    for i in eachindex(x)
        out[i] = D.w[i] + x[i]
    end
    out
end
# A `getproperty` of its own may compute what a field read returns, so the
# update does not read such a struct's fields.
struct NaadDoubledBundle
    w::Vector{Float64}
end
Base.getproperty(b::NaadDoubledBundle, name::Symbol) =
    name === :w ? 2 .* getfield(b, :w) : getfield(b, name)
mutable struct NaadMutableBundle
    w::Vector{Float64}
end

@testset "reverse through fill-and-store helpers over index bundles and @inbounds" begin
    unused = @kernel naad_bundle_unused_kernel(x::Vector{Float64}, D) = begin
        y = naad_bundle_unused(D, x)
        score = sum(abs2, y)
    end
    groups = @kernel naad_bundle_groups_kernel(x::Vector{Float64}, D) = begin
        y = naad_bundle_groups(D, x)
        score = sum(abs2, y)
    end
    inbounds = @kernel naad_bundle_inbounds_kernel(x::Vector{Float64}, D) = begin
        y = naad_bundle_inbounds(D, x)
        score = sum(abs2, y)
    end
    block = @kernel naad_bundle_block_kernel(x::Vector{Float64}, D) = begin
        y = begin
            out = zeros(D.n)
            @inbounds for i in 1:D.n
                out[i] = x[D.rows[i]] + D.scale.s
            end
            out
        end
        score = sum(abs2, y)
    end
    x = 2.0 .+ sin.(1:12)
    named = (; n = 12, ro = [0, 4, 8], K = [4, 4, 4], rows = collect(12:-1:1),
             scale = (; s = 0.5))
    bundles = (named, NaadIndexBundle(named...))
    warm_value(k, x, D) = (k(x, D); @allocated k(x, D))
    warm_bytes(prep, g, x, D) = (ad_value_and_gradient!(prep, g, x, D);
                                 @allocated ad_value_and_gradient!(prep, g, x, D))
    @testset "$name" for (name, spec) in pairs((; unused, groups, inbounds, block))
        # One reference gradient serves both forms of the bundle.
        expected = prepare_ad(prepare(spec; have = (:x, :D), want = :score),
                              NA_AD_BACKEND, x, named; active = :x)
        @testset "over a $(D isa NamedTuple ? "named tuple" : "struct")" for D in bundles
            plain = prepare(spec; have = (:x, :D), want = :score)
            buffered = prepare_nonallocating(plain, x, D)
            @test count(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables) == 1
            actual = prepare_ad(buffered, NA_AD_BACKEND, x, D; active = :x)
            grad, reference = similar(x), similar(x)
            for point in (x, 1.0 .- cos.(1:12), x)
                @test buffered(point, D) == plain(point, D)
                value, _ = ad_value_and_gradient!(actual, grad, point, D)
                oracle, _ = ad_value_and_gradient!(expected, reference, point, named)
                @test value ≈ oracle rtol = 1e-14
                @test grad ≈ reference
            end
            @test warm_value(buffered, x, D) == 0
            @test warm_bytes(actual, grad, x, D) == 0
        end
    end
    # The update keeps `@inbounds` where the helper has it, and only there.
    let code = string(code_expr(prepare_nonallocating(
            prepare(inbounds; have = (:x, :D), want = :score), x, named)))
        @test occursin("\$(Expr(:inbounds, true))", code)
    end
    # A previous result passed back inside the bundle is never the buffer the
    # next result is written to.
    shift = @kernel naad_bundle_shift_kernel(x::Vector{Float64}, D) = begin
        y = naad_bundle_shift(D, x)
    end
    k = prepare_nonallocating(shift, x, (; w = ones(12)))
    @test any(op -> op isa ReactiveKernels._FillForUpdate, k.callables)
    old = k(x, (; w = ones(12)))
    saved = copy(old)
    result = k(x, (; w = old))
    @test result == saved .+ x
    @test !Base.mightalias(result, old)
    @test old == saved
    # A struct whose `getproperty` computes its fields, and a mutable one, are
    # read by the helper itself, which makes its array as written.
    plain = prepare(shift; have = (:x, :D), want = :y)
    for (D, w) in ((NaadDoubledBundle(ones(12)), 2.0), (NaadMutableBundle(ones(12)), 1.0))
        k = prepare_nonallocating(plain, x, D)
        @test !any(op -> op isa ReactiveKernels._FillForUpdate, k.callables)
        @test k(x, D) == plain(x, D) == w .+ x
    end
end

# A helper that compares a bundle's `Val` field with `Val(:symbol)`, passes a
# type to a call (`floor(Int, t)`) or searches with a `while` loop writes its
# fresh array in place too.
@traceable function naad_update_symbol(D, x)
    out = zeros(length(x))
    for i in eachindex(x)
        if D.mode === Val(:square)
            out[i] = x[i]^2 + D.w[i]
        else
            out[i] = 2 * x[i] + D.w[i]
        end
    end
    out
end
@traceable function naad_update_type_argument(D, x)
    out = zeros(length(x))
    for i in eachindex(x)
        k = min(floor(Int, abs(x[i]) * 3), 2)
        out[i] = (k + 1) * x[i] + D.w[k+1]
    end
    out
end
@traceable function naad_update_while(D, x)
    out = zeros(length(x))
    @inbounds for i in eachindex(x)
        # The first weight from `i` on that is not zero, or the last one.
        k = i
        while k < length(x) && D.w[k] == 0.0
            k += 1
        end
        out[i] = D.w[k] * x[i]
    end
    out
end

@testset "reverse through fill-and-store helpers with Val symbols, type arguments and while loops" begin
    symbol = @kernel naad_update_symbol_kernel(x::Vector{Float64}, D) = begin
        y = naad_update_symbol(D, x)
        score = sum(abs2, y)
    end
    type_argument = @kernel naad_update_type_argument_kernel(x::Vector{Float64}, D) = begin
        y = naad_update_type_argument(D, x)
        score = sum(abs2, y)
    end
    search = @kernel naad_update_while_kernel(x::Vector{Float64}, D) = begin
        y = naad_update_while(D, x)
        score = sum(abs2, y)
    end
    weights(n) = [isodd(i ÷ 2) ? 0.0 : 0.5 + i / n for i in 1:n]
    warm_value(k, x, D) = (k(x, D); @allocated k(x, D))
    warm_bytes(prep, g, x, D) = (ad_value_and_gradient!(prep, g, x, D);
                                 @allocated ad_value_and_gradient!(prep, g, x, D))
    x = 0.9 .* sin.(1:12)
    for spec in (symbol, type_argument, search), mode in (Val(:square), Val(:double))
        D = (; w = weights(12), mode)
        plain = prepare(spec; have = (:x, :D), want = :score)
        buffered = prepare_nonallocating(plain, x, D)
        @test count(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables) == 1
        expected = prepare_ad(plain, NA_AD_BACKEND, x, D; active = :x)
        actual = prepare_ad(buffered, NA_AD_BACKEND, x, D; active = :x)
        grad, reference = similar(x), similar(x)
        # Points on both sides of `floor`'s steps, and the first again.
        for point in (x, 1.0 .- cos.(1:12), x)
            @test buffered(point, D) == plain(point, D)
            value, _ = ad_value_and_gradient!(actual, grad, point, D)
            oracle, _ = ad_value_and_gradient!(expected, reference, point, D)
            @test value == oracle
            @test grad ≈ reference
        end
        @test warm_value(buffered, x, D) == 0
        @test warm_bytes(actual, grad, x, D) == 0
    end
    # Each branch reads the field's value, not the first bundle's.
    let plain = prepare(symbol; have = (:x, :D), want = :y)
        for mode in (Val(:square), Val(:double))
            D = (; w = weights(12), mode)
            k = prepare_nonallocating(plain, x, D)
            @test k(x, D) == plain(x, D) ==
                (mode === Val(:square) ? x .^ 2 : 2 .* x) .+ D.w
        end
    end
    # The search stays one runtime loop whatever the length, and an empty input
    # runs it no time.
    let plain = prepare(search; have = (:x, :D), want = :score)
        code(n) = string(code_expr(prepare_nonallocating(
            plain, sin.(1:n), (; w = weights(n), mode = Val(:square)))))
        @test count("while ", code(4)) == count("while ", code(40)) == 1
        k = prepare_nonallocating(plain, x, (; w = weights(12), mode = Val(:square)))
        empty = (; w = Float64[], mode = Val(:square))
        @test k(Float64[], empty) == plain(Float64[], empty) == 0.0
    end
end

# A helper that returns its array from inside a branch, before the stores the
# other paths run, writes it in place too (todo 0vgqgxf). `@traceable` moves
# the statements after the `if` into each arm that does not return, so the
# body ends in an `if` whose every path ends with the array. An `@inbounds`
# loop inside the returning arm stays whole.
@traceable function naad_update_early_return(D, x)
    out = zeros(length(x))
    if D.mode === Val(:square)
        @inbounds for i in eachindex(x)
            out[i] = x[i]^2 + D.w[i]
        end
        return out
    end
    for i in eachindex(x)
        out[i] = 2 * x[i] + D.w[i]
    end
    out
end
# Returns from an `elseif` chain: the first arm returns, the second goes on,
# and the last returns the zeros as made.
@traceable function naad_update_early_return_chain(D, x)
    out = zeros(length(x))
    if D.mode === Val(:square)
        for i in eachindex(x)
            out[i] = x[i]^2
        end
        return out
    elseif D.mode === Val(:double)
        for i in eachindex(x)
            out[i] = 2 * x[i]
        end
    else
        return out
    end
    for i in eachindex(x)
        out[i] += D.w[i]
    end
    return out
end

@testset "reverse through fill-and-store helpers that return from a branch" begin
    early = @kernel naad_update_early_return_kernel(x::Vector{Float64}, D) = begin
        y = naad_update_early_return(D, x)
        score = sum(abs2, y)
    end
    chain = @kernel naad_update_early_return_chain_kernel(x::Vector{Float64}, D) = begin
        y = naad_update_early_return_chain(D, x)
        score = sum(abs2, y)
    end
    weights(n) = [0.5 + i / n for i in 1:n]
    warm_value(k, x, D) = (k(x, D); @allocated k(x, D))
    warm_bytes(prep, g, x, D) = (ad_value_and_gradient!(prep, g, x, D);
                                 @allocated ad_value_and_gradient!(prep, g, x, D))
    x = 0.9 .* sin.(1:12)
    for (spec, modes) in ((early, (Val(:square), Val(:double))),
                          (chain, (Val(:square), Val(:double), Val(:none))))
        for mode in modes
            D = (; w = weights(12), mode)
            plain = prepare(spec; have = (:x, :D), want = :score)
            buffered = prepare_nonallocating(plain, x, D)
            @test count(op -> op isa ReactiveKernels._FillForUpdate, buffered.callables) == 1
            expected = prepare_ad(plain, NA_AD_BACKEND, x, D; active = :x)
            actual = prepare_ad(buffered, NA_AD_BACKEND, x, D; active = :x)
            grad, reference = similar(x), similar(x)
            for point in (x, 1.0 .- cos.(1:12), x)
                @test buffered(point, D) == plain(point, D)
                value, _ = ad_value_and_gradient!(actual, grad, point, D)
                oracle, _ = ad_value_and_gradient!(expected, reference, point, D)
                @test value == oracle
                @test grad ≈ reference
            end
            @test warm_value(buffered, x, D) == 0
            @test warm_bytes(actual, grad, x, D) == 0
        end
    end
    # Each path stores what the helper's own path stores; the path that
    # returns first runs none of the stores after its `if`.
    let plain = prepare(chain; have = (:x, :D), want = :y)
        for mode in (Val(:square), Val(:double), Val(:none))
            D = (; w = weights(12), mode)
            k = prepare_nonallocating(plain, x, D)
            @test k(x, D) == plain(x, D) ==
                (mode === Val(:square) ? x .^ 2 :
                 mode === Val(:double) ? 2 .* x .+ D.w : zeros(12))
        end
    end
end

# Callees that are not `@traceable`, so the program calls them as they are:
# one fills blocks of a fresh array, another factors each block in place on a
# view of it, by hand or with LAPACK (todo 0vgqgxf).
function naad_fill_blocks!(L, D, R, s)
    m = D.m
    for b in 1:D.nb, j in 1:m, i in 1:m
        L[(b - 1) * m * m + (j - 1) * m + i] = i == j ? s + R[b] + i : 0.1 * R[b] / (i + j)
    end
    L
end
function naad_cholesky_blocks!(L, D)
    m = D.m
    for b in 1:D.nb
        A = reshape(view(L, (b - 1) * m * m + 1 : b * m * m), m, m)
        for j in 1:m
            for k in 1:j-1
                A[j, j] -= A[j, k]^2
            end
            A[j, j] = sqrt(A[j, j])
            for i in j+1:m
                for k in 1:j-1
                    A[i, j] -= A[i, k] * A[j, k]
                end
                A[i, j] /= A[j, j]
            end
        end
    end
    L
end
function naad_potrf_blocks!(L, D)
    m = D.m
    for b in 1:D.nb
        LinearAlgebra.LAPACK.potrf!('L', reshape(view(L, (b - 1) * m * m + 1 : b * m * m), m, m))
    end
    L
end
const NAAD_OTHER_ARM = Ref(0)
naad_other_factor(D, R, s) = (NAAD_OTHER_ARM[] += 1; [s * R[b] for b in 1:D.nb for _ in 1:D.m * D.m])
# The array is made under a branch the bundle's type decides, sized by its
# fields, and filled and factored by the callees above.
@traceable function naad_static_factor(D, R, s)
    if D.factor === Val(:fused)
        L = zeros(D.nb * D.m * D.m)
        naad_fill_blocks!(L, D, R, s)
        naad_cholesky_blocks!(L, D)
    else
        L = naad_other_factor(D, R, s)
    end
    L
end
@traceable function naad_static_potrf(D, R, s)
    if D.factor === Val(:fused)
        L = zeros(D.nb * D.m * D.m)
        naad_fill_blocks!(L, D, R, s)
        naad_potrf_blocks!(L, D)
    else
        L = naad_other_factor(D, R, s)
    end
    L
end
naad_fill_all!(L, R) = (for i in eachindex(L); L[i] = 2 * R[mod1(i, length(R))]; end; L)

@testset "reverse through a fresh array that opaque calls fill, made under a static branch" begin
    by_hand = @kernel naad_static_factor_kernel(R::Vector{Float64}, s::Float64, D) = begin
        L = naad_static_factor(D, R, s)
        score = sum(abs2, L)
    end
    lapack = @kernel naad_static_potrf_kernel(R::Vector{Float64}, s::Float64, D) = begin
        L = naad_static_potrf(D, R, s)
        score = sum(abs2, L)
    end
    warm_value(k, R, s, D) = (k(R, s, D); @allocated k(R, s, D))
    warm_bytes(prep, g, R, s, D) = (ad_value_and_gradient!(prep, g, R, s, D);
                                    @allocated ad_value_and_gradient!(prep, g, R, s, D))
    R, s = 0.5 .+ 0.25 .* sin.(1:40), 2.0
    fused = (; nb = 40, m = 4, factor = Val(:fused))
    for spec in (by_hand, lapack)
        plain = prepare(spec; have = (:R, :s, :D), want = :score)
        NAAD_OTHER_ARM[] = 0
        buffered = prepare_nonallocating(plain, R, s, fused)
        # The array is a buffer of the program, and only the arm the bundle's
        # type takes runs, when preparing too.
        @test count(op -> op isa ReactiveKernels._FillConstructorStep, called_ops(buffered)) == 1
        expected = prepare_ad(plain, NA_AD_BACKEND, R, s, fused; active = :R)
        actual = prepare_ad(buffered, NA_AD_BACKEND, R, s, fused; active = :R)
        grad, reference = similar(R), similar(R)
        for point in (R, 1.0 .- 0.2 .* cos.(1:40), R)
            @test buffered(point, s, fused) == plain(point, s, fused)
            value, _ = ad_value_and_gradient!(actual, grad, point, s, fused)
            oracle, _ = ad_value_and_gradient!(expected, reference, point, s, fused)
            @test value == oracle
            @test grad ≈ reference rtol = 1e-12
        end
        @test warm_value(buffered, R, s, fused) == 0
        spec === by_hand && @test warm_bytes(actual, grad, R, s, fused) == 0
        @test NAAD_OTHER_ARM[] == 0
        # The other arm, for a bundle that takes it, as the helper runs it.
        @testset "the other arm" begin
            other = (; nb = 40, m = 4, factor = Val(:other))
            k = prepare_nonallocating(plain, R, s, other)
            @test count(op -> op isa ReactiveKernels._FillConstructorStep, called_ops(k)) == 0
            @test k(R, s, other) == plain(R, s, other)
            g = similar(R)
            ad_value_and_gradient!(prepare_ad(k, NA_AD_BACKEND, R, s, other; active = :R), g, R, s, other)
            ad_value_and_gradient!(prepare_ad(plain, NA_AD_BACKEND, R, s, other; active = :R),
                                   reference, R, s, other)
            @test g ≈ reference rtol = 1e-12
            @test NAAD_OTHER_ARM[] > 0
        end
    end
    # A fresh array of a literal size depends on no input. The reverse pass
    # keeps it a buffer of its own when a call writes the active input into
    # it, rather than a constant, through which the gradient was lost.
    @testset "an array of a literal size" begin
        literal = @kernel naad_literal_fill_kernel(R::Vector{Float64}) = begin
            L = naad_fill_all!(zeros(40), R)
            score = sum(abs2, L)
        end
        plain = prepare(literal; have = (:R,), want = :score)
        buffered = prepare_nonallocating(plain, R)
        expected = prepare_ad(plain, NA_AD_BACKEND, R; active = :R)
        actual = prepare_ad(buffered, NA_AD_BACKEND, R; active = :R)
        grad, reference = similar(R), similar(R)
        for point in (R, 2 .* R)
            ad_value_and_gradient!(actual, grad, point)
            ad_value_and_gradient!(expected, reference, point)
            @test grad == reference
            @test reference == 8 .* point
        end
        warm_once(prep, g, R) = (ad_value_and_gradient!(prep, g, R);
                                 @allocated ad_value_and_gradient!(prep, g, R))
        @test warm_once(actual, grad, R) == 0
    end
end

# A named tuple of any width is checked for aliases field by field, so a kernel
# over one is prepared with `type_stability = :error`. Julia builds the `values`
# of more than 32 fields with a call dispatched at run time (snag
# `namedtuple-over-fb8dab52`: the chart data of a model, at least 75 fields).
naad_wide_bundle(n, w) = NamedTuple{(:w, (Symbol(:f, i) for i in 2:n)...)}(
    (w, (isodd(i) ? float(i) : [float(i)] for i in 2:n)...))
@traceable function naad_bundle_update(D, x)
    out = copy(x)
    for i in eachindex(x)
        out[i] = D.w[i] + out[i]
    end
    out
end

# Before a step fills its array again it compares the array's address with those of
# the named tuple's arrays. Where that check is not inlined, an Enzyme without the
# repair makes a zero-filled copy of the last of them on every gradient call. The
# gradient is right. This needs only Enzyme
# (`benchmark/repro_enzyme_const_compared_address.jl`, Enzyme snag
# `const-array-comp-692ff5bf`), so the control below asks that Enzyme.
@noinline naad_apart(c, data) = pointer(c) != pointer(data[1])
@noinline naad_reused(c, data) = naad_apart(c, data) ? c : zero(c)
function naad_compared_address(x, contexts::Vararg{Any,N}) where {N}
    data, buffers = contexts
    y = naad_reused(buffers[1], data)
    for i in eachindex(x)
        y[i] = data[1][i] + x[i]
    end
    sum(abs2, y)
end
function naad_compared_address_bytes()
    x, dx, data = ones(12), zeros(12), (ones(12),)
    buffers, shadows = (zeros(12),), (zeros(12),)
    gradient!(dx, x, data, buffers, shadows) = (Enzyme.autodiff(Enzyme.Reverse,
        naad_compared_address, Enzyme.Active, Enzyme.Duplicated(x, dx), Enzyme.Const(data),
        Enzyme.Duplicated(buffers, shadows)); nothing)
    gradient!(dx, x, data, buffers, shadows)
    @allocated gradient!(dx, x, data, buffers, shadows)
end

@testset "reverse through owned arrays over a named tuple of $n fields" for n in (32, 33, 75)
    fill_step = @kernel naad_wide_fill(x::Vector{Float64}, D) = begin
        y = naad_bundle_shift(D, x)
        score = sum(abs2, y)
    end
    copy_step = @kernel naad_wide_copy(x::Vector{Float64}, D) = begin
        y = naad_bundle_update(D, x)
        score = sum(abs2, y)
    end
    x = 2.0 .+ sin.(1:12)
    w = cos.(1:12)
    wide = naad_wide_bundle(n, w)
    warm_value(k, x, D) = (k(x, D); @allocated k(x, D))
    warm_bytes(prep, g, x, D) = (ad_value_and_gradient!(prep, g, x, D);
                                 @allocated ad_value_and_gradient!(prep, g, x, D))
    for spec in (fill_step, copy_step),
        D in (wide, (; w, inner = wide), (; w, fields = values(wide)))
        k = prepare_nonallocating(spec, x, D; have = (:x, :D), want = :score,
                                  type_stability = :error)
        @test any(op -> op isa Union{ReactiveKernels._FillForUpdate,
                                     ReactiveKernels._CopyForUpdate}, k.callables)
        for point in (x, 1.0 .- w, x)
            @test k(point, D) ≈ sum(abs2, w .+ point)
        end
        @test warm_value(k, x, D) == 0
        # The limits at and past 32 fields are the primal's own, which its
        # preparation refuses: one width checks the gradient.
        n == 75 || continue
        prep = prepare_ad(k, NA_AD_BACKEND, x, D; active = :x, type_stability = :error)
        grad = similar(x)
        for point in (x, 1.0 .- w, x)
            value, _ = ad_value_and_gradient!(prep, grad, point, D)
            @test value ≈ sum(abs2, w .+ point)
            @test grad ≈ 2 .* (w .+ point)
        end
        bytes = warm_bytes(prep, grad, x, D)
        @test bytes == 0 broken = bytes > 0 && naad_compared_address_bytes() > 0
    end
    # A previous result passed back in the first or the last of the fields is
    # never the buffer the next result is written to.
    shift = @kernel naad_wide_shift(x::Vector{Float64}, D) = begin
        y = naad_bundle_shift(D, x)
    end
    for at_end in (false, true)
        bundle(old) = at_end ? merge(naad_wide_bundle(n, w), (; last = old)) :
            merge(naad_wide_bundle(n, old), (; last = w))
        k = prepare_nonallocating(shift, x, bundle(copy(w)); type_stability = :error)
        old = k(x, bundle(copy(w)))
        saved = copy(old)
        result = k(x, bundle(old))
        @test !Base.mightalias(result, old)
        @test old == saved
        @test result == (at_end ? w : saved) .+ x
    end
end

# Comprehensions are owned storage in the non-allocating program and in its
# reverse shadow: the array is one reused buffer that plain loops fill, and a
# running scan over a comprehension accumulates in those loops (snag
# `cumprod-of-a-com-a332cb08`: the same table written as a gather through an
# index matrix reused its buffers, and written as a comprehension allocated the
# table, its scan and both shadows on every gradient).
naad_squash(x) = 1 / (1 + exp(-x))
@traceable naad_lag_table(h, n, d) = [1 - h[min(c + j - 1, n)] for c in 1:n, j in 1:d]

@testset "reverse through comprehensions" begin
    product = @kernel naad_comprehension_product(x::Vector{Float64}, w::Vector{Float64},
            n::Int, d::Int) = begin
        h = naad_squash.(x)
        u = cumprod([1 - h[min(c + j - 1, n)] for c in 1:n, j in 1:d]; dims = 2)
        score = sum(abs2, u * w)
    end
    typed = @kernel naad_comprehension_typed(x::Vector{Float64}, w::Vector{Float64},
            n::Int, d::Int) = begin
        h = naad_squash.(x)
        u = cumsum(Float64[1 - h[min(c + j - 1, n)] for c in 1:n, j in 1:d]; dims = 1)
        score = sum(abs2, u * w)
    end
    bound = @kernel naad_comprehension_bound(x::Vector{Float64}, w::Vector{Float64},
            n::Int, d::Int) = begin
        h = naad_squash.(x)
        q = [1 - h[min(c + j - 1, n)] for c in 1:n, j in 1:d]
        u = cumprod(q; dims = 2)
        score = sum(abs2, u * w) + q[1, 1]
    end
    helper = @kernel naad_comprehension_helper(x::Vector{Float64}, w::Vector{Float64},
            n::Int, d::Int) = begin
        h = naad_squash.(x)
        q = naad_lag_table(h, n, d)
        score = sum(abs2, q * w)
    end
    # Vector and range iterators, a branch and scalar statements in the value.
    elements = @kernel naad_comprehension_elements(x::Vector{Float64}, w::Vector{Float64},
            n::Int, d::Int) = begin
        q = [begin
                 s = v * w[k]
                 s > 0 ? exp(-s) : s^2
             end for v in x, k in d:-1:1]
        score = sum(abs2, q)
    end
    # The same tables as `collect` of a generator, as BRM's RKBRMI writes a
    # model's comprehension, with its module-qualified calls (co-report
    # `bfd4f2ed`).
    collected = @kernel naad_comprehension_collected(x::Vector{Float64}, w::Vector{Float64},
            n::Int, d::Int) = begin
        h = naad_squash.(x)
        u = cumprod(Base.collect(1 - h[Base.min(c + j - 1, n)] for c in 1:n, j in 1:d); dims = 2)
        score = sum(abs2, u * w)
    end
    collected_typed = @kernel naad_comprehension_collected_typed(x::Vector{Float64},
            w::Vector{Float64}, n::Int, d::Int) = begin
        h = naad_squash.(x)
        q = Base.collect(Float64, (1 - h[Base.min(c + j - 1, n)] for c in 1:n, j in 1:d))
        u = cumsum(q; dims = 1)
        score = sum(abs2, u * w) + q[1, 1]
    end
    # Entries that sum a generator: the diagonal sums of a survival table, as
    # a model's mean writes them (todo `03rvawl`), seeded and filtered too.
    diagonal = @kernel naad_comprehension_diagonal(x::Vector{Float64}, w::Vector{Float64},
            n::Int, d::Int) = begin
        h = naad_squash.(x)
        P = cumprod([1 - h[min(c + j - 1, n)] for c in 1:n, j in 1:d]; dims = 2)
        m = [sum(P[t - l + 1, l] * w[l] for l in 1:min(t, d)) for t in 1:n]
        score = sum(abs2, m)
    end
    diagonal_collected = @kernel naad_comprehension_diagonal_collected(x::Vector{Float64},
            w::Vector{Float64}, n::Int, d::Int) = begin
        h = naad_squash.(x)
        P = cumprod(Base.collect(1 - h[Base.min(c + j - 1, n)] for c in 1:n, j in 1:d); dims = 2)
        m = Base.collect(Base.sum(P[t - l + 1, l] * w[l] for l in 1:Base.min(t, d))
                         for t in 1:n)
        score = sum(abs2, m)
    end
    diagonal_seeded = @kernel naad_comprehension_diagonal_seeded(x::Vector{Float64},
            w::Vector{Float64}, n::Int, d::Int) = begin
        h = naad_squash.(x)
        m = [sum(h[t - l + 1] * w[l] for l in 1:d if l <= t; init = 0.0) for t in 1:n]
        score = sum(abs2, m)
    end
    # The same sums over the rows a plate collects, as a model writes a table
    # with one row per cell (snag `comprehension-su-fb5d9786`).
    diagonal_rows = @kernel naad_comprehension_diagonal_rows(x::Vector{Float64},
            w::Vector{Float64}, n::Int, d::Int) = begin
        h = naad_squash.(x)
        rows = plate(h) do hc
            hc .* w
        end
        m = [sum(rows[t - l + 1][l] * w[l] for l in 1:min(t, d)) for t in 1:n]
        score = sum(abs2, m)
    end
    diagonal_rows_scaled = @kernel naad_comprehension_diagonal_rows_scaled(x::Vector{Float64},
            w::Vector{Float64}, n::Int, d::Int) = begin
        h = naad_squash.(x)
        rows = plate(h) do hc
            hc .* w
        end
        m = Base.collect(x[1] * Base.sum(rows[t - l + 1][l] * w[l] for l in 1:Base.min(t, d))
                         for t in 1:n)
        score = sum(abs2, m)
    end
    n, d = 9, 4
    x, w = sin.(1:n), [0.3, 0.5, 0.2, 0.7]
    ordinary(spec) = prepare(spec; have = (:x, :w, :n, :d), want = :score)
    # The kernels of one entry are one function in two spellings, and share the
    # first one's reference gradient.
    @testset "$(join(keys(specs), " and "))" for (specs, steps) in (((; product, collected), 1), ((; typed), 1), ((; bound), 1), ((; helper), 1),
                           ((; elements), 1), ((; collected_typed), 1),
                           ((; diagonal, diagonal_collected), 2), ((; diagonal_seeded), 1),
                           ((; diagonal_rows), 1), ((; diagonal_rows_scaled), 1))
        expected = prepare_ad(ordinary(first(specs)), NA_AD_BACKEND, x, w, n, d; active = :x)
        @testset "$name" for (name, spec) in pairs(specs)
            plain = ordinary(spec)
            buffered = prepare_nonallocating(plain, x, w, n, d)
            @test count(op -> op isa ReactiveKernels._CollectStep, buffered.callables) == steps
            actual = prepare_ad(buffered, NA_AD_BACKEND, x, w, n, d; active = :x)
            grad, reference = similar(x), similar(x)
            for point in (x, cos.(1:n), x)
                @test buffered(point, w, n, d) == plain(point, w, n, d)
                value, _ = ad_value_and_gradient!(actual, grad, point, w, n, d)
                oracle, _ = ad_value_and_gradient!(expected, reference, point, w, n, d)
                @test value ≈ oracle rtol = 1e-14
                @test grad ≈ reference
            end
            # A changed size makes a fresh array of that size.
            y = cos.(1:13)
            @test buffered(y, w, 13, d) == plain(y, w, 13, d)
            @test buffered(x, w, n, d) == plain(x, w, n, d)
            warm_value(k, x) = (k(x, w, n, d); @allocated k(x, w, n, d))
            warm_bytes(prep, g, x) = (ad_value_and_gradient!(prep, g, x, w, n, d);
                                      @allocated ad_value_and_gradient!(prep, g, x, w, n, d))
            @test warm_value(buffered, x) == 0
            @test warm_bytes(actual, grad, x) == 0
        end
    end
end

# Comprehensions in a scan's step and in a plate's cells: the same value and
# gradient as ordinary preparation.
@testset "reverse through comprehensions in scan steps and plate cells" begin
    steps = @kernel naad_comprehension_steps(w::Vector{Float64}, xs::Vector{Float64},
            g0::Vector{Float64}) = begin
        outs::Vector{Float64} = scan(xs; init = g0) do carry, x
            scaled = carry .* x
            next = [0.5 * scaled[i] + w[i] * carry[max(i - 1, 1)] for i in 1:length(carry)]
            (next, sum(next))
        end
        total::Float64 = sum(outs)
    end
    ordinary = prepare(steps; have = (:w, :xs, :g0), want = :total)
    nonallocating = prepare_nonallocating(steps; have = (:w, :xs, :g0), want = :total)
    for n in (1, 2, 17)
        args = ([0.3, -0.2, 0.5], [sin(0.7t) for t in 1:n], [1.0, 2.0, 3.0])
        reference = prepare_ad(ordinary, NA_AD_BACKEND, args...; active = (:w, :g0))
        reverse = prepare_ad(nonallocating, NA_AD_BACKEND, args...; active = (:w, :g0))
        value, gradient = ad_value_and_gradient(reference, args...)
        # A second call reads the buffers the first one left behind.
        for _ in 1:2
            actual, g = ad_value_and_gradient(reverse, args...)
            @test actual == value
            @test all(map(isapprox, g, gradient))
        end
    end
    cells = @kernel naad_comprehension_cells(x::Vector{Float64}, offsets::Vector{Int},
            n::Int) = begin
        total = sum(plate(offsets) do o
            u = cumprod([1 - 0.1 * x[min(c + j + o, n)] for c in 1:3, j in 1:4]; dims = 2)
            sum(abs2, u)
        end)
    end
    x, offsets, n = sin.(1:9), [0, 2, 5], 9
    ordinary = prepare(cells; have = (:x, :offsets, :n), want = :total)
    nonallocating = prepare_nonallocating(cells; have = (:x, :offsets, :n), want = :total)
    @test nonallocating(x, offsets, n) == ordinary(x, offsets, n)
    reference = prepare_ad(ordinary, NA_AD_BACKEND, x, offsets, n; active = :x)
    reverse = prepare_ad(nonallocating, NA_AD_BACKEND, x, offsets, n; active = :x)
    value, gradient = ad_value_and_gradient(reference, x, offsets, n)
    for _ in 1:2
        actual, g = ad_value_and_gradient(reverse, x, offsets, n)
        @test actual == value
        @test g ≈ gradient
    end
end

# Plate cells that call one helper filling a fresh `ones` vector and another
# filling a fresh `zeros` matrix, both then overwritten by indexed stores. The
# non-allocating program keeps each buffer in a `Ref{Union{Nothing,T}}` slot
# and refills it with `fill!`. Enzyme before dogfood `3d12cdf5` (repair
# `:union_payload_loads`) copied the constant `1.0` fill into the shadow, so the
# buffered gradient gained the last cell's diagonal derivatives while the
# primal and the ordinary gradient stayed right (snag `nested-fill-help-2499e909`,
# Enzyme snag `union-ref-fill-o-cf1748eb`; Enzyme-only reproducer
# `benchmark/repro_enzyme_union_ref_fill.jl`).
@traceable function naad_cell_diagonal(z, K, P)
    out = ones(Float64, K)
    i, j, d = 1, 2, 1.0
    for p in 1:P
        d *= sqrt(1 - z[p]^2)
        if i + 1 < j
            i += 1
        else
            out[j] = d
            i, j, d = 1, j + 1, 1.0
        end
    end
    out
end
@traceable function naad_cell_factor(z, d, K, P)
    out = zeros(Float64, K, K)
    out[1, 1] = 1.0
    i, j, w = 1, 2, 1.0
    for p in 1:P
        out[j, i] = z[p] * w
        w = w * sqrt(1 - z[p]^2)
        if i + 1 < j
            i = i + 1
        else
            out[j, j] = d[j]
            i, j, w = 1, j + 1, 1.0
        end
    end
    out
end

@testset "reverse through plate cells of ones- and zeros-filled helpers" begin
    spec = @kernel naad_nested_fill(u::Vector{Float64}, K::Int, S::Int) = begin
        P = K * (K - 1) ÷ 2
        windows = [collect(((s - 1) * P + 1):(s * P)) for s in 1:S]
        cells = plate(windows, Ref(u), Ref(K), Ref(P)) do at, packed, width, count
            z = tanh.(packed[at])
            d = naad_cell_diagonal(z, width, count)
            naad_cell_factor(z, d, width, count)
        end
        stacked = Base.stack(cells)
        total = sum(stacked)
    end
    central(f, u) = map(eachindex(u)) do i
        a, b = copy(u), copy(u)
        a[i] += 1e-5
        b[i] -= 1e-5
        (f(a) - f(b)) / 2e-5
    end
    # Without the repair the buffered gradient is wrong on LLVM 18, and a zero
    # fill can fail to compile on LLVM 15 (`Cannot deduce type of memset`), so
    # it is not attempted.
    repaired = isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:union_payload_loads)
    # The two shapes of the report: two cells of a 2×2 factor, one 3×3 cell.
    for (K, S) in ((2, 2), (3, 1))
        n = S * K * (K - 1) ÷ 2
        u = 0.1 .* sin.(1:n)
        plain = prepare(spec; have = (:u, :K, :S), want = :total)
        buffered = prepare_nonallocating(plain, u, K, S)
        expected = prepare_ad(plain, NA_AD_BACKEND, u, K, S; active = :u)
        actual = repaired ? prepare_ad(buffered, NA_AD_BACKEND, u, K, S; active = :u) : nothing
        grad, reference = similar(u), similar(u)
        # Changed points through the same preparations, then the first again.
        for point in (u, 0.7 .* cos.(1:n), -0.4 .* sin.(1:n) .+ 0.2, u)
            oracle, _ = ad_value_and_gradient!(expected, reference, point, K, S)
            @test buffered(point, K, S) ≈ oracle
            @test reference ≈ central(x -> plain(x, K, S), point) rtol = 1e-6
            if repaired
                value, _ = ad_value_and_gradient!(actual, grad, point, K, S)
                @test value ≈ oracle
                @test grad ≈ reference
            else
                @test_skip false # needs Enzyme's repair :union_payload_loads
            end
        end
    end
end

# NA gradients stay size-invariant on every Julia version, bounds checks on.
# Registered Enzyme on Julia 1.12+ with `--check-bounds=yes` taped the shadow
# of a cached buffer's `Memory` pointer once per element when a loop stored
# into the buffer and the buffer was then stored back into its `Ref` slot
# (`repro_enzyme_reuse_or_similar_shadow_tape.jl`, Enzyme snag
# `julia-1-12-rever-30566488`). These checks pass on Julia 1.13.1 with the
# Enzyme dogfood line (b2bb4cb6), and the differentiated program no longer
# stores into its slots (`ReactiveKernels._ad_na_cache_driver`).

nlp_naad(x, m, s) = -0.5 * log(2π) - log(s) - 0.5 * ((x - m) / s)^2
g_prior_naad(q) = nlp_naad(q[1], 0.0, 5.0) + nlp_naad(q[2], 0.0, 5.0) +
                  nlp_naad(q[3], 0.0, 5.0) + nlp_naad(q[4], 0.0, 5.0)
g_eta_naad(a, b, X) = a .+ X * b
pois_ll_naad(Cf, eta, cterm) = sum(Cf .* eta) - sum(exp, eta) - cterm

function naad_poisson_data(n)
    yr = collect(range(-1.5, 1.5; length = n))
    X = hcat([yr .^ d for d in (1, 2, 3)]...)
    Cf = Float64.(1:n)
    cterm = sum(log, Cf .+ 1.0)
    X, Cf, cterm
end

naad_spec = @kernel naad_model(unconstrained, X, Cf, cterm) = begin
    a = unconstrained[1]
    b = unconstrained[2:4]
    eta = g_eta_naad(a, b, X)
    prior = g_prior_naad(unconstrained)
    likelihood = pois_ll_naad(Cf, eta, cterm)
    posterior = prior + likelihood
    return posterior
end

# The differentiated program's constants table and hidden operands. Bound and
# folded values leave the table as placeholders and cross as the pack.
naad_ad_constants(prepared) = prepared.call.constants === nothing ?
    prepared.call.f.call.value.constants : prepared.call.constants
naad_ad_callables(prepared) = prepared.call.callables === nothing ?
    prepared.call.f.call.value.callables : prepared.call.callables
naad_hidden(prepared) =
    ReactiveKernels._ad_hidden_operands(prepared.call, prepared.external_values)

@testset "prepare_ad over NonAllocatingKernel" begin
    @test Base.get_extension(ReactiveKernels,
                             :ReactiveKernelsMutatingFunctionsExt) !== nothing

    n = 2000
    X, Cf, cterm = naad_poisson_data(n)
    q = [0.2, 0.3, -0.1, 0.0]
    qalt = [0.5, -0.2, 0.1, 0.3]
    kb = prepare(naad_spec; have = (:unconstrained, :X, :Cf, :cterm),
                 want = :posterior, bound = (; X = X, Cf = Cf, cterm = cterm))
    # The HAVE ports are untyped, so only an exemplar-typed kernel keeps owned
    # cache slots (a step without a destination-passing method for concrete
    # types is a plain call); those slots are what the AD object threads.
    kbna = prepare_nonallocating(kb, q)
    prep = prepare_ad(kb, NA_AD_BACKEND, q; active = :unconstrained)
    prepna = prepare_ad(kbna, NA_AD_BACKEND, q; active = :unconstrained)

    @testset "owned Cache threading" begin
        @test length(prepna.external_values) == 2
        @test last(prepna.external_values) isa Cache
        untyped = prepare_nonallocating(kb)
        @test all(isnothing, untyped.caches)
        prepu = prepare_ad(untyped, NA_AD_BACKEND, q; active = :unconstrained)
        @test last(prepu.external_values) isa DifferentiationInterface.Constant
        gu = similar(q)
        g = similar(q)
        vu, _ = ad_value_and_gradient!(prepu, gu, q)
        v, _ = ad_value_and_gradient!(prep, g, q)
        @test vu == v
        @test gu ≈ g
    end

    @testset "repeat calls and fresh points match dataflow" begin
        for qq in (q, q, qalt, q)
            gna = similar(qq)
            g = similar(qq)
            vna, _ = ad_value_and_gradient!(prepna, gna, qq)
            v, _ = ad_value_and_gradient!(prep, g, qq)
            @test vna == v
            @test gna ≈ g
            # The AD object owns separate caches: interleaved primal calls
            # observe the kernel's own borrowed caches undisturbed.
            @test kbna(qq) ≈ v
        end
        @test ad_value_and_gradient(prepna, q)[2] ≈
              ad_value_and_gradient(prep, q)[2]
        @test naad_findiff(kb, qalt) ≈
              ad_value_and_gradient(prepna, qalt)[2] rtol = 1e-4
    end

    @testset "one-shot and pullback surfaces agree" begin
        @test ad_gradient(kbna, NA_AD_BACKEND, q;
                          active = :unconstrained) ≈
              ad_gradient(kb, NA_AD_BACKEND, q; active = :unconstrained)
        ppbna = prepare_ad_pullback(kbna, NA_AD_BACKEND, 1.0, q;
                                    active = :unconstrained)
        ppb = prepare_ad_pullback(kb, NA_AD_BACKEND, 1.0, q;
                                  active = :unconstrained)
        @test ad_pullback(ppbna, 2.5, q) ≈ ad_pullback(ppb, 2.5, q)
        @test ad_pullback(kbna, NA_AD_BACKEND, 2.5, q;
                          active = :unconstrained) ≈
              ad_pullback(kb, NA_AD_BACKEND, 2.5, q; active = :unconstrained)
    end

    @testset "bound views cross as owning copies" begin
        Xfull = copy(X)
        Xview = @view Xfull[:, :]
        kbv = prepare(naad_spec; have = (:unconstrained, :X, :Cf, :cterm),
                      want = :posterior,
                      bound = (; X = Xview, Cf = Cf, cterm = cterm))
        kbnav = prepare_nonallocating(kbv)
        prepv = prepare_ad(kbv, NA_AD_BACKEND, q; active = :unconstrained)
        prepnav = prepare_ad(kbnav, NA_AD_BACKEND, q;
                             active = :unconstrained)
        gv = similar(q)
        gvna = similar(q)
        vv, _ = ad_value_and_gradient!(prepv, gv, q)
        vvna, _ = ad_value_and_gradient!(prepnav, gvna, q)
        @test vvna == vv
        @test gvna ≈ gv
    end

    @testset "bound values cross as hidden operands" begin
        # `X * b` reaches BLAS `gemv`, an opaque call a plain reverse backend
        # cannot prove readonly when `X` is a field of the differentiated
        # callable (EnzymeMutabilityException). The bound values instead form
        # one named `Constant` pack before the owned caches.
        @test prepna.call.constants === nothing
        @test keys(first(prepna.external_values)) == (:X, :Cf, :cterm)
        @test naad_hidden(prepna) == (X, Cf, cterm)
        annotated = prepare_ad(kbna, AutoEnzyme(mode = Enzyme.Reverse,
            function_annotation = Enzyme.Const), q; active = :unconstrained)
        @test ad_gradient(annotated, qalt) == ad_gradient(prepna, qalt)
        @test ad_gradient(prepna, qalt) ≈ ad_gradient(prep, qalt)
    end

    @testset "fail closed" begin
        @test_throws ArgumentError prepare_ad(kbna, NA_AD_BACKEND, q;
                                              active = :nope)
        @test_throws ArgumentError prepare_ad(kbna, NA_AD_BACKEND, q;
                                              active = :unconstrained, foo = 1)
    end
end

@testset "multiple active non-allocating ports share one reverse pass" begin
    spec = @kernel multi_active_naad(
            alpha::Vector{Float64}, beta::Vector{Float64},
            data::Vector{Float64}) = begin
        alpha_term::Float64 = sum(abs2, alpha)
        beta_term::Float64 = sum(beta .* data)
        objective::Float64 = alpha_term + beta_term
    end
    alpha = [0.3, -0.4, 0.2]
    beta = [-0.1, 0.7, 0.5]
    data = [2.0, -1.0, 0.5]
    kernel = prepare(spec; have = (:alpha, :beta, :data), want = :objective)
    nonallocating = prepare_nonallocating(kernel)

    prepared_nonallocating = prepare_ad(
        nonallocating, NA_AD_BACKEND, alpha, beta, data;
        active = (:beta, :alpha))

    value, gradient = ad_value_and_gradient(
        prepared_nonallocating, alpha, beta, data)
    @test value ≈ kernel(alpha, beta, data)
    @test gradient[1] ≈ data
    @test gradient[2] ≈ 2 .* alpha

    destination = (similar(beta), similar(alpha))
    inplace_value, returned = ad_value_and_gradient!(
        prepared_nonallocating, destination, alpha, beta, data)
    @test inplace_value == value
    @test returned === destination
    @test destination[1] ≈ gradient[1]
    @test destination[2] ≈ gradient[2]

    mixed_spec = @kernel multi_active_mixed_naad(
            beta::Vector{Float64}, phi::Float64) = begin
        beta_term::Float64 = sum(abs2, beta)
        phi_term::Float64 = phi^2
        objective::Float64 = beta_term + phi_term
    end
    phi = 1.7
    mixed_nonallocating = prepare_nonallocating(
        mixed_spec; have = (:beta, :phi), want = :objective)
    mixed = prepare_ad(
        mixed_nonallocating, NA_AD_BACKEND, beta, phi;
        active = (:beta, :phi))
    mixed_value, mixed_gradient = ad_value_and_gradient(mixed, beta, phi)
    @test mixed_value ≈ sum(abs2, beta) + phi^2
    @test mixed_gradient[1] ≈ 2 .* beta
    @test mixed_gradient[2] ≈ 2phi
    mixed_destination = (similar(beta), Ref(NaN))
    _, mixed_returned = ad_value_and_gradient!(
        mixed, mixed_destination, beta, phi)
    @test mixed_returned === mixed_destination
    @test mixed_destination[1] ≈ mixed_gradient[1]
    @test mixed_destination[2][] ≈ mixed_gradient[2]
end

isdefined(@__MODULE__, :AuthoredPlateChains) ||
    include(joinpath(@__DIR__, "fixtures", "authored_plate_chains.jl"))

# Authored plates under NA reverse AD take the AD-only scalar loop with the
# cell kernel hoisted to a direct literal (`_ad_na_plate_loop!`): calling the
# closure-held nested kernel trips Enzyme static activity analysis. Single
# (`flat`) and chained (`chain`) plates agree with dataflow, the analytic
# gradient, and central differences, with size-invariant allocations.
@testset "prepare_ad over NonAllocatingKernel with authored plates" begin
    C = AuthoredPlateChains
    q = [0.7]
    for (tag, spec) in (("chain", C.chain), ("flat", C.flat))
        n = 32
        x = collect(range(-1.0, 1.0; length = n))
        y = fill(0.3, n)
        kb = prepare(spec; bound = (; x, y))
        kbna = prepare_nonallocating(kb)
        prepna = prepare_ad(kbna, NA_AD_BACKEND, q; active = :q)
        gna = zeros(1)
        vna, _ = ad_value_and_gradient!(prepna, gna, q)
        @test vna ≈ kb(q)
        @test kbna(q) ≈ kb(q)
        @test only(gna) ≈ -sum((only(q) .* x .- y) .* x)
        @test naad_findiff(kb, q) ≈ gna rtol = 1e-4
    end
    small, big = 8, 64
    alloc_bytes = map((small, big)) do n
        x = collect(range(-1.0, 1.0; length = n))
        y = fill(0.3, n)
        kbna = prepare_nonallocating(prepare(C.flat; bound = (; x, y)))
        prepna = prepare_ad(kbna, NA_AD_BACKEND, q; active = :q)
        gna = zeros(1)
        ad_value_and_gradient!(prepna, gna, q)
        @allocated ad_value_and_gradient!(prepna, gna, q)
    end
    @test alloc_bytes[1] == alloc_bytes[2]
end

# Partitioned plates gather live lane arguments at run time (`_LaneGather`).
# Arithmetic cells keep the plate bodies free of transcendental calls, so the
# gradient's only per-lane work is gathers plus arithmetic: on Julia 1.12 the
# gather loop's per-element bounds checks allocated ~17.6 bytes/lane under
# reverse-mode Enzyme (the same class as the plate-loop `checkbounds`
# regression), and the NA gradient must stay size-invariant there too.
@kernel arith_partition_naad(x::Vector{Float64}, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        cell::Float64 = yi > 0 ? xi * yi : 2.0 * xi + 1.0
        cell
    end
    total::Float64 = sum(pointwise)
    return total
end

@testset "partitioned NA gradients over arithmetic cells stay size-invariant" begin
    # Warmup prep: the first partitioned-AD preparation in a process carries
    # a fixed ~600B per-call cost on every Julia version (process-order
    # effect, unrelated to sizes); measure only after it is settled.
    let xw = [0.5, -0.5], yw = [1.0, -1.0]
        kbw = prepare_nonallocating(arith_partition_naad;
                                    have = (:x, :y), want = :total,
                                    bound = (; y = yw))
        prepw = prepare_ad(kbw, NA_AD_BACKEND, xw; active = :x)
        gw = similar(xw)
        ad_value_and_gradient!(prepw, gw, xw)
        @allocated ad_value_and_gradient!(prepw, gw, xw)
    end
    alloc_bytes = map((16, 128)) do n
        x = collect(range(-2.0, 2.0; length = n))
        y = Float64[isodd(i) ? 1.0 : -1.0 for i in 1:n]
        kbna = prepare_nonallocating(arith_partition_naad;
                                     have = (:x, :y), want = :total,
                                     bound = (; y))
        # Vacuity guard: without partitioning there are no lane gathers and
        # this test would pass while exercising nothing.
        @test any(op -> op isa ReactiveKernels._LaneGather, kbna.callables)
        kb = prepare(arith_partition_naad; have = (:x, :y), want = :total,
                     bound = (; y))
        prepna = prepare_ad(kbna, NA_AD_BACKEND, x; active = :x)
        prep = prepare_ad(kb, NA_AD_BACKEND, x; active = :x)
        gna, g = similar(x), similar(x)
        vna, _ = ad_value_and_gradient!(prepna, gna, x)
        v, _ = ad_value_and_gradient!(prep, g, x)
        @test vna ≈ v
        @test gna ≈ g
        dataflow_bytes = @allocated ad_value_and_gradient!(prep, g, x)
        na_bytes = @allocated ad_value_and_gradient!(prepna, gna, x)
        # The ordinary kernel reads each arm's lanes through a view, so on
        # this shape it may allocate as little as the non-allocating one.
        @test na_bytes <= dataflow_bytes
        na_bytes
    end
    println("NONALLOCATING_AD_ALLOC\tpartition_arith\t", alloc_bytes)
    @test alloc_bytes[1] == alloc_bytes[2]
end

fscale_naad(a, b) = a * b

@testset "decomposed non-allocating gradient allocates ~nothing" begin
    spec = @kernel scaled_sum_naad(f::typeof(fscale_naad),
                                   x::Vector{Float64}, c::Float64) = begin
        y::Vector{Float64} = broadcast(f, x, c)
        total::Float64 = sum(y)
    end
    x = collect(1.0:5000.0)
    c = 2.5
    kb = prepare(spec; have = (:f, :x, :c), want = :total)
    kbna = prepare_nonallocating(spec; have = (:f, :x, :c), want = :total)
    prep = prepare_ad(kb, NA_AD_BACKEND, fscale_naad, x, c; active = :x)
    prepna = prepare_ad(kbna, NA_AD_BACKEND, fscale_naad, x, c; active = :x)
    g = similar(x)
    gna = similar(x)
    v, _ = ad_value_and_gradient!(prep, g, fscale_naad, x, c)
    vna, _ = ad_value_and_gradient!(prepna, gna, fscale_naad, x, c)
    @test vna == v
    @test gna == g
    @test all(==(c), gna)
    na_bytes = @allocated ad_value_and_gradient!(
        prepna, gna, fscale_naad, x, c)
    println("NONALLOCATING_AD_ALLOC\tnonalloc\t", na_bytes)
    @test na_bytes <= 64
end

# `vcat` of operands of different array types: a fresh row (a `Matrix` or an
# adjoint) or a view's row over a parameter block read in place as a reshaped
# view, as an RKPPL model's `vcat(permutedims(c), D)` stacks them (snag
# `rkppl-vcat-of-pa-decf6725`). The step filled its cache through a loop over
# the operand tuple, which the type-stability check flagged and native Enzyme
# reverse refused (`IllegalTypeAnalysisException`, `EnzymeNoTypeError`).
#
# Registered Enzyme (0.13.219) also refuses Base's own `vcat` of a fresh
# `Matrix` row beside a reshaped view, the step's result for a buffer of
# another shape, even where that call never runs (`IllegalTypeAnalysisException`
# in `_typed_vcat`). The Enzyme dogfood line's concatenation overrides take
# views, reshapes and transposes of arrays (Enzyme decision `0prqqvj`), and
# there every kernel below differentiates. The repair is Enzyme's:
# `rejectable` names the kernels with a fresh `Matrix` row, whose rejection by
# registered Enzyme is pinned broken; any other error, or a rejection of the
# view or adjoint row or on the dogfood line, still fails.
function _naad_vcat_gradient_or_rejected(prepared, g, u; rejectable::Bool)
    try
        ad_value_and_gradient!(prepared, g, u)
    catch err
        rejectable && !isdefined(Enzyme, :require_dogfood_repairs) &&
            err isa Enzyme.Compiler.IllegalTypeAnalysisException || rethrow()
        nothing
    end
end
@kernel naad_vcat_fresh_row(u::Vector{Float64}, y::Matrix{Float64}) = begin
    c::Vector{Float64} = exp.(u[1:2])
    D = reshape(view(u, 3:4), 1, 2)
    C = vcat(permutedims(c), D)
    total::Float64 = -0.5 * sum((y .- C) .^ 2)
end
@kernel naad_vcat_view_row(u::Vector{Float64}, y::Matrix{Float64}) = begin
    c = view(u, 1:2)
    D = reshape(view(u, 3:4), 1, 2)
    C = vcat(permutedims(c), D)
    total::Float64 = -0.5 * sum((y .- C) .^ 2)
end
@kernel naad_vcat_adjoint_row(u::Vector{Float64}, y::Matrix{Float64}) = begin
    c::Vector{Float64} = exp.(u[1:2])
    D = reshape(view(u, 3:4), 1, 2)
    C = vcat(c', D)
    total::Float64 = -0.5 * sum((y .- C) .^ 2)
end
@kernel naad_vcat_three(u::Vector{Float64}, y::Matrix{Float64}) = begin
    c::Vector{Float64} = exp.(u[1:2])
    D = reshape(view(u, 3:6), 2, 2)
    E::Matrix{Float64} = reshape(u[7:8], 1, 2) .* 2.0
    C = vcat(permutedims(c), D, E)
    total::Float64 = -0.5 * sum((y .- C) .^ 2)
end
@testset "native Reverse through vcat of operands of different array types" begin
    u = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8]
    # The derivative of the row `exp.(u[1:2])`, and of rows that hold entries of `u`.
    computed(y) = (c = exp.(u[1:2]); (y[1, :] .- c) .* c)
    held(y, rows, entries) = vec(y[rows, :] .- reshape(u[entries], :, 2))
    for (spec, rows, rejectable, expected) in (
            (naad_vcat_fresh_row, 2, true, y -> [computed(y); held(y, 2:2, 3:4)]),
            (naad_vcat_view_row, 2, false, y -> [held(y, 1:1, 1:2); held(y, 2:2, 3:4)]),
            (naad_vcat_adjoint_row, 2, false, y -> [computed(y); held(y, 2:2, 3:4)]),
            (naad_vcat_three, 4, true,
             y -> [computed(y); held(y, 2:3, 3:6); 2 .* (y[4, :] .- 2 .* u[7:8])]))
        y = reshape(collect(range(-1.0, 1.0; length = 2rows)), rows, 2)
        kb = prepare(spec; have = (:u, :y), want = :total, bound = (; y))
        kbna = prepare_nonallocating(kb, u)
        @test any(op -> op isa ReactiveKernels._ConcatenateStep{typeof(vcat)},
                  called_ops(kbna))
        prepna = prepare_ad(kbna, NA_AD_BACKEND, u; active = :u,
                            type_stability = :error)
        gna = similar(u)
        g = zeros(length(u))
        g[1:(2rows)] = expected(y)
        result = _naad_vcat_gradient_or_rejected(prepna, gna, u; rejectable)
        if result === nothing
            @test_broken result !== nothing
        else
            vna, _ = result
            @test vna ≈ kb(u) rtol = 1e-12
            @test gna ≈ g rtol = 1e-12
            @test gna ≈ naad_findiff(kb, u) rtol = 1e-6 atol = 1e-8
        end
        # An `Adjoint` goes to Base's `vcat` in the ordinary kernel too. For the
        # other rows `test_native_concat_ad.jl` checks the ordinary gradient.
        spec === naad_vcat_adjoint_row || continue
        prep = prepare_ad(kb, NA_AD_BACKEND, u; active = :u)
        @test ad_value_and_gradient(prep, u)[2] ≈ g rtol = 1e-12
    end
end

@testset "bound-only steps fold once per preparation" begin
    spec = @kernel fold_mixed_naad(m, v, a) = begin
        t = m * v .+ a
        s = sum(t)
        return s
    end
    n = 2000
    m = hcat(ones(n), collect(1.0:n))
    v = [0.5, -0.25]
    a0 = fill(0.1, n)
    kb = prepare(spec; have = (:m, :v, :a), want = :s, bound = (; m, v))
    kbna = prepare_nonallocating(spec; have = (:m, :v, :a), want = :s,
                                 bound = (; m, v))
    matmul_step = findfirst(
        op -> op isa ReactiveKernels._MatMulStep, kbna.callables)
    @test matmul_step !== nothing
    prep = prepare_ad(kb, NA_AD_BACKEND, a0; active = :a)
    prepna = prepare_ad(kbna, NA_AD_BACKEND, a0; active = :a)
    g, gna = similar(a0), similar(a0)
    v_, _ = ad_value_and_gradient!(prep, g, a0)
    vna, _ = ad_value_and_gradient!(prepna, gna, a0)
    @test vna == v_
    @test gna == g == ones(n)
    # Locate the product by its value, independently of operation-table layout.
    product = m * v
    folded_values = filter(value -> value isa AbstractVector &&
        value == product, naad_hidden(prepna))
    @test length(folded_values) == 1
    # The folded value is an owned copy, never the primal slot's buffer.
    folded = only(folded_values)
    @test folded == kbna.caches[matmul_step][] == product
    @test folded !== kbna.caches[matmul_step][]
    # The gradient never recomputes the bound-only product.
    na_bytes = @allocated ad_value_and_gradient!(prepna, gna, a0)
    println("NONALLOCATING_AD_ALLOC\tfold_nonalloc\t", na_bytes)
    @test na_bytes < sizeof(a0)
end

# Test-only observation of product execution; the numerical inputs stay intact.
struct NAADCountedMatrix <: AbstractMatrix{Float64}
    data::Matrix{Float64}
    products::Base.RefValue{Int}
end
Base.size(m::NAADCountedMatrix) = size(m.data)
Base.getindex(m::NAADCountedMatrix, i::Int, j::Int) = m.data[i, j]
function Base.:*(m::NAADCountedMatrix, v::Vector{Float64})
    m.products[] += 1
    m.data * v
end
function LinearAlgebra.mul!(out::Vector{Float64}, m::NAADCountedMatrix,
                            v::Vector{Float64})
    m.products[] += 1
    LinearAlgebra.mul!(out, m.data, v)
end

@testset "bound-only folding execution, ownership and growth" begin
    spec = @kernel counted_fold_naad(m, v::Vector{Float64},
                                     a::Vector{Float64}) = begin
        t = m * v .+ a
        # A declared scalar avoids the separate exemplar value/type probe.
        s::Float64 = sum(t)
        return s
    end
    allocations = Int[]
    for n in (0, 64, 4096)
        data = hcat(ones(n), collect(1.0:n))
        m = NAADCountedMatrix(data, Ref(0))
        v = [0.5, -0.25]
        # Binary-exact inputs keep the independent reduction oracle exact.
        a = fill(0.125, n)
        originals = (copy(data), copy(v), copy(a))
        product = data * v
        kernel = prepare_nonallocating(spec; have = (:m, :v, :a),
            want = :s, bound = (; m, v))
        @test m.products[] == 0
        prepared = prepare_ad(kernel, NA_AD_BACKEND, a; active = :a)
        @test m.products[] == 1
        folded = only(value for value in naad_hidden(prepared)
            if value isa AbstractVector && value == product)
        matmul = only(i for i in eachindex(kernel.callables)
            if kernel.callables[i] isa ReactiveKernels._MatMulStep)
        @test folded == product
        @test folded !== kernel.caches[matmul][]
        preparation = prepared.preparation
        gradient = similar(a)
        for point in (a, fill(-0.25, n), a)
            value, returned = ad_value_and_gradient!(prepared, gradient, point)
            @test value == sum(product .+ point)
            @test returned === gradient
            @test gradient == ones(n)
            @test m.products[] == 1
        end
        @test prepared.preparation === preparation
        push!(allocations, @allocated ad_value_and_gradient!(
            prepared, gradient, a))
        @test m.products[] == 1
        second = prepare_ad(kernel, NA_AD_BACKEND, a; active = :a)
        @test m.products[] == 2
        second_folded = only(value for value in naad_hidden(second)
            if value isa AbstractVector && value == product)
        @test second_folded == folded
        @test second_folded !== folded
        @test kernel(a) == sum(product .+ a)
        @test m.products[] == 3
        @test ad_value_and_gradient!(prepared, gradient, a)[1] ==
              sum(product .+ a)
        @test m.products[] == 3
        @test (data, v, a) == originals

        # An inactive but unbound operand still requires a product per call.
        live = prepare_nonallocating(spec; have = (:m, :v, :a),
            want = :s, bound = (; m))
        live_prepared = prepare_ad(live, NA_AD_BACKEND, v, a; active = :a)
        # So nothing folds: the bound matrix is the only hidden operand.
        @test length(naad_ad_constants(live_prepared)) == length(live.constants)
        @test naad_hidden(live_prepared) == (m,)
        for live_v in (v, 2v)
            before = m.products[]
            value, _ = ad_value_and_gradient!(live_prepared, gradient, live_v, a)
            @test m.products[] == before + 1
            @test value == sum(data * live_v .+ a)
            @test gradient == ones(n)
        end
        @test (data, v, a) == originals
    end
    println("NONALLOCATING_AD_ALLOC\tfold_growth\t", allocations)
    @test maximum(allocations) <= 64
    @test allocations[end] <= allocations[2] + 64
end

# Tainted NA steps over in-place broadcast with a `Const` array operand (a
# bound, folded, or inactive port) take the AD-only scalar loops
# (`_ad_na_materialize_loop!`, `_ad_na_arith_loop!`): on Julia 1.12 Enzyme's
# `copyto!` override unaliases the shadowed destination against every source,
# and the fresh-or-`Const` array phi trips static activity analysis
# (`EnzymeRuntimeActivityError`), while the identical program differentiates
# cleanly on Julia 1.10 (snag `na-broadcast-act-38b42481`).
@testset "tainted NA arithmetic steps with bound arrays" begin
    spec = @kernel arith_const_naad(a, b) = begin
        c = a + b
        d = a - b
        e = +(a, b, a)
        s = sum(c) + sum(d) + sum(e)
        return s
    end
    a0 = [0.3, -0.4, 0.2]
    b0 = [2.0, -1.0, 0.5]
    kb = prepare(spec; have = (:a, :b), want = :s, bound = (; b = b0))
    kbna = prepare_nonallocating(spec; have = (:a, :b), want = :s,
                                 bound = (; b = b0))
    # Vacuity: the arithmetic must decompose to bare `+`/`-` steps (not the
    # fused fallback), or this test exercises nothing.
    @test any(op -> op === +, kbna.callables)
    @test any(op -> op === -, kbna.callables)
    prepna = prepare_ad(kbna, NA_AD_BACKEND, a0; active = :a)
    @test any(op -> op === +, naad_ad_callables(prepna))
    @test any(op -> op === -, naad_ad_callables(prepna))
    gna = similar(a0)
    vna, _ = ad_value_and_gradient!(prepna, gna, a0)
    @test vna ≈ kb(a0)
    ordinary = prepare_ad(kb, NA_AD_BACKEND, a0; active = :a)
    @test gna == ad_value_and_gradient(ordinary, a0)[2] == fill(4.0, length(a0))
end

@testset "tainted NA dotted steps with bound arrays" begin
    spec = @kernel dotted_const_naad(a, d) = begin
        t = d .+ a
        s = sum(t)
        return s
    end
    a0 = [0.3, -0.4, 0.2]
    d0 = [2.0, -1.0, 0.5]
    kb = prepare(spec; have = (:a, :d), want = :s, bound = (; d = d0))
    kbna = prepare_nonallocating(spec; have = (:a, :d), want = :s,
                                 bound = (; d = d0))
    @test any(op -> op isa ReactiveKernels._MaterializeStep, kbna.callables)
    prepna = prepare_ad(kbna, NA_AD_BACKEND, a0; active = :a)
    @test any(op -> op isa ReactiveKernels._MaterializeStep, naad_ad_callables(prepna))
    gna = similar(a0)
    vna, _ = ad_value_and_gradient!(prepna, gna, a0)
    @test vna ≈ kb(a0)
    @test gna == ones(length(a0))

    # N-D: the scalar loop indexes every dimension, not just vectors.
    matspec = @kernel mat_const_naad(A, B) = begin
        C = A + B
        S = sum(C)
        return S
    end
    A0 = [0.3 -0.4 0.2; 1.1 0.7 -0.9]
    B0 = [2.0 -1.0 0.5; 0.25 1.5 -2.25]
    matkb = prepare(matspec; have = (:A, :B), want = :S, bound = (; B = B0))
    matkbna = prepare_nonallocating(matspec; have = (:A, :B), want = :S,
                                    bound = (; B = B0))
    @test any(op -> op === +, matkbna.callables)
    matprepna = prepare_ad(matkbna, NA_AD_BACKEND, A0; active = :A)
    gmatna = similar(A0)
    vmatna, _ = ad_value_and_gradient!(matprepna, gmatna, A0)
    @test vmatna ≈ matkb(A0)
    ordinary = prepare_ad(matkb, NA_AD_BACKEND, A0; active = :A)
    @test gmatna == ad_value_and_gradient(ordinary, A0)[2] == ones(size(A0))

    # N-D dotted: the materialize loop indexes every dimension too.
    dotmatspec = @kernel dotmat_const_naad(A, D) = begin
        T = D .+ A
        S = sum(T)
        return S
    end
    dotmatkb = prepare(dotmatspec; have = (:A, :D), want = :S,
                       bound = (; D = B0))
    dotmatkbna = prepare_nonallocating(dotmatspec; have = (:A, :D),
                                       want = :S, bound = (; D = B0))
    @test any(op -> op isa ReactiveKernels._MaterializeStep, dotmatkbna.callables)
    dotmatprepna = prepare_ad(dotmatkbna, NA_AD_BACKEND, A0; active = :A)
    gdotna = similar(A0)
    vdotna, _ = ad_value_and_gradient!(dotmatprepna, gdotna, A0)
    @test vdotna ≈ dotmatkb(A0)
    ordinary = prepare_ad(dotmatkb, NA_AD_BACKEND, A0; active = :A)
    @test gdotna == ad_value_and_gradient(ordinary, A0)[2] == ones(size(A0))
end

# Three or more axes: the AD-only fills run one loop per axis
# (`ReactiveKernels._ad_na_fill!`), because Enzyme differentiates a
# `CartesianIndices` iteration over three axes many times slower than its
# primal (snag `hmm-per-step-tra-0e27954b`: an HMM transition with a step
# axis). The loops visit the indices of `eachindex` in its order, so an
# extruded build, a same-shape `log.` and a three-axis `+` give the ordinary
# gradient.
@kernel naad_three_axes(theta, keep, w) = begin
    P = theta .* keep
    L = log.(P)
    Q = L + w
    s = sum(Q .* w)
    return s
end
@testset "tainted NA steps over three axes" begin
    n = 7
    theta0 = [0.7 0.3; 0.2 0.8]
    keep0 = reshape(collect(range(0.5, 1.5; length = n)), 1, 1, n)
    w0 = reshape(collect(range(-1.0, 1.0; length = 4n)), 2, 2, n)
    bound = (; keep = keep0, w = w0)
    kb = prepare(naad_three_axes; have = (:theta, :keep, :w), want = :s, bound)
    kbna = prepare_nonallocating(naad_three_axes; have = (:theta, :keep, :w),
                                 want = :s, bound)
    prepna = prepare_ad(kbna, NA_AD_BACKEND, theta0; active = :theta)
    # Vacuity: the three-axis broadcasts and the `+` stay tainted steps.
    @test count(op -> op isa ReactiveKernels._MaterializeStep,
                naad_ad_callables(prepna)) >= 2
    @test any(op -> op === +, naad_ad_callables(prepna))
    gna = zero(theta0)
    vna, _ = ad_value_and_gradient!(prepna, gna, theta0)
    # s = Σ (log(θ_ij keep_t) + w_ijt) w_ijt, so ∂s/∂θ_ij = Σ_t w_ijt / θ_ij.
    @test vna ≈ kb(theta0)
    ordinary = prepare_ad(kb, NA_AD_BACKEND, theta0; active = :theta)
    @test gna ≈ ad_value_and_gradient(ordinary, theta0)[2] ≈ dropdims(sum(w0; dims = 3); dims = 3) ./ theta0
end

@testset "AD-only fills visit eachindex's indices in order" begin
    for dims in ((), (3,), (2, 3), (2, 3, 4), (2, 1, 3, 2))
        A = reshape(collect(1.0:prod(dims)), dims)
        bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(identity, A))
        f, args, hoisted = ReactiveKernels._ad_na_broadcast_hoisted(bc)
        seen = Float64[]
        record = x -> (push!(seen, x); x)
        dest = zero(A)
        @test ReactiveKernels._ad_na_fill!(dest, record, args, hoisted, bc,
                                           axes(bc)) === dest
        @test dest == A
        @test seen == vec(A)
    end
    # An extruded leaf and a nested broadcast read the same elements.
    A = reshape(collect(1.0:24.0), 2, 3, 4)
    row = reshape([10.0, 20.0, 30.0, 40.0], 1, 1, 4)
    bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(+, A,
        Base.Broadcast.broadcasted(*, row, 2.0)))
    f, args, hoisted = ReactiveKernels._ad_na_broadcast_hoisted(bc)
    dest = zero(A)
    ReactiveKernels._ad_na_fill!(dest, f, args, hoisted, bc, axes(bc))
    @test dest == A .+ row .* 2.0
end

# The AD-only fills keep every operand's type at any operand count (snag
# `rk-ad-broadcast-10677923`): the hoisted operands were an `ntuple` of a
# run-time length, which Julia 1.10.12 infers concretely only up to 10
# elements, the direct fill's operands a Base tuple `map`, which goes through
# a `Vector{Any}` from 32, and the element call splatted the operands, a
# run-time `Core._apply_iterate` past 32. Widths 31 to 33 and 40 bracket the
# last two limits.
# The hoist and the fill are measured together, as the materialize step runs
# them; a wrapper that takes `f` only to pass it on is not specialized on it,
# and its call to the fill would dispatch at run time.
na_fill_bytes(dest, bc) = @allocated begin
    f, args, hoisted = ReactiveKernels._ad_na_broadcast_hoisted(bc)
    ReactiveKernels._ad_na_fill!(dest, f, args, hoisted, bc, axes(bc))
end
@testset "AD-only fills keep their operands' types at $n operands" for n in
        (11, 12, 31, 32, 33, 40)
    operands = Any[isodd(j) ? collect(1.0:5.0) .* j : Ref(Float64(j)) for j in 1:n]
    bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(+, operands...))
    direct = @inferred ReactiveKernels._direct_hoist(bc)
    @test direct.args == Tuple(x isa Ref ? ReactiveKernels._DirectScalar(x[]) : x
                               for x in operands)
    f, args, hoisted = @inferred ReactiveKernels._ad_na_broadcast_hoisted(bc)
    @test hoisted == Tuple(x isa Ref ? x[] : x for x in operands)
    dest = zeros(5)
    @test ReactiveKernels._ad_na_fill!(dest, f, args, hoisted, bc, axes(bc)) === dest
    @test dest == copy(bc)
    # Past 33 operands Base's own `+(a, b, c, xs...)` splats its rest into
    # `afoldl`, which allocates whatever calls it.
    na_fill_bytes(dest, bc)
    n <= 33 && @test na_fill_bytes(dest, bc) == 0
end

# Regression means of `n` operands (an intercept, a gathered group effect and
# `n - 2` coefficient-times-covariate terms) that plate cells over groups
# gather, as BRM's `@plate for p in groups(g)` does: the mean is a
# materialized tainted step, and the gather's view is not linearly indexed, so
# the step takes the indexed AD-only fill (`_ad_na_fill!`). On RK 62f67acc8
# their preparation was refused at `type_stability = :error`: at 11 to 31
# operands by the `_ntuple` of `_ad_na_broadcast_hoisted`, at 32 by
# `map(_direct_hoist, …)` (snag `rk-ad-broadcast-10677923`). Ten operands and
# 33 or more were accepted.
const WIDE_MEAN_WIDTHS = (11, 12, 31, 32)
for n in WIDE_MEAN_WIDTHS
    xs = [Symbol(:x, j) for j in 1:(n - 2)]
    declared = (:($x::Vector{Float64}) for x in xs)
    terms = (:(beta[$(j + 1)] .* $(xs[j])) for j in 1:(n - 2))
    @eval @kernel $(Symbol(:wide_mean_groups_naad_, n))(beta::Vector{Float64},
            r::Vector{Float64}, g::Vector{Int}, $(declared...), y::Vector{Float64},
            groups::Vector{Vector{Int}}) = begin
        mu = .+(beta[1], r[g], $(terms...))
        lp = plate(groups) do ix
            sum(-0.5 .* (y[ix] .- mu[ix]) .^ 2)
        end
        total::Float64 = sum(lp)
    end
end
@testset "a mean of $n operands gathered by plate cells over groups" for n in
        WIDE_MEAN_WIDTHS
    spec = getfield(@__MODULE__, Symbol(:wide_mean_groups_naad_, n))
    beta0 = collect(range(0.1, 1.1; length = n - 1))
    r0, g0 = [0.1, -0.2, 0.3], [1, 2, 3, 1, 2, 3]
    xs = Tuple(collect(range(0.1j, 0.2j; length = 6)) for j in 1:(n - 2))
    y0 = collect(range(1.0, 2.0; length = 6))
    bound = (; r = r0, g = g0, (Symbol(:x, j) => xs[j] for j in 1:(n - 2))...,
             y = y0, groups = [[1, 2], [3, 4, 5], [6]])
    kbna = prepare_nonallocating(spec; have = (:beta, keys(bound)...),
                                 want = :total, bound)
    # Vacuity: the mean stays a materialized step.
    @test any(op -> op isa ReactiveKernels._MaterializeStep, called_ops(kbna))
    mean(beta) = beta[1] .+ r0[g0] .+ sum(beta[j + 1] .* xs[j] for j in 1:(n - 2))
    @test kbna(beta0) ≈ sum(-0.5 .* (y0 .- mean(beta0)) .^ 2)
    # One gradient for each of the two limits. "AD-only fills keep their
    # operands' types" infers the hoist at every width of this test.
    if n in (11, 32)
        prep = prepare_ad(kbna, NA_AD_BACKEND, beta0; active = :beta,
                          type_stability = :error)
        gradient = similar(beta0)
        for beta in (beta0, beta0 .+ 0.01)
            mu = mean(beta)
            value, _ = ad_value_and_gradient!(prep, gradient, beta)
            @test value ≈ sum(-0.5 .* (y0 .- mu) .^ 2)
            @test gradient ≈ [sum(y0 .- mu); [sum((y0 .- mu) .* x) for x in xs]]
        end
    end
end

# A non-allocating program takes its operation table, cache tuple and cache
# driver ahead of the HAVE ports. Called through the RGF vararg wrapper, whose
# one-tuple splat of every operand stays a dynamic `Core._apply_iterate` past
# 32 operands, the primal allocated per call from 33 HAVE ports, and native
# Reverse rejected the constant HAVE arrays stored in that tuple beside the
# shadowed caches from 30 HAVE ports, plate or no plate. Both calls now enter
# the generated body directly (`_native_body_call_expr`). The plate here has
# 34 batched operands, one per HAVE port.
const WIDE_NA_PORTS = 33
let ports = [Symbol(:xs, k) for k in 1:WIDE_NA_PORTS],
    cells = [Symbol(:c, k) for k in 1:WIDE_NA_PORTS]
    declared = (:($p::Vector{Vector{Float64}}) for p in ports)
    terms = (:(l * sum($c; init = 0.0)) for c in cells)
    @eval @kernel wide_plate_naad(live::Vector{Float64}, $(declared...)) = begin
        out = plate(live, $(ports...)) do l, $(cells...)
            $(foldl((a, t) -> :($a + $t), terms; init = :(l * l)))
        end
        total::Float64 = sum(out)
    end
    @eval @kernel wide_noplate_naad(live::Vector{Float64}, $(declared...)) = begin
        total::Float64 = sum(abs2, live)
    end
end

# Fixed-arity measurements: `kernel` is called with explicit arguments, so the
# measured call has no splat of its own. The call sits in a `begin … end`
# block: from Julia 1.12, `@allocated f(args...)` runs
# `Base.allocated(f, args...)`, whose own `f(args...)` splat dispatches
# dynamically past 32 arguments and would be measured too.
for count in (1, WIDE_NA_PORTS + 1)
    arguments = [Symbol(:argument_, index) for index in 1:count]
    @eval function wide_naad_call_bytes(kernel, $(arguments...))
        kernel($(arguments...))
        @allocated begin
            kernel($(arguments...))
        end
    end
end

@testset "non-allocating programs with more than 32 operands" begin
    live = [0.1, 0.2, 0.3]
    data = Tuple([[Float64(k + i + j) for j in 1:mod(i, 3)] for i in 1:3]
                 for k in 1:WIDE_NA_PORTS)
    saved = deepcopy(data)
    have = (:live, (Symbol(:xs, k) for k in 1:WIDE_NA_PORTS)...)
    shifted(i) = sum(sum(d[i]; init = 0.0) for d in data)
    expected = sum(l^2 + l * shifted(i) for (i, l) in enumerate(live))
    gradient = [2l + shifted(i) for (i, l) in enumerate(live)]

    kbna = prepare_nonallocating(wide_plate_naad; have, want = :total)
    @test kbna(live, data...) ≈ expected
    prepared = prepare_ad(kbna, NA_AD_BACKEND, live, data...; active = :live)
    value, g = ad_value_and_gradient(prepared, live, data...)
    @test value ≈ expected
    @test g ≈ gradient
    destination = similar(live)
    inplace, returned = ad_value_and_gradient!(prepared, destination,
                                               live, data...)
    @test returned === destination
    @test inplace ≈ expected
    @test destination ≈ gradient

    noplate = prepare_nonallocating(wide_noplate_naad; have, want = :total)
    narrow = prepare_nonallocating(wide_noplate_naad; have = (:live,),
                                   want = :total)
    @test wide_naad_call_bytes(noplate, live, data...) ==
          wide_naad_call_bytes(narrow, live)
    noplate_ad = prepare_ad(noplate, NA_AD_BACKEND, live, data...;
                            active = :live)
    value, g = ad_value_and_gradient(noplate_ad, live, data...)
    @test value ≈ sum(abs2, live)
    @test g ≈ 2 .* live

    @test data == saved
    @test live == [0.1, 0.2, 0.3]
end

@kernel tangent_naad(q::Vector{Float64}, s::Float64, data::Vector{Float64}) = begin
    density::Float64 = sum(data .* exp.(s .* q)) - 0.5 * sum(abs2, q) - s^2
end

@testset "NonAllocatingKernel pushforwards and Hessian-vector products" begin
    data, q, s, v = [2.0, -1.0, 0.5], [0.3, -0.4, 0.2], 0.7, [1.0, 0.5, -2.0]
    kernel = prepare_nonallocating(plan(tangent_naad; want = :density))
    pushforward = prepare_ad_pushforward(
        kernel, AutoEnzyme(; mode = Enzyme.Forward), (v,), q, s, data;
        active = :q)
    @test only(ad_pushforward(pushforward, (v,), q, s, data)) ≈
          dot(data .* s .* exp.(s .* q) .- q, v)
    # Second-order passes through the AD-owned `Cache` contexts, in both
    # orders, and the third order. Julia 1.10 used to fail Enzyme's static
    # activity analysis here (EnzymeRuntimeActivityError, Enzyme 0.13.210
    # through 0.13.216); it passes with the Enzyme dogfood line (b2bb4cb6).
    hessian = Diagonal(data .* s^2 .* exp.(s .* q)) - I
    for backend in (SecondOrder(AutoEnzyme(; mode = Enzyme.Reverse),
                                AutoEnzyme(; mode = Enzyme.Forward)),
                    SecondOrder(AutoEnzyme(; mode = Enzyme.Forward),
                                AutoEnzyme(; mode = Enzyme.Reverse)))
        prepared = prepare_ad_hvp(kernel, backend, (v,), q, s, data; active = :q)
        @test only(ad_hvp(prepared, (v,), q, s, data)) ≈ hessian * v
    end
    third_order = SecondOrder(SecondOrder(AutoEnzyme(; mode = Enzyme.Reverse),
                                          AutoEnzyme(; mode = Enzyme.Forward)),
                              AutoEnzyme(; mode = Enzyme.Forward))
    prepared = prepare_ad_third(kernel, third_order, (v,), q, s, data; active = :q)
    @test only(ad_third(prepared, (v,), q, s, data)) ≈
        data .* s^3 .* exp.(s .* q) .* v .^ 2
end

# The differentiated program's cache driver (`_ad_na_cache_driver`) and its AD
# loops fill a slot's seeded buffer in place and never store into the slot: a
# result of another shape is returned and not kept. Storing the filled buffer
# back cost reverse mode a second pass over a matrix-vector product's operands
# (Enzyme snag `enzyme-reverse-g-294ad104`) and the per-element shadow tape the
# size-invariance tests above pin.
@testset "the differentiated program's cache slots are read-only" begin
    ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
    driver = ReactiveKernels._ad_na_cache_driver(ext.cache_apply!)
    @test driver === ext.cache_fill!
    A = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    x = [1.0, -1.0]
    buffer = zeros(3)
    slot = Ref(buffer)
    y = driver(slot, ReactiveKernels._MatMulStep(), A, x)
    @test y === buffer
    @test y == A * x
    z = driver(slot, ReactiveKernels._MatMulStep(), A[1:2, :], x)
    @test z == A[1:2, :] * x
    @test slot[] === buffer

    bc = Base.Broadcast.broadcasted(*, 2.0, [1.0, 2.0, 3.0])
    @test ReactiveKernels._ad_na_materialize_loop!(slot, bc) === buffer
    @test buffer == [2.0, 4.0, 6.0]
    wide = Base.Broadcast.broadcasted(*, 2.0, [1.0, 2.0, 3.0, 4.0])
    @test ReactiveKernels._ad_na_materialize_loop!(slot, wide) == [2.0, 4.0, 6.0, 8.0]
    @test slot[] === buffer
    @test ReactiveKernels._ad_na_arith_loop!(slot, +, [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]) === buffer
    @test buffer == [3.0, 3.0, 3.0]
    @test ReactiveKernels._ad_na_arith_loop!(slot, -, [1.0, 1.0], [2.0, 2.0]) == [-1.0, -1.0]
    @test slot[] === buffer

    # Ordinary apply!! may resize a vector when copying a view. Its shadow
    # keeps the seeded length, so the differentiated call must leave it intact.
    source = collect(1.0:5.0)
    @test driver(slot, copy, view(source, 2:4)) === buffer
    @test buffer == [2.0, 3.0, 4.0]
    longer = driver(slot, copy, view(source, 2:5))
    @test longer == [2.0, 3.0, 4.0, 5.0]
    @test slot[] === buffer
    @test buffer == [2.0, 3.0, 4.0]
end

# A buffer that does not fit its result, such as the empty one of a lazy
# branch's arm that did not run during preparation, takes the allocating
# fallback of `_ad_na_materialize_loop!`: a `materialize` marked `@noinline`
# at its call. On Julia 1.13 an Enzyme without the repair throws there, in code
# that needs only Enzyme (`benchmark/repro_enzyme_callsite_noinline_rewrite.jl`,
# snag `ad-na-materializ-e0d84676`), so the control below asks that Enzyme.
naad_call_site_noinline(u, x) =
    sum(abs2, Base.@noinline Base.materialize(Base.broadcasted(+, u[1], x)))
naad_fill_score(slot, u, x, f::F) where {F} =
    sum(abs2, ReactiveKernels._ad_na_materialize_loop!(slot, Base.broadcasted(f, u[1], x)))
@testset "reverse through a broadcast whose buffer does not fit" begin
    x = [0.3, -0.5, 1.2, 0.8, -0.1]
    repaired = try
        du = [0.0]
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(naad_call_site_noinline),
            Enzyme.Active, Enzyme.Duplicated([1.0], du), Enzyme.Const(x))
        du[1] ≈ 2sum(1.0 .+ x)
    catch err
        VERSION >= v"1.13-" && occursin("IR Validity", sprint(showerror, err)) || rethrow()
        false
    end
    for f in (+, -), u0 in (1.0, -0.7), n in (length(x), 0, 3)
        du = [0.0]
        gradient() = (Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(naad_fill_score),
            Enzyme.Active, Enzyme.Duplicated(Ref(zeros(n)), Ref(zeros(n))),
            Enzyme.Duplicated([u0], du), Enzyme.Const(x), Enzyme.Const(f)); du[1])
        if NEW_ARRAY_REFUSED && n != length(x)
            @test_throws ReactiveKernels.NewArrayGradientError gradient()
        elseif repaired || n == length(x)
            @test gradient() ≈ 2sum(f.(u0, x))
        else
            @test_broken gradient() ≈ 2sum(f.(u0, x))
        end
    end
end

# The differentiated program's broadcast loop reads operands of the
# destination's shape at its own linear index (`_ad_na_direct_fill!`), and a
# row extruded along a matrix once per column (`_ad_na_column_fill!`); any
# other extrusion and a strided view keep the general loop. Each fills the
# slot's buffer with Base's broadcast's values. The destination may itself be an
# operand. Another operand that shares its memory could be read after the loop
# has written there, so the result is then a new array and the buffer keeps its
# values (`_ad_na_shares_operand`).
@testset "the differentiated broadcast loops read operands as Base's broadcast does" begin
    A = [0.1 * sin(i + 3j) for i in 1:5, j in 1:4]
    B = [cos(i * j) for i in 1:5, j in 1:4]
    v = [0.5 + 0.1j for j in 1:4]
    c = [1.0 - 0.2i for i in 1:5]
    buffer = zeros(5, 4)
    slot = Ref(buffer)
    lazy(f, args...) = Base.Broadcast.broadcasted(f, args...)
    for bc in (lazy(*, A, lazy(exp, B)), lazy(+, lazy(*, A, v'), Ref(2.0)),
               lazy(-, lazy(*, c, transpose(v)), B), lazy(*, A, reshape(v, 1, 4)),
               lazy(*, A, view(repeat(B, 2), 1:2:9, :)), lazy(+, buffer, v'))
        expected = copy(bc)
        @test ReactiveKernels._ad_na_materialize_loop!(slot, bc) === buffer
        @test buffer == expected
    end
    for shared in (view(buffer, :, :), view(buffer, 5:-1:1, :))
        bc = lazy(*, A, shared)
        expected, before = copy(bc), copy(buffer)
        result = ReactiveKernels._ad_na_materialize_loop!(slot, bc)
        @test result == expected
        @test !Base.mightalias(result, buffer)
        @test slot[] === buffer && buffer == before
    end
    Y = [0.1 * (i + 2j - k) for i in 1:3, j in 1:4, k in 1:2]
    cube = zeros(3, 4, 2)
    bc = lazy(+, lazy(*, Y, A[1:3, :]), c[1:3])
    @test ReactiveKernels._ad_na_materialize_loop!(Ref(cube), bc) == copy(bc)
end

# A gather by one index per axis (`W[I, :]`, `W[1, :]`, `W[I, 2]`), a row
# extruded along a matrix and a product of one shape are the differentiated
# program's own loops. Through Base's `copyto!` from a view, a gather's
# derivative kept each element's iteration state in a cache Enzyme grew by
# `realloc` on every call, and a dogfood Enzyme's tape pool, which `realloc`
# bypasses, then kept every such block (Enzyme snag `tape-pool-keeps-3730f09f`).
@testset "reverse through axis gathers and a row-scaled product" begin
    spec = @kernel axis_gathers_reverse(W::Matrix{Float64}, Phi::Matrix{Float64},
            I::Vector{Int}) = begin
        v = W[1, :]
        B = W[I, :] .* v'
        C = Phi .* B
        x = W[I, 2]
        score = sum(abs2, vec(sum(C; dims = 2)) .* x)
    end
    reference(W, Phi, I) = sum(abs2,
        vec(sum(Phi .* (W[I, :] .* W[1, :]'); dims = 2)) .* W[I, 2])
    m, n, k = 6, 4, 40
    W = [0.2 + 0.1 * sin(i + 3j) for i in 1:m, j in 1:n]
    Phi = [cos(0.3 * i * j) for i in 1:k, j in 1:n]
    I = [mod1(3i, m) for i in 1:k]
    kernel = prepare_nonallocating(spec; have = (:W, :Phi, :I), want = :score)
    @test count(op -> op isa ReactiveKernels._GatherStep, called_ops(kernel)) == 3
    reverse = prepare_ad(kernel, NA_AD_BACKEND, W, Phi, I; active = :W,
                         type_stability = :error, type_stability_level = :all)
    warm_bytes(prep, g, W) = (ad_value_and_gradient!(prep, g, W, Phi, I);
                              @allocated ad_value_and_gradient!(prep, g, W, Phi, I))
    for W in (W, W .+ 0.05)
        gradient = similar(W)
        value, _ = ad_value_and_gradient!(reverse, gradient, W, Phi, I)
        @test value ≈ reference(W, Phi, I)
        @test gradient ≈ Enzyme.gradient(Enzyme.Reverse, w -> reference(w, Phi, I), W)[1]
        @test warm_bytes(reverse, gradient, W) == 0
    end
    if isdefined(Enzyme.Compiler, :tape_pool_stats)
        gradient = similar(W)
        ad_value_and_gradient!(reverse, gradient, W, Phi, I)
        before = Enzyme.Compiler.tape_pool_stats()
        for _ in 1:20
            ad_value_and_gradient!(reverse, gradient, W, Phi, I)
        end
        @test Enzyme.Compiler.tape_pool_stats().bytes == before.bytes
    else
        @test_skip false # needs an Enzyme with a tape pool
    end
end

# A plate whose cells return arrays keeps its cell kernel in its slot, and the
# differentiated program runs that kernel inside its own. A reshape in a cell
# is a cached header step (`_array_header!`). Differentiated over the primal
# kernel's slot, the header the exemplar call cached had a shadow of its own,
# not a view of its parent's, so the gradient, pushforward and Hessian-vector
# product read zero (snag nonallocating-pr-c4018422). The AD copy runs the
# cell over slots of its own, without header slots. The product in the first
# cell reads the reshape from its parent and needs no header. The second cell
# returns the reshape and has one.
@kernel naad_reshaped_cells(u::Vector{Float64}, scale::Float64, who::Vector{Int}) = begin
    eta = reshape(view(u, 1:8), 4, 2)
    cells = plate(who) do j
        E = reshape(exp.(scale .* eta[:, j]), 2, 2)
        E * E
    end
    total::Float64 = sum(c -> sum(c), cells)
end
@kernel naad_returned_reshapes(u::Vector{Float64}, scale::Float64, who::Vector{Int}) = begin
    eta = reshape(view(u, 1:8), 4, 2)
    cells = plate(who) do j
        reshape(exp.(scale .* eta[:, j]), 2, 2)
    end
    total::Float64 = sum(c -> sum(abs2, c), cells)
end

@testset "reshaped array cells of a nested plate keep their derivative" for (cells, headers) in
        ((naad_reshaped_cells, 0), (naad_returned_reshapes, 1))
    ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
    u = [0.1, -0.2, 0.3, 0.05, 0.5, 0.7, 0.2, 0.9]
    have = (:u, :scale, :who)
    bound = (; scale = 0.8, who = [1, 2, 1, 2, 2])
    kb = prepare(cells; have, want = :total, bound)
    kbna = prepare_nonallocating(cells, u; have, want = :total, bound)
    prep = prepare_ad(kb, NA_AD_BACKEND, u; active = :u)
    prepna = prepare_ad(kbna, NA_AD_BACKEND, u; active = :u)
    v, g = ad_value_and_gradient(prep, u)
    vna, gna = ad_value_and_gradient(prepna, u)
    @test vna == v
    @test gna == g
    @test all(!iszero, gna)
    @test naad_findiff(kb, u) ≈ gna rtol = 1e-6
    # The AD caches own the nested slot: its cell kernel, arrays and slots.
    primal, owned = kbna.caches, last(prepna.external_values).data
    nested = findall(c -> c isa Base.RefValue && c[] isa ext._NestedPlateCache, primal)
    @test !isempty(nested)
    for i in nested
        p, a = primal[i][], owned[i][]
        @test a !== p && a.kernel !== p.kernel && a.result !== p.result
        pc, ac = getfield(p.kernel, :caches), getfield(a.kernel, :caches)
        @test !any(j -> pc[j] isa Base.RefValue && ac[j] === pc[j], eachindex(pc))
        dropped = ReactiveKernels._ad_na_header_slots!(Set{Int}(), code_expr(p.kernel))
        @test length(dropped) == headers && all(s -> ac[s] === nothing, dropped)
        @test count(isnothing, ac) == count(isnothing, pc) + headers
    end
    # A primal call at another point between gradients changes nothing.
    kbna(u .+ 0.3)
    @test ad_value_and_gradient(prepna, u)[2] == gna
    @test ad_value_and_gradient(prepna, 2 .* u)[2] ≈ ad_value_and_gradient(prep, 2 .* u)[2]
    # One differentiated type across bound numbers.
    other = prepare_nonallocating(cells, u; have, want = :total,
                                  bound = (; bound..., scale = 1.7))
    @test typeof(prepare_ad(other, NA_AD_BACKEND, u; active = :u)) == typeof(prepna)
    # Forward mode and the Hessian-vector product run the same cell copy. They
    # are checked against the gradient above, and the HVP against the
    # ordinary kernel's forward-over-reverse HVP where Enzyme can take it.
    # That HVP aborted the process in Enzyme (`double free or corruption`:
    # its Forward rule reallocated the inner pass's integer cache twice) until
    # Enzyme dogfood `66b85074` (libEnzyme `305dfc1f`, repair
    # `:forward_realloc_own_shadow`). Without the repair the call would abort
    # the whole test process, so it is not attempted.
    dv = collect(range(-1.0, 1.0; length = 8))
    forward = AutoEnzyme(; mode = Enzyme.Forward)
    pf = prepare_ad_pushforward(kbna, forward, (dv,), u; active = :u)
    @test only(ad_pushforward(pf, (dv,), u)) ≈ dot(gna, dv)
    hna = prepare_ad_hvp(kbna, SecondOrder(forward, NA_AD_BACKEND), (dv,), u; active = :u)
    h = 1e-6
    hv = (ad_value_and_gradient(prep, u .+ h .* dv)[2] .-
          ad_value_and_gradient(prep, u .- h .* dv)[2]) ./ (2h)
    @test only(ad_hvp(hna, (dv,), u)) ≈ hv rtol = 1e-6
    if isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:forward_realloc_own_shadow)
        hordinary = prepare_ad_hvp(kb, SecondOrder(forward, NA_AD_BACKEND), (dv,), u; active = :u)
        @test only(ad_hvp(hna, (dv,), u)) ≈ only(ad_hvp(hordinary, (dv,), u)) rtol = 1e-10
    else
        @test_skip false # needs Enzyme's repair :forward_realloc_own_shadow
    end
end

# A dotted composition's stable form is what the differentiated program runs:
# the same gradient as `prepare` where `exp` overflows, and a step the rewrite
# removed (`a` below) needs no seeding.
@kernel naad_stable_fused(x::Vector{Float64}) = begin
    out = log.(exp.(x))
    return sum(out)
end
@kernel naad_stable_dotted(x::Vector{Float64}) = begin
    a = exp.(x)
    b = log.(a)
    return sum(b)
end
@testset "prepare_ad over stable rewrites of a NonAllocatingKernel" begin
    x = [800.0, -800.0, 1.5]
    for spec in (naad_stable_fused, naad_stable_dotted)
        ordinary = prepare(spec)
        prepna = prepare_ad(prepare_nonallocating(spec, x), NA_AD_BACKEND, x; active = :x)
        literal = prepare_ad(prepare_nonallocating(spec, x; simplify = false),
                             NA_AD_BACKEND, x; active = :x)
        gna, gliteral = zero(x), zero(x)
        vna, _ = ad_value_and_gradient!(prepna, gna, x)
        vliteral, _ = ad_value_and_gradient!(literal, gliteral, x)
        @test vna == ordinary(x) == 1.5
        @test gna == [1.0, 1.0, 1.0]
        @test isnan(vliteral) && any(isnan, gliteral)
    end
end

# Plain Enzyme over a NonAllocatingKernel (snag plain-enzyme-wit-f04ab36b). The
# kernel holds the buffers its steps fill. Received as constant data
# (`Enzyme.Const`), those buffers were treated as holding no derivatives, and a
# value read back from one lost its derivative with no error: 0.0 for
# `naad_plain_twice`, in Reverse and Forward mode. Unannotated, Enzyme could
# not prove the kernel readonly and raised `EnzymeMutabilityException`. A
# differentiated call runs the same body over fresh slots instead.
@kernel naad_plain_twice(u::Float64, x::Vector{Float64}) = begin
    z = exp.(u .* x)
    s = sum(z)
    t = sum(z .* x)
    total = s + t
end
@kernel naad_plain_dense(u::Vector{Float64}, A::Matrix{Float64}) = begin
    z = A * u
    w = exp.(z)
    total = sum(w) + sum(w .* z) + sum(abs2, A' * w)
end
function naad_plain_gradient(k, u)
    du = zero(u)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Duplicated(copy(u), du))
    du
end
naad_plain_bytes(k, args...) = @allocated k(args...)
# DifferentiationInterface's form of `Enzyme.Const(k)`.
const NA_AD_CONST_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse,
                                       function_annotation = Enzyme.Const)
@testset "plain Enzyme differentiates a NonAllocatingKernel through its buffers" begin
    @testset "a scalar input read by two sums" begin
        k = prepare_nonallocating(naad_plain_twice)
        @test occursin("__cache_apply__", string(code_expr(k)))
        # Differentiation writes nothing into the kernel: its slots keep the
        # buffers a primal call left, and the next primal call reuses them.
        x = [0.0, 0.5, -0.25]
        k(0.3, x)
        bytes = naad_plain_bytes(k, 0.3, x)
        held = map(slot -> slot isa Base.RefValue ? slot[] : slot, k.caches)
        @test any(!isnothing, held)
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                        Enzyme.Active(0.7), Enzyme.Const(2 .* x))
        Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(k),
                        Enzyme.Duplicated(0.7, 1.0), Enzyme.Const(2 .* x))
        @test all(map((slot, h) -> (slot isa Base.RefValue ? slot[] : slot) === h,
                      k.caches, held))
        @test naad_plain_bytes(k, 0.3, x) == bytes
        for x in ([0.0, 0.5, -0.25], Float64[]), u in (0.0, 0.3)
            slope = sum(x .* exp.(u .* x)) + sum(x .^ 2 .* exp.(u .* x))
            @test Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                Enzyme.Active(u), Enzyme.Const(x))[1][1] ≈ slope atol = 1e-14
            @test only(Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(k),
                Enzyme.Duplicated(u, 1.0), Enzyme.Const(x))) ≈ slope atol = 1e-14
            # An unannotated closure over the kernel: the differentiated call
            # writes nothing into it, so the backend's readonly check passes.
            @test DifferentiationInterface.derivative(v -> k(v, x), NA_AD_BACKEND, u) ≈
                  slope atol = 1e-14
        end
        @test k(0.3, x) == prepare(naad_plain_twice)(0.3, x)
    end
    @testset "matrix products and a nested plate of array cells" begin
        u = [0.1, -0.2, 0.3, 0.05, 0.5, 0.7, 0.2, 0.9]
        A = [sin(i + 3j) for i in 1:5, j in 1:8]
        cells = (; have = (:u, :scale, :who), want = :total,
                 bound = (; scale = 0.8, who = [1, 2, 1, 2, 2]))
        dense = (; have = (:u, :A), want = :total, bound = (; A))
        for (spec, options) in ((naad_reshaped_cells, cells), (naad_plain_dense, dense))
            ordinary = prepare(spec; options...)
            k = prepare_nonallocating(spec, u; options...)
            g = ad_gradient(prepare_ad(ordinary, NA_AD_BACKEND, u; active = :u), u)
            @test all(!iszero, g)
            # Twice: a first call that seeded nothing into the kernel, and a
            # second over the slots a primal call between them filled.
            @test naad_plain_gradient(k, u) ≈ g rtol = 1e-12
            k(u .+ 0.3)
            @test naad_plain_gradient(k, u) ≈ g rtol = 1e-12
            v = collect(range(-1.0, 1.0; length = 8))
            @test only(Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(k),
                Enzyme.Duplicated(copy(u), v))) ≈ dot(g, v) rtol = 1e-12
            @test DifferentiationInterface.gradient(k, NA_AD_CONST_BACKEND, u) ≈ g rtol = 1e-12
            # Unannotated, Enzyme first proves the callable readonly. It cannot
            # for a held matrix that two products read through `gemv!` (Enzyme
            # snag reverse-enzyme-g-02b77914), one reason `prepare_ad` passes
            # bound values as hidden operands (`_ad_kernel_call`).
            spec === naad_reshaped_cells &&
                @test DifferentiationInterface.gradient(k, NA_AD_BACKEND, u) ≈ g rtol = 1e-12
            @test k(u) == ordinary(u)
        end
    end
end

# A forward recursion in log space whose steps refill buffers of their own as
# the scan advances (`_nonalloc_loop!`). Its carry alternates between two of
# them, and the taint walk keeps every step that reads the carry or the
# sequence element (`_ad_na_walk_loop`). Its value and gradient are ordinary
# preparation's, with its first step peeled (an integer seed) or not. A
# gradient is prepared for its exemplar's shape, so each length has its own;
# the shortest leave the second carry buffer unfilled by the seeding call.
# In `DECAY`, the carry starts as a constant (`zeros(3)`), so a walk that read
# the loop once took `0.5 .* carry` for a step free of every input and folded
# it to the value its seeding call computed at the scan's last step.
module NaadScanSteps
using ReactiveKernels
using ReactiveKernels: LogExpFunctions
const logsumexp = LogExpFunctions.logsumexp
const SPEC = @kernel naad_scan_steps(logtheta::Matrix{Float64}, w::Vector{Float64},
                                     xs::Vector{Float64}, g0::Vector{Float64}) = begin
    outs::Vector{Float64} = scan(xs; init = g0) do carry, x
        emit = w .* x .- 0.5 .* x .* x
        transitioned = carry .+ x .* logtheta
        next = vec(logsumexp(transitioned; dims = 1)) .+ emit
        (next, logsumexp(next))
    end
    total::Float64 = sum(outs)
end
const PEELED = @kernel naad_scan_steps_peeled(logtheta::Matrix{Float64},
                                              w::Vector{Float64}, xs::Vector{Float64},
                                              g0::Vector{Int}) = begin
    outs::Vector{Float64} = scan(xs; init = g0) do carry, x
        emit = w .* x .- 0.5 .* x .* x
        transitioned = carry .+ x .* logtheta
        next = vec(logsumexp(transitioned; dims = 1)) .+ emit
        (next, logsumexp(next))
    end
    total::Float64 = sum(outs)
end
const DECAY = @kernel naad_scan_decay(w::Vector{Float64}, xs::Vector{Float64}) = begin
    outs::Vector{Float64} = scan(xs; init = zeros(3)) do carry, x
        decayed = 0.5 .* carry
        next = decayed .+ w .* x
        (next, sum(next))
    end
    total::Float64 = sum(outs)
end
end

@testset "reverse through a scan whose steps refill their buffers" begin
    K = 3
    logtheta = [log(0.1 + 0.2i + 0.05j) for i in 1:K, j in 1:K]
    w = [0.3, -0.2, 0.5]
    have = (:logtheta, :w, :xs, :g0)
    xsof(n) = [sin(0.7t) for t in 1:n]
    ordinary = prepare(NaadScanSteps.SPEC; have, want = :total)
    kernels = map(spec -> prepare_nonallocating(spec; have, want = :total),
                  (; SPEC = NaadScanSteps.SPEC, PEELED = NaadScanSteps.PEELED))
    @testset "$n steps" for n in (1, 2, 17)
        inputs = (logtheta, w, xsof(n))
        # `PEELED` is `SPEC` from integers, so it shares the reference gradient.
        reference = prepare_ad(ordinary, NA_AD_BACKEND, inputs..., zeros(K);
                               active = (:logtheta, :w, :g0))
        @testset "$name" for (name, g0, active) in (
                (:SPEC, [-1.0, -1.2, -0.9], (:logtheta, :w, :g0)), (:PEELED, [0, 1, 0], (:logtheta, :w)))
            args = (inputs..., g0)
            reverse = prepare_ad(kernels[name], NA_AD_BACKEND, args...; active)
            value, gradient = ad_value_and_gradient(reference, inputs..., Float64.(g0))
            # A second call reads the buffers the first one left behind.
            for _ in 1:2
                actual, parts = ad_value_and_gradient(reverse, args...)
                if name === :SPEC
                    @test (actual, parts) == (value, gradient)
                else
                    @test actual ≈ value rtol = 1e-14
                    @test all(isapprox.(parts, gradient[1:length(active)]; rtol = 1e-12))
                end
            end
        end
    end
    ordinary = prepare(NaadScanSteps.DECAY; have = (:w, :xs), want = :total)
    nonallocating = prepare_nonallocating(NaadScanSteps.DECAY; have = (:w, :xs), want = :total)
    for n in (2, 17)
        args = (w, xsof(n))
        reference = prepare_ad(ordinary, NA_AD_BACKEND, args...; active = :w)
        reverse = prepare_ad(nonallocating, NA_AD_BACKEND, args...; active = :w)
        @test ad_value_and_gradient(reverse, args...) == ad_value_and_gradient(reference, args...)
    end
end

# `copy(xs)` reads no step's value, so it runs once, before the first step; with
# an `Int` seed the first step itself also runs before the loop
# (`_nonalloc_composed_reader!`).
module NaadScanBeforeLoop
using ReactiveKernels
const SPEC = @kernel naad_scan_before_loop(x::Vector{Float64}, v::Vector{Float64}, seed) = begin
    outs::Vector{Float64} = scan(v, Ref(x); init = seed) do carry, vi, xs
        shared = copy(xs)
        scaled = vi .* xs
        own = copy(scaled)
        next = carry + shared[1] * vi + sum(shared) + sum(own)
        (next, next)
    end
    total::Float64 = sum(outs)
end
end

@testset "reverse through a scan's calls that run before its loop" begin
    v = [1.0, 10.0, 100.0]
    n = length(v)
    for seed in (0.0, 0), x in ([2.0, -1.0, 0.5], collect(1.0:50.0))
        kernel = prepare_nonallocating(NaadScanBeforeLoop.SPEC, x, v, seed; want = :total)
        reverse = prepare_ad(kernel, NA_AD_BACKEND, x, v, seed; active = :x)
        # Step `j` adds `x[1] * v[j] + sum(x) + v[j] * sum(x)` to outputs `j` to `n`.
        weight = [n - j + 1 for j in 1:n]
        for shift in (0.0, 1.0)     # the second pass reads the buffers of the first
            at = x .+ shift
            expected = fill(sum(weight .* (1 .+ v)), length(x))
            expected[1] += sum(weight .* v)
            value, gradient = ad_value_and_gradient(reverse, at, v, seed)
            @test value ≈ sum(weight .* (at[1] .* v .+ sum(at) .* (1 .+ v)))
            @test gradient ≈ expected
        end
    end
end

# A scan whose step builds its next state with a plate that reads the previous
# one, as in `ScanPlateStepsFixture` (test_nonallocating.jl); `HISTORY` runs
# its first step before the loop. `LAGGED` and `GROWING` also sum over earlier
# outputs inside the step, as a renewal does.
module NaadScanPlateSteps
using ReactiveKernels
const REGISTER = @kernel naad_scan_plate_register(x::Vector{Float64},
                                                  start::Vector{Float64}) = begin
    width = length(start)
    outs::Vector{Float64} = scan(eachindex(x); init = start) do regs, t
        slot = mod(t - 1, width) + 1
        new = 0.6 * regs[slot] + x[t]
        next_regs = plate(1:width) do j
            j == slot ? new : regs[j]
        end
        (next_regs, new)
    end
    total::Float64 = sum(abs2, outs)
end
const HISTORY = @kernel naad_scan_plate_history(x::Vector{Float64}, start::Vector{Float64},
                                                seed::Vector{Float64}) = begin
    width = length(start)
    hist = scan(eachindex(x); init = start, history = seed) do regs, t, earlier
        slot = mod(t - 1, width) + 1
        new = 0.6 * regs[slot] + x[t] + 0.15 * earlier[t]
        next_regs = plate(1:width) do j
            j == slot ? new : regs[j]
        end
        (next_regs, new)
    end
    total::Float64 = sum(abs2, hist)
end
const LAGGED = @kernel naad_scan_plate_lagged(x::Vector{Float64}, start::Vector{Float64},
                                              w::Vector{Float64}, seed::Vector{Float64}) = begin
    width = length(start)
    hist = scan(eachindex(x); init = start, history = seed) do regs, t, earlier
        slot = mod(t - 1, width) + 1
        new = 0.6 * regs[slot] +
            x[t] * sum(w[s] * earlier[t + s - 1] for s in eachindex(w); init = 0.0)
        next_regs = plate(1:width) do j
            j == slot ? new : regs[j]
        end
        (next_regs, new)
    end
    total::Float64 = sum(abs2, hist)
end
const GROWING = @kernel naad_scan_plate_growing(x::Vector{Float64}, start::Vector{Float64},
                                                w::Vector{Float64}, seed::Vector{Float64}) = begin
    width = length(start)
    L = length(seed)
    hist = scan(eachindex(x); init = start, history = seed) do regs, t, earlier
        slot = mod(t - 1, width) + 1
        new = 0.6 * regs[slot] +
            x[t] * sum(w[s] * earlier[L + t - s] for s in 1:min(length(w), L + t - 1); init = 0.0)
        next_regs = plate(1:width) do j
            j == slot ? new : regs[j]
        end
        (next_regs, new)
    end
    total::Float64 = sum(abs2, hist)
end
end

naad_gradient_bytes(prep, g, x, start) =
    (ad_value_and_gradient!(prep, g, x, start); @allocated ad_value_and_gradient!(prep, g, x, start))
naad_gradient_bytes(prep, g, x, start, seed) =
    (ad_value_and_gradient!(prep, g, x, start, seed);
     @allocated ad_value_and_gradient!(prep, g, x, start, seed))
naad_gradient_bytes(prep, g, x, start, w, seed) =
    (ad_value_and_gradient!(prep, g, x, start, w, seed);
     @allocated ad_value_and_gradient!(prep, g, x, start, w, seed))

@testset "reverse through a scan whose step builds its state with a plate" begin
    start = [0.3, -0.1, 0.7, 0.2]
    xsof(n) = [sin(0.7t) for t in 1:n]
    for (label, spec, extra) in (("register", NaadScanPlateSteps.REGISTER, ()),
                                 ("history", NaadScanPlateSteps.HISTORY, ([0.1],)))
        have = isempty(extra) ? (:x, :start) : (:x, :start, :seed)
        ordinary = prepare(spec; have, want = :total)
        nonallocating = prepare_nonallocating(spec; have, want = :total)
        bytes = Int[]
        for n in (1, 2, 17, 400)
            args = (xsof(n), start, extra...)
            reference = prepare_ad(ordinary, NA_AD_BACKEND, args...; active = :x)
            reverse = prepare_ad(nonallocating, NA_AD_BACKEND, args...; active = :x)
            value, gradient = ad_value_and_gradient(reference, args...)
            @test ad_value_and_gradient(reverse, args...) == (value, gradient)
            # A second call reads the buffers the first one left behind.
            @test ad_value_and_gradient(reverse, args...) == (value, gradient)
            n >= 17 && push!(bytes, naad_gradient_bytes(reverse, similar(args[1]), args...))
        end
        println("NONALLOCATING_AD_ALLOC_BYTES\tscan_plate_", label, "\t", bytes)
        # The register's storage does not grow with the scan's length.
        @test allequal(bytes)
    end
end

@testset "reverse through a scan whose step sums over earlier steps and builds its state with a plate" begin
    start = [0.3, -0.1, 0.7, 0.2]
    w = [0.2, -0.1, 0.05]
    seed = [0.1, -0.2, 0.3]
    xsof(n) = [sin(0.7t) for t in 1:n]
    for (label, spec) in (("lagged", NaadScanPlateSteps.LAGGED),
                          ("growing", NaadScanPlateSteps.GROWING))
        have = (:x, :start, :w, :seed)
        ordinary = prepare(spec; have, want = :total)
        nonallocating = prepare_nonallocating(spec; have, want = :total)
        bytes = Int[]
        for n in (1, 2, 17, 400)
            args = (xsof(n), start, w, seed)
            reference = prepare_ad(ordinary, NA_AD_BACKEND, args...; active = :x)
            reverse = prepare_ad(nonallocating, NA_AD_BACKEND, args...; active = :x)
            value, gradient = ad_value_and_gradient(reference, args...)
            @test ad_value_and_gradient(reverse, args...) == (value, gradient)
            @test ad_value_and_gradient(reverse, args...) == (value, gradient)
            n >= 17 && push!(bytes, naad_gradient_bytes(reverse, similar(args[1]), args...))
        end
        println("NONALLOCATING_AD_ALLOC_BYTES\tscan_plate_", label, "\t", bytes)
        # No register and no shadow register per step: before, the gradient
        # grew by 208 B per step. Enzyme's reverse pass may still record a few
        # numbers per step for the loop inside it (17 B with Enzyme 0.13.224).
        @test (bytes[2] - bytes[1]) / (400 - 17) < 2 * sizeof(start)
    end
end

module NaadLiteralPower
using ReactiveKernels
const TOP = @kernel naad_literal_power(x::Vector{Float64}, w::Vector{Float64}) = begin
    e = w .* x .- 0.5 .* x .^ 2 .+ x .^ -1
    total::Float64 = sum(e)
end
const SCAN = @kernel naad_literal_power_scan(w::Vector{Float64}, xs::Vector{Float64},
                                             g0::Vector{Float64}) = begin
    outs::Vector{Float64} = scan(xs; init = g0) do carry, x
        next = 0.5 .* carry .+ w .* x .- 0.01 .* carry .^ 3
        (next, sum(next .^ 2))
    end
    total::Float64 = sum(outs)
end
end

@testset "reverse through dotted literal powers held in immutable Refs" begin
    x = [0.1, 0.2, 0.3]
    w = [1.0, 2.0, 3.0]
    args = (x, w)
    reference = prepare_ad(prepare(NaadLiteralPower.TOP; have = (:x, :w), want = :total),
                           NA_AD_BACKEND, args...; active = (:x, :w))
    reverse = prepare_ad(prepare_nonallocating(NaadLiteralPower.TOP; have = (:x, :w),
                                               want = :total),
                         NA_AD_BACKEND, args...; active = (:x, :w))
    # A slope in `x` is a sum of three terms of different size, which the two programs
    # need not add in the same way: the last digit can differ.
    value, slopes = ad_value_and_gradient(reverse, args...)
    reference_value, reference_slopes = ad_value_and_gradient(reference, args...)
    @test value == reference_value
    @test all(isapprox.(slopes, reference_slopes; rtol = 1e-14))
    have = (:w, :xs, :g0)
    ordinary = prepare(NaadLiteralPower.SCAN; have, want = :total)
    nonallocating = prepare_nonallocating(NaadLiteralPower.SCAN; have, want = :total)
    for n in (1, 2, 17)
        args = (w, [sin(0.7t) for t in 1:n], [0.1, -0.2, 0.3])
        reference = prepare_ad(ordinary, NA_AD_BACKEND, args...; active = (:w, :g0))
        reverse = prepare_ad(nonallocating, NA_AD_BACKEND, args...; active = (:w, :g0))
        value, gradient = ad_value_and_gradient(reference, args...)
        @test ad_value_and_gradient(reverse, args...) == (value, gradient)
        @test ad_value_and_gradient(reverse, args...) == (value, gradient)
    end
end

# A design matrix of `n` columns. Past 32 operands the step's splat was a call
# dispatched at run time, in the gradient too (snag `rkbrmi-large-pro-61552a70`).
# `test_nonallocating.jl` checks the step itself at 32, 33 and 40 operands.
module NaadWideConcatenation
using ReactiveKernels
for n in (33,)
    columns = [:(exp.(b[$i] .* x)) for i in 1:n]
    @eval @kernel $(Symbol(:columns_, n))(b::Vector{Float64}, x::Vector{Float64}) = begin
        total::Float64 = sum(abs2, hcat($(columns...)))
    end
    @eval @kernel $(Symbol(:stacked_, n))(b::Vector{Float64}, x::Vector{Float64}) = begin
        total::Float64 = sum(abs2, vcat($(columns...)))
    end
end
end
@testset "reverse through a concatenation of $n operands" for n in (33,)
    b, x = [sin(i) / 3 for i in 1:n], collect(range(-1.0, 1.0; length = 7))
    expected = [sum(2 * xj * exp(2 * bi * xj) for xj in x) for bi in b]
    for form in (:columns_, :stacked_)
        spec = getfield(NaadWideConcatenation, Symbol(form, n))
        kernel = prepare_nonallocating(spec; have = (:b, :x), want = :total)
        reverse = prepare_ad(kernel, NA_AD_BACKEND, b, x; active = :b,
                             type_stability = :error, type_stability_level = :all)
        gradient = similar(b)
        value, _ = ad_value_and_gradient!(reverse, gradient, b, x)
        @test value ≈ sum(exp(2 * bi * xj) for bi in b, xj in x) rtol = 1e-12
        @test gradient ≈ expected rtol = 1e-10
    end
end
