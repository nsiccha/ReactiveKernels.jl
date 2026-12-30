module BoundScansTest

# What the step of a scan computes from bound data alone is computed once, when the kernel is
# prepared, and the scan's values are those of the same Julia code, for every number of steps.

using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Enzyme
using LinearAlgebra, Random, Test

const V = Vector{Float64}
const M = Matrix{Float64}
const COUNTED = Ref(0)
factor(S) = (COUNTED[] += 1; cholesky(Symmetric(S)))
positive(S) = (S[1, 1] > 0 || error("not positive"); sum(exp, S))

# `taken`: how often a preparation calls `factor`, and `called`, how often each call does.
const CASES = NamedTuple[]
macro scan_case(name, taken, called, step)
    body = step.args[2]
    scan = Expr(:do, :(scan(1:n; init = q)), step)
    plain = Symbol(name, :_plain)
    esc(quote
        @kernel $name(q::Vector{Float64}, S::Matrix{Float64}, n::Int) = begin
            out = $scan
        end
        $plain(q, S, n) = (r = q; out = Float64[]; for i in 1:n; r, o = $body; push!(out, o); end; out)
        push!(CASES, (; name = $(QuoteNode(name)), kernel = $name, plain = $plain, taken = $taken, called = $called))
    end)
end
@scan_case bs_statement 1 0 (r, i) -> (F = factor(S); s = F \ r; (s, sum(s)))
@scan_case bs_inline 1 0 (r, i) -> (s = factor(S) \ r; (s, sum(s)))
@scan_case bs_chained 1 0 (r, i) -> (A = S * S'; B = A + I; F = factor(B); s = F \ r; (s, sum(s) + tr(A)))
@scan_case bs_mixed 1 0 (r, i) -> (s = r .* i .+ sum(exp.(S)) .+ logdet(factor(S)); (s ./ sum(s), sum(s)))
# The block runs once, and calls it in each of its two passes.
@scan_case bs_block 2 0 (r, i) -> (t = (t = 0.0; for j in 1:2; t += logdet(factor(S)) * j; end; t); ((0.5 * t) .* r, t + r[1]))
# What the step itself gives is computed at every call: an array there is the caller's.
@scan_case bs_output 0 1 (r, i) -> (d = logdet(factor(S)); (r .+ 1, d))
@scan_case bs_indexed 0 0 (r, i) -> (e = exp.(S); s = r .+ e[mod1(i, 2), 1]; (s, s[2]))
# Inside a part that a call runs once, as it reads `q` too.
@scan_case bs_nested 1 0 (r, i) -> (s = tanh.(r .+ q[1] * logdet(factor(S))); (s, sum(s)))
@scan_case bs_nested_twice 2 0 (r, i) -> (s = r ./ 2 .+ sum(q) * (q[2] + q[1] * logdet(factor(S))) .+ i * tr(factor(S).U); (s, sum(s)))
@scan_case bs_nested_vector 1 0 (r, i) -> (s = 0.1 .* r .+ sum(q .* (factor(S) \ [1.0, 2.0])); (s, s[1] + i))
@scan_case bs_step_only 0 0 (r, i) -> (s = r .* 0.5 .+ i; (s, sum(s)))

const S1, S2 = [2.0 0.3; 0.3 1.5], [4.0 -0.2; -0.2 0.8]
const Q, Q2 = [0.4, 0.3], [-1.2, 0.8]
@testset "scan steps: $(case.name)" for case in CASES
    for prepared in (prepare, prepare_nonallocating)
        COUNTED[] = 0
        kernel = prepared(case.kernel; bound = (; S = S1))
        @test COUNTED[] == case.taken
        for (q, n) in ((Q, 0), (Q, 1), (Q2, 3), (Q, 3))
            @test kernel(q, n) ≈ case.plain(q, S1, n) rtol = 1e-12
        end
    end
    COUNTED[] = 0
    kernel = prepare(case.kernel; bound = (; S = S1))
    kernel(Q, 3); kernel(Q, 5)
    @test COUNTED[] == case.taken + 2 * case.called
end

@kernel bs_history(q::V, S::M, n::Int) = begin
    out = scan(1:n; init = q, history = 0.0) do r, i, h; s = factor(S) \ r; (s, sum(s) + (i > 1 ? h[i-1] : 0.0)); end
end
@kernel bs_init(q::Float64, S::M, x::V) = begin
    out = scan(x; init = q, include_init = true) do r, xi; s = r / logdet(factor(S)) + xi; (s, s); end
end
@kernel bs_ref(q::V, S::M, x::V) = begin
    out = scan(x, Ref(S); init = q) do r, xi, A; s = factor(A) \ (r .+ xi); (s, sum(s)); end
end
@testset "other forms" begin
    history(q, S, n) = (r = q; o = Float64[]; for i in 1:n; r = cholesky(S) \ r; push!(o, sum(r) + (i > 1 ? o[i-1] : 0.0)); end; o)
    init(q, S, x) = accumulate((r, xi) -> r / logdet(cholesky(S)) + xi, x; init = q)
    ref(q, S, x) = (r = q; [(r = cholesky(S) \ (r .+ xi); sum(r)) for xi in x])
    x = [0.2, -0.5, 1.0]
    COUNTED[] = 0
    a, b, c = prepare(bs_history; bound = (; S = S1)), prepare(bs_init; bound = (; S = S1)), prepare(bs_ref; bound = (; S = S1))
    for _ in 1:2
        @test a(Q, 3) ≈ history(Q, S1, 3) rtol = 1e-12
        @test b(0.7, x) ≈ [0.7; init(0.7, S1, x)] rtol = 1e-12
        @test c(Q, x) ≈ ref(Q, S1, x) rtol = 1e-12
    end
    @test a(Q, 0) == Float64[] && b(0.7, Float64[]) == [0.7] && c(Q, Float64[]) == Float64[]
    @test COUNTED[] == 3
end

@kernel bs_check(q::V, S::M, n::Int) = begin
    out = scan(1:n; init = q) do r, i; s = r .+ positive(S); (s, sum(s)); end
end
# Kept, a generator would go on from call to call.
seeded(S) = Xoshiro(round(Int, 10 * sum(S)))
draws(g, r) = r .+ randn(g, length(r))
@kernel bs_generator(q::Vector{Float64}, S::Matrix{Float64}, n::Int) = begin
    out = scan(1:n; init = q) do r, i; g = seeded(S); s = draws(g, r); (s, sum(s)); end
end
@testset "a generator" begin
    for prepared in (prepare, prepare_nonallocating)
        kernel, free = prepared(bs_generator; bound = (; S = S1)), prepared(bs_generator)
        want = free(Q, S1, 3)
        @test kernel(Q, 3) == want == kernel(Q, 3) == free(Q, S1, 3)
    end
end

@testset "a value that Julia cannot compute" begin
    bad = -S1
    for (case, message) in ((bs_statement, PosDefException), (bs_inline, PosDefException), (bs_check, ErrorException))
        kernel = prepare(case; bound = (; S = bad))
        @test kernel(Q, 0) == Float64[]
        @test_throws message kernel(Q, 1)
        @test_throws message kernel(Q, 2)
    end
end

# The caller may write into what a call gives, and no later call reads it.
@kernel bs_vec(q::V, S::M, n::Int) = begin
    out = scan(1:n; init = q) do r, i; A = exp.(S); s = r .+ sum(A); (s, vec(A)); end
end
@kernel bs_arm(q::V, S::M, n::Int) = begin
    out = scan(1:n; init = q) do r, i; A = exp.(S); (r .+ 1, r[1] > 0 ? A : S); end
end
@kernel bs_let(q::V, S::M, n::Int) = begin
    out = scan(1:n; init = q) do r, i; A = exp.(S); (r .+ 1, let B = A; k = i; B end); end
end
@kernel bs_carried(q::M, S::M, n::Int) = begin
    out = scan(1:n; init = q) do r, i; A = exp.(S); (A, r); end
end
@testset "what a call gives is the caller's" begin
    for (case, q, n) in ((bs_vec, Q, 2), (bs_arm, Q, 2), (bs_let, Q, 2), (bs_carried, S2, 3))
        kernel = prepare(case; bound = (; S = copy(S1)))
        before = deepcopy(kernel(copy(q), n))
        foreach(x -> x .= NaN, kernel(copy(q), n))
        @test kernel(copy(q), n) == before
    end
end

@testset "other data" begin
    cache = PreparationCache()
    for S in (S1, S2, S1), _ in 1:2
        @test prepare!(cache, bs_statement; bound = (; S))(Q, 3) ≈ bs_statement_plain(Q, S, 3) rtol = 1e-12
    end
    S = copy(S1)
    kernel = prepare(bs_indexed; bound = (; S))
    before = kernel(Q, 3)
    kernel(Q2, 3)
    @test kernel(Q, 3) == before && S == S1
end

@kernel bs_energy(q::V, S::M, n::Int) = begin
    out = scan(1:n; init = q) do r, i; s = (S * S' .+ 1.0) * r .* 0.1 .+ sum(exp.(S)); (s, sum(abs2, s)); end
    y = sum(out)
end
@testset "gradient" begin
    A, c = (S1 * S1' .+ 1.0) .* 0.1, sum(exp.(S1))
    energy(q) = (r = q; y = zero(eltype(q)); for _ in 1:3; r = A * r .+ c; y += sum(abs2, r); end; y)
    slope(q) = (states = accumulate((r, _) -> A * r .+ c, 1:3; init = q); g = zeros(2); for r in reverse(states); g = A' * (g .+ 2 .* r); end; g)
    kernel = prepare_ad(prepare(bs_energy; bound = (; S = S1, n = 3)), AutoEnzyme(; mode = Enzyme.Reverse), Q; active = :q)
    for q in (Q, Q2, Q)
        value, gradient = ad_value_and_gradient(kernel, q)
        @test value ≈ energy(q) rtol = 1e-12
        @test gradient ≈ slope(q) rtol = 1e-12
    end
end

# --- a scan in the cell of a plate ----------------------------------------

# Work on bound data that is the same in every cell runs once, and work on the cell's own
# data once per cell.
const CELLS = NamedTuple[]
macro cell_case(name, shared, percell, called, cell)
    x, body = cell.args
    esc(quote
        @kernel $name(q::Vector{Float64}, S::Matrix{Float64}, xs::Vector{Float64}) = begin
            out = $(Expr(:do, :(plate(xs)), Expr(:->, Expr(:tuple, x), body)))
        end
        push!(CELLS, (; name = $(QuoteNode(name)), kernel = $name, shared = $shared, percell = $percell, called = $called))
    end)
end
weight(S) = (COUNTED[] += 1; sum(exp, S))
@cell_case bc_statement 1 0 0 x -> begin z = scan(1:3; init = q[1]) do r, j; a = weight(S); s = tanh(r * a * x); (s, s) end; sum(z) end
@cell_case bc_nested 1 0 0 x -> begin z = scan(1:3; init = q[1]) do r, j; s = tanh(r + q[2] * weight(S) + x * j); (s, s) end; sum(z) end
@cell_case bc_arrays 1 0 0 x -> begin z = scan(1:3; init = q) do r, j; A = exp.(S) .* x; s = tanh.(A * r); (s, sum(s) + weight(S)) end; sum(z) end
@cell_case bc_own 0 1 4 x -> begin z = scan(1:3; init = q[1]) do r, j; s = tanh(r + weight(x) * j); (s, s) end; sum(z) end
@cell_case bc_both 1 1 4 x -> begin z = scan(1:2; init = q[1]) do r, j; s = tanh(r * weight(S) + weight(x) * j); (s, s) end; z[2] end
const XS, XS2 = [0.1, 0.5, 0.9, 0.2], [0.3, -0.4]
@testset "a scan in a cell: $(case.name)" for case in CELLS
    free = prepare(case.kernel)
    for prepared in (prepare, prepare_nonallocating)
        for (bound, args, taken, called) in (((; S = S1), (XS,), case.shared, case.called), ((; S = S1, xs = XS), (), case.shared + 4 * case.percell, 0))
            COUNTED[] = 0
            kernel = prepared(case.kernel; bound)
            @test COUNTED[] == taken
            COUNTED[] = 0
            values = [copy(kernel(q, args...)) for q in (Q, Q2, Q)]
            @test COUNTED[] == 3 * called
            @test all(isapprox(v, free(q, S1, XS); rtol = 1e-12) for (v, q) in zip(values, (Q, Q2, Q)))
        end
        kernel = prepared(case.kernel; bound = (; S = S1))
        @test kernel(Q, Float64[]) == Float64[]
        @test kernel(Q, XS2) ≈ free(Q, S1, XS2) rtol = 1e-12
        @test prepared(case.kernel; bound = (; S = S1, xs = Float64[]))(Q) == Float64[]
    end
end
# Work that throws, where no step runs, where some do, and with other data in a cache.
@kernel bc_check(q::V, S::M, n::Vector{Int}) = begin
    out = plate(n) do k; z = scan(1:k; init = q[1]) do r, j; s = tanh(r + positive(S) * j); (s, s) end; sum(z; init = 0.0) end
end
@testset "a scan in a cell: errors and other data" begin
    free = prepare(bc_check)
    for bound in ((; S = -S1), (; S = -S1, n = [0, 0]))
        kernel = prepare(bc_check; bound); args = haskey(bound, :n) ? () : ([0, 0],)
        @test kernel(Q, args...) == [0.0, 0.0]
    end
    @test_throws ErrorException prepare(bc_check; bound = (; S = -S1))(Q, [0, 2])
    @test_throws ErrorException prepare(bc_check; bound = (; S = -S1, n = [0, 2]))(Q)
    cache = PreparationCache()
    for S in (S1, S2, S1), n in ([0, 2, 5], [1], Int[])
        @test prepare!(cache, bc_check; bound = (; S))(Q, n) ≈ free(Q, S, n) rtol = 1e-12
        @test prepare!(cache, bc_check; bound = (; S, n))(Q) ≈ free(Q, S, n) rtol = 1e-12
    end
    @test_throws ErrorException prepare!(cache, bc_check; bound = (; S = -S1))(Q, [1])
end
@kernel bc_total(q::V, S::M, xs::V) = begin
    y = plate(xs) do x; z = scan(1:3; init = q[1]) do r, j; a = weight(S); s = tanh(r * a * x + q[2] * weight(x)); (s, s) end; sum(z) end
    total = sum(y)
end
@testset "a scan in a cell: gradient" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    free = prepare(bc_total; want = :total)
    difference(q) = [(free(q .+ h, S1, XS) - free(q .- h, S1, XS)) / 2e-6 for h in ([1e-6, 0.0], [0.0, 1e-6])]
    for bound in ((; S = S1), (; S = S1, xs = XS))
        args = haskey(bound, :xs) ? () : (XS,)
        gradient = prepare_ad(prepare(bc_total; want = :total, bound), backend, Q, args...; active = :q)
        value, slope = ad_value_and_gradient(gradient, Q, args...)
        @test value ≈ free(Q, S1, XS) rtol = 1e-12
        @test slope ≈ difference(Q) rtol = 1e-6
    end
end

end
