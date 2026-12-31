module BoundBlocksTest

# A statement that is a block, as `let … end` with a loop or the one that a method becomes:
# what it computes from bound data alone is computed once, when the kernel is prepared, and
# its value is that of the same Julia code, at every call and for every number of passes.

using ReactiveKernels, ReactiveKernels.Procedures, MutatingFunctions, DifferentiationInterface, Enzyme
using LinearAlgebra, Random, Test

const V = Vector{Float64}
const M = Matrix{Float64}
const COUNTED = Ref(0)
factor(S) = (COUNTED[] += 1; cholesky(Symmetric(S)))
rows(S) = [S[i, :] for i in axes(S, 1)]
positive(S) = (S[1, 1] > 0 || error("not positive"); sum(exp, S))
@traceable bump(x) = (x[1] += 1.0; x)

# `taken`: the kinds of the values that preparation computes from `S`, without `S` itself.
const CASES = NamedTuple[]
macro block_case(name, taken, body)
    plain = Symbol(name, :_plain)
    esc(quote
        @kernel $name(q::Vector{Float64}, S::Matrix{Float64}, n::Int) = begin y = $body end
        $plain(q, S, n) = $body
        push!(CASES, (; name = $(QuoteNode(name)), kernel = $name, plain = $plain, taken = $taken))
    end)
end
@block_case bb_loop [Cholesky] let r = q; for _ in 1:n; F = factor(S); r = r .- 0.01 .* (F \ r); end; r end
@block_case bb_inline [Cholesky] let r = q; for _ in 1:n; r = r .- 0.01 .* (factor(S) \ r); end; r end
@block_case bb_chained [Array, Cholesky] let r = q; for _ in 1:n; A = S * S'; B = A + I; F = factor(B); r = r .- 0.01 .* (F \ r); end; r end
@block_case bb_nested [Array] let r = q; for i in 1:n; for j in 1:2; D = Diagonal(exp.(diag(S))); r = r .+ D * r .* 1e-3; end; end; r end
@block_case bb_entries [Array] let r = copy(q); for i in 1:n; for j in 1:2; r[j] += exp.(S)[j, 1]; end; end; r end
@block_case bb_dotted [Array, Float64, Float64] let r = q; for i in 1:n; A = @. exp(S) + 1; r = r .+ sum(A) .+ sum(@. exp(S) - 1); r = A * r; r = r ./ sum(r); end; r end
@block_case bb_wrapped [Array, Array] let r = q; for i in 1:n; D = Diagonal(exp.(S[:, 1])); r = exp.(S)' * (D * r); r = r ./ sum(r); end; r end
@block_case bb_typed [Array] let r = q; for i in 1:n; local A::Matrix{Float64}; A = exp.(S); r = A * r; r = r ./ sum(r); end; r end
@block_case bb_keyword [Float64] let r = q; for i in 1:n; T = S; r = r .+ sum(exp.(T); dims = 1)[1]; end; r end
@block_case bb_while [Float64] let r = q, k = 0; while k < n; k += 1; r = r .+ sum(sin, exp.(S)); end; r end
@block_case bb_no_loop [Cholesky, Float64] let F = factor(S), a = logdet(F); r = F \ q; r .+ a end
@block_case bb_check [Float64] let r = q; for i in 1:n; positive(S); r = r .+ positive(S); end; r end
# The block writes into the value: by an index, through a view or a row, by a function, later.
@block_case bb_written [] let r = q; for i in 1:n; A = exp.(S); r = r .+ sum(sin, A); A[1, 1] = 0.0; r = r .+ sum(sin, A); end; r end
@block_case bb_written_later [] let r = q; A = exp.(S); for i in 1:n; r = r .+ A[:, 1]; A[1, 1] += 1; end; r end
@block_case bb_view [] let r = q; for i in 1:n; A = exp.(S); v = view(A, :, 1); v .= 0.0; r = r .+ sum(sin, A); end; r end
@block_case bb_row [] let r = q; for i in 1:n; R = rows(S); R[1][1] += r[1]; r = r .+ sum(sin, R[1]); end; r end
@block_case bb_each_row [] let r = q; for i in 1:n; for v in rows(S); v[1] += 1; r = r .+ v; end; end; r end
@block_case bb_by_name [] let r = q; for i in 1:n; A = exp.(S); lmul!(2.0, A); r = r .+ sum(sin, A); end; r end
@block_case bb_by_source [Array] let r = q; for i in 1:n; A = exp.(S[:, 1]); b = bump(A); r = r .+ sum(sin, A) .+ b; end; r end
@block_case bb_held [Array] let r = q, kept = Vector{Vector{Float64}}(undef, 2); for i in 1:n; kept[1] = exp.(S[:, 1]); kept[1][1] += r[1]; r = r .+ kept[1]; end; r end
@block_case bb_own_input [] let r = q, S = copy(S); for i in 1:n; S[1, 1] += 1.0; r = r .+ sum(sin, exp.(S)); end; r end
# The name takes another value: in the pass, from the pass before, in an arm, in a function.
@block_case bb_again [Array, Float64] let r = q; for i in 1:n; A = exp.(S); r = r .+ sum(sin, A); A = r * r'; r = r .+ sum(sin, A); end; r end
@block_case bb_carried [] let r = q, A = S; for i in 1:n; r = r .+ sum(sin, exp.(A)); A = A .* 1.1; end; r end
@block_case bb_arm [] let r = q; for i in 1:n; A = S; if r[1] > 1.02; A = S .+ 1; end; r = r .+ sum(sin, exp.(A)); end; r end
@block_case bb_short [] let r = q; A = S; for i in 1:n; r[1] > 1.02 && (A = 2 .* S); r = r .+ sum(sin, exp.(A)); end; r end
# The name takes another value inside an expression: in a call, a condition, an update or an index.
@block_case bb_inside_call [] let r = q; for i in 1:n; A = S; t = 1.0 + (A = cos.(r * r'); tr(A)); r = r .+ t .+ sum(sin, exp.(A)); end; r end
@block_case bb_inside_sum [] let r = q; for i in 1:n; A = S; t = (A = cos.(r * r'); 1.0) + sum(sin, exp.(A)); r = r .+ t; end; r end
@block_case bb_inside_condition [] let r = q; for i in 1:n; A = S; big = r[1] > 1.02 && (A = 2 .* S; true); r = r .+ big .+ sum(sin, exp.(A)); end; r end
@block_case bb_inside_update [] let r = q; for i in 1:n; A = S; t = 0.0; t += (A = cos.(r * r'); tr(A)) + sum(sin, exp.(A)); r = r .+ t; end; r end
@block_case bb_inside_index [Float64] let r = q, c = zeros(2); for i in 1:n; A = S; c[(A = cos.(r * r'); 1)] = sum(sin, exp.(A)); r = r .+ c[1] .+ sum(sin, exp.(A)); end; r end
# A function keeps storage and writes over what it gave.
const BUFFER = zeros(2)
storing(x) = (BUFFER .= 2 .* view(x, 1:2); BUFFER)
@block_case bb_piped [Array] let r = q; for i in 1:n; a = S |> storing; s = r .+ a; b = storing(s); r = b ./ sum(b); end; r end
@block_case bb_mapped [Array] let r = q; for i in 1:n; a = map(storing, (S,))[1]; s = r .+ a; b = storing(s); r = b ./ sum(b); end; r end
@block_case bb_storing [Array] let r = q; for i in 1:n; a = storing(S); s = r .+ a; b = storing(s); r = b ./ sum(b); end; r end
# Julia lowers these scopes itself, and the block stays as it is.
@block_case bb_inbounds [] let r = copy(q); for i in 1:n; @inbounds for j in 1:2; r[j] += exp.(S)[j, 1]; end; end; r end
@block_case bb_function [] let r = q; A = exp.(S); for i in 1:n; r = r .+ sum(sin(a) for a in A); end; r end
# A generator changes with each draw.
@block_case bb_generator [Int] let r = q; g = Xoshiro(round(Int, sum(S))); for i in 1:n; r = r .+ randn(g, 2); end; r end

# Without the table that says which arrays the return has to copy.
constants(kernel) = Any[r.op.value for r in kernel.plan.recipes if
    r.op isa ReactiveKernels._BoundConstant && !(r.op.value isa ReactiveKernels._BoundStorage)]
const Q = [1.0, 2.0]
const S2 = [2.0 0.3; 0.3 1.5]

# The block gives a copy of the value itself, of a view of it, or in an arm.
@block_case bb_gives [Array, Float64] let r = sum(q), A = exp.(S); for i in 1:n; r += sum(A); end; A end
@block_case bb_gives_view [Array, Float64] let r = sum(q), A = exp.(S); for i in 1:n; r += sum(A); end; vec(A) end
@block_case bb_gives_arm [Array, Float64] let r = sum(q), A = exp.(S), B = S .+ 1; for i in 1:n; r += sum(A); end; r > 0 ? A : B end

@testset "blocks give Julia's values" begin
    @testset "$(case.name)" for case in CASES
        S, q = copy(S2), copy(Q)
        kernel = prepare(case.kernel; bound = (; S))
        for n in (0, 1, 3, 2, 3)
            @test kernel(q, n) ≈ case.plain(copy(Q), copy(S2), n) rtol = 1e-14
        end
        @test S == S2 && q == Q
        found = filter(x -> x !== S, constants(kernel))
        @test length(found) == length(case.taken) && all(any(x -> x isa T, found) for T in case.taken)
    end
end

@testset "once per preparation" begin
    kernel = prepare(bb_loop; bound = (; S = S2))
    COUNTED[] = 0
    kernel(Q, 5)
    @test COUNTED[] == 0
    # Without `S` bound, each pass has its own.
    prepare(bb_loop)(Q, S2, 5)
    @test COUNTED[] == 5
end

@testset "what a call gives is the caller's" begin
    for case in (bb_gives, bb_gives_view, bb_gives_arm)
        kernel = prepare(case; bound = (; S = copy(S2)))
        before = copy(kernel(Q, 3))
        kernel(Q, 3) .= NaN
        @test kernel(Q, 3) == before
    end
end

@testset "a value that Julia cannot compute" begin
    bad = [1.0 2.0; 2.0 1.0]
    for spec in (bb_loop, bb_inline)
        kernel = prepare(spec; bound = (; S = bad))
        @test kernel(Q, 0) == Q
        @test_throws PosDefException kernel(Q, 1)
    end
    kernel = prepare(bb_check; bound = (; S = -S2))
    @test kernel(Q, 0) == Q
    @test_throws "not positive" kernel(Q, 1)
end

@kernel bb_pull(q::Vector{Float64}, S::Matrix{Float64}) = begin
    F = cholesky(Symmetric(S))
    next = q .- 0.01 .* (F \ q)
end
const PULL = KernelCallee(bb_pull; have = (:q, :S), want = :next)
const FACTOR = FunctionCallee(:factor, factor)
const SOLVE = FunctionCallee(:solve, (F, q) -> q .- 0.01 .* (F \ q))
const ADD = FunctionCallee(:add, (a, b) -> a .+ b)
method(steps...; index = nothing) = KernelSpec(Procedure(:steps; inputs = [:q => V, :S => M, :n => Int], outputs = :q,
    body = [Repeat(:n, Step[steps...]; index)]))
pulled(q, S, n) = (for _ in 1:n; q = q .- 0.01 .* (cholesky(Symmetric(S)) \ q); end; q)

@testset "methods" begin
    for (spec, times) in ((method(Call(:q, PULL, (:q, :S))), 1), (method(Call(:q, PULL, (:q, :S)), Call(:q, PULL, (:q, :S))), 2),
            (method(Call(:F, FACTOR, (:S,)), Call(:q, SOLVE, (:F, :q))), 1))
        kernel = prepare(spec; bound = (; S = S2))
        @test count(x -> x isa Cholesky, constants(kernel)) == 1
        for n in 0:3
            @test kernel(Q, n) ≈ pulled(Q, S2, times * n)
        end
        failing = prepare(spec; bound = (; S = [1.0 2.0; 2.0 1.0]))
        @test failing(Q, 0) == Q
        @test_throws PosDefException failing(Q, 1)
    end
end

@testset "functions of a method" begin
    # One that keeps storage writes over what it gave, also where another function calls it.
    kept = let b = zeros(2); x -> (b .= 2 .* view(x, 1:2); b); end
    want = let q = Q; for _ in 1:3; s = q .+ 2 .* S2[1:2]; q = 2 .* s .+ s; end; q end
    for f in (kept, x -> kept(x), storing)
        double = FunctionCallee(:double, f)
        spec = method(Call(:a, double, (:S,)), Call(:s, ADD, (:q, :a)), Call(:b, double, (:s,)), Call(:q, ADD, (:b, :s)))
        kernel = prepare(spec; bound = (; S = S2))
        @test kernel(Q, 3) == want == kernel(Q, 3)
    end
    # One that makes a generator.
    generator = FunctionCallee(:generator, S -> Xoshiro(round(Int, 10 * S[1])))
    draw = FunctionCallee(:draw, g -> randn(g, 2))
    spec = method(Call(:g, generator, (:S,)), Call(:a, draw, (:g,)), Call(:b, draw, (:g,)), Call(:s, ADD, (:q, :a)), Call(:q, ADD, (:s, :b)))
    want = let q = Q; for _ in 1:3; g = Xoshiro(20); q = q .+ randn(g, 2) .+ randn(g, 2); end; q end
    kernel = prepare(spec; bound = (; S = S2))
    @test kernel(Q, 3) ≈ want
    @test kernel(Q, 3) ≈ want
    # One that writes into its argument, and a slice that the method replaces.
    first_column, set_first! = FunctionCallee(:first_column, S -> S[:, 1]), FunctionCallee(:set_first!, x -> (x[1] = 7.0; x))
    for spec in (method(Call(:a, first_column, (:S,)), Call(:b, set_first!, (:a,)), Call(:s, ADD, (:q, :a)), Call(:q, ADD, (:s, :b))),
            method(Call(:a, first_column, (:S,)), ReadSlice(:x, :q, :i; dimension = 1), ReplaceSlice(:a, :a, :i, :x; dimension = 1),
                Call(:q, ADD, (:q, :a)); index = :i))
        kernel, free = prepare(spec; bound = (; S = S2)), prepare(spec)
        @test kernel(Q, 2) == free(Q, S2, 2) == kernel(Q, 2)
    end
end

@kernel bb_energy(q::Vector{Float64}, S::Matrix{Float64}, n::Int) = begin
    y = let r = q; for _ in 1:n; F = cholesky(Symmetric(S)); r = r .- 0.01 .* (F \ r); end; sum(abs2, r) end
end
@testset "gradient" begin
    ad = prepare_ad(prepare(bb_energy; bound = (; S = S2, n = 3)), AutoEnzyme(; mode = Enzyme.Reverse), Q; active = :q)
    value, gradient = ad_value_and_gradient(ad, Q)
    f(x) = sum(abs2, pulled(x, S2, 3))
    @test value ≈ f(Q)
    @test gradient ≈ [(f(Q .+ 1e-6 .* (1:2 .== i)) - f(Q .- 1e-6 .* (1:2 .== i))) / 2e-6 for i in 1:2] rtol = 1e-7
end

@kernel bb_mean(q::Vector{Float64}, S::Matrix{Float64}, n::Int) = begin
    y = let r = q; for _ in 1:n; A = exp.(S); r = A * r; r = r ./ sum(r); end; r end
end
measured(f, args...) = @allocated f(args...)
@testset "`prepare_nonallocating`, and other data" begin
    plain(q, S, n) = (for _ in 1:n; q = exp.(S) * q; q = q ./ sum(q); end; q)
    kernel = prepare_nonallocating(bb_mean; bound = (; S = S2))
    @test kernel(Q, 3) == plain(Q, S2, 3)
    @test kernel(2 .* Q, 3) ≈ plain(2 .* Q, S2, 3)
    free = prepare_nonallocating(bb_mean)
    @test free(Q, S2, 3) == kernel(Q, 3)
    @test measured(kernel, Q, 3) == 0
    cache = PreparationCache()
    for S in (S2, 2 .* S2, [1.0 0.0; 0.5 3.0])
        @test prepare!(cache, bb_mean; bound = (; S))(Q, 3) == plain(Q, S, 3)
    end
    for S in (S2, [1.0 2.0; 2.0 1.0], 2 .* S2)
        kernel = prepare!(cache, bb_loop; bound = (; S))
        @test kernel(Q, 0) == Q
        isposdef(S) ? (@test kernel(Q, 3) ≈ bb_loop_plain(Q, S, 3)) : (@test_throws PosDefException kernel(Q, 3))
    end
end

end
