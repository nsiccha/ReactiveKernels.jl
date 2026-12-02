# A half-Student prior on a positive vector (snag `measured-the-rem-97a93f3f`):
# ReactiveKernels' stable rewrites compute its kernel from the unconstrained
# coordinate `u` of `w = exp(u)`, with the literal program's values and
# gradients and a non-allocating gradient.
using DifferentiationInterface: AutoEnzyme
using Enzyme: Enzyme
using ReactiveKernels: ReactiveKernels
using ReactiveKernelsPPL
using SpecialFunctions: loggamma
using Test

const _PSP_MODEL = :(begin
    w[axes(y, 1)] .~ restricted.(StudentT.(nu, 0, 1), 0, Inf)
    y .~ Normal.(0, w)
end)

# `restricted` keeps the original Student density without a log(2)
# renormalizer (SupportOverride in contract.jl; unlike a normalized half law).
function _psp_oracle(u, data)
    setprecision(BigFloat, 256) do
        v = BigFloat(data[:nu])
        z2 = exp.(2 .* BigFloat.(u))
        residual2 = BigFloat.(data[:y]).^2 ./ z2
        normalizer = loggamma((v + 1) / 2) - loggamma(v / 2) -
            log(v * big(pi)) / 2 - log(2big(pi)) / 2
        value = sum(normalizer .- (v + 1) / 2 .* log1p.(z2 ./ v) .- residual2 ./ 2)
        gradient = .-(v + 1) .* z2 ./ (v .+ z2) .+ residual2
        value, gradient
    end
end

function _psp_check(nu, nonallocating)
    data = Dict(:y => [0.3 * sin(i) + 0.1 * cos(3i) for i in 1:40], :nu => nu)
    plan = lower_rkppl(_PSP_MODEL, keys(data); conditioned = (:y,))
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    m = built.layout.total
    u0 = [0.4 * cos(i) for i in 1:m]
    prep() = prepare_sampler(built, bound, u0; backend = AutoEnzyme(; mode = Enzyme.Reverse),
                             nonallocating, warm = false)
    q = prep()
    literal = ReactiveKernels._with_simplify(prep, false)
    code = string(ReactiveKernels.code_expr(q.kernel))
    @test occursin("_rk_at_exp_std(", code)
    @test !occursin("_student_log1p(", code)
    tails = copy(u0)
    tails[1], tails[end] = -20.0, 20.0
    for u in (u0, zeros(m), tails)
        g, gl = similar(u), similar(u)
        v = first(sampler_value_and_gradient!(q, g, u))
        vl = first(sampler_value_and_gradient!(literal, gl, u))
        expected, expected_gradient = _psp_oracle(u, data)
        @test v ≈ expected rtol = 1e-13
        @test g ≈ expected_gradient rtol = 1e-12 atol = 1e-12
        @test v ≈ vl rtol = 1e-13
        @test g ≈ gl rtol = 1e-12 atol = 1e-12
    end
    # Beyond Float64 exp's range the literal program cannot be the oracle.
    # Evaluate the Student prior, normal likelihood and exp Jacobian in
    # BigFloat, and differentiate those equations directly. The Jacobian's
    # +u and the normal likelihood's -u cancel in both value and gradient.
    overflow = copy(u0)
    overflow[1], overflow[end] = 710.0, 800.0
    @test isinf(exp(overflow[1])) && isinf(exp(overflow[end]))
    expected, expected_gradient = _psp_oracle(overflow, data)
    g, gl = similar(overflow), similar(overflow)
    value = first(sampler_value_and_gradient!(q, g, overflow))
    @test isfinite(value) && all(isfinite, g)
    @test value ≈ expected rtol = 1e-13
    @test g ≈ expected_gradient rtol = 1e-12 atol = 1e-12
    @test !isfinite(first(sampler_value_and_gradient!(literal, gl, overflow)))
    g = similar(u0)
    _psp_bytes(q, g, u0)
    nonallocating && @test _psp_bytes(q, g, u0) == 0
end
# Measured behind a function barrier: the sampler's type is the argument's.
_psp_bytes(q, g, u) = @allocated sampler_value_and_gradient!(q, g, u)

@testset "a half-Student prior on positive scales reads their logarithms" begin
    for nu in (1.0, 4.0), nonallocating in (true, false)
        _psp_check(nu, nonallocating)
    end
end

_psp_nodes(x) = 0
_psp_nodes(x::Expr) = 1 + sum(_psp_nodes, x.args; init = 0)
@testset "positive scale plate bodies stay bounded as data grows" begin
    sizes = Int[]
    for n in (0, 3, 19)
        data = Dict(:y => zeros(n), :nu => 1.0)
        plan = lower_rkppl(_PSP_MODEL, keys(data); conditioned = (:y,))
        bound = bind_data(plan, data)
        q = prepare_query(build_kernel(bound), bound, :sampler)
        @test q(zeros(n)) ≈ -1.5n * log(2pi) atol = 1e-13
        n == 0 || push!(sizes, _psp_nodes(ReactiveKernels.code_expr(q)))
    end
    @test sizes[2] <= sizes[1] + 10
end
