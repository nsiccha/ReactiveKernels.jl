# A slice a dotted call reads (`a .* (r .* z[:, 1])`) of a reshape of a dense
# vector view, the shape of an RKPPL matrix latent
# `z = reshape(view(u, r), n, k)`, is read in place (`_lane_gathered`), as an
# `Array`'s is. The warm primal and its reverse pullback allocate nothing at
# every row count; before, each call copied the column (80 bytes at 3 rows and
# 576 at 64, twice per pullback; snag fixed-matrix-col-e6c5dca3). Runs only
# through `test/run_nonallocating_integration.jl`, which provides
# MutatingFunctions and ReactiveKernelsPPL.
module NonallocatingReshapedColumnTests
using ReactiveKernels, ReactiveKernelsPPL, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
using LinearAlgebra: dot
import Enzyme

const RK = ReactiveKernels

@kernel reshaped_column(u::Vector{Float64}, n::Int) = begin
    tau = exp.(view(u, 1:2))
    r = tanh(u[3])
    z = reshape(view(u, 4:(3 + 2n)), n, 2)
    cross2 = exp(log(tau[2])) .* (r .* z[:, 1])
end

function warm_bytes(call::F, x, y) where {F}
    call(x); call(y); call(x)
    (@allocated call(x)) + (@allocated call(y))
end

# `u = [log τ₁, log τ₂, c, z[:, 1]..., z[:, 2]...]`: the value is
# `τ₂ r z[:, 1]` with `r = tanh(c)` (`correlated`) or `r = 1`.
function check_column(k, ad, n, correlated)
    seed = collect(1.0:n)
    x = collect(range(-0.2, 0.6; length = 3 + 2n))
    y = x .- 0.2
    g = similar(x)
    for v in (x, y)
        w, r, z1 = exp(v[2]), correlated ? tanh(v[3]) : 1.0, v[4:(3 + n)]
        @test k(v) ≈ w .* r .* z1
        RK.ad_value_and_pullback!(ad, g, seed, v)
        expected = zeros(length(v))
        expected[2] = w * r * dot(seed, z1)
        correlated && (expected[3] = w * (1 - r^2) * dot(seed, z1))
        expected[4:(3 + n)] = w * r .* seed
        @test g ≈ expected
    end
    @test warm_bytes(k, x, y) == 0
    @test warm_bytes(v -> (RK.ad_value_and_pullback!(ad, g, seed, v); nothing), x, y) == 0
end

@testset "a reshaped dense column read by a broadcast allocates nothing" begin
    for n in (0, 3, 64)
        u = zeros(3 + 2n)
        k = prepare_nonallocating(reshaped_column, u; have = (:u, :n),
            want = :cross2, bound = (; n))
        n > 0 && @test occursin("_lane_gathered(z", string(code_expr(k)))
        ad = RK.prepare_ad_pullback(k, AutoEnzyme(; mode = Enzyme.Reverse),
            ones(n), u; active = :u)
        check_column(k, ad, n, true)
    end
end

const FIXED_COLUMN = @rkppl begin
    tau[1:2] .~ restricted.(Normal(0.0, 1.0), 0.0, Inf)
    L ~ LKJCholesky(2, 2.0)
    z[1:n, 1:2] .~ Normal(0.0, 1.0)
    direct = tau[2] .* z[:, 1]
    cross2 = exp(log(tau[2])) .* (L[2, 1] .* z[:, 1])
    y ~ Normal(sum(z) + sum(direct) + sum(cross2), 1.0)
end

@testset "an RKPPL matrix latent's column beside a scaled correlation" begin
    for n in (3, 64)
        binding = FIXED_COLUMN(; n) | (; y = 0.1)
        plan = binding isa ReactiveKernelsPPL.StructuralPlan ? binding :
            bind_data(binding)
        built = build_kernel(plan)
        u = zeros(built.layout.total)
        for name in (:direct, :cross2)
            q = prepare_query(built, plan, (name,); exemplars = (u,))
            # The second column stays outside the structural reads.
            @test RK.partition_footprint(q, u).unconstrained ==
                (name === :direct ? [1, 2] : [1, 2, 3]) ∪ (4:(3 + n))
            k = prepare_nonallocating(q, u)
            ad = RK.prepare_ad_pullback(k, AutoEnzyme(; mode = Enzyme.Reverse),
                ones(n), u; active = :unconstrained)
            check_column(k, ad, n, name === :cross2)
        end
    end
end

end
