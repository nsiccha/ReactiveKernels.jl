module DeclaredPlateCloneADTests
using ReactiveKernels, DifferentiationInterface, Test
import Enzyme

@kernel guarded_loss(xs::Vector{Float64}, active::Vector{Bool}) = begin
    terms = plate(xs, active) do x, selected
        y::Float64 = selected ? sqrt(x) : 0.0
        y * y
    end
    loss = sum(terms)
    return loss
end

function native_loss(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? sqrt(xs[i]) : 0.0
        total += y * y
    end
    total
end

nodes(ex::Expr) = 1 + sum(nodes, ex.args; init = 0)
nodes(ex) = 1
arguments(n, guarded) = (Float64[guarded && iseven(i) ? -1 : i + 1 for i in 1:n],
                         Bool[!guarded || isodd(i) for i in 1:n])

@testset "ordinary reverse preserves declared cell conversion and inactive arms" begin
    args = arguments(3, true)
    kernel = prepare(guarded_loss; exemplars = args)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    ad = prepare_ad(kernel, backend, args...; active = :xs)
    for n in (0, 3, 17, 129), guarded in (false, true)
        xs, active = arguments(n, guarded)
        original = copy(xs)
        expected_gradient = zero(xs)
        Enzyme.autodiff(Enzyme.Reverse, native_loss, Enzyme.Active,
                       Enzyme.Duplicated(xs, expected_gradient), Enzyme.Const(active))
        value, gradient = ad_value_and_gradient(ad, xs, active)
        @test value ≈ native_loss(xs, active) rtol = 1e-12
        @test gradient ≈ expected_gradient rtol = 1e-12
        @test xs == original
    end
    larger = prepare(guarded_loss; exemplars = arguments(129, true))
    @test nodes(code_expr(kernel)) == nodes(code_expr(larger))
end
end
