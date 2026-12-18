module ADGuardedReadPullbackTests
# The pullback of a scalar WANT whose value a helper reads from a computed
# array behind a branch, `id > 0 ? p[id] : fallback`, and that is then used in
# a matrix-vector product. DifferentiationInterface evaluates a pullback in
# Enzyme's split mode. On Julia 1.10, Enzyme dogfood with libEnzyme `d106f97c`
# to `d4ea6e59` returned 0.0 there for the picked entry, with no error, while
# `prepare_ad` was right (snag `scalar-pullback-5e4ac6e0`; Enzyme snag
# `guarded-read-spl-d4824409`, repaired from dogfood `7153b0a7`, libEnzyme
# `9e85705d`). The read sits in a helper, as in the reported model: the same
# read written in the kernel body was right on libEnzyme `d106f97c`. References
# are closed forms.
using ReactiveKernels, DifferentiationInterface, Test
import Enzyme
const REV = AutoEnzyme(; mode = Enzyme.Reverse)

pick(params, id, fallback) = id > 0 ? params[id] : fallback

@kernel guarded_read_matvec(u::Vector{Float64}, id::Int, P::Matrix{Float64},
                            w::Vector{Float64}) = begin
    p::Vector{Float64} = exp.(u)
    a::Float64 = pick(p, id, 0.0)
    v::Vector{Float64} = P * (a .* w)
    y::Float64 = v[1]
    return y
end

const u0 = [-2.5, 0.2, 0.3]
const P0 = [sin(0.3i * j) for i in 1:4, j in 1:2]
const w0 = [0.3, 0.7]

closed_value(u, id) = id > 0 ? exp(u[id]) * sum(P0[1, :] .* w0) : 0.0
function closed_gradient(u, id)
    g = zero(u)
    id > 0 && (g[id] = exp(u[id]) * sum(P0[1, :] .* w0))
    g
end

@testset "a guarded read of a computed array keeps its scalar pullback" begin
    gradient = prepare_ad(guarded_read_matvec, REV, u0, 1, P0, w0;
                          active = :u, want = :y)
    pullback = prepare_ad_pullback(guarded_read_matvec, REV, 1.0, u0, 1, P0, w0;
                                   active = :u, want = :y)
    for id in (1, 2, 3, 0), u in (u0, reverse(u0))
        reference = closed_gradient(u, id)
        value, g = ad_value_and_gradient(gradient, u, id, P0, w0)
        @test value ≈ closed_value(u, id)
        @test g ≈ reference
        value, cotangent = ad_value_and_pullback(pullback, 1.0, u, id, P0, w0)
        @test value ≈ closed_value(u, id)
        @test cotangent ≈ reference
        @test cotangent ≈ g
        @test ad_pullback(pullback, 2.5, u, id, P0, w0) ≈ 2.5 .* reference
    end
end

end
