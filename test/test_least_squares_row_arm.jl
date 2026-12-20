# The plate in the row arm of a bound least-squares region (`_ls_arm_block`)
# keeps its program's call in a prepared kernel's native body, even as the
# body's only plate, so Enzyme called on the kernel differentiates a refused
# fit's rows apart from the statistics arm (todo 1hg7pjd). Fits that binding
# refuses (equal columns) and fits it takes are checked against the program
# without bound statistics and against native Julia rows: values, gradients
# under Enzyme Reverse on the kernel, and gradients of the kernel's AD
# preparation. Toy data only.
module LeastSquaresRowArmTests
using ReactiveKernels, DifferentiationInterface, Random, Test
import Enzyme
using Enzyme: Const, Active, Duplicated
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
include("type_stability_audit.jl")
using .TypeStabilityAudit: findings
const RK = ReactiveKernels
const RNG = Xoshiro(20261220)

@kernel la_grouped(g::AbstractVector{Int}, u::AbstractVector{Float64},
                   f::AbstractVector{Float64}, y::AbstractVector{Float64},
                   a::AbstractVector{Float64}, b::Float64, c::Float64, s::Float64) = begin
    mu = a[g] .+ b .* u .+ c .* f
    lp = plate(y, mu) do yi, mi
        s > 0 ? normal(1.0 * mi, 1.0 * s).logpdf(1.0 * yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

@kernel la_dense(X::AbstractMatrix{Float64}, y::AbstractVector{Float64},
                 a::AbstractVector{Float64}, s::Float64) = begin
    mu = X * a
    lp = plate(y, mu) do yi, mi
        s > 0 ? normal(1.0 * mi, 1.0 * s).logpdf(1.0 * yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end

# The same rows in native Julia: a row with `s ≤ 0` is `-Inf`, and no rows sum
# to zero.
native_rows(mu, y, s) = sum((s > 0 ? -abs2((yi - mi) / s) / 2 - log(s) - log(2π) / 2 : -Inf)
                            for (yi, mi) in zip(y, mu); init = 0.0)
native_grouped(g, u, f, y, a, b, c, s) = native_rows(a[g] .+ b .* u .+ c .* f, y, s)
native_dense(X, y, a, s) = native_rows(X * a, y, s)

# Value and gradient in the live arguments, `data` constant, Enzyme Reverse.
function value_gradient(k, data, live)
    shadows = map(a -> a isa AbstractArray ? zero(a) : nothing, live)
    annotated = map((a, d) -> d === nothing ? Active(a) : Duplicated(copy(a), d), live, shadows)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Const(k), Active,
                             map(Const, data)..., annotated...)
    (result[2], map((d, r) -> d === nothing ? r : d, shadows, result[1][length(data)+1:end]))
end
value_gradient(k::RK.PreparedKernel, live) = value_gradient(k, (), live)
agree(a, b; rtol) = all(isapprox.(a, b; rtol, atol = rtol * maximum(abs, b; init = 0.0)))
fits(k) = [v for v in k.constants if hasproperty(v, :usable)]
# The plate programs a native body calls, not the programs inside them.
programs(x) = x isa RK._PlateProgram ? RK._PlateProgram[x] :
    x isa Expr ? reduce(vcat, map(programs, x.args); init = RK._PlateProgram[]) :
    RK._PlateProgram[]
shape(k) = replace(string(code_expr(k)), r"#\d+" => "#")

# Rows over groups of uneven sizes, two index values without rows.
function grouped_data(n, G; refused)
    g = rand(RNG, 1:G-2, n)
    f = randn(RNG, n)
    u = refused ? copy(f) : randn(RNG, n)
    (; g, u, f, y = 0.3 .+ 0.5 .* f .+ randn(RNG, n))
end
function dense_data(n; refused)
    x = randn(RNG, n)
    (; X = [x (refused ? x : randn(RNG, n))], y = 0.2 .+ x .+ randn(RNG, n))
end

const G = 12
const CASES = (
    (; label = "grouped", kernel = la_grouped, native = native_grouped,
       data = grouped_data, live = () -> (randn(RNG, G), 0.4, -0.3)),
    (; label = "dense", kernel = la_dense, native = native_dense,
       data = (n, G; refused) -> dense_data(n; refused), live = () -> (randn(RNG, 2),)),
)

@testset "a least-squares row arm keeps its plate a call" begin
    @testset "$(case.label), $(refused ? "refused" : "taken")" for case in CASES,
            refused in (true, false)
        kernels = Any[]
        for n in (37, 919)
            data = case.data(n, G; refused)
            k = prepare(case.kernel; bound = data)
            literal = prepare(case.kernel; bound = data, bound_statistics = false)
            push!(kernels, k)
            @test !isempty(fits(k)) && all(s -> s.usable == !refused, fits(k))
            # The row arm's plate is a call; the lone plate of the program
            # without bound statistics is inlined, as any lone plate is.
            @test any(p -> !p.always_inline, programs(k.ast))
            @test !isempty(programs(literal.ast)) &&
                  all(p -> p.always_inline, programs(literal.ast))
            live = case.live()
            @test isempty(findings(k, map(typeof, (live..., 0.7))))
            for s in (0.7, 3.0)
                args = (live..., s)
                v, grad = value_gradient(k, args)
                vl, gl = value_gradient(literal, args)
                vn, gn = value_gradient(case.native, values(data), args)
                @test v ≈ vl rtol = 1e-12
                @test v ≈ vn rtol = 1e-10
                for (x, xl, xn) in zip(grad, gl, gn)
                    @test agree(x, xl; rtol = 1e-10)
                    @test agree(x, xn; rtol = 1e-8)
                end
                ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...; active = :a)
                ga = zero(first(live))
                va, _ = ad_value_and_gradient!(ad, ga, args...)
                @test va ≈ vl rtol = 1e-12
                @test agree(ga, first(gl); rtol = 1e-10)
                case.kernel === la_grouped && @test iszero(first(grad)[G-1:G])
            end
            # Every row takes the inactive branch.
            @test k(live..., -1.0) == literal(live..., -1.0) == -Inf
        end
        # One program for every data length: the arms do not grow with the rows.
        @test allequal(typeof.(kernels))
        @test allequal(shape.(kernels))
    end
    @testset "$(case.label), no rows" for case in CASES
        data = case.data(0, G; refused = true)
        k = prepare(case.kernel; bound = data)
        literal = prepare(case.kernel; bound = data, bound_statistics = false)
        live = case.live()
        @test k(live..., 0.7) == literal(live..., 0.7) == 0
        v, grad = value_gradient(k, (live..., 0.7))
        @test v == 0 && all(iszero, grad)
    end
end

end
