# Shared factors and terms leave a summed plate's sum (`src/summed_plate_factors.jl`,
# snag `normal-plate-kee-8322185b`). A Normal observation plate with one scale
# sums `(x - location)^2` per cell and takes `-0.5 / scale^2` and the additive
# `-log(scale) - 0.5 * log(2pi)` once per call; the plate's own loop still runs
# whenever a shared guard holds (`scale == 0`) or the factored total would lose
# what the cells keep. The reference for every value and derivative below is
# the literal program (`simplify = false`), which keeps the plate's own loop.
module SummedPlateFactorsTest

using ReactiveKernels, Enzyme, DifferentiationInterface, Test
using InteractiveUtils: InteractiveUtils
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    normal, laplace, cauchy, logistic, student_t, lognormal, uniform, _scaled_residual, _reciprocal_scale
include("type_stability_audit.jl")
using .TypeStabilityAudit: findings, ad_call_findings

const RK = ReactiveKernels

@kernel shared_normal(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel scalar_location_normal(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        normal(mu, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel shared_laplace(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        laplace(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel shared_cauchy(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        cauchy(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel shared_logistic(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        logistic(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel shared_student(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        student_t(4.0, mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# The Student-t law guards its parameters: a cell is `-Inf` unless `nu > 0`
# and the scale is positive. Given its log scale, it also selects between two
# formulas by whether the reciprocal scale is representable.
@kernel logscale_student(y::Vector{Float64}, mu::Vector{Float64}, t::Float64) = begin
    lp = plate(y, mu) do yi, mi
        student_t(nu = 4.0, location = mi, log_scale = t).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel student_by_nu(y::Vector{Float64}, mu::Vector{Float64}, nu::Float64) = begin
    lp = plate(y, mu) do yi, mi
        student_t(nu = nu, location = mi, log_scale = 0.3).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# An authored cell: the same algebra without a law.
@kernel authored_normal(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
# Cells whose value has two parts with different factors: the squared
# residual's, which reads the scale, and a part the scale does not multiply
# (a LogNormal cell's Jacobian, an authored linear part).
@kernel shared_lognormal(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        lognormal(location = mi, scale = sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# A law's density in the arm of a guard on its log scale, as RKPPL writes an
# observation: its support check reads the observation alone, and binding
# decides it (todo 1buj803).
@kernel guarded_lognormal(y::Vector{Float64}, mu::Vector{Float64}, log_sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        log_sigma > -Inf ? lognormal(location = mi, log_scale = log_sigma).logkernel(yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end
# A support check that reads the law's parameters as well as the observation.
@kernel guarded_uniform(y::Vector{Float64}, lower::Float64, upper::Float64) = begin
    lp = plate(y) do yi
        lower > -Inf ? uniform(lower, upper).logpdf(yi) : -Inf
    end
    total::Float64 = sum(lp)
    return total
end
@kernel authored_two_parts(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma) - 0.25 * yi
    end
    total::Float64 = sum(lp)
    return total
end
# A cell's own condition that selects a shared value (todo 16pdtt1): off its
# support the cell is -Inf, its density computed at a placeholder there, as
# the LogNormal law selects. In `arm_log` the arm itself takes the logarithm,
# which a cell off the support never evaluates.
@kernel authored_support(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        log_y = yi <= 0 ? 0.0 : log(yi)
        density = -0.5 * ((log_y - mi) / sigma)^2 - log(sigma) - log_y
        yi <= 0 ? -Inf : density
    end
    total::Float64 = sum(lp)
    return total
end
@kernel support_of_logs(y::Vector{Float64}, log_y::Vector{Float64}, mu::Vector{Float64},
                        sigma::Float64) = begin
    lp = plate(y, log_y, mu) do yi, li, mi
        density = -0.5 * ((li - mi) / sigma)^2 - log(sigma) - li
        yi <= 0 ? -Inf : density
    end
    total::Float64 = sum(lp)
    return total
end
@kernel arm_log(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        yi <= 0 ? -Inf : -0.5 * ((log(yi) - mi) / sigma)^2 - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
# One guard on a shared scale, written four ways: as a statement of its own,
# inside the density, with `||`, and as an eager selection.
@kernel statement_guard(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        scale = sigma == 0 && yi == mu ? 1.0 : sigma
        -0.5 * ((yi - mu) / scale)^2 - log(scale)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel inline_guard(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        -0.5 * ((yi - mu) / (sigma == 0 && yi == mu ? 1.0 : sigma))^2 -
            log(sigma == 0 && yi == mu ? 1.0 : sigma)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel or_guard(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        scale = sigma == 0 || yi == mu ? 1.0 : sigma
        -0.5 * ((yi - mu) / scale)^2 - log(scale)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel eager_guard(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        scale = ifelse(sigma == 0, ifelse(yi == mu, 1.0, sigma), sigma)
        -0.5 * ((yi - mu) / scale)^2 - log(scale)
    end
    total::Float64 = sum(lp)
    return total
end
# The operand `ifelse` does not use throws for a negative cell in every call.
@kernel eager_unused(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        scale = ifelse(sigma == 0, sqrt(yi), sigma)
        mu * yi / scale
    end
    total::Float64 = sum(lp)
    return total
end
# The lazy right side throws for a negative cell, and only at a zero scale.
@kernel lazy_unreached(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        scale = sigma == 0 && sqrt(yi) > mu ? mu : sigma
        mu * yi / scale
    end
    total::Float64 = sum(lp)
    return total
end
# A shared condition only some cells reach: it throws for a negative scale.
@kernel reached_condition(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        0.0 + (yi > mu && (sqrt(sigma) > 1.0 && yi < 3.0) ? yi * sigma : yi)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel reached_arm(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        0.0 + (yi > mu ? ifelse(sqrt(sigma) > 1.0, yi * sigma, 2.0) : yi)
    end
    total::Float64 = sum(lp)
    return total
end
# The square of a scaled residual in multiple spellings.
@kernel squared_abs2(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        -0.5 * abs2((yi - mi) / sigma) - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel squared_product(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        z = (yi - mi) / sigma
        -0.5 * (z * z) - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel squared_product_nary(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        z = (yi - mi) / sigma
        -0.5 * z * z - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel squared_product_left(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        z = (yi - mi) / sigma
        (-0.5 * z) * z - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel squared_neg_product(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        z = (yi - mi) / sigma
        -z * z / 2 - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel squared_inline(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        -0.5 * (((yi - mi) / sigma) * ((yi - mi) / sigma)) - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel quotient_abs2(y::Vector{Float64}, scale::Float64) = begin
    lp = plate(y) do yi
        abs2(yi / scale)
    end
    total::Float64 = sum(lp)
    return total
end
@kernel quotient_product(y::Vector{Float64}, scale::Float64) = begin
    lp = plate(y) do yi
        z = yi / scale
        z * z
    end
    total::Float64 = sum(lp)
    return total
end
# Two different scales on the same residual: must not combine into one factor
# because extreme opposite scales can cancel overflow/underflow.
@kernel squared_two_scales(y::Vector{Float64}, mu::Vector{Float64}, s1::Float64, s2::Float64) = begin
    lp = plate(y, mu) do yi, mi
        ((yi - mi) / s1) * ((yi - mi) / s2) - log(s1)
    end
    total::Float64 = sum(lp)
    return total
end
# Literal-weighted product without a runtime scale: `-0.5 * d * d` stays
# finite at `1.5e154` and must not be reordered to `-0.5 * d^2`.
@kernel unscaled_weighted_product(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        d = yi - mi
        -0.5 * d * d - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
# Two different cell values multiplied.
@kernel cross_product(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        ((yi - mi) / sigma) * ((yi + mi) / sigma) - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
# A live scalar location: the residual has a shared part, and the division
# stays in the cell for every spelling of the square.
@kernel live_location_abs2(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    lp = plate(y) do yi
        -0.5 * abs2((yi - mu) / sigma) - log(sigma)
    end
    total::Float64 = sum(lp)
    return total
end
# Nothing to take out: a literal factor of the cell's own square, and a scale
# that is the cell's own.
@kernel literal_factor(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    lp = plate(y, mu) do yi, mi
        -0.5 * (yi - mi)^2
    end
    total::Float64 = sum(lp) / sigma
    return total
end
@kernel cell_scale(y::Vector{Float64}, mu::Vector{Float64}, sigma::Vector{Float64}) = begin
    lp = plate(y, mu, sigma) do yi, mi, si
        normal(mi, si).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end
# A location gathered through a sorted index: index runs group the factored
# cells as they group the plate's own.
@kernel gathered_normal(q::Vector{Float64}, idx::Vector{Int}, y::Vector{Float64}, sigma::Float64) = begin
    location = ReactiveKernels._readonly_gather(q, idx)
    lp = plate(y, location) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total::Float64 = sum(lp)
    return total
end

_code(k) = string(code_expr(k))
_factored(k) = occursin("#factored", _code(k))
function _entry_llvm(k, args...)
    k(args...)
    sprint(io -> InteractiveUtils.code_llvm(io, ReactiveKernels.RuntimeGeneratedFunctions.generated_callfunc,
        Tuple{typeof(k.f.native),typeof(k.constants),typeof(k.callables),map(typeof, args)...}; debuginfo = :none))
end
function _loops(ex)
    ex isa Expr || return 0
    (ex.head === :while) + sum(_loops, ex.args; init = 0)
end
# The ordinary reverse gradient in `mu` and `sigma`.
function _gradient(k, y, mu, sigma)
    dmu = zero(mu)
    dsigma = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(y),
        Enzyme.Duplicated(copy(mu), dmu), Enzyme.Active(sigma))[1][3]
    (dmu, dsigma)
end
_agrees(a, b; rtol, atol = 0.0) = isequal(a, b) || isapprox(a, b; rtol, atol)
# The logistic law's cells take the vector softplus once the shared scale's
# terms have left them (`_vectorize_cell`, `src/vector_cells.jl`). Its partial
# is the owned rule's, which can differ in its last place from the one
# ordinary reverse derives for `LogExpFunctions.log1pexp` in the literal
# program. The law's location derivative is `(1 - 2p) / sigma` for that
# partial `p <= 1/2`, so a last-place difference in `p` moves it by at most
# `2 * eps() / sigma`. Where the law's own subtraction cancels (a large scale,
# so a small `|z|`), that is more than `rtol` of the entry: at `sigma = 3e5`
# both gradients are 1.4e-10 and 1.7e-10 from the exact `tanh(z / 2) / sigma`.
_partial_rounding(kernel, sigma) =
    kernel === shared_logistic && isfinite(sigma) && sigma > 0 ? 4 * eps() / sigma : 0.0

const Y = [0.3, -0.2, 1.1, 2.5, -1.0, 0.7, 0.0]
const MU = [0.1, 0.0, 0.9, 2.0, -0.5, 0.7, -0.3]

@testset "location-scale laws with a shared scale" begin
    for kernel in (shared_normal, shared_laplace, shared_cauchy, shared_logistic,
                   shared_student, authored_normal)
        k = prepare(kernel)
        literal = prepare(kernel; simplify = false)
        @test _factored(k)
        @test !_factored(literal)
        for sigma in (0.7, 2.0, 1e-3, 3e5)
            @test k(Y, MU, sigma) ≈ literal(Y, MU, sigma) rtol = 1e-14
            g, gl = _gradient(k, Y, MU, sigma), _gradient(literal, Y, MU, sigma)
            @test g[1] ≈ gl[1] rtol = 1e-13 atol = _partial_rounding(kernel, sigma)
            @test g[2] ≈ gl[2] rtol = 1e-13
        end
        # Extreme scales and data: the plate's own loop decides each of these,
        # and every finite value and derivative is the literal one.
        for (y, mu, sigma) in ((Y, MU, 0.0), (Y, MU, Inf), (Y, MU, 1e-160), (Y, MU, 1e160),
                               ([1.0, 1.0], [1.0, 1.0], 0.0), ([NaN, 1.0], [0.0, 0.0], 0.7),
                               ([Inf, 1.0], [0.0, 0.0], 0.7), ([1e160, 1.0], [0.0, 0.0], 1e10))
            v, vl = k(y, mu, sigma), literal(y, mu, sigma)
            @test _agrees(v, vl; rtol = 1e-14)
            if isfinite(vl)
                g, gl = _gradient(k, y, mu, sigma), _gradient(literal, y, mu, sigma)
                @test all(_agrees.(g[1], gl[1]; rtol = 1e-13, atol = _partial_rounding(kernel, sigma)))
                @test _agrees(g[2], gl[2]; rtol = 1e-13)
            end
        end
        @test k(Float64[], Float64[], 0.7) == literal(Float64[], Float64[], 0.7) == 0.0
    end
    # The Normal plate's cells read only their residual: its square is all a
    # cell adds, and the scale enters once.
    code = _code(prepare(shared_normal))
    @test occursin(r"factored_term\" = \(var\"[^\"]*factored_read_1\" - var\"[^\"]*factored_read_2\"\) \^ 2", code)
end

@testset "a law's guard on its parameters is decided once per call" begin
    # Each cell sums only the Student-t law's `log1p` term. The guard, the
    # representable selection, the normalizer and the log scale leave the
    # sum, whether the law is given its scale, its log scale or a shared
    # degrees of freedom (todo 1dfayud).
    for (kernel, values) in ((shared_student, (0.7, 2.0, 0.0, -1.0)),
                             (logscale_student, (-3.0, 0.2, 5.0, 800.0, -800.0, -Inf)),
                             (student_by_nu, (4.0, 0.5, Inf, 0.0, -1.0)))
        k, literal = prepare(kernel), prepare(kernel; simplify = false)
        @test occursin(r"#factored_term\" = [^\n]*_student_log1p", _code(k))
        # Off the law's domain every cell is `-Inf` with no slope, and where the
        # reciprocal scale is not representable the cells use the other
        # formula: the plate's own loop runs, and each value and derivative is
        # the literal program's.
        for s in values
            @test _agrees(k(Y, MU, s), literal(Y, MU, s); rtol = 1e-14)
            g, gl = _gradient(k, Y, MU, s), _gradient(literal, Y, MU, s)
            @test all(_agrees.(g[1], gl[1]; rtol = 1e-13))
            @test _agrees(g[2], gl[2]; rtol = 1e-13)
        end
        @test k(Float64[], Float64[], first(values)) ==
              literal(Float64[], Float64[], first(values)) == 0.0
    end
end

@testset "a factor folded into the cell is used only while it is a normal number" begin
    for (kernel, y, located) in ((shared_lognormal, exp.(Y), exp.([1.0, 1.0])),
                                 (authored_two_parts, Y, [1.0, 1.0]))
        k = prepare(kernel)
        literal = prepare(kernel; simplify = false)
        @test _factored(k)
        # Two parts with different factors: the scale's factor is computed
        # once, by name, and the cell multiplies by it.
        @test occursin("#factored_factor_1\" = ", _code(k))
        for sigma in (0.7, 2.0, 1e-3, 3e5)
            @test k(y, MU, sigma) ≈ literal(y, MU, sigma) rtol = 1e-14
            g, gl = _gradient(k, y, MU, sigma), _gradient(literal, y, MU, sigma)
            @test g[1] ≈ gl[1] rtol = 1e-13
            @test g[2] ≈ gl[2] rtol = 1e-13
        end
        # A scale whose squared reciprocal overflows or underflows, off and on
        # the location: an infinite factor times a zero residual was NaN where
        # every cell's own value is finite. The plate's own loop decides these.
        for sigma in (1e-160, 1e-200, 1e-304, 1e160, 1e200, 0.0, Inf),
                (obs, mu) in ((y, MU), (located, [1.0, 1.0]))
            v, vl = k(obs, mu, sigma), literal(obs, mu, sigma)
            @test _agrees(v, vl; rtol = 1e-14)
            if isfinite(vl)
                g, gl = _gradient(k, obs, mu, sigma), _gradient(literal, obs, mu, sigma)
                @test all(_agrees.(g[1], gl[1]; rtol = 1e-13))
                @test _agrees(g[2], gl[2]; rtol = 1e-13)
            end
        end
        @test k(Float64[], Float64[], 0.7) == literal(Float64[], Float64[], 0.7) == 0.0
    end
    # The limit of a folded factor: it is a normal number, and the part it
    # multiplies overflows where the cell's own quotient does not. Nothing
    # checks the sum of such a cell after the loop.
    k, literal = prepare(authored_two_parts), prepare(authored_two_parts; simplify = false)
    y, mu, sigma = [1e160, 1.0], [0.0, 0.0], 1e10
    @test isfinite(literal(y, mu, sigma))
    @test_broken _agrees(k(y, mu, sigma), literal(y, mu, sigma); rtol = 1e-14)
end

# The ordinary reverse gradient in a scalar `mu` and `sigma`.
_scalar_gradient(k, y, mu, sigma) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k),
    Enzyme.Active, Enzyme.Const(y), Enzyme.Active(mu), Enzyme.Active(sigma))[1][2:3]

@testset "a cell that selects a shared value by its own condition keeps the factored loop" begin
    # The factored cell reads the density a cell selects on the support, and
    # each cell checks its own condition: the plate's own loop runs when one
    # cell is off the support. LogNormal's scale enters once again, its factor
    # computed once by name (todo 16pdtt1).
    for kernel in (shared_lognormal, authored_support)
        k = prepare(kernel)
        literal = prepare(kernel; simplify = false)
        code = _code(k)
        @test occursin("#factored_held\" = ", code)
        @test occursin("#factored_factor_1\" = ", code)
        y = exp.(Y)
        # On the support, at the location, one cell at zero, one negative, all negative.
        for obs in (y, exp.(MU), [y[1:end-1]; 0.0], [-1.0; y[2:end]], -y)
            for sigma in (0.7, 2.0, 1e-3)
                v, vl = k(obs, MU, sigma), literal(obs, MU, sigma)
                @test _agrees(v, vl; rtol = 1e-14)
                g, gl = _gradient(k, obs, MU, sigma), _gradient(literal, obs, MU, sigma)
                @test all(_agrees.(g[1], gl[1]; rtol = 1e-13))
                @test _agrees(g[2], gl[2]; rtol = 1e-13)
            end
        end
        @test k(Float64[], Float64[], 0.7) == literal(Float64[], Float64[], 0.7) == 0.0
    end
    # Beside logarithms computed ahead of the loop, the factored loop computes
    # several cells at once, their flags included. A `Bool` flag beside the sum
    # kept it scalar, about four times slower (todo 0048fw7).
    k, literal = prepare(support_of_logs), prepare(support_of_logs; simplify = false)
    @test occursin("#factored_held\" = ", _code(k))
    y = exp.(Y)
    for obs in (y, [y[1:end-1]; 0.0], -y), sigma in (0.7, 1e-3)
        @test _agrees(k(obs, Y, MU, sigma), literal(obs, Y, MU, sigma); rtol = 1e-14)
    end
    llvm = _entry_llvm(k, y, Y, MU, 0.7)
    if Base.JLOptions().check_bounds != 1 && Base.JLOptions().code_coverage == 0 &&
            Sys.ARCH in (:x86_64, :aarch64)
        @test occursin(r"= or <\d+ x i\d+>", llvm)
    else
        @test_skip occursin(r"= or <\d+ x i\d+>", llvm)
    end
    # A value the arm computes itself stays in the arm: no cell off the
    # support takes its logarithm.
    k, literal = prepare(arm_log), prepare(arm_log; simplify = false)
    @test !occursin("#factored_held", _code(k))
    for obs in (exp.(Y), [-1.0; exp.(Y[2:end])])
        @test _agrees(k(obs, MU, 0.7), literal(obs, MU, 0.7); rtol = 1e-14)
    end
end

@testset "a support check on bound data is decided at binding" begin
    # Binding records whether any observed cell is off the support, a flag
    # every cell shares, and the arm's check reads it first
    # (`_partial_held_branch`): the factored loop decides the flag once per
    # call, so it reads no observation for the check. One cell off the support
    # makes the density -Inf; its other cells still give the slope.
    flagged(code) = occursin(r"#held#op\d+", code)
    _slopes(k, mu, log_sigma) = begin
        dmu = zero(mu)
        dls = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                              Enzyme.Duplicated(copy(mu), dmu), Enzyme.Active(log_sigma))[1][2]
        (dmu, dls)
    end
    literal = prepare(guarded_lognormal; simplify = false)
    y = exp.(Y)
    for obs in (y, [y[1:end-1]; 0.0], [-1.0; y[2:end]])
        k = prepare(guarded_lognormal; bound = (; y = obs))
        code = _code(k)
        @test flagged(code)
        @test occursin("#factored_partial", code)
        @test !occursin("#factored_held\" | ", code)
        for log_sigma in (log(0.7), log(2.0), log(1e-3), -Inf)
            v, vl = k(MU, log_sigma), literal(obs, MU, log_sigma)
            @test _agrees(v, vl; rtol = 1e-14)
            all(>(0), obs) || isfinite(log_sigma) && @test v == -Inf
            isfinite(log_sigma) || continue
            g = _slopes(k, MU, log_sigma)
            gl = _slopes((mu, ls) -> literal(obs, mu, ls), MU, log_sigma)
            @test all(_agrees.(g[1], gl[1]; rtol = 1e-13))
            @test _agrees(g[2], gl[2]; rtol = 1e-13)
        end
    end
    # One flag, whatever the number of cells.
    longer = prepare(guarded_lognormal; bound = (; y = repeat(y, 10)))
    @test _loops(longer.ast) == _loops(prepare(guarded_lognormal; bound = (; y)).ast)
    @test longer(repeat(MU, 10), log(0.7)) ≈ literal(repeat(y, 10), repeat(MU, 10), log(0.7)) rtol = 1e-13
    empty = prepare(guarded_lognormal; bound = (; y = Float64[]))
    @test empty(Float64[], log(0.7)) == 0.0
    # A check that reads a parameter as well keeps its check in every cell.
    k = prepare(guarded_uniform; bound = (; y = Y))
    literal = prepare(guarded_uniform; simplify = false)
    @test !flagged(_code(k))
    for (lower, upper) in ((-2.0, 3.0), (0.5, 3.0), (-Inf, 1.0), (1.0, 0.0))
        @test _agrees(k(lower, upper), literal(Y, lower, upper); rtol = 1e-14)
    end
end

@testset "a shared guard is decided once wherever it is written" begin
    for kernel in (statement_guard, inline_guard, or_guard, eager_guard)
        k = prepare(kernel)
        literal = prepare(kernel; simplify = false)
        @test _factored(k)
        @test !_factored(literal)
        @test _loops(k.ast) == 2 * _loops(literal.ast)
        for (y, mu, sigma) in ((Y, 0.2, 0.7), (Y, 0.2, 2.0), (Y, 0.3, 0.0), (Y, 5.0, 0.0),
                               ([0.3, 0.3], 0.3, 0.0), ([0.3], 0.3, 0.7), (Y, 0.2, Inf),
                               (Y, 0.2, 1e-200), ([1e200, 0.0], 0.2, 0.7), (Y, 0.2, NaN))
            v, vl = k(y, mu, sigma), literal(y, mu, sigma)
            @test _agrees(v, vl; rtol = 1e-14)
            if isfinite(vl)
                g, gl = _scalar_gradient(k, y, mu, sigma), _scalar_gradient(literal, y, mu, sigma)
                @test _agrees(g[1], gl[1]; rtol = 1e-13)
                @test _agrees(g[2], gl[2]; rtol = 1e-13)
            end
        end
        for sigma in (0.7, 0.0, -0.7)
            @test k(Float64[], 0.2, sigma) == literal(Float64[], 0.2, sigma) == 0.0
        end
        # A negative scale reaches the logarithm in the first cell of both.
        @test_throws DomainError k(Y, 0.2, -0.7)
        @test_throws DomainError literal(Y, 0.2, -0.7)
    end
    # The statement and the inline spelling are one factored cell: the square
    # of the scaled residual, with the logarithm taken once.
    for kernel in (statement_guard, eager_guard, inline_guard)
        code = _code(prepare(kernel))
        @test occursin(r"factored_count\" \* -\(", code)
        @test count("factored_term\" = ", code) == 1
    end
    # The plate's own loop still calls the branch's parts.
    @test occursin(":condition", _code(prepare(statement_guard)))
end

@testset "the scale leaves a square however it is written" begin
    moved(k) = occursin("#factored_factor", _code(k))
    power = prepare(authored_normal)
    @test moved(power)
    for kernel in (quotient_abs2, quotient_product)
        k = prepare(kernel)
        @test _factored(k)
        @test moved(k)
        @test occursin("_plate_square_sum_usable", _code(k))
        for (x, scale) in ((1e-170, 1e-150), (1e-160, 1e-150), (1e-150, 1e-150),
                           (1e160, 1e10), (2.0, 1.3))
            y = [x]
            z = x / scale
            @test k(y, scale) ≈ z * z
            dy = zero(y)
            ds = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                Enzyme.Duplicated(y, dy), Enzyme.Active(scale))[1][2]
            @test only(dy) ≈ 2 * z / scale
            # The registered Enzyme's rule for `a / b` multiplies before it divides, so its slope of `abs2(x / scale)` is `-Inf` for
            # the largest pair, also in plain Julia code.
            @test ds ≈ -2 * z^2 / scale || isequal(ds, Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const((v, s) -> abs2(v / s)),
                Enzyme.Active, Enzyme.Const(x), Enzyme.Active(scale))[1][2])
        end
    end
    for kernel in (squared_abs2, squared_product, squared_product_nary,
                   squared_product_left, squared_neg_product, squared_inline)
        k = prepare(kernel)
        literal = prepare(kernel; simplify = false)
        @test _factored(k)
        @test moved(k)
        @test occursin("_plate_square_sum_usable", _code(k))
        @test _loops(k.ast) == 2 * _loops(literal.ast)
        for sigma in (0.7, 2.0, 1e-3, 3e5)
            @test k(Y, MU, sigma) ≈ literal(Y, MU, sigma) rtol = 1e-14
            if kernel !== squared_neg_product
                @test k(Y, MU, sigma) == power(Y, MU, sigma)
            end
            g, gl = _gradient(k, Y, MU, sigma), _gradient(literal, Y, MU, sigma)
            @test g[1] ≈ gl[1] rtol = 1e-13
            @test g[2] ≈ gl[2] rtol = 1e-13
            if kernel !== squared_neg_product
                @test g == _gradient(power, Y, MU, sigma)
            end
        end
        # Extreme scales and data: the plate's own loop decides each of these.
        for (y, mu, sigma) in ((Y, MU, 0.0), (Y, MU, Inf), (Y, MU, 1e-160), (Y, MU, 1e160),
                               ([1.0, 1.0], [1.0, 1.0], 0.0), ([NaN, 1.0], [0.0, 0.0], 0.7),
                               ([Inf, 1.0], [0.0, 0.0], 0.7), ([1e160, 1.0], [0.0, 0.0], 1e10),
                               ([1e-170], [0.0], 1e-150))
            v, vl = k(y, mu, sigma), literal(y, mu, sigma)
            @test _agrees(v, vl; rtol = 1e-14)
            if isfinite(vl)
                g, gl = _gradient(k, y, mu, sigma), _gradient(literal, y, mu, sigma)
                @test all(_agrees.(g[1], gl[1]; rtol = 1e-13))
                @test _agrees(g[2], gl[2]; rtol = 1e-13)
            end
        end
        @test k(Float64[], Float64[], 0.7) == literal(Float64[], Float64[], 0.7) == 0.0
    end
    # Two independent scales must not be combined across the product; a
    # literal-weighted unscaled product keeps its evaluation order at 1.5e154.
    k, literal = prepare(squared_two_scales), prepare(squared_two_scales; simplify = false)
    @test !moved(k)
    @test k([1e150], [0.0], 1e200, 1e-200) == literal([1e150], [0.0], 1e200, 1e-200) == Inf
    k, literal = prepare(unscaled_weighted_product), prepare(unscaled_weighted_product; simplify = false)
    @test !moved(k)
    @test isfinite(k([1.5e154], [0.0], 1.0))
    @test k([1.5e154], [0.0], 1.0) == literal([1.5e154], [0.0], 1.0)
    # A product of two different cell values is not a square, and a residual
    # with a live scalar location keeps its division: nothing moves.
    k, literal = prepare(cross_product), prepare(cross_product; simplify = false)
    @test !moved(k)
    @test k(Y, MU, 0.7) ≈ literal(Y, MU, 0.7) rtol = 1e-14
    k, literal = prepare(live_location_abs2), prepare(live_location_abs2; simplify = false)
    @test _factored(k)
    @test !moved(k)
    @test k(Y, 0.2, 0.7) ≈ literal(Y, 0.2, 0.7) rtol = 1e-14
    g, gl = _scalar_gradient(k, Y, 0.2, 0.7), _scalar_gradient(literal, Y, 0.2, 0.7)
    @test g[1] ≈ gl[1] rtol = 1e-13
    @test g[2] ≈ gl[2] rtol = 1e-13
end

@testset "what a guard leaves unevaluated stays unevaluated" begin
    # `ifelse` evaluates the operand it does not select, so the factored cell
    # does too: a negative cell throws at every scale.
    k, literal = prepare(eager_unused), prepare(eager_unused; simplify = false)
    @test _factored(k)
    @test k([1.0, 4.0], 0.2, 0.7) ≈ literal([1.0, 4.0], 0.2, 0.7) rtol = 1e-14
    @test k([1.0, 4.0], 0.2, 0.0) ≈ literal([1.0, 4.0], 0.2, 0.0) rtol = 1e-14
    for sigma in (0.7, 0.0)
        @test_throws DomainError k([-1.0, 4.0], 0.2, sigma)
        @test_throws DomainError literal([-1.0, 4.0], 0.2, sigma)
    end
    @test k(Float64[], 0.2, 0.7) == 0.0
    # A lazy right side is not: a negative cell throws at a zero scale only.
    k, literal = prepare(lazy_unreached), prepare(lazy_unreached; simplify = false)
    @test _factored(k)
    @test k([-1.0, 4.0], 0.2, 0.7) ≈ literal([-1.0, 4.0], 0.2, 0.7) rtol = 1e-14
    @test_throws DomainError k([-1.0, 4.0], 0.2, 0.0)
    @test_throws DomainError literal([-1.0, 4.0], 0.2, 0.0)
    # A shared condition behind a cell's own condition is evaluated by the
    # cells that reach it, and by no call whose cells do not.
    for kernel in (reached_condition, reached_arm)
        k, literal = prepare(kernel), prepare(kernel; simplify = false)
        @test k([0.1, 0.5], 2.0, -1.0) == literal([0.1, 0.5], 2.0, -1.0) ≈ 0.6
        @test k(Float64[], 2.0, -1.0) == 0.0
        @test_throws DomainError k([0.1, 2.5], 2.0, -1.0)
        @test_throws DomainError literal([0.1, 2.5], 2.0, -1.0)
        for sigma in (0.5, 4.0)
            @test k([0.1, 2.5, 3.5], 2.0, sigma) ≈ literal([0.1, 2.5, 3.5], 2.0, sigma) rtol = 1e-14
            g = _scalar_gradient(k, [0.1, 2.5, 3.5], 2.0, sigma)
            gl = _scalar_gradient(literal, [0.1, 2.5, 3.5], 2.0, sigma)
            @test _agrees(g[2], gl[2]; rtol = 1e-13)
        end
    end
end

@testset "direct reads and broadcast extrusion preserve the reduction" begin
    k = prepare(scalar_location_normal)
    literal = prepare(scalar_location_normal; simplify = false)
    # Its literal -0.5 must stay inside the sum: unweighted squares can
    # overflow even when the authored weighted reduction is finite. Each cell's
    # term keeps the weight; only the shared normalizer and log scale leave.
    @test _factored(k)
    # Julia 1.14 prints the same call as `-(0.5)`.
    @test occursin(r"factored_term\" = (-0\.5|-\(0\.5\)) \* ", _code(k))
    wide = [1e154, 1e154]
    @test !isfinite(sum(abs2, wide))
    @test k(wide, 0.0, 1.0) == literal(wide, 0.0, 1.0)
    @test isfinite(k(wide, 0.0, 1.0))
    for y in (Y, Float64[])
        @test k(y, 0.2, 0.7) ≈ literal(y, 0.2, 0.7) rtol = 1e-14
        g = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
            Enzyme.Const(y), Enzyme.Active(0.2), Enzyme.Active(0.7))[1]
        gl = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(literal), Enzyme.Active,
            Enzyme.Const(y), Enzyme.Active(0.2), Enzyme.Active(0.7))[1]
        @test g[2] ≈ gl[2] rtol = 1e-13
        @test g[3] ≈ gl[3] rtol = 1e-13
    end
    k, literal = prepare(shared_normal), prepare(shared_normal; simplify = false)
    @test _loops(k.ast) == 2 * _loops(literal.ast)
    for mu in (MU, [0.2])
        @test k(Y, mu, 0.7) ≈ literal(Y, mu, 0.7) rtol = 1e-14
        g, gl = _gradient(k, Y, mu, 0.7), _gradient(literal, Y, mu, 0.7)
        @test g[1] ≈ gl[1] rtol = 1e-13
        @test g[2] ≈ gl[2] rtol = 1e-13
    end
end

@testset "nothing to take out keeps the plate's loop" begin
    for kernel in (literal_factor, cell_scale)
        k = prepare(kernel)
        @test !_factored(k)
    end
    y, mu, s = [0.3, -0.2, 1.1], [0.1, 0.0, 0.9], [0.5, 1.0, 2.0]
    @test prepare(cell_scale)(y, mu, s) ≈ prepare(cell_scale; simplify = false)(y, mu, s) rtol = 1e-14
end

# A fixed-point number is a whole number inside and its largest value is finite. That of a
# number with its slope is not.
struct Hundredths <: Real
    i::Int8
end
struct Sloped <: Real
    value::Float64
    slope::Float64
end
Sloped(x::Real) = Sloped(x, 0.0)
Base.Float64(x::Hundredths) = x.i / 100
Base.promote_rule(::Type{Hundredths}, ::Type{Float64}) = Float64
Base.promote_rule(::Type{Sloped}, ::Type{<:Union{Int,Float64}}) = Sloped
Base.:+(x::Hundredths, y::Hundredths) = Hundredths(x.i + y.i)
Base.:-(x::Hundredths, y::Hundredths) = Hundredths(x.i - y.i)
Base.:*(x::Hundredths, y::Hundredths) = Hundredths((Int(x.i) * y.i ÷ 100) % Int8)
Base.:+(x::Sloped, y::Sloped) = Sloped(x.value + y.value, x.slope + y.slope)
Base.:*(x::Sloped, y::Sloped) = Sloped(x.value * y.value, x.value * y.slope + x.slope * y.value)
Base.:<(x::Hundredths, y::Hundredths) = x.i < y.i
Base.:<(x::Sloped, y::Sloped) = x.value < y.value
Base.isfinite(::Hundredths) = true
Base.isfinite(x::Sloped) = isfinite(x.value)
for (T, largest) in ((Hundredths, :(typemax(Int8))), (Sloped, Inf))
    @eval Base.zero(::Type{$T}) = $T(0)
    @eval Base.typemax(::Type{$T}) = $T($largest)
end
const WHOLE_LARGE, WHOLE_BYTE = 4_000_000_000_000_000_000, 0x80
# Whole numbers wrap around: `0xff + 0x03` is `0x02`. What the cells share cannot leave a
# sum or product of them, and no such sum or product may be formed. A name, the cell's
# value over the entries `i` of `x` and `j` of `y`, with `s`, `a` and `b` shared.
const WHOLE_FORMS = (
    (:add, :(i + s)), (:sub, :(i - s)), (:sub_from, :(s - i)), (:mul, :(i * s)), (:scaled_add, :(a * (i + s))),
    (:scaled_line, :(a * (i * s + s))),
    (:scaled_sub, :(a * (i - s))), (:scaled_mul, :(0.5 * (i * s))), (:over_shared, :(i / s)), (:over_float, :(i / a)),
    (:float_add, :(a + i)), (:float_mul, :(a * i)), (:negated, :(a + -i)), (:negated_abs, :(a + abs(-i))),
    (:square, :(a - (0.5 * i)^2)), (:square_over, :(-0.5 * (i / a)^2 - a)),
    (:dotted_square, :(a - Base.literal_pow(^, 0.5 * i, Val(2)))), (:abs2_over, :(abs2(i / a))),
    (:product, :((a * i) * (a * i))), (:named, :(begin u = i + s; v = a * u; v - b end)),
    (:chosen, :(a * (i > 2 ? i + s : i))), (:literal, :(a + (0x80 * i) * 0x02)),
    # Operations that the pass would form: `a * (i + j)`, `i - j`, `i + j` and `-j`.
    (:common_factor, :(a * i + a * j)), (:around_shared, :((i + a) - j)), (:two_terms, :((a + i) + (b + j))),
    (:two_factors, :(b + (a * i - j))), (:pair, :(a * (i + j))),
    # Constants, which stand in the cell as they are, and a literal that `_spf_plate` multiplies by.
    (:large_constant, :(a * i + WHOLE_LARGE)), (:byte_constant, :(a * i - WHOLE_BYTE)),
    (:literal_factor, :(10 * (i - a))), (:byte_factor, :((i + a) * 0x02)),
    # The first step of three is one of whole numbers, the call is not.
    (:three_factors, :(0x02 * i * a)), (:three_factors_int, :(10 * i * a)), (:three_terms, :(i + 0x07 + a)),
    # A law's residual times the reciprocal of its shared log scale leaves on a path of its own.
    (:log_scaled, :(_scaled_residual(b * (i - s), a)^2 - a)))
# Of these the cell is left as written: an entry stands in a sum with a shared number.
const WHOLE_IN_A_SUM = (:add, :sub, :sub_from, :scaled_add, :scaled_sub, :float_add, :negated, :negated_abs, :named, :around_shared, :two_terms, :two_factors, :literal_factor, :byte_factor, :three_terms)
for (name, cell) in WHOLE_FORMS
    @eval $(Symbol(:cell_, name))(i, j, s, a, b) = $cell
end
# The form with the types of `x` and `s` stated: a plate whose types the kernel does not
# state keeps its loop in any case.
function whole_kernel(name, x, s)
    cell = last(WHOLE_FORMS[findfirst(form -> first(form) === name, WHOLE_FORMS)])
    full = gensym(name)
    @eval @kernel $full(x::$(typeof(x)), y::$(typeof(x)), s::$(typeof(s)), a::Float64, b::Float64) = begin
        rows = plate(x, y) do i, j
            $cell
        end
        total = sum(rows)
        return total
    end
    # From Julia 1.12 on a new binding is seen from the next world only.
    Base.invokelatest(getglobal, @__MODULE__, full)
end
@kernel literals_that_wrap(x::Vector{Float64}, a::Float64) = begin
    rows = plate(x) do xi
        (a * xi * 0x80) * 0x02 + 0xff + 0x01
    end
    total = sum(rows)
    return total
end
# A date: a whole number inside, and no `Number`.
struct Instant
    milliseconds::Int
end
struct Span
    milliseconds::Int
end
Base.:-(a::Instant, b::Instant) = Span(a.milliseconds - b.milliseconds)
Base.:/(a::Span, b::Span) = a.milliseconds / b.milliseconds
@kernel since_an_instant(t::Vector{Instant}, t0::Instant, a::Float64) = begin
    rows = plate(t) do ti
        a * ((ti - t0) / Span(1000))
    end
    total = sum(rows)
    return total
end
# Times in nanoseconds since 1970: no sum of them overflows as a `Float64`, and none has a digit
# left of `t - t0` once `n * t0` is taken from it.
@kernel since_1970(t::Vector{Int}, t0::Int, a::Float64) = begin
    rows = plate(t) do ti
        a * (ti - t0)
    end
    total::Float64 = sum(rows)
    return total
end
# The loops that are left once Julia has compiled the program for these types.
function _compiled_loops(k, args...)
    k(args...)
    code = only(InteractiveUtils.code_typed(ReactiveKernels.RuntimeGeneratedFunctions.generated_callfunc,
        Tuple{typeof(k.f.native),typeof(k.constants),typeof(k.callables),map(typeof, args)...})).first.code
    count(i -> code[i] isa Core.GotoNode && code[i].label <= i || code[i] isa Core.GotoIfNot && code[i].dest <= i, eachindex(code))
end

@testset "whole numbers stay in their cells" begin
    whole = Any[UInt8[250, 3, 255] => 0x03, Int8[100, 3, -100] => Int8(60), Int16[32000, 3, -32000] => Int16(900),
        UInt16[65000, 3, 1] => 0x0900, Int32[typemax(Int32), 3, 5] => Int32(2), [typemax(Int), 3, 5] => 2,
        Hundredths.([90, 10, 100]) => Hundredths(40), BitVector([1, 0, 1]) => true, Bool[1, 0, 1] => true,
        Complex{Int8}[100, 3im, 1] => Complex{Int8}(50),
        # One of the two is no whole number.
        [0.5, -1.0, 2.0] => 3, UInt8[250, 3, 255] => 1.5, [0.5, -1.0, 2.0] => 1.5]
    # Each form for bytes and for `Int` beyond its range, and five of them for every kind.
    every = (:scaled_line, :scaled_mul, :square, :common_factor, :around_shared)
    @testset "$name" for (name, _) in WHOLE_FORMS
        cell = getglobal(@__MODULE__, Symbol(:cell_, name))
        for (x, s) in (name in every ? whole : whole[[1, 6]])
            y = typeof(x)(reverse(x))
            k = Base.invokelatest(prepare, whole_kernel(name, x, s))
            # Literals that wrap around are told from the source alone, and so is an entry in a sum with a shared number.
            @test _factored(k) == !(name in (:literal, WHOLE_IN_A_SUM...))
            value, expected = k(x, y, s, 0.7, 1.3), sum(cell(i, j, s, 0.7, 1.3) for (i, j) in zip(x, y))
            @test value ≈ expected rtol = 1e-13
            @test typeof(value) === typeof(expected)
            @test iszero(k(x[1:0], y[1:0], s, 0.7, 1.3))
        end
    end
    @test prepare(literals_that_wrap)([0.5, 2.0], 0.3) ≈ sum((0.3 * xi * 0x80) * 0x02 + 0xff + 0x01 for xi in (0.5, 2.0)) rtol = 1e-13
    @testset "$rows times since 1970" for rows in (3, 10, 1000)
        t0 = 1_766_707_200_000_000_000
        @test prepare(since_1970)(collect(t0 .+ 37 .* (1:rows)), t0, 1e-3) ≈ 0.037 * rows * (rows + 1) / 2 rtol = 1e-13
    end
    @test prepare(since_an_instant)(Instant.([5000, 7000, 11000]), Instant(2000), 0.5) == 8.5
    # The factored loop is compiled where no whole number is moved, and only there.
    floats, bytes = [0.5, -1.0, 2.0], UInt8[250, 3, 255]
    hundredths, sloped = Hundredths.([90, 10, 100]), Sloped.([0.5, -1.0, 2.0], [1.0, 0.5, 2.0])
    @testset "$name of $(eltype(x)) and $(typeof(s))" for (name, x, s, loops) in ((:scaled_line, floats, 1.5, 2),
            (:scaled_line, bytes, 1.5, 2), (:scaled_line, bytes, 0x03, 1), (:float_mul, bytes, 0x03, 2),
            (:scaled_line, hundredths, Hundredths(40), 1), (:float_mul, hundredths, Hundredths(40), 2),
            (:scaled_line, sloped, Sloped(1.5, 1.0), 2), (:scaled_line, Rational{Int8}[1//2, 3, 27], Rational{Int8}(1//2), 1),
            (:square, floats, 1.5, 2), (:dotted_square, floats, 1.5, 2), (:dotted_square, bytes, 1.5, 1),
            (:scaled_line, Union{Missing,Float64}[0.5, -1.0, 2.0], 1.5, 1),
            (:scaled_add, floats, 1.5, 1), (:literal_factor, floats, 1.5, 1), (:three_factors, floats, 1.5, 2),
            (:three_factors, bytes, 1.5, 1), (:byte_constant, floats, 1.5, 1))
        spec = whole_kernel(name, x, s)
        k, own = Base.invokelatest(prepare, spec), Base.invokelatest(prepare, spec; simplify = false)
        @test _compiled_loops(k, x, x, s, 0.7, 1.3) == loops * _compiled_loops(own, x, x, s, 0.7, 1.3)
    end
    # `100 * 2` throws for a numerator of 8 bits. The pass would form `100 + 100`, where the cell
    # throws nothing, and take `s` out of `100 + 1//2`, where the cell throws.
    x, s = Rational{Int8}[1//2, 100, 27], Rational{Int8}(1//2)
    summed(name) = Base.invokelatest(prepare, whole_kernel(name, x, s))
    @test summed(:common_factor)(x, reverse(x), s, 0.7, 1.3) ≈ 2 * 0.7 * 127.5 rtol = 1e-13
    @test_throws OverflowError summed(:scaled_add)(x, reverse(x), s, 0.7, 1.3)
    # A total that can be `missing` starts without a number and runs the plate's own loop in any case.
    x = Union{Missing,Float64}[0.5, missing, 2.0]
    @test ismissing(Base.invokelatest(prepare, whole_kernel(:scaled_line, x, 1.5))(x, x, 1.5, 0.7, 1.3))
    # A floating-point factor may leave such a sum, as the whole numbers beside it are added
    # up as floating-point numbers: 25,000 for the bytes, and five times the largest `Int`.
    @testset "$name of $(length(x)) $(eltype(x))" for name in (:float_mul, :over_float), x in (fill(0xfa, 100), fill(typemax(Int), 5))
        s, spec = first(x), whole_kernel(name, x, first(x))
        k, own = Base.invokelatest(prepare, spec), Base.invokelatest(prepare, spec; simplify = false)
        @test _compiled_loops(k, x, x, s, 0.7, 1.3) == 2 * _compiled_loops(own, x, x, s, 0.7, 1.3)
        @test k(x, x, s, 0.7, 1.3) ≈ length(x) * (name === :float_mul ? 0.7 * Float64(s) : Float64(s) / 0.7) rtol = 1e-13
    end
end

own_exp(z) = exp(z)
Base.:(==)(::typeof(+), ::typeof(own_exp)) = error("two functions are compared")
# An entry `xi` or `mi` and a shared number in one sum. Where the two are close to each other,
# `sum(x) - n * s` would have none of the digits that `sum(x - s)` has: the cell is left as written.
const CLOSE_FORMS = (
    (:less, :(xi - s)), (:less_from, :(s - xi)), (:negative, :(-s + xi)), (:converted, :(Float64(xi) - s)), (:absolute, :(abs(xi) - s)),
    (:three, :(b + xi - s)), (:two_entries, :((xi - mi) - s)), (:scaled, :(b * (xi - s))), (:by_literal, :(0.001 * (xi - s))), (:over, :((xi - s) / b)),
    (:named, :(begin d = xi - s; e = b * d; e + b end)), (:guarded, :(b > 0 ? b * (xi - s) : -Inf)), (:both, :(b * (xi - s) - 0.5 * ((xi - mi) / b)^2 - log(b))),
    (:less_a_call, :(xi - cosh(b))), (:guarded_less_a_call, :(b > 0 ? b * (xi - cosh(b)) : -Inf)),
    # A computed part stands beside the entry.
    (:line, :(xi - (s + b * sqrt(xi)))), (:line_of_entries, :(xi - (s + b * mi))), (:guarded_line, :(b > 0 ? xi - (s + b * sqrt(xi)) : -Inf)),
    (:line_of_a_quotient, :(xi - (s + mi / b))), (:line_of_a_sum, :(begin q = mi + mi / b; xi - (s + b * q) end)), (:line_over, :(xi - (s + sqrt(xi) / b))),
    (:line_of_a_call, :(begin l = cosh(b); b > 0 ? xi - (s + l * sqrt(xi)) : -Inf end)), (:line_from_an_own_call, :(xi - (own_exp(b) + b * mi))),
    (:line_of_an_own_call, :(xi - (s + own_exp(b) * mi))), (:log_laplace, :(-abs((xi - mi) / b) - log(b) - xi)),
    # A square stands beside it, and all that would leave the cell are sums and products.
    (:square_beside, :(-(xi - mi)^2 - s - xi)), (:scaled_square_beside, :(-b * abs2(xi - mi) - s - xi)))
# Here a square stands beside the entry, and the cells would divide or call a function for what they share.
const COSTLY_FORMS = (
    (:lognormal, :(-0.5 * ((xi - mi) / b)^2 - log(b) - xi)), (:lognormal_last, :(-0.5 * ((xi - mi) / b)^2 - xi - log(b))),
    (:lognormal_given, :(-0.5 * ((xi - mi) / b)^2 - s - xi)), (:lognormal_by_log_scale, :(-0.5 * _scaled_residual(xi - mi, b)^2 - b - xi)),
    (:lognormal_by_product, :(begin z = _scaled_residual(xi - mi, b); -0.5 * (z * z) - b - xi end)), (:own_lognormal, :(-0.5 * ((xi - mi) / b)^2 - own_exp(b) - xi)),
    # A square with a shared location, and a product with a shared number: no entry stands in a sum with a number that leaves.
    (:residual, :(-0.5 * ((xi - s) / b)^2 - log(b))), (:poisson, :(b > 0 ? xi * log(b) - b : -Inf)))
for (name, cell) in (CLOSE_FORMS..., COSTLY_FORMS...)
    @eval $(Symbol(:close_, name))(xi, mi, s, b) = $cell
    @eval @kernel $(Symbol(:close_to_, name))(x::Vector{Float64}, m::Vector{Float64}, s::Float64, b::Float64) = begin
        rows = plate(x, m) do xi, mi
            $cell
        end
        total::Float64 = sum(rows)
        return total
    end
end
# Whether `total` is the sum of `cells` up to the rounding of `length(cells) - 1` additions, in any
# order: `(n - 1)u / (1 - (n - 1)u)` times the sum of the sizes, with `u = 2^-53`. For 1,000 rows
# of one sign that is 1.1e-13. Rows added one by one are off by up to 2.4e-14 here.
function _summed(total, cells)
    k = max(length(cells) - 1, 0) * 2.0^-53
    abs(big(total) - sum(big, cells; init = big(0.0))) <= k / (1 - k) * sum(abs ∘ big, cells; init = big(0.0))
end
@testset "a sum of an entry and a shared number is left as written" begin
    slopes(k, x, m, s, b) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(x), Enzyme.Const(m), Enzyme.Active(s), Enzyme.Active(b))[1][3:4]
    bytes(k::K, x, m, s, b) where {K} = (k(x, m, s, b); @allocated k(x, m, s, b))
    @testset "$name" for (name, _) in CLOSE_FORMS
        cell, spec = getglobal(@__MODULE__, Symbol(:close_, name)), getglobal(@__MODULE__, Symbol(:close_to_, name))
        k, own = prepare(spec), prepare(spec; simplify = false)
        @test !_factored(k)
        for (s, step) in ((1.7667072e18, 37.0), (1.7667072e9, 0.01), (1.0e6, 1e-4), (0.8, 0.3)), rows in (0, 3, 10, 1000)
            x, b = [s + step * i for i in 1:rows], 0.7
            m = x .- 0.5step
            @test k(x, m, s, b) === own(x, m, s, b)
            @test slopes(k, x, m, s, b) === slopes(own, x, m, s, b)
            cells = [cell(xi, mi, s, b) for (xi, mi) in zip(x, m)]
            @test _summed(k(x, m, s, b), cells)
            @test _summed(prepare(spec; bound = (; x, m))(s, b), cells)
        end
        x, m = [0.5, 2.0, 3.0], [0.1, 0.4, 0.2]
        for (s, b) in ((Inf, 0.7), (NaN, 0.7), (0.0, 0.7), (-0.0, 1e-170), (0.5, Inf))
            @test k(x, m, s, b) === own(x, m, s, b)
        end
        @test bytes(k, x, m, 0.5, 0.7) == 0
    end
    @testset "$name" for (name, _) in COSTLY_FORMS
        spec = getglobal(@__MODULE__, Symbol(:close_to_, name))
        k, own = prepare(spec), prepare(spec; simplify = false)
        @test _factored(k)
        x, m = [0.8 + 0.3i for i in 1:1000], [0.65 + 0.3i for i in 1:1000]
        @test k(x, m, 0.8, 0.7) ≈ own(x, m, 0.8, 0.7) rtol = 1e-13
        @test bytes(k, x, m, 0.8, 0.7) == 0
    end
end

# Cells whose value or slope another rewriting would change: the arguments and the cell.
minus = GlobalRef(Base, :-)
doubled(first, lines) = Expr(:block, :(d0 = $first), (:($(Symbol(:d, k)) = $(Symbol(:d, k - 1)) + $(Symbol(:d, k - 1))) for k in 1:lines)..., Symbol(:d, lines))
const LEFT_FORMS = (
    (:far_square, (; x = [1.5e154], s = 0.0, b = 2.0), :(-0.5 * ((xi - s) / b)^2 - s - xi)),
    # `x + (-s)` is not `x - s` where `-s` wraps around.
    (:signed, (; x = [5.0], s = 0x03, b = 2.0), :(b > 0 ? b * (xi + $minus(s)) : -Inf)),
    (:signed_literal, (; x = [5.0], s = 0x03, b = 2.0), :(b * (xi + $minus(0x03)))),
    (:byte_in_a_line, (; x = [0.0], s = 0.0, b = 4.0), :(b * (xi - (xi / b - abs(0x03))))),
    # `-1.0 * x` is a `Float64`, `-x` is a `Float32`.
    (:narrow, (; x = Float32[2f0^-26], s = 1f0, b = 2.0), :(b * ((s - (-1.0 * xi)) - s))),
    # A literal stays where it is: next to `s`, all that is left is how `x / 3.0` is rounded.
    (:divided, (; x = [5 * 2.0^58], s = 5 * 2.0^58 / 3.0, b = 3.0), :(b * (xi / 3.0 - s))),
    (:divided_by_name, (; x = [5 * 2.0^58], s = 5 * 2.0^58 / 3.0, b = 3.0), :(begin d = xi / 3.0; b * (d - s) end)),
    (:divided_narrow, (; x = [3e18], s = 1e18, b = 3f0), :(b * (xi / 3f0 - s))),
    (:two_literals, (; x = [0x1p600], s = 0x1p-600, b = 0x1p600), :(b * (abs((xi * 0x1p-600) * 0x1p-600) - s))),
    # Two differences near the largest number are not added before they are divided.
    (:two_quotients, (; x = [0.0], s = 0x1p1023, b = 4.0), :(xi - (s + (xi - s) / b + (xi - s) / b))),
    (:two_quotients_alone, (; x = [0.0], s = 0x1p1023, b = 4.0), :(xi - ((xi - s) / b + (xi - s) / b))),
    (:two_products, (; x = [0.0], s = 0x1p1023, b = 0.25), :(xi - (b * (xi - s) + b * (xi - s)))),
    (:two_sums, (; x = [0.0, 0.0], s = 0x1p1023, b = 1.0), :(b * (xi - s) + sin(b) * xi + s)),
    # Each line reads the one before it twice.
    (:doubled, (; x = [1.0, 2.5], s = 1.0, b = 0.5), doubled(:((xi - s) / b), 6)))
@testset "a cell that is left as written has Julia's value: $name" for (name, args, cell) in LEFT_FORMS
    full = gensym(name)
    @eval @kernel $full(x::$(typeof(args.x)), s::$(typeof(args.s)), b::$(typeof(args.b))) = begin
        rows = plate(x) do xi
            $cell
        end
        total = sum(rows)
        return total
    end
    # `full` is newer than the world this loop runs in, as in `whole_kernel`.
    spec = Base.invokelatest(getglobal, @__MODULE__, full)
    k, own = Base.invokelatest(prepare, spec), Base.invokelatest(prepare, spec; simplify = false)
    f = @eval (xi, s, b) -> $cell
    @test !_factored(k)
    @test k(args...) === own(args...) === sum(Base.invokelatest(f, xi, args.s, args.b) for xi in args.x)
    slope(k) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(args.x), Enzyme.Const(args.s), Enzyme.Active(args.b))[1][3]
    @test slope(k) === slope(own)
end

# Of the cell below, with a location for each row, only the exponential of its log scale is taken
# once for all rows. That is the work of another pass; the second kernel writes it by hand.
@kernel log_laplace_left(x::Vector{Float64}, m::Vector{Float64}, b::Float64) = begin
    rows = plate(x, m) do xi, mi; -abs(_scaled_residual(xi - mi, b)) - b - xi; end
    total = sum(rows)
    return total
end
@kernel log_laplace_by_hand(x::Vector{Float64}, m::Vector{Float64}, b::Float64) = begin
    r = _reciprocal_scale(b)
    rows = plate(x, m) do xi, mi; -abs(_scaled_residual(xi - mi, b, r)) - b - xi; end
    total = sum(rows)
    return total
end
@testset "a cell that is left as written still takes its log scale once" begin
    k, by_hand = prepare(log_laplace_left), prepare(log_laplace_by_hand; simplify = false)
    @test !_factored(k)
    @test occursin("_reciprocal_scale", _code(k))
    slope(k, x, m, b) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(x), Enzyme.Const(m), Enzyme.Active(b))[1][3]
    @testset "$rows rows from $s, b = $b" for (s, step) in ((0.8, 0.3), (1.7667072e9, 0.01)), rows in (0, 10), b in (0.7, -0.3)
        x = [s + step * i for i in 1:rows]
        m = [s - 0.5step + step * i for i in 1:rows]
        @test k(x, m, b) === by_hand(x, m, b)
        @test slope(k, x, m, b) === slope(by_hand, x, m, b)
        bound = prepare(log_laplace_left; bound = (; x, m))
        @test !_factored(bound)
        @test bound(b) === by_hand(x, m, b)
    end
end

@testset "index runs group the factored cells" begin
    q = [0.1, -0.4, 0.3]
    idx = repeat([1, 2, 3], inner = 16)
    y = [sin(i / 3) / 2 for i in eachindex(idx)]
    # Bound least-squares statistics (`bound_statistics.jl`) would sum this
    # plate's squared residuals without a loop; the factored loop is the one
    # that runs without them.
    k = prepare(gathered_normal; bound = (; idx, y), bound_statistics = false)
    literal = prepare(gathered_normal; bound = (; idx, y), simplify = false)
    @test _factored(k)
    @test occursin("run_partial", _code(k))
    for sigma in (0.4, 1.3)
        @test k(q, sigma) ≈ literal(q, sigma) rtol = 1e-14
        dq, dql = zero(q), zero(q)
        ds = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
            Enzyme.Duplicated(copy(q), dq), Enzyme.Active(sigma))[1][2]
        dsl = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(literal), Enzyme.Active,
            Enzyme.Duplicated(copy(q), dql), Enzyme.Active(sigma))[1][2]
        @test dq ≈ dql rtol = 1e-12
        @test ds ≈ dsl rtol = 1e-12
    end
    # Both passes leave a lowered body as it is.
    @test RK._lower_summed_plate_factors_native(k.ast, RK._kernel_ops(k)) == k.ast
    @test RK._lower_index_runs_native(k.ast, RK._kernel_ops(k)) == k.ast
end

@testset "data length does not grow the program" begin
    loops = map((3, 3000)) do n
        y, mu = collect(range(-1, 1; length = n)), zeros(n)
        k = prepare(shared_normal; bound = (; y, mu))
        @test k(0.7) ≈ prepare(shared_normal; bound = (; y, mu), simplify = false)(0.7) rtol = 1e-13
        _loops(k.ast)
    end
    @test loops[1] == loops[2]
    # The factored loop beside the plate's own.
    @test loops[1] == 2 * _loops(prepare(shared_normal; bound = (; y = Y, mu = MU), simplify = false).ast)
end

@testset "concrete program and ordinary reverse" begin
    k = prepare(shared_normal)
    @test isempty(findings(k, (Vector{Float64}, Vector{Float64}, Float64)))
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), Y, MU, 0.7;
        active = (:mu, :sigma), native_forward_batch = false)
    @test isempty(ad_call_findings(ad, Y, MU, 0.7))
    # The cells whose guard or eager selection the pass reads: the factored
    # program and its ordinary reverse stay concrete, on the factored path
    # and on the plate's own (a zero scale), with the operand an `ifelse`
    # does not use kept as a local.
    positive = abs.(Y) .+ 0.1
    for kernel in (statement_guard, or_guard, eager_guard, eager_unused, lazy_unreached)
        k = prepare(kernel)
        @test _factored(k)
        @test isempty(findings(k, (Vector{Float64}, Float64, Float64)))
        ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), positive, 0.2, 0.7;
            active = (:mu, :sigma), native_forward_batch = false)
        @test isempty(ad_call_findings(ad, positive, 0.2, 0.7))
        @test isempty(ad_call_findings(ad, positive, 0.2, 0.0))
    end
    @test occursin("_unused_1", _code(prepare(eager_guard)))
    for kernel in (squared_abs2, squared_product, squared_product_nary,
                   squared_product_left, squared_inline)
        k = prepare(kernel)
        @test isempty(findings(k, (Vector{Float64}, Vector{Float64}, Float64)))
        ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), Y, MU, 0.7;
            active = (:mu, :sigma), native_forward_batch = false)
        @test isempty(ad_call_findings(ad, Y, MU, 0.7))
        @test isempty(ad_call_findings(ad, Y, MU, 0.0))
    end
end

# A condition that only shared values reach is decided once per call, unless
# deciding it once changes what a caller observes (CONTRIBUTING.md, Lazy
# branches): one that counts its calls runs for each cell, in the plate's own
# loop.
const GUARD_CALLS = Ref(0)
counting_guard(s) = (GUARD_CALLS[] += 1; s > 0)
plain_guard(s) = s > 0 && isfinite(s)
@kernel counted_guard(y::Vector{Float64}, s::Float64, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        counting_guard(si) ? xi * yi * log(si) : -Inf
    end
    total::Float64 = sum(rows)
    return total
end
@kernel counted_guard_of_call(y::Vector{Float64}, s::Float64, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        si > -5 && counting_guard(exp(si) - 1) ? xi * yi * si : -Inf
    end
    total::Float64 = sum(rows)
    return total
end
@kernel plainly_guarded(y::Vector{Float64}, s::Float64, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        plain_guard(si) ? xi * yi * log(si) : -Inf
    end
    total::Float64 = sum(rows)
    return total
end

@testset "a condition with an effect runs for each cell" begin
    for (spec, value) in ((counted_guard, (y, s, x) -> sum(x .* y .* log(s))),
                          (counted_guard_of_call, (y, s, x) -> sum(x .* y .* s)))
        k = prepare(spec)
        for (y, s, calls) in ((Y, 1.7, length(Y)), (Y, -0.2, length(Y)), (Float64[], 1.7, 0))
            GUARD_CALLS[] = 0
            result = k(y, s, 0.3)
            @test GUARD_CALLS[] == calls
            @test s < 0 && !isempty(y) ? result === -Inf : result ≈ value(y, abs(s), 0.3)
        end
    end
    k = prepare(plainly_guarded)
    @test _factored(k) && occursin("_plate_decided_once", _code(k))
    @test k(Y, 1.7, 0.3) ≈ sum(0.3 .* Y .* log(1.7))
    @test k(Y, -0.2, 0.3) === -Inf
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), Y, 1.7, 0.3; active = (:s, :x))
    @test all(isapprox.(values(last(ad_value_and_gradient(ad, Y, 1.7, 0.3))),
                        (0.3 * sum(Y) / 1.7, log(1.7) * sum(Y))))
end

# Conditions whose effect, or whose dependence on one, does not show in the
# name they call: each is evaluated as the plate as written evaluates it.
const GUARD_TALLY = Threads.Atomic{Int}(0)
const GUARD_LOG = Float64[]
const not_counting_guard = !counting_guard
struct GuardLevel; v::Float64; end
Base.:>(l::GuardLevel, x::Real) = (GUARD_CALLS[] += 1; l.v > x)
struct GuardSeen; v::Vector{Float64}; end
Base.getindex(t::GuardSeen, i::Int) = (GUARD_CALLS[] += 1; t.v[i])
guard_budget(s) = GUARD_CALLS[] < 3 && s > 0
guard_noted(y) = (GUARD_CALLS[] += 1; y)
guard_logged(y) = (push!(GUARD_LOG, y); y)
guard_throwing(s) = s > 0 ? true : throw(ArgumentError("guard"))
guard_root(y) = y < 0 ? throw(DomainError(y, "cell")) : y

@kernel guard_base_effect(y::Vector{Float64}, s::Int, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        Threads.atomic_add!(GUARD_TALLY, si) >= 0 ? xi * yi * si : -Inf
    end
    total::Float64 = sum(rows)
    return total
end
@kernel guard_higher_order(y::Vector{Float64}, s::Float64, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        any(counting_guard, si) ? xi * yi * si : -Inf
    end
    total::Float64 = sum(rows)
    return total
end
@kernel guard_negated(y::Vector{Float64}, s::Float64, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        not_counting_guard(si) ? -Inf : xi * yi * si
    end
    total::Float64 = sum(rows)
    return total
end
@kernel guard_own_method(y::Vector{Float64}, l::GuardLevel, x::Float64) = begin
    rows = plate(y, x) do yi, xi
        l > 0 ? xi * yi * 2.0 : -Inf
    end
    total::Float64 = sum(rows)
    return total
end
@kernel guard_own_getindex(y::Vector{Float64}, t::GuardSeen, x::Float64) = begin
    rows = plate(y, x) do yi, xi
        t[1] > 0 ? xi * yi * 2.0 : -Inf
    end
    total::Float64 = sum(rows)
    return total
end
@kernel guard_reads_state(y::Vector{Float64}, s::Float64, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        z = guard_noted(yi)
        guard_budget(si) ? xi * z * si : -1.0
    end
    total::Float64 = sum(rows)
    return total
end
@kernel guard_after_effect(y::Vector{Float64}, s::Float64, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        z = guard_logged(yi)
        guard_throwing(si) ? xi * z * si : -Inf
    end
    total::Float64 = sum(rows)
    return total
end
@kernel guard_after_throw(y::Vector{Float64}, s::Float64, x::Float64) = begin
    rows = plate(y, s, x) do yi, si, xi
        z = guard_root(yi)
        guard_throwing(si) ? xi * z * si : -Inf
    end
    total::Float64 = sum(rows)
    return total
end
@kernel guard_of_array(y::Vector{Float64}, w::Vector{Float64}, x::Float64) = begin
    rows = plate(y, x) do yi, xi
        all(>(0), w) ? xi * yi * w[1] : -Inf
    end
    total::Float64 = sum(rows)
    return total
end

@testset "a condition is decided once only where no caller can tell" begin
    # The value or the error, the calls counted, and the rows logged.
    function observed(k, args)
        GUARD_CALLS[] = 0
        GUARD_TALLY[] = 0
        empty!(GUARD_LOG)
        result = try
            k(args...)
        catch err
            typeof(err)
        end
        (result, GUARD_CALLS[], GUARD_TALLY[], copy(GUARD_LOG))
    end
    for (spec, args) in ((guard_base_effect, (Y, 1, 0.3)), (guard_higher_order, (Y, 1.7, 0.3)),
                         (guard_negated, (Y, 1.7, 0.3)), (guard_own_method, (Y, GuardLevel(1.0), 0.3)),
                         (guard_own_getindex, (Y, GuardSeen([1.0]), 0.3)),
                         (guard_reads_state, (Y, 1.7, 0.3)),
                         (guard_after_effect, (Y, 1.7, 0.3)), (guard_after_effect, (Y, -1.0, 0.3)),
                         (guard_after_throw, (abs.(Y), 1.7, 0.3)), (guard_after_throw, (abs.(Y), -1.0, 0.3)),
                         (guard_after_throw, (-abs.(Y) .- 1, -1.0, 0.3)),
                         (guard_of_array, (Y, [1.7, 2.0], 0.3)), (guard_of_array, (Y, [1.7, -2.0], 0.3)))
        result, effects... = observed(prepare(spec), args)
        expected, expected_effects... = observed(prepare(spec; simplify = false), args)
        @test result isa Float64 && isfinite(result) ? result ≈ expected : result === expected
        @test effects == expected_effects
    end
    # A condition that reads a shared array is still decided once.
    k = prepare(guard_of_array)
    @test _factored(k)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), Y, [1.7, 2.0], 0.3; active = (:w, :x))
    value, (slope_w, slope_x) = ad_value_and_gradient(ad, Y, [1.7, 2.0], 0.3)
    @test value ≈ 0.3 * 1.7 * sum(Y)
    @test slope_w ≈ [0.3 * sum(Y), 0.0] && slope_x ≈ 1.7 * sum(Y)
end

@kernel grouped_normal(ys::Vector{Vector{Float64}}, ms::Vector{Vector{Float64}}, s::Float64) = begin
    totals = plate(ys, ms) do yg, mg
        rows = plate(yg, mg) do y, m
            -0.5 * ((y - m) / s)^2 - log(s)
        end
        sum(rows)
    end
    total::Float64 = sum(totals)
    return total
end
# A helper whose result Julia cannot infer.
opaque_location(m) = Base.inferencebarrier(2 .* m)
@kernel grouped_opaque(ys::Vector{Vector{Float64}}, ms::Vector{Vector{Float64}}, s::Float64) = begin
    totals = plate(ys, ms) do yg, mg
        location = opaque_location(mg)
        rows = plate(yg, location) do y, m
            -0.5 * ((y - m) / s)^2 - log(s)
        end
        sum(rows)
    end
    total::Float64 = sum(totals)
    return total
end

# A scan's result is no such value, although the lowering does not ask its type.
@kernel grouped_scanned(ys::Vector{Vector{Float64}}, ms::Vector{Vector{Float64}}, s::Float64) = begin
    totals = plate(ys, ms) do yg, mg
        path = scan(mg; init = 0.0) do carry, m
            next = carry + m
            (next, next)
        end
        rows = plate(yg, path) do y, m
            -0.5 * ((y - m) / s)^2 - log(s)
        end
        sum(rows)
    end
    total::Float64 = sum(totals)
    return total
end
@kernel grouped_undeclared(ys, ms, s) = begin
    totals = plate(ys, ms) do yg, mg
        rows = plate(yg, mg) do y, m
            -0.5 * ((y - m) / s)^2 - log(s)
        end
        sum(rows)
    end
    total = sum(totals)
    return total
end

@testset "a nested plate's sum is taken apart once" begin
    # The plate written into its outer plate's cell was factored there before:
    # its own loop, which runs where the factored one may not, is left as it is.
    parts(x) = x isa Expr ? x.args : x isa RK._PlateProgram ? Any[x.ast] : Any[]
    factored(x) = x isa Expr && RK._spf_produced(x)
    holds(x) = factored(x) || any(holds, parts(x))
    again(x) = factored(x) ? any(holds, parts(x)) : any(again, parts(x))
    ys, ms = [Y[1:3], Y[4:7]], [Y[2:4], Y[1:4]]
    normal(y, m, s) = -0.5 * ((y - m) / s)^2 - log(s)
    k = prepare(grouped_normal)
    @test holds(k.ast) && !again(k.ast)
    for s in (1.7, 1e-160, 1e160)
        @test k(ys, ms, s) ≈ sum(sum(normal.(y, m, s)) for (y, m) in zip(ys, ms))
    end
    # Beside a value of unknown type every loop stays in the compiled program,
    # and Enzyme differentiates them all: a nested plate keeps its one loop there.
    loops(x) = (Meta.isexpr(x, (:for, :while)) ? 1 : 0) + sum(loops, parts(x); init = 0)
    opaque = @test_logs (:warn, r"not concretely typed") match_mode = :any prepare(grouped_opaque)
    @test !holds(opaque.ast) && loops(opaque.ast) == 2
    @test opaque(ys, ms, 1.7) ≈ sum(sum(normal.(y, 2 .* m, 1.7)) for (y, m) in zip(ys, ms))
    # A type that is merely not declared, or not asked for, is known when the
    # kernel is called.
    for (spec, location) in ((grouped_undeclared, identity), (grouped_scanned, cumsum))
        known = prepare(spec)
        @test holds(known.ast) && !again(known.ast)
        @test known(ys, ms, 1.7) ≈ sum(sum(normal.(y, location(m), 1.7)) for (y, m) in zip(ys, ms))
    end
end

@testset "the opt-in plate reverse keeps the factored sum" begin
    # The generated reverse reads the loop the factoring keeps in its fallback
    # arm, so the prepared program is factored with it on or off.
    k = RK.with_plate_reverse() do
        prepare(shared_normal; bound = (; y = Y))
    end
    @test _factored(k)
end

# A cell that is one block, with a line that nothing reads. Julia runs the
# line, and so does the kernel's own loop: with a negative `y` both throw. The
# factored loop bound the name and left the line out, so with the rewrites on
# the kernel returned 0.375 for the data below (measured on 0.2.342).
@kernel block_unread_root(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        begin
            t = sqrt(yi * q[1])
            yi * q[2]
        end
    end
    total::Float64 = sum(rows)
end
_unread_root(a) = sqrt(a)
@kernel block_unread_call(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        begin
            t = _unread_root(yi * q[1])
            yi * q[2]
        end
    end
    total::Float64 = sum(rows)
end
# The same block with a line that cannot throw.
@kernel block_unread_product(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        begin
            t = yi * q[1]
            yi * q[2]
        end
    end
    total::Float64 = sum(rows)
end

@testset "the factored sum keeps a block's unread line that throws" begin
    y, q = [0.5, -1.0, 2.0], [1.5, 0.25]
    positive = abs.(y)
    @testset "$name" for (name, spec) in (("sqrt", block_unread_root),
                                          ("a function of the author's", block_unread_call))
        k = prepare(spec)
        literal = prepare(spec; simplify = false)
        @test_throws DomainError k(y, q)
        @test_throws DomainError literal(y, q)
        # The shared factor still leaves the sum.
        @test _factored(k)
        @test k(positive, q) ≈ literal(positive, q) ≈ 0.25 * sum(positive)
        @test k(Float64[], q) == literal(Float64[], q) == 0.0
    end
    k = prepare(block_unread_product)
    @test _factored(k)
    @test k(y, q) ≈ prepare(block_unread_product; simplify = false)(y, q) ≈ 0.375
end

# Lines that are read, but not by code that every cell runs. Julia computes
# each line for every cell, so each kernel throws for a negative `y` (the
# third for a negative `q[1]`). The factored loop computed the line only where
# it was read, and returned a number.
# Read in an arm of a cell's own condition.
@kernel line_read_in_an_arm(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        begin
            t = sqrt(yi * q[1])
            q[2] * (yi > 0 ? t : 0.0)
        end
    end
    total::Float64 = sum(rows)
end
# Read behind a shared condition, which the factored loop assumes to be false.
@kernel line_read_behind_and(y::Vector{Float64}, q::Vector{Float64}, s::Float64) = begin
    rows = plate(y) do yi
        begin
            t = sqrt(yi * q[1])
            w = (s == 0 && t > 1) ? 1.0 : q[2]
            yi * w
        end
    end
    total::Float64 = sum(rows)
end
# A line that the cells share, read in the arm that the factored loop does not assume.
@kernel shared_line_in_the_other_arm(y::Vector{Float64}, q::Vector{Float64}, s::Float64) = begin
    rows = plate(y) do yi
        begin
            t = sqrt(q[1])
            s > 0 ? yi * q[2] : t
        end
    end
    total::Float64 = sum(rows)
end
# The same lines as statements of the cell, without a block around them. A
# statement of a cell is a recipe: where nothing reads it, nobody computes it,
# with and without `simplify`, so `statement_unread` and
# `shared_statement_unread` throw for no input. One that an arm reads is
# computed for every cell.
@kernel statement_unread(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        t = sqrt(yi * q[1])
        yi * q[2]
    end
    total::Float64 = sum(rows)
end
@kernel statement_read_in_an_arm(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        t = sqrt(yi * q[1])
        q[2] * (yi > 0 ? t : 0.0)
    end
    total::Float64 = sum(rows)
end
@kernel shared_statement_unread(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        t = sqrt(q[1])
        yi * q[2]
    end
    total::Float64 = sum(rows)
end
# An unread line inside an arm: a cell computes it only where it takes the arm.
@kernel arm_unread_product(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        q[2] * (yi > 0 ? (begin t = yi * q[1]; yi end) : 0.0)
    end
    total::Float64 = sum(rows)
end
@kernel arm_unread_root(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        q[2] * (yi > 0 ? yi : (begin t = sqrt(yi); 0.0 end))
    end
    total::Float64 = sum(rows)
end

@testset "the factored sum computes a line that only some cells read" begin
    y, q = [0.5, -1.0, 2.0], [1.5, 0.25]
    positive = abs.(y)
    # The kernel as written (`simplify = false`) decides what is right.
    both(spec, args...) = (prepare(spec)(args...), prepare(spec; simplify = false)(args...))
    function thrown(k, args...)
        try
            k(args...)
        catch err
            return typeof(err)
        end
        nothing
    end
    throws(spec, args...) = thrown(prepare(spec), args...) === DomainError &&
        thrown(prepare(spec; simplify = false), args...) === DomainError

    @testset "$name" for (name, spec, expected) in (
            ("a block's line read in an arm", line_read_in_an_arm, 0.25 * sum(sqrt.(1.5 .* positive))),
            ("a statement read in an arm", statement_read_in_an_arm, 0.25 * sum(sqrt.(1.5 .* positive))))
        @test throws(spec, y, q)
        ours, written = both(spec, positive, q)
        @test ours ≈ written ≈ expected
        @test both(spec, Float64[], q) == (0.0, 0.0)
        @test _factored(prepare(spec))
    end

    @testset "read behind a shared condition" begin
        # `s == 0` is false, as the factored loop assumes: the line is not read.
        @test throws(line_read_behind_and, y, q, 1.0)
        ours, written = both(line_read_behind_and, positive, q, 1.0)
        @test ours ≈ written ≈ 0.25 * sum(positive)
        # `s == 0` holds: the plate's own loop runs and reads the line.
        @test throws(line_read_behind_and, y, q, 0.0)
        ours, written = both(line_read_behind_and, positive, q, 0.0)
        @test ours ≈ written ≈ sum(yi * (sqrt(1.5yi) > 1 ? 1.0 : 0.25) for yi in positive)
        @test both(line_read_behind_and, Float64[], q, 1.0) == (0.0, 0.0)
        @test _factored(prepare(line_read_behind_and))
    end

    @testset "a shared line" begin
        negative = [-1.5, 0.25]
        for s in (1.0, -1.0)
            @test throws(shared_line_in_the_other_arm, positive, negative, s)
            # Without a cell nothing computes the line.
            @test both(shared_line_in_the_other_arm, Float64[], negative, s) == (0.0, 0.0)
        end
        ours, written = both(shared_line_in_the_other_arm, y, q, 1.0)
        @test ours ≈ written ≈ 0.25 * sum(y)
        ours, written = both(shared_line_in_the_other_arm, y, q, -1.0)
        @test ours ≈ written ≈ 3 * sqrt(1.5)
        @test _factored(prepare(shared_line_in_the_other_arm))
    end

    @testset "a statement that nothing reads is not computed" begin
        negative = [-1.5, 0.25]
        for (spec, args) in ((statement_unread, (y, q)), (shared_statement_unread, (y, q)),
                             (shared_statement_unread, (positive, negative)))
            ours, written = both(spec, args...)
            @test ours ≈ written ≈ args[2][2] * sum(args[1])
            @test _factored(prepare(spec))
        end
        @test both(statement_unread, Float64[], q) == (0.0, 0.0)
    end

    @testset "an unread line inside an arm" begin
        # The shared factor still leaves the sum.
        @test _factored(prepare(arm_unread_product))
        ours, written = both(arm_unread_product, y, q)
        @test ours ≈ written ≈ 0.25 * 2.5
        # The line throws only for a cell that takes its arm.
        @test _factored(prepare(arm_unread_root))
        @test throws(arm_unread_root, y, q)
        ours, written = both(arm_unread_root, positive, q)
        @test ours ≈ written ≈ 0.25 * sum(positive)
    end
end

# A line that only gives a statement of the cell another name: `t = x` reads
# `x`, and nothing reads `t`. The statement was lost with it.
@kernel renamed_statement_unread(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        x = sqrt(yi * q[1])
        begin
            t = x
            yi * q[2]
        end
    end
    total::Float64 = sum(rows)
end
# The same with `let`, as an inlined recipe binds its arguments, and with the
# new name read only behind a shared condition.
@kernel renamed_statement_behind_and(y::Vector{Float64}, q::Vector{Float64}, s::Float64) = begin
    rows = plate(y) do yi
        x = sqrt(yi * q[1])
        let t = x
            w = (s == 0 && t > 1) ? 1.0 : q[2]
            yi * w
        end
    end
    total::Float64 = sum(rows)
end
# Two lines with one name and one value: a read of the second is no read of the first.
@kernel line_named_again(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        t = sqrt(yi * q[1])
        let t = t
            yi * q[2]
        end
    end
    total::Float64 = sum(rows)
end
# An arm sets a name of the cell again, and code behind the arm reads it. The
# cell is one block: as statements of the cell, `@kernel` refuses the second
# assignment, because a cell's statements are recipes.
@kernel name_set_again_in_a_block(y::Vector{Float64}, q::Vector{Float64}) = begin
    rows = plate(y) do yi
        begin
            t = yi
            u = if yi > 0
                t = 2.0 * yi
                t * q[1]
            else
                0.0
            end
            q[2] * (t + u)
        end
    end
    total::Float64 = sum(rows)
end

@testset "a line that gives a statement another name; a name that an arm sets again" begin
    y, q = [0.5, -1.0, 2.0], [1.5, 0.25]
    positive = abs.(y)
    both(spec, args...) = (prepare(spec)(args...), prepare(spec; simplify = false)(args...))
    function thrown(k, args...)
        try
            k(args...)
        catch err
            return typeof(err)
        end
        nothing
    end
    throws(spec, args...) = thrown(prepare(spec), args...) === DomainError &&
        thrown(prepare(spec; simplify = false), args...) === DomainError

    @testset "$name" for (name, spec) in (("in a block", renamed_statement_unread),
                                          ("the same name again", line_named_again))
        @test throws(spec, y, q)
        ours, written = both(spec, positive, q)
        @test ours ≈ written ≈ 0.25 * sum(positive)
        @test both(spec, Float64[], q) == (0.0, 0.0)
        @test _factored(prepare(spec))
    end

    @testset "in a `let`, read behind a shared condition" begin
        @test throws(renamed_statement_behind_and, y, q, 1.0)
        ours, written = both(renamed_statement_behind_and, positive, q, 1.0)
        @test ours ≈ written ≈ 0.25 * sum(positive)
        @test throws(renamed_statement_behind_and, y, q, 0.0)
        ours, written = both(renamed_statement_behind_and, positive, q, 0.0)
        @test ours ≈ written ≈ sum(yi * (sqrt(1.5yi) > 1 ? 1.0 : 0.25) for yi in positive)
        @test both(renamed_statement_behind_and, Float64[], q, 1.0) == (0.0, 0.0)
        @test _factored(prepare(renamed_statement_behind_and))
    end

    # The factored sum went on with the value the name had in front of the arm:
    # 1.5 where 1.875 is right. Such a cell keeps its own loop.
    @testset "an arm sets a name again" begin
        spec = name_set_again_in_a_block
        ours, written = both(spec, [0.5, 1.0], q)
        @test ours ≈ written ≈ 1.875
        # No cell takes the arm.
        ours, written = both(spec, [-0.5, -1.0], q)
        @test ours ≈ written ≈ -0.375
        ours, written = both(spec, y, q)
        @test ours ≈ written ≈ 0.25 * (2.5 - 1.0 + 10.0)
        @test both(spec, Float64[], q) == (0.0, 0.0)
        @test !_factored(prepare(spec))
    end
end

# The factor that leaves a summed plate, step by step: `inv(b) * inv(b)` can lose its digits, or all
# of itself, where `c * (inv(b) * inv(b))` is a normal number.
const STEP_FORMS = ((:over_twice, :(yi / b / b * c)), (:over_both, :(yi / b / c)), (:square_of_both, :((yi / b / c)^2)), (:square_times, :((yi / b / b)^2 * c)),
    (:size_times, :(abs(yi / b / b) * c)), (:less_times, :(-(yi / b / b) * c)), (:beside_a_part, :(yi / b / b * c - xi^2 + inv(b))), (:times_twice, :(((yi * b) * b) * c)), (:over_square, :((yi / b)^2 * c)))
# Both divisors are numbers that the author wrote, `3 * 2.0^535`; in the last two all numbers are.
const BY_LITERALS = ((:literals, :(yi / 3.3741853459073973e161 / 3.3741853459073973e161 * c)), (:only_literals, :(yi^2 / 3.3741853459073973e161 / 3.3741853459073973e161 * 1.1247284486357991e161 + b)),
    (:folded_literals, :(yi^2 / 3.3741853459073973e161 / 3.3741853459073973e161 * 1.1247284486357991e161 - xi^2 + b)))
# Two calls that `==` takes for one, as `1 == 1.0`.
step_of(b, ::Int) = b
step_of(b, ::Float64) = 2b
const STEP_CALLS = Ref(0)
step_exp(z) = (STEP_CALLS[] += 1; exp(z))
for (name, cell) in (STEP_FORMS..., BY_LITERALS..., (:shared_call, :((yi / step_exp(b))^2 * c)), (:two_calls, :(yi * step_of(b, 1) * step_of(b, 1.0))))
    @eval $(Symbol(:step_cell_, name))(yi, xi, b, c) = $cell
    @eval @kernel $(Symbol(:steps_, name))(y::Vector{Float64}, x::Vector{Float64}, b::Float64, c::Float64) = begin
        rows = plate(y, x) do yi, xi
            $cell
        end
        total::Float64 = sum(rows)
        return total
    end
end
@testset "every step of a shared factor is a normal number" begin
    p(n) = 2.0^n
    slopes(k, y, x, b, c) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(y), Enzyme.Const(x), Enzyme.Active(b), Enzyme.Active(c))[1][3:4]
    same(u, v) = isequal(u, v) || isapprox(u, v; rtol = 1e-14)
    @testset "$name" for (name, _) in (STEP_FORMS..., BY_LITERALS...)
        cell, spec = getglobal(@__MODULE__, Symbol(:step_cell_, name)), getglobal(@__MODULE__, Symbol(:steps_, name))
        k, own = prepare(spec), prepare(spec; simplify = false)
        @test _factored(k)
        for (y, b, c) in ((3p(535), 3p(535), p(535)), (3p(-535), 3p(-535), p(-535)), (p(-520), p(520), p(-520)), (p(500), 3p(535), p(70)), (3.0, 1.7e308, 1e-20), (3.0, 1e-20, 1.7e308), (0.3, 0.7, 1.3))
            args = ([y], [0.25], b, c)
            @test same(k(args...), own(args...))
            @test same(prepare(spec; bound = (; y = [y], x = [0.25]))(b, c), own(args...))
            # A step that is not finite, times the zero adjoint of what is discarded, was NaN. The last test of this set has the point left out.
            written = slopes(own, args...)
            all(isfinite, (own(args...), written...)) && !(name === :times_twice && c == 1.7e308) &&
                @test all(isapprox.(slopes(k, args...), written; rtol = 1e-14, atol = floatmin(Float64)))
        end
    end
    @test prepare(steps_over_twice)([3p(535)], [0.0], 3p(535), p(535)) === prepare(steps_literals)([3p(535)], [0.0], 0.0, p(535)) === 1 / 3
    for spec in (steps_only_literals, steps_folded_literals)
        @test prepare(spec)([p(268)], [0.0], 0.0, 0.0) ≈ 2 / 9 rtol = 1e-15
    end
    @test prepare(steps_over_square)([p(500)], [0.0], 3p(535), p(70)) ≈ 1 / 9 rtol = 1e-15
    # Every operation of the row is exact here, and `b * b` overflows.
    @test prepare(steps_times_twice)([p(-520)], [0.0], p(520), p(-520)) === 1.0
    @test slopes(prepare(steps_times_twice), [p(-520)], [0.0], p(520), p(-520)) === (p(-519), p(520))
    # The registered Enzyme's rule for `a / b` overflows here: `NaN` for `y / b / b * c`, also in plain Julia code.
    for (slope, plain, want) in zip(slopes(prepare(steps_over_twice), [3p(535)], [0.0], 3p(535), p(535)),
            slopes((y, x, b, c) -> sum(y ./ b ./ b .* c), [3p(535)], [0.0], 3p(535), p(535)), (-2 / 3 / 3p(535), 1 / 3 / p(535)))
        @test isapprox(slope, want; rtol = 1e-15) || isequal(slope, plain)
    end
    @test prepare(steps_two_calls)([1.0], [0.0], 2.0, 1.0) === 8.0
    # A shared call of the author's is evaluated once, whatever is checked.
    k = prepare(steps_shared_call)
    k([1.0, 2.0], [0.0, 0.0], 0.3, 1.3)
    STEP_CALLS[] = 0
    @test k([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], 0.3, 1.3) ≈ 14 * exp(0.3)^-2 * 1.3
    @test STEP_CALLS[] == 1
    # The value and both slopes are in the range, and `sum(y) * c`, the adjoint of `b * b`, is not.
    @test slopes(prepare(steps_times_twice; simplify = false), [4.0], [0.0], p(-20), p(1022)) === (p(1005), p(-38))
    @test slopes(prepare(steps_times_twice), [4.0], [0.0], p(-20), p(1022)) === (p(1005), p(-38))
end

# A power that overflows is not used. Its slope is infinite, and what is discarded has a zero adjoint.
for n in 2:4
    @eval @kernel $(Symbol(:log_scale_, n))(y::Vector{Float64}, m::Vector{Float64}, t::Float64) = begin
        r = exp(-t)
        rows = plate(y, m) do yi, mi
            -0.5 * ((yi - mi) * r)^$n - t
        end
        total::Float64 = sum(rows)
        return total
    end
end
@testset "the slope of a discarded power: $n" for n in 2:4
    k = prepare(getglobal(@__MODULE__, Symbol(:log_scale_, n)))
    @test _factored(k)
    slope(y, m, t) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(y), Enzyme.Const(m), Enzyme.Active(t))[1][3]
    value(y, m, t) = sum(-0.5 .* ((y .- m) .* exp(-big(t))) .^ n .- t)
    exact(y, m, t) = Float64(n * sum(0.5 .* ((y .- m) .* exp(-big(t))) .^ n) - length(y))
    for t in (-709.7, -709.2, -709.0, -400.0, -360.0, -350.0, -240.0, -100.0, -1.0, 1.0, 100.0, 240.0, 360.0, 400.0, 709.0),
            (y, m) in (([1.0, 1.0], [1.0, 1.0]), ([1e-300, 0.0], [0.0, 0.0]), ([1.1, 0.7], [1.0, 1.0]))
        want = exact(y, m, t)
        isfinite(want) && isfinite(Float64(value(y, m, t))) || continue
        @test k(y, m, t) ≈ Float64(value(y, m, t)) rtol = 1e-12
        @test slope(y, m, t) ≈ want rtol = 1e-9
    end
end

# `==` takes `1` for `1.0` in two pieces of source, and `g` does not.
g_type(z, ::Union{Int,Bool,Float32}) = z
g_type(z, ::Float64) = 2z
const TYPED_FORMS = ((:two_powers, :((yi^2 / b) * (yi^2.0 / b))), (:two_zeros, :((copysign(yi, 0.0) / b) * (copysign(yi, -0.0) / b))), (:one_call_twice, :((g_type(yi, 1.0) / b) * (g_type(yi, 1.0) / b))), (:beside_a_scale, :((g_type(yi, 1) / b) * (g_type(yi, 1.0) / b))), (:beside_a_term, :(g_type(yi, 1) * g_type(yi, 1.0) - log(b))), (:times_a_number, :(b * (g_type(yi, 1) * g_type(yi, 1.0)))),
    (:a_bool, :((g_type(yi, true) / b) * (g_type(yi, 1.0) / b))), (:a_float32, :((g_type(yi, 0.5f0) / b) * (g_type(yi, 0.5) / b))), (:two_factors, :(yi * g_type(b, 1) + yi * yi * g_type(b, 1.0))),
    (:two_guards, :(g_type(yi, 1) > 5 ? -Inf : g_type(yi, 1.0) > 5 ? -Inf : yi / b)), (:two_shared_guards, :(g_type(b, 1) > 3 ? -Inf : g_type(b, 1.0) > 3 ? 7.0 : yi / b)))
for (name, cell) in TYPED_FORMS
    @eval $(Symbol(:typed_cell_, name))(yi, b) = $cell
    @eval @kernel $(Symbol(:typed_, name))(y::Vector{Float64}, b::Float64) = begin
        rows = plate(y) do yi
            $cell
        end
        total::Float64 = sum(rows)
        return total
    end
end
# Two sums divided by the same value: what the first one keeps of it is not read where its factor cannot be used.
@kernel two_sums_one_scale(y::Vector{Float64}, x::Vector{Float64}, m::Float64, k::Float64, b::Float64) = begin
    first_part = plate(y) do yi; ((yi - m) / b)^2; end
    second_part = plate(x) do xi; -abs(xi - k) / b; end
    total = sum(first_part) + sum(second_part)
end
@testset "two sums divided by the same value" begin
    y, x = [0.3, -1.2, 2.5], [1.5, 0.25]
    k = prepare(two_sums_one_scale)
    direct(m, k, b) = sum(((yi - m) / b)^2 for yi in y) + sum(-abs(xi - k) / b for xi in x)
    for b in (1.7, -0.6, 1e-160, 1e160, 1e-310)
        got, want = k(y, x, 0.1, 0.4, b), direct(0.1, 0.4, b)
        @test isequal(got, want) || isapprox(got, want; rtol = 1e-12)
    end
    slopes = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(y), Enzyme.Const(x),
                             Enzyme.Active(0.1), Enzyme.Active(0.4), Enzyme.Active(1.7))[1][3:5]
    step = big(1e-20)
    for i in 1:3
        at(d) = direct((big.((0.1, 0.4, 1.7)) .+ (i == 1, i == 2, i == 3) .* d)...)
        @test slopes[i] ≈ Float64((at(step) - at(-step)) / 2step) rtol = 1e-10
    end
end
# Inputs with the names of the steps that a factor is computed in.
@kernel named_step_1(y::Vector{Float64}, step_1::Float64) = begin z = plate(y) do yi; step_1 * (yi / step_1)^2; end; total = sum(z) end
@kernel named_step_2(y::Vector{Float64}, step_2::Float64) = begin z = plate(y) do yi; step_2 * (yi / step_2)^2; end; total = sum(z) end
@kernel named_step_3(y::Vector{Float64}, step_3::Float64) = begin z = plate(y) do yi; step_3 * (yi / step_3)^2; end; total = sum(z) end
@testset "an input with the name of a step" for kernel in (named_step_1, named_step_2, named_step_3)
    @test prepare(kernel)([0.3, -1.2, 2.5], 1.7) ≈ sum(1.7 .* ([0.3, -1.2, 2.5] ./ 1.7) .^ 2)
end

@testset "two calls that differ in the type of a literal: $name" for (name, _) in TYPED_FORMS
    cell, spec, y = getglobal(@__MODULE__, Symbol(:typed_cell_, name)), getglobal(@__MODULE__, Symbol(:typed_, name)), [1.0, 3.0]
    for b in (0.7, 2.0)
        @test prepare(spec)(y, b) ≈ sum(cell.(y, b)) rtol = 1e-15
        @test prepare(spec; bound = (; y))(b) ≈ sum(cell.(y, b)) rtol = 1e-15
    end
    # Two calls that are the same are still one square.
    name in (:one_call_twice, :beside_a_term, :two_shared_guards) && @test _factored(prepare(spec))
end

# `log(t)` of `t = exp(c)` is `c`. Where the program also calls functions that may write over what they
# gave, the cell reads a copy of `c` under a name of its own. The plate's own loop, which runs where a cell
# is outside the law's support, lost that name's value: `UndefVarError`, and no concrete type for reverse mode
# (snag eaec1cfa).
per_level(x, n) = x / n
@kernel copied_entries(u::AbstractVector{Float64}, levels::Vector{String}) = begin
    first::Int = length(levels) + 1
    last::Int = first + 2
    a::Float64 = per_level(u[1], first)
    b::Float64 = per_level(u[2], first)
    lp = plate(view(u, first:last)) do c
        t = exp(c)
        lognormal(0.0, 1.0).logpdf(t)
    end
    total::Float64 = a + b + sum(lp)
    return total
end
@testset "the plate's own loop has the copies that its stable forms read" begin
    k, literal = (prepare(copied_entries; bound = (; levels = ["a", "b"]), simplify) for simplify in (true, false))
    u = [0.1, 0.2, 0.3, -0.4, 0.5]
    outside = [0.1, 0.2, 0.3, -800.0, 0.5]    # exp(-800) == 0
    @test _factored(k)
    @test isempty(findings(k, (Vector{Float64},)))
    @test k(u) ≈ literal(u)
    @test k(outside) == literal(outside) == -Inf
    ad, reference = (prepare_ad(p, AutoEnzyme(; mode = Enzyme.Reverse), u; active = :u) for p in (k, literal))
    @test isempty(ad_call_findings(ad, u))
    value, gradient = ad_value_and_gradient(ad, u)
    expected, slopes = ad_value_and_gradient(reference, u)
    @test value ≈ expected
    @test gradient ≈ slopes
    @test gradient ≈ [1 / 3, 1 / 3, -1.3, -0.6, -1.5]
end
# Two arms that each take such a logarithm: here the name had no value at any input.
@kernel copied_in_arms(u::AbstractVector{Float64}, levels::Vector{String}) = begin
    first::Int = length(levels) + 1
    last::Int = first + 2
    a::Float64 = per_level(u[1], first)
    b::Float64 = per_level(u[2], first)
    lp = plate(view(u, first:last)) do c
        t = exp(c)
        if c > 0.2
            v = log(t)
            -0.5 * v^2 - v
        else
            w = log(t)
            -0.125 * (w - 0.5)^2 - w
        end
    end
    total::Float64 = a + b + sum(lp)
    return total
end
@testset "two arms each have the copy that their stable form reads" begin
    k, literal = (prepare(copied_in_arms; bound = (; levels = ["a", "b"]), simplify) for simplify in (true, false))
    u = [0.1, 0.2, 0.3, -0.4, 0.5]
    @test isempty(findings(k, (Vector{Float64},)))
    @test k(u) ≈ literal(u) ≈ 0.1 - 0.345 + 0.29875 - 0.625
    ad, reference = (prepare_ad(p, AutoEnzyme(; mode = Enzyme.Reverse), u; active = :u) for p in (k, literal))
    @test isempty(ad_call_findings(ad, u))
    _, gradient = ad_value_and_gradient(ad, u)
    _, slopes = ad_value_and_gradient(reference, u)
    @test gradient ≈ slopes ≈ [1 / 3, 1 / 3, -1.3, -0.775, -1.5]
end

end
