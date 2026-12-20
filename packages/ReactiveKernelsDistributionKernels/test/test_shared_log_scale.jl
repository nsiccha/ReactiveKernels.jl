# A law given the logarithm of its scale multiplies an observation's
# displacement by the reciprocal scale `exp(-log_scale)` wherever that
# reciprocal is representable, and keeps the formula of its tails elsewhere.
# Its density reads the reciprocal as a value of its own and selects between
# the two last (`_reciprocal_link`); its distribution functions standardize
# through `_scaled_residual`, which makes the same selection in one call.
# Observations that share the scale share the reciprocal: a plate over them
# evaluates one exponential per call and decides the selection once, whichever
# law they follow, and a plate whose scale differs by row computes and decides
# both in every row. The property is read from the prepared program and holds
# for every law that standardizes this way.
module SharedLogScaleTests

using Test, ReactiveKernels, Enzyme
using MutatingFunctions: MutatingFunctions # loads `prepare_nonallocating`
import ReactiveKernels as RK
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Laws
import Distributions as D

# Whether `source` calls `f`, its names read in the laws' module.
function _calls(source, f)
    source isa Expr || return false
    source.head in (:quote, :inert) && return false
    source.head === :call && RK._rw_resolve(first(source.args), Laws) === f && return true
    any(a -> _calls(a, f), source.args)
end

# The exported laws whose graph standardizes through `_scaled_residual`. A law
# that still needs a kernel bound (`location_scale` itself) has no graph yet.
_is_law(value) = value isa Union{RK._KernelObjectSkeleton,RK.KernelObjectSpec}
function _standardizes(law)
    spec = try
        RK._kernel_object_full_spec(law)
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
    any(r -> _calls(r.source, Laws._scaled_residual), spec.graph.recipes)
end
const STANDARDIZED = sort([name for name in names(Laws)
    if Base.isexported(Laws, name) && _is_law(getfield(Laws, name)) &&
       _standardizes(getfield(Laws, name))])

# Per law: its other parameters, the Distributions.jl law of an observation
# with location `m` and scale `s`, and the observation a real number stands for.
const CASES = Dict{Symbol,Any}(
    :normal => (extra = (), reference = (m, s) -> D.Normal(m, s), observe = identity),
    :cauchy => (extra = (), reference = (m, s) -> D.Cauchy(m, s), observe = identity),
    :laplace => (extra = (), reference = (m, s) -> D.Laplace(m, s), observe = identity),
    :logistic => (extra = (), reference = (m, s) -> D.Logistic(m, s), observe = identity),
    :student_t => (extra = (:nu => 4.0,), reference = (m, s) -> m + s * D.TDist(4.0),
        observe = identity),
    :lognormal => (extra = (), reference = (m, s) -> D.LogNormal(m, s), observe = exp),
)

# One log scale for every cell, summed and kept; and a log scale per cell.
for name in keys(CASES)
    law = GlobalRef(Laws, name)
    bound(scale) = Expr(:call, law, Expr(:parameters, Expr(:kw, :location, :mi),
        Expr(:kw, :log_scale, scale), (Expr(:kw, k, v) for (k, v) in CASES[name].extra)...))
    @eval begin
        @kernel $(Symbol(:summed_, name))(y::Vector{Float64}, mu::Vector{Float64}, t::Float64) = begin
            lp = plate(y, mu) do yi, mi
                $(bound(:t)).logpdf(yi)
            end
            total::Float64 = sum(lp)
            return total
        end
        @kernel $(Symbol(:kept_, name))(y::Vector{Float64}, mu::Vector{Float64}, t::Float64) = begin
            lp = plate(y, mu) do yi, mi
                $(bound(:t)).logpdf(yi)
            end
            return lp
        end
        @kernel $(Symbol(:rows_, name))(y::Vector{Float64}, mu::Vector{Float64}, t::Vector{Float64}) = begin
            lp = plate(y, mu, t) do yi, mi, ti
                $(bound(:ti)).logpdf(yi)
            end
            total::Float64 = sum(lp)
            return total
        end
    end
end
_kernel(kind, name) = getfield(@__MODULE__, Symbol(kind, :_, name))

include(joinpath(@__DIR__, "prepared_program_calls.jl"))
using .PreparedProgramCalls: calls_of as _calls_of, decides_representable as _decides_representable,
    reciprocals as _reciprocals

# A value under a comparison of `abs(t)` with the limit of the test of a log
# coordinate, with the limit the tails' formula compares it with, and with a
# limit the caller gives.
for (name, limit) in (:own => :(Laws._log_max_float()), :tails => :(2 * Laws._log_max_float()),
                      :given => :u)
    @eval @kernel $(Symbol(:limited_, name))(t::Float64, u::Float64) = begin
        inside::Bool = abs(t) <= $limit
        value::Float64 = exp(ifelse(inside, -t, 0.0)) + u
        return value
    end
end

# The ordinary reverse gradient in the locations and the shared log scale.
function _gradient(k, y, mu, t)
    dmu = zero(mu)
    dt = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(y),
        Enzyme.Duplicated(copy(mu), dmu), Enzyme.Active(t))[1][3]
    (dmu, dt)
end
# The same from the plate whose log scale differs by row, given `t` in every
# row: each row computes its own reciprocal and makes its own selection, so it
# is the reference that shares nothing.
function _row_gradient(k, y, mu, t)
    dmu, dt = zero(mu), zeros(length(y))
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active, Enzyme.Const(y),
        Enzyme.Duplicated(copy(mu), dmu), Enzyme.Duplicated(fill(t, length(y)), dt))
    (dmu, sum(dt))
end
_agrees(a, b; rtol) = isequal(a, b) || isapprox(a, b; rtol)

const REALS = [0.3, -0.2, 1.1, 2.5, -1.0, 0.7, 0.0]
const MU = [0.1, 0.0, 0.9, 2.0, -0.5, 0.7, -0.3]

# The largest log scale whose reciprocal scale is representable, and its two
# neighbours: the last value inside the range and the first outside it.
const EDGE = Laws._LOG_MAX_FLOAT
const INSIDE_EDGE = (prevfloat(EDGE), EDGE, -prevfloat(EDGE), -EDGE)
const OUTSIDE_EDGE = (nextfloat(EDGE), -nextfloat(EDGE))

@testset "the residual given its reciprocal scale" begin
    form = RK._rk_shared_part(Laws._scaled_residual)
    @test form.part === Laws._reciprocal_scale
    @test form.product.condition === Laws._representable_log_scale
    @test EDGE == log(floatmax(Float64))
    for t in (-709.0, -3.2, 0.0, 5.0, 709.0, INSIDE_EDGE...), d in (-2.5, 0.0, 1e-300, 3.0)
        @test Laws._representable_log_scale(t)
        @test Laws._reciprocal_scale(t) === exp(-t)
        # The method that takes the reciprocal computes no exponential: the
        # value is the product with whatever it is given.
        @test Laws._scaled_residual(d, t, 3.0) === d * 3.0
        @test Laws._scaled_residual(d, t, Laws._reciprocal_scale(t)) === Laws._scaled_residual(d, t)
        # Where the reciprocal is read it is the exponential itself, with the
        # exponential's own derivative: nothing is cut off at the range's end.
        @test Enzyme.autodiff(Enzyme.Reverse, Laws._reciprocal_scale, Enzyme.Active,
            Enzyme.Active(t))[1][1] === -exp(-t)
    end
    for t in (-710.0, 800.0, -800.0, 1500.0, -1500.0, Inf, -Inf, OUTSIDE_EDGE...),
            d in (-2.5, 0.0, 5e-324, 1e-300, 3.0)
        @test !Laws._representable_log_scale(t)
        @test isfinite(Laws._reciprocal_scale(t))
        @test isequal(Laws._scaled_residual(d, t, Laws._reciprocal_scale(t)), Laws._scaled_residual(d, t))
        # Outside the representable range the reciprocal is not read.
        @test isequal(Laws._scaled_residual(d, t, NaN), Laws._scaled_residual(d, t))
        @test Enzyme.autodiff(Enzyme.Reverse, Laws._reciprocal_scale, Enzyme.Active,
            Enzyme.Active(t))[1][1] == 0.0
    end
end

@testset "a program that writes the test out is read by its limit" begin
    written(name) = prepare_nonallocating(prepare(_kernel(:limited, name)), 0.2, 1.0)
    @test _decides_representable(written(:own)) == _reciprocals(written(:own)) == [0]
    for name in (:tails, :given)
        @test isempty(_decides_representable(written(name)))
        @test isempty(_reciprocals(written(name)))
    end
end

@testset "every law that standardizes by a log scale is covered" begin
    @test STANDARDIZED == sort!(collect(keys(CASES)))
end

@testset "$name: one reciprocal for the cells that share a log scale" for name in sort!(collect(keys(CASES)))
    reference = CASES[name].reference
    Y = CASES[name].observe.(REALS)
    for kind in (:summed, :kept), nonallocating in (false, true)
        # The non-allocating program writes the test of the log scale out as
        # the comparison it makes, where the ordinary program calls it.
        shared = prepare(_kernel(kind, name))
        nonallocating && (shared = prepare_nonallocating(shared, Y, MU, 0.2))
        # The reciprocal is computed outside every loop and no loop computes
        # it again, and the plate decides once, before its cells, whether the
        # reciprocal is representable: no cell selects.
        parts = _reciprocals(shared)
        @test !isempty(parts) && all(==(0), parts)
        @test isempty(_calls_of(Laws._scaled_residual, shared))
        decided = _decides_representable(shared)
        @test !isempty(decided) && all(==(0), decided)
        # The formula of the tails is the cell of the other arm alone.
        @test all(c -> first(c) > 0, _calls_of(Laws._standardized_logscale, shared))
    end
    k = prepare(_kernel(:summed, name))
    kept = prepare(_kernel(:kept, name))
    # Two references: the same plates without the simplifying passes (which
    # also take the shared reciprocal out of the sum), and the plate whose log
    # scale differs by row, where nothing is shared: each row computes its own
    # reciprocal and makes its own selection.
    literal = prepare(_kernel(:summed, name); simplify = false)
    kept_literal = prepare(_kernel(:kept, name); simplify = false)
    rows = prepare(_kernel(:rows, name))
    parts = _reciprocals(rows)
    @test !isempty(parts) && all(>(0), parts)
    decided = _decides_representable(rows)
    @test !isempty(decided) && all(>(0), decided)
    by_row(y, mu, t) = rows(y, mu, fill(t, length(y)))
    for t in (-3.0, 0.2, 5.0)
        expected = sum(D.logpdf.(reference.(MU, exp(t)), Y))
        @test k(Y, MU, t) ≈ expected rtol = 1e-12
        @test kept(Y, MU, t) ≈ D.logpdf.(reference.(MU, exp(t)), Y) rtol = 1e-12
        @test k(Y, MU, t) ≈ literal(Y, MU, t) rtol = 1e-13
        @test k(Y, MU, t) ≈ by_row(Y, MU, t) rtol = 1e-13
        g = _gradient(k, Y, MU, t)
        for reference_gradient in (_gradient(literal, Y, MU, t), _row_gradient(rows, Y, MU, t))
            @test g[1] ≈ reference_gradient[1] rtol = 1e-12
            @test g[2] ≈ reference_gradient[2] rtol = 1e-12
        end
    end
    # The ends of the representable range with the last float inside and the
    # first outside, and scales whose reciprocal is not representable, at and
    # off the location: there the plate's other arm keeps the formulas of
    # those tails. Value and derivative are those of both references at each.
    for t in (700.0, -700.0, 709.0, -709.0, INSIDE_EDGE..., OUTSIDE_EDGE..., 800.0, -800.0,
                1500.0, -1500.0),
            (y, mu) in ((Y, MU), (CASES[name].observe.([1.0, 1.0]), [1.0, 1.0]),
                        (CASES[name].observe.([1e-300, 0.0]), [0.0, 0.0]))
        v, vl = k(y, mu, t), literal(y, mu, t)
        @test _agrees(v, vl; rtol = 1e-13)
        @test _agrees(v, by_row(y, mu, t); rtol = 1e-13)
        @test all(_agrees.(kept(y, mu, t), kept_literal(y, mu, t); rtol = 1e-13))
        @test all(_agrees.(kept(y, mu, t), [by_row([yi], [mi], t) for (yi, mi) in zip(y, mu)];
            rtol = 1e-13))
        if isfinite(vl)
            g = _gradient(k, y, mu, t)
            for gl in (_gradient(literal, y, mu, t), _row_gradient(rows, y, mu, t))
                @test all(_agrees.(g[1], gl[1]; rtol = 1e-12))
                # The scale derivative sums one term of order one per cell,
                # and these can cancel (a Cauchy cell far in its tail against
                # one at its location: +1 - 2e-8 and -1), so the sum is
                # compared to the rounding of its terms, not of their total.
                @test isequal(g[2], gl[2]) ||
                    isapprox(g[2], gl[2]; rtol = 1e-12, atol = 8 * eps() * length(y))
            end
        end
    end
    @test k(Float64[], Float64[], -800.0) == 0.0
    @test _gradient(k, Float64[], Float64[], -800.0)[2] == 0.0

    # Log scales that differ by row.
    t = [-3.0, 0.2, 5.0, 0.0, 1.0, -1.0, 2.0]
    @test rows(Y, MU, t) ≈ sum(D.logpdf.(reference.(MU, exp.(t)), Y)) rtol = 1e-12
end

end
