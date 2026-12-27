module StraightRuleGraphTests
import ReactiveKernelsJAX
using Test, ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    _gamma_beyond_logpdf, _log1mexp_negexp, _standard_normal_logcdf

# A derivative rule's helpers are shared by every call site, so a source
# backend runs the rule's argument checks where it is called. It can do that
# for the checks that stand before every operation of a cut
# (`ReactiveKernelsJAX._jax_rule_entry_checks`). A cut with a lazy branch of its
# own is compiled as one region with the checks inside, and `jax_source` then
# refuses the rule under a condition that depends on data ("a throw that
# depends on data has no JAX translation"). The Gamma law's tail rule, the
# complementary log-log rule, the Normal log CDF's rule and `rk_expm1` are
# called under such conditions (a positive observation, an observed event), so
# their graphs are straight lines and their choices between forms are recorded
# functions.
@kernel straight_gamma_cells(xs::Vector{Float64}, t::Float64) = begin
    terms = plate(xs, Ref(t)) do x, s
        x > 0 ? (x == 1 ? s : _gamma_beyond_logpdf(x, 2.0, s, 0.0)) : -Inf
    end
    total = sum(terms)
end
@kernel straight_cloglog_cells(xs::Vector{Float64}, t::Float64) = begin
    terms = plate(xs, Ref(t)) do x, s
        x > 0 ? (x == 1 ? s : _log1mexp_negexp(s + x)) : -Inf
    end
    total = sum(terms)
end
@kernel straight_probit_cells(xs::Vector{Float64}, t::Float64) = begin
    terms = plate(xs, Ref(t)) do x, s
        x > 0 ? (x == 1 ? s : _standard_normal_logcdf(s + x)) : -Inf
    end
    total = sum(terms)
end
@kernel straight_expm1_cells(xs::Vector{Float64}, t::Float64) = begin
    terms = plate(xs, Ref(t)) do x, s
        x > 0 ? (x == 1 ? s : rk_expm1(s - x)) : -Inf
    end
    total = sum(terms)
end

@testset "rules called under a data condition have straight-line graphs" begin
    @testset "$name" for (name, rule, cells) in (
            ("the Gamma tail rule", _gamma_beyond_logpdf, straight_gamma_cells),
            ("the complementary log-log rule", _log1mexp_negexp, straight_cloglog_cells),
            ("the Normal log CDF's rule", _standard_normal_logcdf, straight_probit_cells),
            ("rk_expm1", rk_expm1, straight_expm1_cells))
        _, _, inputs, primal, cuts = typeof(rule).parameters
        @testset "every cut checks its arguments first" for spec in (primal, cuts...)
            @test length(ReactiveKernelsJAX._jax_rule_entry_checks(spec)) == length(inputs)
        end
        # Emission alone needs no Python.
        source = string(jax_source(cells; have = (:xs, :t), want = :total))
        @test occursin("def kernel", source)
    end
end
end
