using DifferentiationInterface: AutoEnzyme, gradient
using Distributions: Bernoulli, BetaBinomial, Binomial, Cauchy, Dirichlet, Exponential,
    Geometric, InverseGamma, Laplace, LKJCholesky, Logistic, LogNormal,
    MvNormal, NegativeBinomial, Normal, Poisson,
    TDist, Uniform, Weibull, cdf, logpdf, quantile
import Enzyme
using LinearAlgebra: Cholesky, LowerTriangular, Symmetric, cholesky, norm
using LogExpFunctions: log1pexp
using ReactiveKernels: @kernel, KernelObjectSpec, KernelSpec, ad_gradient, canon_id, code_expr,
    explain, extract, plan, plate, prepare, prepare_ad
import ReactiveKernels
using ReactiveKernelsDistributionKernels: DistributionKernelSources
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    LOCATION_SCALE_SOURCE,
    standard_normal, standard_cauchy, standard_laplace, standard_student_t,
    standard_logistic, location_scale, student_t,
    BERNOULLI_KERNEL_SOURCE, LOGNORMAL_KERNEL_SOURCE,
    EXPONENTIAL_KERNEL_SOURCE, GEOMETRIC_KERNEL_SOURCE, UNIFORM_KERNEL_SOURCE,
    MVNORMAL_KERNEL_SOURCE, AR1_KERNEL_SOURCE,
    CATEGORICAL_LOGIT_KERNEL_SOURCE, CATEGORICAL_LOGIT_REF_KERNEL_SOURCE,
    BETA_BINOMIAL_KERNEL_SOURCE,
    INVERSE_GAMMA_KERNEL_SOURCE, DIRICHLET_KERNEL_SOURCE,
    LKJ_CORR_CHOLESKY_KERNEL_SOURCE,
    NEGATIVE_BINOMIAL_KERNEL_SOURCE,
    WEIBULL_KERNEL_SOURCE,
    ZERO_INFLATED_BINOMIAL_KERNEL_SOURCE,
    normal, cauchy, laplace, logistic, bernoulli, binomial, poisson, lognormal,
    exponential, geometric, uniform, mvnormal, ar1,
    categorical_logit, categorical_logit_ref,
    negative_binomial2, beta_binomial, negative_binomial, weibull,
    inverse_gamma, dirichlet, lkj_corr_cholesky, zero_inflated_poisson,
    zero_inflated_binomial,
    NORMAL_LOGDENSITY, CAUCHY_LOGDENSITY, LAPLACE_LOGDENSITY
using Test

# Arguments choose files and parts of them, as `packages/ReactiveKernels/test/run_files.jl` explains:
#     julia --project=packages packages/test.jl ReactiveKernelsDistributionKernels test_hmm.jl
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "run_files.jl"))

const FILES = [
    "test_laws.jl",
    "test_bernoulli_shared_softplus.jl",
    "test_binomial_logit_kernel.jl",
    "test_student_kernel.jl",
    "test_enzyme_rules.jl",
    "test_rk_beta_inc.jl",
    "test_logtails.jl",
    "test_positive_families.jl",
    "test_distribution_parameter_failure.jl",
    "test_gamma_logtails.jl",
    "test_gamma_binding.jl",
    "test_product_mixture.jl",
    "test_bound_binomial_mixture.jl",
    "test_zero_inflated_product_mixture.jl",
    "test_product_mixture_rows.jl",
    "test_bernoulli_mixture_counts.jl",
    "test_hmm.jl",
    "test_icar.jl",
    "test_tail_boundaries.jl",
    "test_lognormal_moments.jl",
    "test_lognormal_docs_source.jl",
    "test_dirichlet_multinomial.jl",
    "test_multinomial.jl",
    "test_chinese_restaurant_process.jl",
    "test_js_source.jl",
    "test_flatppl_law.jl",
    "test_law_docs.jl",
    "test_shared_log_scale.jl",
    "test_bound_counts.jl",
    "test_bound_with_both_coordinates.jl",
    "test_beta_binomial_logrising.jl",
    "test_gamma_increments.jl",
    "test_cauchy_tail.jl",
    "test_straight_rule_graphs.jl",
    "test_probit_inputs.jl",
    "test_cpp_nb2.jl",
    "test_nb2_real_observations.jl",
    "test_cpp_cdfs.jl",
    "test_cpp_half_priors.jl",
    "test_cpp_link_scale_laws.jl",
    "test_beta_binomial_jax.jl",
    "test_beta_ends_exported.jl",
]

let options = RunFiles.options(ARGS), chosen = RunFiles.shard(RunFiles.choose(ARGS, FILES; dir = @__DIR__), options.shard)
    RunFiles.report("queued", chosen)
    RunFiles.run("ReactiveKernelsDistributionKernels", chosen; options.stop)
end
