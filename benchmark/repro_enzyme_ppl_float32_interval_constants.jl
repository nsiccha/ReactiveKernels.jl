# Run in an environment with ReactiveKernelsPPL and Enzyme developed here:
#   julia --project=<environment> benchmark/repro_enzyme_ppl_float32_interval_constants.jl
#
# Direct Reverse of this query was rejected by Enzyme with
# EnzymeMutabilityException: the function argument cannot be proven readonly;
# the diagnostic identifies a float store into a PreparedKernel constants slot.
# Recorded in kb-consumer-compat command 1796055597695093413. This reproducer
# keeps the original Float32 scale and integer bounds, with no activity override.
# Public sampler API acceptance lives separately in
# packages/ReactiveKernelsPPL/test/test_location_scale_numeric_evidence.jl.
module ReproPPLFloat32IntervalConstants
using ReactiveKernelsPPL, Enzyme

const MODEL = @rkppl begin
    m ~ Normal(0.0, 10.0)
    y .~ interval_censored.(Normal.(m, s), hi)
end

bound = MODEL(; s = 1.25f0, hi = [1, 2, 3]) | (; y = [-1, 0, 2])
built = build_kernel(bound)
density = prepare_query(built, bound, :sampler)
u = unconstrain(built.layout, (; m = 0.2))
println("primal = ", density(u))
println("direct Reverse = ", Enzyme.gradient(Enzyme.Reverse, density, u))
end
