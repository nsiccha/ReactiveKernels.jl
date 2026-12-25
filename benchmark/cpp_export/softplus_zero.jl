using ReactiveKernels, ReactiveKernelsCpp

@kernel bounded_softplus_jacobian(u::Float64, lower::Float64, upper::Float64) = begin
    result = log(upper - lower) - rk_log1pexp(-u) - rk_log1pexp(u)
end

length(ARGS) == 1 || error("usage: softplus_zero.jl OUTPUT_CPP")
write(only(ARGS), cpp_source(bounded_softplus_jacobian; want = :result,
    name = :bounded_transform, runtime = :portable))
