using ReactiveKernels, ReactiveKernelsCpp, ReactiveKernelsDistributionKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: negative_binomial2

@kernel owned_nb2_reverse(q::Vector{Float64}, observed::Vector{Int64}) = begin
    mu = exp(q[1])
    phi = exp(q[2])
    terms = plate(observed) do y
        negative_binomial2(mu,phi).logpdf(y)
    end
    result = sum(terms)
end

length(ARGS) == 1 || error("usage: nb2_reverse.jl OUTPUT_CPP")
write(only(ARGS),cpp_source(owned_nb2_reverse;want=:result,name=:owned_nb2,runtime=:portable))
