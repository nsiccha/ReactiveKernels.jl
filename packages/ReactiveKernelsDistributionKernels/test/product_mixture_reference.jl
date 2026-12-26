# Used by `test_product_mixture.jl` and `test_zero_inflated_product_mixture.jl`.

# The exact log density of a product mixture, in 512-bit arithmetic: a
# log-sum-exp over the weighted component sums of `cell`, the log mass of one
# observation.
function product_mixture_logit_reference(cell, observed, args, weights)
    setprecision(BigFloat, 512) do
        scores = [log(big(weights[k])) +
            sum(cell(observed[i], map(a -> a[i, k], args)...)
                for i in eachindex(observed); init = big(0.0))
            for k in eachindex(weights)]
        top = maximum(scores)
        top == -Inf ? top : top + log(sum(exp(s - top) for s in scores))
    end
end

law_allocated(k::K, args::Vararg{Any,N}) where {K,N} = @allocated k(args...)
