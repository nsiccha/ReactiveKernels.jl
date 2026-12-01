# Exact authored announcement models and independent comparison fixtures.
# Source: https://juliabayes.org/previews/PR70/news/posts/2026-12-01-announcing-wren/
module WrenAnnouncementModels
using WrenCore: WrenCore, @wren
using WrenDists: Normal, Categorical
using LogExpFunctions: softmax

@wren function mnist_naive(X, y, C)
    N, D = size(X)
    @iid W ~ Normal() size=(C-1, D)
    @iid b ~ Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax(logits; dims=1)
    for i in 1:N
        y[i] ~ Categorical(probabilities[:, i])
    end
end

@wren function mnist_batch(X, y, C)
    N, D = size(X)
    @iid W ~ Normal() size=(C-1, D)
    @iid b ~ Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax(logits; dims=1)
    @batch for i in 1:N
        y[i] ~ Categorical(probabilities[:, i])
    end
end

@wren function mnist_manual(X, y, C)
    N, D = size(X)
    @iid W ~ Normal() size=(C-1, D)
    @iid b ~ Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax(logits; dims=1)
    @addloglikelihood sum(log, probabilities[y .+ C .* (0:(N-1))])
end

@wren function mnist_batch_tracked(X, y, C)
    N, D = size(X)
    @iid W ~ Normal() size=(C-1, D)
    @iid b ~ Normal() size=(C-1)
    nonref_logits = W * X' .+ b
    ref_logits = zeros(eltype(nonref_logits), 1, N)
    logits = vcat(ref_logits, nonref_logits)
    probabilities = softmax(logits; dims=1)
    @batch for i in 1:N
        y[i] ~ Categorical(probabilities[:, i])
    end
    @track accuracy = sum(map(argmax, eachcol(probabilities)) .== y) / N
end

const MODELS = (mnist_naive, mnist_batch, mnist_manual, mnist_batch_tracked)

function fixture(n, d, c)
    X = reshape(sin.(collect(1.0:n*d)), n, d)
    y = [mod(i, c) + 1 for i in 1:n]
    W = reshape(0.2cos.(collect(1.0:(c-1)*d)), c-1, d)
    b = 0.1sin.(collect(1.0:c-1))
    return (; X, y, W, b, c)
end

# Independent multinomial-logit derivative, with standard-normal priors.
function reference_gradient(f)
    p = softmax(vcat(zeros(1, length(f.y)), f.W * f.X' .+ f.b); dims=1)
    residual = [Float64(f.y[i] == k) - p[k, i]
        for k in 2:f.c, i in eachindex(f.y)]
    return (; W = residual * f.X - f.W,
        b = vec(sum(residual; dims=2)) - f.b)
end

end
