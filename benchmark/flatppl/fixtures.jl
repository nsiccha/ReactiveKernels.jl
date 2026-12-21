# Synthetic regression workloads. Parameters, data and the recurrence live
# only here. Both the native sampler and the exporter read this same model.
function fixture(kind, n; levels=3, width=1.1, offset=0.15)
    x, y = sin.(1:n), cos.(1:n)
    common = (; x, center=0.1, width, noise=0.7)
    body, data, bindings = if kind == :captured
        helper = RK.compile_helper(:(saturate(x, a, b) = a + b * tanh(x + offset));
                                   mod=@__MODULE__, bindings=(; offset))
        (quote
            a ~ Normal(center, width)
            b ~ Exponential(width)
            mu = helper.(x, a, b)
            y .~ Normal.(mu, noise)
        end, common, (; helper))
    elseif kind == :plate
        g = [mod(i, levels) + 1 for i in 1:n]
        (quote
            a ~ Normal(center, width)
            b[1:k] .~ Normal.(center, width)
            @plate for i in eachindex(x)
                mu[i] = a + x[i] * b[g[i]]
            end
            y .~ Normal.(mu, noise)
        end, (; common..., g, k=levels), (;))
    elseif kind == :scan
        (quote
            a ~ Normal(center, width)
            b ~ Normal(center, width)
            @scan begin
                mu[1] = a
                for t in 2:length(x)
                    mu[t] = b * mu[t-1] + x[t]
                end
            end
            y .~ Normal.(mu, noise)
        end, common, (;))
    else
        throw(ArgumentError("unknown fixture $kind"))
    end
    model = P.RKPPLModel(body; mod=@__MODULE__, bindings)
    plan = model(; data...) | (; y)
    P.build_kernel(plan), plan
end

function cases()
    [(; name="$(kind)_$n", kind, n, options)
     for (kind, small) in ((:captured, 1), (:plate, 3), (:scan, 2))
     for (n, options) in ((small, (; levels=2)),
                          (23, (; levels=5, width=0.8, offset=-0.4)))]
end
