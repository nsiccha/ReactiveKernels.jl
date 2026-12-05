const LOWER = @rkppl begin
    @plate for i in eachindex(y)
        C[i] ~ LKJCholesky(K[i], eta[i])
        y[i] ~ Normal(C[i][2,2], 1)
    end
end
const UPPER = @rkppl begin
    @plate for i in eachindex(y)
        C[i] ~ LKJCholesky(K[i], eta[i], 'U')
        y[i] ~ Normal(C[i][2,2], 1)
    end
end
function fixture(model, widths)
    binding = model(; K=widths, eta=[1.5 + 0.1i for i in eachindex(widths)]) |
        (; y=[0.3 + 0.1i for i in eachindex(widths)])
    bound = binding isa StructuralPlan ? binding : bind_data(binding)
    built = build_kernel(bound)
    return (; bound, built)
end
