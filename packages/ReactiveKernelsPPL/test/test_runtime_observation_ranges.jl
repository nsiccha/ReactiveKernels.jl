module RuntimeObservationRangeTests
using Test, ReactiveKernels, ReactiveKernelsPPL

normal(x, m, s) = -0.5abs2((x-m)/s) - log(s) - 0.5log(2pi)
const PROGRAM = quote
    a ~ Normal(0, 1)
    @plate for i in lo:hi
        y[i] ~ Normal(a + x[i], 1.2)
    end
end

@testset "runtime observation ranges retain their selected indices" begin
    bodies = (Expr[], Expr[])
    names = (:y, :x, :lo, :hi)
    unbound = lower_rkppl(PROGRAM, names; mod=@__MODULE__, conditioned=(:y,))
    for (lo, hi) in ((1, 0), (1, 1), (2, 4))
        data = (; y=[0.1, -0.2, 0.4, 0.6, 999.0],
            x=[0.2, 0.7, -0.3, 0.4, -999.0], lo, hi)
        saved = deepcopy(data)
        for (mode, plan) in enumerate((unbound, lower_rkppl(PROGRAM, data;
                mod=@__MODULE__, conditioned=(:y,))))
            bound = bind_data(plan, data)
            built = build_kernel(bound)
            @test bound.n_obs == length(lo:hi)
            query = prepare_query(built, bound, :sampler)
            for a in (-0.3, 0.5)
                expected = normal(a, 0, 1) +
                    sum((normal(data.y[i], a + data.x[i], 1.2) for i in lo:hi); init=0.0)
                @test Base.invokelatest(query, [a]) ≈ expected rtol=1e-12
            end
            push!(bodies[mode], Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
            @test data == saved
        end
    end
    @test all(group -> all(==(first(group)), group), bodies)
    @test_throws ContractValidationError bind_data(unbound,
        (; y=[0.1], x=[0.2], lo=1, hi=2))
end

@testset "an observation count from a destructured size stays data" begin
    ast = quote
        N, D = size(X)
        a ~ Normal(0, 1)
        @plate for i in 1:N
            y[i] ~ Normal(a, 1)
        end
    end
    plan = lower_rkppl(ast, (:X, :y); mod=@__MODULE__, conditioned=(:y,))
    bodies = Expr[]
    for n in (0, 1, 4)
        y = [0.2, -0.1, 0.3, 0.7, 999.0]
        bound = bind_data(plan, (; X=zeros(n, 2), y))
        built = build_kernel(bound)
        query = prepare_query(built, bound, :likelihood)
        @test Base.invokelatest(query, [0.4]) ≈
            sum((normal(y[i], 0.4, 1) for i in 1:n); init=0.0) rtol=1e-12
        @test bound.n_obs == n
        push!(bodies, Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
    end
    @test all(==(first(bodies)), bodies)
end
end
