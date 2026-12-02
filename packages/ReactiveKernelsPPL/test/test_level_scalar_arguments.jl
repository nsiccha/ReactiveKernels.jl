# A model-level scalar prior argument is shared by all levels. This is the
# scalar-parameter path of the per-level lowering, distinct from a cell-local
# or a data argument whose shape is not proved by its declaration.
_lsa_nodes(x) = x isa Expr ? 1 + sum(_lsa_nodes, x.args; init = 0) :
    x isa LineNumberNode ? 0 : 1

@testset "per-level scalar prior arguments stay shared and live" begin
    program = quote
        a ~ Normal(0, 2)
        s ~ Exponential(1)
        @plate for k in levels(g)
            z[k] ~ Normal(a, s)
        end
        y .~ Normal.(z[g], 0.8)
    end
    plan = lower_rkppl(program, (:g, :y); conditioned = (:y,))
    bodies = Expr[]
    prepared_sizes = Int[]
    for n in (0, 2, 7)
        data = (; g = repeat(collect(1:n); inner = 2),
            y = [0.2sin(i) for i in 1:2n])
        saved = deepcopy(data)
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        query = prepare_query(built, bound, :sampler)
        oracle = w -> begin
            q = constrain(built.layout, w)
            logpdf(Normal(0, 2), q.a) + logpdf(Exponential(1), q.s) +
                sum((logpdf(Normal(q.a, q.s), v) for v in q.z); init = 0.0) +
                sum((logpdf(Normal(q.z[data.g[i]], 0.8), data.y[i])
                    for i in eachindex(data.y)); init = 0.0) + logjac(built.layout, w)
        end
        for (a, s) in ((0.2, 0.7), (-0.3, 1.4))
            u = unconstrain(built.layout, (; a, s, z = [0.1i - 0.2 for i in 1:n]))
            @test Base.invokelatest(query, u) ≈ oracle(u) rtol = 1e-12
            @test _check_gradient(built.spec, bound, u) ≈
                _findiff_grad(oracle, u) rtol = 1e-5 atol = 1e-7
        end
        @test data == saved
        push!(bodies, Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
        push!(prepared_sizes, _lsa_nodes(code_expr(query.kernel)))
    end
    # Increasing the data's level count changes runtime inputs, not emitted
    # bodies (CONTRIBUTING: data-dependent iteration and runtime sizes).
    @test bodies[2] == bodies[3]
    # Prepared-code inventories are diagnostic: backend simplifications may
    # differ by shape without replicating the authored loop.
    @info "per-level scalar prepared-code sizes" level_counts = (0, 2, 7) prepared_sizes
end
