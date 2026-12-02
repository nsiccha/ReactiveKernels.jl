# NamedTuple field labels are neither captured values nor local bindings.
# Scan history uses these tuples for its named seed buffers and step results;
# authored cell values must obey the same Julia scoping rules.
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
using DifferentiationInterface, Enzyme

_cnt_nodes(x) = x isa Expr ? 1 + sum(_cnt_nodes, x.args; init = 0) :
    x isa LineNumberNode ? 0 : 1

@testset "cell NamedTuple fields capture their values" begin
    programs = [quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            row = (center=a .* x[i], scale=0.8)
            y[i] .~ Normal.(row.center, row.scale)
        end
    end, quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            rows = map(v -> (a=a*v,), x[i])
            mu = [v.a for v in rows]
            y[i] .~ Normal.(mu, 0.8)
        end
    end]
    for program in programs
        plan = lower_rkppl(program, (:x, :y); conditioned = (:y,))
        bodies = Expr[]
        prepared_sizes = Int[]
        for lengths in (Int[], [0, 2], [1, 0, 4, 7])
            data = (; x = [[0.2sin(i+j) for j in 1:n] for (i,n) in enumerate(lengths)],
                y = [[0.1cos(i+j) for j in 1:n] for (i,n) in enumerate(lengths)])
            saved = deepcopy(data)
            bound = bind_data(plan, data)
            built = build_kernel(bound)
            sampler = prepare_sampler(built, bound, [0.2];
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            oracle = u -> logpdf(Normal(), u[1]) +
                sum((sum(logpdf.(Normal.(u[1] .* data.x[i], 0.8), data.y[i]); init = 0.0)
                    for i in eachindex(data.y)); init = 0.0)
            for a in (0.2, -0.3)
                u = [a]
                value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
                h = cbrt(eps(Float64))
                fd = (oracle([a+h]) - oracle([a-h])) / (2h)
                @test value ≈ oracle(u) rtol = 1e-12
                @test only(gradient) ≈ fd rtol = 1e-5 atol = 1e-7
            end
            @test data == saved
            push!(bodies, Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
            push!(prepared_sizes, _cnt_nodes(code_expr(sampler.kernel)))
        end
        @test bodies[2] == bodies[3]
        @info "NamedTuple cell prepared-code sizes" cell_lengths = (Int[], [0, 2], [1, 0, 4, 7]) prepared_sizes
    end
end
