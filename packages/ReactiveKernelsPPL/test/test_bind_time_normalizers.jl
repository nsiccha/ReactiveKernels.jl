module BindTimeNormalizerTests
# A law's normalizer over bound data is computed once when the data is bound:
# a count likelihood's binomial coefficient and a Beta prior's beta function
# beside their validity checks, and a Student-t normalizer over degrees of
# freedom shared by every cell of an array prior.
using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels,
      ReactiveKernelsPPL, Test

const backend = AutoEnzyme(; mode = Enzyme.Reverse)

expression_text(x) = sprint(print, Base.remove_linenums!(deepcopy(x)))
# The program, and the arms of each branch it calls: a `~` statement's density
# behind its validity check can be a branch callable whose arms are lowered
# apart from the program, so its normalizer is written there.
function program(q)
    k = q.kernel
    arms = (expression_text(code_expr(spec)) for c in k.callables
            if c isa ReactiveKernels._KernelBranch
            for spec in (c.then_spec, c.else_spec) if spec !== nothing)
    join((expression_text(code_expr(k)), arms...), '\n')
end
special_calls(q) = count(f -> occursin(f, program(q)), ("loggamma", "logbeta", "logabsgamma"))
expression_size(x::Expr) = 1 + sum(expression_size, x.args; init = 0)
expression_size(x) = 1

# One sampler per binding, with its value and gradient at each point.
function evaluations(model, points)
    built = build_kernel(model)
    q = prepare_sampler(built, model, first(points); backend)
    q, map(points) do u
        g = zeros(length(u))
        value, _ = sampler_value_and_gradient!(q, g, u)
        @test q(u) == value
        (u, value, g)
    end
end

logistic(u) = inv(1 + exp(-u))

@testset "a count likelihood and its Beta prior" begin
    counts = @rkppl begin
        theta ~ Beta(a, 1)
        k ~ Binomial(n, theta)
    end
    compiled_types = Any[]
    for (n, k, a) in ((10, 3, 1.0), (20, 7, 2.5), (0, 0, 1.0))
        q, results = evaluations(counts(; n, a) | (; k), ([0.2], [-1.5]))
        push!(compiled_types, typeof(q.kernel.f))
        @test special_calls(q) == 0
        for (u, value, g) in results
            theta = logistic(only(u))
            @test value ≈ logpdf(Binomial(n, theta), k) + logpdf(Beta(a, 1), theta) +
                          log(theta) + log1p(-theta)
            @test only(g) ≈ (k + a) * (1 - theta) - (n - k + 1) * theta
        end
    end
    @test all(==(first(compiled_types)), compiled_types)
    # A Beta prior over parameters keeps its normalizer in the program.
    shapes = @rkppl begin
        a ~ LogNormal(0, 1)
        theta ~ Beta(a, 1)
        k ~ Binomial(n, theta)
    end
    q, ((_, value, _),) = evaluations(shapes(; n = 10) | (; k = 3), ([0.1, 0.2],))
    @test special_calls(q) > 0
    a, theta = exp(0.1), logistic(0.2)
    @test value ≈ logpdf(LogNormal(0, 1), a) + 0.1 + logpdf(Beta(a, 1), theta) +
                  log(theta) + log1p(-theta) + logpdf(Binomial(10, theta), 3)
end

@testset "a Student-t array prior with shared degrees of freedom" begin
    scales = @rkppl begin
        lambda[1:K] .~ restricted.(StudentT.(nu, 0, 1), 0, Inf)
    end
    reference(nu, u) = sum(x -> logpdf(TDist(nu), exp(x)) + x, u; init = 0.0)
    derivative(nu, u) = 1 - (nu + 1) * exp(2u) / (nu + exp(2u))
    structures = Int[]
    compiled_types = Any[]
    for (nu, K) in ((3.0, 5), (3.0, 50), (7.5, 1), (3.0, 0))
        points = ([0.4 * sin(i) for i in 1:K], [-0.3 * cos(i) for i in 1:K])
        q, results = evaluations(scales(; K, nu), points)
        @test special_calls(q) == 0
        if K in (5, 50)
            expr = Base.remove_linenums!(deepcopy(code_expr(q.kernel)))
            push!(structures, expression_size(expr))
            push!(compiled_types, typeof(q.kernel.f))
            @test occursin("for ", sprint(print, expr))
        end
        for (u, value, g) in results
            @test value ≈ reference(nu, u)
            @test g ≈ derivative.(nu, u)
        end
    end
    # Increasing the live plate extent retains iteration in RK's emitted
    # primal instead of copying its cell body for each data element.
    @test structures[1] == structures[2]
    @test compiled_types[1] === compiled_types[2]
    # Degrees of freedom that are a parameter keep the normalizer.
    free = @rkppl begin
        nu ~ LogNormal(1, 0.5)
        lambda[1:K] .~ restricted.(StudentT.(nu, 0, 1), 0, Inf)
    end
    u = [log(3.0), -0.5, 0.25]
    q, ((_, value, _),) = evaluations(free(; K = 2), (u,))
    @test special_calls(q) > 0
    @test value ≈ logpdf(LogNormal(1, 0.5), 3.0) + log(3.0) + reference(3.0, u[2:3])
end

end
