using DifferentiationInterface, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test
using LogExpFunctions: log1pexp, logistic
using SpecialFunctions: loggamma

# A sampler's density runs the reductions its gradient runs (todo
# ReactiveKernels:flatppl-gap:density-kernel/1l11ff9). On three model shapes
# the density had become slower than its own gradient:
# - Normal rows over a positive scale: the law's lazy zero-scale denominator
#   computed `exp(-u)` in every row; it is now computed once before the rows,
#   and the rows run in the copy that reads it where it is finite
#   (`_rk_div_by_unit_scale`). No row branches on that: a branch per row made
#   Enzyme's reverse, and so the gradient, slower than before.
# - Bernoulli-logit rows whose bound covariates repeat: the grouped cell's
#   count weight kept the cell's softplus scalar; the cell is vector code again.
# - Binomial-logit rows on a vector parameter: the nonallocating density
#   applied the vector softplus through Base's broadcast loop over the
#   parameter's view, which stays scalar and so ran it at twice the cost of
#   the source's softplus; the loop now reads the view at its own index
#   (`ReactiveKernels._materialize_direct!`) and is vector code. The gradient
#   keeps the vector softplus's authored partial.
module DensityKernelReductions

using DifferentiationInterface, Enzyme, ReactiveKernels, ReactiveKernelsPPL
const RK = ReactiveKernels
const backend = AutoEnzyme(; mode = Enzyme.Reverse)

function sampler(source, data, u; conditioned = (:y,), nonallocating)
    plan = bind_data(lower_rkppl(source, data; conditioned, mod = @__MODULE__), data)
    built = Base.invokelatest(build_kernel, plan)
    q = Base.invokelatest(prepare_sampler, built, plan, u; backend, nonallocating,
                          native_forward_batch = false)
    (; q, layout = built.layout)
end

program(q) = Base.remove_linenums!(deepcopy(RK.code_expr(q.kernel)))

# Whether `x` names ReactiveKernels' `name`: a program holds a function as a
# reference or as the function itself.
refers(x, name::Symbol) = x == GlobalRef(RK, name) || x === getglobal(RK, name)

# Calls of `name` in `ast`: each one's argument count and loop depth. A
# plate's work is a `_PlateProgram` holding its own program.
function calls(ast, name::Symbol)
    found = Tuple{Int,Int}[]
    function visit(ex, depth)
        ex isa RK._PlateProgram && return visit(ex.ast, depth)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        ex.head === :call && refers(first(ex.args), name) &&
            push!(found, (length(ex.args) - 1, depth))
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), ex.args)
    end
    visit(ast, 0)
    found
end

# Whether the program applies a vector softplus anywhere: called in a cell
# or passed to a broadcast, as the printed program shows.
vector_softplus(ast) = occursin(r"\b_vector_(rk_)?log1pexp\b", string(ast))

# `n` points from `a` to `b`; one point is their midpoint.
spread(a, b, n) = n == 1 ? [(a + b) / 2] : collect(range(a, b; length = n))

value_and_gradient(q, u) = begin
    g = similar(u)
    v, _ = Base.invokelatest(sampler_value_and_gradient!, q, g, u)
    v, g
end

end

@testset "the program queries see a function in each form a program holds it" begin
    D = DensityKernelReductions
    softplus = ReactiveKernels._vector_log1pexp
    for f in (GlobalRef(ReactiveKernels, :_vector_log1pexp), softplus)
        # The loop is a plate's, held as its own program.
        loop = Expr(:for, Expr(:(=), :i, :xs), Expr(:call, f, :i, :i))
        ast = Expr(:block, Expr(:(=), :a, Expr(:call, f, :x)),
            ReactiveKernels._PlateProgram(Expr(:block, loop), nothing, false))
        @test D.calls(ast, :_vector_log1pexp) == [(1, 0), (2, 1)]
        @test isempty(D.calls(ast, :_vector_rk_log1pexp))
        @test D.vector_softplus(ast)
        @test D.vector_softplus(Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), f, :x))
    end
    @test !D.vector_softplus(:(log1pexp.(x) .+ rk_log1pexp(y)))
end

@testset "a Normal law's reciprocal scale runs once before its rows" begin
    D = DensityKernelReductions
    source = quote
        a ~ Normal(0, 3)
        b ~ Normal(0, 2)
        s ~ restricted(Flat(), 0, Inf)
        mu = a .+ b .* x
        y .~ Normal.(mu, s)
    end
    # The posterior and its gradient in (a, b, log s), in BigFloat.
    function oracle(a, b, logs, x, y)
        a, b, logs = big(a), big(b), big(logs)
        s = exp(logs)
        z = (big.(y) .- (a .+ b .* big.(x))) ./ s
        half_log_2pi = log(2 * big(pi)) / 2
        value = sum(-z .^ 2 ./ 2 .- logs .- half_log_2pi; init = big(0.0)) -
            (a / 3)^2 / 2 - log(big(3)) - half_log_2pi -
            (b / 2)^2 / 2 - log(big(2)) - half_log_2pi + logs
        da = sum(z ./ s; init = big(0.0)) - a / 9
        db = sum(z .* big.(x) ./ s; init = big(0.0)) - b / 4
        dlogs = sum(z .^ 2 .- 1; init = big(0.0)) + 1
        Float64(value), Float64.((da, db, dlogs))
    end
    for n in (1, 7, 62), nonallocating in (false, true)
        x = D.spread(-1.0, 1.0, n)
        y = 0.2 .+ 0.7 .* x .+ 0.1 .* sin.(1:n)
        data = Dict{Symbol,Any}(:x => x, :y => y)
        s0 = D.sampler(source, data, zeros(3); nonallocating)
        # The layout's coordinate of each of (a, b, log s).
        order = round.(Int, unconstrain(s0.layout, (; a = 1.0, b = 2.0, s = exp(3.0))))
        @test sort(order) == [1, 2, 3]
        ast = D.program(s0.q)
        # One reciprocal before the rows, and the choice of the rows' copy
        # there too; every row of the copy where it is finite reads it.
        scales = D.calls(ast, :_rk_div_by_unit_scale)
        @test !isempty(scales) && all(c -> c[2] == 0, scales)
        copies = D.calls(ast, :_rk_part_ok)
        @test !isempty(copies) && all(c -> c[2] == 0, copies)
        divisions = D.calls(ast, :_rk_div_by_unit_of)
        @test !isempty(divisions) && all(c -> c[1] == 5, divisions)
        for (a, b, s) in ((0.1, 0.5, 0.7), (-1.3, 2.0, 0.05), (0.4, -0.2, 30.0))
            u = unconstrain(s0.layout, (; a, b, s))
            value, gradient = oracle(a, b, log(s), x, y)
            @test Base.invokelatest(s0.q, u) ≈ value rtol = 1e-12
            v, g = D.value_and_gradient(s0.q, u)
            @test v ≈ value rtol = 1e-12
            @test g ≈ collect(gradient)[order] rtol = 1e-10
        end
    end
end

@testset "grouped Bernoulli-logit rows keep a vector softplus" begin
    D = DensityKernelReductions
    source = quote
        coef[1:2] .~ Flat()
        eta = coef[1] .* x .+ coef[2] .* z
        y .~ BernoulliLogit.(eta)
    end
    function oracle(c, x, z, y)
        eta = c[1] .* x .+ c[2] .* z
        value = sum(ifelse.(y, -log1pexp.(-eta), -log1pexp.(eta)); init = 0.0)
        r = y .- logistic.(eta)
        value, [sum(r .* x; init = 0.0), sum(r .* z; init = 0.0)]
    end
    vector = ReactiveKernels._vector_doubles() >= 4
    # One row; twelve rows, each distinct; ninety-six rows with twelve distinct.
    for (x, z, y) in (([0.5], [-0.2], [true]),
                      (collect(range(-1.0, 2.0; length = 12)), collect(range(0.8, -0.3; length = 12)),
                       repeat(Bool[true, false, false], 4)),
                      (repeat([-1.0, 0.0, 0.5, 2.0], 24), repeat([0.3, -0.2, 0.8], 32),
                       repeat(Bool[true, false, false], 32))),
        nonallocating in (false, true)
        data = Dict{Symbol,Any}(:x => x, :z => z, :y => y)
        s0 = D.sampler(source, data, zeros(2); nonallocating)
        order = round.(Int, unconstrain(s0.layout, (; coef = [1.0, 2.0])))
        @test sort(order) == [1, 2]
        ast = D.program(s0.q)
        grouped = occursin("multiplicity", string(ast))
        @test grouped == (length(x) == 96)
        length(x) > 1 && @test D.vector_softplus(ast) == vector
        for c in ([-0.3, 0.2], [1.7, -2.4], [0.0, 0.0])
            u = zeros(2); u[order] = c
            value, gradient = oracle(c, x, z, y)
            @test Base.invokelatest(s0.q, u) ≈ value rtol = 1e-12
            v, g = D.value_and_gradient(s0.q, u)
            @test v ≈ value rtol = 1e-12
            @test g[order] ≈ gradient rtol = 1e-10 atol = 1e-12
        end
    end
end

@testset "a softplus over a parameter view keeps the vector softplus" begin
    D = DensityKernelReductions
    source = quote
        center ~ Normal(0, 3)
        variance ~ InverseGamma(2, 1)
        scale = sqrt(variance)
        effect[axes(y, 1)] .~ Normal.(center, scale)
        y .~ BinomialLogit.(trials, effect)
    end
    lchoose(n, k) = loggamma(n + 1.0) - loggamma(k + 1.0) - loggamma(n - k + 1.0)
    vector = ReactiveKernels._vector_softplus_twin(log1pexp) !== nothing
    # The posterior and its gradient in (center, log variance, effect...).
    function oracle(c, logv, e, trials, y)
        v = exp(logv)
        d = e .- c
        value = -(c / 3)^2 / 2 - log(3.0) - log(2pi) / 2 +
            (-loggamma(2.0) - 3logv - 1 / v) + logv +
            sum(-d .^ 2 ./ (2v) .- logv / 2 .- log(2pi) / 2; init = 0.0) +
            sum(lchoose.(trials, y) .+ y .* e .- trials .* log1pexp.(e); init = 0.0)
        dc = -c / 9 + sum(d; init = 0.0) / v
        dlogv = -3 + 1 / v + 1 + sum(d .^ 2 ./ (2v) .- 0.5; init = 0.0)
        de = -d ./ v .+ y .- trials .* logistic.(e)
        value, vcat(dc, dlogv, de)
    end
    for (trials, y) in (([30], [4]),
                        ([25, 140, 70, 310, 160, 45, 220, 95, 105, 60, 270, 190],
                         [2, 12, 5, 27, 10, 3, 17, 6, 9, 4, 22, 13])),
        nonallocating in (false, true)
        J = length(y)
        data = Dict{Symbol,Any}(:trials => trials, :y => y)
        s0 = D.sampler(source, data, zeros(J + 2); nonallocating)
        # The layout's coordinate of each of (center, log variance, effect...).
        order = round.(Int, unconstrain(s0.layout,
            (; center = 1.0, variance = exp(2.0), effect = collect(3.0:J+2))))
        @test sort(order) == 1:J+2
        ast = D.program(s0.q)
        @test occursin("log1pexp", string(ast))
        # Only a nonallocating program materializes the broadcast by itself.
        J > 1 && @test D.vector_softplus(ast) == (vector && nonallocating)
        for (c, logv, e) in ((0.3, log(0.5), D.spread(-2.6, -1.9, J)),
                             (-1.0, log(2.0), D.spread(1.5, -0.5, J)))
            u = unconstrain(s0.layout, (; center = c, variance = exp(logv), effect = e))
            value, gradient = oracle(c, logv, e, trials, y)
            @test Base.invokelatest(s0.q, u) ≈ value rtol = 1e-12
            v, g = D.value_and_gradient(s0.q, u)
            @test v ≈ value rtol = 1e-12
            @test g ≈ gradient[order] rtol = 1e-10
        end
    end
end
