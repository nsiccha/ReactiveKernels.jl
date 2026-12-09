using Distributions
using ReactiveKernels
using ReactiveKernelsPPL
using Test
import DifferentiationInterface
import Enzyme

# A function written inside a definition's call (`(i,) -> w[i]`, a `do`
# block, a generator) binds its own names, as in Julia: its parameters, the
# locals its body assigns and its iteration names are not model names, and
# only its free names are reads of the model. Lowering and the generated
# kernel always scoped them; binding's reference walk did not, so
# `bind_data` refused `s = apply_at(((i,) -> w[i]), w .* a, 3)` with
# "assignment references unknown name i" (snag rkppl-bind-data-d74c4966,
# BRM's operator `do` bodies). References below are Distributions.jl
# densities over the constrained draws.

module LambdaArgumentModels
using ReactiveKernels
ReactiveKernels.@kernel apply_at(f, x, n) = begin
    s = sum(f(i) * x[i] for i in 1:n; init = 0.0)
    return s
end
# A plain function taking a function, counting its evaluations.
const CALLS = Ref(0)
function counted_apply(f, x)
    CALLS[] += 1
    return sum(f(i) * x[i] for i in eachindex(x); init = 0.0)
end
total(v) = sum(v)
end
const _LA = LambdaArgumentModels

const _LA_BACKEND = DifferentiationInterface.AutoEnzyme(;
    mode = Enzyme.Reverse)
const _LA_W = [1.0, 2.0, 3.0]

function _la_build(ast; y = 0.5)
    cols = Dict{Symbol,Any}(:w => copy(_LA_W), :y => y)
    plan = lower_rkppl(ast, collect(keys(cols)); mod = _LA, conditioned = (:y,))
    bound = bind_data(plan, cols)
    return plan, bound, build_kernel(bound)
end

function _la_findiff(f, u; h = cbrt(eps(Float64)))
    g = similar(u, Float64)
    for i in eachindex(u)
        up = copy(u); up[i] += h
        dn = copy(u); dn[i] -= h
        g[i] = (f(up) - f(dn)) / (2h)
    end
    return g
end

# Value against `reference(θ)`, and the sampler's Enzyme Reverse gradient
# against finite differences of the same density.
function _la_check(ast, reference, u)
    _, bound, built = _la_build(ast)
    th = ReactiveKernelsPPL.constrain(built.layout, u)
    kern = prepare_query(built, bound, :likelihood)
    @test Base.invokelatest(kern, u) ≈ reference(th)
    q = prepare_sampler(built, bound, u; backend = _LA_BACKEND)
    sampler = prepare_query(built, bound, :sampler)
    v, g = Base.invokelatest(ReactiveKernels.ad_value_and_gradient!, q.ad,
        similar(u), u)
    @test v ≈ Base.invokelatest(sampler, u)
    @test isapprox(g, _la_findiff(x -> Base.invokelatest(sampler, x), u);
        rtol = 1e-5, atol = 1e-7)
    return bound, built
end

_la_ll(s) = logpdf(Normal(s, 1), 0.5)
const _LA_WW = sum(abs2, _LA_W)  # Σ w[i] * w[i]

@testset "lambda arguments: parameters are the lambda's own names" begin
    at = GlobalRef(_LA, :apply_at)
    scalar = (th -> _la_ll(_LA_WW * th.a), [0.3])
    array = (th -> _la_ll(sum(_LA_W .* th.z)), [0.3, -0.2, 0.4])
    cases = [
        # The reported spelling: a one-parameter tuple, a qualified head.
        (quote
            a ~ Normal(0, 1)
            s = LambdaArgumentModels.apply_at(((i,) -> w[i]), w .* a, 3)
            y ~ Normal(s, 1)
        end, scalar...),
        # A declared array parameter passed beside the lambda.
        (quote
            z[1:3] .~ Normal.(0, 1)
            s = apply_at(((i,) -> w[i]), z, 3)
            y ~ Normal(s, 1)
        end, array...),
        # A resolved `GlobalRef` head, as BRM emits it.
        (Expr(:block, :(a ~ Normal(0, 1)),
            Expr(:(=), :s, Expr(:call, at, :((i,) -> w[i]), :(w .* a), 3)),
            :(y ~ Normal(s, 1))), scalar...),
        (Expr(:block, :(z[1:3] .~ Normal.(0, 1)),
            Expr(:(=), :s, Expr(:call, at, :((i,) -> w[i]), :z, 3)),
            :(y ~ Normal(s, 1))), array...),
        # A bare parameter, a typed one, and a local the body assigns.
        (quote
            a ~ Normal(0, 1)
            s = apply_at(i -> w[i], w .* a, 3)
            y ~ Normal(s, 1)
        end, scalar...),
        (quote
            a ~ Normal(0, 1)
            s = apply_at((i::Int) -> w[i], w .* a, 3)
            y ~ Normal(s, 1)
        end, scalar...),
        (quote
            a ~ Normal(0, 1)
            s = apply_at(i -> (t = 2 * w[i]; t / 2), w .* a, 3)
            y ~ Normal(s, 1)
        end, scalar...),
        # Julia's `do` block is the same lambda as the first argument.
        (quote
            a ~ Normal(0, 1)
            s = apply_at(w .* a, 3) do i
                w[i]
            end
            y ~ Normal(s, 1)
        end, scalar...),
        # A lambda reading a parameter: the call stays in the graph.
        (quote
            a ~ Normal(0, 1)
            s = apply_at(((i,) -> a * w[i]), w, 3)
            y ~ Normal(s, 1)
        end, scalar...),
        # A `let` binds its names; its binding's value reads the model.
        (quote
            a ~ Normal(0, 1)
            s = total(let t = 2 * a; w .* w .* t ./ 2 end)
            y ~ Normal(s, 1)
        end, scalar...),
        # A generator in an argument binds its iteration name.
        (quote
            a ~ Normal(0, 1)
            s = total([w[j] * w[j] * a for j in 1:3])
            y ~ Normal(s, 1)
        end, scalar...),
    ]
    for (ast, reference, u) in cases
        _la_check(ast, reference, u)
    end
end

@testset "lambda arguments: a parameter named like a model name shadows it" begin
    # `(a,) -> w[a]` reads no parameter: its `a` is the lambda's. The call
    # reads data only, so binding evaluates it once and the kernel never
    # recomputes it, as for the same call with any other parameter name.
    for lambda in (:((a,) -> w[a]), :((i,) -> w[i]))
        ast = quote
            a ~ Normal(0, 1)
            s = counted_apply($lambda, w)
            y ~ Normal(s + a, 1)
        end
        _LA.CALLS[] = 0
        _, bound, built = _la_check(ast, th -> _la_ll(_LA_WW + th.a), [0.3])
        @test bound.columns[:s] == _LA_WW
        @test _LA.CALLS[] == 1
    end
end

@testset "lambda arguments: a free name the model does not define is refused" begin
    ast = quote
        a ~ Normal(0, 1)
        s = apply_at(((i,) -> v[i]), w .* a, 3)
        y ~ Normal(s, 1)
    end
    cols = Dict{Symbol,Any}(:w => copy(_LA_W), :y => 0.5)
    plan = lower_rkppl(ast, collect(keys(cols)); mod = _LA, conditioned = (:y,))
    err = try
        bind_data(plan, cols); nothing
    catch e
        e
    end
    @test err isa ContractValidationError
    @test occursin("unknown name v", sprint(showerror, err))
end
