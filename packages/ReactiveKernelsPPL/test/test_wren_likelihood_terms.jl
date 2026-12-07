module WrenLikelihoodTermTests
using Test, ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren, rkppl_source
using WrenCore: WrenCore, @wren

# A Wren author need not import the target language's generated helpers.
module WrenOnly
using WrenCore: @wren
import WrenDists as WD

score(x, y) = -sum(abs2, x .- y)
@wren function likelihood_terms(y, offset, _wren_loglikelihood_1)
    x ~ WD.Normal()
    @addloglikelihood score(x, y)
    @addloglikelihood offset
    # A later authored binding also participates in name hygiene.
    _wren_loglikelihood_2 = x + _wren_loglikelihood_1
    @addloglikelihood -abs2(_wren_loglikelihood_2)
end
end
using .WrenOnly: likelihood_terms, score

@testset "explicit Wren likelihood contributions" begin
    @test !isdefined(WrenOnly, :LogDensity)
    sources = Expr[]
    programs = Expr[]
    for y in (Float64[], [0.4], [0.4, -0.1, 0.8, 0.2])
        model = likelihood_terms(y, -0.7, 0.2)
        source = rkppl_source(model)
        @test source == rkppl_source(model)
        push!(sources, source)
        definitions = [s.args[1] for s in source.args if Meta.isexpr(s, :(=), 2)]
        @test length(definitions) == length(unique(definitions))
        @test :_wren_loglikelihood_1 ∉ definitions
        # Each term reading `x` is a factor on its value, conditioned so it
        # counts in `likelihood` as in Wren; the data-only `offset` is an
        # observation already.
        bound = from_wren(model)
        @test count(f -> f.name in bound.conditioned, bound.factors) == 2
        built = build_kernel(bound)
        @test coordinate_names(built.layout) == [:x]
        push!(programs, Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
        queries = map(cut -> prepare_query(built, bound, cut),
            (:sampler, :prior, :likelihood, :pointwise))
        for x in (-0.3, 0.6)
            u = unconstrain(built.layout, (; x))
            joint, prior, likelihood, pointwise = map(q -> Base.invokelatest(q, u), queries)
            @test length(pointwise) == 3
            @test sum(values(pointwise)) ≈ likelihood rtol=1e-12
            expected_likelihood = score(x, y) - 0.7 - abs2(x + 0.2)
            reference = WrenCore.logjoint(model, WrenCore.VarNamedTuple(; x))
            @test joint ≈ reference rtol=1e-12
            @test likelihood ≈ expected_likelihood rtol=1e-12
            @test prior ≈ -0.5abs2(x) - 0.5log(2pi) rtol=1e-12
        end
    end
    @test all(==(first(sources)), sources)
    @test all(==(first(programs)), programs)
end
end
