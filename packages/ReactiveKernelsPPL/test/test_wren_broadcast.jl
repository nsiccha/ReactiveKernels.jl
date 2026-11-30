module WrenBroadcastTests

using ReactiveKernelsPPL
using ReactiveKernelsPPL: wren_source, to_wren, TranslationError
using WrenCore: WrenCore, @wren
using WrenDists: WrenDists
using Test

@wren function positive_draws(m)
    x ~ WrenCore.independent(WrenDists.HalfNormal.(m, 1.0))
end

# The user's Julia-broadcasting rule applies to each constructor, including
# constructors inside dotted wrappers. A wrapper's dot cannot turn
# `Normal(m, s)` into `Normal.(m, s)`.
@testset "Wren translation preserves inner constructor broadcasting" begin
    scalar = @rkppl begin
        x[1:n] .~ Normal(m, 1.0)
    end
    truncated = @rkppl begin
        x[1:n] .~ truncated.(Normal(m, 1.0), 0, Inf)
    end
    restricted = @rkppl begin
        x[1:n] .~ restricted.(Normal(m, 1.0), 0, Inf)
    end
    dotted = @rkppl begin
        x[1:n] .~ truncated.(Normal.(m, 1.0), 0, Inf)
    end

    for n in (1, 3)
        means = fill(0.2, n)
        @test_throws MethodError WrenDists.Normal(means, 1.0)
        for model in (scalar, truncated, restricted)
            @test_throws TranslationError wren_source(model(; n, m = means))
            @test wren_source(model(; n, m = 0.2)) isa Expr
        end
        for model in (scalar, truncated)
            observed(m) = ReactiveKernelsPPL.condition(model; n, m, x = fill(0.5, n))
            @test_throws TranslationError wren_source(observed(means))
            @test wren_source(observed(0.2)) isa Expr
        end

        # The valid dotted spelling translates and evaluates the same density.
        values = fill(0.5, n)
        translated = to_wren(dotted(; n, m = means))
        expected = WrenCore.logjoint(positive_draws(means),
            WrenCore.VarNamedTuple(; x = values))
        actual = WrenCore.logjoint(translated, WrenCore.VarNamedTuple(; x = values))
        @test actual ≈ expected
    end
end

end # module
