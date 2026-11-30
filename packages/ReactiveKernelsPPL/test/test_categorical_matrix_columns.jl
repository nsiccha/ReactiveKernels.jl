module CategoricalMatrixColumnTests
using Test, Distributions, ReactiveKernelsPPL

const PPL = ReactiveKernelsPPL

@testset "categorical matrix columns preserve constructor and lookup semantics" begin
    probabilities = [0.2 0.4; 0.3 0.1; 0.5 0.5]
    # Dense columns and a non-Matrix fallback both follow the native law.
    for P in (probabilities, view(probabilities, :, :))
        saved = copy(P)
        for j in axes(P, 2)
            column = PPL._ppl_categorical_column(P, j)
            for y in 0:4
                @test PPL._ppl_categorical_logdensity(y, P, column) ==
                    logpdf(Categorical(P[:, j]), y)
            end
        end
        @test P == saved
        @test_throws BoundsError PPL._ppl_categorical_column(P, 0)
        @test_throws BoundsError PPL._ppl_categorical_column(P, 3)
    end
    for bad in ([0.2, -0.1, 0.9], [0.2, 0.3, 0.4], [NaN, 0.0, 1.0])
        P = hcat([0.2, 0.3, 0.5], bad)
        saved = copy(P)
        @test_throws DomainError Categorical(P[:, 2])
        @test_throws DomainError PPL._ppl_categorical_column(P, 2)
        @test isequal(P, saved)
    end
end
end
