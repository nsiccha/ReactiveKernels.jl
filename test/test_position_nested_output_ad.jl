module PositionNestedOutputADTests

using Test
using ReactiveKernels
using Enzyme

@kernel members(position, lengths) = begin
    result = plate(lengths, Ref(position)) do n, p
        fill(p * p, n, 1)
    end
    return result
end

loss(positions, reader, lengths) = sum(sum, reader(positions, lengths))

@testset "ordinary Reverse through array-valued position outputs" begin
    reader = vectorize(members; batched=:position)
    for lengths in ([2, 0, 3], [0, 0], [1, 7, 2, 3]), width in (1, 4)
        positions = [0.5 + 0.25i for i in 1:width]
        gradient = zero(positions)
        @test loss(positions, reader, lengths) ≈ sum(abs2, positions) * sum(lengths)
        Enzyme.autodiff(Enzyme.Reverse, loss, Enzyme.Active,
            Enzyme.Duplicated(positions, gradient), Enzyme.Const(reader), Enzyme.Const(lengths))
        @test gradient ≈ 2 .* positions .* sum(lengths)
    end
end

end
