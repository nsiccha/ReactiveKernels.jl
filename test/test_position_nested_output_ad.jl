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

struct Reading{T}
    value::T
end

@kernel squared_reading(position::Float64) = begin
    result::Reading{Float64} = Reading(position * position)
end

function reading_loss(positions, reader)
    total = 0.0
    for entry in reader(positions)
        total += entry.value
    end
    total
end

@testset "ordinary Reverse through concrete object leaves" begin
    reader = vectorize(squared_reading; batched=:position)
    positions = [0.25, 0.75, -1.0]
    gradient = zero(positions)
    @test reading_loss(positions, reader) == sum(abs2, positions)
    Enzyme.autodiff(Enzyme.Reverse, reading_loss, Enzyme.Active,
        Enzyme.Duplicated(positions, gradient), Enzyme.Const(reader))
    @test gradient == 2 .* positions
end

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
