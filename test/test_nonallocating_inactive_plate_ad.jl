# Runs through `test/run_nonallocating_integration.jl`: it needs the
# unregistered MutatingFunctions weak dependency.
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

# No active input reaches this plate, so the gradient program runs it as a call
# of its own instead of through a reused buffer. The cell's type is undeclared:
# the call takes it from the operands, at run time.
module InactivePlateFixture
using ReactiveKernels
passes(coordinate) = coordinate
function total_of(cells)
    total = 0.0
    for cell in cells, x in cell
        total += x
    end
    total
end
@kernel passed(z::AbstractVector{Float64}, coordinates::Vector{Vector{Float64}}) = begin
    field = plate(coordinates) do coordinate
        passes(coordinate)
    end
    total = total_of(field) * sum(z)
    return total
end
end

@testset "reverse through a plate that no active input reaches" begin
    z, coordinates = point = ([0.5, 1.5], [[1.0, 2.0], [3.0, 4.0, 5.0], [6.0]])
    untouched = deepcopy(point)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for kernel in (prepare(InactivePlateFixture.passed; exemplars = point),
                   prepare_nonallocating(InactivePlateFixture.passed, point...))
        @test kernel(point...) == 42.0
        ad = prepare_ad(kernel, backend, point...; active = :z)
        for _ in 1:2
            value, gradient = ad_value_and_gradient(ad, point...)
            @test value == 42.0 && gradient == [21.0, 21.0]
        end
    end
    @test point == untouched
end
