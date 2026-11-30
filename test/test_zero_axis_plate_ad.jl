module ZeroAxisPlateADTests
using ReactiveKernels, DifferentiationInterface, Test
import Enzyme

@kernel loss(x, active) = begin
    cells = plate(x, active) do a, selected
        selected ? a * a : 0.0
    end
    total = sum(cells)
    return total
end
native(x, active) = sum(((a, selected) -> selected ? a * a : 0.0).(x, active))

@testset "ordinary reverse of zero-axis authored plates" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for x in (2.0, fill(2.0), [2.0, 4.0], Float64[]), active in (true, false)
        k = prepare(loss; exemplars = (x, active))
        ad = prepare_ad(k, backend, x, active; active = :x)
        value, gradient = ad_value_and_gradient(ad, x, active)
        @test value == native(x, active)
        expected = if x isa Number
            first(only(Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                                    Enzyme.Active(x), Enzyme.Const(active))))
        else
            result = zero(x)
            Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                           Enzyme.Duplicated(x, result), Enzyme.Const(active))
            result
        end
        @test gradient == expected
    end
end
end
