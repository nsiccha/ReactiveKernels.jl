# Backend-only reproducer for a pure bind-time constant in a lazy arm.
# Registered Enzyme 0.13.221 / Julia 1.13.1 returns NaN for the cached form
# at x = -1, although both primal forms return zero. Enzyme dogfood provides
# the select_nonfinite_products repair. No RK package is needed here.
using Enzyme, Test

authored(x, y) = x > 0 ? x * log(y + 1) : 0.0
cached(x, c) = x > 0 ? x * c : 0.0
gradient(f, x, data) = autodiff(Reverse, f, Active, Active(x), Const(data))[1][1]

@testset "guarded cached nonfinite constant" begin
    for (y, x) in ((-1.0, -1.0), (-1.0, 0.5), (1.0, -1.0), (1.0, 0.5))
        c = log(y + 1)
        expected = x > 0 ? c : 0.0
        @test cached(x, c) === authored(x, y)
        @test gradient(authored, x, y) == expected
        @test gradient(cached, x, c) == expected
    end
end
