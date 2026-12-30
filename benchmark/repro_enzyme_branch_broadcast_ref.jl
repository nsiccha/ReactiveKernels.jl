# Report 1s2qruk. Run in an environment with Enzyme, with --check-bounds=yes.
# Only t is active. The comparison reads a vector made from constant data.
# A wider diagnostic on Julia 1.12.7 with Enzyme 0.13.242 raised
# EnzymeRuntimeActivityError on both of these forms. The phi selects a
# new array or the input vector in the first, a new array or a loaded
# broadcast argument in the second.
# This reproduces the two instruction patterns of the logistic checks in
# repro_enzyme_branch_on_constant_broadcast.jl. The Julia 1.10 store error
# was seen only with the package.
import Enzyme
using Test

struct FnRef{F} <: Ref{F}
    f::F
end
Base.getindex(x::FnRef) = x.f
sp(x) = max(x, 0.0) + log1p(exp(-abs(x)))
log_logistic(x) = -sp(-x)
applyfn(f, x) = f(x)
@noinline copy_step(bc) = Base.materialize(bc)
@noinline read_step(y, t, c, i) = y[i] == c ? t : -t
direct_broadcast(x) = applyfn.(FnRef(log_logistic), x)
copied_broadcast(x) = copy_step(Base.broadcasted(applyfn, FnRef(log_logistic), x))

struct Arm{F}
    make::F
end
@inline (a::Arm)(x, t, c, i) = read_step(a.make(x), t, c, i)

function reverse_arm(a, x, t, c, i)
    g, v = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(a), Enzyme.Active,
        Enzyme.Const(x), Enzyme.Active(t), Enzyme.Const(c), Enzyme.Const(i))
    v, g[2]
end

@assert Base.JLOptions().check_bounds == 1
println("Julia ", VERSION, " Enzyme ", pkgversion(Enzyme), " bounds ", Base.JLOptions().check_bounds)
isdefined(Enzyme, :dogfood_libenzyme) && println(Enzyme.dogfood_libenzyme())
@testset verbose=true "branch on a broadcast with a scalar reference" begin
    @testset "$make" for make in (direct_broadcast, copied_broadcast)
        x = [0.001488, -1.0, 0.5, 0.0]
        old = copy(x)
        a = Arm(make)
        for (i, c) in ((1, make(x)[1]), (4, make(x)[4]), (4, 1.0))
            value = a(x, 2.0, c, i)
            @test reverse_arm(a, x, 2.0, c, i) === (value, value / 2)
            @test x == old
        end
    end
end
