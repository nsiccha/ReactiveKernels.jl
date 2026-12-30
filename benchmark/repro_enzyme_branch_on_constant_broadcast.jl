# Report 1s2qruk. Run with the gradient package's test environment and
# --check-bounds=yes. These are the nine calls without any expected failures.
# The vector is independent of t. The pair must be (t, 1) or (-t, -1).
using ReactiveKernels, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
using LogExpFunctions: log1pexp, logistic, loglogistic
import Enzyme

@kernel arm_of_logistic(x::Vector{Float64}, t::Float64, c::Float64, i::Int) = begin
    y = log.(logistic.(x))
    s::Float64 = y[i] == c ? t : -t
end
@kernel arm_of_softplus(x::Vector{Float64}, t::Float64, c::Float64, i::Int) = begin
    y = log1pexp.(x)
    s::Float64 = y[i] == c ? t : -t
end

println("Julia ", VERSION, " Enzyme ", pkgversion(Enzyme), " EnzymeCore ", pkgversion(Enzyme.EnzymeCore))
isdefined(Enzyme, :dogfood_libenzyme) && println(Enzyme.dogfood_libenzyme())

@testset verbose=true "branch on a constant broadcast" begin
    @testset "a branch on the last digit of one entry: $name" for (name, kernel, x, c, i) in (
            ("logistic", arm_of_logistic, [-800.0, -745.2, -40.0, -37.0, -5.0, -0.5, -0.0, 0.0, 0.3, 1.0, 12.0, 34.0, 36.5, 40.0, 710.0],
             loglogistic(34.0), 12),
            ("softplus", arm_of_softplus, repeat([0.001488, 0.006222, 0.010214], 8), log1pexp(0.001488), 1))
        # At the last entry both functions give exactly zero.
        x = [x; name == "logistic" ? Inf : -Inf]; last_entry = length(x)
        args = (x, 2.0, c, i)
        mode = AutoEnzyme(; mode = Enzyme.Reverse)
        by_backend(f) = (op = prepare_ad(f, mode, args...; active = :t); (a...) -> ad_value_and_gradient(op, a...))
        by_enzyme(f) = function (x, t, c, i)
            slopes, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active, Enzyme.Const(x),
                                            Enzyme.Active(t), Enzyme.Const(c), Enzyme.Const(i))
            value, slopes[2]
        end
        reused = prepare_nonallocating(kernel, args...)
        routes = name == "logistic" ? ((:public, by_backend(reused)), (:direct, by_enzyme(reused))) :
                                      ((:direct, by_enzyme(reused)),)
        @testset "$label" for (label, route) in routes
            @test route(args...) in ((2.0, 1.0), (-2.0, -1.0))
            @test route(x, 2.0, 0.0, last_entry) === (2.0, 1.0)
            @test route(x, 2.0, 1.0, last_entry) === (-2.0, -1.0)
        end
    end
end
