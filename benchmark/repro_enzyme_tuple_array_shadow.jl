# Run with an Enzyme build that provides derivative_report. On Julia 1.10.12
# and Enzyme dogfood a78be871, make_zero dispatches inside shadow_if_taken for
# a fresh array of tuples. The same branch over Float64 elements is clean.
# From dogfood 1da36241 (repair tuple_array_zero_shadow, libEnzyme 1d733454),
# all six cases report zero dispatches under default and forced bounds.
using Enzyme, Test

@noinline sum_first_squares(xs) = sum(x -> abs2(first(x)), xs; init = 0.0)
branch_sum(xs, empty_branch) = sum_first_squares(empty_branch ? similar(xs, 0) : xs)

for (xs, gradient) in (([2.0, 3.0], [4.0, 6.0]),
                       ([(2.0, 7.0), (3.0, 8.0)], [(4.0, 0.0), (6.0, 0.0)]),
                       ([(2.0, 7.0, 1.0), (3.0, 8.0, 2.0)], [(4.0, 0.0, 0.0), (6.0, 0.0, 0.0)]))
    for empty_branch in (false, true)
        dx = Enzyme.make_zero(xs)
        report = Enzyme.derivative_report() do
            autodiff(ReverseWithPrimal, branch_sum, Active, Duplicated(xs, dx), Const(empty_branch))
        end
        @test last(report.value) == (empty_branch ? 0.0 : 13.0)
        @test dx == (empty_branch ? Enzyme.make_zero(xs) : gradient)
        derivative = only(d for d in report.derivatives if d.func === typeof(branch_sum))
        dispatch = filter(f -> !f.throw_only && f.kind in (:dynamic_dispatch, :enzyme_runtime_fallback),
                          derivative.findings)
        println(typeof(xs), ", empty_branch=", empty_branch, ", dispatches=", length(dispatch))
        foreach(println, dispatch)
    end
end
