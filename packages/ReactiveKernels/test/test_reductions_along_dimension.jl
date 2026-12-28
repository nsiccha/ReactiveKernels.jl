module ReductionsAlongDimensionTests
# `any`, `all`, `argmin`, `argmax`, `findmin` and `findmax` along a dimension. The
# expected values are Base's: the first of equal entries, `-0.0` below `0.0`,
# and a `NaN` as both the smallest and the largest entry.
using ReactiveKernels, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

const M, V, F = Matrix{Float64}, Vector{Float64}, Float64

@kernel any_above(x::M, c::F) = begin
    rows = vec(any(x .> c; dims = 2))
    columns = vec(any(x .> c; dims = 1))
end
@kernel all_above(x::M, c::F) = begin
    rows = dropdims(all(x .> c; dims = 2); dims = 2)
    columns = vec(all(x .> c; dims = 1))
end
@kernel mask_reduced(mask::Matrix{Bool}) = begin
    some = any(mask; dims = 1)
    every = all(mask; dims = 2)
end
@kernel undefined_rows(x::M) = begin
    out = any(isnan, x; dims = 2)
end
@kernel smallest(x::M) = begin
    in_row = argmin(x; dims = 2)
    in_column = argmin(x; dims = 1)
end
@kernel largest(x::M) = begin
    in_row = argmax(x; dims = 2)
    in_column = argmax(x; dims = 1)
end
@kernel lowest(x::M) = begin
    (low, at) = findmin(x; dims = 2)
end
@kernel highest(x::M) = begin
    (high, at) = findmax(x; dims = 1)
end
# The usual use: the column of each row's smallest finite cost, and another
# matrix read there.
@kernel cheapest(cost::M, value::M) = begin
    at = argmin(ifelse.(isfinite.(cost), cost, Inf); dims = 2)
    column = getindex.(vec(at), 2)
    chosen = vec(value[at])
end
@kernel smallest_entry(x::V) = begin
    at = argmin(x; dims = 1)
    top = findmax(x; dims = 1)[1]
end

const TIES = [3.0 1.0 1.0; -0.0 0.0 2.0; 0.0 -0.0 1.0; 5.0 NaN 4.0; NaN NaN 2.0]
const COST = [Inf 2.0 2.0; NaN 7.0 6.0; Inf Inf Inf; 0.0 -0.0 1.0; 4.0 4.0 -Inf]
const CASES = [
    (:any_above, any_above, (; x = TIES, c = 1.5), (:rows, :columns)),
    (:all_above, all_above, (; x = TIES, c = -0.5), (:rows, :columns)),
    (:mask_reduced, mask_reduced, (; mask = Matrix(TIES .> 1.0)), (:some, :every)),
    (:undefined_rows, undefined_rows, (; x = TIES), (:out,)),
    (:smallest, smallest, (; x = TIES), (:in_row, :in_column)),
    (:largest, largest, (; x = TIES), (:in_row, :in_column)),
    (:lowest, lowest, (; x = TIES), (:low, :at)),
    (:highest, highest, (; x = TIES), (:high, :at)),
    (:cheapest, cheapest, (; cost = COST, value = reshape(1.0:15.0, 5, 3) |> collect), (:column, :chosen)),
    (:smallest_entry, smallest_entry, (; x = [2.0, 0.0, -0.0, 7.0]), (:at, :top)),
]
allocated(f, args) = (f(args...); f(args...); @allocated f(args...))

@testset "buffers of reductions along a dimension" begin
    @testset "$name" for (name, kernel, given, want) in CASES
        native = prepare(kernel; want)
        held = prepare_nonallocating(kernel, given...; want)
        # The first call returns the same type of array as the later ones.
        first_result, expected = held(given...), native(given...)
        @test isequal(first_result, expected) && typeof(first_result) === typeof(expected)
        @test isequal(held(given...), expected) && typeof(held(given...)) === typeof(expected)
        @test allocated(held, values(given)) == 0
        # Other entries of the same sizes, then other sizes.
        other = map(a -> a isa AbstractArray ? reverse(a) : a, given)
        @test isequal(held(other...), native(other...))
        more = map(a -> a isa AbstractArray ? cat(a, a; dims = 1) : a, given)
        @test isequal(held(more...), native(more...)) && typeof(held(more...)) === typeof(native(more...))
        one = map(a -> a isa AbstractMatrix ? a[1:1, :] : a isa AbstractVector ? a[1:1] : a, given)
        @test isequal(held(one...), native(one...)) && typeof(held(one...)) === typeof(native(one...))
    end
end
@testset "Base's answer for an empty dimension" begin
    held = prepare_nonallocating(smallest, TIES; want = :in_row)
    @test isequal(held(zeros(0, 3)), argmin(zeros(0, 3); dims = 2))
    @test_throws ArgumentError held(zeros(3, 0))
    held = prepare_nonallocating(any_above, TIES, 1.5; want = :rows)
    @test held(zeros(3, 0), 1.0) == falses(3)
    @test held(zeros(0, 3), 1.0) == falses(0)
    held = prepare_nonallocating(undefined_rows, TIES; want = :out)
    @test held(zeros(3, 0))::Matrix{Bool} == falses(3, 1)
    @test held(zeros(0, 3))::Matrix{Bool} == falses(0, 1)
end

@kernel lowest_squares(x::M) = begin
    (low, at) = findmin(x; dims = 2)
    out = sum(abs2, low)
end
@kernel chosen_squares(value::M, cost::M) = begin
    out = sum(abs2, value[argmin(cost; dims = 1)])
end
# The entries at positions have a derivative; the positions have none.
@testset "derivatives of the entries at positions" begin
    x = [3.0 1.0; 2.0 5.0; -4.0 0.5]
    for (kernel, given, expected) in ((lowest_squares, (x,), [0.0 2.0; 4.0 0.0; -8.0 0.0]),
                                      (chosen_squares, (x, [1.0 2.0; 0.5 0.0; 3.0 1.0]), [0.0 0.0; 4.0 10.0; 0.0 0.0]))
        for prepared in (prepare(kernel; want = :out), prepare_nonallocating(kernel, given...; want = :out))
            slope = prepare_ad(prepared, AutoEnzyme(), given...; active = first(inputs(prepared)))
            value, gradient = ad_value_and_gradient(slope, given...)
            @test value == prepare(kernel; want = :out)(given...) && gradient == expected
        end
    end
end
end
