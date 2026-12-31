# A helper reads a field declared with an abstract type, and the array that stands there is of another package.
# If reading that array also writes into an input of the kernel, the generated gradient is wrong. These are known faults.
using ReactiveKernels, ReactiveKernelsDerivatives, Test

module OpenFields
using ReactiveKernels
# Two packages, the author's and another: `gradient_kernel` asks the author's own types whether one could stand in the field.
const MODELS = Core.eval(Base.__toplevel__, :(module OpenFieldModels
    struct Weights; w::AbstractVector{Float64}; data::Vector{Float64}; end
    by_index(m, v) = (m.w[1] * m.data[1] * v)::Float64
    by_sum(m, c) = (sum(m.w) * c)::Float64
end))
const ARRAYS = Core.eval(Base.__toplevel__, :(module OpenFieldArrays
    struct Changes <: AbstractVector{Float64}; a::Vector{Float64}; end
    Base.size(c::Changes) = size(c.a)
    Base.getindex(c::Changes, k::Int) = (c.a[1] = 7.0; c.a[k])
end))
const Weights, by_index, by_sum = MODELS.Weights, MODELS.by_index, MODELS.by_sum
@kernel product(q::Vector{Float64}, m::Weights, c::Float64, y::Vector{Float64}) = begin
    first_part::Float64 = sum(y .* q)
    second_part::Float64 = by_index(m, c)
    out::Float64 = first_part * second_part
end
@kernel total(q::Vector{Float64}, m::Weights, c::Float64, y::Vector{Float64}) = begin
    first_part::Float64 = sum(abs2, y .* q)
    second_part::Float64 = by_sum(m, c)
    out::Float64 = first_part + second_part
end
plain_product(q, m, c, y) = (first_part = sum(y .* q); first_part * by_index(m, c))
plain_total(q, m, c, y) = (first_part = sum(abs2, y .* q); first_part + by_sum(m, c))
only_reads() = (y = [0.5, 0.25]; ([1.0, 2.0], Weights([1.0, 2.0], y), 3.0, y))
# `y` stands in the field too, and its first entry is 7.0 as soon as the helper has read there.
writes() = (y = [0.5, 0.25]; ([1.0, 2.0], Weights(ARRAYS.Changes(y), y), 3.0, y))
end

@testset "an array of another package that writes when it is read" begin
    O = OpenFields
    prepared(kernel, helper) = @test_logs((:warn, Regex(string(helper, ".*`gradient_kernel` can be wrong too"), "s")), match_mode = :any,
        prepare(gradient_kernel(kernel; active = :q, want = :out)))
    g = prepared(O.product, "by_index")
    @test O.plain_product(O.only_reads()...) == 1.5 && O.plain_product(O.writes()...) == 147.0
    @test all(g(O.only_reads()...) .≈ (1.5, [0.75, 0.375]))
    # The gradient gives 1102.5 and [1029.0, 36.75], as it reads `y` again after the helper.
    @test_broken g(O.writes()...)[1] ≈ 147.0
    @test_broken g(O.writes()...)[2] ≈ [73.5, 36.75]
    g = prepared(O.total, "by_sum")
    @test O.plain_total(O.only_reads()...) == 9.5 && O.plain_total(O.writes()...) == 22.25
    @test all(g(O.only_reads()...) .≈ (9.5, [0.5, 0.25]))
    @test g(O.writes()...)[1] ≈ 22.25
    # The gradient gives [98.0, 0.25].
    @test_broken g(O.writes()...)[2] ≈ [0.5, 0.25]
end
