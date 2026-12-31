using ReactiveKernels, ReactiveKernelsDerivatives, Test
import Enzyme, MutatingFunctions
using DifferentiationInterface: AutoEnzyme
include("differences.jl")

module VectorReductions
using ReactiveKernels
const V = Vector{Float64}
@kernel added(q::V) = begin lp::Float64 = reduce(+, q) end
@kernel multiplied(q::V) = begin lp::Float64 = reduce(*, q) end
@kernel weighted(q::V, c::Float64) = begin lp::Float64 = c * reduce(*, q) end
@kernel largest(q::V) = begin lp::Float64 = reduce(max, q) end
@kernel squares(q::V) = begin lp::Float64 = mapreduce(abs2, +, q) end
@kernel sines(q::V) = begin lp::Float64 = mapreduce(sin, *, q) end
@kernel stacked(q::V) = begin lp::Float64 = sum(stack([q, q])) end
@kernel below(q::V) = begin lp::Float64 = sum(reduce(vcat, [q, q])) end
@kernel beside(q::V) = begin lp::Float64 = sum(reduce(hcat, [q, q])) end

const cases = ((added, q -> reduce(+, q)), (multiplied, q -> reduce(*, q)),
    (largest, q -> reduce(max, q)), (squares, q -> mapreduce(abs2, +, q)),
    (sines, q -> mapreduce(sin, *, q)), (stacked, q -> sum(stack([q, q]))),
    (below, q -> sum(reduce(vcat, [q, q]))), (beside, q -> sum(reduce(hcat, [q, q]))))

@kernel by_column(q::V, x::V) = begin
    A = stack([q, x])
    lp::Float64 = A[2, 1] + 3 * A[1, 2]
end
@kernel by_hcat(q::V, x::V) = begin
    A = reduce(hcat, [x, q])
    lp::Float64 = A[1, 2] + 3 * A[2, 1]
end
@kernel by_vcat(q::V, x::V) = begin
    v = reduce(vcat, [x, q])
    lp::Float64 = v[2] + 3 * v[4]
end
@kernel optional(q::V, take::Bool) = begin
    lp::Float64 = take ? mapreduce(sin, *, q) : sum(q)
end
@kernel repeated(q::V) = begin
    lp::Float64 = reduce(*, q) + reduce(*, q)
end
@kernel earlier(q::V, take::Bool) = begin
    lp::Float64 = take ? reduce(+, [q[1], error("later")]) : sum(q)
end
@kernel chosen_max(q::V, ok::Bool) = begin
    lp::Float64 = reduce((ok ? max : error("op")), q)
end
@kernel assigned_max(q::V, ok::Bool) = begin
    lp::Float64 = begin
        op = ok ? max : error("op")
        reduce(op, q)
    end
end
@kernel chosen_map(q::V, ok::Bool) = begin
    lp::Float64 = mapreduce((ok ? identity : error("map")), max, q)
end
@kernel chosen_join(q::V, ok::Bool) = begin
    lp::Float64 = sum(reduce((ok ? hcat : error("op")), [q, q]))
end
@kernel assigned_join(q::V, ok::Bool) = begin
    lp::Float64 = begin
        op = ok ? hcat : error("op")
        sum(reduce(op, [q, q]))
    end
end
@kernel scalars(q::V) = begin
    lp::Float64 = reduce(+, [q[1], q[2]])
end
@kernel data_only(q::V, x::V) = begin
    lp::Float64 = q[1] * (sum(stack([x, x])) + sum(reduce(vcat, [x, x])))
end
@kernel once(q::V, x::V) = begin
    lp::Float64 = begin
        t = 0.0
        A = stack([(t = t + 1.0; x), x])
        q[1] * sum(A) + t
    end
end
end

const VR = VectorReductions
gradient_of(k) = gradient_kernel(k; active = :q, want = :lp)

@testset "one vector, $i" for (i, (kernel, f)) in enumerate(VR.cases)
    q = [0.5, -0.8, 1.5]
    g = gradient_of(kernel)
    ordinary = prepare(g)
    reuse = prepare_nonallocating(g, q)
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    for x in (q, [-2.0, 0.4, 0.3], [0.7])
        saved = copy(x)
        v, dx = ordinary(x)
        @test v === f(x)
        @test dx ≈ difference(f, (x,), 1) rtol = 1e-8
        ev, edx = enzyme(x)
        @test ev ≈ v
        @test edx ≈ dx
        @test same_with_reused(reuse(x), (v, dx))
        @test x == saved
    end
    reuse(q)
    reuse(q)
    @test allocated(reuse, (q,)) == 0
    if kernel === VR.largest || kernel === VR.sines
        err = try f(Float64[]) catch e; e end
        @test err isa Exception
        @test_throws typeof(err) ordinary(Float64[])
        @test_throws typeof(err) prepare(g; want = :q_bar)(Float64[])
    else
        @test ordinary(Float64[]) == (f(Float64[]), Float64[])
    end
end

@testset "Julia's reduction order and boundary cases" begin
    plus = prepare(gradient_of(VR.added))
    squares = prepare(gradient_of(VR.squares))
    for n in (15, 16, 1024, 1025, 4096, 4097)
        q = [i % 7 == 0 ? 1e10 : i % 7 == 1 ? -1e10 : i / n for i in 1:n]
        @test plus(q) == (reduce(+, q), ones(n))
        @test squares(q) == (mapreduce(abs2, +, q), 2 .* q)
    end
    product = prepare(gradient_of(VR.multiplied))
    for x in ([-0.0, 3.0, -2.0], [1.0, 0.0, -0.0], [1e-200, 1e-200], [1e200, 1e200])
        value, slope = product(x)
        @test value === reduce(*, x)
        @test all(isapprox.(slope, [prod(x[j] for j in eachindex(x) if i != j) for i in eachindex(x)]))
    end
    @test last(prepare(gradient_of(VR.sines))([0.0, 0.5])) ≈ [sin(0.5), 0.0]
    @test prepare(gradient_of(VR.repeated))([2.0, 3.0]) == (12.0, [6.0, 4.0])
    largest = prepare(gradient_of(VR.largest))
    reference = ad_value_and_gradient_kernel(VR.largest, AutoEnzyme(); active = :q, want = :lp)
    for x in ([2.0, 1.0, 2.0], [-0.0, 0.0, -1.0])
        value, slope = largest(x)
        @test value === reduce(max, x)
        @test slope == [i == findfirst(isequal(reduce(max, x)), x) for i in eachindex(x)]
        # On Julia 1.12 Enzyme gives the slope to the other of the two zeros (see axes.jl).
        VERSION >= v"1.12-" && any(iszero, x) || @test slope == last(reference(x))
    end
    @test prepare(gradient_of(VR.optional))(Float64[], false) == (0.0, Float64[])
end

# The exact slopes, one entry left out at a time: also where the whole product overflows or underflows and one of them does not.
without(q, c) = Float64[prod((big(q[j]) for j in eachindex(q) if j != i); init = big(c)) for i in eachindex(q)]
@testset "a finite slope beside overflow, and either side of half a subnormal" begin
    m, u = floatmax(Float64), nextfloat(0.0)
    g = gradient_of(VR.weighted)
    ordinary, reuse = prepare(g), prepare_nonallocating(g, [1.0, 2.0], 1.0)
    for (q, c) in (([0.95, 43.0, 1/43, m], 1.0), ([0.95, 43.0, nextfloat(1/43), m], 1.0), ([-0.0, 43.0, 1/43, -m], 1.0),
            ([0.95, 43.0, 1/43, u], 0.5), ([0.95, 3.0, nextfloat(1/3), u], 0.5))
        for f in (ordinary, reuse)
            value, slope = f(q, c)
            @test isequal(value, c * reduce(*, q))
            @test slope == without(q, c)
        end
    end
end

@testset "a computed function and the order of the operands" begin
    for k in (VR.earlier, VR.chosen_max, VR.assigned_max, VR.chosen_map, VR.chosen_join, VR.assigned_join)
        g = try gradient_of(k) catch e; e isa GradientError ? e : rethrow() end
        if g isa GradientError
            k === VR.earlier && @test occursin("always throws", sprint(showerror, g))
            continue
        end
        call = prepare(g)
        q = [2.0, 5.0]
        if k === VR.earlier
            @test call(Float64[], false) == (0.0, Float64[])
            @test_throws BoundsError call(Float64[], true)
            @test_throws ErrorException call(q, true)
        else
            @test_throws ErrorException call(q, false)
            @test call(q, true) == (k === VR.chosen_max || k === VR.assigned_max || k === VR.chosen_map ?
                (5.0, [0.0, 1.0]) : (14.0, [2.0, 2.0]))
        end
    end
end

@testset "columns and unequal lengths" begin
    q, x = [2.0, 5.0], [7.0, 11.0]
    stacked, beside, below = (prepare(gradient_kernel(k; active = (:q, :x), want = :lp))
        for k in (VR.by_column, VR.by_hcat, VR.by_vcat))
    @test stacked(q, x) == (26.0, [0.0, 1.0], [3.0, 0.0])
    @test beside(q, x) == (35.0, [1.0, 0.0], [0.0, 3.0])
    @test below(q, [7.0, 11.0, 13.0]) == (17.0, [3.0, 0.0], [0.0, 1.0, 0.0])
    @test_throws DimensionMismatch stacked(q, [7.0])
    @test_throws DimensionMismatch beside(q, [7.0])
    @test prepare(gradient_of(VR.scalars))(q) == (7.0, [1.0, 1.0])
    @test prepare(gradient_of(VR.data_only))(q, x) == (144.0, [72.0, 0.0])
    @test prepare(gradient_of(VR.once))(q, x) == (73.0, [36.0, 0.0])
end
