using ReactiveKernels, MutatingFunctions, DifferentiationInterface, LinearAlgebra, Test
import Enzyme

module OuterProductFixture
using ReactiveKernels
@kernel product(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = x * transpose(y)
    loss = sum(abs2, result)
end
@kernel conjugate_product(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = x * adjoint(y)
    loss = sum(abs2, result)
end
@kernel guarded(x::Vector{Float64}, y::Vector{Float64}, take::Bool) = begin
    result = take ? x * transpose(y) : reshape(x, 0, 0)
    loss = sum(abs2, result)
end
# The two expressions from the reporter's public toy, without its downstream
# model or renewal computation. Both products have computed vector operands.
@kernel computed(rate::Float64, weights::Vector{Float64},
                 ages::Vector{Float64}, baseline::Vector{Float64}) = begin
    first = (2.0 .* exp.(rate .* ages)) * transpose(exp.(weights) ./ sum(exp.(weights)))
    second = exp.(baseline .+ rate) * transpose(exp.(weights))
    loss = sum(abs2, first) + sum(abs2, second)
end
end

outer_step!(c, a, b) = MutatingFunctions.apply!!(c, ReactiveKernels._MatMulStep(), a, b)
outer_step_bytes(c, a, b) = (outer_step!(c, a, b); @allocated outer_step!(c, a, b))
outer_kernel_bytes(k, x, y) = (k(x, y); @allocated k(x, y))
outer_nodes(ex) = ex isa Expr ? 1 + sum(outer_nodes, ex.args; init=0) : 0

@testset "cached vector outer products follow Julia's broadcast" begin
    @test Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt) !== nothing
    for (x, y) in (([0.0, -0.0, Inf, NaN, 0.3], [0.0, -0.0, 2.0]),
                   (Float32[0.5, -0.25], [2.0, 3.0]),
                   ([2, -3], [4, 5, 6]), (Bool[1, 0], Bool[0, 1, 1]),
                   (ComplexF64[1+2im, 3-im], ComplexF64[2-im, -1+3im]),
                   (view([1.0, 2.0, 3.0], [3, 1]), view([4.0, 5.0, 6.0], [2, 1])))
        originals = deepcopy((x, y))
        for wrap in (transpose, adjoint)
            row = wrap(y)
            expected = x * row
            cache = similar(expected)
            @test outer_step!(cache, x, row) === cache
            @test isequal(cache, expected)
            @test eltype(cache) === eltype(expected)
            @test outer_step_bytes(cache, x, row) == 0
            @test isequal((x, y), originals)
        end
    end
    # Empty axes and cache reseeding preserve both result shape and type.
    for m in (0, 1, 4), n in (0, 1, 3), wrap in (transpose, adjoint)
        x, y = fill(2.0, m), fill(3.0, n)
        expected = x * wrap(y)
        cache = similar(expected)
        @test outer_step!(cache, x, wrap(y)) === cache
        @test isequal(cache, expected)
        wrong_size = fill(-1.0, m+1, n+1)
        @test isequal(outer_step!(wrong_size, x, wrap(y)), expected)
        @test all(==(-1.0), wrong_size)
        wrong_type = fill(-1, m, n)
        @test outer_step!(wrong_type, x, wrap(y)) isa Matrix{Float64}
        @test all(==(-1), wrong_type)
    end
    # A previous output may supply either factor. It is then caller-owned:
    # return fresh storage without overwriting any of those input elements.
    for which in (:left, :right), wrap in (transpose, adjoint)
        cache = [1.0 2.0 3.0; 4.0 5.0 6.0]
        original = copy(cache)
        x = which === :left ? view(cache, :, 1) : [2.0, 3.0]
        y = which === :right ? view(cache, 1, :) : [4.0, 5.0, 6.0]
        expected = x * wrap(y)
        result = outer_step!(cache, x, wrap(y))
        @test result == expected
        @test !Base.mightalias(result, cache)
        @test cache == original
    end
    x, y = [0.2, -0.4], [0.3, 0.1, -0.7]
    # This audit found _generic_matmatmul! in the old cached step, even though
    # Julia's allocating x * transpose(y) is concrete.
    for wrap in (transpose, adjoint)
        @test isempty(ReactiveKernels._code_findings(outer_step!,
            (Matrix{Float64}, typeof(x), typeof(wrap(y)))))
    end
end

@testset "strict prepared outer products retain their buffers and loops" begin
    backend = AutoEnzyme(mode=Enzyme.Reverse)
    @test Base.get_extension(ReactiveKernels, :ReactiveKernelsEnzymeExt) !== nothing
    for spec in (OuterProductFixture.product, OuterProductFixture.conjugate_product)
        nodes = Int[]
        for (m, n) in ((0, 3), (3, 0), (1, 1), (2, 3), (17, 29))
            x, y = sin.(1.0:m), cos.(1.0:n)
            k = @test_logs min_level=Base.CoreLogging.Warn prepare_nonallocating(
                spec, x, y; have=(:x, :y), want=:result, type_stability=:error)
            push!(nodes, outer_nodes(code_expr(k)))
            result = k(x, y)
            @test k(x .+ 0.25, y) === result
            @test result == (x .+ 0.25) * transpose(y)
            @test outer_kernel_bytes(k, x, y) == 0
            bound = prepare(spec; have=(:x, :y), want=:loss, bound=(; y), type_stability=:error)
            cached = prepare_nonallocating(bound, x; type_stability=:error)
            grad = prepare_ad(cached, backend, x; active=:x, type_stability=:error)
            g = similar(x)
            for point in (x, x .+ 0.1)
                loss, _ = ad_value_and_gradient!(grad, g, point)
                @test loss ≈ sum(abs2, point * transpose(y)) atol=1e-13
                @test g ≈ 2 .* point .* sum(abs2, y) atol=1e-13
            end
        end
        @test allequal(nodes)
    end
    x, y = [0.2, -0.4], [0.3, 0.1, -0.7]
    k = prepare_nonallocating(OuterProductFixture.product, x, y;
        have=(:x, :y), want=:result, type_stability=:error)
    for (m, n) in ((2, 3), (5, 2), (0, 3), (3, 0), (2, 3))
        a, b = sin.(1.0:m), cos.(1.0:n)
        @test k(a, b) == a * transpose(b)
    end
    guard = prepare_nonallocating(OuterProductFixture.guarded, x, y, true;
        have=(:x, :y, :take), want=:loss, type_stability=:error)
    @test guard(x, y, true) ≈ sum(abs2, x * transpose(y))
    @test_throws DimensionMismatch guard(x, y, false)
    @test guard(x, y, true) ≈ sum(abs2, x * transpose(y))

    rate, weights = 0.2, [0.1, -0.3, 0.2]
    ages, baseline = [-1.0, 0.0], collect(range(-0.2, 0.3; length=7))
    ordinary = prepare(OuterProductFixture.computed;
        have=(:rate, :weights, :ages, :baseline), want=:loss,
        bound=(; rate, ages, baseline), type_stability=:error)
    cached = prepare_nonallocating(ordinary, weights; type_stability=:error)
    reference = prepare_ad(ordinary, backend, weights; active=:weights, type_stability=:error)
    grad = prepare_ad(cached, backend, weights; active=:weights, type_stability=:error)
    g, expected = similar(weights), similar(weights)
    for point in (weights, weights .+ [0.1, 0.2, -0.1])
        loss, _ = ad_value_and_gradient!(grad, g, point)
        native, _ = ad_value_and_gradient!(reference, expected, point)
        @test loss ≈ native
        @test g ≈ expected
    end
end
