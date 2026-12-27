using ReactiveKernels, ReactiveKernelsWGSL, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

@kernel wgsl_polynomial(x, c) = begin
    p = plate(x, Ref(c)) do xi, coefficients
        evalpoly(xi, coefficients)
    end
end

@testset "a polynomial with one coefficient vector for the whole plate" begin
    x, c = [1.0, 2.0, 3.0], [1.0, 0.5, 0.25]
    native = prepare(wgsl_polynomial)
    @test native(x, c) == evalpoly.(x, Ref(c))
    @test isempty(wgsl_refusals(wgsl_polynomial, x, c))
    for pairs in (false, true)
        emit(xs, cs) = wgsl_source(wgsl_polynomial, xs, cs; shared = (:x,), pairs)
        source = emit(x, c)
        # Both the points and the coefficients are runtime inputs.
        @test count("loop {", source.shader) >= 2
        @test emit(repeat(x, 20), repeat(c, 5)).shader == source.shader
        @test emit(empty(x), c).shader == source.shader
        if !rk_wgsl_available(source)
            @test_skip "no WebGPU"
            continue
        end
        for (c1, c2) in ((c, reverse(c)), ([2.5], [-1.0]))
            got = rk_wgsl_evaluate(source, (; x, c = [c1; c2]), 2; sizes = "{ p: [$(length(x))] }")
            @test all(iszero, got["failures"])
            @test got["p"] == [native(x, c1); native(x, c2)]
        end
    end
end

# The polynomial is linear in its coefficients. An ordinary call of the rule
# evaluates only the first call, including inside another plate.
@kernel wgsl_polynomial_graph(x::Vector{Float64}, c::Vector{Float64}, dc::Vector{Float64}) = begin
    p::Vector{Float64} = wgsl_polynomial(x, c)
    dp::Vector{Float64} = wgsl_polynomial(x, dc)
    return p, dp
end
const wgsl_polynomial_rule = derivative_rule(wgsl_polynomial_graph; primal = :p,
    directions = (x = nothing, c = :dc), tangent = :dp, name = :wgsl_polynomial_rule)

@kernel wgsl_polynomial_calls(x, steps, scales, active) = begin
    c = scan(steps; init = 0.0) do carry, v
        next = carry + v
        (next, next)
    end
    chosen = active ? wgsl_polynomial(x, c) : x
    plain = wgsl_polynomial_rule(x, c)
    cells = plate(scales, Ref(x), Ref(c)) do scale, xs, cs
        wgsl_polynomial_rule(xs, scale .* cs)
    end
    joined = reduce(vcat, cells)
    return chosen, plain, joined
end

@testset "polynomial cells in a branch and a rule with coefficients from a scan" begin
    x, steps, scales = [-1.0, 0.5, 1.0], [1.0, -0.5, 0.25], [2.0, -1.0]
    source = wgsl_source(wgsl_polynomial_calls, x, steps, scales, true; shared = (:x, :steps, :scales))
    @test source isa WGSLSource
    p = evalpoly.(x, Ref(cumsum(steps)))
    joined = vcat((a .* p for a in scales)...)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x, steps, scales, active = [true, false]), 2)
        @test all(iszero, got["failures"])
        @test got["chosen"] == [p; x]
        @test got["plain"] == [p; p]
        @test got["joined"] == [joined; joined]
    else
        @test_skip "no WebGPU"
    end
end
