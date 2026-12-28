module NonallocatingSharedPlateProgramTests
using MutatingFunctions, ReactiveKernels, Test
const RK = ReactiveKernels

# The non-allocating program calls the same plate loops as the ordinary one:
# plates equal up to the names of the model's values run one compiled loop
# (`test_shared_plate_programs.jl`).
loops!(found, node) = found
loops!(found, call::RK._PlateCall) = push!(found, typeof(call))
loops!(found, node::Expr) = (foreach(arg -> loops!(found, arg), node.args); found)
loops(k) = loops!([], RK.RuntimeGeneratedFunctions.get_expression(RK._native_generated_function(k.f)))

@kernel function sums(x::Vector{Float64}, first_scale::Vector{Float64}, second_scale::Vector{Float64}, i::Int)
    first_total = sum(plate(x) do v; v > 0.15 ? exp(v * first_scale[i]) : first_scale[1] - v; end)
    second_total = sum(plate(x) do v; v > 0.15 ? exp(v * second_scale[i]) : second_scale[1] - v; end)
    out = first_total - 2.0 * second_total
    return out
end
@kernel function arrays(x::Vector{Float64}, y::Vector{Float64}, s::Vector{Float64})
    eta = plate(x) do v; exp(v) * s[1]; end
    mu = plate(y) do w; exp(w) * s[1]; end
    out = eta .+ mu
    return out
end

@testset "equal plates run one compiled loop without allocation" begin
    x, first_scale, second_scale = [0.1, 0.2, 0.3], [1.0, 2.0], [3.0, 4.0]
    term(v, s) = v > 0.15 ? exp(v * s[2]) : s[1] - v
    k = prepare_nonallocating(sums, x, first_scale, second_scale, 2)
    @test k(x, first_scale, second_scale, 2) ≈ sum(v -> term(v, first_scale) - 2 * term(v, second_scale), x)
    @test length(loops(k)) == 2 && allunique(loops(k)) == false
    run(k, x, a, b) = (k(x, a, b, 2); @allocated k(x, a, b, 2))
    @test run(k, x, first_scale, second_scale) == 0

    y = [0.4, 0.5, 0.6]
    k = prepare_nonallocating(arrays, x, y, [2.0])
    @test k(x, y, [2.0]) ≈ 2 .* (exp.(x) .+ exp.(y))
    @test length(loops(k)) == 2 && allunique(loops(k)) == false
end
end
