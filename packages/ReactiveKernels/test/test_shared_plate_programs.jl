module SharedPlateProgramTests
using DifferentiationInterface, Enzyme, ReactiveKernels, Test
using DifferentiationInterface: AutoEnzyme
const RK = ReactiveKernels
const RGF = RK.RuntimeGeneratedFunctions

# A plate loop compiles as a function of its own (`_PlateProgram`). Its type
# carried the names of the model's values, so plates that run the same code
# compiled one loop each (snag `equal-plate-loop-7c5c7430`).

plate_calls!(found, node) = found
plate_calls!(found, call::RK._PlateCall) = push!(found, call)
plate_calls!(found, node::Expr) = (foreach(arg -> plate_calls!(found, arg), node.args); found)
source(f) = RGF.get_expression(RK._native_generated_function(f isa RK._ArrayFunction ? f.native : f))
loops(k) = plate_calls!([], source(k.f))
programs(k) = length(unique(map(typeof, loops(k))))
scopes!(found, node) = found
function scopes!(found, node::Expr)
    RK._is_source_scope(node) ? push!(found, chopprefix(String(node.args[2]), "rk:")) :
        foreach(arg -> scopes!(found, arg), node.args)
    found
end
scopes(f) = scopes!(Set{String}(), source(f))
# The types of the operations a kernel's loops receive.
operands(k) = Any[typeof(k.callables[i]) for i in RK._program_operands!(Set{Int}(), k.ast.args[2])]

@kernel function reported(x::Vector{Float64}, first_scale::Vector{Float64}, second_scale::Vector{Float64}, i::Int)
    first_total = sum(plate(x) do v; exp(v * first_scale[i]) + first_scale[1]; end)
    second_total = sum(plate(x) do v; exp(v * second_scale[i]) + second_scale[1]; end)
    third_total = sum(plate(x) do v; exp(v * first_scale[i]) + first_scale[1]; end) +
        sum(plate(second_scale) do v; exp(v * first_scale[i]) + first_scale[1]; end)
    out = first_total * second_total + third_total
    return out
end
total(x, scale, i) = sum(v -> exp(v * scale[i]) + scale[1], x)
reference(x, first_scale, second_scale, i) = total(x, first_scale, i) * total(x, second_scale, i) +
    total(x, first_scale, i) + total(second_scale, first_scale, i)

@testset "plates equal up to names run one compiled loop" begin
    k = prepare(reported)
    x, first_scale, second_scale = [0.1, 0.2], [1.0, 2.0], [3.0, 4.0]
    @test k(x, first_scale, second_scale, 1) ≈ reference(x, first_scale, second_scale, 1)
    @test k(x, first_scale, second_scale, 2) ≈ reference(x, first_scale, second_scale, 2)
    @test length(loops(k)) == 4
    @test programs(k) == 1
    # What a reader sees keeps the authored names.
    @test occursin("second_scale[1]", replace(string(code_expr(k)), r"var\"#(\w+)#op\d+\"" => s"\1"))
end

@testset "the first Reverse gradient differentiates one loop" begin
    # From 64 cells on a gradient calls the loops instead of inlining them.
    x, first_scale, second_scale = collect(range(0.0, 0.1; length = 100)), [1.0, 2.0], [3.0, 4.0]
    k = prepare(reported)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), x, first_scale, second_scale, 1; active = :x)
    @test programs(ad.kernel) == 1
    slope(v, scale) = scale[1] * exp(v * scale[1])
    expected = [slope(v, first_scale) * (total(x, second_scale, 1) + 1) +
                slope(v, second_scale) * total(x, first_scale, 1) for v in x]
    @test ad_gradient(ad, x, first_scale, second_scale, 1) ≈ expected
end

@testset "plates of different code or cell value names keep their loops" begin
    @kernel function unlike(x::Vector{Float64}, y::Vector{Float64})
        a = sum(plate(x) do v; exp(v) + 1.0; end)
        b = sum(plate(y) do w; exp(w) + 2.0; end)
        c = sum(plate(y) do w; cosh(w) + 1.0; end)
        out = a - b * c
        return out
    end
    x, y = [0.1, 0.2], [0.3, 0.4, 0.5]
    k = prepare(unlike)
    @test programs(k) == 3
    @test k(x, y) ≈ sum(exp.(x) .+ 1) - sum(exp.(y) .+ 2) * sum(cosh.(y) .+ 1)
    # A profile names the values a cell computes, so those names stay.
    @kernel function named(x::Vector{Float64}, y::Vector{Float64})
        a = sum(plate(x) do v; heavy = exp(v) + 1.0; heavy * heavy; end)
        b = sum(plate(y) do w; light = exp(w) + 1.0; light * light; end)
        c = sum(plate(y) do u; heavy = exp(u) + 1.0; heavy * heavy; end)
        out = a - b * c
        return out
    end
    k = prepare(named)
    @test programs(k) == 2
    @test k(x, y) ≈ sum(abs2, exp.(x) .+ 1) - sum(abs2, exp.(y) .+ 1)^2
    first_loop, second_loop, _ = map(call -> scopes(call.program), loops(k))
    @test "plate_heavy" in first_loop && !("plate_light" in first_loop)
    @test "plate_light" in second_loop && !("plate_heavy" in second_loop)
end

checked_exp(v) = v < 0 ? throw(DomainError(v)) : exp(v)
@testset "a loop that fills an array is named by its call" begin
    @kernel function filled(x::Vector{Float64}, y::Vector{Float64}, s::Vector{Float64})
        eta = plate(x) do v; checked_exp(v) * s[1]; end
        mu = plate(y) do w; checked_exp(w) * s[1]; end
        out = eta .+ mu
        return out
    end
    k = prepare(filled)
    @test k([0.1, 0.2], [0.3, 0.4], [2.0]) ≈ 2 .* exp.([0.1, 0.2]) .+ 2 .* exp.([0.3, 0.4])
    @test length(loops(k)) == 2
    @test programs(k) == 1
    @test isempty(intersect(scopes(first(loops(k)).program), ("eta", "mu")))
    function failing(x, y)
        try
            k(x, y, [2.0])
        catch
            return Set(filter(!isnothing, RK._marker_label.(stacktrace(catch_backtrace()))))
        end
    end
    @test "eta" in failing([-1.0], [1.0]) && !("mu" in failing([-1.0], [1.0]))
    @test "mu" in failing([1.0], [-1.0]) && !("eta" in failing([1.0], [-1.0]))
end

# A cell that embeds a kernel with a plate of its own, over gathered arguments.
@kernel function group(observed::Vector{Float64}, location::Vector{Float64}, scale::Float64)
    residual = sum(plate(observed, location) do y, m
        z = (y - m) / scale
        -0.5 * z * z
    end)
    lp = residual - length(observed) * log(scale)
    return lp
end
@kernel function joint(ys::Vector{Vector{Float64}}, means::Vector{Vector{Float64}}, spreads::Vector{Float64},
                       rows::Vector{Int}, zs::Vector{Vector{Float64}}, centers::Vector{Vector{Float64}},
                       widths::Vector{Float64}, places::Vector{Int})
    a = sum(plate(ys, rows) do y, r; group(y, means[r], spreads[r] + 1.0); end)
    b = sum(plate(zs, places) do z, p; group(z, centers[p], widths[p] + 1.0); end)
    out = a - 2.0 * b
    return out
end

@testset "operations a loop receives are named by position" begin
    normal(ys, means, spreads, rows) = sum(zip(ys, rows)) do (y, r)
        sum(abs2, (y .- means[r]) ./ (spreads[r] + 1)) / -2 - length(y) * log(spreads[r] + 1)
    end
    one = ([[1.0, 2.0], [3.0]], [[0.5, 0.1], [0.2]], [1.0, 2.0], [1, 2])
    other = ([[4.0], [3.0, 1.0]], [[0.7, 0.4], [0.3]], [0.5, 1.5], [2, 1])
    k = prepare(joint)
    @test k(one..., other...) ≈ normal(one...) - 2 * normal(other...)
    @test length(loops(k)) == 2
    @test programs(k) == 1
    @test !any(T -> occursin(r"\b(ys|means|spreads|rows|zs|centers|widths|places)\b", string(T)), operands(k))
    # The recipes keep the authored operations.
    @test any(r -> occursin(":spreads", string(typeof(r.op))), k.lowered_recipes)

    @kernel function branched(x::Vector{Float64}, low::Vector{Float64}, y::Vector{Float64}, high::Vector{Float64},
                              i::Int, j::Int)
        a = sum(plate(x) do v; v > low[i] ? log(v) * low[1] : low[i] - v; end)
        b = sum(plate(y) do w; w > high[j] ? log(w) * high[1] : high[j] - w; end)
        out = a - b
        return out
    end
    arm(x, low, i) = sum(v -> v > low[i] ? log(v) * low[1] : low[i] - v, x)
    k = prepare(branched)
    @test k([0.5, 3.0], [1.0, 2.0], [0.7, 4.0], [1.5, 2.5], 1, 2) ≈
        arm([0.5, 3.0], [1.0, 2.0], 1) - arm([0.7, 4.0], [1.5, 2.5], 2)
    @test programs(k) == 1

    @kernel function summed(x::Vector{Float64}, c::Vector{Float64}, y::Vector{Float64}, d::Vector{Float64})
        a = sum(plate(x) do v; sum(c[k] * v^k for k in 1:length(c); init = 0.0); end)
        b = sum(plate(y) do w; sum(d[k] * w^k for k in 1:length(d); init = 0.0); end)
        out = a - b
        return out
    end
    polynomial(x, c) = sum(v -> sum(c[k] * v^k for k in eachindex(c)), x)
    k = prepare(summed)
    @test k([0.5, 3.0], [1.0, 2.0], [0.7, 4.0], [1.5, 2.5]) ≈
        polynomial([0.5, 3.0], [1.0, 2.0]) - polynomial([0.7, 4.0], [1.5, 2.5])
    @test programs(k) == 1

    # Loops that share their code read their own captured values.
    function capturing(low, high)
        @kernel function captured(x::Vector{Float64}, y::Vector{Float64})
            a = sum(plate(x) do v; v > 1.0 ? low[1] * v : low[2] - v; end)
            b = sum(plate(y) do w; w > 1.0 ? high[1] * w : high[2] - w; end)
            out = a - 10.0 * b
            return out
        end
        prepare(captured)
    end
    piece(x, c) = sum(v -> v > 1 ? c[1] * v : c[2] - v, x)
    x, y = [0.5, 3.0], [0.7, 4.0, 2.0]
    for (low, high) in (((2.0, 3.0), (5.0, 7.0)), ((1.0, 4.0), (6.0, 8.0)))
        @test capturing(low, high)(x, y) ≈ piece(x, low) - 10 * piece(y, high)
    end
end
end
