module PlateFoldReductionTests
using ReactiveKernels, Enzyme, Test
using LinearAlgebra: dot
using Statistics: mean
using LogExpFunctions: logsumexp
const RK = ReactiveKernels
include("jax_python.jl")
const summation = sum
const plus = +

macro scalarfold(signature, reduction)
    esc(quote
        @kernel $signature = begin
            cells = plate(x, Ref(a)) do xi, a
                a * xi
            end
            folded = $reduction
            return folded
        end
    end)
end

@scalarfold identity_sum(x::Vector{Float64}, a::Float64) Base.sum(Base.identity, cells)
@scalarfold plus_reduce(x::Vector{Float64}, a::Float64) reduce(plus, cells)
@scalarfold mapped_plus(x::Vector{Float64}, a::Float64) mapreduce(identity, +, cells)
@scalarfold seeded(x::Vector{Float64}, a::Float64) summation(cells; init = 0.0)
@scalarfold average(x::Vector{Float64}, a::Float64) mean(cells)
@scalarfold weighted(x::Vector{Float64}, w::Vector{Float64}, a::Float64) dot(w, cells)
@scalarfold offset_sum(x::Vector{Float64}, a::Float64) sum(cells; init = 4.0)
@scalarfold non_identity(x::Vector{Float64}, a::Float64) sum(abs, cells)
@scalarfold matrix_dot(x::Matrix{Float64}, w::Vector{Float64}, a::Float64) dot(cells, w)
@scalarfold self_dot(x::Vector{Float64}, a::Float64) dot(cells, cells)
@scalarfold narrow_add(x::Vector{Int8}, a::Int8) reduce(+, cells)
@scalarfold narrow_sum(x::Vector{Int8}, a::Int8) sum(identity, cells)
@scalarfold nested_expr(x::Vector{Float64}, a::Float64) 2 * reduce(+, cells)
const captured_sum = let identity = x -> x + 7
    @kernel begin
        x::Vector{Float64}
        cells = plate(x) do xi
            2xi
        end
        result = sum(identity, cells)
        return result
    end
end

@kernel mean2(x::Matrix{Float64}, y::Matrix{Float64}) = begin
    terms = plate(x, y) do x, y
        x + y
    end
    return mean(terms)
end

@kernel two_sums(x::Vector{Float64}) = begin
    terms = plate(x) do xi
        exp(-xi)
    end
    a = sum(terms)
    b = sum(terms)
    return a + 2b
end
@kernel two_kinds(x::Vector{Float64}) = begin
    terms = plate(x) do xi
        exp(-xi)
    end
    a = sum(terms)
    b = logsumexp(terms)
    return a + 2b
end

# The loop also gives the derivative with respect to a, including for infinite
# cells. Empty mean returns NaN and has no cells contributing a derivative.
function reference(x, w, a; counted = false)
    value, derivative = 0.0, 0.0
    for i in eachindex(x, w)
        value += w[i] * (a * x[i])
        derivative += w[i] * x[i]
    end
    counted || return value, derivative
    value / length(x), isempty(x) ? 0.0 : derivative / length(x)
end
agree(x, y) = isapprox(x, y; nans = true)
streamed(k) = occursin("_plate_total_add", string(code_expr(k)))

@testset "resolved folds of a plate" begin
    for spec in (identity_sum, plus_reduce, mapped_plus, seeded, average, weighted, nested_expr)
        k = prepare(spec; type_stability = :error)
        @test streamed(k)
        for x in (Float64[], [2.0], [-1.0, 2.0, 5.0], [Inf], [-Inf, Inf], [NaN])
            w = spec === weighted ? Float64.(eachindex(x)) : ones(length(x))
            spec === nested_expr && fill!(w, 2.0)
            a = 0.75
            args = spec === weighted ? (x, w) : (x,)
            expected, derivative = reference(x, w, a; counted = spec === average)
            @test agree(k(args..., a), expected)
            grad = Enzyme.gradient(Enzyme.Reverse, k, map(Enzyme.Const, args)..., a)
            @test agree(last(grad), derivative)
        end
    end
    @test_throws DimensionMismatch prepare(weighted)([1.0, 2.0], [1.0], 3.0)
    m = [1.0 3.0; 2.0 4.0]
    w = [7.0, 2.0, 1.0, -3.0]
    @test prepare(matrix_dot; type_stability = :error)(m, w, 2.0) == dot(2 .* vec(m), w)
    both = prepare(weighted; want = (:cells, :folded))
    @test both([2.0, -1.0], [3.0, 5.0], 2.0) == ([4.0, -2.0], 2.0)
    @test prepare(captured_sum)([1.0, 2.0]) == 20.0
    @test prepare(offset_sum)([1.0, 2.0], 2.0) == 10.0
    @test prepare(non_identity)([-2.0, 1.0], 2.0) == 6.0
    @test prepare(self_dot)([2.0, -3.0], 0.5) == 3.25
    @test prepare(narrow_add)(Int8[100,100], Int8(1)) === Int8(-56)
    @test prepare(narrow_sum)(Int8[100,100], Int8(1)) === 200
    x, y = reshape([1.0, 2.0], :, 1), reshape([10.0, 20.0, 40.0], 1, :)
    @test prepare(mean2; type_stability = :error)(x, y) ≈ mean(x .+ y)
end

@testset "two selected folds of one plate" begin
    x = collect(range(-1.0, 1.0; length=256))
    cells = exp.(-x)
    allocated(k, x) = @allocated k(x)
    for spec in (two_sums, two_kinds)
        k = prepare(spec)
        other = spec === two_sums ? sum(cells) : logsumexp(cells)
        weights = spec === two_sums ? ones(length(x)) : exp.(cells .- other)
        @test k(x) ≈ sum(cells) + 2other
        @test only(Enzyme.gradient(Enzyme.Reverse, k, x)) ≈ -cells .* (1 .+ 2 .* weights)
        @test allocated(k, x) == 0
    end
end

@testset "JAX reduces the resolved additive operator" begin
    m = [1.0 3.0; 2.0 4.0]
    w = [7.0, 2.0, 1.0, -3.0]
    matrix_source = jax_source(matrix_dot; want = :folded)
    if rk_jax_available()
        actual = rk_jax_evaluate(matrix_source, :kernel, (m, w, 2.0); grad = true)
        @test actual.value == 2 * dot(vec(m), w)
        @test actual.grad == [[14.0, 2.0], [4.0, -6.0]]
    end
    for spec in (mapped_plus, plus_reduce)
        source = jax_source(spec; want = :folded)
        @test occursin("jnp.sum(", source.text)
        if rk_jax_available()
            result = rk_jax_evaluate(source, :kernel, ([1.0, -3.0], 2.0); grad = true)
            @test result.value == -4.0
            @test result.grad == [2.0, 2.0]
        end
    end
end

tree_size(x) = 1
tree_size(ex::Expr) = 1 + sum(tree_size, ex.args; init = 0)
@testset "fold lowering retains iteration as the observation count grows" begin
    for spec in (identity_sum, seeded, plus_reduce, average, weighted)
        function structure(n)
            x = repeat([1.0, 2.0], n)
            data = spec === weighted ? (; x, w = reverse(x)) : (; x)
            k = prepare(spec; bound = data, exemplars = (0.5,))
            ast = code_expr(k)
            (tree_size(ast), length(collect(eachmatch(r"(?m)^\s*for ", string(ast)))))
        end
        @test structure(16) == structure(160)
    end
end

@testset "binding and retaining the original fold domain" begin
    for n in (16, 160)
        x = repeat([1.5, 2.0], n)
        for spec in (identity_sum, seeded, plus_reduce, average)
            k = prepare(spec; bound = (; x), exemplars = (1.2,))
            want, grad = reference(x, ones(length(x)), 0.8; counted = spec === average)
            @test k(0.8) ≈ want
            @test only(Enzyme.gradient(Enzyme.Reverse, k, 0.8)) ≈ grad
            both = prepare(spec; want = (:cells, :folded), bound = (; x))
            cells, value = both(0.8)
            @test cells == 0.8 .* x
            @test value ≈ want
        end
    end
end
end
