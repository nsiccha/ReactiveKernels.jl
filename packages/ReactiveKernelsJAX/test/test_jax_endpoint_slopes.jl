module JAXEndpointSlopes
using ReactiveKernels, Test
import Enzyme
include("jax_python.jl")

@kernel endpoints(q::Vector{Float64}) = begin
    total = hypot(q[1], q[2]) + acosh(q[3]) + asech(q[4])
end
@kernel lengths(x::Vector{Float64}, y::Vector{Float64}) = total = sum(hypot.(x, y))
@kernel distance(x::Vector{Float32}) = total = sum(hypot.(x, 2 .* x)) + sum(acosh.(1 .+ x .* x))
@kernel guarded(x::Float64) = total = x < 1 ? x : acosh(x)
@kernel magnitude(x::Float64) = total = hypot(x)
@kernel triple(q::Vector{Float64}) = total = hypot(q[1], q[2], q[3])
@kernel residuals(x::Vector{Float64}, y::Vector{Float64}) = begin
    total = sum(hypot.(x .* x .- y .* y, y .* y .- x .* x))
end
@kernel rows(x::Vector{Float64}, ys::Vector{Vector{Float64}}) = begin
    terms = plate(x, ys) do a, row
        sum(hypot.(a, row))
    end
    total = sum(terms)
end

# Enzyme versions differ for hypot at the origin. Use the zero partials
# documented by gradient_kernel there and ordinary native reverse elsewhere.
slope(f, x) = only(only(Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Active(x))))
function partials(q)
    x, y, a, b = q
    r = hypot(x, y)
    [iszero(r) ? 0.0 : x / r, iszero(r) ? 0.0 : y / r, slope(acosh, a), slope(asech, b)]
end

@testset "jax_source: zero slopes at the origin and at one" begin
    cases = NamedTuple[]
    for q in ([0., -0., 1., 1.], [3., 4., 2., 0.5], [0., -2., nextfloat(1.), 1.], [-3., 0., 1., 0.75])
        push!(cases, (; name = string(q), kernel = endpoints, args = (q,), have = (:q,), data = (),
                       want = :total, grad = partials(q)))
    end
    for q in ([0., 0., 0.5, 1.], [0., 0., 1., 2.])
        push!(cases, (; name = "domain error $q", kernel = endpoints, args = (q,), have = (:q,),
                       data = (), want = :total, grad = false))
    end
    for data in ((), (:y,))
        push!(cases, (; name = "mixed lengths $data", kernel = lengths,
                       args = ([0., 0., -3., 3.], [0., -2., 0., 4.]), have = (:x, :y), data,
                       want = :total, grad = [0., 0., -1., 0.6]))
    end
    push!(cases, (; name = "inactive acosh", kernel = guarded, args = (0.5,), have = (:x,),
                   data = (), want = :total, grad = 1.0))
    for x in (-0.0, -2.0)
        push!(cases, (; name = "hypot($x)", kernel = magnitude, args = (x,), have = (:x,),
                       data = (), want = :total, grad = sign(x)))
    end
    for (q, grad) in ((zeros(3), zeros(3)), ([0., 0., -2.], [0., 0., -1.]), ([3., 4., 0.], [0.6, 0.8, 0.]))
        push!(cases, (; name = "hypot $q", kernel = triple, args = (q,), have = (:q,), data = (), want = :total, grad))
    end
    x = [0.1, 0.3, 0.7]
    push!(cases, (; name = "two differences of rounded products", kernel = residuals, args = (x, copy(x)),
                   have = (:x, :y), data = (), want = :total, grad = zeros(length(x))))
    push!(cases, (; name = "empty and uneven rows", kernel = rows,
                   args = ([0., 0., 3.], [Float64[], [0.], [0., 4.]]), have = (:x, :ys),
                   data = (:ys,), want = :total, grad = [0., 0., 1.6]))
    rk_jax_test_cases(cases)

    src = jax_source(distance; want = :total)
    if rk_jax_available()
        native = prepare(distance; want = :total)
        xs = (Float32[], Float32[0, -0.0, -1, 2], repeat(Float32[0, 1], 32))
        results = rk_jax_evaluate_cases([(; src, args = (x,), grad = true, prepare = false, way = "batched") for x in xs])
        for (x, result) in zip(xs, results)
            @test result.value ≈ native(x) rtol = 2e-6
            expected = [iszero(v) ? 0.0 : sign(v) * sqrt(5) + 2v / sqrt((1 + v^2)^2 - 1) for v in x]
            @test length(result.grad) == length(x)
            @test all(isapprox.(result.grad, expected; rtol = 2e-6))
        end
    end
end
end
