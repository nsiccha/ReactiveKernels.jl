module WeightedRuntimeTypesTests
using Test, ReactiveKernels
import Enzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
const RK = ReactiveKernels

# The weighted law of test_weighted_declaration_proof.jl with undeclared data
# ports, as ReactiveKernelsPPL lowers a model: no declaration gives the cells'
# types, so the statistics arm is taken only for a binding and live values
# whose cells are `Float64` (`_ls_scale_law`'s runtime-typed law), and every
# other binding runs the authored rows with their checks.
@kernel undeclared(x, w, y, a::Float64, b::Float64, sigma::Float64) = begin
    mu = a .+ b .* x
    scales = sigma .* w
    cells = plate(y, mu, scales) do yi, mi, si
        cell::Float64 = si > 0 ? normal(mi, si).logpdf(yi) : -Inf
        cell
    end
    total = sum(cells)
    return total
end
# The same law with the response declared abstractly, as RKPPL declares its
# responses: only the binding's concrete type decides the cells.
@kernel abstract_response(x, w, y::AbstractVector{Float64}, a::Float64, b::Float64,
                          sigma::Float64) = begin
    mu = a .+ b .* x
    scales = sigma .* w
    cells = plate(y, mu, scales) do yi, mi, si
        cell::Float64 = si > 0 ? normal(mi, si).logpdf(yi) : -Inf
        cell
    end
    total = sum(cells)
    return total
end
# A container whose broadcast cells are not its elements (as in
# test_weighted_declaration_proof.jl), here passed to an undeclared port.
struct IntegerBroadcastResponse <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(x::IntegerBroadcastResponse) = size(x.values)
Base.IndexStyle(::Type{IntegerBroadcastResponse}) = IndexLinear()
Base.getindex(x::IntegerBroadcastResponse, i::Int) = x.values[i]
Base.Broadcast.broadcastable(x::IntegerBroadcastResponse) = Int.(x.values)

statistics(k) = [c for c in k.constants if c isa RK._LSWeightedStatistics]
native(x, w, y, a, b, sigma) = sum(eachindex(y); init=0.0) do i
    s = sigma*w[i]
    s > 0 ? -log(2pi)/2 - log(s) - 0.5*((y[i] - a - b*x[i])/s)^2 : -Inf
end
gradient(f, args...) = first(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
    map(Enzyme.Active, args)...))
# The value, or the type of the exception raised.
outcome(f, args...) = try f(args...) catch err typeof(err) end
same(a, b) = a isa Number && b isa Number ? (isequal(a, b) || a ≈ b) : a === b

@testset "undeclared ports: the weighted statistics read the binding's cell types" begin
    n = 160
    x, y = sin.(1:n), cos.(1:n)
    w = [isodd(i) ? 0.75 : 1.5 for i in 1:n]
    k = prepare(undeclared; bound=(; x, w, y))
    literal = prepare(undeclared; bound=(; x, w, y), bound_statistics=false)
    @test length(statistics(k)) == 1
    @test only(statistics(k)).fit.usable
    @test isempty(statistics(literal))
    for sigma in (-1.0, 0.0, 0.8)
        @test isequal(k(0.2, -0.5, sigma), literal(0.2, -0.5, sigma)) ||
            k(0.2, -0.5, sigma) ≈ literal(0.2, -0.5, sigma)
        @test isequal(k(0.2, -0.5, sigma), native(x, w, y, 0.2, -0.5, sigma)) ||
            k(0.2, -0.5, sigma) ≈ native(x, w, y, 0.2, -0.5, sigma)
    end
    reference(a, b, sigma) = native(x, w, y, a, b, sigma)
    @test collect(gradient(k, 0.2, -0.5, 0.8)) ≈ collect(gradient(reference, 0.2, -0.5, 0.8))
    @test all(iszero, gradient(k, 0.2, -0.5, -1.0))

    # Integer columns read as numbers give `Float64` rows: still the statistics.
    xi = [mod(i, 7) - 3 for i in 1:n]
    k = prepare(undeclared; bound=(; x = xi, w, y))
    @test only(statistics(k)).fit.usable
    @test k(0.2, -0.5, 0.8) ≈ native(xi, w, y, 0.2, -0.5, 0.8)

    # Cells that are not `Float64` run the authored rows and their checks, as
    # the program without the statistics does: integer responses, and a
    # container whose broadcast cells differ from its elements.
    for response in ([mod(i, 5) for i in 1:n], IntegerBroadcastResponse(Float64.(mod.(1:n, 5))))
        k = prepare(undeclared; bound=(; x, w, y = response))
        literal = prepare(undeclared; bound=(; x, w, y = response), bound_statistics=false)
        @test !any(s -> s.fit.usable, statistics(k))
        for sigma in (-1.0, 0.8)
            @test same(outcome(k, 0.2, -0.5, sigma), outcome(literal, 0.2, -0.5, sigma))
        end
    end

    # An abstract declaration leaves the cells to the binding: a dense vector
    # gives the statistics, a declared subtype whose broadcast cells are
    # integers runs the authored rows and their checks.
    k = prepare(abstract_response; bound=(; x, w, y))
    @test only(statistics(k)).fit.usable
    @test k(0.2, -0.5, 0.8) ≈ native(x, w, y, 0.2, -0.5, 0.8)
    response = IntegerBroadcastResponse(Float64.(mod.(1:n, 5)))
    k = prepare(abstract_response; bound=(; x, w, y = response))
    literal = prepare(abstract_response; bound=(; x, w, y = response), bound_statistics=false)
    @test !any(s -> s.fit.usable, statistics(k))
    for sigma in (-1.0, 0.8)
        @test same(outcome(k, 0.2, -0.5, sigma), outcome(literal, 0.2, -0.5, sigma))
    end
end

end
