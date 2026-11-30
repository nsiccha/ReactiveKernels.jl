module WeightedDeclarationProofTests
using Test, ReactiveKernels
import Enzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
const RK = ReactiveKernels

@kernel weighted(x::Vector{Float64}, w::Vector{Float64}, y::Vector{Float64},
                 a::Float64, b::Float64, sigma::Float64) = begin
    mu = a .+ b .* x
    scales = sigma .* w
    cells = plate(y, mu, scales) do yi, mi, si
        cell::Float64 = si > 0 ? normal(mi, si).logpdf(yi) : -Inf
        cell
    end
    total = sum(cells)
    return total
end
# The declared element type is not necessarily the type passed by broadcast:
# this caller-owned container deliberately broadcasts an integer replacement.
struct IntegerBroadcastResponse <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(x::IntegerBroadcastResponse) = size(x.values)
Base.IndexStyle(::Type{IntegerBroadcastResponse}) = IndexLinear()
Base.getindex(x::IntegerBroadcastResponse, i::Int) = x.values[i]
Base.Broadcast.broadcastable(x::IntegerBroadcastResponse) = Int.(x.values)

@kernel custom_response(x::Vector{Float64}, w::Vector{Float64}, y::IntegerBroadcastResponse,
                        a::Float64, b::Float64, sigma::Float64) = begin
    mu = a .+ b .* x
    scales = sigma .* w
    cells = plate(y, mu, scales) do yi, mi, si
        si > 0 ? normal(mi, si).logpdf(yi) : -Inf
    end
    total = sum(cells)
    return total
end
@kernel converted_custom_response(x::Vector{Float64}, w::Vector{Float64}, y::IntegerBroadcastResponse,
                                  a::Float64, b::Float64, sigma::Float64) = begin
    mu = a .+ b .* x
    scales = sigma .* w
    cells = plate(y, mu, scales) do yi, mi, si
        si > 0 ? normal(mi, si).logpdf(Float64(yi)) : -Inf
    end
    total = sum(cells)
    return total
end

fits(k) = count(x -> x isa RK._LSWeightedStatistics, k.constants)
native(x, w, y, a, b, sigma) = sum(eachindex(y); init=0.0) do i
    s = sigma*w[i]
    s > 0 ? -log(2pi)/2 - log(s) - 0.5*((y[i] - a - b*x[i])/s)^2 : -Inf
end
function gradient(f, args...)
    first(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
        map(Enzyme.Active, args)...))
end

@testset "weighted algebra proves source checks and identity assignments" begin
    kernels = Any[]
    for n in (0, 1, 40, 160)
        x, y = sin.(1:n), cos.(1:n)
        w = [isodd(i) ? 0.75 : 1.5 for i in 1:n]
        k = prepare(weighted; bound=(;x,w,y))
        literal = prepare(weighted; bound=(;x,w,y), bound_statistics=false)
        @test fits(k) == (n >= 40)
        for sigma in (-1.0, 0.0, 0.8)
            expected = native(x,w,y,0.2,-0.5,sigma)
            @test isequal(k(0.2,-0.5,sigma),expected) || k(0.2,-0.5,sigma) ≈ expected
            @test isequal(k(0.2,-0.5,sigma),literal(0.2,-0.5,sigma)) ||
                k(0.2,-0.5,sigma) ≈ literal(0.2,-0.5,sigma)
        end
        reference(a,b,sigma) = native(x,w,y,a,b,sigma)
        @test collect(gradient(k,0.2,-0.5,0.8)) ≈ collect(gradient(reference,0.2,-0.5,0.8))
        @test all(iszero, gradient(k,0.2,-0.5,-1.0))
        @test_throws MethodError k(0.2,-0.5,1)
        n >= 40 && push!(kernels,k)
    end
    @test typeof(kernels[1]) === typeof(kernels[2])
    @test RK.code_expr(kernels[1]) == RK.code_expr(kernels[2])

    # Unknown/wrong check operands and genuinely converting declarations are
    # unsupported algebra, not permission to discard the authored operation.
    env = Dict{Symbol,Any}(:s=>RK._ls_monomial(:scale))
    check = RK._AuthoredInputCheck{Float64,:scale}()
    checked = Expr(:block, Expr(:call, GlobalRef(RK,:_input_check),QuoteNode(check),:s), :(log(s)))
    proof(ex,T) = RK._ls_poly(ex,copy(env),@__MODULE__,0,
        Dict{Symbol,Any}(:s=>T),Dict{Symbol,Any}())
    @test first(proof(checked,Float64)) == RK._ls_monomial(:logscale)
    @test_throws RK._LSUnsupported proof(checked,Any)
    @test_throws RK._LSUnsupported proof(checked,Int)
    converting = :(begin local t::Float32; t=log(s); t end)
    @test_throws RK._LSUnsupported proof(converting,Float64)
    late_converting = :(begin t=log(s); local t::Float32; t end)
    @test_throws RK._LSUnsupported proof(late_converting,Float64)
    unchanged = :(begin local t::Float64; t=log(s); identity(t) end)
    @test first(proof(unchanged,Float64)) == RK._ls_monomial(:logscale)
end
@testset "custom broadcast cell types retain the checked weighted fallback" begin
    for n in (0, 40, 160)
        x, w = sin.(1:n), ones(n)
        y = IntegerBroadcastResponse(Float64.(mod.(1:n, 5)))
        original = copy(y.values)
        bound = (; x, w, y)
        k = prepare(custom_response; bound)
        literal = prepare(custom_response; bound, bound_statistics=false)
        @test fits(k) == 0
        if n == 0
            @test k(0.2,-0.5,0.8) === literal(0.2,-0.5,0.8) === 0.0
        else
            @test_throws MethodError k(0.2,-0.5,0.8)
            @test_throws MethodError literal(0.2,-0.5,0.8)
        end
        @test k(0.2,-0.5,-1.0) === literal(0.2,-0.5,-1.0) === (n == 0 ? 0.0 : -Inf)
        # The container itself remains accepted when the caller explicitly
        # converts the replacement's integer cells at its typed law boundary.
        converted = prepare(converted_custom_response; bound)
        @test converted(0.2,-0.5,0.8) ≈ native(x,w,y.values,0.2,-0.5,0.8)
        @test y.values == original
    end
end

end
