# Writes for which the author has a method of their own, as for a number type of theirs. It may write something else or into
# another entry than Julia's, so the gradient refuses it. The same writes of a type without such a method are taken.
using ReactiveKernels, ReactiveKernelsDerivatives, Test
isdefined(@__MODULE__, :difference) || include("differences.jl")

module OwnWrites
using ReactiveKernels
struct Three <: Real end
struct Four <: Real end
Base.convert(::Type{Float64}, ::Three) = 3.0
Base.convert(::Type{Float64}, ::Four) = 4.0
Base.fill!(x::Array{Float64}, ::Three) = (for i in eachindex(x); x[i] = 50.0; end; x)
Base.setindex!(x::Vector{Float64}, ::Three, i::Int) = (x[1] = 22.0; x)
Base.setindex!(x::Matrix{Float64}, ::Three, i::Int, j::Int) = (x[1] = 22.0; x)
struct Held <: AbstractVector{Float64}; v::Vector{Float64}; end
struct Kept <: AbstractVector{Float64}; v::Vector{Float64}; end
Base.size(h::Union{Held,Kept}) = size(h.v)
Base.getindex(h::Union{Held,Kept}, i::Int) = h.v[i]
Base.copyto!(x::Vector{Float64}, h::Held) = (for i in eachindex(x); x[i] = 10 * h.v[i]; end; x)

"The kernel and the plain function with `line` between an array that they make and what reads it."
function of(line, T)
    body = Meta.parse("begin; x = q .* 2; X = q .* y'; $line; sum(x) * q[2] + sum(abs2, X); end")
    kernel = Core.eval(@__MODULE__, :(@kernel $(gensym(:write))(q::Vector{Float64}, y::Vector{Float64}, v::$T) = begin; lp::Float64 = $body; end))
    kernel, Core.eval(@__MODULE__, :((q, y, v) -> $(deepcopy(body))))
end
const WRITES = ["x[2] = v" => :setindex!, "for i in 2:3; x[i] = v; end" => :setindex!, "X[2, 1] = v" => :setindex!, "x .= v" => :fill!, "X .= v" => :fill!]
end

@testset "a write by a method of the author's is refused: $line" for (line, f) in [OwnWrites.WRITES; "x .= v" => :copyto!]
    kernel, _ = OwnWrites.of(line, f === :copyto! ? OwnWrites.Held : OwnWrites.Three)
    @test_throws "runs a method of yours for `$f` here, which the gradient does not take" gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "a write of what has no such method is taken: $line" for (line, v) in [[line => OwnWrites.Four() for (line, _) in OwnWrites.WRITES]; "x .= v" => OwnWrites.Kept([1.0, 2.0, 3.0])]
    kernel, plain = OwnWrites.of(line, typeof(v))
    args = ([0.5, -0.8, 1.5], [1.1, 0.4, -0.6], v)
    value, slope = prepare(gradient_kernel(kernel; active = :q, want = :lp))(args...)
    by_julia = Base.invokelatest(plain, args...)
    @test value ≈ by_julia
    @test slope ≈ difference((x...) -> Base.invokelatest(plain, x...), args, 1) rtol = 1e-6
end
