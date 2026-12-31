# `f(Float64)` passes a `Type{Float64}`, and `typeof((Float64, 1.0))` is `Tuple{DataType,Float64}`.
using ReactiveKernels, ReactiveKernelsJAX, Test
isdefined(@__MODULE__, :rk_jax_test_cases) || include("jax_python.jl")

module JAXTypesInTuples
using ReactiveKernels
struct Holder{A,B}; a::A; b::B; end
@traceable alone(::Type{Float64}, s) = 2s
@traceable alone(::DataType, s) = 3s
@traceable alone(::UnionAll, s) = 5s
@traceable packed(p::Tuple{Type{Float64},Any}, s) = 2s
@traceable packed(p::Tuple{DataType,Any}, s) = 3s
@traceable packed(p::Tuple{UnionAll,Any}, s) = 5s
@traceable packed(p::Tuple{Union,Any}, s) = 7s
@traceable named(p::NamedTuple{(:t, :x),<:Tuple{Type{Float64},Any}}, s) = 2s
@traceable named(p::NamedTuple{(:t, :x),<:Tuple{DataType,Any}}, s) = 3s
@traceable held(p::Holder{Type{Float64}}, s) = 2s
@traceable held(p::Holder{DataType}, s) = 3s
@traceable deep(p::Tuple{Tuple{Type{Float64},Any},Any}, s) = 2s
@traceable deep(p::Tuple{Tuple{DataType,Any},Any}, s) = 3s
@traceable bounded(p::Tuple{Type{<:Real},Any}, s) = 2s
@traceable bounded(p::Tuple{Any,Any}, s) = 3s
@traceable asks(p, s) = (p isa Tuple{Type{Float64},Any} ? 2s : 3s) + (p isa Tuple{DataType,Float64} ? 5s : 7s)
@traceable field(p, s) = fieldtype(typeof(p), 1) === DataType ? 3s : 2s
@traceable kind(s) = (typeof(Float64) === DataType ? 2s : 3s) + (typeof(Vector) === UnionAll ? 5s : 7s)
@traceable by_index(p, s) = alone(p[1], s) + p[2]
@traceable by_first(p, s) = alone(first(p), s) + last(p)
@traceable by_splat(p) = alone(p...)
@traceable by_name(p, s) = alone(p.t, s) + p.x
@traceable by_destructuring(p, s) = begin (T, y) = p; alone(T, s) * y end
@traceable converts(p, s) = p[1](s) + one(p[1]) + zero(p[1])
@traceable many(s, args...) = packed(args, s) + alone(args[1], s)
@traceable branch(p, s) = s > 0 ? p[1](2s) : 3p[2]
@traceable array_beside(p::Tuple{DataType,Vector{Float64}}, s) = 2s
@traceable array_beside(p::Tuple{DataType,AbstractVector}, s) = 3s
@traceable type_beside(p::Tuple{Type,AbstractVector{Float64}}, s) = 2s + sum(p[2])
@traceable ends(p) = last(p) + p[end] + p[lastindex(p)] + Base.tail(p)[1] + length(p)
@traceable applies(p) = p[1](p[2]) + p[firstindex(p)](1.0)
# Their lowered code is translated.
plain(s) = packed((Float64, s), s) + alone((Float64, s)[1], s)
plain_ends(p) = last(p) * length(p)

@kernel methods_(x::Float64, v::AbstractVector{Float64}) = begin
    r = packed((Float64, x), x) + 10packed((Vector, x), x) + 100packed((Union{Int,Float64}, x), x) + 1000named((; t = Float64, x), x) + sum(v)
end
@kernel nested(x::Float64, v::AbstractVector{Float64}) = begin r = deep(((Float64, x), x), x) + 10held(Holder(Float64, x), x) + 100bounded((Float64, x), x) + sum(v) end
@kernel asked(x::Float64, v::AbstractVector{Float64}) = begin r = asks((Float64, x), x) + 100field((Float64, x), x) + 1000kind(x) + sum(v) end
@kernel read(x::Float64, v::AbstractVector{Float64}) = begin
    r = by_index((Float64, x), x) + 10by_first((Vector, x), x) + 100by_splat((Float64, x)) + 1000by_name((; t = Int, x), x) + by_destructuring((Float64, x), x) + sum(v)
end
@kernel used(x::Float64, v::AbstractVector{Float64}) = begin r = converts((Float64, x), x) + 10many(x, Float64, x) + 100plain(x) + branch((Float64, x), x) + sum(v) end
@kernel ended(x::Float64, v::AbstractVector{Float64}) = begin
    r = ends((Float64, x)) + 10ends((sin, x)) + 100plain_ends((Float64, x)) + applies((Float64, x)) + 10applies((sin, x)) + sum(v)
end
@kernel stored(x::Float64, v::AbstractVector{Float64}) = begin
    p = (Float64, x * x)
    q = (; t = Float64, x = x + 1)
    r = packed(p, x) + 10by_index(p, x) + 100named(q, x) + 1000by_name(q, x) + sum(v)
end
@kernel beside(x::Float64, v::AbstractVector{Float64}) = begin r = array_beside((Float64, zeros(3)), x) + 10type_beside((Float64, v), x) + 100packed((typeof(v), x), x) end
@kernel in_plate(x::Float64, v::AbstractVector{Float64}) = begin
    @plate for i in eachindex(v)
        p = (Float64, v[i] * x)
        y[i] = packed(p, x) + 10by_index(p, v[i])
    end
    r = sum(y)
end
@kernel unknown_array(x::Float64, v::AbstractVector{Float64}) = begin r = array_beside((Float64, v), x) end
end

@testset "jax_source: a tuple that holds a type" begin
    K, v = JAXTypesInTuples, [1.0, 2.0]
    @test typeof((Float64, 1.0)) === Tuple{DataType,Float64}
    rk_jax_test_cases([(; name = "$name $data", kernel = getfield(K, name), args = (0.5, v), have = (:x, :v), data, want = :r, grad = true)
                       for name in (:methods_, :nested, :asked, :read, :used, :ended, :stored, :beside, :in_plate) for data in ((), (:v,))])
    @test_throws "which method of" jax_source(K.unknown_array; have = (:x, :v), want = :r)
end
