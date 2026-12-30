# A view and a `Vector` are one array in JAX, so a module cannot follow a method that only one of
# them selects. That also holds for an array inside of a tuple, a named tuple or a record.
using ReactiveKernels, ReactiveKernelsJAX, Test
isdefined(@__MODULE__, :rk_jax_test_cases) || include("jax_python.jl")

module JAXStorageInRecords
using ReactiveKernels
struct Held{A}; a::A; s::Float64; end
const Pair_ = Tuple{Vector{Float64},Float64}
const Named = @NamedTuple{a::Vector{Float64}, s::Float64}
const Counted = Tuple{Vector{Float64},Int}
@traceable stored(p::Tuple{Vector{Float64},Any}, s) = 2s
@traceable stored(p::Tuple, s) = 3s
@traceable stored(p::NamedTuple{(:a, :s),<:Tuple{Vector{Float64},Any}}, s) = 2s
@traceable stored(p::NamedTuple, s) = 3s
@traceable stored(p::Held{Vector{Float64}}, s) = 2s
@traceable stored(p::Held, s) = 3s
@traceable stored(v::Vector{Float64}, s) = 2s
@traceable stored(v::AbstractVector, s) = 3s
@traceable nested(p::Tuple{Tuple{Vector{Float64},Any},Any}, s) = 2s
@traceable nested(p::Tuple, s) = 3s
# Every array selects the first method.
@traceable agree(p::Tuple{AbstractVector,Any}, s) = 2s + sum(p[1])
@traceable agree(p::Tuple{Number,Any}, s) = 3s
# The number of dimensions is known.
@traceable ranked(p::Held{<:AbstractVector}, s) = 2s
@traceable ranked(p::Held{<:AbstractMatrix}, s) = 3s
@traceable ranked(p::Held{<:Tuple{AbstractVector,Any}}, s) = 5s
@traceable ranked(p::Held{<:Tuple{AbstractMatrix,Any}}, s) = 7s

@kernel in_tuple(v::AbstractVector{Float64}, x::Float64) = begin r = stored((v, x), x) end
@kernel in_named_tuple(v::AbstractVector{Float64}, x::Float64) = begin r = stored((; a = v, s = x), x) end
@kernel in_record(v::AbstractVector{Float64}, x::Float64) = begin r = stored(Held(v, x), x) end
@kernel in_nested_tuple(v::AbstractVector{Float64}, x::Float64) = begin r = nested(((v, x), x), x) end
@kernel in_declared_tuple(v::Tuple{AbstractVector{Float64},Float64}, x::Float64) = begin r = stored(v, x) end

@kernel numbers(x::Float64, v::AbstractVector{Float64}) = begin r = stored((x, 2x), x) + sum(v) end
@kernel one_method(x::Float64, v::AbstractVector{Float64}) = begin r = agree((v, x), x) end
@kernel built(x::Float64, v::AbstractVector{Float64}) = begin
    r = stored((zeros(3), x), x) + stored((; a = [x, 2x], s = x), x) + stored(Held(ones(2), x), x) + nested(((zeros(2), x), x), x) + sum(v)
end
@kernel vector_rank(x::Float64, v::AbstractVector{Float64}) = begin r = ranked(Held(v, x), x) + ranked(Held((v, x), x), x) end
@kernel matrix_rank(x::Float64, v::AbstractMatrix{Float64}) = begin r = ranked(Held(v, x), x) + ranked(Held((v, x), x), x) end
@kernel of_vector(x::Float64, v::Vector{Float64}) = begin r = stored((v, x), x) + stored(Held(v, x), x) end
@kernel of_tuple(x::Float64, v::Pair_) = begin r = stored(v, x) + stored(v[1], x) + stored((v[1], x), x) end
@kernel of_named_tuple(x::Float64, v::Named) = begin r = stored(v, x) + stored(v.a, x) end
@kernel of_record(x::Float64, v::Held{Vector{Float64}}) = begin r = stored(v, x) + stored(v.a, x) end
@kernel of_integer(x::Float64, v::Counted) = begin r = stored(v, x) * v[2] + stored(v[1], x) end
end

@testset "jax_source: an array in a tuple or record can select another method" begin
    K, v = JAXStorageInRecords, [1.0, 2.0]
    @testset "$name" for name in (:in_tuple, :in_named_tuple, :in_record, :in_nested_tuple)
        spec = getfield(K, name)
        native = prepare(spec; have = (:v, :x), want = :r)
        @test (native(v, 1.0), native(view(v, 1:2), 1.0)) == (2.0, 3.0)
        for types in (nothing, (; v = Vector{Float64}))
            @test_throws "which method of" jax_source(spec; have = (:v, :x), want = :r, types)
        end
        @test_throws "which method of" jax_source(spec; have = (:x, :v), want = :r, data = (; v), types = (; x = Float64))
    end
    @test_throws "which method of" jax_source(K.in_declared_tuple; have = (:v, :x), want = :r, types = (; v = Tuple{Vector{Float64},Float64}))
end

@testset "jax_source: an array of a known type in a tuple or record selects its method" begin
    K, v = JAXStorageInRecords, [1.0, 2.0]
    case(k, v, data...) = (; name = "$(typeof(v)) $data", kernel = k, args = (0.5, v), have = (:x, :v), data, want = :r, grad = true)
    rk_jax_test_cases([[case(k, v, data...) for k in (K.numbers, K.one_method, K.built, K.vector_rank) for data in ((), (:v,))];
                       case(K.matrix_rank, [1.0 2.0; 3.0 4.0]);
                       case(K.of_vector, v);
                       [case(k, value, data...) for data in ((), (:v,)) for (k, value) in
                        ((K.of_tuple, (v, 1.0)), (K.of_named_tuple, (a = v, s = 1.0)), (K.of_integer, (v, 3)))]])
    # A module takes a record as the tuple of its fields.
    record = K.Held(v, 1.0)
    src = jax_source(K.of_record; have = (:x, :v), want = :r)
    @test jax_source(K.of_record; have = (:x, :v), want = :r, data = (; v = record), types = (; x = Float64)) isa JAXSource
    if rk_jax_available()
        got = only(rk_jax_evaluate_cases([(; src, args = (0.5, (record.a, record.s)), grad = true, prepare = false)]))
        @test (got.value, got.grad) == (prepare(K.of_record; want = :r)(0.5, record), 4.0)
    end
end
