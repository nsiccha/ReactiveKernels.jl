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

# The type of an array says as little of its storage: `V` in `f(v::V) where V` is `Vector{Float64}`
# in the translation, and Julia can have the type of a view. A type written in the program is exact.
module JAXTypesOfArrays
using ReactiveKernels
struct Box{A}; a::A; end
@traceable made(::Type{Vector{Float64}}, s) = 2s
@traceable made(::Type{T}, s) where {T} = 3s
@traceable through(v::V, s) where {V} = made(V, s)
@traceable boxed(b::Box{A}, s) where {A} = made(A, s)
@traceable beside(::Type{T}, v::AbstractVector, s) where {T} = made(T, s) + sum(v)
@traceable asks(v::V, s) where {V} = V <: Vector ? 2s : 3s
@traceable same(v::V, w, s) where {V} = w isa V ? 2s : 3s
@traceable optional(v::V, s) where {V} = Union{V,Nothing} <: Union{Vector{Float64},Nothing} ? 2s : 3s
@traceable wrapped(v::V, s) where {V} = Type{V} <: Type{Vector{Float64}} ? 2s : 3s
@traceable decided(v::V, s) where {V} = (V <: AbstractVector ? 2s : 3s) + (V <: Number ? 5s : 7s) + (s isa V ? 11s : 13s)
@traceable entries(v::AbstractVector{T}, s) where {T} = T <: Float64 ? 2s : 3s
@traceable of_entries(rows, s) = made(eltype(rows), s)
@traceable known_first(v, s) = through(zeros(3), s) + 10through(v, s)
@traceable known_last(v, s) = 10through(v, s) + through(zeros(3), s)
@traceable counts(::Vector{Int}, s) = 2s
@traceable counts(::AbstractVector, s) = 3s
@traceable counts_of(n::V, s) where {V} = V <: Vector ? 5s : 7s
# Its lowered code is translated.
plain(v::V, s) where {V} = made(V, s)

@kernel written(x::Float64, v::AbstractVector{Float64}) = begin
    r = made(Vector{Float64}, x) + made(Matrix{Float64}, x) + made(Float64, x) + beside(Vector{Float64}, v, x)
end
@kernel built(x::Float64, v::AbstractVector{Float64}) = begin
    r = made(typeof(zeros(3)), x) + through(zeros(3), x) + boxed(Box(zeros(3)), x) + (zeros(3) isa Vector{Float64} ? 2x : 3x) + sum(v)
end
@kernel declared(x::Float64, v::Vector{Float64}) = begin
    r = made(typeof(v), x) + through(v, x) + plain(v, x) + asks(v, x) + optional(v, x) + wrapped(v, x) + beside(Vector{Float64}, v, x)
end
@kernel declared_integers(x::Float64, n::Vector{Int}) = begin r = counts(n, x) + counts_of(n, x) + first(n) * x end
@kernel declared_pair(x::Float64, p::Tuple{Vector{Int},Vector{Float64}}) = begin r = counts(p[1], x) + through(p[2], x) + sum(p[2]) end
@kernel any_storage(x::Float64, v::AbstractVector{Float64}) = begin r = decided(v, x) + entries(v, x) + made(eltype(v), x) + sum(v) end

@kernel by_typeof(x::Float64, v::AbstractVector{Float64}) = begin r = made(typeof(v), x) end
@kernel by_parameter(x::Float64, v::AbstractVector{Float64}) = begin r = through(v, x) end
@kernel by_lowered(x::Float64, v::AbstractVector{Float64}) = begin r = plain(v, x) end
@kernel by_record(x::Float64, v::AbstractVector{Float64}) = begin r = boxed(Box(v), x) end
@kernel by_subtype(x::Float64, v::AbstractVector{Float64}) = begin r = asks(v, x) end
@kernel by_isa(x::Float64, v::AbstractVector{Float64}) = begin r = same(v, zeros(3), x) end
@kernel by_union(x::Float64, v::AbstractVector{Float64}) = begin r = optional(v, x) end
@kernel by_type_of_type(x::Float64, v::AbstractVector{Float64}) = begin r = wrapped(v, x) end
@kernel by_eltype(x::Float64, v::AbstractVector{Float64}) = begin r = of_entries((v, v), x) end
@kernel after_known(x::Float64, v::AbstractVector{Float64}) = begin r = known_first(v, x) end
@kernel before_known(x::Float64, v::AbstractVector{Float64}) = begin r = known_last(v, x) end
end

@testset "jax_source: a type read from an array that can be a view" begin
    K, v = JAXTypesOfArrays, [1.0, 2.0]
    @testset "$name" for name in (:by_typeof, :by_parameter, :by_lowered, :by_record, :by_subtype, :by_isa, :by_union, :by_type_of_type, :by_eltype, :after_known, :before_known)
        spec = getfield(K, name)
        native = prepare(spec; have = (:x, :v), want = :r)
        @test native(1.0, v) != native(1.0, view(v, 1:2))
        @test_throws JAXEmissionError jax_source(spec; have = (:x, :v), want = :r)
        @test_throws JAXEmissionError jax_source(spec; have = (:x, :v), want = :r, data = (; v), types = (; x = Float64))
    end
    rk_jax_test_cases([(; name = "$name $data", kernel = getfield(K, name), args = (0.5, v), have = (:x, :v), data, want = :r, grad = true)
                       for name in (:written, :built, :declared, :any_storage) for data in ((), (:v,))])
    rk_jax_test_cases([(; name = "$name $data", kernel = k, args = (0.5, value), have = (:x, name), data, want = :r, grad = true)
                       for (k, name, value) in ((K.declared_integers, :n, [3, 1]), (K.declared_pair, :p, ([3, 1], v))) for data in ((), (name,))])
end
