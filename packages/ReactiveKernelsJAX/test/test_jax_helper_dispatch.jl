module JAXHelperDispatchTests
using ReactiveKernels, Test
using LinearAlgebra: Transpose
include("jax_python.jl")

@traceable probe(v) = v[1]
probe(v::Vector{Float64}) = v[1] + 10.0
@kernel parity(v) = begin
    y = probe(v)
    return y
end
@traceable through_alias(v) = begin
    w = v
    w isa Vector ? probe(w) : -1.0
end
@kernel supplied(a::Float64, v) = begin
    q = through_alias(v)
    y = a * q
end

@traceable scaled(v) = v[1]
scaled(v::Vector{Float64}; factor = 3.0) = factor * v[1]
@kernel omitted(v::Vector{Float64}) = begin
    y = scaled(v)
end
@kernel prepared(a::Float64, v::Vector{Float64}) = begin
    b = probe(v)
    y = a * b
end

# The positional method wins without keywords. With a keyword Julia calls
# the broader method, even for the same argument type.
@traceable shifted(x; by = 1.0) = x + by
@traceable shifted(x::Float64) = x * x
@kernel both(x::Float64) = begin
    y = shifted(x) + shifted(x; by = 4.0)
end

@traceable twice(x) = x
twice(x::Float64) = 2x
@kernel dotted(v::Vector{Float64}) = begin
    y = sum(twice.(v))
end

plain(x) = x
plain(x::Transpose{<:Any,<:AbstractVector}) = vec(x)
rates(a, b) = plain([-a b; a -b])
@kernel own_methods(a::Float64, b::Float64) = begin
    G = rates(a, b)
    total = G[1, 1] + 2 * G[1, 2] + 3 * G[2, 1]
end
@kernel prepared_matrix(x::Float64, a::Float64, b::Float64) = begin
    G = rates(a, b)
    total = x * G[1, 2]
end
@kernel scaled_columns(x::Float64, v::Vector{Float64}) = begin
    A = hcat(v, v)
    total = sum(plain(x * A + A))
end
@kernel joined_rows(A::AbstractMatrix{Float64}) = begin
    total = size(plain(hcat(A, A)), 1)
end

@testset "Julia dispatch on a computed matrix" begin
    @test jax_source(own_methods; have = (:a, :b), want = :total) isa JAXSource
    # hcat can return a transposed vector. The same input shape can select
    # either method, and JAX cannot distinguish the two representations.
    row = transpose([1.0, 2.0])
    @test plain(hcat(row, row)) isa Vector
    @test plain(hcat(Matrix(row), Matrix(row))) isa Matrix
    @test_throws "which method of `plain`" jax_source(joined_rows; have = (:A,), want = :total)
    rk_jax_test_cases([
        (; name = "literal in a plain helper", kernel = own_methods, args = (2.0, -3.0),
           have = (:a, :b), data = (), want = :total, grad = 2.0),
        (; name = "prepared literal", kernel = prepared_matrix, args = (1.5, 2.0, -3.0),
           have = (:x, :a, :b), data = (:a, :b), want = :total, grad = -3.0),
        [(; name = "computed columns of length $n", kernel = scaled_columns, args = (1.5, ones(n)),
            have = (:x, :v), data = (), want = :total, grad = 2.0 * n) for n in (0, 3, 64)]...,
    ])
end

@testset "caller-supplied array types on unannotated ports" begin
    # A graph's inferred type alone cannot distinguish a vector from a view.
    g = Graph()
    a = value!(g, :a, Float64)
    v = value!(g, :v, Vector{Float64})
    q = value!(g, :q, Float64)
    y = value!(g, :y, Float64)
    add!(g, v => q, probe)
    add!(g, (a, q) => y, *)
    p = plan(g; have = (a, v), want = (y,))
    for data in (nothing, (:v,))
        @test_throws "which method of `probe`" jax_source(p; data, types = (; a = Float64))
        @test jax_source(p; data, types = (; v = Vector{Float64})) isa JAXSource
    end
    for (types, data) in (((Float64, Vector{Float64}), nothing),
                          ((; v = Vector{Float64}), (:v,)), (nothing, (; v = [2.0])))
        src = jax_source(supplied; have = (:a, :v), want = :y, types, data)
        if rk_jax_available()
            for x in ([2.0], [-4.0, 3.0])
                got = rk_jax_evaluate(src, :kernel, (2.0, x); prepare = data !== nothing, grad = true)
                @test got.value == 2 * probe(x)
                @test got.grad == probe(x)
            end
        end
    end
end

@testset "jax_source follows Julia dispatch across recorded and plain methods" begin
    for v in ([2.0], [2])
        src = jax_source(parity; have = (:v,), want = :y, types = (; v = typeof(v)))
        if rk_jax_available()
            for jit in (false, true)
                @test rk_jax_evaluate(src, :kernel, (v,); jit).value == probe(v)
            end
        end
    end
    rk_jax_test_cases([
        (; name = "omitted keyword", kernel = omitted, args = ([2.0],), have = (:v,),
           data = (), want = :y, grad = [3.0]),
        (; name = "prepared data", kernel = prepared, args = (0.5, [-3.0, 4.0]), have = (:a, :v),
           data = (:v,), want = :y, grad = 7.0),
        (; name = "both records", kernel = both, args = (2.0,), have = (:x,),
           data = (), want = :y, grad = 5.0),
        (; name = "broadcast", kernel = dotted, args = ([2.0, -3.0],), have = (:v,),
           data = (), want = :y, grad = [2.0, 2.0]),
    ])
end

end
