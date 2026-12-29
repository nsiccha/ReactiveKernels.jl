module JAXHelperDispatchTests
using ReactiveKernels, Test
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
