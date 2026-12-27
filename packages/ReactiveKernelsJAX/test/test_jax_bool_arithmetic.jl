module JAXBoolArithmeticTests
# Julia's `+` and `-` of a `Bool` convert it to `Int`: `true + true == 2`,
# `true - false == 1`, `-true == -1` and `+(true) === 1`. `jax_source` wrote
# them as JAX's bool operators, where `+` of two bools is a logical or
# (`true + true` gave 1, silently) and `-` of a bool is a Python error. Each
# module here runs in JAX against the native kernel, with Julia's result types
# for scalars. Found while probing the JAX twin of todo 1djfir8 (one-operand
# operators, test_js_unary_operators.jl).

using ReactiveKernels, Test
include("jax_python.jl")

@kernel bool_sum(b::Bool, c::Bool) = b + c
@kernel bool_difference(b::Bool, c::Bool) = b - c
@kernel bool_negation(b::Bool) = -b
@kernel bool_plus(b::Bool) = +(b)
@kernel bool_plus_twice(b::Bool) = +(b) + +(b)
@kernel bool_one_operand_sum(b::Bool) = (&)(b) + |(b) + xor(b)
@kernel bool_plus_int(b::Bool, k::Int64) = b + k
@kernel int_minus_bool(b::Bool, k::Int64) = k - b
@kernel bool_plus_literal(b::Bool) = b + true
@kernel bool_product(b::Bool, c::Bool) = b * c
@kernel bool_plus_float(b::Bool, x::Float64) = b + x
@kernel vector_sum(v::Vector{Bool}, w::Vector{Bool}) = v + w
@kernel vector_difference(v::Vector{Bool}, w::Vector{Bool}) = v - w
@kernel vector_negation(v::Vector{Bool}) = -v
@kernel broadcast_sum(v::Vector{Bool}, w::Vector{Bool}) = v .+ w
@kernel broadcast_difference(v::Vector{Bool}, w::Vector{Bool}) = v .- w
@kernel broadcast_scalar(v::Vector{Bool}, b::Bool) = v .+ b
@kernel summed_broadcast(v::Vector{Bool}, w::Vector{Bool}) = sum(v .+ w)
@kernel counted_comparisons(x::Vector{Float64}) = sum((x .> 0.0) .+ (x .> 1.0))

const FLAGS = [(b, c) for b in (false, true) for c in (false, true)]
const VECTORS = [(Bool[], Bool[]), ([true, true, false], [true, false, false]), ([false, true], [true, true])]
const CASES = (
    (:bool_sum, bool_sum, FLAGS), (:bool_difference, bool_difference, FLAGS), (:bool_product, bool_product, FLAGS),
    (:bool_negation, bool_negation, [(false,), (true,)]), (:bool_plus, bool_plus, [(false,), (true,)]),
    (:bool_plus_twice, bool_plus_twice, [(false,), (true,)]),
    (:bool_one_operand_sum, bool_one_operand_sum, [(false,), (true,)]),
    (:bool_plus_literal, bool_plus_literal, [(false,), (true,)]),
    (:bool_plus_int, bool_plus_int, [(true, 2), (false, -3), (true, typemax(Int64) - 1)]),
    (:int_minus_bool, int_minus_bool, [(true, 2), (false, -3), (true, typemin(Int64) + 1)]),
    (:bool_plus_float, bool_plus_float, [(true, 2.5), (false, 2.5), (true, NaN), (true, -Inf)]),
    (:vector_sum, vector_sum, VECTORS), (:vector_difference, vector_difference, VECTORS),
    (:vector_negation, vector_negation, [(v,) for (v, _) in VECTORS]),
    (:broadcast_sum, broadcast_sum, VECTORS), (:broadcast_difference, broadcast_difference, VECTORS),
    (:broadcast_scalar, broadcast_scalar, [(v, b) for (v, _) in VECTORS for b in (false, true)]),
    (:summed_broadcast, summed_broadcast, VECTORS),
    (:counted_comparisons, counted_comparisons, [(Float64[],), ([-1.0, 0.5, 2.0, 3.0, NaN],)]),
)

@testset "jax_source of Bool arithmetic follows Julia's methods" begin
    @testset "$name" for (name, k, cases) in CASES
        # one WANT is the value itself, so a scalar keeps its Julia type
        src = jax_source(k; want = name)
        if !rk_jax_available()
            @test_skip "JAX is needed (RK_JAX_PYTHON)"
            continue
        end
        native = prepare(k)
        for args in cases
            expected = native(args...)
            got = rk_jax_evaluate(src, :kernel, args).value
            if expected isa AbstractVector
                @test got isa AbstractVector && length(got) == length(expected) && all(got .== expected)
            else
                @test typeof(got) === typeof(expected)
                @test isequal(got, expected)
            end
        end
    end

    @testset "a Bool result keeps its operands; an integer one casts them" begin
        @test !occursin("dtype=jnp.int64", jax_source(bool_product).text)
        @test !occursin("dtype=jnp.int64", jax_source(bool_plus_float).text)
        @test occursin("jnp.asarray(b, dtype=jnp.int64) + jnp.asarray(c, dtype=jnp.int64)", jax_source(bool_sum).text)
        # a literal `true` is the integer literal 1
        @test occursin("jnp.asarray(b, dtype=jnp.int64) + 1", jax_source(bool_plus_literal).text)
    end
end

end
