module TestJSUnaryOperators

# Julia's one-operand `*` and `+` of a number, and `&`, `|` and `xor` of an
# integer, return their operand; `+` and `-` of a `Bool` are `Int`s.
# `js_source` refused `*` of an `Int64` or `Float64` and `&`, `|` and `xor` of
# an `Int64` ("has no JavaScript translation"). Each module here runs in Node
# against the native kernel, which checks values, signed zeros and types.
# Snag unary-multiplica-9c7a936d's C++ twin is test_cpp_unary_operators.jl.

using ReactiveKernels
import ReactiveKernelsJS
using Test

const NODE = ReactiveKernelsJS.default_node() !== nothing

@kernel js_integer_product(n::Int64) = *(n)
@kernel js_floating_product(x::Float64) = *(x)
@kernel js_integer_identities(m::Int64) = *(m) + +(m) + (&)(m) + |(m) + xor(m) - -(m)
@kernel js_floating_identities(x::Float64) = begin
    y = *(x)
    z = +(x)
    w = -(x)
    return y
end
@kernel js_bool_times(b::Bool) = *(b)
@kernel js_bool_and(b::Bool) = (&)(b)
@kernel js_bool_or(b::Bool) = |(b)
@kernel js_bool_xor(b::Bool) = xor(b)
@kernel js_bool_plus(b::Bool) = +(b)
@kernel js_bool_minus(b::Bool) = -(b)
# `+` of a Bool, an Int64, stored into an Int64 vector.
@kernel js_bool_plus_store(b::Vector{Bool}) = begin
    r = begin
        out = fill(0, length(b))
        for i in eachindex(b)
            out[i] = +(b[i])
        end
        out
    end
end
# One-operand calls in a loop over a vector and in a plain helper, which
# becomes a JavaScript function of its own.
js_unary_extent(n) = *(n) + (&)(n)
@kernel js_unary_density(u::Vector{Float64}, s::Float64, k::Int64) = begin
    lp = begin
        t = 0.0
        for i in eachindex(u)
            t += *(s * u[i]) * +(u[i])
        end
        *(t) + js_unary_extent(k)
    end
end

const FLOATS = [(-1.5,), (0.0,), (-0.0,), (1.5,), (Inf,), (-Inf,), (NaN,)]
const INTS = [(-3,), (0,), (3,), (2^53,), (-(2^53),)]
const BOOLS = [(false,), (true,)]
const CASES = [
    (:js_integer_product, js_integer_product, (:n,), (:js_integer_product,), (; n = Int64), INTS),
    (:js_floating_product, js_floating_product, (:x,), (:js_floating_product,), (; x = Float64), FLOATS),
    (:js_integer_identities, js_integer_identities, (:m,), (:js_integer_identities,), (; m = Int64),
     [(-7,), (0,), (5,), (2^50,)]),
    (:js_floating_identities, js_floating_identities, (:x,), (:y, :z, :w), (; x = Float64), FLOATS),
    (:js_bool_times, js_bool_times, (:b,), (:js_bool_times,), (; b = Bool), BOOLS),
    (:js_bool_and, js_bool_and, (:b,), (:js_bool_and,), (; b = Bool), BOOLS),
    (:js_bool_or, js_bool_or, (:b,), (:js_bool_or,), (; b = Bool), BOOLS),
    (:js_bool_xor, js_bool_xor, (:b,), (:js_bool_xor,), (; b = Bool), BOOLS),
    (:js_bool_plus, js_bool_plus, (:b,), (:js_bool_plus,), (; b = Bool), BOOLS),
    (:js_bool_minus, js_bool_minus, (:b,), (:js_bool_minus,), (; b = Bool), BOOLS),
    (:js_bool_plus_store, js_bool_plus_store, (:b,), (:r,), (; b = Vector{Bool}),
     [(Bool[],), ([false],), ([true, false, true],)]),
    (:js_unary_density, js_unary_density, (:u, :s, :k), (:lp,), (; u = Vector{Float64}, s = Float64, k = Int64),
     [(Float64[], 1.5, 2), ([0.25], 1.5, -1), ([-1.0, 2.0], -0.5, 0), (fill(0.5, 31), 1.5, 7),
      ([NaN, 1.0], 1.0, 1)]),
]

agree(a::Bool, b::Bool) = a === b
agree(a::Real, b::Real) = typeof(a) === typeof(b) &&
    (isnan(a) ? isnan(b) : iszero(a) ? iszero(b) && signbit(a) == signbit(b) :
                           isapprox(a, b; rtol = 1e-12, atol = 0))
agree(a::AbstractVector, b::AbstractVector) = typeof(a) === typeof(b) && length(a) == length(b) &&
    all(agree.(a, b))
agree(a, b) = false

@testset "js_source of one-operand operators" begin
    @testset "Node agrees with native: $name ($vectors)" for (name, k, have, want, types, cases) in CASES,
                                                             vectors in (:array, :float64array)
        source = ReactiveKernels.js_source(k; have, want, types, name)
        if !NODE
            @test_skip "no node on the PATH"
            continue
        end
        native = prepare(k; have, want)
        outcomes = ReactiveKernels.js_run(source, name, cases; vectors)
        for (c, r) in zip(cases, outcomes)
            expected = native(c...)
            @test !r.inputs_mutated
            @test r.error === nothing
            r.error === nothing || continue
            outputs(x) = length(want) == 1 ? (x,) : x
            @test typeof(r.value) == typeof(expected)
            @test all(agree(outputs(expected)[j], outputs(r.value)[j]) for j in eachindex(want))
        end
    end

    @testset "the operand itself, with no operator in the source" begin
        for (name, k) in ((:js_integer_product, js_integer_product), (:js_floating_product, js_floating_product))
            source = ReactiveKernels.js_source(k; name)
            main = source[findfirst("export function $name(", source)[1]:end]
            @test !occursin('*', main)
        end
        source = ReactiveKernels.js_source(js_integer_identities; name = :js_integer_identities)
        main = source[findfirst("export function js_integer_identities(", source)[1]:end]
        @test !any(occursin(main), ('*', '&', '|', '^'))
    end
end

end
