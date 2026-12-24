module TestJSTrigDomain

# Julia's `sin`, `cos` and `tan` raise a DomainError for an infinite argument,
# where JavaScript's `Math.sin`, `Math.cos` and `Math.tan` return NaN. A NaN
# argument gives NaN in both. `js_source` translated the three to the `Math`
# functions, so a module returned NaN where the native kernel throws (found
# while handling snag js-source-comple-36c0fac9). Each module here runs in
# Node against the native kernel: an exception must be the same Julia
# exception, a value must have native's type, value and signed zero.

using ReactiveKernels
import ReactiveKernelsJS
using Test

const NODE = ReactiveKernelsJS.default_node() !== nothing

@kernel js_trig_sin(x::Float64) = sin(x)
@kernel js_trig_cos(x::Float64) = cos(x)
@kernel js_trig_tan(x::Float64) = tan(x)
# An infinite argument computed at run time: `x * s` overflows for large `s`.
@kernel js_trig_scaled(x::Float64, s::Float64) = begin
    a = sin(x * s)
    b = cos(x * s) + tan(x)
end
# An integer argument, which is never infinite.
@kernel js_trig_integer(n::Int64) = sin(n) + cos(n) * tan(n)
# A broadcast over a vector, and a loop in a plain helper, which becomes a
# JavaScript function of its own.
js_trig_total(v) = begin
    t = 0.0
    for x in v
        t += cos(x)
    end
    t
end
@kernel js_trig_vector(v::Vector{Float64}) = begin
    s = sin.(v)
    c = js_trig_total(v)
end

const FLOATS = [(x,) for x in (-Inf, Inf, NaN, -0.0, 0.0, 1.5, -2.0, Float64(π) / 2, 1e300, 2.0^60)]
const CASES = [
    (:js_trig_sin, js_trig_sin, (:x,), (:js_trig_sin,), (; x = Float64), FLOATS),
    (:js_trig_cos, js_trig_cos, (:x,), (:js_trig_cos,), (; x = Float64), FLOATS),
    (:js_trig_tan, js_trig_tan, (:x,), (:js_trig_tan,), (; x = Float64), FLOATS),
    (:js_trig_scaled, js_trig_scaled, (:x, :s), (:a, :b), (; x = Float64, s = Float64),
     [(0.5, 2.0), (-0.0, 1.0), (10.0, 1e308), (-10.0, 1e308), (NaN, 1.0), (Inf, 0.0), (1.0, Inf)]),
    (:js_trig_integer, js_trig_integer, (:n,), (:js_trig_integer,), (; n = Int64),
     [(0,), (-3,), (7,), (2^53,)]),
    (:js_trig_vector, js_trig_vector, (:v,), (:s, :c), (; v = Vector{Float64}),
     [(Float64[],), ([0.5, -0.0, NaN],), ([1.0, Inf],), ([-Inf],), ([NaN, 2.0],)]),
]

agree(a::Real, b::Real) = typeof(a) === typeof(b) &&
    (isnan(a) ? isnan(b) : iszero(a) ? iszero(b) && signbit(a) == signbit(b) :
                           isapprox(a, b; rtol = 1e-12, atol = 0))
agree(a::AbstractVector, b::AbstractVector) = typeof(a) === typeof(b) && length(a) == length(b) &&
    all(agree.(a, b))
agree(a, b) = false

@testset "js_source of sin, cos and tan" begin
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
            expected = try
                native(c...)
            catch e
                e
            end
            @test !r.inputs_mutated
            if expected isa Exception
                # The same Julia exception, thrown by the JavaScript.
                @test expected isa DomainError
                @test r.julia_error && r.error == "DomainError"
            else
                @test r.error === nothing
                r.error === nothing || continue
                outputs(x) = length(want) == 1 ? (x,) : x
                @test typeof(r.value) == typeof(expected)
                @test all(agree(outputs(expected)[j], outputs(r.value)[j]) for j in eachindex(want))
            end
        end
    end

    @testset "the module calls the checked helpers" begin
        for (name, k, f) in ((:js_trig_sin, js_trig_sin, "sin"), (:js_trig_cos, js_trig_cos, "cos"),
                             (:js_trig_tan, js_trig_tan, "tan"))
            source = ReactiveKernels.js_source(k; name)
            main = source[findfirst("export function $name(", source)[1]:end]
            @test occursin("_rk_$f(", main)
            @test !occursin("Math.$f(", main)
        end
    end
end

end
