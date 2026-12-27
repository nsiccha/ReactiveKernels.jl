module TestBackendArithmeticParity

using ReactiveKernels
import ReactiveKernelsJS
using Test
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

(..)(x, y) = x + 2y
@kernel ordinary_dots_scalar(x::Float64, y::Float64) = begin
    z = x .. y
    return z
end
@kernel ordinary_dots_array(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = x .. y
    return z
end
@kernel add_vectors(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = x + y
    return z
end
@kernel subtract_vectors(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = x - y
    return z
end
@kernel add_column(x::Vector{Float64}, y::Matrix{Float64}) = begin
    z = x + y
    return z
end
@kernel add_loss(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = sum(abs2, x + y)
    return z
end
@kernel add_zero_dim(x::Float64, y::Float64) = begin
    a = fill(x) + fill(y)
    z = sum(a)
    return z
end
@kernel add_adjoint(x::Vector{Float64}, y::Vector{Float64}) = begin
    a = x' + y'
    z = sum(a)
    return z
end
@kernel multiply_vectors(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = x * y
    return z
end
@kernel subtract_three(x::Vector{Float64}, y::Vector{Float64}, w::Vector{Float64}) = begin
    z = -(x, y, w)
    return z
end
@kernel dotted_add(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = x .+ y
    return z
end
@kernel guarded_add(t::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    z = if t > 0
        sum(x + y) * t
    else
        t * t
    end
    return z
end
@kernel padded_add(x::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    z = plate(x, y) do a, b
        sum(a + b)
    end
    return z
end
@kernel padded_capture(x::Vector{Vector{Float64}}, y::Vector{Float64}) = begin
    z = plate(x) do a
        sum(a + y)
    end
    return z
end
@kernel prepared_add(t::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    a = x + y
    z = t * sum(a)
    return z
end

negative_power(x) = x ^ -1
negative_cube(x) = x ^ -3
custom_power(x, n) = x + 10n
custom_literal(x) = Base.literal_pow(custom_power, x, Val(-1))
function locally_bound_power(x)
    var"^" = custom_power
    x ^ -1
end
function locally_bound_dotted_power(x)
    var"^" = custom_power
    x .^ -1
end
struct CustomPowerCallable <: Function end
(::CustomPowerCallable)(x, n) = x + 10n
Base.literal_pow(::CustomPowerCallable, x::Float64, ::Val{-1}) = x + 100
const CUSTOM_POWER = CustomPowerCallable()
literal_method(x) = Base.literal_pow(CUSTOM_POWER, x, Val(-1))
@kernel custom_literal_power(x::Int) = begin
    z = custom_literal(x)
    return z
end
@kernel local_literal_power(x::Int) = begin
    z = locally_bound_power(x)
    return z
end
@kernel local_dotted_literal_power(x::Vector{Int}) = begin
    z = locally_bound_dotted_power(x)
    return z
end
@kernel selected_literal_method(x::Float64) = begin
    z = literal_method(x)
    return z
end
@kernel literal_power(x::Int) = begin
    z = negative_power(x)
    return z
end
@kernel authored_literal_power(x::Int) = begin
    z = x ^ -1
    return z
end
@kernel literal_cube(x::Int) = begin
    z = negative_cube(x)
    return z
end
@kernel dotted_literal_power(x::Vector{Int}) = begin
    z = x .^ -1
    return z
end
@kernel qualified_power(x::Vector{Int}) = begin
    z = Base.:^.(x, -1)
    return z
end
const power_alias = ^
@kernel aliased_power(x::Vector{Int}) = begin
    z = power_alias.(x, -1)
    return z
end
@kernel real_literal_power(x::Float64) = begin
    z = negative_power(x)
    return z
end

function js_value(k, have, args)
    src = ReactiveKernels.js_source(k; have, want = :z)
    result = only(ReactiveKernels.js_run(src, :kernel, [args]))
    result.error === nothing || error(result.error)
    result.value
end
function jax_value(k, have, args; grad = false)
    src = jax_source(k; have, want = :z)
    rk_jax_evaluate(src, :kernel, args; grad)
end

@testset "Julia array arithmetic in emitted programs" begin
    x, y = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    for (k, args) in ((ordinary_dots_scalar, (2.0, 3.0)), (ordinary_dots_array, (x, y)))
        rk_jax_available() && @test jax_value(k, (:x, :y), args).value == (args[1] .. args[2])
        ReactiveKernelsJS.default_node() !== nothing &&
            @test js_value(k, (:x, :y), args) == (args[1] .. args[2])
    end
    @test_throws ReactiveKernels.JAXEmissionError jax_source(multiply_vectors; have = (:x, :y), want = :z)
    @test_throws ReactiveKernels.JAXEmissionError jax_source(subtract_three; have = (:x, :y, :w), want = :z)
    if rk_jax_available()
        @test jax_value(add_vectors, (:x, :y), (x, y)).value == x + y
        @test jax_value(subtract_vectors, (:x, :y), (x, y)).value == x - y
        @test_throws ErrorException jax_value(add_vectors, (:x, :y), (x, [1.0]))
        @test_throws ErrorException jax_value(subtract_vectors, (:x, :y), (x, [1.0]))
        @test jax_value(dotted_add, (:x, :y), (x, [1.0])).value == x .+ [1.0]
        column = reshape(y, :, 1)
        @test jax_value(add_column, (:x, :y), (x, column)).value == [[v] for v in x + y]
        @test_throws ErrorException jax_value(add_column, (:x, :y), (x, permutedims(y)))
        @test jax_value(add_vectors, (:x, :y), (Float64[], Float64[])).value == []
        @test jax_value(add_zero_dim, (:x, :y), (2.0, 3.0)).value == 5.0
        @test jax_value(add_adjoint, (:x, :y), (x, y)).value == sum(x + y)
        loss = jax_value(add_loss, (:x, :y), (x, y); grad = true)
        @test loss.value == sum(abs2, x + y)
        @test loss.grad == 2 .* (x + y)
        @test jax_value(add_loss, (:x, :y), (Float64[], Float64[]); grad = true).grad == []
        inactive = jax_value(guarded_add, (:t, :x, :y), (-2.0, x, [1.0]); grad = true)
        @test inactive.value == 4.0
        @test inactive.grad == -4.0
        active = jax_value(guarded_add, (:t, :x, :y), (2.0, x, y); grad = true)
        @test active.value == 2sum(x + y)
        @test active.grad == sum(x + y)
        @test_throws ErrorException jax_value(guarded_add, (:t, :x, :y), (2.0, x, [1.0]))
        @test jax_value(padded_add, (:x, :y), ([x, Float64[], [1.0]], [y, Float64[], [2.0]])).value == [21.0, 0.0, 3.0]
        @test_throws ErrorException jax_value(padded_add, (:x, :y), ([x, [1.0]], [[1.0], [2.0]]))
        @test_throws ErrorException jax_value(padded_capture, (:x, :y), ([x], [1.0]))
        bound = jax_source(prepared_add; have = (:t, :x, :y), want = :z, data = (; x, y))
        larger = jax_source(prepared_add; have = (:t, :x, :y), want = :z,
                            data = (; x = repeat(x, 3), y = repeat(y, 3)))
        @test string(bound) == string(larger)
        @test rk_jax_evaluate(bound, :kernel, (2.0, x, y); prepare = true).value == 2sum(x + y)
        @test rk_jax_evaluate(bound, :kernel, (2.0, repeat(x, 3), repeat(y, 3)); prepare = true).value == 6sum(x + y)
        @test_throws ErrorException rk_jax_evaluate(bound, :kernel, (2.0, x, [1.0]); prepare = true)
    else
        @test_skip false
    end
    if ReactiveKernelsJS.default_node() !== nothing
        @test js_value(add_vectors, (:x, :y), (x, y)) == x + y
        @test_throws ErrorException js_value(add_vectors, (:x, :y), (x, [1.0]))
    else
        @test_skip false
    end
end

@testset "Julia literal powers in emitted programs" begin
    for (k, input, expected) in ((literal_power, 2, 0.5), (literal_cube, 2, 0.125),
                                 (authored_literal_power, 2, 0.5),
                                 (custom_literal_power, 2, -8),
                                 (local_literal_power, 2, -8),
                                 (local_dotted_literal_power, [2, 4], [-8, -6]),
                                 (selected_literal_method, 2.0, 102.0),
                                 (dotted_literal_power, [2, 4], [0.5, 0.25]))
        if rk_jax_available()
            @test jax_value(k, (:x,), (input,)).value == expected
        else
            @test_skip false
        end
        if ReactiveKernelsJS.default_node() !== nothing
            @test js_value(k, (:x,), (input,)) == expected
        else
            @test_skip false
        end
    end
    # Julia's literal-power rule is syntactic: neither of these spellings
    # performs the literal-power lowering, even though both resolve to `^`.
    for k in (qualified_power, aliased_power)
        rk_jax_available() && @test_throws ErrorException jax_value(k, (:x,), ([2, 4],))
        ReactiveKernelsJS.default_node() !== nothing &&
            @test_throws ErrorException js_value(k, (:x,), ([2, 4],))
    end
    if rk_jax_available()
        result = jax_value(real_literal_power, (:x,), (2.0,); grad = true)
        @test result.value == 0.5
        @test result.grad == -0.25
        @test jax_value(real_literal_power, (:x,), (-0.0,)).value === -Inf
    end
end

end
