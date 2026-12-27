module TestBackendDeclarations

using ReactiveKernels
import ReactiveKernelsJS
using Test
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@kernel scalar_input(x::Float64) = begin
    z = x + 1
    return z
end
@kernel vector_input(x::Vector{Float64}) = begin
    z = sum(x)
    return z
end
@kernel unused_input(x::Float64) = begin
    z = 2.0
    return z
end
@kernel local_float(x) = begin
    y::Float64 = x
    z = y + 1
    return z
end
@kernel local_integer(x::Float64) = begin
    y::Int = x
    z = y
    return z
end
function typed_helper(x)
    y::Int = x
    y
end
@kernel helper_integer(x::Float64) = begin
    z = typed_helper(x)
    return z
end
@kernel local_vector(x::Vector{Int}) = begin
    y::Vector{Float64} = x
    z = sum(y)
    return z
end
@kernel child(x::Float64) = begin
    z = 3.0
    return z
end
@kernel bad_call(x::Int) = begin
    y = child(x)
    z = y + 1
    return z
end
@kernel bad_literal_call(x::Float64) = begin
    a = 1
    y = child(a)
    z = y + x
    return z
end
@kernel untyped_call(x) = begin
    y = child(x)
    z = y
    return z
end
@kernel guarded_call(x::Float64) = begin
    z = if x > 0
        child(1)
    else
        x * x
    end
    return z
end
@kernel prepared_scalar(t::Float64, x::Float64) = begin
    z = t * x
    return z
end
@kernel mixed_call(x::Float64) = begin
    a = if x > 0
        1
    else
        1.0
    end
    y = child(a)
    z = y
    return z
end
@kernel mixed_integer_local(x::Float64) = begin
    a = if x > 0
        9007199254740993
    else
        0.0
    end
    y::Int64 = a
    z = y
    return z
end
@kernel mixed_arithmetic_call(x::Float64) = begin
    a = x > 0 ? 1 : 1.0
    b = a * 1
    y = child(b)
    z = y
    return z
end
@kernel mixed_arithmetic_local(x::Float64) = begin
    a = x > 0 ? 9007199254740993 : 0.0
    b = a * 1
    y::Int64 = b
    z = y
    return z
end
@kernel mixed_tuple_call(x::Float64) = begin
    a = x > 0 ? (1, 2.0) : (1.0, 2.0)
    y = child(a[1])
    z = y
    return z
end
@traceable function mixed_carried_value(x)
    a = 1.0
    for i in 1:2
        a = x > 0 ? 1 : 1.0
    end
    a
end
@kernel mixed_carried_call(x::Float64) = begin
    a = mixed_carried_value(x)
    y = child(a)
    z = y
    return z
end
@traceable function concrete_carried_value(x)
    a = x
    for i in 1:2
        a *= 2
    end
    a
end
@kernel concrete_carried(x::Float64) = begin
    z = concrete_carried_value(x)
    return z
end
@kernel mixed_float_local(x::Float64) = begin
    a = if x > 0
        1
    else
        1.0
    end
    y::Float64 = a
    z = child(y)
    return z
end
@kernel untyped_input(x) = begin
    z = x
    return z
end
# A scalar derivative rule keeps its graph's declarations in each cut: a
# declared input is checked and a declared local converts its value.
@kernel product_graph(a::Float64, b::Float64) = begin
    y::Float64 = a * b
    dy_da::Float64 = b
    dy_db::Float64 = a
    return y, dy_da, dy_db
end
const product_rule = scalar_derivative_rule(product_graph; primal = :y,
    partials = (a = :dy_da, b = :dy_db), name = :product_rule)
@kernel product_call(x) = begin
    z = product_rule(x, 3.0)
    return z
end
@kernel guarded_product(x) = begin
    z = x > 0 ? product_rule(x, 3.0) : 0.0
    return z
end
@kernel float_graph(a::Real) = begin
    y::Float64 = a
    dy::Float64 = one(a)
    return y, dy
end
const float_rule = scalar_derivative_rule(float_graph; primal = :y,
    partials = (a = :dy,), name = :float_rule)
@kernel float_call(x) = begin
    z = float_rule(x)
    return z
end
# A rule whose slope takes the square root of a constant inside a branch, as
# the standard normal log-CDF does, called under a data-dependent branch.
@traceable constant_slope(a) = a < 0 ? sqrt(2 / π) : 1.0
@kernel constant_root_graph(a::Float64) = begin
    y::Float64 = constant_slope(a) * a
    dy::Float64 = constant_slope(a)
    return y, dy
end
const constant_root = scalar_derivative_rule(constant_root_graph; primal = :y,
    partials = (a = :dy,), name = :constant_root)
@kernel guarded_root(x::Float64) = begin
    z = x > -1 ? constant_root(x) : 0.0
    return z
end
function jax(k, x; types = nothing, grad = false)
    source = jax_source(k; have = (:x,), want = :z, types)
    rk_jax_evaluate(source, :kernel, (x,); grad)
end
function js(k, x; types = nothing)
    source = ReactiveKernels.js_source(k; have = (:x,), want = :z, types)
    result = only(ReactiveKernels.js_run(source, :kernel, [(x,)]))
    result.error === nothing || error(result.error)
    result.value
end

@testset "authored declarations in JAX" begin
    if rk_jax_available()
        @test jax(scalar_input, 2.0).value == 3.0
        @test_throws ErrorException jax(scalar_input, [2.0])
        @test_throws ErrorException jax(scalar_input, 2)
        @test_throws ErrorException jax(vector_input, 2.0)
        @test_throws ErrorException jax(vector_input, [1, 2])
        @test_throws ErrorException jax(unused_input, [2.0])
        @test jax(local_float, 2; types = (; x = Int)).value === 3.0
        @test_throws ReactiveKernels.JAXEmissionError jax_source(local_float;
            have = (:x,), want = :z, types = (; x = Vector{Float64}))
        @test jax(local_integer, 2.0).value == 2
        @test_throws ErrorException jax(local_integer, 2.5)
        @test jax(helper_integer, 2.0).value == 2
        @test_throws ErrorException jax(helper_integer, 2.5)
        @test jax(local_vector, [1, 2]).value === 3.0
        @test_throws ErrorException jax(bad_call, 2)
        @test_throws ErrorException jax(bad_literal_call, 2.0)
        @test jax(untyped_call, 2.0; types = (; x = Float64)).value == 3.0
        @test_throws ErrorException jax(untyped_call, 2; types = (; x = Float64))
        @test jax(guarded_call, -2.0; grad = true).grad == -4.0
        @test_throws ErrorException jax(guarded_call, 2.0)
        # JAX's common branch dtype loses the source type and, for a large
        # integer, can lose its exact value. These dependent declarations
        # remain explicitly unsupported until that provenance is representable.
        @test_throws ReactiveKernels.JAXEmissionError jax_source(mixed_call; have = (:x,), want = :z)
        @test_throws ReactiveKernels.JAXEmissionError jax_source(mixed_integer_local; have = (:x,), want = :z)
        @test_throws ReactiveKernels.JAXEmissionError jax_source(mixed_arithmetic_call; have = (:x,), want = :z)
        @test_throws ReactiveKernels.JAXEmissionError jax_source(mixed_arithmetic_local; have = (:x,), want = :z)
        @test_throws ReactiveKernels.JAXEmissionError jax_source(mixed_tuple_call; have = (:x,), want = :z)
        @test_throws ReactiveKernels.JAXEmissionError jax_source(mixed_carried_call; have = (:x,), want = :z)
        carried = jax(concrete_carried, 2.0; grad = true)
        @test (carried.value, carried.grad) == (8.0, 4.0)
        @test jax(mixed_float_local, 2.0).value == 3.0
        bound = jax_source(prepared_scalar; have = (:t, :x), want = :z, data = (; x = 2.0))
        @test rk_jax_evaluate(bound, :kernel, (1.0, 2.0); prepare = true).value == 2.0
        @test_throws ErrorException rk_jax_evaluate(bound, :kernel, (1.0, 2); prepare = true)
        @test jax(untyped_input, 2; types = (; x = Int)).value === 2
        result = jax(local_float, 2.0; types = (; x = Float64), grad = true)
        @test result.grad == 1.0
        # Scalar derivative rules: as natively, an Int is refused at the
        # rule's declared Float64 input and converted by its declared local.
        @test_throws MethodError prepare(product_call; have = (:x,), want = :z)(2)
        product = jax(product_call, 2.0; types = (; x = Float64), grad = true)
        @test (product.value, product.grad) == (6.0, 3.0)
        @test_throws ErrorException jax(product_call, 2; types = (; x = Int))
        # Under a data-dependent branch the rule's check holds where the call
        # is taken, as natively.
        native_guarded = prepare(guarded_product; have = (:x,), want = :z)
        @test native_guarded(-1) == 0.0
        @test_throws MethodError native_guarded(2)
        guarded = jax(guarded_product, 2.0; types = (; x = Float64), grad = true)
        @test (guarded.value, guarded.grad) == (6.0, 3.0)
        @test jax(guarded_product, -1; types = (; x = Int)).value == 0.0
        @test_throws ErrorException jax(guarded_product, 2; types = (; x = Int))
        @test prepare(float_call; have = (:x,), want = :z)(2) === 2.0
        @test jax(float_call, 2; types = (; x = Int)).value === 2.0
        native_root = prepare(guarded_root; have = (:x,), want = :z)
        for x in (-0.5, 0.5, -2.0)
            root = jax(guarded_root, x; grad = true)
            @test root.value ≈ native_root(x)
            @test root.grad ≈ (x > -1 ? constant_slope(x) : 0.0)
        end
    else
        @test_skip false
    end
end

@testset "authored declarations in JavaScript" begin
    if ReactiveKernelsJS.default_node() !== nothing
        @test js(scalar_input, 2.0) == 3.0
        @test_throws ErrorException js(scalar_input, [2.0])
        @test_throws ErrorException js(vector_input, 2.0)
        @test_throws ErrorException js(unused_input, [2.0])
        @test js(local_float, 2; types = (; x = Int)) == 3.0
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(local_float;
            have = (:x,), want = :z, types = (; x = Vector{Float64}))
        @test js(local_integer, 2.0) == 2
        @test_throws ErrorException js(local_integer, 2.5)
        @test js(helper_integer, 2.0) == 2
        @test_throws ErrorException js(helper_integer, 2.5)
        @test js(local_vector, [1, 2]) == 3.0
        @test_throws ErrorException js(bad_call, 2)
        @test_throws ErrorException js(bad_literal_call, 2.0)
        @test js(guarded_call, -2.0) == 4.0
        @test_throws ErrorException js(guarded_call, 2.0)
        @test js(mixed_float_local, 2.0) == 3.0
        @test js(untyped_input, 2; types = (; x = Int)) == 2
    else
        @test_skip false
    end
end

end
