module JAXRoundedProductsTests
using ReactiveKernels, ReactiveKernelsJAX, Test
include("jax_python.jl")

# XLA on CPU merges a product with the sum that reads it and rounds once, so `a*a - b*b` of
# equal numbers was not 0 and its square root NaN or 1e-8 (todo jax-cpu-fusion-l-1o0zi35).
# Such products keep their own rounding wherever a function with a limited range reads the
# sum: in place, by name, through a plate, a helper, a scan or a fractional power.
const V = Vector{Float64}
gap(a, b) = a * a - b * b
root(d) = sqrt(d)
@kernel product_direct(a::V, b::V) = y = plate(a, b) do s, t; sqrt(s * s - t * t); end
@kernel product_power(a::V, b::V) = y = plate(a, b) do s, t; sqrt(s^2 - abs2(t)); end
@kernel product_named(a::V, b::V) = y = plate(a, b) do s, t; p = s * s; d = p - t * t; e = 2 * d; sqrt(e) + d; end
@kernel product_bounded(a::V, b::V) = y = plate(a, b) do s, t; asin((s * s - t * t) + 1) + acosh((s * s - t * t) + 1); end
@kernel product_fraction(a::V, b::V) = y = plate(a, b) do s, t; (s * s - t * t)^0.5; end
@kernel product_helpers(a::V, b::V) = y = plate(a, b) do s, t; root(gap(s, t)); end
@kernel product_condition(a::V, b::V) = y = plate(a, b) do s, t; d = s * s - t * t; d < 0 ? -1.0 : sqrt(d); end
@kernel product_dotted(a::V, b::V) = begin
    d = a .* a .- b .^ 2
    y = sqrt.(d)
end
@kernel product_plates(a::V, b::V) = begin
    d = plate(a, b) do s, t; s * s - t * t; end
    y = plate(d, a) do e, s; sqrt(e) * s; end
end
@kernel product_scan(a::V, b::V) = begin
    y = scan(a, b; init = 0.0) do c, s, t; r = sqrt(c); (s * s - t * t, r); end
end
# Rows of several lengths, in every plate layout.
@kernel product_rows(a::V, b::Vector{V}) = y = plate(a, b) do s, r; sum(sqrt.(s * s .- r .* r)); end
@kernel product_row_logs(a::V, b::Vector{V}) = y = plate(a, b) do s, r; sum(q -> log(gap(s, q)), r); end
@kernel product_row_plates(a::V, b::Vector{V}) = begin
    d = plate(a, b) do s, r; s * s .- r .* r; end
    y = plate(d) do e; sum(sqrt.(e)); end
end
@kernel product_scale(a::V, b::V) = total = sum(plate(a, b) do s, t; s * sqrt(4 - t * t) + log(1 + s * t); end)
# Nothing here can leave the range of its function, and no sum of `mu` is read by one.
@kernel product_free(a::V, b::V) = y = plate(a, b) do s, t; mu = s + t * s; mu + sqrt(s^2 + t^2) + log(s / t); end

@testset "jax_source: products before a function with a limited range" begin
    # Half of these squares are not exact, so a merged `a*a - a*a` is not 0.
    a = [0.5 + 1.5 * mod(k * 0.6180339887498949, 1) for k in 1:64]
    rows = [fill(s, 1 + mod(k, 4)) for (k, s) in enumerate(a)]
    plain = (; product_direct, product_power, product_named, product_bounded, product_fraction, product_helpers,
             product_condition, product_dotted, product_plates, product_scan)
    ragged = (; product_rows, product_row_logs, product_row_plates)
    # Calls of the helper, without its definition.
    marked(src) = count("_rk_rounded(", string(src)) - count("def _rk_rounded(", string(src))
    cases = NamedTuple[]
    for (kernels, b) in ((plain, copy(a)), (ragged, rows)), (name, kernel) in pairs(kernels)
        want = prepare(kernel; have = (:a, :b), want = :y)(a, b)
        for layout in (:padded, :groups, :chains, :rounds)
            # `:groups` needs the lengths of the rows, so there `b` is data.
            prepared = layout === :groups || b === rows
            src = jax_source(kernel; have = (:a, :b), want = :y, plate_layout = layout, (prepared ? (; data = (:b,)) : (;))...)
            for way in (prepared ? ("jit",) : ("jit", "batched"))
                push!(cases, (; name = string(name, " ", layout, " ", way), want, src, args = prepared ? (; a, b) : (a, b),
                              grad = false, prepare = prepared, way))
            end
        end
    end
    @testset "$(c.name)" for c in cases
        @test marked(c.src) >= 2
    end
    @test marked(jax_source(product_free; want = :y)) == 0
    if !rk_jax_available()
        @test_skip false
    else
        @testset "$(c.name)" for (c, got) in zip(cases, rk_jax_evaluate_cases(cases))
            @test haskey(got, :value) && isapprox(got.value, c.want; rtol = 1e-14)
        end
    end
    # The derivatives are those of the unmarked products.
    rk_jax_test_cases([(; name = "gradient", kernel = product_scale, args = (a, 0.9 .* a), have = (:a, :b),
                        data = (), want = :total, grad = true)])
end

@testset "jax_source: the products a module's text leads to" begin
    marked(blocks...) = ReactiveKernelsJAX._jax_rounded_products(String[blocks...], fill(false, length(blocks)), "R")
    body(lines::Vector{String}) = "def kernel(a, b):\n" * join("    " .* lines .* "\n")
    kernel(lines...) = body(String[lines...])
    @test marked(kernel("d = a * a - b * b", "return d + jnp.sqrt(a)")) === nothing
    @test marked(kernel("return jnp.sqrt(a * a + b ** 2)")) === nothing
    @test only(marked(kernel("return jnp.sqrt(a * a - 1) + a * b - 1"))) == kernel("return jnp.sqrt(R(a * a) - 1) + a * b - 1")
    @test only(marked(kernel("return (a * b - 1) ** 2 + (a * b - 2) ** 0.5"))) == kernel("return (a * b - 1) ** 2 + (R(a * b) - 2) ** 0.5")
    @test only(marked(kernel("t = a * a", "t -= (b * b)", "return jax.lax.map(jnp.log, t)"))) ==
          kernel("t = R(a * a)", "t -= R(b * b)", "return jax.lax.map(jnp.log, t)")
    # Many statements, and a sum far inside helpers that are each called several times.
    steps = ["x_$i = $(i == 1 ? "a" : "x_$(i - 1)") + a * b" for i in 1:3000]
    @test count("R(a * b)", only(marked(body(push!(steps, "return jnp.sqrt(x_3000)"))))) == 3000
    helpers = ["def f_$i(x):\n    return " * join(("f_$(i - 1)(x + $k)" for k in 1:4), " + ") for i in 1:12]
    @test first(marked("def f_0(x):\n    return x * x - 1", helpers..., kernel("return jnp.sqrt(f_12(a))"))) ==
          "def f_0(x):\n    return R(x * x) - 1"
end
end
