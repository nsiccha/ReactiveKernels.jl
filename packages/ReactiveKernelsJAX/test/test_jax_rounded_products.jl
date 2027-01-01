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
# Two numbers whose squares add up to 1: both products of a sum below another, the entries
# of a sum over a row, and a sum that a function between passes on.
@kernel unit_two(a::V, b::V) = y = plate(a, b) do s, t; sqrt(1 - (s * s + t * t)); end
@kernel unit_log(a::V, b::V) = y = plate(a, b) do s, t; sqrt(-log(s * s + t * t)); end
@kernel unit_exp(a::V, b::V) = y = plate(a, b) do s, t; sqrt(1 - exp(s * s - s^2 + s * t - t * s)); end
# The next number below 1 has another remainder and is no whole number.
@kernel unit_rem(a::V, b::V) = y = plate(a, b) do s, t; sqrt(ifelse(rem(s^2 + t^2, 1.0) == 0, s, t)); end
@kernel unit_mod(a::V, b::V) = y = plate(a, b) do s, t; sqrt(ifelse(mod(s * s + t * t, 1.0) == 0, s, t)); end
@kernel unit_integer(a::V, b::V) = y = plate(a, b) do s, t; s * Int(s * s + t * t); end
@kernel unit_dotted(a::V, b::Vector{V}) = y = plate(a, b) do s, r; s * sqrt(1 - sum(r .* r)); end
@kernel unit_function(a::V, b::Vector{V}) = y = plate(a, b) do s, r; s * sqrt(1 - sum(abs2, r)); end
@kernel unit_log1p(a::V, b::Vector{V}) = y = plate(a, b) do s, r; s * log1p(-sum(r .* r)); end
@kernel unit_cells(a::V, b::Vector{V}) = begin
    d = plate(a, b) do s, r; sum(r .^ 2) + 0 * s; end
    y = plate(d) do e; sqrt(1 - e); end
end
# Nothing here can leave the range of its function, and no sum of `mu` is read by one.
@kernel product_free(a::V, b::V) = y = plate(a, b) do s, t; mu = s + t * s; mu + sqrt(s^2 + t^2) + log(s / t) + log(exp(s * t - 1)); end

@testset "jax_source: products before a function with a limited range" begin
    # Half of these squares are not exact, so a merged `a*a - a*a` is not 0.
    a = [0.5 + 1.5 * mod(k * 0.6180339887498949, 1) for k in 1:64]
    rows = [fill(s, 1 + mod(k, 4)) for (k, s) in enumerate(a)]
    # Their rounded squares add up to 1, and to another number where one is merged with the sum.
    unit = [(i / hypot(i, j), j / hypot(i, j)) for i in 1:60 for j in 1:60]
    unit = first(filter(((s, t),) -> s * s + t * t == 1 && fma(s, s, t * t) != 1 && fma(t, t, s * s) != 1, unit), 64)
    ua, ub = first.(unit), last.(unit)
    unit_rows = [[s; t; zeros(mod(k, 3))] for (k, (s, t)) in enumerate(unit)]
    plain = (; product_direct, product_power, product_named, product_bounded, product_fraction, product_helpers,
             product_condition, product_dotted, product_plates, product_scan)
    ragged = (; product_rows, product_row_logs, product_row_plates)
    # Calls of the helper, without its definition.
    marked(src) = count("_rk_rounded(", string(src)) - count("def _rk_rounded(", string(src))
    pairwise = (; unit_two, unit_log, unit_exp, unit_rem, unit_mod, unit_integer)
    summed = (; unit_dotted, unit_function, unit_log1p, unit_cells)
    cases = NamedTuple[]
    for (kernels, a, b) in ((plain, a, copy(a)), (ragged, a, rows), (pairwise, ua, ub), (summed, ua, unit_rows)), (name, kernel) in pairs(kernels)
        want = prepare(kernel; have = (:a, :b), want = :y)(a, b)
        for layout in (:padded, :groups, :chains, :rounds)
            # `:groups` needs the lengths of the rows, so there `b` is data.
            prepared = layout === :groups || b isa Vector{V}
            src = jax_source(kernel; have = (:a, :b), want = :y, plate_layout = layout, (prepared ? (; data = (:b,)) : (;))...)
            for way in (prepared ? ("jit",) : ("jit", "batched"))
                push!(cases, (; name = string(name, " ", layout, " ", way), want, src, args = prepared ? (; a, b) : (a, b),
                              grad = false, prepare = prepared, way))
            end
        end
    end
    @testset "$(c.name)" for c in cases
        @test marked(c.src) >= (startswith(c.name, "unit") ? 1 : 2)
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
    @test only(marked(kernel("return jnp.sqrt(1 - (a * a + b * b)) + jnp.sqrt(a * a + b ** 2)"))) ==
          kernel("return jnp.sqrt(1 - (R(a * a) + R(b * b))) + jnp.sqrt(a * a + b ** 2)")
    @test only(marked(kernel("return jnp.sqrt(1 - jnp.sum(a ** 2, axis=0)) + jnp.sqrt(jnp.sum(a * a)) + jnp.sum(a * b)"))) ==
          kernel("return jnp.sqrt(1 - jnp.sum(R(a ** 2), axis=0)) + jnp.sqrt(jnp.sum(a * a)) + jnp.sum(a * b)")
    checked(x, low) = """_rk_check(jnp.all(jnp.logical_not(($x) < $low)), "DomainError: negative")"""
    @test marked(kernel(checked("jnp.exp(a * b - 2)", 0), checked("a * a + b * b", 0))) === nothing
    @test only(marked(kernel(checked("a * a + b * b", 1), checked("a * a - b", 0)))) ==
          kernel(checked("R(a * a) + R(b * b)", 1), checked("R(a * a) - b", 0))
    # Rounding does not move such a sum across 0, but it can move one across a whole number.
    chosen(x) = kernel("return jnp.sqrt(jnp.where($x, a, b))")
    for unmarked in ("(a * a + b * b) > 0", "(a * a + b * b).astype(a.dtype) == 0")
        @test marked(chosen(unmarked)) === nothing
    end
    for jump in ("jnp.fmod(x, 1.0) == 0", "_rk_mod(x, 1.0) == 0", "_rk_rem_nearest(x, 1.0) == 0", "jnp.floor(x) > 0",
                 "jnp.asarray(x, dtype=jnp.int64) > 0", "(x).astype(jnp.bool_) == 0", "(x) % 1.0 == 0", "(x) < 1")
        @test only(marked(chosen(replace(jump, "x" => "a * a + b * b")))) ==
              chosen(replace(jump, "x" => "R(a * a) + R(b * b)"))
    end
    whole(x) = """_rk_check(jnp.all(jnp.trunc($x) == $x), "InexactError: inexact conversion to Int64")"""
    @test only(marked(kernel(whole("(a * a + b * b)")))) == kernel(whole("(R(a * a) + R(b * b))"))
    # Native kernels sum a plate with `@simd`, which merges the product as well.
    cells(x) = kernel("def v_cell(e, m):", "    plate_value = $x", "    return plate_value", "v = jax.vmap(v_cell)(a, b)", "return jnp.sqrt(1 - jnp.sum(v))")
    @test only(marked(cells("e * m"))) == cells("R(e * m)")
    @test only(marked(kernel("return jnp.sqrt(1 - jnp.exp(a * b - 2)) + jnp.log(jnp.exp(a * b - 3))"))) ==
          kernel("return jnp.sqrt(1 - jnp.exp(R(a * b) - 2)) + jnp.log(jnp.exp(a * b - 3))")
    @test only(marked(kernel("t = a * a", "t -= (b * b)", "return jax.lax.map(jnp.log, t)"))) ==
          kernel("t = R(a * a)", "t -= R(b * b)", "return jax.lax.map(jnp.log, t)")
    # Many statements, and a sum far inside helpers that are each called several times.
    steps = ["x_$i = $(i == 1 ? "a" : "x_$(i - 1)") + a * b" for i in 1:3000]
    @test count("R(a * b)", only(marked(body(push!(steps, "return jnp.sqrt(x_3000)"))))) == 3000
    nested = ["def f_$i(x):\n    return " * join(("f_$(i - 1)(x + $k)" for k in 1:4), " + ") for i in 1:12]
    @test first(marked("def f_0(x):\n    return x * x - 1", nested..., kernel("return jnp.sqrt(f_12(a))"))) ==
          "def f_0(x):\n    return R(x * x) - 1"
    # So many calls that reading each way through them does not end within a minute.
    helpers(call) = ["def f_$i(x):\n    return " * join((replace(call, "f" => "f_$(i - 1)", "k" => k) for k in 1:20), " + ") for i in 1:40]
    low = "def f_0(x):\n    return x * x - 1"
    @test first(marked(low, helpers("f(x + k)")..., kernel("return jnp.sqrt(f_40(a))"))) == "def f_0(x):\n    return R(x * x) - 1"
    # The same in code of the exporter that passes its functions on, as its ODE solver does.
    solver = [low; helpers("jax.lax.cond(x > k, f, f, x)"); "def f_41(x):\n    return jnp.sqrt(f_40(x))"]
    own = kernel("return f_41(a * b - 1)")
    @test ReactiveKernelsJAX._jax_rounded_products([solver; own], [fill(true, 42); false], "R") ==
          [solver; kernel("return f_41(R(a * b) - 1)")]
end
end
