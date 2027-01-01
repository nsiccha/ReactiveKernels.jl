module JAXPreparedChildrenTests
# A kernel that calls another prepared kernel exports to JAX (todo 1bc7bkl):
# the child as a recipe's whole right-hand side, inside an expression, and a
# batched kernel (`plate(spec; batched)`) as a sum or a collection. Values and
# ordinary reverse derivatives of the jitted module agree with native.
using ReactiveKernels, Test, Enzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma
include(joinpath(@__DIR__, "jax_python.jl"))

@kernel scaled(x::Float64, s::Float64) = begin
    y::Float64 = log1p(exp(x)) * s
end
const literal = prepare(scaled; have = (:x, :s), want = :y, simplify = false)
const simplified = prepare(scaled; have = (:x, :s), want = :y)

@kernel direct(x::Float64, s::Float64) = begin
    a::Float64 = literal(x, s)
    b::Float64 = simplified(x, s)
    y::Float64 = a + b
end
@kernel direct_reversed(x::Float64, s::Float64) = begin
    b::Float64 = simplified(x, s)
    a::Float64 = literal(x, s)
    y::Float64 = b + a
end
@kernel nested(x::Float64, s::Float64) = begin
    y::Float64 = literal(x, s) + simplified(x, s)
end
@kernel alone(x::Float64, s::Float64) = begin
    y::Float64 = literal(x, s)
end

@kernel cell(x::Float64, c::Float64) = begin
    y::Float64 = c > 0 ? c * log1p(x) : exp(c * log1p(x))
end
const batched = plate(cell; have = (:x, :c), want = :y, batched = :x)
const collected = plate(cell; have = (:x, :c), want = :y, batched = :x, reduce = nothing)
const product = plate(cell; have = (:x, :c), want = :y, batched = :x, reduce = :*)

@kernel sole(x::Vector{Float64}, c::Float64) = begin
    y::Float64 = batched(x, c)
end
@kernel sole_shared(c::Float64, x::Vector{Float64}) = begin
    y::Float64 = batched(x, c)
end
@kernel batched_in_expression(x::Vector{Float64}, c::Float64) = begin
    y::Float64 = batched(x, c) * c + 1.0
end
@kernel collect_then_sum(x::Vector{Float64}, c::Float64) = begin
    v = collected(x, c)
    y::Float64 = sum(abs2, v)
end
@kernel product_of(x::Vector{Float64}, c::Float64) = begin
    y::Float64 = product(x, c)
end

native_gradient(k, x::Float64, rest...) =
    Enzyme.autodiff(Enzyme.Reverse, (t, r...) -> k(t, r...), Enzyme.Active,
                    Enzyme.Active(x), map(Enzyme.Const, rest)...)[1][1]
function native_gradient(k, x::Vector{Float64}, rest...)
    dx = zero(x)
    Enzyme.autodiff(Enzyme.Reverse, (t, r...) -> k(t, r...), Enzyme.Active,
                    Enzyme.Duplicated(x, dx), map(Enzyme.Const, rest)...)
    dx
end

# The emitted module's jitted value and gradient in the first argument against
# the native kernel's value and Enzyme gradient.
function agrees(spec, have, args; want = :y, rtol = 1e-12)
    k = prepare(spec; have, want)
    src = jax_source(spec; have, want)
    got = rk_jax_evaluate(src, :kernel, args; grad = :joint)
    value, gradient = k(args...), native_gradient(k, args...)
    jax_gradient = gradient isa AbstractVector ? collect(Float64, got.grad) : got.grad
    isapprox(got.joint_value, value; rtol, nans = true) &&
        isapprox(jax_gradient, gradient; rtol, nans = true)
end

# Methods whose plate cell calls another method with a name of the cell. The call
# stays in the cell as a prepared kernel, and in `sibling`, `inverse` and `child`
# it is the whole cell.
@kernel cell_square() = begin
    logpdf(z::Float64)::Float64 = -0.5 * z^2
end
@kernel cell_calls(standard, m::Float64, s::Float64) = begin
    scaled(x::Float64)::Float64 = (x - m) / s
    inv(scaled, z::Float64)::Float64 = m + s * z
    child(y::Vector{Float64})::Float64 = sum(plate(y) do yi
        standard.logpdf((yi - m) / s)
    end)
    sibling(y::Vector{Float64})::Float64 = sum(plate(y) do yi
        scaled(yi)
    end)
    inverse(y::Vector{Float64})::Float64 = sum(plate(y) do yi
        inv(scaled, yi)
    end)
    assigned(y::Vector{Float64}, w::Float64)::Float64 = sum(plate(y) do yi
        z = yi + 1.0
        z > 0 ? scaled(z) * scaled(w) : 0.0
    end)
    nested(y::Vector{Float64}, u::Vector{Float64})::Float64 = sum(plate(y) do yi
        sum(plate(u) do ui
            scaled(yi * ui)
        end)
    end)
end
@kernel cell_calls_square = cell_calls(cell_square)

@testset "a method call that stays in a plate cell: $name" for (name, rest) in (
        (:child, ()), (:sibling, ()), (:inverse, ()), (:assigned, (1.5,)), (:nested, ([1.0, -2.0, 0.25],)))
    method = getproperty(cell_calls_square, name)
    src = jax_source(method; want = name)
    @test src isa JAXSource
    if rk_jax_available()
        k = prepare(method; want = name)
        cases = [(; src, args = (0.5, 2.0, y, rest...), prepare = false, grad = true)
                 for y in ([0.5], [0.5, -3.0, 2.0], collect(-2.0:0.5:7.0))]
        for (c, got) in zip(cases, rk_jax_evaluate_cases(cases))
            @test got.value ≈ k(c.args...)
            @test got.grad ≈ native_gradient(k, c.args...)
        end
    else
        @test_skip "JAX Python unavailable"
    end
end

@testset "A prepared child as a recipe, in an expression, in either order" begin
    for spec in (direct, direct_reversed, nested, alone)
        @test jax_source(spec; have = (:x, :s), want = :y) isa JAXSource
    end
    if rk_jax_available()
        for spec in (direct, direct_reversed, nested, alone), (x, s) in ((0.3, 1.5), (-2.0, 0.25))
            @test agrees(spec, (:x, :s), (x, s))
        end
    else
        @test_skip "JAX Python unavailable"
    end
end

# Each child keeps its own rewrite setting, as natively: at x = 800 the literal
# child's `log1p(exp(x))` overflows and the simplified child's is `x`, whatever
# the setting of the export around them.
@testset "Each prepared child keeps its own simplification setting" begin
    if rk_jax_available()
        for outer in (true, false), want in (:a, :b)
            ReactiveKernels._with_simplify(outer) do
                @test agrees(direct, (:x, :s), (800.0, 1.5); want)
            end
        end
        got = rk_jax_evaluate(jax_source(direct; have = (:x, :s), want = :a), :kernel, (800.0, 1.5))
        @test got.value == Inf
        got = rk_jax_evaluate(jax_source(direct; have = (:x, :s), want = :b), :kernel, (800.0, 1.5))
        @test got.value == 1200.0
    else
        @test_skip "JAX Python unavailable"
    end
end

@testset "A batched kernel as a sum, in an expression and collected" begin
    # Only the sum and the collection have a translation; another reducer is
    # refused rather than mistranslated.
    @test_throws JAXEmissionError jax_source(product_of; have = (:x, :c), want = :y)
    if rk_jax_available()
        for c in (0.7, -0.4), x in (Float64[], [0.5], [0.2, 1.0, 3.0])
            @test agrees(sole, (:x, :c), (x, c))
            @test agrees(sole_shared, (:c, :x), (c, x))
            @test agrees(batched_in_expression, (:x, :c), (x, c))
            @test agrees(collect_then_sum, (:x, :c), (x, c))
        end
        # The cells stay one vmapped body: a longer input does not grow the
        # traced program or its reverse.
        mktempdir() do dir
            for (name, spec) in (("sole", sole), ("collected", collect_then_sum))
                write(joinpath(dir, name * ".py"), jax_source(spec; have = (:x, :c), want = :y))
            end
            write(joinpath(dir, "check.py"), """
import sys
sys.path.insert(0, $(repr(dir)))
import numpy as np, jax
jax.config.update("jax_enable_x64", True)
import sole, collected

def count(jaxpr):
    n = 0
    for e in jaxpr.eqns:
        n += 1
        for p in e.params.values():
            for q in (p if isinstance(p, (tuple, list)) else (p,)):
                inner = getattr(q, "jaxpr", None)
                if inner is not None:
                    n += count(inner if hasattr(inner, "eqns") else inner.jaxpr)
    return n

for m in (sole, collected):
    counts = [(count(jax.make_jaxpr(m.kernel)(np.ones(n), 0.7).jaxpr),
               count(jax.make_jaxpr(jax.grad(m.kernel, argnums=(0, 1)))(np.ones(n), 0.7).jaxpr))
              for n in (8, 1024)]
    assert counts[0] == counts[1], counts
""")
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`;
                stdout = stdout, stderr = stderr))
        end
    else
        @test_skip "JAX Python unavailable"
    end
end

# Two children read one input: a literal increment `loggamma(x + n) -
# loggamma(x)`, whose two partials cancel exactly at x = 2^62 (x + n == x),
# and the stable one, whose partial n/x is below their rounding. Natively the
# literal child is a call of its own (`_literal_body_call`), so its partials
# meet before the other child's; the JAX module keeps that order (`jax.jit` of
# the literal child), in both orders, under both outer settings, called as a
# statement or inside an expression, and natively as a plate's cell too.
# Inlined, the caller's term was added between the cancelling two and lost
# (the derivative was 0). Registered Enzyme's fast-math `reassoc` hid that
# natively; Enzyme dogfood, which differentiates without it, showed it, so the
# literal body is also checked for the mark that keeps it a call.
@kernel increment(a::Float64, n::Int) = begin
    value = loggamma(a + n) - loggamma(a)
    return value
end
const STABLE = prepare(increment; have = (:a, :n), want = :value)
const LITERAL = prepare(increment; have = (:a, :n), want = :value, simplify = false)
@kernel stable_first(x::Float64, n::Int, k::Int) = begin
    left = STABLE(x, n)
    right = LITERAL(x, k)
    total = left + right
    return total
end
@kernel literal_first(x::Float64, n::Int, k::Int) = begin
    left = LITERAL(x, n)
    right = STABLE(x, k)
    total = left + right
    return total
end
@kernel stable_expression(x::Float64, n::Int, k::Int) = begin
    total = STABLE(x, n) + LITERAL(x, k)
    return total
end
@kernel literal_expression(x::Float64, n::Int, k::Int) = begin
    total = LITERAL(x, n) + STABLE(x, k)
    return total
end
@kernel literal_cells(x::Float64, ns::Vector{Int}, k::Int) = begin
    cells = plate(ns) do n
        LITERAL(x, n)
    end
    total = sum(cells) + STABLE(x, k)
    return total
end

@testset "Shared inputs of a literal and a stable child keep their derivatives" begin
    @test ReactiveKernels._literal_native_body(typeof(LITERAL.f))
    @test !ReactiveKernels._literal_native_body(typeof(STABLE.f))
    for outer in (true, false), (x, ns, k_) in ((2.0^62, [71, 0, 13], 13), (2.0^62, [5], 65),
                                                 (256.0, [65, 1], 8), (1.0, [3, 2], 2))
        k = prepare(literal_cells; have = (:x, :ns, :k), want = :total, simplify = outer)
        separate = sum(n -> native_gradient(LITERAL, x, n), ns) + native_gradient(STABLE, x, k_)
        @test isapprox(native_gradient(k, x, ns, k_) * x, separate * x; atol = 1e-9, rtol = 1e-12)
    end
    if rk_jax_available()
        for outer in (true, false), (spec, left, right) in
                ((stable_first, STABLE, LITERAL), (literal_first, LITERAL, STABLE),
                 (stable_expression, STABLE, LITERAL), (literal_expression, LITERAL, STABLE))
            k = prepare(spec; have = (:x, :n, :k), want = :total, simplify = outer)
            src = ReactiveKernels._with_simplify(outer) do
                jax_source(spec; have = (:x, :n, :k), want = :total)
            end
            for (x, n, k_) in ((2.0^62, 71, 13), (2.0^62, 13, 71), (2.0^62, 0, 65),
                               (256.0, 65, 8), (1.0, 3, 2))
                got = rk_jax_evaluate(src, :kernel, (x, n, k_); grad = :joint)
                separate = native_gradient(left, x, n) + native_gradient(right, x, k_)
                own = native_gradient(k, x, n, k_)
                # Derivatives in log(x), where they are of the order of the counts.
                @test isapprox(own * x, separate * x; atol = 1e-9, rtol = 1e-12)
                @test isapprox(got.grad * x, own * x; atol = 1e-9, rtol = 1e-12)
                @test isapprox(got.joint_value, k(x, n, k_); rtol = 1e-14)
            end
        end
    else
        @test_skip "JAX Python unavailable"
    end
end

# Children with one bound count that selects an arm. In the other arm a placeholder stands for
# what preparation would compute, for rows an empty array, and a module may trace that arm.
@kernel one_count(x::Float64, n::Int) = begin
    y::Float64 = n >= 0 ? n * log(x) - loggamma(n + 1.0) : -x
end
@kernel one_count_rows(x::Vector{Float64}, n::Int) = begin
    rows = n > 0 ? x .* exp.([0.1 * n, 0.2 * n, 0.3 * n]) : x .+ 1.0
    y::Float64 = sum(abs2, rows)
end
@kernel one_count_block(x::Vector{Float64}, n::Int) = begin
    rows = let r = x
        if n > 0
            r = x .* exp.([0.1 * n, 0.2 * n, 0.3 * n])
        end
        r .+ 1.0
    end
    y::Float64 = sum(abs2, rows)
end
const COUNT_TAKEN, COUNT_OTHER = prepare(one_count; bound = (; n = 3)), prepare(one_count; bound = (; n = -1))
const ROWS_TAKEN, ROWS_OTHER = prepare(one_count_rows; bound = (; n = 3)), prepare(one_count_rows; bound = (; n = -1))
const BLOCK_TAKEN, BLOCK_OTHER = prepare(one_count_block; bound = (; n = 3)), prepare(one_count_block; bound = (; n = -1))
@kernel calls_counts(x::Float64) = begin y::Float64 = COUNT_TAKEN(x) + 2.0 * COUNT_OTHER(x) end
@kernel calls_rows(x::Vector{Float64}) = begin y::Float64 = ROWS_TAKEN(x) + 2.0 * ROWS_OTHER(x) end
@kernel calls_blocks(x::Vector{Float64}) = begin y::Float64 = BLOCK_TAKEN(x) + 2.0 * BLOCK_OTHER(x) end

@testset "children with a bound count: $name" for (name, spec, x) in (("a number", calls_counts, 1.7),
        ("rows", calls_rows, [0.5, -1.0, 2.0]), ("rows in a block", calls_blocks, [0.5, -1.0, 2.0]))
    if rk_jax_available()
        @test agrees(spec, (:x,), (x,))
    else
        @test jax_source(spec; have = (:x,), want = :y) isa Any
        @test_skip "JAX Python unavailable"
    end
end

# Children with a bound count that read a local of the function that defines them, here under
# the name of a constant of this module too. The module gets the local's value in each place.
const offset = (; a = [100.0, 200.0], least = 50)
# An arm that calls this kernel with a value from preparation has the check of its arguments in its source.
@kernel counted_part(s::Float64, k::Int) = begin
    t = 2.0 * s
    z::Float64 = t > 0 ? t - loggamma(k + 1.0) : t
end
@kernel in_called(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? counted_part(x, n + 1) : -x end
const IN_CALLED = prepare(in_called; want = :y, bound = (; n = 3))
@kernel calls_in_called(x::Float64) = begin y::Float64 = IN_CALLED(x) + 2.0 * x + loggamma(5.0) - loggamma(4.0) end
function capturing_counts()
    offset = (; a = [0.5, 1.5], least = 0)
    @kernel in_arm(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? x * offset.a[1] - loggamma(n + 1.0) : -x end
    @kernel in_condition(x::Float64, n::Int) = begin y::Float64 = n >= offset.least ? x - loggamma(n + 1.0) : -x end
    @kernel in_nested(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? (x > offset.a[1] ? x * offset.a[2] - loggamma(n + 1.0) : x) : -x end
    @kernel in_sequence(x::Float64, n::Int) = begin y::Float64 = n >= 0 ? (let s = x * offset.a[1]; s * s - loggamma(n + 1.0) end) : -x end
    @kernel in_block(x::Float64, n::Int) = begin y::Float64 = let r = -x; if n >= 0; r = x * offset.a[1] - loggamma(n + 1.0); end; r end end
    (in_arm, in_condition, in_nested, in_sequence, in_block)
end
const IN_ARM, IN_CONDITION, IN_NESTED, IN_SEQUENCE, IN_BLOCK = map(k -> prepare(k; want = :y, bound = (; n = 3)), capturing_counts())
@kernel calls_in_arm(x::Float64) = begin y::Float64 = IN_ARM(x) + 2.0 * x end
@kernel calls_in_condition(x::Float64) = begin y::Float64 = IN_CONDITION(x) + 2.0 * x end
@kernel calls_in_nested(x::Float64) = begin y::Float64 = IN_NESTED(x) + 2.0 * x end
@kernel calls_in_sequence(x::Float64) = begin y::Float64 = IN_SEQUENCE(x) + 2.0 * x end
@kernel calls_in_block(x::Float64) = begin y::Float64 = IN_BLOCK(x) + 2.0 * x end
@testset "children with a bound count, a captured local or a called kernel: $name" for (name, spec, value) in (
        ("arm", calls_in_arm, 0.65), ("condition", calls_in_condition, 1.3), ("nested", calls_in_nested, 1.95),
        ("sequence", calls_in_sequence, 0.65^2), ("block", calls_in_block, 0.65), ("called kernel", calls_in_called, 2.6))
    @test prepare(spec; want = :y)(1.3) ≈ value - loggamma(4.0) + 2.6 rtol = 1e-14
    if rk_jax_available()
        @test agrees(spec, (:x,), (1.3,))
    else
        @test jax_source(spec; have = (:x,), want = :y) isa Any
        @test_skip "JAX Python unavailable"
    end
end

# A literal child that receives a literal size and a signed zero, known while
# tracing, keeps them static through its jitted call: `fill` gets its size,
# and the two signed zeros, equal in Python, are not served by one trace.
@kernel sized_values(a::Float64, n::Int, sign::Float64) = begin
    values = fill(copysign(a, sign), n)
    return values
end
const literal_sized_values = prepare(sized_values; have = (:a, :n, :sign), want = :values,
                                     simplify = false)
@kernel sized_child(a::Float64, x::Vector{Float64}) = begin
    three = literal_sized_values(a, 3, 0.0)
    negative_three = literal_sized_values(a, 3, -0.0)
    same_length = literal_sized_values(a, length(x), 0.0)
    total = sum(three) - sum(negative_three) + sum(abs2, same_length)
    return total
end

@testset "A literal child keeps static sizes and the sign of a zero" begin
    if rk_jax_available()
        src = jax_source(sized_child; have = (:a, :x), want = :total)
        for n in (0, 2, 127)
            a = 1.5
            got = rk_jax_evaluate(src, :kernel, (a, zeros(n)); grad = :joint)
            @test got.joint_value ≈ 6 * a + n * a^2
            @test got.grad ≈ 6 + 2 * n * a
        end
    else
        @test_skip "JAX Python unavailable"
    end
end

end
