using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# `jax_source(...; float_type = Float32)`: a float32 module of a Float64
# program, for an accelerator whose float64 is slow (snag
# jax-source-float-5e6b7604). Its float64 module is the reference.

# A lazy branch with a literal arm (`1.0`, float64 under JAX's 64-bit mode)
# and a static NumPy constant (`log(2pi)`, a float64 NumPy scalar).
@kernel jax_float_branch(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    scale = sigma > 0 ? sigma : 1.0
    z = (y .- mu) ./ scale
    total = sum(-0.5 .* z .^ 2) - length(y) * log(scale) - 0.5 * length(y) * log(2pi)
    return total
end
# A loop whose carry starts at a literal, and an allocation.
@traceable function jax_float_squares(x::AbstractVector)
    acc = 0.0
    out = zeros(length(x))
    for i in eachindex(x)
        acc += x[i]^2
        out[i] = acc
    end
    return out
end
@kernel jax_float_loop(x::Vector{Float64}, rate::Float64) = begin
    path = jax_float_squares(x)
    total = sum(exp.(-rate .* path))
    return total
end
# `fma` rounds once, through a float64 product even in a float32 module.
@kernel jax_float_fma(x::Float64, y::Float64, z::Float64) = begin
    result = fma(x, y, z)
    return result
end
# A `Float32` program's literal arm, in the default module.
@kernel jax_float32_literal_arm(x::Vector{Float32}, s::Float32) = begin
    scale = s > 0 ? s : 1.0f0
    total = sum(x ./ scale)
    return total
end

# `floatmax(T)` of a type, as the log rising factorial's Float32 threshold
# reads it, beside `floatmax(x)` of a value.
@kernel jax_float32_threshold(x::Float64) = begin
    z = x < floatmax(Float32) ? x : 0.0
    return z
end
@testset "jax_source: floatmax of a type" begin
    src = jax_source(jax_float32_threshold; have = (:x,), want = :z)
    native = prepare(jax_float32_threshold; have = (:x,), want = :z)
    if rk_jax_available()
        for x in (2.0, 1e39)
            @test rk_jax_evaluate(src, :kernel, (x,)).value == native(x)
        end
    else
        @test_skip false
    end
end

@testset "jax_source: float_type = Float32" begin
    branch = (jax_float_branch, (:y, :mu, :sigma), :total)
    loop = (jax_float_loop, (:x, :rate), :total)
    for (spec, have, want) in (branch, loop)
        src64 = jax_source(spec; have, want)
        src32 = jax_source(spec; have, want, float_type = Float32)
        # The default module is the `Float64` one.
        @test string(jax_source(spec; have, want, float_type = Float64)) == string(src64)
        @test occursin("jax.config.update(\"jax_enable_x64\", True)", string(src64))
        # No float64 anywhere, and no 64-bit mode.
        @test !occursin("jax_enable_x64", string(src32))
        @test !occursin("float64", string(src32))
        @test occursin("dtype=jnp.float32", string(src32))
    end
    @test_throws ArgumentError jax_source(jax_float_branch; have = (:y, :mu, :sigma),
                                          want = :total, float_type = Float16)
    # `fma` keeps its once-rounding helper, so the module turns 64-bit mode on.
    fma32 = string(jax_source(jax_float_fma; have = (:x, :y, :z), want = :result,
                              float_type = Float32))
    @test occursin("_rk_fma32", fma32) && occursin("jax_enable_x64", fma32)
    # The static arm of a `Float32` program's branch is float32: selected
    # beside the float32 `s`, the Python literal takes its dtype.
    literal = string(jax_source(jax_float32_literal_arm; have = (:x, :s), want = :total))
    @test occursin("jnp.where(s > 0, s, 1.0)", literal)

    if !rk_jax_available()
        @info "RK_JAX_PYTHON is not set: float32 JAX parity skipped"
        @test_skip false
    else
        y = [1.2, -0.3, 2.5, 0.7, 1.9]
        for (sigma, label) in ((0.8, "then arm"), (-1.0, "literal arm"))
            args = (y, 0.4, sigma)
            src32 = jax_source(jax_float_branch; have = (:y, :mu, :sigma), want = :total,
                               float_type = Float32)
            src64 = jax_source(jax_float_branch; have = (:y, :mu, :sigma), want = :total)
            native = prepare(jax_float_branch; have = (:y, :mu, :sigma), want = :total)(args...)
            # With 64-bit mode on (the float64 module imported first), the
            # float32 module's trace holds no float64.
            r = rk_jax_float32(src32, src64, :kernel, args)
            @test r.x64 && !r.f64
            @test r.dtype == "float32" && r.grad_dtype == "float32"
            @test r.reference ≈ native rtol = 1e-12
            @test abs(r.value - native) <= 8 * eps(Float32) * max(1, abs(native))
            @test r.grad ≈ r.reference_grad rtol = 1e-5
            # Alone, it runs without 64-bit mode.
            alone = rk_jax_float32(src32, nothing, :kernel, args)
            @test !alone.x64 && alone.dtype == "float32"
            @test alone.value == r.value
        end
        args = ([0.3, 0.1, 0.7, 0.2], 0.5)
        r = rk_jax_float32(jax_source(jax_float_loop; have = (:x, :rate), want = :total,
                                      float_type = Float32),
                           jax_source(jax_float_loop; have = (:x, :rate), want = :total),
                           :kernel, args)
        @test r.x64 && !r.f64 && r.dtype == "float32"
        @test abs(r.value - r.reference) <= 8 * eps(Float32) * max(1, abs(r.reference))
        @test r.grad ≈ r.reference_grad rtol = 1e-5
        # A `Float32` program's literal arm in its float64 module.
        literal = jax_source(jax_float32_literal_arm; have = (:x, :s), want = :total)
        r = rk_jax_float32(literal, nothing, :kernel, (Float32[1, 2, 3], -1.0f0))
        @test r.x64 && !r.f64 && r.dtype == "float32" && r.value == 6
    end
end

# A lazy branch returning several values, one a literal in one arm
# (`-Inf`, a truncated law's guard in RKPPL): each element is an output of
# the `jax.lax.cond`, and under JAX's 64-bit mode a Python literal is float64
# where the other arm's element is float32 (snag translated-a-ker-df6482ad).
@kernel jax_float_tuple_arm(a::Float64, b::Float64) = begin
    out = a > 0.0 ? (a + b, b) : (-Inf, b)
    total = exp(out[1]) + out[2]
    return total
end
# An optional number crosses as (present, value): the absent arm's value is
# the literal `0.0`.
@traceable function jax_float_optional_scale(x, y)
    v = x > 0.0 ? x * y : nothing
    return something(v, y)
end
@kernel jax_float_optional_arm(x::Float64, y::Float64) = begin
    total = jax_float_optional_scale(x, y)
    return total
end
# A `Float32` program's tuple arm, in its default (64-bit) module.
@kernel jax_float32_tuple_arm(a::Float32, b::Float32) = begin
    out = a > 0 ? (a + b, b) : (-Inf32, b)
    total = exp(out[1]) + out[2]
    return total
end

@testset "jax_source: a literal element of a lazy branch's value is float32" begin
    tuple64 = string(jax_source(jax_float_tuple_arm; have = (:a, :b), want = :total))
    tuple32 = string(jax_source(jax_float_tuple_arm; have = (:a, :b), want = :total,
                                float_type = Float32))
    # The float64 module's arm is unchanged; the float32 one types its literal.
    @test occursin("lambda: (-jnp.inf, b)", tuple64)
    @test occursin("jnp.asarray(arm_value[0], dtype=jnp.float32)", tuple32)
    @test occursin("lambda: (a + b, b)", tuple32)
    optional32 = string(jax_source(jax_float_optional_arm; have = (:x, :y), want = :total,
                                   float_type = Float32))
    @test occursin("(False, jnp.asarray(0.0, dtype=jnp.float32))", optional32)
    if !rk_jax_available()
        @test_skip false
    else
        for (spec, have, xs) in ((jax_float_tuple_arm, (:a, :b), (1.5, -1.5)),
                                 (jax_float_optional_arm, (:x, :y), (1.5, -1.5)))
            native = prepare(spec; have, want = :total)
            src32 = jax_source(spec; have, want = :total, float_type = Float32)
            src64 = jax_source(spec; have, want = :total)
            for x in xs
                args = (x, 2.0)
                expected = native(args...)
                # With 64-bit mode on (the float64 module imported first).
                r = rk_jax_float32(src32, src64, :kernel, args)
                @test r.x64 && !r.f64
                @test r.dtype == "float32" && r.grad_dtype == "float32"
                @test r.reference ≈ expected rtol = 1e-12
                @test abs(r.value - expected) <= 8 * eps(Float32) * max(1, abs(expected))
                @test r.grad ≈ r.reference_grad rtol = 1e-5
                alone = rk_jax_float32(src32, nothing, :kernel, args)
                @test !alone.x64 && alone.value == r.value
            end
        end
        literal = jax_source(jax_float32_tuple_arm; have = (:a, :b), want = :total)
        native = prepare(jax_float32_tuple_arm; have = (:a, :b), want = :total)
        for a in (1.5f0, -1.5f0)
            r = rk_jax_float32(literal, nothing, :kernel, (a, 2.0f0))
            @test r.x64 && !r.f64 && r.dtype == "float32"
            @test r.value ≈ native(a, 2.0f0) rtol = 1e-6
        end
    end
end

# A lazy branch whose arm also assigns a local returns its value with that
# local, `(value, z)`: a literal value (`-Inf`, RKPPL's guard of a law's
# density) is an element of that tuple, as of an explicit one, and under
# JAX's 64-bit mode it is float64 beside the other arm's float32 (snag
# jax-cond-carried-df73fd18).
@traceable function jax_float_carried_guard(a, x)
    z = x
    y = if a == -Inf
        -Inf
    else
        z = z + 1.0
        a + z
    end
    return y + z
end
@kernel jax_float_carried_arm(a::Float64, x::Float64) = begin
    total = jax_float_carried_guard(a, x)
    return total
end
# A local first assigned in both arms, beside a literal value.
@traceable function jax_float_fresh_guard(a, x)
    y = if a > 0.0
        w = a * x
        a + w
    else
        w = x
        -Inf
    end
    return exp(y) + w
end
@kernel jax_float_fresh_arm(a::Float64, x::Float64) = begin
    total = jax_float_fresh_guard(a, x)
    return total
end
# A tuple value whose leaves are literals in one arm.
@traceable function jax_float_carried_tuple(a, x)
    z = x
    y = if a > 0.0
        z = z + 1.0
        (a + z, z)
    else
        (-Inf, 2.0)
    end
    return exp(y[1]) + y[2] + z
end
@kernel jax_float_carried_tuple_arm(a::Float64, x::Float64) = begin
    total = jax_float_carried_tuple(a, x)
    return total
end
# A `Float32` program's carried branch, in its default (64-bit) module.
@traceable function jax_float32_carried_guard(a, x)
    z = x
    y = if a == -Inf32
        -Inf32
    else
        z = z + 1.0f0
        a + z
    end
    return exp(y) + z
end
@kernel jax_float32_carried_arm(a::Float32, x::Float32) = begin
    total = jax_float32_carried_guard(a, x)
    return total
end

@testset "jax_source: a literal value of a branch that assigns a local is float32" begin
    carried64 = string(jax_source(jax_float_carried_arm; have = (:a, :x), want = :total))
    carried32 = string(jax_source(jax_float_carried_arm; have = (:a, :x), want = :total,
                                  float_type = Float32))
    # The float64 module's arm is unchanged; the float32 one types its literal.
    @test occursin("lambda: (-jnp.inf, jnp.asarray(z, dtype=jnp.float64))", carried64)
    @test occursin("jnp.asarray(arm_value[0], dtype=jnp.float32)", carried32)
    @test !occursin("lambda: (-jnp.inf,", carried32)
    if !rk_jax_available()
        @test_skip false
    else
        for (spec, xs) in ((jax_float_carried_arm, (1.5, -Inf)),
                           (jax_float_fresh_arm, (1.5, -1.5)),
                           (jax_float_carried_tuple_arm, (1.5, -1.5)))
            native = prepare(spec; have = (:a, :x), want = :total)
            src32 = jax_source(spec; have = (:a, :x), want = :total, float_type = Float32)
            src64 = jax_source(spec; have = (:a, :x), want = :total)
            for a in xs
                args = (a, 2.0)
                expected = native(args...)
                # With 64-bit mode on (the float64 module imported first).
                r = rk_jax_float32(src32, src64, :kernel, args)
                @test r.x64 && !r.f64
                @test r.dtype == "float32" && r.grad_dtype == "float32"
                @test r.reference ≈ expected rtol = 1e-12
                @test isinf(expected) ? r.value == expected :
                    abs(r.value - expected) <= 8 * eps(Float32) * max(1, abs(expected))
                @test r.grad ≈ r.reference_grad rtol = 1e-5
            end
        end
        literal = jax_source(jax_float32_carried_arm; have = (:a, :x), want = :total)
        native = prepare(jax_float32_carried_arm; have = (:a, :x), want = :total)
        for a in (1.5f0, -Inf32)
            r = rk_jax_float32(literal, nothing, :kernel, (a, 2.0f0))
            @test r.x64 && !r.f64 && r.dtype == "float32"
            @test r.value ≈ native(a, 2.0f0) rtol = 1e-6
        end
    end
end

# `ifelse` of two float literals has no operand with a float dtype, so
# `jnp.where` gave JAX's default, float64 under 64-bit mode, which
# `jax.lax.cond` refuses beside the other arm's float32 (snag
# jax-float32-ifel-38541587: a beta-binomial density with no trials).
@kernel jax_float_choice_arm(a::Float64, x::Float64) = begin
    total = a > 0 ? ifelse(isfinite(x), 0.25, NaN) : exp(x) + a
    return total
end
# No branch around it: the module's own result.
@kernel jax_float_choice_result(a::Float64, x::Float64) = begin
    total = ifelse(a > x, 2.0, 3.0)
    return total
end
@kernel jax_float_choice_nested(a::Float64, x::Float64) = begin
    total = a > 0 ? ifelse(x > 0, ifelse(x > 1, 0.25, 1.0), 2.0) : exp(x) + a
    return total
end
# A traced integer beside a literal has no float dtype either.
@kernel jax_float_choice_integer(a::Float64, n::Int) = begin
    total = a > 0 ? a * ifelse(n > 2, n, 0.5) : exp(a)
    return total
end
@kernel jax_float_choice_broadcast(a::Float64, x::Vector{Float64}) = begin
    total = a > 0 ? sum(ifelse.(x .> 0, 0.25, 1.0)) : sum(x) + a
    return total
end
# A ragged row's broadcast in a plate cell's branch.
@kernel jax_float_choice_rows(a::Float64, rows::Vector{Vector{Int}}) = begin
    terms = plate(rows, Ref(a)) do r, b
        b > 0 ? sum(ifelse.(r .> 0, 0.5, 2.0)) : sum(r) + b
    end
    total = sum(terms)
    return total
end
# Arithmetic whose only float operand is a literal, beside a `Bool` or an
# integer vector, scalar and broadcast.
@kernel jax_float_mask_scale(a::Float64, x::Float64) = begin
    total = a > 0 ? (x > 0) * 0.5 + (x > 1) / 2 : exp(x) + a
    return total
end
@kernel jax_float_count_scale(a::Float64, k::Vector{Int}, x::Vector{Float64}) = begin
    total = a > 0 ? sum(k .* 0.5) + sum(k .+ 0.5) + sum((x .> 0) .* 0.25) : sum(x) + a
    return total
end
# A reduction of integer or `Bool` entries that reads an identity in place of
# padding or masked entries: a padded row's `sum` and `prod`, a padded
# matrix's `sum` along all or one axis, a filtered generator's `sum` and
# `maximum`. A float identity made the integer value a float.
@kernel jax_float_count_rows(a::Float64, rows::Vector{Vector{Int}}) = begin
    terms = plate(rows, Ref(a)) do r, b
        m = r .* transpose(r)
        b > 0 ? prod(r) + sum(r .> 0) + sum(m) + sum(sum(m; dims = 1)) + b : exp(b)
    end
    total = sum(terms)
    return total
end
@kernel jax_float_float_rows(a::Float64, rows::Vector{Vector{Float64}}) = begin
    terms = plate(rows, Ref(a)) do r, b
        b > 0 ? sum(r) * b : exp(b)
    end
    total = sum(terms)
    return total
end
@kernel jax_float_count_filter(a::Float64, k::Vector{Int}) = begin
    total = a > 0 ? sum(k[i] for i in eachindex(k) if k[i] > 1) * 0.5 +
                    maximum(k[i] for i in eachindex(k) if k[i] < 4) : exp(a)
    return total
end
# A `Float32` program's, in its default (64-bit) module.
@kernel jax_float32_choice_arm(a::Float32, x::Float32) = begin
    total = a > 0 ? ifelse(isfinite(x), 0.25f0, NaN32) : exp(x) + a
    return total
end
@kernel jax_float32_count_scale(a::Float32, n::Int) = begin
    total = a > 0 ? n * 0.5f0 : exp(a)
    return total
end

@testset "jax_source: a float of literals, integers and Bools is float32" begin
    choice64 = string(jax_source(jax_float_choice_arm; want = :total))
    choice32 = string(jax_source(jax_float_choice_arm; want = :total, float_type = Float32))
    # The float64 module keeps its literals; the float32 one types one of them.
    @test occursin("jnp.where(jnp.isfinite(x), 0.25, jnp.nan)", choice64)
    @test occursin("jnp.where(jnp.isfinite(x), jnp.asarray(0.25, dtype=jnp.float32), jnp.nan)",
                   choice32)
    # An integer row's `sum` reads an integer in place of its padding, in a
    # float64 module too; a float row's keeps its float.
    rows64 = string(jax_source(jax_float_choice_rows; want = :total))
    @test occursin("jnp.sum(jnp.where((jnp.arange(r.shape[0]) < r_n), r, 0))", rows64)
    @test occursin("jnp.sum(jnp.where((jnp.arange(r.shape[0]) < r_n), r, 0.0))",
                   string(jax_source(jax_float_float_rows; want = :total)))
    if !rk_jax_available()
        @test_skip false
    else
        x, rows = [0.5, -0.25, 1.5], [[1], Int[], [3, -2]]
        for (spec, cases) in ((jax_float_choice_arm, ((1.5, 2.0), (1.5, Inf), (-1.5, 2.0))),
                              (jax_float_choice_result, ((1.5, 2.0), (2.5, 2.0))),
                              (jax_float_choice_nested, ((1.5, 2.0), (1.5, 0.5), (1.5, -1.0))),
                              (jax_float_choice_integer, ((1.5, 3), (1.5, 1), (-1.5, 3))),
                              (jax_float_choice_broadcast, ((1.5, x), (-1.5, x))),
                              (jax_float_choice_rows, ((1.5, rows), (-1.5, rows))),
                              (jax_float_mask_scale, ((1.5, 2.0), (1.5, 0.5), (-1.5, 2.0))),
                              (jax_float_count_scale, ((1.5, [0, 2, 5], x), (-1.5, [0, 2, 5], x))),
                              (jax_float_count_rows, ((1.5, rows), (-1.5, rows))),
                              (jax_float_count_filter, ((1.5, [0, 2, 5]), (-1.5, [0, 2, 5]))))
            native = prepare(spec; want = :total)
            src32 = jax_source(spec; want = :total, float_type = Float32)
            src64 = jax_source(spec; want = :total)
            for args in cases
                expected = native(args...)
                # With 64-bit mode on (the float64 module imported first).
                r = rk_jax_float32(src32, src64, :kernel, args)
                @test r.x64 && !r.f64
                @test r.dtype == "float32" && r.grad_dtype == "float32"
                @test isequal(r.reference, expected) || r.reference ≈ expected
                @test isequal(r.value, expected) ||
                    abs(r.value - expected) <= 8 * eps(Float32) * max(1, abs(expected))
                @test r.grad ≈ r.reference_grad rtol = 1e-5
            end
        end
        for (spec, rest) in ((jax_float32_choice_arm, 2.0f0), (jax_float32_count_scale, 3))
            literal = jax_source(spec; want = :total)
            native = prepare(spec; want = :total)
            for a in (1.5f0, -1.5f0)
                r = rk_jax_float32(literal, nothing, :kernel, (a, rest))
                @test r.x64 && !r.f64 && r.dtype == "float32"
                @test r.value ≈ native(a, rest) rtol = 1e-6
            end
        end
    end
end

# A parameter-dependent helper keeps the integer reductions on the device.
@traceable function jax_weighted_extrema(a, row)
    isempty(row) && return zero(a)
    a * maximum(row) + a * a * minimum(row)
end
@kernel jax_ragged_extrema(a::Float64, rows) = begin
    weights = plate(rows) do row
        jax_weighted_extrema(a, row)
    end
    total = sum(weights)
    return total
end

@testset "jax_source: padded integer extrema in both JAX precision modes" begin
    have = (:a, :rows)
    native = prepare(jax_ragged_extrema; have, want = :total)
    for rows in ([[-9, -4], [7], Int[]], [UInt64[9, 4], UInt64[7], UInt64[]],
                 [Bool[true, false], Bool[true], Bool[]])
        types = (; a = Float64, rows = typeof(rows))
        options = (; have, want = :total, types)
        src = jax_source(jax_ragged_extrema; options..., data = (; rows), float_type = Float32)
        # A larger exemplar changes the padded width, never the emitted body.
        larger = [repeat(row, 5) for row in rows]
        @test string(src) == string(jax_source(jax_ragged_extrema; options...,
            data = (; rows = larger), float_type = Float32))
        if rk_jax_available()
            ref = jax_source(jax_ragged_extrema; options..., data = (; rows))
            for reference in (nothing, ref)
                r = rk_jax_float32(src, reference, :kernel, (2.0, rows); prepare = true)
                @test r.x64 == (reference !== nothing)
                @test r.dtype == r.grad_dtype == "float32"
                @test r.value == native(2.0, rows)
                @test r.grad == sum(maximum(row) + 4 * minimum(row) for row in rows if !isempty(row))
            end
            if eltype(eltype(rows)) === Int
                # With x64 on, neither a 32-bit upper nor lower bound is neutral here.
                wide = [[-(2^40)], [2^40, 2^41]]
                @test rk_jax_float32(src, ref, :kernel, (2.0, wide); prepare = true).value ==
                    native(2.0, wide)
                # Without prepare_data the ragged mask has no reduction initial.
                plain = jax_source(jax_ragged_extrema; options..., float_type = Float32)
                @test rk_jax_float32(plain, nothing, :kernel, (2.0, rows)).value == native(2.0, rows)
            end
        else
            @test_skip rk_jax_available()
        end
    end
end

# An ODE solve per plate cell whose solution meets a float32 value in a lazy
# branch, as a likelihood guarded by its scale does. With 64-bit mode on, a
# solve in JAX's default float made the solution float64 and the branch's arms
# disagree (`cond branches must have equal output types`; snag
# evaluating-the-l-662ff8c9, Portfolio's Friberg model in an RKM bundle).
_jax_float_absorption(t, y, ka, k) = [-ka * y[1], ka * y[1] - k * y[2]]
@kernel jax_float_ode(u::Vector{Float64}, doses::Vector{Float64},
                      times::Vector{Vector{Float64}}) = begin
    ka = exp(u[1])
    k = exp(u[2])
    sigma = exp(u[3])
    values = plate(doses, times) do d, ts
        sol = rk_ode_rk45_tol(_jax_float_absorption, [d, 0.0], 0.0, ts, 1e-6, 1e-6, 10^4, ka, k)
        level = sum(sol[:, 2])
        sigma > 0 ? -0.5 * ((log(level) - log(d)) / sigma)^2 - log(sigma) : -Inf
    end
    total = sum(values)
    return total
end

@testset "jax_source: a float32 module's ODE solve is float32 in either mode" begin
    have = (:u, :doses, :times)
    src32 = jax_source(jax_float_ode; have, want = :total, float_type = Float32)
    src64 = jax_source(jax_float_ode; have, want = :total)
    # The solve's dtype is the module's float type, not JAX's default float.
    @test occursin("\n    dtype = jnp.float32\n", string(src32))
    @test occursin("\n    dtype = jnp.float64\n", string(src64))
    @test !occursin("result_type(float)", string(src32))
    @test !occursin("jax_enable_x64", string(src32))
    if rk_jax_available() && success(`$RK_JAX_PYTHON -c "import diffrax"`)
        args = ([0.2, -0.7, -1.0], [100.0, 80.0, 120.0],
                [[0.5, 1.0, 2.0], [0.5, 3.0], [1.0, 2.0, 4.0, 8.0]])
        # The float64 module, imported first, turns 64-bit mode on.
        r = rk_jax_float32(src32, src64, :kernel, args)
        @test r.x64
        @test r.dtype == "float32" && r.grad_dtype == "float32"
        @test r.value ≈ r.reference rtol = 1e-5
        @test r.grad ≈ r.reference_grad rtol = 1e-3
        alone = rk_jax_float32(src32, nothing, :kernel, args)
        @test !alone.x64 && alone.dtype == "float32"
        @test alone.value ≈ r.value rtol = 1e-6
        # A Float32 solve runs per lane on every backend: its steps are the
        # module's own, with no float64 anywhere. Diffrax's Dopri5 dense output
        # multiplies its stages by a NumPy float64 coefficient vector and rounds
        # the product to the state's dtype (`FourthOrderPolynomialInterpolation`),
        # so its trace may hold float64; its values and gradient are float32.
        if success(`$RK_JAX_PYTHON -c "from jax.experimental import pallas"`)
            @test !r.f64
            diffrax = withenv(() -> rk_jax_float32(src32, src64, :kernel, args),
                              "RK_JAX_ODE_KERNEL" => "off")
            @test diffrax.x64
            @test diffrax.dtype == "float32" && diffrax.grad_dtype == "float32"
            @test diffrax.value ≈ r.value rtol = 1e-5
            @test diffrax.grad ≈ r.grad rtol = 1e-3
        end
    else
        @test_skip false
    end
end

# The limits of 64-bit integers in the checks of an integer division and of a
# conversion to an integer. Without its 64-bit mode JAX holds those integers
# in 32 bits and refuses a wider Python integer beside them; with it, a wider
# one beside a caller's int32 value wraps (snag jax-float32-modu-3086c326).
@kernel jax_limit_division(a::Int, b::Int) = begin
    result = div(a, b)
    return result
end
@kernel jax_limit_int(x::Float64) = begin
    result = Int(x)
    return result
end
@kernel jax_limit_entries(x::Float64) = begin
    result = sum(Int.([x, 1.0]))
    return result
end
@kernel jax_limit_uint32(n::Int) = begin
    result = UInt32(n)
    return result
end
@kernel jax_limit_signed(n::Int) = begin
    result = Int(UInt64(n))
    return result
end
# Inputs of no declared type: a `Float64` module takes a caller's int32 there.
@kernel jax_limit_open_division(a, b) = begin
    result = div(a, b)
    return result
end
@kernel jax_limit_open_uint32(n) = begin
    result = UInt32(n)
    return result
end
# Rounding to an integer type raises where the rounded value does not fit it.
@kernel jax_limit_floor(x::Float64) = begin
    result = floor(Int, x)
    return result
end
@kernel jax_limit_ceil(x::Float64) = begin
    result = ceil(Int, x)
    return result
end
@kernel jax_limit_round(x::Float64) = begin
    result = round(Int, x)
    return result
end
@kernel jax_limit_trunc(x::Float64) = begin
    result = trunc(Int, x)
    return result
end
@kernel jax_limit_round_uint8(x::Float64) = begin
    result = Int(round(UInt8, x))
    return result
end
@kernel jax_limit_floors(x::Float64) = begin
    result = sum(floor.(Int, [1.5, x]))
    return result
end
@kernel jax_limit_floor_integer(n::Int) = begin
    result = floor(Int, n)
    return result
end
# A loop from a run-time number to one the loop before it computed: a caller's
# int32 `n` beside an integer of the module's own type.
@traceable function jax_count_between(n, base)
    top = 0
    rest = n
    while rest > 0
        top += rest
        rest = div(rest, base)
    end
    steps = 0
    for i in n+1:top+1
        steps += i
    end
    return steps
end
@kernel jax_limit_bounds(n::Int, base::Int) = begin
    result = jax_count_between(n, base)
    return result
end
@kernel jax_limit_open_bounds(n, base) = begin
    result = jax_count_between(n, base)
    return result
end
# A division by a run-time number in a loop, of a dividend the loop carries.
@traceable function jax_digit_sum(x, n, base)
    total = 0
    while n > 0
        rest = div(n, base)
        total += n - rest * base
        n = rest
    end
    return x * total
end
@kernel jax_limit_loop(x::Float64, n::Int, base::Int) = begin
    result = jax_digit_sum(x, n, base)
    return result
end

const _JAX_LIMIT_DRIVER = raw"""
import importlib.util, logging, sys
import jax
import numpy as np
jax.config.update("jax_enable_x64", sys.argv[2] == "64")
logging.getLogger("jax._src.debugging").disabled = True
exec(open(sys.argv[1] + "/cases.py").read())
def load(name):
    spec = importlib.util.spec_from_file_location(name, sys.argv[1] + "/" + name + ".py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def spellings(x, name):
    # A `Float64` module refuses a narrower value for a declared input.
    exact = name.endswith("_64") and "_open_" not in name
    if isinstance(x, float):
        return [np.float64(x) if exact else np.float32(x)]
    narrow = [np.int32(x)] if -2**31 <= x < 2**31 and not exact else []
    return [x] + narrow + ([np.int64(x)] if sys.argv[2] == "64" else [])
modules, failures = {}, []
for name, args, expected in CASES[sys.argv[2]]:
    f = modules.setdefault(name, jax.jit(load(name).kernel))
    for inputs in zip(*(spellings(a, name) for a in args)):
        try:
            got = np.asarray(jax.block_until_ready(f(*inputs))).item()
        except Exception as e:
            got = str(e)
        if not (expected in got if isinstance(expected, str) and isinstance(got, str) else got == expected):
            failures.append((name, [(type(i).__name__, i) for i in inputs], expected, got[-200:] if isinstance(got, str) else got))
assert jax.config.read("jax_enable_x64") == (sys.argv[2] == "64")
assert not failures, "\n".join(map(str, failures))
"""

@testset "jax_source: integer limits with and without JAX's 64-bit mode" begin
    lowest = Int(typemin(Int32))
    cases = ((:jax_limit_division, (:a, :b), "DivideError",
              ((7, 2), (-7, 2), (7, 0), (0, -1), (lowest, -1), (lowest, 1), (typemin(Int), -1))),
             (:jax_limit_int, (:x,), "InexactError",
              ((7.0,), (2.5,), (NaN,), (-2.0^31,), (2.0^31,), (3e9,), (2.0^63,), (-2.0^63,))),
             (:jax_limit_entries, (:x,), "InexactError", ((7.0,), (2.5,), (3e9,))),
             (:jax_limit_uint32, (:n,), "InexactError", ((7,), (-1,), (3_000_000_000,), (2^32,))),
             (:jax_limit_signed, (:n,), "InexactError", ((7,), (-1,))),
             (:jax_limit_open_division, (:a, :b), "DivideError", ((7, 2), (0, -1), (lowest, -1))),
             (:jax_limit_open_uint32, (:n,), "InexactError", ((7,), (-1,))),
             ((name, (:x,), "InexactError", ((7.5,), (-7.5,), (6.5,), (NaN,), (Inf,), (-Inf,),
                (-2.0^31,), (2.0^31,), (3e9,), (1e19,), (-2.0^63,)))
              for name in (:jax_limit_floor, :jax_limit_ceil, :jax_limit_round, :jax_limit_trunc))...,
             (:jax_limit_round_uint8, (:x,), "InexactError", ((254.6,), (255.6,), (-0.4,), (-1.0,), (NaN,))),
             (:jax_limit_floors, (:x,), "InexactError", ((7.5,), (NaN,), (1e19,))),
             (:jax_limit_floor_integer, (:n,), "InexactError", ((7,), (2^24 + 1,), (2^53 + 1,))),
             (:jax_limit_bounds, (:n, :base), "", ((9, 2), (100, 3))),
             (:jax_limit_open_bounds, (:n, :base), "", ((9, 2), (100, 3))))
    narrow(v) = !(v isa Integer) || typemin(Int32) <= v <= typemax(Int32)
    rows = Dict("32" => String[], "64" => String[])
    sources = Pair{String,Any}[]
    for (name, have, error, argss) in cases
        spec = getfield(@__MODULE__, name)
        types = NamedTuple{have}(map(typeof, first(argss)))
        src32 = jax_source(spec; want = :result, types, float_type = Float32)
        @test !occursin(r"9223372036854775|9\.22337", string(src32))
        push!(sources, "$(name)_32" => src32, "$(name)_64" => jax_source(spec; want = :result, types))
        native = prepare(spec; want = :result)
        for args in argss
            value = try native(args...) catch e; string(nameof(typeof(e))) end
            value isa String && @test value == error
            row(module_name, v) = "(" * join((repr(module_name),
                "[" * join(map(_rk_py, args), ", ") * "]", _rk_py(v)), ", ") * ")"
            push!(rows["64"], row("$(name)_32", value), row("$(name)_64", value))
            # An integer JAX cannot hold in 32 bits is the check's error.
            all(narrow, args) && push!(rows["32"], row("$(name)_32", narrow(value) ? value : error))
        end
    end
    if rk_jax_available()
        mktempdir() do dir
            foreach(((name, src),) -> write(joinpath(dir, name * ".py"), src), sources)
            write(joinpath(dir, "cases.py"), "CASES = {" *
                join((repr(k) * ": [" * join(v, ",\n") * "]" for (k, v) in rows), ",\n") * "}\n")
            driver = joinpath(dir, "driver.py")
            write(driver, _JAX_LIMIT_DRIVER)
            for bits in ("32", "64")
                @test success(pipeline(`$RK_JAX_PYTHON $driver $dir $bits`; stdout, stderr))
            end
        end
        args = (1.5, 12345, 10)
        have = (:x, :n, :base)
        src32 = jax_source(jax_limit_loop; have, want = :result, float_type = Float32)
        src64 = jax_source(jax_limit_loop; have, want = :result)
        for reference in (nothing, src64)
            r = rk_jax_float32(src32, reference, :kernel, args)
            @test r.x64 == (reference !== nothing) && !r.f64
            @test r.value == prepare(jax_limit_loop; have, want = :result)(args...) == 22.5
            @test r.grad == 15
        end
    else
        @test_skip rk_jax_available()
    end
end
