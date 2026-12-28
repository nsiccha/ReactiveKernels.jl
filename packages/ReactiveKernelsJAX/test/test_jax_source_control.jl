module JAXSourceControlTests
using ReactiveKernels, Test
include("jax_python.jl")

guarded_pair(p) = (length(p) == 2 || throw(DimensionMismatch("two entries")); p[1] * p[2])
piecewise(x) = (x <= 0 && return exp(x); log1p(x))
joined(x) = (y = x > 0 ? x * x : -x; y + 1)
flagged(x, ::Val{flag}) where {flag} = flag ? x * x : 2x
flagged_outer(x) = flagged(x, Val(false)) + flagged(x, Val(true))
@traceable function simd_sum(x)
    total = 0.0
    @inbounds @simd for k in firstindex(x):lastindex(x)
        total += x[k]^2
    end
    total
end
# The mark that `@simd` leaves at the end of its loop, which generated source writes without
# the macro: a sum, a loop that copies, one that fills an array, and one in a loop.
const SIMD_MARK = Expr(:loopinfo, Symbol("julia.simdloop"), nothing)
for (name, marks) in ((:plain_loops, ()), (:marked_loops, (SIMD_MARK,)))
    @eval begin
        @traceable function $(Symbol(name, :_of))(x)
            total = 0.0
            for i in 1:length(x)
                total += x[i]^2
                $(marks...)
            end
            copied = zeros(length(x))
            for i in 1:length(x)
                copied[i] = x[i]
                $(marks...)
            end
            filled = zeros(length(x))
            for i in 1:length(x)
                filled[i] = total * copied[i]
                filled[i] += i
                $(marks...)
            end
            for pass in 1:2
                for i in 1:length(x)
                    total += filled[i] * x[i]
                    $(marks...)
                end
            end
            total
        end
        @kernel $name(x::Vector{Float64}) = begin
            y = $(Symbol(name, :_of))(x)
            z = begin
                s = 0.0
                for i in 1:length(x)
                    s += x[i] * y
                    $(marks...)
                end
                s
            end
            return z
        end
        # `prepare_data` computes this one with NumPy.
        @traceable function $(Symbol(name, :_filled))(x)
            filled = zeros(length(x))
            for i in 1:length(x)
                filled[i] = x[i]^2 + i
                $(marks...)
            end
            filled
        end
        @kernel $(Symbol(name, :_of_data))(a::Float64, x::Vector{Float64}) = begin
            y = $(Symbol(name, :_filled))(x)
            z = a * sum(y)
            return z
        end
    end
end
@traceable parity(x, k) = (isodd(k) ? x * x : -x) + (iseven(k) ? x : 0.0)
checked_log(x) = x > 0 ? log(x) : throw(DomainError(x, "log visited"))
@traceable between(x) = 0.0 < x < checked_log(x) + 2.0 ? x * x : 0.0
@traceable chain_middle(x) = -1.0 < checked_log(x) < 1.0

@kernel guarded(p::Vector{Float64}) = begin y = guarded_pair(p); return y end
@kernel pieces(x::Float64) = begin y = piecewise(x); return y end
@kernel joins(x::Float64) = begin y = joined(x); return y end
@kernel flags(x::Float64) = begin y = flagged_outer(x); return y end
@kernel sums(x::Vector{Float64}) = begin y = simd_sum(x); return y end
@kernel odds(x::Float64, k::Int) = begin y = parity(x, k); return y end
@kernel comparisons(x::Float64) = begin y = between(x); return y end
@kernel middle(x::Float64) = begin y = chain_middle(x); return y end

@testset "JAX helper control flow and static tags" begin
    sources = Dict(name => jax_source(spec; have, want=:y) for (name, spec, have) in
        ((:guarded, guarded, (:p,)), (:pieces, pieces, (:x,)), (:joins, joins, (:x,)),
         (:flags, flags, (:x,)), (:sums, sums, (:x,)), (:odds, odds, (:x, :k)),
         (:comparisons, comparisons, (:x,)), (:middle, middle, (:x,))))
    @test count("jax.lax.fori_loop(", string(sources[:sums])) == 1
    # A definition and one call: the middle operand must not be evaluated twice.
    @test count("checked_log(", string(sources[:middle])) == 2
    datasets = (Float64[], [0.7], [i / 17 for i in 1:129])
    bound = [jax_source(sums; have=(:x,), want=:y, data=(; x)) for x in datasets]
    @test all(s -> s.text == first(bound).text, bound)
    if rk_jax_available()
        for x in (-0.7, 0.3, 2.4)
            for (name, f, derivative) in
                ((:pieces, piecewise, x <= 0 ? exp(x) : inv(1 + x)),
                 (:joins, joined, x > 0 ? 2x : -1.0),
                 (:flags, flagged_outer, 2 + 2x),
                 (:comparisons, between, between(x) == 0 ? 0.0 : 2x))
                got = rk_jax_evaluate(sources[name], :kernel, (x,); grad=true)
                @test got.value ≈ f(x)
                @test got.grad ≈ derivative
            end
            for k in (-3, -2, 0, 1, 2)
                got = rk_jax_evaluate(sources[:odds], :kernel, (x, k); grad=true)
                @test got.value ≈ parity(x, k)
                @test got.grad ≈ (isodd(k) ? 2x : 0.0)
            end
        end
        for x in datasets
            got = rk_jax_evaluate(sources[:sums], :kernel, (x,); grad=true)
            @test got.value ≈ simd_sum(x)
            @test got.grad ≈ 2 .* x
        end
        got = rk_jax_evaluate(sources[:guarded], :kernel, ([0.7, 1.3],); grad=true)
        @test got.value ≈ guarded_pair([0.7, 1.3])
        @test got.grad ≈ [1.3, 0.7]
        @test_throws "two entries" rk_jax_evaluate(sources[:guarded], :kernel, ([0.7],))
        for x in (0.2, 0.7, 4.0)
            @test rk_jax_evaluate(sources[:middle], :kernel, (x,)).value == chain_middle(x)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "a loop with the mark that `@simd` leaves" begin
    marked, plain = (jax_source(k; have = (:x,), want = :z) for k in (marked_loops, plain_loops))
    @test replace(string(marked), "marked_loops" => "plain_loops") == string(plain)
    marked_data, plain_data = (string(jax_source(k; have = (:a, :x), data = (:x,), want = :z)) for k in (marked_loops_of_data, plain_loops_of_data))
    @test occursin("def prepare_data(", plain_data) && occursin("loops_filled_np(", plain_data)
    @test replace(marked_data, "marked_loops" => "plain_loops") == plain_data
    for x in (Float64[], [0.7], [i / 17 for i in 1:129])
        value = prepare(marked_loops; want = :z)(x)
        @test value ≈ prepare(plain_loops; want = :z)(x) rtol = 1e-13
        if rk_jax_available()
            got = rk_jax_evaluate(marked, :kernel, (x,); grad = true)
            @test got.value ≈ value rtol = 1e-13
            # `total` is `s2 (1 + 2 s2) + 2 s1`, with `s2 = sum(x .^ 2)` and `s1 = sum(i * x[i])`, and `z = sum(x) * total`.
            s2, s1 = sum(abs2, x), sum(eachindex(x) .* x)
            slopes = s2 * (1 + 2s2) + 2s1 .+ sum(x) .* ((1 + 4s2) .* 2 .* x .+ 2 .* eachindex(x))
            @test value ≈ sum(x) * (s2 * (1 + 2s2) + 2s1) rtol = 1e-12
            @test got.grad ≈ slopes rtol = 1e-12
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end

# Back substitution with unit diagonal and 1/2 above it. Each row reads
# the already solved suffix. Its new sum is x[i] + half the old sum.
@traceable function back_sum(x)
    y = copy(x)
    m = length(y)
    for i in m:-1:1
        s = y[i]
        for j in (i + 1):m
            s -= 0.5 * y[j]
        end
        y[i] = s
    end
    sum(y)
end
@kernel back_sums(x::Vector{Float64}) = begin y = back_sum(x); return y end

@kernel descending_intervals(x::Vector{Float64}, lo::Vector{Int}, hi::Vector{Int}) = y = begin
    total = 0.0
    for r in eachindex(lo)
        s = 0.0
        for i in hi[r]:-1:lo[r]
            s = 0.5 * s + log(x[i])
        end
        total += s
    end
    total
end

@kernel descending_rows(a::Float64, rows::Vector{Vector{Float64}}) = begin
    values = plate(rows, Ref(a)) do row, a
        value = begin
            s = 0.0
            for i in length(row):-1:1
                s = 0.5 * s + a * row[i]
            end
            s
        end
        value
    end
    y = sum(values)
end

@testset "JAX descending unit steps" begin
    back = jax_source(back_sums; want=:y)
    @test occursin("jax.lax.fori_loop(", string(back))
    lo, hi = [2, 4, 1], [4, 4, 0]
    intervals = jax_source(descending_intervals; want=:y, data=(; lo, hi))
    rows = jax_source(descending_rows; want=:y)
    if rk_jax_available()
        for x in (Float64[], [3.0], [1.0, -2.0, 4.0, 3.0])
            got = rk_jax_evaluate(back, :kernel, (x,); grad=true)
            @test got.value ≈ back_sum(x)
            @test got.grad ≈ [0.5^(i - 1) for i in eachindex(x)]
        end
        # Only the empty range 0:-1:1 has 1 as an endpoint. Its log must stay inactive.
        x = [-3.0, 1.0, 2.0, 4.0]
        got = rk_jax_evaluate(intervals, :kernel, (x, lo, hi); prepare=:arguments, grad=true)
        @test got.value ≈ prepare(descending_intervals; want=:y)(x, lo, hi)
        @test got.grad ≈ [0.0, 1.0, 0.25, 0.3125]
        data = [[2.0, 4.0, 8.0], Float64[], [-1.0]]
        got = rk_jax_evaluate(rows, :kernel, (1.5, data); grad=true)
        @test got.value ≈ prepare(descending_rows; want=:y)(1.5, data)
        @test got.grad ≈ 5.0
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

# A square root under a data branch that bounds its operand (`x > 0` for
# `sqrt(x)`, `x < 0` or the else arm of `x >= 0` for `sqrt(-x)`) cannot fail,
# so it emits no check, which would make its scan or map effectful (todo
# 0yvz74f). A branch that does not bound it keeps the check.
@traceable signed_root(x) = x > 0 ? sqrt(x) : x < 0 ? -sqrt(-x) : 0.0
@traceable shifted_root(x) = x > -1 ? sqrt(x) : 0.0
@kernel signed_roots(x::Float64) = begin y = signed_root(x); return y end
@kernel shifted_roots(x::Float64) = begin y = shifted_root(x); return y end
@kernel root_plate(xs::Vector{Float64}) = begin
    ys = plate(xs) do x
        x >= 0 ? sqrt(x) : -sqrt(-x)
    end
    y = sum(ys)
    return y
end

@testset "a square root its branch bounds emits no check" begin
    signed = jax_source(signed_roots; have=(:x,), want=:y)
    plated = jax_source(root_plate; have=(:xs,), want=:y)
    shifted = jax_source(shifted_roots; have=(:x,), want=:y)
    @test !occursin("_rk_check(", string(signed))
    @test !occursin("_rk_check(", string(plated))
    @test occursin("_rk_check(", string(shifted))
    if rk_jax_available()
        for x in (-2.25, -0.0, 0.0, 4.0, NaN)
            @test isequal(rk_jax_evaluate(signed, :kernel, (x,)).value, signed_root(x))
        end
        root(x) = x >= 0 ? sqrt(x) : -sqrt(-x)
        @test rk_jax_evaluate(plated, :kernel, ([4.0, -2.25, 0.0, -0.0],)).value ≈ 0.5
        xs = [4.0, -2.25, 0.5]
        got = rk_jax_evaluate(plated, :kernel, (xs,); grad=true)
        @test got.value ≈ sum(root, xs)
        @test got.grad ≈ [0.5 / sqrt(abs(x)) for x in xs]
        @test rk_jax_evaluate(shifted, :kernel, (2.25,)).value ≈ 1.5
        @test_throws DomainError shifted_root(-0.5)
        @test_throws "DomainError: sqrt of a negative real value" rk_jax_evaluate(
            shifted, :kernel, (-0.5,))
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
