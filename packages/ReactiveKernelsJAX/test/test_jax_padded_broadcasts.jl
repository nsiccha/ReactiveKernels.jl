using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# Broadcasts of two padded (ragged) rows of one plate cell (snag
# jax-source-sum-o-d4f6aa97). Each row has its own lengths, so the JAX
# translation saw two different extents and recorded no padded axes for a
# matrix built from both: `sum(cell; dims = 1)` raised. Julia's broadcast
# gives the result the rows' common length, or the longer row's when the
# other has length one.

# A Gaussian mixture over a measured feature row with per-entry standard
# errors: a scalar then a ragged row of features (`x`) and of standard errors
# (`s`), compared with every component's centre `m` and scale `k`. The
# matrices are features × components, the features being the rows' own.
@kernel jax_two_row_mixture(m::Vector{Float64}, X::Vector{Vector{Float64}},
                            S::Vector{Vector{Float64}}, x1::Vector{Float64},
                            k::Vector{Float64}, w::Vector{Float64}) = begin
    lp = plate(X, S, x1, Ref(m), Ref(k), Ref(w)) do xr, sr, x0, ms, ks, ws
        x = vcat(x0, xr)
        s = vcat(0.3, sr)
        sd = sqrt.(ks' .^ 2 .+ s .^ 2)
        cell = -0.5 .* ((x .- ms') ./ sd) .^ 2 .- log.(sd)
        score = vec(sum(cell; dims = 1)) .+ ws
        peak = maximum(score)
        rows = vec(maximum(cell; dims = 2))
        flat = vec(cell)
        peak + log(sum(exp.(score .- peak))) + sum(rows) + sum(flat .* flat[end]) +
            sum(cell) + sum(x .* s) + sum(x + s)
    end
    total = sum(lp)
    return total
end
# Rows broadcast where one has length one: Julia repeats its entry.
@kernel jax_two_row_singleton(a::Float64, A::Vector{Vector{Float64}},
                              B::Vector{Vector{Float64}}) = begin
    lp = plate(A, B) do ar, br
        p = (a .* ar) .* br
        sum(p) + sum(abs2, p .- br) + length(p)
    end
    total = sum(lp)
    return total
end
# Only the selected operation constrains a row's lengths.
@kernel jax_two_row_guarded(add::Vector{Bool}, A::Vector{Vector{Float64}},
                            B::Vector{Vector{Float64}}) = begin
    lp = plate(add, A, B) do strict, ar, br
        strict ? sum(ar + br) : sum(ar .+ br)
    end
    total = sum(lp)
    return total
end
# Two rows padding different axes (`x .* s'`) would need an extent per axis.
@kernel jax_two_row_outer(a::Float64, X::Vector{Vector{Float64}},
                          S::Vector{Vector{Float64}}) = begin
    lp = plate(X, S) do xr, sr
        t = (a .* xr) .* sr'
        sum(sum(t; dims = 1))
    end
    total = sum(lp)
    return total
end

@testset "jax_source: broadcasts of rows padded by different lengths" begin
    have = (:m, :X, :S, :x1, :k, :w)
    src = jax_source(jax_two_row_mixture; have, want = :total)
    text = string(src)
    @test occursin("def _rk_broadcast_length(", text)
    # The square root takes a sum of squares. The dotted terms all require
    # the same pair of feature lengths to broadcast. Only `x + s` requires
    # equality, a stronger check even when one length is one.
    broadcast_error = "DimensionMismatch: arrays could not be broadcast to a common size"
    arithmetic_error = "array arithmetic: dimensions must match"
    @test !occursin("DomainError: sqrt", text)
    @test count(broadcast_error, text) == 1
    @test count(arithmetic_error, text) == 1
    singleton = jax_source(jax_two_row_singleton; have = (:a, :A, :B), want = :total)
    # Once `p` has the common length, `p .- br` is compatible by construction.
    @test count(broadcast_error, string(singleton)) == 1
    guarded_have = (:add, :A, :B)
    guarded = jax_source(jax_two_row_guarded; have = guarded_have, want = :total)
    # The strict arm already checked equality. Its storage alignment needs
    # no broadcast check, and the dotted arm needs its own.
    @test count(arithmetic_error, string(guarded)) == 1
    @test count(broadcast_error, string(guarded)) == 1
    # Operands that pad different axes keep the refusal: their result's
    # padded axes are not known, and reading its padding is a wrong value.
    @test_throws ReactiveKernels.JAXEmissionError jax_source(jax_two_row_outer;
        have = (:a, :X, :S), want = :total)
    m = [0.3, -0.8, 1.05]
    k = [1.0, 0.5, 1.3]
    w = log.([0.2, 0.3, 0.5])
    mixture_native = prepare(jax_two_row_mixture; have, want = :total)
    singleton_native = prepare(jax_two_row_singleton; have = (:a, :A, :B), want = :total)
    # The second row gives both inputs the same stored width. In the first
    # row, lengths 1 and 2 after vcat broadcast but cannot be added by `+`.
    errors = [[0.2], [0.4, 0.3]]
    unequal = (m, [Float64[], [0.1, 0.2]], errors, [0.1, 0.5], k, w)
    @test_throws DimensionMismatch mixture_native(unequal...)
    # At lengths 3 and 2, the earlier dotted operation fails first.
    mismatch = (m, [[0.5, 1.0], [0.1, 0.2]], errors, [0.1, 0.5], k, w)
    @test_throws DimensionMismatch mixture_native(mismatch...)
    # With dotted operations alone, lengths 2 and 3 cannot broadcast, even
    # though both inputs again have the same stored width.
    incompatible = ([[1.0, 2.0], [1.0, 2.0, 3.0]], [[0.5, 0.25, 0.75], [0.3]])
    @test_throws DimensionMismatch singleton_native(0.7, incompatible...)
    if !rk_jax_available()
        @test_skip false
    else
        # Rows of different lengths, one empty row, and one whole width.
        X = [[0.5, 1.0], Float64[], [0.1, 0.2]]
        S = [[0.2, 0.1], Float64[], [0.4, 0.3]]
        x1 = [0.1, -0.3, 0.5]
        r = rk_jax_evaluate(src, "kernel", (m, X, S, x1, k, w); grad = true)
        @test r.value ≈ mixture_native(m, X, S, x1, k, w) rtol = 1e-12
        @test r.grad ≈ rk_fd_gradient(u -> mixture_native(u, X, S, x1, k, w), m) rtol = 1e-6 atol = 1e-9
        @test_throws arithmetic_error rk_jax_evaluate(src, "kernel", unequal)
        @test_throws broadcast_error rk_jax_evaluate(src, "kernel", mismatch)
        @test_throws broadcast_error rk_jax_evaluate(singleton, "kernel", (0.7, incompatible...))
        # A singleton in the dotted arm must not trigger the other arm's
        # equality check. Switching arms changes which error is observable.
        pair = ([[1.0], [1.0, 2.0]], [[0.5, 0.25], [0.5, 0.25]])
        args = ([false, true], pair...)
        guarded_native = prepare(jax_two_row_guarded; have = guarded_have, want = :total)
        @test rk_jax_evaluate(guarded, "kernel", args).value ≈ guarded_native(args...)
        @test_throws arithmetic_error rk_jax_evaluate(guarded, "kernel", ([true, true], pair...))
        @test_throws broadcast_error rk_jax_evaluate(guarded, "kernel", ([false, false], incompatible...))
        # A row of length one broadcast against a longer one, at the padded
        # width of one and inside a wider padded row.
        for (A, B) in (([[2.0], [1.5]], [[1.0, 2.0, 3.0], [0.5, 0.25]]),
                       ([[2.0], [1.0, 2.0, 3.0]], [[1.0, 2.0, 3.0], [0.5, 0.25, 0.75]]),
                       ([[2.0], [1.5]], [Float64[], [0.5, 0.25]]))
            r = rk_jax_evaluate(singleton, "kernel", (0.7, A, B); grad = true)
            @test r.value ≈ singleton_native(0.7, A, B) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> singleton_native(only(u), A, B), [0.7])) rtol = 1e-6
        end
    end
end


# The two plates have separate axes. The location row follows the selected
# subject, including repeats, and each of its operands can be a singleton.
@kernel function jax_compact_row_sums(a::Float64, y::Vector{Vector{Float64}}, order::Vector{Int},
                                      base::Vector{Vector{Float64}}, shift::Vector{Vector{Float64}})
    location = plate(order, Ref(base), Ref(shift), Ref(a)) do k, m, u, scale
        scale .* m[k] .+ u[k]
    end
    totals = plate(y, location) do obs, loc
        terms = plate(obs, loc, a) do value, center, offset
            offset - abs2(value - center)
        end
        sum(terms)
    end
    total = sum(totals)
    return total, totals
end

@testset "Prepared row sums visit the broadcast of the selected rows" begin
    have = (:a, :y, :order, :base, :shift)
    src = jax_source(jax_compact_row_sums; have, functions = (total = :total, per_row = :totals),
                     data = have[2:end], plate_layout = :padded)
    @test occursin(" = _rk_padded_row_sums(", string(src))
    native = prepare(jax_compact_row_sums; have, want = :totals)
    base = [[1.2], [3.0, 4.0], Float64[]]
    shift = [[0.3, 0.2], [0.4], Float64[]]
    if rk_jax_available()
        for (order, y) in (([2, 1, 2, 3], [[2.0], [1.0, 2.0], [3.0, 1.0], Float64[]]),
                           ([1, 2], [[1.0]]), ([3], [Float64[]]), (Int[], Vector{Float64}[]))
            args = (0.7, y, order, base, shift)
            actual = rk_jax_evaluate(src, :per_row, args; prepare = :arguments).value
            expected = native(args...)
            @test length(actual) == length(expected) && all(isapprox.(actual, expected))
            joint = rk_jax_evaluate(src, :total, args; grad = :joint, prepare = :arguments)
            @test joint.joint_value ≈ sum(expected)
            # A quadratic has this exact derivative, including when the broadcast is empty.
            @test joint.grad ≈ (sum(native(1.7, args[2:end]...)) -
                                sum(native(-0.3, args[2:end]...))) / 2 atol = 1e-12
        end
        @test_throws ErrorException rk_jax_evaluate(src, :total,
            (0.7, [[1.0, 2.0, 3.0]], [1], base, shift); prepare = :arguments)
    end
end

# A running sum and a store change a row and leave other values after its end.
# A row of one entry is still stretched to its own entry, on either side.
@kernel jax_stretched_running(a::Float64, A::Vector{Vector{Float64}}, B::Vector{Vector{Float64}}) = begin
    lp = plate(A, B, Ref(a)) do r, o, scale
        t = cumsum(scale .* r)
        sum(t .+ o) + sum(abs2, o .- t) + sum(o .* t .* r)
    end
    total = sum(lp)
    return total
end
@kernel jax_stretched_store(a::Float64, A::Vector{Vector{Float64}}, B::Vector{Vector{Float64}}) = begin
    lp = plate(A, B, Ref(a)) do r, o, scale
        let b = copy(r)
            b[1] = scale
            sum(b .* o)
        end
    end
    total = sum(lp)
    return total
end
# A row replaced by one of its own length, and by one of another.
@kernel jax_replaced_row(a::Float64, rows::Vector{Vector{Float64}}, x::Vector{Float64}) = begin
    total = let b = copy(rows)
        b[2] = a .* x
        sum(b[1]) + 10 * sum(b[2]) + 100 * sum(b[3])
    end
    return total
end
# A loop that stores into the copy of a group keeps the lengths of its rows.
@kernel jax_loop_group(a::Float64, groups::Vector{Vector{Vector{Float64}}}) = begin
    lp = plate(groups, Ref(a)) do rows, scale
        let c = collect(rows)
            for k in 1:length(c)
                c[k] = (scale + k) .* c[k]
            end
            sum(c[1]) + 10 * sum(c[end])
        end
    end
    total = sum(lp)
    return total
end

@testset "jax_source: a changed row of one entry is stretched to that entry" begin
    A = [[1.0], [1.0, 2.0, 3.0], [2.0, 4.0], [5.0]]
    B = [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [7.0], [6.0]]
    @test prepare(jax_stretched_store; want = :total)(2.0, A, B) == 12 + 15 + 42 + 12
    for spec in (jax_stretched_running, jax_stretched_store)
        native = prepare(spec; want = :total)
        rk_jax_available() || continue
        r = rk_jax_evaluate(jax_source(spec; want = :total), :kernel, (0.5, A, B); grad = true)
        @test r.value ≈ native(0.5, A, B)
        # At most quadratic in `a`, so this difference is the derivative.
        @test r.grad ≈ (native(1.5, A, B) - native(-0.5, A, B)) / 2
    end
end

@testset "jax_source: a loop over a copied group keeps its rows' lengths" begin
    groups = [[[1.0, 2.0, 3.0], [4.0]], [[5.0, 6.0]]]
    native = prepare(jax_loop_group; want = :total)
    if rk_jax_available()
        src = jax_source(jax_loop_group; want = :total, data = (; groups))
        r = rk_jax_evaluate(src, :kernel, (0.5, groups); grad = true, prepare = true)
        @test r.value ≈ native(0.5, groups)
        @test r.grad ≈ native(1.5, groups) - native(0.5, groups)
    end
end

@testset "jax_source: a store keeps the length of the row it replaces" begin
    rows = [[1.0, 2.0], [3.0, 4.0, 5.0], [6.0]]
    if rk_jax_available()
        src = jax_source(jax_replaced_row; want = :total)
        x = [7.0, 8.0, 9.0]
        r = rk_jax_evaluate(src, :kernel, (2.0, rows, x); grad = true)
        @test r.value ≈ 3 + 10 * 48 + 600
        @test r.grad ≈ 240
        # One entry would have filled the whole row.
        @test_throws "another length" rk_jax_evaluate(src, :kernel, (2.0, rows, [7.0]))
    end
end
