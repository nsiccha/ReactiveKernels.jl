using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# `vcat` of vectors of vectors (snag jax-source-vcat-d25722ea): Julia joins
# the collections' rows. Under JAX a vector of vectors is a matrix of padded
# rows with the rows' lengths, so the rows of every argument are widened to
# the widest, stacked, and their lengths joined. Single-entry rows beside
# longer ones (`vcat.(a)`, a member returning a number for some records and a
# vector for others), and two ragged collections, were each joined as a
# padded vector of numbers: a shape error in Python, or a refusal at emission.

# Single-entry rows beside longer rows.
@kernel jax_vcat_one_entry_rows(a::Vector{Float64}, b::Vector{Vector{Float64}}) = begin
    rows = vcat(vcat.(a), b)
    total = sum(abs2, sum.(rows)) + sum(sum.(rows))
    return total
end
# Ragged collections, and three of them with the single-entry rows first.
@kernel jax_vcat_ragged_rows(s::Float64, b::Vector{Vector{Float64}}, c::Vector{Vector{Float64}}) = begin
    rows = vcat(b, c)
    total = s * sum(sum.(rows)) + s^2 * sum(length.(rows))
    return total
end
@kernel jax_vcat_three_parts(a::Vector{Float64}, b::Vector{Vector{Float64}}, c::Vector{Vector{Float64}}) = begin
    rows = vcat(vcat.(a), b, c)
    total = sum(abs2, sum.(rows))
    return total
end
# Joined rows in another order, read one by one (a keyed collection's join).
@kernel jax_vcat_rows_gathered(a::Vector{Float64}, b::Vector{Vector{Float64}},
                               c::Vector{Vector{Float64}}, p::Vector{Int}) = begin
    rows = vcat(vcat.(a), b, c)[p]
    total = sum(abs2, sum.(rows)) + sum(length.(rows)) + sum(rows[1]) + 2 * sum(rows[2])
    return total
end
# A plate over the joined rows: each cell is its row at its own length.
@kernel jax_vcat_rows_plate(m::Float64, a::Vector{Float64}, b::Vector{Vector{Float64}}) = begin
    rows = vcat(vcat.(a), b)
    lp = plate(rows, Ref(m)) do r, ms
        -0.5 * sum(abs2, r .- ms) - length(r)
    end
    total = sum(lp)
    return total
end
# Prepared rows in every plate layout: `:chains` packs rows of different
# lengths one after another, and stacks rows of one length.
@kernel jax_vcat_prepared_parts(a::Vector{Float64}, b::Vector{Vector{Float64}},
                                c::Vector{Vector{Float64}}) = begin
    rows = vcat(b, vcat.(a), c)
    lp = plate(rows) do r
        sum(r) * length(r)
    end
    total = sum(abs2, lp) + sum(abs2, sum.(rows)) + sum(length.(rows))
    return total
end
# Integer rows beside float rows: the joined rows have the promoted type.
@kernel jax_vcat_promoted_rows(s::Float64, b::Vector{Vector{Float64}}, k::Vector{Int}) = begin
    rows = vcat(b, vcat.(k))
    total = s * sum(sum.(rows))
    return total
end
# A vector of numbers beside vectors of vectors is Julia's `Vector{Any}`.
@kernel jax_vcat_numbers_and_rows(a::Vector{Float64}, b::Vector{Vector{Float64}}) = begin
    rows = vcat(a, b)
    total = length(rows)
    return total
end
# A function of each row gives one number per row, not a padded vector: the
# sum of the row sums reads every row (also outside `vcat`).
@kernel jax_ragged_row_totals(s::Float64, b::Vector{Vector{Float64}}) = begin
    total = s * sum(sum.(b)) + sum(abs2, maximum.(b))
    return total
end
# A function of each row giving a vector of another length keeps that length.
@traceable jax_vcat_row_tail(r) = r[2:end]
@kernel jax_ragged_row_tails(s::Float64, b::Vector{Vector{Float64}}) = begin
    tails = jax_vcat_row_tail.(b)
    total = s * sum(sum.(tails)) + sum(length.(tails))
    return total
end

@testset "jax_source: vcat of vectors of vectors joins their rows" begin
    # Values the reporter gave: 13.0 and 10.0 of `sum(sum.(rows))`.
    native = prepare(jax_vcat_one_entry_rows; have = (:a, :b), want = :total)
    # Row sums 1, 2, 6 and 4: the reporter's `sum(sum.(rows))` is 13.
    @test native([1.0, 2.0], [[1.0, 2.0, 3.0], [4.0]]) == (1 + 4 + 36 + 16) + 13.0
    src = jax_source(jax_vcat_one_entry_rows; have = (:a, :b), want = :total)
    @test occursin("_rk_vcat_rows((", string(src))
    @test_throws ReactiveKernels.JAXEmissionError jax_source(jax_vcat_numbers_and_rows;
        have = (:a, :b), want = :total)
    if !rk_jax_available()
        @test_skip false
    else
        # Longer rows, single-entry rows only, an empty row, no rows.
        for b in ([[1.0, 2.0, 3.0], [4.0]], [[3.0], [4.0]], [Float64[], [4.0, 0.5]],
                  Vector{Float64}[])
            a = [1.0, 2.0]
            r = rk_jax_evaluate(src, "kernel", (a, b); grad = true)
            @test r.value ≈ native(a, b) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(u -> native(u, b), a) rtol = 1e-6
        end
        native = prepare(jax_vcat_ragged_rows; have = (:s, :b, :c), want = :total)
        src = jax_source(jax_vcat_ragged_rows; have = (:s, :b, :c), want = :total)
        # Narrower rows beside wider ones (widened), and empty rows.
        for (b, c) in (([[3.0], [4.0]], [[1.0, 2.0, 3.0], [0.5]]),
                       ([[1.0, 2.0, 3.0], [0.5]], [[3.0], Float64[]]),
                       ([Float64[]], Vector{Float64}[]))
            r = rk_jax_evaluate(src, "kernel", (0.7, b, c); grad = true)
            @test r.value ≈ native(0.7, b, c) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), b, c), [0.7])) rtol = 1e-6
        end
        # The same join computed while preparing the data, on the host.
        prepared = jax_source(jax_vcat_ragged_rows; have = (:s, :b, :c), want = :total,
                              data = (:b, :c))
        b, c = [[1.0, 2.0, 3.0], [0.5]], [[3.0], Float64[], [2.0, 1.0]]
        @test rk_jax_evaluate(prepared, "kernel", (0.7, b, c); prepare = true).value ≈
              native(0.7, b, c) rtol = 1e-12
        native = prepare(jax_vcat_three_parts; have = (:a, :b, :c), want = :total)
        src = jax_source(jax_vcat_three_parts; have = (:a, :b, :c), want = :total)
        a, b, c = [1.0, -2.0], [[1.0, 2.0, 3.0], [4.0]], [[0.5, 0.25], Float64[]]
        r = rk_jax_evaluate(src, "kernel", (a, b, c); grad = true)
        @test r.value ≈ native(a, b, c) rtol = 1e-12
        @test r.grad ≈ rk_fd_gradient(u -> native(u, b, c), a) rtol = 1e-6
        native = prepare(jax_vcat_rows_gathered; have = (:a, :b, :c, :p), want = :total)
        src = jax_source(jax_vcat_rows_gathered; have = (:a, :b, :c, :p), want = :total)
        for p in ([5, 3, 1, 2, 4, 6], [3, 1], [2, 2, 6])
            r = rk_jax_evaluate(src, "kernel", (a, b, c, p); grad = true)
            @test r.value ≈ native(a, b, c, p) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(u -> native(u, b, c, p), a) rtol = 1e-6
        end
        native = prepare(jax_vcat_rows_plate; have = (:m, :a, :b), want = :total)
        src = jax_source(jax_vcat_rows_plate; have = (:m, :a, :b), want = :total)
        for b in ([[1.0, 2.0, 3.0], [4.0]], [Float64[], [0.5]])
            r = rk_jax_evaluate(src, "kernel", (0.3, a, b); grad = true)
            @test r.value ≈ native(0.3, a, b) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), a, b), [0.3])) rtol = 1e-6
        end
        native = prepare(jax_vcat_prepared_parts; have = (:a, :b, :c), want = :total)
        for layout in (:padded, :groups, :chains)
            src = jax_source(jax_vcat_prepared_parts; have = (:a, :b, :c), want = :total,
                             data = (:b, :c), plate_layout = layout)
            for (b, c) in (([[1.0, 2.0, 3.0], [4.0]], [[0.5], Float64[], [1.0, 2.0]]),
                           ([Float64[], [0.5]], [[2.0]]), ([[1.0, 2.0]], [[3.0, 4.0]]))
                args = ([1.0, -2.0], b, c)
                r = rk_jax_evaluate(src, "kernel", args; prepare = true, grad = true)
                @test r.value ≈ native(args...) rtol = 1e-12
                @test r.grad ≈ rk_fd_gradient(u -> native(u, b, c), args[1]) rtol = 1e-6
            end
        end
        native = prepare(jax_vcat_promoted_rows; have = (:s, :b, :k), want = :total)
        src = jax_source(jax_vcat_promoted_rows; have = (:s, :b, :k), want = :total)
        @test rk_jax_evaluate(src, "kernel", (0.7, [[1.0, 2.0], [0.5]], [3, 4])).value ≈
              native(0.7, [[1.0, 2.0], [0.5]], [3, 4]) rtol = 1e-12
    end
end

@testset "jax_source: a function of each ragged row" begin
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_ragged_row_totals; have = (:s, :b), want = :total)
        src = jax_source(jax_ragged_row_totals; have = (:s, :b), want = :total)
        for b in ([[1.0, 2.0, 3.0], [4.0]], [[3.0], [4.0]], [[1.0], [2.0, 5.0]])
            r = rk_jax_evaluate(src, "kernel", (0.7, b); grad = true)
            @test r.value ≈ native(0.7, b) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), b), [0.7])) rtol = 1e-6
        end
        native = prepare(jax_ragged_row_tails; have = (:s, :b), want = :total)
        src = jax_source(jax_ragged_row_tails; have = (:s, :b), want = :total)
        for b in ([[1.0, 2.0, 3.0], [4.0]], [[3.0, 1.0], [4.0, 2.0, 0.5, 1.5]])
            r = rk_jax_evaluate(src, "kernel", (0.7, b); grad = true)
            @test r.value ≈ native(0.7, b) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), b), [0.7])) rtol = 1e-6
        end
    end
end
