# The sum of an array that the author's own `for` loop fills: `src/loop_sums.jl`
# (`check` and `toy` of `plates.jl`).

module LoopSums
using ReactiveKernels
using ReactiveKernels: _rk_logrising as logrising
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal, negative_binomial, beta_binomial
const V = Vector{Float64}

# A function with a derivative rule of its own: the rule belongs to the array that the
# function's loop fills, so no total may take that array's place. Without a gradient it may.
@kernel of_a_rule(q::V, k::Vector{Int}) = begin
    lp::Float64 = 2 * sum(logrising.(q, k))
end
@kernel of_a_rule_of_data(q::V, y::V, k::Vector{Int}) = begin
    lp::Float64 = q[1] * sum(logrising.(y, k)) + q[2]
end
# A law's density: without a rule, where the gradient flows through the value of each
# entry, and through a function with a rule for each entry.
@kernel of_a_law(q::V, y::V) = begin
    lp::Float64 = 2 * sum(normal(q[1], exp(q[2])).logpdf.(y))
end
@kernel of_counts(q::V, k::Vector{Int}) = begin
    lp::Float64 = sum(negative_binomial(q[1], q[2] / 10).logpdf.(k))
end
@kernel of_shares(q::V, k::Vector{Int}) = begin
    lp::Float64 = sum(beta_binomial(7, q[1], q[2]).logpdf.(k))
end
# The sum of an array that the author's own loop fills, and that is read again.
@kernel own_loop(q::V, y::V) = begin
    cells = begin
        a = zeros(length(y))
        for i in eachindex(y)
            a[i] = y[i] > 0 ? log(y[i]) * q[1] : q[2]^2 * y[i]
        end
        a
    end
    lp::Float64 = sum(cells) + 3 * cells[2]
end
# An entry is written again after the loop, and another loop leaves entries out: what
# the loop has added up is not the sum of the array.
@kernel written_again(q::V, y::V) = begin
    cells = begin
        a = zeros(length(y))
        for i in eachindex(y)
            a[i] = y[i] * q[1]^2
        end
        a[2] = q[2]^2
        a
    end
    lp::Float64 = sum(cells)
end
@kernel some_left_out(q::V, y::V) = begin
    cells = begin
        a = ones(length(y))
        for i in 2:length(y)
            a[i] = y[i] * q[1]^2 + q[2]
        end
        a
    end
    lp::Float64 = sum(cells)
end
# Nothing but the sum reads the array.
@kernel only_the_sum(q::V, y::V) = begin
    cells = begin
        a = zeros(length(y))
        for i in eachindex(y)
            a[i] = y[i] > 0 ? log(y[i]) * q[1] : q[2]^2 * y[i]
        end
        a
    end
    lp::Float64 = sum(cells)
end
# The loop and the sum in one statement.
@kernel in_one_statement(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            x[t] = q[1] * y[t]^2 + q[2]
        end
        sum(x)
    end
end
@kernel summed_twice(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            x[t] = q[1] * y[t]^2 + q[2]
        end
        sum(x) * sum(x)
    end
end
# An array made anew in every pass, filled by a loop in the loop.
@kernel anew_in_each_pass(q::V, y::V, z::V) = begin
    lp::Float64 = begin
        total = 0.0
        for i in eachindex(z)
            x = zeros(length(y))
            for t in eachindex(y)
                x[t] = (q[1] * y[t] - z[i])^2 + q[2]
            end
            total += sum(x) * z[i]
        end
        total
    end
end
# Every pass writes the same entry, so the sum is what the last one wrote.
@kernel always_the_first(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            x[1] = q[1] * y[t]^2 + q[2]
        end
        sum(x)
    end
end
# The array rounds what is written into it, and no gradient flows through that.
@kernel rounded_entries(q::V, y::V) = begin
    lp::Float64 = begin
        w = zeros(Float32, length(y))
        for i in eachindex(y)
            w[i] = y[i]^2
        end
        sum(w) * q[1] + q[2]
    end
end
# Terms that cancel, and a gradient that is divided by their sum.
@kernel log_of_the_sum(q::V, y::V, z::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            x[t] = q[1] * y[t] + q[2]^2 * z[t]
        end
        log(sum(x))
    end
end
# `sum` of nothing but `-0.0` is `-0.0`, and the sign decides between two infinities.
@kernel one_over_the_sum(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            x[t] = q[1] * y[t]
        end
        1 / sum(x)
    end
end
# The same with a dotted call that is written as a loop, with the cells of a plate, which
# the kernel adds up from `0.0` on, and with a function that is handed the cells.
shape(x, w) = w > 0 ? log(w) * x : w * x
one_over(cells) = 1 / sum(cells)
@kernel one_over_a_dotted_sum(q::V, y::V) = begin
    lp::Float64 = 1 / sum(shape.(q[1], y))
end
@kernel one_over_the_entries(q::V, y::V) = begin
    lp::Float64 = 1 / sum(q[1] .* y)
end
@kernel one_over_plain_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        q[1] * yi
    end
    lp::Float64 = 1 / sum(cells)
end
@kernel one_over_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : yi * q[1]
    end
    lp::Float64 = 1 / sum(cells)
end
@kernel one_over_cells_read_again(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : yi * q[1]
    end
    again = isempty(y) ? 0.0 : cells[1]
    lp::Float64 = 1 / sum(cells) + again
end
@kernel one_over_cells_in_a_function(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : yi * q[1]
    end
    lp::Float64 = one_over(cells)
end
# The same for a plate inside the cell of a plate, in a kernel that is called, and where
# another plate reads the cells too, each at its own row.
@kernel one_over_inner_cells(q::V, groups::Vector{V}) = begin
    cells = plate(groups) do group
        inner = plate(group) do y
            y * q[1]
        end
        1 / sum(inner)
    end
    lp::Float64 = sum(cells)
end
@kernel one_over_inner_branches(q::V, groups::Vector{V}) = begin
    cells = plate(groups) do group
        inner = plate(group) do y
            y > 0 ? log(y) * q[1] : y * q[1]
        end
        1 / sum(inner)
    end
    lp::Float64 = sum(cells)
end
@kernel one_over_inner_entries(q::V, groups::Vector{V}) = begin
    cells = plate(groups) do group
        1 / sum(q[1] .* group)
    end
    lp::Float64 = sum(cells)
end
@kernel one_over_its_cells(m::Float64, y::V) = begin
    cells = plate(y) do yi
        m * yi
    end
    total::Float64 = 1 / sum(cells)
end
@kernel one_over_called_cells(q::V, groups::Vector{V}) = begin
    y = groups[1]
    lp::Float64 = one_over_its_cells(q[1], y)
end
@kernel one_over_cells_read_by_row(q::V, groups::Vector{V}) = begin
    y = groups[1]
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : yi * q[1]
    end
    others = plate(cells, y) do c, yi
        c * yi
    end
    lp::Float64 = 1 / sum(cells) + sum(others)
end
# A loop over an array that is a constant of the module.
const WEIGHTS = [0.5, -1.5, 2.0]
@kernel over_a_constant(q::V, y::V) = begin
    lp::Float64 = begin
        a = zeros(3)
        for i in eachindex(WEIGHTS)
            a[i] = WEIGHTS[i] * q[1]^2 * y[i]
        end
        sum(a) + q[2]
    end
end
# How long `mu` is does not depend on the values in `q`; how many passes the other makes does.
@kernel over_a_product(q::V, X::Matrix{Float64}, y::V) = begin
    mu = X * q
    lp = begin
        total = 0.0
        for i in eachindex(mu)
            total += (y[i] - mu[i])^2
        end
        total
    end
end
@kernel as_often_as_a_value(q::V, y::V) = begin
    lp = begin
        total = 0.0
        for i in 1:length(y[y .< q[1]])
            total += y[i] * q[2]
        end
        total
    end
end
end # module

isdefined(@__MODULE__, :difference) || include("differences.jl")
@testset "the sum of an array from a loop" begin
    y, q = toy(7, 0.7), [0.3, -0.2]
    L = LoopSums
    check(L.of_a_rule, [0.3, 1.2, 2.5], [2, 0, 3]; name = "the sum of a function with a rule")
    check(L.of_a_rule_of_data, q, [0.3, 1.2, 2.5], [2, 0, 3]; name = "the sum of a function with a rule, data alone")
    # Against the formula and not with `check`: registered Enzyme refuses this one.
    @testset "the sum of a law's density" begin
        g, z = gradient(L.of_a_law), (y .- q[1]) ./ exp(q[2])
        exact, slopes = 2 * sum(-q[2] - log(2pi) / 2 .- z .^ 2 ./ 2), [2 * sum(z) / exp(q[2]), 2 * sum(z .^ 2 .- 1)]
        theirs = ask_enzyme(ad_value_and_gradient_kernel(L.of_a_law, AutoEnzyme(); active = :q, want = :lp), q, y)
        fixed = prepare_nonallocating(g, q, y)
        runs = Any[prepare(g)(q, y), fixed(q, y)]
        NODE && push!(runs, only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, y)])).value)
        for (value, ours) in runs
            @test isapprox(value, exact; rtol = 1e-12) && size(ours) == size(slopes)
            @test typeof(value) === Float64 && ours isa Vector{Float64}
            theirs === nothing ? (@test close_to(ours, slopes; tolerance = 1e-11)) : like_enzyme((ours,), (last(theirs),), (slopes,))
        end
        bytes_of(fixed, (q, y))
        @test bytes_of(fixed, (q, y)) == 0
    end
    check(L.of_counts, [1.7, 2.5], [2, 0, 3, 7]; name = "the sum of a law of counts, which has a rule")
    check(L.of_shares, [1.7, 2.5], [2, 0, 3, 7]; name = "the sum of a law of shares, which has a rule")
    check(L.own_loop, q, y; name = "the sum of an array from a loop")
    check(L.written_again, q, y; name = "an entry written again after the loop")
    check(L.some_left_out, q, y; name = "a loop that leaves entries out")
    check(L.only_the_sum, q, y; name = "only the sum is read")
    check(L.only_the_sum, q, [0.4]; name = "only the sum is read, one pass")
    for kernel in (:in_one_statement, :summed_twice, :always_the_first, :rounded_entries)
        # JavaScript has no arrays of 32 bits, also not for the kernel itself.
        check(getglobal(L, kernel), q, y; name = "loop and sum in one statement: $kernel", js = NODE && kernel !== :rounded_entries)
    end
    # The gradient in `q[1]` is the sum itself, of entries that were rounded to 32 bits.
    slope = last(prepare(gradient(L.rounded_entries))(q, y))
    @test isapprox(slope[1], sum(Float32.(y .^ 2)); rtol = 4eps(Float32))
    @test slope[1] == Float32(slope[1])
    @test prepare(gradient(L.in_one_statement))(q, Float64[]) == (0.0, [0.0, 0.0])
    check(L.anew_in_each_pass, q, y, [0.5, -1.0, 2.0]; name = "an array made anew in each pass")
    check(L.over_a_constant, q, y; name = "a loop over a constant of the module")
    # What cancels leaves the last digits of the terms, whose absolute values add up to
    # 2e8, in a sum of 0.7. Seen: an error of 3e-10 of the sum, and Enzyme's 1e-9. So both are
    # held against numbers of many digits.
    big = [1e6 * v for v in toy(500, 0.7)]
    large, small = [big; -reverse(big)], [1e-3 * (1 + sin(0.3i)^2) for i in 1:1000]
    r = [0.3, 0.7]
    value, slopes = prepare(gradient(L.log_of_the_sum))(r, large, small)
    theirs = last(ad_value_and_gradient_kernel(L.log_of_the_sum, AutoEnzyme(); active = :q, want = :lp)(r, large, small))
    whole = sum(BigFloat(r[1]) .* large .+ BigFloat(r[2])^2 .* small)
    exact, first_, second = Float64(log(whole)), Float64(sum(BigFloat, large) / whole), Float64(2 * BigFloat(r[2]) * sum(BigFloat, small) / whole)
    allowed = 1000 * eps() * sum(abs, r[1] .* large .+ r[2]^2 .* small) / exp(exact)
    @test 1e-6 < allowed < 1e-4
    @test abs(value - exact) <= allowed && length(slopes) == 2
    like_enzyme((slopes[2:2],), (theirs[2:2],), ([second],); tolerance = allowed, size_of = x -> abs.(x))
    # The first slope is a sum that cancels itself, so what is allowed does not depend on its size.
    like_enzyme((slopes[1:1],), (theirs[1:1],), ([first_],); tolerance = 1000 * eps() * sum(abs, large) / exp(exact), size_of = x -> 1)
    reciprocal = prepare(gradient(L.one_over_the_sum))
    @test first(reciprocal([1.0, 0.0], [-0.0, -0.0])) == 1 / sum([-0.0, -0.0]) == -Inf
    @test first(reciprocal([1.0, 0.0], Float64[])) == 1 / sum(Float64[]) == Inf
    # Whose sum it is decides the sign: the kernel's own, or Julia's. The long array is added
    # up several entries at a time.
    for (spec, sign) in ((L.one_over_a_dotted_sum, -1), (L.one_over_the_entries, -1), (L.one_over_plain_cells, 1),
                         (L.one_over_cells, 1), (L.one_over_cells_read_again, 1), (L.one_over_cells_in_a_function, -1),
                         (L.one_over_inner_cells, 1), (L.one_over_inner_branches, 1), (L.one_over_inner_entries, -1),
                         (L.one_over_called_cells, 1), (L.one_over_cells_read_by_row, 1))
        kernel, slope = prepare(spec), prepare(gradient(spec))
        for n in (0, 1, 2, 100)
            entries = haskey(spec.ports, :groups) ? [fill(-0.0, n)] : fill(-0.0, n)
            @test first(slope([1.0, 0.0], entries)) === kernel([1.0, 0.0], entries) === (n == 0 ? Inf : sign * Inf)
        end
    end
    for (spec, k) in ((L.of_counts, Int[]), (L.of_counts, [3]), (L.of_shares, Int[]), (L.of_shares, [3]))
        @test first(prepare(gradient(spec))([1.7, 2.5], k)) === prepare(spec)([1.7, 2.5], k)
    end
    check(L.over_a_product, q, [sin(0.3i * j) for i in 1:7, j in 1:2], y; name = "a loop over a product")
    @test_throws "whose number of passes depends" gradient(L.as_often_as_a_value)
    @test prepare(gradient(L.only_the_sum))(q, Float64[]) == (0.0, [0.0, 0.0])
    # The array is not made: the only one is the gradient's.
    source = join((string(r.source) for r in plan(gradient(L.only_the_sum)).recipes), "\n")
    @test count("zeros(", source) == 1
    source = join((string(r.source) for r in plan(gradient(L.in_one_statement)).recipes), "\n")
    @test count("zeros(", source) == 1
end
