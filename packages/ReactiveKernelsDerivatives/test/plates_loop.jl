# Plates whose cells need a loop: `src/plates_loop.jl`. Each against Enzyme and a
# difference quotient, without allocation, and in JavaScript (`check` of `plates.jl`).

module LoopedPlates
using ReactiveKernels
import ReactiveKernelsCpp   # `cpp_source` is its method since ReactiveKernels 0.2.346
using ReactiveKernels: _input_check, _rk_logrising as logrising
using LogExpFunctions: logaddexp
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal, student_t
const V, M = Vector{Float64}, Matrix{Float64}

# Each cell decides; `log` of a negative number throws on the side not taken.
@kernel lazy(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
    end
    lp::Float64 = sum(cells)
end
# The condition depends on what the gradient is taken in.
@kernel active_condition(q::V, y::V) = begin
    cells = plate(y) do yi
        r = yi - q[1]
        r > 0 ? sqrt(r) * q[2] : r^2
    end
    lp::Float64 = sum(cells)
end
# The cells have cotangents of their own, and none of them is 1.
@kernel weighted(q::V, y::V, w::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
    end
    lp::Float64 = sum(cells .* w)
end
@kernel sum_under_a_function(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(1 + yi) * q[1] : q[2]^2 * yi
    end
    lp::Float64 = exp(sum(cells) / 10) + sum(cells) + cells[1]
end
# Entries of matrices, by an index of the cell's own, by two, and of an active one.
@kernel matrix_reads(q::M, X::M, row::Vector{Int}, column::Vector{Int}) = begin
    cells = plate(row, column) do i, j
        X[i, 2] * q[j, 1] + X[i, j] * q[i, j]^2 + q[2, j]
    end
    lp::Float64 = sum(cells)
end
# A plate in a plate. Its sum stands under `log`, so what goes back into the inner
# cells is known only when they are all done.
@kernel mixture(q::V, y::V) = begin
    cells = plate(y) do yi
        parts = plate(q) do m
            exp(-(yi - m)^2 / 2)
        end
        log(sum(parts))
    end
    lp::Float64 = sum(cells)
end
# The loop over `q` keeps each `exp` for the way back.
@kernel exponentials(q::V, y::V) = begin
    cells = plate(y) do yi
        parts = plate(q) do m
            exp(m * yi)
        end
        sum(parts)
    end
    lp::Float64 = sum(cells)
end
@kernel exponential_of_numbers(a::Float64, b::Float64) = begin
    lp::Float64 = exp(a) * b
end
# `logaddexp` of two numbers has steps of its own for its two shares.
@kernel joined(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? logaddexp(q[1] * yi, q[2] * yi) : q[1] * yi^2
    end
    lp::Float64 = sum(cells)
end
# A function with a derivative rule of its own, on one side of a branch: the rule belongs
# to the cell's own number, which the loop adds up.
@kernel rule_on_one_side(q::V, y::V, k::Vector{Int}) = begin
    cells = plate(y, k) do yi, ki
        yi > 0 ? logrising(q[1]^2 + yi, ki) : q[2] * yi
    end
    lp::Float64 = sum(cells)
end
# Groups of different lengths, one of them empty, with an effect for each group.
@kernel ragged(q::V, groups::Vector{V}) = begin
    cells = plate(groups, 1:length(groups)) do group, g
        inner = plate(group) do y
            -(y - q[g])^2 / 2
        end
        sum(inner) - length(group) * q[1]
    end
    lp::Float64 = sum(cells)
end
@kernel grouped_reads(q::V, members::Vector{Vector{Int}}, y::V) = begin
    cells = plate(members) do rows
        inner = plate(rows) do i
            y[i] * q[1 + i % 2]
        end
        sum(inner)^2
    end
    lp::Float64 = sum(cells)
end
# Work that all cells share and that may throw.
@kernel shared(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * log(q[1]) : yi / q[2]
    end
    lp::Float64 = sum(cells) + log(q[1] + 2)
end
# Cells that are the cells of another plate, as an array.
@kernel cells_of_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        plate(q) do m
            yi > 0 ? m : m * yi
        end
    end
    lp::Float64 = sum(first(cells))
end
# The cells are read twice, and once by a later step: the running total of the loop
# cannot stand for the array.
@kernel read_twice(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
    end
    lp::Float64 = sum(cells) + sum(abs2, cells)
end
@kernel read_by_a_step(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
    end
    scaled = exp.(cells ./ 10) .* y
    lp::Float64 = sum(cells) + sum(scaled)
end
# Only a sum over all cells is the loop's: not that of a function of them.
@kernel sum_of_squares(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
    end
    lp::Float64 = sum(abs2, cells)
end
# What the cells of a group share throws for a negative `q[1]`, and `q[3]` may not be
# there. Neither runs for a group without cells.
@kernel shared_in_a_group(q::V, groups::Vector{V}) = begin
    cells = plate(groups) do group
        inner = plate(group) do y
            y * log(q[1]) + q[3]^2
        end
        sum(inner)
    end
    lp::Float64 = sum(cells) + q[2]
end
# For a group without cells this is `log(0)`, and its infinite slope meets no cell.
@kernel log_of_a_group(q::V, groups::Vector{V}) = begin
    cells = plate(groups) do group
        inner = plate(group) do y
            exp(-(y - q[1])^2 / 2) * q[2]^2
        end
        log(sum(inner))
    end
    lp::Float64 = sum(cells)
end
# Whole numbers of few bits: `n * n` in their own type would overflow.
@kernel counts(q::V, groups::Vector{Vector{UInt8}}, w::Vector{Int32}) = begin
    cells = plate(groups, w) do group, wi
        inner = plate(group) do n
            n > 3 ? n * q[1]^2 : wi * q[2] * n
        end
        sum(inner) * wi
    end
    lp::Float64 = sum(cells)
end
# Plates three deep: the innermost reads the entries of `q`, the middle one adds up,
# and the total goes on in the same statement.
@kernel under_log(q::V, y::V, z::V) = begin
    cells = plate(y) do yi
        parts = plate(z) do zi
            inner = plate(q) do m
                exp(-(yi - m * zi)^2 / 2)
            end
            sum(inner)
        end
        log(sum(parts))
    end
    lp::Float64 = sum(cells)
end
@kernel times_a_number(q::V, y::V, z::V) = begin
    cells = plate(y) do yi
        parts = plate(z) do zi
            inner = plate(q) do m
                (yi - m * zi)^2
            end
            sum(inner)
        end
        3 * sum(parts) * yi
    end
    lp::Float64 = sum(cells)
end
@kernel by_index(q::V, y::V, z::V) = begin
    cells = plate(y) do yi
        parts = plate(z) do zi
            inner = plate(eachindex(q)) do j
                q[j]^2 * zi + q[j] * yi
            end
            sum(inner)
        end
        sum(parts)^2 * yi
    end
    lp::Float64 = sum(cells)
end
# The array that carries the gradient comes second, and first: its size does not
# depend on the values in `q`.
@kernel regression(q::V, X::M, y::V) = begin
    mu = X * q
    cells = plate(y, mu) do yi, mi
        yi > 0 ? log(yi) * mi : mi^2 * yi
    end
    lp::Float64 = sum(cells)
end
@kernel regression_first(q::V, X::M, y::V) = begin
    mu = 2 * (X * q)
    cells = plate(mu, y) do mi, yi
        yi > 0 ? log(yi) * mi : mi^2 * yi
    end
    lp::Float64 = sum(cells)
end
# A loop of the author, a `scan` and a function with a loop, each beside an `if` that the
# cell decides, for which the cells become a loop.
@kernel loop_beside_an_if(q::V, y::V) = begin
    cells = plate(y) do yi
        a = yi > 0 ? log(yi) * q[1] : q[2] * yi
        s = begin
            s = 0.0
            for t in 1:3
                s += a * t
            end
            s
        end
        s
    end
    lp::Float64 = sum(cells)
end
@kernel scan_beside_an_if(q::V, y::V, z::V) = begin
    cells = plate(y) do yi
        a = yi > 0 ? log(yi) * q[1] : q[2] * yi
        path = scan(z; init = 0.0) do carry, x
            c = carry * a + x
            (c, c)
        end
        sum(path)
    end
    lp::Float64 = sum(cells)
end
ReactiveKernels.@traceable function repeatedly(x)
    s = 0.0
    for t in 1:3
        s += x * t
    end
    s
end
@kernel called_loop_beside_an_if(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * repeatedly(q[1]) : q[2] * yi
    end
    lp::Float64 = sum(cells)
end
# A loop runs over the entries of vectors only.
@kernel matrix_of_cells(q::V, y::M) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
    end
    lp::Float64 = sum(cells)
end
# A plate that no gradient flows through, in a cell that takes the loop: it stays whole.
@kernel plate_without_gradient(q::V, y::V, z::V) = begin
    cells = plate(y) do yi
        weights = plate(z) do zi
            zi > yi ? sqrt(zi - yi) : zi^2
        end
        w = sum(weights)
        yi > 0 ? log(yi) * q[1] * w : q[2] * yi + w
    end
    lp::Float64 = sum(cells)
end
# The same with a loop of the author in its cells, which no loop here takes: called whole.
@kernel any_plate_without_gradient(q::V, y::V, z::V) = begin
    cells = plate(y) do yi
        weights = plate(z) do zi
            s = begin
                s = 0.0
                for t in 1:2
                    s += zi * yi^t
                end
                s
            end
            s
        end
        w = sum(weights)
        yi > 0 ? log(yi) * q[1] * w : q[2] * yi + w
    end
    lp::Float64 = sum(cells)
end
# The core adds the cells up from `0.0` on, also where another step reads them again.
# The gradient's total does the same.
@kernel sum_alone(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2] * yi
    end
    total::Float64 = sum(cells)
    lp::Float64 = 1 / total
end
@kernel sum_and_a_cell(q::V, y::V) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2] * yi
    end
    lp::Float64 = 1 / sum(cells) + cells[1]
end
# Dotted calls in which each entry decides, so that the elementwise steps are refused:
# beside a tuple and a `Ref`, which Julia takes apart in its own way, and beside an
# array that is a constant of the module.
log_or_square(x, w) = x > 0 ? log(x) * w : x^2 * w
times_length(x, w) = x > 0 ? log(x) * length(w) : x^2
const CONSTANT = [0.5, -1.5]
@kernel dotted_beside_a_tuple(q::V, y::V) = begin
    lp::Float64 = sum(log_or_square.(q, (y[1], y[2])))
end
@kernel dotted_beside_a_reference(q::V, y::V) = begin
    lp::Float64 = sum(times_length.(q, Ref(y)))
end
@kernel dotted_beside_a_constant(q::V, y::V) = begin
    lp::Float64 = sum(log_or_square.(q, CONSTANT)) * y[1]
end
# The normal law of the package. Beyond log scales of 709 each cell asks whether it
# stands exactly at the location.
@kernel one_scale(q::V, y::V) = begin
    mu, sigma = q[1], exp(q[2])
    cells = plate(y) do yi
        normal(mu, sigma).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
@kernel scale_per_row(q::V, y::V, g::Vector{Int}) = begin
    mu = q[1]
    sigma = exp.(q[2:3])
    cells = plate(y, g) do yi, gi
        normal(mu, sigma[gi]).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
@kernel one_log_scale(q::V, y::V) = begin
    mu, tau = q[1], q[2]
    cells = plate(y) do yi
        normal(; location = mu, log_scale = tau).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
@kernel log_scale_per_row(q::V, y::V, tau::V) = begin
    mu, shift = q[1], q[2]
    cells = plate(y, tau) do yi, ti
        normal(; location = mu, log_scale = ti + shift).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
# The law checks its standardized value in the cell: always a `Float64`.
@kernel checked_law(q::V, y::V) = begin
    weights = plate(q) do qi
        student_t(3.0, 0.0, 1.0).logpdf(qi)
    end
    mu, sigma = q[1], exp(q[2])
    cells = plate(y) do yi
        student_t(4.0, mu, sigma).logpdf(yi)
    end
    lp::Float64 = sum(weights) + sum(cells)
end
# Checks that ask for the number itself: of data, of what a gradient flows through, and of
# what all cells share.
positive(x) = x > 0 || throw(DomainError(x, "not positive"))
@kernel checked_data(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            _input_check(positive, yi)
            log(yi) * q[1] + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
@kernel checked_product(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            t = yi * q[1]
            _input_check(positive, t)
            log(t) + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
@kernel checked_once(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            _input_check(positive, q[1])
            yi * q[1] + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
# Calls that nobody reads. The first needs the row's own entry, which is there. The second
# needs that of another array at the same position, which may be too short. `@plate for`
# makes that array one of the plate's own, and asks for one length before the first row.
@kernel unread_own_entry(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            abs(yi)
            yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
@kernel unread_entry_of_another(q::V, y::V, w::V) = begin
    cells = plate(eachindex(y), y) do i, yi
        begin
            t = w[i]
            abs(t)
            yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
@kernel unread_entry_by_index(q::V, y::V, w::V) = begin
    @plate for i in eachindex(y)
        cells[i] = begin
            t = w[i]
            abs(t)
            y[i] > 0 ? log(y[i]) * q[1] : q[2]^2 * y[i]
        end
    end
    lp::Float64 = sum(cells)
end
# Every array of the loop has an entry for each row, and one check in front of it says so.
@kernel own_entries(q::V, y::V) = begin
    cells = plate(q, y) do qi, yi
        yi > 0 ? log(yi) * qi : qi^2 * yi
    end
    lp::Float64 = sum(cells)
end
@kernel three_arrays(q::V, y::V, s::V) = begin
    m::V = q .* 2.0
    cells = plate(m, y, s) do mi, yi, si
        si > 0 ? -((yi - mi) / si)^2 / 2 - log(si) : 0.0
    end
    lp::Float64 = sum(cells)
end
# The side depends on what the gradient is taken in, and the sum stands under a function.
@kernel by_the_parameter(q::V, y::V) = begin
    cells = plate(q, y) do qi, yi
        qi > 0.5 ? qi^3 * yi : qi^2 * yi^2
    end
    lp::Float64 = sum(cells)
end
@kernel function_of_the_sum(q::V, y::V) = begin
    cells = plate(q, y) do qi, yi
        yi > 0 ? log(yi) * qi : qi^2 * yi
    end
    lp::Float64 = log1p(sum(cells)^2)
end
# All rows take the same side, and a side has a branch of its own.
@kernel shared_side(q::V, y::V, s::Float64) = begin
    cells = plate(q, y) do qi, yi
        if s > 0
            qi^2 * yi * s
        else
            yi > 0 ? log(yi) * qi : s * qi^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
# In these a row has a check of its own: a slope or an entry at a position that is looked up, also of an
# array that has a slope at the row's position, an entry of an array beside the rows, and one of a matrix.
@kernel looked_up(q::V, y::V, g::Vector{Int}) = begin
    cells = plate(y, g) do yi, gi
        yi > 0 ? log(yi) * q[gi] : q[gi]^2 * yi
    end
    lp::Float64 = sum(cells)
end
@kernel both_ways(q::V, y::V, g::Vector{Int}) = begin
    cells = plate(q, y, g) do qi, yi, gi
        yi > 0 ? log(yi) * qi : q[gi]^2 * yi
    end
    lp::Float64 = sum(cells)
end
@kernel beside_the_rows(q::V, y::V, w::V) = begin
    cells = plate(eachindex(y), y) do i, yi
        yi > 0 ? w[i] * q[1] * yi : q[2]^2 * yi
    end
    lp::Float64 = sum(cells)
end
@kernel of_a_matrix(q::V, y::V, X::M) = begin
    cells = plate(eachindex(y), y) do i, yi
        yi > 0 ? X[i, 1] * q[1] * yi : q[2]^2 * X[i, 2]
    end
    lp::Float64 = sum(cells)
end
# These throw where the kernel does.
@kernel unread_check(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            positive(yi)
            yi * q[1] + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
@kernel unread_check_of_a_product(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            positive(yi * q[1])
            yi * q[1] + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
@kernel unread_root(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            sqrt(yi)
            yi * q[1] + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
root_and_double(x) = (sqrt(x), 2x)
@kernel unread_tuple(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            root_and_double(yi)
            yi * q[1] + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
@kernel unread_shared_check(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            positive(q[1])
            yi * q[1] + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
# One that cannot fail.
@kernel unread_and_safe(q::V, y::V) = begin
    cells = plate(y) do yi
        begin
            isfinite(yi)
            yi * q[1] + q[2]^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
# All cells take one side of the outer branch, and in the other each decides.
@kernel sides(q::V, y::V) = begin
    s = q[2]
    cells = plate(y) do yi
        if s > 0
            yi * q[1] * s
        else
            yi > 0 ? log(yi) * q[1] : s^2 * yi
        end
    end
    lp::Float64 = sum(cells)
end
# The mean of each row is an array that one plate alone reads, and the law in its cells has a branch.
@kernel mean_of_three(q::V, y::V, a::V, b::V) = begin
    s::Float64 = exp(q[5])
    both = plate(a, b) do x, z
        x * z
    end
    mean = plate(a, b, both, q[1], q[2], q[3], q[4]) do x, z, xz, b1, b2, b3, b4
        b1 + b2 * x + b3 * z + b4 * xz
    end
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
@kernel mean_in_front(q::V, y::V, a::V, b::V) = begin
    s::Float64 = exp(q[5])
    mean = q[1] .+ q[2] .* a .- q[3] .* b ./ q[4]
    cells = plate(mean, y, s) do m, yi, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
@kernel mean_in_parts(q::V, y::V, a::V, b::V) = begin
    s::Float64 = exp(q[5])
    first_part = q[2] .* a
    second_part = -(q[3] .* b)
    mean = q[1] .+ first_part .+ second_part
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells) + q[4]
end
# Whole numbers, 32 bits, and a column that Julia stretches: `one` has a single entry.
@kernel mean_of_other_data(q::V, y::V, k::Vector{Int}, w::Vector{Float32}, a::V, one::V) = begin
    s::Float64 = exp(q[5])
    column = a .* one
    mean = q[1] .+ q[2] .* k .+ q[3] .* w .+ q[4] .* column
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
# As many columns as one pass takes, and one more.
@kernel mean_of_four(q::V, y::V, x1::V, x2::V, x3::V, x4::V) = begin
    s::Float64 = exp(q[5])
    mean = q[1] .+ q[2] .* x1 .+ q[3] .* x2 .- q[4] .* x3 .+ q[2] .* x4
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
# A scale of each row is made in the loop as a mean is.
@kernel mean_and_scale(q::V, y::V, x::V, z::V) = begin
    s::Float64 = exp(q[5])
    mean = q[1] .+ q[2] .* x
    scale = s .* z
    cells = plate(y, mean, scale) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells) + q[3] * q[4]
end
# In each of these the mean stays an array.
@kernel mean_of_five(q::V, y::V, x1::V, x2::V, x3::V, x4::V, x5::V) = begin
    s::Float64 = exp(q[5])
    mean = q[1] .+ q[2] .* x1 .+ q[3] .* x2 .- q[4] .* x3 .+ q[2] .* x4 .- q[3] .* x5
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
# A row calls a function, here and for its `log` in `mean_and_scale`: the mean stays an array.
@kernel mean_beside_a_call(q::V, y::V, a::V, b::V) = begin
    s::Float64 = exp(q[5])
    mean = q[1] .+ q[2] .* a .- q[3] .* b
    cells = plate(y, mean, s) do yi, m, sd
        yi > 0 ? -log1p(((yi - m) / sd)^2) : -((yi - m) / sd)^2 / 2
    end
    lp::Float64 = sum(cells) + q[4]
end
# Beside a tuple, which becomes an array in front of the loop: with a law of arithmetic alone, and with one that calls a function.
@kernel mean_beside_a_tuple(q::V, y::V, a::V, w::NTuple{7,Float64}) = begin
    s::Float64 = exp(q[3])
    mean = q[1] .+ q[2] .* a
    cells = plate(y, mean, w, s) do yi, m, wi, sd
        wi * normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
@kernel mean_beside_a_tuple_and_a_call(q::V, y::V, a::V, w::NTuple{7,Float64}) = begin
    s::Float64 = exp(q[3])
    mean = q[1] .+ q[2] .* a
    cells = plate(y, mean, w, s) do yi, m, wi, sd
        yi > 0 ? -wi * log1p(((yi - m) / sd)^2) : -((yi - m) / sd)^2 / 2
    end
    lp::Float64 = sum(cells)
end
@kernel mean_read_twice(q::V, y::V, a::V, b::V) = begin
    s::Float64 = exp(q[5])
    mean = q[1] .+ q[2] .* a .+ q[3] .* b
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells) + sum(abs2, mean) * q[4]
end
@kernel part_read_twice(q::V, y::V, a::V, b::V) = begin
    s::Float64 = exp(q[5])
    part = q[2] .* a
    mean = q[1] .+ part .+ q[3] .* b
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells) + sum(abs2, part) * q[4]
end
@kernel mean_by_group(q::V, y::V, g::Vector{Int}, a::V) = begin
    s::Float64 = exp(q[5])
    mean = q[g] .+ q[4] .* a
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
@kernel mean_with_exp(q::V, y::V, a::V, b::V) = begin
    s::Float64 = exp(q[5])
    mean = q[1] .+ exp.(q[2] .* a) .+ q[3] .* b .* q[4]
    cells = plate(y, mean, s) do yi, m, sd
        normal(m, sd).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
module Single
using ReactiveKernels
@kernel sides(q::Vector{Float32}, y::Vector{Float32}) = begin
    s = q[2]
    cells = plate(y) do yi
        if s > 0
            yi * q[1] * s
        else
            yi > 0 ? log(yi) * q[1] : s^2 * yi
        end
    end
    lp::Float32 = sum(cells)
end
@kernel lazy(q::Vector{Float32}, y::Vector{Float32}) = begin
    cells = plate(y) do yi
        yi > 0 ? log(yi) * q[1] : q[2]^2 * yi
    end
    lp::Float32 = sum(cells)
end
@kernel mixture(q::Vector{Float32}, y::Vector{Float32}) = begin
    cells = plate(y) do yi
        parts = plate(q) do m
            exp(-(yi - m)^2 / 2)
        end
        log(sum(parts))
    end
    lp::Float32 = sum(cells)
end
@kernel mean_of_two(q::Vector{Float32}, y::Vector{Float32}, a::Vector{Float32}, b::Vector{Float32}) = begin
    s::Float32 = exp(q[5])
    mean = q[1] .+ q[2] .* a .+ q[3] .* b .* q[4]
    cells = plate(y, mean, s) do yi, m, sd
        sd > 1 ? -((yi - m) / sd)^2 / 2 - log(sd) : -(yi - m)^2 * sd
    end
    lp::Float32 = sum(cells)
end
@kernel exponentials(q::Vector{Float32}, y::Vector{Float32}) = begin
    cells = plate(y) do yi
        parts = plate(q) do m
            exp(m * yi)
        end
        sum(parts)
    end
    lp::Float32 = sum(cells)
end
end
end # module

@testset "plates that need a loop" begin
    y, q = toy(7, 0.7), [0.3, -0.2]
    @assert any(>(0), y) && any(<(0), y)
    L = LoopedPlates
    check(L.rule_on_one_side, q, y, [2, 0, 3, 1, 4, 2, 5]; name = "a function with a rule on one side of a branch")
    check(L.joined, q, y; name = "`logaddexp` on one side of a branch")
    # Equal arguments, where each share is a half and Enzyme's slope is wrong.
    value, slopes = prepare(gradient(L.joined))([0.3, 0.3], y)
    above, below = filter(>(0), y), filter(<=(0), y)
    @test value ≈ 0.3 * sum(above) + length(above) * log(2) + 0.3 * sum(abs2, below)
    @test slopes ≈ [sum(above) / 2 + sum(abs2, below), sum(above) / 2]
    check(L.lazy, q, y; name = "a branch that each cell decides")
    check(L.active_condition, q, y; name = "a branch on an active value")
    check(L.weighted, q, y, toy(7, 0.1); name = "a branch in weighted cells")
    check(L.sum_under_a_function, q, y; name = "the sum read twice, and one cell")
    X = [sin(0.3i * j) for i in 1:3, j in 1:3]
    check(L.matrix_reads, reshape(toy(9, 0.4), 3, 3), X, [1, 3, 3, 2], [2, 1, 1, 3]; name = "entries of matrices")
    check(L.mixture, toy(3, 0.4), y; name = "a plate in a plate, under `log`")
    check(L.exponentials, toy(3, 0.4), y; name = "a plate in a plate, `exp` of a product")
    check(L.ragged, toy(3, 0.4), [[0.2, 0.7], Float64[], [-1.2]]; name = "rows of different lengths")
    check(L.grouped_reads, q, [[1, 3], [2], Int[], [3, 3, 7]], y; name = "groups of rows",
        # The way back keeps the index `1 + i % 2` of every row, and JavaScript has no `zeros(Int, n)`.
        js = false)
    check(L.shared, [0.3, 0.4], y; name = "shared work beside a branch")
    check(L.read_twice, q, y; name = "the cells read twice")
    check(L.read_by_a_step, q, y; name = "the cells read by a later step")
    check(L.sum_of_squares, q, y; name = "the sum of a function of the cells")
    groups = [[0.2, 0.7], Float64[], [-1.2]]
    check(L.shared_in_a_group, [0.4, -0.2, 0.5], groups; name = "shared work in a group")
    check(L.log_of_a_group, [0.3, -0.2], [[0.2, 0.7], [0.1], [-1.2]]; name = "`log` of the sum of a group")
    check(L.checked_law, q, y; name = "a check that always passes")
    # It leaves nothing behind, where one that can fail stays in the loop.
    written(kernel) = join((string(r.source) for r in plan(gradient(kernel)).recipes), "\n")
    @test !occursin("_input_check", written(L.checked_law)) && occursin("_input_check", written(L.checked_data))
    check(L.unread_own_entry, q, y; name = "a call that nobody reads and that needs the row's entry")
    @test !occursin("abs", written(L.unread_own_entry)) && !occursin("check", written(L.unread_own_entry))
    for (kernel, stays, E) in ((L.unread_entry_of_another, true, BoundsError), (L.unread_entry_by_index, false, DimensionMismatch))
        check(kernel, q, y, reverse(y); name = "a call that nobody reads and that needs an entry of another array", js = false)
        @test occursin("abs", written(kernel)) == stays
        native, short = prepare(kernel; want = :lp), y[1:end-1]
        expected = try native(q, y, short) catch e; e end
        @test expected isa E
        for want in ((:lp, :q_bar), :q_bar)
            @test_throws expected prepare(gradient(kernel); want)(q, y, short)
        end
    end
    check(L.unread_and_safe, q, y; name = "a call that nobody reads and that cannot fail")
    @test !occursin("for ", written(L.unread_and_safe)) && !occursin("isfinite", written(L.unread_and_safe))
    for (name, wrong) in ((:checked_data, y), (:checked_product, y), (:checked_once, nothing), (:unread_check, y),
            (:unread_check_of_a_product, y), (:unread_root, y), (:unread_tuple, y), (:unread_shared_check, nothing))
        kernel, good = getglobal(L, name), abs.(y)
        check(kernel, q, good; name = "a check that can fail: $name", js = false)
        g, native = prepare(gradient(kernel)), prepare(kernel; want = :lp)
        # The error of the kernel itself, whichever input is wrong.
        args = wrong === nothing ? (-q, good) : (q, wrong)
        expected = try native(args...) catch e; e end
        @test expected isa DomainError
        @test_throws expected g(args...)
        # Without a cell nothing is checked.
        @test native(args[1], Float64[]) == 0 && g(args[1], Float64[]) == (0.0, [0.0, 0.0])
    end
    check(L.counts, q, [UInt8[200, 2, 255], UInt8[], UInt8[3]], Int32[3, 70_000, -2]; name = "whole numbers of few bits", js = false)
    check(L.lazy, q, [0.4]; name = "a branch, one cell")
    check(L.Single.lazy, Float32.(q), Float32.(y); name = "a branch, Float32", tolerance = 1.0f-5, js = false, steps = 1e-2)

    for kernel in (:under_log, :times_a_number, :by_index)
        check(getglobal(L, kernel), [0.3, -0.2, 0.5], [0.5, -1.0], [0.4, 1.3, -0.6]; name = "plates three deep: $kernel")
    end
    for kernel in (:loop_beside_an_if, :scan_beside_an_if, :called_loop_beside_an_if)
        @test_throws "a loop in the cell of a plate" gradient(getglobal(L, kernel))
    end
    @test_throws "a plate over a Matrix{Float64}" gradient(L.matrix_of_cells)
    check(L.plate_without_gradient, q, y, [0.4, 1.3, -0.6]; name = "a plate without a gradient in a cell")
    let data = (y, [0.4, 1.3, -0.6])
        value, slopes = prepare(gradient(L.any_plate_without_gradient))(q, data...)
        reference, expected = ad_value_and_gradient_kernel(L.any_plate_without_gradient, AutoEnzyme(); active = :q, want = :lp)(q, data...)
        @test value ≈ reference && slopes ≈ expected
    end
    # The inner plate makes no array. What is left is the gradient's own array, which the
    # core does not use again where a cell calls a function it cannot read.
    @test bytes_of_many(L.any_plate_without_gradient, q, toy(7, 0.7), toy(3, 0.1)) ==
        bytes_of_many(L.any_plate_without_gradient, q, toy(1000, 0.7), toy(1000, 0.1))
    # Cells that are all `-0.0`: the sign of the total decides between two infinities.
    zeros_below = ([1.0, 0.0], [-1.0, -2.0])
    native(kernel) = prepare(kernel; have = (:q, :y), want = :lp)(zeros_below...)
    ours(kernel) = first(prepare(gradient(kernel))(zeros_below...))
    @test ours(L.sum_alone) === native(L.sum_alone) === Inf
    @test ours(L.sum_and_a_cell) === native(L.sum_and_a_cell) === Inf
    for kernel in (:dotted_beside_a_tuple, :dotted_beside_a_reference)
        @test_throws "neither a number nor an array" gradient(getglobal(L, kernel))
    end
    # The one loop that could take the branch does not read a constant of the module.
    @test_throws "where `log` can throw" gradient(L.dotted_beside_a_constant)
    rows = [sin(0.3i * j) for i in 1:7, j in 1:2]
    check(L.regression, q, rows, y; name = "a second array with a gradient")
    check(L.regression_first, q, rows, y; name = "a first array with a gradient")
    @test_throws DimensionMismatch prepare(gradient(L.regression))(q, rows, y[1:6])
    many = toy(1000, 0.7)
    for kernel in (:lazy, :active_condition, :shared, :read_twice, :one_scale, :one_log_scale, :mixture)
        @test bytes_of_many(getglobal(L, kernel), q, many) == 0
    end
    @test bytes_of_many(L.weighted, q, many, many) == 0
    @test bytes_of_many(L.scale_per_row, [0.3, -0.4, 0.2], many, [1 + i % 2 for i in 1:1000]) == 0
    check(L.sides, [0.3, 0.2], y; name = "a branch that all cells share")
    check(L.sides, [0.3, -0.2], y; name = "a branch that all cells share, the other side")
    check(L.Single.sides, [0.3f0, 0.2f0], Float32.(y); name = "a branch that all cells share, Float32", tolerance = 1.0f-5, js = false, steps = 1e-2)
    check(L.one_scale, q, y; name = "the normal law, one scale")
    check(L.one_log_scale, q, y; name = "the normal law, one log scale")
    check(L.scale_per_row, [0.3, -0.4, 0.2], y, [1, 2, 2, 1, 1, 2, 1]; name = "the normal law, a scale for each row")
    check(L.log_scale_per_row, q, y, toy(7, 0.1); name = "the normal law, a log scale for each row")

    call(kernel, args...; kw...) = prepare(gradient(kernel; kw...))(args...)
    # `z` is 0 in every cell there, and the third stands at the location: the side that
    # it does not take has the slope `NaN`.
    at_location = [0.5, -1.0, 0.3, 2.0]
    for args in (([0.3, 1500.0], at_location), ([0.3, 0.0], at_location, fill(1500.0, 4)))
        value, slopes = call(length(args) == 2 ? L.one_log_scale : L.log_scale_per_row, args...)
        @test isapprox(value, 4 * (-1500 - log(2pi) / 2); rtol = 1e-14) && slopes == [0.0, -4.0]
    end
    @test call(L.one_log_scale, q, Float64[]) == (0.0, [0.0, 0.0])
    none = Float64[]
    @test call(L.lazy, q, none) == (0.0, [0.0, 0.0])
    @test call(L.mixture, q, none) == (0.0, [0.0, 0.0])
    @test call(L.ragged, q, Vector{Float64}[]) == (0.0, [0.0, 0.0])
    # `log(-1)` and a division by zero in the shared work do not run without a cell.
    @test call(L.shared, [-1.0, 0.0], none) == (0.0, [1.0, 0.0])
    # In no group is there a cell: neither `log(-1)` nor `q[3]` is reached.
    @test call(L.shared_in_a_group, [-1.0, 0.5], [none, none]) == (0.5, [0.0, 1.0])
    # One group without cells: the value is `-Inf`, and the slopes are those of the others.
    value, slopes = call(L.log_of_a_group, [0.3, -0.2], [[0.2, 0.7], none])
    @test value == -Inf && slopes ≈ last(call(L.log_of_a_group, [0.3, -0.2], [[0.2, 0.7]]))
    # `NaN` takes the second side and stays.
    value, slopes = call(L.lazy, q, [0.5, NaN])
    @test isnan(value) && slopes[1] == log(0.5) && isnan(slopes[2])
    @test_throws DimensionMismatch call(L.matrix_reads, X, X, [1, 2], [1])
    @test_throws BoundsError call(L.matrix_reads, X, X, [4], [1])
    @test_throws "a plate whose cells give a Vector{Float64}" gradient(L.cells_of_cells)
    # One loop for each side of a branch that all cells share. A loop that only adds up may do so in
    # any order, and needs no check in front for that; one that writes at a fixed entry goes row by row.
    printed(kernel) = join((string(r.source) for r in plan(gradient(kernel)).recipes), "\n")
    @test count("for ", printed(L.one_log_scale)) == 2 == count("simdloop", printed(L.one_log_scale)) && !occursin("passes_of(", printed(L.one_log_scale))
    @test count("for ", printed(L.lazy)) == 1 && !occursin("simdloop", printed(L.lazy))
    # One array for the gradient, however many groups there are, and none for the cells.
    source = join((string(r.source) for r in plan(gradient(L.ragged)).recipes), "\n")
    @test count("zeros(", source) == 1
end
# A loop that computes its entry of the mean writes no slope for each row: the gradient flows into numbers alone.
const MEAN_IN_THE_LOOP = (mean_of_three = n -> (toy(n, 0.4), toy(n, 0.1)), mean_in_front = n -> (toy(n, 0.4), toy(n, 0.1)), mean_in_parts = n -> (toy(n, 0.4), toy(n, 0.1)),
    mean_of_other_data = n -> ([i % 7 for i in 1:n], Float32.(toy(n, 0.1)), toy(n, 0.4), [2.0]), mean_of_four = n -> ntuple(j -> toy(n, 0.1j), 4))
const MEAN_AS_AN_ARRAY = (mean_beside_a_call = MEAN_IN_THE_LOOP.mean_of_three, mean_read_twice = MEAN_IN_THE_LOOP.mean_of_three,
    part_read_twice = MEAN_IN_THE_LOOP.mean_of_three, mean_and_scale = n -> (toy(n, 0.4), 0.5 .+ toy(n, 0.1) .^ 2),
    mean_by_group = n -> ([mod1(i, 3) for i in 1:n], toy(n, 0.4)), mean_with_exp = MEAN_IN_THE_LOOP.mean_of_three, mean_of_five = n -> ntuple(j -> toy(n, 0.1j), 5))
@testset "the mean of each row: $name" for (name, data_of) in pairs(merge(MEAN_IN_THE_LOOP, MEAN_AS_AN_ARRAY))
    kernel, q = getglobal(LoopedPlates, name), [0.7, -0.4, 0.9, 1.3, 0.2]
    text = join((string(r.source) for r in plan(gradient(kernel)).recipes), "\n")
    @test occursin("add_entry!(", text) == !haskey(MEAN_IN_THE_LOOP, name)
    # It only reads, and asks for all lengths in front all the same: Julia needs that where the data is bound.
    haskey(MEAN_IN_THE_LOOP, name) && @test all(occursin(text), ("passes_of(", "entry_at(", "simdloop"))
    for n in (1, 7, 1000)
        check(kernel, q, toy(n, 0.7), data_of(n)...; name = "$name, $n rows", tolerance = 1e-9, js = NODE && name !== :mean_of_other_data)
    end
    g = prepare(gradient(kernel))
    @test g(q, toy(0, 0.7), data_of(0)...) == prepare(gradient(kernel); want = (:lp, :q_bar))(q, Float64[], data_of(0)...)
    @test first(g(q, toy(0, 0.7), data_of(0)...)) == prepare(kernel; want = :lp)(q, toy(0, 0.7), data_of(0)...)
    # An array too short or too long is an error, beside no rows as well.
    for n in (7, 0), k in 1:1+length(data_of(7)), other in (0, 1, 6, 8)
        # The last array of that kernel is the one that Julia stretches.
        (other == n || name === :mean_of_other_data && k == 5) && continue
        args = Base.setindex((toy(n, 0.7), data_of(n)...), (toy(other, 0.7), data_of(other)...)[k], k)
        @test_throws DimensionMismatch g(q, args...)
    end
end
# The array made of the tuple stands in front of what a refused loop takes back, so both ways read it.
@testset "the mean of each row, beside a tuple: $name" for (name, in_the_loop) in (:mean_beside_a_tuple => true, :mean_beside_a_tuple_and_a_call => false)
    kernel, q, y, a, w = getglobal(LoopedPlates, name), [0.7, -0.4, 0.2], toy(7, 0.7), toy(7, 0.4), ntuple(i -> 0.5 + 0.1i, 7)
    text = join((string(r.source) for r in plan(gradient(kernel)).recipes), "\n")
    @test occursin("add_entry!(", text) == !in_the_loop
    check(kernel, q, y, a, w; name, tolerance = 1e-9, js = false)
    @test_throws DimensionMismatch prepare(gradient(kernel))(q, y[1:6], a[1:6], w)
end
# With all the data bound, the loop reads bound arrays and numbers alone, and what it takes from the arrays only,
# their common length, is computed once at preparation. The core refused that before 0.2.498 where a program keeps
# its arrays between the calls.
@testset "the mean of each row, with bound data: $name" for (name, data_of) in pairs(MEAN_IN_THE_LOOP)
    g, q = gradient(getglobal(LoopedPlates, name)), [0.7, -0.4, 0.9, 1.3, 0.2]
    free, names = prepare(g), Tuple(v.name for v in inputs(g))[2:end]
    for n in (0, 7, 1000)
        data = (toy(n, 0.7), data_of(n)...)
        for given in (1:length(data), 1:1, 2:length(data))     # all of it, the response, the columns
            bound, rest = NamedTuple{names[given]}(data[given]), data[setdiff(1:length(data), given)]
            for f in (prepare(g; bound), prepare_nonallocating(g, q, rest...; bound)), at in (q, 1.1q, q)
                (value, slopes), (wanted, by) = f(at, rest...), free(at, data...)
                @test isapprox(value, wanted; rtol = 1e-13) && isapprox(slopes, by; rtol = 1e-11)
            end
        end
    end
end
@testset "the mean of each row, a scale of 0" begin
    a, b, q = [1.0, 2.0, 4.0], [2.0, 0.0, 8.0], [0.5, 0.25, 0.5, 1.0, -Inf]
    for (name, mean) in ((:mean_of_three, q[1] .+ q[2] .* a .+ q[3] .* b .+ q[4] .* (a .* b)), (:mean_in_front, q[1] .+ q[2] .* a .- q[3] .* b ./ q[4]))
        kernel = getglobal(LoopedPlates, name)
        # Each row at its mean, and each one beside it.
        for (y, density) in ((mean, Inf), (mean .+ 1, -Inf))
            value, slopes = prepare(gradient(kernel))(q, y, a, b)
            @test value === prepare(kernel; want = :lp)(q, y, a, b) === density
            @test density == Inf ? slopes == [0, 0, 0, 0, -3] : slopes[1:2] == [Inf, Inf]
        end
    end
end
# At the least squares solution the slopes of the rows add up to nearly nothing. The loop adds them one after
# the other, or a few at a time, so that what is left may be off by some rounding errors of the terms.
@testset "the mean of each row, slopes that nearly cancel, $n rows" for n in (434, 4340)
    a, b, y = 1e3 .+ toy(n, 0.4), toy(n, 0.1), toy(n, 0.7)
    X = [ones(n) a -b]
    c = X \ y
    slopes = last(prepare(gradient(LoopedPlates.mean_in_parts))([c; 0.0; -1.0], y, a, b))
    terms = big.(X) .* (big.(y) .- big.(X) * big.(c)) ./ exp(big(-1.0))^2
    for j in 1:3
        @test abs(slopes[j] - sum(terms[:, j])) <= 50 * eps() * sum(abs, terms[:, j])
    end
end
# A loop of which every array has an entry for each row asks for that once, in front, and runs
# several rows at a time. Any other loop keeps the check in its rows, and runs them one by one.
const AT_ONCE = (own_entries = n -> (toy(n, 0.4), toy(n, 0.7)), three_arrays = n -> (toy(n, 0.4), toy(n, 0.7), 0.5 .+ toy(n, 0.1) .^ 2))
const ROW_BY_ROW = (looked_up = n -> (toy(3, 0.4), toy(n, 0.7), [mod1(i, 3) for i in 1:n]),
    both_ways = n -> (toy(n, 0.4), toy(n, 0.7), [mod1(i, min(n, 3)) for i in 1:n]),
    beside_the_rows = n -> (toy(2, 0.3), toy(n, 0.7), toy(n, 0.2)), of_a_matrix = n -> (toy(2, 0.3), toy(n, 0.7), [toy(n, 0.2) toy(n, 0.9)]))
@testset "rows at once: $name" for (name, args_of) in pairs(merge(AT_ONCE, ROW_BY_ROW))
    kernel, at_once = getglobal(LoopedPlates, name), haskey(AT_ONCE, name)
    text = join((string(r.source) for r in plan(gradient(kernel)).recipes), "\n")
    names(call) = Set(m[1] for m in eachmatch(call, text))
    @test all(occursin(call, text) == at_once for call in ("passes_of(", "entry_at(", "add_entry!(", "simdloop"))
    # Without a check are only entries of arrays that the one in front has asked, and it asks the slopes too.
    unasked, in_front = names(r"(?:entry_at|add_entry!|set_entry!)\((\w+), "), join(m[1] for m in eachmatch(r"for \w+ = 1:(.*)", text))
    @test all(x -> occursin(", $x)", in_front), unasked) && any(contains("_bar"), unasked) == at_once
    # JAX sees which array a call changes by the name that takes what it hands back.
    @test names(r"add_entry!\((\w+), ") == names(r"(\w+) = \S*add_entry!\(")
    for n in (1, 7, 1000)
        check(kernel, args_of(n)...; name = "$name, $n rows")
    end
end
# An array too short or too long is an error in front of the first row, as it is in the kernel. The kernel
# stretches one of a single entry over all rows, which the gradient refuses with the same error.
@testset "rows at once, other lengths: $name" for (name, args_of) in pairs(AT_ONCE)
    kernel, args = getglobal(LoopedPlates, name), args_of(7)
    failure(f, args) = try f(args...); "" catch e; string(typeof(e), ": ", sprint(showerror, e)) end
    plain, fixed = prepare(gradient(kernel)), prepare_nonallocating(gradient(kernel), args...)
    for k in eachindex(args), n in (0, 1, 6, 8, 700)
        others = Base.setindex(args, args_of(n)[k], k)
        @test n == 1 || startswith(failure(prepare(kernel; want = :lp), others), "DimensionMismatch")
        @test failure(plain, others) == failure(fixed, others) == "DimensionMismatch: DimensionMismatch: the sequences have different lengths"
        @test fixed(args...)[2] ≈ plain(args...)[2]
    end
end
# The array of slopes is made as long as the rows are. Were it not, the check in front would say so
# before the first write: here the source makes it by one entry too short, and too long.
@testset "rows at once, another number of slopes: $more" for more in (-1, 1)
    source = only(r.source for r in plan(gradient(LoopedPlates.own_entries)).recipes if occursin("passes_of(", string(r.source)))
    made(x) = x
    made(x::Expr) = Meta.isexpr(x, :call) && x.args[1] == GlobalRef(Base, :length) && length(x.args) == 2 && x.args[2] === :q ? Expr(:call, +, x, more) : Expr(x.head, map(made, x.args)...)
    zeroed(x) = x
    zeroed(x::Expr) = Meta.isexpr(x, :call) && x.args[1] == GlobalRef(Base, :zeros) ? made(x) : Expr(x.head, map(zeroed, x.args)...)
    run(body) = Base.invokelatest(Core.eval(ReactiveKernelsDerivatives, Expr(:->, :((q, y)), body)), toy(7, 0.4), toy(7, 0.7))
    @test string(zeroed(source)) != string(source)
    @test last(run(source)) ≈ last(prepare(gradient(LoopedPlates.own_entries))(toy(7, 0.4), toy(7, 0.7)))
    @test_throws DimensionMismatch run(zeroed(source))
end
# A gradient is a kernel too, and its loop is read as one in which each entry is looked up with a check.
# `outer` adds up the squares of the first slopes, so that its slopes need those of the slopes.
module OfAGradient
using ReactiveKernels, ReactiveKernelsDerivatives
using ..LoopedPlates: V, own_entries, by_the_parameter, function_of_the_sum, three_arrays, shared_side
for name in (:own_entries, :by_the_parameter, :function_of_the_sum)
    once = Symbol(name, :_once)
    @eval const $once = gradient_kernel($name; active = :q, want = :lp)
    @eval @kernel $(Symbol(name, :_outer))(q::V, y::V) = begin
        (value, slopes) = $once(q, y)
        lp::Float64 = sum(abs2, slopes)
    end
end
const three_arrays_once = gradient_kernel(three_arrays; active = :q, want = :lp)
const shared_side_once = gradient_kernel(shared_side; active = :q, want = :lp)
@kernel three_arrays_outer(q::V, y::V, s::V) = begin
    (value, slopes) = three_arrays_once(q, y, s)
    lp::Float64 = sum(abs2, slopes)
end
@kernel shared_side_outer(q::V, y::V, s::Float64) = begin
    (value, slopes) = shared_side_once(q, y, s)
    lp::Float64 = sum(abs2, slopes)
end
end
@testset "the gradient of a gradient with rows at once: $name" for (name, args_of) in
        (pairs(AT_ONCE)..., (name => (n -> (toy(n, 0.4), toy(n, 0.7))) for name in (:by_the_parameter, :function_of_the_sum))...,
            (:shared_side => (n -> (toy(n, 0.4), toy(n, 0.7), s)) for s in (0.3, -0.3))...)
    once, outer = gradient(getglobal(LoopedPlates, name); want = :lp), getglobal(OfAGradient, Symbol(name, :_outer))
    @test any(r -> occursin("add_entry!(", string(r.source)) || occursin("set_entry!(", string(r.source)), plan(once).recipes)
    for n in (1, 7), active in (:q, :y)
        args, k = args_of(n), active === :q ? 1 : 2
        @test last(prepare(gradient_kernel(once; active, want = :lp))(args...)) ≈
            last(prepare(gradient_kernel(getglobal(LoopedPlates, name); active, want = :lp))(args...))
        value, slopes = prepare(gradient_kernel(outer; active, want = :lp))(args...)
        @test value ≈ sum(abs2, last(prepare(once)(args...)))
        @test isapprox(slopes, difference(prepare(outer; want = :lp), args, k); rtol = 1e-7, atol = 1e-7)
    end
    # The comparison in front of the loop is not read again. That of the first gradient's own lengths is, for an array
    # too long as well, which a check in each row would not find.
    twice, args = prepare(gradient_kernel(outer; active = :q, want = :lp)), args_of(7)
    for k in findall(a -> a isa Vector, args), n in (6, 8)
        @test_throws DimensionMismatch twice(Base.setindex(args, args_of(n)[k], k)...)
    end
end
# A function of the author's with the name of one of the four stays a call.
module OwnNames
using ReactiveKernels
entry_at(x, k) = 2x[k]
@kernel own_entry(q::Vector{Float64}) = begin; lp::Float64 = entry_at(q, 1)^2; end
end
@testset "an author's own `entry_at`" begin
    @test prepare(gradient_kernel(OwnNames.own_entry; active = :q, want = :lp))([3.0, 1.0]) == (36.0, [24.0, 0.0])
end
@testset "`exp` of a number, $T" for (T, kernel, points) in (
        (Float64, LoopedPlates.exponentials, [709.0, 709.78, 710.0, -708.5, -740.0, -745.0, -746.0, Inf, -Inf, NaN, 0.0, -0.0]),
        (Float32, LoopedPlates.Single.exponentials, Float32[88.0, 88.72, 89.0, -87.5, -103.0, -104.0, Inf, -Inf, NaN, 0.0, -0.0]))
    g = gradient(kernel)
    # By this name a loop that fills an array has the core's own under `prepare_nonallocating`
    # too, where Julia's stays a call.
    source = join((string(r.source) for r in plan(g).recipes), "\n")
    @test count("exp(", source) == 1 == count("_native_exp(", source)
    # Overflow, subnormal results, underflow: Julia's `exp` of one part, and of 16 the density's,
    # up to the order they are added in: at -708.5 that moves the total by 2.2 `eps`.
    for x in points, parts in (1, 16)
        q, y = fill(x, parts), T[1]
        for (value, slopes) in (prepare(g)(q, y), prepare_nonallocating(g, q, y)(q, y))
            @test isequal(value, parts == 1 ? exp(x) : prepare(kernel; want = :lp)(q, y)) || parts == 16 && isapprox(value, 16 * exp(x); rtol = 4eps(T))
            @test all(isequal(exp(x)), slopes)
        end
    end
end
# C++ does not know the name that a dotted `exp` has. It prints one result at a time.
@testset "`exp` of a number in C++" begin
    g = gradient_kernel(LoopedPlates.exponential_of_numbers; active = (:a, :b))
    @test occursin("std::exp(", ReactiveKernels.cpp_source(extract(g; want = :a_bar)))
end
check_webgpu("`exp` of a number", LoopedPlates.Single.exponentials, Float32.(toy(3, 0.4)), Float32.(toy(7, 0.7)))
check_webgpu("a branch that each cell decides", LoopedPlates.Single.lazy, [0.3f0, -0.2f0], Float32.(toy(7, 0.7)))
check_webgpu("a branch that all cells share", LoopedPlates.Single.sides, [0.3f0, 0.2f0], Float32.(toy(7, 0.7)))
check_webgpu("a branch that all cells share, the other side", LoopedPlates.Single.sides, [0.3f0, -0.2f0], Float32.(toy(7, 0.7)))
check_webgpu("the mean of each row", LoopedPlates.Single.mean_of_two, Float32[0.7, -0.4, 0.9, 1.3, 0.2], Float32.(toy(7, 0.7)), Float32.(toy(7, 0.4)), Float32.(toy(7, 0.1)))
check_webgpu("a plate in a plate", LoopedPlates.Single.mixture, Float32.(toy(3, 0.4)), Float32.(toy(7, 0.7)))
