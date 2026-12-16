# An authored plate (`plate(...) do`) decides a cell's lazy branch once per
# call where the branch reads, as its whole condition, a `Bool` the cell names
# and the plate holds before its cells: the value of a recipe none of whose
# roots is batched (`_plate_branch_shared_value`). The plate as written
# computes such a recipe once above its loop whenever it has cells, so the
# decision reads the value there and moves, drops and repeats no call.
#
# Except behind a statement of the cell that may throw or has an effect: there
# the plate as written computes an invariant that may too at its first cell,
# after that cell's statements ahead of it (`_plate_late_invariants`). A value
# computed there is not decided, and such an invariant ahead of a decided
# value stays with the first cell.
#
# The cells of an arm run alone only where the arm does what the cell's own
# call of it does, in the same place (`_plate_arm_alone`): its arguments read
# once and in the cell's order, every statement run and in its order. An arm
# with work that no batched argument decides keeps the cells as written, which
# run that work at the first cell that takes the arm, after that cell's own
# statements: a statement of the first cell that throws still throws first,
# with the arm's work not done.
#
# Every claim is stated against the undecided plate: the same cell with its
# condition written as a call on the value (`positive == true`), which no
# plate decides. Results, exceptions and the order of every call agree, for
# both arms, for a plate without cells, and with any one statement throwing.
# A value declared a `Bool` is converted where it is assigned (ReactiveKernels
# 0.1.443), so the decision reads the converted value, and a number that is no
# `Bool` raises there: above the cells, or at the first cell where the value
# is computed there. A summed plate takes the seed of its total ahead of the named
# value, and also when it has no cells, as the undecided plate does.
module PlateSharedValueTests
using ReactiveKernels, DifferentiationInterface, Test
using ReactiveKernels: code_expr
import Enzyme

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Every call of a cell leaves its name, and throws when it is the one asked
# to, or one of those asked to.
const SEEN = Symbol[]
const THROWS = Ref{Any}(:none)
function note(tag::Symbol, value)
    push!(SEEN, tag)
    (THROWS[] === tag || THROWS[] isa Tuple && tag in THROWS[]) &&
        throw(ArgumentError(string(tag)))
    value
end
before(c) = note(:before, 2c)
test(c) = note(:test, c > 0)
after(c) = note(:after, c * c)
ahead(x) = note(:ahead, x)
integer(c) = note(:integer, 1)
integer_two(c) = note(:integer, 2)
arm_log(s) = note(:arm, log(abs(s)))
arm_cell(x) = note(:cell, 3x)
pair_cell(x, m) = note(:cell, x * m)
other_test(c) = note(:other, c > 1)
other_cell(x) = note(:other_cell, 5x)
third(x) = note(:third, 7x)
function observed(f, args...; throws = :none)
    empty!(SEEN)
    THROWS[] = throws
    result = try
        f(args...)
    catch err
        err
    finally
        THROWS[] = :none
    end
    (; result, seen = copy(SEEN))
end
# The same result or the same exception, after the same calls.
function agree(a, b)
    a.seen == b.seen || return false
    a.result isa Exception && return typeof(a.result) == typeof(b.result) &&
        sprint(showerror, a.result) == sprint(showerror, b.result)
    !(b.result isa Exception) && size(a.result) == size(b.result) &&
        all(isapprox.(a.result, b.result; rtol = 1e-13, nans = true))
end
const STATEMENTS = (:none, :before, :test, :after, :ahead, :arm, :cell, :other, :other_cell,
                    :third)

# An arm with work over the shared scale alone, and one whose every statement
# reads the cell.
@kernel scaled(x, s) = begin
    shift = arm_log(s)
    return x * shift
end
@kernel moved(x, s) = begin
    tripled = arm_cell(x)
    return tripled * s
end
@kernel moved_again(x, s) = begin
    fivefold = other_cell(x)
    return fivefold + s
end

# Invariants ahead of and behind the named value, a statement of the cell, and
# two more readers of the value. The taken arm has work no batched argument
# decides; the other arm reads the cell alone.
@kernel named(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        first_value = before(si)
        positive::Bool = test(si)
        later = after(si)
        ahead_value = ahead(xi)
        value = if positive
            v = scaled(xi, si)
            xi + v
        else
            -xi
        end
        value + first_value + later + ahead_value + ifelse(positive, 1.0, 0.0) +
            ifelse(positive, xi, 0.0)
    end
    return cells
end
@kernel named_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        first_value = before(si)
        positive::Bool = test(si)
        later = after(si)
        ahead_value = ahead(xi)
        value = if positive == true
            v = scaled(xi, si)
            xi + v
        else
            -xi
        end
        value + first_value + later + ahead_value + ifelse(positive, 1.0, 0.0) +
            ifelse(positive, xi, 0.0)
    end
    return cells
end
reference(x, s) = (s > 0 ? x + x * log(abs(s)) : -x) + 2s + s * s + x +
    (s > 0 ? 1.0 : 0.0) + (s > 0 ? x : 0.0)

# The same cell with both arms reading the cell alone, stored and summed.
@kernel placed(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        first_value = before(si)
        positive::Bool = test(si)
        later = after(si)
        ahead_value = ahead(xi)
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + first_value + later + ahead_value + ifelse(positive, 1.0, 0.0) +
            ifelse(positive, xi, 0.0)
    end
    return cells
end
@kernel placed_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        first_value = before(si)
        positive::Bool = test(si)
        later = after(si)
        ahead_value = ahead(xi)
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + first_value + later + ahead_value + ifelse(positive, 1.0, 0.0) +
            ifelse(positive, xi, 0.0)
    end
    return cells
end
reference_placed(x, s) = (s > 0 ? 3x * s + s : -x) + 2s + s * s + x +
    (s > 0 ? 1.0 : 0.0) + (s > 0 ? x : 0.0)
@kernel placed_total(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        ahead_value = ahead(xi)
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    total = sum(cells)
    return total
end
@kernel placed_total_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        ahead_value = ahead(xi)
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    total = sum(cells)
    return total
end

# A cell whose value is a number type of its own. The total of such cells
# starts from `zero` of the type, which the plate takes ahead of its
# invariants and also for a plate without cells.
struct Score <: Number
    value::Float64
end
Base.zero(::Type{Score}) = note(:seed, Score(0.0))
Base.:+(left::Score, right::Score) = Score(left.value + right.value)
Base.isapprox(left::Score, right::Score; kwargs...) =
    isapprox(left.value, right.value; kwargs...)
@kernel scored(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        result::Score = Score(value)
        result
    end
    total = sum(cells)
    return total
end
@kernel scored_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        result::Score = Score(value)
        result
    end
    total = sum(cells)
    return total
end

# An array type of the caller's that records each read and the allocation of
# a result like it. A batched argument is read where a statement takes it: the
# cell as written reads an arm's arguments once, when it calls the arm.
struct Recorded <: AbstractVector{Float64}
    data::Vector{Float64}
    tag::Symbol
end
Base.size(r::Recorded) = size(r.data)
# With `STAMPS` each read also adds its place among the calls made so far, so
# a result shows the order of the reads.
const STAMPS = Ref(false)
Base.getindex(r::Recorded, i::Int) =
    note(r.tag, r.data[i]) + (STAMPS[] ? length(SEEN) : 0)
Base.similar(::Recorded, ::Type{T}, dims::Dims) where {T} =
    note(:similar, Vector{T}(undef, dims))
# The taken arm takes the argument in its first statement alone, in two
# statements, and takes two arguments in one statement. The two arms of
# `read_two` and of `read_two_reversed` name their operands in different
# orders: the cell as written reads an arm's arguments in the order of the
# branch's own, whichever arm it calls. The taken arm of `read_nested` is a
# branch itself, whose condition and arm each read the argument.
@kernel read_once(xs, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
    end
    return cells
end
@kernel read_once_undecided(xs, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
    end
    return cells
end
@kernel read_once_total(xs, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
    end
    total = sum(cells)
    return total
end
@kernel read_once_total_undecided(xs, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
    end
    total = sum(cells)
    return total
end
@kernel read_twice(xs, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive
            v = moved(xi, si)
            xi + v
        else
            -xi
        end
    end
    total = sum(cells)
    return total
end
@kernel read_twice_undecided(xs, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive == true
            v = moved(xi, si)
            xi + v
        else
            -xi
        end
    end
    total = sum(cells)
    return total
end
@kernel read_two(xs, ys, scale::Float64) = begin
    cells = plate(xs, ys, scale) do xi, yi, si
        positive::Bool = test(si)
        if positive
            v = pair_cell(xi, yi)
            v + si
        else
            yi - xi
        end
    end
    total = sum(cells)
    return total
end
@kernel read_two_undecided(xs, ys, scale::Float64) = begin
    cells = plate(xs, ys, scale) do xi, yi, si
        positive::Bool = test(si)
        if positive == true
            v = pair_cell(xi, yi)
            v + si
        else
            yi - xi
        end
    end
    total = sum(cells)
    return total
end

@kernel read_two_reversed(xs, ys, scale::Float64) = begin
    cells = plate(xs, ys, scale) do xi, yi, si
        positive::Bool = test(si)
        if positive
            v = pair_cell(yi, xi)
            v + si
        else
            xi - yi
        end
    end
    total = sum(cells)
    return total
end
@kernel read_two_reversed_undecided(xs, ys, scale::Float64) = begin
    cells = plate(xs, ys, scale) do xi, yi, si
        positive::Bool = test(si)
        if positive == true
            v = pair_cell(yi, xi)
            v + si
        else
            xi - yi
        end
    end
    total = sum(cells)
    return total
end
@kernel read_nested(xs, ys, scale::Float64) = begin
    cells = plate(xs, ys, scale) do xi, yi, si
        positive::Bool = test(si)
        if positive
            xi > 0.3 ? pair_cell(xi, yi) + si : -xi
        else
            yi - xi
        end
    end
    total = sum(cells)
    return total
end
@kernel read_nested_undecided(xs, ys, scale::Float64) = begin
    cells = plate(xs, ys, scale) do xi, yi, si
        positive::Bool = test(si)
        if positive == true
            xi > 0.3 ? pair_cell(xi, yi) + si : -xi
        else
            yi - xi
        end
    end
    total = sum(cells)
    return total
end

# A value declared a `Bool` that is another number when the plate runs: one
# that converts (`1`), and one that does not (`2`). The twins compare the
# value, so the plate does not decide their branch. Assigned ahead of the
# cell's own statement, the value is computed above the cells.
@kernel mistyped_first(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = integer(si)
        ahead_value = ahead(xi)
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    return cells
end
@kernel mistyped_first_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = integer(si)
        ahead_value = ahead(xi)
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    return cells
end
@kernel unconvertible_first(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = integer_two(si)
        ahead_value = ahead(xi)
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    return cells
end
@kernel unconvertible_first_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = integer_two(si)
        ahead_value = ahead(xi)
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    return cells
end

# The same values behind the cell's own statement, which has an effect. The
# call and the conversion may raise, so the plate as written computes the
# value at its first cell, after that statement.
@kernel mistyped(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        ahead_value = ahead(xi)
        positive::Bool = integer(si)
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    return cells
end
@kernel mistyped_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        ahead_value = ahead(xi)
        positive::Bool = integer(si)
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    return cells
end
@kernel unconvertible(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        ahead_value = ahead(xi)
        positive::Bool = integer_two(si)
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    return cells
end
@kernel unconvertible_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        ahead_value = ahead(xi)
        positive::Bool = integer_two(si)
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value
    end
    return cells
end

# An invariant with an effect behind the cell's own statement, ahead of a
# value that can neither raise nor have an effect. The plate as written
# computes the invariant at its first cell, after that statement, and the
# value above its loop.
@kernel late_ahead(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        ahead_value = ahead(xi)
        later = after(si)
        positive::Bool = si > 0
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value + later
    end
    return cells
end
@kernel late_ahead_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        ahead_value = ahead(xi)
        later = after(si)
        positive::Bool = si > 0
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        value + ahead_value + later
    end
    return cells
end

# Conditions that are not the read of a value the plate holds, and a branch
# that no batched argument decides, which is computed once as it is.
@kernel by_row(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(xi)
        if positive
            v = moved(xi, si)
            xi + v
        else
            -xi
        end
    end
    return cells
end
@kernel invariant_branch(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        offset = if positive
            v = scaled(si, si)
            si + v
        else
            -si
        end
        xi + offset
    end
    return cells
end

# Two named values, each with its own branch.
@kernel twice(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        large::Bool = other_test(si)
        first_part = if positive
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        second_part = if large
            w = moved_again(xi, si)
            w + 2si
        else
            0.5xi
        end
        first_part + second_part
    end
    return cells
end
@kernel twice_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        large::Bool = other_test(si)
        first_part = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi
        end
        second_part = if large == true
            w = moved_again(xi, si)
            w + 2si
        else
            0.5xi
        end
        first_part + second_part
    end
    return cells
end
reference_twice(x, s) = (s > 0 ? 3x * s + s : -x) + (s > 1 ? 5x + s + 2s : 0.5x)

# What the cell's own call of an arm does and a graph spliced from the arm's
# statements might not: an arm with a statement whose value it does not use
# (`unused`), with two statements that do not depend on each other
# (`unordered`), an arm that is a branch itself with work over the shared
# scale in one leaf (`nested_shared`), and an arm of one statement with such
# work (`leaf_shared`).
@kernel unused(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive
            a = arm_cell(xi)
            w = other_cell(a)
            a + si
        else
            -xi
        end
    end
    return cells
end
@kernel unused_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive == true
            a = arm_cell(xi)
            w = other_cell(a)
            a + si
        else
            -xi
        end
    end
    return cells
end
@kernel unordered(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive
            a = arm_cell(xi)
            b = other_cell(a)
            c = third(a)
            c + b
        else
            -xi
        end
    end
    return cells
end
@kernel unordered_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive == true
            a = arm_cell(xi)
            b = other_cell(a)
            c = third(a)
            c + b
        else
            -xi
        end
    end
    return cells
end
@kernel nested_shared(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive
            xi > 0.3 ? xi * arm_log(si) : -xi
        else
            -xi
        end
    end
    return cells
end
@kernel nested_shared_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive == true
            xi > 0.3 ? xi * arm_log(si) : -xi
        else
            -xi
        end
    end
    return cells
end
@kernel leaf_shared(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive
            xi * arm_log(si)
        else
            -xi
        end
    end
    return cells
end
@kernel leaf_shared_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        if positive == true
            xi * arm_log(si)
        else
            -xi
        end
    end
    return cells
end

# Two axes. An arm with a statement that only one of them decides would run
# it for fewer cells than the branch runs, so that arm keeps the cells as
# written (`one_axis_arm`, whose taken arm reads the rows alone).
@kernel two_axes(xs::Vector{Float64}, ms::Matrix{Float64}, scale::Float64) = begin
    cells = plate(xs, ms, scale) do xi, mi, si
        positive::Bool = test(si)
        ahead_value = ahead(xi)
        value = if positive
            v = pair_cell(xi, mi)
            v + si
        else
            -xi * mi
        end
        value + ahead_value
    end
    return cells
end
@kernel two_axes_undecided(xs::Vector{Float64}, ms::Matrix{Float64}, scale::Float64) = begin
    cells = plate(xs, ms, scale) do xi, mi, si
        positive::Bool = test(si)
        ahead_value = ahead(xi)
        value = if positive == true
            v = pair_cell(xi, mi)
            v + si
        else
            -xi * mi
        end
        value + ahead_value
    end
    return cells
end
@kernel one_axis_arm(xs::Vector{Float64}, ms::Matrix{Float64}, scale::Float64) = begin
    cells = plate(xs, ms, scale) do xi, mi, si
        positive::Bool = test(si)
        value = if positive
            v = moved(xi, si)
            v + si
        else
            -xi * mi
        end
        value
    end
    return cells
end
@kernel one_axis_arm_undecided(xs::Vector{Float64}, ms::Matrix{Float64}, scale::Float64) = begin
    cells = plate(xs, ms, scale) do xi, mi, si
        positive::Bool = test(si)
        value = if positive == true
            v = moved(xi, si)
            v + si
        else
            -xi * mi
        end
        value
    end
    return cells
end

# Without effects, for the reverse pass: one arm with work over the shared
# scale alone, one reading the cell alone.
plain_log(s) = log(abs(s))
@kernel plain_scaled(x, s) = begin
    shift = plain_log(s)
    return x * shift
end
@kernel differentiated(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        doubled = 2si
        positive::Bool = si > 0
        squared = si * si
        value = if positive
            v = plain_scaled(xi, si)
            xi + v
        else
            -xi * si
        end
        value + doubled + squared + ifelse(positive, xi, 0.0)
    end
    total = sum(cells)
    return total
end
reference_total(xs, s) = sum(x -> (s > 0 ? x + x * log(abs(s)) : -x * s) + 2s + s * s +
                                  (s > 0 ? x : 0.0), xs)
slope_x(s) = s > 0 ? 2 + log(abs(s)) : -s
slope_scale(xs, s) = length(xs) * (2 + 2s) + (s > 0 ? sum(xs) / s : -sum(xs))

loops(prepared) = count("for ", string(Base.remove_linenums!(deepcopy(code_expr(prepared)))))

# A statement of the cell that only one arm reads. The cell as written passes
# its branch every value either arm reads, so the statement runs in every cell
# whichever arm is taken. The arm that reads it runs alone. The other arm
# would leave it without a reader, and a summed plate's loop drops a statement
# nothing reads, so that arm keeps the cells as written.
@kernel one_reader(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        seventh = third(xi)
        value = if positive
            v = moved(xi, si)
            v + seventh
        else
            -xi + si
        end
        value
    end
    total = sum(cells)
end
@kernel one_reader_undecided(xs::Vector{Float64}, scale::Float64) = begin
    cells = plate(xs, scale) do xi, si
        positive::Bool = test(si)
        seventh = third(xi)
        value = if positive == true
            v = moved(xi, si)
            v + seventh
        else
            -xi + si
        end
        value
    end
    total = sum(cells)
end

@testset "a statement only one arm reads runs whichever arm is taken" begin
    xs = [0.25, 0.5, 1.5]
    for want in (:cells, :total)
        k = prepare(one_reader; have = (:xs, :scale), want)
        written = prepare(one_reader_undecided; have = (:xs, :scale), want)
        # The arm that reads the statement has its own loop.
        @test loops(k) > loops(written)
        for rows in (xs, xs[1:1], Float64[]), scale in (2.0, -2.0),
                throws in (:none, :test, :third, :cell)
            @test agree(observed(k, rows, scale; throws), observed(written, rows, scale; throws))
        end
        @test observed(k, xs, 2.0).seen == [:test, :third, :cell, :third, :cell, :third, :cell]
        @test observed(k, xs, -2.0).seen == [:test, :third, :third, :third]
    end
end

@testset "a second branch of the cell is decided where only its decision read the first value" begin
    # `twice` names two values, each read by its own branch and by nothing
    # else. With the first branch decided, the first value has no reader in
    # the arm's cells: its decision computed it above them and read it there.
    # That is no statement the cells lost, so the second branch is decided
    # inside each arm of the first.
    xs = [0.25, 0.5, 1.5]
    k = prepare(twice; have = (:xs, :scale), want = :cells)
    written = prepare(twice_undecided; have = (:xs, :scale), want = :cells)
    @test loops(written) == 1
    @test loops(k) == 5
    for rows in (xs, xs[1:1], Float64[]), scale in (2.0, 0.5, -2.0),
            throws in (:none, :test, :other, :cell, :other_cell)
        @test agree(observed(k, rows, scale; throws), observed(written, rows, scale; throws))
    end
    @test observed(k, xs, 2.0).seen ==
        [:test, :other, :cell, :other_cell, :cell, :other_cell, :cell, :other_cell]
    @test observed(k, xs, 0.5).seen == [:test, :other, :cell, :cell, :cell]
    @test observed(k, xs, -2.0).seen == [:test, :other]
end

@testset "an arm's cells run alone where its statements stay in place" begin
    xs = [0.25, 0.5, 1.5]
    # Both arms: one loop for each, and the cells as written for a value that
    # is not a `Bool`.
    k = prepare(placed; have = (:xs, :scale), want = :cells)
    undecided = prepare(placed_undecided; have = (:xs, :scale), want = :cells)
    @test loops(undecided) == 1
    @test loops(k) == 3
    for scale in (2.0, -2.0)
        run = observed(k, xs, scale)
        @test run.result ≈ reference_placed.(xs, scale)
        # The invariants in their order, the value among them, once; then, in
        # every cell, the cell's statement and the taken arm's.
        @test run.seen == [:before; :test; :after;
                           repeat(scale > 0 ? [:ahead, :cell] : [:ahead], 3)]
    end
    # The taken arm of `named` has work no batched argument decides: that arm
    # keeps the cells as written, the other arm's cells run alone.
    k = prepare(named; have = (:xs, :scale), want = :cells)
    @test loops(prepare(named_undecided; have = (:xs, :scale), want = :cells)) == 1
    @test loops(k) == 2
    run = observed(k, xs, 2.0)
    @test run.result ≈ reference.(xs, 2.0)
    @test run.seen == [:before, :test, :after, :ahead, :arm, :ahead, :ahead]
    run = observed(k, xs, -2.0)
    @test run.result ≈ reference.(xs, -2.0)
    @test run.seen == [:before, :test, :after, :ahead, :ahead, :ahead]
    # A statement of the first cell that throws does so before the arm's work.
    run = observed(k, xs, 2.0; throws = :ahead)
    @test run.result isa ArgumentError && run.result.msg == "ahead"
    @test run.seen == [:before, :test, :after, :ahead]
    run = observed(k, xs, 2.0; throws = :arm)
    @test run.result isa ArgumentError && run.result.msg == "arm"
    @test run.seen == [:before, :test, :after, :ahead, :arm]
end

@testset "results, exceptions and calls are the undecided plate's" begin
    vectors = (Float64[], [0.25], [0.25, 0.5, 1.5], collect(1.0:6.0) ./ 4)
    for (decided, written) in ((named, named_undecided), (placed, placed_undecided),
                               (twice, twice_undecided), (unused, unused_undecided),
                               (unordered, unordered_undecided),
                               (nested_shared, nested_shared_undecided),
                               (leaf_shared, leaf_shared_undecided))
        k = prepare(decided; have = (:xs, :scale), want = :cells)
        undecided = prepare(written; have = (:xs, :scale), want = :cells)
        @test loops(k) > loops(undecided) == 1
        for xs in vectors, scale in (2.0, 0.5, -2.0), throws in STATEMENTS
            @test agree(observed(k, xs, scale; throws), observed(undecided, xs, scale; throws))
        end
        # Nothing is evaluated for a plate without cells.
        @test isempty(observed(k, Float64[], 2.0).seen)
    end
    k = prepare(placed_total; have = (:xs, :scale), want = :total)
    undecided = prepare(placed_total_undecided; have = (:xs, :scale), want = :total)
    @test loops(k) > loops(undecided)
    for xs in vectors, scale in (2.0, -2.0), throws in STATEMENTS
        @test agree(observed(k, xs, scale; throws), observed(undecided, xs, scale; throws))
    end
    k = prepare(twice; have = (:xs, :scale), want = :cells)
    for scale in (2.0, 0.5, -2.0)
        @test observed(k, [0.25, 0.5, 1.5], scale).result ≈
            reference_twice.([0.25, 0.5, 1.5], scale)
    end
    # An arm with a statement whose value it does not use keeps the cells as
    # written, which make the calls the plate as written makes: those of the
    # arm's closure, or of its selected plan where the cell inlines the arm.
    k = prepare(unused; have = (:xs, :scale), want = :cells)
    written = prepare(unused_undecided; have = (:xs, :scale), want = :cells)
    @test observed(k, [0.25, 0.5], 2.0).seen == observed(written, [0.25, 0.5], 2.0).seen
    k = prepare(unordered; have = (:xs, :scale), want = :cells)
    @test observed(k, [0.25], 2.0).seen == [:test, :cell, :other_cell, :third]
    # Work over the shared scale in a leaf of a nested arm runs at the first
    # cell that reaches it, once.
    k = prepare(nested_shared; have = (:xs, :scale), want = :cells)
    @test observed(k, [0.25, 0.5, 0.75], 2.0).seen == [:test, :arm]
    @test observed(k, [0.25, 0.1], 2.0).seen == [:test]
end

@testset "a summed plate seeds its total ahead of the named value" begin
    k = prepare(scored; have = (:xs, :scale), want = :total)
    undecided = prepare(scored_undecided; have = (:xs, :scale), want = :total)
    @test loops(k) > loops(undecided)
    for xs in (Float64[], [2.0], [0.25, 0.5, 1.5]), scale in (2.0, -2.0),
            throws in (:none, :seed, :test, :cell, (:seed, :test))
        @test agree(observed(k, xs, scale; throws), observed(undecided, xs, scale; throws))
    end
    for scale in (2.0, -2.0)
        # The seed, then the value; with both throwing, the seed's exception.
        run = observed(k, [2.0], scale)
        @test run.result isa Score
        @test run.seen[1:2] == [:seed, :test]
        run = observed(k, [2.0], scale; throws = (:seed, :test))
        @test run.result isa ArgumentError && run.result.msg == "seed"
        @test run.seen == [:seed]
        run = observed(k, [2.0], scale; throws = :test)
        @test run.result isa ArgumentError && run.result.msg == "test"
        @test run.seen == [:seed, :test]
        # A plate without cells seeds once and computes no value.
        @test observed(k, Float64[], scale).seen == [:seed]
    end
end

@testset "a caller's array is read and allocated from as the undecided plate does" begin
    reads = (:none, :similar, :read_x, :read_y, :test, :cell, (:read_x, :test), (:similar, :test))
    recorded(n, tag) = Recorded(collect(1.0:n) ./ 4, tag)
    for (decided, written, want, expected) in (
            (read_once, read_once_undecided, :cells, 3),
            (read_once_total, read_once_total_undecided, :total, nothing),
            # The taken arm takes the argument in two statements: its own
            # closure is called, which is passed the argument once.
            (read_twice, read_twice_undecided, :total, nothing))
        k = prepare(decided; have = (:xs, :scale), want)
        undecided = prepare(written; have = (:xs, :scale), want)
        @test loops(k) > loops(undecided)
        expected === nothing || @test loops(k) == expected
        for n in (0, 1, 3), scale in (2.0, -2.0), throws in reads
            @test agree(observed(k, recorded(n, :read_x), scale; throws),
                        observed(undecided, recorded(n, :read_x), scale; throws))
        end
    end
    # One read of the argument per cell, ahead of the arm's statement.
    k = prepare(read_once_total; have = (:xs, :scale), want = :total)
    @test observed(k, recorded(3, :read_x), 2.0).seen ==
        [:test; repeat([:read_x, :cell], 3)]
    k = prepare(read_twice; have = (:xs, :scale), want = :total)
    @test observed(k, recorded(3, :read_x), 2.0).seen ==
        [:test; repeat([:read_x, :cell], 3)]
    # Two arguments are read in the order the cell as written reads them,
    # whichever arm is taken and however that arm names its operands; with
    # both arrays throwing the same one throws first, and a read that adds its
    # place among the calls gives the same total.
    both = (reads..., (:read_x, :read_y))
    for (decided, written) in ((read_two, read_two_undecided),
                               (read_two_reversed, read_two_reversed_undecided),
                               (read_nested, read_nested_undecided))
        k = prepare(decided; have = (:xs, :ys, :scale), want = :total)
        undecided = prepare(written; have = (:xs, :ys, :scale), want = :total)
        @test loops(k) > loops(undecided)
        for n in (0, 1, 2, 3), scale in (2.0, -2.0), throws in both, stamps in (false, true)
            STAMPS[] = stamps
            try
                @test agree(
                    observed(k, recorded(n, :read_x), recorded(n, :read_y), scale; throws),
                    observed(undecided, recorded(n, :read_x), recorded(n, :read_y), scale;
                             throws))
            finally
                STAMPS[] = false
            end
        end
    end
    # The cell as written embeds the arm that subtracts `x` from `y`, and reads
    # its arguments as the arm's plan takes them, `y` then `x`, where it would
    # call the arm with them in the branch's order, `x` then `y`. The decided
    # plate reads them as the cell as written does.
    k = prepare(read_two; have = (:xs, :ys, :scale), want = :total)
    run = observed(k, Recorded([1.0], :read_x), Recorded([3.0], :read_y), -2.0)
    @test run.seen == [:test, :read_y, :read_x]
    run = observed(k, Recorded([1.0], :read_x), Recorded([3.0], :read_y), -2.0;
                   throws = (:read_x, :read_y))
    @test run.result isa ArgumentError && run.result.msg == "read_y"
    STAMPS[] = true
    try
        # `y` reads 3 + 2 and `x` then 1 + 3.
        @test observed(k, Recorded([1.0], :read_x), Recorded([3.0], :read_y), -2.0).result == 1.0
    finally
        STAMPS[] = false
    end
end

@testset "a value declared a Bool is decided as its assignment converts it" begin
    rows = [0.25, 0.5, 1.5]
    # `1` is `true` for every scale: the decision takes the arm the cells as
    # written take, after the same calls.
    k = prepare(mistyped_first; have = (:xs, :scale), want = :cells)
    written = prepare(mistyped_first_undecided; have = (:xs, :scale), want = :cells)
    @test loops(k) == 3
    for scale in (2.0, -2.0)
        run = observed(k, rows, scale)
        @test run.result isa Vector{Float64}
        @test run.seen == [:integer; repeat([:ahead, :cell], 3)]
        @test agree(run, observed(written, rows, scale))
        @test agree(observed(k, Float64[], scale), observed(written, Float64[], scale))
        @test isempty(observed(k, Float64[], scale).seen)
    end
    # `2` is no `Bool`: the assignment raises above the cells, before any
    # cell's own statement, in the decided plate as in the one as written.
    k = prepare(unconvertible_first; have = (:xs, :scale), want = :cells)
    written = prepare(unconvertible_first_undecided; have = (:xs, :scale), want = :cells)
    for scale in (2.0, -2.0)
        run = observed(k, rows, scale)
        @test run.result isa InexactError
        @test run.seen == [:integer]
        @test agree(run, observed(written, rows, scale))
        @test isempty(observed(k, Float64[], scale).seen)
    end
end

@testset "a value the cells compute at their first cell is not decided" begin
    # Behind the cell's own statement, the plate as written computes the value
    # at its first cell, after that statement. Deciding on it would call
    # `integer` first, so the cells as written decide at each cell: the
    # statements keep their order, and `2` raises after the first cell's own
    # statement ahead of it.
    rows = [0.25, 0.5, 1.5]
    for (kernel, twin) in ((mistyped, mistyped_undecided),
                           (unconvertible, unconvertible_undecided))
        k = prepare(kernel; have = (:xs, :scale), want = :cells)
        written = prepare(twin; have = (:xs, :scale), want = :cells)
        @test loops(k) == loops(written) == 1
        for xs in (rows, rows[1:1], Float64[]), scale in (2.0, -2.0),
                throws in (:none, :ahead, :integer, :cell)
            @test agree(observed(k, xs, scale; throws), observed(written, xs, scale; throws))
        end
    end
    k = prepare(mistyped; have = (:xs, :scale), want = :cells)
    @test observed(k, rows, 2.0).seen == [:ahead, :integer, :cell, :ahead, :cell, :ahead, :cell]
    k = prepare(unconvertible; have = (:xs, :scale), want = :cells)
    run = observed(k, rows, 2.0)
    @test run.result isa InexactError
    @test run.seen == [:ahead, :integer]
    # An invariant with an effect ahead of a value that has none stays with
    # the first cell, behind its statement; the value is still decided.
    k = prepare(late_ahead; have = (:xs, :scale), want = :cells)
    written = prepare(late_ahead_undecided; have = (:xs, :scale), want = :cells)
    @test loops(written) == 1
    @test loops(k) == 3
    for xs in (rows, rows[1:1], Float64[]), scale in (2.0, -2.0),
            throws in (:none, :ahead, :after, :cell)
        @test agree(observed(k, xs, scale; throws), observed(written, xs, scale; throws))
    end
    @test observed(k, rows, 2.0).seen == [:ahead, :after, :cell, :ahead, :cell, :ahead, :cell]
    @test observed(k, rows, -2.0).seen == [:ahead, :after, :ahead, :ahead]
end

@testset "only the read of a value the plate holds is decided" begin
    xs = [0.25, 0.5, 1.5]
    k = prepare(by_row; have = (:xs, :scale), want = :cells)
    @test loops(k) == 1
    run = observed(k, [0.25, -0.5, 1.5], 2.0)
    @test run.result ≈ [0.25 + 3 * 0.25 * 2.0, 0.5, 1.5 + 3 * 1.5 * 2.0]
    @test count(==(:test), run.seen) == 3
    k = prepare(invariant_branch; have = (:xs, :scale), want = :cells)
    @test loops(k) == 1
    for scale in (2.0, -2.0)
        run = observed(k, xs, scale)
        @test run.result ≈ xs .+ (scale > 0 ? scale + scale * log(scale) : -scale)
        @test run.seen == (scale > 0 ? [:test, :arm] : [:test])
        @test isempty(observed(k, Float64[], scale).seen)
    end
end

@testset "two axes" begin
    xs = [0.25, 0.5, 1.5]
    ms = [1.0 2.0]
    for (decided, written, expected) in ((two_axes, two_axes_undecided, 3),
                                         (one_axis_arm, one_axis_arm_undecided, 2))
        k = prepare(decided; have = (:xs, :ms, :scale), want = :cells)
        undecided = prepare(written; have = (:xs, :ms, :scale), want = :cells)
        @test loops(undecided) == 1
        @test loops(k) == expected
        for scale in (2.0, -2.0), throws in STATEMENTS
            @test agree(observed(k, xs, ms, scale; throws),
                        observed(undecided, xs, ms, scale; throws))
        end
        @test isempty(observed(k, Float64[], ms, 2.0).seen)
    end
end

@testset "ordinary reverse derivatives through a decided plate" begin
    k = prepare(differentiated; have = (:xs, :scale), want = :total)
    @test loops(k) > 1
    xs = [0.25, 0.5, 1.5, 2.0]
    by_x = prepare_ad(k, BACKEND, xs, 1.7; active = :xs)
    by_scale = prepare_ad(k, BACKEND, xs, 1.7; active = :scale)
    # Either arm, and another length, from one preparation.
    for scale in (1.7, -2.3), points in (xs, [0.5, 3.0])
        @test k(points, scale) ≈ reference_total(points, scale)
        @test ad_gradient(by_x, points, scale) ≈ fill(slope_x(scale), length(points))
        @test ad_gradient(by_scale, points, scale) ≈ slope_scale(points, scale)
    end
    @test isempty(ad_gradient(by_x, Float64[], 1.7))
    @test iszero(ad_gradient(by_scale, Float64[], 1.7))
end

end
