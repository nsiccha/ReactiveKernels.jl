using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

# `sum(dots)` and `sum(f, dots)` in a plate cell, where `dots` is a dotted
# expression: a non-allocating program writes the entries into one array that
# all cells share, and Julia's `sum` reads its first entries. The value is that of
# the authored line up to the last digits: Julia can add up a view in another order.
module CellDottedSumFixture
using ReactiveKernels
const Rows{T} = Vector{Vector{T}}
@kernel squared_rows(rows::Rows{Float64}, a::Float64) = begin
    cells = plate(rows) do r
        sum(abs2, r .- a)
    end
    total::Float64 = sum(cells)
    return total
end
# A literal power in the dotted expression.
@kernel powered_rows(rows::Rows{Float64}, a::Float64) = begin
    cells = plate(rows) do r
        sum(abs, (r .- a) .^ 2)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel shared_mean(rows::Rows{Float64}, m::Vector{Float64}) = begin
    cells = plate(rows) do r
        sum(abs2, r .- m)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel two_sums(rows::Rows{Float64}, a::Float64, b::Float64) = begin
    cells = plate(rows) do r
        exp(-sum(abs2, r .- a)) + b * sum(abs, r .* b) + sum(r ./ b)
    end
    return cells
end
# The entries are `Float64` and the sum is a count.
above(x) = x > 0
@kernel count_above(rows::Rows{Float64}, a::Float64) = begin
    cells = plate(rows) do r
        sum(above, r .- a)
    end
    return cells
end
# A function written in place: its cell makes an array, as the authored line does.
@kernel count_in_place(rows::Rows{Float64}, a::Float64) = begin
    cells = plate(rows) do r
        sum(x -> x > 0, r .- a)
    end
    return cells
end
@kernel squared_ints(rows::Rows{Int}, a::Int) = begin
    cells = plate(rows) do r
        sum(abs2, r .- a)
    end
    return cells
end
@kernel squared_singles(rows::Rows{Float32}, a::Float32) = begin
    cells = plate(rows) do r
        sum(abs2, r .- a)
    end
    return cells
end
# A row of whole numbers makes the entries `Float64` as well.
@kernel mixed_entries(rows::Rows{Int}, a::Float64) = begin
    cells = plate(rows) do r
        sum(abs, r .- a)
    end
    return cells
end
# A call with a keyword stays as it is written.
@kernel started_sums(rows::Rows{Float64}, a::Float64) = begin
    cells = plate(rows) do r
        sum(r .- a; init = 1.0) + sum(abs2, r .- a; init = 2.0)
    end
    return cells
end
# An author's own sums for their own functions and a `Vector`.
halved(x) = x / 2
Base.sum(::typeof(halved), x::Vector{Float64}) = 1000.0 + length(x)
thirds(x) = x / 3
Base.mapreduce(::typeof(thirds), ::typeof(Base.add_sum), x::Vector{Float64}) = 2000.0 + length(x)
@kernel own_sums(rows::Rows{Float64}, a::Float64) = begin
    cells = plate(rows) do r
        (sum(halved, r .- a), sum(thirds, r .* a), sum(abs2, r .- a))
    end
    return cells
end
# Functions named with their module, as the function of the sum and in the dots.
@kernel far_sums(rows::Rows{Float64}, a::Float64) = begin
    cells = plate(rows) do r
        sum(Base.abs2, r .- a) + sum(Base.Fix1(*, 2.0), Base.abs.(r .- a))
    end
    return cells
end
checked_root(x) = x < 0 ? throw(DomainError(x, "a negative entry")) : sqrt(x)
@kernel rooted_rows(rows::Rows{Float64}, a::Float64) = begin
    cells = plate(rows) do r
        sum(checked_root, r .- a)
    end
    return cells
end
end

dotted_sum_rows(T, lengths) = [T[mod(7i + 3k, 11) / 8 for i in 1:n] for (k, n) in enumerate(lengths)]
dotted_sum_rows(::Type{Int}, lengths) = [Int[mod(7i + 3k, 11) for i in 1:n] for (k, n) in enumerate(lengths)]
dotted_sum_near(x, y) = typeof(x) === typeof(y) && size(x) == size(y) && all(dotted_sum_near.(x, y))
dotted_sum_near(x::Tuple, y::Tuple) = length(x) == length(y) && all(dotted_sum_near.(x, y))
dotted_sum_near(x::T, y::T) where {T<:AbstractFloat} = isapprox(x, y; rtol = 64eps(T))
dotted_sum_near(x::T, y::T) where {T<:Integer} = x == y
dotted_sum_bytes(k, args) = (k(args...); @allocated k(args...))

@testset "a dotted sum in a cell has the value of the authored line" begin
    F = CellDottedSumFixture
    # Rows that grow, shrink and are empty, one longer than a block of Julia's `sum`.
    ragged = (3, 40, 0, 7, 1, 2000, 20)
    rows = dotted_sum_rows(Float64, ragged)
    ints, singles = dotted_sum_rows(Int, ragged), dotted_sum_rows(Float32, ragged)
    filled = filter(!isempty, rows)
    cases = (
        (F.squared_rows, (rows, 0.3), sum([sum(abs2, r .- 0.3) for r in rows])),
        (F.powered_rows, (rows, 0.3), sum([sum(abs, (r .- 0.3) .^ 2) for r in rows])),
        (F.two_sums, (rows, 0.3, 0.7), [exp(-sum(abs2, r .- 0.3)) + 0.7 * sum(abs, r .* 0.7) + sum(r ./ 0.7) for r in rows]),
        (F.count_above, (filled, 0.3), [sum(F.above, r .- 0.3) for r in filled]),
        (F.count_in_place, (filled, 0.3), [sum(x -> x > 0, r .- 0.3) for r in filled]),
        (F.squared_ints, (ints, 2), [sum(abs2, r .- 2) for r in ints]),
        (F.squared_singles, (singles, 0.3f0), [sum(abs2, r .- 0.3f0) for r in singles]),
        (F.mixed_entries, (ints, 0.3), [sum(abs, r .- 0.3) for r in ints]),
        (F.own_sums, (rows, 0.3), [(1000.0 + length(r), 2000.0 + length(r), sum(abs2, r .- 0.3)) for r in rows]),
        (F.far_sums, (filled, 0.3), [sum(abs2, r .- 0.3) + 2 * sum(abs, r .- 0.3) for r in filled]),
        (F.started_sums, (rows, 0.3), [sum(r .- 0.3; init = 1.0) + sum(abs2, r .- 0.3; init = 2.0) for r in rows]),
    )
    for (spec, args, right) in cases
        saved = deepcopy(args)
        for k in (prepare(spec), prepare_nonallocating(spec, args...))
            for _ in 1:2
                @test dotted_sum_near(k(args...), right)
            end
        end
        @test args == saved
    end
    # Longer rows than those the program was prepared with, then the first ones.
    k = prepare_nonallocating(F.squared_rows, dotted_sum_rows(Float64, (2, 3)), 0.3)
    for lengths in ((50, 60), (2, 3), (0, 0))
        r = dotted_sum_rows(Float64, lengths)
        @test dotted_sum_near(k(r, 0.3), sum([sum(abs2, x .- 0.3) for x in r]))
    end
    @test k(Vector{Float64}[], 0.3) == 0
end

@testset "a function that throws and lengths that do not fit throw as authored" begin
    F = CellDottedSumFixture
    good, bad = [[1.0, 2.0], [3.0, 5.0]], [[1.0, 2.0], [3.0, -5.0]]
    k = prepare_nonallocating(F.rooted_rows, good, 0.5)
    @test_throws DomainError k(bad, 0.5)
    @test dotted_sum_near(k(good, 0.5), [sum(sqrt, r .- 0.5) for r in good])
    # Julia has no sum of such a function over an empty vector. Its versions throw
    # different errors.
    c = prepare_nonallocating(F.count_above, good, 0.5)
    refusal = try sum(F.above, Float64[]) catch err; err end
    @test refusal isa Exception
    @test_throws typeof(refusal) c([[1.0, 2.0], Float64[]], 0.5)
    @test c(good, 0.5) == [2, 2]
    m = prepare_nonallocating(F.shared_mean, good, [0.1, 0.2])
    @test_throws DimensionMismatch m([[1.0, 2.0], [3.0, 4.0, 5.0]], [0.1, 0.2])
    @test dotted_sum_near(m(good, [0.1, 0.2]), sum([sum(abs2, r .- [0.1, 0.2]) for r in good]))
end

@testset "a dotted sum in a cell writes into one kept array" begin
    F = CellDottedSumFixture
    for lengths in ((3, 40, 0, 7), (300, 4000, 0, 700))
        rows, singles = dotted_sum_rows(Float64, lengths), dotted_sum_rows(Float32, lengths)
        k = prepare_nonallocating(F.squared_rows, rows, 0.3)
        @test occursin("_plate_broadcast_sum", string(code_expr(k)))
        # Of the three sums only the one without an own method.
        own = prepare_nonallocating(F.own_sums, rows, 0.3)
        @test count("_plate_broadcast_sum", string(code_expr(own))) == 1
        far = prepare_nonallocating(F.far_sums, filter(!isempty, rows), 0.3)
        @test count("_plate_broadcast_sum", string(code_expr(far))) == 2
        @test dotted_sum_bytes(k, (rows, 0.3)) == 0
        powered = prepare_nonallocating(F.powered_rows, rows, 0.3)
        @test occursin("_plate_broadcast_sum", string(code_expr(powered)))
        @test dotted_sum_bytes(powered, (rows, 0.3)) == 0
        m = zeros(5)
        equal = [r[1:5] for r in (rows[2], rows[4])]
        @test dotted_sum_bytes(prepare_nonallocating(F.shared_mean, equal, m), (equal, m)) == 0
        # The vector of the cells' values is the caller's.
        cells = dotted_sum_bytes(x -> similar(x, Float64), (rows,))
        for (spec, args) in ((F.two_sums, (rows, 0.3, 0.7)), (F.count_above, (filter(!isempty, rows), 0.3)), (F.squared_singles, (singles, 0.3f0)))
            @test dotted_sum_bytes(prepare_nonallocating(spec, args...), args) <= cells
        end
    end
end

@testset "the gradient of a dotted sum in a cell" begin
    F = CellDottedSumFixture
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    bytes = Int[]
    for n in (20, 400)
        rows, m = dotted_sum_rows(Float64, (n, n, n)), [0.1 * sin(i) for i in 1:n]
        for make in (prepare, spec -> prepare_nonallocating(spec, rows, m))
            k = make(F.shared_mean)
            ad = prepare_ad(k, backend, rows, m; active = :m)
            value, slope = ad_value_and_gradient(ad, rows, m)
            @test value ≈ sum(sum(abs2, r .- m) for r in rows) rtol = 1e-13
            @test slope ≈ -2 .* sum(r .- m for r in rows) rtol = 1e-12
            e = [Float64(i == 3) for i in 1:n]
            @test slope[3] ≈ (k(rows, m .+ 1e-5 .* e) - k(rows, m .- 1e-5 .* e)) / 2e-5 rtol = 1e-6
            make === prepare || push!(bytes, (g = similar(m); ad_value_and_gradient!(ad, g, rows, m); @allocated ad_value_and_gradient!(ad, g, rows, m)))
        end
        ragged = dotted_sum_rows(Float64, (n, 0, 2n, 1))
        k = prepare_nonallocating(F.squared_rows, ragged, 0.3)
        ad = prepare_ad(k, backend, ragged, 0.3; active = :a)
        powered = prepare_nonallocating(F.powered_rows, ragged, 0.3)
        @test ad_gradient(prepare_ad(powered, backend, ragged, 0.3; active = :a), ragged, 0.3) ≈
            -2 * sum(sum(x .- 0.3) for x in ragged) rtol = 1e-12
        # The same preparation over rows that grow and shrink, with a call of the
        # kernel in between.
        for lengths in ((n, 0, 2n, 1), (1, 2), (3n, 5), (2, 4n, 0))
            r, other = dotted_sum_rows(Float64, lengths), dotted_sum_rows(Float64, reverse(lengths) .+ 9)
            for _ in 1:2
                @test ad_gradient(ad, r, 0.3) ≈ -2 * sum(sum(x .- 0.3) for x in r) rtol = 1e-12
                @test dotted_sum_near(k(other, 0.3), sum([sum(abs2, x .- 0.3) for x in other]))
            end
        end
    end
    # No byte more for longer rows. Where every index is checked, as under `Pkg.test`,
    # that holds on Julia 1.10 and not on 1.12: there the bytes grow with the rows' length.
    (VERSION >= v"1.11" && Base.JLOptions().check_bounds == 1) || @test bytes[1] == bytes[2]
end
