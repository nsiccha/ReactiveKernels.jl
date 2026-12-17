module PlateHoistRedefinitionTests
# A plate invariant computed above the loop past the cell's own work keeps the
# first cell's order where that work was pure and nonthrowing when the plate was
# lowered. Methods defined afterwards are what Julia compiles the plate with:
# where the work then has an effect or throws, an error of the invariant still
# comes after the first cell's work (todo 0d1nbk3). Each kernel is compared
# with the same cell written in plain Julia, one cell after another.
using ReactiveKernels, Test, DifferentiationInterface, Enzyme
const RK = ReactiveKernels

const TRACE = Symbol[]
function outcome(f)
    empty!(TRACE)
    result = try
        (:value, f())
    catch e
        (:error, typeof(e))
    end
    (; result, trace = copy(TRACE))
end
same(a, b) = a.trace == b.trace && a.result[1] === b.result[1] &&
    (a.result[1] === :error ? a.result[2] === b.result[2] : a.result[2] ≈ b.result[2])
reference(cell, y, t) = sum((cell(yi, t) for yi in y); init = 0.0)

shifted(x) = x + 1.0
@kernel revised(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        x = shifted(yi)
        scale = log(t)
        x * scale
    end
    total::Float64 = sum(cells)
end
revised_cell(yi, t) = shifted(yi) * log(t)

checked(x) = x + 1.0
@kernel rechecked(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        x = checked(yi)
        scale = log(t)
        x * scale
    end
    total::Float64 = sum(cells)
end
rechecked_cell(yi, t) = checked(yi) * log(t)

# Work that stays pure: the guard folds away when Julia compiles the plate,
# so the plate runs as it would without it (todo 0d1nbk3 accepts no slowdown).
@kernel standardized(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    cells = plate(y) do yi
        z = (yi - mu) / sigma
        -0.5 * z * z - log(sigma)
    end
    total::Float64 = sum(cells)
end
standardized_cell(yi, mu, sigma) = (z = (yi - mu) / sigma; -0.5 * z * z - log(sigma))

const REVISED = prepare(revised)
const RECHECKED = prepare(rechecked)
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const CASES = [(y, t) for t in (-0.5, 2.0)
               for y in (Float64[], [1.0], [1.0, 2.0], [-1.0, 2.0])]

@testset "a guard over work proven pure compiles to nothing" begin
    k = prepare(standardized; want = :total)
    y = [0.5, 1.5, 2.5]
    @test k(y, 0.3, 1.7) ≈ sum(standardized_cell(yi, 0.3, 1.7) for yi in y)
    @test_throws DomainError k(y, 0.3, -1.7)
    @test occursin("_plate_hoist_guard", string(code_expr(k)))
    typed = string(only(code_typed(k, Tuple{Vector{Float64},Float64,Float64}; optimize = true)))
    @test !occursin("_plate_hoist_guarded", typed)
end

@testset "before a method changes, the plate keeps its order" begin
    for (y, t) in CASES
        @test same(outcome(() -> REVISED(y, t)), outcome(() -> reference(revised_cell, y, t)))
        @test same(outcome(() -> RECHECKED(y, t)), outcome(() -> reference(rechecked_cell, y, t)))
    end
    ad = prepare_ad(REVISED, BACKEND, [1.0, 2.0], 2.0; active = :t)
    value, slope = ad_value_and_gradient(ad, [1.0, 2.0], 2.0)
    @test value ≈ 5 * log(2.0)
    @test slope ≈ 5 / 2.0
end

# The work gains an effect, or an error, after preparation.
shifted(x::Float64) = (push!(TRACE, :shifted); x + 1.0)
checked(x::Float64) = x < 0.0 ? throw(ArgumentError("negative row")) : x + 1.0

@testset "a method added after preparation keeps the first cell's order" begin
    for (y, t) in CASES
        @test same(outcome(() -> REVISED(y, t)), outcome(() -> reference(revised_cell, y, t)))
        @test same(outcome(() -> RECHECKED(y, t)), outcome(() -> reference(rechecked_cell, y, t)))
    end
    # The work runs once per cell.
    @test outcome(() -> REVISED([1.0, 2.0], -0.5)) ==
          (; result = (:error, DomainError), trace = [:shifted])
    @test outcome(() -> REVISED([1.0, 2.0], 2.0)).trace == [:shifted, :shifted]
    @test outcome(() -> RECHECKED([-1.0, 2.0], -0.5)).result == (:error, ArgumentError)
    ad = prepare_ad(RECHECKED, BACKEND, [1.0, 2.0], 2.0; active = :t)
    value, slope = ad_value_and_gradient(ad, [1.0, 2.0], 2.0)
    @test value ≈ 5 * log(2.0)
    @test slope ≈ 5 / 2.0
end
end
