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

# Work that may throw when the plate is lowered: the first cell runs it once
# ahead of the loop, the shared work after it, and the loop runs it again. That
# is unobservable only while the work has no effect.
limited(x) = x < -5.0 ? throw(ArgumentError("low row")) : x + 1.0
@kernel prologue(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        x = limited(yi)
        scale = log(t)
        x * scale
    end
    total::Float64 = sum(cells)
end
prologue_cell(yi, t) = limited(yi) * log(t)

# The same in a cell that holds a plate.
nested_limited(x) = x < -5.0 ? throw(ArgumentError("low row")) : x + 1.0
@kernel nested_prologue(y::Vector{Float64}, t::Float64, w::Vector{Float64}) = begin
    cells = plate(y) do yi
        x = nested_limited(yi)
        scale = log(t)
        inner = plate(w) do wi
            wi * x
        end
        scale * sum(inner)
    end
    total::Float64 = sum(cells)
end
nested_prologue_cell(yi, t) = nested_limited(yi) * log(t) * 4.0

# The guarded plate belongs to a kernel that another plate's cell calls, behind
# operations of the outer cell, so its operations have other positions there.
embedded_shifted(x) = x + 1.0
embedded_limited(x) = x < -5.0 ? throw(ArgumentError("low row")) : x + 1.0
doubled(x) = x * 2.0
raised(x) = x + 3.0
shared_log(t) = log(t)
for (cell, outer, work) in ((:shifted_rows, :embedded_moved, :embedded_shifted),
                            (:limited_rows, :embedded_late, :embedded_limited))
    @eval @kernel $cell(xs::Vector{Float64}, b::Float64) = begin
        inner = plate(xs) do xi
            x = $work(xi)
            scale = shared_log(b)
            x * scale
        end
        out::Float64 = sum(inner)
    end
    @eval @kernel $outer(groups::Vector{Vector{Float64}}, t::Vector{Float64}) = begin
        cells = plate(groups, t) do xs, ti
            a::Float64 = doubled(ti)
            b::Float64 = raised(a)
            row = $cell(xs, b)
            row * b
        end
        total::Float64 = sum(cells)
    end
end
embedded_reference(work, groups, t) = sum(zip(groups, t)) do (xs, ti)
    b = raised(doubled(ti))
    sum(work(xi) * shared_log(b) for xi in xs) * b
end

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
const PROLOGUE = prepare(prologue; want = :total)
const NESTED_PROLOGUE = prepare(nested_prologue; want = :total)
const EMBEDDED = ((prepare(embedded_moved; want = :total), embedded_shifted),
                  (prepare(embedded_late; want = :total), embedded_limited))
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const CASES = [(y, t) for t in (-0.5, 2.0)
               for y in (Float64[], [1.0], [1.0, 2.0], [-1.0, 2.0])]
const WEIGHTS = [1.0, 3.0]
function prologue_order()
    for (y, t) in [CASES; [([-9.0, 2.0], t) for t in (-0.5, 2.0)]]
        @test same(outcome(() -> PROLOGUE(y, t)), outcome(() -> reference(prologue_cell, y, t)))
        @test same(outcome(() -> NESTED_PROLOGUE(y, t, WEIGHTS)),
                   outcome(() -> reference(nested_prologue_cell, y, t)))
    end
    groups = [[1.0, 2.0], [3.0, 4.0]]
    for (kernel, work) in EMBEDDED, t in ([1.0, 2.0], [1.0, -9.0], [-9.0, 1.0])
        @test same(outcome(() -> kernel(groups, t)),
                   outcome(() -> embedded_reference(work, groups, t)))
    end
end

@testset "a guard over work proven pure compiles to nothing" begin
    k = prepare(standardized; want = :total)
    y = [0.5, 1.5, 2.5]
    @test k(y, 0.3, 1.7) ≈ sum(standardized_cell(yi, 0.3, 1.7) for yi in y)
    @test_throws DomainError k(y, 0.3, -1.7)
    @test occursin("_plate_hoist_guard", string(code_expr(k)))
    typed = string(only(code_typed(k, Tuple{Vector{Float64},Float64,Float64}; optimize = true)))
    @test !occursin("_plate_hoist_guarded", typed)
end

@testset "work the first cell repeats, proven free of effects, needs no guard" begin
    for (k, T) in ((PROLOGUE, Tuple{Vector{Float64},Float64}),
                   (NESTED_PROLOGUE, Tuple{Vector{Float64},Float64,Vector{Float64}}),
                   (last(EMBEDDED)[1], Tuple{Vector{Vector{Float64}},Vector{Float64}}))
        @test occursin("_plate_first_cell_ahead", string(code_expr(k)))
        typed = string(only(code_typed(k, T; optimize = true)))
        @test !occursin("_plate_first_cell_repeatable", typed)
        @test !occursin("_plate_hoist_guarded", typed)
    end
end

@testset "before a method changes, the plate keeps its order" begin
    prologue_order()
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
limited(x::Float64) = (push!(TRACE, :limited); x + 1.0)
nested_limited(x::Float64) = (push!(TRACE, :nested); x + 1.0)
embedded_shifted(x::Float64) = (push!(TRACE, :embedded); x + 1.0)
embedded_limited(x::Float64) = (push!(TRACE, :embedded); x + 1.0)

@testset "a method added after preparation keeps the first cell's order" begin
    prologue_order()
    # The first cell's work still runs once.
    @test outcome(() -> PROLOGUE([1.0, 2.0], 2.0)).trace == [:limited, :limited]
    @test outcome(() -> NESTED_PROLOGUE([1.0, 2.0], 2.0, WEIGHTS)).trace == [:nested, :nested]
    @test outcome(() -> PROLOGUE([1.0, 2.0], -0.5)) ==
          (; result = (:error, DomainError), trace = [:limited])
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

# A gradient follows a new method as its kernel does. Enzyme infers a kernel in a
# generator, and a query whose code held up to a numbered world only left that
# code without edges there: from Julia 1.12 a prepared gradient went on with the
# methods it was prepared with (snag `stale-gradient-a-67e3066a`). Each cell
# below asks another query; the last one's condition reads a type.
located(m) = 2m
@kernel located_factor(u::Vector{Float64}, y::Vector{Float64}) = begin
    l = located(u[1])
    total = sum(plate(y, Ref(l)) do yi, li
        -(yi - 1.5 * li)^2 / 2 * exp(li / 10)
    end)
end
located_factor_cell(l, yi) = -(yi - 1.5 * l)^2 / 2 * exp(l / 10)
@kernel located_broadcast(u::Vector{Float64}, y::Vector{Float64}) = begin
    l = located(u[1])
    squares = (y .- l) .^ 2
    total = sum(plate(y, squares) do yi, si
        yi * l - si
    end)
end
located_broadcast_cell(l, yi) = yi * l - (yi - l)^2
@kernel located_branch(u::Vector{Float64}, y::Vector{Float64}) = begin
    l = located(u[1])
    total = sum(plate(y) do yi
        l > 1.0 ? -(yi - l)^2 * exp(l / 10) : yi * l
    end)
end
@kernel located_type(u::Vector{Float64}, y::Vector{Float64}, T) = begin
    l = located(u[1])
    total = sum(plate(y) do yi
        T === Float64 ? -(yi - l)^2 * exp(l / 10) : yi * l
    end)
end
located_branch_cell(l, yi) = -(yi - l)^2 * exp(l / 10)

const LOCATED_DATA = [0.3, -0.1, 0.5]
const LOCATED = map(((located_factor, located_factor_cell, ()),
                     (located_broadcast, located_broadcast_cell, ()),
                     (located_branch, located_branch_cell, ()),
                     (located_type, located_branch_cell, (Float64,)))) do (spec, cell, more)
    kernel = prepare(spec)
    prepared(k) = prepare_ad(k, BACKEND, [0.4], LOCATED_DATA, more...; active = :u)
    (; kernel, cell, more, prepared, ad = prepared(kernel))
end
# Registered Enzyme goes on with the old method on Julia 1.10 without any kernel, and Enzyme's
# `dogfood` line does not. So the checks below first ask Enzyme alone.
located_square(u) = located(u[1])^2
function enzyme_follows(factor)
    u, du = [2.0], [0.0]
    Enzyme.autodiff(Enzyme.Reverse, located_square, Enzyme.Active, Enzyme.Duplicated(u, du))
    only(du) ≈ 2 * factor^2 * only(u)
end
function gradients_follow(factor)
    kept = !enzyme_follows(factor)
    for (; kernel, cell, more, prepared, ad) in LOCATED
        expected(u) = sum(cell(factor * u, yi) for yi in LOCATED_DATA)
        slope = (expected(2 + 1e-5) - expected(2 - 1e-5)) / 2e-5
        @test kernel([2.0], LOCATED_DATA, more...) ≈ expected(2.0)
        for gradient in (ad, prepared(kernel))
            value, du = ad_value_and_gradient(gradient, [2.0], LOCATED_DATA, more...)
            follows = isapprox(value, expected(2.0)) && isapprox(only(du), slope; rtol = 1e-7)
            @test follows broken = kept && !follows
        end
    end
end

@testset "a prepared gradient, before a method changes" begin
    gradients_follow(2)
end
located(m) = 3m
@testset "a prepared gradient runs the method defined after it" begin
    gradients_follow(3)
end

# Where a query found no method, the first one that matches ends its answer.
function awaited end
const AWAITED = Base.broadcasted(awaited, LOCATED_DATA)
const AWAITED_BEFORE = RK._cell_broadcast_composable(AWAITED)
awaited(x::Float64) = x * x + 1.0
@testset "a query asks again once a method matches" begin
    @test !AWAITED_BEFORE
    @test RK._cell_broadcast_composable(AWAITED)
end
end
