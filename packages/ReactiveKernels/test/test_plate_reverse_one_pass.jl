module PlateReverseOnePassTests
using ReactiveKernels, ReactiveKernelsPPL, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme, SecondOrder
import Enzyme
const RK = ReactiveKernels

# The generated sweep's two schedules must agree. `Val(false)` adds the seed's
# cotangents into the shadows as given (two passes); `Val(true)` also returns
# the value and may add unscaled partials into a zeroed owned buffer, scaling
# it once after the loop (one pass, `_PR_WANT_VALUE`). A factored read must
# not scale another read's contributions to the same shadow.

# A hand-built program `(x, s) -> total` (as `test_plate_reverse_direct_reads.jl`
# builds them): `cells` lists one cell loop per entry, each a vector of
# densities of the read `v` (or `v1`, `v2` through two prepared aliases of x).
function program(cells; aliases = false)
    prefix = Any[:(raw = Base.broadcastable(x)),
        :(prepared = Base.Broadcast.preprocess(nothing, raw)),
        :(total = $(GlobalRef(RK, :_plate_total_seed))(Float64, 0.0))]
    aliases && push!(prefix, :(again = Base.Broadcast.preprocess(nothing, raw)))
    read(p) = Expr(:call, GlobalRef(Base.Broadcast, :_broadcast_getindex), p, :index)
    loops = Any[]
    for density in cells
        body = Expr(:block, :(index = Base.CartesianIndex(linear)), :(v1 = $(read(:prepared))))
        aliases && push!(body.args, :(v2 = $(read(:again))))
        push!(body.args, :(term = $density),
              :(total = $(GlobalRef(RK, :_plate_total_add))(total, term)))
        push!(loops, macroexpand(RK, Expr(:macrocall, GlobalRef(Base, Symbol("@simd")),
            LineNumberNode(0), Expr(:for, :(linear = Base.eachindex(x)), body))))
    end
    Expr(:function, Expr(:tuple, :x, :s), Expr(:block, prefix..., loops..., :total))
end

@testset "quotient values and seeded cotangents across the floating-point range" begin
    divop = GlobalRef(Base, :/)
    function quotient_sweep(op)
        # Checked source boundaries may retain identity calls on both sides
        # of arithmetic. They preserve the value and its exponent range.
        numerator = op === identity ? :(Base.identity(v1)) : :v1
        q = :($divop($numerator, s))
        ast = program([Expr(:call, GlobalRef(Base, nameof(op)), q)])
        RK.compile(first(RK._pr_program_reverse(ast, [:x, :s], RK, Dict{Symbol,Any}())))
    end

    for (op, slope) in ((abs2, z -> 2z), (sin, cos), (identity, one))
        sweep = quotient_sweep(op)
        for (x, d, seed) in (([1e250], 1e100, 1.0),
                             ([0.0, 1e-313], 1e-310, 1.0),
                             ([0.0, 1e-313], -1e-310, -0.5),
                             ([2.0, -0.5], -0.75, 2.0),
                             ([0.25, 1.0], Inf, 1.0),
                             (Float32[0, 1f-38], 1f-40, 1e-100),
                             (Float64[], 0.0, 1.0))
            q = x ./ d
            # Form each product in a wider exponent range before rounding to
            # the gradient's Float64 destination. The primal uses native /.
            dy = BigFloat(seed) .* BigFloat.(slope.(q))
            gx = Float64.(dy ./ BigFloat(d))
            gd = Float64(-sum(dy .* BigFloat.(q) ./ BigFloat(d); init = big"0.0"))
            for want in (false, true)
                dx = zeros(length(x))
                value, ds = sweep(x, d, seed, Val(want), dx)
                want && @test value ≈ sum(op, q; init = 0.0)
                tolerance = eltype(x) === Float32 ? 5e-7 : 1e-13
                @test all(isapprox.(dx, gx; rtol = tolerance, atol = 0.0))
                @test isapprox(ds, gd; rtol = tolerance, atol = 0.0)
            end
        end
    end

    linear = quotient_sweep(identity)
    # Adjacent rounding boundaries where multiplication by inv(d) changes
    # whether the quotient or its divisor cotangent is finite.
    for (x, d) in ((0x1.f335084b9e1fcp+1023, 0x1.f335084b9e1fdp-1),
                   (0x1.77ee5e8d806e2p+1023, 0x1.77ee5e8d806e2p-1),
                   (0x1.8368cae763e03p+1023, 0x1.bd5e79a7c1822p-1))
        dx = zeros(1)
        value, ds = linear([x], d, 1.0, Val(true), dx)
        @test value == x / d
        @test ds == -(x / d) / d
    end
    # Mutating the same bound storage must recheck its range on the next call.
    x, dx = [1.0], zeros(1)
    d = 0x1.bd5e79a7c1822p-1
    linear(x, d, 1.0, Val(true), dx)
    x[1] = 0x1.8368cae763e03p+1023
    fill!(dx, 0)
    value, ds = linear(x, d, 1.0, Val(true), dx)
    @test value == x[1] / d
    @test ds == -value / d

    # The final shared cotangent is representable, even when an individual
    # row or the partial sum of the first two rows exceeds Float64.
    for (x, d) in (([1e100, -1e100], 1e-150), ([1.0, 1.0, -1.0], 1e-154))
        expected = Float64(-sum(BigFloat.(x ./ d)) / BigFloat(d))
        for want in (false, true)
            dx = zeros(length(x))
            value, ds = linear(x, d, 1.0, Val(want), dx)
            want && @test value ≈ sum(x ./ d)
            @test all(≈(1 / d), dx)
            @test ds ≈ expected
        end
    end

    # The original cell order cancels to a finite result even though
    # multiplying the seed into the first two numerators would overflow.
    d, seed = 1e300, floatmax(Float64)
    for want in (false, true)
        x = [2d, 2d, -2d]
        dx = zeros(3)
        value, ds = linear(x, d, seed, Val(want), dx)
        want && @test value ≈ 2.0
        @test all(≈(seed / d), dx)
        @test ds ≈ -2 * (seed / d)
    end
end

@testset "distinct incoming terms exceed the exponent range before division" begin
    divide, add, multiply, square = (GlobalRef(Base, f) for f in (:/, :+, :*, :abs2))
    ast = program([quote
        z = $divide(v1, s)
        $add($multiply(a, $square(z)), $multiply(b, z))
    end])
    append!(ast.args[1].args, (:a, :b))
    sweep = RK.compile(first(RK._pr_program_reverse(ast, [:x, :s], RK, Dict{Symbol,Any}())))
    x, d, seed = [1e300], 1e250, 1e300
    a, b = 1.0, 2.0
    q = BigFloat(only(x)) / BigFloat(d)
    dy = BigFloat(seed) * (2a * q + b)
    for want in (false, true)
        dx = zeros(1)
        value, dd = sweep(x, d, a, b, seed, Val(want), dx)
        want && @test value ≈ Float64(a * q^2 + b * q)
        @test only(dx) ≈ Float64(dy / d)
        @test dd ≈ Float64(-dy * q / d)
    end
end

const MUL, ADD, SIN = GlobalRef(Base, :*), GlobalRef(Base, :+), GlobalRef(Base, :sin)
# The two loops of `program(cells)` in the arms of `if 0 < s`, as the native
# lowering puts a cell loop's direct and extruded copies: one call runs one.
function arms_program(cells)
    ast = program(cells)
    stmts = ast.args[2].args
    condition = Expr(:call, GlobalRef(Base, :<), 0.0, :s)
    ast.args[2] = Expr(:block, stmts[1:end-3]...,
        Expr(:if, condition, Expr(:block, stmts[end-2]), Expr(:block, stmts[end-1])), stmts[end])
    ast
end
# name => (program, value, ∂x, ∂s, whether a read factors through its buffer)
const PROGRAMS = [
    # s · v: the read's partial is invariant, s's is the read (deferred to a
    # per-group product through the buffer).
    "one loop" => (program([:($MUL(s, v1))]),
        (x, s) -> s * sum(x; init = 0.0), (x, s) -> fill(s, length(x)),
        (x, s) -> sum(x; init = 0.0), true),
    # Two cotangent terms reach one read. Select the ordinary per-cell sum
    # before extracting a single factored term.
    "one read with two terms" => (program([:($ADD($MUL(s, v1), $SIN(v1)))]),
        (x, s) -> s * sum(x; init = 0.0) + sum(sin, x; init = 0.0),
        (x, s) -> s .+ cos.(x), (x, s) -> sum(x; init = 0.0), false),
    # The same operand in two cell loops of one program.
    "two loops" => (program([:($MUL(s, v1)), :($SIN(v1))]),
        (x, s) -> s * sum(x; init = 0.0) + sum(sin, x; init = 0.0),
        (x, s) -> s .+ cos.(x), (x, s) -> sum(x; init = 0.0), false),
    # Two prepared aliases of the same operand in one cell.
    "two aliases" => (program([:($ADD($MUL(s, v1), $SIN(v2)))]; aliases = true),
        (x, s) -> s * sum(x; init = 0.0) + sum(sin, x; init = 0.0),
        (x, s) -> s .+ cos.(x), (x, s) -> sum(x; init = 0.0), false),
    # The same operand in two loops in exclusive arms: each still factors.
    "exclusive arms" => (arms_program([:($MUL(s, v1)), :($SIN(v1))]),
        (x, s) -> 0 < s ? s * sum(x; init = 0.0) : sum(sin, x; init = 0.0),
        (x, s) -> 0 < s ? fill(s, length(x)) : cos.(x),
        (x, s) -> 0 < s ? sum(x; init = 0.0) : 0.0, true),
]

# The cotangent of the gathered operand's parent: each cell's into its group.
function scatter(g, c, n)
    out = zeros(n)
    for (i, j) in enumerate(g)
        out[j] += c[i]
    end
    out
end

@testset "one-pass and two-pass sweeps agree: $name" for (name, (ast, value, dx, ds, factors)) in PROGRAMS
    rexpr, scalar, batched = RK._pr_program_reverse(ast, [:x, :s], RK, Dict{Symbol,Any}())
    @test scalar == [:s]
    @test batched == [:x]
    @test occursin("_pr_scale_buffer!", string(rexpr)) == factors
    primal, reverse = RK.compile(ast), RK.compile(rexpr)
    for n in (0, 3, 200), s in (-0.6, 0.0, 0.6), ȳ in (0.0, 1.7)
        # A plain operand: its own storage is the buffer.
        x = [0.4 * sin(i) for i in 1:n]
        @test primal(x, s) ≈ value(x, s)
        given = zeros(n)
        _, s̄ = reverse(x, s, ȳ, Val(false), given)
        @test given ≈ ȳ .* dx(x, s)
        @test s̄ ≈ ȳ * ds(x, s)
        owned = zeros(n)
        v, s̄ = reverse(x, s, ȳ, Val(true), owned)
        @test v ≈ value(x, s)
        @test owned ≈ given
        @test s̄ ≈ ȳ * ds(x, s)
        # A gathered operand `view(z, g)`: repeated groups, and a last group
        # no cell reads (its buffer entry stays zero).
        J = max(n ÷ 7, 1) + 1
        z = [0.3 * cos(j) for j in 1:J]
        g = [mod1(3i, J - 1) for i in 1:n]
        x = view(z, g)
        expected = scatter(g, ȳ .* dx(collect(x), s), J)
        given = zeros(J)
        _, s̄ = reverse(x, s, ȳ, Val(false), view(given, g))
        @test given ≈ expected
        @test s̄ ≈ ȳ * ds(collect(x), s)
        buffer = view(zeros(J), g)
        v, s̄ = reverse(x, s, ȳ, Val(true), buffer)
        @test v ≈ value(collect(x), s)
        @test parent(buffer) ≈ expected
        @test parent(buffer)[J] == 0.0
        @test s̄ ≈ ȳ * ds(collect(x), s)
    end
end

# Which views can take one pass, on types: an index vector may repeat groups; a
# unit range repeats none (its buffer is never shorter than its cells).
@testset "one-pass eligibility by index type" begin
    z = zeros(5)
    @test RK._pr_gather_value(typeof(view(z, [1, 2, 2])))
    @test !RK._pr_gather_value(typeof(view(z, 2:4)))
    @test !RK._pr_gather_value(typeof(view(z, Base.OneTo(3))))
    @test !RK._pr_gather_value(typeof(z))
end

# The primal picks the rule per call: one pass for a gathered operand with at
# least `_PR_ONE_PASS_MIN_CELLS` cells and a shorter parent, the plate's own
# program otherwise (an identity gather on a small plate, as RKPPL's
# `b[axes(n, 1)]`, or a parent as long as the plate), which the backend
# differentiates. Gradients through Enzyme agree either way.
seeded(rule, x, s, ȳ) = ȳ * rule(x, s)
@testset "one pass is chosen per call: $name, $n cells, parent of $J" for
        (name, (ast, value, dx, ds, _)) in PROGRAMS[1:2],
        (n, J, onepass) in ((0, 5, false), (40, 8, false), (200, 30, true),
                           (200, 250, false), (21, 21, false))
    rexpr, scalar, batched = RK._pr_program_reverse(ast, [:x, :s], RK, Dict{Symbol,Any}())
    primal, reverse = RK.compile(ast), RK.compile(rexpr)
    rule = RK._PlateSumRule{(2,),(1,),typeof(primal),typeof(reverse)}(primal, reverse)
    z = [0.3 * cos(j) for j in 1:J]
    g = n == J ? collect(1:n) : [mod1(3i, J) for i in 1:n]
    x = view(z, g)
    target = RK._pr_rule_target(rule, (x, 0.6))
    @test onepass ? target isa RK._PlateSumRuleOnePass : target === primal
    @test RK._pr_rule_target(rule, (collect(x), 0.6)) === primal
    @test RK._pr_rule_target(rule, (view(zeros(n + 3), 2:n+1), 0.6)) === primal
    @test rule(x, 0.6) ≈ value(x, 0.6)
    dz = zeros(J)
    cot = first(Enzyme.autodiff(Enzyme.Reverse, seeded, Enzyme.Active, Enzyme.Const(rule),
        Enzyme.Duplicated(x, view(dz, g)), Enzyme.Active(0.6), Enzyme.Const(1.7)))
    @test dz ≈ scatter(g, 1.7 .* dx(x, 0.6), J)
    @test cot[3] ≈ 1.7 * ds(x, 0.6)
end

# A first-cell loop iterates its cells as written: a one-axis plate's as
# `CartesianIndex`es, whose storage checks read the linear range they address.
@testset "a one-axis plate's cells address their linear range" begin
    cells = RK._plate_cells(CartesianIndices((5,)))
    @test eltype(collect(cells)) == CartesianIndex{1}
    @test RK._pr_linear_cells(cells) === Base.OneTo(5)
    @test RK._pr_spans_all(RK._pr_linear_cells(cells), zeros(5), 2.0)
    @test !RK._pr_spans_all(cells, zeros(5))
    grid = RK._plate_cells(CartesianIndices((2, 3)))
    @test RK._pr_linear_cells(grid) === grid
end

# The original public preparation reproducer, without a diagnostic adapter or
# generator hook. Reuse each preparation with changed values and lengths.
@kernel gathered_fanout(z::Vector{Float64}, groups::Vector{Int}, s::Float64) = begin
    terms = plate(z[groups]) do v
        s * v + sin(v)
    end
    total::Float64 = sum(terms)
    return total
end

structure(x) = (1, 0)
structure(x::RK._PlateProgram) = structure(x.ast)
structure(x::RK._PlateCall) = structure(RK._program_expression(x.program))
structure(x::RK._PlateSumRule) = structure(x.program) .+ structure(x.reverse)
function structure(x::Expr)
    children = map(structure, x.args)
    (1 + sum(first, children; init = 0),
     (x.head in (:for, :while)) + sum(last, children; init = 0))
end

@testset "gathered read fan-out through public ordinary Reverse" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    z0 = [0.3 * cos(j) for j in 1:30]
    groups0 = [mod1(3i, 29) for i in 1:200]
    for enabled in (false, true)
        q, shape = with_plate_reverse(enabled) do
            k = prepare_nonallocating(gathered_fanout, z0, groups0, 0.6)
            # The program a preparation builds: rules are installed for one.
            ast = RK._program_expression(first(RK._pr_collecting_marks(RK._PlateRuleMark[]) do
                RK._ad_na_program(k, (1,), (z0, groups0, 0.6))
            end))
            prepare_ad(k, backend, z0, groups0, 0.6; active = :z), structure(ast)
        end
        for (n, J) in ((0, 5), (40, 8), (200, 30), (200, 250), (2000, 71)), s in (-0.6, 0.0, 0.6)
            z = [0.2 * sin(j) for j in 1:J]
            groups = [mod1(3i, J - 1) for i in 1:n]
            before = deepcopy((z, groups))
            v, dz = ad_value_and_gradient!(q, zero(z), z, groups, s)
            @test v ≈ sum((s * z[j] + sin(z[j]) for j in groups); init = 0.0)
            @test dz ≈ scatter(groups, [s + cos(z[j]) for j in groups], J)
            @test dz[end] == 0.0
            @test (z, groups) == before
        end
        with_plate_reverse(enabled) do
            groups = [mod1(7i, 29) for i in 1:2000]
            k = prepare_nonallocating(gathered_fanout, z0, groups, 0.6)
            ast = RK._program_expression(first(RK._pr_collecting_marks(RK._PlateRuleMark[]) do
                RK._ad_na_program(k, (1,), (z0, groups, 0.6))
            end))
            @test structure(ast) == shape
        end
    end
end

# End to end: a grouped model whose plate reads `sd .* z[group]` (a gathered
# view) takes one pass from `_PR_ONE_PASS_MIN_CELLS` cells when its buffer (as
# long as `z`) is shorter than the plate, and two passes otherwise.
module OnePassModels
using ReactiveKernelsPPL
const grouped = @rkppl begin
    a ~ Normal(0, 5)
    sd ~ Exponential(1)
    sigma ~ Exponential(1)
    z[1:J] .~ Normal.(0, 1)
    mu = a .+ x .+ sd .* z[group]
    y .~ Normal.(mu, sigma)
end
end

@testset "one-pass grouped gradients, $n observations in $J groups" for (n, J) in
        ((40, 10), (600, 150), (600, 700))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    # The last group has no observation.
    group = [mod1(7i, J - 1) for i in 1:n]
    x = [0.3 * cos(i) for i in 1:n]
    y = [0.5 * sin(i) + 0.1 * group[i] / J for i in 1:n]
    plan = OnePassModels.grouped(; group, J, x) | (; y)
    built = build_kernel(plan)
    u = [0.1 * sin(i) for i in 1:built.layout.total]
    for nonallocating in (false, true)
        off = with_plate_reverse(false) do
            prepare_sampler(built, plan, u; backend, nonallocating)
        end
        on = with_plate_reverse(true) do
            prepare_sampler(built, plan, u; backend, nonallocating)
        end
        @test any(r -> last(r) == "rule", plate_reverse_report(on.kernel))
        # The likelihood's cells read `z[group]` as a gathered view, whose
        # declared type proves nothing about a cell: the late split takes the
        # plan's type of the view (`_plate_split_argument_type`), so
        # `log(sigma)` runs above the cell loop rather than at its first cell,
        # the faster gradient without the rule.
        @test !occursin("plate_first#", string(off.kernel.ast))
        for point in (u, u .+ 0.3, u .- 0.2)
            original = copy(point)
            g0, g1 = similar(point), similar(point)
            v0, _ = sampler_value_and_gradient!(off, g0, point)
            v1, _ = sampler_value_and_gradient!(on, g1, point)
            @test v1 ≈ v0 rtol = 1e-12
            @test g1 ≈ g0 rtol = 1e-10 atol = 1e-12
            @test point == original
        end
        # Witness of the schedule: one pass keeps a buffer as long as `z` (and
        # the scalars' cotangents) in the preparation's tape slot, which a
        # call in two passes leaves empty. More groups than observations: two
        # passes. Either way a warmed gradient no longer allocates the buffer.
        if nonallocating && n >= 128
            g = similar(u)
            sampler_value_and_gradient!(on, g, u)
            sampler_value_and_gradient!(off, g, u)
            slots = [c for caches in ReactiveKernels._ad_owned_storage(on.ad)
                     if caches isa Tuple for c in caches
                     if c isa ReactiveKernels._PlateTapeSlot]
            @test any(slot -> length(slot.tape) >= J, slots) == (J < n)
            @test all(slot -> isempty(slot.tape) || length(slot.tape) >= J, slots)
            @test (@allocated sampler_value_and_gradient!(on, g, u)) < 8J
            @test (@allocated sampler_value_and_gradient!(off, g, u)) < 8J
        end
    end
end

# Shared work that may throw (`log(sigma)`) behind cell work with an effect
# (`first_cell_log` counts its calls) stays at the first cell, inside the cell
# loop (`late_shared` of `_split_plate_invariants`). The generated reverse of a
# gathered plate computes it there too, after that cell's own work, which
# raises first; its adjoint sums over the cells.
const FIRST_CELL_CALLS = Ref(0)
first_cell_log(x) = (FIRST_CELL_CALLS[] += 1; log(x))
@kernel first_cell_shared(z::Vector{Float64}, groups::Vector{Int}, y::Vector{Float64},
                          sigma::Float64) = begin
    cells = plate(z[groups], y) do zi, yi
        ly = first_cell_log(yi)
        -0.5 * ((ly - zi) / sigma)^2 - log(sigma) - ly
    end
    total::Float64 = sum(cells)
    return total
end

@kernel unread_group(sd::Float64, z::Vector{Float64}, y::Vector{Float64}, g::Vector{Int}) = begin
    cells = plate(y, z[g]) do yi, zi
        t = sd * zi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
@testset "a group that no row reads adds nothing to a shared slope" begin
    y, g = [1.0 + k % 4 for k in 1:200], [isodd(k) ? 1 : 3 for k in 1:200]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    kernel = prepare(unread_group)
    ads = map((true, false)) do rule
        with_plate_reverse(() -> prepare_ad(kernel, backend, 0.7, [0.1, 0.2, 0.3], y, g; active = (:sd, :z)), rule)
    end
    @test with_plate_reverse(() -> plate_reverse_report(kernel, 1), true) == [:total => "rule"]
    (_, (right, _)) = ad_value_and_gradient(ads[2], 0.7, [0.1, 0.2, 0.3], y, g)
    for unread in (0.2, Inf, -Inf, NaN)
        z = [0.1, unread, 0.3]
        (value, (dsd, dz)), (other, (dsd2, dz2)) = map(ad -> ad_value_and_gradient(ad, 0.7, z, y, g), ads)
        @test value ≈ other rtol = 1e-13
        @test dsd ≈ dsd2 rtol = 1e-13
        @test dsd ≈ right rtol = 1e-13
        @test dz ≈ dz2 rtol = 1e-13
        @test dz[2] == 0
    end
    # A group that rows read keeps its value in the slope.
    for read in (-Inf, NaN)
        slopes = map(ad -> ad_value_and_gradient(ad, 0.7, [0.1, 0.2, read], y, g)[2][1], ads)
        @test isequal(slopes...)
    end
end

# `exp(sd * -Inf)` is zero and so is its cotangent: the group is read, the value
# is finite, and the slope is that of the other rows. Enzyme's own reverse gives
# `NaN` for `sd` here, so the slope is compared with the sum over the other rows
# and with a central difference. With `sd` alone active both reverses give `NaN`.
@kernel vanishing_group(sd::Float64, z::Vector{Float64}, y::Vector{Float64}, g::Vector{Int}) = begin
    cells = plate(y, z[g]) do yi, zi
        yi * exp(sd * zi)
    end
    total::Float64 = sum(cells)
    return total
end
@testset "a group with a cotangent of zero adds nothing to a shared slope" begin
    y, g, z = [1.0 + k % 4 for k in 1:200], [mod1(k, 3) for k in 1:200], [0.1, 0.2, -Inf]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    kernel = prepare(vanishing_group)
    @test with_plate_reverse(() -> plate_reverse_report(kernel, 1), true) == [:total => "rule"]
    ad = with_plate_reverse(() -> prepare_ad(kernel, backend, 0.7, z, y, g; active = (:sd, :z)), true)
    value, (dsd, dz) = ad_value_and_gradient(ad, 0.7, z, y, g)
    read = [k for k in 1:200 if g[k] != 3]
    @test value ≈ sum(y[k] * exp(0.7 * z[g[k]]) for k in read) rtol = 1e-13
    @test dsd ≈ sum(y[k] * z[g[k]] * exp(0.7 * z[g[k]]) for k in read) rtol = 1e-13
    @test dsd ≈ (kernel(0.7 + 1e-5, z, y, g) - kernel(0.7 - 1e-5, z, y, g)) / 2e-5 rtol = 1e-8
    @test dz[3] == 0
end

# Where the slopes of a group's rows cancel exactly, the sum that the sweep scales
# by `1 / s^2` is zero, but its tangent is not: the curvature is that of every row.
@kernel cancelling_groups(theta::Vector{Float64}, s::Float64, y::Vector{Float64}, g::Vector{Int}) = begin
    cells = plate(y, theta[g]) do yi, t
        -0.5 * abs2((yi - t) / s)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel cancelling_rows(theta::Vector{Float64}, s::Float64, y::Vector{Float64}, x::Vector{Float64}) = begin
    slope::Float64 = theta[1]
    cells = plate(y, x) do yi, xi
        -0.5 * abs2((yi - exp(slope * xi)) / s)
    end
    total::Float64 = sum(cells)
    return total
end
# Counts with a log rate: this loop is vector code at `:vector`, one that divides by `s` is not.
@kernel cancelling_counts(theta::Vector{Float64}, y::Vector{Float64}, x::Vector{Float64}) = begin
    slope::Float64 = theta[1]
    cells = plate(y, x) do yi, xi
        t = slope * xi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# A divisor that differs from row to row: the slope of the shared numerator is a
# sum of quotients with its own accumulator.
@kernel cancelling_quotients(theta::Vector{Float64}, y::Vector{Float64}, x::Vector{Float64}) = begin
    slope::Float64 = theta[1]
    cells = plate(y, x) do yi, xi
        t = slope / xi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
@testset "a Hessian product keeps the curvature where a slope is exactly zero" begin
    second = SecondOrder(AutoEnzyme(; mode = Enzyme.Forward), AutoEnzyme(; mode = Enzyme.Reverse))
    n, s = 400, 1.5
    signs = [isodd(i) ? 1.0 : -1.0 for i in 1:n]
    g = [div(i - 1, 100) + 1 for i in 1:n]
    # Two rows with the same `x` and counts 0 and 2 cancel at a slope of zero,
    # exactly: every `x` is a multiple of 1/64.
    x, counts = [cld(i, 2) / 64 for i in 1:n], 1.0 .+ signs
    groups(t) = (fill(-100t / s^2, 4), fill(-100 / s^2, 4))
    rows(t) = (e = exp.(t .* x);
        ([sum((counts .- e) .* e .* x) / s^2], [sum((counts .- 2 .* e) .* e .* x .^ 2) / s^2]))
    regression(t) = (e = exp.(t .* x); ([sum((counts .- e) .* x)], [-sum(e .* x .^ 2)]))
    # Divisors that are powers of two, equal within a pair, cancel exactly too.
    powers = [2.0^(mod(cld(i, 2), 5) - 2) for i in 1:n]
    quotients(t) = (e = exp.(t ./ powers); ([sum((counts .- e) ./ powers)], [-sum(e ./ powers .^ 2)]))
    # Forced bounds checks keep the loop with `exp` scalar, and `:vector` then
    # leaves it to the ordinary reverse.
    checked = Base.JLOptions().check_bounds == 1
    for (kernel, data, size, reference, setting, sweep) in (
            (cancelling_groups, (s, signs, g), 4, groups, true, true),
            (cancelling_rows, (s, counts, x), 1, rows, true, true),
            (cancelling_counts, (counts, x), 1, regression, :vector, !checked),
            (cancelling_quotients, (counts, powers), 1, quotients, true, true))
        start, v = fill(0.3, size), [0.2 + 0.1j for j in 1:size]
        logs, ad = Test.collect_test_logs() do
            RK.with_bound_statistics(false) do
                with_plate_reverse(setting) do
                    prepare_ad_hvp(prepare_nonallocating(prepare(kernel), start, data...),
                                   second, (v,), start, data...; active = :theta)
                end
            end
        end
        slots = [c for caches in RK._ad_owned_storage(ad) if caches isa Tuple
                 for c in caches if c isa RK._PlateTapeSlot]
        # On Julia 1.10, Enzyme without the constant-store repair can refuse
        # the outer derivative. Require evidence of that refusal before
        # accepting an inline retry, and check its curvature below as well.
        refused = VERSION < v"1.11-" &&
            !(isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:constant_argument_stores)) &&
            any(log -> startswith(string(log.message), "The derivative threw while verifying plate rules") &&
                get(log.kwargs, :exception, nothing) isa Enzyme.Compiler.EnzymeRuntimeActivityError, logs)
        @test !isempty(slots) == (sweep && !refused)
        for t in (0.3, 0.0)
            gradient, (product,) = ad_gradient_and_hvp(ad, (v,), fill(t, size), data...)
            expected, curvature = reference(t)
            t == 0 && @test all(iszero, expected)
            @test gradient ≈ expected rtol = 1e-10 atol = 1e-10
            @test product ≈ curvature .* v rtol = 1e-10
        end
    end
end

@testset "shared work at the first cell of a gathered plate" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    function reference(z, groups, y, sigma)
        value, dz, ds = 0.0, zero(z), 0.0
        for (j, yi) in zip(groups, y)
            r = (log(yi) - z[j]) / sigma
            value += -0.5 * r^2 - log(sigma) - log(yi)
            dz[j] += r / sigma
            ds += r^2 / sigma - 1 / sigma
        end
        value, dz, ds
    end
    data(n, J) = ([0.3 * cos(j) for j in 1:J], [mod1(7i, J - 1) for i in 1:n],
                  [1.2 + 0.5 * sin(i) for i in 1:n])
    z0, groups0, y0 = data(300, 40)
    raised(f) = try f(); nothing catch e; e end
    for enabled in (false, true)
        k, q = with_plate_reverse(enabled) do
            k = prepare_nonallocating(first_cell_shared, z0, groups0, y0, 1.5)
            k, prepare_ad(k, backend, z0, groups0, y0, 1.5; active = (:z, :sigma))
        end
        @test occursin("plate_first#", string(k.ast))
        @test any(r -> last(r) == "rule", plate_reverse_report(k, (1, 4)))
        for (n, J) in ((0, 5), (40, 8), (300, 40), (2000, 71)), sigma in (1.5, 0.4)
            z, groups, y = data(n, J)
            value, dz, ds = reference(z, groups, y, sigma)
            v, (gz, gs) = ad_value_and_gradient(q, z, groups, y, sigma)
            @test v ≈ value rtol = 1e-12
            @test gz ≈ dz rtol = 1e-10 atol = 1e-12
            @test gs ≈ ds rtol = 1e-10 atol = 1e-12
            @test gz[end] == 0.0
            if (n, J) == (300, 40)
                # One pass keeps a buffer as long as `z` in the tape slot.
                slots = [c for t in RK._ad_owned_storage(q) if t isa Tuple for c in t
                         if c isa RK._PlateTapeSlot]
                @test any(slot -> length(slot.tape) >= J, slots) == enabled
                # The first cell's own work raises before the shared work, and
                # the shared work raises at the first cell, before the second
                # cell's own work.
                for (row, scale, raises) in ((1, -2.0, -1.0), (2, -2.0, -2.0), (2, 1.5, -1.0))
                    bad = copy(y); bad[row] = -1.0
                    for f in (() -> k(z, groups, bad, scale),
                              () -> ad_value_and_gradient(q, z, groups, bad, scale))
                        e = raised(f)
                        @test e isa DomainError && e.val == raises
                    end
                end
            end
        end
    end
end

# A lane partition of a gathered operand is a view of that view. Its buffer,
# like the whole plate's, has one entry per entry of the gathered storage.
@testset "a partition's composed gather addresses the gathered storage" begin
    z = [0.3cos(i) for i in 1:7]
    group = [mod1(3i, 7) for i in 1:40]
    lanes = [i for i in 1:40 if isodd(i)]
    inner = view(z, group)
    x = RK._lane_view(inner, lanes)
    @test RK._pr_gather_value(typeof(x))
    @test RK._pr_gather_root(x) === z
    @test RK._pr_gather_root(inner) === z
    # A parameter block of a flat vector is storage, not a gather. (Base's
    # `view` of a view would reindex into the flat vector instead.)
    block = view(collect(1.0:20.0), 4:10)
    @test RK._pr_gather_root(Base.SubArray(block, ([1, 3, 3],))) === block
    @test RK._pr_gather_root(block) === block
    slice = zeros(length(z))
    buffer = RK._pr_regather(slice, x)
    @test parentindices(buffer) === parentindices(x)
    @test RK._pr_gather_root(buffer) === slice
    buffer[3] += 2.0
    @test slice[group[lanes[3]]] == 2.0
    @test count(!iszero, slice) == 1

    # The grouped schedule takes such a call, and its gradient is the two-pass one.
    ast = program([:(s * v1)])
    rexpr, _, _ = RK._pr_program_reverse(ast, [:x, :s], RK, Dict{Symbol,Any}())
    primal, sweep = RK.compile(ast), RK.compile(rexpr)
    rule = RK._PlateSumRule{(2,),(1,),typeof(primal),typeof(sweep)}(primal, sweep)
    long = [mod1(3i, 7) for i in 1:600]
    half = collect(1:2:600)
    @test RK._pr_rule_target(rule, (RK._lane_view(view(z, long), half), 0.6)) isa
        RK._PlateSumRuleOnePass{(2,),(1,),typeof(rule),true}
    # Few cells of long storage stay inline.
    wide = view(collect(1.0:5000.0), [7, 9, 7])
    @test RK._pr_rule_target(rule, (wide, 0.6)) === primal
    for seed in (1.0, -0.4)
        lane = RK._lane_view(view(z, long), half)
        owned = RK._pr_regather(zeros(length(z)), lane)
        value, ds = sweep(lane, 0.6, seed, Val(true), owned)
        given = zeros(length(z))
        _, ds2 = sweep(lane, 0.6, seed, Val(false), RK._pr_regather(given, lane))
        @test value ≈ 0.6sum(lane)
        @test ds ≈ ds2 ≈ seed * sum(lane)
        @test RK._pr_gather_root(owned) ≈ given
    end
end

# A Normal-like cell, `-0.5 * (v / s)^2`: its value sums the squared quotient
# and so does the partial of the shared divisor. The bounded sweep keeps one
# sum for both; the exceptional sweep, whose partial sum carries an exponent,
# still adds the value's own.
# Whether a loop's partial sums or shadow additions read a quotient by a
# shared divisor (`x * shared_inverse`), directly, through an alias or through a
# cell temporary of the reverse (`_pr_f…`).
function reverse_reads_quotient(ast)
    defs = Dict{Symbol,Vector{Any}}()
    reverse_exprs = Any[]
    function visit(ex)
        ex isa Expr || return
        if ex.head === :(=) && ex.args[1] isa Symbol
            push!(get!(defs, ex.args[1], Any[]), ex.args[2])
            startswith(string(ex.args[1]), "_pr_sum") && push!(reverse_exprs, ex.args[2])
        elseif ex.head === :call && occursin("_pr_shadow_add!", string(ex.args[1]))
            append!(reverse_exprs, ex.args[2:end])
        end
        foreach(visit, ex.args)
    end
    visit(ast)
    quotients = Set{Symbol}(k for (k, vs) in defs
                            if any(v -> Meta.isexpr(v, :call) && occursin("shared_inverse", string(v)), vs))
    grown = true
    while grown
        grown = false
        for (k, vs) in defs
            (k in quotients || !any(v -> v isa Symbol && v in quotients, vs)) && continue
            push!(quotients, k); grown = true
        end
    end
    reads(e) = e isa Symbol ? (e in quotients ||
        startswith(string(e), "_pr_f") && any(reads, get(defs, e, Any[]))) :
        e isa Expr && any(reads, e.args)
    any(reads, reverse_exprs)
end

@testset "the value reads the bounded sweep's sum of the same term" begin
    divop, mulop, powop = GlobalRef(Base, :/), GlobalRef(Base, :*), GlobalRef(Base, :^)
    density = Expr(:call, mulop, -0.5, Expr(:call, powop, Expr(:call, divop, :v1, :s), 2))
    ast = program([density])
    rexpr, _, _ = RK._pr_program_reverse(ast, [:x, :s], RK, Dict{Symbol,Any}())
    loops = RK._PlateProgram[]
    function collect_loops!(ex)
        ex isa RK._PlateProgram && push!(loops, ex)
        ex isa Expr && foreach(collect_loops!, ex.args)
        nothing
    end
    collect_loops!(rexpr)
    value_sums(p) = length(collect(eachmatch(r"_pr_value\d+ = _pr_value\d+ \+", string(p.ast))))
    bounded = filter(p -> occursin("shared_inverse", string(p.ast)), loops)
    wide = filter(p -> !occursin("shared_inverse", string(p.ast)), loops)
    @test !isempty(bounded) && all(p -> value_sums(p) == 0, bounded)
    @test !isempty(wide) && all(p -> value_sums(p) >= 1, wide)
    # The bounded sweep sums and scatters the quotient's numerator: its partial
    # sums and shadow additions read no value of `v1 * shared_inverse`, whose
    # reciprocal is in the coefficients above the loop instead.
    @test all(p -> !reverse_reads_quotient(p.ast), bounded)
    ratios = Any[]
    function collect_ratios!(ex)
        ex isa RK._PlateProgram && return collect_ratios!(ex.ast)
        ex isa Expr || return
        ex.head === :(=) && startswith(string(ex.args[1]), "_pr_ratio") && push!(ratios, ex.args[2])
        foreach(collect_ratios!, ex.args)
    end
    collect_ratios!(rexpr)
    @test any(r -> occursin("shared_inverse", string(r)), ratios)
    primal, sweep = RK.compile(ast), RK.compile(rexpr)
    # Ordinary values take the bounded sweep, the second set the exceptional one.
    for (x, s) in (([0.3, -1.2, 2.5, 0.0], 0.7), ([3e160, -1e160, 2e160], 1e155), (Float64[], 1.3))
        for seed in (1.0, -0.4)
            value, ds = sweep(x, s, seed, Val(true), zero(x))
            _, ds2 = sweep(x, s, seed, Val(false), zero(x))
            @test value ≈ primal(x, s) rtol = 1e-13 atol = 0
            @test ds ≈ ds2 rtol = 1e-12 atol = 0
            @test ds ≈ seed * sum(abs2, x ./ s; init = 0.0) / s rtol = 1e-12 atol = 0
        end
    end
end

# The schedule is chosen on operand types before the backend sees the call:
# an operand class the adapter has no buffer or cotangent for stays inline.
@testset "operand classes without a one-pass buffer keep the plate inline" begin
    ast = program([:(s * v1)])
    rexpr, _, _ = RK._pr_program_reverse(ast, [:x, :s], RK, Dict{Symbol,Any}())
    primal, sweep = RK.compile(ast), RK.compile(rexpr)
    joint = RK._PlateSumRule{(2,),(1,),typeof(primal),typeof(sweep),true}(primal, sweep)
    slot = RK._PlateTapeSlot()
    @test RK._pr_rule_target(joint, ([0.2, -0.3], 0.6, slot)) isa RK._PlateSumRuleOnePass
    @test RK._pr_rule_target(joint, ((0.2, -0.3), 0.6, slot)) isa RK._PlateSumRuleOnePass
    @test RK._pr_rule_target(joint, (Float32[0.2, -0.3], 0.6, slot)) === primal
    @test RK._pr_rule_target(joint, ([0.2 -0.3; 0.1 0.4], 0.6, slot)) === primal
    @test RK._pr_rule_target(joint, ([0.2, -0.3], 0.6f0, slot)) === primal
    @test RK._pr_rule_target(joint, ([0.2, -0.3], big"0.6", slot)) === primal
    @test !RK._pr_rule_applies(joint, ([0.2 -0.3; 0.1 0.4], 0.6, slot))
    @test RK._pr_rule_applies(joint, ([0.2, -0.3], 0.6, slot))
    # An owned scalar rule's joint cut does not pay for a buffer per row.
    owned = RK._PlateSumRule{(2,),(1,),typeof(primal),typeof(sweep),:owned}(primal, sweep)
    @test RK._pr_rule_target(owned, ([0.2, -0.3], 0.6, slot)) === primal
    grouped = view([0.1, 0.2, 0.3], [1, 3, 3, 2, 1])
    @test RK._pr_rule_target(owned, (grouped, 0.6, slot)) isa
        RK._PlateSumRuleOnePass{(2,),(1,),typeof(owned),true}
    @test !slot.declined
end

# Several gathered operands are measured together, so a cell that divides by
# a shared scale keeps its ordinary arithmetic.
ranges_fit(cells, reads, shadows, targets) = RK._pr_within_range(
    RK._pr_storage_exponents(RK._PR_NO_EXPONENTS, cells, reads, shadows), targets)

@testset "exponent ranges over several gathers" begin
    n = 200
    z, w = [0.3cos(i) for i in 1:9], [0.2sin(i) + 1 for i in 1:5]
    g, h = [mod1(2i, 9) for i in 1:n], [mod1(3i, 5) for i in 1:n]
    x = [0.1i for i in 1:n]
    cells = Base.OneTo(n)
    sz, sw = zeros(9), zeros(5)
    reads = (view(z, g), view(w, h), x)
    shadows = (view(sz, g), view(sw, h))
    measured(r = reads, s = shadows, c = cells) =
        RK._pr_storage_exponents(RK._PR_NO_EXPONENTS, c, r, s)
    # A Gaussian residual over a shared scale: three factors, one divisor.
    targets = ((3, 1, 110),)
    @test RK._pr_plain_storage(cells, reads, shadows)
    @test RK._pr_within_range(measured(), targets)
    lanes = collect(1:2:n)
    half = Base.OneTo(length(lanes))
    lane_reads = (RK._lane_view(view(z, g), lanes), RK._lane_view(view(w, h), lanes), x[lanes])
    lane_shadows = (RK._pr_regather(sz, lane_reads[1]), RK._pr_regather(sw, lane_reads[2]))
    @test RK._pr_within_range(measured(lane_reads, lane_shadows, half), targets)
    # A shadow that shares storage with an operand.
    @test !RK._pr_plain_storage(cells, reads, (view(z, g), view(sw, h)))
    @test measured(reads, (view(sz, g), view(w, h))) == RK._PR_BAD_EXPONENTS
    @test !RK._pr_within_range(measured(reads, (view(sz, g), view(w, h))), targets)
    # The measured exponents are charged against the float range: a unit of
    # 1e13 or 1e-13 fits, a value near the range's end, a subnormal one and
    # one that is not finite do not. A zero is no magnitude at all.
    for value in (1e13, 1e-13, 3e-17, 0.0)
        z[4] = value
        @test RK._pr_within_range(measured(), targets)
    end
    for value in (1e300, 1e-300, 5e-324, Inf, NaN)
        z[4] = value
        @test !RK._pr_within_range(measured(), targets)
    end
    z[4] = 0.25
    low, high = measured()
    @test low == RK._pr_low_exponent(minimum(abs, filter(!iszero, vcat(z, w, x))))
    @test high == RK._pr_high_exponent(maximum(abs, vcat(z, w, x)))
    @test RK._pr_exponents(0.0) == RK._PR_NO_EXPONENTS
    @test RK._pr_scalar_exponents((2.0, 0, true, 0.5)) == (RK._pr_low_exponent(0.5), RK._pr_high_exponent(2.0))
    @test RK._pr_scalar_exponents((2.0, big"1.0")) == RK._PR_BAD_EXPONENTS
    @test ranges_fit(cells, reads, shadows, targets)
    @test (@allocated ranges_fit(cells, reads, shadows, targets)) == 0
end

# In the normal range the plain quotients have the bits of the separate-exponent
# forms. Outside it they are those forms.
@testset "plain quotient partials in the normal range" begin
    rng = [(sin(37.0i) * 2.0^(mod(11i, 61) - 30), cos(13.0i) * 2.0^(mod(7i, 53) - 26),
            (sin(5.0i) + 1.5) * 2.0^(mod(3i, 41) - 20)) for i in 1:2000]
    for (c, n, d) in rng
        @test RK._pr_quotient((c, n), d) === RK._pr_wide_quotient((c, n), d)
        @test RK._pr_quotient((-1.0, c, n), d) === RK._pr_wide_quotient((-1.0, c, n), d)
        terms = ((c, n), (0.5, n))
        wide = RK._pr_parts_value(RK._pr_accumulate_quotient((0.0, 0), terms, c, d))
        @test RK._pr_sum_quotient(terms, c, d) === wide
        state = RK._pr_add_quotient((0.25, 0), terms, c, d)
        @test last(state) == 0
        @test RK._pr_parts_value(state) ≈
            RK._pr_parts_value(RK._pr_accumulate_quotient((0.25, 0), terms, c, d)) rtol = 4eps()
    end
    for (c, n, d) in ((1e200, 1e200, 1e150), (1e-200, 1e-200, 1e-300), (0.0, 5.0, 2.0),
                      (-0.0, 5.0, 2.0), (Inf, 1.0, 2.0), (NaN, 1.0, 2.0), (1.0, 2.0, 0.0),
                      (0.0, 1.0, 0.0), (1e300, 1e300, 1e-300))
        @test isequal(RK._pr_quotient((c, n), d), RK._pr_wide_quotient((c, n), d))
    end
    # A row outside the plain range moves the running sum to the wide form,
    # and later rows stay there.
    state = RK._pr_add_quotient((0.0, 0), ((1e200, 1e200),), 1.0, 1e150)
    @test last(state) != 0
    state = RK._pr_add_quotient(state, ((-1e200, 1e200),), 1.0, 1e150)
    @test RK._pr_parts_value(state) == 0.0
    @test RK._pr_quotient((1, 2.0), 4) === 0.5
    @test RK._pr_quotient((big"1.0", 2.0), 4.0) == big"0.5"
end

# A predicate over active values selects a side of `ifelse` and carries no
# derivative of its own.
@testset "ifelse on a predicate over active values" begin
    side = :($(GlobalRef(Base, :ifelse))(s * v1 > 0, 2 * (s * v1), -(s * v1)))
    ast = program([side])
    rexpr, scalar, batched = RK._pr_program_reverse(ast, [:x, :s], RK, Dict{Symbol,Any}())
    @test scalar == [:s] && batched == [:x]
    sweep = RK.compile(rexpr)
    x, s = [0.4, -1.2, 0.8, -0.1], 0.7
    slope = [v * s > 0 ? 2.0 : -1.0 for v in x]
    for seed in (1.0, -0.6), want in (false, true)
        dx = zeros(length(x))
        value, ds = sweep(x, s, seed, Val(want), dx)
        want && @test value ≈ sum(slope .* s .* x)
        @test dx ≈ seed .* slope .* s
        @test ds ≈ seed * sum(slope .* x)
    end
    # Each arm takes the cotangent through a select, not a product with 1 or 0,
    # so a sign flip `ifelse(c, -x, x)` folds to one select.
    function unit_selects(ex)
        ex isa RK._PlateProgram && return unit_selects(ex.ast)
        ex isa Expr || return 0
        own = Meta.isexpr(ex, :if, 3) && Set(ex.args[2:3]) == Set([0.0, 1.0])
        own + sum(unit_selects, ex.args; init = 0)
    end
    @test unit_selects(rexpr) == 0
    flip = :($(GlobalRef(Base, :ifelse))(v1 > 0, -(s * v1), s * v1))
    gate = :($(GlobalRef(Base, :ifelse))(v1 > 0, s * v1, 0.0))
    for (cell, slope) in ((flip, v -> v > 0 ? -1.0 : 1.0), (gate, v -> v > 0 ? 1.0 : 0.0))
        rexpr = first(RK._pr_program_reverse(program([cell]), [:x, :s], RK, Dict{Symbol,Any}()))
        @test unit_selects(rexpr) == 0
        sweep = RK.compile(rexpr)
        for seed in (1.0, -0.6), want in (false, true)
            dx = zeros(length(x))
            value, ds = sweep(x, s, seed, Val(want), dx)
            want && @test value ≈ sum(slope.(x) .* s .* x)
            @test dx ≈ seed .* slope.(x) .* s
            @test ds ≈ seed * sum(slope.(x) .* x)
        end
    end
end

# A partitioned count likelihood and two crossed groupings: each grouped plate
# takes its one pass through the public non-allocating sampler, and no rule
# call is refused by the backend.
module ScheduleModels
using ReactiveKernelsPPL
const counts = @rkppl begin
    a ~ Normal(0, 5)
    b ~ Normal(0, 1)
    sd ~ Exponential(1)
    z[1:J] .~ Normal.(0, 1)
    eta = a .+ b .* x .+ sd .* z[group]
    y .~ Poisson.(exp.(eta))
end
const crossed = @rkppl begin
    a ~ Normal(0, 5)
    sd ~ Exponential(1)
    sd2 ~ Exponential(1)
    sigma ~ Exponential(1)
    z[1:J] .~ Normal.(0, 1)
    w[1:J2] .~ Normal.(0, 1)
    mu = a .+ x .+ sd .* z[group] .+ sd2 .* w[group2]
    y .~ Normal.(mu, sigma)
end
# Likelihoods whose cells divide by their scale. A scale `sigma ~
# Exponential(1)`, as in `crossed`, is a lazy denominator `c * exp(u)`: its
# cells multiply by one reciprocal per evaluation, and their sweep reads no
# quotient to certify. A scale of another form, here `0.25 + s * s`, stays a
# quotient in every cell.
const crossed_quotient = @rkppl begin
    a ~ Normal(0, 5)
    sd ~ Exponential(1)
    sd2 ~ Exponential(1)
    s ~ Exponential(1)
    z[1:J] .~ Normal.(0, 1)
    w[1:J2] .~ Normal.(0, 1)
    sigma = 0.25 + s * s
    mu = a .+ x .+ sd .* z[group] .+ sd2 .* w[group2]
    y .~ Normal.(mu, sigma)
end
const two_slopes = @rkppl begin
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    c ~ Normal(0, 2)
    s ~ Exponential(1)
    tau ~ Exponential(1)
    z[1:J] .~ Normal.(0, tau)
    sigma = 0.25 + s * s
    mu = a .+ b .* x .+ c .* w .+ z[group]
    y .~ Normal.(mu, sigma)
end
end

# The warm allocation of one gradient, measured behind a function barrier. At
# the testset's untyped call site the call is dispatched dynamically, and
# Julia 1.10 counts its boxed result (32 bytes, with the generated reverse on
# or off).
warm_gradient_bytes(q, g, u) = (sampler_value_and_gradient!(q, g, u);
    @allocated sampler_value_and_gradient!(q, g, u))

# What every grouped case checks: value and gradient with the generated
# reverse on against off at three points, no refused rule call, and no warm
# allocation either way. Returns the tape slots of the preparation with the
# generated reverse on.
function grouped_one_pass_slots(plan)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    built = build_kernel(plan)
    u = [0.1 * sin(i) for i in 1:built.layout.total]
    off = with_plate_reverse(false) do
        prepare_sampler(built, plan, u; backend, nonallocating = true)
    end
    on = with_plate_reverse(true) do
        prepare_sampler(built, plan, u; backend, nonallocating = true)
    end
    for point in (u, u .+ 0.3, u .- 0.2)
        g0, g1 = similar(point), similar(point)
        v0, _ = sampler_value_and_gradient!(off, g0, point)
        v1, _ = sampler_value_and_gradient!(on, g1, point)
        @test v1 ≈ v0 rtol = 1e-12
        @test g1 ≈ g0 rtol = 1e-10 atol = 1e-12
    end
    g = similar(u)
    sampler_value_and_gradient!(on, g, u)
    slots = [c for caches in ReactiveKernels._ad_owned_storage(on.ad)
             if caches isa Tuple for c in caches
             if c isa ReactiveKernels._PlateTapeSlot]
    @test !any(slot -> slot.declined, slots)
    @test warm_gradient_bytes(on, g, u) == 0
    @test warm_gradient_bytes(off, g, u) == 0
    slots
end

@testset "grouped one pass on a partitioned count likelihood and on crossed groups" begin
    n, J, J2 = 600, 20, 7
    group = [mod1(7i, J) for i in 1:n]
    group2 = [mod1(5i + i ÷ 9, J2) for i in 1:n]
    x = [0.3 * cos(i) for i in 1:n]
    counts = [i % 3 == 0 ? 0 : 1 + i % 4 for i in 1:n]
    responses = [0.5 * sin(i) + 0.1 * group[i] / J for i in 1:n]
    cases = ((ScheduleModels.counts(; group, J, x) | (; y = counts), 2),
             (ScheduleModels.crossed(; group, group2, J, J2, x) | (; y = responses), 1))
    for (plan, grouped) in cases
        slots = grouped_one_pass_slots(plan)
        # A likelihood's tape holds its groups and a few shared scalars, never its rows.
        @test count(slot -> J <= length(slot.tape) < n ÷ 4, slots) == grouped
    end
end

# A cell's exponential of a number is `_native_scalar_exp` in a native program
# (0.1.371), and its slope is its own value: work the backend's two sweeps
# would repeat. With such work a plate takes the grouped one pass at any size
# with more cells than groups. Here both parts of the partitioned count
# likelihood, 30 zero and 60 positive counts, are shorter than
# `_PR_ONE_PASS_MIN_CELLS`, from which a gather without shared work takes it.
@testset "a short count likelihood takes the grouped one pass for its exponential" begin
    n, J = 90, 20
    group = [mod1(7i, J) for i in 1:n]
    x = [0.3 * cos(i) for i in 1:n]
    counts = [i % 3 == 0 ? 0 : 1 + i % 4 for i in 1:n]
    empty = count(iszero, counts)
    @test empty == 30 && n - empty < ReactiveKernels._PR_ONE_PASS_MIN_CELLS
    slots = grouped_one_pass_slots(ScheduleModels.counts(; group, J, x) | (; y = counts))
    # One tape per part: its groups and a few shared scalars, fewer than its cells.
    @test count(slot -> J <= length(slot.tape) < empty, slots) == 2
end

# A crossed likelihood that divides each cell by its shared scale
# (`crossed_quotient`) certifies the exponent range of what its sweep reads. The covariate and the responses are
# bound data, the same at every call of one preparation: their ranges are
# measured at its first call and kept in the rule call's tape slot. Another
# binding has a preparation and a slot of its own.
@testset "bound data's exponent range is measured once per preparation" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    n, J, J2 = 600, 20, 7
    group = [mod1(7i, J) for i in 1:n]
    group2 = [mod1(5i + i ÷ 9, J2) for i in 1:n]
    x = [0.3 * cos(i) for i in 1:n]
    responses = [0.5 * sin(i) + 0.1 * group[i] / J for i in 1:n]
    # The names are the function's own: an assignment to a name of the
    # testset would rebind that one.
    function prepared(y)
        local plan = ScheduleModels.crossed_quotient(; group, group2, J, J2, x) | (; y)
        local built = build_kernel(plan)
        local point = [0.1 * sin(i) for i in 1:built.layout.total]
        local ordinary = with_plate_reverse(false) do
            prepare_sampler(built, plan, point; backend, nonallocating = true)
        end
        local generated = with_plate_reverse(true) do
            prepare_sampler(built, plan, point; backend, nonallocating = true)
        end
        generated, ordinary, point
    end
    kept(q) = [copy(slot.exponents) for caches in RK._ad_owned_storage(q.ad)
               if caches isa Tuple for slot in caches
               if slot isa RK._PlateTapeSlot && !isempty(slot.exponents)]
    # Slots use bound-operand ordinals, including operands this certificate
    # does not read. Count measured ranges, not their unmeasured placeholders.
    records(r) = Set((low, high) for (low, high) in zip(r[1:2:end], r[2:2:end])
                     if low != RK._PR_UNMEASURED)
    agrees(on, off, point) = begin
        g1, g0 = similar(point), similar(point)
        v1, _ = sampler_value_and_gradient!(on, g1, point)
        v0, _ = sampler_value_and_gradient!(off, g0, point)
        isapprox(v1, v0; rtol = 1e-12) && isapprox(g1, g0; rtol = 1e-10, atol = 1e-12)
    end

    on, off, u = prepared(responses)
    @test agrees(on, off, u)
    # Only the likelihood reads bound floating-point data.
    first_call = kept(on)
    @test length(first_call) == 1
    @test records(only(first_call)) == Set([RK._pr_exponents(x), RK._pr_exponents(responses)])
    @test agrees(on, off, u .+ 0.3) && agrees(on, off, u .- 0.2)
    @test kept(on) == first_call
    g = similar(u)
    @test warm_gradient_bytes(on, g, u) == 0

    # Responses of another magnitude take the exceptional sweep.
    large = 1e120 .* responses
    wide, wide_off, u = prepared(large)
    @test agrees(wide, wide_off, u) && agrees(wide, wide_off, u .+ 0.3)
    @test records(only(kept(wide))) == Set([RK._pr_exponents(x), RK._pr_exponents(large)])
    @test kept(on) == first_call
end

# Slot and mark refusals identify the individual sites to drop on a retry.
@testset "a refused rule is removed independently of another site" begin
    marks = RK._PlateRuleMark.(1:2)
    sites = RK._PRSites(marks, Dict{Int,Type}(1 => Any, 2 => Any), nothing)
    slot = RK._PlateTapeSlot()
    push!(sites.slots, 2 => slot)
    @test RK._pr_checking_sites(() -> :prepared, sites) === :prepared
    @test RK._pr_checking_sites(() -> RK._pr_mark_declined!(slot), sites) == Dict(1 => Any)
    @test RK._pr_checking_sites(() -> RK._pr_mark_declined!(marks[1]), sites) == Dict(2 => Any)
    @test isempty(RK._pr_verified_preparation(Val(:gradient), :prepared, nothing, (), (), false, sites))
end

# A mark is the site record of a rule call in a program without AD caches. It
# selects no schedule that needs an owned tape and holds no state: every
# preparation of a program runs the same compiled code. When the backend
# annotates the call in a way the rule does not cover, the adapter records
# that for the preparation that is evaluating, each time.
gathered_call(rule, z, index, s, site) = rule(view(z, index), s, site)
# The same call, whose caller then refills the storage or the indices behind the
# view.
function refilled_call(rule, z, index, s, site)
    total = rule(view(z, index), s, site)
    fill!(z, 99.0)
    total
end
function reindexed_call(rule, z, index, s, site)
    total = rule(view(z, index), s, site)
    fill!(index, 1)
    total
end
@testset "a rule call without a tape slot records the backend's refusal" begin
    ast = program([:(s * v1)])
    primal = RK.compile(ast)
    sweep(active) = RK.compile(first(RK._pr_program_reverse(ast, active, RK, Dict{Symbol,Any}())))
    both, only_x = sweep([:x, :s]), sweep([:x])
    covered = RK._PlateSumRule{(2,),(1,),typeof(primal),typeof(both)}(primal, both)
    partial = RK._PlateSumRule{(),(1,),typeof(primal),typeof(only_x)}(primal, only_x)
    joint = RK._PlateSumRule{(2,),(1,),typeof(primal),typeof(both),true}(primal, both)
    z = [0.3cos(i) for i in 1:7]
    index = [mod1(3i, 7) for i in 1:600]
    mark = RK._PlateRuleMark()
    @test RK._pr_rule_target(covered, (view(z, index), 0.6, mark)) isa
        RK._PlateSumRuleOnePass{(2,),(1,),typeof(covered),true}
    # Shared cell work pays for a tape only in owned storage.
    @test RK._pr_rule_target(joint, ([0.2, -0.3], 0.6, mark)) === primal
    @test RK._pr_rule_target(joint, ([0.2, -0.3], 0.6, RK._PlateTapeSlot())) isa
        RK._PlateSumRuleOnePass
    # The same operand types can select a different tape after a size change.
    # A constant gathered root is covered by the logical tape with an active
    # scalar, but Enzyme refuses the grouped tape in that activity pattern.
    slot = RK._PlateTapeSlot()
    selected = Type[Union{}]
    small, large = index[1:2], index
    operands(ids) = (view(z, ids), 0.6, slot)
    @test RK._pr_rule_applies(joint, operands(small), RK._PRObserveSchedule(selected, 1))
    # A program can take the kernel's callables as an operand. The probe's end
    # in its recorder, which the clean program's do not: the recorded call
    # signature is the clean one.
    let callables = (sin, cos), recorded = Type[Union{}]
        probe = RK._PRObserveSchedule((callables..., recorded), 1)
        clean = (view(z, small), 0.6, callables, slot)
        @test RK._pr_schedule_matches(probe, joint, (view(z, small), 0.6, (callables..., recorded), slot))
        @test RK._pr_schedule_matches(only(recorded), joint, clean)
        @test !RK._pr_schedule_matches(only(recorded), joint, (view(z, small), 0.6, (sin, tan), slot))
    end
    for (ids, accepts) in ((small, true), (large, false), (small, true))
        @test RK._pr_rule_applies(joint, operands(ids))
        @test RK._pr_rule_applies(joint, operands(ids), only(selected)) == accepts
        slot.declined = false
        sites = RK._PRSites([mark], nothing, nothing)
        push!(sites.slots, mark.ordinal => slot)
        result = RK._pr_checking_sites(sites) do
            Enzyme.autodiff(Enzyme.ReverseWithPrimal, gathered_call, Enzyme.Active,
                Enzyme.Const(joint), Enzyme.Const(z), Enzyme.Const(ids), Enzyme.Active(0.6),
                Enzyme.Const(slot))
        end
        @test slot.declined == !accepts
        if accepts
            ds, v = result
            @test v ≈ 0.6sum(z[ids]) && ds[4] ≈ sum(z[ids])
        else
            @test result == Dict{Int,Type}()
        end
    end
    expected_z = [0.6count(==(j), index) for j in 1:7]
    differentiate(rule, dz) = Enzyme.autodiff(Enzyme.ReverseWithPrimal, gathered_call,
        Enzyme.Active, Enzyme.Const(rule), Enzyme.Duplicated(z, dz), Enzyme.Const(index),
        Enzyme.Active(0.6), Enzyme.Const(RK._PlateRuleMark()))
    # Two preparations in turn: the second runs the code the first compiled,
    # and has its own record.
    sites = RK._PRSites([mark], nothing, nothing)
    for preparation in 1:2
        dz = zero(z)
        derivatives, value = RK._pr_checking_sites(() -> differentiate(covered, dz), sites)
        @test value ≈ 0.6sum(z[index])
        @test dz ≈ expected_z && derivatives[4] ≈ sum(z[index])
        @test isempty(RK._pr_checking_sites(() -> differentiate(partial, zero(z)), sites))
    end
    # Force the second site's active scalar outside its tape. This refusal
    # does not depend on the compiler proving an operand constant.
    pair(covered, partial, z, index, s) =
        gathered_call(covered, z, index, s, RK._PlateRuleMark(3)) +
        gathered_call(partial, z, index, s, RK._PlateRuleMark(8))
    sites = RK._PRSites(RK._PlateRuleMark.([3, 8]), nothing, nothing)
    remaining = RK._pr_checking_sites(sites) do
        Enzyme.autodiff(Enzyme.ReverseWithPrimal, pair, Enzyme.Active,
            Enzyme.Const(covered), Enzyme.Const(partial), Enzyme.Duplicated(z, zero(z)),
            Enzyme.Const(index), Enzyme.Active(0.6))
    end
    @test remaining == Dict(3 => Any)
    # Outside a preparation the general path still gives the gradient.
    dz = zero(z)
    derivatives, value = differentiate(partial, dz)
    @test value ≈ 0.6sum(z[index]) && dz ≈ expected_z && derivatives[4] ≈ sum(z[index])
    # So it does where the caller overwrites what the call read: the reverse
    # reads the tape's copy, and reaches the shadow through that copy's indices.
    for rule in (covered, partial), call in (refilled_call, reindexed_call)
        refilled, reindexed, dz = copy(z), copy(index), zero(z)
        derivatives, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, call, Enzyme.Active,
            Enzyme.Const(rule), Enzyme.Duplicated(refilled, dz), Enzyme.Const(reindexed),
            Enzyme.Active(0.6), Enzyme.Const(mark))
        @test call === refilled_call ? all(==(99.0), refilled) : all(==(1), reindexed)
        @test value ≈ 0.6sum(z[index]) && dz ≈ expected_z && derivatives[4] ≈ sum(z[index])
    end
end

# Stores the plate's total, so that each lane's seed comes from its own shadow
# of `y`, and then overwrites what the call read.
operand(x, ::Nothing) = x
operand(x, index) = view(x, index)
function stored_call!(y, rule, x, index, s, site, overwrite!)
    y[1] = rule(operand(x, index), s, site)
    overwrite!(x, index)
    nothing
end
stored_call!(y, rule, x::Tuple, s, site) = (y[1] = rule(x, s, site); nothing)
keep!(x, index) = nothing
refill_storage!(x, index) = (fill!(x, 99.0); nothing)
refill_indices!(x, index) = (fill!(index, 1); nothing)
unused_call!(y, rule, x, s, site) = (rule(x, s, site); y[1] = 2 * y[1]; nothing)
@testset "a reverse of two lanes gives each lane's gradient" begin
    # The slopes depend on the entries the call read, so a reverse that reads
    # overwritten ones gives other gradients.
    ast = program([:(s * sin(v1))])
    primal = RK.compile(ast)
    sweep(active) = RK.compile(first(RK._pr_program_reverse(ast, active, RK, Dict{Symbol,Any}())))
    both, only_x = sweep([:x, :s]), sweep([:x])
    rule = RK._PlateSumRule{(2,),(1,),typeof(primal),typeof(both),true}(primal, both)
    partial = RK._PlateSumRule{(),(1,),typeof(primal),typeof(only_x)}(primal, only_x)
    Reverse, Active, Const = Enzyme.Reverse, Enzyme.Active, Enzyme.Const
    Duplicated, BatchDuplicated = Enzyme.Duplicated, Enzyme.BatchDuplicated
    s, seeds = 0.6, (1.7, -0.4)
    z, dense = [0.3cos(i) for i in 1:7], [0.2cos(i) for i in 1:40]
    rows = [mod1(3i, 7) for i in 1:600]
    for (x, index, site, overwrites) in (
            (z, rows, RK._PlateRuleMark, (keep!, refill_storage!, refill_indices!)),
            (dense, nothing, RK._PlateTapeSlot, (keep!, refill_storage!)))
        @test RK._pr_rule_target(rule, (operand(x, index), s, site())) isa RK._PlateSumRuleOnePass
        reads = something(index, eachindex(x))
        slope = [s * cos(x[j]) * count(==(j), reads) for j in eachindex(x)]
        for overwrite! in overwrites
            call(y, shadow) = only(Enzyme.autodiff(Reverse, stored_call!, Const, y, Const(rule),
                shadow, Const(deepcopy(index)), Active(s), Const(site()), Const(overwrite!)))[5]
            # One lane at a time, then both in one reverse.
            for seed in seeds
                dx = zero(x)
                ds = call(Duplicated([0.0], [seed]), Duplicated(copy(x), dx))
                @test dx ≈ seed .* slope && ds ≈ seed * sum(j -> sin(x[j]), reads)
            end
            dxs = (zero(x), zero(x))
            dss = call(BatchDuplicated([0.0], map(seed -> [seed], seeds)),
                       BatchDuplicated(copy(x), dxs))
            for (seed, dx, ds) in zip(seeds, dxs, dss)
                @test dx ≈ seed .* slope && ds ≈ seed * sum(j -> sin(x[j]), reads)
            end
        end
    end
    x = ntuple(i -> 0.2cos(i), 5)
    @test RK._pr_rule_target(rule, (x, s, RK._PlateTapeSlot())) isa RK._PlateSumRuleOnePass
    _, _, dxs, dss, _ = only(Enzyme.autodiff(Reverse, stored_call!, Const,
        BatchDuplicated([0.0], map(seed -> [seed], seeds)), Const(rule), Active(x), Active(s),
        Const(RK._PlateTapeSlot())))
    for (seed, dx, ds) in zip(seeds, dxs, dss)
        @test all(dx .≈ seed .* s .* cos.(x)) && ds ≈ seed * sum(sin, x)
    end
    # The rule does not differentiate `s`, and one ordinary reverse takes one lane.
    @test_throws "a batched (width 2) reverse of a plate program" Enzyme.autodiff(Reverse,
        stored_call!, Const, BatchDuplicated([0.0], map(seed -> [seed], seeds)), Const(partial),
        BatchDuplicated(copy(z), (zero(z), zero(z))), Const(copy(rows)), Active(s),
        Const(RK._PlateRuleMark()), Const(keep!))
    # Enzyme also calls the rule's reverse, without a tape, where nothing uses
    # the total: every lane's cotangent of every operand is then zero.
    t = ntuple(i -> 0.2cos(i), 5)
    unused(y, x) = only(Enzyme.autodiff(Reverse, unused_call!, Const, y, Const(rule),
        x, Active(s), Const(RK._PlateTapeSlot())))[3:4]
    one_lane, two_lanes = Duplicated([1.0], [1.0]), BatchDuplicated([1.0], ([1.0], [2.0]))
    none, dxs = zero.(t), (zero(dense), zero(dense), zero(dense))
    @test unused(one_lane, Active(t)) == (none, 0.0)
    @test unused(two_lanes, Active(t)) == ((none, none), (0.0, 0.0))
    @test unused(one_lane, Duplicated(copy(dense), dxs[1])) == (nothing, 0.0)
    @test unused(two_lanes, BatchDuplicated(copy(dense), dxs[2:3])) == (nothing, (0.0, 0.0))
    @test all(iszero, Iterators.flatten(dxs))
end

@kernel function _pr_int_bool_quotient_kernel(a, b, c, sigma, z, x, w, y, group)
    terms = plate(x, w, y, z[group]) do xi, wi, yi, gi
        r = (yi - (a + b * xi + c * wi + gi)) / sigma
        -0.5 * (r * r) - log(sigma)
    end
    total::Float64 = sum(terms)
    return total
end

@testset "integer and Bool data columns in quotient-sweep certificates" begin
    n = 400
    z = [0.3cos(i) for i in 1:9]
    sz = zeros(9)
    g = [mod1(2i, 9) for i in 1:n]
    x = [0.1 * sin(i) for i in 1:n]
    k = [mod(i, 5) - 2 for i in 1:n]
    k32 = Int32.(k)
    ku8 = UInt8.(mod.(1:n, 5))
    vb = Bool[isodd(i) for i in 1:n]
    bv = isodd.(1:n)
    M_int = hcat(k, k .+ 3)
    bm = hcat(bv, .!bv)
    cells = Base.OneTo(n)
    targets = ((3, 1, 110),)

    # Plain integer, Bool and BitArray operands (and contiguous column views
    # or gathered integer/Bool vectors) certify with zero allocation.
    mixed_reads = (view(z, g), x, k, k32, ku8, vb, bv, view(M_int, :, 2), view(bm, :, 2))
    shadows = (view(sz, g),)
    @test RK._pr_plain_storage(cells, mixed_reads, shadows)
    @test ranges_fit(cells, mixed_reads, shadows, targets)
    @test (@allocated ranges_fit(cells, mixed_reads, shadows, targets)) == 0
    @test RK._pr_plain_storage(cells, (x, k, vb, bv), (zeros(n),))
    # Gathered integer/Bool/BitVector operands (including lane-partition views).
    h = [mod1(3i, 5) for i in 1:n]
    lanes = collect(1:2:n)
    half = Base.OneTo(length(lanes))
    @test RK._pr_plain_storage(cells, (view(z, g), view([1, 2, 0, -4, 5], h), view(bv[1:5], h)), shadows)
    @test ranges_fit(cells, (view(z, g), view([1, 2, 0, -4, 5], h), view(bv[1:5], h)), shadows, targets)
    @test ranges_fit(half,
        (RK._lane_view(view(z, g), lanes), RK._lane_view(view([1, 2, 0, -4, 5], h), lanes), k[lanes]),
        (RK._pr_regather(sz, RK._lane_view(view(z, g), lanes)),), targets)

    # Writable shadows stay floating-point; non-contiguous slices and Float32
    # stay uncertified.
    @test !RK._pr_plain_storage(cells, (x, k), (zeros(Int64, n),))
    @test !RK._pr_plain_storage(cells, (x, vb), (falses(n),))
    @test !RK._pr_plain_storage(cells, (x, k), (fill(false, n),))
    @test !RK._pr_dense_reverse_cells(cells, (x, k), (zeros(Int64, n),))
    @test !RK._pr_plain_storage(Base.OneTo(2), (view(M_int, 2, :),), (zeros(2),))
    @test !RK._pr_plain_storage(Base.OneTo(length(1:2:n)), (view(k, 1:2:n),), (zeros(length(1:2:n)),))
    @test RK._pr_exponents(Float32[1.0f0, 2.0f0]) == RK._PR_BAD_EXPONENTS
    @test !ranges_fit(cells, (view(z, g), Float32.(x)), shadows, targets)

    # Exact exponent measurement including zeros, Bool/BitVector, typemin(Int64),
    # and out-of-range Int128 fallback.
    @test RK._pr_exponents(zeros(Int64, 5)) == RK._PR_NO_EXPONENTS
    @test RK._pr_exponents(fill(false, 5)) == RK._PR_NO_EXPONENTS
    @test RK._pr_exponents(falses(5)) == RK._PR_NO_EXPONENTS
    @test RK._pr_exponents(vb) == (UInt64(1023), UInt64(1023))
    @test RK._pr_exponents(bv) == (UInt64(1023), UInt64(1023))
    @test RK._pr_exponents(view(bm, :, 2)) == (UInt64(1023), UInt64(1023))
    @test RK._pr_exponents([0, typemin(Int64)]) == RK._pr_exponents(Float64(typemin(Int64)))
    @test RK._pr_within_range(RK._pr_exponents([0, typemin(Int64)]), targets)
    @test !RK._pr_within_range(RK._pr_exponents(Int128[1, typemax(Int128)]), targets)

    # Check-in-gather admits integer, Bool and BitVector operands at J >= 128
    # and still rejects Float32.
    z200 = [0.2cos(i) for i in 1:200]
    sz200 = zeros(200)
    g200 = [mod1(i, 200) for i in 1:n]
    @test RK._pr_check_in_gather(cells, view(z200, g200), view(sz200, g200), (view(z200, g200), x, k, vb, bv))
    @test !RK._pr_check_in_gather(cells, view(z200, g200), view(sz200, g200), (view(z200, g200), Float32.(x)))

    # End-to-end RKPPL: two_slopes with Int64, Int32 and Vector{Bool} at both
    # J = 8 (direct certificate) and J = 200 (_pr_check_in_gather), caching
    # exact exponents in the rule's tape slot with zero warm allocation.
    y = [0.2 * sin(i) + 0.1 * cos(3i) for i in 1:n]
    records(r) = Set((low, high) for (low, high) in zip(r[1:2:end], r[2:2:end])
                     if low != RK._PR_UNMEASURED)
    for (J, grp) in ((8, [mod1(i, 8) for i in 1:n]), (200, g200))
        for w in (k, k32, vb)
            plan = ScheduleModels.two_slopes(; x, w, group = grp, J) | (; y)
            slots = grouped_one_pass_slots(plan)
            cached = [slot.exponents for slot in slots if !isempty(slot.exponents)]
            @test length(cached) == 1
            @test records(only(cached)) == Set([RK._pr_exponents(x), RK._pr_exponents(w), RK._pr_exponents(y)])
        end
    end

    # Out-of-range Int128 column still takes the wide-exponent fallback cleanly
    # with equal values and gradients.
    w128 = Int128[isodd(i) ? typemax(Int128) : Int128(0) for i in 1:n]
    slots128 = grouped_one_pass_slots(ScheduleModels.two_slopes(; x, w = w128, group = g, J = 9) | (; y))
    cached128 = [slot.exponents for slot in slots128 if !isempty(slot.exponents)]
    @test length(cached128) == 1
    @test RK._pr_exponents(w128) in records(only(cached128))

    # Direct @kernel: BitVector (bound) and Int64 (bound) at J = 200.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for bound_w in (bv, k)
        bound = (; x, w = bound_w, y, group = g200)
        ad_off = with_plate_reverse(false) do
            krn = prepare_nonallocating(_pr_int_bool_quotient_kernel, 0.1, 0.2, 0.3, 1.2, z200; bound)
            prepare_ad(krn, backend, 0.1, 0.2, 0.3, 1.2, z200; active = (:a, :b, :c, :sigma, :z))
        end
        krn_on, ad_on = with_plate_reverse(true) do
            krn = prepare_nonallocating(_pr_int_bool_quotient_kernel, 0.1, 0.2, 0.3, 1.2, z200; bound)
            krn, prepare_ad(krn, backend, 0.1, 0.2, 0.3, 1.2, z200; active = (:a, :b, :c, :sigma, :z))
        end
        @test plate_reverse_report(krn_on) == [:total => "rule"]
        v_off, g_off = ad_value_and_gradient(ad_off, 0.1, 0.2, 0.3, 1.2, z200)
        v_on, g_on = ad_value_and_gradient(ad_on, 0.1, 0.2, 0.3, 1.2, z200)
        @test v_on ≈ v_off rtol = 1e-12
        for (a, b) in zip(g_on, g_off)
            @test a ≈ b rtol = 1e-10 atol = 1e-12
        end
        slots = [slot for caches in RK._ad_owned_storage(ad_on)
                 if caches isa Tuple for slot in caches if slot isa RK._PlateTapeSlot]
        @test length(slots) == 1
        @test !only(slots).declined
        @test length(only(slots).tape) == 205
    end

    # Runtime (non-bound) Vector{Int64} operand with J = 200 so _pr_checked_loop
    # inspects each read with _pr_low_exponent / _pr_high_exponent(::Int64),
    # both in the normal range and when extreme scale triggers the retry sweep.
    bound_rt = (; x, y, group = g200)
    ad_rt_off = with_plate_reverse(false) do
        krn = prepare_nonallocating(_pr_int_bool_quotient_kernel, 0.1, 0.2, 0.3, 1.2, z200, k; bound = bound_rt)
        prepare_ad(krn, backend, 0.1, 0.2, 0.3, 1.2, z200, k; active = (:a, :b, :c, :sigma, :z))
    end
    ad_rt_on = with_plate_reverse(true) do
        krn = prepare_nonallocating(_pr_int_bool_quotient_kernel, 0.1, 0.2, 0.3, 1.2, z200, k; bound = bound_rt)
        prepare_ad(krn, backend, 0.1, 0.2, 0.3, 1.2, z200, k; active = (:a, :b, :c, :sigma, :z))
    end
    for (sigma_val, w_rt) in ((1.2, k), (1e-120, k), (1.2, Int64[isodd(i) ? typemax(Int64) : 0 for i in 1:n]))
        v_rt_off, g_rt_off = ad_value_and_gradient(ad_rt_off, 0.1, 0.2, 0.3, sigma_val, z200, w_rt)
        v_rt_on, g_rt_on = ad_value_and_gradient(ad_rt_on, 0.1, 0.2, 0.3, sigma_val, z200, w_rt)
        @test v_rt_on ≈ v_rt_off rtol = 1e-12
        for (a, b) in zip(g_rt_on, g_rt_off)
            @test a ≈ b rtol = 1e-10 atol = 1e-12
        end
    end
end
end
