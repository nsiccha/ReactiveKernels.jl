# A stable rewrite must keep shared work out of a plate's cell loop (user
# RKPPLBench/decisions/2026-10-13T01-17-11-614-1om0yie). The stable primal and
# ordinary reverse, including its overflow boundary, remain the authority.
module StableLoopScalesTests
using Test, ReactiveKernels, DifferentiationInterface, Enzyme
using LinearAlgebra
using MutatingFunctions     # for `prepare_nonallocating`
const RK = ReactiveKernels
# The checks of non-allocating kernels below run only with this extension.
@test Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing

@kernel shared_divisor(u::Float64, x::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(x) do xi
        xi / s + (2xi) / s
    end
    total = sum(cells)
    return total
end

@kernel varying_divisor(u::Vector{Float64}, x::Vector{Float64}) = begin
    cells = plate(u, x) do ui, xi
        xi / exp(ui)
    end
    total = sum(cells)
    return total
end

@kernel guarded_divisor(u::Float64, x::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(x) do xi
        xi > 0 ? xi / s : 0.0
    end
    total = sum(cells)
    return total
end

@kernel nested_divisor(u::Float64, groups::Vector{Vector{Float64}}) = begin
    s = exp(u)
    totals = plate(groups) do group
        cells = plate(group) do xi
            xi / s
        end
        sum(cells)
    end
    return sum(totals)
end

# A summed plate over a gathered operand whose index has long runs is grouped
# by run (`index_runs.jl`) beside the flat loop it keeps. The `log1p` keeps
# the division in the cell (`summed_plate_factors.jl` takes nothing out).
@kernel grouped_divisor(u::Float64, q::Vector{Float64}, idx::Vector{Int},
                        x::Vector{Float64}) = begin
    s = exp(u)
    gathered = ReactiveKernels._readonly_gather(q, idx)
    cells = plate(gathered, x) do a, xi
        log1p(((xi - a) / s)^2)
    end
    total = sum(cells)
    return total
end

# A law's standardization `(x - m) / (s == 0 && x == m ? 1.0 : s)` (a Normal
# kernel's lazy denominator) over a positive scale `s = 1.0 * exp(u)` (RKPPL's
# Float64 port of an exponential scale). The `log1p` keeps the division in
# the cell.
@kernel lazy_unit_divisor(u::Float64, m::Float64, x::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(x) do xi
        log1p(((xi - m) / (s == 0 && xi == m ? 1.0 : s))^2)
    end
    total = sum(cells)
    return total
end

# The same choice over `s = exp(u)` itself.
@kernel lazy_divisor(u::Float64, m::Float64, x::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(x) do xi
        log1p(((xi - m) / (s == 0 && xi == m ? 1.0 : s))^2)
    end
    total = sum(cells)
    return total
end

# The same law about a mean `exp(a * xi)`, which each cell's value and slope
# share.
@kernel lazy_exp_mean(u::Float64, a::Float64, x::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(x) do xi
        mu = exp(a * xi)
        log1p(((xi - mu) / (s == 0 && xi == mu ? 1.0 : s))^2)
    end
    total = sum(cells)
    return total
end

# The same cells over the scale itself: the denominator of the arm the plate
# unswitches from `lazy_unit_divisor`'s choice where the scale is not zero.
@kernel unit_divisor(u::Float64, m::Float64, x::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(x) do xi
        log1p(((xi - m) / s)^2)
    end
    total = sum(cells)
    return total
end

# A scale an inlined call computes, the callee declaring the `Float64` the
# caller's `Real` does not prove: the call keeps its argument check and passes
# its result on through `identity` boundaries (`s.checked_call`), as RKPPL's
# link of a sampled positive scale does.
@kernel checked_exp(u::Float64) = begin
    s = exp(u)
    return s
end

@kernel called_divisor(u::Real, x::Vector{Float64}) = begin
    s = checked_exp(u)
    cells = plate(x) do xi
        xi / s
    end
    total = sum(cells)
    return total
end

# The same scale as a declared Float64 port's unit product.
@kernel called_unit_divisor(u::Real, m::Float64, x::Vector{Float64}) = begin
    s = 1.0 * checked_exp(u)
    cells = plate(x) do xi
        log1p(((xi - m) / s)^2)
    end
    total = sum(cells)
    return total
end

# The same scale divided in an arm of a law's guard on its parameters, as a
# Student-t law guards `nu > 0 && scale > 0`: only the cells of the plate's
# copy where the reciprocal is finite read it.
@kernel guarded_term(x::Float64, scale::Float64) = begin
    out = scale > 0 ? log1p((x / scale)^2) : -Inf
    return out
end

@kernel called_guarded_divisor(u::Real, x::Vector{Float64}) = begin
    s = checked_exp(u)
    cells = plate(x) do xi
        guarded_term(xi, s)
    end
    total = sum(cells)
    return total
end

function inventory(ast)
    heads = Dict{Symbol,Int}()
    scales = Int[]
    # Where a plate's two copies are chosen (`_rk_part_ok`), and how many
    # cells read `nothing` for their scale (the copy that computes its own).
    versions = Int[]
    fallback = Ref(0)
    # Divisions that compute their exponential where they stand.
    unscaled = Ref(0)
    function visit(ex, depth)
        ex isa RK._PlateProgram && return visit(ex.ast, depth)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        heads[ex.head] = get(heads, ex.head, 0) + 1
        if ex.head === :call && first(ex.args) in (GlobalRef(RK, :_rk_div_by_scale),
                                                    GlobalRef(RK, :_rk_div_by_finite_scale),
                                                    GlobalRef(RK, :_rk_div_by_unit_scale),
                                                    GlobalRef(RK, :_rk_div_by_unit_inv))
            push!(scales, depth)
        end
        ex.head === :call && first(ex.args) == GlobalRef(RK, :_rk_part_ok) && push!(versions, depth)
        ex.head === :call && first(ex.args) == GlobalRef(RK, :_rk_div_by_unit_of) &&
            length(ex.args) == 6 && ex.args[6] === nothing && (fallback[] += 1)
        ex.head === :call && first(ex.args) == GlobalRef(RK, :_rk_div_by_of) &&
            length(ex.args) == 5 && ex.args[5] === nothing && (fallback[] += 1)
        ex.head === :call && first(ex.args) == GlobalRef(RK, :_rk_div_by_of) &&
            length(ex.args) == 4 && (unscaled[] += 1)
        ex.head === :call && first(ex.args) == GlobalRef(RK, :_rk_div_by_unit_of) &&
            length(ex.args) == 5 && (unscaled[] += 1)
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), ex.args)
    end
    visit(ast, 0)
    (; heads, scales, versions, fallback = fallback[], unscaled = unscaled[])
end

@testset "one reciprocal exponential per evaluation, including bound data" begin
    @test Base.get_extension(RK, :ReactiveKernelsEnzymeExt) !== nothing
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    shapes = []
    for n in (0, 1, 7, 257)
        x = [0.25 + i / 1000 for i in 1:n]
        k = prepare(shared_divisor; bound = (; x))
        candidates = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) === nothing ?
            (k,) : (k, prepare_nonallocating(k, 0.3))
        push!(shapes, inventory(code_expr(k)).heads)
        for candidate in candidates
            report = inventory(code_expr(candidate))
            # Before the loops: whether the reciprocal is finite, and the one
            # that copy's cells read. The other copy's cells compute their own.
            @test report.scales == [0, 0]
            @test report.versions == [0] && report.unscaled == 0
            ad = prepare_ad(candidate, backend, 0.3; active = :u)
            for u in (-2.0, 0.3, 3.0)
                expected = 3sum(x) * exp(-u)
                value, derivative = ad_value_and_gradient(ad, u)
                @test value ≈ expected
                @test derivative ≈ -expected
            end
        end
    end
    # Empty/singleton bound inputs simplify some reads. Increasing a general
    # plate from 7 to 257 cells must not replicate bodies or control regions.
    for head in (:for, :while, :if)
        @test all(s -> get(s, head, 0) == get(first(shapes), head, 0), shapes)
    end
    @test sum(values(last(shapes))) <= sum(values(shapes[end - 1]))
    # A single prepared program accepts changed lengths and values. Both
    # operands differentiate through the ordinary backend path.
    k = prepare(shared_divisor)
    for x in (Float64[], [0.25], [0.25, 0.5, 1.0])
        expected = 3sum(x) * exp(-0.3)
        dx = zero(x)
        du = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
            Enzyme.Active(0.3), Enzyme.Duplicated(copy(x), dx))[1][1]
        @test k(0.3, x) ≈ expected
        @test du ≈ -expected
        @test dx ≈ fill(3exp(-0.3), length(x))
    end
end

# The dotted form: one number's exponential divides every entry.
@kernel dotted_divisor(u::Float64, x::Vector{Float64}) = begin
    z = (x .- 0.25) ./ exp(u)
    total = sum(z)
    return total
end
@kernel dotted_unit_divisor(u::Float64, x::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    total = sum((x .- 0.25) ./ s)
    return total
end
@kernel dotted_entries(u::Float64, x::Vector{Float64}) = begin
    plain = x ./ exp(u)
    unit = x ./ (1.0 * exp(u))
    return (plain, unit)
end
# An exponential of each entry stays with its entry.
@kernel dotted_own_divisors(u::Vector{Float64}, x::Vector{Float64}) = begin
    total = sum(x ./ exp.(u))
    return total
end
# An exponent that is not a name: read from a vector, or computed in place.
@kernel dotted_read_divisor(q::Vector{Float64}, x::Vector{Float64}) = begin
    z = x ./ exp(q[2])
    total::Float64 = sum(z)
    return total
end
const EXPONENTS = Ref(0)
computed_exponent(q) = (EXPONENTS[] += 1; q[1] * q[2])
@kernel dotted_computed_divisor(q::Vector{Float64}, x::Vector{Float64}) = begin
    z = x ./ exp(computed_exponent(q))
    return z
end
@kernel dotted_whole_divisor(u::Int, x::Vector{Float64}) = begin
    z = x ./ exp(u)
    total::Float64 = sum(z)
    return total
end
mentions(ex, name) = 0
mentions(ex::RK._PlateProgram, name) = mentions(ex.ast, name)
mentions(ex::Expr, name) = sum(a -> mentions(a, name), ex.args; init = 0)
mentions(ex::GlobalRef, name) = ex == GlobalRef(RK, name) ? 1 : 0

@testset "a dotted division takes one number's exponential once" begin
    x = [0.25 + i / 7 for i in 1:9]
    for (kernel, part) in ((dotted_divisor, :_rk_half_scale), (dotted_unit_divisor, :_rk_unit_half_scale))
        k = prepare(kernel)
        candidates = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) === nothing ?
            (k,) : (k, prepare_nonallocating(kernel, 0.3, x))
        for candidate in candidates
            # The shared part is an operand of the broadcast, which a sum in the
            # non-allocating form spells twice (its buffer, and the shape it
            # reduces). No division is left that takes its own exponential.
            @test mentions(code_expr(candidate), part) in 1:2
            @test inventory(code_expr(candidate)).unscaled == 0
            for u in (-2.0, 0.3, 3.0)
                dx = zero(x)
                du = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                    Enzyme.Active(u), Enzyme.Duplicated(copy(x), dx))[1][1]
                @test candidate(u, x) ≈ sum(x .- 0.25) * exp(-u)
                @test du ≈ -sum(x .- 0.25) * exp(-u)
                @test dx ≈ fill(exp(-u), length(x))
            end
        end
    end
    # Every entry has the value it had when it took its own exponential, also
    # where `exp(u)` or its reciprocal is not finite.
    k = prepare(dotted_entries)
    entries = [0.0, -0.7, 1e-300, -1e300, 5.0e-324, Inf, NaN]
    for u in (-Inf, -1420.0, -745.2, -709.9, -1.3, 0.0, 36.0, 709.9, 745.2, 1420.0, Inf, NaN)
        plain, unit = k(u, entries)
        @test isequal(plain, [RK._rk_div_by_of(xi, exp, u) for xi in entries])
        @test isequal(unit, [RK._rk_div_by_unit_of(xi, 1.0, exp, u) for xi in entries])
    end
    k = prepare(dotted_own_divisors)
    @test mentions(code_expr(k), :_rk_half_scale) == 0
    @test k([0.5, -0.5], [1.0, 2.0]) ≈ exp(-0.5) + 2exp(0.5)
    k = prepare(dotted_read_divisor)
    @test mentions(code_expr(k), :_rk_half_scale) == 1
    @test k([0.1, 0.3], x) ≈ sum(x) * exp(-0.3)
    dq = zeros(2)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
        Enzyme.Duplicated([0.1, 0.3], dq), Enzyme.Const(x))
    @test dq ≈ [0.0, -sum(x) * exp(-0.3)]
    # What gives the exponent runs once, as it is written once.
    k = prepare(dotted_computed_divisor)
    EXPONENTS[] = 0
    @test k([2.0, 0.3], x) ≈ x .* exp(-0.6)
    @test EXPONENTS[] == 1
    if Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing
        # Typed: a plain `args...` boxes the result, 16 bytes that are not the kernel's.
        warm_bytes(k::K, args::Vararg{Any,N}) where {K,N} = (k(args...); k(args...); @allocated k(args...))
        # A whole number has no shared part; its operand must not allocate either.
        for (kernel, args) in ((dotted_divisor, (0.3, x)), (dotted_unit_divisor, (0.3, x)),
                               (dotted_read_divisor, ([0.1, 0.3], x)), (dotted_whole_divisor, (2, x)))
            k = prepare_nonallocating(kernel, args...)
            @test k(args...) ≈ prepare(kernel)(args...)
            warm_bytes(k, args...)
            @test warm_bytes(k, args...) == 0
        end
    end
    # Other numbers and types take the call without a shared part.
    for u in (0.3f0, 0.3, Float16(0.3), big"0.3"), y in (0.7, 0.7 + 0.2im)
        half = RK._rk_half_scale(exp, u)
        @test (half === nothing) == (u isa BigFloat)
        @test isequal(RK._rk_div_by_half_of(y, exp, u, half), RK._rk_div_by_of(y, exp, u))
        half = RK._rk_unit_half_scale(1.0, exp, u)
        @test isequal(RK._rk_div_by_unit_half_of(y, 1.0, exp, u, half), RK._rk_div_by_unit_of(y, 1.0, exp, u))
    end
end

@testset "a scale behind an inlined call's argument check is read through it" begin
    x = [0.25, 0.5, 1.0]
    for (kernel, args, oracle) in
            ((called_divisor, (x,), (u, x) -> sum(x) * exp(-u)),
             (called_unit_divisor, (0.2, x), (u, m, x) -> sum(log1p(((xi - m) * exp(-u))^2) for xi in x)))
        k = prepare(kernel)
        literal = prepare(kernel; simplify = false)
        # The call keeps its boundary, and the cells read one reciprocal
        # computed before their loop, in the copy of it where that is finite.
        @test occursin("checked_call", string(code_expr(literal)))
        @test occursin("checked_call", string(code_expr(k)))
        report = inventory(code_expr(k))
        @test report.scales == [0, 0] && report.versions == [0]
        @test report.unscaled == 0
        @test isempty(inventory(code_expr(literal)).scales)
        for u in (-2.0, 0.3, 3.0)
            @test k(u, args...) ≈ oracle(u, args...)
            @test k(u, args...) ≈ literal(u, args...)
            du = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                Enzyme.Active(u), map(Enzyme.Const, args)...)[1][1]
            dl = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(literal), Enzyme.Active,
                Enzyme.Active(u), map(Enzyme.Const, args)...)[1][1]
            @test du ≈ dl
        end
        # The argument check still runs.
        @test_throws Exception k(1, args...)
    end
end

@testset "a scale divided in an arm of a guard on it is read in the copy where it is finite" begin
    x = [0.25, 0.5, 1.0]
    k = prepare(called_guarded_divisor)
    literal = prepare(called_guarded_divisor; simplify = false)
    report = inventory(code_expr(k))
    @test !isempty(report.scales) && all(==(0), report.scales)
    @test !isempty(report.versions)
    @test report.unscaled == 0
    @test isempty(inventory(code_expr(literal)).scales)
    oracle(u) = exp(u) > 0 ? sum(log1p((xi * exp(-u))^2) for xi in x) : -Inf
    gradient(kernel, u) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(kernel), Enzyme.Active,
        Enzyme.Active(u), Enzyme.Const(x))[1][1]
    for u in (-2.0, 0.3, 3.0)
        @test k(u, x) ≈ oracle(u)
        @test k(u, x) ≈ literal(u, x)
        @test gradient(k, u) ≈ gradient(literal, u)
    end
    # Where the scale underflows the guard fails (-800), and where its
    # reciprocal overflows the plate's other copy runs (-709.5: each cell's
    # residual overflows, as the literal's does). Where the scale overflows,
    # the literal's reverse is NaN and the stable division's is the slope of
    # a vanishing residual, as before the guard.
    @test k(-800.0, x) == literal(-800.0, x) == -Inf
    @test gradient(k, -800.0) === gradient(literal, -800.0) === 0.0
    @test k(-709.5, x) == literal(-709.5, x) == Inf
    stable, authored = gradient(k, -709.5), gradient(literal, -709.5)
    @test isnan(authored) ? isnan(stable) : stable == authored
    for u in (705.0, 800.0)
        @test k(u, x) == literal(u, x) == 0.0
        @test gradient(k, u) == 0.0
    end
end

# The scale divided behind several choices: a choice in an arm of another, and a
# choice in a branch of the cell. The `log1p` keeps the division in the cell.
@kernel nested_choice_divisor(u::Float64, m::Float64, x::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(x) do xi
        log1p(((xi - m) / (s == 0 ? (xi == m ? 1.0 : s) : s))^2)
    end
    total = sum(cells)
    return total
end
@kernel nested_choice_unit_divisor(u::Float64, m::Float64, x::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(x) do xi
        log1p(((xi - m) / (xi == m ? 1.0 : (xi == 9 ? 2.0 : s)))^2)
    end
    total = sum(cells)
    return total
end
@kernel choice_in_branch_divisor(u::Float64, m::Float64, x::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(x) do xi
        xi > -0.5 ? (xi < 2 ? log1p(((xi - m) / (xi == m ? 1.0 : s))^2) : 0.25) : 0.5
    end
    total = sum(cells)
    return total
end
@kernel choice_in_branch_unit_divisor(u::Float64, m::Float64, x::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(x) do xi
        xi > -0.5 ? log1p(((xi - m) / (s == 0 ? (xi == m ? 1.0 : s) : s))^2) : 0.5
    end
    total = sum(cells)
    return total
end
# The slope of a Normal law by its scale, with the law's guard written out in
# each of its divisions.
@kernel guarded_scale_slope(u::Float64, m::Float64, x::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(x) do xi
        s == 0 && xi == m ? 0.0 :
            (xi - m) / (s == 0 ? (xi == m ? 1.0 : s) : s) / (s == 0 ? (xi == m ? 1.0 : s) : s) *
            ((xi - m) / (s == 0 ? (xi == m ? 1.0 : s) : s))
    end
    total = sum(cells)
    return total
end

@testset "a scale behind several choices is computed once" begin
    m = 0.25
    x = [-0.75, m, 0.5, 1.0, 3.0, 9.0]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    gradient(kernel, u, x) =
        ad_value_and_gradient(prepare_ad(kernel, backend, u, m, x; active = :u), u, m, x)[2]
    agree(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-12)
    for kernel in (nested_choice_divisor, nested_choice_unit_divisor, choice_in_branch_divisor,
                   choice_in_branch_unit_divisor, guarded_scale_slope)
        literal = prepare(kernel; simplify = false)
        for k in (prepare(kernel), prepare_nonallocating(kernel, 0.3, m, x))
            report = inventory(code_expr(k))
            # Every division reads what is computed before the loop.
            @test report.unscaled == 0
            @test !isempty(report.scales) && all(==(0), report.scales)
            for u in (-2.0, 0.3, 3.0), cells in (x, x[1:2], [m], Float64[])
                @test agree(k(u, m, cells), literal(u, m, cells))
                @test agree(gradient(k, u, cells), gradient(literal, u, cells))
            end
            # No scale, one whose reciprocal overflows, and a large one.
            for u in (-800.0, -709.5, 300.0), cells in (x, [m, m], [-0.75])
                @test agree(k(u, m, cells), literal(u, m, cells))
            end
            # Cells that divide by something else, or not at all, give the
            # scale no slope, also where its reciprocal overflows.
            kernel === guarded_scale_slope || for u in (-800.0, -709.5, 0.3)
                @test gradient(k, u, [m, m]) == 0.0
            end
        end
        # The data's length does not change the program (both have cells on
        # either side of every branch).
        shapes = [inventory(code_expr(prepare(kernel; bound = (; x = [0.1i - 1 for i in 1:n])))).heads for n in (40, 400)]
        @test shapes[1] == shapes[2]
    end
end

# What only an arm computes stays in it.
const ARM_EXPONENTS = Ref(0)
positive_exponent(u) = (ARM_EXPONENTS[] += 1; u > 0 ? u : throw(DomainError(u)))
@kernel throwing_arm_divisor(u::Float64, x::Vector{Float64}) = begin
    cells = plate(x) do xi
        xi > 0 ? log1p((xi / (xi == 1 ? 1.0 : exp(positive_exponent(u))))^2) : 0.5
    end
    total = sum(cells)
    return total
end
# A number whose exponential throws.
struct NoExponential <: Real end
Base.exp(::NoExponential) = throw(DomainError("no exponential"))
@kernel arm_exponential_divisor(u::Real, x::Vector{Float64}) = begin
    cells = plate(x) do xi
        xi > 0 ? xi / (xi == 1 ? 1.0 : exp(u)) : 0.5
    end
    return cells
end

@testset "what only an arm behind a choice computes stays there" begin
    k = prepare(throwing_arm_divisor)
    ARM_EXPONENTS[] = 0
    @test k(-1.0, [-1.0, 1.0, 0.0]) ≈ 1 + log(2)
    @test ARM_EXPONENTS[] == 0
    @test_throws DomainError k(-1.0, [-1.0, 1.0, 2.0])
    ARM_EXPONENTS[] = 0
    @test k(0.5, [-1.0, 1.0, 2.0, 3.0]) ≈ 0.5 + log(2) + log1p((2exp(-0.5))^2) + log1p((3exp(-0.5))^2)
    @test ARM_EXPONENTS[] == 2
    k = prepare(arm_exponential_divisor)
    @test k(NoExponential(), [-1.0, 1.0]) == [0.5, 1.0]
    @test_throws Exception k(NoExponential(), [-1.0, 2.0])
    @test k(0.5, [-1.0, 1.0, 2.0]) ≈ [0.5, 1.0, 2exp(-0.5)]
end

@testset "stable tails, per-cell coordinates and inactive arms" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    k = prepare(shared_divisor)
    for (u, x) in ((710.0, [1e300]), (-700.0, [1e-300]))
        expected = Float64(3sum(big.(x)) * exp(-big(u)))
        ad = prepare_ad(k, backend, u, x; active = :u)
        value, derivative = ad_value_and_gradient(ad, u, x)
        @test value ≈ expected rtol = 1e-13
        @test derivative ≈ -expected rtol = 1e-13
    end
    varying = prepare(varying_divisor)
    @test isempty(inventory(code_expr(varying)).scales)
    u, x = [-0.5, 0.3, 0.7], [0.25, 0.5, 1.0]
    @test varying(u, x) ≈ sum(x .* exp.(-u))
    guarded = prepare(guarded_divisor)
    for x in (Float64[], [-1.0, -2.0])
        @test guarded(-800.0, x) == 0.0
        ad = prepare_ad(guarded, backend, -800.0, x; active = :u)
        @test ad_value_and_gradient(ad, -800.0, x) == (0.0, 0.0)
    end
    empty_ad = prepare_ad(k, backend, -800.0, Float64[]; active = :u)
    @test ad_value_and_gradient(empty_ad, -800.0, Float64[]) == (0.0, 0.0)
    nested = prepare(nested_divisor)
    for groups in (Vector{Vector{Float64}}(), [Float64[], Float64[]])
        ad = prepare_ad(nested, backend, -800.0, groups; active = :u)
        @test ad_value_and_gradient(ad, -800.0, groups) == (0.0, 0.0)
    end
    groups = [[0.25, 0.5], Float64[], [1.0]]
    nested_ad = prepare_ad(nested, backend, 0.3, groups; active = :u)
    value, derivative = ad_value_and_gradient(nested_ad, 0.3, groups)
    @test value ≈ 1.75exp(-0.3)
    @test derivative ≈ -value
    literal = prepare(shared_divisor; simplify = false)
    @test isempty(inventory(code_expr(literal)).scales)
    @test k(0.3, x) ≈ literal(0.3, x)
end

function grouped_oracle(u, q, idx, x)
    z = (x .- q[idx]) .* exp(-u)
    dq = zero(q)
    for i in eachindex(idx)
        dq[idx[i]] -= 2z[i] / (1 + z[i]^2) * exp(-u)
    end
    sum(log1p.(z .^ 2)), sum(-2z .^ 2 ./ (1 .+ z .^ 2)), dq
end

# Snag radon-slope-valu-0c41c09b: the run-grouped arm computed `exp(-u)` in
# every cell while the flat arm read the hoisted scale, so a varying-slope
# Normal model's density cost more than its own gradient.
@testset "a run-grouped reduction reads its plate's one scale" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    cache = PreparationCache()
    q = [0.1, -0.4, 0.3]
    shapes = Dict{Bool,Vector{Any}}(true => [], false => [])
    # Long and unequal groups, including a repeated key; the short, empty
    # and one-cell cases exercise the flat loop.
    for idx in (repeat([1, 2, 3], inner = 8), repeat([1, 2, 3], inner = 64),
                [fill(2, 17); fill(1, 8); fill(3, 9); fill(1, 13)],
                repeat([3, 1], inner = 256), Int[], [2], repeat([1, 2, 3], inner = 2))
        x = [sin(i / 3) / 2 for i in eachindex(idx)]
        k = prepare!(cache, grouped_divisor; bound = (; idx, x))
        grouped = occursin("run_partial", string(k.ast))
        @test grouped == (length(idx) >= 24)
        push!(shapes[grouped], inventory(code_expr(k)).heads)
        candidates = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) === nothing ?
            (k,) : (k, prepare_nonallocating(k, 0.3, q))
        # At u = 800 the reciprocal underflows to zero: value and derivatives
        # are finite zeros. At u = -800 it overflows, which an empty plate
        # never reads: its derivative stays zero.
        us = isempty(idx) ? (-800.0, 0.3) : (-2.0, 0.3, 3.0, 800.0)
        for candidate in candidates
            report = inventory(code_expr(candidate))
            # Scales run before every loop (one per copy of the plate: its
            # direct and broadcast reads), and no cell computes its own.
            @test !isempty(report.scales) && all(iszero, report.scales)
            @test report.unscaled == 0
            by_u = prepare_ad(candidate, backend, 0.3, q; active = :u)
            by_q = prepare_ad(candidate, backend, 0.3, q; active = :q)
            for u in us, qv in (q, [-0.8, 0.6, 1.2])
                value, du, dq = grouped_oracle(u, qv, idx, x)
                @test candidate(u, qv) ≈ value rtol = 1e-12 atol = 1e-14
                v, g = ad_value_and_gradient(by_u, u, qv)
                @test v ≈ value rtol = 1e-12 atol = 1e-14
                @test g ≈ du rtol = 1e-12 atol = 1e-14
                v, g = ad_value_and_gradient(by_q, u, qv)
                @test v ≈ value rtol = 1e-12 atol = 1e-14
                @test g ≈ dq rtol = 1e-11 atol = 1e-14
            end
        end
    end
    # More data of one schedule replicates no body or control region.
    for head in (:for, :while, :if)
        @test all(s -> get(s, head, 0) == get(first(shapes[true]), head, 0), shapes[true])
    end
end

# A function that declares the part of its work its second argument decides
# (`_rk_shared_part`), and the product it is while that part is the whole of
# it. Its limit is well inside the range of `exp`, so the formula beyond it is
# exercised with ordinary numbers.
const PART_LIMIT = 30.0
part_applies(t) = abs(t) <= PART_LIMIT
reciprocal_part(t) = exp(clamp(-t, -PART_LIMIT, PART_LIMIT))
beyond_limit(d, t) = d == 0 ? zero(d) : sign(d) * exp(log(abs(d)) - t)
scaled(d, t) = part_applies(t) ? d * exp(-t) : beyond_limit(d, t)
scaled(d, t, part) = part_applies(t) ? d * part : beyond_limit(d, t)
RK._rk_shared_part(::typeof(scaled)) = (part = reciprocal_part, positions = (2,), arity = 2,
    product = (condition = part_applies, cell = 1))

# Every cell passes the same `t`: a sum whose cells read their own location, a
# sum with one location for all of them, and a plate that keeps its values.
@kernel shared_part_sum(t::Float64, m::Vector{Float64}, x::Vector{Float64}) = begin
    cells = plate(m, x) do mi, xi
        -0.5 * scaled(xi - mi, t)^2 - t
    end
    total = sum(cells)
    return total
end
@kernel shared_part_location(t::Float64, mu::Float64, x::Vector{Float64}) = begin
    cells = plate(x) do xi
        -0.5 * scaled(xi - mu, t)^2 - t
    end
    total = sum(cells)
    return total
end
@kernel shared_part_values(t::Float64, x::Vector{Float64}) = begin
    cells = plate(x) do xi
        scaled(xi, t)
    end
    return cells
end
# The operand differs by cell, and the call sits in a lazy arm of the cell.
@kernel varying_part(t::Vector{Float64}, x::Vector{Float64}) = begin
    cells = plate(t, x) do ti, xi
        -0.5 * scaled(xi, ti)^2 - ti
    end
    total = sum(cells)
    return total
end
@kernel guarded_part(t::Float64, x::Vector{Float64}) = begin
    cells = plate(x) do xi
        xi > 0 ? scaled(xi, t) : 0.0
    end
    total = sum(cells)
    return total
end

# Calls of `f` in a program, as (loop depth, number of arguments).
function calls_of(f, ast)
    found = Tuple{Int,Int}[]
    function visit(ex, depth)
        ex isa RK._PlateProgram && return visit(ex.ast, depth)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        # The programs of the first cell say what the cells compute; they stand
        # ahead of the loop and are no part of it.
        ex.head === :call && RK._plate_first_cell_call(first(ex.args)) && return
        ex.head === :call && RK._rw_resolve(first(ex.args), RK) === f &&
            push!(found, (depth, length(ex.args) - 1))
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), ex.args)
    end
    visit(ast, 0)
    found
end

# Calls whose last argument is a local assigned from a call of `part`, as
# (loop depth, number of arguments): where the value computed once is read. It
# finds a call whatever its callee is, so also one made through a plate's
# callable slot, which `calls_of` cannot name.
function reads_of(part, ast)
    locals, found = Set{Symbol}(), Tuple{Int,Int}[]
    function collect_locals(ex)
        ex isa RK._PlateProgram && return collect_locals(ex.ast)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        ex.head === :(=) && ex.args[1] isa Symbol && ex.args[2] isa Expr &&
            ex.args[2].head === :call && RK._rw_resolve(first(ex.args[2].args), RK) === part &&
            push!(locals, ex.args[1])
        foreach(collect_locals, ex.args)
    end
    function visit(ex, depth)
        ex isa RK._PlateProgram && return visit(ex.ast, depth)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        ex.head === :call && length(ex.args) > 1 && last(ex.args) in locals &&
            push!(found, (depth, length(ex.args) - 1))
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), ex.args)
    end
    collect_locals(ast)
    visit(ast, 0)
    found
end

@testset "a declared shared part runs once before the cells" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    m = [0.1, -0.4, 0.3, 0.0, 1.2]
    x = [0.25, 0.5, -1.0, 0.0, 1.7]
    density(t, loc, obs) = sum(-0.5 .* ((obs .- loc) .* exp(-t)) .^ 2 .- t; init = 0.0)
    slope(t, loc, obs) = sum(((obs .- loc) .* exp(-t)) .^ 2 .- 1; init = 0.0)

    for (kernel, location) in ((shared_part_sum, m), (shared_part_location, 0.2))
        k = prepare(kernel)
        code = code_expr(k)
        # The part is computed outside every loop, and no cell computes the
        # exponential the two-argument method holds: a loop calls the method
        # that takes the part, or multiplies by it.
        parts = calls_of(reciprocal_part, code)
        @test !isempty(parts) && all(==((0, 1)), parts)
        @test all(c -> first(c) > 0 && last(c) == 3, calls_of(scaled, code))
        # The sum decides the condition once and its factored cells multiply.
        @test any(c -> first(c) == 0, calls_of(part_applies, code))
        @test occursin("#factored", string(code))
        literal = prepare(kernel; simplify = false)
        @test isempty(calls_of(reciprocal_part, code_expr(literal)))
        @test all(c -> first(c) > 0 && last(c) == 2, calls_of(scaled, code_expr(literal)))
        @test !isempty(calls_of(scaled, code_expr(literal)))
        ad = prepare_ad(k, backend, 0.3, location, x; active = :t)
        for t in (-2.0, 0.3, 3.0, 29.5, -29.5)
            @test k(t, location, x) ≈ density(t, location, x) rtol = 1e-13
            @test k(t, location, x) ≈ literal(t, location, x) rtol = 1e-13
            value, derivative = ad_value_and_gradient(ad, t, location, x)
            @test value ≈ density(t, location, x) rtol = 1e-13
            @test derivative ≈ slope(t, location, x) rtol = 1e-12
        end
        # Beyond the limit the product is not the function: the plate's own
        # loop runs, and its cells read the other formula.
        for t in (31.0, -31.0, 45.0)
            expected = Float64(sum(-0.5 .* ((big.(x) .- big.(location)) .* exp(-big(t))) .^ 2 .- t))
            @test k(t, location, x) ≈ expected rtol = 1e-13
            @test k(t, location, x) ≈ literal(t, location, x) rtol = 1e-14
            value, derivative = ad_value_and_gradient(ad, t, location, x)
            @test value ≈ expected rtol = 1e-13
            @test derivative ≈ Float64(sum(((big.(x) .- big.(location)) .* exp(-big(t))) .^ 2 .- 1)) rtol = 1e-12
        end
    end
    # An empty plate evaluates neither the condition's part nor a cell.
    empty_ad = prepare_ad(prepare(shared_part_sum), backend, 0.3, Float64[], Float64[]; active = :t)
    @test ad_value_and_gradient(empty_ad, -800.0, Float64[], Float64[]) == (0.0, 0.0)

    # A plate that keeps its values has no sum to decide the condition in:
    # each cell calls the method that takes the part. Its body is one bare
    # call, which the plate makes through its callable slot, so the call is
    # found by the value it reads.
    kept = prepare(shared_part_values)
    code = code_expr(kept)
    parts = calls_of(reciprocal_part, code)
    @test !isempty(parts) && all(==((0, 1)), parts)
    readers = reads_of(reciprocal_part, code)
    @test !isempty(readers) && all(c -> first(c) > 0 && last(c) == 3, readers)
    @test isempty(calls_of(scaled, code))
    for t in (0.3, -29.5, 31.0, -45.0)
        @test kept(t, x) == scaled.(x, t)
    end

    # An operand that differs by cell, and a call a cell may not reach, stay
    # as written.
    for (kernel, t) in ((varying_part, [0.3, -0.2, 0.5, 31.0, -1.0]), (guarded_part, 0.3))
        code = code_expr(prepare(kernel))
        @test isempty(calls_of(reciprocal_part, code))
        @test isempty(calls_of(part_applies, code))
        @test all(c -> last(c) == 2, calls_of(scaled, code))
    end
    varying = prepare(varying_part)
    t = [0.3, -0.2, 0.5, 31.0, -1.0]
    @test varying(t, x) ≈ sum(-0.5 .* scaled.(x, t) .^ 2 .- t)
    guarded = prepare(guarded_part)
    @test guarded(0.3, x) ≈ sum(xi -> xi > 0 ? scaled(xi, 0.3) : 0.0, x)
    @test guarded(-800.0, [-1.0, -2.0]) == 0.0
end

# Todo 1l11ff9: a Normal law's lazy denominator computed `exp(-u)` in every
# cell of a density whose gradient was cheaper. Each cell now reads one
# reciprocal computed before the cells: in the arm the plate unswitches where
# the scale is not zero, always; in the lazy arm, in the copy of the plate
# where the reciprocal is finite, and no cell branches on that. A scale
# `exp(u)` with no unit factor is read the same way.
# Where the scale is a positive Float64, the value and its derivative in `u`.
function lazy_oracle(u, m, x)
    z = (big.(x) .- big(m)) .* exp(-big(u))
    Float64(sum(log1p.(z .^ 2))), Float64(sum(-2z .^ 2 ./ (1 .+ z .^ 2)))
end

@testset "a reciprocal reads its plate's finite scale, in a lazy arm too" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    nonallocating = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing
    for kernel in (lazy_unit_divisor, lazy_divisor, unit_divisor)
        literal = prepare(kernel; simplify = false)
        for n in (0, 1, 7, 257)
            x = [0.25 + i / 1000 for i in 1:n]
            k = prepare(kernel; bound = (; x))
            candidates = nonallocating ? (k, prepare_nonallocating(k, 0.3, 0.1)) : (k,)
            for candidate in candidates
                report = inventory(code_expr(candidate))
                n == 0 || @test !isempty(report.scales) && all(iszero, report.scales)
                @test report.unscaled == 0
                # The plate runs in two copies, chosen outside every loop.
                @test all(iszero, report.versions)
                n > 0 && @test !isempty(report.versions) && report.fallback > 0
                ad = prepare_ad(candidate, backend, 0.3, 0.1; active = :u)
                # At 800 the reciprocal underflows to a finite zero.
                for u in (-2.0, 0.3, 3.0, 800.0), m in (0.1, 0.251)
                    value, du = lazy_oracle(u, m, x)
                    @test candidate(u, m) ≈ value rtol = 1e-12 atol = 1e-14
                    v, g = ad_value_and_gradient(ad, u, m)
                    @test v ≈ value rtol = 1e-12 atol = 1e-14
                    @test g ≈ du rtol = 1e-12 atol = 1e-14
                    u < 700 && @test candidate(u, m) ≈ literal(u, m, x) rtol = 1e-13
                end
                # The generated plate reverse differentiates every copy: where
                # the part is finite its cells read the reciprocal
                # (`_rw_part_value`), elsewhere each computes its own, given
                # `nothing` in the part's place.
                if n > 0
                    @test all(r -> last(r) == "rule",
                              with_plate_reverse(() -> plate_reverse_report(candidate, 1), true))
                    rule = with_plate_reverse(true) do
                        prepare_ad(candidate, backend, 0.3, 0.1; active = :u)
                    end
                    for u in (-2.0, 0.3, 3.0, 709.8, 710.0, 800.0), m in (0.1, 0.251)
                        value, du = lazy_oracle(u, m, x)
                        v, g = ad_value_and_gradient(rule, u, m)
                        @test v ≈ value rtol = 1e-12 atol = 1e-14
                        @test g ≈ du rtol = 1e-12 atol = 1e-14
                    end
                end
                # Below -709.78 the reciprocal overflows, so each cell (in the
                # lazy arm, each cell that selects it) applies its own in two
                # factors. These residuals overflow there, as the literal's do.
                for u in (-800.0, -746.0, -709.0)
                    @test isequal(candidate(u, 0.1), literal(u, 0.1, x))
                end
            end
        end
    end
    # Every cell equal to `m` under a zero scale: no cell selects the arm, and
    # its overflowed reciprocal reaches neither the value nor the derivative.
    for kernel in (lazy_unit_divisor, lazy_divisor)
        k = prepare(kernel; bound = (; x = [0.5, 0.5]))
        ad = prepare_ad(k, backend, -800.0, 0.5; active = :u)
        @test ad_value_and_gradient(ad, -800.0, 0.5) == (0.0, 0.0)
    end
    # What each copy's cells read agrees with the helper alone: the part's
    # scale or the copy's reciprocal where it is usable, to rounding (the helper
    # applies its exponential in two factors), and `nothing` elsewhere, exactly.
    near(a, b, T) = isapprox(a, b; rtol = 8eps(T), atol = 8nextfloat(zero(T)))
    for T in (Float16, Float32, Float64), u in (-800, -746, -88, -11, 0.3, 11, 88, 800)
        U = T(u)
        part = RK._rk_div_by_unit_scale(1.0, exp, U)
        # The literal Float64 unit promotes the reciprocal even for a
        # Float16/Float32 coordinate, just as the four-argument helper does.
        @test part.ok == isfinite(exp(-Float64(U)))
        @test RK._rk_part_ok(part) == part.ok
        plain = RK._rk_div_by_finite_scale(exp, U)
        @test plain.ok == isfinite(exp(-U))
        for y in (T(0.7), T(-2.5), 0.7)
            alone = RK._rk_div_by_of(y, exp, U)
            plain.ok && @test near(RK._rk_div_by_of(y, exp, U, RK._rk_part_scale(plain)), alone, T)
            plain.ok && @test RK._rk_div_by_scale(exp, U) === RK._rk_part_scale(plain)
            @test isequal(RK._rk_div_by_of(y, exp, U, nothing), alone)
            alone = RK._rk_div_by_unit_of(y, 1.0, exp, U)
            part.ok && @test near(RK._rk_div_by_unit_of(y, 1.0, exp, U, RK._rk_part_scale(part)), alone, Float64)
            part.ok && @test RK._rk_div_by_unit_inv(1.0, exp, U) === RK._rk_part_scale(part)
            @test isequal(RK._rk_div_by_unit_of(y, 1.0, exp, U, nothing), alone)
        end
    end
    @test RK._rk_div_by_unit_scale(1.0, exp, big"0.3") === nothing
    @test RK._rk_div_by_finite_scale(exp, big"0.3") === nothing
    @test RK._rk_div_by_unit_inv(1.0, exp, big"0.3") === nothing
    @test !RK._rk_part_ok(nothing) && RK._rk_part_scale(nothing) === nothing
    @test !RK._rk_div_by_unit_scale(1.0, exp, NaN).ok
    @test !RK._rk_part_ok(RK._rk_div_by_unit_scale(1.0, exp, NaN))
    @test isequal(RK._rk_div_by_unit_of(0.7, 1.0, exp, NaN, RK._rk_div_by_unit_inv(1.0, exp, NaN)), NaN)
    @test RK._rk_div_by_unit_of(0.7, 1.0, exp, big"0.3", nothing) == RK._rk_div_by_unit_of(0.7, 1.0, exp, big"0.3")
end

@testset "the generated plate reverse expands a unit-scaled reciprocal" begin
    # A Normal law over RKPPL's `1.0 * exp(u)` scale divides each cell through
    # `_rk_div_by_unit_of`, reading the reciprocal `_rk_div_by_unit_inv` once
    # ahead of the cells. The generated reverse expands both into their
    # methods, as it does `_rk_div_by_of` (`_RK_STABLE_HELPERS`).
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [0.25 + i / 1000 for i in 1:257]
    k, ad = with_plate_reverse(true) do
        k = prepare(unit_divisor; bound = (; x))
        k, prepare_ad(k, backend, 0.3, 0.1; active = :u)
    end
    @test plate_reverse_report(k) == [:total => "rule"]
    for u in (-2.0, 0.3, 3.0, 800.0), m in (0.1, 0.251)
        value, du = lazy_oracle(u, m, x)
        v, g = ad_value_and_gradient(ad, u, m)
        @test v ≈ value rtol = 1e-12 atol = 1e-14
        @test g ≈ du rtol = 1e-12 atol = 1e-14
    end
end

@testset "the generated plate reverse takes a lazy denominator's two copies" begin
    # A law's lazy denominator (`s == 0 && xi == m ? 1.0 : s`) runs its plate
    # in two copies (`_rw_versioned_loop`). The copy where the reciprocal is
    # finite reads it as `_rk_div_by_unit_inv` (`_rk_div_by_scale` without the
    # unit), which the generated reverse expands. Its cells read `s` only in
    # the guard, so the rule receives `s` without its derivative
    # (`_pr_zero_cotangents`, `EnzymeCore.ignore_derivatives`). Passed active,
    # the rule's zero cotangent met the overflowed partial of `exp(u)` above
    # u = 709.78: a NaN gradient where Enzyme's own reverse forms no adjoint.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    nonallocating = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing
    slots(ad) = [c for caches in RK._ad_owned_storage(ad) if caches isa Tuple
                 for c in caches if c isa RK._PlateTapeSlot]
    x = [0.25 + i / 1000 for i in 1:257]
    for kernel in (lazy_unit_divisor, lazy_divisor)
        k = prepare(kernel; bound = (; x))
        candidates = nonallocating ? (k, prepare_nonallocating(k, 0.3, 0.1)) : (k,)
        for candidate in candidates
            ad = with_plate_reverse(true) do
                prepare_ad(candidate, backend, 0.3, 0.1; active = :u)
            end
            @test with_plate_reverse(() -> plate_reverse_report(candidate), true) == [:total => "rule"]
            for u in (-2.0, 0.3, 3.0, 709.7, 709.8, 800.0), m in (0.1, 0.251)
                value, du = lazy_oracle(u, m, x)
                v, g = ad_value_and_gradient(ad, u, m)
                @test v ≈ value rtol = 1e-12 atol = 1e-14
                @test g ≈ du rtol = 1e-12 atol = 1e-14
            end
            # These cells share no work between their value and their slope
            # in the copy that reads the reciprocal, and only scalars are
            # active: no one-pass tape pays, and the call runs inline
            # (`_pr_part_query`). Counting the other copy's `exp` made the
            # rule take a logical tape: 1.4 to 2.1 times the instructions of
            # the backend's own reverse at 257 and 4,000 rows.
            candidate isa RK.NonAllocatingKernel && @test isempty(slots(ad))
        end
        # Without a backend that passes an operand without its derivative,
        # the plate keeps the backend's ordinary reverse and says why.
        saved = RK._PR_INERT_REFUSAL[]
        try
            RK._PR_INERT_REFUSAL[] = "no backend here"
            @test with_plate_reverse(() -> plate_reverse_report(k), true) ==
                [:total => "its cells read `s` only where nothing is differentiated, and no backend here"]
        finally
            RK._PR_INERT_REFUSAL[] = saved
        end
    end
    # A mean `exp(a * xi)` is work the cell's value and slope share, so the
    # rule takes its one pass and receives `s`, read only in the guard. With
    # `s` passed active, the gradient in `u` was NaN at 709.8 and 800.
    k = prepare(lazy_exp_mean; bound = (; x))
    @test with_plate_reverse(() -> plate_reverse_report(k), true) == [:total => "rule"]
    candidates = nonallocating ? (k, prepare_nonallocating(k, 0.3, 0.1)) : (k,)
    for candidate in candidates
        on = with_plate_reverse(true) do
            prepare_ad(candidate, backend, 0.3, 0.1; active = (:u, :a))
        end
        off = with_plate_reverse(false) do
            prepare_ad(candidate, backend, 0.3, 0.1; active = (:u, :a))
        end
        for u in (-2.0, 0.3, 3.0, 709.7, 709.8, 800.0), a in (0.1, -0.4)
            v1, g1 = ad_value_and_gradient(on, u, a)
            v0, g0 = ad_value_and_gradient(off, u, a)
            @test isfinite(v0) && all(isfinite, g0)
            @test v1 ≈ v0 rtol = 1e-12 atol = 1e-14
            @test all(isapprox.(g1, g0; rtol = 1e-12, atol = 1e-14))
        end
        if candidate isa RK.NonAllocatingKernel
            @test length(slots(on)) == 1 && !only(slots(on)).declined
        end
    end
    # An adjoint that receives only zeros, or sums of such adjoints, is zero;
    # any other assignment (a product, a call, a destructuring, `-=`) is not.
    sweep(body...) = Expr(:function, :((s, u, ybar)), Expr(:block, :(s_bar = 0.0), :(u_bar = 0.0),
        :(for i in 1:3; t_bar = 0.0; u_bar = u_bar + ybar * i; $(body...); end), :((0.0, s_bar, u_bar))))
    @test RK._pr_zero_cotangents(sweep(:(s_bar = s_bar + t_bar)), [:s, :u]) == [:s]
    @test RK._pr_zero_cotangents(sweep(:(s_bar += t_bar + 0.0)), [:s, :u]) == [:s]
    @test RK._pr_zero_cotangents(sweep(:(s_bar = s_bar + ybar * t_bar)), [:s, :u]) == Symbol[]
    @test RK._pr_zero_cotangents(sweep(:(t_bar = u_bar), :(s_bar = s_bar + t_bar)), [:s, :u]) == Symbol[]
    @test RK._pr_zero_cotangents(sweep(:((s_bar, t_bar) = (t_bar, 0.0))), [:s, :u]) == Symbol[]
    @test RK._pr_zero_cotangents(sweep(:(s_bar -= t_bar)), [:s, :u]) == Symbol[]
    @test RK._pr_zero_cotangents(sweep(:(s_bar = s_bar + ybar)), [:s, :u]) == Symbol[]
end

@testset "unsupported operand types keep their original dispatch" begin
    for u in (0.3f0, 0.3, Float16(0.3)), y in (0.7, 0.7 + 0.2im, [0.7, 1.2])
        scale = RK._rk_div_by_scale(exp, u)
        @test RK._rk_div_by_of(y, exp, u, scale) ≈ RK._rk_div_by_of(y, exp, u) rtol = 8eps(typeof(u))
        y isa Real || @test isequal(RK._rk_div_by_of(y, exp, u, scale), y / exp(u))
    end
    for u in (big"0.3", [0.1 0.0; 0.0 0.2])
        @test RK._rk_div_by_scale(exp, u) === nothing
        y = u isa Matrix ? Matrix{Float64}(I, 2, 2) : 0.7
        @test RK._rk_div_by_of(y, exp, u, nothing) == RK._rk_div_by_of(y, exp, u)
    end
end

# A plate that runs in two copies (a lazy denominator) and computes shared work
# at its first cell (`log(s)`, which may throw, behind a call with an effect):
# the copy where the scale's reciprocal is not finite carries that work to its
# later cells.
const LAZY_FIRST_CALLS = Ref(0)
lazy_first_log(x) = (LAZY_FIRST_CALLS[] += 1; log(x))
@kernel lazy_first_cell(u::Float64, z::Vector{Float64}, groups::Vector{Int}, y::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(z[groups], y) do zi, yi
        ly = lazy_first_log(yi)
        -0.5 * ((ly - zi) / (s == 0 && ly == zi ? 1.0 : s))^2 - log(s) - ly
    end
    total::Float64 = sum(cells)
    return total
end

# Work that reads one axis of a two-axis plate: its value too is carried from
# one cell to the next.
@kernel lazy_two_axes(u::Float64, a::Vector{Float64}, b::Matrix{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(a, b) do ai, bj
        la = lazy_first_log(ai)
        lb = lazy_first_log(bj)
        -0.5 * ((la - lb) / (s == 0 && la == lb ? 1.0 : s))^2 - log(s)
    end
    total::Float64 = sum(cells)
    return total
end

@testset "both copies of a plate carry the work of its first cell" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    nonallocating = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing
    z = [0.1, -0.2, 0.3]
    groups = [1, 2, 3, 1, 2, 3, 1]
    y = [1.2 + 0.1i for i in 1:7]
    # `log(exp(u))` is `u` in the kernel too, so this holds where `exp` leaves the range.
    oracle(u) = sum(i -> -0.5 * ((log(y[i]) - z[groups[i]]) / exp(u))^2 - u - log(y[i]),
                    eachindex(y))
    # d/du of -r^2 exp(-2u) / 2 - u, summed over the cells.
    du(u) = sum(i -> (log(y[i]) - z[groups[i]])^2 * exp(-2u) - 1.0, eachindex(y))
    # Cells with no residual take the guard's `1.0` at a zero scale, so the
    # second copy has a finite value, and its slope in `u` is -1 per cell.
    levels = [1.3, 1.7, 2.1]
    exact = (-800.0, log.(levels), groups, levels[groups])
    finite = sum(i -> 800.0 - log(levels[i]), groups)
    for rule in (false, true)
        with_plate_reverse(rule) do
            k = prepare(lazy_first_cell)
            for candidate in (nonallocating ?
                    (k, prepare_nonallocating(k, 0.3, z, groups, y)) : (k,))
                ast = string(candidate.ast)
                # The case under test: two copies, with work at the first cell.
                @test occursin("_rk_part_ok", ast) && occursin("plate_first#", ast)
                ad = prepare_ad(candidate, backend, 0.3, z, groups, y; active = :u)
                for u in (-2.0, 0.3, 3.0)
                    @test candidate(u, z, groups, y) ≈ oracle(u)
                    value, grad = ad_value_and_gradient(ad, u, z, groups, y)
                    @test value ≈ oracle(u)
                    @test grad ≈ du(u)
                end
                @test candidate(800.0, z, groups, y) ≈ oracle(800.0)
                # The scale is zero: the second copy runs.
                @test candidate(-800.0, z, groups, y) == oracle(-800.0) == -Inf
                @test first(ad_value_and_gradient(ad, -800.0, z, groups, y)) == -Inf
                @test candidate(exact...) ≈ finite
                value, grad = ad_value_and_gradient(ad, exact...)
                @test value ≈ finite
                @test grad ≈ -7.0
            end
        end
    end
end

@testset "both copies of a two-axis plate carry the work of one axis" begin
    nonallocating = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing
    a = [1.3, 1.7, 2.1]
    b = [1.1 1.9]
    oracle(u) = sum(-0.5 * ((log(x) - log(y)) / exp(u))^2 - u for x in a, y in b)
    k = prepare(lazy_two_axes)
    for candidate in (nonallocating ? (k, prepare_nonallocating(k, 0.3, a, b)) : (k,))
        @test occursin("_rk_part_ok", string(candidate.ast))
        for u in (-2.0, 0.3, 3.0, 800.0)
            @test candidate(u, a, b) ≈ oracle(u)
        end
        # The scale is zero: the second copy runs. Cells with no residual take
        # the guard's `1.0`, so their value is finite.
        @test candidate(-800.0, a, b) == oracle(-800.0) == -Inf
        @test candidate(-800.0, fill(1.3, 3), fill(1.3, 1, 2)) ≈ 6 * 800.0
    end
end

# A quotient by a scale `exp(u)` that is a subnormal number: below u = -709.78
# the reciprocal overflows, and `y * exp(-u)` was NaN for `y == 0` and Inf for
# a small `y`, whose quotient is finite (todo 1qb65z4). One kernel per kind of
# site: no loop, a scale every cell reads, a lazy denominator and a guard's arm
# (the plate's second copy), a scale per cell, and a dotted call.
@kernel tiny_scalar(u::Float64, y::Float64) = begin
    s = exp(u)
    q = y / s
    return q
end
@kernel tiny_scalar_unit(u::Float64, y::Float64) = begin
    s = 1.0 * exp(u)
    q = y / s
    return q
end
@kernel tiny_shared(u::Float64, y::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(y) do yi
        yi / s
    end
    total::Float64 = sum(cells)
    return total
end
@kernel tiny_shared_unit(u::Float64, y::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(y) do yi
        yi / s
    end
    total::Float64 = sum(cells)
    return total
end
@kernel tiny_lazy(u::Float64, y::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(y) do yi
        yi / (s == 0 && yi == 0.0 ? 1.0 : s)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel tiny_lazy_unit(u::Float64, y::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    cells = plate(y) do yi
        yi / (s == 0 && yi == 0.0 ? 1.0 : s)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel tiny_guarded(u::Float64, y::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(y) do yi
        yi >= 0 ? yi / s : 0.0
    end
    total::Float64 = sum(cells)
    return total
end
@kernel tiny_varying(u::Vector{Float64}, y::Vector{Float64}) = begin
    cells = plate(u, y) do ui, yi
        yi / exp(ui)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel tiny_dotted(u::Vector{Float64}, y::Vector{Float64}) = begin
    q = sum(y ./ exp.(u))
    return q
end
# A Normal law's cell: `log(exp(u))` is `u`, so its slope with no residual is -1.
@kernel tiny_normal(u::Float64, y::Vector{Float64}) = begin
    s = exp(u)
    cells = plate(y) do yi
        -0.5 * (yi / s)^2 - log(s)
    end
    total::Float64 = sum(cells)
    return total
end

@testset "a quotient and its slope stay finite at tiny scales" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    nonallocating = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing
    slope(g) = g isa AbstractArray ? sum(g) : g
    n = 3
    check(kernel, shape, oracle) = begin
        at(u) = shape === :varying ? fill(u, n) : u
        rows(y) = shape === :scalar ? y : fill(y, n)
        k, literal = prepare(kernel), prepare(kernel; simplify = false)
        candidates = nonallocating ? (k, prepare_nonallocating(k, at(0.3), rows(0.5))) : (k,)
        for candidate in candidates, rule in (shape === :plate ? (false, true) : (false,))
            rule && @test all(r -> last(r) == "rule",
                with_plate_reverse(() -> plate_reverse_report(candidate, 1), true))
            ad = with_plate_reverse(() -> prepare_ad(candidate, backend, at(0.3), rows(0.5); active = :u), rule)
            # The factored sum uses inv(s). Its derivative in s can overflow
            # even when the reciprocal and the derivative in u are finite.
            if kernel in (tiny_shared_unit, tiny_lazy_unit)
                for u in (-300.0, -360.0, -361.0, -700.0)
                    value, du = oracle(big(u), big(1e-5))
                    v, g = ad_value_and_gradient(ad, u, rows(1e-5))
                    @test v ≈ Float64(value) rtol = 1e-12
                    @test g ≈ Float64(du) rtol = 1e-12
                end
            end
            for u in (-708.0, -709.9, -720.0, -740.0), y in (0.0, 1e-12)
                value, du = oracle(big(u), big(y))
                isfinite(Float64(value)) && isfinite(2Float64(du)) || continue
                @test candidate(at(u), rows(y)) ≈ Float64(value) rtol = 1e-12
                # The written quotient, where a subnormal scale still holds its digits.
                u > -710 && @test candidate(at(u), rows(y)) ≈ literal(at(u), rows(y)) rtol = 1e-12
                v, g = ad_value_and_gradient(ad, at(u), rows(y))
                @test v ≈ Float64(value) rtol = 1e-12
                @test slope(g) ≈ Float64(du) rtol = 1e-12
            end
        end
    end
    for kernel in (tiny_scalar, tiny_scalar_unit)
        check(kernel, :scalar, (u, y) -> (y * exp(-u), -y * exp(-u)))
    end
    for kernel in (tiny_shared, tiny_shared_unit, tiny_lazy, tiny_lazy_unit, tiny_guarded)
        check(kernel, :plate, (u, y) -> (n * y * exp(-u), -n * y * exp(-u)))
    end
    for kernel in (tiny_varying, tiny_dotted)
        check(kernel, :varying, (u, y) -> (n * y * exp(-u), -n * y * exp(-u)))
    end
    check(tiny_normal, :plate, (u, y) -> (n * (-(y * exp(-u))^2 / 2 - u), n * ((y * exp(-u))^2 - 1)))

    # The formula alone, for every built-in float: the product to rounding
    # where the exponential is finite, and beyond it, up to about twice that
    # argument, a zero stays zero and a small number keeps its quotient.
    for T in (Float16, Float32, Float64)
        edge = log(floatmax(T))
        for (t, y) in ((T(-1), T(0.7)), (T(0), T(-2.5)), (T(0.3), T(0.7)), (T(5), T(-2.5)),
                       (prevfloat(edge), T(0.5)), (edge * T(1.02), sqrt(floatmin(T))))
            @test RK._rk_times_exp(y, t) isa T
            @test RK._rk_times_exp(y, t) ≈ T(big(y) * exp(big(t))) rtol = 8eps(T)
        end
        for t in T[-1, prevfloat(edge), nextfloat(edge), edge * T(1.05), edge * T(1.5)]
            @test RK._rk_times_exp(zero(T), t) === zero(T)
        end
        @test RK._rk_times_exp(one(T), T(Inf)) === T(Inf)
        @test isnan(RK._rk_times_exp(one(T), T(NaN)))
    end
    @test RK._rk_times_exp(0.7, big"800.0") ≈ 0.7 * exp(big"800.0")
end

# Divisions by `exp(u)` in a branch of a plain `for` that carries a mark for the compiler, as
# a generated gradient has them for a law that divides behind a guard on its scale. `quotient(y)` spells `y / exp(u)`:
# as the program has it, or computing its own exponential in every step.
const AS_WRITTEN = y -> :($y / s)
const ON_ITS_OWN = y -> :($(GlobalRef(RK, :_rk_div_by_of))($y, exp, u))
const UNIT_ON_ITS_OWN = y -> :($(GlobalRef(RK, :_rk_div_by_unit_of))($y, 1.0, exp, u))
# The steps write a new array, or `d`, which another name may hold (so that the rewritten
# quotient stands behind a test on types), or add to a number.
guarded_steps(quotient, scale, test) = :((u, x, d) -> begin
    s = $scale
    out = zeros(length(x))
    for i in eachindex(x)
        if $test
            out[i] = $(quotient(:(x[i]))) + $(quotient(:(2 * x[i])))
        end
    end
    out
end)
guarded_writes(quotient, scale, test) = :((u, x, d) -> begin
    s = $scale
    for i in eachindex(x)
        if $test
            d[i] = $(quotient(:(x[i])))
            d[i] = d[i] + $(quotient(:(2 * x[i])))
        end
    end
    d
end)
guarded_sum(quotient, scale, test) = :((u, x, d) -> begin
    s = $scale
    t = 0.0
    for i in eachindex(x)
        if $test
            t = t + $(quotient(:(x[i]))) + $(quotient(:(2 * x[i])))
        end
    end
    t
end)
# `ast` with a mark at the end of each loop.
marked_loops(x, mark) = x
function marked_loops(x::Expr, mark)
    args = Any[marked_loops(a, mark) for a in x.args]
    x.head === :for ? Expr(:for, args[1], Expr(:block, args[2].args..., mark)) : Expr(x.head, args...)
end
const SIMD_MARK = Expr(:loopinfo, Symbol("julia.simdloop"), nothing)
rewritten_loop(ast, mark = RK._GENERATED_LOOP) = RK._stable_rewrites(marked_loops(ast, mark), ())
run_loop(ast, args...) = Base.invokelatest(Core.eval(@__MODULE__, ast), args...)
# The calls of `name` inside the loops of `ex`, and outside of them.
function around_loops(ex, name, inside = false)
    ex isa Expr || return (0, 0)
    found = ex.head === :call && ex.args[1] == GlobalRef(RK, name) ? (inside ? (1, 0) : (0, 1)) : (0, 0)
    for a in ex.args
        found = found .+ around_loops(a, name, inside || ex.head in (:for, :while))
    end
    found
end

@testset "a division in a branch of a plain loop takes one number's exponential once" begin
    entries = [0.0, -0.7, 1e-300, -1e300, 5.0e-324, Inf, NaN]
    exponents = (-Inf, -1500.0, -1419.6, -1419.5, -745.2, -744.0, -709.9, -1.3, 0.0, 36.0,
                 709.7, 709.9, 745.2, 1419.5, 1420.0, Inf, NaN)
    for (scale, alone, part, own) in (
            (:(exp(u)), ON_ITS_OWN, :_rk_finite_half_scale, :_rk_div_by_of),
            (:(1.0 * exp(u)), UNIT_ON_ITS_OWN, :_rk_unit_finite_half_scale, :_rk_div_by_unit_of)),
        loop in (guarded_steps, guarded_writes, guarded_sum),
        test in (:(s > 0), :(x[i] < 0), :(u > 1e9))

        ast = rewritten_loop(loop(AS_WRITTEN, scale, test))
        # One exponential before the loop, and none in it, also under the mark of `@simd`.
        # That one is not run here: its sums may add their terms in another order.
        for marked in (ast, rewritten_loop(loop(AS_WRITTEN, scale, test), SIMD_MARK))
            @test around_loops(marked, part) == (0, 1)
            @test around_loops(marked, own) == (0, 0)
        end
        stable = Core.eval(@__MODULE__, ast)
        reference = Core.eval(@__MODULE__, loop(alone, scale, test))
        # Every digit is that of a step which computes its own, also where the scale is
        # tiny, huge or no number, for no steps, and where no step takes the branch.
        for u in exponents, x in (entries, Float64[], [0.25], [-0.25, 0.5])
            @test isequal(Base.invokelatest(stable, u, x, fill(0.125, length(x))),
                          Base.invokelatest(reference, u, x, fill(0.125, length(x))))
        end
        for u in (0.3f0, Float16(0.3), Float16(-11.5), 2, big"0.3"), x in ([0.25, -0.5], Float32[0.25, -0.5])
            @test isequal(Base.invokelatest(stable, u, x, zero(x)), Base.invokelatest(reference, u, x, zero(x)))
        end
    end
    # Reverse mode: the factor is computed also when no step takes the branch. Its slope is
    # then 0, not the product of 0 and an infinite one (an exponent under -1419.6).
    for scale in (:(exp(u)), :(1.0 * exp(u)))
        stable = Core.eval(@__MODULE__, rewritten_loop(guarded_sum(AS_WRITTEN, scale, :(s > 0))))
        slope(u, x) = Base.invokelatest(Enzyme.autodiff, Enzyme.Reverse, Enzyme.Const(stable), Enzyme.Active,
            Enzyme.Active(u), Enzyme.Const(x), Enzyme.Const(x))[1][1]
        for u in (-1e300, -1500.0, -800.0)
            @test slope(u, [0.25, 0.5]) == 0
        end
        for u in (-2.0, 0.3, 3.0)
            @test slope(u, [0.25, 0.5]) ≈ -3 * 0.75 * exp(-u)
        end
        @test slope(0.3, Float64[]) == 0
    end
end

@testset "a loop without a mark keeps the exponential in its branch" begin
    # Such a loop is an author's, whose reverse by Enzyme a factor before it would slow down.
    for (scale, own) in ((:(exp(u)), :_rk_div_by_of), (:(1.0 * exp(u)), :_rk_div_by_unit_of)),
        loop in (guarded_steps, guarded_writes, guarded_sum), test in (:(s > 0), :(x[i] < 0))

        ast = RK._stable_rewrites(loop(AS_WRITTEN, scale, test), ())
        @test around_loops(ast, :_rk_finite_half_scale) == (0, 0)
        @test around_loops(ast, :_rk_unit_finite_half_scale) == (0, 0)
        @test around_loops(ast, own)[1] >= 2 && around_loops(ast, own)[2] == 0
    end
    # `@simd` is a macro call in the loop an author writes, and no mark yet.
    simd = RK._stable_rewrites(:((u, x) -> begin
        t = 0.0
        @simd for i in eachindex(x)
            if x[i] > 0
                t += x[i] / exp(u)
            end
        end
        t
    end), ())
    @test around_loops(simd, :_rk_finite_half_scale) == (0, 0)
    @test run_loop(simd, 0.3, [0.25, -1.0, 0.5]) ≈ 0.75 * exp(-0.3)
    # A marked loop around one without a mark hands on no factor either.
    around = :((u, x) -> begin
        t = 0.0
        for j in eachindex(x)
            for i in eachindex(x)
                if x[i] > 0
                    t = t + x[i] / exp(u)
                end
            end
            $(RK._GENERATED_LOOP)
        end
        t
    end)
    @test around_loops(RK._stable_rewrites(around, ()), :_rk_finite_half_scale) == (0, 0)
end

@testset "only what cannot fail leaves a branch of a plain loop" begin
    # What the guard protects beside the quotient stays behind it: the factor of `exp(u)`
    # is computed before the loop, and where the guard is false nothing fails.
    for (guard, protected, bad, good) in (
            (:(v > 0), :(log(v)), -1.0, 2.0),
            (:(v >= 0), :(sqrt(v)), -1.0, 2.0),
            (:(v != 0), :(div(6, v)), 0, 4),
            (:(v <= length(x)), :(x[v]), 3, 2))
        # The protected value is divided, or is in the exponent, itself or under a name.
        divided = quotient -> :((u, x, v) -> begin
            s = exp(u)
            t = 0.0
            for i in eachindex(x)
                if $guard
                    t = t + $(quotient(:(x[i] * $protected)))
                end
            end
            t
        end)
        exponent = :((u, x, v) -> begin
            t = 0.0
            for i in eachindex(x)
                if $guard
                    t = t + x[i] / exp($protected)
                end
            end
            t
        end)
        named = :((u, x, v) -> begin
            t = 0.0
            for i in eachindex(x)
                if $guard
                    w = $protected
                    s = exp(w)
                    t = t + x[i] / s
                end
            end
            t
        end)
        x = [0.25, 0.5]
        ast = rewritten_loop(divided(AS_WRITTEN))
        @test around_loops(ast, :_rk_finite_half_scale) == (0, 1)
        @test run_loop(ast, 0.3, x, bad) === 0.0
        @test run_loop(ast, 0.3, x, good) === run_loop(divided(ON_ITS_OWN), 0.3, x, good)
        for written in (exponent, named)
            ast = rewritten_loop(written)
            @test around_loops(ast, :_rk_finite_half_scale) == (0, 0)
            @test run_loop(ast, 0.3, x, bad) === 0.0
            @test run_loop(ast, 0.3, x, good) ≈ run_loop(written, 0.3, x, good)
        end
    end
    # A name that only a branch before the loop gives a value.
    conditional = :((u, x, ok) -> begin
        if ok
            r = 2 * u
        end
        t = 0.0
        for i in eachindex(x)
            if ok
                t = t + x[i] / exp(r)
            end
        end
        t
    end)
    ast = rewritten_loop(conditional)
    @test run_loop(ast, 0.3, [0.25, 0.5], false) === 0.0
    @test run_loop(ast, 0.3, [0.25, 0.5], true) ≈ 0.75 * exp(-0.6)
    # A parameter's name that a scope declares again, which then has no value, or has one
    # only in a branch. Outside a branch of the loop it is read only if the loop takes a step.
    for given in (:(nothing), :(ok && (u = 0.7)), :(if ok; u = 0.7; end)), declared in (true, false)
        inner = :(for i in eachindex(x)
            if ok
                t = t + x[i] / exp(u)
            end
        end)
        ast = rewritten_loop(:((u, x, ok) -> begin
            t = 0.0
            $(declared ? :(let; local u; $given; $inner; end) : :(let u; $given; $inner; end))
            t
        end))
        @test run_loop(ast, 0.3, [0.25, 0.5], false) === 0.0
        given === :nothing || @test run_loop(ast, 0.3, [0.25, 0.5], true) ≈ 0.75 * exp(-0.7)
    end
    unread = rewritten_loop(:((u, x) -> begin
        t = 0.0
        let u
            for i in eachindex(x)
                t = t + x[i] / exp(u)
            end
        end
        t
    end))
    @test run_loop(unread, 0.3, Float64[]) === 0.0
end

@testset "a factor before a plain loop is that of every step" begin
    x = [0.25, 0.5, 1.0]
    # `u` is another variable in the branch, or a step gives it another value.
    shadowed = :((u, x) -> begin
        t = 0.0
        for i in eachindex(x)
            if x[i] > 0.3
                let u = x[i]
                    t = t + 1 / exp(u)
                end
            end
        end
        t
    end)
    own = :((u, x) -> begin
        t = 0.0
        for i in eachindex(x)
            local u = x[i]
            if x[i] > 0.3
                t = t + 1 / exp(u)
            end
        end
        t
    end)
    stepped = :((u, x) -> begin
        t = 0.0
        for i in eachindex(x)
            if x[i] > 0.3
                t = t + x[i] / exp(u)
                u = u + 1
            end
        end
        t
    end)
    for written in (shadowed, own, stepped)
        ast = rewritten_loop(written)
        @test around_loops(ast, :_rk_finite_half_scale) == (0, 0)
        @test run_loop(ast, 0.3, x) ≈ run_loop(written, 0.3, x)
    end
    # The exponent is that of the outer loop's step: one factor for each inner loop.
    nested = :((u, x) -> begin
        t = 0.0
        for j in eachindex(x)
            v = u * x[j]
            for i in eachindex(x)
                if x[i] > 0.3
                    t = t + x[i] / exp(v)
                end
            end
        end
        t
    end)
    ast = rewritten_loop(nested)
    @test around_loops(ast, :_rk_finite_half_scale) == (1, 0)
    @test around_loops(ast, :_rk_div_by_of) == (0, 0)
    @test run_loop(ast, 0.3, x) ≈ run_loop(nested, 0.3, x)
    # A matrix has its own exponential, which each step computes from the entries it has then.
    matrix = :((u, x) -> begin
        t = 0.0
        for i in eachindex(x)
            if x[i] > 0.3
                t = t + sum([x[i] 1.0] / exp(u))
                u[1, 1] = u[1, 1] + x[i]
            end
        end
        t
    end)
    @test run_loop(rewritten_loop(matrix), [0.1 0.2; 0.3 0.4], x) == run_loop(matrix, [0.1 0.2; 0.3 0.4], x)
    # Outside a branch the factor is as before.
    plain = :((u, x) -> begin
        t = 0.0
        for i in eachindex(x)
            t = t + x[i] / exp(u)
        end
        t
    end)
    ast = rewritten_loop(plain)
    @test around_loops(ast, :_rk_half_scale) == (0, 1)
    @test around_loops(ast, :_rk_finite_half_scale) == (0, 0)
end
end
