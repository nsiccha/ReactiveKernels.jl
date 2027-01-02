module PlateReverseVectorSweepTests
using ReactiveKernels, DifferentiationInterface, MutatingFunctions, Test
using LogExpFunctions: log1pexp, logistic
import Enzyme
const RK = ReactiveKernels

# Regressions whose cells read plain data vectors and two shared coefficients.
# The generated reverse writes no cotangent of a cell, so its sweep over
# operands spanning the plate is a SIMD loop.
@kernel bernoulli_logit(y::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    cells = plate(y, x) do yi, xi
        t = a + b * xi
        yi * t - rk_log1pexp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# The stable Binomial-logit row: `k t - n max(t, 0) - n softplus(-|t|)`.
@kernel binomial_logit(k::Vector{Float64}, n::Vector{Float64}, x::Vector{Float64},
                       a::Float64, b::Float64) = begin
    cells = plate(k, n, x) do ki, ni, xi
        t = a + b * xi
        positive = t > 0
        ki * t - ni * ifelse(positive, t, 0.0) -
            ni * rk_log1pexp_nonpositive(ifelse(positive, -t, t))
    end
    total::Float64 = sum(cells)
    return total
end
@kernel poisson_log(y::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    cells = plate(y, x) do yi, xi
        t = a + b * xi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end

# Each case: kernel, data for `m` rows at logit scale `s` by port name, the
# value and the gradient of the coefficients `(a, b)`, computed here in plain
# Julia.
function bernoulli_case(m, s)
    x = [s * sin(i) for i in 1:m]; y = [Float64(isodd(i)) for i in 1:m]
    reference(a, b) = (t = a .+ b .* x;
        (sum(y .* t .- log1pexp.(t); init = 0.0),
         [sum(y .- logistic.(t); init = 0.0), sum((y .- logistic.(t)) .* x; init = 0.0)]))
    bernoulli_logit, (; y, x), reference
end
function binomial_case(m, s)
    x = [s * cos(i) for i in 1:m]; n = [Float64(1 + i % 7) for i in 1:m]
    k = [Float64(i % 3) for i in 1:m] .* n ./ 2
    reference(a, b) = (t = a .+ b .* x;
        (sum(k .* t .- n .* log1pexp.(t); init = 0.0),
         [sum(k .- n .* logistic.(t); init = 0.0), sum((k .- n .* logistic.(t)) .* x; init = 0.0)]))
    binomial_logit, (; k, n, x), reference
end
function poisson_case(m, s)
    x = [s * sin(2i) for i in 1:m]; y = [Float64(i % 5) for i in 1:m]
    reference(a, b) = (t = a .+ b .* x;
        (sum(y .* t .- exp.(t); init = 0.0),
         [sum(y .- exp.(t); init = 0.0), sum((y .- exp.(t)) .* x; init = 0.0)]))
    poisson_log, (; y, x), reference
end

# A sampler's preparation: the data bound, a non-allocating kernel of the
# remaining ports, and its gradient operator, each with the generated reverse
# `enabled` or not. Every plate call of the operator has a tape slot, the
# storage of the generated reverse's one pass.
function prepare_bound(kernel, bound, exemplars, active, enabled)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    with_plate_reverse(enabled) do
        k = prepare_nonallocating(prepare(kernel; bound), exemplars...)
        k, prepare_ad(k, backend, exemplars...; active)
    end
end
# The tape slots an operator owns, read from its AD caches.
function tape_slots(prepared)
    slots = RK._PlateTapeSlot[]
    for caches in RK._ad_owned_storage(prepared)
        caches isa Tuple || continue
        append!(slots, (c for c in caches if c isa RK._PlateTapeSlot))
    end
    slots
end

# The generated reverses of non-allocating kernel `k`'s plates for its ports
# at positions `active`, as the preparation of its operator builds them.
rules(x::Expr) = vcat(Meta.isexpr(x, :call) && first(x.args) isa RK._PlateSumRule ?
                      Any[first(x.args)] : Any[], (rules(a) for a in x.args)...)
rules(x) = Any[]
reverse_source(k, active, setting = true) = with_plate_reverse(setting) do
    ast, _ = RK._pr_collecting_marks(RK._PlateRuleMark[]) do
        RK._pr_inline_plate_programs(k.ast, k, RK._pr_active_ports(k, active);
                                     tape_slot = mark -> :nothing)
    end
    join((string(RK.RuntimeGeneratedFunctions.get_expression(r.reverse.program))
          for r in rules(ast)), "\n")
end

@testset "a sweep over data and shared coefficients is vector code" begin
    # A cell calls the vector softplus where the CPU's vectors are wide enough.
    wide = RK._vector_doubles() >= RK._VECTOR_SOFTPLUS_DOUBLES
    for (case, scales) in ((bernoulli_case, (1.0, 30.0, 3000.0)),
                           (binomial_case, (1.0, 30.0, 3000.0)),
                           (poisson_case, (0.5, 2.0)))
        # The sweep has a SIMD copy of its direct-read loop, with the vector
        # form of the cut where the cell calls the vector softplus.
        kernel, data, _ = case(7, 1.0)
        k, _ = prepare_bound(kernel, data, (0.3, -0.2), (:a, :b), true)
        source = reverse_source(k, (1, 2))
        @test occursin("_pr_spans_all", source)
        @test occursin("@simd", source)
        @test occursin("_vector_softplus_joint", source) == (wide && case === bernoulli_case)
        @test occursin("_vector_softplus_nonpositive_joint", source) ==
              (wide && case === binomial_case)
        for m in (0, 1, 3, 8, 9, 513), s in scales
            _, data, reference = case(m, s)
            before = deepcopy(data)
            operators = map((false, true)) do enabled
                last(prepare_bound(kernel, data, (0.3, -0.2), (:a, :b), enabled))
            end
            # Only the generated reverse has tape slots: one, for the plate,
            # which a preparation without cells never reaches.
            @test isempty(tape_slots(operators[1]))
            slots = tape_slots(operators[2])
            @test length(slots) == (m > 0)
            for (a, b) in ((0.3, -0.2), (-1.1, 0.7))
                expected, expected_gradient = reference(a, b)
                # Reassociated sums of `m` terms: compare at the terms' own scale.
                scale = 1 + sum(abs, expected_gradient) + m * s
                values = map(operators) do op
                    gradient = (Ref(99.0), Ref(99.0))
                    value, _ = ad_value_and_gradient!(op, gradient, a, b)
                    ga, gb = gradient[1][], gradient[2][]
                    @test value ≈ expected rtol = 1e-12 atol = 1e-12 * scale
                    @test ga ≈ expected_gradient[1] rtol = 1e-12 atol = 1e-12 * scale
                    @test gb ≈ expected_gradient[2] rtol = 1e-12 atol = 1e-12 * scale * (1 + s)
                    (value, ga, gb)
                end
                # The call took the generated reverse's one pass, which keeps
                # its tape in the slot.
                @test all(slot -> !slot.declined && !isempty(slot.tape), slots)
                # The generated reverse against the backend's ordinary derivative.
                @test all(isfinite, values[2])
                @test values[2][2] ≈ values[1][2] rtol = 1e-12 atol = 1e-12 * scale
                @test values[2][3] ≈ values[1][3] rtol = 1e-12 atol = 1e-12 * scale * (1 + s)
            end
            @test data == before
        end
    end
end

@testset "the vector cut is the vector value and the authored partial" begin
    joint, nonpositive = RK._vector_softplus_joint, RK._vector_softplus_nonpositive_joint
    grid = (range(-800.0, 800.0; length = 20_001)..., -745.2, -37.0, -eps(), -0.0, 0.0, eps(),
            33.9, 34.0, 709.0, 710.0, Inf, -Inf)
    for x in grid
        @test derivative_cut(joint, (true,), x) ===
              (RK._vector_softplus(x), last(derivative_cut(rk_log1pexp, (true,), x)))
        @test joint(x) === RK._vector_softplus(x)
        if x <= 0
            @test derivative_cut(nonpositive, (true,), x) ===
                  (RK._vector_softplus_nonpositive(x),
                   last(derivative_cut(rk_log1pexp_nonpositive, (true,), x)))
        end
    end
    @test isnan(joint(NaN)) && all(isnan, derivative_cut(joint, (true,), NaN))
end

@testset "a sweep that writes a cell's cotangent keeps its order" begin
    # The plain array `x` is active: each cell adds into its own entry of the
    # shadow, so the generated direct-read loop stays an ordered loop. (On
    # this path the plate itself runs inline: a one pass takes a plain per-cell
    # operand only for some cells, `_pr_target_expr`. The source is the
    # generator's choice for every call that takes it.)
    kernel, (; y, x), _ = bernoulli_case(7, 1.0)
    k, _ = prepare_bound(kernel, (; y), (x, 0.3, -0.2), (:x, :a), true)
    source = reverse_source(k, (1, 2))
    @test occursin("_pr_spans_all", source)
    @test occursin("_pr_shadow_add!", source)
    @test !occursin("@simd", source)
    @test !occursin("_vector_softplus_joint", source)
    for m in (0, 1, 9, 513)
        _, (; y, x), _ = bernoulli_case(m, 3.0)
        operators = map((false, true)) do enabled
            last(prepare_bound(kernel, (; y), (x, 0.3, -0.2), (:x, :a), enabled))
        end
        t = 0.3 .+ -0.2 .* x
        for op in operators
            gradient = (fill(99.0, m), Ref(99.0))
            value, _ = ad_value_and_gradient!(op, gradient, x, 0.3, -0.2)
            @test value ≈ sum(y .* t .- log1pexp.(t); init = 0.0) rtol = 1e-12 atol = 1e-12
            @test gradient[1] ≈ (y .- logistic.(t)) .* -0.2 rtol = 1e-12 atol = 1e-14
            @test gradient[2][] ≈ sum(y .- logistic.(t); init = 0.0) rtol = 1e-12 atol = 1e-11
        end
    end
end

# A cell that calls `log` of an active value: the loop stays scalar.
@kernel log_link(y::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    cells = plate(y, x) do yi, xi
        t = a + b * xi
        yi * log(1.0 + t * t) - t
    end
    total::Float64 = sum(cells)
    return total
end
function log_case(m, s)
    x = [s * sin(3i) for i in 1:m]; y = [Float64(i % 4) for i in 1:m]
    reference(a, b) = (t = a .+ b .* x;
        (sum(y .* log.(1 .+ t .^ 2) .- t; init = 0.0),
         [sum(y .* 2t ./ (1 .+ t .^ 2) .- 1; init = 0.0),
          sum((y .* 2t ./ (1 .+ t .^ 2) .- 1) .* x; init = 0.0)]))
    log_link, (; y, x), reference
end

@testset "the vector setting takes the generated reverse only for a sweep that is vector code" begin
    @test with_plate_reverse(() -> (RK._plate_reverse_setting(), RK._plate_reverse_enabled(),
                                    RK._plate_reverse_lowering()), :vector) === (:vector, true, false)
    @test with_plate_reverse(() -> RK._plate_reverse_lowering(), true)
    @test_throws ArgumentError with_plate_reverse(() -> nothing, :fast)
    # `default = true` keeps an enclosing scope's choice and the preference's.
    setting() = RK._plate_reverse_setting()
    for outer in (false, true, :vector)
        @test with_plate_reverse(() -> with_plate_reverse(setting, :vector; default = true), outer) === outer
        @test with_plate_reverse(() -> with_plate_reverse(setting, true; default = true), outer) === outer
    end
    @test with_plate_reverse(setting, :vector; default = true) ===
        (RK._plate_reverse_preference() === :unset ? :vector : setting())
    wide = RK._vector_doubles() >= RK._VECTOR_SOFTPLUS_DOUBLES
    # Forced bounds checks (`--check-bounds=yes`, as `Pkg.test` runs) keep the
    # Poisson sweep's `exp` loop scalar: the compiler asked about it
    # (`_vector_compiles`) compiles a checked loop, and the setting declines.
    checked = Base.JLOptions().check_bounds == 1
    for (case, scales, vector) in ((bernoulli_case, (1.0, 3000.0), wide),
                                   (binomial_case, (1.0, 3000.0), wide),
                                   (poisson_case, (0.5,), !checked),
                                   (log_case, (1.0,), false))
        kernel, data, _ = case(7, 1.0)
        k, _ = prepare_bound(kernel, data, (0.3, -0.2), (:a, :b), :vector)
        # The kernel is prepared as with the generated reverse disabled.
        off, _ = prepare_bound(kernel, data, (0.3, -0.2), (:a, :b), false)
        @test string(k.ast) == string(off.ast)
        on = only(plate_reverse_report(k, (1, 2)))
        report = only(with_plate_reverse(() -> plate_reverse_report(k, (1, 2)), :vector))
        @test last(on) == "rule"
        @test (last(report) == "rule") == vector
        vector || @test startswith(last(report), "its sweep is not vector code: ")
        for m in (0, 1, 9, 12, 15, 513), s in scales
            _, data, reference = case(m, s)
            before = deepcopy(data)
            operators = map((false, :vector)) do setting
                last(prepare_bound(kernel, data, (0.3, -0.2), (:a, :b), setting))
            end
            @test isempty(tape_slots(operators[1]))
            slots = tape_slots(operators[2])
            @test length(slots) == (vector && m > 0)
            # A preparation in which no plate takes a rule is the disabled one.
            vector || @test typeof(operators[2]) == typeof(operators[1])
            for (a, b) in ((0.3, -0.2), (-1.1, 0.7))
                expected, expected_gradient = reference(a, b)
                scale = 1 + sum(abs, expected_gradient) + m * s
                values = map(operators) do op
                    gradient = (Ref(99.0), Ref(99.0))
                    value, _ = ad_value_and_gradient!(op, gradient, a, b)
                    ga, gb = gradient[1][], gradient[2][]
                    @test value ≈ expected rtol = 1e-12 atol = 1e-12 * scale
                    @test ga ≈ expected_gradient[1] rtol = 1e-12 atol = 1e-12 * scale
                    @test gb ≈ expected_gradient[2] rtol = 1e-12 atol = 1e-12 * scale * (1 + s)
                    (value, ga, gb)
                end
                @test all(slot -> !slot.declined && !isempty(slot.tape), slots)
                @test values[2][2] ≈ values[1][2] rtol = 1e-12 atol = 1e-12 * scale
                @test values[2][3] ≈ values[1][3] rtol = 1e-12 atol = 1e-12 * scale * (1 + s)
            end
            @test data == before
        end
    end
end

# Regressions over a vector each cell reads its own entry of, as a design
# product or a vector of per-row effects: the cell's reverse writes that
# entry's cotangent.
@kernel poisson_rows(y::Vector{Float64}, eta::Vector{Float64}) = begin
    cells = plate(y, eta) do yi, t
        rate = exp(t)
        rate == Inf ? -rate : yi * t - rate
    end
    total::Float64 = sum(cells)
    return total
end
@kernel bernoulli_rows(y::Vector{Float64}, eta::Vector{Float64}) = begin
    cells = plate(y, eta) do yi, t
        yi * t - rk_log1pexp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# Two row vectors, one of them read by its product with a shared coefficient.
@kernel poisson_effects(y::Vector{Float64}, eta::Vector{Float64}, z::Vector{Float64}, s::Float64) = begin
    cells = plate(y, eta, z) do yi, ti, zi
        t = ti + s * zi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# Rows read through two index vectors, whose groups share entries.
@kernel poisson_gather(y::Vector{Float64}, g::Vector{Int}, h::Vector{Int}, z::Vector{Float64}) = begin
    cells = plate(y, z[g], z[h]) do yi, ti, ui
        t = ti + 0.5 * ui
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# Group effects in the columns of a matrix, as a varying intercept and slope
# keep them, read by group; and columns with one entry per row.
@kernel poisson_gather_columns(y::Vector{Float64}, x::Vector{Float64}, g::Vector{Int}, b::Matrix{Float64}) = begin
    u = view(b, :, 1)
    v = view(b, :, 2)
    cells = plate(y, x, view(u, g), view(v, g)) do yi, xi, ui, vi
        t = ui + vi * xi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# The same as RKPPL gathers a column for `(1 + x | g)`, and as indexing writes it.
@kernel poisson_kept_columns(y::Vector{Float64}, x::Vector{Float64}, g::Vector{Int}, b::Matrix{Float64}) = begin
    cells = plate(y, x, RK._readonly_gather(view(b, :, 1), g), b[g, 2]) do yi, xi, ui, vi
        t = ui + vi * xi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# A lazy sum with a term from a column.
@kernel poisson_sum_column(y::Vector{Float64}, x::Vector{Float64}, g::Vector{Int}, b::Matrix{Float64}) = begin
    t = x .+ b[g, 1]
    cells = plate(y, t) do yi, ti
        yi * ti - exp(ti)
    end
    total::Float64 = sum(cells)
    return total
end
# Each arm of a branch on the data reads its own rows of a column.
@kernel poisson_column_lanes(y::Vector{Float64}, g::Vector{Int}, b::Matrix{Float64}) = begin
    cells = plate(y, b[g, 1]) do yi, t
        yi == 0 ? -exp(t) : yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# One column read through two index vectors, and a covariate without a slope
# that is a column of a matrix given at the call.
@kernel poisson_column_twice(y::Vector{Float64}, g::Vector{Int}, h::Vector{Int}, b::Matrix{Float64},
                             X::Matrix{Float64}) = begin
    cells = plate(y, b[g, 1], b[h, 1], view(X, :, 2)) do yi, ui, vi, xi
        t = ui + vi * xi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel poisson_columns(y::Vector{Float64}, x::Vector{Float64}, b::Matrix{Float64}) = begin
    cells = plate(y, x, view(b, :, 1), view(b, :, 2)) do yi, xi, ui, vi
        t = ui + vi * xi
        yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end
# A branch on the data gives each arm the rows that take it, read through the
# arm's own index vector.
@kernel poisson_lanes(y::Vector{Float64}, eta::Vector{Float64}) = begin
    cells = plate(y, eta) do yi, t
        yi == 0 ? -exp(t) : yi * t - exp(t)
    end
    total::Float64 = sum(cells)
    return total
end

@testset "a cell's store of its own row's cotangent is vector code" begin
    wide = RK._vector_doubles() >= RK._VECTOR_SOFTPLUS_DOUBLES
    # Forced bounds checks (`--check-bounds=yes`, as `Pkg.test` runs) keep each
    # Poisson sweep's `exp` loop scalar, so the setting declines them ("its
    # sweep is not vector code"), as for the Poisson case above, and the
    # gradient comes from the ordinary reverse.
    checked = Base.JLOptions().check_bounds == 1
    report(k, active) = last(only(with_plate_reverse(() -> plate_reverse_report(k, active), :vector)))
    rows(m, s) = (y = [Float64(i % 5) for i in 1:m], eta = [s * sin(2i) for i in 1:m])
    poisson(y, t) = (sum(y .* t .- exp.(t); init = 0.0), y .- exp.(t))
    bernoulli(y, t) = (sum(y .* t .- log1pexp.(t); init = 0.0), y .- logistic.(t))
    for (kernel, reference, vector) in ((poisson_rows, poisson, !checked), (bernoulli_rows, bernoulli, wide))
        (; y, eta) = rows(7, 1.0)
        k, _ = prepare_bound(kernel, (; y), (eta,), :eta, :vector)
        @test (report(k, 1) == "rule") == vector
        if vector
            # Only a vector cut on a compiler with masked steps gets the
            # second loop. A repeated last cell would add its cotangent twice.
            source = reverse_source(k, 1, :vector)
            folded = kernel === bernoulli_rows && RK._vector_folds()
            @test occursin("_plate_last_step", source) == folded
            @test occursin("llvm.loop.vectorize.predicate.enable", source) == folded
        end
        for m in (0, 1, 2, 7:16..., 40, 513), s in (0.5, 3.0, 30.0)
            (; y, eta) = rows(m, s)
            before = copy(eta)
            off, op = map((false, :vector)) do setting
                last(prepare_bound(kernel, (; y), (eta,), :eta, setting))
            end
            @test isempty(tape_slots(off))
            @test length(tape_slots(op)) == (vector && m > 0)
            # Another point of the same length, twice: the tape is reused.
            for t in (eta, reverse(eta) ./ 2, eta)
                expected, expected_gradient = reference(y, t)
                gradient, gradient_off = fill(99.0, m), fill(99.0, m)
                value, _ = ad_value_and_gradient!(op, gradient, t)
                value_off, _ = ad_value_and_gradient!(off, gradient_off, t)
                @test value ≈ expected rtol = 1e-12 atol = 1e-12 * (1 + m)
                @test value ≈ value_off rtol = 1e-12 atol = 1e-12 * (1 + m)
                @test gradient ≈ expected_gradient rtol = 1e-12 atol = 1e-12
                @test gradient ≈ gradient_off rtol = 1e-12 atol = 1e-12
                @test all(slot -> !slot.declined && !isempty(slot.tape), tape_slots(op))
            end
            @test eta == before
        end
    end
    # An infinite rate takes the guard's arm in its own cell only.
    y = [Float64(i % 5) for i in 1:17]; eta = [0.1i for i in 1:17]; eta[[4, 11]] .= 800.0
    on, op = map((true, :vector)) do setting
        last(prepare_bound(poisson_rows, (; y), (eta,), :eta, setting))
    end
    gradients = map((on, op)) do operator
        gradient = fill(99.0, 17)
        value, _ = ad_value_and_gradient!(operator, gradient, eta)
        @test value == -Inf
        gradient
    end
    # The rule's slope at an infinite rate; the ordinary reverse differentiates
    # the guard's constant arm.
    checked || @test gradients[2][[4, 11]] == [-Inf, -Inf]
    finite = setdiff(1:17, (4, 11))
    @test gradients[2][finite] ≈ (y .- exp.(eta))[finite] rtol = 1e-14
    # Two row vectors and a shared coefficient; then one array given as both.
    for m in (1, 9, 513)
        (; y, eta) = rows(m, 1.0)
        z = [cos(3i) for i in 1:m]
        k, op = prepare_bound(poisson_effects, (; y), (eta, z, 0.4), (:eta, :z, :s), :vector)
        @test (report(k, (1, 2, 3)) == "rule") == !checked
        @test length(tape_slots(op)) == !checked
        for other in (z, eta)
            t = eta .+ 0.4 .* other
            slope = y .- exp.(t)
            gradient = (fill(99.0, m), fill(99.0, m), Ref(99.0))
            value, _ = ad_value_and_gradient!(op, gradient, eta, other, 0.4)
            @test value ≈ sum(y .* t .- exp.(t)) rtol = 1e-12 atol = 1e-12 * m
            # One array given as both operands is still two inputs, each with
            # its own partial derivative.
            @test gradient[1] ≈ slope rtol = 1e-12 atol = 1e-12
            @test gradient[2] ≈ 0.4 .* slope rtol = 1e-12 atol = 1e-12
            @test gradient[3][] ≈ sum(slope .* other) rtol = 1e-12 atol = 1e-12 * m
        end
    end
    # Rows read through index vectors: the sweep reads them from its tape, and
    # every entry sums the cotangents of all rows that read it.
    for m in (1, 2, 40, 513)
        g = [1 + i % 3 for i in 1:m]; h = [3 - i % 2 for i in 1:m]
        y = [Float64(i % 5) for i in 1:m]
        k, op = prepare_bound(poisson_gather, (; y, g, h), ([0.1, -0.4, 0.7],), :z, :vector)
        @test (report(k, 1) == "rule") == !checked
        slots = tape_slots(op)
        @test length(slots) == !checked
        for z in ([0.1, -0.4, 0.7], [2.0, 0.0, -1.5], [0.1, -0.4, 0.7])
            t = z[g] .+ 0.5 .* z[h]
            slope = y .- exp.(t)
            gradient = fill(99.0, 3)
            value, _ = ad_value_and_gradient!(op, gradient, z)
            @test value ≈ sum(y .* t .- exp.(t)) rtol = 1e-12 atol = 1e-12 * m
            @test gradient ≈ [sum(slope[g .== j]; init = 0.0) + 0.5 * sum(slope[h .== j]; init = 0.0)
                              for j in 1:3] rtol = 1e-12 atol = 1e-12 * m
            @test checked || !only(slots).declined && !isempty(only(slots).tape)
        end
    end
    # A call the one pass does not cover sweeps into the operands' own shadows,
    # where rows that read one entry add into it one after another.
    checked || let m = 513, g = [1 + i % 3 for i in 1:m], h = [3 - i % 2 for i in 1:m], z = [0.1, -0.4, 0.7]
        y = [Float64(i % 5) for i in 1:m]
        k, _ = prepare_bound(poisson_gather, (; y, g, h), (z,), :z, :vector)
        rule = only(with_plate_reverse(:vector) do
            ast, _ = RK._pr_collecting_marks(RK._PlateRuleMark[]) do
                RK._pr_inline_plate_programs(k.ast, k, RK._pr_active_ports(k, (1,)); tape_slot = mark -> :nothing)
            end
            rules(ast)
        end)
        shadow = fill(1.0, 3)
        rule.reverse(y, view(z, g), view(z, h), (Base.OneTo(m),), 0.0, 2.0, Val(false),
                     view(shadow, g), view(shadow, h))
        slope = y .- exp.(z[g] .+ 0.5 .* z[h])
        @test shadow ≈ [1 + 2 * (sum(slope[g .== j]) + 0.5 * sum(slope[h .== j])) for j in 1:3] rtol = 1e-12
    end
    # One plate per arm of a branch on the data: both arms taken, or one by
    # every row.
    for m in (1, 9, 40, 513), zeros_every in (0, 1, 4)
        y = [zeros_every > 0 && i % zeros_every == 0 ? 0.0 : Float64(1 + i % 5) for i in 1:m]
        eta = [sin(2i) for i in 1:m]
        _, op = prepare_bound(poisson_lanes, (; y), (eta,), :eta, :vector)
        @test length(tape_slots(op)) == (checked ? 0 : length(unique(y .== 0)))
        for t in (eta, 3 .* eta, eta)
            gradient = fill(99.0, m)
            value, _ = ad_value_and_gradient!(op, gradient, t)
            @test value ≈ sum(y .* t .- exp.(t)) rtol = 1e-12 atol = 1e-12 * m
            @test gradient ≈ y .- exp.(t) rtol = 1e-12 atol = 1e-12
            @test all(slot -> !slot.declined && !isempty(slot.tape), tape_slots(op))
        end
    end
end

# A Poisson-log row guarded against an infinite rate, as DistributionKernels'
# `poisson` writes it: the branch decides on the cell's own rate, so it stays
# in the cells, which call its condition (`getfield(op, :condition)`). Written
# in the cell, and in a kernel the cell calls.
@kernel guarded_poisson(y::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    cells = plate(y, x) do yi, xi
        t = a + b * xi
        rate = exp(t)
        rate == Inf ? -rate : yi * t - rate
    end
    total::Float64 = sum(cells)
    return total
end
@kernel guarded_poisson_row(t::Float64, y::Float64) = begin
    rate = exp(t)
    lp::Float64 = rate == Inf ? -rate : y * t - rate
    return lp
end
@kernel guarded_poisson_call(y::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    cells = plate(y, x) do yi, xi
        guarded_poisson_row(a + b * xi, yi)
    end
    total::Float64 = sum(cells)
    return total
end
# An arm that calls `log` of an active value keeps the loop scalar.
@kernel guarded_log(y::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    cells = plate(y, x) do yi, xi
        t = a + b * xi
        rate = exp(t)
        rate == Inf ? -rate : yi * log(1.0 + t * t) - rate
    end
    total::Float64 = sum(cells)
    return total
end

# The value and the gradient of the coefficients `(a, b)` from operator `op`.
function value_gradient(op, a, b)
    g = (Ref(99.0), Ref(99.0))
    v, _ = ad_value_and_gradient!(op, g, a, b)
    (v, g[1][], g[2][])
end

@testset "columns of a matrix are rows that lie side by side" begin
    checked = Base.JLOptions().check_bounds == 1
    b = zeros(4, 3)
    for dense in (view(b, :, 2), view(b, 2:3, 1), view(b, 2:7), view(vec(b), 2:5), view(zeros(2, 3, 2), :, 3, 1))
        gather = Base.SubArray(dense, ([1, 2, 1],))
        @test RK._pr_dense_row_operand(typeof(dense)) && RK._pr_row_operand(typeof(gather))
    end
    gather = view(reshape(collect(1.0:12.0), 4, 3), [4, 1, 4], 2)
    @test gather isa RK._PRMatrixGather && RK._pr_row_operand(typeof(RK._pr_column_gather(gather)))
    @test RK._pr_column_gather(gather) == gather == [8.0, 5.0, 8.0]
    # A row of a matrix, a stepped range and a column of a reshaped range have gaps or another parent.
    for other in (view(b, 2, :), view(b, 1:2:4, 1), view(reshape(view(vec(b), 1:6), 3, 2), :, 1), view(zeros(Float32, 4, 3), :, 1))
        @test !RK._pr_dense_row_operand(typeof(other))
    end
    lanes = Base.SubArray(Base.SubArray(gather, ([3, 2],)), ([2, 1],))
    @test RK._pr_matrix_gather(typeof(lanes)) && RK._pr_row_operand(typeof(RK._pr_column_gather(lanes)))
    @test RK._pr_column_gather(lanes) == lanes == [5.0, 8.0]
    @test !RK._pr_matrix_gather(typeof(Base.SubArray(view([1.0, 2.0], [2, 1]), ([2],))))
    gathered = (poisson_gather_columns, poisson_kept_columns, poisson_sum_column)
    for m in (1, 2, 40, 513), kernel in (gathered..., poisson_columns), groups in (3, 1)
        kernel === poisson_columns && groups == 1 && continue
        by_group = kernel !== poisson_columns
        y = [Float64(i % 5) for i in 1:m]; x = [0.5 * sin(3i) for i in 1:m]
        by_group || (groups = m)
        g = by_group ? [1 + (7i) % groups for i in 1:m] : collect(1:m)
        # The third column is read by no row: its slope is zero.
        start = [0.3 * cos(k + 2j) for k in 1:groups, j in 1:3]
        bound = by_group ? (; y, x, g) : (; y, x)
        off, on, op = map((false, true, :vector)) do setting
            last(prepare_bound(kernel, bound, (start,), :b, setting))
        end
        @test isempty(tape_slots(off))
        slots = tape_slots(op)
        @test length(slots) == !checked
        # Under the setting `true` whole columns keep the backend's reverse.
        by_group || @test isempty(tape_slots(on))
        for point in (start, 2 .* start .- 0.1, start)
            t = kernel === poisson_sum_column ? x .+ point[g, 1] : point[g, 1] .+ point[g, 2] .* x
            slope = y .- exp.(t)
            by(w) = [sum(w[g .== k]; init = 0.0) for k in 1:groups]
            right = hcat(by(slope), kernel === poisson_sum_column ? zeros(groups) : by(slope .* x), zeros(groups))
            before = copy(point)
            for prepared in (off, on, op)
                gradient = fill(99.0, groups, 3)
                value, _ = ad_value_and_gradient!(prepared, gradient, point)
                @test value ≈ sum(y .* t .- exp.(t)) rtol = 1e-12 atol = 1e-12 * m
                @test gradient ≈ right rtol = 1e-12 atol = 1e-12 * m
            end
            @test point == before
            @test all(slot -> !slot.declined && !isempty(slot.tape), slots)
        end
    end
end

@testset "columns of a matrix in an arm, and one read twice" begin
    checked = Base.JLOptions().check_bounds == 1
    for m in (1, 9, 40, 513), groups in (3, 1)
        y = [Float64(i % 4) for i in 1:m]; X = [0.5 * sin(3i + j) for i in 1:m, j in 1:2]
        g = [1 + (7i) % groups for i in 1:m]; h = [1 + (i ÷ 2) % groups for i in 1:m]
        start = [0.3 * cos(k + 2j) for k in 1:groups, j in 1:2]
        by(w, index) = [sum(w[index .== k]; init = 0.0) for k in 1:groups]
        for kernel in (poisson_column_lanes, poisson_column_twice)
            twice = kernel === poisson_column_twice
            bound = twice ? (; y, g, h) : (; y, g); rest = twice ? (X,) : ()
            off, on, op = map((false, true, :vector)) do setting
                last(prepare_bound(kernel, bound, (start, rest...), :b, setting))
            end
            slots = tape_slots(op)
            @test length(slots) == (checked ? 0 : twice ? 1 : length(unique(y .== 0)))
            for point in (start, 2 .* start .- 0.1, start)
                u = point[:, 1]; t = twice ? u[g] .+ u[h] .* X[:, 2] : u[g]
                slope = y .- exp.(t); before = (copy(point), copy(X))
                right = hcat(twice ? by(slope, g) .+ by(slope .* X[:, 2], h) : by(slope, g), zeros(groups))
                for prepared in (off, on, op)
                    gradient = fill(99.0, groups, 2)
                    value, _ = ad_value_and_gradient!(prepared, gradient, point, rest...)
                    @test value ≈ sum(y .* t .- exp.(t)) rtol = 1e-12 atol = 1e-12 * m
                    @test gradient ≈ right rtol = 1e-12 atol = 1e-12 * m
                end
                @test (point, X) == before
                @test all(slot -> !slot.declined && !isempty(slot.tape), slots)
            end
        end
    end
end

@testset "a branch on a cell's own values runs both arms in the vector sweep" begin
    # Forced bounds checks keep these Poisson sweeps' `exp` loops scalar, so
    # the setting declines them, as for the Poisson cases above, and the
    # gradient comes from the ordinary reverse.
    checked = Base.JLOptions().check_bounds == 1
    for kernel in (guarded_poisson, guarded_poisson_call)
        _, data, _ = poisson_case(9, 1.0)
        k, _ = prepare_bound(kernel, data, (0.3, -0.2), (:a, :b), :vector)
        @test occursin(":condition", string(k.ast))
        @test (last(only(with_plate_reverse(() -> plate_reverse_report(k, (1, 2)), :vector))) == "rule") == !checked
        for m in (0, 1, 9, 513), s in (0.5, 3.0)
            _, data, reference = poisson_case(m, s)
            operators = map((false, true, :vector)) do setting
                last(prepare_bound(kernel, data, (0.3, -0.2), (:a, :b), setting))
            end
            @test length(tape_slots(operators[3])) == (m > 0 && !checked)
            for (a, b) in ((0.3, -0.2), (-1.1, 0.7))
                expected, expected_gradient = reference(a, b)
                scale = 1 + sum(abs, expected_gradient) + m * s
                v, ga, gb = value_gradient(operators[3], a, b)
                @test v ≈ expected rtol = 1e-12 atol = 1e-12 * scale
                @test ga ≈ expected_gradient[1] rtol = 1e-12 atol = 1e-12 * scale
                @test gb ≈ expected_gradient[2] rtol = 1e-12 atol = 1e-12 * scale * (1 + s)
                _, ga0, gb0 = value_gradient(operators[1], a, b)
                @test ga ≈ ga0 rtol = 1e-12 atol = 1e-12 * scale
                @test gb ≈ gb0 rtol = 1e-12 atol = 1e-12 * scale * (1 + s)
            end
            # Where a cell's rate is infinite the select takes the guard's arm,
            # and the arm not taken (`Inf - Inf`) adds nothing: the gradient is
            # the generated reverse's with the branch kept. (Not where finite
            # partials near `floatmax` overflow, as at `(709.5, 0.3)`: there
            # the SIMD sum's order decides which infinity each part reaches.)
            # The ordinary reverse differentiates the guard's constant arm.
            !checked && m > 0 && for (a, b) in ((800.0, 0.0), (0.0, 4000.0), (1.0, -4000.0))
                @test isequal(value_gradient(operators[3], a, b), value_gradient(operators[2], a, b))
            end
        end
    end
    kernel, data, _ = poisson_case(9, 1.0)
    k, op = prepare_bound(guarded_log, data, (0.3, -0.2), (:a, :b), :vector)
    @test startswith(last(only(with_plate_reverse(() -> plate_reverse_report(k, (1, 2)), :vector))),
                     "its sweep is not vector code: ")
    @test isempty(tape_slots(op))
end

# Plates over a lazy sum of vectors, as a design product plus per-row effects:
# the plate reads `t[i]` without `t` being stored.
@kernel poisson_sum(y::Vector{Float64}, u::Vector{Float64}, v::Vector{Float64}) = begin
    t = u .+ v
    cells = plate(y, t) do yi, ti
        yi * ti - exp(ti)
    end
    total::Float64 = sum(cells)
    return total
end
# Three terms, and cells that call a kernel with a declared argument type: a
# type guard decides whether its checks are needed.
@kernel poisson_sum_guarded(y::Vector{Float64}, x::Vector{Float64}, u::Vector{Float64}, v::Vector{Float64}) = begin
    t = u .+ v .+ x
    cells = plate(y, t) do yi, ti
        guarded_poisson_row(ti, yi)
    end
    total::Float64 = sum(cells)
    return total
end
# Each arm of a branch on the data reads its own rows of the sum.
@kernel poisson_sum_lanes(y::Vector{Float64}, u::Vector{Float64}, v::Vector{Float64}) = begin
    t = u .+ v
    cells = plate(y, t) do yi, ti
        yi == 0 ? -exp(ti) : yi * ti - exp(ti)
    end
    total::Float64 = sum(cells)
    return total
end
# One term reads a vector through an index, as a varying intercept does.
@kernel poisson_sum_gather(y::Vector{Float64}, g::Vector{Int}, u::Vector{Float64}, z::Vector{Float64}) = begin
    t = u .+ z[g]
    cells = plate(y, t) do yi, ti
        yi * ti - exp(ti)
    end
    total::Float64 = sum(cells)
    return total
end
# A lazy product is no sum: its plate stays with the backend.
@kernel poisson_product(y::Vector{Float64}, u::Vector{Float64}, v::Vector{Float64}) = begin
    t = u .* v
    cells = plate(y, t) do yi, ti
        yi * ti - exp(ti)
    end
    total::Float64 = sum(cells)
    return total
end
# A lazy `exp.(x)` over one vector.
@kernel poisson_rate(y::Vector{Float64}, x::Vector{Float64}) = begin
    rate = exp.(x)
    cells = plate(y, rate, x) do yi, ri, xi
        yi * xi - ri
    end
    total::Float64 = sum(cells)
    return total
end

allocated(op, gradient, point) = @allocated ad_value_and_gradient!(op, gradient, point...)

@testset "a plate over a lazy sum of vectors takes the vector sweep" begin
    # Forced bounds checks keep these Poisson sweeps scalar: the setting
    # declines them, as above, and the ordinary reverse gives the gradient.
    checked = Base.JLOptions().check_bounds == 1
    kernels = ((poisson_sum, false), (poisson_sum_guarded, true), (poisson_sum_lanes, false))
    for (kernel, third) in kernels, m in (1, 2, 9, 40, 513), zeros_every in (0, 4)
        y = [zeros_every > 0 && i % zeros_every == 0 ? 0.0 : Float64(1 + i % 5) for i in 1:m]
        x = third ? [0.3 * cos(5i) for i in 1:m] : zeros(m)
        u = [sin(2i) for i in 1:m]; v = [0.5 * cos(3i) for i in 1:m]
        bound = third ? (; y, x) : (; y)
        arms = checked ? 0 : kernel === poisson_sum_lanes ? length(unique(y .== 0)) : 1
        # Both terms active, then one: the other is a constant the sweep reads.
        for active in ((:u, :v), :u, :v)
            off, op = map((false, :vector)) do setting
                last(prepare_bound(kernel, bound, (u, v), active, setting))
            end
            @test isempty(tape_slots(off))
            slots = tape_slots(op)
            @test length(slots) == arms
            for (a, b) in ((u, v), (3 .* v, u), (u, v))
                t = a .+ b .+ x
                slope = y .- exp.(t)
                before = (copy(a), copy(b))
                gradient = active isa Tuple ? (fill(99.0, m), fill(99.0, m)) : fill(99.0, m)
                value, _ = ad_value_and_gradient!(op, gradient, a, b)
                @test value ≈ sum(y .* t .- exp.(t)) rtol = 1e-12 atol = 1e-12 * m
                for g in (active isa Tuple ? gradient : (gradient,))
                    @test g ≈ slope rtol = 1e-12 atol = 1e-12
                end
                @test all(slot -> !slot.declined && !isempty(slot.tape), slots)
                # No term is written, a constant one included.
                @test (a, b) == before
            end
        end
    end
    # The sweep allocates nothing beyond the backend's own call. Without dogfood
    # repair `custom_reverse_seed`, Enzyme boxes the seed of each rule call whose
    # reverse it does not inline: 16 B a plate, whatever the number of rows
    # (benchmark/repro_enzyme_active_seed_box.md).
    seed_box = isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:custom_reverse_seed) ? 0 : 16
    for m in (40, 513)
        y = [Float64(1 + i % 5) for i in 1:m]; u = sin.(1:m); v = cos.(1:m)
        off, op = map((false, :vector)) do setting
            last(prepare_bound(poisson_sum, (; y), (u, v), (:u, :v), setting))
        end
        gradient = (zeros(m), zeros(m))
        foreach(o -> (allocated(o, gradient, (u, v)); allocated(o, gradient, (u, v))), (off, op))
        @test allocated(op, gradient, (u, v)) <= allocated(off, gradient, (u, v)) + seed_box
    end
    # A term that broadcasts over the rows keeps the plate with the backend,
    # decided by the call's sizes.
    y = [1.0, 2.0, 3.0, 0.0]; u = [0.1, -0.2, 0.3, 0.4]; v = [0.5]
    op = last(prepare_bound(poisson_sum, (; y), (u, v), (:u, :v), :vector))
    gradient = (fill(99.0, 4), [99.0])
    value, _ = ad_value_and_gradient!(op, gradient, u, v)
    slope = y .- exp.(u .+ 0.5)
    @test value ≈ sum(y .* (u .+ 0.5) .- exp.(u .+ 0.5)) rtol = 1e-14
    @test gradient[1] ≈ slope rtol = 1e-14
    @test gradient[2] ≈ [sum(slope)] rtol = 1e-14
    # An operand prepared at full length may broadcast in a later call.
    op = last(prepare_bound(poisson_sum, (; y), (u, copy(u)), (:u, :v), :vector))
    value, _ = ad_value_and_gradient!(op, gradient, u, v)
    @test gradient[1] ≈ slope rtol = 1e-14
    @test gradient[2] ≈ [sum(slope)] rtol = 1e-14
end

@testset "a lazy sum with an indexed term" begin
    for (m, groups) in ((1, 1), (9, 3), (40, 7), (513, 60)), order in (:runs, :scattered)
        g = [order === :runs ? 1 + (i - 1) * groups ÷ m : 1 + (7i) % groups for i in 1:m]
        y = [Float64(i % 5) for i in 1:m]
        u = [sin(2i) for i in 1:m]; z = [0.5 * cos(3k) for k in 1:groups]
        for active in ((:u, :z), :u, :z)
            op = last(prepare_bound(poisson_sum_gather, (; y, g), (u, z), active, :vector))
            off = last(prepare_bound(poisson_sum_gather, (; y, g), (u, z), active, false))
            for (a, b) in ((u, z), (2 .* u, z .- 1), (u, z))
                slope = y .- exp.(a .+ b[g])
                by_group = [sum(slope[g .== k]; init = 0.0) for k in 1:groups]
                value = sum(y .* (a .+ b[g]) .- exp.(a .+ b[g]))
                for prepared in (off, op)
                    gradient = active isa Tuple ? (fill(99.0, m), fill(99.0, groups)) :
                        fill(99.0, active === :u ? m : groups)
                    v, _ = ad_value_and_gradient!(prepared, gradient, a, b)
                    @test v ≈ value rtol = 1e-12 atol = 1e-12 * m
                    parts = active isa Tuple ? gradient : (gradient,)
                    wants = active isa Tuple ? (slope, by_group) : active === :u ? (slope,) : (by_group,)
                    @test all(((h, w),) -> isapprox(h, w; rtol = 1e-12, atol = 1e-12 * m), zip(parts, wants))
                end
            end
        end
    end
    # The sum takes the rule where the gathered term does (under forced bounds
    # checks, neither does).
    m = 40; g = [1 + i % 7 for i in 1:m]; y = [Float64(i % 5) for i in 1:m]
    op = last(prepare_bound(poisson_sum_gather, (; y, g), (sin.(1:m), cos.(1:7)), (:u, :z), :vector))
    @test length(tape_slots(op)) == !(Base.JLOptions().check_bounds == 1)
end

@testset "other lazy operands under the vector setting" begin
    for m in (1, 9, 40)
        y = [Float64(i % 5) for i in 1:m]; u = sin.(1:m); v = cos.(1:m)
        op = last(prepare_bound(poisson_product, (; y), (u, v), (:u, :v), :vector))
        @test isempty(tape_slots(op))
        gradient = (fill(99.0, m), fill(99.0, m))
        value, _ = ad_value_and_gradient!(op, gradient, u, v)
        slope = y .- exp.(u .* v)
        @test value ≈ sum(y .* u .* v .- exp.(u .* v)) rtol = 1e-12 atol = 1e-12 * m
        @test gradient[1] ≈ slope .* v rtol = 1e-12 atol = 1e-12
        @test gradient[2] ≈ slope .* u rtol = 1e-12 atol = 1e-12
        op = last(prepare_bound(poisson_rate, (; y), (u,), :x, :vector))
        gradient = fill(99.0, m)
        value, _ = ad_value_and_gradient!(op, gradient, u)
        @test value ≈ sum(y .* u .- exp.(u)) rtol = 1e-12 atol = 1e-12 * m
        @test gradient ≈ y .- exp.(u) rtol = 1e-12 atol = 1e-12
    end
end

@testset "spans of plain arrays" begin
    @test RK._pr_spans(zeros(3), Base.OneTo(3))
    @test !RK._pr_spans(zeros(4), Base.OneTo(3))
    @test !RK._pr_spans(zeros(3), 2:4)
    @test RK._pr_spans(zeros(2, 3), CartesianIndices((2, 3)))
    @test !RK._pr_spans(zeros(3, 2), CartesianIndices((2, 3)))
    @test RK._pr_direct_read([1.0, 2.0, 3.0], 2) === 2.0
    @test RK._pr_spans_all(Base.OneTo(3), zeros(3), 1.5, Ref(2.0))
    @test !RK._pr_spans_all(Base.OneTo(3), zeros(3), (1.0, 2.0, 3.0))
end

end
