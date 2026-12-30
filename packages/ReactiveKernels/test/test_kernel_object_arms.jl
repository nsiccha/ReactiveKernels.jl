module KernelObjectArmTests
using ReactiveKernels, DifferentiationInterface, Enzyme, MutatingFunctions, Test

# An endpoint call (a sibling, a bound child or an `inv`) in a lazy branch arm
# of a kernel-object method is evaluated only when the arm is taken
# (`CONTRIBUTING.md`, "Preserve lazy branches"). It used to be hoisted
# into its own recipe above the branch, so `f(-1.0)` ran `log(-1.0)` and threw
# a `DomainError` (todo `ReactiveKernels:kernel-let/2026-10-13T10-32-37-142-0dsoym5`).
@kernel guarded(scale::Float64) = begin
    sib(x::Float64)::Float64 = log(x) * scale
    f(x::Float64)::Float64 = x > 0 ? sib(x) : 0.0
    g(x::Float64)::Float64 = x > 0 && sib(x) > 0 ? 1.0 : 0.0
    # A straight call still splices as graph recipes.
    straight(x::Float64)::Float64 = sib(x) + 1.0
end

@kernel half_log() = begin
    logpdf(z::Float64)::Float64 = log(z)
end

@kernel guarded_scale(standard, location::Float64, scale::Float64) = begin
    standardized(x::Float64)::Float64 = (x - location) / scale
    inv(standardized, z::Float64)::Float64 = location + scale * sqrt(z)
    logpdf(x::Float64)::Float64 =
        x > location ? standard.logpdf(standardized(x)) - log(scale) : -Inf
    back(z::Float64)::Float64 = z > 0 ? inv(standardized, z) : location
end

@kernel guarded_half = guarded_scale(half_log)

@kernel quadratic_law() = begin
    logpdf(x::Float64)::Float64 = -x^2
end
@kernel scaled_law(base, scale::Float64) = begin
    logpdf(x::Float64)::Float64 = begin
        z::Float64 = x / scale
        scale == 0 ? -Inf : base.logpdf(z) - log(scale)
    end
end
@kernel scaled_quadratic = scaled_law(quadratic_law)
@kernel scaled_log = scaled_law(half_log)

@kernel quadratic_scores(data::Vector{Float64}, scale::Float64) = begin
    values = plate(data) do x
        scaled_quadratic(scale).logpdf(x)
    end
    return sum(values)
end
@kernel log_scores(data::Vector{Float64}, scale::Float64) = begin
    values = plate(data) do x
        scaled_log(scale).logpdf(x)
    end
    return sum(values)
end
@kernel guarded_scores(data::Vector{Float64}, location::Float64, scale::Float64) = begin
    values = plate(data) do x
        guarded_half(location, scale).logpdf(x)
    end
    return sum(values)
end

@kernel shifted_log(location::Float64) = begin
    standardized(value::Float64)::Float64 = log(value) - location
    score(value::Float64)::Float64 = begin
        shifted = value + 1.0
        shifted <= 0.0 ? 0.0 : standardized(shifted)
    end
end
@kernel shifted_scores(data::Vector{Float64}, location::Float64) = begin
    values = plate(data) do value
        location > -Inf ? shifted_log(location).score(value) : 0.0
    end
    return sum(values)
end

# Ordinary lexical values and bare callees have the same reconstruction
# contract as a prepared bound endpoint. A same-named global is a decoy.
const captured_transform = x -> -1000.0
const lexical_law = let captured_transform = x -> 2x, offset = [3.0]
    @kernel lexical(scale::Float64, x::Float64) = begin
        result::Float64 = scale > 0 ? captured_transform(x) : offset[1] + x
    end
end
@kernel lexical_scores(data::Vector{Float64}, scale::Float64) = begin
    values = plate(data) do x
        lexical_law(scale, x)
    end
    return sum(values)
end

const boxed = let offset = 1.0
    law = @kernel boxed_spec(scale::Float64, x::Float64) = begin
        result::Float64 = scale > 0 ? x + offset : -x
    end
    (law, value -> (offset = value))
end
const boxed_law = first(boxed)
@kernel boxed_scores(data::Vector{Float64}, scale::Float64) = begin
    values = plate(data) do x
        boxed_law(scale, x)
    end
    return sum(values)
end

@kernel arm_caller(scale::Float64, x::Float64) = begin
    y::Float64 = guarded(; scale = scale).f(x)
end

# A caller arm renders `f`'s recipes in place, carrying its prepared child.
@kernel nested_arm_caller(scale::Float64, x::Float64, c::Bool) = begin
    y::Float64 = c ? guarded(; scale = scale).f(x) : 1.0
end

@testset "endpoint calls in lazy arms of kernel-object methods" begin
    f = prepare(guarded.f)
    @test f(1.5, 2.0) == log(2.0) * 1.5
    @test f(1.5, -1.0) == 0.0
    g = prepare(guarded.g)
    @test (g(1.5, 2.0), g(1.5, 0.5), g(1.5, -1.0)) == (1.0, 0.0, 0.0)
    @test prepare(guarded.straight)(1.5, 2.0) == log(2.0) * 1.5 + 1.0
    @test prepare(arm_caller)(1.5, -1.0) == 0.0
    nested = prepare(nested_arm_caller)
    @test (nested(1.5, 2.0, true), nested(1.5, -1.0, true), nested(1.5, -1.0, false)) ==
          (log(2.0) * 1.5, 0.0, 1.0)
    # Prepared code calls each body as one operation (`code_expr`); its recipe
    # source shows where the sibling is called.
    top_sources(k) = [e.recipe.source for e in recipe_inventory(k) if e.depth == 0]
    outputs(k) = [v.name for e in recipe_inventory(k) for v in e.recipe.outputs]
    # The caller's arm calls `f`'s operation, which carries its prepared child.
    nested_source = string(only(top_sources(nested)))
    @test occursin(r"^if c\b", nested_source)
    @test occursin("_KernelPreparedChild", nested_source)
    @test !(:sib in outputs(nested))
    # No sibling value is computed ahead of the branch.
    @test !occursin("sib = ", string(code_expr(f)))
    @test !(:sib in outputs(f))
    @test occursin(r"if x > 0\s+var\"prepared:sib\"\(scale, x\)",
                   string(only(top_sources(f))))

    logpdf = prepare(guarded_half.logpdf)
    @test logpdf(1.0, 2.0, 5.0) == log((5.0 - 1.0) / 2.0) - log(2.0)
    @test logpdf(1.0, 2.0, 0.5) == -Inf
    back = prepare(guarded_half.back)
    @test back(1.0, 2.0, 4.0) == 5.0
    @test back(1.0, 2.0, -4.0) == 1.0

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    ad = prepare_ad(f, backend, 1.5, 2.0; active = :x)
    @test ad_value_and_gradient(ad, 1.5, 2.0) == (log(2.0) * 1.5, 1.5 / 2.0)
    @test ad_value_and_gradient(ad, 1.5, -1.0) == (0.0, 0.0)
    ad = prepare_ad(logpdf, backend, 1.0, 2.0, 5.0; active = :x)
    value, gradient = ad_value_and_gradient(ad, 1.0, 2.0, 5.0)
    @test value == log(2.0) - log(2.0)
    @test gradient ≈ 1 / (5.0 - 1.0)
    @test ad_value_and_gradient(ad, 1.0, 2.0, 0.5) == (-Inf, 0.0)
end

# A call in the cell of a method's `plate` that reads a name of the cell. It was
# computed ahead of the plate, where that name does not exist, so the method was
# refused; a cell variable named as an owner port gave the port's value instead.
@kernel cell_square() = begin
    logpdf(z::Float64)::Float64 = -0.5 * z^2
end
@kernel cell_calls(standard, m::Float64, s::Float64) = begin
    scaled(x::Float64)::Float64 = (x - m) / s
    inv(scaled, z::Float64)::Float64 = m + s * z
    child(y::Vector{Float64})::Float64 = sum(plate(y) do yi
        standard.logpdf((yi - m) / s)
    end)
    sibling(y::Vector{Float64})::Float64 = sum(plate(y) do yi
        scaled(yi)
    end)
    inverse(y::Vector{Float64})::Float64 = sum(plate(y) do yi
        inv(scaled, yi)
    end)
    # A name the cell assigns, an arm of the cell, and a call of outer names alone.
    assigned(y::Vector{Float64}, w::Float64)::Float64 = sum(plate(y) do yi
        z = yi + 1.0
        z > 0 ? scaled(z) * scaled(w) : 0.0
    end)
    nested(y::Vector{Float64}, u::Vector{Float64})::Float64 = sum(plate(y) do yi
        sum(plate(u) do ui
            scaled(yi * ui)
        end)
    end)
end
@kernel cell_calls_square = cell_calls(cell_square)

@testset "endpoint calls that read a name of a method's plate cell" begin
    m, s, w, u = 0.5, 2.0, 1.5, [1.0, -2.0, 0.25]
    z(x) = (x - m) / s
    cases = (
        (cell_calls_square.child, (), y -> sum(yi -> -0.5 * z(yi)^2, y; init = 0.0), yi -> -z(yi) / s),
        (cell_calls_square.sibling, (), y -> sum(z, y; init = 0.0), yi -> 1 / s),
        (cell_calls_square.inverse, (), y -> sum(yi -> m + s * yi, y; init = 0.0), yi -> s),
        (cell_calls_square.assigned, (w,), y -> sum(yi -> yi + 1 > 0 ? z(yi + 1) * z(w) : 0.0, y; init = 0.0),
         yi -> yi + 1 > 0 ? z(w) / s : 0.0),
        (cell_calls_square.nested, (u,), y -> sum(yi -> sum(ui -> z(yi * ui), u), y; init = 0.0), yi -> sum(u) / s))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    count_loops(ex) = ex isa ReactiveKernels._PlateProgram ? count_loops(ex.ast) :
        ex isa Expr ? (ex.head in (:for, :while)) + sum(count_loops, ex.args; init = 0) : 0
    for (method, rest, value, slope) in cases
        kernel = prepare(method; type_stability = :error)
        kept = prepare_nonallocating(method)
        for y in (Float64[], [0.5], [0.5, -3.0, 2.0], collect(-2.0:0.5:7.0))
            @test kernel(m, s, y, rest...) ≈ value(y)
            @test kept(m, s, y, rest...) ≈ value(y)
            isempty(y) && continue
            ad = prepare_ad(kernel, backend, m, s, y, rest...; active = :y)
            lp, gradient = ad_value_and_gradient(ad, m, s, y, rest...)
            @test lp ≈ value(y)
            @test gradient ≈ slope.(y)
        end
        # The cell stays a loop, and its text does not grow with the bound data.
        texts = map((2, 19)) do n
            y = collect(range(-2.0, 3.0; length = n))
            bound = prepare(method; bound = (; y))
            @test bound(m, s, rest...) ≈ value(y)
            count_loops(code_expr(bound))
        end
        @test allequal(texts)
    end
    # The method receives its owner's ports by name, which this cell hides.
    @test_throws "rename the `let` binding or the cell's name" @eval @kernel hidden_port(s::Float64, m::Float64) = begin
        scaled(x::Float64)::Float64 = s * x^2
        total(y::Vector{Float64})::Float64 = sum(plate(y) do m
            scaled(m)
        end)
    end
end

@testset "recovered plate arms preserve bound endpoint captures" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    function regions(ex, counts = Dict(:for => 0, :while => 0, :if => 0, :expr => 0))
        ex isa ReactiveKernels._PlateProgram && return regions(ex.ast, counts)
        ex isa Expr || return counts
        counts[:expr] += 1
        haskey(counts, ex.head) && (counts[ex.head] += 1)
        foreach(arg -> regions(arg, counts), ex.args)
        counts
    end
    @testset "a support check decided at binding keeps its prepared sibling" begin
        shapes = map((Float64[], [1.0, 2.0], [-2.0, 2.0], collect(1.0:19.0))) do data
            bound = prepare(shifted_scores; bound = (; data), type_stability = :error)
            cached = prepare_nonallocating(bound, 1.0)
            derivative = prepare_ad(cached, backend, 1.0; active = :location)
            for location in (1.0, 2.0, -Inf)
                selected = filter(value -> location > -Inf && value > -1.0, data)
                expected = sum(value -> log(value + 1.0) - location, selected; init = 0.0)
                @test bound(location) ≈ expected
                value, slope = ad_value_and_gradient(derivative, location)
                @test value ≈ expected
                @test slope == -length(selected)
            end
            regions(code_expr(bound))
        end
        @test shapes[2][:for] + shapes[2][:while] > 0
        @test shapes[2] == shapes[4]
    end
    # The shared scale guard makes lowering recover the arm's graph from its
    # source. Its prepared base endpoint must remain a lexical capture in
    # every split part, including on subsequent bindings and other aliases.
    for n in (0, 2, 19)
        data = [isodd(i) ? 0.2 : 0.7 for i in 1:n]
        saved = copy(data)
        unbound = prepare(quadratic_scores; type_stability = :error)
        for policy in (nothing, :ignore)
            bound = prepare(quadratic_scores; bound = (; data), on_error = policy,
                            type_stability = :error)
            for scale in (1.0, 2.0)
                expected = -sum(abs2, data) / scale^2 - n * log(scale)
                @test unbound(data, scale) ≈ expected
                @test bound(scale) ≈ expected
                ad = prepare_ad(bound, backend, scale; active = :scale,
                                type_stability = :error)
                value, gradient = ad_value_and_gradient(ad, scale)
                @test value ≈ expected
                @test gradient ≈ 2sum(abs2, data) / scale^3 - n / scale
            end
            @test bound(0.0) == (n == 0 ? 0.0 : -Inf)
            # Inspect reachable plate programs as well as the outer expression
            # (CONTRIBUTING.md, "Data-dependent iteration"). An empty domain
            # may simplify them away.
            if n > 0
                shape = regions(code_expr(bound))
                @test shape[:for] + shape[:while] > 0
            end
        end
        # The same captured endpoints also cross the cache-backed AD entry.
        cached = prepare_nonallocating(prepare(quadratic_scores; bound = (; data)), 1.0)
        ad = prepare_ad(cached, backend, 1.0; active = :scale, type_stability = :error)
        for scale in (1.0, 2.0)
            value, gradient = ad_value_and_gradient(ad, scale)
            @test value ≈ -sum(abs2, data) / scale^2 - n * log(scale)
            @test gradient ≈ 2sum(abs2, data) / scale^3 - n / scale
        end
        @test data == saved
    end

    # Distinct rows and duplicate rows can select different emitted programs:
    # grouping duplicates adds multiplicity handling. Within each case, grow
    # the number of distinct rows and inspect both control flow and body size,
    # so a surviving loop cannot hide bodies duplicated with the data length.
    for repetitions in (1, 2), policy in (nothing, :ignore)
        shapes = map((2, 19, 190)) do n
            data = repeat(collect(range(0.2, 0.7; length = n)); inner = repetitions)
            bound = prepare(quadratic_scores; bound = (; data), on_error = policy,
                            type_stability = :error)
            shape = regions(code_expr(bound))
            @test shape[:for] + shape[:while] > 0
            shape
        end
        @test all(==(first(shapes)), shapes)
    end
    @test prepare(quadratic_scores; bound = (data = [0.2, 0.7],))(1.0) ≈ -0.53

    logarithmic = prepare(log_scores; bound = (data = [0.2, 0.7],))
    @test logarithmic(2.0) ≈ sum(log, [0.2, 0.7]) - 4log(2.0)
    @test ad_value_and_gradient(prepare_ad(logarithmic, backend, 2.0;
        active = :scale), 2.0)[2] ≈ -2.0
    inactive = prepare(log_scores; bound = (data = [-1.0],))
    @test inactive(0.0) == -Inf # log(-Inf) in the untaken endpoint must not run.
    @test ad_value_and_gradient(prepare_ad(inactive, backend, 0.0;
        active = :scale, type_stability = :error), 0.0) == (-Inf, 0.0)
    @test_throws DomainError inactive(1.0)

    # A lane-dependent condition uses the other arm-recovery entry point.
    lane = prepare(guarded_scores; bound = (data = [0.2, 0.7],))
    @test lane(0.0, 2.0) ≈ sum(log, [0.2, 0.7]) - 4log(2.0)
    ad = prepare_ad(lane, backend, 0.0, 2.0; active = :scale)
    @test ad_value_and_gradient(ad, 0.0, 2.0)[2] ≈ -2.0
    @test ad_value_and_gradient(ad, 1.0, 2.0) == (-Inf, 0.0)

    lexical = prepare(lexical_scores; bound = (data = [1.0, 2.0],))
    @test lexical(1.0) == 6.0
    @test lexical(-1.0) == 9.0
    shared_cell = prepare(boxed_scores; bound = (data = [1.0, 2.0],))
    @test shared_cell(1.0) == 5.0
    last(boxed)(4.0)
    @test shared_cell(1.0) == 11.0
    @test shared_cell(-1.0) == -3.0
end

@kernel captured_scalar(x::Float64, coefficient::Float64) = begin
    y::Float64 = coefficient * x^2
end
@kernel captured_array(x::Float64, coefficient::Float64, data::Vector{Float64}) = begin
    y::Float64 = coefficient * x^2 + sum(abs2, data .- x)
end
function captured_parent(child)
    @kernel parent(x::Float64) = begin
        y::Float64 = x > 0 ? child(x) : 0.0
    end
end

@testset "prepared child execution captures cross strict AD" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for data in (nothing, Float64[], [0.2, 0.7], collect(1.0:19.0)),
            coefficient in (0.3, 1.7)
        child = data === nothing ? prepare(captured_scalar; bound = (; coefficient)) :
            prepare(captured_array; bound = (; coefficient, data))
        kernel = prepare(captured_parent(child); type_stability = :error)
        ad = prepare_ad(kernel, backend, 1.2; active = :x, type_stability = :error)
        hidden = ReactiveKernels._ad_hidden_operands(ad)
        # Cold planning vectors never enter the numeric operand ABI. Removing
        # them must still leave a scalar-only child's coefficient at runtime.
        @test !any(value -> value isa AbstractVector{<:Value}, hidden)
        @test any(value -> value === coefficient, hidden)
        for x in (0.5, 1.2, -1.0)
            residual = data === nothing ? 0.0 : sum(abs2, data .- x)
            slope = data === nothing ? 0.0 : 2sum(x .- data)
            expected = x > 0 ? coefficient * x^2 + residual : 0.0
            derivative = x > 0 ? 2coefficient * x + slope : 0.0
            value, gradient = ad_value_and_gradient(ad, x)
            @test kernel(x) ≈ expected
            @test value ≈ expected
            @test gradient ≈ derivative
        end
    end
end

end
