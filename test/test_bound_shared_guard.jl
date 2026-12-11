module BoundSharedGuardTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test
using Distributions: Normal, cdf

const calls = Ref(0)
counted_exp(x) = (calls[] += 1; exp(x))

@kernel guarded_score(y::Float64, a::Float64, upper::Float64) = begin
    z = isinf(upper) ? 1.0 : exp(a + upper)
    result = y * z
    return result
end
@kernel direct_score(y::Float64, a::Float64, upper::Float64) = begin
    z = exp(a + upper)
    result = y * z
    return result
end
@kernel guarded_total(y, upper, a::Float64) = begin
    scores = plate(y, upper) do yi, ui
        guarded_score(yi, a, ui)
    end
    total = sum(scores)
end
@kernel direct_total(y, upper, a::Float64) = begin
    scores = plate(y, upper) do yi, ui
        direct_score(yi, a, ui)
    end
    total = sum(scores)
end
@kernel whole_bound_arm(y, upper, a::Float64) = begin
    scores = plate(y, upper) do yi, ui
        isinf(ui) ? yi : yi * exp(a + ui)
    end
    total = sum(scores)
end
struct ReadCountVector{T} <: AbstractVector{T}
    values::Vector{T}
    reads::Base.RefValue{Int}
end
Base.size(x::ReadCountVector) = size(x.values)
Base.IndexStyle(::Type{<:ReadCountVector}) = IndexLinear()
Base.getindex(x::ReadCountVector, i::Int) = (x.reads[] += 1; x.values[i])
@kernel counted(y, upper, a::Float64) = begin
    scores = plate(y, upper) do yi, ui
        z = isinf(ui) ? 1.0 : counted_exp(a + ui)
        yi * z
    end
    total = sum(scores)
end
@kernel shared_result(y, upper, a::Float64) = begin
    scores = plate(y, upper) do yi, ui
        isinf(ui) ? 1.0 : counted_exp(a + ui)
    end
    total = sum(scores)
end
@kernel nested(y, upper, a::Float64) = begin
    scores = plate(y, upper) do yi, ui
        z = isinf(ui) ? 1.0 : (ui > 0 ? counted_exp(a + ui) : 0.0)
        yi * z
    end
    total = sum(scores)
end
@kernel safe_log(y, upper, a::Float64) = begin
    scores = plate(y, upper) do yi, ui
        z = isinf(ui) ? 1.0 : log(a + ui)
        yi * z
    end
    total = sum(scores)
end

# A lognormal delay convolved with a uniform window: the finite upper-bound
# normalizer contains nested data guards and composed kernel calls, while its
# moment is a separate shared recipe. This is the reported normalizer shape.
@kernel integrated_cdf(q::Float64, location::Float64, scale::Float64,
                       moment::Float64) = begin
    result = if q <= 0
        zero(q * location * scale)
    else
        z = (log(q) - location) / scale
        q * cdf(Normal(), z) - moment * cdf(Normal(), z - scale)
    end
    return result
end
@kernel window_cdf(q::Float64, width::Float64, location::Float64,
                  scale::Float64, moment::Float64) = begin
    result = if q <= 0
        zero(q * width * location * scale)
    elseif isinf(q)
        one(q * width * location * scale)
    else
        (integrated_cdf(q, location, scale, moment) -
         integrated_cdf(q - width, location, scale, moment)) / width
    end
    return result
end
@kernel normalized_score(y::Float64, width::Float64, upper::Float64,
                         location::Float64, scale::Float64) = begin
    moment = exp(location + scale^2 / 2)
    normalizer = isinf(upper) ? 1.0 :
        window_cdf(upper, width, location, scale, moment)
    return y / normalizer
end
@kernel normalized_total(y, width, upper, location::Float64, scale::Float64) = begin
    scores = plate(y, width, upper) do yi, wi, ui
        normalized_score(yi, wi, ui, location, scale)
    end
    total = sum(scores)
end

const literal_calls = Ref(0)
counted_log(x) = (literal_calls[] += 1; log(x))
@kernel log_graph(x::Float64) = begin
    value::Float64 = counted_log(x)
    slope::Float64 = inv(x)
    return value, slope
end
const log_rule = scalar_derivative_rule(log_graph; primal=:value, partials=(x=:slope,))
@kernel guarded_literal(y, flag, a::Float64) = begin
    rows = plate(y, flag) do yi, take
        !take ? a * yi : a * yi + log_rule(2.0)
    end
    total = sum(rows)
end

@kernel affine_offset(y::Float64, a::Float64, argument::Float64) = begin
    offset = log_rule(argument)
    result = a*y + offset
    return result
end
@kernel guarded_forwarded(y, flag, a::Float64) = begin
    rows = plate(y, flag) do yi, take
        take ? affine_offset(yi, a, 2.0) : a * yi
    end
    total = sum(rows)
end

@kernel adjacent_bound_work(y, x, flag, a::Float64) = begin
    rows = plate(y, x, flag) do yi, xi, take
        take ? a * yi + counted_exp(xi) + log_rule(2.0) : a * yi
    end
    total = sum(rows)
end

@kernel grouped_bound_work(y, x, flag, a::Float64) = begin
    rows = plate(y, x, flag) do yi, xi, take
        take ? a * yi + (counted_exp(xi) + log_rule(2.0)) : a * yi
    end
    total = sum(rows)
end

const __rk_split_4 = 14.0
const __rk_split_4_ = 5.0
@kernel authored_globals(y, x, flag, a::Float64) = begin
    rows = plate(y, x, flag) do yi, xi, take
        take ? a*yi + (__rk_split_4 * counted_exp(xi) + log_rule(2.0)) +
               __rk_split_4 + __rk_split_4_ : a*yi
    end
    total = sum(rows)
end

nonnegative_row(x) = x < 0 ? throw(ArgumentError("negative row")) : x
@kernel competing_errors(y, flag, a::Float64) = begin
    rows = plate(y, flag) do yi, take
        take ? nonnegative_row(a * yi) + log_rule(-2.0) : a * yi
    end
    total = sum(rows)
end

@kernel competing_forwarded(y, flag, a::Float64) = begin
    rows = plate(y, flag) do yi, take
        take ? affine_offset(nonnegative_row(a * yi), 1.0, -2.0) : a * yi
    end
    total = sum(rows)
end

@kernel competing_siblings(y, flag, a::Float64) = begin
    rows = plate(y, flag) do yi, take
        take ? nonnegative_row(a * yi) + log_rule(2.0) + log_rule(-2.0) : a * yi
    end
    total = sum(rows)
end

@kernel competing_bound_errors(y, x, flag, a::Float64) = begin
    rows = plate(y, x, flag) do yi, xi, take
        take ? sqrt(a * yi) + nonnegative_row(xi) + log_rule(-2.0) : a * yi
    end
    total = sum(rows)
end

const backend = AutoEnzyme(; mode=Enzyme.Reverse)
nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 1


@testset "a fixed call within a selected expression" begin
    for policy in (:taken, :all), lanes in (false, true)
        first_kernel = nothing
        for model in (guarded_literal, guarded_forwarded),
            (n, enabled) in ((8,true), (0,true), (8,false), (64,true))
            y = collect(1.0:n)
            flag = lanes ? [enabled && isodd(i) for i in eachindex(y)] : enabled
            occupied = lanes ? count(flag) : (enabled ? n : 0)
            literal_calls[] = 0
            q = prepare(model; want=:total, bound=(; y, flag), branch_arms=policy)
            @test literal_calls[] == Int(occupied > 0)
            literal_calls[] = 0
            value, gradient = ad_value_and_gradient(prepare_ad(q, backend, 0.5; active=:a), 0.5)
            @test value ≈ 0.5 * sum(y) + occupied * log(2.0)
            @test gradient ≈ sum(y)
            @test q(-0.25) ≈ -0.25 * sum(y) + occupied * log(2.0)
            @test iszero(literal_calls[])
            n == 8 && enabled && (first_kernel = q)
            n == 64 && (@test q.f === first_kernel.f)
        end
        y = [1.0]
        flag = lanes ? [true] : true
        for model in (competing_errors, competing_siblings, competing_forwarded)
            q = prepare(model; want=:total, bound=(; y, flag), branch_arms=policy)
            @test_throws ArgumentError q(-1.0)
            @test_throws DomainError q(1.0)
        end
        # The parent already prepares this row-dependent operation. Its
        # exception occurs at binding even if another operand would fail later.
        x = [-1.0]
        @test_throws ArgumentError prepare(competing_bound_errors; want=:total,
            bound=(; y, x, flag), branch_arms=policy)
    end
end

@testset "a literal beside a data-dependent bound operand" begin
    y = collect(1.0:16.0)
    x = y ./ 16
    for model in (adjacent_bound_work, grouped_bound_work), policy in (:taken, :all),
        flag in (true, false, isodd.(eachindex(y)))
        selected = flag isa Bool ? fill(flag, length(y)) : flag
        occupied = count(selected)
        calls[] = literal_calls[] = 0
        q = prepare(model; want=:total, bound=(; y, x, flag), branch_arms=policy)
        @test calls[] == occupied
        @test literal_calls[] == Int(occupied > 0)
        calls[] = literal_calls[] = 0
        for a in (-0.25, 0.5)
            @test q(a) ≈ a * sum(y) + sum(exp, x[selected]; init=0.0) + occupied * log(2.0)
        end
        @test iszero(calls[]) && iszero(literal_calls[])
    end
end

@testset "bound operands preserve globals with generated-looking names" begin
    y = [1.0, 2.0, 3.0]
    x = [0.125, 0.25, 0.5]
    flag = [true, false, true]
    calls[] = literal_calls[] = 0
    q = prepare(authored_globals; want=:total, bound=(;y, x, flag))
    @test calls[] == 2
    @test literal_calls[] == 1
    cached = sum(14.0 * exp(w) + log(2.0) + 19.0 for w in x[flag])
    ad = prepare_ad(q, backend, 0.5; active=:a)
    v, g = ad_value_and_gradient(ad, 0.5)
    @test q(-0.25) ≈ -0.25 * sum(y) + cached
    @test v ≈ 0.5 * sum(y) + cached
    @test g ≈ sum(y)
end

@testset "a wholly bound arm retains its prepared reduction" begin
    for n in (0, 1, 7, 257), branch_arms in (:taken, :all)
        values = collect(range(0.25; step=0.125, length=n))
        reads = Ref(0)
        y = ReadCountVector(values, reads)
        k = prepare(whole_bound_arm; want=:total, bound=(; y, upper=Inf), branch_arms)
        reads[] = 0
        @test k(0.2) ≈ sum(values)
        @test k(-0.7) ≈ sum(values)
        @test reads[] == 0
        ad = prepare_ad(k, backend, 0.2; active=:a)
        @test ad_value_and_gradient(ad, 0.2) == (sum(values), 0.0)
        @test reads[] == 0
    end
end

@testset "a shared numerical guard stays runtime across bindings" begin
    for branch_arms in (:taken, :all)
        for n in (0, 1, 7, 257), repeated in (false, true)
            y = repeated ? fill(0.5, n) : collect(range(0.25; step=0.125, length=n))
            kernels = [prepare(guarded_total; want=:total,
                bound=(; y, upper), branch_arms) for upper in (2.0, Inf)]
            # Changing this shared guard must not change the program. Row
            # grouping is independent: repeated and distinct data can have
            # different programs, both with bounded loop-body growth.
            same_type = typeof(kernels[1]) == typeof(kernels[2])
            same_code = code_expr(kernels[1]) == code_expr(kernels[2])
            @test same_type
            @test same_code
            for (k, upper) in zip(kernels, (2.0, Inf)), a in (-0.25, 0.5)
                expected = sum(y) * (isinf(upper) ? 1.0 : exp(a + upper))
                @test k(a) ≈ expected
            end
        end
        for repeated in (false, true)
            sizes = map((7, 257)) do n
                y = repeated ? fill(0.5, n) : collect(range(0.25; step=0.125, length=n))
                k = prepare(guarded_total; want=:total,
                    bound=(; y, upper=2.0), branch_arms)
                nodes(code_expr(k))
            end
            @test sizes[1] == sizes[2]
        end
    end
end

@testset "a bound shared guard keeps its arm shared" begin
    # User principle 1om0yie: plate-invariant work is hoisted automatically.
    # Count executions as well as checking values: LLVM may erase an unused
    # argument, but that does not repair the dependencies in the prepared graph.
    for branch_arms in (:taken, :all), n in (0, 1, 7, 257), upper in (2.0, Inf)
        y = collect(range(0.25; step=0.125, length=n))
        saved = copy(y)
        bound = (; y, upper)
        for spec in (counted, nested, shared_result)
            k = prepare(spec; have=(:y, :upper, :a), want=(:scores, :total),
                        bound, branch_arms)
            for a in (0.5, -0.25)
                calls[] = 0
                scores, total = k(a)
                z = isinf(upper) ? 1.0 : exp(a + upper)
                expected = spec === shared_result ? fill(z, n) : y .* z
                @test scores ≈ expected
                @test total ≈ sum(expected)
                @test calls[] == (n > 0 && isfinite(upper) ? 1 : 0)
                @test y == saved
            end
        end

        k = prepare(guarded_total; have=(:y, :upper, :a), want=:total,
                    bound, branch_arms)
        ad = prepare_ad(k, backend, 0.5; active=:a)
        value, gradient = ad_value_and_gradient(ad, 0.5)
        expected = sum(y) * (isinf(upper) ? 1.0 : exp(2.5))
        @test value ≈ expected
        @test gradient ≈ (isinf(upper) ? 0.0 : expected)
        if isfinite(upper)
            direct = prepare(direct_total; have=(:y, :upper, :a), want=:total,
                             bound, branch_arms)
            @test k(0.5) ≈ direct(0.5)
        end
    end
    # Emission keeps data-driven iteration; a larger binding does not duplicate
    # arm bodies (CONTRIBUTING.md, "Keep sizes and numeric values out
    # of generated programs").
    for spec in (guarded_total, normalized_total)
        sizes = map((7, 257)) do n
            bound = spec === guarded_total ? (y=ones(n), upper=2.0) :
                (y=ones(n), width=1.0, upper=2.0)
            k = prepare(spec; bound, want=:total)
            nodes(code_expr(k))
        end
        @test sizes[1] == sizes[2]
    end
end

@testset "shared arm laziness and lane-dependent controls" begin
    for branch_arms in (:taken, :all)
        for upper in (2.0, Inf)
            k = prepare(safe_log; have=(:y, :upper, :a), want=:total,
                        bound=(y=Float64[], upper), branch_arms)
            @test k(-3.0) == 0.0
            ad = prepare_ad(k, backend, -3.0; active=:a)
            @test ad_value_and_gradient(ad, -3.0) == (0.0, 0.0)
        end
        k = prepare(safe_log; have=(:y, :upper, :a), want=:total,
                    bound=(y=[1.0, 2.0], upper=Inf), branch_arms)
        @test k(-3.0) == 3.0
        bad = prepare(safe_log; have=(:y, :upper, :a), want=:total,
                      bound=(y=[1.0, 2.0], upper=2.0), branch_arms)
        @test_throws DomainError bad(-3.0)

        y = [1.0, 2.0, 3.0, 4.0]
        upper = [2.0, Inf, 3.0, Inf]
        k = prepare(counted; have=(:y, :upper, :a), want=:total,
                    bound=(; y, upper), branch_arms)
        calls[] = 0
        @test k(0.5) ≈ exp(2.5) + 2 + 3exp(3.5) + 4
        @test calls[] == 2 # distinct per-lane inputs remain per-lane work
    end
end

@testset "composed finite-window normalizer" begin
    integral(q, a, b) = q <= 0 ? 0.0 :
        q * cdf(Normal(), (log(q) - a) / b) -
        exp(a + b^2 / 2) * cdf(Normal(), (log(q) - a) / b - b)
    normalizer(u, w, a, b) = isinf(u) ? 1.0 :
        (integral(u, a, b) - integral(u - w, a, b)) / w
    for n in (0, 1, 7, 257), upper in (0.75, 2.0, Inf)
        y = collect(range(0.25; step=0.125, length=n))
        width, a, b = 1.0, 0.2, 0.8
        k = prepare(normalized_total; have=(:y, :width, :upper, :location, :scale),
                    want=:total, bound=(; y, width, upper))
        ref(a, b) = sum(y) / normalizer(upper, width, a, b)
        @test k(a, b) ≈ ref(a, b)
        ad = prepare_ad(k, backend, a, b; active=:location)
        value, gradient = ad_value_and_gradient(ad, a, b)
        h = 1.0e-5
        @test value ≈ ref(a, b)
        @test gradient ≈ (ref(a + h, b) - ref(a - h, b)) / (2h) atol=1.0e-7 rtol=1.0e-6
    end
end

# A child's data-only work in a selected arm is prepared whatever its other
# arguments are spelled as: a bound name, a written number or a live
# expression. The written and computed arguments stay where they are.
@kernel exp_offset(y::Float64, a::Float64, shape::Float64) = begin
    ey = counted_exp(y)
    result = a * ey + log(shape)
    return result
end
@kernel written_argument(y, flag, a::Float64) = begin
    rows = plate(y, flag) do yi, take
        take ? exp_offset(yi, a, 2.0) : a * yi
    end
    total = sum(rows)
end
@kernel computed_argument(y, flag, a::Float64) = begin
    rows = plate(y, flag) do yi, take
        take ? exp_offset(yi, a, a * a + 1.0) : a * yi
    end
    total = sum(rows)
end
@kernel bound_argument(y, flag, s, a::Float64) = begin
    rows = plate(y, flag) do yi, take
        take ? exp_offset(yi, a, s) : a * yi
    end
    total = sum(rows)
end

@testset "a child's data-only work beside a written or computed argument" begin
    y = collect(range(0.25, 2.0; length = 16))
    for policy in (:taken, :all), flag in (true, false, isodd.(eachindex(y)))
        selected = flag isa Bool ? fill(flag, length(y)) : flag
        occupied = count(selected)
        for (model, bound, shape) in ((written_argument, (; y, flag), a -> 2.0),
                                      (computed_argument, (; y, flag), a -> a * a + 1.0),
                                      (bound_argument, (; y, flag, s = 2.0), a -> 2.0))
            reference(a) = sum(a * exp(w) + log(shape(a)) for w in y[selected]; init = 0.0) +
                           sum(a * w for w in y[.!selected]; init = 0.0)
            calls[] = 0
            q = prepare(model; want = :total, bound, branch_arms = policy)
            @test calls[] == occupied
            calls[] = 0
            for a in (-0.25, 0.5)
                @test q(a) ≈ reference(a)
            end
            value, gradient = ad_value_and_gradient(prepare_ad(q, backend, 0.5; active = :a), 0.5)
            h = 1.0e-6
            @test value ≈ reference(0.5)
            @test gradient ≈ (reference(0.5 + h) - reference(0.5 - h)) / (2h) rtol = 1.0e-6
            @test iszero(calls[])
        end
    end
    # Binding the arguments adds no per-row code: longer bound data must not
    # replicate the arm's emitted body, and empty data stays valid.
    for policy in (:taken, :all), model in (written_argument, computed_argument)
        sizes = map((0, 7, 257)) do n
            y = collect(range(0.25; step = 0.125, length = n))
            flag = isodd.(eachindex(y))
            calls[] = 0
            q = prepare(model; want = :total, bound = (; y, flag), branch_arms = policy)
            @test calls[] == count(flag)
            n == 0 && @test q(0.5) == 0.0
            nodes(code_expr(q))
        end
        @test sizes[2] == sizes[3]
    end
end
end # module
