using ReactiveKernels
using Enzyme
using Test

isdefined(@__MODULE__, :InnerPlateSplit) ||
    include("fixtures/inner_plate_split.jl")

# A cell recipe that reads bound data and a live value keeps its data-only
# subexpressions as split nodes (`_KernelSplit`); under `bound=` each maximal
# one becomes a recipe cached per lane (todo 14jgmez).
@testset "data-only subexpressions of mixed plate cells" begin
    C = InnerPlateSplit
    RK = ReactiveKernels
    caches(p) = filter(r -> r.op isa RK._BoundConstant &&
        startswith(String(only(r.outputs).name), "bound_plate_"), p.recipes)
    actual_code(k) = sprint(print, Base.remove_linenums!(deepcopy(code_expr(k))))
    gradient(f, q, data...) =
        Enzyme.gradient(Enzyme.Reverse, Const(f), q, map(Const, data)...)[1]

    y = [0.0, 2.0, 5.0, 1.0, 7.0]
    q = [0.3, -0.2, 0.1, 0.5, -1.0]

    @testset "split nodes of authored expressions" begin
        ports = [:y, :n, :logit]
        normalizer = :(loggamma(n + 1.0) - loggamma(y + 1.0) -
                       loggamma(n - y + 1.0) - y * log1pexp(-logit) -
                       (n - y) * log1pexp(logit))
        split = RK._kernel_split_nodes(normalizer, ports)
        @test split !== nothing
        data = only(n for n in split.nodes if n.own == [1, 2])
        @test data.expr == :(loggamma(n + 1.0) - loggamma(y + 1.0) -
                             loggamma(n - y + 1.0))
        # Its terms that read one of `y` and `n` are nodes too, for a binding
        # of that one alone.
        @test length(data.kids) == 2
        @test Set(split.nodes[k].own for k in data.kids) == Set([[1], [2]])
        @test RK._kernel_split_shape(ports, split) ==
              RK._kernel_split_shape(ports, RK._kernel_split_nodes(normalizer, ports))
        # Cheap arithmetic alone is not worth a cached value.
        @test RK._kernel_split_nodes(:(y * logit + n - 1.0), ports) === nothing
        @test RK._kernel_split_nodes(:(y[1] * logit + y[2]), ports) === nothing
        # Branch arms and short-circuit operands are not entered.
        @test RK._kernel_split_nodes(:(logit * (logit > 0 ? log(y) : 0.0)), ports) ===
              nothing
        @test RK._kernel_split_nodes(:(logit * (logit > 0 && log(y) > 0)), ports) ===
              nothing
        # Partial evaluation retains its whole fused operand. Factor queries
        # also address the sum operand, keeping its nested broadcasts fused.
        dotted = RK._kernel_split_nodes(:(sum(log.(y .+ 1.0)) * logit), ports)
        @test only(dotted.nodes).expr == :(sum(log.(y .+ 1.0)))
        factors = RK._kernel_split_nodes(:(sum(log.(y .+ 1.0)) * logit), ports; factors = true)
        @test [n.expr for n in factors.nodes] ==
              [:(log.(y .+ 1.0)), :(sum(log.(y .+ 1.0)))]
    end

    @testset "factor cuts preserve their error policy at shared split boundaries" begin
        f = RK._cell_factor_graph(C.factor_error_policy, :result)
        @test isempty(f.sums)
        @test_throws ArgumentError prepare(f.spec)(-2.0, 3.0)
        @test prepare(f.spec; on_error = :ignore)(-2.0, 3.0) == 7.0
        @test prepare(f.spec)(2.0, 3.0) == 7.0
    end

    for (label, kernel) in (("untyped live input", C.mixed),
                            ("declared live rank", C.mixed_typed))
        @testset "inline data-only term, $label" begin
            plain = prepare(kernel; have = (:q, :y), want = :total)
            C.calls[] = 0
            expected, doubled = plain(q, y), plain(2 .* q, y)
            @test C.calls[] == 2length(y)
            C.calls[] = 0
            bound = prepare(kernel; have = (:q, :y), want = :total, bound = (; y))
            @test C.calls[] == length(y)             # once per lane, here
            @test bound(q) == expected
            @test bound(2 .* q) == doubled
            @test C.calls[] == length(y)             # never per evaluation
            @test only(caches(bound.plan)).op.value == log.(y .+ 1.0)
            @test !occursin("counted_term", actual_code(bound))
            @test gradient(bound, q) == gradient(plain, q, y)
        end
    end

    @testset "a top-level recipe computes its data-only part once" begin
        plain = prepare(C.top_level; have = (:q, :y), want = :total)
        expected, doubled = plain(q, y), plain(2 .* q, y)
        C.calls[] = 0
        bound = prepare(C.top_level; have = (:q, :y), want = :total, bound = (; y))
        @test C.calls[] == 1
        @test bound(q) == expected
        @test bound(2 .* q) == doubled
        @test C.calls[] == 1
        @test gradient(bound, q) == gradient(plain, q, y)
    end

    @testset "live broadcast fusion retains cached dotted data and ordinary AD" begin
        t = [[0.1, 0.3], [0.2, 0.4, 0.7]]
        dose = [1.0, 1.2]
        point = [0.2]
        plain = prepare(C.dotted_residual)
        expected = sum(sum(dose[i] .* exp.(-exp(point[1]) .* t[i]) .+
                           log.(t[i] .+ 1.0)) for i in eachindex(t))
        C.calls[] = 0
        bound = prepare(C.dotted_residual; bound = (; t, dose))
        @test C.calls[] == sum(length, t)
        @test bound(point) ≈ expected
        @test bound(2 .* point) ≈ plain(2 .* point, t, dose)
        @test C.calls[] == 2sum(length, t) # only the plain call repeated the logs
        @test gradient(bound, point) ≈ gradient(plain, point, t, dose)
        derivative = -exp(point[1]) * sum(sum(dose[i] .* t[i] .*
            exp.(-exp(point[1]) .* t[i])) for i in eachindex(t))
        @test only(gradient(bound, point)) ≈ derivative

        # A child may capture a lexical value even when its split parent does
        # not. It must keep that closure instead of recompiling a global name.
        captured = Core.eval(C, quote
            let offset = 0.7
                @kernel captured_dotted(q, t, dose) = begin
                    cells = plate(eachindex(t)) do i
                        dose[i] .* exp.(q[1] .* t[i] .+ offset)
                    end
                    total = sum(sum, cells)
                end
            end
        end)
        expected = sum(sum(dose[i] .* exp.(point[1] .* t[i] .+ 0.7))
                       for i in eachindex(t))
        @test Base.invokelatest(prepare(captured), point, t, dose) ≈ expected
        @test Base.invokelatest(prepare(captured; bound = (; t, dose)), point) ≈ expected
    end

    @testset "nested data-only nodes cache their maximal node" begin
        n = [3.0, 4.0, 9.0, 2.0, 8.0]
        plain = prepare(C.nested; have = (:q, :y, :n), want = :total)
        expected = plain(q, y, n)
        C.calls[] = 0
        bound = prepare(C.nested; have = (:q, :y, :n), want = :total, bound = (; y, n))
        @test C.calls[] == 2length(y)
        @test only(caches(bound.plan)).op.value == log.(n .+ 1.0) .- log.(y .+ 1.0)
        # With both data terms cached, the cell is a softplus beside
        # arithmetic, which the compiler makes vector code of: its softplus
        # is the vector one, a unit in the last place per cell from the
        # scalar one that the program without bound data keeps beside
        # `counted_term`.
        @test bound(q) ≈ expected rtol = 4 * eps()
        @test C.calls[] == 2length(y)
        @test gradient(bound, q) ≈ gradient(plain, q, y, n) rtol = 4 * eps()
        # With `y` alone bound, its own term is the maximal node.
        C.calls[] = 0
        partly = prepare(C.nested; have = (:q, :y, :n), want = :total, bound = (; y))
        @test C.calls[] == length(y)
        @test only(caches(partly.plan)).op.value == log.(y .+ 1.0)
        @test partly(q, n) == expected
    end

    @testset "a data-bound arm caches only its own lanes" begin
        signed = [-1.0, 2.0, 0.0, 3.0, -4.0]
        plain = prepare(C.guarded; have = (:q, :y), want = :total)
        expected = plain(q, signed)
        C.calls[] = 0
        bound = prepare(C.guarded; have = (:q, :y), want = :total, bound = (; y = signed))
        taken = signed[signed .> 0]
        @test C.calls[] == length(taken)
        @test only(caches(bound.plan)).op.value == log.(taken .+ 1.0)
        # The arms are summed separately, as for any partitioned plate.
        @test bound(q) ≈ expected
        @test C.calls[] == length(taken)
        @test gradient(bound, q) ≈ gradient(plain, q, signed)
    end

    @testset "a short-circuit operand stays per cell" begin
        plain = prepare(C.short_circuit; have = (:q, :y), want = :total)
        C.calls[] = 0
        bound = prepare(C.short_circuit; have = (:q, :y), want = :total, bound = (; y))
        @test C.calls[] == 0
        @test isempty(caches(bound.plan))
        @test bound(q) == plain(q, y)
        @test C.calls[] == 2count(>(0), q)
    end

    @testset "a live-guarded arm reads its data-only nodes from preparation" begin
        for kernel in (C.live_branch, C.live_guard)
            plain = prepare(kernel; have = (:q, :y), want = :total)
            expected, doubled = plain(q, y), plain(-3 .* q, y)
            C.calls[] = 0
            bound = prepare(kernel; have = (:q, :y), want = :total, bound = (; y))
            @test C.calls[] == length(y)             # every lane, speculatively
            @test only(caches(bound.plan)).op.value == log.(y .+ 1.0)
            @test bound(q) == expected
            @test bound(-3 .* q) == doubled
            @test C.calls[] == length(y)
            @test gradient(bound, q) == gradient(plain, q, y)
            @test !occursin("counted_term", actual_code(bound))
        end
    end

    @testset "a speculative node that throws stays in its arm" begin
        signed = [4.0, -1.0, 9.0]
        p3 = [0.5, 1.0, -0.25]
        plain = prepare(C.live_guard_domain; have = (:q, :y), want = :total)
        expected = plain(p3, signed)
        bound = prepare(C.live_guard_domain; have = (:q, :y), want = :total,
                        bound = (; y = signed))
        @test isempty(caches(bound.plan))
        C.calls[] = 0
        @test bound(p3) == expected == 0.5 * 2.0 - 0.25 * 3.0
        @test C.calls[] == count(>=(0), signed)  # per evaluation, taken lanes only
    end

    @testset "guarded endpoint and sequential arm graphs" begin
        for (spec, count_per_lane) in ((C.guarded_endpoint, 1),
                (C.sequential_arm, 1), (C.compound_endpoint, 2))
            plain = prepare(spec; have = (:q, :y), want = :total)
            expected = [plain(x, y) for x in (q, -3 .* q, 2 .* q)]
            derivatives = [gradient(plain, x, y) for x in (q, -3 .* q, 2 .* q)]
            C.calls[] = 0
            bound = prepare(spec; have = (:q, :y), want = :total, bound = (; y))
            prepared_calls = C.calls[]
            @test prepared_calls == count_per_lane * length(y)
            @test !isempty(caches(bound.plan))
            for (x, reference, derivative) in zip((q, -3 .* q, 2 .* q), expected, derivatives)
                # Without the calls the loop can use vector instructions, and
                # `@simd` then adds the cells in another order.
                @test bound(x) ≈ reference rtol = 1e-14
                @test C.calls[] == prepared_calls
                @test gradient(bound, x) == derivative
            end
            @test y == [0.0, 2.0, 5.0, 1.0, 7.0]
            @test prepare(spec; have = (:q, :y), want = :total,
                          bound = (; y = Float64[]))(Float64[]) == 0.0
            rebound = prepare(spec; have = (:q, :y), want = :total,
                              bound = (; y = [2.0, 4.0]))
            @test rebound([0.2, -0.1]) == plain([0.2, -0.1], [2.0, 4.0])
        end
        # An inner data guard still protects the throwing call when a live
        # outer guard is selected. Failed speculation must restore BOTH guards.
        data = [4.0, -1.0, 9.0]
        plain = prepare(C.guarded_domain_endpoint)
        bound = prepare(C.guarded_domain_endpoint; bound = (; y = data))
        for x in ([0.5, 1.0, 0.25], [-0.5, -1.0, -0.25])
            @test bound(x) == plain(x, data)
            @test gradient(bound, x) == gradient(plain, x, data)
        end
        C.calls[] = 0
        valid = prepare(C.guarded_domain_endpoint; bound = (; y = [4.0, 9.0]))
        @test C.calls[] == 2
        @test valid([0.5, -1.0]) == 1.0
        @test valid([-0.5, 1.0]) == 3.0
        @test C.calls[] == 2
    end

    # A number written in an arm is no data: the arm keeps it as a literal,
    # so its code stays specialized on it, while a computation on it and on
    # bound data is still prepared. Read from a prepared slot the number
    # would be a run-time value (a count likelihood with a written
    # precision beside a shared mean lost 3 to 8 % that way).
    @testset "a written number an arm reads stays in the arm" begin
        plain = prepare(C.written_number_arm; have = (:q, :y), want = :total)
        expected = [plain(x, y) for x in (q, -3 .* q, 2 .* q)]
        derivatives = [gradient(plain, x, y) for x in (q, -3 .* q, 2 .* q)]
        C.calls[] = 0
        bound = prepare(C.written_number_arm; have = (:q, :y), want = :total, bound = (; y))
        @test C.calls[] == length(y)
        @test any(c -> c.op.value == log.(y .+ 3.0), caches(bound.plan))
        # The taken arm's own program: it holds the number as a recipe of no
        # inputs and takes the parameter, the datum and the prepared term.
        plate = only(r for r in bound.plan.recipes if r.op isa RK._AuthoredPlateOp)
        root = only(r for r in getfield(plate.op, :kernel).plan.recipes
            if r.op isa RK._KernelSourceOp && getfield(r.op, :f) isa RK._KernelBranch)
        arm = getfield(getfield(root.op, :f), :then_spec)
        @test any(r -> isempty(r.inputs) && r.source == 3.0, arm.recipes)
        @test length(arm.have) == 3
        for (x, reference, derivative) in zip((q, -3 .* q, 2 .* q), expected, derivatives)
            @test bound(x) == reference
            @test gradient(bound, x) == derivative
        end
        @test C.calls[] == length(y)
        @test prepare(C.written_number_arm; have = (:q, :y), want = :total,
                      bound = (; y = Float64[]))(Float64[]) == 0.0
    end

    @testset "a refused node nested under two live guards keeps both" begin
        data = [4.0, -1.0, 9.0]
        plain = prepare(C.guarded_nested_domain)
        bound = prepare(C.guarded_nested_domain; bound = (; y = data))
        # Lane 2 reads the invalid datum only when its inner guard passes.
        for x in ([0.6, 0.2, 0.7], [-0.5, -1.0, -0.25])
            @test bound(x) == plain(x, data)
            @test gradient(bound, x) == gradient(plain, x, data)
        end
        @test bound([0.6, 0.2, 0.7]) ≈ 1.6 * 2.0 + 1.2 + 1.7 * 3.0
        @test_throws DomainError bound([0.6, 0.6, 0.7])
    end

    @testset "an error a live input may avoid keeps the cell" begin
        plain = prepare(C.guarded_domain; have = (:q, :y), want = :total)
        bound = prepare(C.guarded_domain; have = (:q, :y), want = :total,
                        bound = (; y = [-1.0]))
        @test isempty(caches(bound.plan))
        @test bound(Float64[]) == plain(Float64[], [-1.0]) == 0.0
        @test_throws DomainError bound([2.0])
        # Valid data is cached as usual.
        C.calls[] = 0
        valid = prepare(C.guarded_domain; have = (:q, :y), want = :total,
                        bound = (; y = [4.0, 9.0]))
        @test only(caches(valid.plan)).op.value == [2.0, 3.0]
        @test valid([1.0, 2.0]) == 8.0
        @test C.calls[] == 2
    end

    # Outside a plate a scalar recipe's live branch speculates the same way: the
    # data-only node of its arm is a bind-time constant, read where the arm is
    # taken (a count likelihood or a Beta prior beside its validity check).
    arm_parts(p) = filter(r -> r.op isa RK._BoundConstant &&
        occursin("_arm_part", String(only(r.outputs).name)), p.recipes)
    scalar_gradient(f, x, data...) =
        Enzyme.autodiff(Enzyme.Reverse, Const(f), Active, Active(x), map(Const, data)...)[1][1]

    @testset "outside a plate, a live guard's data-only arm term runs once per binding" begin
        plain = prepare(C.top_live_guard)
        xs = (0.3, -2.0, -6.0)
        for datum in (2.0, 0.0)
            expected = map(x -> plain(x, datum), xs)
            derivatives = map(x -> scalar_gradient(plain, x, datum), xs)
            C.calls[] = 0
            bound = prepare(C.top_live_guard; bound = (; y = datum))
            @test C.calls[] == 1
            @test only(arm_parts(bound.plan)).op.value == log(datum + 1.0)
            @test !occursin("counted_term", actual_code(bound))
            @test map(bound, xs) === expected
            @test map(x -> scalar_gradient(bound, x), xs) === derivatives
            @test C.calls[] == 1
        end
        # The uncached pass gives the same residual values.
        p = plan(C.top_live_guard; have = (:q, :y), want = :total)
        expected = plain(0.3, 2.0)
        C.calls[] = 0
        residual = partial_evaluation(p, (C.top_live_guard[:y],), (2.0,))
        @test C.calls[] == 1
        @test prepare(residual)(0.3) === expected
        # A live count leaves the recipe as it is.
        @test expected === 0.6 - log(3.0)
        unbound = prepare(C.top_live_guard; bound = (; q = 0.3))
        @test isempty(arm_parts(unbound.plan))
        @test unbound(2.0) === expected
    end

    # Pure nonfinite intermediates are valid constants. The guard keeps its
    # value and ordinary derivative; Enzyme dogfood's select_nonfinite_products
    # repair covers the backend's select lowering (see the plain reproducer
    # under benchmark/enzyme_guarded_bound_constant.jl).
    @testset "outside a plate, a cached nonfinite term preserves its guard" begin
        plain = prepare(C.top_nonfinite_factor)
        p = plan(C.top_nonfinite_factor; have = (:q, :y), want = :total)
        for prepared in (prepare(C.top_nonfinite_factor; bound = (; y = -1.0)),
                         prepare(partial_evaluation(p, (C.top_nonfinite_factor[:y],), (-1.0,))))
            @test only(arm_parts(prepared.plan)).op.value == -Inf
            for x in (-1.0, 0.5)
                @test prepared(x) === plain(x, -1.0)
                @test scalar_gradient(prepared, x) === scalar_gradient(plain, x, -1.0)
            end
            @test scalar_gradient(prepared, -1.0) === 0.0
        end
        finite = prepare(C.top_nonfinite_factor; bound = (; y = 1.0))
        @test only(arm_parts(finite.plan)).op.value == log(2.0)
        @test scalar_gradient(finite, -1.0) === 0.0
        @test scalar_gradient(finite, 0.5) === log(2.0)
        # So does a guarded term whose datum the guard excludes. The sign of its
        # zero gradient means nothing: Enzyme computes `0.0 * y` in arithmetic
        # marked `nsz`, with or without RK, so `-0.0` here is correct.
        plain = prepare(C.top_live_guard)
        excluded = prepare(C.top_live_guard; bound = (; y = -1.0))
        @test only(arm_parts(excluded.plan)).op.value == -Inf
        for x in (0.3, -6.0)
            @test excluded(x) === plain(x, -1.0) === -Inf
            @test scalar_gradient(excluded, x) == scalar_gradient(plain, x, -1.0) == 0
        end
    end

    @testset "outside a plate, a speculative term that throws stays in its arm" begin
        plain = prepare(C.top_live_guard_domain)
        for prepared in (prepare(C.top_live_guard_domain; bound = (; y = -1.0)),
                         prepare(partial_evaluation(
                             plan(C.top_live_guard_domain; have = (:q, :y), want = :total),
                             (C.top_live_guard_domain[:y],), (-1.0,))))
            @test isempty(arm_parts(prepared isa PreparedKernel ? prepared.plan : prepared))
            C.calls[] = 0
            @test prepared(0.5) === plain(0.5, -1.0) === 0.0
            @test C.calls[] == 0
        end
        # Another binding of the same entry still caches its valid datum, and
        # the refused one keeps its own.
        derivative = scalar_gradient(plain, 0.5, 4.0)
        C.calls[] = 0
        valid = prepare(C.top_live_guard_domain; bound = (; y = 4.0))
        @test C.calls[] == 1
        @test only(arm_parts(valid.plan)).op.value == 2.0
        @test valid(0.5) === 1.0
        @test valid(-6.0) === 0.0
        @test scalar_gradient(valid, 0.5) === derivative
        @test C.calls[] == 1
        @test isempty(arm_parts(prepare(C.top_live_guard_domain; bound = (; y = -4.0)).plan))

        # Only the throwing node returns to its arm; the other stays cached.
        plain = prepare(C.top_two_nodes)
        C.calls[] = 0
        bound = prepare(C.top_two_nodes; bound = (; y = -1.0, n = 2.0))
        @test only(arm_parts(bound.plan)).op.value == log(3.0)
        C.calls[] = 0
        @test bound(-0.5) === -0.5
        @test C.calls[] == 0
        @test_throws DomainError bound(0.5)
        @test_throws DomainError plain(0.5, -1.0, 2.0)
        both = prepare(C.top_two_nodes; bound = (; y = 4.0, n = 2.0))
        @test length(arm_parts(both.plan)) == 2
        @test both(0.5) === plain(0.5, 4.0, 2.0)
        @test scalar_gradient(both, 0.5) === scalar_gradient(plain, 0.5, 4.0, 2.0)
    end

    @testset "outside a plate, an endpoint arm's data-only prefix runs once" begin
        plain = prepare(C.top_guarded_endpoint)
        C.calls[] = 0
        bound = prepare(C.top_guarded_endpoint; bound = (; y = 2.0))
        @test C.calls[] == 1
        xs = (0.3, -0.4, -2.0)
        values = map(bound, xs)
        derivatives = map(x -> scalar_gradient(bound, x), xs)
        @test C.calls[] == 1
        @test values === map(x -> plain(x, 2.0), xs)
        @test derivatives === map(x -> scalar_gradient(plain, x, 2.0), xs)
    end

    @testset "a bound scalar beside a live array is computed once" begin
        plain = prepare(C.shared_scalar; have = (:q, :nu), want = :total)
        xs = (q, -3 .* q, [2.0], Float64[])
        for df in (3.0, 0.5, Inf)
            expected = map(x -> plain(x, df), xs)
            derivatives = map(x -> gradient(plain, x, df), xs)
            # At infinite degrees of freedom the authored cell is constant
            # in q. Check ordinary reverse as well as that independent result.
            df == Inf && @test derivatives == map(zero, xs)
            C.calls[] = 0
            bound = prepare(C.shared_scalar; have = (:q, :nu), want = :total,
                            bound = (; nu = df))
            @test C.calls[] == Int(df != Inf)
            @test !occursin("counted_term", actual_code(bound))
            # The bound plate has one array, so its loop adds in vector lanes.
            @test all(map((a, b) -> isapprox(a, b; rtol = 4eps()), map(bound, xs), expected))
            @test map(x -> gradient(bound, x), xs) == derivatives
            @test C.calls[] == Int(df != Inf)
        end
        # A normalizer that throws keeps the plate: an empty live array
        # evaluates nothing, as the original plate does.
        invalid = prepare(C.shared_scalar; have = (:q, :nu), want = :total,
                          bound = (; nu = -2.0))
        @test isempty(caches(invalid.plan))
        @test invalid(Float64[]) == plain(Float64[], -2.0) == 0.0
        @test_throws DomainError invalid([0.5])
        # A live scalar beside bound data leaves its cells as they are.
        live = prepare(C.shared_scalar; have = (:q, :nu), want = :total,
                       bound = (; q))
        @test occursin("counted_term", actual_code(live))
        @test live(3.0) == plain(q, 3.0)
    end

    @testset "uncacheable and throwing graph prefixes keep their guard" begin
        data = [4.0, -1.0, 9.0]
        for spec in (C.uncacheable_arm, C.throwing_arm)
            plain = prepare(spec)
            bound = prepare(spec; bound = (; y = data))
            C.calls[] = 0
            @test bound([-1.0, -2.0, -3.0]) == -6.0
            @test C.calls[] == 0
            @test bound([1.0, -2.0, 3.0]) == plain([1.0, -2.0, 3.0], data)
            @test C.calls[] == 4
            @test gradient(bound, [1.0, -2.0, 3.0]) ==
                  gradient(plain, [1.0, -2.0, 3.0], data)
        end
        # The selected arm still throws on an invalid square root.
        bound = prepare(C.throwing_arm; bound = (; y = data))
        @test_throws DomainError bound(ones(3))
        # A tuple arm value is cached by its fields over every lane.
        plain = prepare(C.record_arm)
        C.calls[] = 0
        bound = prepare(C.record_arm; bound = (; y = data))
        @test C.calls[] == length(data)
        @test sort([r.op.value for r in caches(bound.plan)]) == [data, data .+ 1.0]
        for x in ([-1.0, -2.0, -3.0], [1.0, -2.0, 3.0])
            expected = plain(x, data)
            C.calls[] = 0
            @test bound(x) == expected
            @test C.calls[] == 0
            @test gradient(bound, x) == gradient(plain, x, data)
        end

        # An array returned by an arm remains freshly allocated per call,
        # including when an unused live local appears before the result.
        spec = C.data_result_arm
        plain = prepare(spec)
        bound = prepare(spec; bound = (; y = data))
        x = [1.0, -2.0, 3.0]
        @test bound(x) == plain(x, data)
        @test gradient(bound, x) == gradient(plain, x, data)
        pointwise = prepare(spec; want = :pointwise, bound = (; y = data))
        first_result, next_result = pointwise(x), pointwise(x)
        @test first_result == next_result
        @test all(a !== b for (a, b) in zip(first_result, next_result))
    end
end
