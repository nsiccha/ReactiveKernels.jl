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
                @test bound(x) == reference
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
