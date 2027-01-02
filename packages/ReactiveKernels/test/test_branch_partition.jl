using ReactiveKernels
using DifferentiationInterface
using Enzyme
using Test

isdefined(@__MODULE__, :BranchPartition) ||
    include("fixtures/branch_partition.jl")

@testset "branch partitions borrow indexed views" begin
    RK = ReactiveKernels
    C = BranchPartition
    allocation(f::F, args::Vararg{Any,N}) where {F,N} =
        (f(args...); @allocated f(args...))
    lane_sum(x, lanes) = sum(ReactiveKernels._LaneGather()(x, lanes, Ref(length(x))))
    values = collect(0.5:0.5:4.0)
    packed = vcat(11.0, values, 13.0)
    matrix = hcat(fill(11.0, 8), values, fill(13.0, 8))
    for parent in (values, view(packed, 2:9), view(matrix, :, 2)),
        n in (0, 1, 31, 1024)
        groups = mod1.(3 .* (1:n), 8)
        gathered = Base.SubArray(parent, (groups,))
        lanes = reverse(collect(1:2:n))
        before = deepcopy((parent, groups, lanes))
        selected = RK._LaneGather()(gathered, lanes, Ref(n))
        @test collect(selected) == parent[groups[lanes]]
        @test (parent, groups, lanes) == before
        @test allocation(lane_sum, gathered, lanes) == 0
    end

    # Values and ordinary Reverse exercise the prepared graph, including
    # repeated indices and an inactive log of a negative value.
    values[2:2:end] .*= -1
    packed = vcat(11.0, values, 13.0)
    matrix = hcat(fill(11.0, 8), values, fill(13.0, 8))
    for (spec, input, embed) in (
            (C.gathered_guard, values, identity),
            (C.packed_gathered_guard, packed, g -> vcat(0.0, g, 0.0)),
            (C.matrix_gathered_guard, matrix, g -> hcat(zeros(8), g, zeros(8))))
        bytes = Int[]
        structures = Int[]
        for n in (31, 1024)
            groups = mod1.(3 .* (1:n), 8)
            flags = [isodd(g) for g in groups]
            saved = deepcopy((input, groups, flags))
            k = prepare(spec; have=(:values, :groups, :flags),
                bound=(; groups, flags))
            expected = sum(flags[i] ? log(values[groups[i]]) : -values[groups[i]]
                           for i in eachindex(groups))
            partial = [sum(flags[i] ? inv(values[j]) : -1.0
                           for i in eachindex(groups) if groups[i] == j; init=0.0)
                       for j in eachindex(values)]
            @test k(input) ≈ expected
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), input; active=:values)
            value, gradient = RK.ad_value_and_gradient(ad, input)
            @test value ≈ expected
            @test gradient ≈ embed(partial)
            @test (input, groups, flags) == saved
            push!(bytes, allocation(k, input))
            push!(structures, length(recipe_inventory(k)))
        end
        # Small constant bookkeeping may differ across Julia versions; no
        # lane-count-sized index composition is needed in either program.
        @test bytes[2] <= bytes[1] + 128
        @test structures[2] == structures[1]
    end
end

@testset "pointwise arithmetic reads bound choices in lane order" begin
    C = BranchPartition
    RK = ReactiveKernels
    cache = PreparationCache()
    ys = ([2.0, -3.0, 0.0, 4.0], [-2.0, 1.5, 3.0, -4.0],
          repeat([2.0, -0.5], 512), [1.5], [-2.0, -4.0], Float64[])
    for mode in (:taken, :all)
        kernels = RK._with_branch_arms(mode) do
            [prepare!(cache, C.arithmetic; want = :cells, bound = (; y)) for y in ys]
        end
        mode === :all && @test allequal(typeof.(kernels))
        @test kernels[1].ast === kernels[2].ast
        for (k, y) in zip(kernels, ys)
            x = collect(1.0:(length(y) == 1 ? 3 : length(y)))
            original = copy(x)
            expected = broadcast((a, b) -> b > 0 ? a * b : 2a + 1, x, y)
            @test k(x) == expected
            @test count(r -> r.op isa RK._AuthoredPlateOp, k.plan.recipes) == 1
            @test !any(r -> r.op isa Union{RK._LaneAssemble,RK._LaneGather}, k.plan.recipes)
            @test x == original
        end
        for (k, y) in zip(kernels[1:2], ys[1:2])
            plate = only(r for r in k.plan.recipes if r.op isa RK._AuthoredPlateOp)
            branch = only(plate_body(plate).recipes).op.f
            @test branch.condition === identity
            @test_throws DimensionMismatch k(ones(3))
            x, seed = [0.2, -0.4, 0.7, 0.5], [1.0, -2.0, 0.0, 0.5]
            ad = prepare_ad_pullback(k, AutoEnzyme(; mode = Enzyme.Reverse), seed, x; active = :x)
            value, dx = RK.ad_value_and_pullback!(ad, similar(x), seed, x)
            @test value == k(x)
            @test dx == seed .* [yi > 0 ? yi : 2.0 for yi in y]
        end
    end

    y = first(ys)
    x = [0.5, 2.0, -3.0, 1.5]
    flags = prepare(C.flagged; bound = (; flag = Vector{Bool}(y .> 0)))
    @test flags(x) == [0.25, -2.0, 3.0, 2.25]
    @test !any(r -> r.op isa RK._LaneAssemble, flags.plan.recipes)
    summed = prepare(C.arithmetic; want = :total, bound = (; y))
    @test count(r -> r.op isa RK._AuthoredPlateOp, summed.plan.recipes) == 2
    @test summed(x) == sum(b > 0 ? a * b : 2a + 1 for (a, b) in zip(x, y))
    C.arm_calls[] = 0
    fixed = prepare(C.fixed_arm; bound = (; y))
    @test any(r -> r.op isa RK._LaneAssemble, fixed.plan.recipes)
    @test C.arm_calls[] == 2
    @test fixed(x) == [b > 0 ? a * log(b) : 2a + 1 for (a, b) in zip(x, y)]
    @test C.arm_calls[] == 2
end

# These sums and costly arms keep a branch-free plate per taken arm.
@testset "data-bound branch partitioning of authored plates" begin
    C = BranchPartition
    RK = ReactiveKernels
    plates(p) = filter(r -> r.op isa RK._AuthoredPlateOp, p.recipes)
    has_branch(p) = any(r -> r.op isa RK._KernelSourceOp &&
                             r.op.f isa RK._KernelBranch, p.recipes)

    x = [0.5, 1.5, 2.0, 0.25, 3.0, 1.25, 0.75]
    y = [1.0, -2.0, 0.5, -1.0, 2.0, -0.5, 1.5]
    reference_guarded(x, y) = sum(yi > 0 ? log(xi * yi) : xi - 1.0
                                  for (xi, yi) in zip(x, y))

    @testset "two arms, each over its own lanes" begin
        C.arm_calls[] = 0
        plain = prepare(C.guarded; have = (:x, :y), want = :total)
        @test plain(x, y) ≈ reference_guarded(x, y)
        @test C.arm_calls[] == count(>(0), y) # lazy per lane when unbound
        bound = prepare(C.guarded; have = (:x, :y), want = :total, bound = (; y))
        @test length(plates(bound.plan)) == 2
        @test !any(r -> has_branch(plate_body(r)), plates(bound.plan))
        C.arm_calls[] = 0
        @test bound(x) ≈ reference_guarded(x, y)
        @test C.arm_calls[] == count(>(0), y)
        # A one-sided condition selects its arm statically: one plate, no branch.
        ypos = abs.(y) .+ 0.5
        one = prepare(C.guarded; have = (:x, :y), want = :total, bound = (; y = ypos))
        @test length(plates(one.plan)) == 1
        @test !has_branch(plate_body(only(plates(one.plan))))
        @test one(x) ≈ reference_guarded(x, ypos)
    end

    @testset "a taken arm's shared work runs once per call" begin
        ref(x, y, s) = sum(yi > 0 ? xi * log(s) : xi - 1.0 for (xi, yi) in zip(x, y))
        have = (:x, :y, :s)
        bound = prepare(C.guarded_counted_shared; have, want = :total, bound = (; y))
        @test length(plates(bound.plan)) == 2
        C.arm_calls[] = 0
        @test bound(x, 2.5) ≈ ref(x, y, 2.5)
        @test C.arm_calls[] == 1
        ypos = abs.(y) .+ 0.5
        one = prepare(C.guarded_counted_shared; have, want = :total, bound = (; y = ypos))
        @test length(plates(one.plan)) == 1
        C.arm_calls[] = 0
        @test one(x, 2.5) ≈ ref(x, ypos, 2.5)
        @test C.arm_calls[] == 1
        # No lane takes the arm: its shared work is not evaluated.
        yneg = -abs.(y)
        none = prepare(C.guarded_counted_shared; have, want = :total, bound = (; y = yneg))
        C.arm_calls[] = 0
        @test none(x, -1.0) ≈ ref(x, yneg, 1.0)
        @test C.arm_calls[] == 0
        # Native Reverse through the hoisted value of the active shared number.
        for (prepared, ys) in ((bound, y), (one, ypos))
            pb = prepare_ad(prepared, AutoEnzyme(; mode = Enzyme.Reverse), x, 2.5;
                            active = :s)
            value, grad = RK.ad_value_and_gradient(pb, x, 2.5)
            @test value ≈ ref(x, ys, 2.5)
            @test grad ≈ sum(xi for (xi, yi) in zip(x, ys) if yi > 0) / 2.5
        end
    end

    @testset "a composed child's sum splits into per-arm sums" begin
        bound = prepare(C.guarded_caller; have = (:x, :y), bound = (; y))
        @test length(plates(bound.plan)) == 2
        @test !any(r -> r.op isa RK._LaneAssemble, bound.plan.recipes)
        @test !occursin("similar", string(code_expr(bound)))
        @test bound(x) ≈ 3 * reference_guarded(x, y)
    end

    @testset "pointwise output is reassembled in lane order" begin
        bound = prepare(C.guarded; have = (:x, :y), want = :pointwise, bound = (; y))
        @test length(plates(bound.plan)) == 2
        @test bound(x) ≈ [yi > 0 ? log(xi * yi) : xi - 1.0 for (xi, yi) in zip(x, y)]
    end

    @testset "nested arms and in-bounds gathers" begin
        cuts = [-1.0, 0.0, 1.5]
        level = [1, 2, 4, 3, 1, 4, 2, 3]
        eta = [0.3, -0.2, 0.9, 0.1, -0.4, 0.6, 0.2, -0.7]
        w = [1.0, 0.5, 2.0, 1.5, 1.0, 0.25, 1.0, 2.0]
        K = length(cuts) + 1
        ref(eta, level, cuts, w) = sum(wi * (l == 1 ? cuts[1] - e :
            (l == K ? e - cuts[end] : cuts[l] * e - cuts[l - 1]))
            for (l, e, wi) in zip(level, eta, w))
        have = (:eta, :level, :cuts, :w, :nlev)
        plain = prepare(C.leveled; have, want = :total)
        @test plain(eta, level, cuts, w, K) ≈ ref(eta, level, cuts, w)
        bound = prepare(C.leveled; have, want = :total,
                        bound = (; level, w, nlev = K))
        @test length(plates(bound.plan)) == 3
        @test !any(r -> has_branch(plate_body(r)), plates(bound.plan))
        @test bound(eta, cuts) ≈ ref(eta, level, cuts, w)
        # The same program for any threshold count: arms depend on the cell,
        # never on the number of levels.
        cuts6 = [-2.0, -1.0, 0.0, 0.5, 1.5, 3.0]
        level6 = [1, 7, 3, 5, 2, 7, 4, 6]
        K6 = length(cuts6) + 1
        bound6 = prepare(C.leveled; have, want = :total,
                         bound = (; level = level6, w, nlev = K6))
        @test length(plates(bound6.plan)) == 3
        @test bound6(eta, cuts6) ≈ sum(wi * (l == 1 ? cuts6[1] - e :
            (l == K6 ? e - cuts6[end] : cuts6[l] * e - cuts6[l - 1]))
            for (l, e, wi) in zip(level6, eta, w))
        # Reverse through the partitioned plates: the analytic score.
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        live_eta = prepare(C.leveled; have, want = :total,
                           bound = (; level, w, nlev = K, cuts))
        @test length(plates(live_eta.plan)) == 3
        pb = prepare_ad(live_eta, backend, eta; active = :eta)
        value, grad = ReactiveKernels.ad_value_and_gradient!(pb, similar(eta), eta)
        @test value ≈ ref(eta, level, cuts, w)
        @test grad ≈ [wi * (l == 1 ? -1.0 : l == K ? 1.0 : cuts[l])
                      for (l, wi) in zip(level, w)]
    end

    @testset "reverse through a reassembled plate gathered by a second split plate" begin
        mu = [0.3, -0.1, 0.2, 0.05, 0.7]
        xc = [0.2, -1.0, 0.5, 1.5, -0.3]
        yc = [0.1, 0.0, 0.4, -0.2, 0.0]
        obs = [true, false, true, true, false]
        ref(mu) = sum(o ? -0.5 * (yi - (m + sqrt(xi)))^2 : 0.0
                      for (m, xi, yi, o) in zip(mu, xc, yc, obs))
        bound = prepare(C.chained_arms; bound = (; x = xc, y = yc, obs))
        @test length(plates(bound.plan)) == 4
        @test any(op -> op isa RK._LaneAssemble, bound.callables)
        @test bound(mu) ≈ ref(mu)
        pb = prepare_ad(bound, AutoEnzyme(; mode = Enzyme.Reverse), mu; active = :mu)
        value, grad = RK.ad_value_and_gradient!(pb, similar(mu), mu)
        @test value ≈ ref(mu)
        @test grad ≈ [o ? yi - (m + sqrt(xi)) : 0.0
                      for (m, xi, yi, o) in zip(mu, xc, yc, obs)]
    end

    @testset "reverse through a reassembled constant arm beside captured live values" begin
        # Base's vcat of the constant arm's vector beside the live arm's fails
        # native Reverse (EnzymeRuntimeActivityError, Enzyme 0.13.216); the
        # reassembly concatenates as the native kernel body does.
        xc = [0.2, -1.0, 0.5]
        yc = [0.1, 0.0, 0.4]
        obs = [true, false, true]
        ref(u) = sum(o ? -0.5 * (yi - (u[1] + u[2] * sqrt(xi)))^2 : 0.0
                     for (xi, yi, o) in zip(xc, yc, obs))
        bound = prepare(C.guarded_location;
                        bound = (; x = xc, y = yc, idx = collect(1:3), obs))
        @test any(op -> op isa RK._LaneAssemble, bound.callables)
        u = [0.2, -0.3]
        @test bound(u) ≈ ref(u)
        pb = prepare_ad(bound, AutoEnzyme(; mode = Enzyme.Reverse), u; active = :u)
        value, grad = RK.ad_value_and_gradient!(pb, similar(u), u)
        @test value ≈ ref(u)
        @test grad ≈ [sum(o ? (yi - (u[1] + u[2] * sqrt(xi))) * d : 0.0
                          for (xi, yi, o, d) in zip(xc, yc, obs,
                              j == 1 ? ones(3) : sqrt.(abs.(xc))))
                      for j in 1:2]
    end

    @testset "reverse with an inactive live lane vector and an active scalar" begin
        # Each arm reads live `x` through `_LaneGather`'s view. A local typed
        # as the authored `Vector{Float64}` converted that view into a copy
        # through `Base.unalias`, which native Reverse rejected for inactive
        # `x` (EnzymeRuntimeActivityError, Enzyme 0.13.216; snag
        # `native-enzyme-re-fdecb734`).
        s = 2.5
        ref(x, s) = sum(yi > 0 ? xi * log(s) : xi - 1.0 for (xi, yi) in zip(x, y))
        bound = prepare(C.guarded_shared; have = (:x, :y, :s), want = :total,
                        bound = (; y))
        @test length(plates(bound.plan)) == 2
        @test count(op -> op isa RK._LaneGather, bound.callables) == 4
        @test bound(x, s) ≈ ref(x, s)
        # No arm copies its lanes of `x`: the evaluation allocates the same
        # at twenty times the lane count.
        allocated(f, args...) = (f(args...); @allocated f(args...))
        xl, yl = repeat(x, 20), repeat(y, 20)
        large = prepare(C.guarded_shared; have = (:x, :y, :s), want = :total,
                        bound = (; y = yl))
        @test large(xl, s) ≈ sum(yi > 0 ? xi * log(s) : xi - 1.0
                                 for (xi, yi) in zip(xl, yl))
        @test allocated(bound, x, s) == allocated(large, xl, s)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        ps = prepare_ad(bound, backend, x, s; active = :s)
        value, grad = RK.ad_value_and_gradient(ps, x, s)
        @test value ≈ ref(x, s)
        @test grad ≈ sum(x[y .> 0]) / s
        px = prepare_ad(bound, backend, x, s; active = :x)
        value, grad = RK.ad_value_and_gradient!(px, similar(x), x, s)
        @test value ≈ ref(x, s)
        @test grad ≈ [yi > 0 ? log(s) : 1.0 for yi in y]
    end

    @testset "a written cutoff in a bound lane condition" begin
        cache = PreparationCache()
        masks = ([1, 2], [2, 1, 0, 1], [4, 3], [4, 2, 1, 3], Int[])
        kernels = [prepare!(cache, C.written_cutoff; have = (:x, :y), want = :total,
                            bound = (; y = mask)) for mask in masks]
        for (k, mask) in zip(kernels, masks)
            data = [i <= 2 ? 2.0 : -3.0 for i in mask]
            valid = [i <= 2 ? log(z) + 2 : -z for (z, i) in zip(data, mask)]
            @test k(data) ≈ sum(valid; init = 0.0)
            if !isempty(mask) && allequal(mask .<= 2)
                @test !has_branch(plate_body(only(plates(k.plan))))
            end
        end
        @test kernels[1].f === kernels[2].f
        for (k, data, expected) in ((kernels[2], [1.0, 2.0, 4.0, 5.0], [1.0, 0.5, 0.25, 0.2]),
                                   (kernels[4], [-3.0, 2.0, 4.0, -5.0], [-1.0, 0.5, 0.25, -1.0]))
            ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), data; active = :x)
            value, g = RK.ad_value_and_gradient!(ad, similar(data), data)
            @test value ≈ k(data)
            @test g ≈ expected
        end
        @test_throws DomainError kernels[2]([1.0, -2.0, 4.0, 5.0])
        typed = prepare(C.typed_cutoff; bound = (; y = [1, 2]))
        @test typed([1.0, 2.0]) == 3.0
        shared = [prepare(C.shared_cutoff; bound = (; y = [1.0, 3.0, 5.0], chosen),
                          branch_arms = :all) for chosen in (true, false)]
        @test typeof(shared[1]) === typeof(shared[2])
        @test [k([1.0, 2.0, 3.0]) for k in shared] == [15.0, 6.0]
        all_arms = [prepare(C.written_cutoff; have = (:x, :y), want = :pointwise,
                            bound = (; y = mask), branch_arms = :all) for mask in masks]
        @test allequal(typeof.(all_arms))
        for (k, mask) in zip(all_arms, masks)
            data = [i <= 2 ? 2.0 : -3.0 for i in mask]
            @test k(data) ≈ [i <= 2 ? log(z) + 2 : -z for (z, i) in zip(data, mask)]
        end
    end

    @testset "bound lanes preserve observations and the first exception" begin
        for mode in (:taken, :all)
            C.cutoff_calls[] = 0
            C.cutoff_flip[] = false
            k = prepare(C.observed_cutoff; bound = (; y = [1, 2]), branch_arms = mode)
            @test C.cutoff_calls[] == 0
            @test k([1.0, 3.0]) == [1.0, 3.0]
            C.cutoff_flip[] = true
            @test k([1.0, 3.0]) == [-1.0, -3.0]
            @test C.cutoff_calls[] == 4
            # A later predicate or a later then-arm must not throw before
            # the first row. The exceptional argument identifies that row.
            for (spec, y) in ((C.throwing_cutoff, [1, -3]), (C.two_domains, [3, 1]))
                checked = prepare(spec; bound = (; y), branch_arms = mode)
                err = try
                    checked([-1.0, -2.0])
                catch e
                    e
                end
                @test err isa DomainError && err.val == -1.0
            end
        end
    end

    @testset "a bound-only cell condition partitions after caching" begin
        yv = [2.0, 0.5, 1.0, 3.0, 0.1]
        xv = [1.5, 2.5, 3.5, 0.5, 1.0]
        ref = sum(yi >= 1.0 ? log(xi) * yi : 2xi for (xi, yi) in zip(xv, yv))
        bound = prepare(C.derived_condition; have = (:x, :y), want = :total,
                        bound = (; y = yv))
        @test length(plates(bound.plan)) == 2
        C.arm_calls[] = 0
        @test bound(xv) ≈ ref
        @test C.arm_calls[] == count(>=(1.0), yv)
    end

    @testset "a constant arm contributes once per lane" begin
        ref(x, y) = sum(yi > 0 ? xi * yi : 1.0 for (xi, yi) in zip(x, y))
        bound = prepare(C.constant_fallback; have = (:x, :y), want = :total,
                        bound = (; y))
        @test length(plates(bound.plan)) == 2
        @test bound(x) ≈ ref(x, y)
        pointwise = prepare(C.constant_fallback; have = (:x, :y),
                            want = :pointwise, bound = (; y))
        @test pointwise(x) ≈ [yi > 0 ? xi * yi : 1.0 for (xi, yi) in zip(x, y)]
        # All lanes take the constant arm: selected statically, still per lane.
        yneg = -abs.(y)
        allconst = prepare(C.constant_fallback; have = (:x, :y), want = :total,
                           bound = (; y = yneg))
        @test length(plates(allconst.plan)) == 1
        @test allconst(x) ≈ length(x)
    end

    @testset "a live condition stays a lazy branch" begin
        bound = prepare(C.live_condition; have = (:x, :s), want = :total,
                        bound = (; s = 1.0))
        # `s` is bound but broadcast: the condition still reads live `x`.
        @test length(plates(bound.plan)) == 1
        @test has_branch(plate_body(only(plates(bound.plan))))
        @test bound(x) ≈ sum(abs(xi - 1.0) for xi in x)
    end

    @testset "partitioned code display keeps the executed slots" begin
        for want in (:total, :pointwise)
            bound = prepare(C.guarded; have = (:x, :y), want, bound = (; y))
            code = code_expr(bound)
            @test code === bound.ast
            @test occursin("__callables__", string(code))
            @test !occursin("yi > 0", string(code))
            for recipe in plates(bound.plan)
                inner = recipe.op.kernel
                inner_code = code_expr(inner)
                @test inner_code === inner.ast
                @test !occursin("yi > 0", string(inner_code))
            end
            expected = want === :total ? reference_guarded(x, y) :
                [yi > 0 ? log(xi * yi) : xi - 1.0 for (xi, yi) in zip(x, y)]
            @test bound(x) ≈ expected
        end
    end
end

# With `branch_arms = :all`, one program serves every binding of a data-bound
# branch, whichever arms its lanes take, an empty domain included: an arm no
# lane takes is a plate over no lanes (RK 0.1.119). A prepared type that followed the outcomes made another binding of the
# same program compile again (snag `sampler-type-dif-ea945700`: censored soil
# rows that were all detected, or all censored, recompiled a downstream application’s sampler).
@testset "one prepared type whichever arms the lanes take" begin
    prepare = (args...; kwargs...) -> ReactiveKernels.prepare(args...; branch_arms = :all, kwargs...)
    C = BranchPartition
    RK = ReactiveKernels
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    plates(p) = filter(r -> r.op isa RK._AuthoredPlateOp, p.recipes)
    has_branch(p) = any(r -> r.op isa RK._KernelSourceOp &&
                             r.op.f isa RK._KernelBranch, p.recipes)
    x = [0.5, 1.5, 2.0, 0.25, 3.0]
    lanes = (; mixed = [1.0, -2.0, 0.5, -1.0, 2.0], then = [1.0, 2.0, 0.5, 1.0, 2.0],
             other = -[1.0, 2.0, 0.5, 1.0, 2.0])
    cell(xi, yi) = yi > 0 ? log(xi * yi) : xi - 1.0
    for want in (:total, :pointwise)
        prepared = Dict(name => prepare(C.guarded; have = (:x, :y), want,
                                        bound = (; y))
                        for (name, y) in pairs(lanes))
        empty = prepare(C.guarded; have = (:x, :y), want, bound = (; y = Float64[]))
        @test allequal(typeof.([values(prepared)..., empty]))
        for (name, y) in pairs(lanes)
            k = prepared[name]
            @test length(plates(k.plan)) == 2
            @test !any(r -> has_branch(plate_body(r)), plates(k.plan))
            # Only the taken arm is evaluated, on its own lanes.
            C.arm_calls[] = 0
            @test k(x) ≈ (want === :total ? sum(cell.(x, y)) : cell.(x, y))
            @test C.arm_calls[] == count(>(0), y)
        end
        @test empty(Float64[]) == (want === :total ? 0.0 : Float64[])
        want === :total || continue
        ads = Dict(name => prepare_ad(k, backend, x; active = :x)
                   for (name, k) in prepared)
        @test allequal(typeof.(collect(values(ads))))
        for (name, y) in pairs(lanes)
            value, gradient = RK.ad_value_and_gradient!(ads[name], similar(x), x)
            @test value ≈ sum(cell.(x, y))
            @test gradient ≈ [yi > 0 ? inv(xi) : 1.0 for (xi, yi) in zip(x, y)]
        end
        ad = prepare_ad(empty, backend, Float64[]; active = :x)
        @test RK.ad_value_and_gradient!(ad, Float64[], Float64[]) == (0.0, Float64[])
    end

    # Nested arms: every arm of every level is a plate, also where no lane
    # reaches it, and a nested condition is still evaluated on its lanes only
    # (the interior arm reads `cuts[l - 1]`, out of bounds on first-level lanes).
    eta = [0.3, -0.2, 0.9, 0.1, -0.4, 0.6, 0.2, -0.7]
    w = [1.0, 0.5, 2.0, 1.5, 1.0, 0.25, 1.0, 2.0]
    cuts = [-1.0, 0.0, 1.5]
    K = length(cuts) + 1
    leveled(level) = sum(wi * (l == 1 ? cuts[1] - e :
        (l == K ? e - cuts[end] : cuts[l] * e - cuts[l - 1]))
        for (l, e, wi) in zip(level, eta, w); init = 0.0)
    levels = ([1, 2, 4, 3, 1, 4, 2, 3], [1, 4, 4, 1, 1, 4, 1, 4], fill(1, 8),
              [2, 3, 2, 3, 2, 3, 2, 3], fill(4, 8))
    have = (:eta, :level, :cuts, :w, :nlev)
    nested = [prepare(C.leveled; have, want = :total,
                      bound = (; level, w, nlev = K, cuts)) for level in levels]
    @test allequal(typeof.(nested))
    for (k, level) in zip(nested, levels)
        @test length(plates(k.plan)) == 3
        @test k(eta) ≈ leveled(level)
        value, gradient = RK.ad_value_and_gradient!(
            prepare_ad(k, backend, eta; active = :eta), similar(eta), eta)
        @test value ≈ leveled(level)
        @test gradient ≈ [wi * (l == 1 ? -1.0 : l == K ? 1.0 : cuts[l])
                          for (l, wi) in zip(level, w)]
    end
    empty_levels = prepare(C.leveled; have, want = :total,
                           bound = (; level = Int[], w = Float64[], nlev = K, cuts))
    @test typeof(empty_levels) == typeof(first(nested))
    @test empty_levels(Float64[]) == 0.0

    # A reassembled pointwise vector gathered by a second split plate, with
    # every lane observed and with none.
    mu = [0.3, -0.1, 0.2, 0.05, 0.7]
    xc = [0.2, -1.0, 0.5, 1.5, -0.3]
    yc = [0.1, 0.0, 0.4, -0.2, 0.0]
    chained(xs, obs) = sum(o ? -0.5 * (yi - (m + sqrt(xi)))^2 : 0.0
                           for (m, xi, yi, o) in zip(mu, xs, yc, obs))
    # `sqrt` throws on the negative `x` of the unobserved lanes.
    cases = ((xc, [true, false, true, true, false]), (abs.(xc), fill(true, 5)),
             (xc, fill(false, 5)))
    chains = [prepare(C.chained_arms; bound = (; x = xs, y = yc, obs))
              for (xs, obs) in cases]
    @test allequal(typeof.(chains))
    for (k, (xs, obs)) in zip(chains, cases)
        @test k(mu) ≈ chained(xs, obs)
        value, gradient = RK.ad_value_and_gradient!(
            prepare_ad(k, backend, mu; active = :mu), similar(mu), mu)
        @test value ≈ chained(xs, obs)
        @test gradient ≈ [o ? yi - (m + sqrt(xi)) : 0.0
                          for (m, xi, yi, o) in zip(mu, xs, yc, obs)]
    end
    # One bound row is the same program too, although a live argument may then
    # have any number of cells: all of them read that row and take its arm, and
    # none evaluates the other (snag `one-row-all-arms-01d1cf17`).
    @testset "one bound row" begin
        for want in (:total, :pointwise)
            several = prepare(C.guarded; have = (:x, :y), want, bound = (; y = [1.0, -2.0]))
            for y in ([2.0], [-2.0])
                k = prepare(C.guarded; have = (:x, :y), want, bound = (; y))
                @test typeof(k) == typeof(several)
                for live in (Float64[], [0.5], [0.5, 1.5, 2.0])
                    C.arm_calls[] = 0
                    expected = cell.(live, y)
                    @test k(live) ≈ (want === :total ? sum(expected; init = 0.0) : expected)
                    @test C.arm_calls[] == (only(y) > 0 ? length(live) : 0)
                end
            end
        end
        several = prepare_ad(prepare(C.guarded; have = (:x, :y), want = :total,
                                     bound = (; y = lanes.mixed)), backend, x; active = :x)
        for y in ([2.0], [-2.0])
            k = prepare(C.guarded; have = (:x, :y), want = :total, bound = (; y))
            for live in ([0.5], [0.5, 1.5, 2.0])
                ad = prepare_ad(k, backend, live; active = :x)
                @test typeof(ad) == typeof(several)
                value, gradient = RK.ad_value_and_gradient!(ad, similar(live), live)
                @test value ≈ sum(cell.(live, y))
                @test gradient ≈ (only(y) > 0 ? inv.(live) : ones(length(live)))
            end
        end

        # Nested arms, the level bound with one row.
        for level in 1:K
            k = prepare(C.leveled; have, want = :total,
                        bound = (; level = [level], w = [2.0], nlev = K, cuts))
            @test typeof(k) == typeof(first(nested))
            for live in (Float64[], [0.3], [0.3, -0.2, 0.9])
                repeated = fill(level, length(live))
                @test k(live) ≈ sum(2.0 * (l == 1 ? cuts[1] - e :
                    (l == K ? e - cuts[end] : cuts[l] * e - cuts[l - 1]))
                    for (l, e) in zip(repeated, live); init = 0.0)
            end
        end

        # A split plate that gathers another's reassembled vector.
        for (xs, obs) in (([0.2], [true]), ([-1.0], [false]))
            k = prepare(C.chained_arms; bound = (; x = xs, y = [0.1], obs))
            @test typeof(k) == typeof(first(chains))
            reference(m) = only(obs) ? -0.5 * (0.1 - (m + sqrt(only(xs))))^2 : 0.0
            for live in ([0.3], [0.3, -0.1, 0.2])
                @test k(live) ≈ sum(reference, live)
            end
        end

        # A live predictor without a declared type.
        predictors = [prepare(C.guarded_predictor; have = (:a, :b, :c, :y), want = :total,
                              bound = (; c = fill(0.5, length(y)), y))
                      for y in (Float64[], [2.0], [-2.0], [1.0, -2.0], [1.0, 2.0, 0.5])]
        @test allequal(typeof.(predictors))
        @test predictors[2](0.5, 0.7) ≈ log(0.85 * 2.0)
        @test predictors[3](0.5, 0.7) ≈ 0.85 - 1.0

        # A live argument of unknown rank keeps its shape.
        shapes = (0.5, fill(0.5), fill(0.5, 1, 1), [0.5 0.7 0.9], [0.5 0.7; 1.1 1.3],
                  zeros(0, 3), fill(0.5, 2, 3, 2), [0.5, 0.7]', 0.5:0.25:1.0,
                  (0.5, 0.7), Ref(0.5))
        for y in ([2.0], [-2.0]), want in (:total, :pointwise)
            k = prepare(C.guarded_any; have = (:x, :y), want, bound = (; y))
            for live in shapes
                expected = cell.(live, y)
                got = k(live)
                if want === :total
                    @test got ≈ sum(expected; init = 0.0)
                else
                    @test size(got) == size(expected)
                    @test got ≈ expected
                end
            end
        end

        # An empty live vector visits no cell, so a condition that throws on
        # the one bound row throws only where a cell evaluates it.
        k = prepare(C.throwing_lane_condition; have = (:x, :y), want = :total,
                    bound = (; y = [-1.0]))
        @test k(Float64[]) == 0.0
        @test_throws DomainError k([1.0])
    end

    # By default a binding whose lanes all take one arm prepares its own
    # program, as before 0.1.119; a value other than `:taken` or `:all` is
    # refused.
    let x = [0.5, 1.5, 2.0], y = [1.0, -2.0, 0.5]
        own = ReactiveKernels.prepare(C.guarded; have = (:x, :y), want = :total,
                                      bound = (; y = abs.(y)))
        mixed = ReactiveKernels.prepare(C.guarded; have = (:x, :y), want = :total,
                                        bound = (; y))
        @test typeof(own) != typeof(mixed)
        @test_throws ArgumentError ReactiveKernels.prepare(C.guarded; have = (:x, :y),
            want = :total, bound = (; y), branch_arms = :some)
    end
    # By default too, a condition no lane varies is decided as for a domain
    # with lanes, so a plate over no rows prepares the plate over rows (snag
    # `empty-plate-samp-ef647a0d`). Its arm's work over the bound scale is not
    # evaluated, an invalid scale included, and a condition that throws keeps
    # the plate, which visits no cell.
    let have = (:y, :m, :s), want = :total
        full = ReactiveKernels.prepare(C.guarded_scale; have, want,
                                       bound = (; y = [0.5, 1.5], s = 1.5))
        C.arm_calls[] = 0
        none = ReactiveKernels.prepare(C.guarded_scale; have, want,
                                       bound = (; y = Float64[], s = 1.5))
        @test typeof(none) == typeof(full)
        @test none(0.3) == 0.0
        invalid = ReactiveKernels.prepare(C.guarded_scale; have, want,
                                          bound = (; y = Float64[], s = -1.0))
        @test invalid(0.3) == 0.0
        @test C.arm_calls[] == 0
        thrown = ReactiveKernels.prepare(C.throwing_condition; have, want,
                                         bound = (; y = Float64[], s = -1.0))
        @test thrown(0.3) == 0.0
    end
end

# Binding computes the bound-only nodes in the arms of a live branch once, for
# every lane. One that fails on a lane its bound conditions exclude is not read
# there, so it is cached all the same and the prepared type does not follow
# which lanes are bound (snag `refused-lookup-t-72c039eb`).
@testset "one prepared type where a bound condition excludes a failing lane" begin
    C = BranchPartition
    RK = ReactiveKernels
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    cuts = [0.5, 1.5, 3.0]
    x3 = [0.4, -0.2, 0.7]
    # Each law as its slope in `x`; every law is linear in it.
    slopes = (
        (C.excluded_lookup, (x, y) -> x > 0 ? (y < 1 ? 0.0 : cuts[y]) : 1.0),
        (C.conjunct_lookup, (x, y) -> x > 0 && y >= 1 ? cuts[y] : 1.0),
        (C.composed_lookup, (x, y) -> x > 0 && y >= 1 ? log(cuts[y + 1] - cuts[y]) : 1.0))
    codes = (Int[], [1, 2], [2, 2, 1], [0, 1], [0, 0], [1, 0, 2], [0, 0, 0])
    for (spec, slope) in slopes, branch_arms in (:taken, :all)
        ks = [prepare(spec; bound = (; y, cuts), branch_arms) for y in codes]
        @test allequal(typeof.(ks))
        # Rebinding through a cache, from a failing binding and to one.
        cache = PreparationCache()
        rebound = RK._with_branch_arms(branch_arms) do
            [prepare!(cache, spec; bound = (; y, cuts)) for y in reverse(codes)]
        end
        @test allequal(typeof.(rebound))
        for (k, r, y) in zip(ks, reverse(rebound), codes)
            for x in (x3[eachindex(y)], -x3[eachindex(y)])
                expected = slope.(x, y)
                @test k(x) ≈ sum(expected .* x; init = 0.0)
                @test r(x) ≈ sum(expected .* x; init = 0.0)
                isempty(y) && continue
                value, gradient = RK.ad_value_and_gradient!(
                    prepare_ad(k, backend, x; active = :x), similar(x), x)
                @test value ≈ sum(expected .* x)
                @test gradient ≈ expected
            end
        end
    end

    # A lookup every lane shares is computed where any lane can read it.
    shared = [prepare(C.shared_lookup; bound = (; y, n, cuts))
              for (y, n) in (([1, 1, 0], 2), ([0, 0, 0], 0), ([0, 0, 0], 9))]
    @test allequal(typeof.(shared))
    @test shared[1](abs.(x3)) ≈ cuts[2] * (0.4 + 0.2)
    @test shared[2](abs.(x3)) == shared[3](abs.(x3)) == 0.0
    # One lane that can read it is enough for the error to stay in the arm.
    invalid = prepare(C.shared_lookup; bound = (; y = [0, 1, 0], n = 9, cuts))
    @test invalid([0.4, -0.2, 0.7]) ≈ -0.2
    @test_throws BoundsError invalid(abs.(x3))

    # Where only live conditions guard the lookup, it stays in its arm and
    # throws exactly when a lane takes it.
    for spec in (C.live_lookup, C.named_lookup)
        k = prepare(spec; bound = (; y = [1, 0], cuts), branch_arms = :all)
        @test k([0.4, -0.2]) ≈ cuts[1] * 0.4 - 0.2
        spec === C.named_lookup ? (@test k([0.4, 0.2]) ≈ cuts[1] * 0.4 + 0.2) :
            (@test_throws BoundsError k([0.4, 0.2]))
    end

    # Outside a plate, and through a cache.
    cache = PreparationCache()
    for prep in ((n -> prepare(C.scalar_lookup; bound = (; n, cuts))),
                 (n -> prepare!(cache, C.scalar_lookup; bound = (; n, cuts))))
        ks = prep.((1, 0, 3))
        @test allequal(typeof.(ks))
        @test [k(0.4) for k in ks] ≈ [cuts[1] * 0.4, 0.0, cuts[3] * 0.4]
        @test [k(-0.4) for k in ks] == fill(-0.4, 3)
        beyond = prep(9)
        @test beyond(-0.4) == -0.4
        @test_throws BoundsError beyond(0.4)
    end

    # In a nested plate, a lane that throws and one whose value is not finite.
    pair = [[0.5, 1.5], [2.0, 3.0]]
    groups = ([[1, 2], [2]], [[0, 2], [1]], [[1], [0, 2, 1]])
    ks = [prepare(C.nested_lookup; bound = (; ys, cuts = pair), branch_arms = :all,
                  type_stability = :error) for ys in groups]
    @test allequal(typeof.(ks))
    logs = ([[1.0, 2.0], [3.0]], [[0.0, 2.0], [1.0]], [[0.0], [2.0, 0.0]])
    ls = [prepare(C.nested_logs; bound = (; ys), branch_arms = :all) for ys in logs]
    @test allequal(typeof.(ls))
    rate(x, y, c) = x > 0 && y >= 1 ? c[y] : 1.0
    lograte(x, y) = x > 0 && y != 0 ? log(y) : 1.0
    for x in (0.4, -0.4), i in 1:3
        for (k, expected) in (
                (ks[i], sum(sum(rate(x, y, c) for y in ys) for (ys, c) in zip(groups[i], pair))),
                (ls[i], sum(sum(lograte(x, y) for y in ys) for ys in logs[i])))
            @test k(x) ≈ expected * x
            value, gradient = RK.ad_value_and_gradient(prepare_ad(k, backend, x; active = :x), x)
            @test value ≈ expected * x
            @test gradient ≈ expected
        end
    end
end

# With `branch_arms = :all`, an arm plate keeps every other recipe of its cell,
# so splitting a cell by k sibling branches the lanes decide gave 2^k plates,
# also for arm combinations no lane can take (snag `one-compiled-nat-bd7c7031`:
# a law with a few dozen flag branches never finished preparing). Such a cell
# is one plate whose loop decides each branch per lane; a lone branch and its
# nested arms are still partitioned (above). `:taken` is unchanged.
@testset "sibling branches the lanes decide: one plate under branch_arms = :all" begin
    C = BranchPartition
    RK = ReactiveKernels
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    plates(p) = filter(r -> r.op isa RK._AuthoredPlateOp, p.recipes)
    has_branch(p) = any(r -> r.op isa RK._KernelSourceOp &&
                             r.op.f isa RK._KernelBranch, p.recipes)
    have = (:x, :a, :b, :c)
    # `log(x)` needs x > 0 where a > 0, `log(-x)` needs x < 0 where b <= 0,
    # `log(x^2)` needs x != 0 where c > 0.
    cell(x, a, b, c) = (a > 0 ? log(x) : x - 1.0) + (b > 0 ? 2.0 * x : log(-x)) +
                       (c > 0 ? log(x * x) : 0.0)
    slope(x, a, b, c) = (a > 0 ? inv(x) : 1.0) + (b > 0 ? 2.0 : inv(x)) +
                        (c > 0 ? 2.0 / x : 0.0)
    logs(a, b, c) = count(>(0), a) + count(<=(0), b) + count(>(0), c)
    x = [0.5, -1.5, 2.0, -0.25, 1.25]
    flags = [1.0, -1.0, 1.0, -1.0, 1.0]
    cases = (; mixed = (x, flags, flags, [1.0, 1.0, -1.0, 1.0, -1.0]),
             then = (abs.(x), ones(5), ones(5), ones(5)),
             other = (-abs.(x), -ones(5), -ones(5), -ones(5)),
             empty = (Float64[], Float64[], Float64[], Float64[]))
    prepared = Dict(name => prepare(C.sibling_guards; have, want = :total,
                                    bound = (; a, b, c), branch_arms = :all)
                    for (name, (_, a, b, c)) in pairs(cases))
    @test allequal(typeof.(collect(values(prepared))))
    for (name, (xs, a, b, c)) in pairs(cases)
        k = prepared[name]
        @test length(plates(k.plan)) == 1
        @test has_branch(plate_body(only(plates(k.plan))))
        # Only the taken arm is evaluated, on its own lanes.
        C.arm_calls[] = 0
        @test k(xs) ≈ sum(cell.(xs, a, b, c); init = 0.0)
        @test C.arm_calls[] == logs(a, b, c)
        isempty(xs) && continue
        value, gradient = RK.ad_value_and_gradient!(
            prepare_ad(k, backend, xs; active = :x), similar(xs), xs)
        @test value ≈ sum(cell.(xs, a, b, c))
        @test gradient ≈ slope.(xs, a, b, c)
    end
    # By default each pattern of taken arms is still its own plate.
    let (xs, a, b, c) = cases.mixed
        taken = prepare(C.sibling_guards; have, want = :total, bound = (; a, b, c))
        @test length(plates(taken.plan)) == length(unique(zip(a, b, c)))
        @test taken(xs) ≈ sum(cell.(xs, a, b, c))
    end

    # Twelve siblings: one plate, where every arm combination was 4096.
    n = 64
    fs = [Float64.(isodd.((0:n-1) .>> (j - 1))) for j in 1:12]
    xs = collect(range(0.1, 2.0; length = n))
    names = Tuple(Symbol(:f, j) for j in 1:12)
    bound = NamedTuple{names}(Tuple(fs))
    k = prepare(C.twelve_siblings; have = (:x, names...), want = :total, bound,
                branch_arms = :all)
    @test length(plates(k.plan)) == 1
    @test typeof(k) == typeof(prepare(C.twelve_siblings; have = (:x, names...),
        want = :total, bound = NamedTuple{names}(Tuple(reverse.(fs))), branch_arms = :all))
    @test k(xs) ≈ sum(sum(fs[j][i] > 0 ? log1p(xs[i]^2 + j) : j * xs[i] for j in 1:12)
                      for i in 1:n)
end

# A constructed endpoint under a lazy branch arm lowers in its arm: each taken
# arm carries its own endpoint evaluation, the arm stays lazy (an endpoint
# that is invalid off-arm never evaluates there), and the inlined math keeps
# the backend's ordinary reverse mode.
@testset "constructed endpoints under branch arms" begin
    C = BranchPartition
    RK = ReactiveKernels
    plates(p) = filter(r -> r.op isa RK._AuthoredPlateOp, p.recipes)
    has_branch(p) = any(r -> r.op isa RK._KernelSourceOp &&
                             r.op.f isa RK._KernelBranch, p.recipes)
    nlogpdf(x, m, s) = -0.5 * log(2π) - log(s) - 0.5 * ((x - m) / s)^2

    y_full = [0.5, -1.0, 2.0, 0.25]
    lp = [0.0, 1.0, -0.5, 0.75]
    mis_pos = [0, 1, 0, 1]
    ref_guarded = sum(mp == 0 ? nlogpdf(yf, lpi, 1.5) : 0.0 * yf
                      for (yf, lpi, mp) in zip(y_full, lp, mis_pos))

    @testset "missingness guard splits per arm" begin
        plain = prepare(C.guarded_endpoint; have = (:y_full, :lp, :mis_pos),
                        want = :total)
        @test plain(y_full, lp, mis_pos) ≈ ref_guarded
        bound = prepare(C.guarded_endpoint; have = (:y_full, :lp, :mis_pos),
                        want = :total, bound = (; y_full, mis_pos))
        @test length(plates(bound.plan)) == 2
        @test !any(r -> has_branch(plate_body(r)), plates(bound.plan))
        @test bound(lp) ≈ ref_guarded
        pointwise = prepare(C.guarded_endpoint; have = (:y_full, :lp, :mis_pos),
                            want = :pointwise, bound = (; y_full, mis_pos))
        @test pointwise(lp) ≈
            [mp == 0 ? nlogpdf(yf, lpi, 1.5) : 0.0 * yf
             for (yf, lpi, mp) in zip(y_full, lp, mis_pos)]
    end

    @testset "an invalid-off-arm endpoint stays lazy" begin
        # `scale = yf` is nonpositive on else-lanes: `log` there throws iff
        # the endpoint evaluates off-arm, through either path.
        yy = [1.5, -1.0, 2.0, -0.5]
        mm = [0.1, 0.2, 0.3, 0.4]
        gg = [0, 1, 0, 1]
        ref = nlogpdf(0.1, 0.0, 1.5) + nlogpdf(0.3, 0.0, 2.0)
        plain = prepare(C.lazy_endpoint_arm; have = (:y, :m, :g), want = :total)
        @test plain(yy, mm, gg) ≈ ref
        bound = prepare(C.lazy_endpoint_arm; have = (:y, :m, :g), want = :total,
                        bound = (; y = yy, g = gg))
        @test length(plates(bound.plan)) == 2
        @test bound(mm) ≈ ref
        nested = prepare(C.nested_endpoint_arm; have = (:y, :m, :g),
                         want = :total)
        @test nested(yy, mm, gg) ≈ 2ref
    end

    @testset "an arm's work over bound values runs at preparation" begin
        y = [0.5, -1.0, 2.0, 0.25, 1.5]
        m = 0.75
        ref(y, m, s) = sum(nlogpdf(yi, m, s) for yi in y)
        reverse_gradient(k, m) = begin
            ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), m; active = :m)
            RK.ad_value_and_gradient(ad, m)
        end

        # A valid bound number selects the arm: one plate and no branch, and
        # `log(s)` runs once per binding and never in a call, for a declared
        # and for an undeclared scale port alike.
        for spec in (C.guarded_scale, C.guarded_scale_undeclared)
            have = (:y, :m, :s)
            C.arm_calls[] = 0
            k = prepare(spec; have, want = :total, bound = (; y, s = 1.5))
            @test C.arm_calls[] == 1
            @test length(plates(k.plan)) == 1
            @test !has_branch(plate_body(only(plates(k.plan))))
            C.arm_calls[] = 0
            @test k(m) ≈ ref(y, m, 1.5)
            @test k(m + 1.0) ≈ ref(y, m + 1.0, 1.5)
            @test C.arm_calls[] == 0
            value, gradient = reverse_gradient(k, m)
            @test value ≈ ref(y, m, 1.5)
            @test gradient ≈ sum((yi - m) / 1.5^2 for yi in y)
            @test C.arm_calls[] == 0
        end

        # The value is read at run time: a second value is its own binding of
        # the same program, and it does not change the first.
        k1 = prepare(C.guarded_scale; have = (:y, :m, :s), want = :total,
                     bound = (; y, s = 1.5))
        k2 = prepare(C.guarded_scale; have = (:y, :m, :s), want = :total,
                     bound = (; y, s = 0.5))
        @test k1(m) ≈ ref(y, m, 1.5)
        @test k2(m) ≈ ref(y, m, 0.5)
        @test k1(m) ≈ ref(y, m, 1.5)

        # An invalid bound scale takes the fallback arm on every lane without
        # evaluating the other arm: `log` of a nonpositive number would throw.
        for s in (-1.0, 0.0, NaN)
            C.arm_calls[] = 0
            k = prepare(C.guarded_scale; have = (:y, :m, :s), want = :total,
                        bound = (; y, s))
            @test k(m) == -Inf
            @test C.arm_calls[] == 0
            value, gradient = reverse_gradient(k, m)
            @test value == -Inf
            @test gradient == 0.0
            @test C.arm_calls[] == 0
        end

        # A scale per lane: a valid lane's `log` is cached, and an invalid
        # lane's is never evaluated.
        scales = [1.5, -1.0, 2.0, 0.0, 0.5]
        valid = findall(>(0), scales)
        C.arm_calls[] = 0
        k = prepare(C.guarded_lane_scale; have = (:y, :m, :s), want = :total,
                    bound = (; y, s = scales))
        @test C.arm_calls[] == length(valid)
        C.arm_calls[] = 0
        @test k(m) == -Inf
        @test C.arm_calls[] == 0
        allvalid = abs.(scales) .+ 0.25
        C.arm_calls[] = 0
        k = prepare(C.guarded_lane_scale; have = (:y, :m, :s), want = :total,
                    bound = (; y, s = allvalid))
        @test C.arm_calls[] == length(y)
        C.arm_calls[] = 0
        @test k(m) ≈ sum(nlogpdf(yi, m, si) for (yi, si) in zip(y, allvalid))
        value, gradient = reverse_gradient(k, m)
        @test value ≈ k(m)
        @test gradient ≈ sum((yi - m) / si^2 for (yi, si) in zip(y, allvalid))
        @test C.arm_calls[] == 0

        # Beside a per-lane guard, the shared `log` belongs to the taken arm.
        g = [0, 1, 0, 1, 0]
        expected = sum(nlogpdf(yi, m, 1.5) for (yi, gi) in zip(y, g) if gi == 0)
        C.arm_calls[] = 0
        k = prepare(C.missing_guard_scale; have = (:y, :m, :s, :g), want = :total,
                    bound = (; y, s = 1.5, g))
        @test C.arm_calls[] == 1
        @test length(plates(k.plan)) == 2
        C.arm_calls[] = 0
        @test k(m) ≈ expected
        @test C.arm_calls[] == 0
        # No lane takes the arm, so even an invalid scale is never read.
        C.arm_calls[] = 0
        k = prepare(C.missing_guard_scale; have = (:y, :m, :s, :g), want = :total,
                    bound = (; y, s = -1.0, g = ones(Int, length(y))))
        @test k(m) == 0.0
        @test C.arm_calls[] == 0

        # The cell's shape follows the program, not the number of lanes.
        sizes = map((5, 500)) do n
            ys = collect(range(-1.0, 1.0; length = n))
            k = prepare(C.guarded_scale; have = (:y, :m, :s), want = :total,
                        bound = (; y = ys, s = 1.5))
            @test k(m) ≈ ref(ys, m, 1.5)
            (length(recipe_inventory(k)),
             length(plate_body(only(plates(k.plan))).recipes))
        end
        @test sizes[1] == sizes[2]

        # Over a literal, the package call runs at preparation like a bound
        # value's, while Base's `log` stays folded in the arm's closure.
        C.arm_calls[] = 0
        k = prepare(C.guarded_written_scale; have = (:y, :m, :g), want = :total,
                    bound = (; y, g))
        @test C.arm_calls[] == 1
        C.arm_calls[] = 0
        @test k(m) ≈ expected
        @test C.arm_calls[] == 0
        folded = prepare(C.guarded_endpoint; have = (:y_full, :lp, :mis_pos),
                         want = :total, bound = (; y_full, mis_pos))
        @test length(plate_body(first(plates(folded.plan))).recipes) == 1

        # A live scale keeps the shared-condition lowering: once per call.
        C.arm_calls[] = 0
        live = prepare(C.guarded_scale; have = (:y, :m, :s), want = :total,
                       bound = (; y))
        @test live(m, 1.5) ≈ ref(y, m, 1.5)
        @test C.arm_calls[] == 1
    end

    @testset "else arm, named and computed bindings, && guard" begin
        ref_else = sum(mp == 0 ? 0.0 : nlogpdf(yf, lpi, 1.5)
                       for (yf, lpi, mp) in zip(y_full, lp, mis_pos))
        bound_else = prepare(C.else_endpoint_arm; have = (:y, :m, :g),
                             want = :total, bound = (; y = y_full, g = mis_pos))
        @test bound_else(lp) ≈ ref_else
        sg = [1.0, 2.0, 1.5, 0.5]
        ref_named = sum(gf == 0 ? nlogpdf(yf, mf, sf) : 0.0
                        for (yf, mf, sf, gf) in zip(y_full, lp, sg, mis_pos))
        named = prepare(C.named_endpoint_arm; have = (:y, :m, :s, :g),
                        want = :total, bound = (; y = y_full, g = mis_pos))
        @test named(lp, sg) ≈ ref_named
        ref_computed =
            sum(gf == 0 ? nlogpdf(log(abs(yf) + 1), mf + 0.25, exp(mf)) : 0.0
                for (yf, mf, gf) in zip(y_full, lp, mis_pos))
        computed = prepare(C.computed_endpoint_arm; have = (:y, :m, :g),
                           want = :total)
        @test computed(y_full, lp, mis_pos) ≈ ref_computed
        ref_and = sum((gf == 0 && yf > 0) ? nlogpdf(yf, mf, 1.5) : 0.0
                      for (yf, mf, gf) in zip(y_full, lp, mis_pos))
        anded = prepare(C.and_endpoint_arm; have = (:y, :m, :g), want = :total,
                        bound = (; y = y_full, g = mis_pos))
        @test anded(lp) ≈ ref_and
    end

    @testset "condition position and top level" begin
        ref_cond = sum(nlogpdf(yf, mf, 1.5) > -2.0 ? 1.0 : -1.0
                       for (yf, mf) in zip(y_full, lp))
        conded = prepare(C.condition_endpoint; have = (:y, :m), want = :total)
        @test conded(y_full, lp) ≈ ref_cond
        top = prepare(C.toplevel_endpoint_arm)
        @test top(0.5, 0.0, 0) ≈ nlogpdf(0.5, 0.0, 1.5)
        @test top(0.5, 0.0, 1) ≈ 0.0
    end

    @testset "reverse through the split arm plates" begin
        bound = prepare(C.guarded_endpoint; have = (:y_full, :lp, :mis_pos),
                        want = :total, bound = (; y_full, mis_pos))
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        pb = prepare_ad(bound, backend, lp; active = :lp)
        value, grad =
            ReactiveKernels.ad_value_and_gradient!(pb, similar(lp), lp)
        @test value ≈ ref_guarded
        @test grad ≈ [(mp == 0 ? (yf - lpi) / 1.5^2 : 0.0)
                      for (yf, lpi, mp) in zip(y_full, lp, mis_pos)]
    end

    @testset "defining-module globals remain callable in a lazy arm" begin
        raw = prepare(C.bare_helper_branch; have=(:x,:flag), want=:total,
            bound=(flag=mis_pos,))
        @test raw(y_full) ≈ sum(mp == 0 ? 2yf : 0.0 for (yf,mp) in zip(y_full,mis_pos))
        rawad = prepare_ad(raw, AutoEnzyme(; mode=Enzyme.Reverse), y_full; active=:x)
        _, rawgrad = RK.ad_value_and_gradient!(rawad, similar(y_full), y_full)
        @test rawgrad ≈ [mp == 0 ? 2.0 : 0.0 for mp in mis_pos]
        ex = :(@kernel module_endpoint_arm(y::Vector{Float64},
                                           m::Vector{Float64},
                                           g::Vector{Int}) = begin
            pointwise = plate(y, m, g) do yf, mf, gf
                cell::Float64 = gf == 0 ?
                    helper_normal(mf, 1.5).logpdf(yf) : 0.0
                cell
            end
            total::Float64 = sum(pointwise)
        end)
        Core.eval(C, ex)
        spec = getproperty(C, :module_endpoint_arm)
        kernel = prepare(spec; have=(:y, :m, :g), want=:total)
        expected = sum(mp == 0 ? 2(yf-lpi)/1.5 - 0.5log(2pi) - log(1.5) : 0.0
            for (yf, lpi, mp) in zip(y_full, lp, mis_pos))
        @test Base.invokelatest(kernel, y_full, lp, mis_pos) ≈ expected
        # An inactive negative scale still remains inactive through the
        # original defining-module helper, including native reverse mode.
        bound = prepare(spec; have=(:y, :m, :g), want=:total,
            bound=(y=y_full, g=mis_pos))
        pb = prepare_ad(bound, AutoEnzyme(; mode=Enzyme.Reverse), lp; active=:m)
        value, grad = Base.invokelatest(RK.ad_value_and_gradient!, pb, similar(lp), lp)
        @test value ≈ expected
        @test grad ≈ [(mp == 0 ? -2/1.5 : 0.0)
            for (yf,lpi,mp) in zip(y_full,lp,mis_pos)]
    end

    @testset "endpoint helpers keep their defining module" begin
        k = prepare(EndpointBranchCaller.scoped_endpoint_arm;
            have = (:y, :m, :g), want = :total)
        oracle = sum(g == 0 ? 2 * (y - m) / 1.5 -
            0.5 * log(2π) - log(1.5) : 0.0
            for (y, m, g) in zip(y_full, lp, mis_pos))
        @test k(y_full, lp, mis_pos) ≈ oracle
        bound = prepare(EndpointBranchCaller.scoped_endpoint_arm;
            have = (:y, :m, :g), want = :total,
            bound = (; y = y_full, g = mis_pos))
        @test bound(lp) ≈ oracle
        ad = prepare_ad(bound, AutoEnzyme(; mode = Enzyme.Reverse), lp;
            active = :m)
        val, grad = ReactiveKernels.ad_value_and_gradient!(ad, similar(lp), lp)
        @test val ≈ oracle
        @test grad ≈ [-2 / 1.5, 0, -2 / 1.5, 0]
    end
end

@testset "rebind a single selected plate arm" begin
    cache = PreparationCache()
    masks = ([1.0, 2.0], [-1.0, -3.0], [3.0, 2.0, 4.0],
             [-4.0, -1.0, -2.0], [2.0, -1.0, 3.0])
    kernels = [prepare!(cache, BranchPartition.guarded; bound=(; y=mask))
               for mask in masks]
    for i in (1, 4, 2, 5, 3, 1)
        mask = masks[i]
        x = ones(length(mask))
        BranchPartition.arm_calls[] = 0
        @test kernels[i](x) ≈ sum(y -> y > 0 ? log(y) : 0.0, mask)
        @test BranchPartition.arm_calls[] == count(>(0), mask)
    end
    @test kernels[1].rebinding !== nothing
    @test kernels[2].rebinding !== nothing
    @test kernels[1].rebinding === kernels[3].rebinding
    @test kernels[2].rebinding === kernels[4].rebinding
    @test kernels[1].rebinding !== kernels[2].rebinding
end

# A condition on written numbers alone reads no bound data, and a plate over a
# live vector has no lane count at preparation. The branch then stayed in the
# cell, and work over fixed parameters behind it ran on every evaluation.
@testset "a condition on written numbers hides no fixed work" begin
    C = BranchPartition
    RK = ReactiveKernels
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    plate_cell(k) = plate_body(only(r for r in k.plan.recipes
                                    if r.op isa RK._AuthoredPlateOp))
    has_branch(k) = any(r -> r.op isa RK._KernelSourceOp &&
                             r.op.f isa RK._KernelBranch, plate_cell(k).recipes)
    function calls(f)
        C.arm_calls[] = 0
        value = f()
        value, C.arm_calls[]
    end
    x = [0.5, -1.5, 2.0]
    ref(x, v) = sum(xi -> log(v) - abs2(xi / 1.5), x; init = 0.0)
    for mode in (:taken, :all)
        ready(spec; bound) = prepare(spec; have = keys(bound) == (:v,) ? (:x, :v) : (:x, :m),
                                     want = :total, bound, branch_arms = mode)
        # A live domain of any length: the fixed work ran once, at preparation.
        k, count = calls(() -> ready(C.written_scale; bound = (; v = 2.5)))
        @test count == 1
        @test !has_branch(k)
        for live in (x, x[1:1], Float64[])
            value, count = calls(() -> k(live))
            @test value ≈ ref(live, 2.5)
            @test count == 0
        end
        value, gradient = RK.ad_value_and_gradient!(
            prepare_ad(k, backend, x; active = :x), similar(x), x)
        @test value ≈ ref(x, 2.5)
        @test gradient ≈ -2 .* x ./ 1.5^2
        @test typeof(ready(C.written_scale; bound = (; v = 4.0))) === typeof(k)

        # Every parameter written, over bound rows.
        k, count = calls(() -> ready(C.written_law; bound = (; x)))
        @test count == 1
        value, count = calls(() -> k(0.25))
        @test value ≈ ref(x .- 0.25, 2.5)
        @test count == 0

        # The arm that is not taken evaluates nothing.
        k, count = calls(() -> ready(C.written_bad_scale; bound = (; v = -1.0)))
        @test count == 0
        @test calls(() -> k(x)) == (-sum(x), 0)

        # Fixed work that throws is left to the rows that run it.
        k = ready(C.written_scale; bound = (; v = -1.0))
        @test k(Float64[]) == 0.0
        @test_throws DomainError k(x)

        # A test that is not Julia's own comparison runs in every row.
        C.cutoff_calls[] = 0
        C.cutoff_flip[] = false
        k = ready(C.written_observed; bound = (; v = 2.5))
        @test C.cutoff_calls[] == 0
        @test k(x) ≈ sum(x) + 3log(2.5)
        C.cutoff_flip[] = true
        @test k(x) ≈ -sum(x)
        @test C.cutoff_calls[] == 6
    end
    # Without fixed work to gain, the cell keeps its branch: `v` is live.
    kept = prepare(C.written_scale; have = (:x, :v), want = :total, bound = (; x))
    @test has_branch(kept)
    @test kept(2.5) ≈ ref(x, 2.5)
end

# A binding whose lanes take both arms keeps its partition's arm programs too:
# the lanes, the bound arguments gathered onto them, the lane order and the
# plate's lane count are bound constants, so another binding taking the same
# arms rebinds the template (snag rkppl-prepare-sa-d2494734: EpiNow2's bounded
# parameter vector, with finite and infinite bounds, prepared its whole sampler
# again on every binding).
@testset "rebind a multi-arm partition" begin
    RK = ReactiveKernels
    C = BranchPartition
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    cell(xi, yi) = yi > 0 ? log(xi * yi) : xi - 1.0
    gradient(x, y) = [yi > 0 ? inv(xi) : 1.0 for (xi, yi) in zip(x, y)]
    mixed = ([2.0, -1.0, 3.0], [-1.0, 4.0], [1.0, -2.0, 0.5, -1.0, 2.0, -0.5, 1.5],
             [-3.0, -1.0, 2.0, 5.0])
    one_arm = ([1.0, 2.0], [-1.0, -3.0, -2.0], Float64[])
    for want in (:total, :pointwise)
        cache = PreparationCache()
        kernels = [prepare!(cache, C.guarded; have = (:x, :y), want, bound = (; y))
                   for y in (mixed..., one_arm...)]
        first_mixed = first(kernels)
        for (k, y) in zip(kernels, (mixed..., one_arm...))
            x = collect(range(0.5, 2.5; length = length(y)))
            C.arm_calls[] = 0
            @test k(x) ≈ (want === :total ? sum(cell.(x, y); init = 0.0) : cell.(x, y))
            @test C.arm_calls[] == count(>(0), y)
            # The lane count is the binding's, not the template's.
            any(>(0), y) && any(<=(0), y) &&
                @test_throws DimensionMismatch k(ones(length(y) + 1))
        end
        # Every mixed binding rebinds one compiled residual.
        @test first_mixed.rebinding !== nothing
        for k in kernels[2:length(mixed)]
            @test k.rebinding === first_mixed.rebinding
            @test k.f === first_mixed.f && k.ast === first_mixed.ast
        end
        # A binding whose lanes take one arm has another program.
        for k in kernels[length(mixed)+1:end]
            @test k.f !== first_mixed.f
        end
        # Ordinary reverse through each rebound kernel.
        want === :total || continue
        for (k, y) in zip(kernels[1:length(mixed)], mixed)
            x = collect(range(0.5, 2.5; length = length(y)))
            value, g = RK.ad_value_and_gradient!(prepare_ad(k, backend, x; active = :x),
                                                 similar(x), x)
            @test value ≈ sum(cell.(x, y))
            @test g ≈ gradient(x, y)
        end
    end
    # With `branch_arms = :all` every binding takes both arms, an empty domain
    # and a domain whose lanes take one arm included: one residual for all.
    ys = (mixed..., one_arm...)
    kernels = [prepare(C.guarded; have = (:x, :y), want = :total, bound = (; y),
                       branch_arms = :all) for y in ys]
    @test all(k -> k.rebinding === first(kernels).rebinding !== nothing, kernels)
    @test all(k -> k.f === first(kernels).f, kernels)
    for (k, y) in zip(kernels, ys)
        x = collect(range(0.5, 2.5; length = length(y)))
        C.arm_calls[] = 0
        @test k(x) ≈ sum(cell.(x, y); init = 0.0)
        @test C.arm_calls[] == count(>(0), y)
    end
end

# An arm that is a branch itself was read as the outer branch: `x` below as `log(x)`,
# which is `u`.
@kernel nested_arm_rewrites(q::Vector{Float64}, y::Vector{Float64}) = begin
    cells = plate(q, y) do u, c
        x = exp(u)
        c > 1 ? log(x) : (x > 2 ? x : 2x)
    end
    total = sum(cells)
end
@testset "an arm that is a branch keeps its own arms" begin
    q, y = [1.0, 1.0, 0.5], [0.5, 2.0, 0.5]
    by_hand = [exp(1.0), 1.0, 2exp(0.5)]
    @test prepare(nested_arm_rewrites; have = (:q, :y), want = :cells)(q, y) ≈ by_hand
    @test prepare(nested_arm_rewrites; have = (:q, :y), want = :cells, bound = (; y))(q) ≈ by_hand
    k = prepare(nested_arm_rewrites; have = (:q, :y), want = :total, bound = (; y))
    value, gradient = ReactiveKernels.ad_value_and_gradient(prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), q; active = :q), q)
    @test value ≈ sum(by_hand)
    @test gradient ≈ by_hand
end
