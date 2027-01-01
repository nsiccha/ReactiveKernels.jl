using ReactiveKernels, DifferentiationInterface, Enzyme, Test
isdefined(@__MODULE__, :NestedPlates) || include("fixtures/nested_plates.jl")

# The innermost sum has two loops: one with the shared factor taken out, and the
# loop as written for a total which that one cannot give. The plates around it
# have one loop each.
const SUM_LOOPS = 2
# Behind a check of the inner plate's element type there is only the loop as written.
plate_loops(name) = name === :object_observations ? 1 + SUM_LOOPS : 2

@testset "Transparent native nested plate regions" begin
    N = NestedPlates
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    groups = [[0.2, 0.7], Float64[], [-1.2]]
    original = deepcopy(groups)
    k = prepare(N.visible_observations)
    outer = only(filter(r -> r.op isa ReactiveKernels._AuthoredPlateOp, k.plan.recipes))
    inner = only(filter(r -> r.op isa ReactiveKernels._AuthoredPlateOp,
                        plate_body(outer).recipes))
    # `log(scale)` reads only the captured scale, so it is the inner cell's own
    # invariant recipe, computed above the observation loop.
    @test length(plate_body(inner).recipes) == 2
    @test any(r -> occursin("log(scale)", string(r.source)), plate_body(inner).recipes)
    @test N.head_count(code_expr(k), :for) == 1 + SUM_LOOPS
    @test !occursin("similar", string(code_expr(k)))

    # The authored source is complete, and replays in a fresh module without
    # the producer's prepared kernels, operation tables or private bindings.
    replay = Module(gensym(:NestedPlateReplay))
    Core.eval(replay, :(using ReactiveKernels))
    printed = sprint(Base.show_unquoted, Meta.parse(N.NORMAL_SOURCE))
    Core.eval(replay, Meta.parse(printed))
    replay_k = prepare(getfield(replay, :visible_observations))
    generated = sprint(Base.show_unquoted, code_expr(k); context=:limit => false)
    @test occursin(r"log\(var\"#scale#op\d+\"\)", generated)

    for data in (groups, [Float64[]], Vector{Float64}[], [[1.1], [0.3, -0.4, 0.8]],
                 [(0.25, 0.9), (), (0.7,)], [(), (0.25, 0.9), (0.7,)],
                 [(0.25, 0.9), (0.7,), ()], Tuple{Vararg{Float64}}[(), ()],
                 Tuple{Vararg{Float64}}[])
        n = sum(length, data; init=0)
        sq = sum(v -> sum(abs2, v; init=0.0), data; init=0.0)
        for sigma in (0.6, 1.3)
            expected = -0.5*n*log(2*pi) - n*log(sigma) - 0.5*sq/sigma^2
            gradient = -n/sigma + sq/sigma^3
        @test k(data, sigma) ≈ expected
            @test replay_k(data, sigma) ≈ expected
            @test eltype(prepare(N.visible_observations; want=:group_logdensity)(data, sigma)) == Float64
            bound = prepare(N.visible_observations; bound=(; observation_groups=data))
            @test bound(sigma) ≈ expected
            for (reader, args) in ((k, (data, sigma)), (bound, (sigma,)))
                ad = prepare_ad(reader, backend, args...; active=:scale)
                value, grad = ad_value_and_gradient(ad, args...)
                @test value ≈ expected
                @test grad ≈ gradient
            end
        end
    end
    @test groups == original
    @test k([(0.2, 0.7), (-1.2, 0.1)], 1.3) ≈
          k([[0.2, 0.7], [-1.2, 0.1]], 1.3)
    @test k([(0.25, 0.9), (), (0.7,)], 1.3) ≈ -3.9470149018922305
    @test k([(1, 2), (), (3,)], 1.3) ≈ k([[1, 2], Int[], [3]], 1.3)
    # The total of cells that are tuples of any length keeps its number type.
    for T in (Float64, Int)
        @test only(Base.return_types(k, (Vector{Tuple{Vararg{T}}}, Float64))) === Float64
    end

    for spec in (N.cross_product, N.inline_product, N.composed_product)
        product = prepare(spec)
        @test product([0.3, -0.7], [2.0, 4.0]) ≈ [1.8, -4.2]
        @test product([0.3, -0.7], Float64[]) == zeros(2)
        @test product(Float64[], [2.0, 4.0]) == Float64[]
        @test N.head_count(code_expr(product), :for) == 1 + SUM_LOOPS
    end

    deep = prepare(N.three_levels)
    @test deep([[[1.0], Float64[]], [[2.0, 3.0]]], 2.0) == 12.0
    @test deep(Vector{Vector{Float64}}[], 2.0) == 0.0
    @test deep([[(), (1.0,)], [(2.0, 3.0), ()]], 2.0) == 12.0
    @test deep([Tuple{Vararg{Float64}}[(), ()]], 2.0) == 0.0
    @test N.head_count(code_expr(deep), :for) == 2 + SUM_LOOPS
    @test ad_gradient(prepare_ad(deep, backend, [[[1.0]], [[2.0, 3.0]]], 2.0;
                                active=:scale), [[[1.0]], [[2.0, 3.0]]], 2.0) == 6.0

    rectangular = prepare(N.rectangular)
    for (rows, cols) in ((0, 3), (3, 0), (2, 3), (17, 11))
        X = reshape(sin.(1:rows*cols), rows, cols)
        @test rectangular(X, 0.7) ≈ 0.7*sum(X)
        @test N.head_count(code_expr(rectangular), :for) == 1 + SUM_LOOPS
        @test ad_gradient(prepare_ad(rectangular, backend, X, 0.7; active=:scale),
                          X, 0.7) ≈ sum(X)
    end
    @test prepare(N.nested_axes)([reshape([1.0, 2.0], 2, 1)], [1.0 3.0]) == [12.0]
    @test_throws DimensionMismatch prepare(N.nested_axes)([ones(2, 1)], ones(3, 1))

    guarded = prepare(N.guarded)
    # The inactive log arm is outside its scalar domain for x = -3.
    @test guarded([[-3.0, 0.3], Float64[]], 1.2) ≈ 3*1.2 + log(1.5)
    @test ad_gradient(prepare_ad(guarded, backend, [[-3.0, 0.3]], 1.2; active=:scale),
                      [[-3.0, 0.3]], 1.2) ≈ 3 + 1/1.5
    @test guarded([(), (-3.0,)], 1.2) ≈ 3*1.2
    @test guarded(Tuple{Vararg{Float64}}[(), ()], -1.2) === 0.0

    # Size changes re-use one graph/AST; neither loop is replicated, and a
    # total-only read allocates no pointwise array at either nesting level.
    for n in (3, 31)
        data = [collect(range(-1.0, 1.0; length=n)) for _ in 1:n]
        N.allocated(k, data, 1.3)
        @test N.allocated(k, data, 1.3) == 0
    end
end

@testset "Nested computed axes retain concrete result types in native Reverse" begin
    N = NestedPlates
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    k = prepare(N.indexed_loss)
    ast = deepcopy(code_expr(k))
    # The nested projection, then the consumer: one loop for arrays of the
    # plate's own size and the general one.
    @test N.head_count(ast, :for) == (1 + SUM_LOOPS) + 2
    for (n, m) in ((0, 3), (4, 0), (4, 3), (17, 9)), shift in (0.0, 0.3)
        matrix = reshape(sin.(1.0:n*m), n, m)
        rates = collect(range(0.2, 1.0; length=m))
        groups = [isodd(i) ? 1 : 2 for i in 1:n]
        targets = cos.(1.0:n)
        parameters = [0.8 + shift; 0.4 - shift; 0.15 + shift; sin.(1.0:2*m)]
        saved = deepcopy((matrix, rates, groups, targets, parameters))
        coefficients = reshape(parameters[4:end], 2, m)
        predictions = [parameters[3] + sum(matrix[i, j] * parameters[1] * exp(-parameters[2]*rates[j]) *
                           coefficients[groups[i], j] for j in 1:m; init=0.0) for i in 1:n]
        expected = sum(abs2, predictions - targets)
        gradient = zeros(length(parameters))
        gradient[3] = 2sum(predictions - targets)
        for i in 1:n, j in 1:m
            residual = predictions[i] - targets[i]
            feature = matrix[i, j] * exp(-parameters[2]*rates[j])
            coefficient = coefficients[groups[i], j]
            gradient[1] += 2residual * feature * coefficient
            gradient[2] -= 2residual * feature * coefficient * parameters[1] * rates[j]
            gradient[3 + groups[i] + 2(j-1)] += 2residual * feature * parameters[1]
        end
        bound = prepare(N.indexed_loss; bound=(; matrix, rates, groups, targets))
        for (reader, args) in ((k, (matrix, rates, groups, targets, parameters)),
                               (bound, (parameters,)))
            @test reader(args...) ≈ expected
            ad = prepare_ad(reader, backend, args...; active=:parameters)
            for _ in 1:2
                value, actual = ad_value_and_gradient(ad, args...)
                @test value ≈ expected
                @test actual ≈ gradient
                @test (matrix, rates, groups, targets, parameters) == saved
            end
        end
        @test code_expr(k) == ast
    end
end

@testset "Nested plate endpoint caller scope" begin
    # Native reverse over `computed_observations` with tuple groups of varying
    # length reads the inner plate's guard, whose type values come from
    # `Base._return_type`. Earlier Enzyme raises EnzymeRuntimeActivityError
    # there; the dogfood repair below fixes it
    # (benchmark/repro_enzyme_nested_type_inference.jl).
    isdefined(Enzyme, :require_dogfood_repairs) ||
        error("test_nested_plate.jl needs Enzyme dogfood (repair :return_type_results)")
    Enzyme.require_dogfood_repairs(:return_type_results;
        requester = "test_nested_plate.jl: native reverse over nested plates with tuple groups")
    N = NestedPlates
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    replay = Module(gensym(:NestedEndpointReplay))
    Core.eval(replay, :(using ReactiveKernels))
    Core.eval(replay, Meta.parseall(N.ENDPOINT_SOURCE))
    normal(y, mu, sigma) = -0.5*log(2*pi) - log(sigma) - 0.5*((y-mu)/sigma)^2

    for name in (:object_observations, :method_observations, :computed_observations)
        spec = getfield(N, name)
        k = prepare(spec)
        replay_k = prepare(getfield(replay, name))
        outer = only(filter(r -> r.op isa ReactiveKernels._AuthoredPlateOp,
                            k.plan.recipes))
        inner = only(filter(r -> r.op isa ReactiveKernels._AuthoredPlateOp,
                            plate_body(outer).recipes))
        @test all(r -> !(r.op isa ReactiveKernels._AuthoredPlateOp),
                  plate_body(inner).recipes)
        @test any(r -> occursin("log(", string(r.source)), plate_body(inner).recipes)
        @test N.checked_arm_loops(code_expr(k)) == plate_loops(name)
        @test !occursin("similar", string(code_expr(k)))
        ast = deepcopy(code_expr(k))
        for groups in ([[0.25, 0.9], Float64[], [0.7]],
                       [Float64[]], Vector{Float64}[],
                       [(0.25, 0.9), (), (0.7,)],
                       Tuple{Vararg{Float64}}[(), ()], Tuple{Vararg{Float64}}[],
                       [collect(range(-0.7, 0.9; length=17)), [0.2]])
            original = deepcopy(groups)
            for (mu, sigma) in ((0.1, 1.3), (-0.2, 0.7))
                n = sum(length, groups; init=0)
                residual_sum = sum(g -> sum(y -> y-mu, g; init=0.0), groups; init=0.0)
                sq = sum(g -> sum(y -> (y-mu)^2, g; init=0.0), groups; init=0.0)
                expected = sum(g -> sum(y -> normal(y, mu, sigma), g; init=0.0),
                               groups; init=0.0)
                @test k(groups, mu, sigma) ≈ expected
                @test replay_k(groups, mu, sigma) ≈ expected
                bound = prepare(spec; bound=(; groups))
                @test bound(mu, sigma) ≈ expected
                @test prepare(spec; want=:grouped)(groups, mu, sigma) ≈
                      [sum(y -> normal(y, mu, sigma), g; init=0.0) for g in groups]
                for (reader, args) in ((k, (groups, mu, sigma)), (bound, (mu, sigma)))
                    ad = prepare_ad(reader, backend, args...; active=(:mu, :sigma))
                    value, gradient = ad_value_and_gradient(ad, args...)
                    @test value ≈ expected
                    @test gradient[1] ≈ residual_sum/sigma^2
                    @test gradient[2] ≈ -n/sigma + sq/sigma^3
                end
                @test groups == original
                @test code_expr(k) == ast
            end
        end
        @test k([(0.25, 0.9), (0.7,)], 0.1, 1.3) ≈
              k([[0.25, 0.9], [0.7]], 0.1, 1.3)
        data = [0.25, 0.9, 0.7]
        @test k([view(data, 1:2), view(data, 3:3)], 0.1, 1.3) ≈
              sum(y -> normal(y, 0.1, 1.3), data)
    end

    guarded = prepare(N.guarded_observations)
    @test guarded([[0.2, 0.7], Float64[]], 0.1, 1.3) ≈
          normal(0.2, 0.1, 1.3) + normal(0.7, 0.1, 1.3)
    @test ad_gradient(prepare_ad(guarded, backend, [[0.2, 0.7]], 0.1, 1.3;
                                active=:sigma), [[0.2, 0.7]], 0.1, 1.3) ≈
          -2/1.3 + (0.1^2 + 0.6^2)/1.3^3
    # Selected negative-scale arm preserves Julia's real log domain error.
    @test_throws DomainError guarded([[-0.2]], 0.1, 1.3)
    deep = prepare(N.deep_object_observations)
    @test N.head_count(code_expr(deep), :for) == 2 + SUM_LOOPS
    @test deep([[[0.2], Float64[]], [[0.7]]], 0.1, 1.3) ≈
          normal(0.2, 0.1, 1.3) + normal(0.7, 0.1, 1.3)
    @test deep(Vector{Vector{Float64}}[], 0.1, 1.3) == 0.0
    scanned = prepare(N.scanned_object_observations)
    @test scanned([[0.2, 0.7], Float64[]], 0.1, 1.3) ≈
          normal(0.2, 0.1, 1.3) + normal(0.7, 0.1, 1.3)
    @test scanned(Vector{Float64}[], 0.1, 1.3) == 0.0
end

@testset "Declared empty tuple plate results" begin
    N = NestedPlates
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    # No observation type survives these all-empty domains. The scalar
    # endpoint's Float64 result declaration supplies the reduction identity.
    for data in ([(), ()], Tuple{}[]), name in (:object_observations, :method_observations)
        spec = getfield(N, name)
        reader = prepare(spec)
        grouped = prepare(spec; want=:grouped)(data, 0.1, 1.3)
        @test grouped == zeros(length(data))
        @test eltype(grouped) === Float64
        @test reader(data, 0.1, 1.3) === 0.0
        bound = prepare(spec; bound=(; groups=data))
        @test bound(0.1, 1.3) === 0.0
        for (k, args) in ((reader, (data, 0.1, 1.3)), (bound, (0.1, 1.3)))
            ad = prepare_ad(k, backend, args...; active=(:mu, :sigma))
            value, gradient = ad_value_and_gradient(ad, args...)
            @test value === 0.0
            @test all(iszero, gradient)
        end
        @test N.checked_arm_loops(code_expr(reader)) == plate_loops(name)
    end
end

@testset "Shared work of a nested-plate cell runs once" begin
    N = NestedPlates
    k = prepare(N.shared_cell_work)
    weights = [0.5, -1.25, 2.0]
    original = copy(weights)
    expected(groups, scale) = scale * sum(sum(weights[p] for p in g; init=0.0)
                                          for g in groups; init=0.0)
    few = [[1, 3], [2]]
    many = [[1 + mod(i, 3), 1 + mod(2i, 3)] for i in 1:40]
    for groups in (few, many, Vector{Int}[], [Int[], [3]])
        @test k(groups, weights, 0.7) ≈ expected(groups, 0.7)
    end
    # Before hoisting, `scale .* weights` allocated once per group.
    @test N.allocated(k, few, weights, 0.7) == N.allocated(k, many, weights, 0.7)
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    ad = prepare_ad(k, backend, many, weights, 0.7; active=:scale)
    value, grad = ad_value_and_gradient(ad, many, weights, 0.7)
    @test value ≈ expected(many, 0.7)
    @test grad ≈ expected(many, 1.0)
    @test weights == original
end

# Both plate extents are computed, so authoring names each one with a gensym
# (`##plate_argument#N`), and the inner one is hoisted out of the outer cell.
@kernel _gensym_named_extents(observed::Vector{Float64},
        rates::Matrix{Float64}) = begin
    components = plate(1:size(rates, 2)) do k
        cells = plate(1:length(observed)) do i
            observed[i] * rates[i, k]
        end
        sum(cells)
    end
    return sum(components)
end

@testset "A value's gensym name never binds a lowered local" begin
    # A package image keeps the gensym names its kernels were authored with,
    # and a later process can mint the same `##name#N` for a scratch local:
    # the outer plate's argument then replaced the hoisted inner extent
    # (snag in-a-fresh-julia-19d79835). Every scratch local the lowering mints
    # is a gensym and begins with `##`, so a value's binding never does.
    k = prepare(_gensym_named_extents)
    observed = [0.5, -1.0, 2.0]
    rates = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    @test k(observed, rates) ≈ sum(observed .* rates)
    @test k(observed[1:1], rates[1:1, :]) ≈ sum(observed[1] .* rates[1, :])
    @test k(Float64[], zeros(0, 2)) == 0.0
    function value_names!(names, plan)
        foreach(v -> push!(names, v.name), values(plan.graph.values))
        for r in plan.recipes
            r.op isa ReactiveKernels._AuthoredPlateOp && value_names!(names, plate_body(r))
        end
        names
    end
    generated = filter(name -> startswith(String(name), "##"),
                       value_names!(Set{Symbol}(), k.plan))
    @test length(generated) >= 2
    symbols!(found, x) = x isa Symbol ? push!(found, x) :
        x isa Expr && !(x.head in (:quote, :inert)) ?
            foldl(symbols!, x.args; init = found) : found
    @test isdisjoint(generated, symbols!(Set{Symbol}(), code_expr(k)))
    @test ReactiveKernels._value_local_name(Symbol("##plate_argument#6015")) ===
          Symbol("#plate_argument#6015")
    @test ReactiveKernels._value_local_name(Symbol("###x")) === Symbol("#x")
    @test ReactiveKernels._value_local_name(:observed) === :observed
end

@testset "A plate read only by logsumexp streams its total" begin
    N = NestedPlates
    k = prepare(N.streamed_logsumexp)
    reference(x, scale) = N.LogExpFunctions.logsumexp(scale .* x)
    for x in ([0.3, -1.2, 2.5], [-800.0, -801.0], [1.0], collect(range(-3, 3; length=50)))
        @test k(x, 0.8) ≈ reference(x, 0.8) rtol=1e-14
    end
    @test k(Float64[], 0.8) == -Inf
    @test !occursin("similar", string(code_expr(k)))
    @test N.allocated(k, [0.3, -1.2, 2.5], 0.8) == 0
    @test N.allocated(k, collect(range(-3, 3; length=50)), 0.8) == 0
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    x = [0.3, -1.2, 2.5]
    ad = prepare_ad(k, backend, x, 0.8; active=:scale)
    value, grad = ad_value_and_gradient(ad, x, 0.8)
    weights = exp.(0.8 .* x .- reference(x, 0.8))
    @test value ≈ reference(x, 0.8)
    @test grad ≈ sum(weights .* x)

    # Tied cells share the derivative as `logsumexp`'s softmax does, on every
    # LogExpFunctions version: the fold step keeps the difference at a finite
    # tie, where `LogExpFunctions.logaddexp` returns (1, 0).
    softmax_grad(x, scale) = scale .* exp.(scale .* x .- reference(x, scale))
    materialized = prepare(N.materialized_logsumexp)
    for tied in ([0.5, 0.5], [0.0, 0.0, 0.0], [1.0, -2.0, 1.0])
        value, grad = ad_value_and_gradient(
            prepare_ad(k, backend, tied, 0.8; active=:x), tied, 0.8)
        @test value ≈ reference(tied, 0.8)
        @test grad ≈ softmax_grad(tied, 0.8)
        # LogExpFunctions keeps tie derivatives in `logsumexp` from 1.0.2
        # (JuliaStats/LogExpFunctions.jl#129); 0.3 returns them to one element.
        value, grad = ad_value_and_gradient(
            prepare_ad(materialized, backend, tied, 0.8; active=:x), tied, 0.8)
        @test value ≈ reference(tied, 0.8)
        if pkgversion(N.LogExpFunctions) >= v"1.0.2"
            @test grad ≈ softmax_grad(tied, 0.8)
        else
            @test_broken grad ≈ softmax_grad(tied, 0.8)
        end
    end
    for (a, b) in ((0.3, 0.3), (0.3, -1.2), (-1.2, 0.3), (Inf, Inf), (-Inf, -Inf),
                   (Inf, -Inf), (-Inf, Inf), (-Inf, 0.3), (0.3, Inf), (NaN, 0.3),
                   (0.3, NaN), (NaN, Inf), (-Inf, NaN))
        @test isequal(ReactiveKernels._tie_exact_logaddexp(a, b),
                      N.LogExpFunctions.logaddexp(a, b))
    end
    for T in (Float32, Float64), (a, b) in ((-Inf, -0.0), (-Inf, Inf), (-Inf, -Inf),
            (Inf, Inf), (-Inf, NaN), (0.0, NaN), (0.0, -40.0), (-800.0, -800.0))
        total = ReactiveKernels._plate_total_add(N.LogExpFunctions.logsumexp, T(a), T(b))
        @test isapprox(total, N.LogExpFunctions.logaddexp(T(a), T(b)); nans=true)
    end

    shadowed = prepare(N.ShadowedFold.shadowed_logsumexp)
    @test shadowed([0.3, -1.2, 2.5]) ≈ 2 * (0.3 - 1.2 + 2.5)
end

# A body with two or more top-level plates runs each plate's loop as a program
# of its own (`_PlateProgram`): compiled into one function, only the first of
# several large loops vectorized (snag `sampler-type-dif-ea945700`). A body
# with one plate keeps its loop inline. Values, pointwise outputs and native
# Reverse gradients are those of the inline lowering, which AD differentiates;
# a plate whose domain is empty calls no program (RK 0.1.114).
module PlatePrograms
using ReactiveKernels
@kernel two_plates(x::Vector{Float64}, y::Vector{Float64}, a::Float64, b::Float64) = begin
    first_cells = plate(x) do xi
        -0.5 * (xi - a)^2
    end
    second_cells = plate(y) do yi
        -0.5 * (yi - b)^2 - log(2.0)
    end
    total::Float64 = sum(first_cells) + sum(second_cells)
    return total
end
@kernel one_plate(x::Vector{Float64}, a::Float64) = begin
    cells = plate(x) do xi
        -0.5 * (xi - a)^2
    end
    total::Float64 = sum(cells)
    return total
end
end

@testset "a body of several plates runs each loop as a program of its own" begin
    P = PlatePrograms
    RK = ReactiveKernels
    programs(ex) = ex isa RK._PlateProgram ? 1 + programs(ex.ast) :
        ex isa Expr ? sum(programs, ex.args; init = 0) : 0
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = collect(range(-1.0, 2.0; length = 7))
    y = collect(range(0.5, 3.0; length = 5))
    reference(x, y, a, b) = sum(-0.5 .* (x .- a) .^ 2) + sum(-0.5 .* (y .- b) .^ 2 .- log(2.0))
    k = prepare(P.two_plates; have = (:x, :y, :a, :b))
    @test programs(code_expr(k)) == 2
    one = prepare(P.one_plate; have = (:x, :a))
    @test programs(code_expr(one)) == 1
    # The retained boundary is preparation metadata; ordinary execution
    # still compiles the lone plate inline.
    native = one.f isa RK._ArrayFunction ? one.f.native : one.f
    calls(ex) = ex isa RK._PlateCall ? 1 :
        ex isa Expr ? sum(calls, ex.args; init = 0) : 0
    @test calls(RK._program_expression(native)) == 0
    @test k(x, y, 0.3, 1.1) ≈ reference(x, y, 0.3, 1.1)
    # The printed program is the code that runs, each plate's loop included.
    @test NestedPlates.head_count(code_expr(k), :for) == 2
    ad = prepare_ad(k, backend, x, y, 0.3, 1.1; active = (:a, :b))
    value, gradient = ReactiveKernels.ad_value_and_gradient(ad, x, y, 0.3, 1.1)
    @test value ≈ reference(x, y, 0.3, 1.1)
    @test collect(gradient) ≈ [sum(x .- 0.3), sum(y .- 1.1)]
    # Bound data, and a pointwise output the body returns beside a total.
    bound = prepare(P.two_plates; have = (:x, :y, :a, :b), bound = (; x, y))
    @test bound(0.3, 1.1) ≈ reference(x, y, 0.3, 1.1)
    pointwise = prepare(P.two_plates; have = (:x, :y, :a, :b), want = (:first_cells, :total))
    cells, total = pointwise(x, y, 0.3, 1.1)
    @test cells ≈ -0.5 .* (x .- 0.3) .^ 2
    @test total ≈ reference(x, y, 0.3, 1.1)
    # Empty domains.
    @test k(Float64[], Float64[], 0.3, 1.1) == 0.0
    @test k(Float64[], y, 0.3, 1.1) ≈ reference(Float64[], y, 0.3, 1.1)
    empty_ad = prepare_ad(k, backend, Float64[], y, 0.3, 1.1; active = (:a, :b))
    value, gradient = ReactiveKernels.ad_value_and_gradient(empty_ad, Float64[], y, 0.3, 1.1)
    @test value ≈ reference(Float64[], y, 0.3, 1.1)
    @test collect(gradient) ≈ [0.0, sum(y .- 1.1)]
end

# A named-tuple field's or a keyword's name is a label, neither read nor bound by
# a plate program. Counted as an assignment, a cell's `(location = m, scale = s)`
# made `location` a result of the program whenever the rest of the body also named
# it, and the program's return raised `UndefVarError` (an RKPPL `:observations`
# query over a ragged plate, todo `0xiwc52`).
@testset "a label in a plate's cell is no name of the plate program" begin
    RK = ReactiveKernels
    block(statement) = RK._plate_block(Expr(:block, statement))
    function programs(ast)
        found = RK._PlateProgram[]
        visit(node) = node isa RK._PlateProgram ? push!(found, node) :
            node isa Expr && foreach(visit, node.args)
        visit(RK._extract_plate_programs(ast))
        found
    end
    compiled(program) = Core.eval(@__MODULE__, program.ast)
    parameters(program) = program.ast.args[1].args

    # The same field in two plates and after them: only the assigned name returns.
    labelled = programs(Expr(:function, Expr(:tuple, :x, :y), Expr(:block,
        block(:(first_fields = (location = x, scale = y))),
        block(:(second_fields = (location = y, scale = x))),
        :(return (location = first_fields.location, scale = second_fields.scale)))))
    @test length(labelled) == 2
    @test parameters(first(labelled)) == [:x, :y]
    @test Base.invokelatest(compiled(first(labelled)), 1.0, 2.0) == (location = 1.0, scale = 2.0)
    @test parameters(last(labelled)) == [:y, :x]
    @test Base.invokelatest(compiled(last(labelled)), 2.0, 1.0) == (location = 2.0, scale = 1.0)

    # A variable of that name is still one: bound by the first plate, it leaves
    # that program as its result and enters the second as an argument.
    variable = programs(Expr(:function, Expr(:tuple, :x, :y), Expr(:block,
        block(:(location = x + y)),
        block(:(fields = (location = location, scale = x))),
        :(return (location, fields)))))
    @test parameters(first(variable)) == [:x, :y]
    @test Base.invokelatest(compiled(first(variable)), 1.0, 2.0) == 3.0
    @test parameters(last(variable)) == [:location, :x]
    @test Base.invokelatest(compiled(last(variable)), 3.0, 1.0) == (location = 3.0, scale = 1.0)

    # A label before a plate does not bind the name that plate assigns: the later
    # program computes `location` and takes no such argument.
    ordered = programs(Expr(:function, Expr(:tuple, :x, :y), Expr(:block,
        block(:(fields = (location = x, scale = y))),
        block(:(location = y + 1.0)),
        :(return (fields, location)))))
    @test parameters(last(ordered)) == [:y]
    @test Base.invokelatest(compiled(last(ordered)), 2.0) == 3.0

    # A keyword's name bound later in the body is not read by the plate before it.
    keyword = programs(Expr(:function, Expr(:tuple, :x, :y), Expr(:block,
        block(:(cells = hypot(x; scale = y))),
        block(:(others = y)),
        :(scale = cells + others),
        :(return scale))))
    @test sort(parameters(first(keyword))) == [:x, :y]
end
