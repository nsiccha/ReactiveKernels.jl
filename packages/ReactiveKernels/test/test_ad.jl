using DifferentiationInterface
import Enzyme
import LinearAlgebra
using InteractiveUtils: code_llvm
using ReactiveKernelsDistributionKernels.DistributionKernelSources: bernoulli
import ReactiveKernelsDistributionKernels.DistributionKernelSources as BoundaryLaws
import SpecialFunctions

include("test_authored_plate_chains_ad.jl")
include("test_plate_fusion_reconvergence_ad.jl")
include("test_scan_plate_ad.jl")
include("test_scan_strip_refill_ad.jl")
include("test_scan_terminal_minima_ad.jl")
include("test_scan_slice_demand_ad.jl")
include("test_plate_consumer_native_ad.jl")
include("test_uninferred_plate_operand_ad.jl")
include("test_native_concat_ad.jl")
include("test_ad_bound_operand_counts.jl")
include("test_ad_tangent_operators.jl")
include("test_ad_accumulation.jl")
include("test_prepared_callback_ad.jl")
include("test_lazy_arm_child_ad.jl")
include("test_ad_retained_outputs.jl")
include("test_ad_constant_ports.jl")
include("test_ad_warm.jl")
include("test_ad_atomic_shadows.jl")
include("test_derivative_stability.jl")
include("test_ad_cost_profile.jl")
include("test_ad_structured_buffers.jl")
include("test_ad_scalar_storage.jl")
include("test_ad_structured_aliases.jl")
include("test_ad_named_storage.jl")
include("test_ad_pullback_aliases.jl")
include("test_ad_calls_not_inlined.jl")
include("test_ad_guarded_read_pullback.jl")

const TEST_AD_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Wide-splat regression closures, evaluated once at file scope (world-safe:
# no eval happens inside the testset body). Forty distinct one-input lanes
# plus one 40-input fused sum, mirroring the memo joint's 43-argument
# log-Jacobian (snag `joint-decl-memo-9642bb45`).
const _WIDE_SPLAT_LANES = [
    Core.eval(@__MODULE__, :(v -> sum(v) + $(Float64(i)))) for i in 1:40
]
const _WIDE_SPLAT_SUM = let names = [Symbol(:w_, i) for i in 1:40]
    Core.eval(@__MODULE__, Expr(:->, Expr(:tuple, names...),
        Expr(:call, :+, names...)))
end
# A 33-input fused op mixing one constant array with 32 active lanes, summed
# pairwise so the closure body itself never splats (snag
# `rkppl-module-cal-79cad594`).
const _WIDE_MIXED_SUM = let names = [Symbol(:m_, i) for i in 1:32]
    Core.eval(@__MODULE__, Expr(:->, Expr(:tuple, :data, names...),
        foldl((a, b) -> Expr(:call, :+, a, b), names;
              init = Expr(:call, :sum, :data))))
end

_test_ad_value_gradient_allocated(prepared, gradient, q, data) =
    @allocated ad_value_and_gradient!(prepared, gradient, q, data)

_test_ad_backend_value_gradient_allocated(prepared, gradient, q, data) =
    @allocated DifferentiationInterface.value_and_gradient!(
        prepared.call, gradient, prepared.preparation, prepared.backend,
        q, DifferentiationInterface.Constant(data))

@testset "Prepared AD kernels" begin
    @testset "authored boundary, defaults, keywords, and fresh Constants" begin
        @kernel objective(q::Vector{Float64}, scale::Float64 = 1.25;
                          data::Vector{Float64}, offset::Float64 = 0.0) = begin
            density::Float64 =
                sum(q .* data) - scale * sum(abs2, q) + offset
        end

        data = [2.0, -1.0, 0.5]
        parameters = [0.3, -0.4, 0.2]
        expected = data .- 2(1.25) .* parameters

        @test ad_gradient(
            objective, TEST_AD_BACKEND, parameters;
            data, active = :q, want = :density,
        ) ≈ expected

        prepared = prepare_ad(
            objective, TEST_AD_BACKEND, parameters;
            data, active = objective.q, want = objective.density,
        )
        @test prepared isa PreparedADKernel
        @test inputs(prepared) == inputs(objective)
        @test outputs(prepared) == (objective.density,)
        @test code_expr(prepared) == code_expr(plan(objective; want = :density))
        @test occursin("active=:q", sprint(show, prepared))
        @test occursin("want=:density", sprint(show, prepared))

        # Preparation values are exemplars. Every call reconstructs Constants
        # from the current data/default/keyword values instead of retaining the
        # originals in the DI closure or preparation.
        for (newdata, newparameters, newscale, newoffset) in (
                ([1.0, 3.0, -2.0], [0.1, 0.2, -0.3], 0.75, 4.0),
                ([-0.5, 0.25, 4.0], [-0.2, 0.6, 0.4], 2.0, -3.0))
            @test ad_gradient(
                prepared, newparameters, newscale;
                data = newdata, offset = newoffset,
            ) ≈ newdata .- 2newscale .* newparameters
        end

        # The combined prepared boundary reuses the same active ordering and
        # freshly rebound Constant data, while writing into caller-owned
        # gradient storage.
        changed_data = [1.5, -2.0, 0.25]
        changed_parameters = [-0.1, 0.4, 0.8]
        changed_scale = 0.6
        changed_offset = -1.25
        destination = fill(NaN, length(changed_parameters))
        value, returned_gradient = ad_value_and_gradient!(
            prepared, destination, changed_parameters, changed_scale;
            data = changed_data, offset = changed_offset,
        )
        @test value ≈ sum(changed_parameters .* changed_data) -
              changed_scale * sum(abs2, changed_parameters) + changed_offset
        @test returned_gradient === destination
        @test destination ≈
              changed_data .- 2changed_scale .* changed_parameters

        @test_throws UndefKeywordError prepare_ad(
            objective, TEST_AD_BACKEND, parameters;
            data, active = :q,
        )
        @test_throws ArgumentError prepare_ad(
            objective, TEST_AD_BACKEND, parameters;
            data, active = :missing, want = :density,
        )
    end

    @testset "low-level positional boundary" begin
        graph = Graph()
        observed = value!(graph, :observed, Bool)
        logit = value!(graph, :logit, Float64)
        density = value!(graph, :density, Float64)
        add!(graph, (observed, logit) => density,
             (y, z) -> (y ? z : zero(z)) - log1p(exp(z)))
        kernel = prepare(graph; have = (observed, logit), want = density)

        gradient = ad_gradient(
            kernel, TEST_AD_BACKEND, true, 0.4; active = :logit)
        @test gradient ≈ 1 - inv(1 + exp(-0.4))

        prepared = prepare_ad(
            kernel, TEST_AD_BACKEND, true, 0.4; active = :logit)
        @test ad_gradient(prepared, false, -0.7) ≈
              -inv(1 + exp(0.7))
        @test_throws ArgumentError ad_gradient(
            kernel, TEST_AD_BACKEND, true, 0.4;
            active = :logit, unsupported = 1,
        )
    end

    @testset "wide fused closure differentiates past the 1.12 splat cliff" begin
        # Julia 1.12 inference refuses to unsplat a forwarded tuple of more
        # than 32 elements into a fixed-arity callee (snag
        # `joint-decl-memo-9642bb45`): the memo joint's 43-argument
        # log-Jacobian devolved to dynamic `jl_apply_generic` dispatch and
        # Enzyme aborted the gradient. `_kernel_source_call` forwards
        # positionally, so a 40-input fused closure differentiates on every
        # version. One vector HAVE keeps the top-level boundary narrow (the
        # memo shape); the width lives only in the fused op's inputs.
        graph = Graph()
        q = value!(graph, :q, Vector{Float64})
        lanes = [value!(graph, Symbol(:w_, i), Float64) for i in 1:40]
        for (lane, shift) in zip(lanes, _WIDE_SPLAT_LANES)
            add!(graph, (q,) => lane, shift)
        end
        total = value!(graph, :total, Float64)
        add!(graph, Tuple(lanes) => total,
            ReactiveKernels._KernelSourceOp(
                Val(:wide_splat_regression), Val(:fused), _WIDE_SPLAT_SUM))
        kernel = prepare(graph; have = (q,), want = total)
        # 40 lanes plus the wide op, all surviving preparation: a future
        # pass must not silently shrink the fused call below the cliff.
        @test length(kernel.callables) == 41
        point = fill(0.25, 40)
        @test kernel(point) ≈ 0.25 * 40^2 + 40 * 41 / 2
        # Static-dispatch pin (fast; the memo e2e covers Enzyme end to
        # end): pre-fix, 1.12 emitted `jl_apply_generic` for this call and
        # Enzyme aborted the gradient.
        op = only(
            r.op for r in kernel.lowered_recipes if r.op isa ReactiveKernels._KernelSourceOp)
        llvm = sprint(code_llvm, ReactiveKernels._kernel_source_call,
            Tuple{typeof(op),ntuple(_ -> Float64, 40)...})
        @test !occursin("jl_apply_generic", llvm)
    end

    @testset "wide fused op mixing a constant array with active lanes" begin
        # Julia's inliner rewrites an `args...` splat into a direct call only
        # up to 32 elements; the op's own entry call splatted its arguments,
        # so a 33-input op stayed a dynamic `Core._apply_iterate` whose
        # argument tuple held the constant `data` next to active lanes, and
        # reverse mode failed with `EnzymeRuntimeActivityError` (snag
        # `rkppl-module-cal-79cad594`; a 32-argument module call over a bound
        # data vector).
        graph = Graph()
        q = value!(graph, :q, Vector{Float64})
        data = value!(graph, :data, Vector{Float64})
        lanes = [value!(graph, Symbol(:m_, i), Float64) for i in 1:32]
        for (lane, shift) in zip(lanes, _WIDE_SPLAT_LANES)
            add!(graph, (q,) => lane, shift)
        end
        total = value!(graph, :total, Float64)
        add!(graph, (data, lanes...) => total,
            ReactiveKernels._KernelSourceOp(
                Val(:wide_mixed_regression), Val(:fused), _WIDE_MIXED_SUM))
        kernel = prepare(graph; have = (q, data), want = total)
        point = [0.25, -0.5, 1.0]
        observed = [1.0, 2.0, 3.0]
        expected_value = sum(observed) + 32 * sum(point) + 32 * 33 / 2
        @test kernel(point, observed) ≈ expected_value
        @test ad_gradient(kernel, TEST_AD_BACKEND, point, observed;
                          active = :q) ≈ fill(32.0, 3)
        prepared = prepare_ad(kernel, TEST_AD_BACKEND, point, observed;
                              active = :q)
        destination = fill(NaN, 3)
        value, _ = ad_value_and_gradient!(
            prepared, destination, point, observed)
        @test value ≈ expected_value
        @test destination ≈ fill(32.0, 3)
        # The op's entry call itself forwards statically.
        op = only(
            r.op for r in kernel.lowered_recipes if r.op isa ReactiveKernels._KernelSourceOp)
        llvm = sprint(code_llvm, op,
            Tuple{Vector{Float64},ntuple(_ -> Float64, 32)...})
        @test !occursin("jl_f__apply_iterate", llvm)
        @test !occursin("jl_apply_generic", llvm)
    end

    @testset "multiple active ports share one structured reverse pass" begin
        @kernel multi_active_objective(
                alpha::Vector{Float64}, beta::Vector{Float64},
                data::Vector{Float64}; offset::Float64 = 0.0) = begin
            objective::Float64 =
                sum(abs2, alpha) + sum(beta .* data) + offset
        end

        alpha = [0.3, -0.4, 0.2]
        beta = [-0.1, 0.7, 0.5]
        data = [2.0, -1.0, 0.5]
        expected = (copy(data), 2 .* alpha)

        # The selector order, not authored HAVE order, defines the structured
        # point and returned cotangent order.
        one_shot = ad_gradient(
            multi_active_objective, TEST_AD_BACKEND, alpha, beta, data;
            active = (:beta, :alpha), want = :objective,
        )
        @test one_shot isa Tuple
        @test one_shot[1] ≈ expected[1]
        @test one_shot[2] ≈ expected[2]

        prepared = prepare_ad(
            multi_active_objective, TEST_AD_BACKEND, alpha, beta, data;
            active = (multi_active_objective.beta,
                      multi_active_objective.alpha),
            want = :objective,
        )
        @test typeof(prepared).parameters[1] == (2, 1)
        @test occursin("active=(:beta, :alpha)", sprint(show, prepared))

        changed_alpha = [-0.2, 0.6, 0.4]
        changed_beta = [0.8, -0.3, 0.1]
        changed_data = [-0.5, 0.25, 3.0]
        value, gradient = ad_value_and_gradient(
            prepared, changed_alpha, changed_beta, changed_data; offset = 1.5)
        @test value ≈ sum(abs2, changed_alpha) +
              sum(changed_beta .* changed_data) + 1.5
        @test gradient[1] ≈ changed_data
        @test gradient[2] ≈ 2 .* changed_alpha

        destinations = (similar(changed_beta), similar(changed_alpha))
        inplace_value, returned = ad_value_and_gradient!(
            prepared, destinations,
            changed_alpha, changed_beta, changed_data; offset = 1.5)
        @test inplace_value ≈ value
        @test returned === destinations
        @test destinations[1] ≈ gradient[1]
        @test destinations[2] ≈ gradient[2]

        # An explicit one-element tuple deliberately preserves a one-tuple
        # result, while the historical scalar selector stays unwrapped.
        singleton = ad_gradient(
            multi_active_objective, TEST_AD_BACKEND, alpha, beta, data;
            active = (:alpha,), want = :objective)
        @test singleton isa Tuple
        @test only(singleton) ≈ 2 .* alpha
        @test ad_gradient(
            multi_active_objective, TEST_AD_BACKEND, alpha, beta, data;
            active = :alpha, want = :objective) ≈ 2 .* alpha

        @test_throws ArgumentError prepare_ad(
            multi_active_objective, TEST_AD_BACKEND, alpha, beta, data;
            active = (), want = :objective)
        @test_throws ArgumentError prepare_ad(
            multi_active_objective, TEST_AD_BACKEND, alpha, beta, data;
            active = (:alpha, :alpha), want = :objective)

        # Heterogeneous active storage (the GLM beta+dispersion shape) is
        # normalized internally without changing the public scalar cotangent.
        @kernel mixed_active_objective(
                coefficients::Vector{Float64}, dispersion::Float64) = begin
            objective::Float64 =
                sum(abs2, coefficients) + dispersion^2
        end
        coefficients = [0.2, -0.5]
        dispersion = 1.7
        mixed = prepare_ad(
            mixed_active_objective, TEST_AD_BACKEND,
            coefficients, dispersion;
            active = (:coefficients, :dispersion), want = :objective)
        mixed_value, mixed_gradient = ad_value_and_gradient(
            mixed, coefficients, dispersion)
        @test mixed_value ≈ sum(abs2, coefficients) + dispersion^2
        @test mixed_gradient[1] ≈ 2 .* coefficients
        @test mixed_gradient[2] ≈ 2dispersion
        mixed_destination = (similar(coefficients), Ref(NaN))
        _, mixed_returned = ad_value_and_gradient!(
            mixed, mixed_destination, coefficients, dispersion)
        @test mixed_returned === mixed_destination
        @test mixed_destination[1] ≈ mixed_gradient[1]
        @test mixed_destination[2][] ≈ mixed_gradient[2]

        # Pullback preparation shares the same ordered multi-active point and
        # restores scalar cotangents at the public boundary.
        mixed_pullback = prepare_ad_pullback(
            mixed_active_objective, TEST_AD_BACKEND, 1.0,
            coefficients, dispersion;
            active = (:coefficients, :dispersion), want = :objective)
        pullback_value, mixed_cotangent = ad_value_and_pullback(
            mixed_pullback, 1.0, coefficients, dispersion)
        @test pullback_value ≈ mixed_value
        @test mixed_cotangent[1] ≈ mixed_gradient[1]
        @test mixed_cotangent[2] ≈ mixed_gradient[2]
        cotangent_destination = (similar(coefficients), Ref(NaN))
        _, returned_cotangent = ad_value_and_pullback!(
            mixed_pullback, cotangent_destination, 1.0,
            coefficients, dispersion)
        @test returned_cotangent === cotangent_destination
        @test cotangent_destination[1] ≈ mixed_gradient[1]
        @test cotangent_destination[2][] ≈ mixed_gradient[2]
    end

    @testset "active dependency boundary" begin
        function boundary_kernel(kind)
            graph = Graph()
            q = value!(graph, :unconstrained, Vector{Float64})
            middle = value!(graph, :middle, Vector{Float64})
            buffer = value!(graph, :derived_buffer, Vector{Float64})
            density = value!(graph, :density, Float64)
            add!(graph, q => middle, copy)
            if kind === :direct
                add!(graph, q => buffer, copy)
            else
                add!(graph, middle => buffer, copy)
            end
            add!(graph, buffer => density, sum)
            prepare(graph; have = (q, buffer), want = density)
        end

        for kind in (:direct, :transitive)
            error = try
                prepare_ad(
                    boundary_kernel(kind), TEST_AD_BACKEND,
                    [1.0, 2.0], [1.0, 2.0]; active = :unconstrained,
                )
                nothing
            catch exception
                exception
            end
            @test error isa ArgumentError
            @test occursin(":derived_buffer", sprint(showerror, error))
            @test occursin("transitively downstream", sprint(showerror, error))
            @test occursin("Constant", sprint(showerror, error))
        end

        # A selected active port may itself be graph-derived from an inactive
        # root: the inactive root is upstream, so treating its current boundary
        # value as Constant severs no active dependency.
        graph = Graph()
        root = value!(graph, :root, Float64)
        active = value!(graph, :active_derived, Float64)
        density = value!(graph, :density, Float64)
        add!(graph, root => active, exp)
        add!(graph, (root, active) => density, (r, q) -> r + q^2)
        kernel = prepare(graph; have = (root, active), want = density)
        @test ad_gradient(
            kernel, TEST_AD_BACKEND, 3.0, 2.0;
            active = :active_derived,
        ) ≈ 4.0

        # Determined means computable, not reachable. A graph that holds two
        # coordinates of one quantity links its inputs through recipes that
        # need both: `second_part` is reachable from `first_part`, and no
        # recipe computes it without reading it. Each stays an input of its
        # own beside the other.
        graph = Graph()
        first_part = value!(graph, :first_part, Float64)
        second_part = value!(graph, :second_part, Float64)
        whole = value!(graph, :whole, Float64)
        share = value!(graph, :share, Float64)
        density = value!(graph, :density, Float64)
        add!(graph, (first_part, second_part) => whole, +)
        add!(graph, (first_part, whole) => share, /)
        add!(graph, (whole, share) => second_part, (w, s) -> w * (1 - s))
        add!(graph, (first_part, second_part) => density, (p, q) -> p^2 * q)
        kernel = prepare(graph; have = (first_part, second_part), want = density)
        @test ad_gradient(kernel, TEST_AD_BACKEND, 2.0, 3.0; active = :first_part) ≈ 12.0
        @test ad_gradient(kernel, TEST_AD_BACKEND, 2.0, 3.0; active = :second_part) ≈ 4.0
    end

    # The laws hold such graphs. A Beta law knows its mean and precision
    # (`precision = a + b`, `b = precision * (1 - mu)`), a Gamma law its mean
    # (`rate = shape / mu`, `mu = shape / rate`), and a location-scale law
    # inverts its standardization (`x = location + scale * z`). One natural
    # parameter is differentiated with the other held constant, and a scale
    # with the observations held constant, which is the ordinary case. A
    # parameter beside its own logarithm stays refused: either determines the
    # other.
    @testset "a law's parameter is active beside its other inputs" begin
        digamma = SpecialFunctions.digamma
        function gradient(law, have, inputs, active)
            kernel = plate(getproperty(law, :logpdf); have, want = :logpdf,
                batched = (first(have),))
            arguments = map(name -> getproperty(inputs, name), have)
            prepared = prepare_ad(kernel, TEST_AD_BACKEND, arguments...; active)
            ad_gradient(prepared, arguments...)
        end
        refused(law, have, inputs, active) = try
            gradient(law, have, inputs, active)
            ""
        catch exception
            exception isa ArgumentError || rethrow()
            sprint(showerror, exception)
        end

        x = [0.2, 0.55, 0.7, 0.35]
        a, b = 2.5, 1.5
        @test gradient(BoundaryLaws.beta, (:x, :a, :b), (; x, a, b), :a) ≈
              sum(log, x) - 4 * digamma(a) + 4 * digamma(a + b)
        @test gradient(BoundaryLaws.beta, (:x, :a, :b), (; x, a, b), :b) ≈
              sum(log1p, -x) - 4 * digamma(b) + 4 * digamma(a + b)

        y = [0.4, 1.3, 2.2, 0.9]
        shape, rate = 2.5, 1.7
        @test gradient(BoundaryLaws.gamma, (:x, :shape, :rate), (; x = y, shape, rate), :shape) ≈
              sum(log, y) + 4 * log(rate) - 4 * digamma(shape)
        @test gradient(BoundaryLaws.gamma, (:x, :shape, :rate), (; x = y, shape, rate), :rate) ≈
              4 * shape / rate - sum(y)

        counts = [0, 3, 5, 2]
        n, alpha, beta = 5, 1.4, 2.3
        @test gradient(BoundaryLaws.beta_binomial, (:observed, :n, :alpha, :beta),
                  (; observed = counts, n, alpha, beta), :alpha) ≈
              sum(digamma, counts .+ alpha) - 4 * digamma(n + alpha + beta) -
              4 * digamma(alpha) + 4 * digamma(alpha + beta)

        # The observation of a location-scale law is reachable from its scale
        # through the inverse of the standardization, and not computable
        # without the observation itself.
        r = [0.4, -1.3, 0.7, 2.2]
        location, scale = 0.3, 1.2
        @test gradient(BoundaryLaws.normal, (:x, :location, :scale), (; x = r, location, scale), :scale) ≈
              sum(@. -1 / scale + (r - location)^2 / scale^3)
        @test gradient(BoundaryLaws.cauchy, (:x, :location, :scale), (; x = r, location, scale), :scale) ≈
              sum(@. -1 / scale + 2 * (r - location)^2 /
                  (scale^3 * (1 + ((r - location) / scale)^2)))

        both = (; x = r, location, scale, log_scale = log(scale))
        message = refused(BoundaryLaws.normal, (:x, :location, :scale, :log_scale), both, :scale)
        @test occursin(":log_scale", message) && occursin("transitively downstream", message)
        message = refused(BoundaryLaws.normal, (:x, :location, :scale, :log_scale), both, :log_scale)
        @test occursin(":scale", message) && occursin("transitively downstream", message)
        message = refused(BoundaryLaws.gamma, (:x, :shape, :rate, :log_rate),
            (; x = y, shape, rate, log_rate = log(rate)), :rate)
        @test occursin(":log_rate", message) && occursin("transitively downstream", message)
    end

    @testset "structured active storage and prepared reverse pullbacks" begin
        parameter_type = NamedTuple{
            (:location, :effects),Tuple{Float64,Vector{Float64}}}
        graph = Graph()
        parameters = value!(graph, :parameters, parameter_type)
        scale = value!(graph, :scale, Float64)
        objective = value!(graph, :objective, Float64)
        add!(graph, (parameters, scale) => objective,
             (p, s) -> p.location^2 + s * sum(abs2, p.effects))
        structured = prepare(
            graph; have = (parameters, scale), want = objective)

        point = (; location = 1.5, effects = [0.25, -0.5, 0.75])
        gradient = ad_gradient(
            structured, TEST_AD_BACKEND, point, 2.0;
            active = :parameters)
        @test gradient isa NamedTuple
        @test keys(gradient) == keys(point)
        @test gradient.location ≈ 3.0
        @test gradient.effects ≈ 4 .* point.effects

        prepared_gradient = prepare_ad(
            structured, TEST_AD_BACKEND, point, 2.0;
            active = :parameters)
        changed = (; location = -0.75, effects = [1.0, -2.0, 0.5])
        changed_gradient = ad_gradient(prepared_gradient, changed, 0.25)
        @test changed_gradient.location ≈ -1.5
        @test changed_gradient.effects ≈ 0.5 .* changed.effects
        changed_value, combined_gradient = ad_value_and_gradient(
            prepared_gradient, changed, 0.25)
        @test changed_value ≈
            changed.location^2 + 0.25 * sum(abs2, changed.effects)
        @test combined_gradient == changed_gradient
        @test code_expr(prepared_gradient) === code_expr(structured)

        vector_graph = Graph()
        x = value!(vector_graph, :x, Vector{Float64})
        data = value!(vector_graph, :data, Vector{Float64})
        pointwise = value!(vector_graph, :pointwise, Vector{Float64})
        add!(vector_graph, (x, data) => pointwise,
             (q, d) -> q .^ 2 .+ q .* d)
        vector_kernel = prepare(
            vector_graph; have = (x, data), want = pointwise)
        q = [0.2, -0.4, 0.7]
        observed = [1.5, -0.5, 0.25]
        seed = [1.0, -2.0, 0.5]
        expected = seed .* (2 .* q .+ observed)

        @test_throws ArgumentError prepare_ad(
            vector_kernel, TEST_AD_BACKEND, q, observed; active = :x)
        @test ad_pullback(
            vector_kernel, TEST_AD_BACKEND, seed, q, observed;
            active = :x) ≈ expected

        prepared_pullback = prepare_ad_pullback(
            vector_kernel, TEST_AD_BACKEND, seed, q, observed;
            active = :x)
        @test prepared_pullback isa PreparedADPullback
        @test inputs(prepared_pullback) == inputs(vector_kernel)
        @test outputs(prepared_pullback) == outputs(vector_kernel)
        @test code_expr(prepared_pullback) === code_expr(vector_kernel)
        @test occursin("active=:x", sprint(show, prepared_pullback))
        @test occursin("want=:pointwise", sprint(show, prepared_pullback))
        @test ad_pullback(prepared_pullback, seed, q, observed) ≈ expected

        q2 = [-0.1, 0.8, 0.4]
        observed2 = [0.3, -1.0, 2.0]
        seed2 = [-0.5, 1.25, 2.0]
        value2, pullback2 = ad_value_and_pullback(
            prepared_pullback, seed2, q2, observed2)
        @test value2 ≈ q2 .^ 2 .+ q2 .* observed2
        @test pullback2 ≈ seed2 .* (2 .* q2 .+ observed2)

        destination = fill(NaN, length(q2))
        value3, returned = ad_value_and_pullback!(
            prepared_pullback, destination, seed2, q2, observed2)
        @test value3 ≈ value2
        @test returned === destination
        @test destination ≈ pullback2
    end

    @testset "invalid and aliased boundaries fail loudly" begin
        graph = Graph()
        x = value!(graph, :x, Float64)
        y = value!(graph, :y, Float64)
        z = value!(graph, :z, Float64)
        add!(graph, x => (y, z), t -> (t, t^2))
        multi = prepare(graph; have = x, want = (y, z))
        @test_throws ArgumentError prepare_ad(
            multi, TEST_AD_BACKEND, 1.0; active = :x)

        int_graph = Graph()
        count = value!(int_graph, :count, Int)
        integer_objective = value!(int_graph, :objective, Float64)
        add!(int_graph, count => integer_objective, Float64)
        @test_throws ArgumentError prepare_ad(
            prepare(int_graph; have = count, want = integer_objective),
            TEST_AD_BACKEND, 2; active = :count,
        )

        alias_graph = Graph()
        q = value!(alias_graph, :q, Float64)
        q_alias = value!(alias_graph, :q_alias, Float64)
        density = value!(alias_graph, :density, Float64)
        alias_graph.aliases[q_alias.id] = q.id
        add!(alias_graph, q => density, abs2)
        alias_spec = KernelSpec(
            alias_graph,
            Dict{Symbol,Value}(
                :q => q, :q_alias => q_alias, :density => density,
            ),
            [:q, :q_alias, :density], [:q, :q_alias], [:density],
        )
        # Distinct default names now retain their supplied slots; both names
        # select the same mathematical derivative (runtime alias contract).
        alias_ad = prepare_ad(alias_spec, TEST_AD_BACKEND, 1.0, 1.0;
            active = :q_alias, want = :density)
        @test ad_gradient(alias_ad, 1.0, 1.0) ≈ 2.0
        @test_throws ArgumentError ad_gradient(alias_ad, 1.0, 2.0)

        @kernel multiple_wants(q::Float64) = begin
            first::Float64 = q^2
            second::Float64 = q^3
        end
        @test ad_gradient(
            multiple_wants, TEST_AD_BACKEND, 2.0;
            active = :q, want = :second,
        ) ≈ 12.0
        @test_throws ArgumentError prepare_ad(
            multiple_wants, TEST_AD_BACKEND, 2.0;
            active = :q, want = (:first, :second),
        )

        # Type annotations are optional authoring metadata. An abstractly typed
        # output is validated against the exemplar result at preparation.
        @kernel untyped_square(q) = q^2
        @test ad_gradient(
            untyped_square, TEST_AD_BACKEND, 3.0;
            active = :q, want = :untyped_square,
        ) ≈ 6.0
    end

    @testset "authored plate AD reuses the inspectable primal body" begin
        @kernel plate_objective(q::Vector{Float64},
                                data::Vector{Float64}) = begin
            pointwise = plate(q, data) do qi, di
                score::Float64 = qi * di - 0.5 * qi^2
                return score
            end
            objective::Float64 = sum(pointwise)
        end

        q = [0.2, -0.4, 0.7, 0.1]
        data = [1.5, -0.5, 0.25, 2.0]
        kernel = prepare(plate_objective;
            have = (:q, :data), want = :objective)
        primal_ast = code_expr(kernel)
        @test occursin("Base.Broadcast.preprocess", string(primal_ast))
        @test !occursin("_plate_dependency_changed", string(primal_ast))

        prepared = prepare_ad(
            kernel, TEST_AD_BACKEND, q, data; active = :q)
        ad_text = string(code_expr(prepared))
        @test prepared.call isa ReactiveKernels._ADNativeKernelCall
        @test prepared.call.native === kernel.f.native
        @test prepared.call.constants === kernel.constants
        @test prepared.call.callables === kernel.callables
        @test code_expr(prepared) === primal_ast
        @test occursin("Base.Broadcast.preprocess", ad_text)
        @test !occursin("_plate_dependency_changed", ad_text)

        gradient = similar(q)
        value, returned = ad_value_and_gradient!(
            prepared, gradient, q, data)
        @test value ≈ sum(q .* data .- 0.5 .* q .^ 2)
        @test returned === gradient
        @test gradient ≈ data .- q
        _test_ad_value_gradient_allocated(prepared, gradient, q, data)
        _test_ad_backend_value_gradient_allocated(
            prepared, gradient, q, data)
        rk_allocated = _test_ad_value_gradient_allocated(
            prepared, gradient, q, data)
        backend_allocated = _test_ad_backend_value_gradient_allocated(
            prepared, gradient, q, data)
        # Julia 1.12's DI/Enzyme path currently performs bounded backend heap
        # work. The reusable RK wrapper must not add allocations beyond that
        # direct backend call; on runtimes where the backend is allocation-free,
        # this remains the original exact zero-allocation sentinel.
        @test rk_allocated <= backend_allocated
    end

    @testset "the differentiated call holds its operation tables behind one reference" begin
        # An operation that carries data, here a lazy branch with its arms,
        # makes the tables of constants and callables a by-value aggregate.
        # Handed to the backend's compiled derivative with every call, it cost
        # the gradient of a plate of one cell tens of nanoseconds more than
        # its arithmetic. The call object is one reference wider than its
        # native body, whatever the tables hold.
        @kernel guarded_objective(q::Vector{Float64}, scale::Float64) = begin
            pointwise = plate(q, scale) do qi, s
                s > 0 ? qi * s - 0.5 * qi^2 : -Inf
            end
            objective::Float64 = sum(pointwise)
        end
        kernel = prepare(guarded_objective; have = (:q, :scale), want = :objective)
        q = [0.2, -0.4, 0.7]
        prepared = prepare_ad(kernel, TEST_AD_BACKEND, q, 1.5; active = :q)
        call = prepared.call
        @test call isa ReactiveKernels._ADNativeKernelCall
        @test sizeof(typeof(call.constants)) + sizeof(typeof(call.callables)) > sizeof(Int)
        @test sizeof(typeof(call)) <= sizeof(typeof(call.native)) + sizeof(Int)
        @test ad_gradient(prepared, q, 1.5) ≈ 1.5 .- q
        @test ad_gradient(prepared, q, -1.5) == zero(q)
    end

    @testset "authored plate AD: captured enclosing parameters" begin
        # A cell's captured names enter whole as atomic operands (snag
        # rk-plate-body-ca-091ef037). Reverse mode differentiates a captured
        # active vector and a captured derived scalar exactly as the explicit
        # `Ref`/threaded spelling.
        @kernel captured_objective(q::Vector{Float64},
                                   data::Vector{Float64}) = begin
            scale::Float64 = q[1]
            pointwise = plate(eachindex(data), data) do i, di
                q[i + 1] * di * scale
            end
            objective::Float64 = sum(pointwise)
        end
        @kernel threaded_objective(q::Vector{Float64},
                                   data::Vector{Float64}) = begin
            scale::Float64 = q[1]
            pointwise = plate(eachindex(data), Ref(q), data,
                              scale) do i, qq, di, sc
                qq[i + 1] * di * sc
            end
            objective::Float64 = sum(pointwise)
        end

        q = [0.5, 0.2, -0.4, 0.7]
        data = [1.5, -0.5, 0.25]
        expected = vcat(sum(q[2:end] .* data), q[1] .* data)
        for spec in (captured_objective, threaded_objective)
            kernel = prepare(spec; have = (:q, :data), want = :objective)
            prepared = prepare_ad(
                kernel, TEST_AD_BACKEND, q, data; active = :q)
            gradient = similar(q)
            value, _ = ad_value_and_gradient!(prepared, gradient, q, data)
            @test value ≈ q[1] * sum(q[2:end] .* data)
            @test gradient ≈ expected
        end
    end

    @testset "authored plate AD: Int data-axis in a capture-recapture plate" begin
        # A likelihood plate whose axis is a data-only `Vector{Int}` sitting
        # beside a `Vector{Float64}` data array and several parameter-derived
        # scalars is the posteriordb capture-recapture / GLMM shape (M0, Mh,
        # GLMM_Poisson, seeds*). The pointwise buffer's marker used to be selected
        # by a runtime `findfirst` over the whole plate argument tuple; with the
        # Int axis inactive and the Float array a differentiation `Constant`, that
        # search stays CONDITIONALLY active for a plate wide enough that it does
        # not fold to a constant index, so plain reverse-mode Enzyme (no
        # `set_runtime_activity`, the standing config above) rejected the whole
        # gradient with an `EnzymeRuntimeActivityError`. The lowering now binds the
        # axis statically, so the derivative lowers. This width matters: a narrow
        # two- or three-argument plate folds the search away and does NOT
        # reproduce the bug, so the test mirrors the real M0 argument count.
        @kernel capture_recapture_like(u::Vector{Float64}, s::Vector{Int},
                                       lchoose::Vector{Float64}, T::Int) = begin
            u_omega::Float64 = sum(view(u, 1:1))
            u_p::Float64 = sum(view(u, 2:2))
            log_omega::Float64 = -log1p(exp(-u_omega))
            log1m_omega::Float64 = -log1p(exp(u_omega))
            logp::Float64 = -log1p(exp(-u_p))
            log1mp::Float64 = -log1p(exp(u_p))
            pointwise = plate(s, lchoose, log_omega, log1m_omega, logp, log1mp,
                              T) do si, lc, lo, l1o, lp, l1p, TT
                observed = lo + lc + si * lp + (TT - si) * l1p
                unobserved = l1o + lo
                ifelse(si > 0, observed, unobserved)
            end
            objective::Float64 = sum(pointwise)
        end

        s = [1, 0, 2, 0, 1]
        lchoose = [0.0, 0.0, 0.7, 0.0, 0.0]
        T = 3
        u = [0.1, -0.2]

        # Plain-Julia reference of the same density, differentiated by the same
        # backend on a closure that never routes through the authored-plate marker
        # path — so it also confirms the recovered gradient is correct, not merely
        # non-throwing.
        reference = let s = s, lchoose = lchoose, T = T
            function (u)
                u_omega, u_p = u[1], u[2]
                log_omega = -log1p(exp(-u_omega))
                log1m_omega = -log1p(exp(u_omega))
                logp = -log1p(exp(-u_p))
                log1mp = -log1p(exp(u_p))
                acc = zero(eltype(u))
                for i in eachindex(s)
                    observed = log_omega + lchoose[i] + s[i] * logp +
                               (T - s[i]) * log1mp
                    unobserved = log1m_omega + log_omega
                    acc += ifelse(s[i] > 0, observed, unobserved)
                end
                acc
            end
        end
        ref_value, ref_grad = DifferentiationInterface.value_and_gradient(
            reference, TEST_AD_BACKEND, u)

        kernel = prepare(capture_recapture_like;
                         have = (:u, :s, :lchoose, :T), want = :objective,
                         bound = (; s = s, lchoose = lchoose, T = T))
        prepared = prepare_ad(kernel, TEST_AD_BACKEND, u; active = :u)

        gradient = similar(u)
        value, returned = ad_value_and_gradient!(prepared, gradient, u)
        @test value ≈ ref_value
        @test returned === gradient
        @test gradient ≈ ref_grad
    end

    @testset "bound structured arrays stay outside the derivative callable" begin
        structured_objective(q, data) = sum(
            data.weights[i] * q[data.rows[i]]^2 for i in eachindex(data.rows)) +
            data.nested[2]
        @kernel structured_bound_like(q::Vector{Float64}, y::Matrix{Float64}) = begin
            data = (weights=view(y,:,1),rows=[2,1,2],nested=(view(y,:,2),0.5))
            objective::Float64 = structured_objective(q,data)
        end
        q, y = [0.3,-0.4], [1.0 4.0;2.0 5.0;3.0 6.0]
        kernel = prepare(structured_bound_like;
                         have=(:q,:y),want=:objective,bound=(;y))
        # Each array and scalar leaf crosses as its own operand (depth-first),
        # so the in-body rebuild holds no bound number.
        external, values = ReactiveKernels._externalize_bound_arrays(kernel)
        @test length(values) == 4
        @test values[1] isa SubArray && values[3] isa SubArray
        @test values[2] == [2,1,2]
        @test values[4] === 0.5
        @test external(q,values...) == kernel(q)
        unchanged, none = ReactiveKernels._externalize_bound_arrays(
            kernel;min_elements=4)
        @test unchanged === kernel && isempty(none)
        prepared = prepare_ad(kernel,TEST_AD_BACKEND,q;active=:q)
        weights, rows, nested, shift = ReactiveKernels._ad_hidden_operands(prepared)
        @test weights isa Vector && nested isa Vector
        @test weights == y[:,1] && rows == [2,1,2] && nested == y[:,2]
        @test shift === 0.5
        g = zeros(length(q))
        value,returned = ad_value_and_gradient!(prepared,g,q)
        @test value ≈ 2q[1]^2+4q[2]^2+0.5
        @test returned === g
        @test g ≈ [4q[1],8q[2]]
    end

    @testset "a bound number's value keeps the prepared derivative's type" begin
        # A structured bound value rewrites the generated body. Spelling a bound
        # number in it, the value's own leaves or a scalar beside it, made each
        # value another generated function and so another compiled derivative
        # (snag `prepare-sampler-e69f1b38`).
        numbers_objective(q, data) = begin
            total = data.pair[1] * data.pair[2]
            for i in data.rows
                total += data.weights[i] * data.law.λ * q[i]^2
            end
            total
        end
        @kernel numbers_beside_structure(q::Vector{Float64}, y::Vector{Float64},
                a::Float64, n::Int, flag::Bool) = begin
            data = (weights=y, law=a * LinearAlgebra.I, rows=Base.OneTo(n),
                    pair=(a + 1.0, flag ? 2.0 : 3.0))
            objective::Float64 = a * numbers_objective(q, data) + n
        end
        oracle(q, y, a, n, flag) = begin
            value = a * (sum(y[i] * a * q[i]^2 for i in 1:n) +
                         (a + 1.0) * (flag ? 2.0 : 3.0)) + n
            gradient = zeros(length(q))
            for i in 1:n
                gradient[i] = 2a^2 * y[i] * q[i]
            end
            value, gradient
        end
        q = [0.3, -0.4, 0.9]
        bindings = ((y=[1.0, 2.0, 3.0], a=0.25, n=3, flag=true),
                    (y=[-1.0, 4.0, 0.5], a=1.75, n=2, flag=false),
                    (y=[1.0, 2.0, 3.0], a=0.25, n=3, flag=true))
        prepared = map(bindings) do bound
            kernel = prepare(numbers_beside_structure;
                             have=(:q,:y,:a,:n,:flag), want=:objective, bound)
            prepare_ad(kernel, TEST_AD_BACKEND, q; active=:q)
        end
        @test allequal(typeof.(prepared))
        # The values reach the derivative as hidden operands, not through its type.
        hidden = ReactiveKernels._ad_hidden_operands(prepared[2])
        @test any(==(1.75), Iterators.filter(v -> v isa Number, hidden))
        @test any(==(Base.OneTo(2)), Iterators.filter(v -> v isa Base.OneTo, hidden))
        for (bound, one) in zip(bindings, prepared)
            expected, expected_gradient = oracle(q, bound.y, bound.a, bound.n, bound.flag)
            g = zeros(length(q))
            value, _ = ad_value_and_gradient!(one, g, q)
            @test value ≈ expected
            @test g ≈ expected_gradient
        end
    end

    @testset "a folded multi-field schedule beside a view-read parameter" begin
        # A data-only recipe folds to a named tuple of arrays; a parameter is
        # read through `sum(view(u, i:i))` (the PPL layout read). Crossing as
        # one structured operand, the pair failed native static activity
        # analysis (EnzymeRuntimeActivityError) although plain Enzyme
        # differentiates the same math; leaf operands cross cleanly (snag
        # `interpolated-err-41772e14`).
        schedule_reads(sched, b) = b .* sched.a .+ sched.k
        @kernel folded_schedule_like(u::Vector{Float64},
                s::Vector{@NamedTuple{a::Vector{Float64},k::Vector{Int}}}) = begin
            b::Float64 = sum(view(u, 2:2))
            sched = only(s)
            objective::Float64 = sum(schedule_reads(sched, b))
        end
        s = [(; a = [1.0, 2.0], k = [1, 2])]
        kernel = prepare(folded_schedule_like;
                         have = (:u, :s), want = :objective, bound = (; s))
        u = [0.3, 0.1]
        prepared = prepare_ad(kernel, TEST_AD_BACKEND, u; active = :u)
        @test ReactiveKernels._ad_hidden_operands(prepared) == (s[1].a, s[1].k)
        g = zeros(2)
        value, _ = ad_value_and_gradient!(prepared, g, u)
        @test value ≈ kernel(u)
        @test g ≈ [0.0, 3.0]
        @test s == [(; a = [1.0, 2.0], k = [1, 2])]
    end

    @testset "bound matrix views externalize as owning copies" begin
        # Likelihood plates over bind-time `view(y, :, j)` columns are the
        # posteriordb lotka-volterra shape: observation columns beside an
        # active trajectory. A prebuilt `SubArray` hidden operand defeats plain
        # reverse-mode Enzyme static activity analysis (the derivative unboxes
        # the parent pointer into an active slot), so preparation materializes
        # each bound view as an owning copy with identical contents; the
        # derivative then lowers exactly like the runtime-view form.
        @kernel twin_column_like(x::Vector{Float64}, y::Matrix{Float64}) = begin
            c1 = view(y, :, 1)
            c2 = view(y, :, 2)
            m::Vector{Float64} = exp.(x)
            first_pointwise = plate(c1, m) do observation, mean
                observation * mean
            end
            second_pointwise = plate(c2, m) do observation, mean
                observation * mean
            end
            objective::Float64 = sum(first_pointwise) + sum(second_pointwise)
        end

        x = [0.3, -0.4, 0.2, 0.1, -0.2]
        y = [1.0 6.0; 2.0 7.0; 3.0 8.0; 4.0 9.0; 5.0 10.0]
        # Explicit `Constant` activity: a `let`-captured matrix defeats
        # Enzyme's readonly analysis on Julia 1.12
        # (`EnzymeMutabilityException`) while passing on 1.10; the annotated
        # form differentiates the identical math on both.
        reference(x, y) = (m = exp.(x);
            sum(view(y, :, 1) .* m) + sum(view(y, :, 2) .* m))
        ref_value, ref_grad = DifferentiationInterface.value_and_gradient(
            reference, TEST_AD_BACKEND, x, DifferentiationInterface.Constant(y))

        kernel = prepare(twin_column_like;
                         have = (:x, :y), want = :objective,
                         bound = (; y = y))
        prepared = prepare_ad(kernel, TEST_AD_BACKEND, x; active = :x)
        hidden = ReactiveKernels._ad_hidden_operands(prepared)
        @test all(value -> value isa Array, hidden)
        @test hidden == (y[:, 1], y[:, 2])

        gradient = similar(x)
        value, returned = ad_value_and_gradient!(prepared, gradient, x)
        @test value ≈ ref_value
        @test returned === gradient
        @test gradient ≈ ref_grad
    end
end

if !isdefined(@__MODULE__, :AuthoredScanFixtures)
    include(joinpath(@__DIR__, "fixtures", "authored_scan.jl"))
end

@testset "authored scan plain reverse AD" begin
    spec = AuthoredScanFixtures.authored_scan_arma
    reference(q, series) = -0.5 * sum(abs2,
        AuthoredScanFixtures._authored_scan_reference(q, series))
    for series in ([0.5], sin.(1:20)), bound in ((;), (; series)),
            want in (:total, :joint)
        q = [0.2, 0.7, -0.3]
        # :joint has a second scan consumer, exercising the materialized path.
        sign = want === :total ? 1.0 : -1.0
        k = prepare(spec; bound, want)
        args = isempty(bound) ? (q, series) : (q,)
        prepared = prepare_ad(k, TEST_AD_BACKEND, args...; active = :q)
        gradient = zeros(3)
        value, returned = ad_value_and_gradient!(prepared, gradient, args...)
        @test value ≈ sign * reference(q, series)
        @test returned === gradient
        expected = map(eachindex(q)) do i
            left, right = copy(q), copy(q)
            left[i] -= 1e-5
            right[i] += 1e-5
            (reference(right, series) - reference(left, series)) / 2e-5
        end
        @test gradient ≈ sign .* expected rtol = 1e-8 atol = 1e-8
    end
end

@testset "authored scan reverse AD through captured parameters" begin
    # A step's captured names enter whole as shared operands (snag
    # rk-plate-body-ca-091ef037); Reverse differentiates them exactly as the
    # explicit `Ref` spelling.
    @kernel captured_scan_objective(q::Vector{Float64},
                                    series::Vector{Float64}) = begin
        decay::Float64 = q[1]
        trajectory = scan(series; init = 0.0) do carry, x
            next = decay * carry + q[2] * x
            (next, next)
        end
        total::Float64 = sum(trajectory)
    end
    @kernel reffed_scan_objective(q::Vector{Float64},
                                  series::Vector{Float64}) = begin
        decay::Float64 = q[1]
        trajectory = scan(series, Ref(q), Ref(decay);
                          init = 0.0) do carry, x, qq, d
            next = d * carry + qq[2] * x
            (next, next)
        end
        total::Float64 = sum(trajectory)
    end
    reference(q, series) = sum(accumulate(
        (carry, x) -> q[1] * carry + q[2] * x, series; init = 0.0))
    q = [0.6, 1.5]
    series = [0.5, -1.0, 2.0, 0.25]
    expected = map(eachindex(q)) do i
        left, right = copy(q), copy(q)
        left[i] -= 1e-6
        right[i] += 1e-6
        (reference(right, series) - reference(left, series)) / 2e-6
    end
    for spec in (captured_scan_objective, reffed_scan_objective)
        k = prepare(spec; want = :total)
        prepared = prepare_ad(k, TEST_AD_BACKEND, q, series; active = :q)
        gradient = zeros(2)
        value, _ = ad_value_and_gradient!(prepared, gradient, q, series)
        @test value ≈ reference(q, series)
        @test gradient ≈ expected rtol = 1e-6
    end
end

@testset "authored scan lockstep reverse AD" begin
    spec = AuthoredScanFixtures.authored_scan_lockstep
    reference(a, b) = -0.5 * sum(abs2,
        AuthoredScanFixtures._authored_scan_lockstep_reference(a, b))
    a0, b0 = [0.9, 0.8, 0.5, -0.2], [1.0, -0.5, 0.2, 0.7]
    fd(f, x0) = map(eachindex(x0)) do i
        l, r = copy(x0), copy(x0)
        l[i] -= 1e-5
        r[i] += 1e-5
        (f(r) - f(l)) / 2e-5
    end
    # Reverse AD runs through the native inlined lockstep loop; differentiate w.r.t.
    # each of the two co-varying sequences, with the other bound.
    for active in (:a, :b)
        bound = active === :a ? (; b = b0) : (; a = a0)
        x0 = active === :a ? a0 : b0
        objective = active === :a ? (x -> reference(x, b0)) : (x -> reference(a0, x))
        k = prepare(spec; bound, want = :total)
        prepared = prepare_ad(k, TEST_AD_BACKEND, x0; active)
        gradient = zeros(length(x0))
        value, returned = ad_value_and_gradient!(prepared, gradient, x0)
        @test value ≈ reference(a0, b0)
        @test returned === gradient
        @test gradient ≈ fd(objective, x0) rtol = 1e-6 atol = 1e-8
    end
end

@testset "authored scan reverse AD over an empty sequence" begin
    # No step runs, so the value is the empty reduction and the gradient is zero.
    q = [0.2, 0.7, -0.3]
    k = prepare(AuthoredScanFixtures.authored_scan_arma;
                bound = (; series = Float64[]), want = :total)
    prepared = prepare_ad(k, TEST_AD_BACKEND, q; active = :q)
    gradient = fill(NaN, length(q))
    value, returned = ad_value_and_gradient!(prepared, gradient, q)
    @test value === 0.0
    @test returned === gradient
    @test gradient == zeros(length(q))
end

@testset "history scan reverse AD" begin
    # The steps read the result vector the scan writes; reverse mode
    # differentiates through those reads with respect to either input.
    F = AuthoredScanFixtures
    plan = F.HistoryLattice([0, 2, 3, 7, 12])
    amounts0 = [2.0, 0.5, 1.5, 3.0, 1.0]
    units0 = [exp(-0.3 * (l - 1)) for l in 1:10]
    reference(a, u) = sum(F._authored_scan_history_reference(a, plan, u))
    fd(f, x0) = map(eachindex(x0)) do i
        l, r = copy(x0), copy(x0)
        l[i] -= 1e-5
        r[i] += 1e-5
        (f(r) - f(l)) / 2e-5
    end
    k = prepare(F.authored_scan_history; want = :total)
    # With `units` constant, Base's `get(units, lag, 0.0)` times an active
    # value differentiates under ordinary static Reverse too.
    for (active, x0, objective) in (
            (:amounts, amounts0, a -> reference(a, units0)),
            (:units, units0, u -> reference(amounts0, u)))
        prepared = prepare_ad(k, TEST_AD_BACKEND, amounts0, plan, units0; active)
        gradient = zeros(length(x0))
        value, returned = ad_value_and_gradient!(prepared, gradient,
                                                 amounts0, plan, units0)
        @test value ≈ reference(amounts0, units0)
        @test returned === gradient
        @test gradient ≈ fd(objective, x0) rtol = 1e-6 atol = 1e-8
    end
end

@testset "scan AD preserves operation-table source transforms" begin
    spec = AuthoredScanFixtures.authored_scan_arma
    q, series = [0.2, 0.7, -0.3], [0.5]
    original = prepare(spec; bound = (; series), want = :total)
    slot = findfirst(r -> r.op isa ReactiveKernels._AuthoredScanOp, original.lowered_recipes)
    # A literal entry and an arbitrary table use must both retain the scan
    # metadata when a caller's source transform actually consumes it.
    for table in (:__callables__, :(identity(__callables__)))
        function require_scan_metadata(ast)
            insert!(ast.args[2].args, 1,
                :(@assert $table[$slot] isa ReactiveKernels._AuthoredScanOp))
            ast
        end
        kernel = prepare(spec; bound = (; series), want = :total,
                         passes = (require_scan_metadata,))
        # Editing display metadata cannot change what the compiled body uses.
        empty!(code_expr(kernel).args[2].args)
        prepared = prepare_ad(kernel, TEST_AD_BACKEND, q; active = :q)
        @test kernel(q) == original(q)
        @test prepared.call(q, prepared.external_values...) == kernel(q)
    end
end

# A direct-p `bernoulli` HAVE at an exact boundary (p = 1 & observed = true,
# p = 0 & observed = false) previously yielded a NaN reverse gradient: the p HAVE
# was routed through `logit = log(p) - log1p(-p)` whose derivative is ±Inf there,
# so `0 · ±Inf = NaN` even though the primal is finite. The boundary-safe route
# computes the log-probability directly from `p`; the logit HAVE keeps its stable
# log-sum-exp gradient.
@testset "bernoulli direct-p boundary gradients are finite" begin
    p_kernel = prepare(bernoulli.logpdf; have = (:observed, :p), want = :logpdf)
    logit_kernel = prepare(bernoulli.logpdf; have = (:observed, :logit), want = :logpdf)
    grad_p(observed, p) = ad_gradient(p_kernel, TEST_AD_BACKEND, observed, p; active = :p)
    grad_logit(observed, logit) =
        ad_gradient(logit_kernel, TEST_AD_BACKEND, observed, logit; active = :logit)

    # Exact boundary: finite (was NaN) and equal to d/dp of the selected log-prob.
    @test grad_p(true, 1.0) == 1.0     # d/dp log(p)      at p = 1
    @test grad_p(false, 0.0) == -1.0   # d/dp log1p(-p)   at p = 0

    # Interior direct-p gradients.
    for p in (0.1, 0.37, 0.6, 0.92)
        @test grad_p(true, p) ≈ 1 / p
        @test grad_p(false, p) ≈ -1 / (1 - p)
        @test isfinite(grad_p(true, p))
        @test isfinite(grad_p(false, p))
    end

    # logit HAVE keeps the stable log-sum-exp gradient (sigmoid), finite at
    # saturating tails.
    for logit in (-30.0, -20.0, 0.7, 20.0, 30.0)
        @test grad_logit(true, logit) ≈ 1 / (1 + exp(logit))     # sigmoid(-logit)
        @test grad_logit(false, logit) ≈ -1 / (1 + exp(-logit))  # -sigmoid(logit)
        @test isfinite(grad_logit(true, logit))
        @test isfinite(grad_logit(false, logit))
    end
end

# A backend value alone does not load DifferentiationInterface's backend
# extension: without `using Enzyme`, `prepare_ad` died inside
# DifferentiationInterface with a bare `MethodError` on an internal
# `_prepare_pullback_aux` symbol. Every entry point that hands a caller
# backend to DifferentiationInterface now names the missing `using` instead.
struct AutoNotLoadedTestPackage <: DifferentiationInterface.AbstractADType end

@testset "unloaded backend packages fail loudly" begin
    @test ReactiveKernels._ad_required_packages(AutoEnzyme()) == ["Enzyme"]
    @test ReactiveKernels._ad_required_packages(AutoForwardDiff()) ==
        ["ForwardDiff"]
    @test ReactiveKernels._ad_required_packages(AutoNotLoadedTestPackage()) ==
        ["NotLoadedTestPackage"]

    @kernel unloaded_backend_objective(q::Float64) = q^2
    backend = AutoNotLoadedTestPackage()
    failure = try
        prepare_ad(unloaded_backend_objective, backend, 2.0;
            active = :q, want = :unloaded_backend_objective)
        nothing
    catch exception
        exception
    end
    @test failure isa ArgumentError
    @test occursin("using NotLoadedTestPackage", sprint(showerror, failure))

    @test_throws ArgumentError ad_gradient(
        unloaded_backend_objective, backend, 2.0;
        active = :q, want = :unloaded_backend_objective)
    @test_throws ArgumentError prepare_ad_pullback(
        unloaded_backend_objective, backend, 1.0, 2.0;
        active = :q, want = :unloaded_backend_objective)
    @test_throws ArgumentError ad_pullback(
        unloaded_backend_objective, backend, 1.0, 2.0;
        active = :q, want = :unloaded_backend_objective)
end
