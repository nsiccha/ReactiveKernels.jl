using ReactiveKernels
using Test

module KernelObjectAuthoringFixture
using ReactiveKernels

# A compact Normal-shaped standard family.  The CDF/quantile pair uses the
# common logistic approximation so this authoring fixture needs no optional
# distribution dependency; the graph/composition semantics are the subject.
@kernel standard_normal() = begin
    logpdf(z::Float64)::Float64 = -0.5 * log(2π) - 0.5z^2
    cdf(z::Float64)::Float64 = inv(1 + exp(-1.702z))
    quantile(p::Float64)::Float64 = log(p / (1 - p)) / 1.702
end

@kernel standard_cauchy() = begin
    logpdf(z::Float64)::Float64 = -log(π) - log1p(z^2)
    cdf(z::Float64)::Float64 = 0.5 + atan(z) / π
    quantile(p::Float64)::Float64 = tan(π * (p - 0.5))
end

@kernel location_scale(standard, location::Float64, scale::Float64) = begin
    # Ordinary bidirectional relation: the natural constructor HAS scale,
    # while log_scale is an alternate transparent cut.  If both are supplied,
    # HAVE authority prevents either recipe from running.
    log_scale::Float64 = log(scale)
    @recipe scale::Float64 = exp(log_scale)

    standardized(x::Float64)::Float64 = (x - location) / scale
    inv(standardized, z::Float64)::Float64 = location + scale * z

    logpdf(x::Float64)::Float64 = begin
        z::Float64 = standardized(x)
        standard.logpdf(z) - log_scale
    end
    cdf(x::Float64)::Float64 = begin
        z::Float64 = standardized(x)
        standard.cdf(z)
    end
    quantile(p::Float64)::Float64 = begin
        z::Float64 = standard.quantile(p)
        inv(standardized, z)
    end
end

# Methods that call one method, one inverse or one bound child with different
# values, and one that makes the same call as another.
@kernel shifts(standard, n::Float64) = begin
    moved(x::Float64) = x + n
    inv(moved, z::Float64) = z - n
    scaled(x::Float64)::Float64 = x * n
    inv(scaled, z::Float64)::Float64 = z / n
    plain(a::Float64) = moved(a)
    again(a::Float64) = 10 * moved(a)
    doubled(a::Float64) = begin
        w = 2a
        r = moved(w)
        moved(r) + r
    end
    # A local variable with the name of another method, and of its own.
    named(a::Float64) = begin
        moved = 3a
        named = moved + 1
        return named
    end
    unmoved(z::Float64) = inv(moved, z)
    unscaled(z::Float64) = inv(scaled, z)
    density(a::Float64) = standard.logpdf(a)
    far_density(a::Float64) = begin
        w = 3a
        standard.logpdf(w)
    end
    ratio(a::Float64) = begin
        w = 2a
        standard.logpdf(w) - standard.logpdf(a)
    end
end

@kernel normal = location_scale(standard_normal)
@kernel cauchy = location_scale(standard_cauchy)

const normal_both_have = extract(normal;
    have = (:x, :location, :scale, :log_scale), want = :logpdf)
const normal_factor = prepare(normal_both_have)

# Endpoint application spells only the method argument.  Residual owner ports
# are matched by name and the distinguished endpoint return is spliced into the
# enclosing graph.
@kernel nested_normal_logpdf(x::Float64, location::Float64, scale::Float64) = begin
    logdensity::Float64 = normal.logpdf(x)
    return logdensity
end

@kernel positional_constructed_logpdf(
        x::Float64, location::Float64, scale::Float64) = begin
    logdensity::Float64 = normal(location, scale).logpdf(x)
    return logdensity
end

@kernel named_constructed_logpdf(
        x::Float64, μ::Float64, σ::Float64, log_σ::Float64) = begin
    logdensity::Float64 = normal(;
        location = μ, scale = σ, log_scale = log_σ).logpdf(x)
    return logdensity
end

@kernel computed_constructed_logpdf(
        x::Float64, μ::Float64, log_σ::Float64) = begin
    logdensity::Float64 = normal(μ + 0.25, exp(log_σ)).logpdf(x)
    return logdensity
end

@kernel plain_method() = begin
    halved(x) = x / 2
end

@kernel typed_caller(x) = begin
    result::Float64 = plain_method.halved(x)
    return result
end

@kernel basis_methods(t) = begin
    basis_matrix()::Vector{Float64} = t
end

@kernel untyped_data_owner(t) = begin
    P = basis_methods(t).basis_matrix()
    return P
end

@kernel typed_data_owner(t::Vector{Float64}) = begin
    P = basis_methods(t).basis_matrix()
    return P
end

@kernel compatibility_factor_logpdf(
        x::Float64, μ::Float64, σ::Float64, log_σ::Float64) = begin
    logdensity::Float64 = normal_factor(x, μ, σ, log_σ)
    return logdensity
end

@kernel same_body_broadcasts(X::Matrix{Float64}, beta::Vector{Float64}) = begin
    eta::Vector{Float64} = X * beta

    direct(y::Vector{Int})::Float64 = begin
        t::Vector{Float64} = y .* eta
        sum(exp.(t))
    end
    chained(y::Vector{Int})::Float64 = begin
        t::Vector{Float64} = y .* eta
        u::Vector{Float64} = exp.(t)
        sum(u)
    end
    scalar(y::Vector{Int})::Float64 = begin
        t::Float64 = sum(y .* eta)
        exp.(t)
    end
end

end

module KernelObjectPureCalleeFixture
using ReactiveKernels

module PureMath
export curve
const SHIFT = 0.25
curve(x) = x^2 + SHIFT
end

using .PureMath: curve

@kernel bare_external() = begin
    endpoint(x::Float64)::Float64 = curve(x)
end

@kernel qualified_external() = begin
    endpoint(x::Float64)::Float64 = PureMath.curve(x)
end

# A qualified bang call is not silently advertised as a pure endpoint. It stays
# on the stateful/effectful method path, where its effects can be accounted for.
@kernel qualified_effect() = begin
    endpoint(xs::Vector{Int})::Vector{Int} = Base.push!(xs, 1)
end

@kernel logical_negation() = begin
    bare(x::Float64)::Float64 = !(x > 0) ? 2.0 : x
    qualified(x::Float64)::Float64 = Base.:!(x > 0) ? 2.0 : x
end

end

@testset "transparent pure kernel objects and residual endpoints" begin
    F = KernelObjectAuthoringFixture

    @test F.normal isa KernelObjectSpec
    @test ReactiveKernels.kernel_endpoint_names(F.normal) ==
          (:standardized, :logpdf, :cdf, :quantile)
    @test Tuple(v.name for v in inputs(F.normal.logpdf)) ==
          (:location, :scale, :x)
    @test Tuple(v.name for v in outputs(F.normal.logpdf)) == (:logpdf,)
    @test !haskey(F.normal, :standard)
    @test haskey(F.normal, Symbol("standard.logpdf"))
    @test prepare(F.nested_normal_logpdf)(1.0, 0.0, 2.0) ≈
          prepare(F.normal.logpdf)(0.0, 2.0, 1.0)
    @test !occursin("KernelSpec", sprint(show,
        code_expr(plan(F.nested_normal_logpdf))))

    P = KernelObjectPureCalleeFixture
    @test prepare(P.bare_external.endpoint)(2.0) == 4.25
    @test prepare(P.qualified_external.endpoint)(2.0) == 4.25
    @test isempty(ReactiveKernels.kernel_endpoint_names(P.qualified_effect))
    @test ReactiveKernels.kernel_endpoint_names(P.logical_negation) == (:bare, :qualified)
    @test prepare(P.logical_negation.bare)(NaN) == 2.0
    @test prepare(P.logical_negation.qualified)(-1.0) == 2.0
    @test prepare(P.logical_negation.bare)(3.0) == 3.0

    @testset "dotted calls depend on same-body endpoint temporaries" begin
        X = [1.0 2.0; 1.0 3.0]
        beta = [0.5, 0.5]
        y = [1, 0]
        expected = sum(exp.(y .* (X * beta)))

        @test prepare(F.same_body_broadcasts.direct)(X, beta, y) ≈ expected
        @test prepare(F.same_body_broadcasts.chained)(X, beta, y) ≈ expected
        @test prepare(F.same_body_broadcasts.scalar)(X, beta, y) ≈
              exp(sum(y .* (X * beta)))

        direct_recipe = only(recipe for recipe in
            F.same_body_broadcasts.direct.graph.recipes
            if only(recipe.outputs).name === :direct)
        @test only(direct_recipe.inputs).name === :direct__t
    end

    @test_throws ArgumentError @macroexpand @kernel duplicate_endpoints() = begin
        endpoint(x::Float64)::Float64 = x
        endpoint(y::Float64)::Float64 = y
    end
    @test_throws ArgumentError @macroexpand @kernel colliding_endpoint(x::Float64) = begin
        endpoint::Float64 = x + 1
        endpoint(y::Float64)::Float64 = y
    end

    @testset "ordinary and alternate location-scale cuts" begin
        outputs_of(p) = [only(recipe.outputs).name for recipe in p.recipes]
        scale_plan = plan(F.normal.logpdf;
            have = (:x, :location, :scale), want = :logpdf)
        logscale_plan = plan(F.normal.logpdf;
            have = (:x, :location, :log_scale), want = :logpdf)
        both_plan = plan(F.normal.logpdf;
            have = (:x, :location, :scale, :log_scale), want = :logpdf)

        @test :log_scale in outputs_of(scale_plan)
        @test !(:scale in outputs_of(scale_plan))
        @test :scale in outputs_of(logscale_plan)
        @test !(:log_scale in outputs_of(logscale_plan))
        @test !(:scale in outputs_of(both_plan))
        @test !(:log_scale in outputs_of(both_plan))
        # `logpdf`'s typed local `z::Float64 = standardized(x)` is declared
        # under its endpoint-scoped name and, like the caller's typed
        # `logdensity` below, keeps its conversion from the call's result.
        @test outputs_of(scale_plan) ==
              [:log_scale, :standardized, :logpdf__z, Symbol("standard.logpdf"), :logpdf]
        @test allunique(outputs_of(scale_plan))
        typed_local = scale_plan.recipes[3]
        @test [value.name for value in typed_local.inputs] == [:standardized]
        @test only(typed_local.outputs).declaration.type === Float64
        @test only(typed_local.outputs).declaration.role === :local

        expected_normal(x, location, scale) =
            -0.5 * log(2π) - log(scale) - 0.5 * ((x - location) / scale)^2
        @test prepare(scale_plan)(1.0, 0.0, 2.0) ≈
              expected_normal(1.0, 0.0, 2.0)
        @test prepare(logscale_plan)(1.0, 0.0, log(2.0)) ≈
              expected_normal(1.0, 0.0, 2.0)
        @test prepare(both_plan)(1.0, 0.0, 2.0, log(2.0)) ≈
              expected_normal(1.0, 0.0, 2.0)

        positional = prepare(F.positional_constructed_logpdf)
        named = prepare(F.named_constructed_logpdf)
        compatibility = prepare(F.compatibility_factor_logpdf)
        @test positional(1.0, 0.0, 2.0) ≈ expected_normal(1.0, 0.0, 2.0)
        @test named(1.0, 0.0, 2.0, log(2.0)) ≈
              expected_normal(1.0, 0.0, 2.0)
        @test prepare(F.computed_constructed_logpdf)(
                  1.0, 0.0, log(2.0)) ≈ expected_normal(1.0, 0.25, 2.0)
        @test compatibility(1.0, 0.0, 2.0, log(2.0)) ≈
              named(1.0, 0.0, 2.0, log(2.0))

        data = [1.0, 2.0]
        @test ReactiveKernels.valtype(F.untyped_data_owner[:t]) === Any
        @test ReactiveKernels.valtype(F.typed_data_owner[:t]) === Vector{Float64}
        @test prepare(F.untyped_data_owner)(data) == data
        @test prepare(F.typed_data_owner)(data) == data

        # The endpoint's own values are named under the caller's result
        # `logdensity`, and its typed local `z` too (`logpdf__z`). `logpdf`
        # returns a `Float64`, so its result is the caller's
        # `logdensity::Float64`: one value, converted once.
        named_plan = plan(F.named_constructed_logpdf)
        @test outputs_of(named_plan) == [Symbol("logdensity.standardized"),
                                         Symbol("logdensity.logpdf__z"),
                                         Symbol("logdensity.standard.logpdf"), :logpdf]
        # A method without a return type leaves the conversion to the caller's
        # typed assignment, also where its result is supplied directly; graph
        # type metadata is not a declaration.
        plain_plan = plan(F.typed_caller)
        @test outputs_of(plain_plan) == [Symbol("result.halved"), :result]
        endpoint_result = only(last(plain_plan.recipes).inputs)
        plain_result = prepare(kernel_graph(F.typed_caller);
            have = (endpoint_result,), want = F.typed_caller[:result])
        @test plain_result(2) === 2.0
        @test plain_result(2.5f0) === 2.5
        @test prepare(F.typed_caller)(5f0) === 2.5
        @test length(plan(F.compatibility_factor_logpdf).recipes) == 1
        @test only(plan(F.compatibility_factor_logpdf).recipes).op isa PreparedKernel
        @test all(!(recipe.op isa PreparedKernel)
                  for recipe in plan(F.named_constructed_logpdf).recipes)
        @test !occursin("KernelObjectSpec", string(code_expr(named)))

        logscale_view = extract(F.normal;
            have = (:scale,), want = :log_scale)
        scale_view = extract(F.normal;
            have = (:log_scale,), want = :scale)
        standard_view = extract(F.normal;
            have = (:x, :location, :scale), want = Symbol("standard.logpdf"))
        @test prepare(logscale_view)(2.0) ≈ log(2.0)
        @test prepare(scale_view)(log(2.0)) ≈ 2.0
        @test prepare(standard_view)(1.0, 0.0, 2.0) ≈
              -0.5 * log(2π) - 0.5 * 0.5^2
    end

    @testset "constructed endpoint diagnostics" begin
        @test_throws ArgumentError @eval @kernel incompatible_constructed_owner(
                x::Float64, location::String, scale::Float64) = begin
            y = KernelObjectAuthoringFixture.normal(location, scale).logpdf(x)
            return y
        end
        @test_throws ArgumentError @macroexpand @kernel unknown_object_binding(
                x::Float64) = begin
            y::Float64 = KernelObjectAuthoringFixture.normal(;
                missing = x).logpdf(x)
            return y
        end
        @test_throws ArgumentError @macroexpand @kernel duplicate_object_binding(
                x::Float64, location::Float64) = begin
            y::Float64 = KernelObjectAuthoringFixture.normal(;
                location = location, location = x).logpdf(x)
            return y
        end
        @test_throws ArgumentError @macroexpand @kernel mixed_object_binding(
                x::Float64, location::Float64, scale::Float64) = begin
            y::Float64 = KernelObjectAuthoringFixture.normal(
                location; scale = scale).logpdf(x)
            return y
        end
        literal_object_binding = @macroexpand @kernel literal_object_binding(
                x::Float64, scale::Float64) = begin
            y::Float64 = KernelObjectAuthoringFixture.normal(;
                location = 0.0, scale = scale).logpdf(x)
            return y
        end
        @test literal_object_binding isa Expr
    end

    @testset "shared endpoint provenance and explicit inverse" begin
        joint = extract(F.normal;
            have = (:x, :location, :scale), want = (:logpdf, :cdf))
        joint_plan = plan(joint)
        @test count(r -> only(r.outputs).name === :standardized,
                    joint_plan.recipes) == 1
        @test all(isapprox.(prepare(joint)(1.0, 0.0, 2.0), (
            -0.5 * log(2π) - log(2.0) - 0.5 * 0.5^2,
            inv(1 + exp(-1.702 * 0.5)),
        )))

        quantile = extract(F.cauchy;
            have = (:p, :location, :scale), want = :quantile)
        qplan = plan(quantile)
        qoutputs = [only(r.outputs).name for r in qplan.recipes]
        @test :x in qoutputs
        @test !(:standardized in qoutputs)
        @test prepare(quantile)(0.75, 3.0, 2.0) ≈ 5.0

        authoritative = plan(F.normal.logpdf;
            have = (:x, :standardized, :location, :scale, :log_scale),
            want = :logpdf)
        @test !(:standardized in [only(r.outputs).name for r in authoritative.recipes])
    end

    @testset "a method's result depends on its own arguments" begin
        shifts, n = F.shifts(F.standard_normal), 2.0
        logpdf(z) = -0.5 * log(2π) - 0.5z^2
        expected = (; moved = x -> x + n, scaled = x -> x * n, plain = a -> a + n,
            again = a -> 10 * (a + n), doubled = a -> (r = 2a + n; r + n + r),
            named = a -> 3a + 1,
            unmoved = z -> z - n, unscaled = z -> z / n, density = logpdf,
            far_density = a -> logpdf(3a), ratio = a -> logpdf(2a) - logpdf(a))
        for (name, f) in pairs(expected)
            @test prepare(getproperty(shifts, name))(n, 5.0) === f(5.0)
        end
        # Together too, whatever the other methods' arguments are.
        argument(name) = name in (:moved, :scaled) ? :x : name in (:unmoved, :unscaled) ? :z : :a
        values = (; x = 1.0, a = 5.0, z = 7.0)
        together = prepare(extract(shifts; have = (:n, :x, :a, :z), want = keys(expected)))
        @test together(n, values...) ===
              Tuple(f(values[argument(name)]) for (name, f) in pairs(expected))
        # The same call in two methods is one value.
        same = plan(extract(shifts; have = (:n, :a), want = (:plain, :again)))
        @test length(same.recipes) == 2
        # A quantile next to a density: `x` is the density's argument only.
        both = prepare(extract(F.normal; have = (:location, :scale, :x, :p),
                               want = (:logpdf, :quantile)))
        @test both(3.0, 2.0, 1.0, 0.75) === (prepare(F.normal.logpdf)(3.0, 2.0, 1.0),
                                             prepare(F.normal.quantile)(3.0, 2.0, 0.75))
    end

    @testset "endpoint call sites admit no cross-method producers" begin
        # Regression test for the lotka_volterra prepare hang: every
        # `.logpdf` call site used to splice the whole endpoint object,
        # including the unused quantile/inv recipes, as alternative
        # producers of the site's values. The exact planner is exponential
        # in that count (12 sites hung prepare for 24+ minutes). Nested
        # recipes that only recompute caller-supplied HAVE are no longer
        # spliced, so every candidate value below has exactly one producer.
        @kernel multi_site_logpdf(v::Vector{Float64}) = begin
            a::Float64 = F.normal(0.0, 1.0).logpdf(v[1])
            b::Float64 = F.normal(1.0, 2.0).logpdf(v[2])
            c::Float64 = F.normal(-1.0, 0.5).logpdf(v[3])
            total::Float64 = a + b + c
            return total
        end
        g = multi_site_logpdf.graph
        have_ids = Set((ReactiveKernels.canon_id(g, multi_site_logpdf.v.id),))
        want_ids = [ReactiveKernels.canon_id(g, multi_site_logpdf.total.id)]
        counts = Dict{ReactiveKernels.ValueId,Int}()
        for rid in ReactiveKernels._candidate_recipes(g, have_ids, want_ids)
            for o in g.recipes[rid].outputs
                cid = ReactiveKernels.canon_id(g, o.id)
                counts[cid] = get(counts, cid, 0) + 1
            end
        end
        @test !isempty(counts)
        @test all(==(1), values(counts))

        # The wanted inverse direction still lowers through the declared
        # inverse body: quantile(p) == location + scale * standard_quantile(p).
        normal_quantile = extract(F.normal;
            have = (:p, :location, :scale), want = :quantile)
        @test prepare(normal_quantile)(0.75, 3.0, 2.0) ≈
              3.0 + 2.0 * log(0.75 / 0.25) / 1.702
    end

    @testset "ordinary graph execution surfaces" begin
        spec = extract(F.normal;
            have = (:x, :location, :scale), want = :logpdf)
        prepared = prepare(spec)
        @test prepared(1.0, 0.0, 2.0) ≈
              -0.5 * log(2π) - log(2.0) - 0.5 * 0.5^2

        plated = plate(spec;
            have = (:x, :location, :scale), want = :logpdf,
            batched = (:x,))
        xs = [-1.0, 0.0, 1.0]
        @test plated(xs, 0.0, 2.0) ≈ sum(prepared(x, 0.0, 2.0) for x in xs)

        state = ReactiveState(spec; materialize = :logpdf)
        set!(state, spec.x, 1.0)
        set!(state, spec.location, 0.0)
        set!(state, spec.scale, 2.0)
        @test get!(state, spec.logpdf) ≈ prepared(1.0, 0.0, 2.0)

        lowered = code_expr(plan(spec))
        @test lowered == code_expr(plan(spec))
        text = sprint(show, lowered)
        @test !occursin("KernelSpec", text)
        @test !occursin("location_scale", text)
        @test !occursin("standard_normal", text)
        @test all(!(recipe.op isa KernelSpec) for recipe in kernel_graph(spec).recipes)
    end

    @testset "automatic pure CSE never merges independent/effectful work" begin
        calls = Ref(0)
        pure_piece = @kernel pure_piece(x::Float64) = begin
            y::Float64 = x + 1
            return y
        end
        effect_piece = @kernel effect_piece(x::Float64) = begin
            @recipe (effectful = true) y::Float64 = (calls[] += 1; x + 1)
            return y
        end
        other_piece = @kernel other_piece(x::Float64) = begin
            y::Float64 = x + 1
            return y
        end

        repeated_pure = @kernel repeated_pure(x::Float64) = begin
            a::Float64 = pure_piece(x)
            b::Float64 = pure_piece(x)
            return (a, b)
        end
        repeated_effect = @kernel repeated_effect(x::Float64) = begin
            a::Float64 = effect_piece(x)
            b::Float64 = effect_piece(x)
            return (a, b)
        end
        independent = @kernel independent(x::Float64) = begin
            a::Float64 = pure_piece(x)
            b::Float64 = other_piece(x)
            return (a, b)
        end

        @test length(kernel_graph(repeated_pure).recipes) == 1
        @test length(kernel_graph(repeated_effect).recipes) == 2
        @test length(kernel_graph(independent).recipes) == 2
        @test_throws PlanningError plan(repeated_effect)
        @test calls[] == 0
    end
end

# An object's full spec is kept per object for the world the calling task runs
# in (`_kernel_object_full_spec`). Each extraction still answers a graph and
# port containers of its own, and a world with a redefined method builds it
# again.
module KeptFullSpecFixture
using ReactiveKernels
shift(x) = x + 1.0
@kernel shifted() = begin
    value(z::Float64) = shift(z)
end
end

@testset "kept object full specs" begin
    RK = ReactiveKernels
    object = KeptFullSpecFixture.shifted
    first_view = extract(object; want = :value)
    kept = RK._OBJECT_FULL_SPECS[object]
    again = extract(object; want = :value)
    @test RK._OBJECT_FULL_SPECS[object] === kept
    @test first_view.graph !== again.graph
    @test first_view.graph.recipes !== again.graph.recipes
    @test first_view.ports !== again.ports
    recipes = length(again.graph.recipes)
    empty!(first_view.graph.recipes)
    empty!(first_view.ports)
    @test length(extract(object; want = :value).graph.recipes) == recipes
    @test Base.invokelatest(prepare(again), 2.0) == 3.0
    Core.eval(KeptFullSpecFixture, :(shift(x) = x + 10.0))
    redefined = Base.invokelatest(extract, object; want = :value)
    @test first(RK._OBJECT_FULL_SPECS[object]) != first(kept)
    @test Base.invokelatest(Base.invokelatest(prepare, redefined), 2.0) == 12.0
end
