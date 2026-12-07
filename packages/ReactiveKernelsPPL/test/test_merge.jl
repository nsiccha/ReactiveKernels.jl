# Merge tests: `Base.merge` splices override statements into a copy of a base
# `RKPPLModel` (StanBlocks-style program composition over shared blocks).
# Every merge is transparency-checked the submodel way: the merged model
# lowers to the identical `StructuralPlan` as the hand-written variant.
# Helpers (_plans_equal, _gen_columns, _query, _check_gradient) come from the
# earlier includes; this file defines its own hand-shared blocks.

@rkppl merge_latent_normal(s) = begin
    r ~ Normal(0, s)
    r
end

@rkppl merge_normal_stream(eta, sigma) = begin
    slot .~ Normal.(eta, sigma)
    slot
end

@rkppl merge_normal_stream_tight(eta) = begin
    u ~ Exponential(2.0)
    slot .~ Normal.(eta, u)
    slot
end

# Kulprit_m0-shaped gaussian GLM on the hand-shared blocks.
merge_base = @rkppl begin
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    s ~ merge_latent_normal(1.0)
    mu = a .+ b .* x
    y ~ merge_normal_stream(mu, s)
end

# Same shape with an explicit scale (family-swap target).
merge_scale_base = @rkppl begin
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    s ~ Exponential(1)
    mu = a .+ b .* x
    y .~ Normal.(mu, s)
end

_merge_lower(m) = lower_rkppl(m.ast, (:y, :x); mod = @__MODULE__, conditioned = (:y, :x))
_merge_s_family(params) = first(p.family for p in params if p.name === :s)

@testset "merge prior-swap transparency" begin
    got = _merge_lower(Base.merge(merge_base, :(a ~ Normal(0, 10))))
    hand = @rkppl begin
        a ~ Normal(0, 10)
        b ~ Normal(0, 2)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    @test _plans_equal(got, _merge_lower(hand))
    # The declared scalar owns its density and coordinates even as a coefficient.
    row = only(p for p in got.parameters if p.name === :a)
    @test (row.args.arg1, row.args.arg2) == (0, 10)
end

@testset "merge family-swap transparency" begin
    got = _merge_lower(Base.merge(merge_scale_base, :(s ~ HalfNormal(1.0))))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        s ~ HalfNormal(1.0)
        mu = a .+ b .* x
        y .~ Normal.(mu, s)
    end
    @test _plans_equal(got, _merge_lower(hand))
    # The swap is observable on the sampled scale's family.
    @test _merge_s_family(got.parameters) !==
        _merge_s_family(_merge_lower(merge_scale_base).parameters)
end

@testset "merge use-site swap transparency" begin
    got = _merge_lower(Base.merge(merge_base,
        :(y ~ merge_normal_stream_tight(mu))))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream_tight(mu)
    end
    @test _plans_equal(got, _merge_lower(hand))
    # The swap is observable: the tight stream brings its namespaced scale.
    @test !_plans_equal(got, _merge_lower(merge_base))
    @test any(p -> _test_scope_name(got, p.name) === :y_u, got.parameters)
    @test length(got.responses) == 1 && got.responses[1].response === :y
end

@testset "merge base unchanged" begin
    before_ast = deepcopy(merge_base.ast)
    before_fixed = deepcopy(merge_base.fixed)
    merged = Base.merge(merge_base, :(a ~ Normal(0, 10)))
    @test merged !== merge_base
    @test merge_base.ast == before_ast
    @test merged.ast != merge_base.ast
    @test merge_base.fixed == before_fixed
    @test merged.fixed == before_fixed
    fixed = Base.merge(merge_base, (; s = fill(2.0, 6)))
    @test fixed.fixed[:s] == fill(2.0, 6)
    @test fixed.fixed !== merge_base.fixed
    @test merge_base.fixed == before_fixed
end

@testset "merge completion appends fresh LHS" begin
    stripped = @rkppl begin
        a ~ Normal(0, 5)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    got = _merge_lower(Base.merge(stripped, :(b ~ Normal(0, 2))))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
        b ~ Normal(0, 2)
    end
    @test _plans_equal(got, _merge_lower(hand))
end

# A statement that declares a fresh name appends whatever its shape, exactly as
# the hand-written model would carry it (snag rkppl-merge-cann-31516008).
@testset "merge appends fresh sized declarations and blocks" begin
    base = @rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
    end
    before = deepcopy(base.ast)
    _lower_y(m) = lower_rkppl(m.ast, (:y,); mod = @__MODULE__, conditioned = (:y,))
    Y = [0.3, -0.8, 1.1, 0.2]
    # A fresh sized vector, alone and with a definition reading it.
    sized = Base.merge(base, :(z[1:3] .~ Normal.(0, 1)))
    @test _plans_equal(_lower_y(sized), _lower_y(@rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
        z[1:3] .~ Normal.(0, 1)
    end))
    used = Base.merge(base, quote
        z[1:3] .~ Normal.(0, 1)
        y .~ Normal.(mu .+ sum(z), 1)
    end)
    hand_used = @rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu .+ sum(z), 1)
        z[1:3] .~ Normal.(0, 1)
    end
    @test _plans_equal(_lower_y(used), _lower_y(hand_used))
    bu, bh = used() | (; y = Y), hand_used() | (; y = Y)
    u = [0.1, -0.2, 0.4, 0.3]
    @test _query(build_kernel(bu).spec, bu, :posterior, u) ==
        _query(build_kernel(bh).spec, bh, :posterior, u)
    # A fresh indexed `~` and a fresh slice declaration append the same way.
    for decl in (:(b[1:2] ~ MvNormal([0.0, 0.0], [1.0 0.0; 0.0 1.0])),
                 :(eachrow(B[1:2, 1:2]) .~ MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])))
        @test Base.merge(base, decl).ast.args[end] == decl
    end
    # A top-level `@scan` appends; its carried array is a model value.
    scanned = Base.merge(base, quote
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:3
                h[t] ~ Normal(0.5 * h[t - 1], 1)
            end
        end
        y .~ Normal.(mu .+ h[3], 1)
    end)
    hand_scanned = @rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu .+ h[3], 1)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:3
                h[t] ~ Normal(0.5 * h[t - 1], 1)
            end
        end
    end
    @test _plans_equal(_lower_y(scanned), _lower_y(hand_scanned))
    bs, bhs = scanned() | (; y = Y), hand_scanned() | (; y = Y)
    @test _query(build_kernel(bs).spec, bs, :posterior, u) ==
        _query(build_kernel(bhs).spec, bhs, :posterior, u)
    # A top-level `@plate` appends too.
    plated = Base.merge(base, quote
        @plate for i in eachindex(y)
            e[i] ~ Normal(0, 1)
        end
    end)
    @test plated.ast.args[end].args[1] === Symbol("@plate")
    @test _plans_equal(_lower_y(plated), _lower_y(@rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
        @plate for i in eachindex(y)
            e[i] ~ Normal(0, 1)
        end
    end))
    # The base is unchanged.
    @test base.ast == before
    # refused: an indexed assignment writes an element of an undeclared name (merge docstring; single assignment, §9).
    @test_throws SurfaceLoweringError Base.merge(base, :(c[1] = 2))
    # refused: an appended block rebinding a base name fails at lowering, as hand-written (single assignment, §9).
    clash = Base.merge(base, :(@scan begin
        mu[1] ~ Normal(0, 1)
        for t in 2:3
            mu[t] ~ Normal(mu[t - 1], 1)
        end
    end))
    @test_throws SurfaceLoweringError _lower_y(clash)
end

# A model text states a law (`c[levels(g)] .~ Normal.(0, sg)`), and an overlay
# passed to `merge` re-spells it non-centred without editing that text: the
# overlay's definition of `c` takes the declaration's place and its fresh
# innovation array appends (decision `1uqqq2o`). The result is the
# hand-written non-centred model. Its density is the centred model's at the
# mapped point plus the log-Jacobian of the map, one `log(scale)` per element.
# `scale` reads that scale off a constrained draw.
function _merge_respelled_checks(centred, overlay, hand, name::Symbol, scale, g, y)
    lower(m) = lower_rkppl(m.ast, (:y, :g); mod = @__MODULE__, conditioned = (:y,))
    value(q, u) = Base.invokelatest(q, u)
    before = deepcopy(centred.ast)
    respelled = Base.merge(centred, overlay)
    @test _plans_equal(lower(respelled), lower(hand))
    @test centred.ast == before
    pc, pn = centred(; g) | (; y), respelled(; g) | (; y)
    bc, bn = build_kernel(pc), build_kernel(pn)
    # The centred model samples the declared array. The re-spelled model
    # samples the innovations `z`, and the array is a value read by name.
    template = constrain(bc.layout, zeros(bc.layout.total))
    @test haskey(template, name)
    un = collect(range(-0.4, 0.5; length = bn.layout.total))
    drawn = constrain(bn.layout, un)
    @test haskey(drawn, :z) && !haskey(drawn, name)
    mapped = value(prepare_query(bn, pn, (name,)), un)
    @test length(mapped) == length(drawn.z) == length(template[name])
    shared = (; (k => drawn[k] for k in keys(drawn) if k !== :z && haskey(template, k))...)
    uc = unconstrain(bc.layout, merge(template, shared,
        NamedTuple{(name,)}((collect(Float64, mapped),))))
    @test value(prepare_query(bn, pn, :likelihood), un) ≈
        value(prepare_query(bc, pc, :likelihood), uc)
    @test value(prepare_query(bn, pn, :sampler), un) ≈
        value(prepare_query(bc, pc, :sampler), uc) + length(mapped) * log(scale(drawn))
end

@testset "merge re-spells a centred declaration as non-centred" begin
    g = ["a", "b", "b", "c", "a", "c", "b"]
    y = [0.3, -0.8, 1.1, 0.2, -0.4, 0.9, 0.5]
    @testset "a real-valued effect per level" begin
        centred = @rkppl begin
            a ~ Normal(0, 5)
            sg ~ HalfNormal(1)
            c[levels(g)] .~ Normal.(0, sg)
            sigma ~ Exponential(1)
            mu = a .+ c[g]
            y .~ Normal.(mu, sigma)
        end
        overlay = quote
            z[levels(g)] .~ Normal.(0, 1)
            c = sg .* z
        end
        hand = @rkppl begin
            a ~ Normal(0, 5)
            sg ~ HalfNormal(1)
            c = sg .* z
            sigma ~ Exponential(1)
            mu = a .+ c[g]
            y .~ Normal.(mu, sigma)
            z[levels(g)] .~ Normal.(0, 1)
        end
        _merge_respelled_checks(centred, overlay, hand, :c, d -> d.sg, g, y)
    end
    @testset "a location and a scale" begin
        centred = @rkppl begin
            mu_alpha ~ Normal(0, 10)
            sigma_alpha ~ Exponential(1)
            s ~ Exponential(1)
            c[levels(g)] .~ Normal.(mu_alpha, sigma_alpha)
            mu = c[g]
            y .~ Normal.(mu, s)
        end
        overlay = quote
            z[levels(g)] .~ Normal.(0, 1)
            c = mu_alpha .+ sigma_alpha .* z
        end
        hand = @rkppl begin
            mu_alpha ~ Normal(0, 10)
            sigma_alpha ~ Exponential(1)
            s ~ Exponential(1)
            c = mu_alpha .+ sigma_alpha .* z
            mu = c[g]
            y .~ Normal.(mu, s)
            z[levels(g)] .~ Normal.(0, 1)
        end
        _merge_respelled_checks(centred, overlay, hand, :c, d -> d.sigma_alpha, g, y)
    end
    # A positive effect, which adaptive centring does not take: its support
    # transform is not the identity.
    @testset "a positive effect per level" begin
        centred = @rkppl begin
            m ~ Normal(0, 1)
            t ~ Exponential(1)
            s ~ Exponential(1)
            r[levels(g)] .~ LogNormal.(m, t)
            mu = r[g]
            y .~ Normal.(mu, s)
        end
        overlay = quote
            z[levels(g)] .~ Normal.(0, 1)
            r = exp.(m .+ t .* z)
        end
        hand = @rkppl begin
            m ~ Normal(0, 1)
            t ~ Exponential(1)
            s ~ Exponential(1)
            r = exp.(m .+ t .* z)
            mu = r[g]
            y .~ Normal.(mu, s)
            z[levels(g)] .~ Normal.(0, 1)
        end
        _merge_respelled_checks(centred, overlay, hand, :r, d -> d.t, g, y)
    end
end

# The law may sit inside a submodel. A scoped statement whose path names no
# local of its call declares one there, as a fresh name does at model scope,
# so one overlay on the calling model re-spells the law (snag
# `rkppl-scoped-mer-ad54cf14`). The statement joins the call's body where
# `merge(submodel, …)` appends it, and it is written in the calling program's
# names: the call's locals as `e.z`, its arguments as the expressions passed.
# Each law below has a hand-written non-centred twin, whose body holds the
# statements in the order the overlay leaves them.
@rkppl merge_scoped_effects(g) = begin
    tau[1:1] .~ LogNormal.(0, 1)
    b[1:length(levels(g)), 1:1] .~ Normal.(0, tau[1])
    return b
end

@rkppl merge_scoped_effects_noncentred(g) = begin
    tau[1:1] .~ LogNormal.(0, 1)
    b = z .* tau[1]
    z[1:length(levels(g)), 1:1] .~ Normal.(0, 1)
    return b
end

const merge_scoped_effects_variant = Base.merge(merge_scoped_effects, quote
    z[1:length(levels(g)), 1:1] .~ Normal.(0, 1)
    b = z .* tau[1]
end)

# `mu_x`, `sigma_x` and `missing_rows` are names of the calling program.
@rkppl merge_scoped_missing(rows) = begin
    filled[axes(rows, 1)] .~ Normal.(mu_x[missing_rows], sigma_x)
    return filled
end

@rkppl merge_scoped_missing_noncentred(rows) = begin
    filled = centre .+ sigma_x .* z
    centre = mu_x[missing_rows]
    z[axes(rows, 1)] .~ Normal.(0, 1)
    return filled
end

@rkppl merge_scoped_scale() = begin
    t ~ LogNormal(0, 1)
    t
end

@rkppl merge_scoped_scale_noncentred() = begin
    t = exp(w)
    w ~ Normal(0, 1)
    t
end

@rkppl merge_scoped_nested() = begin
    s ~ merge_scoped_scale()
    s
end

@rkppl merge_scoped_nested_noncentred() = begin
    s ~ merge_scoped_scale_noncentred()
    s
end

# A variant's relative path reaches the nested call the same way.
const merge_scoped_nested_variant = Base.merge(merge_scoped_nested, quote
    s.w ~ Normal(0, 1)
    s.t = exp(s.w)
end)

# A plate cell's unnamed values are named by `_kernel_gensym`, whose names
# carry the fingerprint of their model's source, so two models that lower to
# the same plan name them differently: a selected argument
# (`_rkppl_selected`), a private cell local's column (`_rkppl_local`, RKPPL
# 0.1.329, 40918c062) and an observed data-only local's column
# (`_rkppl_selected_local`, 0.1.370, d0498fbf3). Plans compare after
# numbering those names in order of appearance, each keeping its kind.
function _selected_names!(found, x)
    if x isa Symbol
        for m in eachmatch(r"##_rkppl_(?:selected|local|selected_local)#\d+", String(x))
            Symbol(m.match) in found || push!(found, Symbol(m.match))
        end
    elseif x isa Expr
        foreach(a -> _selected_names!(found, a), x.args)
    elseif x isa QuoteNode
        _selected_names!(found, x.value)
    elseif x isa NamedTuple || x isa Tuple || (x isa AbstractArray && !(x isa AbstractRange))
        foreach(v -> _selected_names!(found, v), x)
    elseif x isa AbstractDict
        foreach(kv -> (_selected_names!(found, kv[1]); _selected_names!(found, kv[2])), x)
    elseif parentmodule(typeof(x)) === ReactiveKernelsPPL &&
            isstructtype(typeof(x)) && fieldcount(typeof(x)) > 0
        foreach(f -> _selected_names!(found, getfield(x, f)), fieldnames(typeof(x)))
    end
    return found
end
_selected_canon(plan) = _test_scope_alpha(plan, Dict(
    s => Symbol(replace(String(s), r"^##_rkppl_(\w+)#\d+$" => s"##\1#"), k)
    for (k, s) in enumerate(_selected_names!(Symbol[], plan))))
_merge_plans_equal(a, b) = _plans_equal(_selected_canon(a), _selected_canon(b))

# The overlaid model has the plan, the coordinates and the density of each
# twin, and the law it was derived from is unchanged.
function _merge_scoped_checks(law, overlay, twins, data, observed)
    lower(m) = lower_rkppl(m, data; conditioned = observed)
    observations = NamedTuple{observed}(data)
    bound(m) = m(; Base.structdiff(data, observations)...) | observations
    before = deepcopy(law.ast)
    merged = Base.merge(law, overlay)
    @test law.ast == before && isempty(law.rewrites)
    pm = bound(merged)
    bm = build_kernel(pm)
    u = [0.3 * sin(k) for k in 1:bm.layout.total]
    value(built, plan) = Base.invokelatest(prepare_query(built, plan, :sampler), u)
    for twin in twins
        @test _merge_plans_equal(lower(merged), lower(twin))
        pt = bound(twin)
        bt = build_kernel(pt)
        @test coordinate_names(bt.layout) == coordinate_names(bm.layout)
        @test value(bm, pm) == value(bt, pt)
    end
    coordinates(m) = collect(coordinate_names(build_kernel(bound(m)).layout))
    return (; merged, names = collect(coordinate_names(bm.layout)),
        centred = coordinates(law), lower, coordinates)
end

@testset "merge appends a fresh local in a call's scope" begin
    @testset "an effect per level, declared in a submodel" begin
        model(effects) = RKPPLModel(quote
            a ~ Normal(0, 5)
            e ~ $effects(grp)
            sigma ~ Exponential(1)
            mu = a .+ e[level, 1]
            y .~ Normal.(mu, sigma)
        end, @__MODULE__)
        law = model(:merge_scoped_effects)
        twins = model.((:merge_scoped_effects_noncentred, :merge_scoped_effects_variant))
        data = (; grp = ["a", "b", "b", "c", "a", "c", "b"], level = [1, 2, 2, 3, 1, 3, 2],
            y = [0.3, -0.8, 1.1, 0.2, -0.4, 0.9, 0.5])
        got = _merge_scoped_checks(law, quote
            e.z[1:length(levels(grp)), 1:1] .~ Normal.(0, 1)
            e.b = e.z .* e.tau[1]
        end, twins, data, (:y,))
        # The law samples `e.b`; the overlaid model samples the innovations.
        @test Symbol("e.b.1.1") in got.centred && Symbol("e.z.1.1") ∉ got.centred
        @test Symbol("e.z.1.1") in got.names && Symbol("e.b.1.1") ∉ got.names
        # refused: a path's scope must name a call of the model (rkppl-use §12, scoped targets use author paths).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(nosuch.z ~ Normal(0, 1))))
        # refused: an indexed assignment writes an element and never declares a name (merge docstring; single assignment, §9).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(e.c[1] = 2)))
        # refused: an argument is the call's input and no local of it, as in a body that binds one (rkppl-use §12).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(e.g = 1.0)))
        # refused: a pin removes a statement, so it must name one (merge docstring).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, (; var"e.absent" = 1.0)))
    end
    @testset "a definition and a draw beside names of the calling program" begin
        model(covariate) = RKPPLModel(quote
            m ~ Normal(0, 1)
            sigma_x ~ Exponential(1)
            mu_x = m .+ offset
            x ~ $covariate(missing_rows)
            sigma ~ Exponential(1)
            y .~ Normal.(x, sigma)
        end, @__MODULE__)
        law = model(:merge_scoped_missing)
        twins = (model(:merge_scoped_missing_noncentred),)
        data = (; offset = [0.1, -0.3, 0.2, 0.0, 0.4, -0.2], missing_rows = [2, 5, 6],
            y = [0.3, -0.8, 1.1])
        got = _merge_scoped_checks(law, quote
            x.centre = mu_x[missing_rows]
            x.z[axes(missing_rows, 1)] .~ Normal.(0, 1)
            x.filled = x.centre .+ sigma_x .* x.z
        end, twins, data, (:y,))
        @test Symbol("x.z.1") in got.names && Symbol("x.filled.1") ∉ got.names
    end
    @testset "a nested call's local" begin
        model(nested) = RKPPLModel(quote
            scale ~ $nested()
            y .~ Normal.(0, scale)
        end, @__MODULE__)
        law = model(:merge_scoped_nested)
        twins = model.((:merge_scoped_nested_noncentred, :merge_scoped_nested_variant))
        got = _merge_scoped_checks(law, quote
            scale.s.w ~ Normal(0, 1)
            scale.s.t = exp(scale.s.w)
        end, twins, (; y = [0.2, -0.1, 0.4]), (:y,))
        @test got.names == [Symbol("scale.s.w")]
    end
end

# A call made in a plate cell is reached by the same overlay, written as the
# cell reads the call: its locals as `v[i].z`, its arguments as the cell passes
# them (`n[i]`). The index name binds the cell index. The overlaid plate
# equals the plate whose cell calls the hand-written non-centred law, or the
# variant `merge(law, …)` (snag `rkppl-scoped-mer-92c31bf9`). A cell reads its
# statements in dependency order, so the hand-written law may declare `z`
# before or after `b` reads it; the overlay declares it at the end of the
# call's body (snag `rkppl-indexed-ce-4e92674f`).
@rkppl merge_cell_levels(n) = begin
    tau ~ Exponential(1)
    b[1:n] .~ Normal.(0, tau)
    return sum(b)
end

@rkppl merge_cell_levels_noncentred(n) = begin
    tau ~ Exponential(1)
    b = z .* tau
    z[1:n] .~ Normal.(0, 1)
    return sum(b)
end

@rkppl merge_cell_levels_declared_first(n) = begin
    tau ~ Exponential(1)
    z[1:n] .~ Normal.(0, 1)
    b = z .* tau
    return sum(b)
end

const merge_cell_levels_variant = Base.merge(merge_cell_levels, quote
    z[1:n] .~ Normal.(0, 1)
    b = z .* tau
end)

# A variant that pins a nested call's local, called per cell, and the
# definition its refusal names instead.
const merge_cell_pinned_nested = Base.merge(merge_scoped_nested, (; var"s.t" = 0.7))
const merge_cell_defined_nested = Base.merge(merge_scoped_nested, :(s.t = 0.7))

_merge_cell_model(call) = RKPPLModel(Expr(:block,
    Expr(:macrocall, Symbol("@plate"), LineNumberNode(1), :(for i in eachindex(y)
        v[i] ~ $call
        y[i] ~ Normal(v[i], 1)
    end))), @__MODULE__)

@testset "merge reaches a call made in a plate cell" begin
    data = (; n = [2, 3], y = [0.4, -0.2])
    @testset "an effect per level, declared in a per-cell submodel" begin
        model(law) = _merge_cell_model(:($law(n[i])))
        law = model(:merge_cell_levels)
        twins = model.((:merge_cell_levels_noncentred, :merge_cell_levels_variant,
            :merge_cell_levels_declared_first))
        got = _merge_scoped_checks(law, quote
            v[i].z[1:n[i]] .~ Normal.(0, 1)
            v[i].b = v[i].z .* v[i].tau
        end, twins, data, (:y,))
        @test got.names == Symbol.(["v.tau.1", "v.tau.2", "v.z.1.1", "v.z.1.2",
            "v.z.2.1", "v.z.2.2", "v.z.2.3"])
        @test Symbol("v.b.1.1") in got.centred
        # Any index name binds the cell index.
        renamed = Base.merge(law, quote
            v[j].z[1:n[j]] .~ Normal.(0, 1)
            v[j].b = v[j].z .* v[j].tau
        end)
        @test _merge_plans_equal(got.lower(renamed), got.lower(got.merged))
        # refused: a per-cell call's local is read as the cell reads it, `v[i].z` (rkppl-use §12, per-cell calls); the column path names no declaration.
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(v.b = v.z .* v.tau)))
        # refused: an index other than the cell's reads the plate's loop variable `i` as something else (the index binds the cell index, rkppl-use §12).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(v[j].b = v[j].tau .* i)))
        # refused: an argument is the call's input and no local of it, as in a body that binds one (rkppl-use §12).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(v[i].n = 2)))
        # refused: an indexed assignment writes an element and never declares a name (merge docstring; single assignment, §9).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(v[i].c[1] = 2.0)))
        # refused: a pin removes a declaration from the program, and a per-cell call's locals are not pinned (rkppl-use §12).
        @test_throws "merge(model, :(v[i].tau = 0.3))" got.lower(Base.merge(law, (; var"v.tau" = 0.3)))
        # The definition that refusal names replaces the declaration in every cell.
        @test got.coordinates(Base.merge(law, :(v[i].tau = 0.3))) ==
            Symbol.(["v.b.1.1", "v.b.1.2", "v.b.2.1", "v.b.2.2", "v.b.2.3"])
    end
    @testset "a nested call's local, and a variant's relative edit" begin
        model(nested) = _merge_cell_model(:($nested()))
        law = model(:merge_scoped_nested)
        twins = model.((:merge_scoped_nested_noncentred, :merge_scoped_nested_variant))
        got = _merge_scoped_checks(law, quote
            v[i].s.w ~ Normal(0, 1)
            v[i].s.t = exp(v[i].s.w)
        end, twins, (; y = data.y), (:y,))
        @test got.names == Symbol.(["v.s.w.1", "v.s.w.2"])
        # refused: a variant's pin of a nested local would apply at every cell; per-cell pins are not supported (rkppl-use §12).
        @test_throws "merge(merge_scoped_nested, :(s.t = 0.7))" got.lower(model(:merge_cell_pinned_nested))
        # The definition that refusal names leaves no parameter in any cell.
        @test got.centred == Symbol.(["v.s.t.1", "v.s.t.2"])
        @test isempty(got.coordinates(model(:merge_cell_defined_nested)))
    end
end

# A one-column effect matrix per cell, the law BRM states for a collection
# cell. The overlay declares `v[i].z` after `v[i].b` reads it. A cell that
# lowered its statements as written read `z` there from its own per-index
# plate and differed from the law declaring `z` first in the last bit of the
# native Enzyme gradient (8.9e-16 at the fourth of these points). Read in
# dependency order, all three are one program with the same gradient, to
# the bit (snag `rkppl-indexed-ce-4e92674f`).
@rkppl merge_cell_column(n) = begin
    tau ~ HalfNormal(1)
    b[1:n, 1:1] .~ Normal.(0, tau)
    return sum(b)
end

@rkppl merge_cell_column_declared_first(n) = begin
    tau ~ HalfNormal(1)
    z[1:n, 1:1] .~ Normal.(0, 1)
    b = z .* tau
    return sum(b)
end

@rkppl merge_cell_column_declared_last(n) = begin
    tau ~ HalfNormal(1)
    b = z .* tau
    z[1:n, 1:1] .~ Normal.(0, 1)
    return sum(b)
end

@testset "a cell reads a local declared after its first read in dependency order" begin
    data = (; n = [2, 3], y = [0.1, -0.2])
    model(law) = _merge_cell_model(:($law(n[i])))
    law = model(:merge_cell_column)
    twins = model.((:merge_cell_column_declared_first, :merge_cell_column_declared_last))
    got = _merge_scoped_checks(law, quote
        v[i].z[1:n[i], 1:1] .~ Normal.(0, 1)
        v[i].b = v[i].z .* v[i].tau
    end, twins, data, (:y,))
    @test got.names == Symbol.(["v.tau.1", "v.tau.2", "v.z.1.1.1", "v.z.1.2.1",
        "v.z.2.1.1", "v.z.2.2.1", "v.z.2.3.1"])
    samplers = map((got.merged, twins...)) do m
        plan = m(; n = data.n) | (; y = data.y)
        built = build_kernel(plan)
        prepare_sampler(built, plan, zeros(built.layout.total); backend = _GEN_BACKEND)
    end
    rng = Random.Xoshiro(7)
    for _ in 1:5
        u = 0.4 .* randn(rng, length(got.names))
        results = map(s -> sampler_value_and_gradient!(s, similar(u), u), samplers)
        @test all(r -> isequal(r, first(results)), results)
    end
end

@testset "merge NamedTuple fix transparency" begin
    n = 6
    fixed = Base.merge(merge_base, (; s = fill(2.0, n)))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    cols, _ = _gen_columns()
    @test length(cols[:y]) == n
    # The fixed value travels: no `s` kwarg needed at the call.
    bf = (fixed(; x = cols[:x]) | (; y = cols[:y]))
    @test bf.columns[:s] == fill(2.0, n)
    bh = (hand(; x = cols[:x], s = fill(2.0, n)) | (; y = cols[:y]))
    # A pin is a whole model-level array; the handwritten input is a row column.
    # Both spellings retain the same mathematics and free coordinates.
    u = [0.2, -0.1]
    @test build_kernel(bf).layout.total == build_kernel(bh).layout.total
    @test _query(build_kernel(bf).spec, bf, :posterior, u) ≈
        _query(build_kernel(bh).spec, bh, :posterior, u)
    # Explicit kwargs win over fixed (SB easily-rebound data).
    rebound = (fixed(; x = cols[:x], s = ones(n)) | (; y = cols[:y]))
    @test rebound.columns[:s] == ones(n)
    # Fix-wins over a splice naming the same LHS in one call.
    both = Base.merge(merge_base, :(s ~ merge_latent_normal(2.0)),
        (; s = fill(2.0, n)))
    @test both.fixed[:s] == fill(2.0, n)
    bb = (both(; x = cols[:x]) | (; y = cols[:y]))
    @test _query(build_kernel(bb).spec, bb, :posterior, u) ≈
        _query(build_kernel(bh).spec, bh, :posterior, u)
end

@testset "merge chaining" begin
    chained = Base.merge(
        Base.merge(Base.merge(merge_base, :(a ~ Normal(0, 10))),
            :(b ~ Normal(0, 3))),
        :(s ~ merge_latent_normal(2.0)))
    single = Base.merge(merge_base, quote
        a ~ Normal(0, 10)
        b ~ Normal(0, 3)
        s ~ merge_latent_normal(2.0)
    end)
    hand = @rkppl begin
        a ~ Normal(0, 10)
        b ~ Normal(0, 3)
        s ~ merge_latent_normal(2.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    @test _plans_equal(_merge_lower(chained), _merge_lower(hand))
    @test _plans_equal(_merge_lower(single), _merge_lower(hand))
end

@testset "merge loud failures" begin
    # Not a statement.
    # refused: merge override is not a statement (P9, 18h1h54: merge replaces a statement)
    @test_throws SurfaceLoweringError Base.merge(merge_base, :(x + 1))
    # refused: bare symbol is not a statement (P9, 18h1h54)
    @test_throws SurfaceLoweringError Base.merge(merge_base, :b)
    # A partial element write names no complete declaration.
    @test_throws SurfaceLoweringError Base.merge(merge_base, :(c[1] = 2))
    # refused: a ranged observation override double-observes y (10gzbm9 merge-partial)
    @test_throws SurfaceLoweringError Base.merge(merge_base,
        Expr(:call, :.~, :(y[1:3]), :(Normal.(mu, s))))
    # Julia blocks are transparent during statement splicing.
    @test _plans_equal(_merge_lower(Base.merge(merge_base,
        quote
            begin
                a ~ Normal(0, 10)
            end
        end)), _merge_lower(Base.merge(merge_base, :(a ~ Normal(0, 10)))))
    # A broken base (duplicate LHS) fails closed, naming the name.
    dup = RKPPLModel(quote
        a ~ Normal(0, 1)
        a ~ Normal(0, 2)
        y .~ Normal.(a, 1.0)
    end, @__MODULE__)
    # refused: single assignment: base binds a twice
    @test_throws SurfaceLoweringError Base.merge(dup, :(a ~ Normal(0, 1)))
    # A bare stem replaces the complete indexed declaration.
    lev = @rkppl begin
        a ~ Normal(0, 1)
        c[levels(g)[2:end]] .~ Normal.(0, 2)
        mu = a .+ c[g]
        y .~ Normal.(mu, 1.5)
    end
    err = try
        Base.merge(lev, :(c ~ Normal(0, 1)))
        nothing
    catch e
        e
    end
    # capability: replace an indexed declaration with a scalar statement; check uses at bind (P9 18h1h54; todo `1qlbn5b`).
    @test err === nothing

    # refused: a fix must name a statement to remove (merge docstring).
    # refused: pin names no model statement (unknown name)
    @test_throws SurfaceLoweringError Base.merge(merge_base, (; nosuch = ones(6)))
    fixed_array = Base.merge(lev, (; c = ones(6)))
    @test fixed_array.fixed[:c] == ones(6)
    @test !occursin("c[levels", sprint(Base.show_unquoted, fixed_array.ast))
    # A plate-cell local has its own scope; appending a top-level definition
    # of the same name preserves the cell's authored value.
    plated = RKPPLModel(Expr(:block,
            :(a ~ Normal(0, 1)), :(b ~ Normal(0, 2)), :(s ~ Exponential(1)),
            Expr(:macrocall, Symbol("@plate"), LineNumberNode(4),
                Expr(:for, Expr(:(=), :i, :(eachindex(y))),
                    Expr(:block, LineNumberNode(5),
                        :(t = a .+ b .* x[i]),
                        :(y[i] ~ Normal.(t, s)))))), @__MODULE__)
    shadowed = Base.merge(plated, :(t = a .+ b .* x))
    cols = Dict(:y => [-0.1, 0.8, 0.2], :x => [0.3, 0.5, -0.2])
    bound = bind_data(lower_rkppl(shadowed.ast, cols; conditioned = keys(cols)), cols)
    built = build_kernel(bound)
    u = unconstrain(built.layout, (; a = 0.2, b = -0.3, s = 1.1))
    oracle = v -> begin
        q = constrain(built.layout, v)
        logpdf(Normal(), q.a) + logpdf(Normal(0, 2), q.b) +
            logpdf(Exponential(), q.s) + log(q.s) +
            sum(logpdf.(Normal.(q.a .+ q.b .* cols[:x], q.s), cols[:y]))
    end
    _check_model_math(built, bound, u, oracle)
end

@testset "merge joint session over shared defs" begin
    m1 = @rkppl begin
        b ~ Normal(0, 1)
        a ~ Normal(0, 1)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    m2 = @rkppl begin
        b ~ Normal(0, 1)
        a ~ Normal(0, 3)
        t ~ merge_latent_normal(2.0)
        nu = a .+ b .* x
        y ~ merge_normal_stream(nu, t)
    end
    p1 = _merge_lower(m1)
    p2 = _merge_lower(m2)
    @test any(p -> _test_scope_name(p1, p.name) === :s_r, p1.parameters)
    @test !any(p -> _test_scope_name(p1, p.name) === :t_r, p1.parameters)
    @test any(p -> _test_scope_name(p2, p.name) === :t_r, p2.parameters)
    @test !any(p -> _test_scope_name(p2, p.name) === :s_r, p2.parameters)
end

@testset "merge demo end to end" begin
    cols, _ = _gen_columns()
    merged = Base.merge(merge_scale_base, :(s ~ HalfNormal(1.0)))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        s ~ HalfNormal(1.0)
        mu = a .+ b .* x
        y .~ Normal.(mu, s)
    end
    bm = (merged(; x = cols[:x]) | (; y = cols[:y]))
    bh = (hand(; x = cols[:x]) | (; y = cols[:y]))
    @test _plans_equal(bm, bh)
    u = [0.5, -0.25, 0.1]
    @test _query(build_kernel(bm).spec, bm, :posterior, u) ==
          _query(build_kernel(bh).spec, bh, :posterior, u)
    _check_gradient(build_kernel(bm).spec, bm, u)
    # The fix path queries identically to explicit data.
    n = length(cols[:y])
    fixed = Base.merge(merge_base, (; s = fill(2.0, n)))
    handf = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    bf = (fixed(; x = cols[:x]) | (; y = cols[:y]))
    bhf = (handf(; x = cols[:x], s = fill(2.0, n)) | (; y = cols[:y]))
    @test build_kernel(bf).layout.total == build_kernel(bhf).layout.total
    uf = [0.5, -0.25]
    @test _query(build_kernel(bf).spec, bf, :posterior, uf) ==
          _query(build_kernel(bhf).spec, bhf, :posterior, uf)
end

@testset "merge pins a number" begin
    # A pinned number reads as the definition it replaces (decisions
    # 18h1h54, 0dejlw1): `s` drops its submodel prior and scales the stream.
    X = [0.5, -1.0, 1.5, 0.0]
    Y = [0.3, -0.8, 1.9, 0.2]
    bound = Base.merge(merge_base, (; s = 2.0))(; x = X) | (; y = Y)
    built = build_kernel(bound)
    u = [0.2, -0.4]
    values = ReactiveKernelsPPL.constrain(built.layout, u)
    a, b = values.a, values.b
    @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
        sum(logpdf.(Normal.(a .+ b .* X, 2.0), Y))
end

# A definition and a density factor can share a name without declaring it
# twice (snag rkppl-merge-cann-543a7774). Handwritten twins check the resulting
# probability law, including ordinary reverse gradients, rather than only ASTs.
@rkppl merge_factor_law(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    t ~ Normal(0, width)
    return t
end
@rkppl merge_factor_broad(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    t ~ Normal(0, 2 * width)
    return t
end
@rkppl merge_factor_doubled(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = 2 * sum(x)
    t ~ Normal(0, width)
    return t
end
@rkppl merge_factor_removed(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    return t
end
@rkppl merge_factor_nested(n, width) = begin
    inner ~ merge_factor_law(n, width)
    return inner
end
@rkppl merge_factor_nested_removed(n, width) = begin
    inner ~ merge_factor_removed(n, width)
    return inner
end
const merge_factor_variant = Base.merge(merge_factor_law, :(@remove_factor t))
const merge_factor_nested_variant = Base.merge(merge_factor_nested,
    :(@remove_factor inner.t))

function _merge_factor_compare(model, hand, data; output, oracle, same_plan = true)
    bound, twin = bind_data(model(; data...)), bind_data(hand(; data...))
    built, other = build_kernel(bound), build_kernel(twin)
    same_plan && @test _plans_equal(bound, twin)
    @test coordinate_names(built.layout) == coordinate_names(other.layout)
    u = [0.2 * cos(k) for k in 1:built.layout.total]
    actual = _query(built.spec, bound, :posterior, u)
    @test actual ≈ _query(other.spec, twin, :posterior, u)
    @test actual ≈ oracle(u)
    @test _query(built.spec, bound, output, u) ≈
        _query(other.spec, twin, output, u)
    @test _check_gradient(built.spec, bound, u) ≈
        _check_gradient(other.spec, twin, u)
    return bound, built
end

function _merge_field_logdensity(u)
    s, x = exp(u[1]), view(u, 2:length(u))
    return logpdf(Exponential(1), s) + u[1] + sum(logpdf.(Normal(0, s), x))
end

@testset "merge distinguishes a definition from its scalar factor" begin
    base = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = sum(x)
        t ~ Normal(0, width)
    end
    broad = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = sum(x)
        t ~ Normal(0, 2 * width)
    end
    doubled = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = 2 * sum(x)
        t ~ Normal(0, width)
    end
    removed = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = sum(x)
    end
    before = deepcopy(base.ast)
    for n in (0, 3, 8)
        data = (; n, width = 0.4)
        for (edit, hand, mult, scale) in
            ((:(t ~ Normal(0, 2 * width)), broad, 1, 2),
             (:(t = 2 * sum(x)), doubled, 2, 1),
             (:(@remove_factor t), removed, 1, 0))
            oracle = u -> _merge_field_logdensity(u) + (scale == 0 ? 0.0 :
                logpdf(Normal(0, scale * data.width), mult * sum(view(u, 2:length(u)))))
            _merge_factor_compare(Base.merge(base, edit), hand, data; output = :t, oracle)
        end
    end
    @test base.ast == before
    # Statement order does not turn a valid pair into a duplicate.
    reversed = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t ~ Normal(0, width)
        t = sum(x)
    end
    _merge_factor_compare(Base.merge(reversed, :(@remove_factor t)), removed,
        (; n = 3, width = 0.4); output = :t, oracle = _merge_field_logdensity)

    pinned_hand = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = 0.25
    end
    # A supplied pin and a literal have different data ports but the same law.
    _merge_factor_compare(Base.merge(base, (; t = 0.25)), pinned_hand,
        (; n = 3, width = 0.4); output = :t, oracle = _merge_field_logdensity,
        same_plan = false)
end

@testset "merge edits scoped factors and reusable variants" begin
    base = @rkppl begin f ~ merge_factor_law(n, width) end
    broad = @rkppl begin f ~ merge_factor_broad(n, width) end
    doubled = @rkppl begin f ~ merge_factor_doubled(n, width) end
    removed = @rkppl begin f ~ merge_factor_removed(n, width) end
    variant = @rkppl begin f ~ merge_factor_variant(n, width) end
    before = deepcopy(merge_factor_law.body)
    for (edit, hand, mult, scale) in
        ((:(f.t ~ Normal(0, 2 * width)), broad, 1, 2),
         (:(f.t = 2 * sum(f.x)), doubled, 2, 1),
         (:(@remove_factor f.t), removed, 1, 0))
        oracle = u -> _merge_field_logdensity(u) + (scale == 0 ? 0.0 :
            logpdf(Normal(0, scale * 0.4), mult * sum(view(u, 2:length(u)))))
        _merge_factor_compare(Base.merge(base, edit), hand, (; n = 3, width = 0.4);
            output = :f, oracle)
    end
    _merge_factor_compare(variant, removed, (; n = 5, width = 0.4);
        output = :f, oracle = _merge_field_logdensity)
    nested = @rkppl begin f ~ merge_factor_nested(n, width) end
    nested_hand = @rkppl begin f ~ merge_factor_nested_removed(n, width) end
    nested_variant = @rkppl begin f ~ merge_factor_nested_variant(n, width) end
    for model in (Base.merge(nested, :(@remove_factor f.inner.t)), nested_variant)
        _merge_factor_compare(model, nested_hand, (; n = 3, width = 0.4);
            output = :f, oracle = _merge_field_logdensity)
    end
    # Removing a statement before appending a local must keep the return last.
    with_local = Base.merge(base, quote
        @remove_factor f.t
        f.z ~ Normal(0, 1)
        f.t = sum(f.x) + f.z
    end)
    @test build_kernel(with_local(; n = 3, width = 0.4)).layout.total == 5
    pinned = Base.merge(base, (; var"f.t" = 0.25))
    p = bind_data(pinned(; n = 3, width = 0.4))
    b = build_kernel(p)
    u = fill(0.1, b.layout.total)
    @test _query(b.spec, p, :f, u) == 0.25
    @test _query(b.spec, p, :posterior, u) ≈ _merge_field_logdensity(u)
    @test merge_factor_law.body == before
    @test isempty(base.rewrites)
end

# A call made in a plate cell takes the removal as the cell reads the call
# (`v[i].t`, any index name), and a variant's removal applies in every cell.
# Each equals the plate whose cell calls the handwritten law without the factor.
@rkppl merge_cell_factor_law(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    t ~ Normal(0, width)
    return s
end
@rkppl merge_cell_factor_removed(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    return s
end
const merge_cell_factor_variant = Base.merge(merge_cell_factor_law, :(@remove_factor t))

@testset "factor removal reaches a call made in a plate cell" begin
    inputs, observed = (; n = [2, 3], width = 0.4), (; y = [0.4, -0.2])
    lower(m) = lower_rkppl(m, Base.merge(inputs, observed); conditioned = (:y,))
    function evaluate(m)
        plan = m(; inputs...) | observed
        built = build_kernel(plan)
        u = [0.3 * sin(k) for k in 1:built.layout.total]
        return collect(coordinate_names(built.layout)),
            _query(built.spec, plan, :posterior, u), u
    end
    model(law) = _merge_cell_model(:($law(n[i], width)))
    law, hand = model(:merge_cell_factor_law), model(:merge_cell_factor_removed)
    before = deepcopy(law.ast)
    names, expected, u = evaluate(hand)
    @test names == Symbol.(["v.s.1", "v.s.2", "v.x.1.1", "v.x.1.2",
        "v.x.2.1", "v.x.2.2", "v.x.2.3"])
    # Independent density: each cell's scale and field, then its observation.
    cells = (view(u, 3:4), view(u, 5:7))
    @test expected ≈ sum(logpdf(Exponential(1), exp(u[k])) + u[k] +
        sum(logpdf.(Normal(0, exp(u[k])), cells[k])) +
        logpdf(Normal(exp(u[k]), 1), observed.y[k]) for k in 1:2)
    for edited in (Base.merge(law, :(@remove_factor v[i].t)),
                   Base.merge(law, :(@remove_factor v[j].t)),
                   model(:merge_cell_factor_variant))
        @test _merge_plans_equal(lower(edited), lower(hand))
        got_names, got, _ = evaluate(edited)
        @test got_names == names
        @test got == expected
    end
    @test law.ast == before && isempty(law.rewrites)
    # refused: a per-cell call's local is named as the cell reads it, `v[i].t` (rkppl-use §12, per-cell calls); the column path names no statement.
    @test_throws "v[i]" lower(Base.merge(law, :(@remove_factor v.t)))
    # refused: the directive must name an existing factor on a defined value (merge docstring); this law has none.
    @test_throws SurfaceLoweringError lower(Base.merge(hand, :(@remove_factor v[i].t)))
end

@rkppl merge_factor_groups(n, starts, sizes, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    cs = vcat(0.0, cumsum(x))
    totals = cs[starts .+ sizes] .- cs[starts]
    totals .~ Normal.(0, width .* sizes)
    return totals
end
@rkppl merge_factor_groups_removed(n, starts, sizes, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    cs = vcat(0.0, cumsum(x))
    totals = cs[starts .+ sizes] .- cs[starts]
    return totals
end
@rkppl merge_factor_groups_broad(n, starts, sizes, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    cs = vcat(0.0, cumsum(x))
    totals = cs[starts .+ sizes] .- cs[starts]
    totals .~ Normal.(0, 2 * width .* sizes)
    return totals
end
const merge_factor_groups_variant = Base.merge(merge_factor_groups,
    :(@remove_factor totals))

@testset "merge removes dotted factors on ragged component sums" begin
    law = @rkppl begin f ~ merge_factor_groups(n, starts, sizes, width) end
    hand = @rkppl begin f ~ merge_factor_groups_removed(n, starts, sizes, width) end
    variant = @rkppl begin f ~ merge_factor_groups_variant(n, starts, sizes, width) end
    broad = @rkppl begin f ~ merge_factor_groups_broad(n, starts, sizes, width) end
    for sizes in (Int[], [1, 3, 2], [2, 3, 4])
        starts = cumsum(vcat(1, sizes))[1:end-1]
        data = (; n = sum(sizes), starts, sizes, width = 0.4)
        # Returning a computed vector does not create an observation stream,
        # even when that vector carries a dotted factor.
        bound = bind_data(law(; data...))
        built = build_kernel(bound)
        @test built.layout.total == data.n + 1
        u = fill(0.1, built.layout.total)
        totals = [sum(view(u, (start + 1):(start + size)))
            for (start, size) in zip(starts, sizes)]
        @test _query(built.spec, bound, :f, u) ≈ totals
        @test _query(built.spec, bound, :posterior, u) ≈
            _merge_field_logdensity(u) + sum(logpdf.(Normal.(0, data.width .* sizes), totals))
        _merge_factor_compare(Base.merge(law, :(@remove_factor f.totals)), hand, data;
            output = :f, oracle = _merge_field_logdensity)
        _merge_factor_compare(variant, hand, data;
            output = :f, oracle = _merge_field_logdensity)
        oracle = u -> _merge_field_logdensity(u) + sum((
            logpdf(Normal(0, 2 * data.width * size),
                sum(view(u, (start + 1):(start + size))))
            for (start, size) in zip(starts, sizes)); init = 0.0)
        _merge_factor_compare(Base.merge(law,
            :(f.totals .~ Normal.(0, 2 * width .* sizes))), broad, data;
            output = :f, oracle)
    end
end

@testset "factor removal diagnoses absent or ambiguous statements" begin
    base = @rkppl begin x ~ Normal(0, 1); t = 2 * x; t ~ Normal(0, 1) end
    for edit in (:(@remove_factor), :(@remove_factor t x), :(@remove_factor missing),
                 :(@remove_factor x), :(@remove_factor t[1]), :(@remove_factor 1))
        @test_throws SurfaceLoweringError Base.merge(base, edit)
    end
    @test_throws SurfaceLoweringError Base.merge(Base.merge(base, :(@remove_factor t)),
        :(@remove_factor t))
    for dup in (@rkppl(begin x ~ Normal(0, 1); t = x; t = 2 * x; t ~ Normal(0, 1) end),
                @rkppl(begin x ~ Normal(0, 1); t = x; t ~ Normal(0, 1); t ~ Normal(0, 2) end))
        @test_throws SurfaceLoweringError Base.merge(dup, :(t = x))
        @test_throws SurfaceLoweringError Base.merge(dup, :(t ~ Normal(0, 3)))
        @test_throws SurfaceLoweringError Base.merge(dup, :(@remove_factor t))
        @test_throws SurfaceLoweringError Base.merge(dup, (; t = 0.0))
    end
end
