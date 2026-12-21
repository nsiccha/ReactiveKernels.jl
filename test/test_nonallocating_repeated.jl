# Focused optional-extension regression; also run by the NA integration runner.
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

repeated_na_spec = @kernel repeated_nonallocating(q, d) = begin
    z = q .* d
    y = sum(z .* z)
    return y
end

function repeated_na_source_snapshot(spec)
    g = spec.graph
    (; values = copy(g.values), recipes = copy(g.recipes),
       producers = deepcopy(g.producers), aliases = copy(g.aliases),
       version = g.version, preparations = g.preparations,
       source = map(r -> repr(r.source), g.recipes),
       ports = copy(spec.ports), port_order = copy(spec.port_order),
       have = copy(spec.have_names), want = copy(spec.want_names))
end

@testset "independent non-allocating preparations" begin
    @test Base.get_extension(ReactiveKernels,
                             :ReactiveKernelsMutatingFunctionsExt) !== nothing
    @test Base.get_extension(ReactiveKernels,
                             :ReactiveKernelsEnzymeExt) !== nothing
    spec = repeated_na_spec
    source_before = repeated_na_source_snapshot(spec)
    d = collect(range(0.2, 1.1; length = 16))
    q0 = collect(range(-0.5, 0.4; length = 16))
    q1 = q0 .+ 0.13
    inputs_before = map(copy, (d, q0, q1))

    @testset "primal buffers belong to each callable" begin
        # Both kernels run one compiled body while every cache slot still holds
        # nothing, so the slots can only differ by the kernel that holds them.
        k1 = prepare_nonallocating(spec; have = (:q, :d), want = :z)
        k2 = prepare_nonallocating(spec; have = (:q, :d), want = :z)
        asts = map(k -> deepcopy(code_expr(k)), (k1, k2))
        z1 = k1(q0, d)
        saved_z1 = copy(z1)
        z2 = k2(q1, d)
        @test z1 ≈ q0 .* d
        @test z2 ≈ q1 .* d
        @test z1 !== z2
        @test z1 == saved_z1
        @test any(slot -> slot isa Base.RefValue && slot[] === z1, k1.caches)
        @test any(slot -> slot isa Base.RefValue && slot[] === z2, k2.caches)
        @test k1(q1, d) === z1
        saved_z2 = copy(z2)
        @test k1(q0, d) ≈ q0 .* d
        @test z2 == saved_z2
        @test map(code_expr, (k1, k2)) == asts
    end

    for (label, backend) in (
            ("ordinary Reverse", AutoEnzyme(mode = Enzyme.Reverse)),
            ("explicit Const", AutoEnzyme(mode = Enzyme.Reverse,
                                          function_annotation = Enzyme.Const)))
        @testset "$label" begin
            # Keep the established Const recipe separate from default Reverse.
            # Compile two unseeded kernels together, then a third after warming.
            kernels = [prepare_nonallocating(spec; have = (:q, :d),
                         want = :y, bound = (; d)) for _ in 1:2]
            asts = map(k -> deepcopy(code_expr(k)), kernels)
            prepared = [prepare_ad(k, backend, q0; active = :q) for k in kernels]
            push!(kernels, prepare_nonallocating(spec; have = (:q, :d),
                                                want = :y, bound = (; d)))
            push!(asts, deepcopy(code_expr(last(kernels))))
            push!(prepared, prepare_ad(last(kernels), backend, q1; active = :q))
            for (i, k) in enumerate(kernels), other in kernels[1:i-1]
                for (slot, other_slot) in zip(k.caches, other.caches)
                    slot isa Base.RefValue || continue
                    @test slot !== other_slot
                    slot[] isa AbstractArray && @test slot[] !== other_slot[]
                end
            end
            for (round, q) in enumerate((q0, q1, q0)), i in eachindex(kernels)
                k, ad = kernels[i], prepared[i]
                # Interleave changed points in the other primal and AD objects.
                other_q = isodd(round) ? q1 : q0
                other = mod1(i + 1, length(kernels))
                @test kernels[other](other_q) ≈ sum((other_q .* d).^2)
                @test ad_value_and_gradient(prepared[other], other_q)[2] ≈
                      2 .* other_q .* d.^2
                value, gradient = ad_value_and_gradient(ad, q)
                @test value ≈ sum((q .* d).^2)
                @test gradient ≈ 2 .* q .* d.^2
                @test k(q) ≈ value
                @test map(code_expr, kernels) == asts
                @test repeated_na_source_snapshot(spec) == source_before
                @test (d, q0, q1) == inputs_before
            end
        end
    end
    @test repeated_na_source_snapshot(spec) == source_before
    @test (d, q0, q1) == inputs_before
end

@testset "row gathers keep the type of the colon index" begin
    spec = @kernel gather_rows(x::Matrix{Float64}, i::Int, ids::Vector{Int}) = begin
        row = x[i, :]
        rows = x[ids, :]
    end
    x = [1.0 2.0 3.0; -1.0 0.5 -0.25]
    k = prepare_nonallocating(spec, x, 1, [2, 1]; have = (:x, :i, :ids),
        want = (:row, :rows), type_stability = :error, type_stability_level = :all)
    for (a, i, ids) in ((x, 1, [2, 1]), (x, 2, [1, 1]), (x[:, 1:2], 2, Int[]),
                        (x, 1, [1, 2]))
        row, rows = k(a, i, ids)
        @test row == a[i, :]
        @test rows == a[ids, :]
    end
end

bound_number_na_spec = @kernel bound_number_nonallocating(
        q::Vector{Float64}, d::Vector{Float64}, s::Float64) = begin
    z = q .* d .* s
    y::Float64 = sum(z .* z)
    return y
end

function bound_number_na_primal_bytes(k, q)
    k(q)
    k(q)
    @allocated k(q)
end

# The user's direction on numeric values (`runtime-values requirement` decision
# `2026-11-06T01-09-46-212-0ikeidi`): a bound number is a runtime input, so its
# value is not part of a kernel's type and costs no compile.
@testset "non-allocating preparations share a body, not their state" begin
    d = collect(range(0.2, 1.1; length = 16))
    q0 = collect(range(-0.5, 0.4; length = 16))
    q1 = q0 .+ 0.13
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    prepare_at(s; want = :y) = prepare_nonallocating(bound_number_na_spec;
        have = (:q, :d, :s), want, bound = (; d, s))
    expected(q, s) = sum((q .* d .* s) .^ 2)

    @testset "one type across values of a bound number" begin
        k, same, other = prepare_at(2.0), prepare_at(2.0), prepare_at(5.0)
        @test typeof(k) === typeof(same) === typeof(other)
        ads = map(x -> prepare_ad(x, backend, q0; active = :q), (k, same, other))
        @test typeof(ads[1]) === typeof(ads[2]) === typeof(ads[3])
        # Each kernel and gradient reads its own values from one compiled body.
        for (x, ad, s) in zip((k, same, other), ads, (2.0, 2.0, 5.0)), q in (q0, q1)
            @test x(q) ≈ expected(q, s)
            value, gradient = ad_value_and_gradient(ad, q)
            @test value ≈ expected(q, s)
            @test gradient ≈ 2 .* q .* (d .* s) .^ 2
        end
    end

    @testset "kernels of one type share no slot" begin
        k1, k2 = prepare_at(2.0; want = :z), prepare_at(5.0; want = :z)
        @test typeof(k1) === typeof(k2)
        z1 = k1(q0)
        saved = copy(z1)
        z2 = k2(q1)
        @test z1 !== z2
        @test z1 == saved
        @test z2 ≈ q1 .* d .* 5.0
        slots(k) = filter(slot -> slot isa Base.RefValue, collect(k.caches))
        @test !isempty(slots(k1))
        @test all(pair -> first(pair) !== last(pair), zip(slots(k1), slots(k2)))
        @test k1(q1) === z1
        @test z2 ≈ q1 .* d .* 5.0
    end

    @testset "a deepcopy owns its slots" begin
        k = prepare_at(2.0; want = :z)
        z = k(q0)
        saved = copy(z)
        copied = deepcopy(k)
        @test typeof(copied) === typeof(k)
        result = copied(q1)
        @test result !== z
        @test result ≈ q1 .* d .* 2.0
        @test z == saved
    end

    @testset "a warm call allocates nothing" begin
        k = prepare_at(2.0)
        @test bound_number_na_primal_bytes(k, q0) == 0
    end
end

# A Base function as a HAVE argument. Julia does not specialize a method on a
# `Function` argument that it only passes on, so each measuring helper below
# names the function's type (`f::F`). A helper without that is compiled for
# `f::Function` and reaches the kernel by dynamic dispatch, and the bytes that
# dispatch allocates belong to the helper, not to the kernel.
function_port_na_spec = @kernel function_port_nonallocating(
        q::Vector{Float64}, rows::Vector{Vector{Float64}}, fun) = begin
    cells = plate(rows) do row
        s = fun(q[1])
        s .* row
    end
    y::Float64 = sum(sum, cells) + fun(q[2])
    return y
end

struct FunctionPortSoftsign
    width::Float64
end
(f::FunctionPortSoftsign)(x) = x / (f.width + abs(x))

function function_port_primal_bytes(k, q, rows, f::F) where {F}
    k(q, rows, f)
    k(q, rows, f)
    @allocated k(q, rows, f)
end

function function_port_gradient_bytes(ad, g, q, rows, f::F) where {F}
    ad_value_and_gradient!(ad, g, q, rows, f)
    ad_value_and_gradient!(ad, g, q, rows, f)
    @allocated ad_value_and_gradient!(ad, g, q, rows, f)
end

@testset "a function argument allocates nothing in warm calls" begin
    rows = [collect(range(0.2; step = 0.1, length = n)) for n in (3, 0, 5)]
    q0, q1 = [0.7, -0.3], [-0.4, 0.9]
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    have = (:q, :rows, :fun)
    # `cos` is a `Function`; the callable struct is not and is the control.
    for f in (cos, FunctionPortSoftsign(1.5))
        k = prepare_nonallocating(function_port_na_spec, q0, rows, f; have, want = :y)
        plain = prepare(function_port_na_spec; have, want = :y)
        ad = prepare_ad(k, backend, q0, rows, f; active = :q)
        reference = prepare_ad(plain, backend, q0, rows, f; active = :q)
        g, g_reference = similar(q0), similar(q0)
        for q in (q0, q1, q0)
            @test k(q, rows, f) ≈ plain(q, rows, f)
            value, gradient = ad_value_and_gradient!(ad, g, q, rows, f)
            value_reference, _ = ad_value_and_gradient!(
                reference, g_reference, q, rows, f)
            @test gradient === g
            @test value ≈ value_reference
            @test g ≈ g_reference
        end
        @test function_port_primal_bytes(k, q1, rows, f) == 0
        @test function_port_gradient_bytes(ad, g, q1, rows, f) == 0
    end
end
