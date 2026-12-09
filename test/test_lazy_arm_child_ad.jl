module LazyArmChildADTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# A function-shaped child called where the splicer cannot reach it: a lazy
# branch arm (top-level recipe, plate cell, scan step) or a deferred closure.
# Its planned recipes are inlined at the call, so no runtime `KernelSpec`
# application plans the child inside the differentiated kernel.
@kernel stable_softplus(z) = begin
    value = if z > 0.0
        z + log1p(exp(-z))
    else
        log1p(exp(z))
    end
    return value
end

@kernel first_plus(x, values) = begin
    result = x + values[1]
    return result
end

@kernel cumulative(xs, gain) = begin
    updates = scan(xs; init = 0.0) do carry, x
        next = carry + x * gain
        (next, next)
    end
    total = sum(updates)
    return total
end

@kernel top_arm(s) = begin
    v = if s > 0.0
        stable_softplus(s)
    else
        0.0
    end
    return v
end

@kernel plate_arms(xs, s) = begin
    values = plate(xs) do x
        v = if x > 0.0
            stable_softplus(x * s)
        elseif x < 0.0
            -LazyArmChildADTests.stable_softplus(-x * s)
        else
            0.0
        end
        v
    end
    total = sum(values)
    return total
end

@kernel scan_arm(xs, s) = begin
    trajectory = scan(xs; init = 0.0) do c, x
        n = x > 0.0 ? c + stable_softplus(x * s) : c
        (n, n)
    end
    total = sum(trajectory)
    return total
end

@kernel deferred_child(xs, s) = begin
    total = sum(x -> stable_softplus(x * s), xs)
    return total
end

@kernel guarded_cells(xs, values) = begin
    cells = plate(xs) do x
        x > 0.0 ? first_plus(x, values) : 0.0
    end
    return cells
end

@kernel scaled_sum(xs, gain) = begin
    cells = plate(xs) do x
        x * gain + log1p(exp(x * gain))
    end
    total = sum(cells)
    return total
end

@kernel first_partial(xs) = begin
    partial = scan(xs; init = 0.0) do carry, x
        next = carry + x
        (next, next)
    end
    head = partial[1]
    return head
end

# Children holding a plate or scan are prepared once when the caller is
# defined and applied in the arm.
@kernel scan_child_arm(xs, gain) = begin
    v = gain > 0.0 ? cumulative(xs, gain) : 0.0
    return v
end

@kernel plate_child_arm(xs, gain) = begin
    v = gain > 0.0 ? scaled_sum(xs, gain) : 0.0
    return v
end

@kernel cell_scan_child(groups, gain) = begin
    cells = plate(groups) do xs
        cell::Float64 = gain > 0.0 ? cumulative(xs, gain) : 0.0
        cell
    end
    total = sum(cells)
    return total
end

# The same shape undeclared, with a child nothing else in this module calls:
# inferring the cell then widens the nested call to `Any`, and the summed plate
# must still add its cells (todo `1a2te8d`).
@kernel running_total(xs, gain) = begin
    updates = scan(xs; init = 0.0) do carry, x
        next = carry + x * gain
        (next, next)
    end
    total = sum(updates)
    return total
end

@kernel undeclared_cell_scan_child(groups, gain) = begin
    cells = plate(groups) do xs
        gain > 0.0 ? running_total(xs, gain) : 0.0
    end
    total = sum(cells)
    return total
end

@kernel guarded_region_child(xs, flag) = begin
    v = flag > 0 ? first_partial(xs) : 0.0
    return v
end

# Children calling a callable object by its bare name: a functor whose type
# another module defines, a prepared kernel and an ad_value_and_gradient_kernel.
# None of those types' modules binds the name, so the inlined arm calls the
# object itself (snag ad-kernel-by-bar-10aff382).
module Functors
struct Scale
    a::Float64
end
(s::Scale)(x) = s.a * x
end
const SCALE = Functors.Scale(3.0)

@kernel scaled_softplus(z) = begin
    y = SCALE(z)
    value = log1p(exp(y))
    return value
end

@kernel functor_arm(s) = begin
    v = s > 0.0 ? scaled_softplus(s) : 0.0
    return v
end

@kernel functor_closure(xs, s) = begin
    total = sum(x -> scaled_softplus(x * s), xs)
    return total
end

const SOFTPLUS = prepare(stable_softplus)

@kernel doubled_softplus(z) = begin
    value = SOFTPLUS(z)
    doubled = 2.0 * value
    return doubled
end

@kernel prepared_arm(s) = begin
    v = s > 0.0 ? doubled_softplus(s) : -1.0
    return v
end

@kernel weighted_square(q::Vector{Float64}, w::Vector{Float64}) = begin
    lp = sum(w .* q .* q)
end

const WEIGHTED_SQUARE = ad_value_and_gradient_kernel(weighted_square, AutoEnzyme();
                                                     active = :q, want = :lp)

@kernel weighted_square_gradient(q::Vector{Float64}, w::Vector{Float64}) = begin
    vg = WEIGHTED_SQUARE(q, w)
    g = vg[2]
end

@kernel gradient_arm(q::Vector{Float64}, w::Vector{Float64}, flag::Bool) = begin
    out = flag ? weighted_square_gradient(q, w) : zeros(length(q))
end

# A kernel spliced into a body (`$child(x)`) lowers as the named child does: a
# straight recipe splices its recipes, a lazy arm inlines them and a
# `@traceable` method prepares a two-output child once, so nothing prepares
# it inside a differentiated kernel (snag ad-kernel-by-bar-10aff382).
@kernel two_cells(q) = begin
    a = q[1] * 2.0
    b = q[2] * q[2] + 1.0
end

ReactiveKernels.@traceable function seeded_cells(q, c1, c2)
    c = two_cells(q)
    c1 * c[1] + c2 * c[2]
end

@eval ReactiveKernels.@traceable function seeded_spliced_cells(q, c1, c2)
    c = $two_cells(q)
    c1 * c[1] + c2 * c[2]
end

@kernel seeded_named(q, c1, c2) = begin
    s = seeded_cells(q, c1, c2)
end

@kernel seeded_spliced(q, c1, c2) = begin
    s = seeded_spliced_cells(q, c1, c2)
end

@eval @kernel spliced_arm(s) = begin
    v = s > 0.0 ? $stable_softplus(s) : 0.0
    return v
end

@eval @kernel spliced_straight(q) = begin
    (a, b) = $two_cells(q)
    total = a + b
    return total
end

softplus(z) = z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))
logistic(z) = inv(1 + exp(-z))

function plate_reference(xs, s)
    total, gradient = 0.0, 0.0
    for x in xs
        if x > 0
            total += softplus(x * s); gradient += x * logistic(x * s)
        elseif x < 0
            total -= softplus(-x * s); gradient += x * logistic(-x * s)
        end
    end
    total, gradient
end

function scan_reference(xs, s)
    carry, dcarry, total, gradient = 0.0, 0.0, 0.0, 0.0
    for x in xs
        if x > 0
            carry += softplus(x * s); dcarry += x * logistic(x * s)
        end
        total += carry; gradient += dcarry
    end
    total, gradient
end

# The child's source runs in the body: no recipe calling `stable_softplus`
# keeps a source operation in the callables table that the body calls.
inlined(kernel) = (code = string(code_expr(kernel));
    !any(i -> kernel.lowered_recipes[i].op isa ReactiveKernels._KernelSourceOp &&
              occursin("stable_softplus", string(kernel.lowered_recipes[i].source)) &&
              occursin("(__callables__[$i])(", code), eachindex(kernel.callables)))

@testset "function-shaped children under lazy arms differentiate natively" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    xs = [-1.0, 0.0, 0.5, 2.0]
    saved = copy(xs)

    top = prepare(top_arm)
    @test inlined(top)
    for s in (0.7, -0.4)
        ad = prepare_ad(top, backend, s; active = :s)
        value, gradient = ad_value_and_gradient(ad, s)
        @test value ≈ (s > 0 ? softplus(s) : 0.0)
        @test gradient ≈ (s > 0 ? logistic(s) : 0.0)
    end

    for (spec, reference) in ((plate_arms, plate_reference),
                              (scan_arm, scan_reference),
                              (deferred_child, (xs, s) -> (
                                  sum(softplus.(xs .* s)),
                                  sum(xs .* logistic.(xs .* s)))))
        kernel = prepare(spec)
        @test inlined(kernel)
        ad = prepare_ad(kernel, backend, xs, 0.7; active = :s)
        for s in (0.7, 1.3, -0.2)
            expected, dexpected = reference(xs, s)
            @test kernel(xs, s) ≈ expected
            value, gradient = ad_value_and_gradient(ad, xs, s)
            @test value ≈ expected
            @test gradient ≈ dexpected
            @test xs == saved
        end
    end
end

@testset "children calling a callable object by its bare name inline under lazy arms" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    arm = prepare(functor_arm)
    ad = prepare_ad(arm, backend, 0.7; active = :s)
    for s in (0.7, -0.4)
        @test arm(s) ≈ (s > 0 ? softplus(3s) : 0.0)
        value, gradient = ad_value_and_gradient(ad, s)
        @test value ≈ (s > 0 ? softplus(3s) : 0.0)
        @test gradient ≈ (s > 0 ? 3 * logistic(3s) : 0.0)
    end
    xs = [-1.0, 0.5, 2.0]
    closure = prepare(functor_closure)
    ad = prepare_ad(closure, backend, xs, 0.7; active = :s)
    value, gradient = ad_value_and_gradient(ad, xs, 0.7)
    @test closure(xs, 0.7) ≈ sum(softplus.(3 .* xs .* 0.7))
    @test value ≈ sum(softplus.(3 .* xs .* 0.7))
    @test gradient ≈ sum(3 .* xs .* logistic.(3 .* xs .* 0.7))

    prepared = prepare(prepared_arm)
    @test prepared(0.7) ≈ 2 * softplus(0.7)
    @test prepared(-0.4) == -1.0

    q, w = [1.0, 2.0, 3.0], [0.5, 1.0, 2.0]
    gradients = prepare(gradient_arm)
    @test gradients(q, w, true) == WEIGHTED_SQUARE(q, w)[2]
    @test gradients(q, w, true) ≈ 2 .* w .* q
    @test gradients(q, w, false) == zeros(3)
end

@testset "a spliced kernel lowers as the named child does" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    q = [1.0, 2.0, 3.0]
    named, spliced = prepare(seeded_named), prepare(seeded_spliced)
    @test spliced(q, 3.0, 4.0) == named(q, 3.0, 4.0) == 26.0
    for kernel in (named, spliced)
        ad = prepare_ad(kernel, backend, q, 3.0, 4.0; active = :q)
        value, gradient = ad_value_and_gradient(ad, q, 3.0, 4.0)
        @test value == 26.0
        @test gradient ≈ [6.0, 16.0, 0.0]
    end
    arm = prepare(spliced_arm)
    ad = prepare_ad(arm, backend, 0.7; active = :s)
    for s in (0.7, -0.4)
        value, gradient = ad_value_and_gradient(ad, s)
        @test value ≈ (s > 0 ? softplus(s) : 0.0)
        @test gradient ≈ (s > 0 ? logistic(s) : 0.0)
    end
    straight = prepare(spliced_straight)
    @test straight(q) == 7.0
    # The straight call splices the child's recipes: no recipe applies it.
    @test !any(r -> r.source isa Expr && r.source.head === :call &&
                    r.source.args[1] isa ReactiveKernels.KernelSpec,
               straight.lowered_recipes)
end

@testset "inlined lazy-arm children keep their arm's laziness" begin
    guarded = prepare(guarded_cells)
    @test guarded([-1.0, 0.0], Float64[]) == [0.0, 0.0]
    @test guarded([-1.0, 2.0], [3.0]) == [0.0, 5.0]
end

cumulative_reference(xs, g) = (g * sum(cumsum(xs)), sum(cumsum(xs)))
scaled_reference(xs, g) = (sum(x * g + softplus(x * g) for x in xs),
                           sum(x * (1 + logistic(x * g)) for x in xs))

@testset "children holding a plate or scan in a lazy arm are prepared once" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    xs = [1.0, 2.0, 0.5]
    groups = [xs, [2.0], Float64[]]
    saved, saved_groups = copy(xs), deepcopy(groups)
    cases = ((scan_child_arm, xs, cumulative_reference),
             (plate_child_arm, xs, scaled_reference),
             (cell_scan_child, groups, (gs, g) -> (
                 sum(first(cumulative_reference(x, g)) for x in gs),
                 sum(last(cumulative_reference(x, g)) for x in gs))))
    for (spec, data, reference) in cases
        kernel = prepare(spec)
        # A warm call applies the prepared child without replanning it.
        kernel(data, 0.5)
        @test (@allocated kernel(data, 0.5)) < 16_384
        ad = prepare_ad(kernel, backend, data, 0.5; active = :gain)
        for g in (0.5, 1.3)
            expected, dexpected = reference(data, g)
            @test kernel(data, g) ≈ expected
            value, gradient = ad_value_and_gradient(ad, data, g)
            @test value ≈ expected
            @test gradient ≈ dexpected
        end
        value, gradient = ad_value_and_gradient(ad, data, -0.5)
        @test value == 0.0
        @test gradient == 0.0
    end
    @test xs == saved
    @test groups == saved_groups
    # Preparing the child at definition evaluates nothing: an untaken arm
    # never reads `partial[1]` of an empty scan.
    guarded = prepare(guarded_region_child)
    @test guarded(Float64[], 0) == 0.0
    @test guarded([2.0, 3.0], 1) == 2.0
    @test_throws BoundsError guarded(Float64[], 1)
end

@testset "an undeclared plate cell from a lazy-arm child is summed" begin
    groups = [[1.0, 2.0, 0.5], [2.0], Float64[]]
    kernel = prepare(undeclared_cell_scan_child)
    ad = prepare_ad(kernel, AutoEnzyme(; mode = Enzyme.Reverse), groups, 0.5;
                    active = :gain)
    for g in (0.5, 1.3)
        expected = sum(first(cumulative_reference(xs, g)) for xs in groups)
        dexpected = sum(last(cumulative_reference(xs, g)) for xs in groups)
        @test kernel(groups, g) ≈ expected
        value, gradient = ad_value_and_gradient(ad, groups, g)
        @test value ≈ expected
        @test gradient ≈ dexpected
    end
    @test ad_value_and_gradient(ad, groups, -0.5) == (0.0, 0.0)
end
end
