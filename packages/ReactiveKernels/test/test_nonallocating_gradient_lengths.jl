using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))

# A non-allocating gradient prepared at one data length and called at another
# renews its cache table when a call at new lengths allocated and the next call
# has the same lengths (`_ad_renew!`): from the third call on, nothing
# allocates. A table that already serves the new lengths is not renewed, and
# the prepared lengths take back the prepared table.
# Values and gradients stay those of the ordinary kernel however the lengths
# change, and the kernel's own caches are not touched by a gradient call.
module GradientLengthsFixture
using ReactiveKernels
using ReactiveKernels: LogExpFunctions

@kernel lengths_sum(u::Vector{Float64}, x::Vector{Float64}) = begin
    total = sum(u[1] .* x .+ u[2])
end
# An intermediate broadcast read by two later ones, and their reductions.
@kernel lengths_chain(u::Vector{Float64}, x::Vector{Float64}) = begin
    y = LogExpFunctions.log1pexp.(u[1] .* x .+ u[2])
    z = y .* x .- u[1]
    total = sum(z .* z) + sum(y)
end
# Two calls to the same buffer operation. Both results stay live, and each
# buffer can change length independently of the other.
@kernel repeated_steps(u::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    a = u[1] .* x .+ u[2]
    b = u[1] .* y .+ u[2]
    total = sum(abs2, a) - sum(abs2, b) + sum(a) - 2 * sum(b)
end
@kernel lengths_extremes(u::Vector{Float64}, x::Vector{Float64}) = begin
    total = maximum(u[1] .* x) + minimum(u[2] .+ abs.(x))
end
# Array addition and subtraction, and their reduction.
@kernel lengths_arith(u::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    s = u[1] .* x
    d = (s + y) - x
    total = sum(d .* d)
end
@kernel lengths_plate(u::Vector{Float64}, x::Vector{Float64}) = begin
    terms = plate(x) do xi
        u[1] * xi + u[2] * xi * xi
    end
    total = sum(terms)
end
weighted(u, data) = sum(u .* data.weights)
# `last(terms)` keeps `terms` in a buffer: a loop that only adds needs none.
@kernel bound_lengths(u::Vector{Float64}, data, x, scale) = begin
    terms = u[1] .* x .+ u[2]
    total::Float64 = weighted(u, data) + scale * sum(abs2.(terms)) + last(terms)
end
# Its buffered steps read only `u`, whose length does not change.
@kernel lengths_fixed(u::Vector{Float64}, x::Vector{Float64}) = begin
    v = u .* u .+ 1.0
    total = sum(log.(v)) * sum(x)
end
@kernel lengths_log(u::Vector{Float64}, x::Vector{Float64}) = begin
    total = sum(log.(u[1] .* x))
end
@kernel lengths_branch(u::Vector{Float64}, x::Vector{Float64}, flag::Float64) = begin
    total = flag > 0 ? sum(LogExpFunctions.log1pexp.(u[1] .* x .+ u[2])) :
                       sum(abs2.(u[2] .* x .- u[1]))
end
# Steps as long as the active `x` itself, one after the other and in two arms.
@kernel lengths_twice(x::Vector{Float64}, y::Vector{Float64}, flag::Bool) = begin
    w = y .* x
    v = exp.(w ./ 9)
    total::Float64 = sum(v .* w)
end
@kernel lengths_arms(x::Vector{Float64}, y::Vector{Float64}, flag::Bool) = begin
    w = if flag; y .* x; else; y .+ x; end
    total::Float64 = sum(abs2, w)
end
# Collecting the comparison into a Vector{Bool} changes which method runs.
mask_weight(flags::BitVector) = sum(flags) + 1.0
mask_weight(flags::AbstractVector{Bool}) = sum(flags) + 2.0
@kernel mask_score(w::Vector{Float64}) = begin
    flags = w .> 0.0
    factor = mask_weight(flags)
    total::Float64 = factor * sum(w)
end
end

const GL = GradientLengthsFixture
const GL_BACKEND = AutoEnzyme(mode = Enzyme.Reverse)

function gl_gradient_bytes(ad, g, args::Vararg{Any,N}) where {N}
    @allocated ad_value_and_gradient!(ad, g, args...)
end
gl_buffers(k) = map(c -> c isa Base.RefValue ? c[] : c, getfield(k, :caches))

@testset "a gradient keeps the comparison mask's type and owns its bits" begin
    RK = ReactiveKernels
    w = [0.25, 1.5, -0.75]
    longer = [w; -w; 1.0]
    k = prepare_nonallocating(GL.mask_score, w; want = :total)
    ad = prepare_ad(k, GL_BACKEND, w; active = :w)
    primal = only(filter(x -> x isa BitVector, gl_buffers(k)))
    slot = only(s for s in RK._ad_cache_table(ad.external_values...)
                if s isa Base.RefValue && s[] isa AbstractVector{Bool})
    original = slot[]
    @test original isa BitVector
    @test !RK._shares_storage(original, primal)
    function check_mask(x)
        saved = copy(x)
        factor = count(>(0.0), x) + 1.0
        g = fill(NaN, length(x))
        value, dest = ad_value_and_gradient!(ad, g, x)
        @test value == factor * sum(x)
        @test dest === g
        @test g == fill(factor, length(x))
        @test x == saved
        @test primal == (w .> 0.0)
    end
    check_mask(w)
    if NEW_ARRAY_REFUSED
        check_new_array_refusal(() -> ad_value_and_gradient!(ad, similar(longer), longer),
                                size(w), size(longer))
    elseif !new_lengths_skipped("a comparison mask", "at another length", 3;
                                stays = "the prepared length alone")
        check_mask(longer)  # fresh result
        check_mask(-longer) # renewal
        @test slot[] isa BitVector && slot[] == (-longer .> 0.0)
        @test gl_gradient_bytes(ad, similar(longer), longer) == 0
        check_mask(longer)
    end
    check_mask(w)
    @test slot[] === original
    check_mask(-w)
    @test gl_gradient_bytes(ad, similar(w), w) == 0

    # A nested cell copies its own slots, including multidimensional masks.
    bits = reshape(w .> 0.0, 1, :)
    owned = RK._ad_na_owned_slot(Ref(bits))[]
    @test owned isa BitMatrix
    @test owned == bits
    @test !RK._shares_storage(owned, bits)
end

function gl_prepare(kernel, have, exemplar)
    ordinary = prepare(kernel; have, want = :total)
    k = prepare_nonallocating(ordinary, exemplar...)
    ad = prepare_ad(k, GL_BACKEND, exemplar...; active = :u)
    plain = prepare_ad(ordinary, GL_BACKEND, exemplar...; active = :u)
    k, ad, plain
end
function gl_agrees(ad, plain, args)
    u = first(args)
    g, refg = similar(u), similar(u)
    saved = deepcopy(args)
    value, _ = ad_value_and_gradient!(ad, g, args...)
    refvalue, _ = ad_value_and_gradient!(plain, refg, args...)
    isapprox(value, refvalue; rtol = 1e-14) && isapprox(g, refg; rtol = 1e-12) &&
        args == saved
end
# The gradient prepared at the first point, called four times at each later
# point: every call agrees with the ordinary kernel, and the third and fourth
# allocate nothing. Where such calls are skipped, only the first point is checked.
function gl_check(name, kernel, have, points; fails_on_1_10 = false)
    k, ad, plain = gl_prepare(kernel, have, first(points))
    buffers = gl_buffers(k)
    skipped = new_lengths_skipped(name, "at another length", 4 * (length(points) - 1);
                                  stays = "the prepared length alone", fails_on_1_10)
    for args in (skipped ? points[1:1] : points)
        g = similar(first(args))
        @test gl_agrees(ad, plain, args)
        @test gl_agrees(ad, plain, args)
        @test gl_gradient_bytes(ad, g, args...) == 0
        @test gl_gradient_bytes(ad, g, args...) == 0
    end
    @test all(map(===, gl_buffers(k), buffers))
end

@testset "rebound gradients share the rewritten body and own their buffers" begin
    RK = ReactiveKernels
    u = [0.7, -0.3]
    bindings = ((data = (weights = [2.0, -0.5],), x = [0.1, 0.7], scale = 1.5),
                (data = (weights = [-1.0, 3.0],), x = [-0.2, 0.1, 0.3], scale = -0.4))
    saved = deepcopy(bindings)
    pairs = map(bindings) do bound
        k = prepare(GL.bound_lengths; have = (:u, :data, :x, :scale), want = :total,
            bound, exemplars = (u,), _nonallocating = RK._NonallocatingSelection(Returns(true)))
        k, prepare_ad(k, GL_BACKEND, u; active = :u)
    end
    k1, k2 = RK._ad_na_ordered.(first.(pairs))
    @test k1.ast === k2.ast
    program = only(values(RK._ad_na_programs(k1.ast).entries))
    @test only(values(program.externalized.bodies)) !== nothing
    @test any(c -> c isa Base.RefValue, k1.caches)
    @test all(a !== b for (a, b) in zip(k1.caches, k2.caches) if a isa Base.RefValue)
    for i in (1, 2, 1)
        k, ad = pairs[i]
        (; data, x, scale) = bindings[i]
        point = u .+ i
        y = point[1] .* x .+ point[2]
        expected = sum(point .* data.weights) + scale * sum(abs2, y) + last(y)
        @test k(point) ≈ expected
        buffers = gl_buffers(k)
        g = similar(point)
        value, returned = ad_value_and_gradient!(ad, g, point)
        @test value ≈ expected
        @test returned === g
        @test g ≈ data.weights .+ 2scale .* [sum(y .* x), sum(y)] .+ [last(x), 1.0]
        @test all(map(===, gl_buffers(k), buffers))
    end
    @test bindings == saved
end

@testset "a gradient renews its buffers for new data lengths" begin
    u = [0.7, -0.3]
    x = collect(range(-1.1; step = 0.35, length = 12))
    lengths = (9, 4, 12, 0, 9, 1)
    @testset "a reduction" begin
        gl_check("a reduction", GL.lengths_sum, (:u, :x), [(u, x[1:n]) for n in lengths])
    end
    @testset "a chain of broadcasts" begin
        gl_check("a chain of broadcasts", GL.lengths_chain, (:u, :x), [(u, x[1:n]) for n in lengths];
                 fails_on_1_10 = true)
    end
    @testset "repeated steps with independent buffers" begin
        y = reverse(x)
        sizes = ((9, 9), (0, 9), (12, 4), (4, 12), (4, 0), (9, 9))
        gl_check("repeated steps with independent buffers", GL.repeated_steps, (:u, :x, :y), [(u, x[1:n], y[1:m]) for (n, m) in sizes])
    end
    @testset "extremes" begin
        gl_check("extremes", GL.lengths_extremes, (:u, :x), [(u, x[1:n]) for n in lengths if n > 0])
    end
    @testset "array addition and subtraction" begin
        y = reverse(x)
        gl_check("array addition and subtraction", GL.lengths_arith, (:u, :x, :y), [(u, x[1:n], y[1:n]) for n in lengths];
                 fails_on_1_10 = true)
    end
    @testset "a plate" begin
        gl_check("a plate", GL.lengths_plate, (:u, :x), [(u, x[1:n]) for n in lengths])
    end
    # Steps whose buffers fit the new lengths: no call allocates, so none
    # renews, the second call at a length included.
    @testset "buffers that fit other lengths" begin
        skipped = new_lengths_skipped("buffers that fit other lengths", "at another length", 6;
                                      stays = "the prepared length alone", fails_on_1_10 = false)
        k, ad, plain = gl_prepare(GL.lengths_fixed, (:u, :x), (u, x[1:9]))
        # It has a table to renew.
        @test getfield(ad, :preparation) isa ReactiveKernels._ADRenewing
        g = similar(u)
        for n in (skipped ? (9,) : (4, 12, 0, 9))
            @test gl_agrees(ad, plain, (u, x[1:n]))
            @test gl_gradient_bytes(ad, g, u, x[1:n]) == 0
        end
    end
    # The prepared lengths take back the prepared buffers: after a renewal at
    # other lengths, the first call there allocates nothing.
    new_lengths_skipped("back at the prepared lengths", "at another length", 5) ||
    @testset "back at the prepared lengths" begin
        k, ad, plain = gl_prepare(GL.lengths_chain, (:u, :x), (u, x[1:9]))
        g = similar(u)
        for n in (4, 4, 4)
            @test gl_agrees(ad, plain, (u, x[1:n]))
        end
        @test gl_gradient_bytes(ad, g, u, x[1:9]) == 0
        @test gl_agrees(ad, plain, (u, x[1:9]))
    end
    # Lengths that change on every call renew nothing: each call allocates
    # what an unrenewed table does, the first time and every later time.
    new_lengths_skipped("lengths changing on every call", "at another length", 7) ||
    @testset "lengths changing on every call" begin
        k, ad, plain = gl_prepare(GL.lengths_chain, (:u, :x), (u, x[1:9]))
        g = similar(u)
        for n in (4, 12, 4, 12)
            @test gl_agrees(ad, plain, (u, x[1:n]))
        end
        bytes = [gl_gradient_bytes(ad, g, u, x[1:n]) for n in (4, 12, 4, 12, 4, 12)]
        @test all(>(0), bytes)
        @test bytes[3:end] == [bytes[1], bytes[2], bytes[1], bytes[2]]
        @test gl_gradient_bytes(ad, g, u, x[1:9]) == 0
    end
    # A renewal runs the steps the renewing call reaches: the branch that call
    # takes renews its buffers, and the other branch's steps keep theirs, as a
    # preparation keeps the buffers of the steps its exemplar call reaches.
    # Values and gradients agree whichever branch a call takes.
    new_lengths_skipped("an inactive branch", "at another length and in another branch", 15) ||
    @testset "an inactive branch" begin
        k, ad, plain = gl_prepare(GL.lengths_branch, (:u, :x, :flag), (u, x[1:9], 1.0))
        g = similar(u)
        for (n, flag) in ((4, -1.0), (4, -1.0), (4, 1.0), (4, 1.0), (12, 1.0),
                          (12, 1.0), (12, -1.0), (0, -1.0), (0, -1.0), (9, 1.0))
            @test gl_agrees(ad, plain, (u, x[1:n], flag))
        end
        @test gl_agrees(ad, plain, (u, x[1:9], 1.0))
        @test gl_gradient_bytes(ad, g, u, x[1:9], 1.0) == 0
        @test gl_agrees(ad, plain, (u, x[1:4], -1.0))
        @test gl_agrees(ad, plain, (u, x[1:4], -1.0))
        @test gl_gradient_bytes(ad, g, u, x[1:4], -1.0) == 0
    end
    # A program that throws at the new inputs renews nothing: each call
    # raises the program's error, and the gradient goes on at valid inputs.
    new_lengths_skipped("a program that throws at the new inputs", "at another length", 12) ||
    @testset "a program that throws at the new inputs" begin
        positive = collect(range(0.2; step = 0.3, length = 12))
        k, ad, plain = gl_prepare(GL.lengths_log, (:u, :x), (u, positive[1:9]))
        g = similar(u)
        negative = [0.5, -1.0, 0.25, 2.0]
        @test_throws DomainError ad_value_and_gradient!(ad, g, u, negative)
        @test_throws DomainError ad_value_and_gradient!(ad, g, u, negative)
        @test_throws DomainError ad_value_and_gradient!(ad, g, u, negative)
        # A call at these lengths that allocated, then one whose renewal
        # throws: the gradient call raises the program's error.
        @test gl_agrees(ad, plain, (u, positive[1:4]))
        @test_throws DomainError ad_value_and_gradient!(ad, g, u, negative)
        for n in (4, 4, 4, 9, 9, 9)
            @test gl_agrees(ad, plain, (u, positive[1:n]))
        end
        @test gl_gradient_bytes(ad, g, u, positive[1:9]) == 0
    end
end

# Steps that make a new array (`fixtures/enzyme_new_lengths.jl`). The values and slopes here are worked out by
# hand and checked at every call: another gradient by Enzyme could be wrong in the same way.
function gl_twice_by_hand(x, y, flag)
    w = y .* x
    sum(exp.(w ./ 9) .* w), y .* exp.(w ./ 9) .* (1 .+ w ./ 9)
end
gl_arms_by_hand(x, y, flag) = flag ? (sum(abs2, y .* x), 2 .* y .* y .* x) : (sum(abs2, y .+ x), 2 .* (x .+ y))
@testset "steps as long as the active input: $name" for (name, kernel, by_hand, calls) in (
        ("two steps, longer and back", GL.lengths_twice, gl_twice_by_hand, ((3, true), (5, true), (3, true))),
        ("two steps, shorter and back", GL.lengths_twice, gl_twice_by_hand, ((5, true), (3, true), (5, true))),
        ("an arm, longer and back", GL.lengths_arms, gl_arms_by_hand, ((3, true), (5, true), (3, true))),
        ("an arm, shorter and back", GL.lengths_arms, gl_arms_by_hand, ((5, true), (3, true), (5, true))),
        ("the other arm at the same length", GL.lengths_arms, gl_arms_by_hand, ((3, true), (3, false), (3, true))),
        ("the other arm at another length", GL.lengths_arms, gl_arms_by_hand, ((3, false), (5, true), (3, false))))
    at(n, flag) = [0.5 + i / n for i in 1:n], [0.25 + sin(i) / 9 for i in 1:n], flag
    start = at(first(calls)...)
    kind = startswith(name, "the other arm") ? "in another branch" : "at another length"
    new_lengths_skipped(name, kind, 2 * length(calls)) && continue
    ad = prepare_ad(prepare_nonallocating(prepare(kernel; want = :total), start...), GL_BACKEND, start...; active = :x)
    for call in calls
        x, y, flag = at(call...)
        expected, slope = by_hand(x, y, flag)
        g = fill(NaN, length(x))
        value, = ad_value_and_gradient!(ad, g, x, y, flag)
        @test value ≈ expected
        @test g ≈ slope
    end
end
