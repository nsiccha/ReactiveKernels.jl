using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))

# A reduction (`sum`, `prod`, `maximum`, `minimum`) of a vector broadcast that
# the non-allocating kernel materializes into a buffer it owns reads that
# buffer through a view over the broadcast's axes (`_reduced_broadcast_view`):
# the value is the native statement's, and neither the primal nor the
# gradient allocates.
module ReducedBroadcastFixture
using ReactiveKernels
using ReactiveKernels: LogExpFunctions

# A log-Jacobian over the free entries of `u` (the spelling RKPPL emits for a
# vector-constrained parameter), a sum and a product.
@kernel reduced_whole(u::Vector{Float64}, x::Vector{Float64}) = begin
    free = view(u, 3:length(u))
    jacobian = sum(-abs.(free) .- 2 .* LogExpFunctions.log1pexp.(-abs.(free)))
    a = u[1]
    b = u[2]
    spread = sum(a .* x .+ b)
    scaled = prod(1 .+ 0.1 .* tanh.(a .* x))
    total = jacobian + spread + scaled
end
@kernel reduced_extremes(u::Vector{Float64}, x::Vector{Float64}) = begin
    a = u[1]
    b = u[2]
    total = maximum(a .* x) - minimum(b .+ abs.(x))
end
# A view over a range of a name and a number, inline in the broadcast as
# RKPPL writes it, evaluates identically when the view rebuilds it; a range
# bound computed by a call (`length(u)`) does not qualify.
@kernel reduced_views(u::Vector{Float64}, x::Vector{Float64}) = begin
    n = length(u)
    named = sum(-abs.(view(u, 3:n)) .- 2 .* LogExpFunctions.log1pexp.(-abs.(view(u, 3:n))))
    called = sum(abs2.(view(u, 2:length(u))))
    total = named + called
end
# The view would evaluate `u[1]` a second time: the reduction keeps reading
# the buffer itself.
@kernel reduced_inline(u::Vector{Float64}, x::Vector{Float64}) = begin
    total = sum(u[1] .* x .+ u[2])
end
# A reduction in each arm of a lazy branch. The arm not taken stays lazy: its
# `log` of negative entries would throw.
@kernel reduced_branch(u::Vector{Float64}, x::Vector{Float64}, flag::Float64) = begin
    a = u[1]
    b = u[2]
    total = flag > 0 ? sum(log.(a .* x .+ b)) : sum(a .* x .+ b)
end
# A matrix broadcast's reduction reads its buffer, as a row sweep may join it.
@kernel reduced_matrix(u::Vector{Float64}, A::Matrix{Float64}) = begin
    a = u[1]
    b = u[2]
    total = sum(a .* A .+ b)
end
end

const RB = ReducedBroadcastFixture
const RB_BACKEND = AutoEnzyme(mode=Enzyme.Reverse)

rb_views(k) = count("_reduced_broadcast_view", string(code_expr(k)))
function rb_bytes(k, args::Vararg{Any,N}) where {N}
    k(args...)
    @allocated k(args...)
end
function rb_gradient_bytes(ad, g, args::Vararg{Any,N}) where {N}
    ad_value_and_gradient!(ad, g, args...)
    @allocated ad_value_and_gradient!(ad, g, args...)
end
# Whether the prepared program adds a sum up in a loop it joined with the statements around
# it. Such a loop adds several numbers at a time, and how many depends on the processor;
# Julia's `sum`, which the ordinary kernel calls, adds fewer than 16 numbers from left to
# right. The two values then agree to a few units in the last place, on some processors bit
# for bit and on others not (`julia -C x86-64` differs for `sum(a .* x .+ b)` at 4 and at 9
# numbers).
rb_joined(k) = occursin("_joined_run", string(code_expr(k)))
# The value of the ordinary kernel: bit for bit where no loop is joined, and within the
# limit of `test_joined_loops.jl` where one is.
rb_same(k, value, reference) = rb_joined(k) ?
    isequal(value, reference) || isapprox(value, reference; rtol = 8 * eps(typeof(reference)) * 32) :
    value === reference
function rb_agrees(k, ad, plain, ordinary, args)
    saved = deepcopy(args)
    u = first(args)
    g, refg = similar(u), similar(u)
    @test rb_same(k, k(args...), ordinary(args...))
    value, _ = ad_value_and_gradient!(ad, g, args...)
    refvalue, _ = ad_value_and_gradient!(plain, refg, args...)
    @test rb_same(k, value, refvalue)
    @test g ≈ refg
    @test args == saved
    g
end
# At each point, the non-allocating kernel prepared there and the one prepared
# at the first point: the ordinary kernel's value, a gradient that agrees with
# its gradient, inputs left as they were. The kernel prepared at the point
# allocates nothing; the first one's primal allocates nothing at any length,
# nor its gradient from the third call at a length on (`_ad_renew!`).
# Returns the kernel prepared at the first point.
#
# The gradient prepared at the first point is skipped at the others where registered Enzyme gives
# no evidence there (`fixtures/enzyme_new_lengths.jl`).
function rb_check(name, kernel, have, points; calls = "at another length", fails_on_1_10 = false)
    ordinary = prepare(kernel; have, want = :total)
    plain = prepare_ad(ordinary, RB_BACKEND, first(points)...; active = :u)
    reused = prepare_nonallocating(ordinary, first(points)...)
    reused_ad = prepare_ad(reused, RB_BACKEND, first(points)...; active = :u)
    for args in points
        k = prepare_nonallocating(ordinary, args...)
        ad = prepare_ad(k, RB_BACKEND, args...; active = :u)
        g = rb_agrees(k, ad, plain, ordinary, args)
        skipped = args !== first(points) &&
            new_lengths_skipped("$name at the sizes $(join(size.(args), ", "))", calls, 8;
                                stays = "the value without a gradient", fails_on_1_10)
        if skipped
            @test rb_same(reused, reused(args...), ordinary(args...))
        else
            rb_agrees(reused, reused_ad, plain, ordinary, args)
            rb_agrees(reused, reused_ad, plain, ordinary, args)
        end
        @test rb_bytes(k, args...) == 0
        @test rb_gradient_bytes(ad, g, args...) == 0
        @test rb_bytes(reused, args...) == 0
        skipped || @test rb_gradient_bytes(reused_ad, g, args...) == 0
        # The rule rewrites the program's text alone: every length takes it alike.
        @test rb_views(k) == rb_views(reused)
    end
    reused
end

@testset "reductions of materialized vector broadcasts" begin
    u = [0.7, -0.3, 0.4, -1.2, 2.5]
    x = collect(range(-1.1; step = 0.35, length = 9))
    @testset "sums and products" begin
        k = rb_check("reduced_whole", RB.reduced_whole, (:u, :x),
                     ((u, x), ([-0.2, 0.9, 0.1, 0.3, -0.6], x[1:4]), (u, Float64[]));
                     fails_on_1_10 = true)
        # One sum of plain entries runs in a joined loop, and so does the call
        # that the other sum repeats (`joined_loops.jl`).
        @test rb_views(k) == 2
        @test count("_joined_run!", string(code_expr(k))) == 2
    end
    @testset "extremes, and their error over no entries" begin
        k = rb_check("reduced_extremes", RB.reduced_extremes, (:u, :x), ((u, x), ([-0.4, 1.3], x[2:7])))
        @test rb_views(k) == 2
        ordinary = prepare(RB.reduced_extremes; have = (:u, :x), want = :total)
        native_error = try
            ordinary(u, Float64[])
        catch err
            err
        end
        @test native_error isa Exception
        @test_throws typeof(native_error) k(u, Float64[])
    end
    @testset "a view over named bounds, inline in the broadcast" begin
        k = rb_check("reduced_views", RB.reduced_views, (:u, :x), ((u, x), ([0.3, -0.8, 1.1], x), (u[1:2], x)))
        @test rb_views(k) == 1
    end
    @testset "a broadcast of a call keeps its reduction" begin
        k = rb_check("reduced_inline", RB.reduced_inline, (:u, :x), ((u, x), (u, x[1:4]), (u, Float64[])))
        @test rb_views(k) == 0
    end
    @testset "each arm of a lazy branch" begin
        positive = collect(range(0.5; step = 0.25, length = 6))
        k = rb_check("reduced_branch", RB.reduced_branch, (:u, :x, :flag),
                     ((u, x, -1.0), (u, positive, 1.0), (u, x[1:3], -1.0), (u, Float64[], 1.0));
                     calls = "at another length or in another branch", fails_on_1_10 = true)
        @test rb_views(k) == 2
    end
    @testset "a matrix broadcast keeps its reduction" begin
        A = reshape(collect(range(-1.0; step = 0.25, length = 12)), 3, 4)
        k = rb_check("reduced_matrix", RB.reduced_matrix, (:u, :A), (([0.7, -0.3], A), ([0.1, 0.2], A[:, 1:2])))
        @test rb_views(k) == 0
    end
end
