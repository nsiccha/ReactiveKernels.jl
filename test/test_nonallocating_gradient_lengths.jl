using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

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
end

const GL = GradientLengthsFixture
const GL_BACKEND = AutoEnzyme(mode = Enzyme.Reverse)

function gl_gradient_bytes(ad, g, args::Vararg{Any,N}) where {N}
    @allocated ad_value_and_gradient!(ad, g, args...)
end
gl_buffers(k) = map(c -> c isa Base.RefValue ? c[] : c, getfield(k, :caches))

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
# allocate nothing.
function gl_check(kernel, have, points)
    k, ad, plain = gl_prepare(kernel, have, first(points))
    buffers = gl_buffers(k)
    for args in points
        g = similar(first(args))
        @test gl_agrees(ad, plain, args)
        @test gl_agrees(ad, plain, args)
        @test gl_gradient_bytes(ad, g, args...) == 0
        @test gl_gradient_bytes(ad, g, args...) == 0
    end
    @test all(map(===, gl_buffers(k), buffers))
end

@testset "a gradient renews its buffers for new data lengths" begin
    u = [0.7, -0.3]
    x = collect(range(-1.1; step = 0.35, length = 12))
    lengths = (9, 4, 12, 0, 9, 1)
    @testset "a reduction" begin
        gl_check(GL.lengths_sum, (:u, :x), [(u, x[1:n]) for n in lengths])
    end
    @testset "a chain of broadcasts" begin
        gl_check(GL.lengths_chain, (:u, :x), [(u, x[1:n]) for n in lengths])
    end
    @testset "extremes" begin
        gl_check(GL.lengths_extremes, (:u, :x), [(u, x[1:n]) for n in lengths if n > 0])
    end
    @testset "array addition and subtraction" begin
        y = reverse(x)
        gl_check(GL.lengths_arith, (:u, :x, :y), [(u, x[1:n], y[1:n]) for n in lengths])
    end
    @testset "a plate" begin
        gl_check(GL.lengths_plate, (:u, :x), [(u, x[1:n]) for n in lengths])
    end
    # Steps whose buffers fit the new lengths: no call allocates, so none
    # renews, the second call at a length included.
    @testset "buffers that fit other lengths" begin
        k, ad, plain = gl_prepare(GL.lengths_fixed, (:u, :x), (u, x[1:9]))
        # It has a table to renew.
        @test getfield(ad, :preparation) isa ReactiveKernels._ADRenewing
        g = similar(u)
        for n in (4, 12, 0, 9)
            @test gl_agrees(ad, plain, (u, x[1:n]))
            @test gl_gradient_bytes(ad, g, u, x[1:n]) == 0
        end
    end
    # The prepared lengths take back the prepared buffers: after a renewal at
    # other lengths, the first call there allocates nothing.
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
