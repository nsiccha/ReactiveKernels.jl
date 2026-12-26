module DerivativeKernelTests
# The derivative kernels as one family (`src/ad_derivative_kernels.jl`): the
# value of a sub-kernel with its gradient in several inputs, its derivative
# along a direction, its Jacobian, and its transposed Jacobian applied to a
# cotangent, each called in a kernel body, in a loop, under a branch and under
# a batch, and as a callee of the structured method form. The values are exact,
# worked by hand: the inputs are small integers and halves.
# `test_value_and_gradient.jl` holds the gradient in one input. The JAX checks
# run in one Python process, and only when `RK_JAX_PYTHON` names a Python with
# jax.
using ReactiveKernels, ReactiveKernelsCpp, DifferentiationInterface, Enzyme, LinearAlgebra, Test
import ReactiveKernelsJS
using ReactiveKernels.Procedures: Procedure, Call, Repeat, External, Mapped, interpret, output_types
using ReactiveKernelsJAX.ProceduresJAX: jax_function, jax_prelude
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")
include("cpp_test_helpers.jl")

# The energy of a spring of stiffness `s` between the points `a` and `b`.
@kernel spring(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy = s * sum(abs2, a .- b) / 2
end
const SPRING = ad_value_and_gradient_kernel(spring, AutoEnzyme(); active = (:a, :b, :s), want = :energy)
@kernel spring_pair(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy, slope = SPRING(a, b, s)
    da = slope.a
    db = slope.b
    ds = slope.s
end
# In a loop: both ends move towards each other, each along its own slope.
@kernel spring_relaxed(a0::Vector{Float64}, b0::Vector{Float64}, s::Float64, rate::Float64, steps::Int64) = begin
    ends = begin
        a = copy(a0)
        b = copy(b0)
        for step in 1:steps
            energy, slope = SPRING(a, b, s)
            a = a .- rate .* slope.a
            b = b .- rate .* slope.b
        end
        a .- b
    end
end
# Under a branch.
@kernel spring_arm(a::Vector{Float64}, b::Vector{Float64}, s::Float64, on::Bool) = begin
    da = on ? SPRING(a, b, s)[2].a : zeros(length(a))
end

# Active inputs in a tuple: vectors of different lengths.
const Parts = Tuple{Vector{Float64},Vector{Float64}}
@kernel pooled(parts::Parts, w::Float64) = begin
    total = w * (sum(abs2, parts[1]) + sum(parts[2]))
end
const POOLED = ad_value_and_gradient_kernel(pooled, AutoEnzyme(); active = (:parts, :w), want = :total)
@kernel pooled_slope(u::Vector{Float64}, v::Vector{Float64}, w::Float64) = begin
    total, slope = POOLED((u, v), w)
    du = slope.parts[1]
    dv = slope.parts[2]
    dw = slope.w
end

# A recurrence with a carried array: each entry adds a share of those before it.
@kernel cascade(x::Vector{Float64}, L::Matrix{Float64}) = begin
    energy = begin
        y = zero(x)
        for j in eachindex(x)
            y[j] = x[j] + dot(L[j, :], y)
        end
        sum(abs2, y) / 2
    end
end
const CASCADE = ad_value_and_gradient_kernel(cascade, AutoEnzyme(); active = (:x, :L), want = :energy)
@kernel cascade_slope(x::Vector{Float64}, L::Matrix{Float64}) = begin
    energy, slope = CASCADE(x, L)
    dx = slope.x
    dL = slope.L
end

# Authored derivatives inside the differentiated kernel. The logistic
# function's slope comes from its value, so it is zero at an infinite argument.
@kernel logistic_and_slope(x::Float64) = begin
    y::Float64 = 1 / (1 + exp(-x))
    dy_dx::Float64 = y * (1 - y)
    return y, dy_dx
end
const logistic = scalar_derivative_rule(logistic_and_slope; primal = :y, partials = (x = :dy_dx,), name = :logistic)
@kernel weighted(x::Vector{Float64}, w::Vector{Float64}) = begin
    total = dot(w, logistic.(x))
end
const WEIGHTED = ad_value_and_gradient_kernel(weighted, AutoEnzyme(); active = :x, want = :total)
@kernel weighted_slope(x::Vector{Float64}, w::Vector{Float64}) = begin
    total, dx = WEIGHTED(x, w)
end
@kernel gaussian_and_slope(x::Vector{Float64}, precision::Matrix{Float64}, density_bar::Float64) = begin
    pull::Vector{Float64} = precision * x
    density::Float64 = -dot(x, pull) / 2
    x_bar::Vector{Float64} = -density_bar .* pull
    return density, x_bar
end
const gaussian = derivative_rule(gaussian_and_slope; primal = :density, covector = :density_bar,
                                 cotangents = (x = :x_bar, precision = nothing), name = :gaussian)
@kernel shifted(z::Vector{Float64}, m::Vector{Float64}, precision::Matrix{Float64}) = begin
    density = gaussian(z .- m, precision)
end
const SHIFTED = ad_value_and_gradient_kernel(shifted, AutoEnzyme(); active = (:z, :m), want = :density)
@kernel shifted_slope(z::Vector{Float64}, m::Vector{Float64}, precision::Matrix{Float64}) = begin
    density, slope = SHIFTED(z, m, precision)
    dz = slope.z
    dm = slope.m
end

# A function that brings its own slope: the builder takes its value and its
# value with its slope, and the graph says how the covector meets the slope.
function with_slope(value_op, value_and_slope_op)
    @kernel graph(x::Vector{Float64}, value_bar::Float64) = begin
        @recipe (cost=4) value::Float64 = value_op(x)
        @recipe (cost=5) (value, slope::Vector{Float64}) = value_and_slope_op(x)
        @recipe (cost=1) x_bar::Vector{Float64} = value_bar .* slope
        return value, x_bar
    end
    derivative_rule(graph; primal = :value, covector = :value_bar, cotangents = (x = :x_bar,), name = :with_slope)
end
half_square(a) = sum(abs2, a) / 2
half_square_and_slope(a) = (sum(abs2, a) / 2, 1.0 .* a)
const potential_value = with_slope(half_square, half_square_and_slope)
# Its calls, counted: natively a gradient asks for the value with the slope
# once, and never differentiates either function.
const CALLS = zeros(Int, 2)
counted_value(a) = (CALLS[1] += 1; half_square(a))
counted_value_and_slope(a) = (CALLS[2] += 1; half_square_and_slope(a))
const counted_potential = with_slope(counted_value, counted_value_and_slope)
@kernel tied(a::Vector{Float64}, b::Vector{Float64}, s::Float64, potential) = begin
    energy = s * sum(abs2, a .- b) / 2 + potential(a)
end
const TIED = ad_value_and_gradient_kernel(tied, AutoEnzyme(); active = (:a, :b), want = :energy)
@kernel tied_here(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy = s * sum(abs2, a .- b) / 2 + potential_value(a)
end
const TIED_HERE = ad_value_and_gradient_kernel(tied_here, AutoEnzyme(); active = (:a, :b), want = :energy)
@kernel tied_slope(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy, slope = TIED_HERE(a, b, s)
    da = slope.a
    db = slope.b
end
# The same for an array result, which brings its pullback.
@kernel widths_and_pullback(b::Vector{Float64}, width_bar::Vector{Float64}) = begin
    width::Vector{Float64} = 1.0 .+ b .^ 2
    b_bar::Vector{Float64} = 2.0 .* b .* width_bar
    return width, b_bar
end
const widths = derivative_rule(widths_and_pullback; primal = :width, covector = :width_bar,
                               cotangents = (b = :b_bar,), name = :widths)
@kernel scaled(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy = s * sum(abs2, (a .- b) ./ widths(b)) / 2
end
const SCALED = ad_value_and_gradient_kernel(scaled, AutoEnzyme(); active = (:a, :b), want = :energy)
@kernel scaled_slope(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy, slope = SCALED(a, b, s)
    da = slope.a
    db = slope.b
end
# A rule whose graph has ordered statements: the deviation is shifted at some
# rows before anything reads it, so its block returns the finished array.
@kernel shifted_rows_and_slopes(x::Vector{Float64}, shift::Vector{Float64}, mean::Vector{Float64},
                                precision::Matrix{Float64}, rows::Vector{Int64}, density_bar::Float64) = begin
    deviation::Vector{Float64} = begin
        d = x .- mean
        d[rows] -= shift
        d
    end
    pull::Vector{Float64} = precision * deviation
    density::Float64 = -dot(deviation, pull) / 2
    x_bar::Vector{Float64} = -density_bar .* pull
    shift_bar::Vector{Float64} = density_bar .* pull[rows]
    return density, x_bar, shift_bar
end
const shifted_rows = derivative_rule(shifted_rows_and_slopes; primal = :density, covector = :density_bar,
    cotangents = (x = :x_bar, shift = :shift_bar, mean = nothing, precision = nothing, rows = nothing),
    name = :shifted_rows)
@kernel shifted_at_rows(x::Vector{Float64}, shift::Vector{Float64}, mean::Vector{Float64},
                        precision::Matrix{Float64}, rows::Vector{Int64}) = begin
    density = shifted_rows(x, shift, mean, precision, rows)
end
const SHIFTED_ROWS = ad_value_and_gradient_kernel(shifted_at_rows, AutoEnzyme(); active = (:x, :shift), want = :density)
@kernel shifted_rows_slope(x::Vector{Float64}, shift::Vector{Float64}, mean::Vector{Float64},
                           precision::Matrix{Float64}, rows::Vector{Int64}) = begin
    density, slope = SHIFTED_ROWS(x, shift, mean, precision, rows)
    dx = slope.x
    dshift = slope.shift
end
# A scalar rule whose primal is a call of another kernel. One of the two has a
# bound value, which no source translation takes (`jax_source` and `cpp_source`
# refuse a bound value in any kernel).
@kernel squashed(logit::Float64, rate::Float64) = begin
    control::Float64 = 1 / (1 + exp(-rate * logit))
end
@kernel unit_squashed(logit::Float64) = begin
    control::Float64 = 1 / (1 + exp(-logit))
end
function control_rule(squash)
    @kernel control_and_slope(logit::Float64) = begin
        control::Float64 = squash(logit)
        slope::Float64 = control * (1 - control)
        return control, slope
    end
    scalar_derivative_rule(control_and_slope; primal = :control, partials = (logit = :slope,), name = :control)
end
const bound_control = control_rule(prepare(squashed; bound = (; rate = 1.0), want = :control))
const control = control_rule(prepare(unit_squashed; want = :control))
@kernel bound_steered(x::Vector{Float64}, w::Vector{Float64}) = begin
    total = dot(w, bound_control.(x))
end
@kernel steered(x::Vector{Float64}, w::Vector{Float64}) = begin
    total = dot(w, control.(x))
end
const BOUND_STEERED = ad_value_and_gradient_kernel(bound_steered, AutoEnzyme(); active = :x, want = :total)
const STEERED = ad_value_and_gradient_kernel(steered, AutoEnzyme(); active = :x, want = :total)
@kernel bound_steered_slope(x::Vector{Float64}, w::Vector{Float64}) = begin
    total, dx = BOUND_STEERED(x, w)
end
@kernel steered_slope(x::Vector{Float64}, w::Vector{Float64}) = begin
    total, dx = STEERED(x, w)
end

# Three polynomials of a point and a weight.
@kernel moments(x::Vector{Float64}, weight::Float64) = begin
    result = [weight * (x[1] + x[2]), weight * x[1] * x[2], x[1]^2]
    first_moment = weight * (x[1] + x[2])
end
const MOMENTS_JACOBIAN = ad_value_and_jacobian_kernel(moments, AutoEnzyme(); active = :x, want = :result)
const MOMENTS_TANGENT = ad_value_and_pushforward_kernel(moments, AutoEnzyme(); active = (:x, :weight), want = :result)
const MOMENTS_ALONG_X = ad_value_and_pushforward_kernel(moments, AutoEnzyme(); active = :x, want = :result)
const MOMENTS_PULLBACK = ad_value_and_pullback_kernel(moments, AutoEnzyme(); active = (:x, :weight), want = :result)
const MOMENTS_PULLED_TO_X = ad_value_and_pullback_kernel(moments, AutoEnzyme(); active = :x, want = :result)
@kernel moments_forward(x::Vector{Float64}, weight::Float64, dx::Vector{Float64}, dweight::Float64) = begin
    value, jacobian = MOMENTS_JACOBIAN(x, weight)
    same, tangent = MOMENTS_TANGENT(x, weight, (; x = dx, weight = dweight))
    alone, along = MOMENTS_ALONG_X(x, weight, dx)
end
@kernel moments_reverse(x::Vector{Float64}, weight::Float64, bar::Vector{Float64}) = begin
    value, pulled = MOMENTS_PULLBACK(x, weight, bar)
    x_bar = pulled.x
    weight_bar = pulled.weight
    again, bare = MOMENTS_PULLED_TO_X(x, weight, bar)
end
# In a loop and under a branch: the tangent along each unit direction that is
# not masked, summed.
@kernel moments_swept(x::Vector{Float64}, weight::Float64, mask::Vector{Bool}) = begin
    total = begin
        s = zeros(3)
        for k in eachindex(x)
            if mask[k]
                e = zeros(length(x))
                e[k] = 1.0
                value, tangent = MOMENTS_ALONG_X(x, weight, e)
                s = s .+ tangent
            end
        end
        s
    end
end
# The first two moments from a kernel that is given, whose results are read by
# name. The derivative goes through it.
@kernel sum_and_product(x) = begin
    total = x[1] + x[2]
    product = x[1] * x[2]
end
@kernel moments_with(x, weight, parts) = begin
    p = parts(x)
    result = [weight * p.total, weight * p.product, x[1]^2]
end
const MOMENTS_WITH = ad_value_and_pushforward_kernel(moments_with, AutoEnzyme(); active = (:x, :weight), want = :result)
@kernel moments_along(x, weight, dx, dweight, parts) = begin
    value, tangent = MOMENTS_WITH(x, weight, parts, (; x = dx, weight = dweight))
end
const PARTS = prepare(sum_and_product; want = (; total = :total, product = :product))
# The kernel filled in where a definition is built at run time; and that call for
# each row, in one arm of a branch.
const MOMENTS_FILLED = KernelSpec(:(filled(x::Vector{Float64}, weight::Float64, dx::Vector{Float64}, dweight::Float64) = begin
        value, tangent = MOMENTS_WITH(x, weight, parts, (; x = dx, weight = dweight))
    end); mod = @__MODULE__, bindings = (; parts = PARTS))
const MOMENTS_ROW = KernelSpec(:(row_of(x, weight, dx, dweight) = begin
        value, tangent = MOMENTS_WITH(x, weight, parts, (; x = dx, weight = dweight))
        both = sum(value) + 2 * sum(tangent)
    end); mod = @__MODULE__, bindings = (; parts = PARTS))
const MOMENTS_ROWS = KernelSpec(:(rows(X::Matrix{Float64}, weight::Float64, dx::Vector{Float64}, dweight::Float64, on::Bool) = begin
        out = on ? [row_of(X[i, :], weight, dx, dweight) for i in 1:size(X, 1)] : zeros(size(X, 1))
    end); mod = @__MODULE__, bindings = (; row_of = MOMENTS_ROW))
# A matrix result: one row of the Jacobian per entry, in `vec` order.
@kernel tiles(x::Vector{Float64}) = begin
    tile = reshape([x[1], x[2], x[1] * x[2], x[1]^2, x[2], 3.0 * x[1]], 2, 3)
end
const TILES = ad_value_and_jacobian_kernel(tiles, AutoEnzyme(); active = :x, want = :tile)
@kernel tiles_jacobian(x::Vector{Float64}) = begin
    tile, jacobian = TILES(x)
end

# Every entry of `out` reads all of `v`, which can be empty.
@kernel pooled_vector(v::Vector{Float64}, c::Vector{Float64}) = begin
    out = c .* (1.0 + sum(v))
end
# A WANT the active input `q` does not reach.
@kernel unreached(q::Vector{Float64}, weight::Float64) = begin
    twice = [2.0 * weight, weight]
end

const a, b, s = [1.0, 2.0], [3.0, 5.0], 2.0
const x, weight = [3.0, 2.0], 0.5
const L = [0.0 0.0; 0.5 0.0]
const PRECISION = [2.0 0.0; 0.0 4.0]
const ROWS_PRECISION = [2.0 0.0 0.0; 0.0 4.0 0.0; 0.0 0.0 1.0]
const JACOBIAN = [0.5 0.5; 1.0 1.5; 6.0 0.0]
const TILE = [3.0 6.0 2.0; 2.0 9.0 9.0]
const TILE_JACOBIAN = [1.0 0.0; 0.0 1.0; 2.0 3.0; 6.0 0.0; 0.0 1.0; 3.0 0.0]

# The kernel's values, prepared and computed without a type-stability warning.
function values_of(kernel, want, args...)
    f = @test_logs min_level = Base.CoreLogging.Warn prepare(kernel; want, type_stability = :error)
    @test_logs min_level = Base.CoreLogging.Warn f(args...)
end

@testset "a gradient in several inputs" begin
    @test @inferred(SPRING(a, b, s)) == (13.0, (a = [-4.0, -6.0], b = [4.0, 6.0], s = 6.5))
    @test (a, b) == ([1.0, 2.0], [3.0, 5.0])
    # The record's fields follow `active`, and one name in a tuple is a record.
    swapped = ad_value_and_gradient_kernel(spring, AutoEnzyme(); active = (:s, :a), want = :energy)
    @test @inferred(swapped(a, b, s)) == (13.0, (s = 6.5, a = [-4.0, -6.0]))
    single = ad_value_and_gradient_kernel(spring, AutoEnzyme(); active = (:a,), want = :energy)
    @test single(a, b, s) == (13.0, (a = [-4.0, -6.0],))
    bare = ad_value_and_gradient_kernel(spring, AutoEnzyme(); active = :a, want = :energy)
    @test bare(a, b, s) == (13.0, [-4.0, -6.0])
    # One array as two active inputs: each has its own partial derivative, in
    # an array of its own.
    skewed = ad_value_and_gradient_kernel(pooled, AutoEnzyme(); active = :parts, want = :total)
    value, parts = skewed((a, a), s)
    @test value == 16.0
    @test parts == ([4.0, 8.0], [2.0, 2.0])
    @test parts[1] !== parts[2]
    # Views of one matrix, which overlap: the slopes are arrays of the views' sizes.
    column = [1.0 3.0; 2.0 5.0]
    value, slope = SPRING(view(column, :, 1), view(column, :, 2), s)
    @test value == 13.0
    @test slope == (a = [-4.0, -6.0], b = [4.0, 6.0], s = 6.5)
    @test slope.a isa Vector{Float64}
    @test @inferred(POOLED(([1.0, 2.0], [3.0, 4.0, 5.0]), 2.0)) ==
          (34.0, (parts = ([4.0, 8.0], [2.0, 2.0, 2.0]), w = 17.0))
    @test CASCADE([1.0, 2.0], L) == (3.625, (x = [2.25, 2.5], L = [0.0 0.0; 2.5 0.0]))

    @test values_of(spring_pair, (:energy, :da, :db, :ds), a, b, s) == (13.0, [-4.0, -6.0], [4.0, 6.0], 6.5)
    # a - b is multiplied by 1 - 2 rate s = 0.5 in every step.
    @test values_of(spring_relaxed, :ends, a, b, s, 0.125, 3) == [-0.25, -0.375]
    @test values_of(spring_arm, :da, a, b, s, true) == [-4.0, -6.0]
    @test values_of(spring_arm, :da, a, b, s, false) == [0.0, 0.0]
    @test values_of(pooled_slope, (:total, :du, :dv, :dw), [1.0, 2.0], [3.0, 4.0, 5.0], 2.0) ==
          (34.0, [4.0, 8.0], [2.0, 2.0, 2.0], 17.0)
end

@testset "a cotangent of a view" begin
    # Enzyme pairs a value with a cotangent of its type, and only the value's own parent gives one.
    @kernel leading(x::Vector{Float64}) = begin
        doubled = 2 .* x
        y = view(doubled, 1:2)
    end
    pulled = ad_value_and_pullback_kernel(leading, AutoEnzyme(); active = :x, want = :y)
    @test_throws "make the value an array of its own" pulled([1.0, 2.0, 3.0], [1.0, 1.0])
    @kernel copied(x::Vector{Float64}) = begin
        doubled = 2 .* x
        y = copy(view(doubled, 1:2))
    end
    pulled = ad_value_and_pullback_kernel(copied, AutoEnzyme(); active = :x, want = :y)
    @test pulled([1.0, 2.0, 3.0], [1.0, 10.0]) == ([2.0, 4.0], [2.0, 20.0, 0.0])
end

@testset "authored derivatives inside the differentiated kernel" begin
    @test values_of(weighted_slope, (:total, :dx), [0.0, -Inf, Inf], [4.0, 1.0, 1.0]) == (3.0, [1.0, 0.0, 0.0])
    @test values_of(shifted_slope, (:density, :dz, :dm), [1.0, 1.0], [0.0, 2.0], PRECISION) ==
          (-3.0, [-2.0, 4.0], [2.0, -4.0])
    # A function that brings its own slope, as a value the kernel reads and as
    # one a call passes in.
    @test values_of(tied_slope, (:energy, :da, :db), a, b, s) == (15.5, [-3.0, -4.0], [4.0, 6.0])
    fill!(CALLS, 0)
    @test TIED(a, b, s, counted_potential) == (15.5, (a = [-3.0, -4.0], b = [4.0, 6.0]))
    @test CALLS == [0, 1]
    @test values_of(scaled_slope, (:energy, :da, :db), [3.0, 2.0], [1.0, 0.0], s) == (5.0, [1.0, 4.0], [-3.0, -4.0])
    # Ordered statements in the rule's graph.
    @test values_of(shifted_rows_slope, (:density, :dx, :dshift), [1.0, 1.0, 3.0], [1.0, 0.5],
                    [0.0, 2.0, 1.0], ROWS_PRECISION, [3, 1]) == (-2.75, [-1.0, 4.0, -1.0], [1.0, 1.0])
    # Calling a kernel compiles that rule's cuts; the others stay plain bits.
    @test all(isbits, (logistic, gaussian, widths, shifted_rows))
    for kernel in (steered_slope, bound_steered_slope)
        @test values_of(kernel, (:total, :dx), [0.0, -Inf, Inf], [4.0, 1.0, 1.0]) == (3.0, [1.0, 0.0, 0.0])
    end
end

@testset "a pushforward and a Jacobian" begin
    along = (; x = [1.0, -1.0], weight = 2.0)
    @test @inferred(MOMENTS_JACOBIAN(x, weight)) == ([2.5, 3.0, 9.0], JACOBIAN)
    @test @inferred(MOMENTS_TANGENT(x, weight, along)) == ([2.5, 3.0, 9.0], [10.0, 11.5, 6.0])
    # A direction names its inputs, so their order is free, and takes their types.
    @test MOMENTS_TANGENT(x, weight, (; weight = 2, x = [1, -1])) == ([2.5, 3.0, 9.0], [10.0, 11.5, 6.0])
    @test @inferred(MOMENTS_ALONG_X(x, weight, along.x)) == ([2.5, 3.0, 9.0], JACOBIAN * along.x)
    @test @inferred(TILES(x)) == (TILE, TILE_JACOBIAN)
    @test (x, along.x) == ([3.0, 2.0], [1.0, -1.0])
    # A scalar WANT has a scalar tangent.
    energy = ad_value_and_pushforward_kernel(spring, AutoEnzyme(); active = (:a, :s), want = :energy)
    @test energy(a, b, s, (; a = [1.0, 0.0], s = 1.0)) == (13.0, 2.5)
    # No active input reaches these WANTs: their derivative is zero.
    @test ad_value_and_pushforward_kernel(unreached, AutoEnzyme(); active = :q, want = :twice)(a, weight, b) ==
          ([1.0, 0.5], [0.0, 0.0])
    @test ad_value_and_jacobian_kernel(unreached, AutoEnzyme(); active = :q, want = :twice)(a, weight) ==
          ([1.0, 0.5], zeros(2, 2))
    # An empty active vector has a Jacobian without columns.
    summed = ad_value_and_jacobian_kernel(pooled_vector, AutoEnzyme(); active = :v, want = :out)
    @test summed(Float64[], [1.0, 2.0]) == ([1.0, 2.0], zeros(2, 0))
    @test summed([1.0, 2.0, 3.0], [1.0, 2.0]) == ([7.0, 14.0], [1.0 1.0 1.0; 2.0 2.0 2.0])

    @test values_of(moments_forward, (:value, :jacobian, :tangent, :along), x, weight, along.x, along.weight) ==
          ([2.5, 3.0, 9.0], JACOBIAN, [10.0, 11.5, 6.0], [0.0, -0.5, 6.0])
    swept(args...) = values_of(moments_swept, :total, args...)
    @test swept(x, weight, [true, true]) == [1.0, 2.5, 6.0]
    @test swept(x, weight, [false, true]) == [0.5, 1.5, 0.0]
    @test swept(x, weight, [false, false]) == zeros(3)
end

@testset "through a kernel that is given" begin
    expected = ([2.5, 3.0, 9.0], [10.0, 11.5, 6.0])
    direction = ([1.0, -1.0], 2.0)
    @test values_of(moments_along, (:value, :tangent), x, weight, direction..., PARTS) == expected
    @test values_of(MOMENTS_FILLED, (:value, :tangent), x, weight, direction...) == expected
    @test values_of(MOMENTS_ROWS, :out, [3.0 2.0; 1.0 1.0], weight, direction..., true) == [69.5, 18.5]
    @test values_of(MOMENTS_ROWS, :out, [3.0 2.0; 1.0 1.0], weight, direction..., false) == zeros(2)
end

@testset "a pullback" begin
    bar = [1.0, 0.0, 2.0]
    @test @inferred(MOMENTS_PULLBACK(x, weight, bar)) == ([2.5, 3.0, 9.0], (x = [12.5, 0.5], weight = 5.0))
    @test @inferred(MOMENTS_PULLED_TO_X(x, weight, bar)) == ([2.5, 3.0, 9.0], JACOBIAN' * bar)
    @test values_of(moments_reverse, (:value, :x_bar, :weight_bar, :bare), x, weight, bar) == ([2.5, 3.0, 9.0], [12.5, 0.5], 5.0, [12.5, 0.5])
end

# The type check of a kernel ends where a member calls its backend. The
# differentiated program is checked when the member is made, and a backend's
# result of unknown type is reported where the member reads it.
const TABLE = Ref{Any}(2.0)
looked_up(x) = (sum(x) * TABLE[])::Float64
@kernel unstable(x::Vector{Float64}) = begin
    total = looked_up(x)
end
unknown(call, x) = TABLE[]
reads_unknown(x) = ReactiveKernels._ad_backend_call(unknown, sum, x) + 1.0

@testset "the type check of a kernel ends at the backend" begin
    ReactiveKernels._with_type_stability(:error, :all) do
        @test_throws "looked_up" ad_value_and_gradient_kernel(unstable, AutoEnzyme(); active = :x, want = :total)
    end
    found(f) = ReactiveKernels._code_findings(f, (Vector{Float64},); recurse = _ -> true)
    @test !isempty(found(reads_unknown))
    @test isempty(found(x -> ReactiveKernels._ad_backend_call((call, y) -> call(y), sum, x) + 1.0))
end

@testset "what a derivative kernel refuses" begin
    @test_throws ArgumentError ad_value_and_gradient_kernel(spring, AutoEnzyme(); active = (:a, :zz), want = :energy)
    @test_throws ArgumentError ad_value_and_gradient_kernel(spring, AutoEnzyme(); active = (:a, :a), want = :energy)
    @test_throws ArgumentError ad_value_and_gradient_kernel(spring, AutoEnzyme(); active = (), want = :energy)
    @test_throws "one vector" ad_value_and_jacobian_kernel(moments, AutoEnzyme(); active = (:x, :weight), want = :result)
    @test_throws "one vector" ad_value_and_jacobian_kernel(moments, AutoEnzyme(); active = :weight, want = :result)(x, weight)
    @test_throws "ad_value_and_gradient_kernel" ad_value_and_jacobian_kernel(
        moments, AutoEnzyme(); active = :x, want = :first_moment)(x, weight)
    @test_throws "2 HAVE values and then a direction; got 2" MOMENTS_TANGENT(x, weight)
    @test_throws "fields x, weight" MOMENTS_TANGENT(x, weight, x)
    @test_throws "fields x, weight" MOMENTS_TANGENT(x, weight, (; x))
    @test_throws "size (3,)" MOMENTS_ALONG_X(x, weight, zeros(3))
    @test_throws "structure of its value" MOMENTS_PULLBACK(x, weight, 1.0)
    # The targets without a derivative of the sub-kernel name the member.
    @test_throws "ad_value_and_jacobian_kernel has no JavaScript translation" ReactiveKernels.js_source(
        moments_forward; want = :jacobian)
    @test_throws "__enzyme_fwddiff" cpp_source(moments_forward; want = :along, runtime = :portable)
    @test_throws "cotangent of an array result" cpp_source(moments_reverse; want = :bare, runtime = :portable)
end

@testset "C++: one Enzyme entry with several active ports" begin
    source = cpp_source(spring_pair; want = :ds, name = :spring_ds, runtime = :portable)
    text = string(source)
    call = match(r"__enzyme_autodiff_rk_gradient\(\(void\*\).*", text).match
    # The three ports and the value have shadows of their own.
    @test count("enzyme_dup", call) == 4
end

# A step of the structured method form calls a kernel, and that kernel calls
# the derivative; an open call takes the derivative kernel itself. Both ends
# move along their slopes, then one end alone.
@kernel moved(x::Vector{Float64}, slope::Vector{Float64}, rate::Float64) = begin
    y = x .- rate .* slope
end
const MOVED = KernelCallee(moved)
const SPRING_A = ad_value_and_gradient_kernel(spring, AutoEnzyme(); active = :a, want = :energy)
const SPRING_ENDS = KernelCallee(spring_pair; want = (:energy, :da, :db))
const SPRING_INPUTS = [:a => Vector{Float64}, :b => Vector{Float64}, :s => Float64]
const RELAXED = Procedure(:relaxed; inputs = [SPRING_INPUTS; :rate => Float64; :steps => Int64],
    outputs = (:a, :b, :energy), body = [
        Call((:energy, :da, :db), SPRING_ENDS, (:a, :b, :s)),
        Repeat(:steps, [
            Call(:a, MOVED, (:a, :da, :rate)),
            Call(:b, MOVED, (:b, :db, :rate)),
            Call((:energy, :da, :db), SPRING_ENDS, (:a, :b, :s))])])
const SLOPE = External(:slope; inputs = (Vector{Float64}, Vector{Float64}, Float64), outputs = (Float64, Vector{Float64}))
const PULLED = Procedure(:pulled; inputs = [SPRING_INPUTS; :rate => Float64; :steps => Int64],
    outputs = (:a, :energy), body = [
        Call((:energy, :da), SLOPE, (:a, :b, :s)),
        Repeat(:steps, [
            Call(:a, MOVED, (:a, :da, :rate)),
            Call((:energy, :da), SLOPE, (:a, :b, :s))])])
const RELAXED_KERNEL = KernelSpec(RELAXED)
const PULLED_KERNEL = KernelSpec(PULLED; externals = (; slope = SPRING_A))

@testset "a callee of a method" begin
    a, b, s = [1.0, 2.0], [3.0, 5.0], 2.0
    @test output_types(SPRING_ENDS, (Vector{Float64}, Vector{Float64}, Float64)) ==
          (Float64, Vector{Float64}, Vector{Float64})
    relaxed = (a = [1.875, 3.3125], b = [2.125, 3.6875], energy = 0.203125)
    @test interpret(RELAXED, a, b, s, 0.125, 3) == relaxed
    @test values_of(RELAXED_KERNEL, :result, a, b, s, 0.125, 3) == relaxed
    @test values_of(PULLED_KERNEL, :result, a, b, s, 0.125, 3) == (a = [2.15625, 3.734375], energy = 2.313720703125)
    # One spring per column of `a`.
    springs = Procedure(:springs; inputs = [:a => Matrix{Float64}, :b => Vector{Float64}, :s => Float64],
        outputs = (:energy, :da, :db),
        body = [Call((:energy, :da, :db), Mapped(SPRING_ENDS; mapped = (true, false, false)), (:a, :b, :s))])
    expected = (energy = [13.0, 0.0], da = [-4.0 0.0; -6.0 0.0], db = [4.0 0.0; 6.0 0.0])
    @test interpret(springs, [a b], b, s) == expected
    @test values_of(KernelSpec(springs), :result, [a b], b, s) == expected
    for kernel in (RELAXED_KERNEL, PULLED_KERNEL)
        @test occursin("__enzyme_autodiff_rk_gradient(", string(cpp_source(kernel; want = :result, runtime = :portable)))
    end
end

# Both kernels compiled through static Enzyme: a gradient in two vectors and a
# scalar, the same with one array given to both vectors, and the method's loop.
const CPP_DRIVER = """
#include <cstdio>
int main() {
  const double a[] = {1, 2}, b[] = {3, 5};
  double x[2], y[2];
  spring_pair_outputs pair = {0, {x, 2, 0}, {y, 2, 0}, 0};
  for (const double* end : {b, a}) {
    const spring_pair_inputs in = {{a, 2}, {end, 2}, 2};
    if (spring_pair(&in, &pair)) return 1;
    std::printf("%.17g %.17g %.17g %.17g %.17g %.17g\\n", pair.rk_energy, x[0], x[1], y[0], y[1], pair.rk_ds);
  }
  relaxed_outputs ends = {{{x, 2, 0}, {y, 2, 0}, 0}};
  const relaxed_inputs in = {{a, 2}, {b, 2}, 2, 0.125, 3};
  if (relaxed(&in, &ends)) return 1;
  std::printf("%.17g %.17g %.17g %.17g %.17g\\n", x[0], x[1], y[0], y[1], ends.rk_result.rk_energy);
}
"""
@testset "C++: compiled values" begin
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            source = cpp_source(spring_pair; want = (:energy, :da, :db, :ds), name = :spring_pair, runtime = :portable) *
                cpp_source(RELAXED_KERNEL; want = :result, name = :relaxed, runtime = :portable) * CPP_DRIVER
            springs = cpp_program(source; dir, gradient = true)
            @test readlines(`$springs`) ==
                  ["13 -4 -6 4 6 6.5", "0 0 0 0 0 0", "1.875 3.3125 2.125 3.6875 0.203125"]
        end
    end
end

# One script for every module: a module per kernel, exact values, `jax.vmap`.
const JAX_CHECK = raw"""
import importlib, jax, numpy as np
import jax.numpy as jnp
def kernel(name):
    return importlib.import_module(name).kernel
def same(actual, expected):
    actual = actual if isinstance(actual, tuple) else (actual,)
    assert len(actual) == len(expected), (len(actual), len(expected))
    for x, y in zip(actual, expected):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
A, B, S = np.array([1., 2.]), np.array([3., 5.]), 2.0
X, W = np.array([3., 2.]), 0.5
J = [[.5, .5], [1., 1.5], [6., 0.]]
def spring_pair():
    f = jax.jit(kernel("spring_pair"))
    same(f(A, B, S), (13.0, [-4., -6.], [4., 6.], 6.5))
    same(f(A, A, S), (0.0, [0., 0.], [0., 0.], 0.0))
    same(jax.vmap(f, (0, None, 0))(np.stack([A, B]), B, np.array([2.0, 1.0])),
         ([13.0, 0.0], [[-4., -6.], [0., 0.]], [[4., 6.], [0., 0.]], [6.5, 0.0]))
def spring_relaxed():
    same(jax.jit(kernel("spring_relaxed"))(A, B, S, 0.125, 3), ([-.25, -.375],))
def spring_arm():
    f = jax.jit(kernel("spring_arm"))
    same(f(A, B, S, True), ([-4., -6.],))
    same(jax.vmap(f, (None, None, None, 0))(A, B, S, np.array([True, False])), ([[-4., -6.], [0., 0.]],))
def pooled_slope():
    same(jax.jit(kernel("pooled_slope"))(A, np.array([3., 4., 5.]), 2.0), (34.0, [4., 8.], [2., 2., 2.], 17.0))
def cascade_slope():
    f, L = jax.jit(kernel("cascade_slope")), np.array([[0., 0.], [.5, 0.]])
    same(f(A, L), (3.625, [2.25, 2.5], [[0., 0.], [2.5, 0.]]))
    same(jax.vmap(f)(np.stack([A, A]), np.stack([L, 0 * L]))[1], ([[2.25, 2.5], [1., 2.]],))
def weighted_slope():
    f, x, w = jax.jit(kernel("weighted_slope")), np.array([0., -np.inf, np.inf]), np.array([4., 1., 1.])
    same(f(x, w), (3.0, [1., 0., 0.]))
    same(jax.lax.map(lambda x: jax.vmap(f, (None, 0))(x, np.stack([w, 2 * w])), np.stack([x, x]))[0], ([[3., 6.], [3., 6.]],))
def shifted_slope():
    f, args = jax.jit(kernel("shifted_slope")), (np.array([1., 1.]), np.array([0., 2.]), np.diag([2., 4.]))
    same(f(*args), (-3.0, [-2., 4.], [2., -4.]))
    same(jax.vmap(f, (0, None, None))(np.stack([args[0]] * 2), *args[1:])[1], ([[-2., 4.], [-2., 4.]],))
def tied_slope():
    f = jax.jit(kernel("tied_slope"))
    same(f(A, B, S), (15.5, [-3., -4.], [4., 6.]))
    same(jax.vmap(f, (0, None, None))(np.stack([A, B]), B, S), ([15.5, 17.0], [[-3., -4.], [3., 5.]], [[4., 6.], [0., 0.]]))
def scaled_slope():
    same(jax.jit(kernel("scaled_slope"))(np.array([3., 2.]), np.array([1., 0.]), S), (5.0, [1., 4.], [-3., -4.]))
def shifted_rows_slope():
    f = jax.jit(kernel("shifted_rows_slope"))
    args = (np.array([1., 1., 3.]), np.array([1., .5]), np.array([0., 2., 1.]), np.diag([2., 4., 1.]), np.array([3, 1]))
    same(f(*args), (-2.75, [-1., 4., -1.], [1., 1.]))
    same(jax.vmap(f, (0, None, None, None, None))(np.stack([args[0]] * 2), *args[1:])[2], ([[1., 1.], [1., 1.]],))
def steered_slope():
    f, x, w = jax.jit(kernel("steered_slope")), np.array([0., -np.inf, np.inf]), np.array([4., 1., 1.])
    same(f(x, w), (3.0, [1., 0., 0.]))
def moments_forward():
    f = jax.jit(kernel("moments_forward"))
    same(f(X, W, np.array([1., -1.]), 2.0), ([2.5, 3., 9.], J, [10., 11.5, 6.], [0., -.5, 6.]))
    batch = jax.vmap(f, (0, None, None, None))(np.stack([X, 2 * X]), W, np.array([1., -1.]), 2.0)
    same(batch[1], ([J, [[.5, .5], [2., 3.], [12., 0.]]],))
def moments_filled():
    same(jax.jit(kernel("moments_filled"))(X, W, np.array([1., -1.]), 2.0), ([2.5, 3., 9.], [10., 11.5, 6.]))
def moments_rows():
    f = jax.jit(kernel("moments_rows"))
    same(f(np.array([[3., 2.], [1., 1.]]), W, np.array([1., -1.]), 2.0, True), ([69.5, 18.5],))
    same(f(np.array([[3., 2.], [1., 1.]]), W, np.array([1., -1.]), 2.0, False), ([0., 0.],))
def moments_swept():
    f = jax.jit(kernel("moments_swept"))
    same(jax.vmap(f, (None, None, 0))(X, W, np.array([[True, True], [False, True], [False, False]])),
         ([[1., 2.5, 6.], [.5, 1.5, 0.], [0., 0., 0.]],))
def tiles_jacobian():
    same(jax.jit(kernel("tiles_jacobian"))(X),
         ([[3., 6., 2.], [2., 9., 9.]], [[1., 0.], [0., 1.], [2., 3.], [6., 0.], [0., 1.], [3., 0.]]))
def moments_reverse():
    f = jax.jit(kernel("moments_reverse"))
    same(f(X, W, np.array([1., 0., 2.])), ([2.5, 3., 9.], [12.5, .5], 5.0, [12.5, .5]))
    same(jax.vmap(f, (None, None, 0))(X, W, np.eye(3))[1], (J,))
# A method as one kernel, and printed with its callees passed as functions.
RELAXED = ([1.875, 3.3125], [2.125, 3.6875], 0.203125)
PULLED = ([2.15625, 3.734375], 2.313720703125)
def relaxed_kernel():
    result = jax.jit(kernel("relaxed_kernel"))(A, B, S, 0.125, 3)
    same((result["a"], result["b"], result["energy"]), RELAXED)
def pulled_kernel():
    result = jax.jit(kernel("pulled_kernel"))(A, B, S, 0.125, 3)
    same((result["a"], result["energy"]), PULLED)
def moved(x, slope, rate):
    return x - rate * slope
def relaxed_method():
    from methods import relaxed
    ends = lambda a, b, s: kernel("spring_pair")(a, b, s)[:3]
    f = jax.jit(lambda *args: relaxed((ends, moved), *args))
    same(f(A, B, S, 0.125, 3), RELAXED)
    same(jax.vmap(f, (0, None, None, None, None))(np.stack([A, B]), B, S, 0.125, 3)[2:], ([0.203125, 0.0],))
def pulled_method():
    from methods import pulled
    slope = jax.value_and_grad(lambda a, b, s: s * jnp.sum((a - b) ** 2) / 2)
    same(jax.jit(lambda *args: pulled((slope, moved), *args))(A, B, S, 0.125, 3), PULLED)
import traceback
for check in (spring_pair, spring_relaxed, spring_arm, pooled_slope, cascade_slope, weighted_slope, shifted_slope,
              tied_slope, scaled_slope, shifted_rows_slope, steered_slope, moments_forward, moments_swept, moments_filled, moments_rows, tiles_jacobian, moments_reverse,
              relaxed_kernel, pulled_kernel, relaxed_method, pulled_method):
    try:
        check()
        print("PASS", check.__name__)
    except Exception as error:
        print("FAIL", check.__name__, *traceback.format_exception_only(type(error), error)[0].splitlines()[:12])
"""
const JAX_KERNELS = (
    spring_pair = (spring_pair, (:energy, :da, :db, :ds), "jax.value_and_grad(value_and_gradient, argnums=(0, 1, 2))("),
    spring_relaxed = (spring_relaxed, :ends, "argnums=(0, 1, 2)"),
    spring_arm = (spring_arm, :da, "argnums=(0, 1, 2)"),
    pooled_slope = (pooled_slope, (:total, :du, :dv, :dw), "argnums=(0, 1)"),
    cascade_slope = (cascade_slope, (:energy, :dx, :dL), "argnums=(0, 1)"),
    weighted_slope = (weighted_slope, (:total, :dx), "jax.value_and_grad(value_and_gradient)("),
    shifted_slope = (shifted_slope, (:density, :dz, :dm), "argnums=(0, 1)"),
    tied_slope = (tied_slope, (:energy, :da, :db), "argnums=(0, 1)"),
    scaled_slope = (scaled_slope, (:energy, :da, :db), "argnums=(0, 1)"),
    shifted_rows_slope = (shifted_rows_slope, (:density, :dx, :dshift), "argnums=(0, 1)"),
    steered_slope = (steered_slope, (:total, :dx), "jax.value_and_grad(value_and_gradient)("),
    moments_forward = (moments_forward, (:value, :jacobian, :tangent, :along), "jax.jvp("),
    moments_swept = (moments_swept, :total, "jax.jvp("),
    moments_filled = (MOMENTS_FILLED, (:value, :tangent), "jax.jvp("),
    moments_rows = (MOMENTS_ROWS, :out, "jax.jvp("),
    tiles_jacobian = (tiles_jacobian, (:tile, :jacobian), "jax.jacfwd("),
    moments_reverse = (moments_reverse, (:value, :x_bar, :weight_bar, :bare), "jax.vjp("),
    relaxed_kernel = (RELAXED_KERNEL, :result, "argnums=(0, 1, 2)"),
    pulled_kernel = (PULLED_KERNEL, :result, "jax.value_and_grad(value_and_gradient)("),
)
@testset "JAX" begin
    mktempdir() do dir
        emitted = Symbol[]
        for (name, (kernel, want, transformation)) in pairs(JAX_KERNELS)
            @testset "$name is emitted" begin
                source = jax_source(kernel; want)
                @test occursin(transformation, string(source))
                write(joinpath(dir, "$name.py"), source)
                push!(emitted, name)
            end
        end
        write(joinpath(dir, "methods.py"), join([jax_prelude(), jax_function(RELAXED), jax_function(PULLED)], "\n\n"))
        append!(emitted, (:relaxed_method, :pulled_method))
        if rk_jax_available()
            write(joinpath(dir, "check.py"), JAX_CHECK)
            output = read(Cmd(`$RK_JAX_PYTHON check.py`; dir), String)
            for name in emitted
                @testset "$name" begin
                    line = something(match(Regex("^(?:PASS|FAIL) $name\\b.*", "m"), output), (; match = "no result")).match
                    @test line == "PASS $name"
                end
            end
        else
            @test_skip "JAX parity needs RK_JAX_PYTHON"
        end
    end
end

end
