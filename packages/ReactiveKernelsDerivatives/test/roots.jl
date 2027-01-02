# `sqrt` at exactly 0, `acosh` at exactly 1 and others: the value is finite, and the slope
# is infinite or undefined. Such an entry adds 0 to the gradient, as in Enzyme's `dogfood`
# line. Registered Enzyme 0.13.233 gives another number for `hypot` and `xlogx` at 0 and for
# `0^0`: the numbers here are held against the table and Enzyme against them.

using ReactiveKernels, ReactiveKernelsDerivatives, ReactiveKernelsJS, MutatingFunctions, Test
import ReactiveKernelsWGSL
using DifferentiationInterface: AutoEnzyme
import Enzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :rk_wgsl_available) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module Roots
using ReactiveKernels
using ReactiveKernels.LogExpFunctions: xlogx
# A dependency of DiffRules, whose table has rules for it.
const NaNMath = Base.require(Base.PkgId(Base.UUID("77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"), "NaNMath"))
for T in (Float64, Float32)
    V = Vector{T}
    kernel(name, body) = @eval @kernel $(Symbol(name, T === Float64 ? "" : "32"))(q::$V, l::$V, w::$V) = begin
        $(body.args...)
    end
    # In each of these the data make the root 0 whatever `q` is, or `w` takes no notice of it.
    kernel(:of_a_number, :(begin
        lp::$T = sqrt(q[1]^2 * l[2]) + w[1] * q[1]
    end))
    kernel(:under_a_dot, :(begin
        lp::$T = sum(w .* sqrt.(q[1]^2 .* l))
    end))
    kernel(:in_a_plate, :(begin
        cells = plate(l, w) do li, wi
            wi * sqrt(q[1]^2 * li)
        end
        lp::$T = sum(cells)
    end))
    kernel(:in_a_loop, :(begin
        lp::$T = begin
            s = zero($T)
            for i in eachindex(l)
                s += w[i] * sqrt(q[1]^2 * l[i])
            end
            s
        end
    end))
    kernel(:without_weight, :(begin
        lp::$T = sum(w .* sqrt.(l .+ (q[1] - 2)))
    end))
    # The root of a product with an `exp` that has become 0, as in a spectral density.
    kernel(:of_a_density, :(begin
        cells = plate(l, w) do li, wi
            wi * sqrt(q[1]^2 * exp(-q[1]^2 * li))
        end
        lp::$T = sum(cells)
    end))
    kernel(:of_a_density_under_a_dot, :(begin
        lp::$T = sum(w .* sqrt.(q[1]^2 .* exp.(.-q[1]^2 .* l)))
    end))
    kernel(:hyperbolic, :(begin
        lp::$T = sum(w .* acosh.(1 .+ q[1]^2 .* l))
    end))
    kernel(:hyperbolic_in_a_plate, :(begin
        cells = plate(l, w) do li, wi
            wi * acosh(1 + q[1]^2 * li)
        end
        lp::$T = sum(cells)
    end))
    kernel(:power_of_nothing, :(begin
        lp::$T = sum(q[1] .* (q[1] - 2 .+ l) .^ w)
    end))
    # All of these are read at 0, where Enzyme's slope is finite, whatever the true one is.
    for (name, body) in (
            :root_alone => :(sqrt(q[1])),                       # infinite
            :root_squared => :(sqrt(q[1])^2),                   # 1
            :log_of_a_root => :(log(sqrt(q[1]))),               # infinite, and so is what comes in
            :hyperbolic_alone => :(acosh(1 + q[1])),            # infinite
            :hyperbolic_secant => :(asech(1 - q[1])),           # infinite
            :length_of_two => :(hypot(q[1], 2 * q[1])),         # sqrt(5) from above
            :length_of_three => :(hypot(q[1], 2 * q[1], 2 * q[1])), # 3 from above
            :length_of_many => :(sqrt(sum(q .^ 2))),            # 1 from above
            :entropy => :(xlogx(q[1])),                         # infinite
            :power_alone => :(q[1]^w[1]),                       # 0 for a power of 0
            :root_or_nan => :(NaNMath.sqrt(q[1])),
            :hyperbolic_or_nan => :(NaNMath.acosh(1 + q[1])),
            :power_or_nan => :(NaNMath.pow(q[1], w[1])),
            :nothing_to_a_power => :(w[1]^q[1]),                # `0^0`: the value jumps
            :nothing_to_a_power_or_nan => :(NaNMath.pow(w[1], q[1])))
        kernel(name, :(begin
            lp::$T = $body
        end))
    end
end

for (name, body) in (:cube_root => :(cbrt(q[1])), :power_of_a_half => :(q[1]^0.5), :arc => :(asin(1 - q[1])), :logarithm => :(log(q[1])))
    @eval @kernel $name(q::Vector{Float64}) = begin
        lp::Float64 = $body
    end
end

# The spectral density of a Gaussian process: at a high rate its `exp` becomes 0.
function density_part(rate, height, width, z)
    density = height^2 .* (sqrt(2π) * width) .* exp.(-0.5 .* width^2 .* rate .^ 2)
    sum(sqrt.(density) .* z)
end
@kernel root_of_density(q::Vector{Float64}, rate::Vector{Float64}) = begin
    height = exp(q[1])
    width = exp(q[2])
    lp::Float64 = density_part(rate, height, width, q[3])
end
@kernel root_of_density_rows(q::Vector{Float64}, rate::Vector{Float64}) = begin
    height = exp(q[1])
    width = exp(q[2])
    cells = plate(rate) do r
        sqrt(height^2 * width * exp(-0.5 * width^2 * r^2))
    end
    lp::Float64 = q[3] * sum(cells)
end
end

# Functions of an author that have the name of one with a rule here and mean something else.
module Named
using ReactiveKernels
pow(x, k) = k * x + 1
hypot(x, y) = Base.sqrt(x^2 + 3 * y^2)
xlogx(x) = 3 * x^2
sqrt(x) = x^3
acosh(x) = 5 * x
for (name, call) in (:pow => :(pow(x, k)), :hypot => :(hypot(x, k)), :xlogx => :(xlogx(x) * k), :sqrt => :(sqrt(x) * k), :acosh => :(acosh(x) * k))
    @eval @kernel $(Symbol(:of_, name))(q::Vector{Float64}, w::Vector{Float64}) = begin
        x, k = q[1], q[2]
        lp::Float64 = $call
    end
    @eval @kernel $(Symbol(:rows_, name))(q::Vector{Float64}, w::Vector{Float64}) = begin
        k = q[2]
        cells = plate(w) do wi
            x = q[1] * wi
            $call
        end
        lp::Float64 = sum(cells)
    end
end
end

roots(name, T) = getglobal(Roots, Symbol(name, T === Float64 ? "" : "32"))
slope_at(f, args...) = (r = f(args...); (r[1], only(r[2])))
bytes(f, args) = kept_bytes(f, args...)

@testset "an entry where the slope is infinite adds nothing: $name, $T" for T in (Float64, Float32),
        (name, l, w, expected) in (
            (:of_a_number, [0.5, 0.0], [3.0, 0.0], 3.0),
            (:under_a_dot, [0.5, 0.0], [1.0, 1.0], sqrt(0.5)),
            (:in_a_plate, [0.5, 0.0], [1.0, 1.0], sqrt(0.5)),
            (:in_a_loop, [0.5, 0.0], [1.0, 1.0], sqrt(0.5)),
            (:without_weight, [0.25, 0.0], [1.0, 0.0], 1.0),
            # `exp(-1200)` is 0. The value is `2 * exp(-1)`, and its slope `(1 - 2^2 / 2) * exp(-1)`.
            (:of_a_density, [0.5, 300.0], [1.0, 1.0], -exp(-1.0)),
            (:of_a_density_under_a_dot, [0.5, 300.0], [1.0, 1.0], -exp(-1.0)),
            # `0^0` is 1 beside `0.5^3`, times `q`.
            (:power_of_nothing, [0.0, 0.5], [0.0, 3.0], 1 + 0.5^3 + 2 * 3 * 0.5^2),
            (:hyperbolic, [0.5, 0.0], [1.0, 1.0], 2 / sqrt(8.0)),
            (:hyperbolic_in_a_plate, [0.5, 0.0], [1.0, 1.0], 2 / sqrt(8.0)))
    kernel, q, l, w = roots(name, T), T[2], T.(l), T.(w)
    g = gradient_kernel(kernel; active = :q)
    value, slope = slope_at(prepare(g), q, l, w)
    @test slope isa T && isapprox(slope, expected; rtol = 8eps(T))
    theirs = slope_at(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp), q, l, w)
    @test value == theirs[1]
    like_enzyme(([slope],), ([theirs[2]],), ([T(expected)],); tolerance = 8eps(T), size_of = x -> abs.(x))
    if T === Float64
        # From above, where every root exists.
        f, h = prepare(kernel; want = :lp), 1e-7
        @test slope ≈ (f(q .+ h, l, w) - f(q, l, w)) / h rtol = 1e-5
        ReactiveKernelsJS.default_node() === nothing ||
            @test only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, l, w)])).value[2][1] ≈ expected rtol = 1e-14
    end
    fixed = prepare_nonallocating(g, q, l, w)
    @test slope_at(fixed, q, l, w) == (value, slope)
    @test bytes(fixed, (q, l, w)) == 0
    # `-0.0` is the same place, and `NaN` stays.
    name in (:under_a_dot, :in_a_plate, :in_a_loop) || continue
    @test last(slope_at(fixed, q, T[0.5, -0.0], w)) == slope
    @test isnan(last(slope_at(fixed, q, T[0.5, NaN], w)))
end

@testset "the root of a density that has become 0: $name" for name in (:root_of_density, :root_of_density_rows)
    kernel, q, rate = getglobal(Roots, name), [0.1, -0.2, 0.7], [0.5, 1000.0]
    value, slopes = prepare(gradient_kernel(kernel; active = :q))(q, rate)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, rate)
    @test value ≈ theirs[1] rtol = 1e-14
    @test slopes ≈ theirs[2] rtol = 1e-14
    f, h = prepare(kernel; want = :lp), 1e-6
    @test slopes ≈ [(f(q .+ h .* (1:3 .== k), rate) - f(q .- h .* (1:3 .== k), rate)) / 2h for k in 1:3] rtol = 1e-8
end

@testset "as Enzyme at 0, where the true slope can be another: $name, $T" for T in (Float64, Float32), name in
        (:root_alone, :root_squared, :log_of_a_root, :hyperbolic_alone, :hyperbolic_secant, :length_of_two,
         :length_of_three, :length_of_many, :entropy, :power_alone, :nothing_to_a_power, :root_or_nan, :hyperbolic_or_nan, :power_or_nan,
         :nothing_to_a_power_or_nan)
    kernel, zeros_ = roots(name, T), (T[0], T[0], T[0])
    value, slope = slope_at(prepare(gradient_kernel(kernel; active = :q)), zeros_...)
    @test value === prepare(kernel; want = :lp)(zeros_...) && slope === zero(T)
    theirs = slope_at(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp), zeros_...)
    @test theirs[1] == value
    # 0 is the rule here and not the true slope, which the table names.
    like_enzyme(([slope],), ([theirs[2]],), ([zero(T)],); tolerance = 0)
end

@testset "an author's own function of the same name: $name" for (name, q, expected) in (
        # Slopes in `q` by hand.
        (:pow, [2.0, 3.0], [3.0, 2.0]), (:hypot, [1.0, 2.0], [1, 6] ./ sqrt(13)), (:xlogx, [2.0, 3.0], [36.0, 12.0]),
        (:sqrt, [2.0, 3.0], [36.0, 8.0]), (:acosh, [2.0, 3.0], [15.0, 10.0]))
    for kernel in (:of_, :rows_)
        # One row with the weight 1 is the same function.
        slopes = last(prepare(gradient_kernel(getglobal(Named, Symbol(kernel, name)); active = :q))(q, [1.0]))
        @test slopes ≈ expected rtol = 1e-14
        @test last(ad_value_and_gradient_kernel(getglobal(Named, Symbol(kernel, name)), AutoEnzyme(); active = :q, want = :lp)(q, [1.0])) ≈ expected rtol = 1e-14
    end
end

@testset "infinite in Enzyme too, so infinite here" begin
    # The table's own slopes stay where Enzyme has no finite one.
    for name in (:cube_root, :power_of_a_half, :arc, :logarithm)
        kernel = getglobal(Roots, name)
        @test !isfinite(last(slope_at(prepare(gradient_kernel(kernel; active = :q)), [0.0])))
        @test !isfinite(last(slope_at(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp), [0.0])))
    end
    # The 0 of `hypot` is a factor, so that an infinite slope from outside is not lost.
    @kernel outside(q::Vector{Float64}) = begin
        lp::Float64 = log(hypot(q[1], q[1]))
    end
    @test isnan(last(slope_at(prepare(gradient_kernel(outside; active = :q)), [0.0])))
    theirs = last(slope_at(ad_value_and_gradient_kernel(outside, AutoEnzyme(); active = :q, want = :lp), [0.0]))
    # `like_enzyme` compares numbers, and `NaN` is none.
    isnan(theirs) ? (@test true) : (println("  Enzyme gives ", theirs, " for `log(hypot(q, q))` at 0, not NaN"); @test_broken false)
end

@testset "the 0 is chosen where the loop runs, without a call" begin
    # With a call in it the loop that fills an array ran one entry at a time.
    text = join((string(r.source) for r in gradient_kernel(Roots.under_a_dot; active = :q).graph.recipes), "\n")
    @test occursin("ifelse", text) && !occursin("unless_zero", text)
end

@testset "an exact 0 in WebGPU" begin
    args = (Float32[2], Float32[0.5, 0], Float32[1, 1])
    source = wgsl_source(gradient_kernel(Roots.in_a_plate32; active = :q), args...)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; q = args[1], l = args[2], w = args[3]), 1)
        @test all(iszero, got["failures"]) && isapprox(only(got["q_bar"]), sqrt(0.5); rtol = 1e-5)
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end
