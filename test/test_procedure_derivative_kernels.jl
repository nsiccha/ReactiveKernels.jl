module ProcedureDerivativeKernelTests

# A kernel of a method that calls a derivative kernel, in the device form: the numbers
# of ordinary Julia, and nothing allocated.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using DifferentiationInterface
using KernelAbstractions: KernelAbstractions
import Enzyme
using Test

const V, M = Vector{Float64}, Matrix{Float64}
@noinline launch_bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)
@noinline bytes(m::F, inputs::I) where {F,I} = @allocated m(inputs...)
flat(x::Number) = [x]
flat(x::AbstractArray) = vec(x)
flat(x) = reduce(vcat, map(flat, values(x)); init = Float64[])
# What one item has of an argument of all, and of the results of all.
of_item(x::AbstractArray, s) = copy(selectdim(x, ndims(x), s))
of_item(x::AbstractVector, s) = x[s]
of_item(x::Shared, s) = x.array
of_item(x, s) = x

# One call of `kernel` with `inputs` per item, on ordinary arrays, on a named backend
# and for one item, against the same method in ordinary Julia.
function same_as_julia(p, inputs, results; externals = (;), named = true, allocates = false)
    slots = length(last(filter(r -> r isa AbstractVector, (results..., zeros(3)))))
    expected = [interpret(p, map(x -> of_item(x, s), inputs)...; externals) for s in 1:slots]
    m = prepare_device(p, slots; storage = storage_needed(p, map(x -> of_item(x, 1), inputs)...; externals), externals)
    right() = all(s -> flat(map(r -> of_item(r, s), results)) ≈ flat(expected[s]), 1:slots)
    numbers = fill(-1, slots)
    launch!(m, numbers, results, inputs)
    @test all(iszero, numbers) && right()
    @test all(b -> all(iszero, b), m.shadows)
    allocates || @test launch_bytes(m, numbers, results, inputs) == 0
    if named
        foreach(r -> fill!(r, NaN), results)
        launch!(KernelAbstractions.CPU(), m, fill!(numbers, -1), results, inputs)
        @test all(iszero, numbers) && right()
    end
    one, last_item = prepare_nonallocating(p; externals), map(x -> of_item(x, slots), inputs)
    @test flat(one(last_item...)) ≈ flat(expected[slots])
    allocates || @test bytes(one, last_item) == 0
    m
end
step(kernel, want, names) = Call(want, KernelCallee(kernel; want), names)
method(kernel, inputs, want; types = (;)) =
    Procedure(:evaluate; inputs, outputs = want isa Symbol ? (want,) : want, types, body = [step(kernel, want, Tuple(map(first, inputs)))])

const Q, DATA = [1.0 2.0 3.0; 4.0 5.0 6.0], [0.5, 1.5]
@kernel density(q::V, data::V) = begin
    lp = -sum(abs2, q .- data) / 2
end
const slope = ad_value_and_gradient_kernel(density, AutoEnzyme(); active = :q, want = :lp)
@kernel number_density(a::Float64, data::V) = begin
    lp = -sum(abs2, a .- data) / 2 + sin(a)
end
const number_slope = ad_value_and_gradient_kernel(number_density, AutoEnzyme(); active = :a, want = :lp)

@testset "a gradient kernel as a statement" begin
    @kernel target(q::V, data::V) = begin
        value, gradient = slope(q, data)
    end
    p = method(target, [:q => V, :data => V], (:value, :gradient))
    same_as_julia(p, (Q, Shared(DATA)), (zeros(3), zeros(2, 3)))
    same_as_julia(p, (Q, 2 .* Q), (zeros(3), zeros(2, 3)))
end

# On these the adapter of ordinary Julia gave 0 and no failure.
@testset "an active number beside an array" begin
    @kernel number(a::Float64, data::V) = begin
        value, gradient = number_slope(a, data)
    end
    p = method(number, [:a => Float64, :data => V], (:value, :gradient))
    for data in (Shared(DATA), Q)
        same_as_julia(p, (Q[2, :], data), (zeros(3), zeros(3)))
    end
end

@testset "a gradient kernel inside an expression" begin
    @kernel scaled(q::V, data::V) = begin
        y = 2.0 .* slope(q, data)[2]
    end
    @kernel looped(q::V, data::V) = begin
        x = begin
            x = copy(q)
            for k in 1:3
                value, g = slope(x, data)
                x = x .- 0.1 .* g
            end
            x
        end
    end
    @kernel plated(q::V, data::V) = begin
        cells = plate(q) do a
            number_slope(a, data)[2] + slope([a, 3a], data)[2][1]
        end
    end
    @kernel listed(q::V, data::V) = begin
        list = [number_slope(a, data)[2] for a in q]
    end
    for (kernel, want) in ((scaled, :y), (looped, :x), (plated, :cells), (listed, :list))
        p = method(kernel, [:q => V, :data => V], want; types = NamedTuple{(want,)}((V,)))
        same_as_julia(p, (Q, Shared(DATA)), (zeros(2, 3),))
    end
end

@kernel joint(a::V, s::Float64, m::M, control::V, data::V) = begin
    lp = -sum(abs2, m * a .* exp(s) .- data .* control) / 2 + s * sum(a)
end
@kernel product(x::V, y::V) = begin
    lp = sum(x .* sin.(y))
end
@testset "several active inputs" begin
    parts = ad_value_and_gradient_kernel(joint, AutoEnzyme(); active = (:s, :a, :m), want = :lp)
    @kernel all_parts(a::V, s::Float64, m::M, control::V, data::V) = begin
        value, g = parts(a, s, m, control, data)
        ga = g.a
        gs = g.s
        gm = g.m
    end
    p = method(all_parts, [:a => V, :s => Float64, :m => M, :control => V, :data => V], (:value, :ga, :gs, :gm);
        types = (; ga = V, gs = Float64, gm = M))
    tables, control = [sin(i * j * k) for i in 1:3, j in 1:2, k in 1:3], [i / s for i in 1:3, s in 1:3]
    same_as_julia(p, (Q, [0.1, 0.2, 0.3], tables, control, Shared([0.5, 1.5, 2.5])), (zeros(3), zeros(2, 3), zeros(3), zeros(3, 2, 3)))
    # An array given twice has two derivatives.
    both = ad_value_and_gradient_kernel(product, AutoEnzyme(); active = (:x, :y), want = :lp)
    second = ad_value_and_gradient_kernel(product, AutoEnzyme(); active = (:y,), want = :lp)
    @kernel twice(x::V) = begin
        value, g = both(x, x)
        gx = g.x
        gy = g.y
        only_y = second(x, 2 .* x)[2].y
    end
    p = method(twice, [:x => V], (:value, :gx, :gy, :only_y); types = (; gx = V, gy = V, only_y = V))
    same_as_julia(p, (Q,), (zeros(3), zeros(2, 3), zeros(2, 3), zeros(2, 3)))
end

@kernel posterior(position::V, control::V, data::V, scale::Float64) = begin
    z = position .* exp.(control)
    lp = -sum(abs2, z .- data) / (2 * scale) - sum(abs2, position) / 2
end
const chain_slope = ad_value_and_gradient_kernel(posterior, AutoEnzyme(); active = :position, want = :lp)
@testset "an open call, a function and bound data" begin
    names, two = (:q, :control, :data, :scale), (:value, :g)
    inputs = [:q => V, :control => V, :data => V, :scale => Float64]
    move = FunctionCallee(:move, (x, g) -> x .+ 0.05 .* g)
    control = [0.1 0.2 0.3; 0.3 0.2 0.1]
    for (callee, externals) in ((External(:slope; inputs = (V, V, V, Float64), outputs = (Float64, V)), (; slope = chain_slope)),
            (FunctionCallee(:slope, chain_slope; outputs = 2), (;)))
        p = Procedure(:climb; inputs = [inputs; :n => Int], outputs = (:q, :value),
            body = [Call(two, callee, names), Repeat(:n, [Call(:q, move, (:q, :g)), Call(two, callee, names)])])
        same_as_julia(p, (Q, control, Shared(DATA), 1.3, 4), (zeros(2, 3), zeros(3)); externals)
    end
    @kernel warmup(position::V, control::V, data::V, scale::Float64) = begin
        value, g = chain_slope(position, control, data, scale)
    end
    callee = KernelCallee(warmup; have = (:position, :control), want = two, bound = (; data = DATA, scale = 1.3))
    p = Procedure(:evaluate; inputs = inputs[1:2], outputs = two, body = [Call(two, callee, names[1:2])])
    same_as_julia(p, (Q, control), (zeros(3), zeros(2, 3)))
end

@testset "a kernel among the constants" begin
    @kernel shifted(x::V) = begin
        y = x .- 1.0
    end
    @kernel through(q::V, data::V, shift) = begin
        lp = -sum(abs2, shift(q) .- data) / 2
    end
    g, inner = ad_value_and_gradient_kernel(through, AutoEnzyme(); active = :q, want = :lp), prepare(shifted; want = :y)
    @kernel target(q::V, data::V) = begin
        value, gradient = g(q, data, inner)
    end
    # A named backend compiles no prepared kernel as an argument.
    same_as_julia(method(target, [:q => V, :data => V], (:value, :gradient)), (Q, Shared(DATA)), (zeros(3), zeros(2, 3)); named = false)
end

# Any other way to the call, here through a function, gives it the slot's arrays as
# ordinary ones: right numbers, and no silent 0.
@testset "a derivative kernel called by a function" begin
    p = Procedure(:evaluate; inputs = [:a => Float64, :data => V], outputs = (:value, :g),
        body = [Call((:value, :g), FunctionCallee(:indirect, (a, data) -> number_slope(a, 1 .* data); outputs = 2), (:a, :data))])
    same_as_julia(p, (Q[2, :], Q), (zeros(3), zeros(3)); named = false, allocates = true)
end

@testset "what only ordinary Julia runs" begin
    push = ad_value_and_pushforward_kernel(number_density, AutoEnzyme(); active = :a, want = :lp)
    @kernel pushed(a::Float64, data::V) = begin
        value, tangent = push(a, data, 2.0)
    end
    p = method(pushed, [:a => Float64, :data => V], (:value, :tangent))
    results = (zeros(3), zeros(3))
    m = same_as_julia(p, (Q[2, :], Q), results; named = false, allocates = true)
    if pkgversion(KernelAbstractions) >= v"0.10"
        @test_throws "ad_value_and_pushforward_kernel" launch!(KernelAbstractions.CPU(), m, zeros(Int, 3), results, (Q[2, :], Q))
    end
    # Storage for derivatives is set aside for a method that takes one inside, and for no other.
    @test all(isempty, m.shadows)
end

@testset "refusals" begin
    @kernel curved(q::V, data::V) = begin
        steep = sum(abs2, slope(q, data)[2])
    end
    @test_throws "first derivatives only" ReactiveKernels._device_binding(ad_value_and_gradient_kernel(curved, AutoEnzyme(); active = :q, want = :steep))
end

end
