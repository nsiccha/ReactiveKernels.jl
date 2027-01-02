module ProcedureDerivativeKernelTests

# A kernel of a method that calls a derivative kernel, in the device form: the numbers
# of ordinary Julia, and nothing allocated.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using DifferentiationInterface
using KernelAbstractions: KernelAbstractions
import Enzyme
using LinearAlgebra: LinearAlgebra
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

# The method with `inputs` per item, on ordinary arrays, on a named backend and for one
# item, against ordinary Julia. `CPU()` compiles the kernel as for a GPU, but there
# Enzyme's derivative of `exp`, of a matrix product or through a branch over bound data does
# not compile: `named = false`.
# Ordinary Julia cannot call a `DeviceGradient`: `ordinary` has the open calls for it.
function same_as_julia(p, inputs, results; externals = (;), ordinary = externals, named = true, allocates = false)
    slots = length(last(filter(r -> r isa AbstractVector, (results..., zeros(3)))))
    expected = [interpret(p, map(x -> of_item(x, s), inputs)...; externals = ordinary) for s in 1:slots]
    # Items that take different arms of a branch need different storage.
    needed = [Dict{Type,Int}(storage_needed(p, map(x -> of_item(x, s), inputs)...; externals)) for s in 1:slots]
    m = prepare_device(p, slots; storage = mergewith(max, needed...), externals)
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
    lp = -sum(abs2, a .- data) / 2 + 3a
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
    # A plate in an arm is a dotted call of a function.
    @kernel armed(q::V, data::V) = begin
        total = q[1] > 2 ? sum(plate(q) do a
            number_slope(a, data)[2]
        end) : 0.0
    end
    same_as_julia(method(armed, [:q => V, :data => V], :total), (Q, Shared(DATA)), (zeros(3),))
end

@kernel joint(a::V, s::Float64, m::M, control::V, data::V) = begin
    lp = -sum(abs2, m * a .* exp(s) .- data .* control) / 2 + s * sum(a)
end
@kernel stretched(a::V, s::Float64, control::V) = begin
    lp = -sum(abs2, a .* s .- control) / 2 + s
end
@kernel product(x::V, y::V) = begin
    lp = sum(x .* y .* y)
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
    same_as_julia(p, (Q, [0.1, 0.2, 0.3], tables, control, Shared([0.5, 1.5, 2.5])), (zeros(3), zeros(2, 3), zeros(3), zeros(3, 2, 3)); named = false)
    scaled = ad_value_and_gradient_kernel(stretched, AutoEnzyme(); active = (:s, :a), want = :lp)
    @kernel both_parts(a::V, s::Float64, control::V) = begin
        value, g = scaled(a, s, control)
        ga = g.a
        gs = g.s
    end
    p = method(both_parts, [:a => V, :s => Float64, :control => V], (:value, :ga, :gs); types = (; ga = V, gs = Float64))
    same_as_julia(p, (Q, [0.1, 0.2, 0.3], 2 .* Q), (zeros(3), zeros(2, 3), zeros(3)))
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
    # A cell gives back what such a kernel took, also one that the code took from around it.
    @kernel plated(x::V) = begin
        cells = plate(x) do a
            second([a, a], [a, 2a])[2].y[1]
        end
    end
    p = method(plated, [:x => V], :cells)
    same_as_julia(p, (Q,), (zeros(2, 3),))
    needed(n) = Dict(storage_needed(p, collect(1.0:n)))[Float64]
    @test needed(30) - needed(20) <= 20
end

@kernel posterior(position::V, control::V, data::V, scale::Float64) = begin
    z = position .* control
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

# The work of an arm on the bound count is done when the kernel is prepared.
@testset "a bound count that selects an arm" begin
    @kernel counted(m::Float64, n::Int) = begin
        lp::Float64 = n >= 0 ? n * log(m) - m - exp(0.1 * n) : -m
    end
    @kernel counted_in_a_block(m::Float64, n::Int) = begin
        lp::Float64 = let r = -m
            if n >= 0
                r = n * log(m) - m - exp(0.1 * n)
            end
            r
        end
    end
    for kernel in (counted, counted_in_a_block), n in (3, -1)
        callee = KernelCallee(kernel; have = (:m,), want = :lp, bound = (; n))
        p = Procedure(:evaluate; inputs = [:m => Float64], outputs = (:lp,), body = [Call(:lp, callee, (:m,))])
        same_as_julia(p, ([0.5, 1.3, 7.0],), (zeros(3),))
    end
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
@traceable size_of_slope(q, data) = sum(abs2, slope(1 .* q, data)[2])
@testset "a derivative kernel called by a function" begin
    @kernel by_function(q::V, data::V) = begin
        y = size_of_slope(q, data)
    end
    same_as_julia(method(by_function, [:q => V, :data => V], :y), (Q, Shared(DATA)), (zeros(3),); named = false, allocates = true)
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
    # A direction and a cotangent that are arrays of the method, whose other kernels stay in its storage.
    along = ad_value_and_pushforward_kernel(density, AutoEnzyme(); active = :q, want = :lp)
    @kernel residuals(q::V, data::V) = begin
        r = 2 .* q .- data
    end
    back = ad_value_and_pullback_kernel(residuals, AutoEnzyme(); active = :q, want = :r)
    @kernel both_ways(q::V, data::V, v::V) = begin
        value, tangent = along(q, data, v)
        r, pulled = back(q, data, v)
    end
    p = method(both_ways, [:q => V, :data => V, :v => V], (:value, :tangent, :r, :pulled))
    same_as_julia(p, (Q, Shared(DATA), reverse(Q; dims = 2)), (zeros(3), zeros(3), zeros(2, 3), zeros(2, 3)); named = false, allocates = true)
    m = prepare_nonallocating(p)
    m(Q[:, 1], DATA, Q[:, 2])
    @test !occursin("Julia's own arrays", sprint(show, m))
end

# --- where the call can stand, and what it cannot take ------------------------------

@kernel child(q::V, data::V) = begin
    value, g = slope(q, data)
    out = value + sum(g)
end
@kernel child_in_one(q::V, data::V) = begin
    out = sum(abs2, slope(q, data)[2])
end
# One with a plate is prepared on its own for an arm.
@kernel child_with_plate(q::V, data::V) = begin
    cells = plate(q) do a
        number_slope(a, data)[2]
    end
    out = sum(cells)
end
const SLOPES = (; first = slope, second = ad_value_and_gradient_kernel(number_density, AutoEnzyme(); active = :a, want = :lp))
@testset "a child kernel in an arm or a loop, and a tuple of kernels" begin
    @kernel in_arm(q::V, data::V, on::Bool) = begin
        y = on ? child(q, data) : 0.0
        z = on ? child_in_one(q, data) : 1.0
        x = on ? child_with_plate(q, data) : 2.0
    end
    p = method(in_arm, [:q => V, :data => V, :on => Bool], (:y, :z, :x))
    same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(3), zeros(3), zeros(3)))
    @kernel in_loop(q::V, data::V) = begin
        y = begin
            total = 0.0
            for k in 1:3
                total += child(k .* q, data) + child_in_one(q, data)
            end
            total
        end
        z = sum([child_in_one(q, data) * k for k in 1:2])
    end
    p = method(in_loop, [:q => V, :data => V], (:y, :z))
    same_as_julia(p, (Q, Shared(DATA)), (zeros(3), zeros(3)))
    @kernel of_tuple(q::V, data::V) = begin
        y = SLOPES.first(q, data)[1] + SLOPES.second(q[1], data)[2]
        z = sum([SLOPES.second(q[k], data)[2] for k in 1:2])
    end
    p = method(of_tuple, [:q => V, :data => V], (:y, :z))
    same_as_julia(p, (Q, Shared(DATA)), (zeros(3), zeros(3)))
end

# A child without a derivative, prepared for the arm of a density: its arrays stand in the
# storage of the item, where the derivative finds them.
@kernel child_levels(q::V, a::Float64) = begin
    y = scan(q, Ref(a); init = 0.0) do carry, v, a
        n = a * carry + v
        (n, n)
    end
end
@kernel levels_density(q::V, data::V) = begin
    terms = plate(data, Ref(q)) do d, q
        d > 1.0 ? d * sum(abs2, child_levels(q, d)) : d * q[1]
    end
    lp = -sum(terms) / 2
end
const levels_slope = ad_value_and_gradient_kernel(levels_density, AutoEnzyme(); active = :q, want = :lp)
@testset "a density that calls a child kernel in an arm" begin
    @kernel target(q::V, data::V) = begin
        value, gradient = levels_slope(q, data)
    end
    p = method(target, [:q => V, :data => V], (:value, :gradient))
    m = same_as_julia(p, (Q, Shared(DATA)), (zeros(3), zeros(2, 3)); named = false)
    @test !occursin("Julia's own arrays", sprint(show, m))
    # By hand, for q = (a, b): -(0.5a + 1.5(a^2 + (1.5a + b)^2)) / 2.
    a, b = Q[:, 1]
    value, gradient = prepare_nonallocating(p)(Q[:, 1], DATA)
    @test value ≈ -(0.5a + 1.5 * (a^2 + (1.5a + b)^2)) / 2
    @test gradient ≈ -[0.5 + 1.5 * (2a + 3 * (1.5a + b)), 3 * (1.5a + b)] ./ 2
end

# The code calls such a branch whole, or its condition and then one of its arms.
# A call with keywords, defaults or a splat keeps its form in an arm or a loop, and the child
# binds them when it runs.
@kernel child_with_keywords(q::V, k::Float64 = 2.0; data::V, shift::Float64 = k + 1) = begin
    out = k * slope(q, data)[1] + shift
end
@kernel child_of_one(q::V; data::V, scale::Float64 = 3.0) = begin
    out = scale * child_with_keywords(q; data)
end
@testset "a child kernel with keywords, defaults and a splat" begin
    @kernel in_arm(q::V, data::V, on::Bool) = begin
        y = on ? child_with_keywords(q; data) : 0.0
        z = on ? child_with_keywords(q, 0.5; shift = 4.0, data = data) : 1.0
        x = on ? child_of_one(q; data) : 2.0
        w = child_with_keywords(q; data) + child_of_one(q; data, scale = 2.0)
    end
    p = method(in_arm, [:q => V, :data => V, :on => Bool], (:y, :z, :x, :w))
    m = same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(3), zeros(3), zeros(3), zeros(3)))
    @test (@atomic m.later.callees) === nothing
    lp(q) = -sum(abs2, q .- DATA) / 2
    @test prepare_nonallocating(p)(Q[:, 1], DATA, true).y ≈ 2 * lp(Q[:, 1]) + 3
    @test prepare_nonallocating(p)(Q[:, 1], DATA, true).x ≈ 3 * (2 * lp(Q[:, 1]) + 3)
    @kernel in_loop(q::V, data::V) = begin
        y = begin
            total, both = 0.0, (q, 0.5)
            for k in 1:3
                total += child_with_keywords(both...; data) + child_of_one(k .* q; data)
            end
            total
        end
    end
    p = method(in_loop, [:q => V, :data => V], (:y,))
    same_as_julia(p, (Q, Shared(DATA)), (zeros(3),))
end

@testset "a branch in the cells of a plate" begin
    @kernel by_cell(q::V, data::V, on::Bool) = begin
        x = plate(q) do a
            a > 2 ? number_slope(a, data)[2] : a
        end
        y = plate(q) do a
            on ? number_slope(a, [a, 2.0])[2] : a
        end
        z = plate(q) do a
            a > 2 ? (on && a > 4 ? number_slope(a, [a, 1.0])[2] : sum([a, 1.0])) : a
        end
    end
    wants = (:x, :y, :z)
    p = method(by_cell, [:q => V, :data => V, :on => Bool], wants; types = NamedTuple{wants}((V, V, V)))
    same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(2, 3), zeros(2, 3), zeros(2, 3)))
    # A condition with a name of its own, a sum over a generator that makes an array, and
    # a nested branch below a shared condition.
    @kernel with_names(q::V, data::V, b::Float64, on::Bool) = begin
        y = any(v -> v > 2, q) ? slope(q, data)[1] : 0.0
        z = plate(q) do a
            sum(a * w for w in [0.2, 0.8]; init = 0.0)
        end
        w = plate(q) do a
            on ? (a > 2 ? number_slope(a, data)[2] : b) : 2a
        end
    end
    p = method(with_names, [:q => V, :data => V, :b => Float64, :on => Bool], (:y, :z, :w); types = (; y = Float64, z = V, w = V))
    same_as_julia(p, (Q, Shared(DATA), [10.0, 20.0, 30.0], [true, false, true]), (zeros(3), zeros(2, 3), zeros(2, 3)))
    # Arms that are taken out of their branch whole: they hold a loop.
    @kernel with_loops(q::V, data::V, on::Bool) = begin
        x = plate(q) do a
            on ? begin
                total = 0.0
                for k in 1:2
                    total += number_slope(k * a, data)[2]
                end
                total
            end : begin
                total = 1.0
                for k in 1:2
                    total += sum([a, k])
                end
                total
            end
        end
    end
    p = method(with_loops, [:q => V, :data => V, :on => Bool], (:x,); types = (; x = V))
    same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(2, 3),))
    # Of a branch over bound data each arm has a plate of its own, over its own cells.
    @kernel with_bound(q::V, data::V, y0::V) = begin
        x = plate(q, y0) do a, b
            b > 1 ? number_slope(a, data)[2] * b : a * b
        end
        y = plate(q, y0) do a, b
            b > 1 ? (b > 1.4 ? sum([a, b]) : 2a) : a - b
        end
    end
    @kernel bound_density(q::V, y0::V) = begin
        lp = sum(plate(q, y0) do a, b
            b > 1 ? -b * a^2 : 3a
        end)
    end
    # A plate that only a sum reads becomes a sum per arm. Here the arms' results are joined.
    @kernel joined_density(q::V, y0::V) = begin
        x = plate(q, y0) do a, b
            b > 1 ? -b * a^2 : 3a
        end
        lp = sum(abs2, x)
    end
    y0, q = [0.5, 1.5, 1.2], [i + 3.0 * s for i in 1:3, s in 0:2]
    c = KernelCallee(with_bound; have = (:q,), want = (:x, :y), bound = (; data = DATA, y0))
    p = Procedure(:evaluate; inputs = [:q => V], outputs = (:x, :y), types = (; x = V, y = V), body = [Call((:x, :y), c, (:q,))])
    same_as_julia(p, (q,), (zeros(3, 3), zeros(3, 3)))
    p = Procedure(:evaluate; inputs = [:q => V], outputs = (:lp, :g),
        body = [Call((:lp, :g), External(:slope; inputs = (V,), outputs = (Float64, V)), (:q,))])
    results = (zeros(3), zeros(3, 3))
    for density in (bound_density, joined_density)
        native = ad_value_and_gradient_kernel(density, AutoEnzyme(); active = :q, want = :lp)
        same_as_julia(p, (q,), results; externals = (; slope = DeviceGradient(KernelCallee(density; have = (:q,), want = :lp, bound = (; y0)))),
            ordinary = (; slope = q -> native(q, y0)), named = false)
    end
    @test results[2] ≈ [b > 1 ? 4b^2 * a^3 : 18a for (a, b) in zip(q, repeat(y0, 1, 3))]
    # An arm that is a branch over the item's own values has its own condition and arms.
    @kernel nested_live(q::V, y0::V) = begin
        x = plate(q, y0) do a, b
            b > 1 ? (a > 2 ? 2a : a) : sum([a, 1.0])
        end
        y = plate(q, y0) do a, b
            sum([b, 1.0]) > 2 ? (a > b ? 2a : a) : 0.0
        end
        z = plate(q, y0, q) do a, b, d
            b > 1 ? (d > 2 ? a : sum([a, 1.0])) : 0.0
        end
    end
    c = KernelCallee(nested_live; have = (:q,), want = (:x, :y, :z), bound = (; y0))
    p = Procedure(:evaluate; inputs = [:q => V], outputs = (:x, :y, :z), types = (; x = V, y = V, z = V), body = [Call((:x, :y, :z), c, (:q,))])
    q, results = [1.0 3.0 1.7; 1.4 3.0 1.6; 1.1 3.0 2.5], (zeros(3, 3), zeros(3, 3), zeros(3, 3))
    same_as_julia(p, (q,), results)
    @test all(results .≈ ([2.0 4.0 2.7; 1.4 6.0 1.6; 1.1 6.0 5.0], [0.0 0.0 0.0; 1.4 6.0 3.2; 1.1 6.0 5.0], [0.0 0.0 0.0; 2.4 3.0 2.6; 2.1 3.0 2.5]))
    # A vector with another number of entries than the bound one: the first call fails.
    m, numbers = prepare_device(p, 3; storage = storage_needed(p, q[:, 1])), zeros(Int, 3)
    launch!(m, numbers, results, (q[1:2, :],))
    @test numbers == [1, 1, 1]
end
# A kernel with bound data that a density runs in place, one result stored at binding.
@kernel with_stored(q::V, y0::V) = begin; w = exp.(y0); x::V = q .* w; end
const WITH_STORED = prepare(with_stored; want = (:x, :w), bound = (; y0 = [0.5, 1.5, 1.2]))
@kernel around_stored(q::V) = begin; (x, w) = WITH_STORED(q); lp = sum(x .* w) + sum(abs2, q); end
@testset "a density that runs a kernel with bound data" begin
    p = Procedure(:evaluate; inputs = [:q => V], outputs = (:lp, :g),
        body = [Call((:lp, :g), External(:slope; inputs = (V,), outputs = (Float64, V)), (:q,))])
    native = ad_value_and_gradient_kernel(around_stored, AutoEnzyme(); active = :q, want = :lp)
    q, results = [i + 3.0 * s for i in 1:3, s in 0:2], (zeros(3), zeros(3, 3))
    same_as_julia(p, (q,), results; externals = (; slope = DeviceGradient(KernelCallee(around_stored; want = :lp))),
        ordinary = (; slope = native), named = false)
    @test results[2] ≈ exp.(2 .* [0.5, 1.5, 1.2]) .+ 2 .* q
end
# Those cells' entries of an argument, against the ones that ordinary Julia picks.
@testset "the entries that an arm reads" begin
    numbers = zeros(Int, 40)
    GC.@preserve numbers begin
        arena = ProceduresDevice.Arena((zeros(40), zeros(Int, 20)), ProceduresDevice.OwnCounters{false}(pointer(numbers), 3), 1, 1)
        shared(x) = ProceduresDevice.SharedArray(arena, x)
        picked(x, lanes, n) = ReactiveKernels._lane_entries(arena, x, shared(lanes), Ref(n))
        entries(x) = [x[i] for i in 1:length(x)]
        for n in 0:3, m in 0:3, lanes in unique((Int[], collect(1:n), collect(2:n)))
            x = [10.0 + i for i in 1:m]
            expected = try
                collect(ReactiveKernels._LaneGather()(x, lanes, Ref(n)))
            catch e
                e isa DimensionMismatch || rethrow()
                nothing
            end
            for y in (shared(x), ProceduresDevice.unstored(shared(x)), view(shared([-x x]), :, 2))
                fill!(numbers, 0)
                found = entries(picked(y, lanes, n))
                @test expected === nothing ? numbers[1] == ProceduresDevice.WRONG_SHAPE && isempty(found) :
                    numbers[1] == 0 && found == expected
            end
        end
        # A branch in an arm picks from what the outer one picked, and still of the slot's array.
        outer = picked(shared([1.0, 2.0, 3.0, 4.0]), [1, 2, 4], 4)
        inner = picked(outer, [1, 3], 3)
        @test inner isa ProceduresDevice.Wrapped && entries(inner) == [1.0, 4.0]
        # The arms' results in the order of the cells.
        joined(W, order, parts) = (fill!(numbers, 0); ReactiveKernels._LanesInOrder{W}()(arena, shared(order), map(shared, parts)...))
        for W in (false, true), (order, parts) in (([2, 1, 3], ([1.0], [2.0, 3.0])), ([1, 3, 2], ([1.0, 2.0], [3])),
                ([1, 2], ([1.0, 2.0],)), ([1], ([1.0],)), ([1], ([1.0, 2.0],)), (Int[], (Float64[],)))
            found = entries(joined(W, order, parts))
            @test numbers[1] == 0 && found == ReactiveKernels._LaneAssemble{W}()(order, parts...)
        end
        @test isempty(joined(true, [1, 2, 3], ([1.0],))) && numbers[1] == ProceduresDevice.WRONG_SHAPE
    end
end
@testset "a plate over two arrays" begin
    @kernel both(x::V, y::V) = begin
        cells::V = plate(x, y) do a, b
            a * b
        end
        total = sum(cells)
    end
    p = method(both, [:x => V, :y => V], (:total,))
    x, y = [i + 0.1 * s for i in 1:3, s in 1:3], [2.0, 3.0, 4.0]
    same_as_julia(p, (x, Shared(y)), (zeros(3),))
    same_as_julia(p, (x, Shared([2.0])), (zeros(3),))
    # Two that do not fit are a failure of the first call, for one item an error.
    m, numbers = prepare_device(p, 3; storage = storage_needed(p, x[:, 1], y)), zeros(Int, 3)
    launch!(m, numbers, (zeros(3),), (x, Shared([2.0, 3.0])))
    @test numbers == [1, 1, 1]
    # As in ordinary Julia, also for an elementwise expression.
    @kernel added(x::V, y::V) = begin
        total = sum(x .+ y)
    end
    for q in (p, method(added, [:x => V, :y => V], (:total,)))
        @test_throws DimensionMismatch interpret(q, x[:, 1], [2.0, 3.0])
        @test_throws DimensionMismatch prepare_nonallocating(q)(x[:, 1], [2.0, 3.0])
        @test_throws DimensionMismatch storage_needed(q, x[:, 1], [2.0, 3.0])
    end
    @kernel entry(x::V, n::Int) = begin
        total = 2 * x[n]
    end
    one = prepare_nonallocating(method(entry, [:x => V, :n => Int], (:total,)))
    @test one([1.0, 2.0], 2) == 4.0
    @test_throws ArgumentError one([1.0, 2.0], 3)
end

@kernel cells_with_slope(q::V, y::V, unit::Vector{Int}) = begin
    cells = plate(q, y) do a, b
        number_slope(a, [b, 2b])[2]
    end
end
@testset "a derivative in the cells of a partition" begin
    unit, y = [1, 2, 1, 2], [0.5, 1.0, 1.5, 2.0]
    total = plate_partition(cells_with_slope, :cells; by = :unit, index = :label, name = :total)
    c = KernelCallee(total; have = (:q, :label), want = :total, bound = (; y, unit))
    p = Procedure(:units; inputs = [:q => V, :label => Int], outputs = :total, body = [Call(:total, c, (:q, :label))])
    q = [i + 0.1 * s for i in 1:4, s in 1:3]
    m = same_as_julia(p, (q, [1, 2, 1]), (zeros(3),))
    @test !all(isempty, m.shadows)
end

struct Problem{A}
    y::A
end
# Those that ask for the type of an array get Julia's own, and so say what they say in Julia.
@kernel asking_child(q::V, data::V) = begin
    cells = plate(q) do a
        number_slope(a, data)[2]
    end
    out = q isa Vector ? sum(cells) : -1.0
end
@kernel asking_in_one(q::V, data::V) = begin
    out = q isa Vector ? sum(abs2, slope(q, data)[2]) : -1.0
end
@kernel asking_inside(q::V, p) = begin
    out = p.y isa Vector ? sum(abs2, slope(q, p.y)[2]) : -1.0
end
@kernel asking_for_a_view(q::V, p) = begin
    out = p isa Vector ? sum(abs2, slope(q, p)[2]) : -1.0
end
@kernel asking_for_a_test(q::V, mask) = begin
    out = mask isa Vector ? sum(abs2, slope(q, 1.0 .* mask)[2]) : -1.0
end
@kernel asking_for_an_entry(q::V, list) = begin
    out = list[1] isa Vector ? sum(abs2, slope(q, list[1])[2]) : -1.0
end
@kernel asking_without_slope(q::V) = begin
    out = q isa Vector ? sum(q) : -1.0
end
@kernel asking_deeper(q::V, data::V, on::Bool) = begin
    out = on ? sum(abs2, slope(q, data)[2]) * asking_without_slope(q) : 0.0
end
@kernel asking_in_two_steps(q::V, data::V) = begin
    total = sum(abs2, slope(q, data)[2])
    out = q isa Vector ? total : -1.0
end
@kernel level_1(q::V, data::V, on::Bool) = begin
    out = on ? slope(q, data)[1] + asking_without_slope(q) : 0.0
end
@kernel level_2(q::V, data::V, on::Bool) = begin
    out = on ? slope(q, data)[1] + level_1(q, data, on) + asking_without_slope(q) : 0.0
end
@kernel level_3(q::V, data::V, on::Bool) = begin
    out = on ? slope(q, data)[1] + level_2(q, data, on) + asking_without_slope(q) : 0.0
end
@kernel calls_levels(q::V, data::V, on::Bool) = begin
    out = on ? level_3(q, data, on) : 0.0
end
@kernel joined_in_one(q::V, data::V, list::Vector{V}) = begin
    out = begin
        value = slope(q, data)[1]
        reduce(vcat, list)
    end
end
@kernel joined_child(q::V, data::V, list::Vector{V}) = begin
    cells = plate(q) do a
        number_slope(a, data)[2]
    end
    out = begin
        total = sum(cells)
        reduce(vcat, list)
    end
end
@testset "a child kernel that asks for a type, and one that joins a list" begin
    # A child gets the type that Julia has, where it stands in an expression and also where it
    # becomes a part of the kernel that calls it. Nothing needs Julia's own arrays for that.
    inside(p) = only(p.body).callee
    in_storage(p) = ReactiveKernels._device_binding(inside(p)) isa ReactiveKernels._DeviceKernel
    types(want) = NamedTuple{(want,)}((Float64,))
    @kernel in_arm(q::V, data::V, on::Bool) = begin
        y = on ? asking_child(q, data) : 0.0
        z = on ? asking_in_one(q, data) : 1.0
    end
    for want in (:y, :z)
        p = method(in_arm, [:q => V, :data => V, :on => Bool], want; types = types(want))
        @test in_storage(p) && interpret(p, Q[:, 1], DATA, true) != -1.0
        same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(3),); named = false)
        m = prepare_nonallocating(p)
        m(Q[:, 1], DATA, true)
        @test !occursin("own arrays", sprint(show, m))
        # No run found that the rest of the method needs them too.
        @test (@atomic m.later.callees) === nothing
    end
    # They can ask for one inside another value, and for a view, a test and an entry of a
    # list, which are no `Vector`.
    @kernel inside_arm(q::V, data::V, on::Bool) = begin
        record = on ? asking_inside(q, Problem(data)) : 2.0
        a_view = on ? asking_for_a_view(q, view(data, 1:2)) : 1.0
        a_test = on ? asking_for_a_test(q, data .> 0) : 3.0
        an_entry = on ? asking_for_an_entry(q, [view(data, 1:2)]) : 4.0
        a_list = on ? asking_for_an_entry(q, [view(data, 1:k) for k in 2:2]) : 5.0
    end
    for (want, data) in ((:record, Shared(DATA)), (:record, Q), (:a_view, Q), (:a_test, Q), (:an_entry, Q), (:a_list, Q))
        p = method(inside_arm, [:q => V, :data => V, :on => Bool], want; types = types(want))
        @test in_storage(p) && (interpret(p, Q[:, 1], DATA, true) == -1.0) == (want !== :record)
        # A test can be a `BitArray` in Julia, and a list of views is none of vectors.
        same_as_julia(p, (Q, data, [true, false, true]), (zeros(3),); named = false, allocates = want in (:a_test, :an_entry, :a_list))
    end
    # The same for one that asks through a child of its own, for one of two steps, which become
    # steps of the kernel that calls it, for one that takes no derivative, and in a loop.
    @kernel mixed_arm(q::V, data::V, on::Bool) = begin
        deeper = on ? asking_deeper(q, data, on) : 0.0
        steps = on ? asking_in_two_steps(q, data) : 0.0
        both = on ? asking_in_one(q, data) + asking_without_slope(q) : 0.0
        in_loop = begin
            total = 0.0
            for i in 1:2
                total += i * asking_deeper(q, data, on)
            end
            total
        end
    end
    for want in (:deeper, :steps, :both, :in_loop)
        p = method(mixed_arm, [:q => V, :data => V, :on => Bool], want; types = types(want))
        @test in_storage(p)
        same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(3),); named = false)
    end
    # A step whose code stays ordinary Julia calls the child as it is, without a form of its
    # own, where that has a function with a name inside, or `push!` beside another function.
    @kernel asking_in_code(q::V, data::V, on::Bool) = begin
        local_function = begin
            f(x) = asking_in_one(x, data) + 1.0
            f(q)
        end
        tried = begin
            try
                asking_in_one(q, data)
            catch
                -5.0
            end
        end
        pushed = begin
            found = Float64[]
            push!(found, asking_in_one(q, data))
            sum(map(x -> 2x, found))
        end
        pushed_deeper = begin
            found = Float64[]
            push!(found, asking_deeper(q, data, on))
            sum(map(x -> 2x, found))
        end
        lifted = begin
            f = x -> asking_in_one(x, data) + 1.0
            f(q)
        end
    end
    for (want, alone) in ((:local_function, false), (:tried, true), (:pushed, false), (:pushed_deeper, false), (:lifted, true))
        p = method(asking_in_code, [:q => V, :data => V, :on => Bool], want; types = types(want))
        @test in_storage(p) == alone
        same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(3),); named = false, allocates = !alone)
    end
    # The form of a child in a child is made once. Made again for every kernel around it,
    # one more level took several times as long.
    p = method(calls_levels, [:q => V, :data => V, :on => Bool], :out; types = types(:out))
    @test in_storage(p)
    same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(3),); named = false, allocates = true)
    known = IdDict{Any,Any}()
    ReactiveKernels._DeviceKernel(KernelCallee(calls_levels; want = :out).prepared, known)
    # The three levels and what the first asks.
    @test count(k -> k isa Tuple && first(k) isa ReactiveKernels._KernelSourceOp, keys(known)) == 4
    # The gradient of a kernel that calls such a one is ordinary Julia's.
    @kernel calls_asking(q::V, data::V, on::Bool) = begin
        out = on ? asking_in_one(q, data) : 0.0
    end
    asked = ad_value_and_gradient_kernel(calls_asking, AutoEnzyme(); active = :q, want = :out)
    @test ReactiveKernels._slot_derivative(asked) isa ReactiveKernels._JuliaDerivative
    @test_throws "first derivatives only" DeviceGradient(KernelCallee(asking_in_one; have = (:q, :data), want = :out))
    # One that takes no derivative has a gradient, as before.
    @kernel asking(q::V) = begin
        lp = q isa Vector ? -sum(abs2, q) : 0.0
    end
    p = Procedure(:evaluate; inputs = [:q => V], outputs = (:value, :g),
        body = [Call((:value, :g), External(:asked; inputs = (V,), outputs = (Float64, V)), :q)])
    m = prepare_nonallocating(p; externals = (; asked = DeviceGradient(asking)))
    @test m(DATA).value ≈ -sum(abs2, DATA) && m(DATA).g ≈ -2 .* DATA
    # The caller writes into the joined list, which leaves the list as it is.
    @kernel writes(q::V, data::V) = begin
        y = begin
            list = [k .* q for k in 1:1]
            joined, other = joined_child(q, data, list), joined_in_one(q, data, list)
            joined[1] = 100.0
            other[1] = 1000.0
            list[1][1] + joined[1] + joined[2] + other[1]
        end
    end
    p = method(writes, [:q => V, :data => V], :y; types = (; y = Float64))
    @test interpret(p, Q[:, 1], DATA) ≈ 1105.0
    same_as_julia(p, (Q, Shared(DATA)), (zeros(3),); named = false)
end

# Prepared kernels that the code of another one reaches in every way there is.
const PREPARED_IN_ONE = KernelCallee(asking_in_one).prepared
const PREPARED_WITHOUT_SLOPE = KernelCallee(asking_without_slope).prepared
const PREPARED_KERNELS = (PREPARED_IN_ONE, PREPARED_WITHOUT_SLOPE)
struct HoldsKernel{F}
    f::F
    scale::Float64
end
const HOLDS_IN_ONE = HoldsKernel(PREPARED_IN_ONE, 2.0)
const HOLDS_DEEPER = HoldsKernel((; inner = HoldsKernel(PREPARED_WITHOUT_SLOPE, 1.0)), 1.0)
const HOLDS_AUTHORED = HoldsKernel(asking_without_slope, 1.0)
const IN_VECTOR, IN_DICTIONARY, IN_REFERENCE = [PREPARED_WITHOUT_SLOPE], Dict(:a => PREPARED_WITHOUT_SLOPE), Ref(PREPARED_WITHOUT_SLOPE)
module AskingKernels
    using ..ReactiveKernels
    const OF_ANOTHER_MODULE = KernelCallee(@kernel asks(q::Vector{Float64}) = begin
        out = q isa Vector ? sum(q) : -1.0
    end).prepared
end
calls_prepared(q) = PREPARED_WITHOUT_SLOPE(q)
# One that names the value that holds it, and values that hold each other.
mutable struct NamesItself
    f::Any
    scale::Float64
end
const NAMES_ITSELF = NamesItself(nothing, 2.0)
@kernel names_itself(q::V) = begin
    out = NAMES_ITSELF.scale * sum(q)
end
NAMES_ITSELF.f = KernelCallee(names_itself).prepared
@kernel gives_its_argument(q::V, data::V) = begin
    out = q isa Vector ? q : slope(q, data)[2]
end
@kernel gives_of_a_tuple(p, data::V) = begin
    out = p[1] isa Vector ? p[1] : slope(p[1], data)[2]
end
@testset "a kernel that asks for a type, however the code reaches it" begin
    in_storage(p) = ReactiveKernels._device_binding(only(p.body).callee) isa ReactiveKernels._DeviceKernel
    function checked(kernel, wants...)
        for want in wants
            p = method(kernel, [:q => V, :data => V, :on => Bool], want; types = NamedTuple{(want,)}((Float64,)))
            same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(3),); named = false, allocates = true)
        end
    end
    @kernel by_name(q::V, data::V, on::Bool) = begin
        in_loop = begin
            total = 0.0
            for i in 1:2
                total += PREPARED_WITHOUT_SLOPE(i .* q)
            end
            total
        end
        in_function = sum(map(x -> PREPARED_WITHOUT_SLOPE([x, x]), q))
        in_named_function = begin
            f(x) = PREPARED_IN_ONE(x, data) + 1.0
            f(q)
        end
        tried = begin
            try
                PREPARED_IN_ONE(q, data)
            catch
                -5.0
            end
        end
        of_a_module = AskingKernels.OF_ANOTHER_MODULE(q)
        of_a_function = calls_prepared(q)
        itself::Float64 = on ? NAMES_ITSELF.f(q) : 0.0
    end
    checked(by_name, :in_loop, :in_function, :in_named_function, :tried, :of_a_module, :of_a_function, :itself)
    @kernel in_values(q::V, data::V, on::Bool) = begin
        first_of_two = on ? PREPARED_KERNELS[1](q, data) : 0.0
        second_of_two = on ? PREPARED_KERNELS[2](q) : 0.0
        held = on ? HOLDS_IN_ONE.f(q, data) : 0.0
        held_deeper = on ? HOLDS_DEEPER.f.inner.f(q) : 0.0
        held_authored::Float64 = HOLDS_AUTHORED.f(q)
        in_vector = IN_VECTOR[1](q)
        in_dictionary = IN_DICTIONARY[:a](q)
        in_reference = IN_REFERENCE[](q)
        # The kernel beside this number is not called.
        only_a_number = HOLDS_IN_ONE.scale * sum(q)
    end
    checked(in_values, :first_of_two, :second_of_two, :held, :held_deeper, :held_authored, :in_vector, :in_dictionary, :in_reference, :only_a_number)
    @test in_storage(method(in_values, [:q => V, :data => V, :on => Bool], :only_a_number; types = (; only_a_number = Float64)))
    # Bound data that hold one.
    @kernel from_data(q::V, model) = begin
        out = model.f(q) + sum(model.f(k .* q) for k in 1:2)
    end
    c = KernelCallee(from_data; have = (:q,), want = :out, bound = (; model = (; f = PREPARED_WITHOUT_SLOPE)))
    same_as_julia(Procedure(:bound; inputs = [:q => V], outputs = :out, types = (; out = Float64), body = [Call(:out, c, (:q,))]), (Q,), (zeros(3),); named = false, allocates = true)
    # A variable, a function, a keyword or a field of the same name is no kernel.
    @kernel own_name(q::V, data::V, on::Bool) = begin
        variable = begin
            PREPARED_WITHOUT_SLOPE = 2.0
            PREPARED_WITHOUT_SLOPE * sum(k .* q for k in 1:2)[1]
        end
        its_function = begin
            PREPARED_WITHOUT_SLOPE(x) = 2 * sum(x)
            PREPARED_WITHOUT_SLOPE(q)
        end
        field = (; PREPARED_WITHOUT_SLOPE = 2.0).PREPARED_WITHOUT_SLOPE * sum(q)
    end
    checked(own_name, :variable, :its_function, :field)
    # The array that such a kernel was given and gives back is one array, not two.
    @kernel one_array(q::V, data::V, on::Bool) = begin
        writes_result = begin
            x = 2 .* q
            r = gives_its_argument(x, data)
            r[1] = 100.0
            x[1] + r[1]
        end
        writes_argument = begin
            x = 2 .* q
            r = gives_its_argument(x, data)
            x[1] = 100.0
            r[1] + r[2]
        end
        of_a_tuple = begin
            x = 2 .* q
            r = gives_of_a_tuple((x, 1.0), data)
            r[1] = 100.0
            x[1] + r[2]
        end
    end
    checked(one_array, :writes_result, :writes_argument, :of_a_tuple)
    # In the cells of a partition.
    @kernel asking_cells(q::V, y::V, unit::Vector{Int}) = begin
        cells = plate(q, y) do a, b
            asking_in_one([a, b], [b, 2b])
        end
    end
    unit, y = [1, 2, 1, 2], [0.5, 1.0, 1.5, 2.0]
    per_unit = plate_partition(asking_cells, :cells; by = :unit, index = :label, name = :total)
    c = KernelCallee(per_unit; have = (:q, :label), want = :total, bound = (; y, unit))
    p = Procedure(:units; inputs = [:q => V, :label => Int], outputs = :total, body = [Call(:total, c, (:q, :label))])
    same_as_julia(p, ([i + 0.1s for i in 1:4, s in 1:3], [1, 2, 1]), (zeros(3),); named = false, allocates = true)
end

# The questions themselves. Each kernel is behind a reference, where no search before a run sees it.
const ALSO_A_VECTOR = Vector{Float64}
@kernel asks_a_union(q::V) = begin; out = q isa Union{Nothing,Vector{Float64}} ? 1.0 : 0.0; end
@kernel asks_an_array(q::V) = begin; out = (q isa Array) + 2 * (q isa AbstractVector) + 4 * (q isa Matrix); end
@kernel asks_a_view(q::V) = begin; w = view(q, 1:1); out = (w isa Vector) + 2 * (w isa SubArray{Float64,1,Vector{Float64}}); end
@kernel asks_a_transpose(q::V) = begin; w = q'; out = (w isa Matrix) + 2 * (w isa LinearAlgebra.Adjoint{Float64,Vector{Float64}}); end
@kernel asks_a_tuple(q::V) = begin; w = (q, 1); out = (w isa Tuple{Vector{Float64},Int}) + 2 * (w isa Tuple); end
@kernel asks_two_types(q::V) = begin; w = 2 .* q; out = (typeof(q) == typeof(w)) + 2 * (typeof(q) === Vector{Float64}) + 4 * (typeof(w) != Vector{Float64}); end
@kernel asks_a_bound(q::V) = begin; out = (typeof(q) <: Vector) + 2 * (Matrix{Float64} >: typeof(q)); end
@kernel asks_a_mask(q::V) = begin; w = q .> 2; out = (w isa AbstractVector{Bool}) + 2 * (w isa BitVector); end
@kernel asks_by_a_name(q::V) = begin; out = (q isa ALSO_A_VECTOR) + 2 * (typeof(q) == ALSO_A_VECTOR); end
@kernel asks_with_a_value(q::V, T) = begin; out = (q isa T) + 2 * (typeof(q) == T); end
@kernel asks_with_a_local(q::V) = begin; T = Vector{Float64}; out = (q isa T) + 2 * (typeof(q) == T); end
@kernel asks_of_each(q::V) = begin; out = sum(isa.((q, 1.0), Vector)) + 2 * any(x -> isa(x, Vector), (1.0, q)); end
@kernel asks_one_vector(q::V) = begin; out = q isa Vector ? sum(q) : -1.0; end
@traceable calls_an_asking_kernel(q) = asks_one_vector(q) + sum(zeros(2))
@traceable calls_a_comparing_kernel(q) = asks_two_types(q) + sum(zeros(2))
@traceable asks_for_a_vector(q) = (q isa Vector ? 1.0 : -1.0) + sum(zeros(2))
@traceable calls_one_that_asks(q) = asks_for_a_vector(2 .* q) + sum(ones(2))
@traceable asks_after_steps(q, n) = n == 0 ? asks_for_a_vector(q) + sum(q) : asks_after_steps(2 .* q, n - 1)
struct LinkedList
    value::Float64
    next::Union{Nothing,LinkedList}
end
@kernel asks_with_a_list(q::V, l) = begin; out = q isa Vector ? sum(q) * l.value : -1.0; end
const ASKS_WITH_A_LIST, LINKED = Ref{Any}(KernelCallee(asks_with_a_list).prepared), LinkedList(2.0, LinkedList(3.0, nothing))
@traceable catches_an_error(q) = try; only_a_vector(q) + sum(zeros(2)); catch; -5.0; end
only_a_vector(q::Vector) = sum(q)
@traceable asks_for_a_number(q, x::T) where {T} = (z = zeros(T, 2); z[1] = x isa T ? x : -1.0; sum(z) + sum(q))
const ASKS = map(k -> KernelCallee(k).prepared, (asks_a_union, asks_an_array, asks_a_view, asks_a_transpose, asks_a_tuple, asks_two_types,
    asks_a_bound, asks_a_mask, asks_by_a_name, asks_with_a_local, asks_of_each))
const ASKS_BEHIND = map(f -> Ref{Any}(f), ASKS)
const ASKS_WITH_A_VALUE = Ref{Any}(KernelCallee(asks_with_a_value).prepared)
@kernel scaled_sum(q::V, k::Float64 = 2.0; data::V, shift::Float64 = k + 1) = begin
    out = k * sum(q .* data) + shift
end
@testset "a keyword of a child kernel takes an array of the method" begin
    @kernel with_keywords(q::V, data::V, on::Bool) = begin
        in_an_arm = on ? scaled_sum(q; data) : 0.0
        at_once = scaled_sum(q; data) + scaled_sum(2 .* q, 3.0; data = data .+ 1, shift = 1.0)
        in_a_loop = begin
            total = 0.0
            for i in 1:2
                total += scaled_sum(i .* q; data)
            end
            total
        end
    end
    for want in (:in_an_arm, :at_once, :in_a_loop)
        same_as_julia(method(with_keywords, [:q => V, :data => V, :on => Bool], want), (Q, Shared(DATA), [true, false, true]), (zeros(3),); named = false)
    end
    # Another type is refused as before.
    @kernel gives_a_matrix(q::V, on::Bool) = begin
        out = on ? scaled_sum(q; data = [q q]) : 0.0
    end
    @test_throws TypeError prepare(gives_a_matrix; have = (:q, :on), want = :out)([1.0, 2.0], true)
end

# In a density, whose arrays are not stored: a view, a view of one, types that steps keep, and data
# that are no `Array`.
@kernel density_of_view(q::V) = begin; lp = view(q, 1:2) isa SubArray ? sum(abs2, q) : sum(q); end
@kernel density_of_views(q::V) = begin; lp = parent(view(view(q, 1:2), 1:1)) isa Vector ? sum(abs2, q) : sum(q); end
@kernel density_of_types(q::V) = begin
    part = typeof(view(q, 1:2))
    whole = typeof(q)
    lp = part == whole ? sum(q) : sum(abs2, q)
end
@kernel density_of_data(q::V, data) = begin
    lp = (data isa Vector ? 1.0 : 2.0) * sum(abs2, q) + (typeof(data) == typeof(q) ? 1.0 : 3.0) * sum(q)
end
@kernel density_with_another(q::V, w::V) = begin; lp = (w isa Vector ? 1.0 : 2.0) * sum(abs2, q) + sum(w); end
@kernel density_with_a_number(q::V, w::V) = begin; lp = one(typeof(q[1])) * sum(abs2, q) + sum(w); end
@testset "questions in a density about arrays that are no `Array` in Julia" begin
    gradient_of(k; kw...) = ad_value_and_gradient_kernel(k, AutoEnzyme(); active = :q, want = :lp, kw...)
    for k in (density_of_view, density_of_views, density_of_types)
        g = gradient_of(k)
        @kernel with_slope(q::V) = begin
            both = g(q)
            out::Float64 = both[1] + 10 * sum(both[2])
        end
        p = method(with_slope, [:q => V], :out; types = (; out = Float64))
        q = Q[:, 1]
        @test interpret(p, q) == sum(abs2, q) + 20 * sum(q)
        same_as_julia(p, (Q,), (zeros(3),); named = false, allocates = true)
    end
    # What a second array is, and a question that is about a number.
    for k in (density_with_another, density_with_a_number)
        g = gradient_of(k)
        @kernel with_another(q::V, w::V) = begin
            both = g(q, w)
            out::Float64 = both[1] + 10 * sum(both[2])
        end
        p = method(with_another, [:q => V, :w => V], :out; types = (; out = Float64))
        @test interpret(p, Q[:, 1], DATA) == sum(abs2, Q[:, 1]) + sum(DATA) + 20 * sum(Q[:, 1])
        same_as_julia(p, (Q, Shared(DATA)), (zeros(3),); named = false, allocates = k === density_with_another)
    end
    g = gradient_of(density_of_data)
    @kernel with_data(q::V, data) = begin
        both = g(q, data)
        out::Float64 = both[1] + 10 * sum(both[2])
    end
    for data in (DATA, view(DATA, 1:2), LinearAlgebra.Symmetric([1.0 2.0; 2.0 3.0]))
        c = KernelCallee(with_data; have = (:q,), want = :out, bound = (; data))
        p = Procedure(:evaluate; inputs = [:q => V], outputs = (:out,), types = (; out = Float64), body = [Call(:out, c, (:q,))])
        a, b = data isa Vector ? (1.0, 1.0) : (2.0, 3.0)
        q = Q[:, 1]
        @test interpret(p, q) == a * sum(abs2, q) + b * sum(q) + 10 * (2a * sum(q) + 2b)
        same_as_julia(p, (Q,), (zeros(3),); named = false, allocates = true)
    end
end

@testset "questions for the type of an array give Julia's answer in storage" begin
    @kernel by_position(q::V, k::Int) = begin
        out::Float64 = ASKS_BEHIND[k][](q)
    end
    p = method(by_position, [:q => V, :k => Int], :out; types = (; out = Float64))
    m = prepare_nonallocating(p)
    @testset "question $k" for k in eachindex(ASKS)
        @test interpret(p, Q[:, 1], k) == m(Q[:, 1], k) == ASKS[k](Q[:, 1])
    end
    @kernel with_a_value(q::V) = begin
        out::Float64 = ASKS_WITH_A_VALUE[](q, Vector{Float64}) + 10 * ASKS_WITH_A_VALUE[](q, Matrix{Float64})
    end
    @test prepare_nonallocating(method(with_a_value, [:q => V], :out; types = (; out = Float64)))(Q[:, 1]) == 3.0
    # In functions whose source is kept, by themselves or in the code of a kernel they call.
    @kernel in_functions(q::V, data::V, on::Bool) = begin
        of_a_kernel::Float64 = calls_an_asking_kernel(q)
        of_code::Float64 = calls_a_comparing_kernel(q)
        its_own::Float64 = asks_for_a_vector(q)
        one_calls_another::Float64 = calls_one_that_asks(q)
        calls_itself::Float64 = asks_after_steps(q, 3)
        its_catch::Float64 = catches_an_error(q)
        of_numbers::Float64 = asks_for_a_number(q, 1.5)
    end
    for want in (:of_a_kernel, :of_code, :its_own, :one_calls_another, :calls_itself, :its_catch, :of_numbers)
        p = method(in_functions, [:q => V, :data => V, :on => Bool], want; types = NamedTuple{(want,)}((Float64,)))
        same_as_julia(p, (Q, Shared(DATA), [true, false, true]), (zeros(3),); named = false, allocates = true)
    end
    # The search ends for the type of a value that holds one of its own type.
    @kernel with_a_list(q::V, data::V, on::Bool) = begin
        out::Float64 = ASKS_WITH_A_LIST[](q, LINKED)
    end
    same_as_julia(method(with_a_list, [:q => V, :data => V, :on => Bool], :out; types = (; out = Float64)), (Q, Shared(DATA), [true, false, true]), (zeros(3),); named = false, allocates = true)
    # Julia knows the type after the question as it does after a plain `isa`.
    @kernel may_be_missing(q::Union{Nothing,Vector{Float64}}) = begin
        out = q isa Vector ? sum(q) : 0.0
    end
    f = prepare(may_be_missing; have = (:q,), want = :out)
    @test only(Base.return_types(f, (Union{Nothing,Vector{Float64}},))) === Float64
    @test f([1.0, 2.0]) == 3.0 && f(nothing) == 0.0
end

# The `catch` of the code gets no error that an array has only in a slot, as that of a function for
# a `Vector`: the run starts again with Julia's own arrays, and gives what Julia gives.
only_a_ref(r::Base.RefValue{V}) = sum(r[])
@traceable tries_a_vector(q) = try; only_a_vector(q); catch; -5.0; end
@traceable tries_after_steps(q, n) = n == 0 ? tries_a_vector(q) : tries_after_steps(q, n - 1)
@traceable tries_in_a_loop(q) = (s = 0.0; for k in 1:2; s += try; only_a_vector(k .* q); catch; -5.0; end; end; s)
@kernel tries(q::V) = begin
    a_vector = begin; try; only_a_vector(q); catch; -5.0; end; end
    by_its_type = begin; try; only_a_vector(2 .* q); catch e; e isa MethodError ? -5.0 : rethrow(); end; end
    a_longer_one = begin; try; sum(push!(copy(q), 1.0)); catch; -5.0; end; end
    within_another = begin; try; try; only_a_vector(q); catch e; error("another"); end; catch; -5.0; end; end
    with_a_function = begin; try; sum(map(x -> only_a_vector([x, x]), q)); catch; -5.0; end; end
    bare::Float64 = try only_a_vector(q) catch; -5.0 end
    named::Float64 = try only_a_vector(q) catch e; e isa MethodError ? -5.0 : -6.0 end
    assigned::Float64 = begin; e = 2.0; y = try only_a_vector(e .* q) catch e; -5.0 end; e isa Float64 ? y : -7.0; end
    of_a_symmetric::Float64 = try sum(LinearAlgebra.eigvals(LinearAlgebra.Symmetric(q * q'))) catch; -5.0 end
    held::Float64 = try only_a_ref(Ref(q)) catch; -5.0 end
    by_its_address::Float64 = try unsafe_load(pointer(q)) catch; -5.0 end
    in_a_function::Float64 = tries_a_vector(q)
    in_a_loop::Float64 = tries_in_a_loop(q)
    after_steps::Float64 = tries_after_steps(q, 2)
end
@kernel catches_its_own(q::V) = begin
    its_own = begin; try; q[1] > 1.5 ? error("its own") : sum(2 .* q); catch; sum(q); end; end
    the_same_name::Float64 = begin; e = 2.0; y = try; q[1] > -1.0e9 ? error("its own") : 1.0; catch e; -5.0; end; e isa Float64 ? y : y - 2.0; end
    its_type = begin; try; q isa Vector ? sum(q) : -1.0; catch; -5.0; end; end
    at_last = begin; try; sum(2 .* q); finally; nothing; end; end
end
@testset "an error that only a slot gives passes a `catch`" begin
    @testset "$want" for want in (:a_vector, :by_its_type, :a_longer_one, :within_another, :with_a_function, :bare, :named, :assigned, :of_a_symmetric, :held, :by_its_address, :in_a_function, :in_a_loop, :after_steps)
        same_as_julia(method(tries, [:q => V], want; types = NamedTuple{(want,)}((Float64,))), (Q,), (zeros(3),); named = false, allocates = true)
    end
    # An error of its own takes storage for what it says.
    @testset "$want" for want in (:its_own, :the_same_name, :its_type, :at_last)
        same_as_julia(method(catches_its_own, [:q => V], want; types = NamedTuple{(want,)}((Float64,))), (Q,), (zeros(3),); named = false, allocates = want in (:its_own, :the_same_name))
    end
end

# A `@traceable` function that asks for a type, by every way to call it, and a list of views, which
# is none of vectors in Julia.
@traceable tells(x) = x isa Vector ? 1.0 : 2.0
@traceable tells_by_keyword(; x) = x isa Vector ? 1.0 : 2.0
@traceable calls_by_keyword(x) = tells_by_keyword(; x) + 1.0
@traceable sums_by_keyword(; x) = sum(x)
@traceable applied(f, x) = f(x)
@traceable entry_type(x::AbstractVector{T}) where {T} = sum(x; init = zero(T))
const TELLS = (tells,)
@kernel tells_of_first(list) = begin; out = (list[1] isa Vector ? 1.0 : 2.0) + sum(list[1]); end
@kernel told_in_storage(q::V) = begin
    called::Float64 = tells(q)
    of_a_view::Float64 = tells(view(q, 1:2))
    of_arrays::Float64 = tells_of_first([q[1:k] for k in 1:2])
    asks_nothing::Float64 = sums_by_keyword(; x = q) + applied(sum, q)
    only_its_entries::Float64 = applied(entry_type, q)
    no_question::Float64 = sum(sum, [view(q, 1:k) for k in 1:2])
end
# The list allocates, also without a question.
@kernel told_of_a_list(q::V) = begin
    mapped::Float64 = sum(map(tells, [q, q]))
    in_a_broadcast::Float64 = sum(tells.([q, q]))
    summed::Float64 = sum(tells, [q, q])
end
@kernel told_with_julias(q::V) = begin
    by_keyword::Float64 = tells_by_keyword(; x = q)
    within_another::Float64 = calls_by_keyword(q)
    given::Float64 = applied(tells, q)
    held::Float64 = TELLS[1](q)
    by_another_name::Float64 = begin; f = tells; f(q); end
    composed::Float64 = (sqrt ∘ tells)(q)
    pushed::Float64 = begin; found = Float64[]; push!(found, tells(q)); sum(map(x -> 2x, found)); end
    of_views::Float64 = tells_of_first([view(q, 1:k) for k in 1:2])
    of_views_here::Float64 = begin; list = [view(q, 1:k) for k in 1:2]; list isa Vector{V} ? 1.0 : 2.0; end
end
@testset "a function that asks for a type, however it is called" begin
    for (k, wants, allocates) in ((told_in_storage, (:called, :of_a_view, :of_arrays, :asks_nothing, :only_its_entries, :no_question), false), (told_of_a_list, (:mapped, :in_a_broadcast, :summed), true),
            (told_with_julias, (:by_keyword, :within_another, :given, :held, :by_another_name, :composed, :pushed, :of_views, :of_views_here), true))
        @testset "$want" for want in wants
            same_as_julia(method(k, [:q => V], want; types = NamedTuple{(want,)}((Float64,))), (Q,), (zeros(3),); named = false, allocates)
        end
    end
end

# A type that something holds, or that the code computes, in a question.
const HOLDS_A_TYPE = (; T = Vector)
module HoldsAType; const T = Vector; end
@kernel holds_two(q::V, data::V) = begin; out = begin; S = typeof(q); T = typeof(data); S == T ? 1.0 : -1.0; end; end
@kernel holds_ports(q::V, data::V) = begin; S = typeof(q); T = typeof(data); out = S === T ? 1.0 : -1.0; end
@kernel holds_a_test(q::V, data::V) = begin; S = typeof(q); T = typeof(data); same = S == T; out = same ? 1.0 : -1.0; end
@kernel holds_a_port(q::V, data::V) = begin; T = typeof(data); is = isa(q, T); out = is ? 1.0 : -1.0; end
@kernel holds_a_bound(q::V, data::V) = begin; out = begin; T = Vector{Float64}; S = typeof(q); S <: T ? 1.0 : -1.0; end; end
@kernel holds_in_a_tuple(q::V, data::V) = begin; out = begin; ks = (Vector, Matrix); q isa ks[1] ? 1.0 : -1.0; end; end
@kernel holds_in_a_constant(q::V, data::V) = begin; out = q isa HOLDS_A_TYPE.T ? 1.0 : -1.0; end
@kernel holds_in_a_module(q::V, data::V) = begin; out = q isa HoldsAType.T ? 1.0 : -1.0; end
@kernel holds_one_of_two(q::V, data::V) = begin; out = q isa (length(q) > 1 ? Vector : Matrix) ? 1.0 : -1.0; end
@kernel holds_a_value(q::V, data::V) = begin; out = begin; p = (; x = data); typeof(q) == typeof(p.x) ? 1.0 : -1.0; end; end
@kernel holds_a_function(q::V, data::V) = begin; out = begin; is(x, K) = x isa K; is(q, Vector) ? 1.0 : -1.0; end; end
@kernel holds_methods(q::V, data::V) = begin; out = begin; kind(x::Vector) = 1.0; kind(x) = -1.0; kind(q); end; end
@kernel is_among(q::V, data::V) = begin; out = typeof(q) in (Vector{Float64}, Matrix{Float64}) ? 1.0 : -1.0; end
@kernel is_equal(q::V, data::V) = begin; out = isequal(typeof(q), Vector{Float64}) ? 1.0 : -1.0; end
# None of these asks about an array.
@kernel compares_entries(q::V, data::V) = begin; out = begin; T = eltype(q); s = 0.0; for x in q; s += x isa T ? x : zero(T); end; s; end; end
@kernel compares_one(q::V, data::V) = begin; T = eltype(q); out = q[1] isa T ? sum(q) : 0.0; end
@kernel compares_numbers(q::V, data::V) = begin; m = length(data); n = 2; out = typeof(m) == Int && typeof(n) == typeof(m) ? sum(q) : 0.0; end
@kernel compares_values(q::V, data::V) = begin; out = begin; s = 0.0; for i in eachindex(q); s += q[i] == data[i] || i in (1, 2) ? q[i] : 0.0; end; s; end; end
@kernel has_methods(q::V, data::V) = begin; out = begin; f(x::Float64) = 2x; f(x::Int) = x; f(q[1]) + f(2); end; end
@kernel takes_a_keyword(q::V, data::V) = begin; out = data[1] > 0 ? scaled_sum(q; data) : 0.0; end
# A kernel that a value without a type holds, and what it is given.
@kernel asks_for_a_list(x) = begin; out = x isa Vector{Vector{Float64}} ? 1 + sum(x[1]) : 2.0; end
@kernel asks_for_an_entry(x) = begin; out = x[1] isa Vector ? sum(x[1]) : -1.0; end
@kernel asks_for_a_held(x) = begin; out = x[] isa Vector ? sum(x[]) : -1.0; end
@kernel asks_for_a_named(x) = begin; out = x[:q] isa Vector ? sum(x[:q]) : -1.0; end
@kernel asks_for_it(x) = begin; out = x isa Vector ? sum(x) : -1.0; end
const ASKS_OF = map(k -> Ref{Any}(KernelCallee(k).prepared), (; list = asks_for_a_list, entry = asks_for_an_entry, held = asks_for_a_held, named = asks_for_a_named, it = asks_for_it))
@kernel given_a_list(q::V, data::V) = begin; out::Float64 = ASKS_OF.list[]([q, data]); end
@kernel given_any(q::V, data::V) = begin; out::Float64 = ASKS_OF.entry[](Any[q]); end
@kernel given_abstract(q::V, data::V) = begin; out::Float64 = ASKS_OF.entry[](AbstractVector{Float64}[q]); end
@kernel given_a_reference(q::V, data::V) = begin; out::Float64 = ASKS_OF.held[](Ref{Any}(q)); end
@kernel given_a_dictionary(q::V, data::V) = begin; out::Float64 = ASKS_OF.named[](Dict{Symbol,Any}(:q => q)); end
@kernel given_data(q::V, data::V) = begin; out::Float64 = ASKS_OF.it[](data); end
@traceable first_two_numbers(x) = x[1] isa eltype(x) ? sum(2 .* x) : 0.0
@kernel asks_of_a_number(q::V, T) = begin; out = begin; s = 0.0; for x in q; s += x isa T ? x : 0.0; end; s; end; end
@kernel tries_a_number(q::V, T) = begin; out = try; log(q[1]); catch; 0.0; end; end
@kernel asks_of_an_array(q::V, T) = begin; out = q isa Vector ? sum(q) : -1.0; end
@kernel asks_of_two_numbers(q::V, T) = begin; out = first_two_numbers(q); end
@kernel hands_a_keyword(q::V, T) = begin; out = q[1] > 0 ? scaled_sum(q; data = 2 .* q) : 0.0; end
@kernel calls_the_bound(q::V, f) = begin; out::Float64 = f.a(q, Float64); end
# A keyword that is an array, handed on by another kernel, a function and one in the bound data.
@kernel scaled_by_another(q::V, data::V) = begin; out = data[1] > 0 ? scaled_sum(q; data) : 0.0; end
@kernel keyword_two_deep(q::V, data::V) = begin; out = data[1] > 0 ? scaled_by_another(q, data) + 1 : 0.0; end
@traceable keyword_in_a_function(q, data) = sum(2 .* q) + scaled_sum(q; data)
@kernel keyword_by_a_function(q::V, data::V) = begin; out = keyword_in_a_function(q, data); end
const SCALED_BY = Ref{Any}(KernelCallee(scaled_by_another).prepared)
@kernel keyword_by_a_reference(q::V, data::V) = begin; out::Float64 = SCALED_BY[](q, data); end
# The same question outside of a method: every call of a prepared kernel asks whether it was
# given an array of one. What the type of an input says about that costs nothing.
const WithMissing = Vector{Union{Missing,Float64}}
struct PerhapsWeighted
    y::V
    w::Union{Nothing,V}
end
mutable struct LinkedPart
    a::V
    next::Union{LinkedPart,Nothing}
end
struct WithFunction
    a::V
    f::Function
end
@noinline total_of(x::WithMissing) = sum(skipmissing(x))::Float64
@noinline total_of(x::PerhapsWeighted) = (w = x.w; w === nothing ? sum(x.y) : sum(x.y .* w))::Float64
@noinline total_of(x::Union{LinkedPart,WithFunction}) = x.a[1]
# Each of its fields `next` names a larger type of the same name.
struct GrownPart{T}
    a::T
    next::Union{Nothing,GrownPart{Vector{T}}}
end
@noinline total_of(x::GrownPart{V}) = x.a[1]
@noinline total_of(x::Vector{Any}) = x[1]::Float64
@noinline total_of(x::Dict{Symbol,Any}) = x[:a]::Float64
# Of declared types: the check of type stability goes through the calls only where it knows them.
const OUTSIDE = Dict{Any,Any}()
for (k, T) in enumerate((WithMissing, PerhapsWeighted, LinkedPart, WithFunction, GrownPart{V}, Vector{Any}, Dict{Symbol,Any})), asks in (true, false)
    name = Symbol(:outside_, k, asks ? :_asks : :_asks_nothing)
    factor = asks ? :(y isa Vector{Float64} ? y[1] : -1.0) : :(y[1])
    @eval @kernel $name(x::$T, y::V) = begin; out::Float64 = total_of(x) * $factor; end
    OUTSIDE[(T, asks)] = @eval $name
end
@testset "a question of a kernel that no method calls" begin
    y = [2.0, 3.0]
    said = (WithMissing([1.0, missing, 2.0]), PerhapsWeighted(y, nothing), PerhapsWeighted(y, y), LinkedPart(y, LinkedPart(y, nothing)))
    not_said = (WithFunction(y, sin), GrownPart(y, GrownPart([y], nothing)), Any[1.0, y, "a"], Dict{Symbol,Any}(:a => 1.0, :b => y))
    @test all(x -> ReactiveKernels._holds_none(typeof(x)), said)
    @test !any(x -> ReactiveKernels._holds_none(typeof(x)), not_said)
    # Many types side by side are no reason to look at the values.
    @test ReactiveKernels._holds_none(Tuple{(Tuple{Val{k},V} for k in 1:200)...})
    for x in (said..., not_said...), asks in (true, false)
        # A list of `Any` as an input is itself a finding of the check.
        k = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            prepare(OUTSIDE[(typeof(x), asks)]; want = :out, type_stability = x isa Union{Vector{Any},Dict} ? :warn : :error)
        end
        @test k(x, y) == 2 * total_of(x)
    end
    # One entry of many is missing, and none is looked at for the question.
    many = WithMissing(ones(10_000))
    many[3] = missing
    bytes(k) = (k(many, y); @allocated k(many, y))
    @test bytes(prepare(OUTSIDE[(WithMissing, true)]; want = :out)) < 1_000
    # A derivative does not go into the search.
    @kernel of_a_function(a::Float64, x::WithFunction) = begin
        lp = x.a isa Vector ? -sum(abs2, a .- x.a) / 2 : -1.0
    end
    g = ad_value_and_gradient_kernel(of_a_function, AutoEnzyme(); active = :a, want = :lp)
    @test all(g(1.0, WithFunction(y, sin)) .≈ (-2.5, 3.0))
end
@testset "a type that something holds, in a question" begin
    in_question(name) = method(getfield(@__MODULE__, name), [:q => V, :data => V], :out; types = (; out = Float64))
    @testset "$name" for name in (:holds_two, :holds_ports, :holds_a_test, :holds_a_port, :holds_a_bound, :holds_in_a_tuple, :holds_in_a_constant, :holds_in_a_module, :holds_one_of_two,
            :holds_a_value, :holds_a_function, :holds_methods, :is_among, :is_equal, :given_a_list, :given_any, :given_abstract, :given_a_reference, :given_a_dictionary, :given_data)
        same_as_julia(in_question(name), (Q, Shared(DATA)), (zeros(3),); named = false, allocates = true)
    end
    @testset "no question: $name" for name in (:compares_entries, :compares_one, :compares_numbers, :compares_values, :has_methods, :takes_a_keyword, :keyword_two_deep, :keyword_by_a_function)
        same_as_julia(in_question(name), (Q, Shared(DATA)), (zeros(3),); named = false)
    end
    # Such a call does not start again: only Julia's reference allocates.
    m = prepare_nonallocating(in_question(:keyword_by_a_reference))
    @test m(Q[:, 1], DATA) == KernelCallee(keyword_by_a_reference).prepared(Q[:, 1], DATA)
    @test (@atomic m.later.callees) === nothing
end

# The code gives such a name another value, reads it from somewhere, or computes with types.
const KINDS_OF_ARRAYS = (Vector{Float64}, Matrix{Float64})
const ONE_KIND = Float64
@kernel given_again(q::V, data::V, S = nothing) = begin; out = begin; S = S === nothing ? Float64 : S; q isa S ? 1.0 : -1.0; end; end
@kernel given_or_not(q::V, data::V) = begin; out = given_again(q, data, Vector) + given_again(q, data); end
@kernel given_in_a_loop(q::V, data::V) = begin; out = begin; local S; for ONE_KIND in (Vector{Float64},); S = ONE_KIND; end; q isa S ? 1.0 : -1.0; end; end
@kernel kind_of_a_constant(q::V, data::V) = begin; out = typeof(q) in KINDS_OF_ARRAYS ? 1.0 : -1.0; end
@kernel kinds_taken_apart(q::V, data::V) = begin; S, T = typeof(q), typeof(data); out = S == T ? 1.0 : -1.0; end
@kernel kinds_inside(q::V, data::V) = begin; out = begin; S, T = typeof(q), typeof(data); S == T ? 1.0 : -1.0; end; end
@kernel kinds_mapped(q::V, data::V) = begin; out = begin; ts = map(typeof, (q, data)); ts[1] == ts[2] ? 1.0 : -1.0; end; end
@kernel kinds_of_all(q::V, data::V) = begin; out = begin; ts = [typeof(x) for x in (q, data)]; ts[1] == ts[2] ? 1.0 : -1.0; end; end
@kernel kinds_by_steps(q::V, data::V) = begin; S = typeof(q); T = typeof(data); S2 = S; T2 = T; out = S2 == T2 ? 1.0 : -1.0; end
@kernel kind_by_a_function(q::V, data::V) = begin; out = begin; kind(x) = (x isa Number && return Int; typeof(x)); kind(q) == kind(data) ? 1.0 : -1.0; end; end
@kernel kind_by_a_test(q::V, data::V) = begin; out = any(==(typeof(q)), (Vector{Float64}, Int)) ? 1.0 : -1.0; end
@kernel kind_by_a_name(q::V, data::V) = begin; out = begin; is = isa; is(q, Vector) ? 1.0 : -1.0; end; end
@kernel kind_looked_up(q::V, data::V) = begin; out = get(Dict(Vector{Float64} => 1.0), typeof(q), -1.0); end
@kernel kind_stored(q::V, data::V) = begin; out = begin; xs = []; push!(xs, typeof(q)); xs[1] == typeof(data) ? 1.0 : -1.0; end; end
@kernel kind_of_a_cell(q::V, data::V) = begin; w = 2 .* data; cells = plate(q) do a; a .* w; end; out = typeof(cells[1]) == typeof(q) ? 1.0 : -1.0; end
@kernel kind_in_a_scan(q::V, data::V) = begin; path = scan(q; init = 0.0) do carry, a; next = carry + (typeof(data) == typeof(q) ? a : 0.0); (next, next); end; out = sum(path); end
@kernel kind_by_methods(q::V, data::V) = begin; out = begin; alike(x::T, y::T) where {T} = 1.0; alike(x, y) = -1.0; alike(q, data); end; end
# A list of an item's array and one that all share.
@kernel sum_of_first(q::V; all::Vector{V} = [q, q]) = begin; out = sum(all[1]) + sum(q); end
@kernel list_as_a_keyword(q::V, data::V) = begin; out = data[1] > 0 ? sum_of_first(q) + sum_of_first(q; all = [data, q]) : 0.0; end
# Only a list among the inputs makes these questions about an array.
@kernel is_an_entry(x, xs) = begin; out = x isa eltype(xs) ? 1.0 : -1.0; end
@kernel first_two_alike(xs) = begin; out = typeof(xs[1]) == typeof(xs[2]) ? 1.0 : -1.0; end
@traceable first_two_doubled(xs) = typeof(xs[1]) == typeof(xs[2]) ? sum(2 .* xs[1]) : -1.0
@kernel entry_of_a_list(q::V, data::V) = begin; out = is_an_entry(q, [q, data]); end
@kernel two_of_a_pair(q::V, data::V) = begin; out = data[1] > 0 ? first_two_alike((q, data)) : 0.0; end
@kernel two_in_a_function(q::V, data::V) = begin; out = first_two_doubled((q, data)); end
@kernel entry_of_numbers(q::V, data::V) = begin; out = is_an_entry(q[1], data); end
@kernel two_of_numbers(q::V, data::V) = begin; out = data[1] > 0 ? first_two_alike(q) : 0.0; end
@kernel two_numbers_in_a_function(q::V, data::V) = begin; out = first_two_doubled(q); end
@kernel number_in_a_scan(q::V, data::V) = begin; path = scan(q; init = 0.5) do carry, a; next = a isa eltype(data) ? carry + a : 0.0; (next, next); end; out = sum(path); end
@kernel numbers_without_types(q, data) = begin; out = begin; s = zero(eltype(q)); for i in eachindex(q); s += typeof(q[i]) == typeof(data[end]) && typeof(sum(q)) == typeof(s) ? q[i] : 0.0; end; s; end; end
@traceable absolute_sum(r) = (s = zero(eltype(r)); for x in r; s += abs(x) isa typeof(s) ? abs(x) : s; end; s + sum(2 .* r))
@kernel numbers_in_a_function(q::V, data::V) = begin; out = absolute_sum(q); end
@kernel in_the_list(q::V, xs) = begin; out = q isa eltype(xs) ? 1.0 : -1.0; end
@testset "what the code says of a type" begin
    in_question(name) = method(getfield(@__MODULE__, name), [:q => V, :data => V], :out; types = (; out = Float64))
    @testset "$name" for name in (:given_or_not, :given_in_a_loop, :kind_of_a_constant, :kinds_taken_apart, :kinds_inside, :kinds_mapped, :kinds_of_all, :kinds_by_steps,
            :kind_by_a_function, :kind_by_a_test, :kind_by_a_name, :kind_looked_up, :kind_stored, :kind_of_a_cell, :kind_in_a_scan, :kind_by_methods, :list_as_a_keyword, :entry_of_a_list, :two_of_a_pair, :two_in_a_function)
        # A list, a dictionary, a `return` and two methods for one name are built as in Julia.
        allocates = name in (:kinds_of_all, :kind_by_a_function, :kind_looked_up, :kind_stored, :kind_by_methods, :list_as_a_keyword, :entry_of_a_list)
        same_as_julia(in_question(name), (Q, Shared(DATA)), (zeros(3),); named = false, allocates)
    end
    @testset "no question: $name" for name in (:entry_of_numbers, :two_of_numbers, :two_numbers_in_a_function, :number_in_a_scan, :numbers_without_types, :numbers_in_a_function)
        same_as_julia(in_question(name), (Q, Shared(DATA)), (zeros(3),); named = false)
    end
    @testset "bound to $S" for S in (Vector, Float64)
        c = KernelCallee(given_again; have = (:q, :data), want = :out, bound = (; S))
        p = Procedure(:bound; inputs = [:q => V, :data => V], outputs = :out, types = (; out = Float64), body = [Call(:out, c, (:q, :data))])
        m = same_as_julia(p, (Q, Shared(DATA)), (zeros(3),); named = false)
        @test c.prepared.asks
        @test (@atomic m.later.callees) === nothing
    end
    @testset "a bound list: $(typeof(xs))" for xs in ([1.0, 2.0], [[1.0], [2.0]], Any[[1.0], 2.0], ([1.0], [2.0]))
        c = KernelCallee(in_the_list; have = (:q,), want = :out, bound = (; xs))
        p = Procedure(:bound; inputs = [:q => V], outputs = :out, types = (; out = Float64), body = [Call(:out, c, (:q,))])
        same_as_julia(p, (Q,), (zeros(3),); named = false)
    end
    # A network of comparisons, where every name gets its value from others.
    names = [Symbol(:x, k) for k in 1:12]
    swaps = [:(if $a > $b; t = $a; $a = $b; $b = t; end) for (k, a) in enumerate(names) for b in names[k+1:end]]
    network = Expr(:block, (:($x = q[$k]) for (k, x) in enumerate(names))..., swaps..., :(x1 == x12 ? 0.0 : x1))
    asks() = ReactiveKernels._found_in_code(ReactiveKernels._tells_a_type, network, @__MODULE__, Set([:q]))
    @test asks() === nothing
    @test (@elapsed asks()) < 1
end

# Bound data that hold such a kernel are searched before the first run. A run that stops
# after it has written to a kept array cannot start again.
@testset "a kernel in bound data, and an array updated in place" begin
    @testset "$name" for (name, kernel, wanted) in (("a number", asks_of_a_number, 6.0), ("an error", tries_a_number, log(3.0)), ("an array", asks_of_an_array, 6.0),
            ("two numbers", asks_of_two_numbers, 12.0), ("a keyword", hands_a_keyword, KernelCallee(hands_a_keyword).prepared([3.0, 3.0], Float64)))
        c = KernelCallee(calls_the_bound; have = (:q,), want = :out, bound = (; f = (; a = KernelCallee(kernel).prepared)))
        p = update_in_place(Procedure(:kept; inputs = [:t => M, :k => Int], outputs = (:t, :a), types = (; a = Float64, c = V, v = V),
            body = [Call(:c, FunctionCallee(:next, (t, k) -> t[:, k] .+ 1), (:t, :k)), ReplaceSlice(:t, :t, :k, :c; dimension = 2),
                Call(:v, FunctionCallee(:column, t -> t[:, 1]), :t), Call(:a, c, :v)]))
        keep = (; t = fill(2.0, 2, 2))
        m = prepare_device(p, 2; storage = storage_needed(p, fill(2.0, 2, 2), 1; keep), keep)
        keep!(m, :t, fill(2.0, 2, 2, 2))
        numbers, a = fill(-1, 2), zeros(2)
        launch!(m, numbers, (m.kept.t, a), (m.kept.t, 1))
        @test all(iszero, numbers) && a ≈ [wanted, wanted]
    end
end

# A step that may write into an input, here by a function `f!` without a recorded source,
# calls its code on a copy. What that code asks, the derivatives it takes and the arrays it
# makes are those of the step.
adds_one!(_, x) = (x[1] += 1; x)
@kernel writes_and_asks(q::V, data::V) = begin; out = begin; adds_one!(0, q); s = sum([k * q[1] for k in 1:2]); q isa Vector ? s : -1.0; end; end
@kernel writes_and_calls(q::V, data::V) = begin; out = begin; adds_one!(0, q); sum([asks_one_vector(k .* q) for k in 1:2]); end; end
@kernel writes_and_derives(q::V, data::V) = begin; out = begin; adds_one!(0, q); sum([slope(k .* q, data)[2][1] for k in 1:2]); end; end
@kernel writes_a_list(q::V, data::V) = begin; out = begin; adds_one!(0, q); xs = [k .* q for k in 1:2]; xs[1][1] = 100.0; xs[1][1] + xs[2][1] + q[1]; end; end
@testset "a step that may write into an input" begin
    @testset "$name" for (name, allocates) in ((:writes_and_asks, true), (:writes_and_calls, true), (:writes_and_derives, false), (:writes_a_list, false))
        given = copy(Q)
        same_as_julia(method(getfield(@__MODULE__, name), [:q => V, :data => V], :out; types = (; out = Float64)), (given, Shared(DATA)), (zeros(3),); named = false, allocates)
        @test given == Q
    end
end

# A keyword from a dictionary: Julia knows the result as if it had checked the type itself.
@kernel keyword_of(q::V; s::Float64 = 2.0, data::V = q) = begin; out = -s * sum(abs2, q .- data); end
@kernel keyword_from(q::V, d::Dict{Symbol,Any}) = begin; out = haskey(d, :s) ? keyword_of(q; s = d[:s]) : 0.0; end
@kernel array_from(q::V, d::Dict{Symbol,Any}) = begin; out = haskey(d, :data) ? keyword_of(q; data = d[:data]) : 0.0; end
@kernel only_a_keyword(; data::V) = begin; out = sum(data); end
@kernel keyword_alone(q::V, data::V) = begin; out = data[1] > -9 ? only_a_keyword(; data = q) : 0.0; end
@testset "a keyword whose type only a run shows" begin
    # Nothing else in the call is in the method's storage.
    same_as_julia(method(keyword_alone, [:q => V, :data => V], :out; types = (; out = Float64)), (Q, Shared(DATA)), (zeros(3),); named = false, allocates = true)
    f = KernelCallee(keyword_from).prepared
    @test only(Base.return_types(f, (V, Dict{Symbol,Any}))) === Float64
    @test only(Base.return_types(KernelCallee(array_from).prepared, (V, Dict{Symbol,Any}))) === Float64
    @test f([1.0, 2.0], Dict{Symbol,Any}(:s => 3.0)) == 0.0
    @test_throws TypeError f([1.0, 2.0], Dict{Symbol,Any}(:s => "x"))
end

@testset "a range, a tuple and a wrapped array" begin
    @kernel rows_density(q::V, rows::UnitRange{Int}, data::V) = begin
        lp = -sum(abs2, q[rows] .- data[rows]) / 2
    end
    of_rows = ad_value_and_gradient_kernel(rows_density, AutoEnzyme(); active = :q, want = :lp)
    @kernel ranged(q::V, data::V) = begin
        value, g = of_rows(q, 1:length(data), data)
    end
    same_as_julia(method(ranged, [:q => V, :data => V], (:value, :g)), (Q, Shared(DATA)), (zeros(3), zeros(2, 3)); named = false, allocates = true)
    @kernel of_pair(x::Tuple{Float64,V}, data::V) = begin
        lp = -sum(abs2, x[1] .* x[2] .- data) / 2
    end
    pair_slope = ad_value_and_gradient_kernel(of_pair, AutoEnzyme(); active = :x, want = :lp)
    @kernel paired(a::Float64, q::V, data::V) = begin
        value, g = pair_slope((a, q), data)
        ga = g[1]
        gq = g[2]
    end
    p = method(paired, [:a => Float64, :q => V, :data => V], (:value, :ga, :gq); types = (; ga = Float64, gq = V))
    same_as_julia(p, ([0.1, 0.2, 0.3], Q, Shared(DATA)), (zeros(3), zeros(3), zeros(2, 3)))
    @kernel row_density(a::Float64, row) = begin
        lp = -sum(abs2, a .- row) / 2 + 3a
    end
    row_slope = ad_value_and_gradient_kernel(row_density, AutoEnzyme(); active = :a, want = :lp)
    @kernel of_row(a::Float64, m::M) = begin
        value, g = row_slope(a, view(m', :, 1))
    end
    p = method(of_row, [:a => Float64, :m => M], (:value, :g))
    same_as_julia(p, (Q[2, :], [sin(i * j * k) for i in 1:3, j in 1:2, k in 1:3]), (zeros(3), zeros(3)); named = false)
end

@kernel of_problem(a::Float64, p) = begin
    lp = -sum(abs2, a .- p.y) / 2 + 3a
end
# Through such a value the derivative would lack what the density stores, without a sign of
# it. The method then runs with Julia's own arrays.
@testset "an array of the method inside another value" begin
    for derivative in (ad_value_and_gradient_kernel, ad_value_and_pushforward_kernel)
        g, rest = derivative(of_problem, AutoEnzyme(); active = :a, want = :lp), derivative === ad_value_and_gradient_kernel ? () : (1.0,)
        call = FunctionCallee(:call, (a, y) -> g(a, Problem(y), rest...); outputs = 2)
        @kernel in_kernel(a::Float64, y::V) = begin
            value, d = g(a, Problem(y), rest...)
        end
        for callee in (call, KernelCallee(in_kernel; want = (:value, :d)))
            p = Procedure(:evaluate; inputs = [:a => Float64, :y => V], outputs = (:value, :d), types = (; value = Float64, d = Float64),
                body = [Call((:value, :d), callee, (:a, :y))])
            @test interpret(p, 2.0, DATA).d ≈ 1.0
            for y in (Q, Shared(DATA))
                same_as_julia(p, (Q[2, :], y), (zeros(3), zeros(3)); named = false, allocates = true)
            end
            m = prepare_nonallocating(p)
            m(2.0, DATA)
            @test occursin("holds an array of the method", sprint(show, m))
        end
    end
end

# The type of a value need not say that it holds one.
struct Loose
    held::Any
end
struct Vertex
    weight::Float64
    next::Vector{Vertex}
end
data_of(p::AbstractVector{Float64}) = p
data_of(p::AbstractVector) = data_of(p[1])
data_of(p::Vector{Any}) = p[1]::V
data_of(p::Dict) = p[:y]
data_of(p::Problem) = p.y
# With the type of the tuple: on Julia 1.10 Enzyme refuses `first` of one it does not know, in ordinary Julia too.
data_of(p::Loose) = (p.held::Tuple{V,Float64})[1]
@kernel of_any(a::Float64, p) = begin
    lp = -sum(abs2, a .- data_of(p)) / 2 + 3a
end
@testset "an array of the method in a list, a dictionary or a value without a type" begin
    g = ad_value_and_gradient_kernel(of_any, AutoEnzyme(); active = :a, want = :lp)
    push = ad_value_and_pushforward_kernel(of_any, AutoEnzyme(); active = :a, want = :lp)
    held = (y -> Any[y], y -> Dict(:y => y), y -> [Problem(y)], y -> Loose((y, 1.0)))
    for hold in held, call in ((a, y) -> g(a, hold(y)), (a, y) -> push(a, hold(y), 1.0))
        p = Procedure(:evaluate; inputs = [:a => Float64, :y => V], outputs = (:value, :d), types = (; value = Float64, d = Float64),
            body = [Call((:value, :d), FunctionCallee(:call, call; outputs = 2), (:a, :y))])
        @test interpret(p, 2.0, DATA).d ≈ 1.0
        m = prepare_nonallocating(p)
        for a in (2.0, 0.5)
            @test flat(m(a, DATA)) ≈ flat(interpret(p, a, DATA))
        end
        @test occursin("holds an array of the method", sprint(show, m))
    end
    # One array of an item and one of all in a list: arrays of two types.
    call = FunctionCallee(:call, (a, x, y) -> g(a, [x, y]); outputs = 2)
    @kernel in_kernel(a::Float64, x::V, y::V) = begin
        value, d = g(a, [x, y])
    end
    for callee in (call, KernelCallee(in_kernel; want = (:value, :d)))
        p = Procedure(:evaluate; inputs = [:a => Float64, :x => V, :y => V], outputs = (:value, :d), types = (; value = Float64, d = Float64),
            body = [Call((:value, :d), callee, (:a, :x, :y))])
        same_as_julia(p, (Q[2, :], Q, Shared(DATA)), (zeros(3), zeros(3)); named = false, allocates = true)
    end
    # A function that the kernel makes, with what it reads. Julia does not infer what it returns.
    @kernel of_function(a::Float64, f) = begin
        lp = -sum(abs2, a .- data_of(f()::Vector{Any})) / 2 + 3a
    end
    made = ad_value_and_gradient_kernel(of_function, AutoEnzyme(); active = :a, want = :lp)
    @kernel in_function(a::Float64, y::V) = begin
        value, d = begin
            held = Any[y]
            made(a, () -> held)
        end
    end
    p = method(in_function, [:a => Float64, :y => V], (:value, :d); types = (; value = Float64, d = Float64))
    @test interpret(p, 2.0, DATA).d ≈ 1.0
    same_as_julia(p, (Q[2, :], Shared(DATA)), (zeros(3), zeros(3)); named = false, allocates = true)
    # What holds none stays as it is.
    knot = Any[1.0]
    push!(knot, knot)
    chain = foldl((next, k) -> Loose((k, next)), 1:100_000; init = Loose(1.0))
    first_one, last_one = Vertex(1.0, Vertex[]), Vertex(2.0, Vertex[])
    push!(first_one.next, last_one, last_one)
    push!(last_one.next, first_one, first_one)
    again = n -> n <= 1 ? 1.0 : n * again(n - 1)
    # Each part is twice in the next one.
    shared = foldl((next, _) -> Loose((next, next)), 1:60; init = Loose(1.0))
    for x in (chain, first_one, again, shared)
        @test ProceduresDevice._holds_one_of_a_slot(x) === false
    end
    # Also through a function, and through several values without a type.
    found(y) = count(ProceduresDevice._holds_one_of_a_slot, (FunctionCallee(:f, () -> y), Loose(y), Any[1.0, (; y = Any[y])])) + 0.0
    p = Procedure(:evaluate; inputs = [:y => V], outputs = :n, body = [Call(:n, FunctionCallee(:found, found), (:y,))])
    @test prepare_nonallocating(p)(DATA) == 3.0 && found(DATA) == 0.0
    for x in (Any[DATA], Dict(:y => DATA), Loose((DATA, 1.0)), knot, collect(()), density, prepare(density; want = :lp))
        @test ProceduresDevice._holds_one_of_a_slot(x) === false
        @test ReactiveKernels._ad_without_slot_arrays((x, 1.0)) === (x, 1.0)
    end
end

@testset "a list of pairs as data" begin
    @kernel of_pairs(q::V, pairs) = begin
        lp = -sum(abs2(q[1] * a - b) for (a, b) in pairs) / 2 + q[2]
    end
    g = ad_value_and_gradient_kernel(of_pairs, AutoEnzyme(); active = :q, want = :lp)
    @kernel paired(q::V, data::V) = begin
        value, slope = g(q, [(a, 2a) for a in data])
    end
    same_as_julia(method(paired, [:q => V, :data => V], (:value, :slope)), (Q, Shared(DATA)), (zeros(3), zeros(2, 3)); named = false, allocates = true)
end

@kernel curved(q::V, data::V) = begin
    steep = sum(abs2, slope(q, data)[2]) * q[1]
end
@testset "a second derivative" begin
    second = ad_value_and_gradient_kernel(curved, AutoEnzyme(); active = :q, want = :steep)
    @kernel twice(q::V, data::V) = begin
        value, g = second(q, data)
    end
    # The gradient of a kernel with a gradient in it is ordinary Julia's.
    m = same_as_julia(method(twice, [:q => V, :data => V], (:value, :g)), (Q, Shared(DATA)), (zeros(3), zeros(2, 3)); named = false, allocates = true)
    @test all(isempty, m.shadows)
    @test_throws "first derivatives only" DeviceGradient(KernelCallee(curved; have = (:q, :data), want = :steep))
    @kernel curved_by(q::V, data::V, f) = begin
        steep = sum(abs2, f(q, data)[2])
    end
    by = ad_value_and_gradient_kernel(curved_by, AutoEnzyme(); active = :q, want = :steep)
    @kernel given(q::V, data::V) = begin
        value, g = by(q, data, slope)
    end
    # One that is an argument would take its derivative in the storage of the outer one.
    same_as_julia(method(given, [:q => V, :data => V], (:value, :g)), (Q, Shared(DATA)), (zeros(3), zeros(2, 3)); named = false, allocates = true)
end

@testset "what is left to ordinary Julia" begin
    # The rows of a partition are found once, with bound data; here the key is an argument.
    @kernel misfits(q::V, y::V, unit::Vector{Int}) = begin
        cells = plate(q, y) do a, b
            (a - b)^2
        end
    end
    total = plate_partition(misfits, :cells; by = :unit, index = :label, name = :total)
    of_unit = ad_value_and_gradient_kernel(total, AutoEnzyme(); active = :q, want = :total)
    @kernel one_unit(q::V, y::V, unit::Vector{Int}, label::Int) = begin
        value, g = of_unit(q, y, unit, label)
    end
    p = method(one_unit, [:q => V, :y => V, :unit => Vector{Int}, :label => Int], (:value, :g))
    same_as_julia(p, ([i + 0.1 * s for i in 1:4, s in 1:3], Shared([0.5, 1.0, 1.5, 2.0]), Shared([1, 2, 1, 2]), [1, 2, 1]),
        (zeros(3), zeros(4, 3)); named = false, allocates = true)
    # A mode of its own is kept.
    active = ad_value_and_gradient_kernel(density, AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse)); active = :q, want = :lp)
    @test ReactiveKernels._slot_derivative(active) isa ReactiveKernels._JuliaDerivative
    for mode in (nothing, Enzyme.Reverse), annotation in (Nothing, Enzyme.Const)
        plain = ad_value_and_gradient_kernel(density, AutoEnzyme(; mode, function_annotation = annotation); active = :q, want = :lp)
        @test ReactiveKernels._slot_derivative(plain) isa ReactiveKernels._SlotGradient
    end
    # As many arguments as the kernel has.
    p = Procedure(:evaluate; inputs = [:q => V, :data => V], outputs = (:value, :g),
        body = [Call((:value, :g), External(:slope; inputs = (V, V, V), outputs = (Float64, V)), (:q, :data, :data))])
    @test_throws "takes its kernel's 2 HAVE values; got 3" prepare_nonallocating(p; externals = (; slope))(Q[:, 1], DATA)
end

# Before Julia 1.12 a name that is only looked up is bound to the import for good.
@testset "preparing binds no name of the user's module" begin
    user = Module(:User)
    Core.eval(user, :(using ReactiveKernels, ReactiveKernels.Procedures))
    kernel = Core.eval(user, :(@kernel sums(q::Vector{Float64}) = begin
        y = sum([(outputs = 2 * a; outputs) for a in q])
    end))
    p = Procedure(:evaluate; inputs = [:q => V], outputs = :y, body = [Call(:y, KernelCallee(kernel; want = :y), (:q,))])
    @test prepare_nonallocating(p)([1.0, 2.0]) == 6.0
    @test Core.eval(user, :(outputs = 1)) == 1
end

# A child that asks for nothing itself and is bound to data that are no `Array`. The kernel around
# asks for the type of its result, which is a `Symmetric` or a `Diagonal` in Julia, by the type of an
# `Array`, by another kind of array and by a marked function.
const BOUND_DATA = (; symmetric = LinearAlgebra.Symmetric([2.0 1.0; 1.0 3.0]), diagonal = LinearAlgebra.Diagonal([2.0, 3.0]), plain = [2.0 1.0; 1.0 3.0])
const OwnKind = Union{LinearAlgebra.Symmetric,LinearAlgebra.Diagonal}
@traceable of_own_kind(x) = x isa OwnKind ? 1.0 : 0.0
@traceable own_kind(x) = 2 * of_own_kind(x)
const KINDS = (own_kind,)
@kernel kind_by_default(M; kind = M isa OwnKind ? 2.0 : 0.0) = begin; out = 1.0 * kind; end
@kernel half_square(x::Vector{Float64}) = begin
    lp = sum(abs2, x) / 2
end
const half_square_slope = ad_value_and_gradient_kernel(half_square, AutoEnzyme(); active = :x, want = :lp)
of_data(data, s) = KernelSpec(:(of_data(x::Vector{Float64}) = begin
    M = x[1] * data
    s = $s
end); mod = @__MODULE__, bindings = (; data))
for kind in keys(BOUND_DATA), (child, s) in ((:child, :(sum(x))), (:slope, :(first(half_square_slope(x)))))
    held, between, around = Symbol(child, :_of_, kind), Symbol(child, :_between_, kind), Symbol(:asks_, child, :_of_, kind)
    @eval const $held = of_data(BOUND_DATA.$kind, $(QuoteNode(s)))
    @eval @kernel $between(x::Vector{Float64}, k::Int) = begin
        M = k > 0 ? $held(x).M : 2 * $held(x).M
        s = k > 0 ? k * $held(x).s : 0.0
    end
    @eval @kernel $around(x::Vector{Float64}) = begin
        in_loop::Float64 = begin
            total = 0.0
            for i in 1:2
                p = $held(x)
                total += p.M isa Matrix ? p.s : -p.s
            end
            total
        end
        in_function::Float64 = sum(map(i -> (p = $held(x); p.M isa Matrix ? i * p.s : -i * p.s), 1:2))
        in_arm::Float64 = x[1] > 0.0 ? ($held(x).M isa Matrix ? 1.0 : -1.0) : 0.0
        of_a_grandchild::Float64 = sum(map(i -> (p = $between(x, i); p.M isa Matrix ? p.s : -p.s), 1:2))
        by_its_kind::Float64 = sum(map(i -> (p = $held(x); p.M isa OwnKind ? -i * p.s : i * p.s), 1:2))
        by_a_name::Float64 = sum(map(i -> (p = $held(x); (1.0 - own_kind(p.M)) * i * p.s), 1:2))
        by_a_tuple::Float64 = sum(map(i -> (p = $held(x); (1.0 - KINDS[1](p.M)) * i * p.s), 1:2))
        by_a_default::Float64 = sum(map(i -> (p = $held(x); (1.0 - kind_by_default(p.M)) * i * p.s), 1:2))
    end
end
@testset "a kernel that asks for the type of what a child of bound data gives: $kind, $child" for kind in keys(BOUND_DATA), child in (:child, :slope)
    k, x = getfield(@__MODULE__, Symbol(:asks_, child, :_of_, kind)), [1.0, 2.0]
    for want in (:in_loop, :in_function, :in_arm, :of_a_grandchild, :by_its_kind, :by_a_name, :by_a_tuple, :by_a_default)
        value = prepare(k; want)(x)
        @test (want, sign(value)) == (want, kind === :plain ? 1.0 : -1.0)
        p = Procedure(:evaluate; inputs = [:x => V], outputs = (:out,), types = (; out = Float64), body = [Call(:out, KernelCallee(k; want), (:x,))])
        alone = prepare_nonallocating(p)
        @test (want, alone(x)) == (want, value)
        kind === :plain && @test (want, string(alone)) == (want, "SingleMethod(evaluate)")
    end
end
# Bound matrices, which all items share, below and beside those that come from the active input.
@kernel density_of_joined(q::V, X::M) = begin
    m = exp.(reshape(q, 1, 3))
    rows = vcat(X, m)
    blocks = [X X[:, 1:2]; m m[:, 1:2]]
    beside = hcat(q, X[1, :], exp.(q))
    lp = sum(abs2, blocks) / 2 + sum(sin.(rows)) + sum(beside[:, 1] .* beside[:, 2] .+ abs2.(beside[:, 3]))
end
@testset "a gradient through joined matrices" begin
    X, q = [1.0 2.0 3.0; 0.5 -1.0 0.25], [0.1i + 0.2s for i in 1:3, s in 1:3]
    p = Procedure(:evaluate; inputs = [:q => V], outputs = (:lp, :g),
        body = [Call((:lp, :g), External(:slope; inputs = (V,), outputs = (Float64, V)), (:q,))])
    native = ad_value_and_gradient_kernel(density_of_joined, AutoEnzyme(); active = :q, want = :lp)
    results = (zeros(3), zeros(3, 3))
    same_as_julia(p, (q,), results; externals = (; slope = DeviceGradient(KernelCallee(density_of_joined; have = (:q,), want = :lp, bound = (; X)))),
        ordinary = (; slope = q -> native(q, X)), named = false)
    e = exp.(q)
    @test results[2] ≈ e .^ 2 .* [2, 2, 1] .+ cos.(e) .* e .+ X[1, :] .+ 2 .* e .^ 2
end
# A child with a gradient that runs with Julia's own arrays, because it asks something itself. Its
# `Symmetric` stays one for the kernel around.
@traceable said_by_keyword(; x) = x isa Vector ? 1.0 : 2.0
@kernel slope_and_question(x::Vector{Float64}) = begin
    M = LinearAlgebra.Symmetric(x * x')
    s = said_by_keyword(; x) * first(half_square_slope(x))
end
@kernel asks_beside_a_question(x::Vector{Float64}) = begin
    out::Float64 = sum(map(i -> (p = slope_and_question(x); p.M isa Matrix ? i * p.s : -i * p.s), 1:2))
end
@testset "a kernel that asks for the type of what a child with a question gives" begin
    x = [1.0, 2.0]
    p = Procedure(:evaluate; inputs = [:x => V], outputs = (:out,), types = (; out = Float64), body = [Call(:out, KernelCallee(asks_beside_a_question; want = :out), (:x,))])
    @test prepare(asks_beside_a_question)(x) == -7.5
    @test prepare_nonallocating(p)(x) == -7.5
end

end
