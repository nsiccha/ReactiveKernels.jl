module ProcedureGradientTests

# Gradients Enzyme takes inside a method in its device form: those of the same
# density on ordinary arrays, and nothing allocated.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Enzyme
using Test

const V = Vector{Float64}

# Eight Schools in one vector of parameters: the mean, the logarithm of the
# standard deviation, and the standardised effects.
@kernel schools(q::Vector{Float64}, y::Vector{Float64}, sigma::Vector{Float64}) = begin
    mu = q[1]
    tau = exp(q[2])
    z = q[3:end]
    theta = mu .+ tau .* z
    prior = -mu^2 / 50 + q[2] - log1p((tau / 5)^2) - sum(abs2, z) / 2
    lp = prior - sum(((y .- theta) ./ sigma) .^ 2) / 2
end
const Y, SIGMA = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]

# The same density by entries: no temporary array.
function schools_by_entries(q, y, sigma)
    length(q) == length(y) + 2 == length(sigma) + 2 || return NaN
    @inbounds begin
        mu, tau = q[1], exp(q[2])
        lp = -mu^2 / 50 + q[2] - log1p((tau / 5)^2)
        for i in 1:length(y)
            z = q[i+2]
            lp += -z^2 / 2 - ((y[i] - mu - tau * z) / sigma[i])^2 / 2
        end
    end
    lp
end

# Densities as array code: what is computed twice or kept, a matrix product, a
# gather, and an array the density writes after it was read.
const X, GROUP = [sin(i * j) for i in 1:8, j in 1:3], [1, 2, 3, 1, 2, 3, 1, 2]
product(q, y, x) = (eta = x * exp.(q); r = (y .- eta) ./ 3; -sum(abs2, r) / 2 - length(y) * sum(q))
groups(q, y, g) = (theta = q[g] .* 2; sum(sin.(theta .+ y)) + sum(theta .* theta))
function repeated(q)
    a = exp.(q ./ 9)
    a = a .+ sin.(a); a = a .* a; a = a .+ a; a = a .* cos.(a); a = a .+ a .* a; a = a .- sin.(a)
    sum(a)
end
# A view of an array nothing else holds, read after that array was written, and
# an expression that reads one.
function viewed(q)
    a = copy(2 .* q)
    kept = view(a, 1:2) .* 1.0
    lazy = view(a, :) .* a
    a .= 0.0
    sum(abs2, kept) + sum(lazy)
end
function written(q)
    a = copy(q)
    b = a .* a
    a[1] = 0.0
    c = fill!(similar(q, Float64, (length(q),)), 2.0)
    d = c .* q
    c[2] = 5.0
    sum(b) + sum(d) + sum(c .* q) + sum(a)
end

reference(f, data...) = q -> (g = zero(q); (autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(q, g), map(Const, data)...)[2], g))
const SLOPE = External(:slope; inputs = (V,), outputs = (Float64, V))
@noinline bytes(m::F, inputs::I) where {F,I} = @allocated m(inputs...)
@noinline launch_bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)

@testset "the gradient of $f" for (f, n, data) in ((product, 3, (Y, X)), (groups, 3, (Y, GROUP)), (repeated, 4, ()), (viewed, 2, ()), (written, 3, ()))
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), SLOPE, :q)])
    m, expected = prepare_nonallocating(p; externals = (; slope = DeviceGradient(f, data...))), reference(f, data...)
    for s in 1:2
        q = [0.3 * sin(i * s) for i in 1:n]
        value, g = m(q)
        @test value ≈ expected(q)[1] && g ≈ expected(q)[2]
        @test all(b -> all(iszero, b), m.shadows)
        @test bytes(m, (q,)) == 0
    end
end

# What an elementwise expression gives is not stored, so that Enzyme has nothing
# to save. Writing into it needs a `copy`, and the error says so.
@testset "a density that writes into an expression" begin
    overwritten(q) = (a = 2 .* q; a[1] = 0.0; sum(a))
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), SLOPE, :q)])
    @test_throws "write `copy(...)` around it" prepare_nonallocating(p; externals = (; slope = DeviceGradient(overwritten)))([1.0, 2.0])
end

@kernel moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y = x .+ h .* v
end

@testset "steps along the gradient of a kernel" begin
    density = prepare(schools; bound = (; y = Y, sigma = SIGMA), want = :lp)
    gradient, move = reference(density), KernelCallee(moved)
    p = Procedure(:climb; inputs = [:q => V, :rate => Float64, :steps => Int], outputs = (:q, :value),
        body = [Call((:value, :g), SLOPE, :q),
            Repeat(:steps, [Call(:q, move, (:q, :g, :rate)), Call((:value, :g), SLOPE, :q)])])
    slots, steps = 3, [4, 0, 11]
    q = [0.3 * sin(i * s) for i in 1:10, s in 1:slots]
    expected = [interpret(p, q[:, s], 0.05, steps[s]; externals = (; slope = gradient)) for s in 1:slots]
    for inside in (DeviceGradient(density), DeviceGradient(schools_by_entries, Y, SIGMA))
        externals = (; slope = inside)
        m = prepare_device(p, slots; storage = storage_needed(p, q[:, 1], 0.05, 3; externals), externals, derivatives = true)
        results, numbers = (zeros(10, slots), zeros(slots)), fill(-1, slots)
        @test all(iszero, launch!(m, numbers, results, (q, 0.05, steps)))
        @test all(s -> results[1][:, s] ≈ expected[s].q && results[2][s] ≈ expected[s].value, 1:slots)
        @test all(b -> all(iszero, b), m.shadows)
        @test launch_bytes(m, numbers, results, (q, 0.05, steps)) == 0
    end
    # For one item, with the gradient as a function that wants an `Array`.
    m = prepare_nonallocating(p; externals = (; slope = OnArrays(gradient, zeros(10))))
    @test m(q[:, 3], 0.05, 11).q ≈ expected[3].q
    # Storage for derivatives that was not asked for is a failure of the call, not a wrong number.
    externals = (; slope = DeviceGradient(density))
    none = prepare_device(p, slots; storage = storage_needed(p, q[:, 1], 0.05, 3; externals), externals)
    @test all(!iszero, launch!(none, zeros(Int, slots), (zeros(10, slots), zeros(slots)), (q, 0.05, 2)))
    @test_throws ProcedureError DeviceGradient(schools)
    @test_throws ProcedureError DeviceGradient(density, Y)
end

end
