module ProcedureGradientTests

# Gradients Enzyme takes inside a method in its device form: those of the same
# density on ordinary arrays, and nothing allocated.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Enzyme, LinearAlgebra, Statistics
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

# A plate whose cells make arrays, in storage that the next cell takes again.
@kernel celled(q::Vector{Float64}) = begin
    parts = plate(eachindex(q)) do s
        v = q .* q[s]
        w = exp.(v)
        part::Float64 = sum(w) * v[s]
    end
    density = sum(parts)
end
@testset "the gradient of a plate whose cells make arrays" begin
    f = prepare(celled)
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), SLOPE, :q)])
    m, q = prepare_nonallocating(p; externals = (; slope = DeviceGradient(f))), [0.3, -0.2, 0.5]
    total(q) = sum(sum(exp.(q .* q[s])) * q[s]^2 for s in eachindex(q))
    differences = [(total(q .+ 1e-6 .* (1:3 .== k)) - total(q .- 1e-6 .* (1:3 .== k))) / 2e-6 for k in 1:3]
    for _ in 1:2
        value, g = m(q)
        @test value ≈ total(q) && isapprox(g, differences; rtol = 1e-7)
    end
end

# Sorting and products of matrices, whose entries Enzyme saves in memory of its own.
ordered(q) = median(q) * q[1] + quantile(q, 0.3)^2 + sum(sort(q) .* (1:length(q)))
multiplied(q) = (m = reshape(q, 2, 2); sum(abs2, LowerTriangular(m) * m) + sum(sin.(m' * m)))
@testset "the gradient of $f" for (f, n) in ((ordered, 5), (multiplied, 4))
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), SLOPE, :q)])
    m, expected = prepare_nonallocating(p; externals = (; slope = DeviceGradient(f))), reference(f)
    for s in 1:2
        q = [0.3 * sin(i * s) for i in 1:n]
        value, g = m(q)
        @test value ≈ expected(q)[1] && g ≈ expected(q)[2]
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
    @test_throws ProcedureError DeviceGradient(density, Y)
end

# The passes of a loop in a density stay: the derivative reads what each of them made. An
# item with too many of them fails, and the item after it, in the same storage, does not.
@kernel damped(q::Vector{Float64}, y::Vector{Float64}, steps::Int) = begin
    lp::Float64 = let x = copy(q), s = 0.0
        for i in 1:steps
            v = copy(x .* y .+ sum(x) / 9)
            i % 3 == 0 && continue
            x = copy(x .- 0.05 .* v)
            s -= sum(abs2, x) / 2
        end
        s - sum(x)
    end
end
@testset "a density with a loop" begin
    p = Procedure(:sloped; inputs = [:q => V, :y => V, :steps => Int], outputs = (:value, :g),
        body = [Call((:value, :g), External(:slope; inputs = (V, V, Int), outputs = (Float64, V)), (:q, :y, :steps))])
    externals, y, native = (; slope = DeviceGradient(damped)), [1.0, 0.4, -0.7], prepare(damped)
    q, steps = [0.3 * sin(i * s) for i in 1:3, s in 1:4], [7, 60, 0, 5]
    slope(q, n) = [(native(q .+ 1e-6 .* (1:3 .== k), y, n) - native(q .- 1e-6 .* (1:3 .== k), y, n)) / 2e-6 for k in 1:3]
    alone = prepare_nonallocating(p; externals)
    for s in 1:4
        value, g = alone(q[:, s], y, steps[s])
        @test value ≈ native(q[:, s], y, steps[s]) && isapprox(g, slope(q[:, s], steps[s]); rtol = 1e-6)
    end
    m = prepare_device(p, 4; storage = storage_needed(p, q[:, 1], y, 7; externals), externals, derivatives = true)
    value, g = zeros(4), zeros(3, 4)
    @test iszero.(launch!(m, fill(-1, 4), (value, g), (q, Shared(y), steps))) == [true, false, true, true]
    @test all(s -> value[s] ≈ native(q[:, s], y, steps[s]) && isapprox(g[:, s], slope(q[:, s], steps[s]); rtol = 1e-6), (1, 3, 4))
    @test all(b -> all(iszero, b), m.shadows)
end

# A place for one of Julia's own arrays, in the code of the density or in a function of it.
struct HeldVector
    values::V
end
held_total(r) = sum(HeldVector(r).values)
@kernel hidden_place(q::V) = begin
    lp = held_total(q .* q)
end
@kernel shown_place(q::V) = begin
    lp::Float64 = let r = q .* q, l = V[r]
        r[1] = 3.0 * r[1]
        sum(l[1])
    end
end
@testset "a density that needs Julia's own arrays" begin
    p = Procedure(:slope; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), SLOPE, :q)])
    q = [0.3, 0.1, 0.2]
    for (density, slope) in ((hidden_place, 2q), (shown_place, [6, 2, 2] .* q))
        m = prepare_nonallocating(p; externals = (; slope = DeviceGradient(density)))
        for _ in 1:2
            @test m(q).value ≈ prepare(density; want = :lp)(q) && m(q).g ≈ slope
        end
    end
    # A function of arrays as the density.
    m = prepare_nonallocating(p; externals = (; slope = DeviceGradient(q -> held_total(2 .* q))))
    @test m(q).value ≈ 2sum(q) && m(q).g ≈ [2.0, 2.0, 2.0]
end

# Arguments after the first are constants: here a vector that the method changes
# between two gradients, and a record, one of each per slot.
const Settings = @NamedTuple{scale::V, shift::Tuple{Float64,V}, table::Matrix{Float64}}
function steered(q, control, settings, y)
    z = q .* exp.(control)
    w = copy(z .* settings.scale)
    w[1] += settings.shift[1] * q[2]
    -sum(abs2, w .- y) / 2 + sum(settings.shift[2] .* q) - sum(abs2, settings.table * q) / 3 + sum(copy(control) .* q)
end
@kernel steered_kernel(q::Vector{Float64}, control::Vector{Float64}, settings::Settings, y::Vector{Float64}) = begin
    z = q .* exp.(control)
    r = z .* settings.scale .- y
    lp = -sum(abs2, r) / 2 + settings.shift[1] * sum(settings.shift[2] .* q) - sum(abs2, settings.table * q) / 3
end

@testset "constant arrays and records beside the parameters" begin
    y, slots, steps = [0.3, -0.2, 0.9], 4, [4, 0, 7, 1]
    steer = External(:slope; inputs = (V, V, Settings), outputs = (Float64, V))
    calmer = FunctionCallee(:calmer, (c, x) -> c .* 0.9 .+ 0.01 .* x)
    p = Procedure(:steer; inputs = [:q => V, :control => V, :settings => Settings, :steps => Int],
        outputs = (:q, :value, :control, :settings), types = (; h = Float64),
        body = [Call((:value, :g), steer, (:q, :control, :settings)), Literal(:h, 0.01),
            Repeat(:steps, [Call(:q, FunctionCallee(:move, (x, g, h) -> x .+ h .* g), (:q, :g, :h)), Call(:control, calmer, (:control, :q)),
                Call((:value, :g), steer, (:q, :control, :settings))])])
    q, control = [0.3 * sin(i * s) for i in 1:3, s in 1:slots], [0.1i - 0.05s for i in 1:3, s in 1:slots]
    settings = (; scale = [1 + i / s for i in 1:3, s in 1:slots], shift = (collect(1.0:slots), [cos(i + s) for i in 1:3, s in 1:slots]),
        table = [sin(i * j * s) for i in 1:2, j in 1:3, s in 1:slots])
    of(s) = (; scale = settings.scale[:, s], shift = (settings.shift[1][s], settings.shift[2][:, s]), table = settings.table[:, :, s])
    bound = prepare(steered_kernel; bound = (; y), want = :lp)
    for (inside, slope) in ((DeviceGradient(steered, y), (q, c, r) -> (g = zero(q);
                (autodiff(ReverseWithPrimal, Const(steered), Active, Duplicated(q, g), Const(c), Const(r), Const(y))[2], g))),
            (DeviceGradient(bound), (q, c, r) -> (g = zero(q); (autodiff(ReverseWithPrimal, Const(bound), Active, Duplicated(q, g), Const(c), Const(r))[2], g))))
        externals = (; slope = inside)
        m = prepare_device(p, slots; storage = storage_needed(p, q[:, 1], control[:, 1], of(1), 3; externals), externals, derivatives = true)
        results = (zero(q), zeros(slots), zero(control), (; scale = zero(q), shift = (zeros(slots), zero(q)), table = zero(settings.table)))
        numbers, inputs = fill(-1, slots), (q, control, settings, steps)
        @test all(iszero, launch!(m, numbers, results, inputs))
        expected = [interpret(p, q[:, s], control[:, s], of(s), steps[s]; externals = (; slope)) for s in 1:slots]
        @test all(s -> results[1][:, s] ≈ expected[s].q && results[2][s] ≈ expected[s].value && results[3][:, s] ≈ expected[s].control, 1:slots)
        # The constants are as they were, and the derivatives' storage is zero again.
        @test results[4] == settings && all(b -> all(iszero, b), m.shadows)
        @test launch_bytes(m, numbers, results, inputs) == 0
        one = prepare_nonallocating(p; externals)
        given = (q[:, 3], control[:, 3], of(3), 7)
        @test one(given...).q ≈ expected[3].q
        bytes(one, given)
        @test bytes(one, given) == 0
        # A constant that all slots share.
        launch!(m, numbers, results, (q, Shared(control[:, 1]), settings, 0))
        @test results[2] ≈ [slope(q[:, s], control[:, 1], of(s))[1] for s in 1:slots]
    end
    # Parameters that all slots share: the slot's own copy carries the derivative.
    start = Procedure(:start; inputs = [:q => V, :control => V, :settings => Settings], outputs = (:value, :g), body = [Assign(:x, :q), Call((:value, :g), steer, (:x, :control, :settings))])
    externals = (; slope = DeviceGradient(steered, y))
    m = prepare_device(start, slots; storage = storage_needed(start, q[:, 1], control[:, 1], of(1); externals) .|> (n -> first(n) => 2last(n)), externals, derivatives = true)
    shared, own = (zeros(slots), zero(q)), (zeros(slots), zero(q))
    @test all(iszero, launch!(m, fill(-1, slots), shared, (Shared(q[:, 2]), control, settings)))
    launch!(m, fill(-1, slots), own, (repeat(q[:, 2], 1, slots), control, settings))
    @test shared == own
    # A density that writes into one is refused.
    for writes in ((q, c, r, y) -> (c[1] = 0.0; sum(q)), (q, c, r, y) -> (c .= q; sum(c)), (q, c, r, y) -> (r.scale .*= 2; sum(q .* r.scale)),
            (q, c, r, y) -> (fill!(r.table, 0.0); sum(q)), (q, c, r, y) -> (view(c, 1:2) .= 1.0; sum(q .* c)))
        @test_throws "write `copy(...)` around it" storage_needed(p, q[:, 1], control[:, 1], of(1), 3; externals = (; slope = DeviceGradient(writes, y)))
    end
end

# Vectors of a list beside the parameters, and lists that the density makes.
@kernel list_density(q::Vector{Float64}, rows::Vector{Vector{Int64}}) = begin
    cells::Vector{Vector{Float64}} = [q[r] .* sum(copy(q[r])) for r in rows]
    plates::Vector{Vector{Float64}} = plate(rows) do r
        q[r] .* sum(copy(q[r]))
    end
    # A cell moves down by less than its length: onto itself.
    whole::Vector{Vector{Float64}} = [q .* sum(q[r]) for r in rows]
    lp::Float64 = sum(abs2, reduce(vcat, cells))
    lp_whole::Float64 = sum(sin, reduce(vcat, whole))
    lp_plate::Float64 = sum(abs2, reduce(vcat, plates))
end
@kernel vector_density(q::Vector{Float64}, y::Vector{Float64}) = begin
    lp::Float64 = -sum(abs2, y .- sum(q)) / 2 - sum(abs2, q)
end
@testset "lists of vectors in a density" begin
    q, rows, ys = [0.3, -0.1, 0.2, 0.4], [[1, 2, 4], [3], [4, 4, 1, 2]], [[0.1, 0.2], [0.5]]
    difference(f) = [(e = [i == k ? 1e-6 : 0.0 for i in 1:4]; (f(q .+ e) - f(q .- e)) / 2e-6) for k in 1:4]
    p = Procedure(:row; inputs = [:q => V, :ys => Vector{V}, :k => Int64], outputs = (:value, :g),
        body = [ReadSlice(:y, :ys, :k; dimension = 1), Call((:value, :g), External(:slope; inputs = (V, V), outputs = (Float64, V)), (:q, :y))])
    m = prepare_nonallocating(p; externals = (; slope = DeviceGradient(KernelCallee(vector_density; want = :lp))))
    for k in 1:2
        @test m(q, ys, k).g ≈ difference(z -> prepare(vector_density)(z, ys[k])) rtol = 1e-6
    end
    p = Procedure(:list; inputs = [:q => V, :rows => Vector{Vector{Int64}}], outputs = (:value, :g),
        body = [Call((:value, :g), External(:slope; inputs = (V, Vector{Vector{Int64}}), outputs = (Float64, V)), (:q, :rows))])
    for want in (:lp, :lp_whole, :lp_plate), r in (rows, [[2, 1]], [[3], [1]])
        m = prepare_nonallocating(p; externals = (; slope = DeviceGradient(KernelCallee(list_density; want))))
        native = prepare(list_density; want)
        @test m(q, r).value ≈ native(q, r)
        @test m(q, r).g ≈ difference(z -> native(z, r)) rtol = 1e-6
    end
end

# Arrays that a function makes which the density calls, also written there and in a plate.
@traceable made_squares(q, n) = sum([q[k]^2 for k in 1:n])
@traceable function made_written(q)
    y::Vector{Float64} = 2 .* q
    y[1] = 0.0
    y .*= q
    sum(y)
end
@kernel made_density(q::Vector{Float64}) = begin
    lp::Float64 = made_squares(q, length(q))
    lp_written::Float64 = made_written(q)
    total::Vector{Float64} = sum(plate(q) do a
        made_squares(q, 2) .* q .* a
    end)
    lp_plate::Float64 = sum(total)
end
@testset "arrays of a function in a density" begin
    q = [0.3, -0.1, 0.7]
    difference(f) = [(e = [i == k ? 1e-6 : 0.0 for i in 1:3]; (f(q .+ e) - f(q .- e)) / 2e-6) for k in 1:3]
    p = Procedure(:made; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), External(:slope; inputs = (V,), outputs = (Float64, V)), (:q,))])
    for want in (:lp, :lp_written, :lp_plate)
        m, native = prepare_nonallocating(p; externals = (; slope = DeviceGradient(KernelCallee(made_density; want)))), prepare(made_density; want)
        @test m(q).value ≈ native(q)
        @test m(q).g ≈ difference(native) rtol = 1e-6
    end
end

end
