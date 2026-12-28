module ProcedureDeviceRuleTests

# Derivative rules called by a method in its device form: for its value a rule runs the
# primal cut of its graph in the slot's storage, and a derivative taken in the slot is the
# one that the graph gives.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using KernelAbstractions: KernelAbstractions
import Enzyme
using Test

const V, M = Vector{Float64}, Matrix{Float64}

# Every derivative here is three times that of the formula, so that a gradient says whose
# derivative it is.
@kernel scaled_graph(x::Vector{Float64}, a::Float64, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = a .* x
    xbar::Vector{Float64} = 3 .* a .* ybar
    abar::Float64 = 3 * sum(ybar .* x)
    return y, xbar, abar
end
const scaled = derivative_rule(scaled_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar, a = :abar), name = :scaled)
@kernel cells_graph(x::Vector{Float64}, a::Float64, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = plate(x, Ref(a)) do v, a
        a * v
    end
    xbar::Vector{Float64} = 3 .* a .* ybar
    abar::Float64 = 3 * sum(ybar .* x)
    return y, xbar, abar
end
const cells = derivative_rule(cells_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar, a = :abar), name = :cells)
@kernel square_graph(x::Float64) = begin
    y::Float64 = x^2
    dx::Float64 = 6x
    return y, dx
end
const square = scalar_derivative_rule(square_graph; primal = :y, partials = (x = :dx,), name = :square)
@kernel square_stored_graph(x::Float64) = begin
    both = [x, x]
    y::Float64 = sum(both .* both) / 2
    dx::Float64 = 6x
    return y, dx
end
const square_stored = scalar_derivative_rule(square_stored_graph; primal = :y, partials = (x = :dx,), name = :square_stored)
@kernel applied_graph(A::Matrix{Float64}, x::Vector{Float64}, dA::Matrix{Float64}, dx::Vector{Float64}) = begin
    y = A * x
    dy = A * dx + dA * x
    return y, dy
end
const applied = derivative_rule(applied_graph; primal = :y, directions = (A = :dA, x = :dx), tangent = :dy, name = :applied)
# A closure that Julia compiles, data from around the graph, and two results in one.
const with_table = let table = [2.0, 3.0]
    derivative_rule(@kernel(table_graph(x::Vector{Float64}, dx::Vector{Float64}) = begin
        listed = [v * table[1] for v in x]
        y = (listed .+ table[2], sum(x .* table[1]))
        dy = (dx .* table[1], sum(dx) * table[1])
        return y, dy
    end); primal = :y, directions = (x = :dx,), tangent = :dy, name = :with_table)
end
const asking = derivative_rule(@kernel(asking_graph(x::AbstractVector{Float64}, dx::AbstractVector{Float64}) = begin
    y = x isa Vector ? 2 .* x : 3 .* x
    dy = 2 .* dx
    return y, dy
end); primal = :y, directions = (x = :dx,), tangent = :dy, name = :asking)

part(x::AbstractArray, s) = copy(selectdim(x, ndims(x), s))
part(x::AbstractVector, s) = x[s]
destination(x::AbstractArray, slots) = zeros(eltype(x), size(x)..., slots)
destination(x::Number, slots) = zeros(typeof(x), slots)
@noinline launch_bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)
# `p` for many slots, on ordinary arrays and compiled as for a GPU, against `expected`.
function check(p, inputs, expected; externals = (;), allocates = false, named = true)
    slots = size(last(inputs), ndims(last(inputs)))
    at(s) = map(x -> part(x, s), inputs)
    values = [expected(at(s)...) for s in 1:slots]
    once = prepare_nonallocating(p; externals)
    results_of(x) = length(first(values)) == 1 ? (x,) : Tuple(x)
    @test all(s -> all(splat(≈), zip(results_of(once(at(s)...)), values[s])), 1:slots)
    m = prepare_device(p, slots; storage = storage_needed(p, at(1)...; externals), externals)
    results = map(x -> destination(x, slots), first(values))
    right() = all(s -> all(((r, e),) -> part(r, s) ≈ e, zip(results, values[s])), 1:slots)
    numbers = launch!(m, fill(-1, slots), results, inputs)
    @test all(iszero, numbers) && right()
    allocates || @test launch_bytes(m, numbers, results, inputs) == 0
    if named
        foreach(r -> fill!(r, NaN), results)
        launch!(KernelAbstractions.CPU(), m, fill!(numbers, -1), results, inputs)
        @test all(iszero, numbers) && right()
    end
    m
end
of_kernel(kernel, types, want; kw...) = Procedure(:evaluate; inputs = [n => T for (n, T) in zip(kernel.have_names, types)],
    outputs = want, body = [Call(length(want) == 1 ? only(want) : want, KernelCallee(kernel; want), Tuple(kernel.have_names))])

const X, A = [1.0 -2.0; 0.5 3.0; 2.0 0.0], [0.5, -2.0]
# Its value is that of one of several kernels, one of them behind a kernel of its own.
@kernel listed(x, a) = begin
    y = [a * v for v in x]
end
@kernel multiplied(x, a) = begin
    y = plate(x, Ref(a)) do v, a
        a * v
    end
end
@kernel summed(x, a) = begin
    y = scan(x, Ref(a); init = 0.0) do carry, v, a
        next = carry + a * v
        (next, next)
    end
end
@kernel one_of(x, a) = begin
    y = a > 0 ? listed(x, a) : a < -1 ? summed(x, a) : x
end
@kernel chosen_graph(x::Vector{Float64}, a::Float64, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = a > 0 ? multiplied(x, a) : a < -1 ? summed(x, a) : x
    xbar::Vector{Float64} = 3 .* a .* ybar
    abar::Float64 = 3 * sum(ybar .* x)
    return y, xbar, abar
end
const chosen = derivative_rule(chosen_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar, a = :abar), name = :chosen)
@kernel chosen_deeper_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
    y::Vector{Float64} = one_of(x, a)
    dy::Vector{Float64} = a .* dx .+ da .* x
    return y, dy
end
const chosen_deeper = derivative_rule(chosen_deeper_graph; primal = :y, directions = (x = :dx, a = :da), tangent = :dy, name = :chosen_deeper)
@kernel choosing(x::Vector{Float64}, a::Float64) = begin
    direct = chosen(x, a)
    deeper = chosen_deeper(x, a)
    inside = sum(2 .* chosen(x, a))
    plated = plate(x, Ref(x)) do v, all
        sum(chosen(all, v))
    end
end

@kernel steps(x::Vector{Float64}, a::Float64) = begin
    direct = scaled(x, a)
    looped = cells(x, a)
    inside = sum(scaled(direct, 2.0) .+ looped)
    entries = map(square, x)
end
@kernel entered(x::Vector{Float64}) = begin
    y = square_stored.(x) .+ square.(x)
end
@kernel placed(x::Vector{Float64}, a::Float64) = begin
    arm = a > 0 ? cells(x, a) : x .+ 1.0
    plated = plate(x, Ref(x)) do v, all
        sum(scaled(all, v)) + square_stored(v)
    end
end
@kernel holding(x::Vector{Float64}) = begin
    (y, s) = with_table(x)
    inside = sum(first(with_table(x)))
end
# The same without a rule.
const holding_plainly = let table = [2.0, 3.0]
    @kernel(holding_plainly_graph(x::Vector{Float64}) = begin
        y = [v * table[1] for v in x]
    end)
end
# A rule that the kernel took from the code around it.
const holding_rules = let first_rule = with_table, second_rule = cells
    @kernel(holding_rules_graph(x::Vector{Float64}) = begin
        y = 2 .* first(first_rule(x)) .+ second_rule(x, 3.0)
    end)
end
# The only array of a rule, with the type of its entries in a variable.
@kernel pair_graph(x::Vector{Float64}, dx::Vector{Float64}) = begin
    T = eltype(x)
    y::Float64 = sum(T[x[1], 2.0])
    dy::Float64 = dx[1]
    return y, dy
end
const pair = derivative_rule(pair_graph; primal = :y, directions = (x = :dx,), tangent = :dy, name = :pair)
@kernel paired(x::Vector{Float64}) = begin
    y = pair(x)
    inside = 2 * pair(x) + 1
end
@testset "the value of a rule in a slot" begin
    check(of_kernel(steps, (V, Float64), (:direct, :looped, :inside, :entries)), (X, A),
        (x, a) -> (a .* x, a .* x, 3 * a * sum(x), x .^ 2))
    check(of_kernel(entered, (V,), (:y,)), (X,), x -> (2 .* x .^ 2,))
    check(of_kernel(placed, (V, Float64), (:arm, :plated)), (X, A),
        (x, a) -> (a > 0 ? a .* x : x .+ 1, x .* sum(x) .+ x .^ 2))
    check(of_kernel(holding, (V,), (:y, :s, :inside)), (X,), x -> (2 .* x .+ 3, 2 * sum(x), 2 * sum(x) + 3 * length(x)))
    check(of_kernel(holding_plainly, (V,), (:y,)), (X,), x -> (2 .* x,))
    check(of_kernel(holding_rules, (V,), (:y,)), (X,), x -> (7 .* x .+ 6,))
    check(of_kernel(paired, (V,), (:y, :inside)), (X,), x -> (x[1] + 2, 2 * x[1] + 5))
    # Each slot takes the arm of its own number.
    one(x, a) = a > 0 ? a .* x : a < -1 ? a .* cumsum(x) : x
    check(of_kernel(choosing, (V, Float64), (:direct, :deeper, :inside, :plated)), ([X X[:, 1]], [0.5, -2.0, -0.5]),
        (x, a) -> (one(x, a), one(x, a), 2 * sum(one(x, a)), [sum(one(x, v)) for v in x]))
    matrices = reshape(collect(1.0:12.0), 2, 3, 2)
    @kernel product(A::Matrix{Float64}, x::Vector{Float64}) = begin
        y = applied(A, x)
    end
    check(of_kernel(product, (M, V), (:y,)), (matrices, X), (A, x) -> (A * x,))
    # The rule as a callee of the method.
    p = Procedure(:direct; inputs = [:x => V, :a => Float64], outputs = (:y,),
        body = [Call(:y, External(:rule; inputs = (V, Float64), outputs = (V,)), (:x, :a))])
    for rule in (scaled, cells)
        check(p, (X, A), (x, a) -> (a .* x,); externals = (; rule))
        @test isbits(ProceduresDevice.device_callee(External(:rule; inputs = (V, Float64), outputs = (V,)), (; rule)))
    end
    # Data that the graph took from around it goes with the kernel.
    p = of_kernel(holding, (V,), (:y, :s))
    seen = Ref(0)
    prepare_device(p, 2; storage = [Float64 => 99, Int => 9, Bool => 9], to = x -> (x == [2.0, 3.0] && (seen[] += 1); x))
    @test seen[] >= 1
end

@kernel asks(x::Vector{Float64}) = begin
    y = asking(x)
    inside = sum(asking(x))
end
# The same question in a rule that a gradient can go back through.
const asking_back = derivative_rule(@kernel(asking_back_graph(x::AbstractVector{Float64}, ybar::AbstractVector{Float64}) = begin
    y = x isa Vector ? 2 .* x : 3 .* x
    xbar = 2 .* ybar
    return y, xbar
end); primal = :y, covector = :ybar, cotangents = (x = :xbar,), name = :asking_back)
@kernel of_asking(q::Vector{Float64}) = begin
    lp::Float64 = sum(2 .* asking_back(q))
end
@testset "a rule that asks for the type of an array gets Julia's answer" begin
    check(of_kernel(asks, (V,), (:y, :inside)), (X,), x -> (2 .* x, 2 * sum(x)))
    # In a density too, which takes the rule's own derivative.
    slope = External(:slope; inputs = (V,), outputs = (Float64, V))
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), slope, :q)])
    value, g = prepare_nonallocating(p; externals = (; slope = DeviceGradient(KernelCallee(of_asking))))(X[:, 1])
    native = zeros(3)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(prepare(of_asking)), Enzyme.Active, Enzyme.Duplicated(X[:, 1], native))
    @test value ≈ 4 * sum(X[:, 1]) && g ≈ native
end

@kernel of_scaled(q::Vector{Float64}) = begin
    lp::Float64 = sum(scaled(q, 0.5))
end
@kernel of_cells(q::Vector{Float64}) = begin
    lp::Float64 = sum(2 .* cells(q, 0.5))
end
@kernel of_chosen(q::Vector{Float64}) = begin
    lp::Float64 = sum(2 .* chosen(q, 0.5))
end
@kernel of_square(q::Vector{Float64}) = begin
    terms = plate(q) do v
        square(v)
    end
    lp::Float64 = sum(terms)
end
@kernel of_stored(q::Vector{Float64}) = begin
    terms = plate(q) do v
        square_stored(v)
    end
    lp::Float64 = sum(terms)
end
const of_held = let rule = cells
    @kernel(of_held_graph(q::Vector{Float64}) = begin
        lp::Float64 = sum(2 .* rule(q, 0.5))
    end)
end
# A child kernel with a scan that calls a rule with storage of its own, in an arm of a cell.
@kernel squares(x::Vector{Float64}, a::Float64) = begin
    y = scan(x, Ref(a); init = 0.0) do carry, v, a
        next = carry + a * square_stored(v)
        (next, next)
    end
end
@kernel of_child(q::Vector{Float64}) = begin
    terms = plate(q, Ref(q)) do v, q
        v > 0.9 ? last(squares(q, 2.0)) : square(v)
    end
    lp::Float64 = sum(terms)
end
@testset "a gradient in a slot takes the derivative of the rule" begin
    slope = External(:slope; inputs = (V,), outputs = (Float64, V))
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), slope, :q)])
    for (kernel, expected) in ((of_scaled, q -> (sum(q) / 2, fill(1.5, 3))), (of_cells, q -> (sum(q), fill(3.0, 3))),
                               (of_held, q -> (sum(q), fill(3.0, 3))), (of_chosen, q -> (sum(q), fill(3.0, 3))),
                               (of_square, q -> (sum(abs2, q), 6 .* q)), (of_stored, q -> (sum(abs2, q), 6 .* q)),
                               (of_child, q -> (4 * sum(abs2, q) + q[2]^2, 24 .* q .+ [0.0, 6 * q[2], 0.0])))
        q = X[:, 1]
        value, g = prepare_nonallocating(p; externals = (; slope = DeviceGradient(KernelCallee(kernel))))(q)
        @test value ≈ expected(q)[1] && g ≈ expected(q)[2]
        native = zero(q)
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(prepare(kernel)), Enzyme.Active, Enzyme.Duplicated(q, native))
        @test native ≈ g
    end
end

end
