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
# A comprehension is an array of Julia's own at once.
@kernel entries_graph(x::Vector{Float64}, a::Float64, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = [a * v for v in x]
    xbar::Vector{Float64} = 3 .* a .* ybar
    abar::Float64 = 3 * sum(ybar .* x)
    return y, xbar, abar
end
const entries = derivative_rule(entries_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar, a = :abar), name = :entries)
@kernel of_entries(q::Vector{Float64}) = begin
    lp::Float64 = sum(entries(q, 0.5))
end
@kernel of_entries_twice(q::Vector{Float64}) = begin
    lp::Float64 = sum(2 .* entries(q, 0.5))
end
@testset "a gradient in a slot takes the derivative of the rule" begin
    slope = External(:slope; inputs = (V,), outputs = (Float64, V))
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), slope, :q)])
    for (kernel, expected) in ((of_scaled, q -> (sum(q) / 2, fill(1.5, 3))), (of_entries, q -> (sum(q) / 2, fill(1.5, 3))),
                               (of_entries_twice, q -> (sum(q), fill(3.0, 3))), (of_cells, q -> (sum(q), fill(3.0, 3))),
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
    # A function that writes into `q` once the rule has read it. With the written entries the rule's derivative would be another one.
    writing(rule) = function (q)
        y = rule(q)
        q[1] = 7.0
        sum(y) + 0.0 * sum(q)
    end
    reading(rule) = q -> sum(rule(q)) + 0.0 * sum(q)
    for (rule, slope_of) in ((q -> scaled(q, 0.5), q -> fill(1.5, 3)), (q -> 2 .* cells(q, 0.5), q -> fill(3.0, 3)))
        q = X[:, 1]
        m = prepare_nonallocating(p; externals = (; slope = DeviceGradient(writing(rule))))
        for call in 1:2
            @test_throws "changes an array that it is given" m(q)
            @test q == X[:, 1]
        end
        value, g = prepare_nonallocating(p; externals = (; slope = DeviceGradient(reading(rule))))(q)
        @test value ≈ sum(rule(q)) && g ≈ slope_of(q) && q == X[:, 1]
    end
end

# Rules of numbers whose graph does not say so. The derivative is three times that of the formula.
@kernel tripled_graph(x, ybar) = begin
    y = 2 * x
    xbar = 6 * ybar
    return y, xbar
end
const tripled = derivative_rule(tripled_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar,), name = :tripled)
@kernel of_numbers(q::Vector{Float64}) = begin
    terms = plate(q) do v
        tripled(v)
    end
    lp::Float64 = sum(terms)
end
@kernel of_no_rule(q::Vector{Float64}) = begin
    lp::Float64 = sum(abs2, q)
end
# A rule that only a function names which the density calls, and one within a function that it makes.
calls_square(v) = square(v) + 1.0
@kernel of_function_calling(q::Vector{Float64}) = begin
    lp::Float64 = sum(calls_square, q)
end
scaled_by(a, q) = sum(v -> a * square(v), q)
# Values that hold a rule, some of which are called.
struct Holder{F}
    rule::F
end
(h::Holder)(v) = h.rule(v)
struct OnlySquare
    rule::typeof(square)
end
(h::OnlySquare)(v) = h.rule(v)
struct NamesSquare end
(::NamesSquare)(v) = square(v)
const square_in_ref, square_in_any, square_in_dict = Ref(square), Ref{Any}(square), Dict(:rule => square)
@kernel of_rule_in_data(q::Vector{Float64}, h) = begin
    lp::Float64 = sum(h.rule, q)
end
# Compiled for a device, as `CPU()` does it since version 0.10, a kernel would get the
# derivative of the formula. For its value such a kernel calls the rule as ever.
@testset "a gradient with a rule is not compiled for a device" begin
    slope = External(:slope; inputs = (V,), outputs = (Float64, V))
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), slope, :q)])
    value, g = zeros(2), zeros(3, 2)
    if pkgversion(KernelAbstractions) >= v"0.10"
        by_name, held, made = q -> sum(square, q), let rule = square; q -> sum(rule, q) end, q -> scaled_by(2.0, q)
        in_values = map(h -> (q -> sum(h, q)), (Holder(square), OnlySquare(square), NamesSquare()))
        in_refs = (q -> sum(square_in_ref[], q), q -> sum(v -> square_in_any[](v)::Float64, q), q -> sum(v -> square_in_dict[:rule](v), q))
        # The last ones get the rule as data that the gradient has beside its density.
        gradients = (map(DeviceGradient, (KernelCallee(of_square), KernelCallee(of_function_calling), by_name, held))...,
                     map(DeviceGradient, (in_values..., in_refs..., q -> sum(NamesSquare(), q), KernelCallee(of_rule_in_data; bound = (; h = Holder(square)))))...,
                     DeviceGradient((q, f) -> sum(f, q), square), DeviceGradient((q, h) -> sum(h.rule, q), Holder(square)))
        native = zeros(3)
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(prepare(of_child)), Enzyme.Active, Enzyme.Duplicated(X[:, 1], native))
        for (gradient, own) in ((DeviceGradient(KernelCallee(of_child)), native), map(gradient -> (gradient, 6 .* X[:, 1]), gradients)..., (DeviceGradient(made), 12 .* X[:, 1]), (DeviceGradient(KernelCallee(of_numbers)), fill(6.0, 3)))
            externals = (; slope = gradient)
            m = prepare_device(p, 2; storage = [Float64 => 400, Int => 99, Bool => 99], externals)
            fill!(g, NaN)
            @test_throws "would not use the derivative that the rule" launch!(KernelAbstractions.CPU(), m, fill(-1, 2), (value, g), (X[:, 1:2],))
            @test all(isnan, g)
            # On a processor each has the derivative of the rule.
            @test prepare_nonallocating(p; externals)(X[:, 1]).g ≈ own
        end
    end
    # A dictionary counts by its entries, and not by what the storage behind them has in the other places.
    rules_held(x) = length(ReactiveKernels._rules_in(q -> sum(q) + length(x)))
    emptied, itself = Dict(:rule => NamesSquare()), IdDict{Any,Any}()
    delete!(emptied, :rule), sizehint!(emptied, 100)
    itself[:itself] = itself
    @test all(iszero ∘ rules_held, (Dict{Symbol,NamesSquare}(), sizehint!(Dict{Symbol,NamesSquare}(), 100), emptied, IdDict{Symbol,NamesSquare}(), Base.ImmutableDict{Symbol,NamesSquare}(), itself))
    itself[:rule] = square
    @test all(==(1) ∘ rules_held, (Dict(:rule => NamesSquare()), Dict(NamesSquare() => 1), IdDict(:rule => square), Base.ImmutableDict(:rule => square), itself))
    # A name held in a value can refer to a rule or shared data. Its compiler binding is neither.
    @test only(ReactiveKernels._rules_in(GlobalRef(@__MODULE__, :square))) === square
    @test only(ReactiveKernels._reached_from(GlobalRef(@__MODULE__, :X), true)[3]) === X
    @test isempty(ReactiveKernels._reached_from(GlobalRef(@__MODULE__, :no_such_rule), true)[3])
    @test prepare_nonallocating(p; externals = (; slope = DeviceGradient((q, f) -> sum(f, q), square)))(X[:, 1]).g ≈ 6 .* X[:, 1]
    @test prepare_nonallocating(p; externals = (; slope = DeviceGradient(KernelCallee(of_numbers))))(X[:, 1]).g ≈ fill(6.0, 3)
    # Without a rule nothing is refused. Asked of the check, as a launch would also need Julia to
    # compile Enzyme's kernel, which 1.10.12 may not where Enzyme was loaded first.
    bound(density) = ProceduresDevice.device_callees(p; externals = (; slope = DeviceGradient(density)))
    for density in (KernelCallee(of_no_rule), q -> sum(abs2, q))
        @test ReactiveKernels.check_rules_compile(bound(density))
    end
    @test_throws "that the rule `square` gives" ReactiveKernels.check_rules_compile(bound(KernelCallee(of_square)))
end

# Arrays that the density computes, from `q`, from a number of it and from data beside it.
@kernel of_expression(q::Vector{Float64}) = begin
    lp::Float64 = sum(entries(q[1] .* q, q[2]))
end
@kernel of_entries_of_entries(q::Vector{Float64}) = begin
    lp::Float64 = sum(entries(entries(q[2:3], 0.5), 2.0)) + sum(abs2, q)
end
@traceable of_function(q) = sum(entries(q, 0.5)) + sum(scaled(q, 0.5))
@kernel of_data_scaled(q::Vector{Float64}, d::Vector{Float64}) = begin
    lp::Float64 = sum(scaled(d, q[1])) + sum(scaled(reshape(d, 3), q[2])) + sum(scaled(d .* q, 0.5))
end
@kernel of_data_cells(q::Vector{Float64}, d::Vector{Float64}) = begin
    lp::Float64 = sum(cells(d, q[1])) + sum(cells(reshape(d, 3), q[2])) + sum(cells(d .* q, 0.5))
end
@kernel of_data_entries(q::Vector{Float64}, d::Vector{Float64}) = begin
    lp::Float64 = sum(entries(d, q[1])) + sum(entries(reshape(d, 3), q[2])) + sum(entries(d .* q, 0.5))
end
# Data that a rule declares to have no derivative, alone, as a view, in another shape and as a list.
@kernel fixed_graph(x::AbstractArray{Float64}, a::Float64, ybar::Float64) = begin
    y::Float64 = a * sum(x)
    abar::Float64 = 3 * ybar * sum(x)
    return y, abar
end
const fixed = derivative_rule(fixed_graph; primal = :y, covector = :ybar, cotangents = (x = nothing, a = :abar), name = :fixed)
@kernel of_fixed(q::Vector{Float64}, d::Vector{Float64}) = begin
    lp::Float64 = fixed(d, q[1]) + fixed(view(d, 2:3), q[2]) + fixed(reshape(d, 3, 1), q[3])
end
@kernel of_rows(q::Vector{Float64}, d::Vector{Vector{Float64}}) = begin
    t = plate(d) do row
        fixed(row, q[1])
    end
    lp::Float64 = sum(t) + sum(q)
end
# What a rule can ask of the array that it is given: its type, where a view stands in the array
# behind it and how large that is, and whether two views have the same one.
@kernel by_place_graph(x::AbstractVector{Float64}, ybar::Vector{Float64}) = begin
    place::Float64 = x isa Vector ? 1.0 : first(parentindices(x)[1]) + size(parent(x), 1)
    y::Vector{Float64} = place .* x
    xbar::Vector{Float64} = 3 .* place .* ybar
    return y, xbar
end
const by_place = derivative_rule(by_place_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar,), name = :by_place)
@kernel by_parent_graph(x::AbstractVector{Float64}, z::AbstractVector{Float64}, ybar::Float64) = begin
    y::Float64 = parent(x) === parent(z) ? sum(x) : 100 * sum(x)
    xbar::Vector{Float64} = fill(parent(x) === parent(z) ? 3 * ybar : 300 * ybar, length(x))
    zbar::Vector{Float64} = zeros(length(z))
    return y, xbar, zbar
end
const by_parent = derivative_rule(by_parent_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar, z = :zbar), name = :by_parent)
@kernel of_places(q::Vector{Float64}) = begin
    lp::Float64 = sum(by_place(q)) + sum(by_place(view(q, 2:3))) + sum(by_place(view(q, [3, 2, 3])))
end
# Functions of someone's own, which no name here says to write. `seen` only reads.
zeroed(x) = (x[1] = 0.0; x)
emptied(x) = (resize!(x, 0); x)
behind(x) = (parent(x)[1] = 0.0; x)
moved_on(x) = (parentindices(x)[1][1] = 1; x)
unsigned(x) = (x[2] = 0.0; x)
seen(x) = x
stops(x) = (x[1] = 0.0; error("stopped inside"))
written_by(f, name) = derivative_rule(@kernel(written_graph(x::AbstractVector{Float64}, a::Float64, ybar::Float64) = begin
    y::Float64 = 2 * a * sum(f(x))
    abar::Float64 = 6 * ybar * sum(x)
    return y, abar
end); primal = :y, covector = :ybar, cotangents = (x = nothing, a = :abar), name)
const zeroes, empties, writes_behind, writes_indices, writes_sign, only_sees, fails = map(written_by, (zeroed, emptied, behind, moved_on, unsigned, seen, stops),
    (:zeroes, :empties, :writes_behind, :writes_indices, :writes_sign, :only_sees, :fails))
# The value reads its array, and the derivative writes into it.
@kernel zeroes_later_graph(x::Vector{Float64}, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = 2 .* x
    xbar::Vector{Float64} = 6 .* ybar .+ 0 .* zeroed(x)
    return y, xbar
end
const zeroes_later = derivative_rule(zeroes_later_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar,), name = :zeroes_later)
# Only a function that a rule calls names this array: in its value, or in its derivative alone.
const known_to_a_rule = [1.0, 2.0, 3.0]
same_or_double(x) = x === known_to_a_rule ? x : 2 .* x
const compares = written_by(same_or_double, :compares)
@kernel compares_later_graph(x::Vector{Float64}, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = 2 .* x
    xbar::Vector{Float64} = 6 .* ybar .+ 0 .* same_or_double(x)
    return y, xbar
end
const compares_later = derivative_rule(compares_later_graph; primal = :y, covector = :ybar, cotangents = (x = :xbar,), name = :compares_later)
@kernel with_zeroes(q::Vector{Float64}, d, i) = begin; lp::Float64 = zeroes(d, q[1]) + sum(q); end
@kernel with_zeroes_view(q::Vector{Float64}, d, i) = begin; lp::Float64 = zeroes(view(d, 2:3), q[1]) + sum(q); end
@kernel with_empties(q::Vector{Float64}, d, i) = begin; lp::Float64 = empties(d, q[1]) + sum(q); end
@kernel with_behind(q::Vector{Float64}, d, i) = begin; lp::Float64 = writes_behind(view(d, 2:3), q[1]) + sum(q); end
@kernel with_indices(q::Vector{Float64}, d, i) = begin; lp::Float64 = writes_indices(view(d, i), q[1]) + sum(q); end
@kernel with_sign(q::Vector{Float64}, d, i) = begin; lp::Float64 = writes_sign(d, q[1]) + sum(q); end
@kernel with_later(q::Vector{Float64}, d, i) = begin; lp::Float64 = sum(zeroes_later(q)); end
@kernel with_step(q::Vector{Float64}, d, i) = begin; lp::Float64 = sum(entries(q, 0.5)) + sum(zeroed(q)); end
@kernel with_failure(q::Vector{Float64}, d, i) = begin; lp::Float64 = fails(d, q[1]) + sum(q); end
@kernel with_seen(q::Vector{Float64}, d, i) = begin; lp::Float64 = only_sees(view(d, i), q[1]) + sum(q); end
struct HoldsData <: Real; c::Any end
@kernel with_inputs(q::Vector{Float64}, d::Vector{Float64}) = begin
    lp::Float64 = by_parent(view(q, 1:2), view(q, 2:3)) + fixed(d, q[1]) + sum(scaled(d, q[2]))
end
@kernel with_fixed_input(q::Vector{Float64}, d::Vector{Float64}) = begin; lp::Float64 = by_parent(view(q, 1:2), view(q, 2:3)) + fixed(d, q[1]); end
@kernel writes_input(q::Vector{Float64}, d::Vector{Float64}) = begin; lp::Float64 = zeroes(d, q[1]) + sum(q); end
# A function among the data. With data only, `f(d)`, it would be called once, when the kernel is prepared.
scaled_total(x, a) = a * sum(x)
zeroed_and_scaled(x, a) = (x[1] = 0.0; a * sum(x))
@kernel with_function(q::Vector{Float64}, d::Vector{Float64}, f) = begin; lp::Float64 = sum(entries(q, 0.5)) + f(d, q[1]); end
# Without a rule, but with a function that takes only a `Vector`.
only_vectors(x::Vector{Float64}) = sum(x)
@kernel with_vectors(q::Vector{Float64}, d::Vector{Float64}) = begin; lp::Float64 = only_vectors(2 .* q) + sum(d); end
# A kernel with data of its own, which returns an array that it keeps, and one that it computes.
@kernel keeping_graph(q::Vector{Float64}, d::Vector{Float64}) = begin
    kept::Vector{Float64} = exp.(d)
    computed::Vector{Float64} = q .* kept
    return computed, kept
end
const keeping = prepare(keeping_graph; want = (:computed, :kept), bound = (; d = [0.5, 1.5, 0.25]))
@kernel with_kept(q::Vector{Float64}) = begin; r = keeping(q); lp::Float64 = sum(entries(q, 0.5)) + only_vectors(r[1]) + only_vectors(r[2]); end
# Functions with data beside `q`. The method for `q` alone gives the rule a number, and is not the one that is called.
with_data(q, d) = sum(tripled(q)) + sum(d)
also_alone(q) = tripled(first(q))
also_alone(q, d) = sum(tripled(q)) + sum(d)
number_with_data(q, d) = tripled(first(q)) + sum(d)
number_alone_too(q) = sum(tripled(q))
number_alone_too(q, d) = tripled(first(q)) + sum(d)
const named_by_a_density = [1.0, 2.0]
# The rule for an array and for a number at once.
@kernel of_both(q::Vector{Float64}) = begin
    lp::Float64 = sum(tripled(q)) * tripled(q[1])
end
@traceable through(v) = tripled(v) + 1.0
@kernel of_numbers_within(q::Vector{Float64}) = begin
    lp::Float64 = sum(through, q) + tripled(exp(q[1]))
end
# Stands in for the arrays of a graphics card.
struct Card{T,N} <: AbstractArray{T,N}
    held::Array{T,N}
end
Base.size(x::Card) = size(x.held)
Base.IndexStyle(::Type{<:Card}) = IndexLinear()
Base.getindex(x::Card, i::Int) = x.held[i]
Base.setindex!(x::Card, v, i::Int) = (x.held[i] = v)
Base.similar(::Card, ::Type{T}, dims::Dims) where {T} = Card(Array{T}(undef, dims))
@testset "a density that gives a rule an array runs with Julia's own" begin
    slope = External(:slope; inputs = (V,), outputs = (Float64, V))
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), slope, :q)])
    gradient_of(density, data...) = prepare_nonallocating(p; externals = (; slope = DeviceGradient(density, data...)))
    form(m) = last(m.callees).density
    # No run is started again to find the form.
    decided(m) = (@atomic m.later.callees) === nothing
    # The same prepared method for one position after another, against the native derivative.
    function agrees(density, prepared, positions = (X[:, 1], X[:, 2], X[:, 1]))
        inside = gradient_of(density)
        all(positions) do q
            value, g = inside(copy(q))
            native = zero(q)
            _, primal = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(prepared), Enzyme.Active, Enzyme.Duplicated(copy(q), native))
            value ≈ primal && g ≈ native
        end && decided(inside)
    end
    bound(kernel; data...) = KernelCallee(kernel; bound = (; data...))
    for kernel in (of_scaled, of_cells, of_entries, of_entries_twice, of_expression, of_entries_of_entries, of_places)
        @test agrees(KernelCallee(kernel), prepare(kernel))
        @test form(gradient_of(KernelCallee(kernel))) isa ProceduresDevice.OnJulias{<:PreparedKernel}
    end
    # q[1] * q[2] * sum(q), three times its derivative through each argument.
    @test gradient_of(KernelCallee(of_expression))(X[:, 1]).g ≈ [6.75, 12.0, 1.5]
    # An array of data and one computed from data and `q`: a call that earlier versions gave.
    d = [10.0, 20.0, 30.0]
    for kernel in (of_data_scaled, of_data_cells, of_data_entries, of_fixed)
        @test agrees(bound(kernel; d), prepare(kernel; bound = (; d)))
    end
    lists = [[1.0, 2.0], [3.0, 4.0, 5.0]]
    @test agrees(bound(of_rows; d = lists), prepare(of_rows; bound = (; d = lists)))
    # A function as the density: 1 would be the derivative of the two formulas.
    @test gradient_of(of_function)(X[:, 1]).g ≈ fill(3.0, 3)
    @test gradient_of(q -> sum(entries(q[1] .* q, 0.5)))(X[:, 1]).g ≈ [6.75, 1.5, 1.5]
    # Data that the method is given beside the position.
    both = Procedure(:density; inputs = [:q => V, :d => V], outputs = (:value, :g),
        body = [Call((:value, :g), External(:slope; inputs = (V, V), outputs = (Float64, V)), (:q, :d))])
    with_input(kernel) = prepare_nonallocating(both; externals = (; slope = DeviceGradient(KernelCallee(kernel))))
    @test with_input(with_fixed_input)(X[:, 1], d).g ≈ [183.0, 3.0, 0.0]
    # The same data also for a rule that can differentiate it. On Julia 1.12 Enzyme gave it to `fixed` as something to
    # differentiate, which that rule refuses, while Julia did not inline the call of a prepared kernel.
    @test with_input(with_inputs)(X[:, 1], d).g ≈ [183.0, 183.0, 0.0]
    @test_throws "changes an array that it is given" with_input(writes_input)(X[:, 1], d)
    # A write into what a function is given is an error at every call, and only into a copy: of the
    # array, of the one behind a view, of the indices of a view, of its length or of a sign.
    for (kernel, what) in ((with_zeroes, "changes an array"), (with_zeroes_view, "changes an array"), (with_empties, "changes an array"), (with_behind, "changes an array"),
                           (with_indices, "changes an array"), (with_sign, "changes an array"), (with_later, "changes an array"), (with_step, "changes an array"), (with_failure, "changes an array"))
        q, d, i = X[:, 1], [NaN, -0.0, 30.0], [2, 3, 2]
        inside = gradient_of(bound(kernel; d, i))
        for _ in 1:2
            @test_throws what inside(q)
            @test q == X[:, 1] && isequal(d, [NaN, -0.0, 30.0]) && i == [2, 3, 2]
        end
        @test decided(inside)
    end
    # A function that only reads gets the copies too, also of a `NaN` and of `-0.0`, and is no error.
    let d = [NaN, -0.0, 30.0], i = [2, 3, 2], inside = gradient_of(bound(with_seen; d, i))
        @test inside(X[:, 1]).g ≈ [181.0, 1.0, 1.0] && inside(X[:, 1]).g ≈ [181.0, 1.0, 1.0]
        @test form(inside) isa ProceduresDevice.OnJulias{<:ProceduresDevice.OnCopies}
    end
    # One array that several values hold is one array in the copy, too.
    let d = [1.0, 2.0, 3.0], copies = IdDict{Any,Any}(), given = (d, view(d, 2:3), (; rows = [d, view(d, 1:2)], k = Dict(:d => d)))
        own = ProceduresDevice._on_copies(given, copies)
        @test own[1] !== d && parent(own[2]) === own[1] && own[3].rows[1] === own[1] && parent(own[3].rows[2]) === own[1] && own[3].k[:d] === own[1]
        same() = all(((x, y),) -> ProceduresDevice._is_as_given(y, x, copies), copies)
        @test same()
        own[3].rows[1] = copy(own[1])
        @test !same()
    end
    # A number can hold an array that its type does not name, and its digits can have an address of their own.
    let number = HoldsData([1.0, 2.0]), copies = IdDict{Any,Any}(), given = ([number], Any[number, 1.0], [big(1) // 3], [big"1.5"], [Complex(big"1.5", big"2")])
        own = ProceduresDevice._on_copies(given, copies)
        same() = all(((x, y),) -> ProceduresDevice._is_as_given(y, x, copies), copies)
        @test same() && own[1][1].c !== number.c
        own[1][1].c[1] = 99.0
        @test !same() && number.c == [1.0, 2.0]
    end
    # Arrays of the data share memory in the copies as before, for a density that asks and only reads.
    let d = [1.0, 2.0, 3.0, 4.0]
        shared(q, d, y) = (Base.mightalias(d, y) ? 2.0 : 3.0) * sum(entries(q, 0.5))
        same(q, d, y) = (d === y ? 2.0 : 3.0) * sum(entries(q, 0.5))
        for (density, y, factor) in ((shared, reshape(d, 2, 2), 2.0), (shared, view(d, 2:3), 2.0), (shared, copy(d), 3.0), (same, d, 2.0), (same, vec(reshape(d, 2, 2)), 3.0))
            @test density(X[:, 1], d, y) ≈ factor * 1.75
            inside = gradient_of(density, d, y)
            @test all(_ -> (r = inside(X[:, 1]); r.value ≈ factor * 1.75 && r.g ≈ fill(1.5 * factor, 3)), 1:2)
        end
        GC.@preserve d begin
            inside = gradient_of(shared, d, unsafe_wrap(Array, pointer(d, 2), 2))
            @test_throws "Two of them overlap in memory" inside(X[:, 1])
        end
        # One that a function also captured or names would have a copy that is another array for it: nothing is run.
        entered, before = Ref(0), copy(d)
        holding = let d = d; (q, y) -> (entered[] += 1; shared(q, d, y)); end
        naming(q, y) = (entered[] += 1; shared(q, named_by_a_density, y))
        writing = let d = d; (q, y) -> (entered[] += 1; y[1] += 1; sum(d) + sum(entries(q, 0.5))); end
        stopping = let d = d; (q, y) -> (entered[] += 1; s = sum(d) + sum(entries(q, 0.5)); y[1] += 1; s < 1e9 && error("after the write"); s); end
        in_a_dict = let held = Dict(:d => d); (q, y) -> (entered[] += 1; shared(q, held[:d], y)); end
        within = let held = (; list = Any[d]); (q, y) -> (entered[] += 1; shared(q, held.list[1], y)); end
        for (density, y) in ((holding, d), (holding, reshape(d, 2, 2)), (holding, view(d, 2:3)), (naming, named_by_a_density), (writing, d), (stopping, d), (within, d), (within, [d]), (in_a_dict, d))
            inside = gradient_of(density, y)
            for call in 1:2
                @test_throws "also captured or names" inside(X[:, 1])
            end
        end
        # Nor is it where only a rule's own function names the array. A copy of it is another one natively as well.
        by_a_rule, by_its_derivative = (q, y) -> (entered[] += 1; compares(y, q[1]) + sum(q)), (q, y) -> (entered[] += 1; sum(compares_later(q)) + sum(y))
        for density in (by_a_rule, by_its_derivative)
            inside = gradient_of(density, known_to_a_rule)
            for call in 1:2
                @test_throws "also captured or names" inside(X[:, 1])
            end
        end
        @test entered[] == 0 && d == before && named_by_a_density == [1.0, 2.0] && known_to_a_rule == [1.0, 2.0, 3.0]
        for (density, value, g) in ((by_a_rule, 27.5, [37.0, 1.0, 1.0]), (by_its_derivative, 13.0, fill(6.0, 3)))
            inside = gradient_of(density, copy(known_to_a_rule))
            @test all(_ -> (r = inside(X[:, 1]); r.value ≈ value && r.g ≈ g), 1:2)
        end
        # A captured array that is another one stays allowed, and one that is captured only.
        for density in (let other = copy(d); (q, y) -> shared(q, other, y) end, let d = d; (q, y) -> shared(q, d, y) end)
            inside = gradient_of(density, copy(d))
            @test all(_ -> (r = inside(X[:, 1]); r.value ≈ 5.25 && r.g ≈ fill(4.5, 3)), 1:2)
        end
        rows = [[1.0, 2.0], [3.0], [4.0, 5.0], [6.0]]
        (m, l, r), _ = ProceduresDevice._joint_copies((reshape(rows, 2, 2), rows, reshape(rows[1], 1, 2)))
        @test m[1, 1] === l[1] && l[1] !== rows[1] && Base.mightalias(m, l) && Base.mightalias(r, l[1]) && (vec(m), l, vec(r)) == (rows, rows, rows[1])
    end
    let given = [big"1.5", big"2.0"], copies = IdDict{Any,Any}(), own = ProceduresDevice._on_copies(given, copies)
        same() = all(((x, y),) -> ProceduresDevice._is_as_given(y, x, copies), copies)
        @test same()
        own[2] = big"2.5"
        @test !same()
    end
    # The copy of a kernel that returns an array which it keeps is as given until that array changes.
    @test form(gradient_of(KernelCallee(with_kept))) isa ProceduresDevice.OnJulias{<:ProceduresDevice.OnCopies}
    @test agrees(KernelCallee(with_kept), prepare(with_kept))
    let copies = IdDict{Any,Any}(), own = ProceduresDevice._on_copies(keeping, copies), q = X[:, 1], (computed, kept) = keeping(q)
        same() = all(((x, y),) -> ProceduresDevice._is_as_given(y, x, copies), copies)
        @test same() && own(q) == (computed, kept)
        stored = filter(p -> first(p) isa Vector{Float64} && first(p) == kept, collect(copies))
        @test !isempty(stored)
        foreach(p -> last(p)[1] = 0.0, stored)
        @test !same() && keeping(q) == (computed, kept)
    end
    # A function among the data of the kernel.
    d = [10.0, 20.0, 30.0]
    @test_throws "changes an array" gradient_of(bound(with_function; d, f = zeroed_and_scaled))(X[:, 1])
    @test d == [10.0, 20.0, 30.0]
    let inside = gradient_of(bound(with_function; d, f = scaled_total))
        @test inside(X[:, 1]).g ≈ [61.5, 1.5, 1.5] && form(inside) isa ProceduresDevice.OnJulias{<:ProceduresDevice.OnCopies}
    end
    # What needs no copies gets none: a rule beside Julia's functions only, and any density without a rule.
    @test form(gradient_of(bound(of_data_entries; d))) isa ProceduresDevice.OnJulias{<:PreparedKernel}
    without = gradient_of(bound(with_vectors; d))
    @test without(X[:, 1]).g ≈ fill(2.0, 3)
    without_rule = decided(without) ? form(without) : last(@atomic without.later.callees).density
    @test without_rule isa ProceduresDevice.OnJulias && !(without_rule isa ProceduresDevice.OnJulias{<:ProceduresDevice.OnCopies})
    # A step before the gradient, and one inside it, run once: at the first call as at the next.
    before, inside = Ref(0), Ref(0)
    counted(x) = (inside[] += 1; x)
    Enzyme.EnzymeRules.inactive(::typeof(counted), args...) = nothing
    counting = Procedure(:counting; inputs = [:q => V], outputs = (:value, :g),
        body = [Call((:r,), External(:step; inputs = (V,), outputs = (V,)), :q), Call((:value, :g), slope, :r)])
    for density in (q -> counted(1.0) * sum(entries(q, 0.5)), q -> counted(1.0) * sum(tripled(q)), q -> counted(1.0) * sum(tripled, q))
        m = prepare_nonallocating(counting; externals = (; step = q -> (before[] += 1; copy(q)), slope = DeviceGradient(density)))
        for call in 1:2
            before[] = inside[] = 0
            m(X[:, 1])
            @test before[] == 1 && inside[] == 1
        end
        @test decided(m)
    end
    # The data of the gradient are among what the density is called with. They decide which method that is.
    let d = [10.0, 20.0, 30.0], first_only = [6.0, 0.0, 0.0]
        for (density, arrays, value, g) in ((with_data, true, 67.0, fill(6.0, 3)), (also_alone, true, 67.0, fill(6.0, 3)),
                                            (number_with_data, false, 62.0, first_only), (number_alone_too, false, 62.0, first_only),
                                            ((q, f) -> sum(f(q)), true, 7.0, fill(6.0, 3)), ((q, f) -> f(first(q)), false, 2.0, first_only))
            data = density isa Union{typeof(with_data),typeof(also_alone),typeof(number_with_data),typeof(number_alone_too)} ? d : tripled
            m = prepare_nonallocating(counting; externals = (; step = q -> (before[] += 1; copy(q)), slope = DeviceGradient((q, d) -> counted(1.0) * density(q, d), data)))
            for call in 1:2
                before[] = inside[] = 0
                result = m([1.0, 0.5, 2.0])
                @test result.value ≈ value && result.g ≈ g && before[] == 1 && inside[] == 1
            end
            @test decided(m) && (form(m) isa ProceduresDevice.OnJulias) == arrays && d == [10.0, 20.0, 30.0]
            # As the density itself, without a function around it.
            @test (form(gradient_of(density, data)) isa ProceduresDevice.OnJulias) == arrays
        end
    end
    # A rule in a value: one of arrays, one of numbers, and one that comes out of a container of anything.
    let held = Holder(tripled), anything = Any[tripled], by_name = Dict{Symbol,Any}(:rule => tripled)
        # On Julia 1.12 and 1.13 registered Enzyme (0.13.244) stops at the rule from the `Dict`, also without a method.
        stops = v"1.12-" <= VERSION < v"1.14-" && !isdefined(Enzyme, :has_dogfood_repair)
        for (density, arrays, g) in ((q -> sum(held.rule(q)), true, fill(6.0, 3)), (q -> sum(held(q)), true, fill(6.0, 3)), (q -> held(first(q)), false, [6.0, 0.0, 0.0]),
                                     (q -> sum(anything[1](q))::Float64, true, fill(6.0, 3)), (q -> sum(by_name[:rule](q))::Float64, true, fill(6.0, 3)), (q -> sum(v -> tripled(v), q), false, fill(6.0, 3)),
                                     # A call of a type is no call of the rule.
                                     (q -> sum(v -> Float64(tripled(v)), q), false, fill(6.0, 3)), (q -> Float64(sum(tripled(q))), true, fill(6.0, 3)))
            m = gradient_of(density)
            if stops && any(k -> getfield(density, k) === by_name, 1:nfields(density))
                @test_broken all(_ -> m(X[:, 1]).g ≈ g, 1:2)
            else
                @test all(_ -> m(X[:, 1]).g ≈ g, 1:2) && decided(m) && (form(m) isa ProceduresDevice.OnJulias) == arrays
            end
        end
    end
    # A mapped call: the density gets a column at a time.
    let mapped = Procedure(:mapped; inputs = [:q => Matrix{Float64}, :d => V], outputs = (:values, :g), types = (; values = V, g = Matrix{Float64}),
            body = [Call((:values, :g), Mapped(External(:slope; inputs = (V, V), outputs = (Float64, V)); mapped = (true, false)), (:q, :d))])
        for (density, arrays, g) in ((with_data, true, fill(6.0, 3, 2)), (number_with_data, false, [6.0 6.0; 0.0 0.0; 0.0 0.0]))
            m, d = prepare_nonallocating(mapped; externals = (; slope = DeviceGradient(density))), [10.0, 20.0, 30.0]
            @test all(_ -> m(X[:, 1:2], d).g ≈ g, 1:2) && d == [10.0, 20.0, 30.0]
            @test decided(m) && (last(m.callees).f.density isa ProceduresDevice.OnJulias) == arrays
        end
    end
    # What a rule is called with decides, not what its graph leaves out.
    @test agrees(KernelCallee(of_both), prepare(of_both)) && form(gradient_of(KernelCallee(of_both))) isa ProceduresDevice.OnJulias
    for kernel in (of_numbers, of_numbers_within)
        inside = gradient_of(KernelCallee(kernel))
        @test agrees(KernelCallee(kernel), prepare(kernel)) && !(form(inside) isa ProceduresDevice.OnJulias)
    end
    device(kernel) = (externals = (; slope = DeviceGradient(KernelCallee(kernel)));
        prepare_device(p, 2; storage = storage_needed(p, X[:, 1]; externals), externals, to = Card))
    value, g = zeros(2), zeros(3, 2)
    @test launch!(device(of_numbers), fill(-1, 2), (value, g), (X[:, 1:2],)) == [0, 0]
    @test value ≈ [2 * sum(X[:, k]) for k in 1:2] && g ≈ fill(6.0, 3, 2)
    @test_throws "which only a processor has: the derivative rule `entries` takes an array" device(of_entries)
    @test_throws "which only a processor has: the derivative rule `tripled` can be given an array" device(of_both)
end

# Julia 1.12 lowers a name with its module to a call, as 1.10 does for one in two modules.
module WithRules
    module Inner end
end
for within in (WithRules, WithRules.Inner), (name, rule) in ((:scaled, scaled), (:entries, entries), (:square, square))
    Core.eval(within, :(const $name = $rule))
end
@testset "a rule by the name of its module" begin
    q = [1.0, 0.5, 2.0]
    p = Procedure(:density; inputs = [:q => V], outputs = (:value, :g), body = [Call((:value, :g), External(:slope; inputs = (V,), outputs = (Float64, V)), :q)])
    density(f) = only(ProceduresDevice.device_callees(p; externals = (; slope = DeviceGradient(f)))).density
    for (f, value, g) in ((q -> sum(WithRules.scaled(q, 0.5)), sum(q) / 2, fill(1.5, 3)), (q -> sum(WithRules.Inner.scaled(q, 0.5)), sum(q) / 2, fill(1.5, 3)),
                          (q -> sum(WithRules.entries(q, 0.5)), sum(q) / 2, fill(1.5, 3)), (q -> sum(WithRules.Inner.entries(q, 0.5)), sum(q) / 2, fill(1.5, 3)),
                          (q -> sum(v -> WithRules.square(v), q), sum(abs2, q), 6 .* q), (q -> sum(v -> WithRules.Inner.square(v), q), sum(abs2, q), 6 .* q))
        r = prepare_nonallocating(p; externals = (; slope = DeviceGradient(f)))(q)
        @test r.value ≈ value && r.g ≈ g
        # Compiled for a device, it would be the derivative of the formula. Both of these are refused there.
        @test density(f) isa Union{ProceduresDevice.OnJulias,ReactiveKernels._NamesRule}
    end
end

# A prepared kernel can ask whether two inputs are one array, even if no function in it can write.
@kernel same_inputs(q::Vector{Float64}, d::Vector{Float64}, y::Vector{Float64}) = begin
    lp::Float64 = (d === y ? 2.0 : 3.0) * sum(entries(q, 0.5))
end

# The method loads each input on its own, so a density that asks whether two of them are one array
# would silently get another value and gradient than in Julia (benchmark/repro_enzyme_repeated_view.jl
# has the part of this that is Enzyme's).
@testset "inputs that share memory and reach a gradient with a rule" begin
    q, d = [1.0, 0.5, 2.0], [1.0, 2.0, 3.0, 4.0]
    shared(q, d, y) = (Base.mightalias(d, y) ? 2.0 : 3.0) * sum(scaled(q, 0.5))
    same(q, d, y) = (d === y ? 2.0 : 3.0) * sum(scaled(q, 0.5))
    expected(q, a) = (a * sum(0.5 .* q), only(reverse_cut(scaled, Val(1), q, 0.5, fill(a, length(q)))))
    steps = Ref(0)
    count_step(x) = (steps[] += 1; first(x))
    before = Call(:first, External(:step; inputs = (V,), outputs = (Float64,)), :q)
    slope(types...) = External(:slope; inputs = (V, types...), outputs = (Float64, V))
    both = Call((:value, :g), slope(V, V), (:q, :d, :y))
    procedure(A = V, B = V; body = [before, Call((:value, :g), slope(A, B), (:q, :d, :y))]) =
        Procedure(:density; inputs = [:q => V, :d => A, :y => B], outputs = (:value, :g), body)
    bind(f, data...) = (; step = count_step, slope = DeviceGradient(f, data...))
    method(f, p = procedure(), data...) = prepare_nonallocating(p; externals = bind(f, data...))
    # Refused before the first step, at the first call as at the next.
    refused(m, args...; error = "share memory", after = 0) = for call in 1:2
        steps[] = 0
        @test_throws error m(args...)
        @test steps[] == after
    end
    gives(m, a, args...) = for call in 1:2
        r = m(args...)
        @test (r.value, r.g) == expected(first(args), a)
    end
    @testset "two inputs" begin
        for (f, x, y, a) in ((same, d, d, 2.0), (shared, d, d, 2.0), (shared, d, reshape(d, 2, 2), 2.0), (shared, d, view(d, 2:3), 2.0),
                             (same, reshape(d, 2, 2), reshape(d, 2, 2), 3.0))
            m = method(f, procedure(Array{Float64,ndims(x)}, Array{Float64,ndims(y)}))
            @test f(q, x, y) == first(expected(q, a))
            refused(m, q, x, y)
            x isa Vector && y isa Vector && gives(m, a, q, Shared(x), Shared(y))
            gives(m, 3.0, q, x, copy(y))
        end
        gives(method(shared), 3.0, q, view(d, 1:2), view(d, 3:4))
        GC.@preserve d refused(method(shared), q, d, unsafe_wrap(Array, pointer(d, 2), 2))
        # Two empty arrays are two, and a tuple can hold the same one twice.
        gives(method(same), 3.0, q, Float64[], Float64[])
        pair = Procedure(:pair; inputs = [:q => V, :k => Tuple{V,V}], outputs = (:value, :g), body = [before, Call((:value, :g), slope(Tuple{V,V}), (:q, :k))])
        m = method((q, k) -> same(q, k...), pair)
        refused(m, q, (d, d))
        gives(m, 3.0, q, (d, copy(d)))
    end
    @testset "the active input" begin
        active(q, d, y) = (Base.mightalias(q, d) ? 2.0 : 3.0) * sum(scaled(q, 0.5))
        for args in ((q, q, d), (q, Shared(q), Shared(d)), (q, d, view(q, 1:2)))
            refused(method(active), args...)
        end
        gives(method(active), 3.0, q, copy(q), d)
        refused(method(active, procedure(; body = [before, Call((:value, :g), slope(V, V), (:q, :q, :d))])), q, d, d; after = 1)
    end
    @testset "an array that the density holds" begin
        naming(q, d, y) = shared(q, named_by_a_density, d)
        holding = let d = d; (q, x, y) -> shared(q, d, x); end
        for (f, held) in ((naming, named_by_a_density), (holding, d))
            refused(method(f), q, held, q .+ 1)
            refused(method(f), q, Shared(held), q .+ 1; error = "also captured or names", after = 1)
            gives(method(f), 3.0, q, copy(held), q .+ 1)
        end
        one = Procedure(:one; inputs = [:q => V, :d => V], outputs = (:value, :g), body = [before, Call((:value, :g), slope(V), (:q, :d))])
        m = method(same, one, d)
        refused(m, q, d)
        gives(m, 2.0, q, Shared(d))
        gives(m, 3.0, q, copy(d))
        alone = Procedure(:alone; inputs = [:q => V], outputs = (:value, :g), body = [before, Call((:value, :g), slope(), :q)])
        for externals in (bind(shared, q, d), bind(KernelCallee(of_data_entries; bound = (; d = q))))
            refused(prepare_nonallocating(alone; externals), q)
        end
    end
    @testset "what reaches the gradient" begin
        # One input given twice, also under two names, stays one array.
        twice = [before, Call((:value, :g), slope(V, V), (:q, :d, :d))]
        renamed = [before, Assign((:l, :r), (:d, :d)), Call((:value, :g), slope(V, V), (:q, :l, :r))]
        for body in (twice, renamed), f in (same, shared, KernelCallee(same_inputs))
            gives(method(f, procedure(; body)), 2.0, q, d, copy(d))
            gives(method(f, procedure(; body)), 2.0, q, d, d)
        end
        # Through an assignment in a branch and through a call.
        joined = Procedure(:joined; inputs = [:q => V, :d => V, :y => V, :swap => Bool], outputs = (:value, :g),
            body = [before, If(:swap, [Assign(:z, :y)], [Assign(:z, :d)]), Call((:value, :g), slope(V, V), (:q, :d, :z))])
        refused(method(same, joined), q, d, d, true)
        gives(method(same, joined), 3.0, q, d, copy(d), true)
        gives(method(same, joined), 2.0, q, d, copy(d), false)
        called = procedure(; body = [before, Call(:z, External(:keep; inputs = (V,), outputs = (V,)), :y), Call((:value, :g), slope(V, V), (:q, :d, :z))])
        refused(prepare_nonallocating(called; externals = (; bind(same)..., keep = identity)), q, d, d)
        # Only a gradient, or a callee that is named later, gets checks.
        direct(f) = Procedures.FunctionCallee(:direct, f; outputs = 2)
        checks(c) = length(ProceduresDevice._sharing_checks(procedure(; body = [Call((:value, :g), c, (:q, :d, :y))]), Set{Symbol}()))
        @test checks(direct((q, d, y) -> (sum(q), q))) == 0 < checks(slope(V, V))
        @test ProceduresDevice._can_be_gradient(direct(DeviceGradient(shared)))
        # An array that a step puts in the place of another one, and one that it makes.
        for (shape, args) in ((d -> reshape(d, 2, 2), (:d, :z)), (d -> reshape(d, 2, 2), (:z, :d)), (d -> copy(reshape(d, 2, 2)), (:d, :z)))
            shaped = procedure(; body = [before, Call(:z, External(:shape; inputs = (V,), outputs = (M,)), :d),
                Call((:value, :g), slope((n === :d ? V : M for n in args)...), (:q, args...))])
            m = prepare_nonallocating(shaped; externals = (; bind(shared)..., shape))
            shared(q, d, shape(d)) == first(expected(q, 2.0)) ? refused(m, q, d, d .+ 1; after = 1) : gives(m, 3.0, q, d, d .+ 1)
        end
        # An input that the method copies first, one that only a step reads, and a gradient without a rule are as before.
        gives(method(same, procedure(; body = [Copy(:y, :y), before, both])), 3.0, q, d, d)
        gives(method((q, d) -> same(q, d, d), procedure(; body = [before, Call(:other, External(:step; inputs = (V,), outputs = (Float64,)), :y),
            Call((:value, :g), slope(V), (:q, :d))])), 2.0, q, d, d)
        plain = method(ProceduresDevice.OnJulias((x, a, b) -> sum(x), "ordinary arrays"))
        @test Tuple(plain(q, q, d)) == (sum(q), ones(3))
        kernel = method(KernelCallee(same_inputs))
        @test last(kernel.callees).density isa ProceduresDevice.OnJulias{<:PreparedKernel}
        refused(kernel, q, d, d)
        gives(kernel, 2.0, q, Shared(d), Shared(d))
        gives(kernel, 3.0, q, d, copy(d))
    end
    @testset "a mapped call and a launch" begin
        x = hcat(q, 2 .* q, 3 .* q)
        # A slice is a copy in Julia, too.
        for (flags, args, a) in (((true, false, false), (x, Shared(vec(x)), Shared(vec(x))), 2.0), ((true, true, true), (x, x, x), 3.0))
            p = Procedure(:mapped; inputs = [:q => M, :d => flags[2] ? M : V, :y => flags[3] ? M : V], outputs = (:values, :g), types = (; values = V, g = M),
                body = [Call((:values, :g), Mapped(slope(V, V); mapped = flags), (:q, :d, :y))])
            m = prepare_nonallocating(p; externals = (; slope = DeviceGradient(shared)))
            r = m(args...)
            @test all(j -> (r.values[j], r.g[:, j]) == expected(x[:, j], a), 1:3)
            flags[2] || @test_throws "share memory" m(x, vec(x), vec(x))
        end
        positions, far = view(x, :, 1:2), view(x, :, 3)
        repaired = isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:view_aliasing)
        for f in (repaired ? (same, shared) : (same,))
            externals = bind(f)
            @test_throws "share memory" storage_needed(procedure(), q, d, d; externals)
            m = prepare_device(procedure(), 2; storage = storage_needed(procedure(), q, d, copy(d); externals), externals)
            numbers, value, g = fill(-1, 2), zeros(2), zeros(3, 2)
            steps[] = 0
            @test_throws "share memory" launch!(m, numbers, (value, g), (positions, Shared(view(x, :, 2)), Shared(d)))
            @test_throws "share memory" launch!(m, numbers, (value, g), (positions, hcat(d, d), Shared(positions)))
            @test steps[] == 0
            @test launch!(m, numbers, (value, g), (positions, Shared(far), Shared(far))) == [0, 0]
            @test steps[] == 2 && all(j -> (value[j], g[:, j]) == expected(x[:, j], 2.0), 1:2)
        end
    end
end

end
