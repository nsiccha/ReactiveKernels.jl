using ReactiveKernels, ReactiveKernelsWGSL, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

# An ordinary call of a derivative rule runs the primal cut of its graph
# (`derivative_rule`), and so does a shader. Each rule stands beside a kernel or
# a function with the same formula.

# A plate.
@kernel wgsl_decay_graph(ts::Vector{Float64}, p::Vector{Float64}, dts::Vector{Float64}, dp::Vector{Float64}) = begin
    y::Vector{Float64} = plate(ts, Ref(p)) do t, q
        q[2] * exp(-q[1] * t)
    end
    dy::Vector{Float64} = plate(ts, Ref(p), dts, Ref(dp)) do t, q, dt, dq
        exp(-q[1] * t) * (dq[2] - q[2] * (dq[1] * t + q[1] * dt))
    end
    return y, dy
end
const wgsl_decay = derivative_rule(wgsl_decay_graph; primal = :y,
    directions = (ts = :dts, p = :dp), tangent = :dy, name = :wgsl_decay)
@kernel wgsl_decay_plain(ts::Vector{Float64}, p::Vector{Float64}) = begin
    y::Vector{Float64} = plate(ts, Ref(p)) do t, q
        q[2] * exp(-q[1] * t)
    end
end
# Single operations, whose code the rule keeps without its text.
@kernel wgsl_rule_scaled_graph(x::Vector{Float64}, a::Float64, ybar::Vector{Float64}) = begin
    n = zeros(length(x))
    y::Vector{Float64} = a .* x .+ n
    xbar::Vector{Float64} = a .* ybar
    abar::Float64 = sum(ybar .* x)
    return y, xbar, abar
end
const wgsl_rule_scaled = derivative_rule(wgsl_rule_scaled_graph; primal = :y, covector = :ybar,
    cotangents = (x = :xbar, a = :abar), name = :wgsl_rule_scaled)
wgsl_rule_scaled_plain(x, a) = a .* x
# Code that Julia compiles as a closure of its own.
@kernel wgsl_listed_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
    y::Vector{Float64} = [a * v + sum(v * w for w in x) for v in x]
    dy::Vector{Float64} = da .* x .+ a .* dx .+ dx .* sum(x) .+ x .* sum(dx)
    return y, dy
end
const wgsl_listed = derivative_rule(wgsl_listed_graph; primal = :y,
    directions = (x = :dx, a = :da), tangent = :dy, name = :wgsl_listed)
wgsl_listed_plain(x, a) = a .* x .+ x .* sum(x)
# Numbers only, and a number from arrays.
const wgsl_product = scalar_derivative_rule(@kernel(wgsl_product_graph(x::Real, y::Real) = begin
    z::Real = x * exp(y)
    dx::Real = exp(y)
    dy::Real = x * exp(y)
    return z, dx, dy
end); primal = :z, partials = (x = :dx, y = :dy), name = :wgsl_product)
const wgsl_powers = scalar_derivative_rule(@kernel(wgsl_powers_graph(x::Float64) = begin
    c = [1.0, x, x^2]
    z::Float64 = sum(c)
    dx::Float64 = 1 + 2x
    return z, dx
end); primal = :z, partials = (x = :dx,), name = :wgsl_powers)
wgsl_powers_plain(x) = 1 + x + x^2
# A rule that calls others, with a scan and an input that its value does not read.
@kernel wgsl_rule_nested_graph(x::Vector{Float64}, a::Float64, unread::Float64, dx::Vector{Float64}, da::Float64) = begin
    u::Vector{Float64} = wgsl_rule_scaled(x, a)
    s::Vector{Float64} = scan(u, Ref(a); init = 0.0) do carry, v, a
        next = a * carry + wgsl_powers(v)
        (next, next)
    end
    y::Vector{Float64} = s .+ a
    dy::Vector{Float64} = da .+ dx
    return y, dy
end
const wgsl_rule_nested = derivative_rule(wgsl_rule_nested_graph; primal = :y,
    directions = (x = :dx, a = :da, unread = nothing), tangent = :dy, name = :wgsl_rule_nested)
wgsl_rule_nested_plain(x, a) = accumulate((c, v) -> a * c + wgsl_powers_plain(a * v), x; init = 0.0) .+ a

wgsl_lines(source) = count('\n', source.shader)
# One item for each tuple of inputs, against `expected(inputs...)`.
function wgsl_same_values(source, names, items, expected)
    rk_wgsl_available(source) || return @test_skip "no WebGPU"
    inputs = NamedTuple{names}(map(k -> reduce(vcat, [item[k] for item in items]), eachindex(names)))
    inputs = map(x -> x isa Number ? [x] : x, inputs)
    got = rk_wgsl_evaluate(source, inputs, length(items))
    @test all(iszero, got["failures"])
    @test got["y"] ≈ reduce(vcat, [expected(item...) for item in items]) rtol = 1.0e-5
end

@testset "a derivative rule as a step of a shader" begin
    @kernel called(ts, p) = begin
        y = wgsl_decay(ts, p)
    end
    @kernel plainly(ts, p) = begin
        y = wgsl_decay_plain(ts, p)
    end
    ts, p = [1.0, -2.0, 0.5], [0.3, 2.0]
    source = wgsl_source(called, ts, p)
    @test isempty(wgsl_refusals(called, ts, p))
    # The loop over the cells stays a loop, whatever the length of the example.
    @test occursin("loop {", source.shader)
    @test wgsl_source(called, repeat(ts, 100), p).shader == source.shader
    @test wgsl_source(called, Float64[], p).shader == source.shader
    @test wgsl_lines(source) < 1.2 * wgsl_lines(wgsl_source(plainly, ts, p))
    items = [(ts, p), (2 .* ts, [-0.1, 1.5])]
    wgsl_same_values(source, (:ts, :p), items, prepare(wgsl_decay_plain))
    @test prepare(called)(ts, p) == wgsl_decay(ts, p) == prepare(wgsl_decay_plain)(ts, p)
end

# In the cells of a plate over the item's own numbers, with arguments that a
# function makes in one of two ways.
@traceable wgsl_rates(i, r, k) = (i == 0 && return zeros(2); [k, exp(r[i])])
@testset "a derivative rule in a plate" begin
    @kernel units(x, r, k) = begin
        first_doses = [1, 0]
        cells = plate(first_doses, Ref(r), Ref(k), Ref(x)) do i, rates, a, times
            wgsl_decay(times, wgsl_rates(i, rates, a))
        end
        y = reduce(vcat, cells)
    end
    x, r, k = [1.0, -2.0, 0.5], [0.1, 0.2], 0.4
    source = wgsl_source(units, x, r, k)
    @test wgsl_source(units, repeat(x, 50), r, k).shader == source.shader
    expected(x, r, k) = [exp(r[1]) .* exp.(-k .* x); zero(x)]
    @test prepare(units)(x, r, k) ≈ expected(x, r, k)
    wgsl_same_values(source, (:x, :r, :k), [(x, r, k), (x .+ 1, -r, 2k)], expected)
end

@traceable function wgsl_repeated(x, a)
    out = zeros(length(x))
    for k in 1:3
        out = out .+ wgsl_rule_scaled(x, a * k)
    end
    out
end
@kernel wgsl_rule_step(x, a) = begin
    y = wgsl_rule_scaled(x, a)
end
@kernel wgsl_rule_expression(x, a) = begin
    y = 2 .* wgsl_rule_scaled(x, a) .+ a
end
@kernel wgsl_rule_arm(x, a) = begin
    y = a > 0 ? wgsl_rule_scaled(x, a) : x .+ 1.0
end
@kernel wgsl_rule_function(x, a) = begin
    y = wgsl_repeated(x, a)
end
@kernel wgsl_rule_listed(x, a) = begin
    y = wgsl_listed(x, a)
end
@kernel wgsl_rule_entries(x, a) = begin
    y = wgsl_product.(x, a) .+ map(wgsl_powers, x)
end
@kernel wgsl_rule_in_rule(x, a) = begin
    y = wgsl_rule_nested(x, a, 1.0)
end
@testset "$name" for (name, kernel, expected) in (
        ("single operations", wgsl_rule_step, wgsl_rule_scaled_plain),
        ("inside an expression", wgsl_rule_expression, (x, a) -> 2 .* wgsl_rule_scaled_plain(x, a) .+ a),
        ("in an arm", wgsl_rule_arm, (x, a) -> a > 0 ? wgsl_rule_scaled_plain(x, a) : x .+ 1),
        ("in a function's loop", wgsl_rule_function, (x, a) -> 6 .* wgsl_rule_scaled_plain(x, a)),
        ("comprehensions", wgsl_rule_listed, wgsl_listed_plain),
        ("numbers, entry by entry", wgsl_rule_entries, (x, a) -> x .* exp(a) .+ wgsl_powers_plain.(x)),
        ("a rule in a rule", wgsl_rule_in_rule, wgsl_rule_nested_plain))
    x, a = [1.0, -2.0, 0.5], 0.5
    source = wgsl_source(kernel, x, a)
    @test prepare(kernel)(x, a) ≈ expected(x, a)
    @test wgsl_source(kernel, repeat(x, 50), a).shader == source.shader
    wgsl_same_values(source, (:x, :a), [(x, a), (x .- 1, -a)], expected)
end

# A rule that a kernel took from the code around it, and one that it has under a name of its
# own. The sum of a rule with a plate stands in the cells of another.
const wgsl_celled = derivative_rule(@kernel(wgsl_celled_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
    y::Vector{Float64} = plate(x, Ref(a)) do v, a
        a * v
    end
    dy::Vector{Float64} = da .* x .+ a .* dx
    return y, dy
end); primal = :y, directions = (x = :dx, a = :da), tangent = :dy, name = :wgsl_celled)
wgsl_holding(rule) = @kernel(k(x, a) = begin
    cells = plate(x, Ref(x)) do v, all
        sum(rule(all, v))
    end
    y = a > 0 ? 2 .* rule(x, a) .+ cells : rule(rule(x, a), 2.0)
end)
@testset "a rule that is a value of the kernel" begin
    expected(x, a) = a > 0 ? 2 .* a .* x .+ x .* sum(x) : 2 .* a .* x
    x, a = [1.0, -2.0, 0.5], 0.5
    for rule in (wgsl_celled, wgsl_rule_scaled)
        kernel = wgsl_holding(rule)
        @test prepare(kernel)(x, a) ≈ expected(x, a)
        # The example takes the arm that makes the most arrays: its storage is what an item gets.
        source = wgsl_source(kernel, x, -a)
        @test wgsl_source(kernel, repeat(x, 50), -a).shader == source.shader
        wgsl_same_values(source, (:x, :a), [(x, a), (x .- 1, -a)], expected)
        named = KernelSpec(:(k(x, a) = begin; y = f(x, a); end); mod = @__MODULE__, bindings = (; f = rule))
        wgsl_same_values(wgsl_source(named, x, a), (:x, :a), [(x, a), (x .- 1, -a)], wgsl_rule_scaled_plain)
    end
end

# A rule whose value is that of one of several kernels, by itself, behind a kernel of its
# own and in the cells of a plate. Each item takes the arm of its own number.
@kernel wgsl_grown(x, a) = begin
    y = [a * v for v in x]
end
@kernel wgsl_summed(x, a) = begin
    y = scan(x, Ref(a); init = 0.0) do carry, v, a
        next = carry + a * v
        (next, next)
    end
end
@kernel wgsl_one_of(x, a) = begin
    y = a > 1.0 ? wgsl_grown(x, a) : a > 0.0 ? wgsl_summed(x, a) : x
end
@kernel wgsl_chosen_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = a > 1.0 ? wgsl_grown(x, a) : a > 0.0 ? wgsl_summed(x, a) : x
    dy::Vector{Float64} = a .* dx .+ da .* x
    xbar::Vector{Float64} = a .* ybar
    abar::Float64 = sum(x .* ybar)
    return y, dy, xbar, abar
end
const wgsl_chosen_rule = derivative_rule(wgsl_chosen_graph; primal = :y, directions = (x = :dx, a = :da), tangent = :dy,
    covector = :ybar, cotangents = (x = :xbar, a = :abar), name = :wgsl_chosen_rule)
@kernel wgsl_chosen_deeper_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
    y::Vector{Float64} = wgsl_one_of(x, a)
    dy::Vector{Float64} = a .* dx .+ da .* x
    return y, dy
end
const wgsl_chosen_deeper = derivative_rule(wgsl_chosen_deeper_graph; primal = :y,
    directions = (x = :dx, a = :da), tangent = :dy, name = :wgsl_chosen_deeper)
@kernel wgsl_chosen_step(x, a) = begin
    y = wgsl_chosen_rule(x, a)
end
@kernel wgsl_chosen_behind(x, a) = begin
    y = wgsl_chosen_deeper(x, a)
end
@kernel wgsl_chosen_cells(x, a) = begin
    cells = plate([0.0, 1.0, 4.0], Ref(x), Ref(a)) do s, all, a
        wgsl_chosen_rule(all, s * a)
    end
    y = reduce(vcat, cells)
end
wgsl_chosen_plain(x, a) = a > 1 ? a .* x : a > 0 ? a .* cumsum(x) : x
@testset "a rule whose value is one of several kernels: $name" for (name, kernel, expected) in (
        ("by itself", wgsl_chosen_step, wgsl_chosen_plain),
        ("behind a kernel", wgsl_chosen_behind, wgsl_chosen_plain),
        ("in a plate", wgsl_chosen_cells, (x, a) -> reduce(vcat, [wgsl_chosen_plain(x, s * a) for s in (0.0, 1.0, 4.0)])))
    x = [1.0, -2.0, 0.5]
    source = wgsl_source(kernel, x, 0.5)
    @test isempty(wgsl_refusals(kernel, x, 0.5))
    @test all(a -> prepare(kernel)(x, a) ≈ expected(x, a), (2.0, 0.5, -1.0))
    @test wgsl_source(kernel, repeat(x, 50), 0.5).shader == source.shader
    wgsl_same_values(source, (:x, :a), [(x, 0.5), (x .- 1, 2.0), (2 .* x, -1.0)], expected)
end
# A choice inside an expression, in a kernel and in the value of a rule. Each item takes the
# arm of its own number.
@kernel wgsl_choice_inside(x, a) = begin
    y = 2 .* (a > 1.0 ? wgsl_summed(x, a) : x .+ a)
end
@kernel wgsl_choice_inside_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
    y::Vector{Float64} = 2 .* (a > 1.0 ? wgsl_summed(x, a) : x .+ a)
    dy::Vector{Float64} = 2 .* dx .+ da
    return y, dy
end
const wgsl_choice_inside_rule = derivative_rule(wgsl_choice_inside_graph; primal = :y,
    directions = (x = :dx, a = :da), tangent = :dy, name = :wgsl_choice_inside_rule)
@kernel wgsl_choice_inside_step(x, a) = begin
    y = wgsl_choice_inside_rule(x, a)
end
wgsl_choice_plain(x, a) = 2 .* (a > 1 ? a .* cumsum(x) : x .+ a)
@testset "a rule with a choice inside an expression: $name" for (name, kernel) in (("a kernel", wgsl_choice_inside), ("a rule", wgsl_choice_inside_step))
    x = [1.0, -2.0, 0.5]
    source = wgsl_source(kernel, x, 2.0)
    @test isempty(wgsl_refusals(kernel, x, 2.0))
    @test all(a -> prepare(kernel)(x, a) ≈ wgsl_choice_plain(x, a), (2.0, 0.5, -1.0))
    @test wgsl_source(kernel, repeat(x, 50), 2.0).shader == source.shader
    wgsl_same_values(source, (:x, :a), [(x, 0.5), (x .- 1, 2.0), (2 .* x, -1.0)], wgsl_choice_plain)
end

# As for a kernel: an array in an item's storage is an `AbstractVector` and no
# `Vector`, and code that asks gets Julia's answer there.
const wgsl_asking = derivative_rule(@kernel(wgsl_asking_graph(x::AbstractVector{Float64}, dx::AbstractVector{Float64}) = begin
    y = x isa Vector ? 2 .* x : 3 .* x
    dy = 2 .* dx
    return y, dy
end); primal = :y, directions = (x = :dx,), tangent = :dy, name = :wgsl_asking)
@kernel wgsl_asks(x) = begin
    y = wgsl_asking(x)
end
@kernel wgsl_asks_inside(x) = begin
    y = 2 .* wgsl_asking(x)
end
@testset "a rule that asks for the type of an array: $name" for (name, kernel, factor) in (
        ("by itself", wgsl_asks, 2), ("in an expression", wgsl_asks_inside, 4))
    x = [1.0, -2.0, 0.5]
    expected(x) = factor .* x
    @test isempty(wgsl_refusals(kernel, x))
    @test prepare(kernel)(x) == expected(x)
    wgsl_same_values(wgsl_source(kernel, x), (:x,), [(x,), (3 .* x,)], expected)
end

# A rule whose only array says the type of its entries by its name, asks for it, or has it
# in a variable: of one step, of several, and in a rule with a loop, whose code is lowered whole.
@kernel wgsl_pair_named_graph(x::Vector{Float64}, dx::Vector{Float64}) = begin
    y::Float64 = sum(Float64[x[1], 2.0])
    dy::Float64 = dx[1]
    return y, dy
end
@kernel wgsl_pair_asked_graph(x::Vector{Float64}, dx::Vector{Float64}) = begin
    y::Float64 = sum(eltype(x)[x[1], 2.0])
    dy::Float64 = dx[1]
    return y, dy
end
@kernel wgsl_pair_held_graph(x::Vector{Float64}, dx::Vector{Float64}) = begin
    T = eltype(x)
    y::Float64 = sum(T[x[1], 2.0])
    dy::Float64 = dx[1]
    return y, dy
end
@kernel wgsl_pair_derived_graph(x::Vector{Float64}, dx::Vector{Float64}) = begin
    S = eltype(x)
    T = float(promote_type(S, Int))
    y::Float64 = sum(T[x[1], 2.0])
    dy::Float64 = dx[1]
    return y, dy
end
@kernel wgsl_pair_looped_graph(x::Vector{Float64}, dx::Vector{Float64}) = begin
    T = eltype(x)
    cells = plate(x, Ref(T)) do v, S
        sum(S[v, 2.0])
    end
    y::Float64 = sum(cells) - x[2] - 2
    dy::Float64 = dx[1]
    return y, dy
end
wgsl_pair_rule(graph, name) = derivative_rule(graph; primal = :y, directions = (x = :dx,), tangent = :dy, name)
const wgsl_pair_named = wgsl_pair_rule(wgsl_pair_named_graph, :wgsl_pair_named)
const wgsl_pair_asked = wgsl_pair_rule(wgsl_pair_asked_graph, :wgsl_pair_asked)
const wgsl_pair_held = wgsl_pair_rule(wgsl_pair_held_graph, :wgsl_pair_held)
const wgsl_pair_derived = wgsl_pair_rule(wgsl_pair_derived_graph, :wgsl_pair_derived)
const wgsl_pair_looped = wgsl_pair_rule(wgsl_pair_looped_graph, :wgsl_pair_looped)
@kernel wgsl_names_pair(x) = begin
    y = wgsl_pair_named(x) + 1
end
@kernel wgsl_asks_for_pair(x) = begin
    y = wgsl_pair_asked(x) + 1
end
@kernel wgsl_holds_pair(x) = begin
    y = wgsl_pair_held(x) + 1
end
@kernel wgsl_derives_pair(x) = begin
    y = wgsl_pair_derived(x) + 1
end
@kernel wgsl_loops_over_pairs(x) = begin
    y = wgsl_pair_looped(x) + 1
end
@testset "a rule whose only array has its type $name" for (name, kernel) in (
        "by its name" => wgsl_names_pair, "asked for" => wgsl_asks_for_pair, "in a variable" => wgsl_holds_pair,
        "worked out in steps" => wgsl_derives_pair, "in the loop of a rule" => wgsl_loops_over_pairs)
    x = [1.5, -2.0]
    @test prepare(kernel; want = :y)(x) == 4.5
    source = wgsl_source(kernel, x)
    @test source isa WGSLSource
    wgsl_same_values(source, (:x,), [(x,), (x .- 3,)], x -> x[1] + 3)
end

# A function of a package, whose loop a provider supplies, in a single operation and in
# the cell of a plate.
wgsl_store(x, v, i) = (setindex!(x, v, i); x)
function wgsl_filled(x, a)
    y = zeros(length(x))
    for i in eachindex(x)
        y = wgsl_store(y, a * x[i], i)
    end
    y
end
@kernel wgsl_supplied_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
    y::Vector{Float64} = wgsl_filled(x, a)
    dy::Vector{Float64} = a .* dx .+ da .* x
    return y, dy
end
const wgsl_supplied_rule = derivative_rule(wgsl_supplied_graph; primal = :y,
    directions = (x = :dx, a = :da), tangent = :dy, name = :wgsl_supplied_rule)
@kernel wgsl_supplied_cells_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
    y::Vector{Float64} = plate(x, Ref(x), Ref(a)) do v, all, a
        sum(wgsl_filled(all, a * v))
    end
    dy::Vector{Float64} = da .* x .* sum(x) .+ a .* dx .* sum(x) .+ a .* x .* sum(dx)
    return y, dy
end
const wgsl_supplied_cells = derivative_rule(wgsl_supplied_cells_graph; primal = :y,
    directions = (x = :dx, a = :da), tangent = :dy, name = :wgsl_supplied_cells)
@kernel wgsl_supplied_step(x, a) = begin
    y = wgsl_supplied_rule(x, a)
end
@kernel wgsl_supplied_expression(x, a) = begin
    y = 2 .* wgsl_supplied_rule(x, a)
end
@kernel wgsl_supplied_plate(x, a) = begin
    y = wgsl_supplied_cells(x, a)
end
@testset "a provider's loop in a rule" begin
    asked = Any[]
    register_source_provider!() do f, types
        f === wgsl_filled || return nothing
        push!(asked, types)
        TraceableSource((:x, :a), quote
            y = zeros(length(x))
            for i in eachindex(x)
                y[i] = a * x[i]
            end
            y
        end, @__MODULE__)
    end
    x, a = [1.0, -2.0, 0.5], 0.5
    for (kernel, expected) in ((wgsl_supplied_step, wgsl_rule_scaled_plain), (wgsl_supplied_expression, (x, a) -> 2 .* a .* x),
                               (wgsl_supplied_plate, (x, a) -> a .* x .* sum(x)))
        empty!(asked)
        source = wgsl_source(kernel, x, a)
        @test asked == [Tuple{Vector{Float64},Float64}]
        wgsl_same_values(source, (:x, :a), [(x, a), (x .- 1, -a)], expected)
    end
end
