module UnboundNamesTests
using ReactiveKernels, Test

# A recipe that calls a name nothing defines passed `@kernel`, `plan` and
# `prepare`, and its first call threw `UndefVarError` (snag
# `native-prepare-a-71e05f3e`). Preparation reports the name: a warning by
# default, a refusal with `unbound_names = :error` (user decision
# `ReactiveKernels:snag.native-prepare-a-71e05f3e/decisions/2026-12-24T12-04-10-152-0vzjy36`).

# What `f` logs about undefined names.
function reports(f)
    logs, _ = Test.collect_test_logs(f)
    [String(log.message) for log in logs if log.group === :unbound_names]
end
refusal(f) = try
    f()
    nothing
catch e
    e
end

# Every name `nowhere…` below is missing on purpose.
module Missing
using ReactiveKernels
module Helpers
    twice(x) = 2x
    module Inner end
end

@kernel call(x) = begin
    y = nowhere(x + 1)
end
@kernel typed_call(x::Float64) = begin
    y = nowhere(x + 1)
end
@kernel constant(x::Float64) = begin
    y = x + NOWHERE
end
@kernel keyword(x::Vector{Float64}) = begin
    y = sort(x; rev = nowhere)
end
@kernel broadcasted(x::Vector{Float64}) = begin
    y = nowhere.(x .+ 1)
end
@kernel destructured(x::Float64) = begin
    (a, b) = nowhere(x + 1)
    c = a + b
end
@kernel arm(x::Float64, taken::Bool) = begin
    y = taken ? nowhere(x + 1) : x
end
@kernel comprehension(x::Vector{Float64}) = begin
    y = [nowhere(v) for v in x]
end
@kernel generator(x::Vector{Float64}, at::Vector{Int}) = begin
    y = sum(nowhere(x[i]) for i in at)
end
@kernel nested_function(x::Vector{Float64}) = begin
    y = map(v -> sum(w -> nowhere(w) * v, x), x)
end
@kernel function_keyword(x::Float64) = begin
    y = begin
        h(q; k = 1) = nowhere(q) * k
        h(x; k = 2)
    end
end
@kernel in_base(x::Float64) = begin
    y = Base.nowhere(x + 1)
end
@kernel in_modules(x::Float64) = begin
    y = Helpers.nowhere(x + 1) + Helpers.Inner.nowhere_either(x)
end
@kernel in_module_nested(x::Vector{Float64}) = begin
    y = [Helpers.Inner.nowhere(v) + Helpers.twice(v) for v in x]
end
@kernel two(x::Float64) = begin
    a = nowhere(x + 1)
    b = nowhere_either(a + 1)
end
@kernel cell(x::Vector{Float64}) = begin
    y = plate(x) do v
        nowhere(v + 1)
    end
end
@kernel cell_local(x::Vector{Float64}) = begin
    y = plate(x) do v
        m = nowhere(v + 1)
        m + 1
    end
end
@kernel nested_cell(x::Vector{Vector{Float64}}) = begin
    y = plate(x) do v
        z = plate(v) do q
            nowhere(q + 1)
        end
        sum(z)
    end
end
@kernel step(x::Vector{Float64}) = begin
    y::Vector{Float64} = scan(x; init = 0.0) do c, v
        n = nowhere(c + v)
        (n, n)
    end
end

# A `plate` in an arm, a loop or a function is a dotted call, which its
# statement may not run.
@kernel plate_in_arm(x::Vector{Float64}, taken::Bool) = begin
    y = taken ? sum(plate(x) do v
        nowhere(v + 1)
    end) : 0.0
end
@kernel plate_in_loop(x::Vector{Float64}, n::Int) = begin
    y = [sum(plate(x) do v
        nowhere(v * k)
    end) for k in 1:n]
end
@kernel plate_in_function(x::Vector{Float64}) = begin
    y = begin
        g(a) = sum(plate(x) do v
            nowhere(v * a)
        end)
        g(2.0)
    end
end

# Child kernels: spliced into the caller, spliced into a function Julia owns,
# and applied there as a kernel of their own.
@kernel leaf(v::Float64) = begin
    w = nowhere(v + 1)
end
@kernel leaf_default(v::Float64; k = 2.0) = begin
    w = nowhere(v * k)
end
@kernel leaf_plate(v::Vector{Float64}) = begin
    w = plate(v) do q
        nowhere(q + 1)
    end
end
@kernel child(x::Float64) = begin
    y = leaf(x)
end
@kernel child_nested(x::Vector{Float64}) = begin
    y = [leaf(v) for v in x]
end
@kernel child_default(x::Vector{Float64}) = begin
    y = [leaf_default(v) for v in x]
end
@kernel child_plate(x::Vector{Vector{Float64}}) = begin
    y = [sum(leaf_plate(v)) for v in x]
end
@kernel child_arm(x::Vector{Float64}, taken::Bool) = begin
    y = taken ? sum(leaf_plate(x)) : 0.0
end

# A method calls a sibling in an arm as a kernel of its own, which its code
# captures. A caller of the method splices that code.
@kernel object(scale::Float64) = begin
    sibling(x::Float64)::Float64 = nowhere(x + 1) * scale
    method(x::Float64)::Float64 = x > 0 ? sibling(x) : 0.0
end
@kernel object_caller(scale::Float64, x::Float64) = begin
    y::Float64 = object(; scale = scale).method(x)
end
@kernel object_arm(scale::Float64, x::Float64, taken::Bool) = begin
    y::Float64 = taken ? object(; scale = scale).method(x) : 0.0
end

# The right-hand side of a dotted assignment keeps its dotted operators.
@kernel assigned(x::Vector{Float64}) = begin
    y = begin
        b = similar(x)
        b .= x .⊕ 1.0
        sum(b)
    end
end
end

@testset "undefined names: every place a kernel's own code reads one" begin
    M = Missing
    where_(name, place; mod = M) = ["ReactiveKernels: `$name` is not defined in module `$mod`; " *
        "the $place will throw unless it is defined before it runs."]
    for (kernel, expected) in (
            # No input type is needed, and a declared one changes nothing.
            M.call => where_(:nowhere, "recipe `y = nowhere(x + 1)`"),
            M.typed_call => where_(:nowhere, "recipe `y = nowhere(x + 1)`"),
            M.constant => where_(:NOWHERE, "recipe `y = x + NOWHERE`"),
            M.keyword => where_(:nowhere, "recipe `y = sort(x; rev = nowhere)`"),
            M.broadcasted => where_(:nowhere, "recipe `y = nowhere.(x .+ 1)`"),
            M.destructured => where_(:nowhere, "recipe `a, b = nowhere(x + 1)`"),
            M.comprehension => where_(:nowhere, "recipe `y = [nowhere(v) for v = x]`"),
            M.in_base => where_(:nowhere, "recipe `y = Base.nowhere(x + 1)`"; mod = Base),
            M.in_modules => [
                where_(:nowhere, "recipe `y = Helpers.nowhere(x + 1) + " *
                       "Helpers.Inner.nowhere_either(x)`"; mod = M.Helpers);
                where_(:nowhere_either, "recipe `y = Helpers.nowhere(x + 1) + " *
                       "Helpers.Inner.nowhere_either(x)`"; mod = M.Helpers.Inner)],
            M.two => [where_(:nowhere, "recipe `a = nowhere(x + 1)`");
                      where_(:nowhere_either, "recipe `b = nowhere_either(a + 1)`")],
            # A cell's result has no name of its own.
            M.cell => where_(:nowhere, "cell `nowhere(v + 1)` in the body of `y`"),
            M.cell_local => where_(:nowhere, "recipe `m = nowhere(v + 1)` in the body of `y`"),
            M.nested_cell => where_(:nowhere,
                "cell `nowhere(q + 1)` in the body of `z` within `y`"),
            M.step => where_(:nowhere, "recipe `n = nowhere(c + v)` in the body of `y`"),
            M.child => where_(:nowhere, "recipe `w = nowhere(v + 1)`"),
            M.child_plate => where_(:nowhere,
                "cell `nowhere(q + 1)` in the body of `w` within `leaf_plate` within `y`"),
            M.child_arm => where_(:nowhere,
                "cell `nowhere(q + 1)` in the body of `w` within `leaf_plate` within `y`"))
        @test reports(() -> prepare(kernel)) == expected
    end
    # Sources whose text Julia's own printing decides.
    for (kernel, name, place, mod) in (
            (M.arm, :nowhere, "recipe `y = ", M),
            (M.generator, :nowhere, "recipe `y = sum(", M),
            (M.nested_function, :nowhere, "recipe `y = map(", M),
            (M.function_keyword, :nowhere, "recipe `y = begin", M),
            (M.assigned, :⊕, "recipe `y = begin", M),
            (M.plate_in_arm, :nowhere, "recipe `y = ", M),
            (M.plate_in_loop, :nowhere, "recipe `y = [", M),
            (M.plate_in_function, :nowhere, "recipe `y = begin", M),
            (M.object.method, :nowhere, "`sibling = nowhere(x + 1) * scale` in the body of `sibling`", M),
            (M.object_caller, :nowhere, "`sibling = nowhere(x + 1) * scale` in the body of `sibling`", M),
            (M.object_arm, :nowhere, "`sibling = nowhere(x + 1) * scale` in the body of `sibling`", M),
            (M.in_module_nested, :nowhere, "recipe `y = [", M.Helpers.Inner),
            (M.child_nested, :nowhere, "expression `nowhere(v + 1)` in the body of `y`", M),
            (M.child_default, :nowhere, "nowhere(v * k)` in the body of `y`", M))
        message = only(reports(() -> prepare(kernel)))
        @test occursin("`$name` is not defined in module `$mod`; the ", message)
        @test occursin(place, message)
    end
    # Preparation still succeeds and the call throws Julia's own error.
    p = @test_logs (:warn, r"`nowhere` is not defined") prepare(M.call)
    @test_throws UndefVarError p(1.0)
end

module Complete
using ReactiveKernels, LinearAlgebra
module Helpers
    twice(x) = 2x
    module Inner
        same(x) = x
    end
end
const OFFSET = 1.0
@kernel locals(x::Vector{Float64}) = begin
    y = let q = x[1]
        r = q + 1
        (@isdefined r) ? r : q
    end
    z = [v - y for v in x]
end
@kernel dotted(x::Vector{Float64}) = begin
    y = .-x .+ (x .== 1.0) .* x'[end] .+ .!(x .> 1) .+ (x .≈ 2) .+ x .^ 2
end
@kernel dotted_assignment(x::Vector{Float64}) = begin
    y = begin
        b = similar(x)
        b .= .-x .+ (x .== 1.0) .* 2.0 .+ (0.0 .<= x .<= 1.0) .+ .!(x .> 1) .+ x .^ 2
        b .*= x .- 1.0
        sum(b)
    end
end
@kernel object(scale::Float64) = begin
    sibling(x::Float64)::Float64 = log(x) * scale
    method(x::Float64)::Float64 = x > 0 ? sibling(x) : 0.0
end
@kernel qualified(x::Float64) = begin
    y = Helpers.Inner.same(x) + Helpers.twice(x) + LinearAlgebra.norm(x) + OFFSET
end
# Fields, keywords and symbols are not global names.
@kernel fields(x) = begin
    y = (; a = x.a, b = getproperty(x, :b), c = :nowhere)
    z = sort([y.a, y.b]; by = abs, rev = true)
end
@kernel guarded(x::Vector{String}) = begin
    y = map(v -> try
        parse(Float64, "$(v)")
    catch err
        err isa ArgumentError ? 0.0 : rethrow()
    end, x)
end
# Code that asks whether a name exists handles its absence.
@kernel tested(x::Vector{Float64}) = begin
    y = [(@isdefined nowhere) ? nowhere(v) : v for v in x]
end
@kernel tested_in_module(x::Vector{Float64}) = begin
    y = [isdefined(Helpers, :nowhere) ? Helpers.nowhere(v) : v for v in x]
end
@kernel regions(x::Vector{Float64}, taken::Bool) = begin
    y = plate(x) do v
        Helpers.twice(v) + OFFSET
    end
    s::Vector{Float64} = scan(y; init = 0.0) do c, v
        n = c + v
        (n, n)
    end
    t = taken ? sum(s) : 0.0
end
@kernel lazy_plates(x::Vector{Float64}, n::Int) = begin
    y = begin
        g(a) = sum(plate(x) do v
            Helpers.twice(v) * a
        end)
        rows = [k > 1 ? sum(plate(x) do v
            v * k + OFFSET
        end) : g(1.0) for k in 1:n]
        sum(rows)
    end
end
end

@testset "undefined names: a complete kernel is silent" begin
    C = Complete
    for (kernel, arguments, expected) in (
            (C.locals, ([1.0, 2.0],), [-1.0, 0.0]),
            (C.dotted, ([1.0, 3.0],), nothing),
            (C.dotted_assignment, ([1.0, 3.0],), 12.0),
            (C.object.method, (2.0, 1.0), 0.0),
            (C.qualified, (2.0,), 9.0),
            (C.fields, ((a = 1.0, b = -2.0),), [-2.0, 1.0]),
            (C.guarded, (["1.5", "x"],), [1.5, 0.0]),
            (C.tested, ([1.0],), [1.0]),
            (C.tested_in_module, ([1.0],), [1.0]),
            (C.regions, ([1.0, 2.0], true), 11.0),
            (C.lazy_plates, ([1.0, 2.0], 2), 14.0))
        @test isempty(reports(() -> prepare(kernel)))
        p = prepare(kernel; unbound_names = :error)
        expected === nothing || @test p(arguments...) == expected
    end
end

# A kernel's scan steps and child kernels are prepared while it is defined. The
# names they read may be defined further down, so only `prepare` reports.
const DEFINING = reports() do
    @eval module Ordered
        using ReactiveKernels
        @kernel leaf_plate(v::Vector{Float64}) = begin
            w = plate(v) do q
                later(q + 1)
            end
        end
        @kernel caller(x::Vector{Float64}, taken::Bool) = begin
            s::Vector{Float64} = scan(x; init = 0.0) do c, v
                n = later(c + v)
                (n, n)
            end
            y = taken ? sum(leaf_plate(s)) : 0.0
        end
        const before = $prepare(caller)
        later(x) = 2x
        const after = $prepare(caller; unbound_names = :error)
    end
end

@testset "undefined names: definition order" begin
    # Two places read `later`; the definitions themselves log nothing.
    @test length(DEFINING) == 2
    @test all(m -> occursin("`later` is not defined in module `$Ordered`", m), DEFINING)
    @test any(m -> occursin("`n = later(c + v)` in the body of `s`", m), DEFINING)
    @test any(m -> occursin("`later(q + 1)` in the body of `w` within `leaf_plate`", m), DEFINING)
    # A name defined after the preparation is found by the call.
    @test Ordered.before([1.0], true) == Ordered.after([1.0], true) == 6.0

    # An arm no call takes never reads its name.
    arm = @test_logs (:warn, r"`nowhere` is not defined") match_mode = :any prepare(Missing.arm)
    @test arm(1.0, false) == 1.0
    @test_throws UndefVarError arm(1.0, true)
end

# Looking a missing name up must not decide what it denotes: an import after the
# warning still supplies it.
module Provider
export supplied
supplied(x) = 3x
end
module Importing
using ReactiveKernels
@kernel reads(x::Vector{Float64}) = begin
    y = [supplied(v) for v in x]
end
end

@testset "undefined names: a name imported after the warning" begin
    p = @test_logs (:warn, r"`supplied` is not defined") match_mode = :any prepare(Importing.reads)
    Core.eval(Importing, :(using ..Provider))
    @test isempty(reports(() -> prepare(Importing.reads)))
    @test p([1.0]) == [3.0]
end

@testset "undefined names: refusal with unbound_names = :error" begin
    M = Missing
    e = @test_logs refusal(() -> prepare(M.two; unbound_names = :error))
    @test e isa UnboundNameError
    @test length(e.messages) == 2
    @test occursin("`nowhere`", e.messages[1]) && occursin("`nowhere_either`", e.messages[2])
    shown = sprint(showerror, e)
    @test startswith(shown, "UnboundNameError: the kernel's code reads undefined names (2 findings)")
    @test all(m -> occursin(m, shown), e.messages)
    @test occursin("(1 finding)",
                   sprint(showerror, refusal(() -> prepare(M.call; unbound_names = :error))))

    # Every way to prepare the kernel, every time.
    g = kernel_graph(M.call)
    x, y = only(inputs(M.call)), only(outputs(M.call))
    for _ in 1:2
        @test_throws UnboundNameError prepare(M.call; unbound_names = :error)
        @test_throws UnboundNameError prepare(plan(M.call); unbound_names = :error)
        @test_throws UnboundNameError prepare(g; have = x, want = y, unbound_names = :error)
        @test_throws UnboundNameError prepare(M.call; want = (y = :y,), unbound_names = :error)
        @test_throws UnboundNameError prepare!(PreparationCache(), M.call; unbound_names = :error)
        @test_throws UnboundNameError prepare!(PreparationCache(), g; have = x, want = y,
                                               unbound_names = :error)
    end
    @test_throws ArgumentError prepare(M.call; unbound_names = :strict)

    # The name is reported before the type its call leaves unknown, and the two
    # settings stay apart.
    @test refusal(() -> prepare(M.typed_call; unbound_names = :error,
                                type_stability = :error)) isa UnboundNameError
    @test refusal(() -> prepare(M.typed_call; type_stability = :error)) isa TypeInstabilityError
end

@testset "undefined names: cached preparations are kept per setting" begin
    cache = PreparationCache()
    kernel = @test_logs (:warn, r"`nowhere` is not defined") match_mode = :any prepare!(
        cache, Missing.arm)
    # The cached kernel is returned as it is, and does not serve a refusal.
    @test isempty(reports(() -> @test prepare!(cache, Missing.arm).plan === kernel.plan))
    @test_throws UnboundNameError prepare!(cache, Missing.arm; unbound_names = :error)
end

@testset "undefined names: once per process" begin
    logger = Test.TestLogger(; respect_maxlog = true)
    Base.CoreLogging.with_logger(logger) do
        for _ in 1:3
            prepare(Missing.call)
            prepare(Missing.cell)
        end
    end
    @test count(log -> log.group === :unbound_names, logger.logs) == 2
end

module Bound
using ReactiveKernels
@kernel rows(a::Float64, x::Vector{Float64}, group::Vector{Int}) = begin
    y = plate(x, group) do v, g
        g == 1 ? v * a : nowhere(v * a)
    end
    total = sum(y)
end
end

@testset "undefined names: bound data" begin
    x = [1.0, 2.0]
    # Data that take the arm keep its name; data that never do drop it.
    for bind in ((; kwargs...) -> prepare(Bound.rows; kwargs...),
                 (; kwargs...) -> prepare!(PreparationCache(), Bound.rows; kwargs...))
        message = only(reports(() -> bind(; bound = (; x, group = [1, 2]))))
        @test occursin("`nowhere` is not defined in module `$Bound`", message)
        @test occursin("`nowhere(v * a)`", message)
        @test_throws UnboundNameError bind(; bound = (; x, group = [1, 2]), unbound_names = :error)
        untaken = bind(; bound = (; x, group = [1, 1]), unbound_names = :error)
        @test untaken(2.0) == 6.0
    end
end

end
