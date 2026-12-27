module JAXGuardedScalarTests
import ReactiveKernelsJAX
using ReactiveKernels, Test
include("jax_python.jl")

@kernel root_graph(a::Float64, b::Float64) = begin
    value::Float64 = a + sqrt(b)
    da::Int = 1
    db::Float64 = 0.5 / sqrt(b)
    return value, da, db
end
const root = scalar_derivative_rule(root_graph; primal=:value, partials=(a=:da, b=:db), name=:root)
@kernel offset(a::Float64, b::Float64) = begin
    norm::Float64 = b == Inf ? 0.0 : root(a, b / 2)
    score(x::Float64)::Float64 = norm + x
end
@kernel mapped(a::Float64, b::Float64, xs::Vector{Float64}) = begin
    terms = plate(xs, Ref(a), Ref(b)) do x, t, u
        (x > 0) & (u >= 0) ? offset(t,u).score(x) : 0.0
    end
    total = sum(terms)
end
@kernel ragged(a::Float64, b::Float64, rows::Vector{Vector{Float64}}) = begin
    totals = plate(rows, Ref(a), Ref(b)) do row, t, u
        terms = plate(row, Ref(t), Ref(u)) do x, v, w
            (x > 0) & (w >= 0) ? offset(v,w).score(x) : 0.0
        end
        sum(terms)
    end
    total = sum(totals)
end
@kernel unsafe(a::Float64, xs::Vector{Float64}) = begin
    terms = plate(xs, Ref(a)) do x, t
        (x > 0) & (t > 0) ? root(x, 1 / t) : 0.0
    end
    total = sum(terms)
end
# `mapped` with its support test written as a law's own checks reach a cell: on
# an arm's copy of an input (`x > 0`, as `1.0 * x > 0` inside the arm), and on
# a value the cell computes.
@kernel copied(a::Float64, b::Float64, xs::Vector{Float64}) = begin
    terms = plate(xs, Ref(a), Ref(b)) do x, t, u
        if u >= 0
            c = 1.0 * x
            shape = 1.0 * u
            c > 0 ? offset(t, shape).score(c) : 0.0
        else
            0.0
        end
    end
    total = sum(terms)
end
@kernel computed(a::Float64, b::Float64, xs::Vector{Float64}) = begin
    terms = plate(xs, Ref(a), Ref(b)) do x, t, u
        e = exp(x)
        (e > 1) & (u >= 0) ? offset(t, u).score(x) : 0.0
    end
    total = sum(terms)
end
# An inner guard that reads what only its arm may compute (the square root's
# domain check holds for `x > 0` alone) cannot be read before the branch. The
# second call has that guard too, and reads the first one's value.
@kernel checked_guard(b::Float64, xs::Vector{Float64}) = begin
    terms = plate(xs, Ref(b)) do x, u
        if x > 0
            r = sqrt(x)
            r > 1 ? root(1.0, u) * x : 0.0
        else
            0.0
        end
    end
    total = sum(terms)
end
@kernel reused(b::Float64, xs::Vector{Float64}) = begin
    terms = plate(xs, Ref(b)) do x, u
        if x > 0
            wide = root(1.0, u) * x
            r = sqrt(x)
            r > 1 ? wide + root(1.0, u) : wide
        else
            0.0
        end
    end
    total = sum(terms)
end
# A cell's own operand: the call is not shared, and its square root's check
# holds for the cells that take it.
@kernel own_root(a::Float64, xs::Vector{Float64}) = begin
    terms = plate(xs, Ref(a)) do x, t
        x > 0 ? root(t, x - 2) : 0.0
    end
    total = sum(terms)
end
# A rule whose graph calls another declared rule checks that rule's
# arguments; a rule that checks nothing but its own declared arguments (at
# each call site) is shared by every call site.
@kernel square_graph(a::Float64) = begin
    y::Float64 = a * a
    dy::Float64 = 2a
    return y, dy
end
const square = scalar_derivative_rule(square_graph; primal = :y, partials = (a = :dy,), name = :square)
@kernel scaled_graph(a::Float64, b::Float64) = begin
    y::Float64 = square(a) * b
    da::Float64 = 2a * b
    db::Float64 = square(a)
    return y, da, db
end
const scaled = scalar_derivative_rule(scaled_graph; primal = :y, partials = (a = :da, b = :db),
                                     name = :scaled)
@kernel nested(xs::Vector{Float64}) = begin
    v = plate(xs) do x
        x > 0 ? scaled(x, 3.0) + square(x) : 0.0
    end
    total = sum(v)
end
@kernel direct(a::Float64, b::Float64) = begin
    value = root(a, b)
end
@kernel nested_scalar(x::Float64) = begin
    z = x > 0 ? scaled(x, 3.0) : 0.0
    return z
end

@testset "guarded shared scalar rules" begin
    src = jax_source(mapped; have=(:a,:b,:xs), want=:total)
    @test occursin("_rk_scalar_demand(", string(src))
    @test occursin("_rk_cell_tangent(selected, tangents[", string(src))
    @test !occursin("_rk_scalar_demand(", string(jax_source(unsafe; want=:total)))
    if rk_jax_available()
        native = prepare(ragged; have=(:a,:b,:rows), want=:total)
        rowsource = jax_source(ragged; have=(:a,:b,:rows), want=:total)
        for rows in ([Float64[], [1.,-2.,3.]], [Float64[], Float64[]], Vector{Float64}[])
            got = rk_jax_evaluate(rowsource, "kernel", (1.0, 2.0, rows); grad=true)
            @test got.value ≈ native(1.0, 2.0, rows)
            @test got.grad == sum(row -> count(>(0), row), rows; init=0)
        end
        driver = joinpath(@__DIR__, "jax_guarded_scalars.py")
        for program in (mapped, copied, computed)
            mktempdir() do dir
                path = joinpath(dir, "mapped.py")
                write(path, jax_source(program; have=(:a,:b,:xs), want=:total))
                @test success(pipeline(`$RK_JAX_PYTHON $driver $path`; stdout, stderr))
            end
        end
    else
        @test_skip false
    end
end

# Which guards a shared call can be computed before: those on inputs, on an
# arm's copy of an input and on values of the cell, not those on a value only
# an arm computes.
@testset "a shared scalar rule reads its guards in the cell's own terms" begin
    calls(src) = length(collect(eachmatch(r"_guarded\(selected_cell", string(src))))
    source(k; have=(:b,:xs)) = jax_source(k; have, want=:total)
    @test calls(source(copied; have=(:a,:b,:xs))) == 1
    @test calls(source(computed; have=(:a,:b,:xs))) == 1
    @test calls(source(checked_guard)) == 0
    @test calls(source(reused)) == 1
    # The arm reads the value again instead of calling the rule.
    @test length(collect(eachmatch(r"\bshared_value\b", string(source(reused))))) == 3
    if rk_jax_available()
        for k in (checked_guard, reused), b in (4.0, 0.0), xs in ([2.0, -3.0, 0.5], [-1.0, 0.25], [-1.0])
            native = prepare(k; have=(:b,:xs), want=:total)
            got = rk_jax_evaluate(source(k), "kernel", (b, xs); grad=true)
            @test got.value ≈ native(b, xs)
            weight = k === checked_guard ? sum(x -> x > 1 ? x : 0.0, xs) :
                                           sum(x -> x > 1 ? x + 1 : max(x, 0.0), xs)
            @test got.grad ≈ (iszero(weight) ? 0.0 : weight * 0.5 / sqrt(b))
        end
    else
        @test_skip false
    end
end

# A rule's helpers are shared by its call sites and translated without their
# branch guards. Under a data-dependent condition, a call whose rule runs a
# check (`root`'s square root, `square`'s declared argument read inside
# `scaled`) calls masked helpers, whose checks hold where no lane takes the
# call; native code checks only where it does (todo 17a1mb4).
@testset "masked scalar rules check only where the call runs" begin
    text = string(jax_source(mapped; have=(:a,:b,:xs), want=:total))
    @test occursin("def _root_masked(x1, x2, active):", text)
    @test occursin("_rk_selected_masked_cut(", text)
    own = jax_source(own_root; have=(:a,:xs), want=:total)
    @test occursin("_root_masked(", string(own))
    src = jax_source(nested; have=(:xs,), want=:total)
    text = string(src)
    @test occursin("def _scaled_masked(", text)
    @test occursin("def _square(", text)
    @test !occursin("_square_masked", text)
    # Outside a data-dependent condition the helpers are the shared ones.
    @test !occursin("_masked", string(jax_source(direct; have=(:a,:b), want=:value)))
    scalar = jax_source(nested_scalar; have=(:x,), want=:z)
    @test occursin("def _scaled_masked(", string(scalar))
    if rk_jax_available()
        native = prepare(own_root; have=(:a,:xs), want=:total)
        for xs in ([3.0, -1.0, 4.5], Float64[], [-1.0])
            got = rk_jax_evaluate(own, "kernel", (0.5, xs); grad=true)
            @test got.value ≈ native(0.5, xs)
            @test got.grad ≈ count(>(0), xs)
        end
        @test_throws DomainError native(0.5, [1.0])
        @test_throws "sqrt of a negative real value" rk_jax_evaluate(own, "kernel", (0.5, [1.0]))
        native = prepare(nested; have=(:xs,), want=:total)
        for xs in ([2.0, -1.0, 1.0], [-3.0])
            got = rk_jax_evaluate(src, "kernel", (xs,); grad=true)
            @test got.value ≈ native(xs)
            @test got.grad ≈ [x > 0 ? 8x : 0.0 for x in xs]
        end
        @test rk_jax_evaluate(src, "kernel", (Float64[],)).value == native(Float64[]) == 0
        native = prepare(nested_scalar; have=(:x,), want=:z)
        for x in (2.0, -2.0)
            got = rk_jax_evaluate(scalar, "kernel", (x,); grad=true)
            @test got.value ≈ native(x)
            @test got.grad ≈ (x > 0 ? 6x : 0.0)
        end
    else
        @test_skip false
    end
end

@testset "a probe's checks leave both runtime-check counts as they were" begin
    # Whether a masked rule checks is found by translating its helpers into a
    # discarded copy of the module (`_jax_scratch_effects`). A static check
    # there, such as a declared argument's dtype check, counts in
    # `_JAX_EFFECTS` and in `_JAX_STATIC_EFFECTS`. Both counts return to their
    # values: a static count left behind would make a later check on values
    # look static, and a padded plate would reorder its rows around it.
    RK = ReactiveKernels
    ctx = ReactiveKernelsJAX.Context(ReactiveKernelsJAX._JaxModule(), ReactiveKernelsJAX._JaxScope(), nothing, Main, Dict{Symbol,ReactiveKernelsJAX.Operand}(), nothing)
    mark = ReactiveKernelsJAX._jax_effects_mark()
    emitted = ReactiveKernelsJAX._jax_scratch_effects(ctx) do probe
        ReactiveKernelsJAX._JAX_EFFECTS[] += 2
        ReactiveKernelsJAX._JAX_STATIC_EFFECTS[] += 1
    end
    @test emitted == 2
    @test ReactiveKernelsJAX._jax_effects_mark() == mark
    @test ReactiveKernelsJAX._jax_ordered_effects_since(mark) == 0
end

@testset "a probe reads the helpers written so far and keeps its own to itself" begin
    # The copy of the module has the keys of every kind that name a helper.
    RK = ReactiveKernels
    mod = ReactiveKernelsJAX._JaxModule()
    known = (:layout, (:helper, "_rk_one"), ("two", Float64), Float64)
    foreach(k -> mod.helper_names[k] = string(k), known)
    ctx = ReactiveKernelsJAX.Context(mod, ReactiveKernelsJAX._JaxScope(), nothing, Main, Dict{Symbol,ReactiveKernelsJAX.Operand}(), nothing)
    ReactiveKernelsJAX._jax_scratch_effects(ctx) do probe
        @test all(k -> probe.mod.helper_names[k] == string(k), known)
        probe.mod.helper_names[(:helper, "_rk_two")] = "_rk_two"
    end
    @test length(mod.helper_names) == length(known)
    @test !haskey(mod.helper_names, (:helper, "_rk_two"))
end

# A package names its function's helper, or gives its source, with any string type.
twice_shifted(x) = 2x + 1
thrice(x) = 3x
ReactiveKernelsJAX.elementwise(::typeof(twice_shifted)) =
    "_example_twice_shifted" => strip("""
def _example_twice_shifted(x):
    return 2 * x + 1
""")
ReactiveKernelsJAX.elementwise(::typeof(thrice)) = strip(" jnp.example_thrice ")
@kernel package_strings(x::Float64) = begin
    y::Float64 = twice_shifted(x) + thrice(x)
end
@testset "a package's translation may be a part of a string" begin
    text = string(jax_source(package_strings; want = :y))
    @test occursin("def _example_twice_shifted(x):", text)
    @test occursin("jnp.example_thrice(", text)
end
end
