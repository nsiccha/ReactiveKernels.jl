module JAXGuardedScalarTests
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
        mktempdir() do dir
            path = joinpath(dir, "mapped.py")
            write(path, src)
            driver = joinpath(@__DIR__, "jax_guarded_scalars.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $path`; stdout, stderr))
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
    # discarded copy of the module (`_jax_scratch_effects`). A check there
    # that tracing decides, such as a declared argument's dtype check, counts
    # in `_JAX_EFFECTS` and in `_JAX_UNIFORM_CHECKS`. Both counts return to
    # their values: a uniform count left behind would make a later check on
    # values look like one tracing decides, and a padded plate would reorder
    # its rows around it.
    RK = ReactiveKernels
    ctx = RK._JaxContext(RK._JaxModule(), RK._JaxScope(), nothing, Main, Dict{Symbol,RK._PyVal}(), nothing)
    mark = RK._jax_effects_mark()
    emitted = RK._jax_scratch_effects(ctx) do probe
        RK._JAX_EFFECTS[] += 2
        RK._JAX_UNIFORM_CHECKS[] += 1
    end
    @test emitted == 2
    @test RK._jax_effects_mark() == mark
    @test RK._jax_ordered_effects_since(mark) == 0
end
end
