# `seldom(condition)`: a branch whose first arm JAX runs only where some lane
# of a mapped call takes it. `only_saves_work(condition)`: one whose first arm
# JAX always runs. Every other target runs an ordinary branch for both.
module JAXSeldomTests
using ReactiveKernels, ReactiveKernelsCpp, ReactiveKernels.Procedures, LinearAlgebra, Test
import ReactiveKernelsJS
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

# A factor made anew when the metric has changed, and one with no mark.
@kernel refreshed(metric::Matrix{Float64}, kept::Matrix{Float64}, q::Vector{Float64}, changed::Bool) = begin
    factor = seldom(changed) ? Matrix(rk_cholesky_lower(metric)) : kept
    value = sum(abs2, factor * q)
end
@kernel plain(metric::Matrix{Float64}, kept::Matrix{Float64}, q::Vector{Float64}, changed::Bool) = begin
    factor = changed ? Matrix(rk_cholesky_lower(metric)) : kept
    value = sum(abs2, factor * q)
end
# A statement that assigns, inside a loop.
@kernel stepped(metric::Matrix{Float64}, q::Vector{Float64}, changes::Vector{Bool}) = value = begin
    factor = zeros(size(metric))
    total = 0.0
    for change in changes
        if seldom(change)
            factor = Matrix(rk_cholesky_lower(metric))
        end
        total += sum(abs2, factor * q)
    end
    total
end
# The mark in a function that a kernel calls, and in a kernel that a kernel calls.
@traceable function kept_factor(metric, kept, changed)
    if seldom(changed)
        return Matrix(rk_cholesky_lower(metric))
    end
    kept
end
@kernel called(metric::Matrix{Float64}, kept::Matrix{Float64}, q::Vector{Float64}, changed::Bool) = begin
    factor = kept_factor(metric, kept, changed)
    value = sum(abs2, factor * q)
end
const inner_factor = prepare(refreshed; want = :factor)
@kernel nested(metric::Matrix{Float64}, kept::Matrix{Float64}, q::Vector{Float64}, changed::Bool) = begin
    factor = inner_factor(metric, kept, q, changed)
    value = sum(abs2, factor * q)
end
# The mark on a branch of a method.
@kernel factored(metric::Matrix{Float64}) = factor = Matrix(rk_cholesky_lower(metric))
@kernel measured(factor::Matrix{Float64}, q::Vector{Float64}) = value = sum(abs2, factor * q)
method(mark, factor = KernelCallee(factored)) = Procedure(:kernel;
    inputs = [:metric => Matrix{Float64}, :kept => Matrix{Float64}, :q => Vector{Float64}, :changed => Bool],
    outputs = :value, body = [If(:changed, Call(:kept, factor, :metric); mark),
                              Call(:value, KernelCallee(measured), (:kept, :q))])
# The condition as a whole is marked, or nothing is.
@kernel either(x::Float64, a::Bool, b::Bool) = value = seldom(a || b) ? exp(x) : x

# Nobody reads `joined` where `join` is false.
@kernel joining(x::Vector{Float64}, join::Bool) = value = begin
    joined = 0.0
    if only_saves_work(join)
        joined = sum(exp, x)
    end
    ifelse(join, joined, x[1])
end
@kernel unmarked(x::Vector{Float64}, join::Bool) = value = begin
    joined = 0.0
    if join
        joined = sum(exp, x)
    end
    ifelse(join, joined, x[1])
end

@testset "a branch that is seldom taken" begin
    metric, kept, q = [4.0 1.0; 1.0 3.0], [2.0 0.0; 1.0 1.0], [0.5, -1.0]
    for changed in (false, true)
        for spec in (refreshed, called, nested)
            @test prepare(spec; want = :value)(metric, kept, q, changed) == prepare(plain; want = :value)(metric, kept, q, changed)
        end
    end
    @test string(jax_source(method(nothing))) != string(jax_source(method(:seldom)))
    @test cpp_source(refreshed; want = :value, runtime = :portable) isa String
    @test ReactiveKernels.js_source(either) isa String
    values = [prepare(stepped)(metric, q, changes) for changes in ([false, true, false], fill(false, 3))]
    sources = (; refreshed = jax_source(refreshed; want = :value), plain = jax_source(plain; want = :value), stepped = jax_source(stepped),
               called = jax_source(called; want = :value), nested = jax_source(nested; want = :value),
               either = jax_source(either), method = jax_source(method(:seldom)))
    for (name, source) in pairs(sources)
        @test occursin(name === :method ? "= _seldom(changed, " : "_rk_seldom(jax.lax.cond, ", string(source)) == (name !== :plain)
    end
    if rk_jax_available()
        mktempdir() do dir
            for (name, source) in pairs(sources)
                write(joinpath(dir, "seldom_$name.py"), source)
            end
            driver = joinpath(@__DIR__, "jax_seldom.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir $values`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "a branch that only saves work" begin
    x = [0.5, -1.0]
    @test prepare(joining)(x, true) == sum(exp, x) && prepare(joining)(x, false) == 0.5
    marked, ordinary = string(jax_source(joining; want = :value)), string(jax_source(unmarked; want = :value))
    @test !occursin("lax.cond(join", marked) && occursin("lax.cond(join", ordinary)
    # Where the condition is known while tracing, the arm is not computed.
    @test occursin("if join:", string(jax_source(joining; data = (:join,), want = :value)))
    # In a method too, unless the arm is where a call hands out its arguments.
    saving = method(:only_saves_work)
    @test occursin("(when_changed)(", string(jax_source(saving))) && !occursin("cond(changed", string(jax_source(saving)))
    open = External(:factored; inputs = (Matrix{Float64},), outputs = (Matrix{Float64},))
    apart = cut_at(method(:only_saves_work, open), :factored).procedure
    @test occursin("cond(changed", string(jax_source(apart))) && !occursin("(when_changed)(", string(jax_source(apart)))
    # The other targets keep the branch: a text like the unmarked kernel's.
    for source in (k -> cpp_source(k; runtime = :portable), ReactiveKernels.js_source)
        @test count("if", string(source(joining))) >= count("if", string(source(unmarked)))
    end
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "joining.py"), marked)
            code = """
                import sys; sys.path.insert(0, sys.argv[1])
                import jax, jax.numpy as jnp, numpy as np, joining
                x, join = jnp.array([0.5, -1.0]), jnp.array([True, False])
                f = lambda x, join: joining.kernel(x, join)
                value, slope = jax.vmap(jax.value_and_grad(f), (None, 0))(x, join)
                np.testing.assert_allclose(value, [np.exp(0.5) + np.exp(-1.0), 0.5], rtol=1e-14)
                np.testing.assert_allclose(slope, [[np.exp(0.5), np.exp(-1.0)], [1.0, 0.0]], rtol=1e-14)
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $code $dir`; stdout, stderr))
        end
    end
end
end
