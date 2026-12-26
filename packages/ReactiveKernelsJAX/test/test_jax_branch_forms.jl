module JAXBranchFormTests
# The Python a branch emits names nothing it need not (snag
# rkppl-jax-source-681f7aff): a traced selection between values already bound
# is `jnp.where`, an arm without statements is a `lambda`, a branch decided
# while tracing is Python's own `if`, and its guard `n == k || throw(...)` is
# `if not (...): raise`. Values and gradients are the native kernel's,
# including at a degenerate scale, where the untaken arm is non-finite.
using ReactiveKernels, Test
include("jax_python.jl")

# A Gaussian log density whose scale guard selects between bound values.
@kernel jax_form_guarded(x::Float64, m::Float64, s::Float64, ls::Float64) = begin
    z = (x - m) / (s == 0 && x == m ? 1.0 : s)
    lp = -0.5 * z^2 - (s == 0 && x != m ? 0.0 : ls)
    return lp
end
# An arm that computes stays a lazy `jax.lax.cond`: it is not evaluated where
# the other arm is taken (`x / s` at `s == 0`).
@kernel jax_form_lazy(x::Float64, s::Float64, ls::Float64) = begin
    lp = x < 0 ? -Inf : -ls - x / s
    return lp
end
# An `if` whose arm assigns an outer local keeps a lazy branch.
@kernel jax_form_carried(x::Float64, s::Float64) = begin
    lp = begin
        k = 1.0
        if x > s
            k = x - s
        end
        k * x
    end
    return lp
end
# A guard decided while tracing.
@kernel jax_form_static(x::Vector{Float64}) = begin
    total = begin
        length(x) == 3 || throw(DimensionMismatch("x must hold three values"))
        sum(x)
    end
    return total
end

closures(text) = count(r"(?m)^\s*def (then|else)_arm", text)
fd(f, x; h = 1e-6) = (f(x + h) - f(x - h)) / 2h

@testset "jax_source: branch forms name nothing they need not" begin
    guarded = string(jax_source(jax_form_guarded; have = (:x, :m, :s, :ls), want = :lp))
    @test closures(guarded) == 0
    @test !occursin("jax.lax.cond(", guarded)
    @test occursin("jnp.where(jnp.logical_and(s == 0, x == m), 1.0, s)", guarded)
    @test occursin("jnp.where(jnp.logical_and(s == 0, x != m), 0.0, ls)", guarded)
    lazy = string(jax_source(jax_form_lazy; have = (:x, :s, :ls), want = :lp))
    @test closures(lazy) == 0
    @test occursin("jax.lax.cond(x < 0, lambda: -jnp.inf, lambda: ", lazy)
    # The arm that assigns the local has a statement: a nested function, in
    # a lazy `jax.lax.cond`; the other arm is an expression.
    carried = string(jax_source(jax_form_carried; have = (:x, :s), want = :lp))
    @test occursin(r"jax\.lax\.cond\(x > s, then_arm, lambda: ", carried)
    @test !occursin("def else_arm", carried)
    static = string(jax_source(jax_form_static; have = (:x,), want = :total))
    @test closures(static) == 0
    @test !occursin(r"\bvalue\b", static)
    @test occursin("    if not (x.size == 3):\n        raise ValueError(\"x must hold three values\")", static)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_form_guarded; have = (:x, :m, :s, :ls), want = :lp)
        src = jax_source(jax_form_guarded; have = (:x, :m, :s, :ls), want = :lp)
        # Ordinary, and degenerate: `s == 0` with the log scale `-Inf`, at and
        # away from the location.
        for args in ((0.4, -0.3, 1.7, log(1.7)), (0.4, 0.4, 0.0, -Inf), (0.4, -0.3, 0.0, -Inf))
            r = rk_jax_evaluate(src, "kernel", args; grad = true)
            @test isequal(r.value, native(args...))
            # The derivative in `x`; at `s == 0` away from the location the
            # native density is the constant `-0.5 * Inf`.
            slope = isfinite(native(args...)) ?
                fd(u -> native(u, args[2:end]...), args[1]) : NaN
            isfinite(slope) && @test r.grad ≈ slope rtol = 1e-6
        end
        @test only(rk_jax_evaluate(src, "kernel", (0.4, 0.4, 0.0, -Inf); grad = true).grad) == 0
        native = prepare(jax_form_lazy; have = (:x, :s, :ls), want = :lp)
        src = jax_source(jax_form_lazy; have = (:x, :s, :ls), want = :lp)
        for args in ((0.4, 1.3, log(1.3)), (-0.4, 1.3, log(1.3)), (-0.4, 0.0, -Inf))
            r = rk_jax_evaluate(src, "kernel", args; grad = true)
            @test isequal(r.value, native(args...))
            # The untaken arm's `x / 0` reaches neither the value nor the gradient.
            args[1] < 0 && @test only(r.grad) == 0
        end
        native = prepare(jax_form_carried; have = (:x, :s), want = :lp)
        src = jax_source(jax_form_carried; have = (:x, :s), want = :lp)
        for args in ((0.4, 1.3), (2.4, 1.3))
            r = rk_jax_evaluate(src, "kernel", args; grad = true)
            @test r.value ≈ native(args...) rtol = 1e-14
            @test r.grad ≈ fd(u -> native(u, args[2]), args[1]) rtol = 1e-6
        end
        native = prepare(jax_form_static; have = (:x,), want = :total)
        src = jax_source(jax_form_static; have = (:x,), want = :total)
        @test rk_jax_evaluate(src, "kernel", ([0.1, 0.2, 0.4],)).value ≈ native([0.1, 0.2, 0.4])
        @test_throws DimensionMismatch native([0.1, 0.2])
        @test_throws "x must hold three values" rk_jax_evaluate(src, "kernel", ([0.1, 0.2],))
    end
end

# A list of arrays keeps the lengths of its rows after a branch that replaces one of them,
# or writes into one. `sum(r[1])` counted as many entries as the list has rows.
@traceable jax_form_first_row(u, least) = begin r = [2 .* u, 3 .* u]; if u[1] > least; r[1] = 5 .* u; end; r end
@kernel jax_form_rows(x::Vector{Float64}, least::Float64) = begin
    replaced = let r = [2 .* x, 3 .* x]; if x[1] > least; r[1] = 5 .* x; end; sum(r[1]) end
    beside = let r = [2 .* x, 3 .* x]; if x[1] > least; r[1] = 5 .* x; end; sum(r[2]) end
    either = let r = [2 .* x, 3 .* x]; if x[1] > least; r[1] = 5 .* x; else; r[2] = 7 .* x; end; sum(r[1]) + 10 * sum(r[2]) end
    written = let r = [2 .* x, 3 .* x]; if x[1] > least; r[1] .+= 1; end; sum(r[1]) + 10 * sum(r[2]) end
    short = let r = [2 .* x, 3 .* x]; x[1] > least && (r[1] = 5 .* x); sum(r[1]) + 10 * sum(r[2]) end
    helper = let r = jax_form_first_row(x, least); sum(r[1]) + 10 * sum(r[2]) end
    lengths = let r = [2 .* x, 3 .* x]; if x[1] > least; r[1] = 5 .* x; end; 1.0 * length(r) + 10 * length(r[2]) end
    total = replaced + beside + either + written + short + helper + lengths
end
@testset "jax_source: a list keeps its row lengths after a branch that replaces a row" begin
    want = (:replaced, :beside, :either, :written, :short, :helper, :lengths)
    x = [1.0, 2.0, 4.0]
    native(least) = prepare(jax_form_rows; have = (:x, :least), want)(x, least)
    @test values(native(0.0)) == (35.0, 21.0, 245.0, 227.0, 245.0, 245.0, 32.0)
    @test values(native(3.0)) == (14.0, 21.0, 504.0, 224.0, 224.0, 224.0, 32.0)
    if !rk_jax_available()
        @test_skip false
    else
        src = jax_source(jax_form_rows; have = (:x, :least), want)
        for least in (0.0, 3.0)
            @test Tuple(rk_jax_evaluate(src, "kernel", (x, least)).value) == values(native(least))
        end
        total = prepare(jax_form_rows; have = (:x, :least), want = :total)
        src = jax_source(jax_form_rows; have = (:x, :least), want = :total)
        for least in (0.0, 3.0)
            slope = [fd(u -> total([x[1:k-1]; u; x[k+1:3]], least), x[k]) for k in 1:3]
            @test rk_jax_evaluate(src, "kernel", (x, least); grad = true).grad ≈ slope rtol = 1e-6
        end
    end
end

# A `plate` in an arm of a branch, in a loop, and in the cell of another one there.
@kernel jax_form_lazy_plates(a::Float64, x::Vector{Float64}) = begin
    asked = a > 0 ? sum(plate(x) do v
        w = v * a
        w^2 + 1.0
    end) : 0.0
    counted = let s = 0.0
        for k in 1:3
            s += sum(plate(x, a) do v, b
                v * b + k
            end)
        end
        s
    end
    within::Float64 = a > 0 ? sum(plate(x) do v
        sum(plate(x) do u
            u * v * a
        end)
    end) : -1.0
    lp = asked + counted + within
end

@testset "jax_source: a plate that its statement does not always run" begin
    native = prepare(jax_form_lazy_plates; have = (:a, :x), want = :lp)
    src = jax_source(jax_form_lazy_plates; have = (:a, :x), want = :lp)
    @test native(2.0, [1.0, 2.0]) == 22.0 + 30.0 + 18.0
    if !rk_jax_available()
        @test_skip false
    else
        for args in ((2.0, [1.0, 2.0]), (-2.0, [1.0, 2.0, 0.5]))
            r = rk_jax_evaluate(src, "kernel", args; grad = true)
            @test r.value ≈ native(args...) rtol = 1e-14
            @test r.grad ≈ fd(a -> native(a, args[2]), args[1]) rtol = 1e-6
        end
    end
end

# Constants computed once, then read at fixed positions inside the arms of a
# branch on a value that varies along a plate (snag traced-one-batch-bd4eb2bf).
@traceable function jax_form_constants(a)
    k = fill(0.0, 4)
    k[1] = a
    k[2] = 2a
    k[3] = a * a
    k[4] = 1.0
    return k
end
@traceable function jax_form_entries(k, dt)
    out = 0.0
    if dt > 0
        w = fill(dt, 2)
        w[2] = 3dt
        if k[4] > 0.5
            out = exp(-k[1] * dt) + k[2] * w[1] + k[3] + k[1]
        else
            out = k[1] * w[2]
        end
    end
    return out
end
@kernel jax_form_vector(a::Float64, dts::Vector{Float64}) = begin
    k = jax_form_constants(a)
    values = plate(dts, Ref(k)) do dt, ks
        jax_form_entries(ks, dt)
    end
    total = sum(values)
    return total
end

@testset "jax_source: an arm reads an outer array's fixed entries before its branch" begin
    # `jax.lax.cond` under `vmap` selects every operand its arms capture per
    # lane: an arm capturing the vector makes each read as wide as the vector.
    have = (:a, :dts)
    src = jax_source(jax_form_vector; have, want = :total, data = (:dts,))
    body = first(split(last(split(string(src), "def jax_form_entries(")), "\n\n\n"))
    before, outer = split(body, "def then_arm_2():"; limit = 2)
    # Each read is the entry where the vector has entries, which Python
    # decides while JAX traces (`_jax_empty_axis_hoisted`).
    for i in 0:3
        @test occursin("    k_at_$i = (k[$i] if k.size != 0 else ", before)
    end
    @test !occursin("k[", outer)
    # An array the outer arm builds is read there, before the inner branch.
    written, inner = split(outer, "def then_arm():"; limit = 2)
    @test occursin(r"\n        (w\w*)_at_0 = \(\1\[0\] if \1\.size != 0 else ", written)
    @test occursin(r"\n        (w\w*)_at_1 = \(\1\[1\] if \1\.size != 0 else ", written)
    @test !occursin(r"\bw\w*\[", inner)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_form_vector; have, want = :total)
        for dts in ([0.1, 0.0, 0.5, -1.0], [0.0], Float64[])
            r = rk_jax_evaluate(src, "kernel", (0.75, dts); prepare = :arguments, grad = true)
            @test r.value ≈ native(0.75, dts) rtol = 1e-14
            @test r.grad ≈ fd(a -> native(a, dts), 0.75) rtol = 1e-6 atol = 1e-9
        end
        mktempdir() do dir
            write(joinpath(dir, "model.py"), src)
            write(joinpath(dir, "trace.py"), raw"""
import jax
import numpy as np
import model

def shapes(jaxpr):
    for eq in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        for v in eq.outvars:
            yield v.aval.shape
        for param in eq.params.values():
            for child in param if isinstance(param, (tuple, list)) else (param,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    yield from shapes(child)

# Seven lanes of the plate and a vector of four: no value of the gradient is
# the vector repeated for every lane.
data = model.prepare_data(dts=np.linspace(-0.2, 1.0, 7))
grad = jax.grad(lambda a: model.kernel(a, **data))
assert (7, 4) not in set(shapes(jax.make_jaxpr(grad)(0.75)))
""")
            @test success(pipeline(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "trace.py"))`; dir); stdout, stderr))
        end
    end
end

end
