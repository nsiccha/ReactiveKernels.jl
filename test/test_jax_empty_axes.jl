module JAXEmptyAxesTests
using ReactiveKernels, Test
include("jax_python.jl")

# Scalar indices into an empty axis in code the module may never run: JAX
# traces the body of a loop whose number of steps is data even when it takes
# no step, and both arms of a `jax.lax.cond`, and an index into an axis of
# size zero raised `IndexError` while tracing (snag jax-gradient-fix-0ed7a8f5,
# RKPPL's LKJ weight loop over an empty packed vector). Julia never runs those
# accesses; one it does run raises `BoundsError`.

# The LKJ Jacobian weight loop (RKPPL `_ppl_lkj_weights`) and one loop.
@traceable function jax_empty_axes_weights(K, P)
    weights = zeros(Float64, P)
    p = 0
    for j in 2:K
        for i in 1:(j - 1)
            p += 1
            weights[p] = (j - i + 1) / 2
        end
    end
    weights
end
@traceable function jax_empty_axes_flat(K, P)
    weights = zeros(Float64, P)
    for i in 1:K
        weights[i] = 1.0 * i
    end
    weights
end
# A read in a loop over a data range, and in a `while` loop.
@traceable function jax_empty_axes_read(x, K)
    s = 0.0
    for i in 1:K
        s += x[i]
    end
    s
end
@traceable function jax_empty_axes_while(x, K)
    s = 0.0
    i = 0
    while i < K && s < 100.0
        i += 1
        s += x[i]
    end
    s
end
# A write and a read in a branch on data; the read of a literal position is
# taken before the branch (`_jax_entry_before_branch`).
@traceable function jax_empty_axes_branch(P, K)
    w = zeros(Float64, P)
    if K > 0
        w[1] = 1.0
    end
    w
end
@traceable jax_empty_axes_select(x, K) = K > 0 ? x[1] : 0.0
# A read under an inner guard not defined where the read is taken
# (`_jax_entry_before_branch`): the entry or a zero is taken before the outer
# branch and the check stays in the inner arm.
@traceable function jax_empty_axes_nested_branch(x, K)
    s = 0.0
    if K > 0
        if K > 1
            s = x[1]
        end
    end
    s
end
# A row of a matrix without rows.
@traceable function jax_empty_axes_rows(X, K)
    s = 0.0
    for i in 1:K
        s += sum(X[i, :])
    end
    s
end

@kernel jax_empty_axes_nested(u::Vector{Float64}, k::Int) = begin
    weights = jax_empty_axes_weights(k, length(u))
    value = sum(weights .* u)
    return value
end
@kernel jax_empty_axes_single(u::Vector{Float64}, k::Int) = begin
    weights = jax_empty_axes_flat(k, length(u))
    value = sum(weights .* u)
    return value
end
@kernel jax_empty_axes_reads(u::Vector{Float64}, k::Int) = begin
    value = jax_empty_axes_read(u, k)
    return value
end
@kernel jax_empty_axes_whiles(u::Vector{Float64}, k::Int) = begin
    value = jax_empty_axes_while(u, k)
    return value
end
@kernel jax_empty_axes_branches(u::Vector{Float64}, k::Int) = begin
    w = jax_empty_axes_branch(length(u), k)
    value = sum(w .* u)
    return value
end
@kernel jax_empty_axes_selects(u::Vector{Float64}, k::Int) = begin
    value = jax_empty_axes_select(u, k)
    return value
end
@kernel jax_empty_axes_nested_branches(u::Vector{Float64}, k::Int) = begin
    value = jax_empty_axes_nested_branch(u, k)
    return value
end
@kernel jax_empty_axes_matrix(u::Vector{Float64}, X::Matrix{Float64}, k::Int) = begin
    value = jax_empty_axes_rows(X, k) + sum(u)
    return value
end

const HAVE = (:u, :k)
const EMPTY_AXIS = "BoundsError: attempt to access an empty axis"

# `module.kernel(*args)` under `jax.jit`, each integer argument a device
# `int64` (the reported call: a loop over `1:k` has a data end), and with
# `joint` through `jax.value_and_grad` with respect to the first argument.
const DRIVER = raw"""
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("rk_module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import jax, jax.numpy as jnp
exec(open(sys.argv[2]).read())
args = [jnp.asarray(a, dtype=jnp.int64) if isinstance(a, int) else a for a in ARGS]
def floats(x):
    return "Float64[" + ", ".join(repr(float(v)) for v in np.asarray(x).reshape(-1)) + "]"
try:
    if sys.argv[3] == "joint":
        value, grad = jax.jit(jax.value_and_grad(module.kernel))(*args)
        print("(value = %r, grad = %s)" % (float(value), floats(grad)))
    else:
        print("(value = %r,)" % float(jax.jit(module.kernel)(*args)))
except Exception as e:
    # Whether the error is the empty-axis check's `BoundsError`.
    print("(bounds = %s,)" % ("true" if sys.argv[4] in str(e) else "false"))
"""
function run_device(src, args; joint = true)
    dir = mktempdir()
    write(joinpath(dir, "rk_module.py"), src)
    write(joinpath(dir, "args.py"), "ARGS = [" * join(map(_rk_py_input, args), ", ") * "]\n")
    write(joinpath(dir, "driver.py"), DRIVER)
    files = (joinpath(dir, "driver.py"), joinpath(dir, "rk_module.py"), joinpath(dir, "args.py"))
    out = read(`$RK_JAX_PYTHON $files $(joint ? "joint" : "value") $EMPTY_AXIS`, String)
    Base.eval(Module(), Meta.parse(out))
end
raised_bounds(r) = haskey(r, :bounds) && r.bounds
fd_gradient(f, u, rest...; h = 1e-6) =
    [(f(u .+ h .* (1:length(u) .== i), rest...) - f(u .- h .* (1:length(u) .== i), rest...)) / 2h
     for i in eachindex(u)]

@testset "zero-trip loops with a data end over an empty output" begin
    for (spec, empty_k, reached_k) in ((jax_empty_axes_nested, 1, 2), (jax_empty_axes_single, 0, 1))
        src = jax_source(spec; have = HAVE, want = :value)
        text = string(src)
        # The write is a conditional on the vector's size, decided while
        # JAX traces; on an empty vector its check runs where the write does.
        @test occursin(r"\w+\.at\[\w+ - 1\]\.set\([^\n]*\) if \w+\.size != 0 else _rk_empty_access\(",
                       text)
        @test occursin(EMPTY_AXIS * " of Vector{Float64}", text)
        f = prepare(spec; have = HAVE, want = :value)
        @test f(Float64[], empty_k) == 0.0
        @test_throws BoundsError f(Float64[], reached_k)
        rk_jax_available() || (@test_skip false; continue)
        r = run_device(src, (Float64[], empty_k))
        @test r.value == 0.0
        @test r.grad == Float64[]
        u = [1.0, 2.0, 3.0]
        r = run_device(src, (u, 3))
        @test r.value ≈ f(u, 3)
        @test r.grad ≈ fd_gradient(f, u, 3) atol = 1e-6
        # A write that runs into the empty vector raises, as Julia's does.
        @test raised_bounds(run_device(src, (Float64[], reached_k)))
        # The same call with the count closed over, a Python integer.
        r = rk_jax_evaluate(src, "kernel", (Float64[], empty_k); grad = :joint)
        @test r.value == 0.0
        @test isempty(r.grad)
    end
end

@testset "reads of an empty axis in loops and branches on data" begin
    cases = (
        (jax_empty_axes_reads, [1.0, 2.0], 2, false),
        (jax_empty_axes_whiles, [1.0, 2.0], 2, false),
        (jax_empty_axes_branches, [2.0], 1, true),
        (jax_empty_axes_selects, [3.0], 1, true),
    )
    for (spec, u, k, joint) in cases
        src = jax_source(spec; have = HAVE, want = :value)
        @test occursin(EMPTY_AXIS, string(src))
        f = prepare(spec; have = HAVE, want = :value)
        @test f(Float64[], 0) == 0.0
        @test_throws BoundsError f(Float64[], 1)
        rk_jax_available() || (@test_skip false; continue)
        r = run_device(src, (Float64[], 0); joint)
        @test r.value == 0.0
        joint && @test r.grad == Float64[]
        r = run_device(src, (u, k); joint)
        @test r.value ≈ f(u, k)
        joint && @test r.grad ≈ fd_gradient(f, u, k) atol = 1e-6
        @test raised_bounds(run_device(src, (Float64[], 1); joint))
    end
    # The literal read is still taken before the branch, with its check,
    # whose guard is defined there, so the branch selects between bound
    # values.
    text = string(jax_source(jax_empty_axes_selects; have = HAVE, want = :value))
    @test occursin(r"\n *(\w+)_at_0 = \(\1\[0\] if \1\.size != 0 else _rk_empty_access\(", text)
    @test occursin("jnp.where(", text)
    src = jax_source(jax_empty_axes_nested_branches; have = HAVE, want = :value)
    text = string(src)
    @test occursin(r"\n    (\w+)_at_0 = \(\1\[0\] if \1\.size != 0 else jnp\.zeros\(", text)
    @test occursin(r"\((\w+)_at_0 if \1\.size != 0 else _rk_empty_access\(\1_at_0, ", text)
    f = prepare(jax_empty_axes_nested_branches; have = HAVE, want = :value)
    @test f(Float64[], 1) == 0.0
    @test_throws BoundsError f(Float64[], 2)
    if rk_jax_available()
        for k in 0:1
            r = run_device(src, (Float64[], k))
            @test r.value == 0.0
            @test r.grad == Float64[]
        end
        r = run_device(src, ([3.0], 2))
        @test r.value == 3.0
        @test r.grad == [1.0]
        @test raised_bounds(run_device(src, (Float64[], 2)))
    else
        @test_skip false
    end
end

@testset "a row of a matrix without rows in a loop with a data end" begin
    have = (:u, :X, :k)
    src = jax_source(jax_empty_axes_matrix; have, want = :value)
    @test occursin(r"\.shape\[0\] != 0 else _rk_empty_access\(jnp\.zeros\(\(1, \w+\.shape\[1\],\)",
                   string(src))
    f = prepare(jax_empty_axes_matrix; have, want = :value)
    u, X0, X = [0.5], zeros(0, 3), [1.0 2.0 3.0; 4.0 5.0 6.0]
    @test f(u, X0, 0) == 0.5
    @test_throws BoundsError f(u, X0, 1)
    if rk_jax_available()
        @test run_device(src, (u, X0, 0)).value == 0.5
        @test run_device(src, (u, X, 2)).value == f(u, X, 2)
        @test raised_bounds(run_device(src, (u, X0, 1)))
    else
        @test_skip false
    end
end

# Code that runs wherever the module does keeps its plain accesses: a loop
# over a range whose ends are shapes (skipped while tracing when empty) and
# straight-line code.
@traceable function jax_empty_axes_static(x)
    y = zeros(Float64, length(x))
    for i in 1:length(x)
        y[i] = 2 * x[i]
    end
    y
end
@kernel jax_empty_axes_statics(u::Vector{Float64}) = begin
    y = jax_empty_axes_static(u)
    value = sum(y) + u[1]
    return value
end
@testset "code reached wherever it runs keeps its plain accesses" begin
    text = string(jax_source(jax_empty_axes_statics; have = (:u,), want = :value))
    @test !occursin("_rk_empty_access", text)
    @test !occursin(".size != 0", text)
end

end
