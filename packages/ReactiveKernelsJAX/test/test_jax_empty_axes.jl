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
    # Whether the error is the expected check's `BoundsError`.
    print("(bounds = %s,)" % ("true" if sys.argv[4] in str(e) else "false"))
"""
function run_device(src, args; joint = true, message = EMPTY_AXIS)
    dir = mktempdir()
    write(joinpath(dir, "rk_module.py"), src)
    write(joinpath(dir, "args.py"), "ARGS = [" * join(map(_rk_py_input, args), ", ") * "]\n")
    write(joinpath(dir, "driver.py"), DRIVER)
    files = (joinpath(dir, "driver.py"), joinpath(dir, "rk_module.py"), joinpath(dir, "args.py"))
    out = read(`$RK_JAX_PYTHON $files $(joint ? "joint" : "value") $message`, String)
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

# A caller's own `jax.lax.cond` may skip a whole module function, and JAX
# traces the arm it skips (snag use-an-exported-278bc873: ReactiveKernelMethods
# composes the kernels of a method so). An access that runs wherever its
# function does is then traced for an empty axis too. The index check beside it
# covers that axis, so it raises where the function runs.
@kernel jax_empty_axes_last(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = x[length(y)]
    return result
end
@kernel jax_empty_axes_sum(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = x[1] * x[end] + sum(y)
    return result
end
@traceable function jax_empty_axes_store(x, y)
    w = zeros(Float64, length(x))
    w[1] = 2.0
    sum(w .* x) + sum(y)
end
@kernel jax_empty_axes_stores(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = jax_empty_axes_store(x, y)
    return result
end
@kernel jax_empty_axes_ends(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = first(x) * last(x) + sum(y)
    return result
end
@kernel jax_empty_axes_entry(x::Matrix{Float64}, y::Vector{Float64}) = begin
    result = x[1, length(y)]
    return result
end
@kernel jax_empty_axes_row(x::Matrix{Float64}, y::Vector{Float64}) = begin
    result = sum(x[1, :]) + sum(y)
    return result
end
@kernel jax_empty_axes_column(x::Matrix{Float64}, y::Vector{Float64}) = begin
    result = sum(x[:, 1]) + sum(y)
    return result
end
# A computed row per entry of `x`, and a read that every cell of a plate shares.
@kernel jax_empty_axes_computed(x::Vector{Float64}, y::Vector{Float64}) = begin
    rows = map(v -> v .* y, x)
    result = sum(rows[1]) + sum(last(rows))
    return result
end
@kernel jax_empty_axes_cells(x::Vector{Float64}, y::Vector{Float64}) = begin
    cells = plate(y) do v
        v * x[1]
    end
    result = sum(cells)
    return result
end

# `module.kernel` as an arm of the caller's `jax.lax.cond`, for each pair of
# arrays and each choice, with one compiled function per shape.
const CALLER_DRIVER = raw"""
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("rk_module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import jax
exec(open(sys.argv[2]).read())
def choose(x, y, use):
    return jax.lax.cond(use, lambda: module.kernel(x, y), lambda: -1.0)
def floats(x):
    return "Float64[" + ", ".join(repr(float(v)) for v in np.asarray(x).reshape(-1)) + "]"
f = jax.jit(jax.value_and_grad(choose))
out = []
for x, y in ARGS:
    for use in (False, True):
        try:
            value, grad = jax.block_until_ready(f(x, y, use))
            jax.effects_barrier()
            out.append("(value = %r, grad = %s)" % (float(value), floats(grad)))
        except Exception as e:
            out.append("(bounds = %s,)" % ("true" if "BoundsError" in str(e) else "false"))
print("[" + ", ".join(out) + "]")
"""
function run_caller(src, pairs)
    dir = mktempdir()
    write(joinpath(dir, "rk_module.py"), src)
    write(joinpath(dir, "args.py"), "ARGS = [" * join(map(_rk_py_input, pairs), ", ") * "]\n")
    write(joinpath(dir, "driver.py"), CALLER_DRIVER)
    files = (joinpath(dir, "driver.py"), joinpath(dir, "rk_module.py"), joinpath(dir, "args.py"))
    Base.eval(Module(), Meta.parse(read(`$RK_JAX_PYTHON $files`, String)))
end

@testset "a function that its caller's jax.lax.cond skips" begin
    y, X = [0.5, 0.25], [1.0 2.0; 3.0 4.0]
    vectors = ((Float64[], y), ([3.0, 5.0], y))
    cases = (
        # The reported kernel, also with a nonempty vector that is too short.
        (jax_empty_axes_last, (vectors..., ([3.0], y))),
        (jax_empty_axes_sum, vectors),
        (jax_empty_axes_stores, vectors),
        (jax_empty_axes_ends, vectors),
        (jax_empty_axes_computed, vectors),
        (jax_empty_axes_cells, vectors),
        (jax_empty_axes_entry, ((zeros(0, 2), y), (zeros(2, 0), y), (X, y))),
        (jax_empty_axes_row, ((zeros(0, 2), y), (X, y))),
        (jax_empty_axes_column, ((zeros(2, 0), y), (X, y))),
    )
    for (spec, pairs) in cases
        have = (:x, :y)
        src = jax_source(spec; have, want = :result)
        # The index check beside the access reports the empty axis. `first` and
        # `last` have none, nor has a computed row, and bring their own.
        @test occursin("_rk_empty_access", string(src)) ==
            (spec === jax_empty_axes_ends || spec === jax_empty_axes_computed)
        f = prepare(spec; have, want = :result)
        rk_jax_available() || (@test_skip false; continue)
        results = run_caller(src, pairs)
        for (k, (x, y)) in enumerate(pairs)
            skipped, taken = results[2k-1], results[2k]
            @test skipped.value == -1.0
            @test skipped.grad == zeros(length(x))
            expected = try f(x, y) catch e; e end
            if expected isa BoundsError
                @test raised_bounds(taken)
            else
                @test taken.value == expected
                # Python flattens a matrix by rows.
                @test taken.grad ≈ vec(permutedims(reshape(
                    [(f(x .+ h, y) - f(x .- h, y)) / 2e-6 for h in
                     (1e-6 .* (LinearIndices(x) .== i) for i in eachindex(x))], size(x, 1), :))) atol = 1e-6
            end
        end
    end
end

# A loop over a shape takes no step where the array is empty, and the module
# around it is an ordinary caller of the read beside it.
@traceable function jax_empty_axes_static(x)
    y = zeros(Float64, length(x))
    for i in 1:length(x)
        y[i] = 2 * x[i]
    end
    y
end
@kernel jax_empty_axes_statics(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = jax_empty_axes_static(x)
    result = sum(z) + y[1]
    return result
end
# `first` and `last` in an arm of the kernel's own.
@kernel jax_empty_axes_arm_ends(u::Vector{Float64}, k::Int) = begin
    value = k > 0 ? first(u) + 2 * last(u) : 0.0
    return value
end
@testset "loops over a shape, and first and last in an arm" begin
    src = jax_source(jax_empty_axes_statics; have = (:x, :y), want = :result)
    @test !occursin("_rk_empty_access", string(src))
    arm = jax_source(jax_empty_axes_arm_ends; have = HAVE, want = :value)
    f = prepare(jax_empty_axes_arm_ends; have = HAVE, want = :value)
    @test f(Float64[], 0) == 0.0
    @test_throws BoundsError f(Float64[], 1)
    if rk_jax_available()
        skipped, taken = run_caller(src, ((Float64[], [0.5]),))
        @test skipped == (value = -1.0, grad = Float64[])
        @test taken == (value = 0.5, grad = Float64[])
        @test run_device(arm, (Float64[], 0)) == (value = 0.0, grad = Float64[])
        @test run_device(arm, ([3.0, 5.0], 1)) == (value = 13.0, grad = [1.0, 2.0])
        @test raised_bounds(run_device(arm, (Float64[], 1)))
    else
        @test_skip false
    end
end

# A gather with an index array, and the largest and smallest entry and their
# positions: JAX cannot trace those of an array without entries either. The
# index check reports such a gather where it runs, and an index array without
# entries reads nothing. Each output alone, for a caller's `jax.lax.cond`, and
# behind a choice of the kernel's own.
@kernel jax_empty_reductions(x::Vector{Float64}, ids::Vector{Int}) = begin
    gathered = sum(x[ids])
    squares = sum(x[ids] .* x[ids])
    top = maximum(x)
    bottom = minimum(x)
    spread = maximum(2 .* x .- 1.0) - minimum(abs, x)
    top_gathered = maximum(x[ids])
    at_top = 1.0 * argmax(x)
    at_bottom = 1.0 * argmin(x)
    found = x[argmax(x)] + findmin(x)[1] + findmax(x)[2]
    size_top = maximum(abs, x)
    return (; gathered, squares, top, bottom, spread, top_gathered, at_top, at_bottom, found, size_top)
end
@kernel jax_empty_choices(x::Vector{Float64}, ids::Vector{Int}, use::Bool) = begin
    gathered = use ? sum(x[ids]) : -1.0
    squares = use ? sum(x[ids] .* x[ids]) : -1.0
    top = use ? maximum(x) : -1.0
    bottom = use ? minimum(x) : -1.0
    spread = use ? maximum(2 .* x .- 1.0) - minimum(abs, x) : -1.0
    top_gathered = use ? maximum(x[ids]) : -1.0
    at_top = use ? 1.0 * argmax(x) : -1.0
    at_bottom = use ? 1.0 * argmin(x) : -1.0
    found = use ? x[argmax(x)] + findmin(x)[1] + findmax(x)[2] : -1.0
    size_top = use ? maximum(abs, x) : -1.0
    return (; gathered, squares, top, bottom, spread, top_gathered, at_top, at_bottom, found, size_top)
end
# Gathers from each axis of a matrix.
@kernel jax_empty_matrix_gathers(x::Matrix{Float64}, ids::Vector{Int}) = begin
    column = sum(x[ids, 1])
    rows = sum(x[ids, :])
    columns = sum(x[:, ids])
    pairs = sum(x[ids, ids])
    top = maximum(x)
    return (; column, rows, columns, pairs, top)
end
# Every function of a module with each pair of arrays, skipped and taken:
# `module.f` in an arm of the caller's `jax.lax.cond`, or with the choice as its
# last argument. A failure is the name of its error.
const REDUCTION_DRIVER = raw"""
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("rk_module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import jax, jax.numpy as jnp
exec(open(sys.argv[2]).read())
own = sys.argv[3] == "own"
def floats(x):
    return "Float64[" + ", ".join(repr(float(v)) for v in np.asarray(x).reshape(-1)) + "]"
def failure(e):
    text = str(e)
    return "BoundsError" if "BoundsError" in text else "empty" if "empty" in text else "other"
for name in sys.argv[4:]:
    f = getattr(module, name)
    choose = f if own else lambda x, ids, use, f=f: jax.lax.cond(use, lambda: f(x, ids), lambda: -1.0)
    compiled = jax.jit(jax.value_and_grad(choose))
    for x, ids in ARGS:
        ids = jnp.asarray(ids, dtype=jnp.int64)
        for use in (False, True):
            try:
                value, grad = jax.block_until_ready(compiled(x, ids, use))
                eager = float(choose(jnp.asarray(x), ids, use))
                jax.effects_barrier()
                print("(value = %r, eager = %r, grad = %s)" % (float(value), eager, floats(grad)))
            except Exception as e:
                print('(failure = "%s",)' % failure(e))
        # How often the program that JAX traces for entries negates a condition.
        if x.size:
            print("(negations = %d,)" % str(jax.make_jaxpr(choose)(x, ids, True)).count(" not "))
"""
function run_reductions(src, names, pairs, form)
    dir = mktempdir()
    write(joinpath(dir, "rk_module.py"), src)
    write(joinpath(dir, "args.py"), "ARGS = [" * join(map(_rk_py_input, pairs), ", ") * "]\n")
    write(joinpath(dir, "driver.py"), REDUCTION_DRIVER)
    files = (joinpath(dir, "driver.py"), joinpath(dir, "rk_module.py"), joinpath(dir, "args.py"))
    lines = readlines(`$RK_JAX_PYTHON $files $form $(collect(String.(names)))`)
    Iterators.Stateful(Base.eval(Module(), Meta.parse("Any[" * join(lines, ", ") * "]")))
end

@testset "gathers and extrema of arrays without entries: $form" for (form, spec, pairs) in (
        # Ties, negative numbers and a repeated index, no indices, and an index past the end.
        (:caller, jax_empty_reductions, ((Float64[], [2, 1]), (Float64[], Int[]),
            ([-3.0, 2.5, 2.5, -7.0], [3, 1, 3]), ([-3.0, 2.5], Int[]), ([-3.0, 2.5], [3]))),
        (:own, jax_empty_choices, ((Float64[], [2, 1]), (Float64[], Int[]),
            ([-3.0, 2.5, 2.5, -7.0], [3, 1, 3]), ([-3.0, 2.5], Int[]), ([-3.0, 2.5], [3]))),
        (:caller, jax_empty_matrix_gathers, ((zeros(0, 2), [2, 1]), (zeros(2, 0), [2, 1]), (zeros(0, 2), Int[]),
            ([-3.0 2.0; 2.0 -7.0], [2, 1, 2]))))
    names = spec === jax_empty_matrix_gathers ? (:column, :rows, :columns, :pairs, :top) :
        (:gathered, :squares, :top, :bottom, :spread, :top_gathered, :at_top, :at_bottom, :found, :size_top)
    have = form === :own ? (:x, :ids, :use) : (:x, :ids)
    src = jax_source(spec; have, functions = NamedTuple{names}(names))
    rk_jax_available() || (@test_skip false; continue)
    results = run_reductions(src, names, pairs, form)
    for name in names
        native = prepare(spec; have, want = name)
        f = form === :own ? (x, ids) -> native(x, ids, true) : native
        for (x, ids) in pairs
            @testset "$name of $(size(x)) at $ids" begin
                skipped, taken = popfirst!(results), popfirst!(results)
                @test skipped == (value = -1.0, eager = -1.0, grad = zeros(length(x)))
                expected = try f(x, ids) catch e; e end
                if expected isa Exception
                    @test taken == (failure = expected isa BoundsError ? "BoundsError" : "empty",)
                else
                    @test taken.value ≈ expected && taken.eager ≈ expected
                    # JAX shares the slope of a tie, so compare where there is none.
                    if name in (:gathered, :squares, :top_gathered, :column, :rows, :columns, :pairs)
                        grad = reshape(taken.grad, reverse(size(x)))
                        fd = map(eachindex(x)) do i
                            h = 1e-6 .* (LinearIndices(x) .== i)
                            (f(x .+ h, ids) - f(x .- h, ids)) / 2e-6
                        end
                        @test (ndims(x) == 1 ? grad : vec(permutedims(grad))) ≈ fd atol = 1e-6
                    end
                end
                # An index check reads whether the arm runs. A reduction of
                # entries reads nothing for the arrays without any.
                negations = isempty(x) ? 0 : popfirst!(results).negations
                name in (:top, :bottom, :spread, :size_top, :at_top, :at_bottom) && @test negations == 0
            end
        end
    end
end

# A module's check runs its functions through `checkify` with `:nan` and
# `:checkify`, so there an extremum brings none of its own: it reports with the
# check of any function, and stops JAX's trace in a module that has none.
@kernel jax_empty_modes(x::Vector{Float64}, y::Vector{Float64}, ids::Vector{Int}, i::Int) = begin
    top = maximum(x)
    place = 1.0 * argmax(x)
    entry = y[i]
    gathered = sum(x[ids])
end
@kernel jax_empty_below(x::Vector{Float64}, y::Vector{Float64}) = begin
    below = maximum(x) < sum(y)
end
@testset "an extremum brings no check to a module of :$mode" for mode in (:raise, :debug_check, :nan, :checkify)
    source(functions) = jax_source(jax_empty_modes; have = (:x, :y, :ids, :i), functions, runtime_checks = mode,
                                   (mode === :nan ? (; rejecting = keys(functions)) : (;))...)
    fork(src) = any(r -> occursin("git+", r), jax_requirements(src))
    band = mode in (:nan, :checkify)
    for functions in ((; kernel = :top), (; kernel = :place), (; kernel = :top, other = :place))
        src = source(functions)
        @test jax_has_checks(src) == !band && !fork(src)
        @test occursin("_rk_empty_reduction(", src.text) && occursin("import checkify", src.text) == (mode === :debug_check)
    end
    # The check of another function, before or after it, and that of a gather.
    for functions in ((; kernel = :top, other = :entry), (; other = :entry, kernel = :top), (; kernel = :gathered))
        src = source(functions)
        @test jax_has_checks(src) && fork(src) == band
        @test occursin("    _rk_check(valid, message)\n", src.text) == (:top in values(functions))
    end
    if mode in (:raise, :nan) && rk_jax_available()
        y, ids = [2.0, 5.0], [1, 1]
        alone, beside = source((; kernel = :top)), source((; kernel = :top, other = :entry))
        for src in (alone, beside)
            @test rk_jax_evaluate(src, :kernel, ([-3.0, -1.0, -1.0], y, ids, 1)).value == -1.0
        end
        @test_throws "reducing over an empty collection" rk_jax_evaluate(alone, :kernel, (Float64[], y, ids, 1))
        if mode === :nan
            @test isnan(rk_jax_evaluate(beside, :kernel, (Float64[], y, ids, 1)).value)
        else
            @test_throws "reducing over an empty collection" rk_jax_evaluate(beside, :kernel, (Float64[], y, ids, 1))
        end
    end
end
# A method selects between truth values where neither arm can fail. A kernel
# with an extremum can where the array has no entries, also one it computes, as
# `x[2:end]` of one entry: then the method branches, in nested arms too.
@kernel jax_empty_above(x::Vector{Float64}, y::Vector{Float64}) = begin
    above = maximum(x[2:end]) > sum(y)
end
const METHOD_DRIVER = raw"""
import importlib.util, sys
from pathlib import Path
import jax, jax.numpy as jnp
from jax.experimental import checkify
wrapped = sys.argv[1] == "debug_check"
def outcome(g, *args):
    try:
        value = jax.block_until_ready(g(*args))
        jax.effects_barrier()
        if wrapped:
            value[0].throw()
            value = value[1]
        return str(bool(value)).lower()
    except Exception as e:
        return ":empty" if "reducing over an empty collection" in str(e) else ":other"
# The first module with every array, those of other names with two of them.
for k, path in enumerate(sys.argv[2:]):
    spec = importlib.util.spec_from_file_location("rk_module_%d" % k, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    f = getattr(module, Path(path).stem)
    f = checkify.checkify(f) if wrapped else f
    y = jnp.array([0.5, 1.0])  # float64 once a module is loaded
    for x in ([], [3.0, -1.0]) if k else ([], [3.0], [3.0, -1.0], [-4.0, 7.0, 7.0]):
        x = jnp.asarray(x, dtype=jnp.float64)
        for first, second in ((False, False), (False, True), (True, False), (True, True)):
            print("(%s, %s)" % (outcome(f, x, y, first, second), outcome(jax.jit(f), x, y, first, second)))
"""
@testset "a method with a kernel that takes an extremum, :$mode" for mode in (:raise, :debug_check)
    P = ReactiveKernels.Procedures
    small, above = KernelCallee(jax_empty_below), KernelCallee(jax_empty_above)
    method(name) = P.Procedure(name; inputs = [:x => Vector{Float64}, :y => Vector{Float64}, :first => Bool, :second => Bool],
        outputs = :go, body = [P.If(:first, [P.Call(:go, small, (:x, :y)),
            P.If(:second, [P.Call(:go, above, (:x, :y))], [P.Assign(:go, :go)])], [P.Literal(:go, false)])])
    src = jax_source(method(:goes_on); runtime_checks = mode)
    @test jax_has_checks(src)
    @test count(" = _selected(", src.text) == 2 && count("_by_arms(_kernel_", src.text) == 2
    # A kernel's own branch, and a method that selects nothing, need no copies.
    plain = jax_source(P.Procedure(:plain; inputs = [:x => Vector{Float64}, :y => Vector{Float64}], outputs = :go,
        body = [P.Call(:go, small, (:x, :y))]); runtime_checks = mode)
    @test jax_has_checks(plain) && !occursin("_selected(", plain.text) && !occursin("_by_arms(", plain.text)
    # A method may have the name of one of its module's helpers, which then
    # gets another.
    helpers = (:_selected, :_BOTH_ARMS, :_NoEntries, :_by_arms)
    named = [jax_source(method(name); runtime_checks = mode) for name in helpers]
    for (name, s) in zip(helpers, named)
        @test only(s.functions).name == String(name) && count("\ndef $name(", s.text) == 1
        @test occursin("$(name)_2", s.text) && !occursin("$(name)_2", src.text)
    end
    rk_jax_available() || (@test_skip false; continue)
    dir = mktempdir()
    files = [joinpath(dir, "$name.py") for name in (:goes_on, helpers...)]
    foreach((file, s) -> write(file, s.text), files, [src; named])
    write(joinpath(dir, "driver.py"), METHOD_DRIVER)
    lines = readlines(`$RK_JAX_PYTHON $(joinpath(dir, "driver.py")) $mode $files`)
    outcomes = Iterators.Stateful(Base.eval(Module(), Meta.parse("Any[" * join(lines, ", ") * "]")))
    y = [0.5, 1.0]
    arrays = (Float64[], [3.0], [3.0, -1.0], [-4.0, 7.0, 7.0])
    for tried in (arrays, ntuple(_ -> arrays[[1, 3]], length(helpers))...), x in tried, first in (false, true), second in (false, true)
        expected = !first ? false : isempty(x) || second && length(x) == 1 ? :empty :
            second ? maximum(x[2:end]) > sum(y) : maximum(x) < sum(y)
        @test popfirst!(outcomes) === (expected, expected)
    end
end

# Where a function reports its checks together, a reduction without entries
# takes its place among them. Alone it changes no other module.
@kernel jax_empty_reduction_order(x::Vector{Float64}, y::Vector{Float64}, i::Int, j::Int) = begin
    a = y[i]
    top = maximum(x)
    b = y[j]
    value = a * top + b
    return value
end
@testset "the first failure beside a reduction without entries" begin
    have = (:x, :y, :i, :j)
    src = jax_source(jax_empty_reduction_order; have, want = :value)
    @test occursin("(False) if not (x.size != 0) else None", string(src))
    alone = jax_source(jax_empty_reductions; have = (:x, :ids), want = :top)
    @test occursin("jnp.max(x) if x.size != 0 else _rk_empty_reduction(", string(alone))
    if rk_jax_available()
        y = [2.0, 5.0]
        @test rk_jax_evaluate(src, :kernel, ([-1.0, 3.0], y, 1, 2)).value == 11.0
        @test_throws "reducing over an empty collection" rk_jax_evaluate(src, :kernel, (Float64[], y, 1, 2))
        @test_throws "BoundsError" rk_jax_evaluate(src, :kernel, (Float64[], y, 3, 2))
        @test_throws "reducing over an empty collection" rk_jax_evaluate(src, :kernel, (Float64[], y, 1, 3))
    else
        @test_skip false
    end
end

# Rows of a ragged table that are all empty (snag emit-the-jax-mod-ccef7164,
# an EpiNow2 model where no record has breakpoints). A table the program
# computes is then stored without columns, so each cell's row has no entries
# and a scalar index into it raised `IndexError` in an arm no cell takes. The
# module's own checks against each row's length report an index that runs.
@kernel jax_empty_rows_pick(a::Float64, R::Vector{Vector{Float64}}, ids::Vector{Int}) = begin
    cells = plate(R, ids) do r, id
        s = id > 0 ? a * r[id] : a
        s
    end
    total = sum(cells)
    return total
end
# The read of a literal position is taken before the branch.
@kernel jax_empty_rows_first(a::Float64, R::Vector{Vector{Float64}}, ids::Vector{Int}) = begin
    cells = plate(R, ids) do r, id
        s = id > 0 ? a * r[1] : a
        s
    end
    total = sum(cells)
    return total
end
# A loop whose number of steps is data.
@kernel jax_empty_rows_loop(a::Float64, R::Vector{Vector{Float64}}, ids::Vector{Int}) = begin
    cells = plate(R, ids) do r, id
        s = begin
            t = a
            for i in 1:id
                t += a * r[i]
            end
            t
        end
        s
    end
    total = sum(cells)
    return total
end
# An entry and a column of a matrix per cell.
@kernel jax_empty_rows_entry(a::Float64, X::Vector{Matrix{Float64}}, ids::Vector{Int}) = begin
    cells = plate(X, ids) do x, id
        s = id > 0 ? a * x[id, 2] : a
        s
    end
    total = sum(cells)
    return total
end
@kernel jax_empty_rows_column(a::Float64, X::Vector{Matrix{Float64}}, ids::Vector{Int}) = begin
    cells = plate(X, ids) do x, id
        s = id > 0 ? a * sum(x[:, id]) : a
        s
    end
    total = sum(cells)
    return total
end

# A ragged input as the table the program would compute: as wide as its
# longest row, so without columns where every row is empty (`pad_ragged`
# stores at least one column).
function stored_rows(rows::Vector{<:VecOrMat{Float64}})
    lengths = size.(rows, 1)
    width, tail = maximum(lengths; init = 0), Base.tail(size(first(rows)))
    table = zeros(length(rows), width, tail...)
    for (k, row) in enumerate(rows), i in 1:(lengths[k] == 0 ? 0 : width)
        selectdim(selectdim(table, 1, k), 1, i) .= selectdim(row, 1, min(i, lengths[k]))
    end
    table, lengths
end
const ROW_HAVE = (:a, :R, :ids)
const CELL_HAVE = (:a, :X, :ids)
const OUTSIDE_AXIS = "BoundsError: index outside array axis"

# Here the cells select whole rows from a shared table. A computed table
# with fixed-width rows stores just the values. A ragged input also stores
# the row lengths, which a read of `length(table[id])` can use on its own.
@kernel jax_empty_table_dense(a::Float64, x::Vector{Float64}, ids::Vector{Int}) = begin
    rows = plate(x) do t
        r = [a * t, 2a * t]
        r
    end
    cells = plate(ids, Ref(rows)) do id, table
        s = id > 0 ? sum(table[id]) : a
        s
    end
    total = sum(cells)
    return total
end
@kernel jax_empty_table_ragged(a::Float64, R::Vector{Vector{Float64}}, ids::Vector{Int}) = begin
    cells = plate(ids, Ref(R)) do id, table
        s = id > 0 ? a * sum(table[id]) : a
        s
    end
    total = sum(cells)
    return total
end
@kernel jax_empty_table_length(a::Float64, R::Vector{Vector{Float64}}, ids::Vector{Int}) = begin
    cells = plate(ids, Ref(R)) do id, table
        s = id > 0 ? a * length(table[id]) : a
        s
    end
    total = sum(cells)
    return total
end

@testset "guarded whole rows of a table without rows" begin
    empty_rows = Vector{Float64}[]
    ragged = [[2.0, 5.0], [3.0]]
    for spec in (jax_empty_table_dense, jax_empty_table_ragged, jax_empty_table_length)
        dense = spec === jax_empty_table_dense
        have = dense ? (:a, :x, :ids) : ROW_HAVE
        f = prepare(spec; have, want = :total)
        src = jax_source(spec; have, want = :total)
        @test occursin(r"if table(_n)?\.shape\[0\] != 0 else", string(src))
        empty = dense ? Float64[] : empty_rows
        @test f(1.5, empty, [0, 0]) == 3.0
        @test_throws BoundsError f(1.5, empty, [0, 1])
        rk_jax_available() || (@test_skip false; continue)
        inputs = dense ? (empty,) : rk_jax_pad(empty)
        @test raised_bounds(run_device(src, (1.5, inputs..., [0, 1])))
        # A table with rows but no columns still allows the row read.
        cases = dense ? ((empty, [0, 0]), ([2.0, 3.0], [2, 0, 1])) :
            ((empty, [0, 0]), (ragged, [2, 0, 1]), ([Float64[], Float64[]], [1, 2]))
        for (rows, ids) in cases
            data = dense ? (rows,) : isempty(rows) ? inputs : stored_rows(rows)
            r = run_device(src, (1.5, data..., ids))
            @test r.value ≈ f(1.5, rows, ids)
            # Each selected row and each fallback is linear in a.
            @test only(r.grad) ≈ f(1.0, rows, ids)
        end
    end
end

@testset "guarded entries of rows that are all empty" begin
    none, some = [Float64[], Float64[]], [[2.0, 5.0], Float64[], [3.0]]
    picks = ((none, [0, 0]), (some, [0, 0, 0]), (some, [1, 0, 1]), (some, [2, 0, 1]))
    # JAX does not reverse a loop whose end is traced.
    steps = (picks..., ([[2.0, 5.0], [4.0, 1.0]], [2, 2]))
    for (spec, joint, cases) in ((jax_empty_rows_pick, true, picks),
                                 (jax_empty_rows_first, true, picks),
                                 (jax_empty_rows_loop, false, steps))
        src = jax_source(spec; have = ROW_HAVE, want = :total)
        # The read alone has the conditional; its checks are the row's own.
        @test occursin(" if r.size != 0 else jnp.zeros((), dtype=r.dtype))", string(src))
        @test !occursin("_rk_empty_access", string(src))
        f = prepare(spec; have = ROW_HAVE, want = :total)
        rk_jax_available() || (@test_skip false; continue)
        call(rows, ids) =
            run_device(src, (1.5, stored_rows(rows)..., ids); joint, message = OUTSIDE_AXIS)
        for (rows, ids) in cases
            r = call(rows, ids)
            @test r.value ≈ f(1.5, rows, ids)
            # Every cell is linear in `a`.
            joint && @test only(r.grad) ≈ f(1.0, rows, ids)
        end
        # An index Julia refuses raises, whether the table has columns or not.
        for (rows, ids) in ((none, [0, 1]), (some, [1, 1, 1]))
            @test_throws BoundsError f(1.5, rows, ids)
            @test raised_bounds(call(rows, ids))
        end
    end
end

@testset "guarded entries and columns of matrices that are all empty" begin
    A, B = [1.0 2.0; 3.0 4.0], [5.0 6.0]
    for (spec, none, axis) in ((jax_empty_rows_entry, zeros(0, 2), "size"),
                               (jax_empty_rows_column, zeros(2, 0), "shape[1]"))
        src = jax_source(spec; have = CELL_HAVE, want = :total)
        @test occursin(" if x.$axis != 0 else jnp.zeros(", string(src))
        f = prepare(spec; have = CELL_HAVE, want = :total)
        rk_jax_available() || (@test_skip false; continue)
        call(cells, ids) = run_device(src, (1.5, stored_rows(cells)..., ids); message = OUTSIDE_AXIS)
        for (cells, ids) in (([none, none], [0, 0]), ([A, B], [0, 0]), ([A, B], [2, 1]))
            r = call(cells, ids)
            @test r.value ≈ f(1.5, cells, ids)
            @test only(r.grad) ≈ f(1.0, cells, ids)
        end
        @test_throws BoundsError f(1.5, [none, none], [0, 1])
        @test raised_bounds(call([none, none], [0, 1]))
    end
end

# The reported shape: one plate computes the rows, another reads them.
@kernel jax_empty_rows_computed(u::Vector{Float64}, counts::Vector{Int}, ids::Vector{Int}) = begin
    rows = plate(counts) do n
        zs = [2 * u[j] for j in 1:n]
        zs
    end
    cells = plate(rows, ids) do r, id
        s = id > 0 ? r[id] : u[1]
        s
    end
    total = sum(cells)
    return total
end
@testset "guarded entries of computed rows that are all empty" begin
    have = (:u, :counts, :ids)
    src = jax_source(jax_empty_rows_computed; have, want = :total, data = (:counts, :ids))
    f = prepare(jax_empty_rows_computed; have, want = :total)
    u = [0.5, 1.5, 2.5]
    if rk_jax_available()
        for (counts, ids) in (([0, 0], [0, 0]), ([0, 3], [0, 2]), ([1, 2], [1, 0]))
            r = rk_jax_evaluate(src, "kernel", (u, counts, ids); grad = :joint, prepare = true)
            @test r.value ≈ f(u, counts, ids)
            @test r.grad ≈ fd_gradient(f, u, counts, ids) atol = 1e-6
        end
    else
        @test_skip false
    end
end

end
