using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# Julia's integer shifts `<<`, `>>` and `>>>` in `jax_source`, with the
# semantics `cpp_source` gives them (`_cpp_shift`): a count at or beyond the
# width shifts every bit out, and a negative count shifts the other way
# (snag jax-integer-shif-20cd901b).
@kernel jax_shift_one(depth::Int64) = begin result = 1 << depth end
@kernel jax_shift_left(x::Int64, n::Int64) = begin result = x << n end
@kernel jax_shift_right(x::Int64, n::Int64) = begin result = x >> n end
@kernel jax_shift_logical(x::Int64, n::Int64) = begin result = x >>> n end
@kernel jax_shift_count_first(n::Int64, x::Int64) = begin result = x >> n end

# Both operands known while tracing: the value sizes an array, as a tree's
# node count does in a sampler.
@traceable function jax_shift_tree(depth)
    leaves = (1 << depth) - 1
    zeros(leaves)
end
@kernel jax_shift_tree_kernel(x::Vector{Float64}) = begin
    r = jax_shift_tree(length(x))
end
@traceable jax_shift_static_counts(n) = zeros((((-1) << 62) >>> (60 + n)) + (4 >> (n - 3)) + (8 << -n))
@kernel jax_shift_static_kernel(x::Vector{Float64}) = begin
    r = jax_shift_static_counts(length(x))
end

# Elementwise, on the device and in host preparation.
jax_shift_each(x, n) = x .<< n
@kernel jax_shift_broadcast(x, n) = begin
    value = jax_shift_each(x, n)
    return value
end

const JAX_SHIFT_TYPES = (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64)
const JAX_SHIFT_COUNT_TYPES = (Int64, Int8, UInt64, UInt32)
jax_shift_values(::Type{T}) where {T<:Signed} =
    T[typemin(T), typemin(T) + 1, -7, -6, -1, 0, 1, 5, 6, typemax(T) - 1, typemax(T)]
jax_shift_values(::Type{T}) where {T<:Unsigned} =
    T[0, 1, 5, 6, typemax(T) >> 1, (typemax(T) >> 1) + 1, typemax(T) - 1, typemax(T)]
jax_shift_counts(::Type{N}) where {N} = unique!(N[n % N for n in Int64[typemin(Int64), -200, -65,
    -64, -63, -33, -32, -31, -17, -16, -15, -9, -8, -7, -1, 0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33,
    62, 63, 64, 65, 200, typemax(Int64)] if (N <: Unsigned ? n >= 0 : true)])

const JAX_SHIFT_HELPERS = raw"""
import importlib.util, sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
def load(path, tag):
    s = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m
device, static, host = (load(p, "m%d" % i) for i, p in enumerate(sys.argv[1:4]))
exec(open(sys.argv[4]).read())
out = []
for kind, x_dtype, n_dtype, xs, ns in CASES:
    X = np.array(xs, dtype=x_dtype)[:, None]
    N = np.array(ns, dtype=n_dtype)[None, :]
    X, N = np.broadcast_arrays(X, N)
    traced = jax.jit(lambda a, b: device._rk_shift(a, b, kind, x_dtype))(X, N)
    eager = host._rk_shift_np(X, N, kind, getattr(np, x_dtype))
    bits = np.iinfo(x_dtype).bits
    signed = np.issubdtype(x_dtype, np.signedinteger)
    exact = [static._rk_shift_int(int(a), int(b), kind, bits, signed)
             for a, b in zip(X.reshape(-1), N.reshape(-1))]
    for name, v in (("traced", traced), ("host", eager)):
        assert np.asarray(v).dtype == np.dtype(x_dtype), (name, kind, x_dtype, np.asarray(v).dtype)
    assert all(type(v) is int for v in exact)
    # `exact` prints as it is: NumPy would read a list mixing values below and
    # above 2^63 as float64 and round the large ones.
    out.append("(" + ", ".join("[" + ", ".join(str(int(v)) for v in vs) + "]"
                               for vs in (np.asarray(traced).reshape(-1),
                                          np.asarray(eager).reshape(-1), exact)) + ")")
print("[" + ",\n".join(out) + "]")
"""

# The module of `spec` (inputs `have`) as Python runs it, and the call of
# its `kernel` on `args` through `prepare_data`, everything data.
function jax_shift_all_data(src, args)
    dir = mktempdir()
    module_path = joinpath(dir, "rk_module.py")
    write(module_path, src)
    args_path = joinpath(dir, "args.py")
    write(args_path, "ARGS = [" * join(map(_rk_py_input, Any[args...]), ", ") * "]\n")
    driver = joinpath(dir, "all_data.py")
    write(driver, raw"""
import importlib.util, sys
import numpy as np
s = importlib.util.spec_from_file_location('rk_module', sys.argv[1])
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
exec(open(sys.argv[2]).read())
v = np.atleast_1d(np.asarray(m.kernel(**m.prepare_data(*ARGS))))
print("[" + ", ".join(str(int(t)) for t in v) + "]")
""")
    Base.eval(Module(), Meta.parse(read(`$RK_JAX_PYTHON $driver $module_path $args_path`, String)))
end

@testset "jax_source: integer shifts follow Julia" begin
    shift_left = jax_source(jax_shift_left; have = (:x, :n), want = :result)
    @test occursin("def _rk_shift(", string(shift_left))
    @test occursin("_rk_shift(x, n, \"<<\", jnp.int64)", string(shift_left))
    @test !occursin("def _rk_shift_int(", string(shift_left))
    tree = jax_source(jax_shift_tree_kernel; have = (:x,), want = :r)
    @test occursin("def _rk_shift_int(", string(tree))
    @test !occursin("def _rk_shift(", string(tree))
    host = jax_source(jax_shift_broadcast; have = (:x, :n), want = :value,
                      types = (x = Vector{Int64}, n = Vector{Int64}), data = (:x, :n))
    @test occursin("def _rk_shift_np(", string(host))

    if !rk_jax_available()
        @test_skip false
    else
        # The helpers over every integer width and every count type: under
        # `jax.jit`, in NumPy (host preparation) and as Python integers
        # (operands known while tracing).
        cases = [(kind, T, N) for kind in (<<, >>, >>>) for T in JAX_SHIFT_TYPES
                 for N in JAX_SHIFT_COUNT_TYPES]
        dir = mktempdir()
        paths = map(enumerate((shift_left, tree, host))) do (i, src)
            path = joinpath(dir, "m$i.py")
            write(path, src)
            path
        end
        cases_path = joinpath(dir, "cases.py")
        write(cases_path, "CASES = [" * join(("(" * repr(string(kind)) * ", " *
            repr(lowercase(string(T))) * ", " * repr(lowercase(string(N))) * ", " *
            _rk_py(Int128.(jax_shift_values(T))) * ", " * _rk_py(Int128.(jax_shift_counts(N))) * ")"
            for (kind, T, N) in cases), ",\n") * "]\n")
        driver = joinpath(dir, "helpers.py")
        write(driver, JAX_SHIFT_HELPERS)
        results = Base.eval(Module(), Meta.parse(read(`$RK_JAX_PYTHON $driver $paths $cases_path`,
                                                      String)))
        @test length(results) == length(cases)
        for ((kind, T, N), (traced, eager, exact)) in zip(cases, results)
            # NumPy flattens the grid row-major: the count varies fastest.
            want = [kind(x, n) for x in jax_shift_values(T) for n in jax_shift_counts(N)]
            @test traced == want
            @test eager == want
            @test exact == want
        end

        # Kernels of scalars: the first argument traced, the other closed over.
        shift_right = jax_source(jax_shift_right; have = (:x, :n), want = :result)
        shift_logical = jax_source(jax_shift_logical; have = (:x, :n), want = :result)
        count_first = jax_source(jax_shift_count_first; have = (:n, :x), want = :result)
        for (x, n) in ((-7, 3), (typemin(Int64), -1), (5, 64), (-6, -65))
            @test rk_jax_evaluate(shift_left, :kernel, (x, n)).value == x << n
            @test rk_jax_evaluate(shift_right, :kernel, (x, n)).value == x >> n
            @test rk_jax_evaluate(shift_logical, :kernel, (x, n)).value == x >>> n
            @test rk_jax_evaluate(count_first, :kernel, (n, x)).value == x >> n
        end
        one = jax_source(jax_shift_one; have = (:depth,), want = :result)
        for n in (-1, 62, 63, 64)
            @test rk_jax_evaluate(one, :kernel, (n,)).value == 1 << n
        end

        # A static shift sizes an array.
        for n in 0:4
            x = collect(1.0:n)
            r = rk_jax_evaluate(tree, :kernel, (x,))
            @test r.value isa Vector{Float64}
            @test r.value == zeros((1 << n) - 1)
        end
        static = jax_source(jax_shift_static_kernel; have = (:x,), want = :r)
        for n in 0:4
            x = collect(1.0:n)
            @test rk_jax_evaluate(static, :kernel, (x,)).value == jax_shift_static_counts(n)
        end

        # Broadcasts, on the device and in host preparation.
        xs = Int64[typemin(Int64), -7, -1, 0, 1, 5, typemax(Int64)]
        ns = Int64[-64, -1, 0, 1, 3, 63, 64]
        for (x, n) in ((xs, ns), (xs, 3), (5, ns), (Int64[], Int64[]))
            types = (x = typeof(x), n = typeof(n))
            device = jax_source(jax_shift_broadcast; have = (:x, :n), want = :value, types)
            got = rk_jax_evaluate(device, :kernel, (x, n)).value
            @test isequal(collect(got), collect(x .<< n))
            prepared = jax_source(jax_shift_broadcast; have = (:x, :n), want = :value, types,
                                  data = (:x, :n))
            @test jax_shift_all_data(prepared, (x, n)) == collect(x .<< n)
        end
    end
end

# The four bit counts of integers, in one array.
@traceable jax_bit_counts(x) = [count_ones(x), count_zeros(x), trailing_ones(x), trailing_zeros(x)]
@kernel jax_bit_count_scalar(x::Int64) = begin
    counts = jax_bit_counts(x)
end
jax_bit_count_columns(x) = hcat(count_ones.(x), count_zeros.(x), trailing_ones.(x), trailing_zeros.(x))
@kernel jax_bit_count_broadcast(x) = begin
    counts = jax_bit_count_columns(x)
    return counts
end
# Known while tracing: the count sizes an array.
@traceable jax_bit_count_sizes(n) =
    zeros(count_ones(n) + trailing_ones(n) + (n > 0 ? trailing_zeros(n) : 0) + (64 - count_zeros(n)))
@kernel jax_bit_count_static(x::Vector{Float64}) = begin
    r = jax_bit_count_sizes(length(x))
end

const JAX_BIT_COUNT_HELPERS = raw"""
import importlib.util, sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
def load(path, tag):
    s = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m
device, static, host = (load(p, "m%d" % i) for i, p in enumerate(sys.argv[1:4]))
exec(open(sys.argv[4]).read())
out = []
for kind, dtype, xs in CASES:
    X = np.array(xs, dtype=dtype)
    traced = jax.jit(lambda a: device._rk_bit_count(a, kind, dtype, "int64"))(X)
    eager = host._rk_bit_count_np(X, kind, dtype, "int64")
    exact = [static._rk_bit_count_int(x, kind, np.iinfo(dtype).bits) for x in xs]
    assert np.asarray(traced).dtype == np.asarray(eager).dtype == np.dtype("int64")
    out.append("[" + ", ".join("[" + ", ".join(str(int(v)) for v in np.asarray(vs)) + "]"
                               for vs in (traced, eager, exact)) + "]")
print("[" + ", ".join(out) + "]")
"""

@testset "jax_source: bit counts of integers follow Julia" begin
    scalar = jax_source(jax_bit_count_scalar; have = (:x,), want = :counts)
    static = jax_source(jax_bit_count_static; have = (:x,), want = :r)
    vectors(T) = (x = Vector{T},)
    host = jax_source(jax_bit_count_broadcast; have = (:x,), want = :counts, types = vectors(Int64), data = (:x,))
    @test occursin("def _rk_bit_count(", string(scalar)) && !occursin("def _rk_bit_count_int(", string(scalar))
    @test occursin("def _rk_bit_count_int(", string(static)) && !occursin("def _rk_bit_count(", string(static))
    @test occursin("def _rk_bit_count_np(", string(host))
    if !rk_jax_available()
        @test_skip false
    else
        # Every integer width: under `jax.jit`, in NumPy and as Python integers.
        cases = [(f, T) for f in (count_ones, count_zeros, trailing_ones, trailing_zeros) for T in JAX_SHIFT_TYPES]
        dir = mktempdir()
        paths = [joinpath(dir, "m$i.py") for i in 1:3]
        foreach(write, paths, (scalar, static, host))
        cases_path, driver = joinpath(dir, "cases.py"), joinpath(dir, "helpers.py")
        write(cases_path, "CASES = [" * join(("(" * repr(string(f)) * ", " * repr(lowercase(string(T))) * ", " *
            _rk_py(Int128.(jax_shift_values(T))) * ")" for (f, T) in cases), ", ") * "]\n")
        write(driver, JAX_BIT_COUNT_HELPERS)
        results = Base.eval(Module(), Meta.parse(read(`$RK_JAX_PYTHON $driver $paths $cases_path`, String)))
        @test length(results) == length(cases)
        for ((f, T), found) in zip(cases, results)
            @test all(==(f.(jax_shift_values(T))), found)
        end

        for x in (typemin(Int64), -7, -1, 0, 1, 7, 8, typemax(Int64))
            @test rk_jax_evaluate(scalar, :kernel, (x,)).value == jax_bit_counts(x)
        end
        for n in 0:4
            @test rk_jax_evaluate(static, :kernel, (zeros(n),)).value == jax_bit_count_sizes(n)
        end
        x = Int32[typemin(Int32), -2, -1, 0, 5, typemax(Int32)]
        device = jax_source(jax_bit_count_broadcast; have = (:x,), want = :counts, types = vectors(Int32))
        # A matrix comes back as its rows.
        @test rk_jax_evaluate(device, :kernel, (x,)).value == collect.(eachrow(jax_bit_count_columns(x)))
    end
end
