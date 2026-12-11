module JuliaSyntaxExports
using ReactiveKernels, Test
include("jax_python.jl")

# Julia-syntax sweep (0qvzfus). Compare the public return value, including
# its axes, and check errors where Julia would raise them.
@kernel rows(x::Vector{Float64}, A::Matrix{Float64}) = begin
    row = x'
    other = transpose(x)
    product = x' * A
    matrix = A'
    return row, other, product, matrix
end
@kernel selection(x::Vector{Float64}, mask::Vector{Bool}, lo::Int, hi::Int) = begin
    selected = x[mask]
    window = x[lo:hi]
    row = window'
    return selected, window, row
end
@kernel read_at(x::Vector{Float64}, i::Int) = begin
    value = x[i]
    return value
end
@kernel fixed(x::Vector{Float64}) = begin
    before = x[0]
    after = x[4]
    outside = x[1:4]
    empty = x[1:-1]
    return before, after, outside, empty
end
@kernel gathered(x::Vector{Float64}, indices::Vector{Int}) = begin
    values = x[indices]
    return values
end
@kernel guarded(x::Vector{Float64}, i::Int) = begin
    value = i > 0 ? log(x[i]) : sum(x)
    return value
end
@kernel powers(n::Int, k::Int) = begin
    power = n ^ k
    literal = n ^ -2
    return power, literal
end
@kernel integer_powers(n::Vector{Int}, k::Int) = begin
    y = n .^ (-k)
    return y
end
@kernel logs(x::Vector{Float64}) = begin
    y = log.(x)
    return y
end

@testset "exported adjoints, data-dependent lengths and Julia errors" begin
    have = (:x, :A)
    want = (:row, :other, :product, :matrix)
    x = [0.5, 1.5, 2.5]
    A = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    expected = (x', transpose(x), x' * A, A')
    @test prepare(rows; have, want)(x, A) == expected
    if ReactiveKernels._js_default_node() === nothing
        @test_skip "no node on the PATH"
    else
        js = ReactiveKernels.js_source(rows; have, want)
        args = (x, [collect(r) for r in eachrow(A)])
        for vectors in (:array, :float64array)
            result = only(ReactiveKernels.js_run(js, :kernel, [args]; vectors))
            @test result.error === nothing
            @test !result.inputs_mutated
            @test result.value == expected
        end
        empty_row = ReactiveKernels.js_source(rows; have = (:x,), want = :row)
        @test only(ReactiveKernels.js_run(empty_row, :kernel, [(Float64[],)])).value == Float64[]'
    end

    @test_throws BoundsError read_at(x, 0)
    @test_throws BoundsError read_at(x, 4)
    @test_throws BoundsError gathered(x, [1, 0])
    @test_throws BoundsError selection(x, [true, false], 2, 3)
    @test_throws BoundsError x[1:4]
    @test isempty(x[1:-1])
    @test_throws DomainError powers(3, -2)
    @test_throws DomainError integer_powers([1, 3], 2)
    @test_throws DomainError logs([-1.0])
    @test guarded([-2.0], 0) == -2
    @test guarded(Float64[], 0) == 0
    @test_throws DomainError guarded([-2.0], 1)
    row_source = jax_source(rows; have, want)
    slices = jax_source(selection; have = (:x, :mask, :lo, :hi),
        functions = (plain = (:selected, :window, :row), named = (picked = :selected,)))
    index = jax_source(read_at; have = (:x, :i), want = :value)
    source = jax_source(fixed; have = (:x,),
        functions = (before = :before, after = :after, outside = :outside, empty = :empty))
    gather = jax_source(gathered; have = (:x, :indices), want = :values)
    branch = jax_source(guarded; have = (:x, :i), want = :value)
    power = jax_source(powers; have = (:n, :k), want = (:power, :literal))
    dotted = jax_source(integer_powers; have = (:n, :k), want = :y)
    logged = jax_source(logs; have = (:x,), want = :y)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            for (name, src) in pairs((; row_source, slices, index, source, gather, branch, power, dotted, logged))
                write(joinpath(dir, string(name, ".py")), src)
            end
            # One interpreter covers eager and traced calls, including a
            # traced index and an empty array in an untaken branch.
            program = """
            import jax, jax.numpy as jnp, numpy as np
            import row_source, slices, index, source, gather, branch, power, dotted, logged

            def fails(kind, f, *args):
                try:
                    jax.block_until_ready(f(*args))
                    jax.effects_barrier()
                except Exception as exc:
                    assert kind in str(exc), str(exc)
                    return
                raise AssertionError("expected " + kind)

            x, A = $(_rk_py_input(x)), $(_rk_py_input(A))
            for got, ref in zip(jax.jit(row_source.kernel)(x, A), $(_rk_py_input(expected)), strict=True):
                np.testing.assert_array_equal(got, ref)
            assert row_source.kernel(x[:0], A[:0])[0].shape == (1, 0)
            mask = np.array([True, False, True])
            picked, window, row = slices.plain(x, mask, 2, 3)
            np.testing.assert_array_equal(picked, x[mask])
            np.testing.assert_array_equal(window, x[1:])
            np.testing.assert_array_equal(row, x[None, 1:])
            assert [v.shape for v in slices.plain(x, ~np.ones_like(mask), 2, 1)] == [(0,), (0,), (1, 0)]
            named = jax.jit(slices.named)(x, mask, 2, 3)
            assert int(named['picked_lengths']) == 2
            np.testing.assert_array_equal(named['picked'][:2], x[mask])
            fails('data-dependent output size', jax.jit(slices.plain), x, mask, 2, 3)
            fails('BoundsError', slices.plain, x, mask[:2], 2, 3)
            for f in (source.before, source.after, source.outside):
                fails('BoundsError', jax.jit(f), x)
            assert jax.jit(source.empty)(x).shape == (0,)
            np.testing.assert_array_equal(jax.jit(source.outside)(np.arange(5.)), np.arange(4.))
            take = jax.jit(gather.kernel)
            np.testing.assert_array_equal(take(x, np.array([3, 1])), x[[2, 0]])
            fails('BoundsError', take, x, np.array([1, 0]))
            for call in (index.kernel, jax.jit(index.kernel)):
                assert call(x, 2) == x[1]
                for bad in (0, 4):
                    fails('BoundsError', call, x, bad)
            joint = jax.jit(jax.value_and_grad(branch.kernel))
            for length in (0, 3, 73):
                xs = -np.ones(length)
                value, grad = joint(xs, 0)
                assert value == -length
                np.testing.assert_array_equal(grad, np.ones(length))
            value, grad = joint(x, 2)
            np.testing.assert_allclose(value, $(log(x[2])))
            np.testing.assert_allclose(grad, [0., $(inv(x[2])), 0.])
            fails('DomainError', joint, -x, 1)
            fails('DomainError', jax.jit(logged.kernel), -x)
            np.testing.assert_array_equal(logged.kernel(np.array([0., np.nan])), [-np.inf, np.nan])
            for call in (power.kernel, jax.jit(power.kernel)):
                fails('DomainError', call, 3, -2)
                for n, k in ((1, -3), (-1, -2), (-1, -3), (2, 3)):
                    assert call(n, k) == (n**k, n**-2)
            fails('DomainError', jax.jit(dotted.kernel), np.array([1, 3]), 2)
            np.testing.assert_array_equal(jax.jit(dotted.kernel)(np.array([1, -1]), 3), [1, -1])
            """
            path = joinpath(dir, "run.py")
            write(path, program)
            # Expected device-side exceptions also log Python tracebacks.
            # Retain them only when the comparison itself fails.
            errors = IOBuffer()
            process = run(pipeline(ignorestatus(`$RK_JAX_PYTHON $path`); stderr=errors))
            success(process) || print(stderr, String(take!(errors)))
            @test success(process)
        end
    end
end
end
