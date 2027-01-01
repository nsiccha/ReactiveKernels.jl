module JAXIndexedCheckTests
import ReactiveKernelsJAX
using ReactiveKernels, Test
include("jax_python.jl")

# The selected reads of `ReactiveKernelsJAX.INDEXED` run lanes that can take
# different branches one after another (`_rk_strict_batch`). A failed check in
# such a read must still reach the caller's `checkify`, and only in its lane.

# A check in a branch that the point chooses.
@traceable function branch_rows(u, scale)
    if u[2] > 0
        u[1] > -10 || throw(ArgumentError("the {guarded} parameter is too small"))
        u[1] > -20 || throw(ArgumentError("a later check"))
        return log.(abs(u[1]) .+ scale)
    else
        return scale .* u[2]
    end
end
@kernel branch_event(u::Vector{Float64}, scale::Vector{Float64}) = begin
    rows = branch_rows(u, scale)
end

# A check that every lane runs.
@traceable function shifted_rows(u, scale)
    u[1] + scale[1] > 0 || throw(ArgumentError("nonpositive scale"))
    log.(abs.(u[1] .+ scale)) .+ u[2]
end
@kernel shifted_event(u::Vector{Float64}, scale::Vector{Float64}) = begin
    rows = shifted_rows(u, scale)
end

@testset "A selected JAX read gives the caller's checkify its failed checks" begin
    scale = [1.0, 2.0, 3.0]
    emit(spec, mode) = jax_source(spec; have = (:u, :scale), functions = (event = :rows,),
                                  data = (; scale), runtime_checks = mode)
    modes = (:raise, :checkify, :debug_check)
    if !rk_jax_available()
        @test_skip "needs RK_JAX_PYTHON"
    else
        mktempdir() do dir
            for mode in modes, (name, spec) in (branch = branch_event, shifted = shifted_event) |> pairs
                write(joinpath(dir, "$(name)_$mode.py"), emit(spec, mode).text * "\n\n" * ReactiveKernelsJAX.INDEXED)
            end
            write(joinpath(dir, "check.py"), """
import importlib, re, sys
import jax, jax.numpy as jnp, numpy as np
from jax.experimental import checkify
jax.config.update('jax_enable_x64', True)

mode = sys.argv[1]
rows = jnp.arange(3)

def reads(name, mode):
    m = importlib.import_module(name + '_' + mode)
    data = m.prepare_data(scale=np.array([1., 2., 3.]))
    def read(u, n):
        return m._rk_read_event(m.event, u, rows, data).sum()
    def ragged(u, n):
        # A loop over each lane's own number of rows, as a partitioned density has.
        def rest(point, stop):
            def step(i, total):
                return jax.lax.cond(i < stop, lambda: total + m._rk_read_event(m.event, point, rows[i], data),
                                    lambda: total)
            return jax.lax.cond(0 < stop, lambda: jax.lax.fori_loop(0, 3, step, jnp.zeros((), point.dtype)),
                                lambda: jnp.zeros((), point.dtype))
        return m._rk_strict_batch(rest)(u, n)
    return read, ragged

def inside(f):
    # checkify inside the function that is differentiated
    def value(u, n):
        error, y = checkify.checkify(f)(u, n)
        return y, error
    def run(u, n):
        (y, error), g = jax.value_and_grad(value, has_aux=True)(u, n)
        return error, (y, g)
    return run

def compiled(f):
    text = jax.jit(jax.vmap(jax.value_and_grad(f))).lower(good, counts).compile().as_text()
    return sorted(re.findall(r' = .*?([a-z][a-z0-9-]*)[(]', text))

# Only the second lane of `bad` runs a check that fails: the third does not take
# the branch of `branch`, and the fourth has no rows for `ragged`.
counts = jnp.array([2, 3, 1, 0])
good = jnp.array([[.5, 1.], [-.3, 2.], [.7, -1.], [3., .1]])
bad = good.at[1, 0].set(-30.)
for name, message in (('branch', 'the {guarded} parameter is too small'), ('shifted', 'nonpositive scale')):
    for read, plain in zip(reads(name, mode), reads(name, 'raise')):
        value, gradient = jax.jit(jax.vmap(jax.value_and_grad(plain)))(good, counts)
        for run, batched in ((jax.vmap(checkify.checkify(jax.value_and_grad(read))), False),
                             (jax.vmap(inside(read)), False),
                             (checkify.checkify(jax.vmap(jax.value_and_grad(read))), True)):
            run = jax.jit(run)
            assert 'callback' not in run.lower(good, counts).as_text()
            error, results = run(good, counts)
            assert not error.has_error().any(), error.get()
            for got, expected in zip(results, (value, gradient)):
                np.testing.assert_array_equal(got, expected)
            error, _ = run(bad, counts)
            assert error.has_error().tolist() == (True if batched else [False, True, False, False])
            assert message in error.get() and 'a later check' not in error.get(), error.get()
        error, results = jax.jit(jax.vmap(checkify.checkify(read)))(bad, counts)
        assert error.has_error().tolist() == [False, True, False, False]
        if mode == 'checkify':
            try:
                read(bad[1], 3)
            except Exception as e:
                assert message in str(e), str(e)
            else:
                raise AssertionError('no error from a call that is not compiled')
        else:
            # Unless checkify asks, the compiled program has no trace of the checks.
            jax.jit(jax.vmap(jax.value_and_grad(read)))(bad, counts)
            m = importlib.import_module(name + '_' + mode)
            checked, helper = compiled(read), m._rk_check
            m._rk_check = lambda valid, message: None
            unchecked = compiled(read)
            m._rk_check = helper
            assert checked == unchecked
print('checked', mode)
""")
            @testset "$mode" for mode in (:checkify, :debug_check)
                @test rk_jax_passes(`$(joinpath(dir, "check.py")) $mode`)
            end
        end
    end
end
end
