module JAXCellVerdictTests

# The checks a padded plate's cells run on prepared data alone are decided in
# `prepare_data` (RK `jax_cell_verdicts.jl`): the indices of a row a prepared
# row index selects, gathered through a prepared index vector or offset by a
# prepared number, against the array they read; the equal row lengths of
# array arithmetic; a data row's nonnegative `sqrt` operand. Valid data trace
# no `_rk_check`, so a GPU evaluation copies no predicate to the host. Invalid
# data keep the check and raise when the function runs, in program order.

using ReactiveKernels, ReactiveKernelsPPL, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

# A plate-body local beside a parameter gathered at a data row: the cell
# checks the row's indices against the parameter's length, which is known
# while tracing.
const GATHERED = quote
    a ~ Normal(0, 1)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    tt[1:T] .~ Normal.(0, 1)
    @plate for i in eachindex(r1)
        c = exp(a * mu[i])
        m = mu[i] .+ tt[r1[i]] .+ c
        y[i] .~ Normal.(m, s)
    end
end
const GATHERED_DATA = (; N = 3, T = 4, r1 = [[1, 2], [4], [2, 3, 1]],
                       y = [[0.1, -0.2], [0.3], [0.0, 0.5, -0.1]])
# An index row offset by a per-cell number, read from a local row: its
# bound is the local row's length, which the data give.
const OFFSET = quote
    a ~ Normal(0, 1)
    s ~ Gamma(2, 1)
    tt[1:T] .~ Normal.(0, 1)
    @plate for i in eachindex(r1)
        c = exp.(a .* tt[r1[i]])
        m = c[r2[i] .+ o[i]]
        y[i] .~ Normal.(m, s)
    end
end
const OFFSET_DATA = (; T = 4, r1 = [[1, 2], [4], [2, 3, 1]], r2 = [[1, 1], [0], [1, 2, 0]],
                     o = [1, 1, 1], y = [[0.1, -0.2], [0.3], [0.0, 0.5, -0.1]])
# Two rows added with array `+`: their lengths must match.
const ADDED = quote
    a ~ Normal(0, 1)
    s ~ Gamma(2, 1)
    @plate for i in eachindex(w)
        c = sqrt.(w[i])
        m = a .* (x[i] + c)
        y[i] .~ Normal.(m, s)
    end
end
const ADDED_DATA = (; w = [[1.0, 4.0], [0.25], [9.0, 1.0, 2.0]],
                    x = [[0.1, 0.2], [0.3], [0.0, 0.5, -0.1]],
                    y = [[0.1, -0.2], [0.3], [0.0, 0.5, -0.1]])
# A law's scale divided by the square root of a data row: the argument's
# cell takes the root of the row.
const ROOTED = quote
    a ~ Normal(0, 1)
    s ~ Gamma(2, 1)
    @plate for i in eachindex(k)
        y[i] .~ Normal.(a, s ./ sqrt.(k[i]))
    end
end
const ROOTED_DATA = (; k = [[1.0, 4.0], [0.25], [9.0, 1.0, 2.0]],
                     y = [[0.1, -0.2], [0.3], [0.0, 0.5, -0.1]])

bound(ast, data) = bind_data(lower_rkppl(ast, data; conditioned = (:y,)), data)

# Traces the gradient on the valid data and on the data `mutation` (Python,
# editing the raw `raw` dict) makes invalid: the valid data prove every
# verdict and trace no check; the invalid data keep one and raise `message`.
const CHECK_SETUP = raw"""
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("rk_module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import jax
exec(open(sys.argv[2]).read())
u = np.asarray(ARGS[0], dtype=np.float64)
message = sys.argv[4]

def callbacks(x):
    if hasattr(x, "eqns"):
        return sum((e.primitive.name == "debug_callback") + callbacks(e.params) for e in x.eqns)
    if hasattr(x, "jaxpr"):
        return callbacks(x.jaxpr)
    if isinstance(x, dict):
        return sum(map(callbacks, x.values()))
    if isinstance(x, (list, tuple)):
        return sum(map(callbacks, x))
    return 0

vg = jax.value_and_grad(module.log_density)
"""

const CHECK = CHECK_SETUP * raw"""
verdicts = [k for k in module.PREPARED if k.startswith("_rk_cell_")]
assert verdicts, list(module.PREPARED)
good = module.prepare_data(**raw_data(ARGS[1:]))
for k in verdicts:
    assert (good[k] >= 0) if k.startswith("_rk_cell_index_bound") else good[k] == 1, (k, good[k])
assert callbacks(jax.make_jaxpr(vg)(u, **good)) == 0
jax.block_until_ready(jax.jit(vg)(u, **good))

raw = raw_data(ARGS[1:])
exec(open(sys.argv[3]).read())
bad = module.prepare_data(**raw)
assert callbacks(jax.make_jaxpr(vg)(u, **bad)) > 0
try:
    jax.block_until_ready(jax.jit(vg)(u, **bad))
except Exception as err:
    assert message in str(err), str(err)
else:
    raise AssertionError("accepted invalid data")
"""

function check_cells(ast, data, mutation = nothing, message = "")
    plan = bound(ast, data)
    built = build_kernel(plan)
    src = jax_source(built, plan; plate_layout = :padded)
    # The checks remain in the module, each under its prepared verdict.
    checks = [l for l in split(src.text, '\n') if occursin("_rk_check(", l) && !occursin("def _rk_check", l)]
    @test !isempty(checks)
    @test occursin(r"\n\s+if not \(?(0 <= )?_rk_cell_\w+", src.text)
    rk_jax_available() || return @test_skip "RK_JAX_PYTHON not set"
    query = prepare_query(built, plan, :sampler)
    n = length(coordinate_names(built.layout))
    u = 0.3 .* sin.((1:n) .+ 0.2)
    got = rk_jax_evaluate(src, "log_density", (u, jax_raw_data(plan, src)...);
                          grad = :joint, prepare = :arguments)
    @test got.joint_value ≈ query(u) rtol = 1e-12
    sampler = prepare_sampler(built, plan, u;
                              backend = AutoEnzyme(; mode = Enzyme.Reverse))
    native_grad = similar(u)
    native_value, _ = sampler_value_and_gradient!(sampler, native_grad, u)
    @test got.joint_value ≈ native_value rtol = 1e-12
    @test got.grad ≈ native_grad rtol = 1e-6 atol = 1e-7
    @test got.grad ≈ rk_fd_gradient(query, u) rtol = 1e-6 atol = 1e-7
    mutation === nothing && return src
    mktempdir() do dir
        write(joinpath(dir, "module.py"), src.text)
        write(joinpath(dir, "args.py"), _rk_jax_args(Any[u, jax_raw_data(plan, src)...], src))
        write(joinpath(dir, "mutation.py"), mutation)
        write(joinpath(dir, "check.py"), CHECK)
        @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "check.py")) $(joinpath(dir, "module.py")) $(joinpath(dir, "args.py")) $(joinpath(dir, "mutation.py")) $message`;
                               stderr = stderr))
    end
    src
end

@testset "a parameter gathered at a data row: the largest index is prepared" begin
    check_cells(GATHERED, GATHERED_DATA,
                "raw['r1'] = [np.asarray([1, 2]), np.asarray([5]), np.asarray([2, 3, 1])]\n",
                "BoundsError: index outside selected row")
    # An index below one fails too.
    check_cells(GATHERED, GATHERED_DATA,
                "raw['r1'] = [np.asarray([1, 0]), np.asarray([4]), np.asarray([2, 3, 1])]\n",
                "BoundsError: index outside selected row")
end

@testset "an offset index row read at a local row: a prepared verdict" begin
    check_cells(OFFSET, OFFSET_DATA, "raw['o'] = np.asarray([1, 2, 1])\n",
                "BoundsError: index outside selected row")
end

@testset "a data row's square root and array arithmetic: prepared verdicts" begin
    check_cells(ROOTED, ROOTED_DATA,
                "raw['k'] = [np.asarray([1.0, -4.0]), np.asarray([0.25]), np.asarray([9.0, 1.0, 2.0])]\n",
                "DomainError: sqrt of a negative real value")
    # A row longer than its partner (the padded widths still agree, so only
    # the cell can tell).
    check_cells(ADDED, ADDED_DATA,
                "raw['x'] = [np.asarray([0.1, 0.2]), np.asarray([0.3, 0.4]), np.asarray([0.0, 0.5, -0.1])]\n",
                "array arithmetic: dimensions must match")
end

@testset "prepared cell checks retain one source across empty and longer ragged data" begin
    datasets = ((; k = Vector{Float64}[], y = Vector{Float64}[]),
                (; k = [Float64[]], y = [Float64[]]),
                ROOTED_DATA,
                (; k = [fill(2.0, i % 4) for i in 1:19],
                   y = [fill(0.1, i % 4) for i in 1:19]))
    sources = [check_cells(ROOTED, data) for data in datasets]
    if rk_jax_available()
        @test all(s -> s.text == first(sources).text, sources)
    end
end

@testset "floating arithmetic retains its runtime domain check" begin
    # Separate multiply/subtract rounds to zero; fusion can make it negative.
    # A host verdict cannot prove the device predicate from that host result.
    ast = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            y[i] ~ Normal(a + sqrt(x[i] * z[i] - c[i]), 1)
        end
    end
    data = (; x = [1.0 + 2.0^-27], z = [1.0 - 2.0^-27], c = [1.0], y = [0.0])
    plan = bound(ast, data)
    src = jax_source(build_kernel(plan), plan; plate_layout = :padded)
    if rk_jax_available()
        script = CHECK_SETUP * raw"""
raw = raw_data(ARGS[1:])
prepared = module.prepare_data(**raw)
assert callbacks(jax.make_jaxpr(vg)(u, **prepared)) > 0
# Check execution on an unambiguously negative operand. The cancellation
# case itself also exposes an independent JAX fusion/check inconsistency;
# benchmark/jax_sqrt_fusion_check.py reproduces it without ReactiveKernels.
raw["c"] = np.asarray([2.0])
bad = module.prepare_data(**raw)
try:
    jax.block_until_ready(jax.jit(vg)(u, **bad))
except Exception as err:
    assert message in str(err), str(err)
else:
    raise AssertionError("accepted a negative sqrt operand")
"""
        mktempdir() do dir
            write(joinpath(dir, "module.py"), src.text)
            write(joinpath(dir, "args.py"), _rk_jax_args(Any[[0.1], jax_raw_data(plan, src)...], src))
            write(joinpath(dir, "check.py"), script)
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "check.py")) $(joinpath(dir, "module.py")) $(joinpath(dir, "args.py")) unused $("DomainError: sqrt of a negative real value")`;
                                   stderr = stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

end
