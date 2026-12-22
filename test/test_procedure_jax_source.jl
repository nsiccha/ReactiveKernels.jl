module ProcedureJAXSourceTests

# A method made of kernels as one Python module: `jax_source(procedure)`.

using ReactiveKernels
using ReactiveKernels.Procedures
using Test
include("jax_python.jl")

const V, M = Vector{Float64}, Matrix{Float64}
@kernel target(q::Vector{Float64}, precision::Vector{Float64}) = begin
    gradient = -precision .* q
    value = sum(q .* gradient) / 2
end
@kernel moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y = x .+ h .* v
end
# A table with a given number of columns: a size from an integer input.
@kernel table(x::Vector{Float64}, n::Int) = begin
    columns = zeros(length(x), n)
end
@kernel logarithm(x::Float64) = begin
    y = log(x)
end

const GRADIENT = KernelCallee(target; want = (:value, :gradient), name = :target)
method(gradient, name) = Procedure(name; inputs = [:q => V, :precision => V, :h => Float64, :steps => Int, :room => Int],
    outputs = (:q, :value, :path), body = [
        Call(:path, KernelCallee(table), (:q, :room)), Call((:value, :g), gradient, (:q, :precision)),
        Repeat(:steps, [Call(:q, KernelCallee(moved), (:q, :g, :h)), Call((:value, :g), gradient, (:q, :precision)),
            ReplaceSlice(:path, :path, :k, :q; dimension = 2)]; index = :k)])
const CLOSED = method(GRADIENT, :climb)
const OPEN = method(External(:target; inputs = (V, V), outputs = (Float64, V)), :climb_open)
const CHECKED = Procedure(:checked; inputs = [:x => Float64], outputs = :y, body = [Call(:y, KernelCallee(logarithm), :x)])
const COLUMNS = Procedure(:columns; inputs = [:q => M, :precision => V], outputs = (:values, :gradients),
    body = [Call((:values, :gradients), Mapped(GRADIENT; mapped = (true, false)), (:q, :precision))])

@testset "a method and its kernels in one module" begin
    closed = jax_source(CLOSED; static = :room, doc = "Steps along a gradient.")
    @test first(closed.functions).name == "climb" && occursin("Steps along a gradient.", closed.text)
    @test occursin("def climb(q, precision, h, steps, room):", closed.text)
    # The number of columns is an integer JAX has to know: the kernel's error says so.
    @test_throws "in `static`" jax_source(CLOSED)
    open = jax_source(OPEN; static = :room)
    @test occursin("def climb_open(callees, q, precision, h, steps, room):", open.text)
    @test occursin("`callees` holds `target`", open.text)
    supplied = jax_source(OPEN; static = :room, externals = (; target = extract(target; want = (:value, :gradient))))
    @test occursin("def climb_open(q, precision, h, steps, room):", supplied.text)
    @test_throws "a Python module takes a `KernelSpec`" jax_source(OPEN; static = :room, externals = (; target = sin))
    bound = Procedure(:bound; inputs = [:q => V], outputs = (:v, :g),
        body = [Call((:v, :g), KernelCallee(target; want = (:value, :gradient), bound = (; precision = ones(3))), :q)])
    @test_throws "has bound data" jax_source(bound)
    # A batch whose map is all that can fail returns the error value first, and says so.
    batch = jax_source(batched(CHECKED))
    @test first.(only(batch.functions).outputs) == ["error", "y"]
    @test first.(only(jax_source(CHECKED).functions).outputs) == ["y"]
    if rk_jax_available()
        mktempdir() do dir
            for (name, source) in ("closed" => closed, "opened" => open, "supplied" => supplied,
                    "checked" => jax_source(CHECKED), "batch" => batch, "columns" => jax_source(COLUMNS))
                write(joinpath(dir, name * ".py"), source)
            end
            write(joinpath(dir, "check.py"), """
import jax, jax.numpy as jnp
from jax.experimental import checkify
from closed import climb
from opened import climb_open
from supplied import climb_open as climb_supplied
from checked import checked
from columns import columns
from batch import checked_batched as batch

def target(q, precision):
    gradient = -precision * q
    return jnp.sum(q * gradient) / 2, gradient

q, precision = jnp.array([1.0, -2.0, 0.5]), jnp.array([1.0, 0.5, 2.0])
def flat(results):
    return [x for r in results for x in jnp.ravel(jnp.asarray(r).T).tolist()]
runs = [jax.jit(climb, static_argnames=("room",))(q, precision, 0.1, 3, 4),
        climb_open((target,), q, precision, 0.1, 3, 4),
        jax.jit(lambda q: climb_supplied(q, precision, 0.1, 3, 4))(q)]
for r in runs:
    print(repr(flat(r)))
many = jax.vmap(lambda q, steps: climb(q, precision, 0.1, steps, 4))(jnp.stack([q, q]), jnp.array([0, 3]))
batched, alone = jnp.array(flat([x[1] for x in many])), jnp.array(flat(runs[0]))
assert jnp.allclose(batched, alone, rtol=1e-12, atol=1e-12), (batched, alone)
assert (many[0][0] == q).all()
error, y = jax.jit(checkify.checkify(checked))(2.0)
error.throw()
error, _ = jax.jit(checkify.checkify(checked))(-1.0)
assert error.get() is not None
error, y = jax.jit(batch, static_argnames=("items",))(3, jnp.array([1.0, -1.0, 2.0]), jnp.zeros(3))
assert error.has_error().tolist() == [False, True, False] and float(y[0]) == 0.0
values, gradients = jax.jit(columns)(jnp.stack([q, 2 * q], axis=1), precision)
assert jnp.allclose(gradients[:, 1], -precision * 2 * q) and values.shape == (2,)
""")
            expected = interpret(CLOSED, [1.0, -2.0, 0.5], [1.0, 0.5, 2.0], 0.1, 3, 4)
            for line in readlines(Cmd(`$RK_JAX_PYTHON check.py`; dir))
                @test parse.(Float64, split(strip(line, ['[', ']']), ",")) ≈ [expected.q; expected.value; vec(expected.path)]
            end
        end
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end

end
