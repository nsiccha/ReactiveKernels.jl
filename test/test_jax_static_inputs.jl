module JAXStaticInputTests

# `jax_source(…; static)`: an integer input that is a Python integer while JAX
# traces gives arrays their lengths.

using ReactiveKernels, Test
include("jax_python.jl")

@kernel padded(x::Vector{Float64}, n::Int) = begin
    result = vcat(x, zeros(n - length(x)))
end
@kernel stored(x::Vector{Float64}, n::Int, m::Int) = begin
    table = zeros(length(x), n)
    powers = scan(1:n; init = x) do state, k
        next = state .* x
        (next, sum(next) + k)
    end
    total = sum(powers) * m + sum(table)
end
# A string of the data is a Python value while JAX traces too, by a helper of its own.
@kernel labelled(x::Vector{Float64}, label::String, n::Int) = begin
    scaled = label == "twice" ? 2 .* x : x
    result = vcat(scaled, zeros(n - length(x)))
end

@testset "integer inputs fixed while JAX traces" begin
    # Without the statement the emission is refused, and the message names it.
    @test_throws "in `static`" jax_source(padded; want = :result)
    @test_throws "in `static`" jax_source(stored; want = :total)
    @test_throws "not an input" jax_source(padded; want = :result, static = :k)
    @test_throws "not an integer" jax_source(padded; want = :result, static = (:x,))
    @test_throws "prepared data" jax_source(padded; want = :result, static = :n, data = (:n,))
    source = jax_source(padded; want = :result, static = (:n,))
    @test occursin("n: int", source.text) && occursin("x: ArrayLike", source.text)
    # A plan's module returns a tuple, and fixes the input the same way.
    planned = jax_source(plan(padded; want = :result); static = :n).text
    @test occursin("n: int", planned) && occursin("_rk_static_input(n, \"n\")", planned)
    # Only what is named is fixed: `m` stays an ordinary number.
    both = jax_source(stored; want = :total, static = :n)
    @test occursin("m: ArrayLike", both.text)
    if rk_jax_available()
        named = jax_source(labelled; want = :result, static = :n, data = (:label,))
        mktempdir() do dir
            write(joinpath(dir, "padded.py"), source.text)
            write(joinpath(dir, "stored.py"), both.text)
            write(joinpath(dir, "labelled.py"), named.text)
            write(joinpath(dir, "check.py"), """
import jax, jax.numpy as jnp, numpy as np
from padded import kernel
from stored import kernel as total
import labelled
x = jnp.array([1.0, 2.0])
assert kernel(x, 4).tolist() == [1.0, 2.0, 0.0, 0.0]
assert labelled.kernel(x, n=3, **labelled.prepare_data("twice")).tolist() == [2.0, 4.0, 0.0]
assert jax.jit(kernel, static_argnames=("n",))(x, 3).tolist() == [1.0, 2.0, 0.0]
assert jax.jit(lambda x: kernel(x, np.int64(5)))(x).shape == (5,)
assert jax.vmap(lambda x: kernel(x, 3))(jnp.ones((7, 2))).shape == (7, 3)
for call, refusal, words in ((lambda: jax.jit(kernel)(x, 4), TypeError, "`n` is static"),
                             (lambda: kernel(x, 4.0), ValueError, "requires Int64")):
    try:
        call()
    except refusal as error:
        assert words in str(error), error
    else:
        raise AssertionError("a traced or fractional length was accepted")
print(repr(float(jax.jit(total, static_argnames=("n",))(x, 3, 2))))
print(repr(jax.grad(lambda x: total(x, 3, 2))(x).tolist()))
""")
            value, gradient = readlines(Cmd(`$RK_JAX_PYTHON check.py`; dir))
            x = [1.0, 2.0]
            native = prepare(stored; want = :total)
            @test parse(Float64, value) == native(x, 3, 2)
            @test parse.(Float64, split(strip(gradient, ['[', ']']), ",")) ≈ rk_fd_gradient(x -> native(x, 3, 2), x)
        end
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end

end
