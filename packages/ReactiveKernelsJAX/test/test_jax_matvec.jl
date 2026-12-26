module JaxMatvecTests
using ReactiveKernels, Test
using ReactiveKernels: rk_matvec, rk_matvec_transpose
include("jax_python.jl")

@kernel products(A::Matrix{Float64}, x::Vector{Float64}, z::Vector{Float64}) = begin
    y = rk_matvec(A, x)
    t = rk_matvec_transpose(A, z)
    normal = sum(y .* y)
    transposed = sum(t .* t)
end

@testset "matrix-vector graphs in JAX" begin
    source = string(jax_source(products; have = (:A, :x, :z),
        functions = (normal = :normal, transposed = :transposed)))
    @test occursin("_RKDerivativeRule", source)
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "products.py"), source)
            driver = joinpath(dir, "check.py")
            write(driver, raw"""
import jax
import jax.numpy as jnp
import numpy as np
import products
for m,n in ((0,0),(0,3),(3,0),(1,1),(2,5),(5,2),(17,33)):
    A = jnp.sin(jnp.arange(m*n,dtype=jnp.float64)+1).reshape(m,n)
    x = jnp.cos(jnp.arange(n,dtype=jnp.float64)+1)
    z = jnp.cos(jnp.arange(m,dtype=jnp.float64)+1)
    for owned,plain in ((products.normal, lambda A,x,z: jnp.sum((A@x)**2)),
                        (products.transposed, lambda A,x,z: jnp.sum((A.T@z)**2))):
        np.testing.assert_allclose(jax.jit(owned)(A,x,z), plain(A,x,z),rtol=1e-12,atol=1e-12)
        for active in ((0,),(1,),(2,),(0,1,2)):
            actual=jax.jit(jax.grad(owned,argnums=active))(A,x,z)
            expected=jax.grad(plain,argnums=active)(A,x,z)
            for a,e in zip(actual,expected):
                np.testing.assert_allclose(a,e,rtol=1e-12,atol=1e-12)
        directions=tuple(jnp.ones_like(v) for v in (A,x,z))
        actual=jax.jvp(owned,(A,x,z),directions)
        expected=jax.jvp(plain,(A,x,z),directions)
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
print('matrix-vector JAX values, selected VJPs and JVPs passed')
""")
            @test occursin("passed", read(`$RK_JAX_PYTHON $driver`, String))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run JAX comparisons"
    end
end
end
