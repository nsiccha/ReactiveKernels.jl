module MatrixFreeEigenTests

using LinearAlgebra, ReactiveKernels, Test
include("../../ReactiveKernelsJAX/test/jax_python.jl")

@traceable reflect(x, v) = x - (2 * dot(x, v)) .* v

# A = H(v) * Diagonal(a), B = H(w) * Diagonal(b). Apply (A \ B)' * (A \ B).
@traceable function gram(x, a, b, v, w)
    y = reflect(reflect(b .* x, w), v)
    b .* reflect(reflect(y ./ (a .* a), v), w)
end

@kernel relative_scale(x::Vector{Float64}, tol::Float64, a::Vector{Float64},
                       b::Vector{Float64}, v::Vector{Float64}, w::Vector{Float64}) = begin
    (value, ok) = rk_try_largest_eigenvalue(gram, x, tol, a, b, v, w)
end

const requested = (:value, :ok)
const estimate = prepare(relative_scale; want = requested)
const sizes = ((1:5)..., 8, 64, 256)
failed(result) = isnan(first(result)) && !last(result)

function cases(n)
    x = collect(1 .+ (0:n-1) ./ n)
    v, w = normalize(collect(1.0:n)), normalize(cos.(1:n))
    a, b = 1 ./ x, 2 ./ x
    a[end] = 0.2
    b[1] = 6
    z, o = zeros(n), ones(n)
    # For H(v) * D² * H(v) the answer is maximum(D)^2.
    inputs = [(x, 1e-8, a, o, z, v), (x, 1e-8, a, 2o, z, v),
              (x, 1e-8, o, o, z, z)]
    expected = [25.0, 100.0, 1.0]
    if n == 8
        A, B = (I - 2v*v') * Diagonal(a), (I - 2w*w') * Diagonal(b)
        append!(inputs, [(x, 1e-8, a, b, v, w), (x, 1e-8, b, a, w, v)])
        append!(expected, [opnorm(A \ B)^2, opnorm(B \ A)^2])
    end
    for bad in (z, fill(NaN, n), fill(Inf, n))
        push!(inputs, (bad, 1e-8, a, o, z, v), (x, 1e-8, o, bad, z, v))
        push!(expected, NaN, NaN)
    end
    for tol in (NaN, Inf, -1.0)
        push!(inputs, (x, tol, a, o, z, v))
        push!(expected, NaN)
    end
    inputs, expected
end

@testset "Eigenvalue from a vector action" begin
    # The residual has length 4 and the product has length 5.
    check(tol) = ReactiveKernels._checked_eigenvalue(3.0, [1., 0.], [3., 4.], tol)
    @test check(0.8) == (3., true)
    @test failed(check(prevfloat(0.8)))
    @test failed(check(Inf))
    # The full audit covers KrylovKit's solver too (snag `largest-eigenval-0e9032d8`).
    strict = @test_logs min_level = Base.CoreLogging.Warn prepare(relative_scale;
        want = requested, type_stability = :error, type_stability_level = :all)
    sample, _ = cases(8)
    @test last(strict(first(sample)...))
    for n in sizes
        inputs, expected = cases(n)
        for (args, reference) in zip(inputs, expected)
            before = deepcopy(args)
            value, ok = estimate(args...)
            @test isequal(args, before)
            @test isequal((value, ok), estimate(args...))
            @test ok == isfinite(reference)
            @test ok ? value ≈ reference : isnan(value)
        end
    end
    for T in (Float32, Float64)
        x = T[1, 2, 3]
        # An action may return its input. KrylovKit may write into its result.
        value, ok = @inferred rk_try_largest_eigenvalue(identity, x, T(1e-5))
        @test ok && value isa T && value ≈ 1
        @test x == [1, 2, 3]
        @test failed(rk_try_largest_eigenvalue(identity, T[], T(1e-5)))
        @test last(rk_try_largest_eigenvalue(identity, fill(floatmax(T), 4), T(1e-5)))
        # An exact eigenvector can miss the leading direction.
        @test rk_try_largest_eigenvalue((u, d) -> d .* u, T[1, 0, 0], T(1e-6), x) == (1, true)
    end
    @test_throws DimensionMismatch rk_try_largest_eigenvalue(x -> ones(2), ones(3), 1e-6)
    @test_throws ErrorException rk_try_largest_eigenvalue(x -> error("bad product"), ones(3), 1e-6)
    # The first application is finite, the second Krylov direction is not.
    bad(x) = x[1] < 0 ? fill(Inf, 2) : [x[1], 2x[2]]
    @test failed(rk_try_largest_eigenvalue(bad, ones(2), 1e-6))
    # Close eigenvalues exhaust the fixed work budget at a tight tolerance.
    d = collect(range(1., 2., length = 1024))
    @test failed(estimate(ones(1024), 1e-12, ones(1024), d, zeros(1024), zeros(1024)))
    @test last(estimate(ones(1024), 1e-2, ones(1024), d, zeros(1024), zeros(1024)))
end

@testset "JAX matrix-free eigenvalue" begin
    source = jax_source(relative_scale; want = requested)
    @test count("lobpcg_standard(", source.text) == 1
    @test !occursin("jnp.linalg.eigh(", source.text)
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "action.py"), source)
            write(joinpath(dir, "single.py"), jax_source(relative_scale; want = requested, float_type = Float32))
            open(joinpath(dir, "check.py"), "w") do io
                println(io, raw"""
import jax, numpy as np, re, action, single
batch = jax.jit(jax.vmap(action.kernel))
def check(args, expected):
    value, ok = batch(*args)
    np.testing.assert_array_equal(ok, np.isfinite(expected))
    np.testing.assert_allclose(value, expected, rtol=1e-8, equal_nan=True)
    np.testing.assert_array_equal(batch(*args)[0], value)
    n = args[0].shape[1]
    if n in (64, 256):
        ir = batch.lower(*args).as_text()
        shapes = re.findall(r'tensor<([0-9x]+)xf64>', ir)
        assert any(str(n) in s.split('x') for s in shapes)
        assert not any(s.split('x').count(str(n)) >= 2 for s in shapes)
        assert ir.count('stablehlo.while') == 1
        print("dimension", n, "operations", ir.count('stablehlo.'),
              "dot products", ir.count('stablehlo.dot_general'))
""")
                for n in sizes
                    inputs, expected = cases(n)
                    args = map(zip(inputs...)) do column
                        first(column) isa Real ? collect(column) : stack(column; dims = 1)
                    end
                    println(io, "check(", _rk_py_input(Tuple(args)), ", ", _rk_py_input(expected), ")")
                end
                println(io, raw"""
empty = np.empty(0)
value, ok = jax.jit(action.kernel)(empty, 1e-8, empty, empty, empty, empty)
assert np.isnan(value) and not ok
x = np.ones(1024)
z = np.zeros_like(x)
args = [np.stack([v, v]) for v in (x, x, np.linspace(1., 2., len(x)), z, z)]
value, ok = batch(args[0], np.array([1e-12, 1e-2]), *args[1:])
assert np.isnan(value[0]) and list(ok) == [False, True]
unit = np.array([1., 0., 0., 0., 0., 0.])
value, ok = jax.jit(action.kernel)(unit, 1e-8, np.ones(6), np.arange(1., 7.), unit, unit)
assert ok and value < 36
x = np.ones(4, dtype=np.float32)
value, ok = jax.jit(single.kernel)(x, np.float32(1e-4), x, np.arange(1, 5, dtype=x.dtype), x/2, x/2)
assert ok and value.dtype == x.dtype and np.isclose(value, 16)
""")
            end
            @test rk_jax_passes(`$(joinpath(dir, "check.py"))`)
        end
    end
end

end
