module JAXTypeBroadcastTests
# A parametric type broadcast over values in `jax_source` (snag
# jax-elementwise-53301184). `typeof(Complex)` is `UnionAll`, the type of every
# parametric type, so the JAX rule for `Complex(x)` and `Complex(re, im)` took
# `Diagonal.(rows)` and a parametric struct's constructor too, and made their
# arguments complex numbers: RKPPL's `y[g] ~ MvNormal(m, Diagonal(v))` per cell
# read a singular covariance and returned -Inf. The rule is a method on
# `Type{Complex}` now; `Complex.(re, im)` and `complex.(x)` still use it.
using ReactiveKernels, LinearAlgebra, Test
include("jax_python.jl")

# A diagonal matrix per row, read by a plate's cells: its entries, its
# diagonal and its size.
@kernel jax_diagonal_rows(a::Float64, rows::Vector{Vector{Float64}}) = begin
    covariances = Diagonal.(rows)
    values = plate(covariances, Ref(a)) do C, s
        s * sum(C) + s^2 * sum(abs2, diag(C)) + size(C, 1)
    end
    total = sum(values)
    return total
end
# The diagonal computed from a parameter, as RKPPL's `Diagonal(fill(s^2, n))`,
# and factored in each cell.
@kernel jax_diagonal_scales(a::Float64, rows::Vector{Vector{Float64}}) = begin
    scales = plate(rows, Ref(a)) do row, s
        exp.(s .* row)
    end
    covariances = Diagonal.(scales)
    values = plate(rows, covariances) do row, C
        L = rk_cholesky_lower(C)
        z = L \ row
        sum(abs2, z) + sum(log.(diag(L)))
    end
    total = sum(values)
    return total
end

# A parametric struct built by broadcasting its constructor over two vectors.
struct JaxTypeBroadcastPair{T<:Real}
    a::T
    b::T
end
@kernel jax_pair_broadcast(s::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    pairs = JaxTypeBroadcastPair.(s .* x, y)
    products = plate(pairs) do p
        p.a * p.b
    end
    total = sum(products)
    return total
end

# The complex numbers the rule is for: `Complex.(re, im)`, `complex.(x)` and
# `complex.(re, im)` of real vectors.
@kernel jax_complex_broadcast(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = Complex.(x, y) .+ complex.(y) .+ complex.(x, y)
    total = sum(real.(z)) + 2 * sum(imag.(z))
    return total
end

const RAGGED = [[0.1, 0.2, 0.4], [0.3], [0.5, 0.1]]   # as RKPPL's case
const ONE_LENGTH = ([[0.1, 0.2], [0.3, 0.4]], [[0.7]])

@testset "jax_source: a parametric type broadcast is not a complex number" begin
    jax_fd(native, rows) = only(rk_fd_gradient(u -> native(only(u), rows), [0.8]))
    for kernel in (jax_diagonal_rows, jax_diagonal_scales)
        src = jax_source(kernel; have = (:a, :rows), want = :total)
        @test occursin("jnp.diag(", string(src))
        @test !occursin("jax.lax.complex", string(src))
    end

    native = prepare(jax_diagonal_rows; have = (:a, :rows), want = :total)
    src = jax_source(jax_diagonal_rows; have = (:a, :rows), want = :total)
    if rk_jax_available()
        # Rows of different lengths, an empty row, one length.
        for rows in (RAGGED, [[0.1, 0.2, 0.4], Float64[], [0.5, 0.1]], ONE_LENGTH...)
            r = rk_jax_evaluate(src, "kernel", (0.8, rows); grad = true)
            @test r.value ≈ native(0.8, rows) rtol = 1e-12
            @test r.grad ≈ jax_fd(native, rows) rtol = 1e-6
        end
    end

    native = prepare(jax_diagonal_scales; have = (:a, :rows), want = :total)
    src = jax_source(jax_diagonal_scales; have = (:a, :rows), want = :total)
    if rk_jax_available()
        for rows in ONE_LENGTH
            r = rk_jax_evaluate(src, "kernel", (0.8, rows); grad = true)
            @test r.value ≈ native(0.8, rows) rtol = 1e-12
            @test r.grad ≈ jax_fd(native, rows) rtol = 1e-6
        end
        # A matrix a row function returns carries one length per row, so a
        # cell reads its columns at the padded width: `rk_cholesky_lower(C)`
        # of rows of different lengths raises "needs a square matrix" in
        # Python (and `C * row` "incompatible dimensions"), where Julia
        # computes them. A follow-up of snag jax-elementwise-53301184.
        @test_broken rk_jax_evaluate(src, "kernel", (0.8, RAGGED)).value ≈ native(0.8, RAGGED)
    end

    native = prepare(jax_pair_broadcast; have = (:s, :x, :y), want = :total)
    src = jax_source(jax_pair_broadcast; have = (:s, :x, :y), want = :total)
    @test !occursin("jax.lax.complex", string(src))
    if rk_jax_available()
        x, y = [0.5, -1.0, 2.0], [1.5, 0.25, -0.75]
        r = rk_jax_evaluate(src, "kernel", (1.3, x, y); grad = true)
        @test r.value ≈ native(1.3, x, y) rtol = 1e-12
        @test r.grad ≈ sum(x .* y) rtol = 1e-12
    end

    native = prepare(jax_complex_broadcast; have = (:x, :y), want = :total)
    src = jax_source(jax_complex_broadcast; have = (:x, :y), want = :total)
    @test occursin("jax.lax.complex(", string(src))
    if rk_jax_available()
        x, y = [0.5, -1.0, 2.0], [1.5, 0.25, -0.75]
        r = rk_jax_evaluate(src, "kernel", (x, y); grad = true)
        # Real parts x + y + x, imaginary parts y + 0 + y.
        @test native(x, y) ≈ 2 * sum(x) + 5 * sum(y)
        @test r.value ≈ native(x, y) rtol = 1e-12
        @test r.grad ≈ fill(2.0, 3) rtol = 1e-12
    end
end

end
