module JAXDotTests
# Three-argument `dot(x, A, y)` in `jax_source` (todo 05d45u1). The rule of
# two-argument `dot` emitted `jnp.vdot(x, A, y)`, which Python refuses
# ("vdot() takes 2 positional arguments but 3 were given"). It is
# `dot(x, A * y)` now, the product taking the rule of `*` for `A`.
using ReactiveKernels, LinearAlgebra, Test
include("jax_python.jl")

@kernel jax_dot_dense(x::Vector{Float64}, A::Matrix{Float64}, y::Vector{Float64}) = begin
    total = dot(x, A, y) + dot(x, y)
    return total
end
@kernel jax_dot_diagonal(x::Vector{Float64}, d::Vector{Float64}, y::Vector{Float64}) = begin
    total = dot(x, Diagonal(d), y)
    return total
end
# In a plate's cells, with the matrix shared by every cell.
@kernel jax_dot_cells(s::Float64, rows::Vector{Vector{Float64}}, A::Matrix{Float64}) = begin
    values = plate(rows, Ref(s), Ref(A)) do r, t, M
        dot(r, M, t .* r) + dot(r, r)
    end
    total = sum(values)
    return total
end

@testset "jax_source: dot(x, A, y)" begin
    A = [1.0 2.0 0.5; -0.5 3.0 1.0; 0.25 -1.0 2.0]
    cases = ((jax_dot_dense, (:x, :A, :y), ([0.5, -1.0, 2.0], A, [0.3, 0.9, -0.4])),
             (jax_dot_diagonal, (:x, :d, :y), ([0.5, -1.0, 2.0], [1.0, 2.0, 3.0], [0.3, 0.9, -0.4])),
             (jax_dot_cells, (:s, :rows, :A), (0.8, [[0.1, 0.2, 0.4], [0.3, -0.4, 0.5]], A)))
    for (kernel, have, args) in cases
        native = prepare(kernel; have, want = :total)
        src = jax_source(kernel; have, want = :total)
        @test !occursin(r"jnp\.vdot\([^()]*,[^()]*,", string(src))
        rk_jax_available() || continue
        r = rk_jax_evaluate(src, "kernel", args; grad = true)
        first_arg = args[1]
        fd = first_arg isa Number ?
            only(rk_fd_gradient(u -> native(only(u), args[2:end]...), [first_arg])) :
            rk_fd_gradient(u -> native(u, args[2:end]...), first_arg)
        @test r.value ≈ native(args...) rtol = 1e-12
        @test r.grad ≈ fd rtol = 1e-6
    end
    # The two-argument form is the one `vdot` it was.
    src = string(jax_source(jax_dot_dense; have = (:x, :A, :y), want = :total))
    @test occursin("jnp.vdot(x, y)", src)
end

end
