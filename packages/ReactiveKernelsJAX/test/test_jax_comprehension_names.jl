module JAXComprehensionNameTests
# A comprehension's Python names come from the source (snag
# jax-source-on-rk-d32d60bd): `c = [f(k) for k in 1:K]` binds the map
# straight to `c`, over `jnp.arange` itself, with a `lambda` element when the
# element is one expression and a `def c_element` when it has statements. No
# `element`/`indices`/`values` scaffolding and no `c = values` alias. Values
# and gradients are the native kernel's, also for no elements.
using ReactiveKernels, Test
include("jax_python.jl")

@kernel jax_comprehension_mix(w::Vector{Float64}, trans::Matrix{Float64},
                              b::Vector{Float64}) = begin
    K = length(b)
    c = [sum(w[i] * trans[i, k] for i in 1:K) for k in 1:K]
    m = [c[k] + b[k] for k in 1:K]
    total = sum(m)
    return total
end
# An element with a statement is a nested function named after the target.
@kernel jax_comprehension_block(w::Vector{Float64}, b::Vector{Float64}) = begin
    d = [begin
             t = w[k]^2
             t + b[k]
         end for k in eachindex(b)]
    total = sum(d)
    return total
end

const MIX = (have = (:w, :trans, :b), want = :total,
             types = (; w = Vector{Float64}, trans = Matrix{Float64}, b = Vector{Float64}))

@testset "jax_source: a comprehension binds its target" begin
    mix = plain_reads(string(jax_source(jax_comprehension_mix; MIX...)))
    # `K = length(b)` bounds neither `w` nor `trans`, so the inner sum's
    # element checks its indices (since `4e7188a10`) and has statements: `c`'s
    # element is the function `c_element`, and the inner generator's, which
    # has no target to be named after, is a nested `element`.
    # The entries it reads at its own index are its arguments.
    @test occursin("    def c_element(k):\n        def element(i, w_i, trans_i):\n", mix)
    @test occursin("            return w_i * trans_i[k - 1]\n", mix)
    # Both maps have checks. The values keep their mapped axes and the
    # single flag that orders the reports comes back unbatched.
    @test occursin("value, passed = jax.vmap(cell, in_axes, (out_axes, None))(*args)", mix)
    @test occursin("    c = _rk_vmap(c_element)(jnp.arange(1, K + 1))", mix)
    # The emitter checks the reads of c and b in m_element because it
    # does not know K is b.size. Both checks hold while JAX traces.
    @test occursin("    m = _rk_vmap(m_element)(jnp.arange(1, K + 1), " *
                   "_rk_entries(c, 0, K), _rk_entries(b, 0, K))", mix)
    # No scaffolding in the kernel's body: no `def element` there (a nested
    # generator's is one level deeper) and no `element`, `indices` or
    # `values` binding. (The inner sum names its `values` in `c_element`: the
    # check that there are any reads them too.)
    generated = r"(?m)^    (?:def element(_\d+)?\(|(element|indices|values)(_\d+)? = )"
    @test !occursin(generated, mix)
    @test !occursin(r"(?m)^\s*c = values", mix)
    block = plain_reads(string(jax_source(jax_comprehension_block; have = (:w, :b), want = :total)))
    # `w[k]^2` is Julia's `literal_pow(^, x, Val(2))`, which is `x * x`
    # (RK 0.1.443 lowers literal powers as Julia does). `eachindex(b)` does
    # not bound `w`, so the check of `w[k]` may come first.
    @test occursin(r"(?m)^    def d_element\(k, w_k, b_k\):\n(?:        if not .*\n)?        t = w_k \* w_k\n", block)
    @test occursin("    d = jax.vmap(d_element)(jnp.arange(1, ", block)
    @test !occursin(generated, block)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_comprehension_mix; have = MIX.have, want = MIX.want)
        src = jax_source(jax_comprehension_mix; MIX...)
        for K in (0, 3, 19)
            w = collect(range(-0.4, 0.9; length = K))
            trans = [sin(i + 2k) for i in 1:K, k in 1:K]
            b = collect(range(0.1, -0.3; length = K))
            r = rk_jax_evaluate(src, "kernel", (w, trans, b); grad = true)
            @test r.value ≈ native(w, trans, b) rtol = 1e-14 atol = 1e-15
            @test r.value ≈ sum(trans' * w) + sum(b) rtol = 1e-14 atol = 1e-15
            # d total / d w = row sums of trans.
            @test r.grad ≈ vec(sum(trans; dims = 2)) rtol = 1e-14 atol = 1e-15
        end
        native = prepare(jax_comprehension_block; have = (:w, :b), want = :total)
        src = jax_source(jax_comprehension_block; have = (:w, :b), want = :total)
        for K in (0, 3, 19)
            w = collect(range(-0.4, 0.9; length = K))
            b = collect(range(0.1, -0.3; length = K))
            r = rk_jax_evaluate(src, "kernel", (w, b); grad = true)
            @test r.value ≈ native(w, b) rtol = 1e-14 atol = 1e-15
            @test r.grad ≈ 2 .* w rtol = 1e-14 atol = 1e-15
        end
    end
end

end
