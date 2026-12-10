module JAXBranchLocalTests
# Julia's `if` opens no scope: a local first assigned in the arms of a
# conditional is defined after it on every path that assigned it (snag
# jax-source-local-b84f3811: `jax_source` refused `a` as "not defined in module
# `Main`" where cpp_source accepted it). jax_source carries such a local out of
# the branch when every arm that completes assigns it; an arm that throws need
# not, and a branch decided while emitting has only the arm Julia takes. A read
# after the conditional of a local some completing path leaves unassigned, where
# Julia raises UndefVarError, refuses with that reason, also where a global of
# the same name exists; outside the local's scope that name is the global.
using ReactiveKernels, Test
include("jax_python.jl")

# The reported helper: both arms assign `a`.
@traceable function jbl_arms(x)
    if x > 0
        a = 1.0
    else
        a = 2.0
    end
    a * x
end
@kernel jbl_arms_kernel(x::Float64) = begin y = jbl_arms(x) end

# An `elseif` chain; the arms compute, so the branch stays lazy.
@traceable function jbl_chain(x)
    if x > 1
        s = log(x)
    elseif x > 0
        s = x^2
    else
        s = exp(x)
    end
    s + x
end
@kernel jbl_chain_kernel(x::Float64) = begin y = jbl_chain(x) end

# Two locals, one arm destructuring a tuple, one arm nesting a conditional
# that assigns `hi` in both of its arms.
@traceable function jbl_pair(x, w)
    if x > w
        lo, hi = w, x
    else
        lo = x
        if x > 0
            hi = w + x
        else
            hi = w - x
        end
    end
    hi - lo
end
@kernel jbl_pair_kernel(x::Float64, w::Float64) = begin y = jbl_pair(x, w) end

# An arm that throws need not assign the local.
@traceable function jbl_guarded(x)
    if x >= 0
        r = sqrt(x)
    else
        throw(DomainError(x, "x must be nonnegative"))
    end
    2 * r
end
@kernel jbl_guarded_kernel(x::Float64) = begin y = jbl_guarded(x) end
# So need one that calls `error`, which never returns.
@traceable function jbl_errored(x)
    if x >= 0
        r = sqrt(x)
    else
        error("x must be nonnegative")
    end
    2 * r
end
@kernel jbl_errored_kernel(x::Float64) = begin y = jbl_errored(x) end

# In a loop body, read later in the same iteration.
@traceable function jbl_loop(v)
    total = 0.0
    for i in eachindex(v)
        if v[i] > 0
            t = v[i]
        else
            t = -2 * v[i]
        end
        total += t
    end
    total
end
@kernel jbl_loop_kernel(v::Vector{Float64}) = begin y = jbl_loop(v) end

# A vector local, and the conditional as the helper's value.
@traceable function jbl_vector(v, x)
    if x > 0
        w = v .* x
    else
        w = v .- x
    end
    sum(w)
end
@kernel jbl_vector_kernel(v::Vector{Float64}, x::Float64) = begin y = jbl_vector(v, x) end
@traceable jbl_last(x) = if x > 0
    m = x
else
    m = -x
end
@kernel jbl_last_kernel(x::Float64) = begin y = jbl_last(x) end

# A recipe body, as cpp_source's branch-local tests write it.
@kernel jbl_recipe(x::Float64, flag::Bool) = begin
    result = begin
        if flag
            z = x + 1.0
        else
            z = x - 1.0
        end
        z * 2.0
    end
end

# A condition decided while emitting (`by === nothing`) takes its arm alone:
# the local it assigns is defined after it, and the arm Julia never runs need
# not assign it.
@traceable function jbl_decided(x; by = nothing)
    if by === nothing
        s = 1.0
    end
    by === nothing ? s * x : by * x
end
@kernel jbl_decided_default(x::Float64) = begin y = jbl_decided(x) end
@kernel jbl_decided_passed(x::Float64) = begin y = jbl_decided(x; by = 3.0) end

# Assigned on one path only, then read: Julia raises UndefVarError on the
# other. A global of the same name is not the local.
@traceable function jbl_one_arm(x)
    if x > 0
        a = 1.0
    end
    a * x
end
@kernel jbl_one_arm_kernel(x::Float64) = begin y = jbl_one_arm(x) end
const jbl_shadowed = 3.0
@traceable function jbl_shadow(x)
    if x > 0
        jbl_shadowed = 1.0
    end
    jbl_shadowed * x
end
@kernel jbl_shadow_kernel(x::Float64) = begin y = jbl_shadow(x) end
# Outside the local's scope the name is the global: after a loop whose body
# the local belongs to, and in the caller of a helper it belongs to.
const jbl_outside = 4.0
@traceable function jbl_after_loop(v)
    total = 0.0
    for i in eachindex(v)
        if v[i] > 0
            jbl_outside = v[i]
        end
        total += v[i]
    end
    total * jbl_outside
end
@kernel jbl_after_loop_kernel(v::Vector{Float64}) = begin y = jbl_after_loop(v) end
@traceable function jbl_partial_helper(x)
    if x > 0
        jbl_outside = 2 * x
    end
    x + 1.0
end
@traceable jbl_caller(x) = jbl_partial_helper(x) * jbl_outside
@kernel jbl_caller_kernel(x::Float64) = begin y = jbl_caller(x) end

fd(f, x; h = 1e-6) = (f(x + h) - f(x - h)) / 2h
emitted(k, have, want) = jax_source(k; have, want)

@testset "jax_source: locals first assigned in a conditional's arms" begin
    srcs = Dict(
        :arms => emitted(jbl_arms_kernel, (:x,), :y),
        :chain => emitted(jbl_chain_kernel, (:x,), :y),
        :pair => emitted(jbl_pair_kernel, (:x, :w), :y),
        :guarded => emitted(jbl_guarded_kernel, (:x,), :y),
        :errored => emitted(jbl_errored_kernel, (:x,), :y),
        :loop => emitted(jbl_loop_kernel, (:v,), :y),
        :vector => emitted(jbl_vector_kernel, (:v, :x), :y),
        :last => emitted(jbl_last_kernel, (:x,), :y),
        :recipe => emitted(jbl_recipe, (:x, :flag), :result),
        :decided_default => emitted(jbl_decided_default, (:x,), :y),
        :decided_passed => emitted(jbl_decided_passed, (:x,), :y),
        :after_loop => emitted(jbl_after_loop_kernel, (:v,), :y),
        :caller => emitted(jbl_caller_kernel, (:x,), :y))
    # The reported form is a lazy branch whose arms return the local.
    @test occursin("jax.lax.cond(", string(srcs[:arms]))
    # A branch decided while emitting emits no conditional.
    @test !occursin("jax.lax.cond(", string(srcs[:decided_default]))

    some_paths = "is assigned on only some paths through a conditional and read after it"
    for (k, name) in ((jbl_one_arm_kernel, "`a`"), (jbl_shadow_kernel, "`jbl_shadowed`"))
        err = try
            jax_source(k; have = (:x,), want = :y)
            nothing
        catch e
            e
        end
        @test err isa JAXEmissionError
        @test occursin(name * " " * some_paths, sprint(showerror, err))
    end

    if !rk_jax_available()
        @test_skip false
    else
        cases = [
            (:arms, jbl_arms_kernel, (:x,), :y, [(0.7,), (-0.4,)]),
            (:chain, jbl_chain_kernel, (:x,), :y, [(2.5,), (0.5,), (-0.3,)]),
            (:pair, jbl_pair_kernel, (:x, :w), :y, [(1.5, 0.4), (0.3, 0.9), (-0.6, 0.9)]),
            (:guarded, jbl_guarded_kernel, (:x,), :y, [(2.25,)]),
            (:errored, jbl_errored_kernel, (:x,), :y, [(2.25,)]),
            (:loop, jbl_loop_kernel, (:v,), :y, [([0.5, -1.5, 2.0],)]),
            (:vector, jbl_vector_kernel, (:v, :x), :y, [([0.5, -1.5, 2.0], 0.8), ([0.5, -1.5, 2.0], -0.8)]),
            (:last, jbl_last_kernel, (:x,), :y, [(0.7,), (-0.4,)]),
            (:recipe, jbl_recipe, (:x, :flag), :result, [(0.7, true), (0.7, false)]),
            (:decided_default, jbl_decided_default, (:x,), :y, [(0.7,)]),
            (:decided_passed, jbl_decided_passed, (:x,), :y, [(0.7,)]),
            (:after_loop, jbl_after_loop_kernel, (:v,), :y, [([0.5, -1.5, 2.0],)]),
            (:caller, jbl_caller_kernel, (:x,), :y, [(0.7,), (-0.4,)]),
        ]
        for (label, k, have, want, inputs) in cases, args in inputs
            native = prepare(k; have, want)
            r = rk_jax_evaluate(srcs[label], "kernel", args)
            @test r.value ≈ native(args...)
        end
        # Gradients follow the arm taken.
        for args in ((0.7,), (-0.4,))
            native = prepare(jbl_arms_kernel; have = (:x,), want = :y)
            r = rk_jax_evaluate(srcs[:arms], "kernel", args; grad = true)
            @test only(r.grad) ≈ fd(u -> native(u), args[1]) rtol = 1e-6
        end
        # The throwing arm raises where the native program throws.
        @test_throws ErrorException rk_jax_evaluate(srcs[:guarded], "kernel", (-1.0,))
        @test_throws ErrorException rk_jax_evaluate(srcs[:errored], "kernel", (-1.0,))
    end
end

end
