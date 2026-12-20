using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# `Base.OneTo(n)` in `jax_source` is the range `1:n`: a loop's, a generator's,
# a plate's domain, and a value, which keeps its own type.
@kernel jax_oneto_loop(x::Vector{Float64}) = result = begin
    s = 0.0
    for j in Base.OneTo(length(x))
        s += j * x[j]^2
    end
    s + sum(x[j] * j for j in Base.OneTo(length(x)); init = 0.0)
end
@kernel jax_oneto_plate(x::Vector{Float64}) = begin
    w = plate(Base.OneTo(length(x))) do i
        sin(x[i]) * i
    end
    total = sum(w)
end
jax_oneto_kind(r::UnitRange) = 1.0
jax_oneto_kind(r::Base.OneTo) = 2.0
@kernel jax_oneto_value(x::Vector{Float64}) = result = begin
    r = Base.OneTo(length(x) - 1)
    jax_oneto_kind(r) * sum(x[r]) + length(r)
end
# Counts that are entries of the prepared data, one negative.
@kernel jax_oneto_data(x::Vector{Float64}, counts::Vector{Int}) = result = begin
    acc = 0.0
    for r in eachindex(counts)
        for t in Base.OneTo(counts[r])
            acc = acc + r * x[t]^2
        end
    end
    acc
end

@testset "jax_source: Base.OneTo is a unit range" begin
    counts = [3, 0, -2, 1]
    cases = [(prepare(k; want), jax_source(k; want)) for (k, want) in
             ((jax_oneto_loop, :result), (jax_oneto_plate, :total), (jax_oneto_value, :result))]
    data = prepare(jax_oneto_data; want = :result)
    data_source = jax_source(jax_oneto_data; want = :result, data = (; counts))
    if !rk_jax_available()
        @test_skip false
    else
        for (f, source) in cases, x in ([0.5, -1.5, 2.0, 0.25], [3.0])
            r = rk_jax_evaluate(source, "kernel", (x,); grad = true)
            @test r.value ≈ f(x) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(f, x) rtol = 1e-6 atol = 1e-6
        end
        x = [0.5, -1.5, 2.0]
        r = rk_jax_evaluate(data_source, "kernel", (x, counts); prepare = :arguments, grad = true)
        @test r.value ≈ data(x, counts) rtol = 1e-12
        @test r.grad ≈ rk_fd_gradient(u -> data(u, counts), x) rtol = 1e-6 atol = 1e-6
    end
end
