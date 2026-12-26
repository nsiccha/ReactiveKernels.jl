using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# A buffer whose length is an argument: its length must be known while JAX
# traces. BayesianRegressionModels' daily delay masses take their truncation
# point this way, and its formulas write the arithmetic on it elementwise
# (`delay_max .+ 1`).
@traceable function jax_static_count_buffer(m::Int, a::Float64)
    y = fill(zero(a), m)
    for k in 1:m
        y[k] = a * k
    end
    y
end

# The truncation point computed from a prepared integer with dotted operators,
# beside the undotted twin. A broadcast over numbers alone is Julia's scalar
# call, so both compute the same number and both stay static.
@kernel jax_static_dotted_size(a::Float64, n::Int) = begin
    y = jax_static_count_buffer(n .- 1, a)
    z = jax_static_count_buffer((n .+ 1) .* 2, a)
    scaled = a .* 2.0
    total = sum(y) + sum(z) + scaled
    return total
end
@kernel jax_static_plain_size(a::Float64, n::Int) = begin
    y = jax_static_count_buffer(n - 1, a)
    z = jax_static_count_buffer((n + 1) * 2, a)
    scaled = a * 2.0
    total = sum(y) + sum(z) + scaled
    return total
end

# sum(a * k for k in 1:m) is a * m * (m + 1) / 2.
jax_static_expected(a, n) = (m = n - 1; p = 2 * (n + 1);
    (value = a * (m * (m + 1) + p * (p + 1)) / 2 + 2a,
     grad = (m * (m + 1) + p * (p + 1)) / 2 + 2))

@testset "jax_source: elementwise arithmetic on a prepared integer stays static" begin
    emit(kernel, n) = jax_source(kernel; types = (a = Float64, n = Int), data = (; n),
                                 functions = (value = :total,))
    dotted, plain = emit(jax_static_dotted_size, 5), emit(jax_static_plain_size, 5)
    # The source depends on the integer's type, never on its value.
    @test all(n -> string(emit(jax_static_dotted_size, n)) == string(dotted), (1, 2, 40))
    # Each call to the buffer stays one map of its steps, however many they are.
    @test count("_rk_mapped_rows(", string(dotted)) == count("_rk_mapped_rows(", string(plain)) > 1
    @test !occursin("fori_loop", string(dotted)) && !occursin("fori_loop", string(plain))
    native = prepare(jax_static_dotted_size; have = (:a, :n), want = :total)
    for n in (1, 2, 5, 40)
        @test native(0.3, n) ≈ jax_static_expected(0.3, n).value
    end
    if !rk_jax_available()
        @test_skip false
    else
        for n in (1, 2, 5, 40), source in (dotted, plain)
            result = rk_jax_evaluate(source, :value, (0.3, n); grad = :joint,
                                     prepare = :arguments)
            expected = jax_static_expected(0.3, n)
            @test result.value ≈ native(0.3, n) ≈ expected.value
            @test result.joint_value ≈ result.value
            @test result.grad ≈ expected.grad
        end
    end
end
