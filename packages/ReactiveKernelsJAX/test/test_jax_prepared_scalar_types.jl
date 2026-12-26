module JAXPreparedScalarTypeTests
using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# A prepared integer scalar that decides a branch is a `StaticInt` in the
# functions: an `int`, which `jnp.asarray` reads as the default integer. A
# prepared `Bool` or sized integer records the dtype it was declared with, so a
# formal declaring that type accepts it, as the native kernel does. One read
# only in arithmetic is a traced NumPy scalar of its declared dtype
# (test_jax_prepared_scalars.jl).
@kernel jax_prepared_bool(a::Float64, valid::Bool) = begin
    total = valid ? 2 * a : a
    return total
end
@kernel jax_prepared_sized(a::Float64, n::Int32, m::UInt8, k::Int) = begin
    total = n * a + m * a * a + k * a * a * a
    return total
end
@kernel jax_bounded_scale(a::Float64, ok::Bool, width::Float64) = begin
    scaled = ok ? a * width : a
    return scaled
end
# `prepare_data` computes the Bool, and a nested kernel declares it.
@kernel jax_computed_bool(a::Float64, lo::Float64, hi::Float64) = begin
    valid = lo < hi
    width = hi - lo
    total = jax_bounded_scale(a, valid, width)
    return total
end

@testset "jax_source: a prepared Bool or sized integer meets its declared type" begin
    bool_have, sized_have, computed_have = (:a, :valid), (:a, :n, :m, :k), (:a, :lo, :hi)
    bool = jax_source(jax_prepared_bool; have = bool_have, want = :total, data = (:valid,))
    sized = jax_source(jax_prepared_sized; have = sized_have, want = :total, data = (:n, :m, :k))
    computed = jax_source(jax_computed_bool; have = computed_have, want = :total, data = (:lo, :hi))
    @test occursin("\"valid\": StaticInt(valid, \"bool\")", bool.text)
    @test occursin("\"n\": np.asarray(n, dtype=np.int32)[()]", sized.text)
    @test occursin("\"m\": np.asarray(m, dtype=np.uint8)[()]", sized.text)
    @test occursin("\"k\": np.asarray(k, dtype=np.int64)[()]", sized.text)
    @test !occursin("StaticInt(", sized.text)
    @test occursin("\"valid\": StaticInt(valid, \"bool\")", computed.text)
    # The nested kernel's formal is checked, at the dtype the value records.
    @test occursin("jnp.asarray(_rk_static_array(valid)).dtype == jnp.bool_", computed.text)
    @test !occursin("_rk_static_array(k)", sized.text)
    if rk_jax_available()
        a, h = 1.7, 1e-6
        cases = ((bool, jax_prepared_bool, bool_have, (true,)),
                 (bool, jax_prepared_bool, bool_have, (false,)),
                 (sized, jax_prepared_sized, sized_have, (Int32(3), UInt8(2), 5)),
                 (computed, jax_computed_bool, computed_have, (0.5, 2.0)),
                 (computed, jax_computed_bool, computed_have, (2.0, 0.5)))
        for (src, spec, have, data) in cases
            native = prepare(spec; have, want = :total)
            grad = (native(a + h, data...) - native(a - h, data...)) / 2h
            for mode in (true, :arguments)
                got = rk_jax_evaluate(src, :kernel, (a, data...); grad = true, prepare = mode)
                @test got.value ≈ native(a, data...)
                @test got.grad ≈ grad rtol = 1e-6
            end
            # A float32 module runs without JAX's 64-bit mode.
            src32 = jax_source(spec; have, want = :total, data = Base.tail(have),
                               float_type = Float32)
            got = rk_jax_float32(src32, src, :kernel, (a, data...); prepare = true)
            @test !got.f64
            @test got.value ≈ got.reference rtol = 1e-5
            @test got.reference ≈ native(a, data...)
        end
        mktempdir() do dir
            paths = map(enumerate((bool, sized))) do (i, src)
                path = joinpath(dir, "module_$i.py")
                write(path, src)
                path
            end
            driver = joinpath(@__DIR__, "jax_static_declared.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $paths`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

end
