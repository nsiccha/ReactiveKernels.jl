module JAXStaticConversionTests
using ReactiveKernels, Test
include("jax_python.jl")

# The reported expression fails only when its typed constant meets a traced
# value: the conversion must not claim to be static while emitting JAX code.
@kernel typed_inf(x) = begin
    y = ifelse(isnan(x), oftype(x, -Inf), min(zero(x), x))
end
@kernel ordinary(x) = begin
    y = min(zero(x), x)
end
@kernel direct(x) = begin
    y = oftype(x, -Inf)
end
@kernel finite(x) = begin
    y = ifelse(x < zero(x), oftype(x, 1.25), x)
end
@traceable function converted_guard(x)
    threshold::Float32 = 1.25
    isfinite(threshold) || throw(ArgumentError("threshold must be finite"))
    x + threshold
end
@kernel guarded(x) = begin
    y = converted_guard(x)
end
@kernel runtime(x) = begin
    y = convert(Float32, x)
end
@kernel ragged(a, rows) = begin
    parts = plate(rows, Ref(a)) do row, scale
        sum(ifelse.(isnan.(row), oftype(scale, 0), min.(zero(scale), row))) * scale
    end
    y = sum(parts)
end

@testset "jax_source: static conversions stay static under JIT" begin
    mktempdir() do dir
        expected = String[]
        for T in (Float32, Float64)
            for (name, spec) in ((:typed_inf, typed_inf), (:ordinary, ordinary),
                                 (:direct, direct), (:finite, finite), (:guarded, guarded),
                                 (:runtime, runtime))
                src = jax_source(spec; have = (:x,), want = :y, types = (; x = T), float_type = T)
                write(joinpath(dir, "$(name)_$T.py"), src)
                native = prepare(spec; have = (:x,), want = :y)
                xs = name === :guarded || name === :runtime ? T[-1, 2] : T[-1, 2, NaN]
                values = [native(x) for x in xs]
                @test all(v -> v isa (name === :runtime ? Float32 : T), values)
                push!(expected, "('$name', '$T', " * _rk_py(xs) * ", " * _rk_py(values) * ")")
            end
            native = prepare(ragged; have = (:a, :rows), want = :y)
            bindings = (Vector{T}[], [T[]], [T[], T[-1, 2], T[-3]],
                        [T[-1, 2, -3] for _ in 1:19])
            source = jax_source(ragged; have = (:a, :rows), want = :y,
                types = (a = T, rows = Vector{Vector{T}}), data = (; rows = first(bindings)), float_type = T)
            write(joinpath(dir, "ragged_$T.py"), source)
            for rows in bindings
                @test string(source) == string(jax_source(ragged; have = (:a, :rows), want = :y,
                    types = (a = T, rows = Vector{Vector{T}}), data = (; rows), float_type = T))
                @test native(T(2), rows) == 2sum(sum(min(zero(T), x) for x in row; init = zero(T))
                                               for row in rows; init = zero(T))
            end
        end
        write(joinpath(dir, "expected.py"), "CASES = [" * join(expected, ",\n") * "]\n")
        if rk_jax_available()
            driver = joinpath(@__DIR__, "jax_static_conversions.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end
end
