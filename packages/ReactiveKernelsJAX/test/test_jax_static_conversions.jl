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

@traceable pick(b, x, y) = b ? x : y
@kernel narrowed(x::Float64, y::Float32, b::Bool) = begin
    u = convert(Float32, b ? x : y)
    v = convert(typeof(y), pick(!b, y, x))
    at_floor = v <= y
    single = (u isa Float32) & (v isa Float32)
    return u, v, at_floor, single
end
# A scale can stay Float32 for an empty loop or become Float64 at the first step.
@traceable function floored_scale(y, shifts)
    value = y
    for shift in shifts
        value -= shift
    end
    value > -150.0 ? value : -150.0
end
@kernel scale(y::Float32, shifts::Vector{Float64}) = begin
    result = convert(typeof(y), floored_scale(y, shifts))
end

@kernel integer_choice(x::Float64, y::Int64, b::Bool) = begin
    value = convert(Float32, b ? x : y)
end
@traceable by_type(x::Float32) = x
@traceable by_type(x::Float64) = -x
@kernel dispatched(x::Float64, y::Float32, b::Bool) = begin
    value = convert(Float32, by_type(b ? x : y))
end
@traceable function computed(x, y, b)
    t = b ? x : y
    for i in 1:2
        t += 1f0
    end
    t >= 0 ? t : y
end
@kernel after_arithmetic(x::Float64, y::Float32, b::Bool) = begin
    value = convert(Float32, computed(x, y, b))
end

@testset "a final cast cannot recover lost precision or dispatch" begin
    # This integer is just above a Float32 midpoint. Float64 loses the last bit.
    n = Int64(2)^54 + 2^30 + 1
    @test Float32(n) != Float32(Float64(n))
    # Each addition rounds down in Float32. In Float64 the two units accumulate.
    @test computed(1.0, Float32(2^24), false) != Float32(2^24 + 2)
    for spec in (integer_choice, dispatched, after_arithmetic)
        @test_throws JAXEmissionError jax_source(spec; have = (:x, :y, :b), want = :value)
    end
end

@kernel ragged(a, rows) = begin
    parts = plate(rows, Ref(a)) do row, scale
        sum(ifelse.(isnan.(row), oftype(scale, 0), min.(zero(scale), row))) * scale
    end
    y = sum(parts)
end

@testset "jax_source: static and branch-dependent conversions under JIT" begin
    mktempdir() do dir
        expected = String[]
        ports = (; have = (:x, :y, :b), want = (:u, :v, :at_floor, :single))
        choose = prepare(narrowed; ports...)
        floor = -150f0
        choices = String[]
        # Rounding before the comparison decides whether the first value hits the floor.
        for b in (true, false), fraction in (0.25, 0.75)
            x = Float64(floor) + fraction * eps(floor)
            u, v, at_floor, single = choose(x, floor, b)
            @test u === v === Float32(b ? x : floor)
            @test single && at_floor == (v <= floor)
            push!(choices, _rk_py_input((x, floor, b, u, at_floor)))
        end
        scale_ports = (; have = (:y, :shifts), want = :result)
        native_scale = prepare(scale; scale_ports...)
        for n in (0, 1, 2, 19)
            @test native_scale(-148f0, ones(n)) === max(-148f0 - n, floor)
        end
        for T in (Float32, Float64)
            write(joinpath(dir, "narrowed_$T.py"), jax_source(narrowed; ports..., float_type = T))
            write(joinpath(dir, "scale_$T.py"), jax_source(scale; scale_ports..., float_type = T))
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
        write(joinpath(dir, "expected.py"), "import numpy as np\nCASES = [" * join(expected, ",\n") *
              "]\nCHOICES = [" * join(choices, ",\n") * "]\n")
        if rk_jax_available()
            driver = joinpath(@__DIR__, "jax_static_conversions.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end
end
