module JAXCheckedConversionTests
using ReactiveKernels, Test, Enzyme
include("jax_python.jl")

const cases = ((Int8, [-128., 0., 127.], [-129., 128.]),
               (UInt8, [0., 1., 255.], [-1., 256.]),
               (Int64, [0., -2.0^63, prevfloat(2.0^63)], [2.0^63]),
               (UInt64, [0., 1., prevfloat(2.0^64)], [-1., 2.0^64]),
               (Bool, [0., 1.], [-1., 2.]))
for (T, _, _) in cases
    store = Symbol(:store_, T)
    @eval @traceable function $store(x)
        a = zeros($T, 1)
        a[1] = x
        sum(a)
    end
    for (form, expr) in ((:scalar, :($T(x))), (:convert, :(convert($T, x))),
                         (:broadcast, :(sum($T.([x])))), (:store, :($store(x))))
        name = Symbol(T, :_, form)
        @eval @kernel $name(s::Float64, x::Float64) = begin
            converted = $expr
            total = s * converted
            return total
        end
    end
end
@kernel row_ints(s::Float64, rows::Vector{Vector{Float64}}) = begin
    parts = plate(rows, Ref(s)) do row, a
        a * sum(Int.(row))
    end
    total = sum(parts)
    return total
end
@kernel lazy_ints(s::Float64, x::Vector{Float64}) = begin
    parts = plate(x, Ref(s)) do v, a
        v >= 0 ? a * Int(v) : 0.0
    end
    total = sum(parts)
    return total
end
@kernel default_pair(x::Float64) = begin
    a = 2x
    b = x * x
    return a, b
end
@kernel bool_integer(s::Float64, x::Int64) = begin
    total = s * Bool(x)
    return total
end
@kernel small_integer(s::Float64, x::Int64) = begin
    total = s * UInt8(x)
    return total
end
@kernel signed_integer(s::Float64, x::UInt64) = begin
    total = s * Int64(x)
    return total
end

@testset "checked device conversions and declared default WANT" begin
    mktempdir() do dir
        records = String[]
        for (T, valid, bad) in cases, form in (:scalar, :convert, :broadcast, :store)
            name = Symbol(T, :_, form)
            spec = getfield(@__MODULE__, name)
            native = prepare(spec; want=:total)
            src = jax_source(spec; functions=(kernel=:total, converted=:converted))
            write(joinpath(dir, string(name, ".py")), src)
            grads = Float64[]
            vals = Float64[]
            for x in valid
                push!(vals, native(1.7, x))
                g = Enzyme.autodiff(Reverse, native, Active, Active(1.7), Const(x))[1][1]
                push!(grads, g)
                @test g == Float64(T(x))
            end
            invalid = [bad; 2.5; NaN; Inf; -Inf]
            for x in invalid
                @test_throws InexactError native(1.7, x)
            end
            push!(records, "(" * join((_rk_py(string(name)), _rk_py(valid), _rk_py(vals),
                                       _rk_py(grads), _rk_py(invalid)), ", ") * ")")
        end
        write(joinpath(dir, "cases.py"), "CASES = [" * join(records, ",\n") * "]\n")
        for (name, spec) in ((:rows, row_ints), (:lazy, lazy_ints))
            write(joinpath(dir, string(name, ".py")), jax_source(spec; want=:total))
        end
        scalar = getfield(@__MODULE__, :Int64_scalar)
        @test string(jax_source(scalar)) == string(jax_source(scalar; want=(:total,)))
        @test string(jax_source(default_pair; name=:pair)) ==
              string(jax_source(default_pair; name=:pair, want=(:a,:b)))
        write(joinpath(dir,"default.py"), jax_source(scalar))
        write(joinpath(dir,"pair.py"), jax_source(default_pair; name=:pair))
        @test_throws ArgumentError jax_source(scalar; want=:total, functions=(f=:total,))
        @test prepare(row_ints)(1.7, [Float64[], [1.,2.], [3.]]) ≈ 10.2
        @test prepare(lazy_ints)(1.7, [-2.5, 1., 2.]) ≈ 5.1
        for (spec, data, expected) in ((row_ints, [Float64[], [1.,2.], [3.]], 6.),
                                       (lazy_ints, [-2.5, 1., 2.], 3.))
            @test Enzyme.autodiff(Reverse, prepare(spec), Active,
                                 Active(1.7), Const(data))[1][1] == expected
        end
        for (name, spec, good, bad) in ((:bool_integer, bool_integer, 1, 2),
                (:small_integer, small_integer, 255, -1),
                (:signed_integer, signed_integer, UInt64(3), UInt64(typemax(Int64)) + 1))
            native = prepare(spec)
            @test native(1.7, good) ≈ 1.7 * good
            @test_throws InexactError native(1.7, bad)
            write(joinpath(dir, string(name, ".py")), jax_source(spec; want=:total))
        end
        if rk_jax_available()
            driver = joinpath(@__DIR__, "jax_checked_conversions.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end
end
