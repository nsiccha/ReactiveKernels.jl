module JAXCharTests
using ReactiveKernels, Test
include("jax_python.jl")
_rk_py(c::Char) = isvalid(c) ? "chr(" * string(UInt32(c)) * ")" :
    "np.uint32(" * string(reinterpret(UInt32, c)) * ")"

@kernel char_literal(x::Float64) = begin
    orientation = 'U'
    value = orientation == 'U' ? x^2 : -x
    return value
end
@kernel char_data(x::Float64, orientation::Char) = begin
    valid = orientation in ('L', 'U')
    upper = orientation == 'U'
    value = valid ? (upper ? x^2 : -x) : 0.0
    return value
end
@kernel char_comparisons(x::Float64, c::Char) = begin
    same = c == 'λ'
    identical = c === 'λ'
    different = c != 'λ'
    other_type = c == "λ"
    storage = c == 0xcebb0000
    equal = isequal(c, 'λ')
    value = x * (same + 2identical + 4different + 8other_type + 16storage + 32equal)
    return value
end
@kernel char_index(x::Float64, labels::Vector{Char}) = begin
    index = x > 0 ? 1 : 2
    same = labels[index] == 'λ'
    value = same ? x^2 : -x
    return value
end
@kernel char_branch(x::Float64) = begin
    selected = x > 0 ? '🙂' : 'L'
    value = selected === '🙂' ? x^2 : -x
    return value
end
@kernel char_broadcast(x::Float64, labels::Vector{Char}) = begin
    same = labels .== 0xcebb0000
    value = x * sum(same)
    return value
end

@testset "JAX character literals and host predicates" begin
    for data in (nothing, ())
        src = jax_source(char_literal; want=:value, data)
        if rk_jax_available()
            got = rk_jax_evaluate(src, :kernel, (0.4,); grad=:joint,
                prepare=data === nothing ? false : :arguments)
            @test got.value ≈ 0.16
            @test got.grad ≈ 0.8
        else
            @test_skip false
        end
    end
    for (spec, values) in ((char_data, ('L', 'U', 'X')),
            (char_comparisons, ('λ', 'L', '\0', '\'', '\\', '\$', '🙂', '\U10ffff', reinterpret(Char, 0xff000000))))
        port = spec === char_data ? :orientation : :c
        source = jax_source(spec; want=:value, data=(port,))
        native = prepare(spec; have=(:x, port), want=:value)
        @test first.(only(f for f in source.functions if f.name == "prepare_data").inputs) == [String(port)]
        if rk_jax_available()
            for c in values
                got = rk_jax_evaluate(source, :kernel, (0.4, c); grad=:joint, prepare=:arguments)
                @test got.value ≈ native(0.4, c)
                expected_grad = spec === char_data && c == 'U' ? 0.8 : native(1.0, c)
                @test got.grad ≈ expected_grad
            end
        else
            @test_skip false
        end
    end
    source = jax_source(char_index; want=:value, data=(:labels,))
    native = prepare(char_index; have=(:x, :labels), want=:value)
    if rk_jax_available()
        for labels in (['λ', 'L'], ['L', 'λ'], ['\0', 'λ'], ['🙂', 'λ'], [reinterpret(Char, 0xff000000), 'λ']), x in (-0.4, 0.4)
            got = rk_jax_evaluate(source, :kernel, (x, labels); grad=:joint, prepare=:arguments)
            @test got.value ≈ native(x, labels)
            @test got.grad ≈ (labels[x > 0 ? 1 : 2] == 'λ' ? 2x : -1)
        end
    else
        @test_skip false
    end
    if rk_jax_available()
        for float_type in (Float64, Float32), x in (-0.4, 0.4)
            source = jax_source(char_branch; want=:value, float_type)
            got = rk_jax_evaluate(source, :kernel, (x,); grad=:joint)
            @test got.value ≈ (x > 0 ? x^2 : -x) rtol=1e-6
            @test got.grad ≈ (x > 0 ? 2x : -1) rtol=1e-6
        end
        source = jax_source(char_broadcast; want=:value, data=(:labels,))
        for labels in (['λ', 'L'], ['λ'], Char[])
            got = rk_jax_evaluate(source, :kernel, (0.4, labels); grad=:joint, prepare=:arguments)
            @test iszero(got.value)
            @test iszero(got.grad)
        end
    else
        @test_skip false
    end
end
end
