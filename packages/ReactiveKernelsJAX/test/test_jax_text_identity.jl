module JAXTextIdentityTests
using ReactiveKernels, Test
include("jax_python.jl")

mode_of(t) = t.mode === :plain ? 10.0 : 20.0
@kernel symbol_field(n::Float64) = begin
    rec = (; n, mode = :plain)
    r = mode_of(rec) + n
end

@traceable function scale(t)
    # Build the string at run time, so sharing Python literals cannot make
    # an object identity check appear to work.
    label = t.prefix * "in"
    a = :other !== t.mode ? 1.0 : 0.0
    b = label === "plain" ? 2.0 : 0.0
    c = "plain" !== label ? 0.0 : 4.0
    d = t.mode === "plain" ? 0.0 : 8.0
    e = label !== :plain ? 16.0 : 0.0
    a + b + c + d + e
end
@kernel text_fields(n::Float64) = begin
    rec = (; n, mode = :plain, prefix = "pla")
    r = n * scale(rec)
end

@testset "jax_source: identity of static symbols and strings" begin
    cases = NamedTuple[]
    for (spec, slope) in ((symbol_field, 1.0), (text_fields, 31.0))
        src = jax_source(spec; want = :r)
        @test !occursin(r"\bis (?:not )?\"|\" is\b", string(src))
        native = prepare(spec; want = :r)
        for (n, way) in ((2.0, "plain"), (-0.5, "jit"))
            expected = (value = native(n), grad = slope)
            push!(cases, (; src, args = (n,), grad = true, prepare = false, way, expected))
        end
    end
    if rk_jax_available()
        results = withenv("PYTHONWARNINGS" => "error::SyntaxWarning") do
            rk_jax_evaluate_cases(cases)
        end
        for (result, case) in zip(results, cases)
            @test result == case.expected
        end
    end
end
end
