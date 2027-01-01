module JAXGuardedExpmTests

using ReactiveKernels, Test
include("jax_python.jl")
include(joinpath(@__DIR__, "..", "..", "..", "examples", "jax_translations.jl"))

# The (1, 2) entry of exp([d 1; 0 0]) is expm1(d)/d, including its
# removable singularity at zero. Exercise a package mapping in a plate.
@traceable jax_exp_entry(M) = JAXTranslationExample.matrix_exponential(M)[1, 2]
@kernel jax_divided_difference(ds::Vector{Float64}, A::Matrix{Float64}, B::Matrix{Float64}) = begin
    entries = plate(ds) do d
        abs(d) < 1e-5 ? jax_exp_entry(A + d * B) : expm1(d) / d
    end
    total = sum(entries)
    return total
end

@kernel jax_builtin_exp(A::Matrix{Float64}, enabled::Bool) = begin
    total = enabled ? sum(exp(A)) : sum(A)
    return total
end

# A dotted call around `exp(A)` reads the entries of the matrix exponential, and one
# around `exp.(A)` the exponential of each entry.
@kernel jax_dotted_exp(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    e = exp(A)
    quotient = B ./ exp(A)
    named = B ./ e
    unit = B ./ (1.0 * exp(A))
    logarithm = log.(exp(A))
    both = (; quotient, named, unit, logarithm)
    return both
end
@kernel jax_entry_exp(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    quotient = B ./ exp.(A)
    return quotient
end

# Julia cannot infer the result of scaled because the global is not constant.
# The JAX translation of the multiplication has the rank of its argument, and
# the global is an input of the module.
scale = 2.0
scaled(s) = scale * s
globals_of(src) = "scale" in first.(only(src.functions).inputs) ? (; scale) : (;)
twice(s) = 2.0 * s
@kernel jax_scaled_exp(s::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    quotient = x ./ exp(scaled(s))
    total = sum(x ./ exp(scaled(s)))
    logarithm = log.(exp(scaled(s)))
    addition = log.(exp(scaled(s)) .+ exp.(y))
    softplus = log1p.(exp(scaled(-s)))
    return quotient, total, logarithm, addition, softplus
end
@kernel jax_scaled_matrix_exp(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    quotient = B ./ exp(scaled(A))
    known = B ./ exp(twice(A))
    alone = exp(scaled(A))
    logarithm = log.(exp(scaled(A)))
    return quotient, known, alone, logarithm
end

# The quotients and their slopes are representable even when exp(2s)
# rounds to zero or infinity. Include a tie in the log of a sum.
function scalar_case(s, x, y)
    e = exp(big(2s))
    q = big.(x) ./ e
    expected = (; quotient = Float64.(q), total = Float64(sum(q)), logarithm = 2s,
                 addition = Float64.(log.(e .+ exp.(big.(y)))), softplus = Float64(log1p(inv(e))))
    ((s, x, y), expected)
end
@testset "jax_source: a dotted call around an exponential of a scalar helper result" begin
    inputs = [scalar_case(-400.0, [1e-300, 2e-300, 0.0], [-800.0, -801.0]),
              scalar_case(400.0, [1e300, 0.0], [800.0, 799.0, 801.0]),
              scalar_case(-400.0, Float64[], Float64[])]
    cases = NamedTuple[]
    have = (:s, :x, :y)
    for want in keys(first(inputs)[2])
        src = jax_source(jax_scaled_exp; have, want)
        native = prepare(jax_scaled_exp; have, want)
        for (args, expected) in inputs
            value = expected[want]
            @test native(args...) ≈ value rtol = 1e-12
            push!(cases, (; want, src, args, value, grad = want === :total, prepare = false,
                          globals = globals_of(src)))
        end
    end
    if rk_jax_available()
        got = rk_jax_evaluate_cases(cases)
        @testset "$(c.want) at $(c.args)" for (c, g) in zip(cases, got)
            haskey(g, :error) && println("Python, ", c.want, ": ", g.error)
            @test haskey(g, :value) && isapprox(g.value, c.value; rtol = 1e-12)
            if c.grad
                @test haskey(g, :grad) && isapprox(g.grad, -2 * c.value; rtol = 1e-12)
            end
        end
    else
        @test_skip false
    end
end

@testset "jax_source: a dotted call around a matrix exponential" begin
    A, B = [0.1 0.2; 0.3 0.4], [1.0 2.0; 3.0 4.0]
    E = exp(2A)
    cases = [("a quotient by exp(A)", jax_dotted_exp, :quotient, B ./ exp(A)),
             ("a quotient by a name for exp(A)", jax_dotted_exp, :named, B ./ exp(A)),
             ("a quotient by 1.0 * exp(A)", jax_dotted_exp, :unit, B ./ exp(A)),
             ("the logarithm of exp(A)", jax_dotted_exp, :logarithm, log.(exp(A))),
             ("a quotient by exp.(A)", jax_entry_exp, :quotient, B ./ exp.(A)),
             ("a quotient by exp(scaled(A))", jax_scaled_matrix_exp, :quotient, B ./ E),
             ("a quotient by exp(twice(A))", jax_scaled_matrix_exp, :known, B ./ E),
             ("exp(scaled(A)) alone", jax_scaled_matrix_exp, :alone, E),
             ("the logarithm of exp(scaled(A))", jax_scaled_matrix_exp, :logarithm, log.(E))]
    sources = [jax_source(kernel; have = (:A, :B), want) for (_, kernel, want, _) in cases]
    @testset "$name" for ((name, kernel, want, value), source) in zip(cases, sources)
        @test occursin("expm(", string(source)) == (kernel !== jax_entry_exp)
        @test prepare(kernel; want)(A, B) ≈ value rtol = 1e-12
    end
    if rk_jax_available()
        got = rk_jax_evaluate_cases([(; src, args = (A, B), grad = false, prepare = false,
                                      globals = globals_of(src)) for src in sources])
        @testset "$name, in Python" for ((name, _, _, value), g) in zip(cases, got)
            haskey(g, :error) && println("Python, ", name, ": ", g.error)
            # Python prints a matrix as the list of its rows.
            @test haskey(g, :value) && isapprox(g.value, collect(eachrow(value)); rtol = 1e-12)
        end
    else
        @test_skip false
    end
end

@testset "jax_source: matrix exponential in a batched branch" begin
    builtin = jax_source(jax_builtin_exp; have = (:A, :enabled), want = :total)
    mapped = jax_source(jax_divided_difference; have = (:ds, :A, :B), want = :total)
    @test occursin("def _rk_guarded_expm(", string(builtin))
    @test occursin("def _rk_guarded_expm(", string(mapped))
    native = prepare(jax_divided_difference; have = (:ds, :A, :B), want = :total)
    ds = [-0.25, 0.0, 1e-7, 0.5]
    expected = native(ds, [0.0 1.0; 0.0 0.0], [1.0 0.0; 0.0 0.0])
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "model.py"), mapped)
            script = joinpath(@__DIR__, "jax_guarded_expm.py")
            @test rk_jax_passes(`$script $dir $expected`)
        end
    else
        @test_skip false
    end
end

end
