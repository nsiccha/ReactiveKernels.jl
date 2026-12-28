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
@testset "jax_source: a dotted call around a matrix exponential" begin
    for want in (:quotient, :named, :unit, :logarithm)
        source = string(jax_source(jax_dotted_exp; have = (:A, :B), want))
        @test occursin("expm(", source)
    end
    @test !occursin("expm(", string(jax_source(jax_entry_exp; have = (:A, :B), want = :quotient)))
    A, B = [0.1 0.2; 0.3 0.4], [1.0 2.0; 3.0 4.0]
    # What Python gives is compared with `prepare`, and that with Julia.
    for (want, value) in (:quotient => B ./ exp(A), :named => B ./ exp(A), :unit => B ./ exp(A), :logarithm => log.(exp(A)))
        @test prepare(jax_dotted_exp; want)(A, B) ≈ value rtol = 1e-12
    end
    @test prepare(jax_entry_exp)(A, B) ≈ B ./ exp.(A) rtol = 1e-12
    rk_jax_test_cases([(; name = "$want", kernel, args = (A, B), have = (:A, :B), data = (), want, grad = false)
                       for (kernel, wants) in (jax_dotted_exp => (:quotient, :named, :unit, :logarithm), jax_entry_exp => (:quotient,))
                       for want in wants])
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
