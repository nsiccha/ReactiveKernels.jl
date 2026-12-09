# Standalone or selected as family H in probe_families.jl.
using Chairmarks, LinearAlgebra, MutatingFunctions, Printf, Random, ReactiveKernels
BLAS.set_num_threads(1)

const CHOLESKY_PROBE = @kernel structured_cholesky(A) = begin
    factor = cholesky(A)
end

function measure_cholesky(variant, A, filter)
    name = "$variant $(nameof(typeof(A))) $(eltype(A)) $(size(A, 1))"
    occursin(filter, name) || return
    prepared = prepare_nonallocating(CHOLESKY_PROBE, A; want=:factor)
    first = prepared(A)
    @assert first.U == cholesky(A).U
    reuses = prepared(A).factors === first.factors
    plain = @b cholesky($A) seconds=0.25
    buffered = @b $prepared($A) seconds=0.25
    @printf("%-30s %10.1f %8d %10.1f %8d %s\n",
            name, plain.time * 1e9, plain.bytes,
            buffered.time * 1e9, buffered.bytes, reuses)
end

function probe_structured_cholesky(filter=r"")
    println("variant wrapper type size        Julia ns    bytes      RK ns    bytes reuses factor")
    for n in (4, 32, 128), T in (Float32, Float64)
        x = randn(MersenneTwister(23), T, n, n)
        covariance = x' * x + n * I
        measure_cholesky("H0", Symmetric(covariance), filter)
        measure_cholesky("H1", Hermitian(covariance), filter)
        z = complex.(x, randn(MersenneTwister(42), T, n, n))
        measure_cholesky("H2", Hermitian(z' * z + n * I), filter)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    probe_structured_cholesky(isempty(ARGS) ? r"" : Regex(only(ARGS)))
end
