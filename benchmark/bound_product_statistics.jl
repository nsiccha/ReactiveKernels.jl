# Run in RK's test environment. Report warm rebinding and repeated calls
# separately. The two designs implement the same one-hot linear map.
module BoundProductStatistics
using BenchmarkTools, Enzyme, LinearAlgebra, ReactiveKernels, SparseArrays
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal

struct Blocks <: AbstractMatrix{Float64}
    group::Vector{Int}
    k::Int
end
Base.size(X::Blocks) = (length(X.group), X.k)
Base.getindex(::Blocks, ::Int, ::Int) = error("operator entry read")
function LinearAlgebra.mul!(out::AbstractVector, X::Blocks, v::AbstractVector)
    length(v) == X.k || throw(DimensionMismatch("one coefficient per group"))
    for i in eachindex(out, X.group)
        out[i] = v[X.group[i]]
    end
    out
end
Base.:*(X::Blocks, v::AbstractVector) = mul!(similar(v, size(X, 1)), X, v)
ReactiveKernels.bound_design_product!(out, X::Blocks, v) = mul!(out, X, v)

@kernel density(X, y, beta, sigma) = begin
    mu = X * beta
    terms = plate(y, mu) do yi, mi
        normal(mi, sigma).logpdf(yi)
    end
    total = sum(terms)
    return total
end

function gradient(f, beta, db)
    fill!(db, 0.0)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
        Enzyme.Duplicated(beta, db), Enzyme.Active(0.8))
    (result[2], db, result[1][2])
end

function measure(X, y, beta, reference, enabled)
    cache = PreparationCache()
    bind() = prepare!(cache, density; bound = (; X, y), bound_statistics = enabled)
    f = bind()
    fit = filter(c -> c isa ReactiveKernels._LSStatistics, f.constants)
    db = zero(beta)
    @assert f(beta, 0.8) ≈ first(reference)
    @assert all(isapprox(a, b; rtol = 1e-10, atol = 1e-10)
                for (a, b) in zip(gradient(f, beta, db), reference))
    binding = median(@benchmark $bind() samples=5 evals=1 seconds=15)
    value = median(@benchmark $f($beta, 0.8) samples=101 seconds=1)
    reverse = median(@benchmark gradient($f, $beta, $db) samples=101 seconds=1)
    println(join((nameof(typeof(X)), size(X)..., enabled, !isempty(fit) && only(fit).usable,
        binding.time / 1e6, binding.memory, Base.summarysize(fit),
        value.time / 1e3, reverse.time / 1e3, value.memory, reverse.memory), ','))
    flush(stdout)
end

function run()
    BLAS.set_num_threads(1)
    println("design,n,k,enabled,usable,bind_ms,bind_bytes,fit_bytes,value_us,reverse_us,value_bytes,reverse_bytes")
    for n in (1_000, 10_000, 100_000), k in (2, 8, 40, 64)
        group = [mod1(i, k) for i in 1:n]
        beta, y = cos.(1:k), sin.(1:n)
        for X in (Blocks(group, k), sparse(1:n, group, ones(n), n, k))
            literal = prepare(density; bound = (; X, y), bound_statistics = false)
            reference = gradient(literal, beta, zero(beta))
            for enabled in (false, true)
                measure(X, y, beta, reference, enabled)
            end
        end
    end
end
run()
end
