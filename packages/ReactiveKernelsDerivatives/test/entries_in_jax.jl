module EntriesInJAX
# A gradient that adds to single entries of its input, such as that of `q[1]`, printed for JAX. Values and
# slopes are those of the prepared Julia kernel. Set `RK_JAX_PYTHON` to run the modules.
using Test, ReactiveKernels, ReactiveKernelsDerivatives, ReactiveKernelsJAX
using ReactiveKernels: jax_source
isdefined(@__MODULE__, :rk_jax_evaluate_cases) || include("../../ReactiveKernelsJAX/test/jax_python.jl")

@kernel one_entry(q::Vector{Float64}, y::Vector{Float64}) = begin lp::Float64 = -sum(abs2, y .- q[1]) / 2 end
@kernel two_entries(q::Vector{Float64}, y::Vector{Float64}) = begin
    mu, sigma = q[1], exp(q[2])
    lp::Float64 = -sum(abs2, (y .- mu) ./ sigma) / 2 - length(y) * log(sigma) - mu^2 / 2
end
@kernel branch_of_entries(q::Vector{Float64}, y::Vector{Float64}) = begin
    s = q[1] > 0 ? q[1] + q[2] : q[2]^2
    lp::Float64 = -sum(abs2, y .- s) / 2 - q[3]^2
end
@kernel range_of_entries(q::Vector{Float64}, y::Vector{Float64}) = begin lp::Float64 = -sum(abs2, y[1:2] .- q[2:3]) - q[1]^2 end
@kernel groups(q::Vector{Float64}, y::Vector{Float64}, group::Vector{Int}) = begin
    mu = q[1]
    z = q[2:4]
    @plate for i in eachindex(y)
        l[i] = -(y[i] - mu - z[group[i]])^2 / 2
    end
    lp::Float64 = sum(l)
end
@kernel gathered(q::Vector{Float64}, y::Vector{Float64}, group::Vector{Int}) = begin lp::Float64 = -sum(abs2, y .- q[group]) / 2 + q[4] end
# As the models of RKPPL and BRM read the effect of a group.
@kernel read_as_a_model(q::Vector{Float64}, y::Vector{Float64}, group::Vector{Int}) = begin
    effect = ReactiveKernels._readonly_gather(view(q, 2:4), group)
    l = plate(effect, y) do e, yi
        -(yi - e)^2 / 2
    end
    lp::Float64 = sum(l) - q[1]^2 + sum(ReactiveKernels._readonly_gather(q, group))
end
@kernel guarded_cells(q::Vector{Float64}, y::Vector{Float64}, group::Vector{Int}) = begin
    @plate for i in eachindex(y)
        l[i] = y[i] > 0 ? -(y[i] - q[group[i]])^2 : y[i] * q[4]
    end
    lp::Float64 = sum(l) - q[1]^2
end
# `y / exp(q)` is a number where `exp(q)` alone is infinite.
@kernel far_out(q::Vector{Float64}, y::Vector{Float64}) = begin
    lp::Float64 = sum(y ./ exp.(q))
end
@kernel entry_or_failure(q::Vector{Float64}, y::Vector{Float64}) = begin
    s = q[1] > 0 ? q[1] : throw(DomainError(q[1], "negative"))
    lp::Float64 = s * y[1] + q[2]
end
@kernel entries_of_a_matrix(A::Matrix{Float64}, y::Vector{Float64}) = begin lp::Float64 = -sum(abs2, y[1:2] .- A[:, 1]) + A[2, 2] * A[1, 2] - sum(abs2, A[1, :]) end

const Q, Y, GROUP = [0.3, -0.2, 0.7, 1.1], [0.5, 1.5, -1.0, 2.0, 0.1], [3, 1, 3, 2, 3]
const CASES = ((one_entry, :q, (Q, Y)), (two_entries, :q, (Q, Y)), (branch_of_entries, :q, (Q, Y)), (branch_of_entries, :q, (-Q, Y)), (range_of_entries, :q, (Q, Y)),
    (groups, :q, (Q, Y, GROUP)), (gathered, :q, (Q, Float64[], Int[])), (gathered, :q, (Q, Y, GROUP)), (read_as_a_model, :q, (Q, Y, GROUP)), (guarded_cells, :q, (Q, Y, GROUP)),
    (far_out, (:q, :y), ([800.0, 801.0], [1e300, 2e300])), (entry_or_failure, :q, (Q, Y)), (entries_of_a_matrix, :A, ([0.5 -0.3; 1.2 0.8], Y)))

# A matrix comes back from Python as a list of its rows.
row_by_row(x) = x isa Number ? [x] : reduce(vcat, map(row_by_row, x); init = Float64[])

@testset "slopes of single entries in JAX" begin
    gradients = [gradient_kernel(k; active) for (k, active, _) in CASES]
    wants = [(:lp, Symbol.(active isa Symbol ? (active,) : active, :_bar)...) for (_, active, _) in CASES]
    sources = [jax_source(g; want) for (g, want) in zip(gradients, wants)]
    @test all(source -> !isempty(string(source)), sources)
    if rk_jax_available()
        there = rk_jax_evaluate_cases([(; src, args, grad = false, prepare = false) for (src, (_, _, args)) in zip(sources, CASES)])
        failing = sources[findfirst(c -> c[1] === entry_or_failure, CASES)]
        @test occursin("negative", rk_jax_evaluate_cases([(; src = failing, args = (-Q, Y), grad = false, prepare = false)])[1].error)
        @testset "case $i, `$(join(want[2:end], "`, `"))`" for (i, (g, want, (_, _, args), answer)) in enumerate(zip(gradients, wants, CASES, there))
            lp, slopes... = prepare(g; want)(args...)
            @test answer.value[1] ≈ lp rtol = 1e-12
            @test all(isapprox(row_by_row(a), vec(permutedims(b)); rtol = 1e-12) for (a, b) in zip(answer.value[2:end], slopes))
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end
end
