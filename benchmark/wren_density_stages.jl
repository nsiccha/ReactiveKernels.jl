# Diagnostic only: compare the translated density with direct Julia evaluation
# of the same authored arithmetic and validated categorical constructors. The
# view variant isolates column materialization; it is not a replacement model.
include("wren_announcement_models.jl")

module WrenDensityStages
using Test, Statistics, LinearAlgebra, Distributions, LogExpFunctions
using ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren
using ..WrenAnnouncementModels: mnist_batch, fixture

BLAS.set_num_threads(1)

function direct_density(f, columns)
    nonref = f.W * f.X' .+ f.b
    logits = vcat(zeros(eltype(nonref), 1, length(f.y)), nonref)
    probabilities = softmax(logits; dims=1)
    value = sum(logpdf.(Normal(), f.W)) + sum(logpdf.(Normal(), f.b))
    for i in eachindex(f.y)
        value += logpdf(Categorical(columns(probabilities, i)), f.y[i])
    end
    return value
end

copied_column(p, i) = p[:, i]
viewed_column(p, i) = view(p, :, i)

function compare(n, d, c; rounds=15, repetitions=100)
    f = fixture(n, d, c)
    saved = deepcopy(f)
    model = mnist_batch(f.X, f.y, c) | (; f.y)
    bound = from_wren(model)
    built = build_kernel(bound)
    u = unconstrain(built.layout, (; f.W, f.b))
    q = prepare_query(built, bound, :sampler)
    calls = (
        translated=() -> Base.invokelatest(q, u),
        julia_copied=() -> Base.invokelatest(direct_density, f, copied_column),
        julia_viewed=() -> Base.invokelatest(direct_density, f, viewed_column))
    values = map(call -> call(), calls)
    @test values.translated ≈ values.julia_copied rtol=1e-10
    @test values.translated ≈ values.julia_viewed rtol=1e-10
    times = [Float64[] for _ in calls]
    bytes = [Float64[] for _ in calls]
    for round in 1:rounds
        GC.gc()
        # Rotate the order so each engine occupies every position equally.
        for k in 1:length(calls)
            index = mod1(k + round - 1, length(calls))
            call = calls[index]
            trial = @timed for _ in 1:repetitions
                call()
            end
            push!(times[index], trial.time / repetitions)
            push!(bytes[index], trial.bytes / repetitions)
        end
    end
    @test f == saved
    for (i, name) in enumerate(keys(calls))
        println(join((name, n, d, c, median(times[i]), minimum(times[i]),
            maximum(times[i]), median(bytes[i])), '\t'))
    end
    flush(stdout)
end

println("engine\tn\td\tc\tmedian_s\tminimum_s\tmaximum_s\tbytes")
@testset "direct Julia density-stage controls" begin
    compare(128, 8, 4)
    compare(2048, 40, 10)
end
end
