# Run in a Julia process with at least two default threads. See README.md.
using LinearAlgebra, ReactiveKernels, MutatingFunctions
using ReactiveKernels.DifferentiationInterface: AutoEnzyme
import Enzyme
include("GradientWorkers.jl")

@kernel dense_energy(x::Vector{Float64}, A) = begin
    scores = A * x
    total = sum(abs2, scores)
end

function prepare_source(A)
    bound = prepare(dense_energy; have=(:x, :A), want=:total, bound=(; A))
    x = ones(size(A, 2))
    k = prepare_nonallocating(bound, x)
    prepare_ad(k, AutoEnzyme(mode=Enzyme.Reverse), x; active=:x, warm=true)
end

function independent(p, n)
    map(1:n) do _
        prepared = deepcopy(p)
        (; kernel=prepared.kernel, prepared)
    end
end

function workload(w, A, index)
    a = [Float64(index + j)/16 for j in axes(A, 2)]
    b = a .- 0.25
    g = similar(a)
    refs = map((a, b)) do x
        y = A * x
        (sum(abs2, y), 2 .* (A' * y))
    end
    call(i) = ad_value_and_gradient!(w.prepared, g, isodd(i) ? a : b)
    function check((y, grad), i)
        expected, gradient = refs[isodd(i) ? 1 : 2]
        grad === g && y ≈ expected && grad ≈ gradient
    end
    (; w.kernel, w.prepared, call, check)
end

function measure_setup(build, p, n, A)
    samples = map(1:5) do _
        trial = @timed build(p, n)
        (trial.time, trial.bytes)
    end
    sort!(samples)
    pairs = build(p, n)
    matrices = Base.IdSet{Any}()
    for w in pairs
        for t in (w.kernel.constants, ReactiveKernels._ad_hidden_operands(w.prepared))
            m = only(filter(a -> a isa Matrix && size(a) == size(A), t))
            @assert m == A && !Base.mightalias(m, A)
            push!(matrices, m)
        end
    end
    workers = [workload(w, A, i) for (i, w) in enumerate(pairs)]
    audits = map(GradientWorkers.audit, workers)
    bytes = [maximum(t -> t.bytes, a.allocation) for a in audits]
    @assert length(matrices) == (build === independent ? n : 1)
    println((; build, median_setup_s=samples[3][1], setup_bytes=samples[3][2],
             fixed_matrix_bytes=sum(sizeof, matrices), warm_bytes=bytes))
    workers
end

function trial(ws, duration)
    run = GradientWorkers.window(ws, duration, 4)
    result = GradientWorkers.summarize(ws, run, missing, missing)
    (; result.calls_per_s, result.overlap_s,
        worker_ns=[1e9*(w.stop_s - w.start_s)/w.calls for w in result.progress])
end

function compare(rows, n)
    A = [Float64(mod(i + 3*j, 13) - 6)/8 for i in 1:rows, j in 1:16]
    p = prepare_source(A)
    println((; rows, n, threads=Threads.nthreads(), blas=BLAS.get_num_threads()))
    builders = (independent, prepare_workers)
    for build in builders
        build(p, n)
    end
    work = map(build -> measure_setup(build, p, n, A), builders)
    for ws in work
        trial(ws, 100_000_000)
    end
    for repeat in 1:4, i in (isodd(repeat) ? (1, 2) : (2, 1))
        println((; repeat, build=builders[i], trial(work[i], 750_000_000)...))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    Enzyme.require_dogfood_repairs(:concurrent_gc_safepoints; requester="gradient workers")
    @assert Enzyme.dogfood_libenzyme().matches
    println((; julia=VERSION, rk=pkgversion(ReactiveKernels), enzyme=pkgversion(Enzyme),
              lib=Enzyme.dogfood_libenzyme().declared))
    for n in unique([1, Threads.nthreads()])
        compare(65536, n)
    end
end
