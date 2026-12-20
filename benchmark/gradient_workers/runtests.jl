using Test, Profile
include("example.jl")
const GW = GradientWorkers

@testset "worker coverage and missing counters" begin
    # A busy caller, a sleeping task, an unrelated task on the same thread,
    # an unresolvable stack, and a worker with no samples.
    block(t, task, ip, state=1) = UInt[ip, 2, t, task, 1, state, 0, 0]
    data = vcat(block(1, 21, 1), block(2, 22, 1), block(2, 22, 1, 2),
                block(1, 99, 1), UInt[3, 1, 21, 1, 1, 0, 0])
    frame = Base.StackTraces.StackFrame
    frames = Dict(UInt(1) => [frame(:work, Symbol("rk:reduce"), 1)],
                  UInt(2) => [frame(:drive, Symbol("GradientWorkers.jl"), 1)])
    progress = [(thread=i, task=UInt(20 + i)) for i in 1:3]
    s = GW.samples(data, frames, progress)
    @test [r.total for r in s.coverage] == [1, 1, 0]
    @test first(only(keys(s.coverage[2].counts))) == "reduce"
    @test s.coverage[1].excluded == s.coverage[2].sleeping == s.other == 1
    @test isempty(s.coverage[3].counts)
    previous = Profile.init()
    broken = (; call=i -> error("worker failed"))
    @test_throws CompositeException GW.sampled([broken], UInt(1), 1, () -> missing)
    @test !Profile.is_running() && Profile.init() == previous
    kept = UInt[]
    ReactiveKernels._append_running_samples!(kept, data, 1)
    @test Profile.get_thread_ids(kept) == [1]

    raw = """
    julia-112;98;;instructions:u;12;100.00;;
    julia-12;12;;instructions:u;18;75.00;;
    julia-12;<not counted>;;cycles:u;0;0.00;;
    julia-12;<not supported>;;cache-misses:u;0;0.00;;
    """
    counts = GW.event_counts(raw, 12, 3).counts
    @test counts["instructions:u"] == (count=12, per_call=4.0, running_pct=75.0)
    @test ismissing(counts["cycles:u"]) && ismissing(counts["cache-misses:u"])
    @test all(ismissing, values(GW.event_counts(raw, 7, 3).counts))
    withenv("PATH"=>"") do
        @test ismissing(GW.counted([], 1, 1, nothing).events)
    end
end

function check_window(w, n)
    @test w.calls == sum(r.calls for r in w.progress)
    @test w.calls_per_s ≈ w.calls / w.wall_s
    @test ismissing(w.cpu_s) || w.cpu_s ≈ w.cpu_per_call_s * w.calls
    @test length(unique(r.thread for r in w.progress)) == n
    @test all(r -> r.calls > 0 && 0 <= r.start_s < r.stop_s <= w.wall_s, w.progress)
    @test w.gc_s >= 0 && w.collections >= 0
end

setup()
@testset "in-place gradient with and without a redundant copy" begin
    n = min(Threads.nthreads(:default), 4)
    for extra_copy in (false, true)
        workers = [toy(i, 32768, extra_copy) for i in 1:n]
        w = first(workers)
        @test length(unique(objectid(x) for r in workers for x in (r.a, r.b, r.g))) == 3n
        @test_throws ErrorException GW.checked(w, (NaN, w.g), 1)
        @test_throws ErrorException GW.checked(w, (sum(abs2, w.a), 2 .* w.a), 1)
        @test_throws ErrorException GW.checked(w, (sum(abs2, w.a), fill!(w.g, 0.0)), 1)
        @test_throws ArgumentError GW.measure(workers; batch=0)
        @test_throws ArgumentError GW.measure(workers; seconds=Inf)
        @test_throws ArgumentError GW.measure(empty(workers))
        if !extra_copy
            owned = ad_cost_profile(w.prepared, w.a; seconds=0.01, threshold=Inf)
            @test owned.gradient_bytes >= sizeof(w.g)
            println("owned bytes=", owned.gradient_bytes)
        end
        previous = Profile.init()
        result = GW.measure(workers; seconds=0.35, snapshot=pools, perf=true)
        println((; n, extra_copy, w.copy_cost))
        @test Profile.init() == previous
        @test !Profile.is_running()
        report(result)
        @test result.blas_threads == 1
        for a in result.audit
            @test a.kernel <: NonAllocatingKernel && a.ad_kernel <: NonAllocatingKernel
            @test all(t -> t.bytes == t.allocations == 0, a.allocation)
        end
        bytes = extra_copy ? sizeof(w.g) : 0
        @test w.copy_cost == (retained_bytes=bytes, read_per_call=bytes, written_per_call=bytes)
        check_window(result.clean, n)
        check_window(result.profile.result, n)
        @test length(result.profile.coverage) == n
        @test all(r -> sum(values(r.counts)) == r.total, result.profile.coverage)
        if !ismissing(result.counters.result)
            check_window(result.counters.result, n)
            @test length(unique(r.tid for r in result.counters.events)) == n
        else
            @test !isnothing(result.counters.reason)
        end
    end
end
