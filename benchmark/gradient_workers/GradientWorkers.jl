module GradientWorkers

using LinearAlgebra: BLAS
using Profile
import ReactiveKernels as RK

include("perf.jl")

# POSIX clock() counts process CPU in microseconds, including runtime threads.
process_cpu() = Sys.isunix() ? ccall(:clock, Clong, ()) : missing

function thread_cpu()
    Sys.islinux() && Sys.WORD_SIZE == 64 || return missing
    t = Ref{NTuple{2,Clong}}()
    # Linux CLOCK_THREAD_CPUTIME_ID. Do not treat an unavailable clock as zero.
    ccall(:clock_gettime, Cint, (Cint, Ref{NTuple{2,Clong}}), 3, t) == 0 || return missing
    t[][1] * 1_000_000_000 + t[][2]
end

function checked(w, result, i)
    w.check(result, i) === true || error("value, gradient or destination mismatch at call $i")
end

# Isolate warm Julia allocations from scheduler work and the other callers.
function audit(w)
    for i in 1:2
        checked(w, w.call(i), i)
    end
    allocation = map(1:4) do i
        t = @timed w.call(i)
        checked(w, t.value, i)
        (; bytes=t.bytes, allocations=Base.gc_alloc_count(t.gcstats))
    end
    (; kernel=typeof(w.kernel), ad_kernel=typeof(w.prepared.kernel), allocation)
end

# A named frame delimits actual work inside the sampled task. Never update a
# shared counter in the loop. Each caller keeps only its last borrowed result.
@noinline function drive(call::F, deadline, batch) where F
    i = 0
    local result
    while true
        for _ in 1:batch
            i += 1
            result = call(i)
        end
        time_ns() >= deadline && return (; calls=i, result)
    end
end

function run_worker(w, deadline, batch)
    thread = Threads.threadid()
    task = UInt(pointer_from_objref(current_task()))
    cpu = thread_cpu()
    start = time_ns()
    work = drive(w.call, deadline, batch)
    stop = time_ns()
    (; thread, task, start, stop, cpu_s=(thread_cpu() - cpu) / 1e9, work...)
end

# One interval encloses dispatch through join. The per-worker offsets make
# staggered starts and the last batch's overrun visible, even on a busy host.
function window(workers, duration, batch)
    rows = Vector{Any}(undef, length(workers))
    gc = Base.gc_num()
    cpu = process_cpu()
    start = time_ns()
    Threads.@threads :static for i in eachindex(workers)
        rows[i] = run_worker(workers[i], start + duration, batch)
    end
    stop = time_ns()
    cpu_end = process_cpu()
    diff = Base.GC_Diff(Base.gc_num(), gc)
    (; rows, start, stop, cpu, cpu_end, diff)
end

function summarize(workers, run, before, after)
    (; rows, start, stop, cpu, cpu_end, diff) = run
    progress = map(eachindex(rows)) do i
        r = rows[i]
        checked(workers[i], r.result, r.calls)
        (; r.thread, r.calls, r.cpu_s, start_s=(r.start - start) / 1e9,
           stop_s=(r.stop - start) / 1e9)
    end
    calls = sum(r -> r.calls, progress)
    wall_s = (stop - start) / 1e9
    cpu_s = ismissing(cpu) || cpu < 0 || cpu_end < cpu ? missing : (cpu_end - cpu) / 1e6
    overlap_s = max(0.0, minimum(r -> r.stop_s, progress) - maximum(r -> r.start_s, progress))
    (; calls, wall_s, cpu_s, calls_per_s=calls / wall_s, cpu_per_call_s=cpu_s / calls,
       cpus=cpu_s / wall_s, gc_s=diff.total_time / 1e9, collections=diff.pause,
       bytes=diff.allocd, allocations=Base.gc_alloc_count(diff), overlap_s, progress,
       before, after)
end

# Attribute only complete stacks of the corresponding task inside drive.
# Keep rejected and unresolved samples visible instead of charging them to RK.
function samples(data, frames, progress)
    owners = Dict((r.thread, r.task) => i for (i, r) in enumerate(progress))
    rows = [(; counts=Dict{Tuple{String,Bool,Union{Nothing,String},Symbol},Int}(),
             excluded=Ref(0), sleeping=Ref(0)) for _ in progress]
    other = 0
    start = 1
    for i in eachindex(data)
        Profile.is_block_end(data, i) || continue
        key = (Int(data[i - Profile.META_OFFSET_THREADID]), data[i - Profile.META_OFFSET_TASKID])
        ips = view(data, start:(i - Profile.nmeta - 2))
        start = i + 1
        worker = get(owners, key, nothing)
        if isnothing(worker)
            other += 1
            continue
        end
        row = rows[worker]
        if data[i - Profile.META_OFFSET_SLEEPSTATE] != 1
            row.sleeping[] += 1
            continue
        end
        stack = collect(Iterators.flatten(get(frames, ip, ()) for ip in ips))
        marker = findfirst(f -> f.func === :drive && endswith(String(f.file), "GradientWorkers.jl"), stack)
        if isnothing(marker)
            row.excluded[] += 1
            continue
        end
        label, memory, callee = RK._sample_info(view(stack, 1:marker))
        bucket = (label, memory, callee, first(stack).func)
        row.counts[bucket] = get(row.counts, bucket, 0) + 1
    end
    coverage = map(rows) do row
        total = sum(values(row.counts))
        (; total, excluded=row.excluded[], sleeping=row.sleeping[], row.counts)
    end
    (; coverage, other)
end

function sampled(workers, duration, batch, snapshot)
    previous = Profile.init()
    try
        Profile.init(; n=max(first(previous), 10^7), delay=0.001)
        before = snapshot()
        Profile.clear()
        Profile.@profile run = window(workers, duration, batch)
        result = summarize(workers, run, before, snapshot())
        full = Profile.is_buffer_full()
        data = Profile.fetch()
        attribution = samples(data, Profile.getdict(data), run.rows)
        (; result, full, attribution...)
    finally
        Profile.clear()
        Profile.init(previous...)
    end
end

"""
    measure(workers; seconds=1, batch=16, snapshot=()->missing, perf=false)

Run independent prepared calls. Each worker supplies `kernel`, `prepared`,
`call(i)` and `check(result, i)`. See README.md for ownership, checks and units.
Use a dedicated process. Sampling clears Julia's process-wide Profile buffer.
"""
function measure(workers::Vector; seconds=1, batch::Int=16, snapshot=()->missing, perf=false)
    1 <= length(workers) <= Threads.nthreads(:default) ||
        throw(ArgumentError("need a default Julia thread per worker"))
    isfinite(seconds) && seconds > 0 && batch > 0 ||
        throw(ArgumentError("seconds and batch must be finite and positive"))
    Profile.is_running() && error("another profile is running")
    duration = UInt64(round(Int64, seconds * 1e9))
    audit_rows = map(audit, workers)
    # Exercise the identical loop and all static workers before taking timings.
    warm = window(workers, zero(UInt64), batch)
    summarize(workers, warm, missing, missing)
    before = snapshot()
    run = window(workers, duration, batch)
    clean = summarize(workers, run, before, snapshot())
    profile = sampled(workers, duration, batch, snapshot)
    counters = perf ? counted(workers, duration, batch, snapshot) : missing
    for w in workers, i in 1:2
        checked(w, w.call(i), i)
    end
    (; threads=Threads.nthreads(:default), blas_threads=BLAS.get_num_threads(),
       audit=audit_rows, clean, profile, counters)
end

end
