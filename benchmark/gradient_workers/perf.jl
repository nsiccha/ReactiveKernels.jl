# Optional Linux perf stat. Attach only to the OS threads of the static
# workers, without inheritance. perf owns event selection and scaling.
const EVENTS = ("instructions:u", "cycles:u", "cache-misses:u")

function event_counts(raw, tid, calls)
    counts = Dict{String,Any}(event => missing for event in EVENTS)
    for line in eachline(IOBuffer(raw))
        fields = split(line, ';')
        length(fields) >= 6 && endswith(fields[1], "-$tid") || continue
        event = strip(fields[4])
        haskey(counts, event) || continue
        count = tryparse(Int, strip(fields[2]))
        fraction = tryparse(Float64, strip(fields[6]))
        # "<not counted>", "<not supported>" and absent events stay missing.
        if !isnothing(count) && count >= 0 && !isnothing(fraction) && 0 < fraction <= 100
            counts[event] = (; count, per_call=count / calls, running_pct=fraction)
        end
    end
    (; tid, counts)
end

function command_ack(p, command)
    try
        println(p, command)
        flush(p)
        # Some versions NUL-terminate the previous acknowledgement.
        strip(readline(p), '\0') == "ack"
    catch err
        err isa Base.IOError || rethrow()
        false
    end
end

function counted(workers, duration, batch, snapshot)
    unavailable(reason) = (; reason, result=missing, events=missing)
    Sys.islinux() || return unavailable("perf stat requires Linux")
    perf = Sys.which("perf")
    isnothing(perf) && return unavailable("perf executable missing")
    islink("/proc/thread-self") || return unavailable("no /proc/thread-self")
    ids = Vector{Tuple{Int,Int}}(undef, length(workers))
    Threads.@threads :static for i in eachindex(workers)
        ids[i] = (Threads.threadid(), parse(Int, basename(readlink("/proc/thread-self"))))
    end
    tids = join(last.(ids), ',')
    events = join(EVENTS, ',')
    timeout = 10000 + ceil(Int, duration / 1e6)
    cmd = `$perf stat -D -1 --control=fd:0,1 --timeout $timeout -i --per-thread
           --no-big-num -x ';' -e $events -t $tids`
    mktemp() do _, log
        p = try
            open(pipeline(addenv(cmd, "LC_ALL"=>"C"), stderr=log), "r+")
        catch err
            err isa Base.IOError || rethrow()
            return unavailable(sprint(showerror, err))
        end
        local run, enabled, disabled, before, after
        try
            before = snapshot()
            # Warm the acknowledgement path with counting still off.
            enabled = command_ack(p, "disable") && command_ack(p, "enable")
            if enabled
                run = window(workers, duration, batch)
                disabled = command_ack(p, "disable")
                after = snapshot()
            end
        finally
            # Finish just this child. Its own timeout also bounds a lost ack.
            process_running(p) && kill(p, Base.SIGINT)
            wait(p)
            close(p.in)
            close(p.out)
        end
        raw = read(seekstart(log), String)
        enabled || return unavailable("perf enable failed: $raw")
        result = summarize(workers, run, before, after)
        disabled || return unavailable("perf disable failed: $raw")
        readings = map(ids, result.progress) do (thread, tid), r
            thread == r.thread || error("worker assignment changed between perf setup and run")
            event_counts(raw, tid, r.calls)
        end
        (; reason=nothing, result, events=readings, raw)
    end
end
