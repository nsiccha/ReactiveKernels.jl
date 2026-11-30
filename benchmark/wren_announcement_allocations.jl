# Diagnose allocation sites in the unchanged announcement models. This is
# separate from the matched timing harness; profiling is not a timing result.
isdefined(@__MODULE__, :WrenAnnouncementModels) || include("wren_announcement_models.jl")

module WrenAnnouncementAllocations
using Profile, ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren
using ..WrenAnnouncementModels: mnist_batch, mnist_manual, fixture

function inspect_allocations(constructor; n=2048, d=40, c=10)
    f = fixture(n, d, c)
    model = constructor(f.X, f.y, c) | (; f.y)
    bound = from_wren(model)
    built = build_kernel(bound)
    u = unconstrain(built.layout, (; f.W, f.b))
    q = prepare_query(built, bound, :sampler)
    call = () -> Base.invokelatest(q, u)
    call(); call()
    bytes = @allocated call()
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate=1.0 call()
    groups = Dict{Tuple{String,String},Tuple{Int,Int}}()
    for allocation in Profile.Allocs.fetch().allocs
        frames = filter(allocation.stacktrace) do frame
            occursin("ReactiveKernels", string(frame.file)) &&
                !occursin("wren_announcement_allocations.jl", string(frame.file))
        end
        site = join((string(frame.func, " at ", frame.file, ':', frame.line)
            for frame in first(frames, min(3, length(frames)))), " <- ")
        key = (string(allocation.type), site)
        count, total = get(groups, key, (0, 0))
        groups[key] = (count + 1, total + allocation.size)
    end
    println("ALLOCATION_PROFILE model=", nameof(constructor), " n=", n,
        " d=", d, " c=", c, " total_bytes=", bytes)
    for (key, (count, total)) in first(sort!(collect(groups); by=x -> last(x)[2], rev=true),
            min(20, length(groups)))
        println(total, '\t', count, '\t', first(key), '\t', last(key))
    end
    destination = get(ENV, "WREN_ALLOCATION_ARTIFACTS", "")
    if !isempty(destination)
        mkpath(destination)
        open(joinpath(destination, string(nameof(constructor), "-kernel.txt")), "w") do io
            show(io, MIME"text/plain"(), kernel_expr(bound, built.layout))
            println(io)
        end
    end
    return (; bound, built, q, u, bytes, groups)
end

const RESULTS = [inspect_allocations(constructor) for constructor in (mnist_batch, mnist_manual)]
end
