# Optional regression tests. Use the same environment and helper as traffic.jl.
using Test
include("traffic.jl")

@kernel grouped_energy(x::Vector{Float64}, groups::Vector{Vector{Int}}) = begin
    subtotals = plate(groups) do indices
        terms = plate(indices) do j
            abs2(x[j])
        end
        sum(terms)
    end
    total = sum(subtotals)
    return total
end

function nested_calls()
    groups = [collect(1:3), [4], collect(5:65)]
    a = collect(1.0:65)
    b = 1 .- a
    kernel = prepare_nonallocating(grouped_energy, a; bound=(; groups))
    ad = prepare_ad(kernel, AutoEnzyme(mode=Enzyme.Reverse), a;
                    active=:x, ad_allocations=:error)
    g, dst = similar(a), fill(NaN, size(a))
    plain = calls(kernel, ad, a, b, g, nothing)
    copying = calls(kernel, ad, a, b, g, dst)
    buffers = (; x=a, g, dst)
    before = trace_call(plain, buffers)
    @test before.distinct.x.read == before.distinct.g.written == sizeof(a)
    @test before.by_buffer.dst == (read=0, written=0) && all(isnan, dst)
    extra = trace_call(copying, buffers)
    @test extra.distinct.dst.written == sizeof(g)
    @test extra.by_buffer.g.read >= before.by_buffer.g.read + sizeof(g)
    @test dst == g == 2 .* a
    after = trace_call(plain, buffers)
    @test after.by_buffer == before.by_buffer && after.distinct == before.distinct
    for r in (before, extra, after)
        @test all(t -> t.bytes == t.allocations == 0, r.allocation)
    end
    plain
end

# These calls go through libc even when the Julia heap audit reports zero.
function allocation_call(n, i)
    p = Ptr{UInt8}(Libc.malloc(n))
    p == C_NULL && error("native allocation failed")
    unsafe_store!(p, UInt8(i))
    value = unsafe_load(p)
    Libc.free(p)
    value
end

function blocked()
    ccall(:sleep, Cuint, (Cuint,), 10)
    UInt(1)
end

if ARGS == ["blocked"]
    # Exercise the native guard without stalling the untraced warm calls.
    callback = @cfunction(blocked, UInt, ())
    ccall(load_traffic(), Cint, (Ptr{Cvoid}, Ptr{UInt}, Csize_t, Ptr{UInt}, Cint),
          callback, C_NULL, 0, zeros(UInt, 2), 1)
    error("blocked trace returned")
end

setup()
@testset "nested serial gradient and native allocator" begin
    worker = nested_calls()
    for n in (16, 32_000)
        w = merge(worker, (; call=i -> allocation_call(n, i), check=(v, i) -> v == i))
        r = trace_call(w, (;))
        @test r.observed.read > 0 && r.observed.written > 0
    end
    withenv("RK_TRAFFIC_TIMEOUT_SECONDS"=>"0") do
        @test_throws ArgumentError trace_call(worker, (;))
    end
end

@testset "a stalled trace exits only its disposable process" begin
    cmd = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) -t1 $(@__FILE__) blocked`
    err = IOBuffer()
    child = run(pipeline(ignorestatus(cmd); stderr=err))
    @test child.exitcode == 124
    @test occursin("incomplete trace: native QBDI timeout", String(take!(err)))
end
