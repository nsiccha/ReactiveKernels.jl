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

function vector_check(worker, clear_vector)
    values = zeros(4)
    function call(i)
        fill!(values, Float64(i))
        ccall(clear_vector, Cvoid, (Ptr{Float64},), values)
        values
    end
    check(v, i) = v === values && all(iszero, v)
    w = merge(worker, (; call, check))
    r = trace_call(w, (; values))
    @test r.distinct.values == (read=sizeof(values), written=sizeof(values))
end

function subnormal_check(worker)
    x = [floatmin(Float64), 2floatmin(Float64)]
    # Compare bits so the comparison itself cannot flush a subnormal to zero.
    call(i) = reinterpret(UInt64, x[isodd(i) ? 1 : 2] * 0.5)
    saved = get_zero_subnormals()
    try
        for flush in (false, true)
            @test set_zero_subnormals(flush)
            expected = (call(1), call(2))
            @test iszero(expected[1]) == flush
            check(value, i) = value == expected[isodd(i) ? 1 : 2]
            r = trace_call(merge(worker, (; call, check)), (; x))
            @test r.distinct.x.read == sizeof(Float64)
            @test get_zero_subnormals() == flush
        end
    finally
        set_zero_subnormals(saved)
    end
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
    @testset "floating-point state across blocks" begin
        mktempdir() do dir
            src = joinpath(@__DIR__, "test_traffic.cpp")
            lib = joinpath(dir, "vectors.so")
            run(`c++ -std=c++17 -O2 -shared -fPIC $src -o $lib`)
            Libdl.dlopen(lib) do handle
                if ccall(Libdl.dlsym(handle, :has_avx), Bool, ())
                    vector_check(worker, Libdl.dlsym(handle, :clear_vector))
                else
                    @test_skip "AVX unavailable"
                end
            end
        end
        subnormal_check(worker)
    end
end

@testset "a stalled trace exits only its disposable process" begin
    cmd = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) -t1 $(@__FILE__) blocked`
    err = IOBuffer()
    child = run(pipeline(ignorestatus(cmd); stderr=err))
    @test child.exitcode == 124
    @test occursin("incomplete trace: native QBDI timeout", String(take!(err)))
end
