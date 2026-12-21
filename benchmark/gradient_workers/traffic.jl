# Optional, single-caller experiment. See README.md for the build and CPU target.
include("example.jl")
import Libdl

const traffic_lib = get(ENV, "RK_TRAFFIC_LIB", "")

# QBDI and its callbacks allocate, even while tracing malloc itself. Keep
# the helper and all its dependencies in a separate glibc link namespace.
# Reuse that namespace across sequential traces in this disposable process.
const traffic_entry = Ref{Ptr{Cvoid}}(C_NULL)
function load_traffic()
    traffic_entry[] != C_NULL && return traffic_entry[]
    # Native Linux x86-64 LM_ID_NEWLM, RTLD_NOW | RTLD_LOCAL. Libdl's
    # portable flag values are different from the native ones.
    handle = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), -1, abspath(traffic_lib), 2)
    if handle == C_NULL
        reason = ccall(:dlerror, Cstring, ())
        error("cannot isolate QBDI: ", reason == C_NULL ? "dlmopen failed" : unsafe_string(reason))
    end
    # Older helpers can return success with stale vector elements.
    entry = Libdl.dlsym_e(handle, :gradient_traffic_bounded_v2)
    entry == C_NULL && error("rebuild RK_TRAFFIC_LIB from the matching traffic.cpp")
    traffic_entry[] = entry
end

# Only use a disposable process. The native deadline exits it on a stall.
function trace_call(w, buffers::NamedTuple)
    Sys.islinux() && Sys.ARCH === :x86_64 || error("this recipe uses Linux x86-64")
    isinteractive() && error("run the trace in a disposable noninteractive process")
    Threads.nthreads() == BLAS.get_num_threads() == 1 || error("use one caller and serial BLAS")
    isfile(traffic_lib) || error("set RK_TRAFFIC_LIB to the built traffic helper")
    timeout = tryparse(Cint, get(ENV, "RK_TRAFFIC_TIMEOUT_SECONDS", "120"))
    !isnothing(timeout) && timeout > 0 || throw(ArgumentError(
        "RK_TRAFFIC_TIMEOUT_SECONDS must be a positive 32-bit integer"))
    all(x -> x isa Array && isbitstype(eltype(x)), buffers) ||
        throw(ArgumentError("name the dense backing arrays with isbits elements"))

    trace = load_traffic()
    audit = GradientWorkers.audit(w)
    result = Ref(w.call(1))
    function invoke()
        try
            result[] = w.call(1)
            return UInt(1)
        catch
            return UInt(0) # never propagate a Julia exception across the C boundary
        end
    end
    callback = @cfunction($invoke, UInt, ())
    # Compile and check the same entry point, then change the borrowed
    # result so the traced call must actually write it back.
    GC.@preserve callback begin
        entry = Base.unsafe_convert(Ptr{Cvoid}, callback)
        ccall(entry, UInt, ()) == 1 || error("warm callback failed")
    end
    GradientWorkers.checked(w, result[], 1)
    GradientWorkers.checked(w, w.call(2), 2)
    n = length(buffers)
    counts = zeros(UInt, 2, 1 + 2n)
    status = GC.@preserve buffers begin
        bounds = UInt[b for x in buffers for b in (UInt(pointer(x)), UInt(pointer(x)) + sizeof(x))]
        ccall(trace, Cint, (Ptr{Cvoid}, Ptr{UInt}, Csize_t, Ptr{UInt}, Cint),
              callback, bounds, n, counts, timeout)
    end
    status == 1 && throw(ArgumentError("name overlapping storage only once"))
    status == 2 && error("QBDI could not start recording")
    status == 3 && error("traced callback failed to return successfully")
    status == 4 && error("incomplete trace (unknown or oversized accesses or untraced calls)")
    status == 6 && error("QBDI 0.12 cannot safely trace native code on an AVX-512 host")
    status == 0 || error("QBDI helper failed with status $status")
    GradientWorkers.checked(w, result[], 1)
    bytes(i) = (read=Int(counts[1,i]), written=Int(counts[2,i]))
    named(offset) = NamedTuple{keys(buffers)}(ntuple(i -> bytes(i+offset), n))
    (; allocation=audit.allocation, observed=bytes(1), by_buffer=named(1), distinct=named(1+n))
end

# Isolate the same copy. In the full call the reverse pass already reads g.
function copy_control(w)
    second = similar(w.g)
    source(i) = isodd(i) ? w.g : w.b
    once(i) = copyto!(w.dst, source(i))
    twice(i) = (once(i); copyto!(second, source(i)))
    check(dst, i) = dst === w.dst && dst == source(i)
    check2(dst, i) = check(w.dst, i) && dst === second && dst == source(i)
    buffers = (g=w.g, dst=w.dst, second=second)
    one = trace_call(merge(w, (; call=once, check)), buffers)
    two = trace_call(merge(w, (; call=twice, check=check2)), buffers)
    @assert one.distinct.g.read == two.distinct.g.read == w.copy_cost.read_per_call
    @assert one.distinct.dst.written == two.distinct.second.written == w.copy_cost.written_per_call
    @assert one.by_buffer.second == (read=0, written=0)
    @assert two.by_buffer.g.read >= 2 * w.copy_cost.read_per_call
    println("One copy ", one.by_buffer, " distinct ", one.distinct)
    println("Two copies ", two.by_buffer, " distinct ", two.distinct)
end

if abspath(PROGRAM_FILE) == @__FILE__
    setup()
    w = toy(1, 1024, true)
    plain = calls(w.kernel, w.prepared, w.a, w.b, w.g, nothing)
    buffers = (x=w.a, g=w.g, dst=w.dst)
    vg = trace_call(plain, buffers)
    extra = trace_call(w, buffers)
    @assert all(t -> t.bytes == t.allocations == 0, (vg.allocation..., extra.allocation...))
    @assert vg.distinct.x.read == sizeof(w.a)
    @assert vg.distinct.g.written == sizeof(w.g)
    @assert vg.by_buffer.dst == (read=0, written=0)
    @assert extra.by_buffer.g.read - vg.by_buffer.g.read >= w.copy_cost.read_per_call
    @assert extra.distinct.dst.written == w.copy_cost.written_per_call
    println("Known copy payload ", w.copy_cost)
    println("In place ", vg)
    println("With copy ", extra)
    copy_control(w)
end
