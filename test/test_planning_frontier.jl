# A PlanningError's missing frontier is computed over value classes, as the
# planner's selection is. A spliced call's formal is an alias of the caller's
# actual, so a formal whose actual is in HAVE is available: the frontier names
# the input that is really missing, not the call's argument ports
# (snag cut-without-unco-546cd716).
using ReactiveKernels
using Test

@kernel frontier_scaled(a::Float64, k::Int64) = begin
    out = a * k
    return out
end

# Two-input operations, so no automatic inverse edge offers a second route.
@kernel frontier_outer(u::Float64, v::Float64, k::Int64) = begin
    a::Float64 = u * v
    r = frontier_scaled(a, k)
    return r
end

@testset "planning frontier over value classes" begin
    err = try
        prepare(frontier_outer; have = (:v, :k), want = (:r,))
        nothing
    catch e
        e
    end
    @test err isa PlanningError
    lines = split(err.msg, '\n')
    missing_inputs = [strip(l) for l in lines if occursin("has no producer", l)]
    # `u` is the one input neither given nor computable.
    @test missing_inputs == ["u has no producer and is not in HAVE"]
    # The call's formals are the given `k` and the computed `a`, not values
    # of their own on the frontier.
    @test !any(l -> occursin("r.k", l) || occursin("r.a", l), lines)
    @test any(l -> strip(l) == "a can only be produced from unavailable inputs", lines)

    # Giving the missing input plans the same cut.
    kernel = prepare(frontier_outer; have = (:u, :v, :k), want = (:r,))
    @test kernel(2.0, 0.5, 3) == 3.0
end
