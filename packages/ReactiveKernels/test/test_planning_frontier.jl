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

@kernel frontier_model(u, x, y) = begin
    a = length(x) * u
    b = a + sum(y)
    return b
end
@kernel frontier_typed(u::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    a = length(x) * u
    b = a + sum(y)
    return b
end
@kernel frontier_alias(x, y) = begin
    a = sin(x)
    b = a
    c = 2 * b
    return c
end
@kernel frontier_alternative(x, y) = begin
    @recipe (cost = 2.0) a = sin(x)
    @recipe (cost = 1.0) a = cos(y)
    return a
end

@testset "required input names follow the selected cut" begin
    m = frontier_model
    view = extract(m; want = :a)
    p = plan(view)
    @test required_input_names(m) == (:u, :x, :y)
    @test required_input_names(view) == required_input_names(p) == (:u, :x)
    @test length(inputs(view)) == length(inputs(p)) == 3
    @test required_input_names(m; have = (:x, :y, m[:u], :x), want = m[:a]) == (:x, :u)
    @test required_input_names(m; want = :x) == (:x,)
    @test required_input_names(m; want = (scaled = :a, original = :y)) == (:u, :x, :y)
    @test required_input_names(m; want = ()) == ()
    @test required_input_names(frontier_alternative) == (:y,)
    @test required_input_names(frontier_alternative; have = :x) == (:x,)
    @test_throws PlanningError required_input_names(frontier_outer; have = (:v, :k))
    @test_throws ArgumentError required_input_names(m; have = frontier_alias[:x])

    # A new interface can omit y. Neither call loses checks on its own inputs.
    have = required_input_names(frontier_typed; want = :a)
    @test have == (:u, :x)
    @test_throws MethodError prepare(frontier_typed; want = :a)(2.0, [1.0], 0)
    reduced = prepare(frontier_typed; have, want = :a)
    @test reduced(2.0, [1.0, 2.0, 3.0]) == 6.0
    @test_throws MethodError reduced(2, [1.0])

    single = extract(frontier_alias; have = (:y, :b))
    @test required_input_names(single) == (:b,)
    @test required_input_names(plan(single)) == (:a,)
    both = extract(frontier_alias; have = (:b, :y, :a, :b))
    @test required_input_names(both) == required_input_names(plan(both)) == (:b, :a)
    # Even returning y directly must check agreement of the two supplied aliases.
    @test required_input_names(both; want = :y) == (:b, :y, :a)
    @test_throws ArgumentError prepare(both; have = required_input_names(both))(3.0, 4.0)
end

@kernel frontier_checked(x, sizes, y) = begin
    a = sum(x)
    n = length(sizes)
    b = a + n + sum(y)
    return b
end
frontier_length(x, n) = length(x) == n ? nothing : throw(DimensionMismatch("wrong length"))
ReactiveKernels.input_check!(frontier_checked, :x, frontier_length, :x, :n)

@kernel frontier_child(x::Real, ignored::Float64) = x + 1
@kernel frontier_parent(x, z, y) = begin
    a = frontier_child(x, z)
    b = a + y
    return b
end

@testset "checks and their producers keep their inputs" begin
    for (available, name, bad) in (((:x, :n, :y), :n, 2), ((:x, :sizes, :y), :sizes, [1, 2]))
        have = required_input_names(frontier_checked; have = available, want = :a)
        @test have == (:x, name)
        @test_throws DimensionMismatch prepare(frontier_checked; have, want = :a)([1.0], bad)
    end
    have = required_input_names(frontier_parent; want = :a)
    @test have == (:x, :z)
    @test_throws MethodError prepare(frontier_parent; have, want = :a)(1.0, 2)
    @test required_input_names(frontier_parent; have = (:a, :x, :z, :y)) == (:a, :y)
end
