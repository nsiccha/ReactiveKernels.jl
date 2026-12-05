module DeclaredPlateCloneSemanticsTests
using ReactiveKernels, Test
const RK = ReactiveKernels

@kernel converted_chain(xs) = begin
    first = plate(xs) do x
        y::Float64 = x
        y
    end
    second = plate(first) do y
        y + 1
    end
    return second
end

@kernel typed_child(x::Float64) = x + 1
@kernel abstract_converted_chain(xs) = begin
    first = plate(xs) do x
        y::Integer = x
        y
    end
    second = plate(first) do y
        y + 1
    end
    return second
end
@kernel checked_chain(xs) = begin
    first = plate(xs) do x
        x * 1
    end
    second = plate(first) do x
        typed_child(x)
    end
    return second
end

@kernel guarded_chain(xs, active) = begin
    first = plate(xs) do x
        x * 1
    end
    second = plate(first) do x
        active ? typed_child(x) : 0.0
    end
    return second
end

native_child(x::Float64) = x + 1
nodes(ex::Expr) = 1 + sum(nodes, ex.args; init = 0)
nodes(ex) = 1

@testset "plate composition retains authored assignments and calls" begin
    fused = RK._fuse_authored_plate_chains(plan(converted_chain))
    plates = [r for r in fused.recipes if r.op isa RK._AuthoredPlateOp]
    @test length(plates) == 1
    @test any(v -> v.declaration !== nothing && v.declaration.role === :local &&
                   v.declaration.type === Float64,
              values(only(plates).op.kernel.plan.graph.values))
    k = prepare(converted_chain)
    source = code_expr(k)
    # The largest Int also distinguishes conversion at the assignment from a
    # late conversion while storing the already-overflowed integer result.
    for xs in (Int[], [1, 2], [typemax(Int)], collect(1:129))
        actual = k(xs)
        @test actual == Float64.(xs) .+ 1
        @test actual isa Vector{Float64}
        @test nodes(code_expr(k)) == nodes(source)
    end
    abstract_kernel = prepare(abstract_converted_chain)
    for xs in (Float64[], [1.0, 2.0])
        expected = [let y::Integer = x; y + 1 end for x in xs]
        @test abstract_kernel(xs) == expected
        @test eltype(abstract_kernel(xs)) === eltype(expected)
    end
    @test_throws InexactError abstract_kernel([1.5])

    checked = prepare(checked_chain)
    @test checked([1.0, 2.0]) == native_child.([1.0, 2.0])
    @test_throws MethodError native_child.([1, 2])
    @test_throws MethodError checked([1, 2])
    @test isempty(checked(Int[]))
    fused_checked = RK._fuse_authored_plate_chains(plan(checked_chain))
    @test any(r -> r.op isa RK._AuthoredPlateOp &&
                   any(c -> c.f isa RK._AuthoredCallCheck, r.op.kernel.plan.checks),
              fused_checked.recipes)

    guarded = prepare(guarded_chain)
    @test guarded([1, 2], false) == zeros(2)
    @test_throws MethodError guarded([1, 2], true)
    @test isempty(guarded(Int[], true))
    bound = prepare(guarded_chain; bound = (xs = [1, 2],))
    @test bound(false) == zeros(2)
    @test_throws MethodError bound(true)
end

# A whole plate output passed to a declared kernel argument: composing the
# plate into the callee's plate leaves the output uncomputed, so it composes
# only when declaration-only types prove the callee's check passes.
@kernel int_total(scores::Vector{Int}) = begin
    shifted = plate(scores) do s
        s + 1
    end
    return sum(shifted)
end
@kernel doubled_int_total(xs::Vector{Float64}) = begin
    doubled = plate(xs) do x
        2x
    end
    return int_total(doubled)
end
@kernel float_total(scores::Vector{Float64}) = begin
    shifted = plate(scores) do s
        s + 1
    end
    return sum(shifted)
end
# The batched range carries no declaration; the type `xs` gives it proves the
# producer's axis and its Vector{Float64} result.
@kernel indexed_total(xs::Vector{Float64}) = begin
    scaled = plate(1:length(xs)) do i
        xs[i] * i
    end
    return float_total(scaled)
end
native_int_total(scores::Vector{Int}) = sum(scores .+ 1)

@testset "plate composition keeps a whole-output argument check" begin
    @test_throws MethodError native_int_total(2 .* [1.0, 2.0])
    refused = prepare(doubled_int_total)
    @test_throws MethodError refused([1.0, 2.0])
    @test_throws MethodError refused(Float64[])
    fused = RK._fuse_authored_plate_chains(plan(doubled_int_total))
    @test count(r -> r.op isa RK._AuthoredPlateOp, fused.recipes) == 2
    @test any(c -> c.f isa RK._AuthoredCallCheck, fused.checks)

    indexed = prepare(indexed_total)
    for xs in (Float64[], [1.5], [1.0, 2.0, 3.0])
        @test indexed(xs) == sum(xs .* (1:length(xs)) .+ 1)
    end
    @test !occursin("similar", string(code_expr(indexed)))
    fused = RK._fuse_authored_plate_chains(plan(indexed_total))
    @test count(r -> r.op isa RK._AuthoredPlateOp, fused.recipes) == 1
end

# A cell containing a plate moves its shared work out of the plate loop only
# when the enclosing declarations prove the checks on what that work reads.
@kernel weighted_log_total(scores::Vector{Float64}, weights::Vector{Float64}) = begin
    logs = log.(weights)
    terms = plate(scores, logs) do s, l
        s + l
    end
    return sum(terms)
end
@kernel unproven_events_total(events, weights) = begin
    cells = plate(events) do e
        weighted_log_total(e, weights)
    end
    return sum(cells)
end
@kernel proven_events_total(events, omega::Float64) = begin
    weights = [omega, 1 - omega]
    cells = plate(events) do e
        weighted_log_total(e, weights)
    end
    return sum(cells)
end
# The `for` depth of each assignment whose target name contains `name`.
function loop_depths(ex, name, depth = 0, found = Int[])
    ex isa RK._PlateProgram && return loop_depths(ex.ast, name, depth, found)
    ex isa Expr || return found
    ex.head === :(=) && ex.args[1] isa Symbol && occursin(name, String(ex.args[1])) &&
        push!(found, depth)
    foreach(a -> loop_depths(a, name, ex.head === :for ? depth + 1 : depth, found),
            ex.args)
    found
end

@testset "nested cells keep their checks before shared work" begin
    events = [[1.0, 2.0], [3.0, 4.0]]
    expected(weights) = sum(e -> sum(e .+ log.(weights)), events)
    unproven = prepare(unproven_events_total)
    @test unproven(events, [0.25, 0.75]) ≈ expected([0.25, 0.75]) rtol = 1e-14
    # `log` of the negative entry would throw a DomainError; the declared
    # argument refuses the Vector{Int} first, in the first cell.
    @test_throws MethodError unproven(events, [-1, 2])
    @test_throws MethodError unproven([[1, 2]], [0.25, 0.75])
    @test unproven(Vector{Float64}[], [-1, 2]) == 0

    proven = prepare(proven_events_total)
    @test proven(events, 0.25) ≈ expected([0.25, 0.75]) rtol = 1e-14
    @test_throws MethodError proven([[1, 2]], 0.25)
    @test proven(Vector{Float64}[], 0.25) == 0
    depths = loop_depths(code_expr(proven), "logs")
    @test !isempty(depths) && all(==(0), depths)
end
end
