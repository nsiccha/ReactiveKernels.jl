module ProcedureTogetherTests

# Loops whose passes `run_together` lets a target run together: the results of
# the plain loop on every target, and the reason for each loop it leaves.

using ReactiveKernels
using ReactiveKernels.Procedures
using Test

@kernel halfway(m::Vector{Float64}, v::Vector{Float64}) = begin
    next = (m .+ v) ./ 2
end
@kernel spread(s::Vector{Float64}, m::Vector{Float64}, v::Vector{Float64}) = begin
    wide = s .+ abs.(v .- m)
end
@kernel added(t::Float64, v::Vector{Float64}) = begin
    total = t + sum(v)
end

# Stations with a mean and a width, one column each. Pass `k` brings the values
# of the station `index[k]`, and `use[k]` says whether it counts.
const INPUTS = [:mean => Matrix{Float64}, :width => Matrix{Float64}, :seen => Vector{Float64},
    :index => Vector{Int}, :use => Vector{Bool}, :values => Matrix{Float64}, :n => Int]
at(name, array, i = :i; d = 2) = ReadSlice(name, array, i; dimension = d)
to(array, value, i = :i; d = 2, options...) = ReplaceSlice(array, array, i, value; dimension = d, options...)
method(name, body; outputs = (:mean, :width, :seen), first = Step[]) =
    Procedure(name; inputs = INPUTS, outputs, body = [first; Repeat(:n, body; index = :k)])
const POSITION, MASK = at(:i, :index, :k; d = 1), at(:taken, :use, :k; d = 1)
const STATION = [at(:m, :mean), at(:s, :width), at(:v, :values, :k), Call(:s, KernelCallee(spread), (:s, :m, :v)),
    Call(:m, KernelCallee(halfway), (:m, :v)), to(:mean, :m), to(:width, :s)]
const COUNTED = [Literal(:one, 1.0), to(:seen, :one, :k; d = 1, add = true)]
const TOGETHER = [method(:plain, [POSITION; STATION; COUNTED]),
    method(:masked, [MASK, If(:taken, [POSITION; STATION], COUNTED)]),
    method(:masked_late, [POSITION, MASK, If(:taken, STATION, COUNTED)]),
    method(:own_column, [at(:v, :values, :k); to(:mean, :v, :k); COUNTED])]

arguments(index, use, n = length(index)) = ([1.0 2 3 4 9; 5 6 7 8 9], zeros(2, 5), zeros(length(index)), index, use,
    reshape(collect(1.0:2length(index)), 2, :), n)
const ARGUMENTS = [
    arguments([3, 1, 4], [true, true, true]),                              # every position once
    arguments([2, 2, 1, 2, 1], [true, true, true, true, true]),            # positions that repeat
    arguments([2, 2, 1, 2, 1], [true, false, true, true, false]),          # a skipped pass repeats one
    arguments([2, 2, 1], [false, false, false]),                           # no pass counts
    arguments([1, 2, 2], [true, true, true], 0),                           # no pass at all
    arguments([1, 1, 2, 2], [true, true, true, true], 2)]                  # fewer passes than positions
near(a, b) = all(map((x, y) -> isapprox(x, y; rtol = 1e-12, atol = 1e-12), values(a), values(b)))

@testset "the results of the plain loop" begin
    for p in TOGETHER
        @test isempty(loops_in_order(p))
        q = run_together(p)
        kernel, stored = prepare(KernelSpec(q)), prepare_nonallocating(update_in_place(q))
        for a in ARGUMENTS
            expected = interpret(p, a...)
            @test near(interpret(q, a...), expected)
            @test near(kernel(deepcopy(a)...), expected)
            @test near(stored(a...), expected)
        end
    end
end

# The results in JAX are in `procedure_table.txt`. This is how the passes are run there.
@testset "one map for each round in JAX" begin
    printed(p) = string(jax_source(run_together(p); static = :n))
    for p in TOGETHER[1:3]
        @test count("fori_loop(", printed(p)) == 1 && occursin("def repeat_last_round(", printed(p))
    end
    @test !occursin("fori_loop(", printed(TOGETHER[4])) && !occursin("rounds", printed(TOGETHER[4]))
end

@testset "loops that stay in order, and why" begin
    reason(p) = last(only(loops_in_order(p)))
    halve = Call(:m, KernelCallee(halfway), (:m, :v))
    two = method(:two_places, [POSITION, at(:j, :index, :k; d = 1), at(:m, :mean), to(:mean, :m, :j)])
    @test occursin("touches `mean` at `i` and at `j`", reason(two))
    moved = method(:moved, [POSITION, at(:m, :mean), at(:v, :values, :k), halve, to(:mean, :m), Literal(:one, 1),
        to(:index, :one, :k; d = 1)]; outputs = (:mean, :index))
    @test occursin("the loop writes `index`", reason(moved))
    summed = method(:summed, [POSITION, at(:m, :mean), at(:v, :values, :k), halve, to(:mean, :m),
        Call(:t, KernelCallee(added), (:t, :v))]; outputs = (:mean, :t), first = [Literal(:t, 0.0)])
    @test occursin("reads the `t` of the pass before", reason(summed))
    for p in (two, moved, summed)
        @test sprint(show, MIME("text/plain"), run_together(p)) == sprint(show, MIME("text/plain"), p)
    end
    @test_throws "call `run_together` before `update_in_place`" run_together(update_in_place(first(TOGETHER)))
end

end
