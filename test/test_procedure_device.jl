module ProcedureDeviceTests

# The device form of a method on the CPU: every shared case gives the results
# and failure numbers of `interpret`, and allocates nothing.

using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Test

const D = ProceduresDevice
include("procedure_cases.jl")

# The case functions, with the one that makes an array of a given size taking
# its storage from its argument.
const DEVICE_FUNCTIONS = merge(CASE_FUNCTIONS, (; zero_columns = (col, n) -> fill!(similar(col, length(col), n), 0.0)))

stacked(x::AbstractArray, slots, slot) = (out = fill(eltype(x)(7), size(x)..., slots); selectdim(out, ndims(x) + 1, slot) .= x; out)
stacked(x, slots, slot) = x
destination(x::AbstractArray, slots) = zeros(eltype(x), size(x)..., slots)
destination(x::Number, slots) = zeros(typeof(x), slots)
destination(::Reserved, slots) = zeros(0, slots)
part(x::AbstractArray, slot) = Array(selectdim(x, ndims(x), slot))
part(x::AbstractVector, slot) = x[slot]

@noinline counted(f::F, callees, buffers, counters, slot, slots, results, inputs) where {F} =
    @allocated D.run_slot!(f, callees, buffers, counters, slot, slots, results, inputs)

# One run in slot 2 of 3: the number, the results and what was allocated.
function device_run(p, arguments, expected; entries = 400, own = false)
    f, slots, slot = Core.eval(Module(:DeviceScope), device_function(p)), 3, 2
    fs = callables(p; externals = DEVICE_FUNCTIONS)
    buffers = (zeros(entries * slots), zeros(Int, 40 * slots), zeros(Bool, 40 * slots))
    counters = zeros(Int, 4 * slots)
    own && (counters = nothing)
    results = map(x -> destination(x, slots), results_of(expected))
    inputs = map(x -> stacked(x, slots, slot), arguments)
    number = Base.invokelatest(D.run_slot!, f, fs, buffers, counters, slot, slots, results, inputs)
    bytes = Base.invokelatest(counted, f, fs, buffers, counters, slot, slots, results, inputs)
    (; number, results = map(x -> part(x, slot), results), bytes, used = own ? -1 : counters[3+slot])
end

@testset "the shared cases on the device form" begin
    for case in PROCEDURE_CASES, p in (case.procedure, update_in_place(case.procedure))
        for arguments in case.arguments
            expected = interpret(p, arguments...; externals = CASE_FUNCTIONS)
            run = device_run(p, arguments, expected)
            @test run.number == 0
            @test all(((r, e),) -> e isa Reserved || r ≈ e, zip(run.results, results_of(expected)))
            @test run.bytes == 0
            alone = device_run(p, arguments, expected; own = true)
            @test alone.number == 0 && isequal(alone.results, run.results) && alone.bytes == 0
        end
        expected = interpret(p, first(case.arguments)...; externals = CASE_FUNCTIONS)
        for (arguments, site) in case.failures
            @test error_sites(p)[device_run(p, arguments, expected).number] == site
        end
    end
end

# One callee as a method of its own, against the same function on ordinary arrays.
@noinline bytes_of(f::F, x, y) where {F} = @allocated f(x, y)
@testset "expressions over arrays" begin
    arena = D.Arena((zeros(200), zeros(Int, 20), zeros(Bool, 20)), zeros(Int, 4), 1, 1)
    into(x) = D.store_all!(D.allocate(arena, eltype(x), size(x)), x)
    a, b = [0.5, -1.0, 2.0], [1.5, 0.25, 3.0]
    x, y = into(a), into(b)
    for f in ((x, y) -> sum(-0.5 .* x .^ 2), (x, y) -> sum(exp.(-(x .- y) .^ 2 ./ 2) .+ abs.(x) .^ 3 .* y),
            (x, y) -> (x .- y) .^ 2 ./ (1.0 .+ exp.(-x)), (x, y) -> sum(ifelse.(x .> 0.0, x .* y, 0.0)),
            (x, y) -> -x + 2 * y - x / 4 - y * 0.5, (x, y) -> (sum(-0.5 .* x .^ 2), -y)[1],
            # Far deeper than one line of a model.
            (x, y) -> sum(((((((((x .^ 2 .+ y) .^ 2 .- x) .* y .+ 1) .^ 2 .+ x) ./ (1 .+ y .^ 2) .- 2) .^ 2 .+ y) .* x .- y) .^ 2 .+ 1) .^ 2),
            (x, y) -> prod(x) * prod(abs, y) - minimum(x) + maximum(abs2, y),
            (x, y) -> maximum(x .* y .- 1) + minimum(abs2, x), (x, y) -> x .* (2, 3, 4) .+ y)
        @test f(x, y) ≈ f(a, b)
        bytes_of(f, x, y)
        @test bytes_of(f, x, y) == 0
    end
    @test status(arena) == 0
end

@testset "giving storage back" begin
    arena = D.Arena((zeros(60), zeros(Int, 20), zeros(Bool, 4)), zeros(Int, 4), 1, 1)
    into(x) = D.store_all!(D.allocate(arena, eltype(x), size(x)), x)
    old = into([9.0, 8.0])
    top = D.mark(arena)
    into([0.0, 0.0]); a = into([1.0, 2.0, 3.0]); into([0.0]); k = into([4, 5]); b = into([6.0 7.0; 8.0 9.0]); e = into(Float64[])
    # Out of order, one array under two names, one from before the mark, one empty, and inside a named tuple.
    kept = D.compact(arena, top, (b, (first = a, n = 3, again = a), old, k, e, 1.5))
    @test kept[1] == [6.0 7.0; 8.0 9.0] && kept[2].first == [1.0, 2.0, 3.0] && kept[2].n == 3
    @test kept[3] == [9.0, 8.0] && kept[4] == [4, 5] && isempty(kept[5]) && kept[6] == 1.5
    @test kept[2].first.before == kept[2].again.before == 2 && kept[1].before == 5 && kept[3].before == 0
    @test D.mark(arena) == (9, 2, 0)
    # A second time nothing moves.
    @test D.compact(arena, top, kept) === kept
    @test status(arena) == 0
end

@testset "a loop's storage does not grow with its passes" begin
    leapfrog = PROCEDURE_CASES[findfirst(c -> c.procedure.name === :leapfrog, PROCEDURE_CASES)]
    p = leapfrog.procedure
    used(steps) = (a = ([0.3, -1.2, 0.7], [1.0, 0.5, -0.25], 0.1, steps);
        device_run(p, a, interpret(p, a...; externals = CASE_FUNCTIONS)).used)
    @test used(1) == used(7) == used(50)
    a = ([0.3, -1.2, 0.7], [1.0, 0.5, -0.25], 0.1, 7)
    # Too little storage is reported, by the number of the call that found none.
    run = device_run(p, a, interpret(p, a...; externals = CASE_FUNCTIONS); entries = 14)
    @test run.number > 0
end

end
