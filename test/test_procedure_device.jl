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
function device_run(p, arguments, expected; entries = 400)
    f, slots, slot = Core.eval(Module(:DeviceScope), device_function(p)), 3, 2
    fs = callables(p; externals = DEVICE_FUNCTIONS)
    buffers = (zeros(entries * slots), zeros(Int, 40 * slots), zeros(Bool, 40 * slots))
    counters = zeros(Int, 4 * slots)
    results = map(x -> destination(x, slots), results_of(expected))
    inputs = map(x -> stacked(x, slots, slot), arguments)
    number = Base.invokelatest(D.run_slot!, f, fs, buffers, counters, slot, slots, results, inputs)
    bytes = Base.invokelatest(counted, f, fs, buffers, counters, slot, slots, results, inputs)
    (; number, results = map(x -> part(x, slot), results), bytes, used = counters[3+slot])
end

@testset "the shared cases on the device form" begin
    for case in PROCEDURE_CASES, p in (case.procedure, update_in_place(case.procedure))
        for arguments in case.arguments
            expected = interpret(p, arguments...; externals = CASE_FUNCTIONS)
            run = device_run(p, arguments, expected)
            @test run.number == 0
            @test all(((r, e),) -> e isa Reserved || r ≈ e, zip(run.results, results_of(expected)))
            @test run.bytes == 0
        end
        expected = interpret(p, first(case.arguments)...; externals = CASE_FUNCTIONS)
        for (arguments, site) in case.failures
            @test error_sites(p)[device_run(p, arguments, expected).number] == site
        end
    end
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
