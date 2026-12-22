module ProcedureTableTests

# One table: each order of transforms against each target. The text in
# `procedure_table.txt` is what holds today, and this test fails when a cell
# changes. A cell is `same` when the target, for every shared case under that
# order, gives the results of the step-by-step reference.

using ReactiveKernels
using ReactiveKernels.Procedures
using Test

include("procedure_cases.jl")

function julia_run(p)
    f = Core.eval(Module(:ProcedureTableScope), julia_function(p))
    fs = callables(p; externals = CASE_FUNCTIONS)
    (arguments...) -> Base.invokelatest(f, fs, arguments...)
end

@testset "the table of transform orders by target" begin
    table = transform_table(["julia" => checked_by(julia_run)])
    path = joinpath(@__DIR__, "procedure_table.txt")
    expected = isfile(path) ? read(path, String) : ""
    table == expected || print("The table is now:\n", table)
    @test table == expected
end

end
