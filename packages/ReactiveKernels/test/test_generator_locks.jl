using Test

# Two tasks that build models at the same time infer their calls at the same
# time, and a lock that both need inside a generated function's generator
# cannot be waited for there. The failure can end the process, and it needs two
# threads whatever this one was started with, so it is looked for in another.
@testset "a generator waits for no lock" begin
    fixture = joinpath(@__DIR__, "generator_locks.jl")
    project = Base.active_project()
    cmd = `$(Base.julia_cmd()) --startup-file=no --threads=2 --project=$project $fixture`
    @test success(pipeline(cmd; stdout, stderr))
end
