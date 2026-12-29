# Exercise the real Julia process, including its exit hook, without package setup.
using Test

function one_side(body; here = false)
    mktempdir() do dir
        touch(joinpath(dir, "Project.toml"))
        touch(joinpath(dir, "Manifest.toml"))
        runner = joinpath(dir, here ? "run_nonallocating_integration.jl" : "runtests.jl")
        write(runner, body)
        sets = joinpath(dir, "toy.sets")
        script = joinpath(@__DIR__, "one_side.jl")
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$dir $script $runner toy.jl`
        io = IOBuffer()
        child = run(pipeline(ignorestatus(addenv(cmd, "SETS" => sets)), stdout = io, stderr = io))
        log = String(take!(io))
        @test occursin("LOADED toy.jl:", log)
        @test count("SETS end:", log) == 1
        (; code = child.exitcode, log, sets = readlines(sets))
    end
end

@testset "one side of a file comparison" begin
    green = one_side("""
        @assert ARGS == ["toy.jl"]
        @test true
        @testset "child" begin
            @test true
            @test_broken false
        end
        """)
    @test green.code == 0
    @test green.sets == [" | passed 1 failed 0 error 0 broken 0",
                         "child | passed 1 failed 0 error 0 broken 1"]
    @test occursin("SETS end: 2 test sets, 0 checks failed; environment unchanged", green.log)

    # A failed outer set throws on return. The --here runner exits before that.
    for here in (false, true)
        red = one_side("""
            @testset "child" begin
                @test 1 == 2
                @test true
            end
            $(here ? "exit()" : "")
            """; here)
        @test red.code == 1
        @test "child | passed 1 failed 1 error 0 broken 0" in red.sets
        @test occursin("SETS end: 2 test sets, 1 checks failed; environment unchanged", red.log)
    end

    thrown = one_side("error(\"runner error\")")
    @test thrown.code == 1
    @test thrown.sets == [" | passed 0 failed 0 error 1 broken 0"]
    @test one_side("exit(3)").code == 3

    changed = one_side("""write(joinpath(@__DIR__, "Manifest.toml"), "# changed")""")
    @test changed.code == 1
    @test occursin("environment CHANGED", changed.log)
end
