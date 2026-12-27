module RunFilesTests
# `run_files.jl`, which chooses and runs the files of every runner here.
using Test
include("run_files.jl")

const FILES = Dict(
    "test_broken.jl" => "using NoSuchPackageAnywhere\n@testset \"never reached\" begin @test true end\n",
    "test_false.jl" => "using Test\n@testset \"wrong\" begin @test 1 == 2 end\n@testset \"after it\" begin println(\"after it ran\") end\n",
    "test_parts.jl" => """
        using Test
        const SHARED = 2
        module Fixture; value() = 3; end
        twice(f) = @testset "a helper's set" begin f() end
        @testset "First case" begin println("ran first") end
        @testset "case \$n of a loop" for n in 1:2
            @test Fixture.value() == SHARED + 1
            println("ran loop ", n)
        end
        module Grouped
        using Test
        const HERE = 5
        @testset "inner one" begin println("ran inner one ", HERE) end
        @testset "inner two" begin println("ran inner two") end
        end
        if true
            @testset "guarded" begin println("ran guarded") end
        end
        @testset "outer" begin
            @testset "nested" begin println("ran nested") end
        end
        """,
)

@testset "running and choosing test files" begin
    mktempdir() do dir
        foreach(((file, text),) -> write(joinpath(dir, file), text), pairs(FILES))
        files = sort!(collect(keys(FILES)))
        choose(arguments...; options...) = RunFiles.choose(collect(String, arguments), files; dir, options...)
        labels(chosen) = RunFiles.label.(chosen)

        # A file that does not load and one that fails do not end the run, and
        # both are named at the end.
        script(arguments) = """
            include($(repr(joinpath(@__DIR__, "run_files.jl"))))
            chosen = RunFiles.choose(String[], $(repr(files)); dir = $(repr(dir)))
            RunFiles.run("Example", chosen; $arguments)
            """
        function output(arguments)
            io = IOBuffer()
            ok = success(pipeline(`$(Base.julia_cmd()) --startup-file=no -e $(script(arguments))`; stdout = io, stderr = io))
            ok, String(take!(io))
        end
        for into in ("", "into = RunFiles.own_module")
            ok, text = output(into)
            @test !ok
            @test occursin("NoSuchPackageAnywhere", text)
            @test occursin("after it ran", text) && occursin("ran nested", text)
            @test occursin("failed files: test_broken.jl, test_false.jl\n", text)
            events = [match(r"^TEST_FILE (\w+) \S*/(\w+)\.jl( [\d.]+ s)?$", line) for line in split(text, '\n') if startswith(line, "TEST_FILE")]
            @test [(m[1], m[2], m[3] !== nothing) for m in events] == [
                ("start", "test_broken", false), ("failed", "test_broken", true),
                ("start", "test_false", false), ("failed", "test_false", true),
                ("start", "test_parts", false), ("passed", "test_parts", true)]
        end
        ok, text = output("stop = true")
        @test !ok && occursin("failed files: test_broken.jl\n", text) && !occursin("after it ran", text)
        @test occursin(r"TEST_FILE skipped \S*test_parts\.jl\n", text)

        @test labels(choose()) == files
        @test labels(choose("test_parts", "test_false.jl")) == ["test_false.jl", "test_parts.jl"]
        @test labels(choose("test_*")) == files && labels(choose("*_f*")) == ["test_false.jl"]
        @test labels(choose("both"; groups = ["both" => files[1:2]])) == files[1:2]
        @test labels(RunFiles.shard(choose(), (2, 2))) == files[2:2:end]
        @test RunFiles.options(["--shard=2/8", "x", "--stop"]) == (shard = (2, 8), stop = true)
        for wrong in ("--shard=3/2", "--shard=0/2", "--fast")
            @test_throws ArgumentError RunFiles.options([wrong])
        end
        # A choice of nothing is an error, not a run that passes.
        @test_throws "holds no file" RunFiles.shard(choose("test_parts"), (2, 2))
        @test_throws "a pattern chooses whole files" choose("test_*:first")
        @test_throws "unknown test selector(s): \"missing\", \"nothing_*\"" choose("nothing_*", "missing", "test_parts")
        # A part that no name has is an error that lists the names.
        @test_throws "case \$n of a loop" choose("test_parts:absent")

        ran(arguments...) = begin
            c = only(choose(arguments...))
            mktemp() do path, io
                redirect_stdout(io) do
                    RunFiles.load(Module(:Part), c)
                end
                close(io)
                [chopprefix(line, "ran ") for line in eachline(path) if startswith(line, "ran ")]
            end
        end
        # Names are compared in any case. What the parts use still runs.
        @test ran("test_parts:first") == ["first"]
        @test ran("test_parts:LOOP") == ["loop 1", "loop 2"]
        @test ran("test_parts:inner two") == ["inner two"]
        @test ran("test_parts:Grouped") == ["inner one 5", "inner two"]
        @test ran("test_parts:guarded", "test_parts:nested") == ["guarded", "nested"]
        # A file chosen whole stays whole.
        @test isempty(only(choose("test_parts:first", "test_parts")).words)
        @test isempty(only(choose("test_parts", "test_parts:first")).words)
    end
end

@testset "files in a process of their own" begin
    mktempdir() do dir
        source = [
            "between" => "",
            "ends" => "exit()",
            "fails" => "using Test; print(\"no newline\"); @test false",
            "passes" => "using Test; @test true",
            "empty" => "using Test\n@test true\n@testset \"has none\" begin end\n@testset \"has one\" begin; @test true; end",
            "late" => "using Test; atexit(() -> exit(3)); @test true"]
        foreach(((name, text),) -> write(joinpath(dir, "test_$name.jl"), text), source)
        files = ["test_$name.jl" for name in first.(source)]
        script = """
            include($(repr(joinpath(@__DIR__, "run_files.jl"))))
            options = RunFiles.options(ARGS)
            RunFiles.run("Example", RunFiles.choose(ARGS, $(repr(files)); dir = $(repr(dir))); into = RunFiles.own_module, options.stop)
            """
        function failures(names...; stop = false)
            chosen = [only(RunFiles.choose([name], files; dir)) for name in names]
            mktemp() do _, io
                bad = redirect_stdout(io) do
                    RunFiles.failures(chosen; stop) do arguments
                        # A process that fails between its first file and the next.
                        between = "println(\"TEST_FILE start a.jl\\nTEST_FILE passed a.jl 0.1 s\"); exit(3)"
                        `$(Base.julia_cmd()) --startup-file=no -e $(arguments[1] == "test_between.jl" ? between : script) -- $arguments`
                    end
                end
                bad, read(seekstart(io), String)
            end
        end
        @test failures("test_empty:has none")[1] == ["test_empty.jl:has none"]
        @test failures("test_late")[1] == ["test_late.jl (their process failed after them)"]
        # The files after a crash still run, and each failure is named once.
        bad, text = failures("test_between", "test_ends", "test_fails", "test_passes")
        @test bad == ["test_between.jl (their process failed after them)", "test_ends.jl (it ended its process)", "test_fails.jl"]
        @test occursin(r"TEST_FILE passed \S*test_passes.jl", text)
        @test length(failures("test_ends", "test_fails"; stop = true)[1]) == 1
    end
end
end
