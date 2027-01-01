@testset "runtests named selectors" begin
    @test _select_test_files(String[]) == basename.(_TEST_FILE_ORDER)
    @test _select_test_files(["acceptance", "core"]) == basename.(_TEST_FILE_ORDER)

    # In the order of the list, where files that load an extension come last.
    @test _select_test_files(["test_ad.jl", "test_stateful"]) ==
        ("test_stateful.jl", "test_ad.jl")
    @test _select_test_files(["test_ad", "test_ad.jl", "ad"]) ==
        ("test_package_boundary.jl", "test_ci_compiled_modules.jl", "test_ad.jl",
         "test_ad_cost_profile.jl")
    # A back end's file runs here if it is named, on every system.
    @test _select_test_files(["test_js_run"]) == ("test_js_run.jl",)
    @test "ReactiveKernelsJS" in _loads(joinpath("..", "..", "ReactiveKernelsJS", "test", "test_js_run.jl"))
    @test _select_test_files(["test_jax_source"]) == ("test_jax_source.jl",)
    @test "ReactiveKernelsJAX" in _loads(joinpath("..", "..", "ReactiveKernelsJAX", "test", "test_jax_source.jl"))
    @test "ReactiveKernelsJAX" in _loads("test_alias_runtime_emission.jl")
    @test _select_test_files(["benchmark"]) ==
        ("test_package_boundary.jl", "test_ci_compiled_modules.jl",
         "test_handwritten_benchmarks.jl")

    error = try
        _select_test_files(["test_stateful", "missing", "../test_ad.jl"])
        nothing
    catch err
        err
    end
    @test error isa ArgumentError
    message = sprint(showerror, error)
    @test occursin("unknown test selector(s): \"../test_ad.jl\", \"missing\"", message)
    @test occursin(
        "Known groups: core, acceptance, acceptance-runtime, " *
        "acceptance-benchmarks, ad, benchmark",
        message,
    )
    @test occursin("Known files: test_package_boundary.jl", message)
end

# The test files that `file` includes, or lists if it is a runner.
function reached_files!(reached, file; runner = false)
    text = read(file, String)
    pattern = runner ? r"\"([^\"\n]*/)?(test_\w+\.jl)\"" :
        r"\binclude\((?:joinpath\(@__DIR__, *)?\"([^\"\n]*/)?(test_\w+\.jl)\""
    for m in eachmatch(pattern, text)
        path = normpath(joinpath(dirname(file), something(m[1], ""), m[2]))
        isfile(path) && !(path in reached) && (push!(reached, path); reached_files!(reached, path))
    end
    reached
end
test_files(directory) = [normpath(joinpath(directory, file)) for file in readdir(directory)
                         if startswith(file, "test_") && endswith(file, ".jl")]

@testset "a runner reaches every test file" begin
    packages = joinpath(@__DIR__, "..", "..")
    tests = filter(isdir, [joinpath(packages, name, "test") for name in readdir(packages) if name != "ReactiveKernels"])
    reached = Set{String}()
    for runner in [joinpath(@__DIR__, "runtests.jl"); joinpath(@__DIR__, "run_nonallocating_integration.jl");
                   joinpath.(tests, "runtests.jl")]
        reached_files!(reached, normpath(runner); runner = true)
    end
    @test setdiff(reduce(vcat, test_files.([@__DIR__; tests])), reached) == String[]
end
