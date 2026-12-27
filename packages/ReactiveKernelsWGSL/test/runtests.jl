using ReactiveKernels, ReactiveKernelsWGSL, Test
using ReactiveKernels: Emission

@kernel doubled(x::Float64) = begin
    y = 2.0 * x
end

@testset "ReactiveKernelsWGSL" begin
    source = wgsl_source(doubled, 1.5)
    @test source isa WGSLSource && occursin("fn ", source.shader)
    @test occursin("export async function prepare", string(source))
    @test isempty(wgsl_refusals(doubled, 1.5))
    # Without the package a request names it.
    target = pop!(Emission.TARGETS, :wgsl)
    try
        @test_throws "using ReactiveKernelsWGSL" wgsl_source(doubled, 1.5)
        @test_throws Emission.MissingTargetError(:wgsl, :wgsl_precision) wgsl_precision(doubled, (1.5,))
    finally
        Emission.register_target!(:wgsl, target)
    end
end

# The generator's tests. Names as arguments run those files only:
# `Pkg.test("ReactiveKernelsWGSL"; test_args = ["test_wgsl_pairs"])`.
const FILES = ("test_wgsl.jl", "test_wgsl_precision.jl", "test_wgsl_pairs.jl", "test_wgsl_specialfunctions.jl",
               "test_wgsl_providers.jl", "test_wgsl_rules.jl", "test_wgsl_gathered_sums.jl",
               "test_wgsl_evalpoly.jl")
const SELECTED = isempty(ARGS) ? collect(FILES) : [endswith(name, ".jl") ? name : name * ".jl" for name in ARGS]
let unknown = setdiff(SELECTED, FILES)
    isempty(unknown) || error("unknown test files: $(join(unknown, ", ")). Known: $(join(FILES, ", "))")
end

@testset "ReactiveKernelsWGSL: $file" for file in SELECTED
    started = time_ns()
    println(stderr, "[ReactiveKernelsWGSL tests] begin ", file)
    include(file)
    println(stderr, "[ReactiveKernelsWGSL tests] finish ", file, " (", round((time_ns() - started) / 1.0e9; digits = 1), " s)")
end
