module CppLibraryTests
# `cpp_library`: from the text of `cpp_source` to a loaded library, with Enzyme's
# pass for a source that differentiates (src/cpp_library.jl). The gradients of
# the other C++ test files are built with it too.
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

@kernel energy_model(s::Float64, x::Vector{Float64}) = begin
    energy = 0.5 * s * sum(abs2, x)
end
@traceable root(x) = x < 0 ? throw(DomainError(x, "negative")) : sqrt(x)
@kernel checked_root(x::Float64) = begin
    y = root(x)
end
@kernel trial(u::Vector{Float64}, rows::Vector{Int64}, scale::Float64, offset::Int64) = begin
    y = begin
        scale > 0 || throw(ReactiveKernels.DistributionParameterFailure("nonpositive scale"))
        scale * u[rows[end]] + offset
    end
end

# Exercise the first call from an ordinary function. A newly evaluated
# closure would be too new to call here, even with a known function pointer.
function check_trial(fn, e)
    world = Base.get_world_counter()
    call(u, rows, scale) = cpp_call_scalar(fn, e, (; offset = Int32(1), scale, rows, u); initial = 7.0)
    @test call(Float32[2], Int32[1], 4) === (Cint(0), 9.0)
    @test call([2.0, 5.0], [1, 2], 2.0) === (Cint(0), 11.0)
    @test call([3.0], [1], -1.0) === (Cint(12), 7.0)
    @test Base.get_world_counter() == world
end

const NO_TOOLS = (; clang = nothing, opt = nothing, plugin = nothing)
energy_entry(; options...) = cpp_entry(energy_model; want = :energy, name = :energy, options...)
failure(f) = try f(); nothing catch e; e end

@testset "cpp_library" begin
    @test keys(cpp_library_tools()) == (:clang, :opt, :plugin)
    @test_throws ArgumentError withenv(cpp_library_tools, "RK_CPP_ENZYME_PLUGIN" => joinpath(@__DIR__, "no-such-plugin.so"))
    # A gradient names every tool this host does not have.
    e = failure(() -> cpp_library(energy_entry(; gradient = :x).source; tools = NO_TOOLS))
    @test e isa CppBuildError && e.failure == "no clang and no opt and no plugin"
    @test occursin("cpp_library_tools", sprint(showerror, e))
    energy = energy_entry()
    e = failure(() -> cpp_library(energy.source; tools = (; NO_TOOLS..., clang = joinpath(@__DIR__, "no-such-clang"))))
    @test e isa CppBuildError && occursin("no-such-clang", e.output)
    @test_throws TypeError cpp_library(energy.source; flags = "-DTWICE=2")
    if Sys.which("c++") === nothing
        @test_skip "no C++ compiler"
    else
        # A value needs only the C++ compiler, and takes one without clang.
        library = Libdl.dlopen(cpp_library(energy.source; tools = NO_TOOLS))
        @test cpp_call_scalar(Libdl.dlsym(library, :energy), energy, (; s = 3.0, x = [1.0, 2.0])) == (0, 7.5)
        # `flags` reach the compiler, and several entries share a library.
        e_trial = cpp_entry(trial; name = :trial)
        both = Libdl.dlopen(cpp_library(energy.source * "\n" * e_trial.source * """
            #ifndef TWICE
            #error TWICE is not defined
            #endif
            extern "C" double twice(double x) { return TWICE * x; }
            """; flags = `-DTWICE=2`))
        @test cpp_call_scalar(Libdl.dlsym(both, :energy), energy, (; s = 1.0, x = [2.0])) == (0, 2.0)
        check_trial(Libdl.dlsym(both, e_trial.name), e_trial)
        @test ccall(Libdl.dlsym(both, :twice), Float64, (Float64,), 1.5) == 3.0
        # The exceptions runtime needs `exceptions = true`.
        throwing = cpp_source(checked_root; want = :y, name = :checked_root, runtime = :exceptions)
        @test_throws CppBuildError cpp_library(throwing)
        library = Libdl.dlopen(cpp_library(throwing; exceptions = true))
        @test ccall(Libdl.dlsym(library, :checked_root), Float64, (Float64,), 4.0) == 2.0
        # A failed build shows the command and what the compiler printed.
        mktempdir() do parent
            dir = joinpath(parent, "new")
            e = failure(() -> cpp_library("int broken( {"; dir, name = "broken"))
            @test e isa CppBuildError && e.failure == "the C++ compiler failed"
            @test occursin("broken.cpp", e.output) && occursin("error", e.output)
            @test read(joinpath(dir, "broken.log"), String) == e.output
            @test read(joinpath(dir, "broken.cpp"), String) == "int broken( {"
        end
    end
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            library = Libdl.dlopen(cpp_library(energy_entry(; gradient = (:s, :x)).source; dir, name = "energy"))
            try
                x, value, ds, dx = [1.0, 2.0], Ref(NaN), Ref(NaN), fill(NaN, 2)
                @test ccall(Libdl.dlsym(library, :energy_gradient), Cint,
                    (Float64, Ptr{Float64}, Int64, Ref{Float64}, Ref{Float64}, Ptr{Float64}),
                    3.0, x, 2, value, ds, dx) == 0
                @test (value[], ds[], dx) == (7.5, 2.5, [3.0, 6.0])
            finally
                Libdl.dlclose(library)
            end
            @test issubset(("energy.cpp", "energy.ll", "energy.enzyme.ll", "energy.log"), readdir(dir))
            @test occursin("__enzyme_autodiff", read(joinpath(dir, "energy.ll"), String))
            @test !occursin(r"call [^\n]*@__enzyme_autodiff", cpp_enzyme_ir(dir; name = "energy"))
            # Two such libraries define no common symbol of the runtime.
            @test !any(l -> occursin("workspace_take", l), readlines(`nm -D --defined-only $(joinpath(dir, "energy." * Libdl.dlext))`))
        end
    end
end
end
