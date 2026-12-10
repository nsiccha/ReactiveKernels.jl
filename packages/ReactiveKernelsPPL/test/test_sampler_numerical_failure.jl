module SamplerNumericalFailureTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
import LogDensityProblems

# A point where a numerical method cannot evaluate the model, such as an ODE
# its solver cannot integrate there (`ReactiveKernels.NumericalFailure`), is
# outside the support of RKPPL's density targets: they answer -Inf, as Stan
# rejects a proposal whose ODE solve fails, and every other exception still
# propagates (snag rk-ode-solve-fai-3c664466). WarmupHMC and Pathfinder take
# -Inf as a divergent leaf or a rejected line-search point.

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Stands in for an ODE solve: the solver's typed failure above `limit`, and an
# ordinary error, which is not a numerical failure, below `-limit`.
function _nf_location(m, limit)
    m > limit && throw(ReactiveKernels.ODESolveFailure("test solver", :Unstable, m))
    m < -limit && throw(ArgumentError("not a numerical failure"))
    return 2m
end

const MODEL = @rkppl begin
    mu ~ Normal(0, 1)
    y .~ Normal.(_nf_location(mu, limit), 1.0)
end

const Y = [0.3, -0.1, 0.5, 0.2]

@testset "density targets answer -Inf for a numerical failure only" begin
    plan = MODEL(; limit = 1.5) | (; y = Y)
    built = build_kernel(plan)
    @test built.layout.total == 1
    good, failing, buggy = [0.4], [2.0], [-2.0]
    for nonallocating in (:auto, false)
        q = prepare_sampler(built, plan, good; backend = BACKEND, nonallocating)
        g = zeros(1)
        expected = sampler_value_and_gradient!(q, g, good)
        expected = (expected[1], copy(expected[2]))
        @test isfinite(expected[1]) && all(isfinite, expected[2])
        @test q(good) == expected[1]

        @test q(failing) == -Inf
        value, returned = sampler_value_and_gradient!(q, g, failing)
        @test value == -Inf
        @test returned === g && all(isnan, g)
        @test LogDensityProblems.logdensity(q, failing) == -Inf
        value, gradient = LogDensityProblems.logdensity_and_gradient(q, failing)
        @test value == -Inf && length(gradient) == 1

        # Anything else is not outside the support: it propagates.
        @test_throws ArgumentError q(buggy)
        @test_throws ArgumentError sampler_value_and_gradient!(q, g, buggy)
        @test_throws ArgumentError LogDensityProblems.logdensity_and_gradient(q, buggy)
        # The query evaluates the next point as before.
        @test sampler_value_and_gradient!(q, g, good) == expected
        @test q(good) == expected[1]
    end
    # The retained presets have no value there: that call throws the failure.
    q = prepare_sampler(built, plan, good; backend = BACKEND, retain = (:pointwise,))
    @test_throws ReactiveKernels.ODESolveFailure sampler_value_gradient_and_retained!(q, zeros(1), failing)
    @test first(sampler_value_gradient_and_retained!(q, zeros(1), good)) == q(good)
end

# The check reads what a program holds (`numerical_failure.jl`). Elements
# whose type says everything, such as a non-allocating kernel's per-cell
# buffers, are judged by that type alone; an element type that can hold
# anything is still read element by element.
@testset "plain-data buffers are judged by their element type" begin
    PPL = ReactiveKernelsPPL
    scan() = PPL._FailureScan(PPL._numerical_failure_free_roots(), Base.IdSet{Any}(),
                              Ref{Any}(nothing))
    cells = [zeros(3) for _ in 1:2048]
    s = scan()
    @test PPL._failure_free(s, cells)
    # The outer vector alone: no cell was read.
    @test length(s.seen) == 1
    @test !PPL._numerical_failure_possible(Any[cells, [Int[] for _ in 1:3], fill(1.0, 2, 2)])
    for f in PPL._ODE_FUNCTIONS
        @test PPL._numerical_failure_possible([Any[f]])
        @test PPL._numerical_failure_possible(Any[cells, Any[f]])
    end
end

# Every preparation of a shared build holds the same compiled bodies and model
# functions, so the check keeps each one's answer for the world it read it in.
# A method added to what one calls moves the world, and it is read again. What
# reads a mutable value (a constant container of functions) is read on every
# check: its contents can change in the same world.
@testset "the program check reads a compiled body again in a new world" begin
    PPL = ReactiveKernelsPPL
    caller = Core.eval(@__MODULE__, :(module SamplerWorldCaller
        _world_caller_helper(x) = x + 1
        const _world_table = Any[exp]
    end))
    RGFs = ReactiveKernels.RuntimeGeneratedFunctions
    RGFs.init(caller)
    name = gensym(:world_helper)
    Core.eval(PPL.PPLGeneratedModels, :($name(x) = 2x))
    helper = getglobal(PPL.PPLGeneratedModels, name)
    body = RGFs.RuntimeGeneratedFunction(caller, caller,
        :(x -> $(GlobalRef(PPL.PPLGeneratedModels, name))(x)))
    @test PPL._numerical_failure_witness(body) === nothing
    # Kept for this world: the body and the model function it calls.
    @test haskey(PPL._BODY_ANSWERS, typeof(body))
    @test haskey(PPL._METHOD_ANSWERS, typeof(helper))
    @test PPL._numerical_failure_witness(body) === nothing
    Core.eval(PPL.PPLGeneratedModels,
        :($name(x::Int) = $(GlobalRef(caller, :_world_caller_helper))(x)))
    @test occursin("_world_caller_helper", repr(PPL._numerical_failure_witness(body)))
    @test PPL._numerical_failure_possible(body)
    @test PPL._numerical_failure_possible((helper,))
    # A body that reads a constant container is not kept.
    reader = RGFs.RuntimeGeneratedFunction(caller, caller, :(x -> _world_table[1](x)))
    @test PPL._numerical_failure_witness(reader) === nothing
    @test !haskey(PPL._BODY_ANSWERS, typeof(reader))
    caller._world_table[1] = caller._world_caller_helper
    @test occursin("_world_caller_helper", repr(PPL._numerical_failure_witness(reader)))
end

end
