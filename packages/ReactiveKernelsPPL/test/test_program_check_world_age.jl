module PPLProgramCheckWorldAgeTests
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, Test
using DifferentiationInterface: AutoEnzyme

# Every preparation first checks that the binding generates the program its
# build was made from (`_check_built_program`). Generating it reads the
# model's own bindings, such as a helper function, and a caller that
# evaluates a model and prepares it in one function is older than those.
# Julia 1.12 and later print "WARNING: Detected access to binding
# `….location` in a world prior to its definition world" for such a read and
# announce an error in later versions; under `--depwarn=error`, `isdefined`
# already answers `false` there, so such a read takes the binding for absent.
# `prepare_query` printed it: the check generated the program in the caller's
# world, and `kernel_expr` ran its finishing passes there. `build_kernel`
# generates it behind `Base.invokelatest`, and so do the check, `kernel_expr`
# and `density_factors` now, and `prepare_sampler`'s replay of a cached build.

const BACKDATED = "in a world prior to its definition world"
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# The value of `f()` and what it wrote to the process's standard error,
# Julia's runtime warnings included: they go to the file descriptor itself.
function stderr_text(f)
    mktemp() do path, io
        result = redirect_stderr(f, io)
        flush(io)
        (; result, text = read(path, String))
    end
end

# A model newer than its caller, with its own helper binding (Julia warns
# once per binding). The helper fails like an ODE solve above 1.5.
function caller_evaluated(scale)
    mod = Module(gensym(:ProgramCheckWorldAge))
    Core.eval(mod, :(using ReactiveKernels, ReactiveKernelsPPL))
    Core.eval(mod, :(location(m) = m > 1.5 ?
        throw(ReactiveKernels.ODESolveFailure("test solver", :Unstable, m)) : 2m))
    model = Core.eval(mod, :(@rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(location(mu), $scale)
    end))
    plan = model() | (; y = [0.3, -0.1, 0.5])
    return (; plan, built = build_kernel(plan))
end

refusal(f) = try
    f()
    nothing
catch err
    err
end

# The capture sees the warning when there is one: an older-world read of a
# binding defined after this function's world.
function backdated_control()
    scope = Module(gensym(:BackdatedControl))
    Core.eval(scope, :(helper() = 1))
    stderr_text(() -> refusal(() -> getglobal(scope, :helper)))
end
backdated_seen(control) = VERSION < v"1.12" ||
    occursin(BACKDATED, control.text) || control.result isa UndefVarError

# Every preparation runs in this function's world, older than its models.
function older_world_preparations(good)
    control = backdated_control()
    a, b, c, d, e = (caller_evaluated(1.0) for _ in 1:5)
    other = caller_evaluated(2.0)
    query = stderr_text(() -> prepare_query(a.built, a.plan, :sampler))
    sampler = stderr_text(() -> prepare_sampler(b.built, b.plan, good; backend = BACKEND))
    factors = stderr_text(() -> density_factors(c.built, c.plan))
    # A binding that generates another program is still refused.
    refused = stderr_text(() -> refusal(() -> prepare_query(d.built, other.plan, :sampler)))
    # The generator itself, which the check and `model_view` call.
    program = stderr_text(() -> kernel_expr(e.plan, e.built.layout))
    return (; control, query, sampler, factors, refused, program)
end

@testset "an older-world caller prepares without reading the model's bindings in its world" begin
    good, failing = [0.4], [2.0]
    r = older_world_preparations(good)
    @test backdated_seen(r.control)
    for step in (:query, :sampler, :factors, :refused, :program)
        @test !occursin(BACKDATED, getproperty(r, step).text)
    end
    @test r.refused.result isa ContractValidationError
    @test occursin("this binding generates a different program", sprint(showerror, r.refused.result))

    # mu ~ Normal(0, 1), y .~ Normal.(2mu, 1) at mu = 0.4.
    y = [0.3, -0.1, 0.5]
    density = -0.5 * (good[1]^2 + sum(abs2, y .- 2good[1])) - 2log(2π)
    gradient = -good[1] + 2sum(y .- 2good[1])
    @test Base.invokelatest(r.query.result, good) ≈ density
    q = r.sampler.result
    g = zeros(1)
    @test Base.invokelatest(q, good) ≈ density
    value, returned = Base.invokelatest(sampler_value_and_gradient!, q, g, good)
    @test value ≈ density && returned ≈ [gradient]
    # A numerical failure is outside the support, as before.
    @test Base.invokelatest(q, failing) == -Inf
    value, returned = Base.invokelatest(sampler_value_and_gradient!, q, g, failing)
    @test value == -Inf && all(isnan, returned)
    @test [f.site for f in select_factors(r.factors.result)] == [:mu]
    @test ReactiveKernelsPPL._same_program(ReactiveKernelsPPL._program_identity(r.program.result),
        caller_evaluated(1.0).built.program)
end

# A sampler of a build from a `KernelBuildCache` prepares on the cache's private
# build, which `prepare_sampler` replays (`_replayed_sampler_spec`). The replay
# resolves the program's call of the caller's helper in the model's module, and
# ran in the caller's world: `test_rebinding_preparation.jl`'s cached build
# that calls other functions printed the warning for `adjustment`. Julia prints
# it by default and under `--depwarn=yes`, which `Pkg.test` passes, so this
# testset checks the printed text. Under `--depwarn=error` the read throws
# instead, and the replay still returned a build whose sampler gave the same
# values: this testset passes there with or without the barrier.
const CACHED_SOURCE = quote
    a ~ Normal(0, 1)
    mu = adjustment(a)
    y ~ Normal(mu, 1)
end

# One binding of a cached build calling `adjustment(a) = a + shift`, from its
# lowering to its sampler's density and gradient at each of `points`, all in
# this function's world, older than the model's module.
function older_world_cached_sampler(shift, cache, points)
    mod = Module(gensym(:CachedSamplerWorldAge))
    Core.eval(mod, :(const adjustment = $(ReactiveKernels.compile(:(x -> x + $shift)))))
    data = (; y = 0.0)
    stderr_text() do
        plan = bind_data(lower_rkppl(CACHED_SOURCE, data; mod, conditioned = (:y,)), data)
        built = build_kernel(plan; cache)
        q = prepare_sampler(built, plan, [0.5]; backend = BACKEND)
        evaluations = map(points) do a
            value, gradient = sampler_value_and_gradient!(q, zeros(1), [a])
            (; a, density = q([a]), value, gradient)
        end
        (; plan, built, evaluations)
    end
end

@testset "an older-world caller prepares a cached build's sampler on its private build" begin
    @test backdated_seen(backdated_control())
    cache = KernelBuildCache()
    for shift in (1.0, 4.0, 1.0)
        r = older_world_cached_sampler(shift, cache, (0.5, -1.25))
        @test !occursin(BACKDATED, r.text)
        (; plan, built, evaluations) = r.result
        shared = ReactiveKernelsPPL._sampler_build(built, plan).spec
        @test shared === cache.shared.spec && shared !== built.spec
        for e in evaluations
            expected = -log(2π) - (e.a^2 + (e.a + shift)^2) / 2
            @test e.density ≈ expected && e.value ≈ expected
            @test only(e.gradient) ≈ -e.a - (e.a + shift)
        end
    end
end

end
