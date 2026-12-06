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
# and `density_factors` now.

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

# Every preparation runs in this function's world, older than its models.
function older_world_preparations(good)
    # The capture sees the warning when there is one: an older-world read of
    # a binding defined after it.
    scope = Module(gensym(:BackdatedControl))
    Core.eval(scope, :(helper() = 1))
    control = stderr_text(() -> refusal(() -> getglobal(scope, :helper)))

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
    if VERSION >= v"1.12"
        @test occursin(BACKDATED, r.control.text) || r.control.result isa UndefVarError
    end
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

end
