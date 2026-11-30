# Strict density, retained-program and ordinary reverse-mode acceptance for
# the four announcement models. RKPPL_WREN_AD=0 runs the primal/structure
# increment in an interpreted development session; the default checks AD.
isdefined(@__MODULE__, :WrenAnnouncementModels) || include("wren_announcement_models.jl")

module WrenAnnouncementAcceptance
using Test, LinearAlgebra, ReactiveKernelsPPL
using ReactiveKernelsPPL: from_wren
using WrenCore: WrenCore
using LogExpFunctions: softmax
using ..WrenAnnouncementModels: MODELS, fixture, reference_gradient

const CHECK_AD = get(ENV, "RKPPL_WREN_AD", "1") == "1"
if CHECK_AD
    using Enzyme, DifferentiationInterface
end
BLAS.set_num_threads(1)

@testset "exact announcement programs: density and retained structure" begin
    for constructor in MODELS
        programs = Expr[]
        for (n, d, c) in ((0, 2, 3), (1, 2, 3), (4, 2, 3), (7, 3, 4))
            f = fixture(n, d, c)
            original = deepcopy(f)
            model = constructor(f.X, f.y, c) | (; f.y)
            bound = from_wren(model)
            built = build_kernel(bound)
            u = unconstrain(built.layout, (; f.W, f.b))
            push!(programs, Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
            if n == 0 && nameof(constructor) === :mnist_manual
                # The authored sum(log, empty_vector) has no Julia empty
                # identity. Preserve that error rather than inventing one.
                @test_throws MethodError WrenCore.logjoint(model,
                    WrenCore.VarNamedTuple(; f.W, f.b))
                @test_throws MethodError begin
                    query = prepare_query(built, bound, :sampler)
                    Base.invokelatest(query, u)
                end
                continue
            end
            reference = WrenCore.logjoint(model, WrenCore.VarNamedTuple(; f.W, f.b))
            query = prepare_query(built, bound, :sampler)
            @test Base.invokelatest(query, u) - logjac(built.layout, u) ≈ reference rtol=1e-11
            if CHECK_AD
                println("AD_START model=", nameof(constructor), " n=", n, " d=", d, " c=", c)
                flush(stdout)
                sampler = prepare_sampler(built, bound, u;
                    backend=AutoEnzyme(; mode=Enzyme.Reverse))
                value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
                @test value ≈ reference rtol=1e-11
                # These Normal parameters have identity transforms; packing
                # the analytic derivative follows the same named layout.
                expected = unconstrain(built.layout, reference_gradient(f))
                @test gradient ≈ expected rtol=1e-9 atol=1e-10
            end
            @test f == original
            println("ACCEPTANCE_PASS model=", nameof(constructor), " n=", n,
                " d=", d, " c=", c, " ordinary_reverse=", CHECK_AD)
            flush(stdout)
        end
        @test all(==(first(programs)), programs)
    end
end
end
