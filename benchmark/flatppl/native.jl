# The native evaluation does not load any FlatPPL output.
import ReactiveKernels as RK, ReactiveKernelsPPL as P
import Enzyme, MutatingFunctions, JSON
using DifferentiationInterface: AutoEnzyme
using Test
include("fixtures.jl")

function reference(built, plan)
    names = string.(collect(P.coordinate_names(built.layout)))
    positions = [zeros(length(names)), [0.23sin(1.07j) for j in eachindex(names)],
                 [0.41cos(0.53j) for j in eachindex(names)]]
    q = P.prepare_sampler(built, plan, first(positions);
                          backend=AutoEnzyme(; mode=Enzyme.Reverse), warm=true)
    predictor = P.prepare_query(built, plan, (:mu,))
    g = similar(first(positions))
    points = map(positions) do u
        lp, grad = P.sampler_value_and_gradient!(q, g, u)
        @test isfinite(lp) && all(isfinite, grad)
        @test lp ≈ q(u)
        (; u, lp, gradient=copy(grad), mu=copy(predictor(u)))
    end
    (; names, points)
end

function references(root)
    dir = mkdir(joinpath(root, "native"))
    for case in cases()
        println("Native ", case.name)
        flush(stdout)
        built, plan = fixture(case.kind, case.n; case.options...)
        ref = reference(built, plan)
        write(joinpath(dir, case.name * ".json"), JSON.json(ref))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    @testset "Native RK" references(mkpath(only(ARGS)))
end
