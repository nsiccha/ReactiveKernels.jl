module DataArgumentStorageChecks
using Test, ReactiveKernels, ReactiveKernelsPPL
import Distributions as D

storage_logdensity(y, a) = -sum(abs2, y .- a)

@testset "generated array inputs accept view storage at each rank" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        y ~ LogDensity(storage_logdensity, a)
    end
    for dims in ((3,), (3, 2), (3, 2, 2))
        source = reshape(collect(0.1:0.1:0.1prod(dims)), dims)
        y = view(source, 1:2, ntuple(_ -> Colon(), length(dims) - 1)...)
        fit = model() | (;y)
        built, u = build_kernel(fit), [0.3]
        expected = storage_logdensity(y, only(u))
        @test Base.invokelatest(prepare_query(built, fit, :likelihood), u) ≈ expected
        # Exercise the emitted input declaration on a raw cut too.
        query = ReactiveKernels.prepare(built.spec; have=(:unconstrained, :y),
            want=(:likelihood,), bound=(;y))
        @test Base.invokelatest(query, u) ≈ expected
    end
end

@testset "bound scalar prior arguments cross numeric ports" begin
    src = quote
        a ~ Normal(m, 1)
    end
    for m in (0.4, 0.4f0, Int16(2))
        fit = bind_data(lower_rkppl(src, (;m); mod=@__MODULE__), (;m))
        built, u = build_kernel(fit), [0.3]
        for value in (m, m + one(m))
            data = bind_data(fit, (;m=value))
            @test Base.invokelatest(prepare_query(built, data, :prior), u) ≈
                D.logpdf(D.Normal(value, 1), only(u))
        end
    end
end

@testset "raw cuts accept absent scalar observations" begin
    for (rhs, y) in ((:(Normal(a, 1)), 0.4), (:(Normal(a, 1)), 0.4f0),
            (:(Binomial(5, 0.4)), 2), (:(Binomial(5, 0.4)), Int16(2)))
        @testset "$(typeof(y))" begin
            src = quote
                a ~ Normal(0, 1)
                y ~ $rhs
            end
            fit = bind_data(lower_rkppl(src, (;y); conditioned=(:y,),
                mod=@__MODULE__), (;y))
            built, u = build_kernel(fit), [0.3]
            law = y isa Integer ? D.Binomial(5, 0.4) : D.Normal(only(u), 1)
            @test Base.invokelatest(prepare_query(built, fit, :likelihood), u) ≈
                D.logpdf(law, y)
            design = bind_data(fit, NamedTuple())
            @test build_kernel(design).program == built.program
            @test Base.invokelatest(prepare_query(built, design, :prior), u) ≈
                D.logpdf(D.Normal(), only(u))
            names = Tuple(sort!(collect(keys(design.columns))))
            bound = NamedTuple{names}(Tuple(design.columns[k] for k in names))
            query = ReactiveKernels.prepare(built.spec;
                have=(:unconstrained, names...), want=(:a,), bound)
            @test Base.invokelatest(query, u) ≈ only(u)
            other = y isa Integer ? Float64(y) : Int(round(y))
            @test_throws MethodError ReactiveKernels.prepare(built.spec;
                have=(:unconstrained, names...), want=(:a,),
                bound=NamedTuple{names}((other,)))
            @test_throws ReactiveKernelsPPL.AbsentObservationError Base.invokelatest(
                ReactiveKernels.prepare(built.spec; have=(:unconstrained, names...),
                    want=(:likelihood,), bound), u)
        end
    end
end

# A whole vector observed through a caller-owned law and conditioned with `|`
# is an alias of its input port, so a query binds it by the declaration's
# name, as the docs example `changepoint.jl` does (`bound = (; y)`). Only a
# conditioned scalar's read refuses an absence marker
# (`_conditioned_scalar_value`); an array input's signature admits none.
@testset "a conditioned array declaration binds by its name" begin
    src = quote
        a ~ Normal(0, 1)
        y ~ LogDensity(storage_logdensity, a)
        s = sum(y) + a
    end
    y = [0.2, -0.1, 0.4]
    fit = bind_data(lower_rkppl(src, (:y,); conditioned=(:y,), mod=@__MODULE__), (; y))
    built, u = build_kernel(fit), [0.3]
    @test Base.invokelatest(prepare_query(built, fit, (:s,)), u) ≈ sum(y) + only(u)
    for yy in (y, [1.0, 2.0, -0.5])
        query = ReactiveKernels.prepare(built.spec; have = built.spec.have_names,
            want = (:s,), bound = (; y = yy))
        @test Base.invokelatest(query, u) ≈ sum(yy) + only(u)
    end
end
end
