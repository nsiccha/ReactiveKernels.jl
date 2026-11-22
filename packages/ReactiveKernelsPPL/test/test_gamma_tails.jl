module GammaEvidenceTailTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme

@testset "Gamma reads an inline or named log scale" begin
    for named in (false, true)
        source = quote
            t ~ Normal(0, 100)
        end
        value = :(exp.(t .+ x))
        if named
            push!(source.args, :(sigma = $value))
            value = :sigma
        end
        push!(source.args, :(y .~ Gamma.(2.0, $value)))
        data = (; x = [-0.2, 0.3], y = [0.7, 1.2])
        bound = bind_data(lower_rkppl(source, data; conditioned = (:y,)), data)
        @test only(bound.responses).link === ReactiveKernelsPPL.LogLink
        built = build_kernel(bound)
        kernel = prepare_query(built, bound, :sampler)
        for t in (0.1, 800.0)
            eta = t .+ data.x
            scaled = data.y .* exp.(-eta)
            expected = sum(log.(data.y) .- 2 .* eta .- scaled) -
                log(2pi) / 2 - log(100) - t^2 / 20000
            Base.invokelatest() do
                @test kernel([t]) ≈ expected
                @test only(only(Enzyme.gradient(Enzyme.Reverse, kernel, [t]))) ≈
                    sum(scaled .- 2) - t / 10000
            end
        end
    end
end

@testset "another response can read the named Gamma scale" begin
    source = quote
        t ~ Normal(0, 1)
        sigma = exp.(t .+ x)
        y .~ Gamma.(2.0, sigma)
        z .~ Normal.(sigma, 1.0)
    end
    data = (; x = [-0.3, 0.4], y = [0.7, 1.2], z = [-0.4, 1.5])
    bound = bind_data(lower_rkppl(source, data; conditioned = (:y, :z)), data)
    built = build_kernel(bound)
    kernel = prepare_query(built, bound, :pointwise)
    pointwise = Base.invokelatest(kernel, [0.2])
    eta = 0.2 .+ data.x
    @test pointwise.y ≈ log.(data.y) .- 2 .* eta .- data.y .* exp.(-eta)
    @test pointwise.z ≈ -log(2pi) / 2 .- (data.z .- exp.(eta)).^2 ./ 2
end

@testset "Gamma interval evidence retains underflowed tail masses" begin
    expr = quote
        t ~ Normal(0.0,10.0)
        scale = exp(t)
        y .~ interval_censored.(Gamma.(2.0,scale),hi)
    end
    for (lo,hi) in ((800.0,802.0),(1e-200,2e-200)), t in (0.0,0.2)
        data = (; y=[lo], hi=[hi])
        bound = bind_data(lower_rkppl(expr,data;conditioned=(:y,)),data)
        built = build_kernel(bound)
        f = prepare_query(built,bound,:sampler)
        u = unconstrain(built.layout,(;t))
        expected, derivative = setprecision(BigFloat,2048) do
            scale = exp(BigFloat(t))
            a,b = BigFloat(lo)/scale,BigFloat(hi)/scale
            upper(z) = exp(-z)*(1+z)
            mass = upper(a)-upper(b)
            (Float64(log(mass))-log(2pi)/2-log(10)-t^2/200,
                Float64((a^2*exp(-a)-b^2*exp(-b))/mass)-t/100)
        end
        Base.invokelatest() do
            @test f(u) ≈ expected rtol=2e-12 atol=2e-11
            gradient = only(Enzyme.gradient(Enzyme.Reverse,f,u))
            @test all(isfinite,gradient)
            @test only(gradient) ≈ derivative rtol=2e-10 atol=2e-9
        end
    end
end
end
