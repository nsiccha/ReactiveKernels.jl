using Test, ReactiveKernels, DifferentiationInterface
import Enzyme

@kernel runtime_alias_energy(raw::Vector{Float64}, scale::Float64) = begin
    left = copy(raw)
    right = left
    other = right
    total = scale * (sum(abs2, left) + 2sum(abs2, right))
    return total
end

@testset "default authored alias boundary" begin
    g = Graph()
    q, alias, density = value!(g,:q,Float64), value!(g,:alias,Float64), value!(g,:density,Float64)
    g.aliases[alias.id] = q.id
    add!(g,q=>density,abs2)
    spec = KernelSpec(g,Dict{Symbol,Value}(:q=>q,:alias=>alias,:density=>density),
        [:q,:alias,:density],[:q,:alias],[:density])
    ad = prepare_ad(spec,AutoEnzyme(mode=Enzyme.Reverse),1.0,1.0;active=:alias,want=:density)
    @test ad_gradient(ad,2.0,2.0) ≈ 4.0
    @test_throws ArgumentError ad_gradient(ad,1.0,2.0)
end

@testset "runtime alias inputs select their canonical derivative" begin
    k = prepare(runtime_alias_energy; have=(:left,:right,:scale), want=:total)
    @test ReactiveKernels.canon_id(runtime_alias_energy.graph,runtime_alias_energy[:left].id) ==
        ReactiveKernels.canon_id(runtime_alias_energy.graph,runtime_alias_energy[:right].id)
    @test Tuple(v.name for v in inputs(k)) == (:left,:right,:scale)
    backend = AutoEnzyme(mode=Enzyme.Reverse)
    for n in (0,1,7,31)
        x = Float64.(1:n) ./ 7
        saved = copy(x)
        identical = prepare_ad(k,backend,x,x,2.0;active=:right)
        value, gradient = ad_value_and_gradient(identical,x,x,2.0)
        @test value ≈ 6sum(abs2,x)
        @test gradient ≈ 12 .* x
        @test x == saved
        for port in (:left,:right,:other, runtime_alias_energy[:left], runtime_alias_energy[:right])
            ad = prepare_ad(k,backend,x,copy(x),2.0;active=port)
            value, gradient = ad_value_and_gradient(ad,x,copy(x),2.0)
            reference = Enzyme.gradient(Enzyme.Reverse, z -> 6sum(abs2,z), x)[1]
            @test value ≈ 6sum(abs2,x)
            @test gradient ≈ reference
            @test gradient ≈ 12 .* x
            @test x == saved
        end
        scale_ad = prepare_ad(k,backend,x,copy(x),2.0;active=:scale)
        value, gradient = ad_value_and_gradient(scale_ad,x,copy(x),3.0)
        @test value ≈ 9sum(abs2,x)
        @test gradient ≈ 3sum(abs2,x)
    end
    @test_throws ArgumentError prepare_ad(k,backend,[1.0],[1.0],2.0;active=(:left,:right))
    @test_throws ArgumentError ad_value_and_gradient(
        prepare_ad(k,backend,[1.0],[1.0],2.0;active=:right),[1.0],[2.0],2.0)
    for name in (:left,:right)
        bound = NamedTuple{(name,)}(([1.0,2.0],))
        residual = prepare(runtime_alias_energy;have=(:left,:right,:scale),want=:total,bound)
        active = name === :left ? :right : :left
        ad = prepare_ad(residual,backend,[1.0,2.0],2.0;active)
        value, gradient = ad_value_and_gradient(ad,[1.0,2.0],2.0)
        @test value == 30.0
        @test gradient == [0.0,0.0]
        @test_throws ArgumentError ad_value_and_gradient(ad,[1.0,3.0],2.0)
    end
end
