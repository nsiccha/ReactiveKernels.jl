module StratifiedLocalityTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme, DifferentiationInterface
include("fixtures/stratified_laws.jl")
const F = StratifiedLawFixture
const REVERSE = AutoEnzyme(; mode=Enzyme.Reverse)
nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 1

function partition_case(model, K, G, S)
    fx = F.build(model, K, G; S)
    u, label = fx.u, first(fx.data.g)
    rows = fx.data.g .== label
    oracle(v) = sum(F.oracle(fx, v; noncentred=true).likelihood[rows])
    p = prepare_partition(fx.built, fx.plan, :y;
        by=(; y=fx.data.g), locality=:error)
    @test p(u, label) ≈ oracle(u)
    p(u, label)
    bytes = @allocated p(u, label)
    sampler = prepare_partition_sampler(fx.built, fx.plan, :y, u;
        by=(; y=fx.data.g), compact=false, locality=:error, backend=REVERSE)
    grad = zeros(length(u))
    value, _ = partition_value_and_gradient!(sampler, grad, u, label)
    @test value ≈ oracle(u)
    footprint = ReactiveKernels.partition_footprint(p.kernel, u, label, nothing).unconstrained
    @test length(footprint) == 2 + 2K + K*(K-1)÷2
    expected = zeros(length(u))
    h = cbrt(eps(Float64))
    for i in footprint
        up, dn = copy(u), copy(u)
        up[i] += h
        dn[i] -= h
        expected[i] = (oracle(up) - oracle(dn)) / (2h)
    end
    # Unselected coordinates have exactly zero adjoints; the selected ones
    # agree with an independent Distributions/host-transform calculation.
    @test grad ≈ expected rtol=2e-6 atol=2e-7
    source = Base.remove_linenums!(deepcopy(kernel_expr(fx.plan, fx.built.layout)))
    prepared = code_expr(p.kernel)
    (; value, grad, names=coordinate_names(fx.built.layout), bytes, source,
        prepared_nodes=nodes(prepared))
end

@testset "stratified overlays retain iteration and partition work as dimensions grow" begin
    cases = map(((2, 6, 2), (2, 600, 2), (4, 7, 3))) do (K, G, S)
        overlay = partition_case(F.OVERLAY, K, G, S)
        baseline = partition_case(F.PER_OBSERVATION, K, G, S)
        @test overlay.names == baseline.names
        @test overlay.value ≈ baseline.value
        @test overlay.grad ≈ baseline.grad
        overlay
    end
    @test cases[1].bytes == cases[2].bytes
    # Compare actual expressions; only line markers are removed. Dimensions
    # and packed offsets remain inputs, even when supplied at binding time.
    @test all(c -> c.source == first(cases).source, cases)
    # Prepared kernels have fresh gensyms. Body counts supplement the exact
    # source check, numerical references and ordinary reverse checks above.
    @test all(c -> c.prepared_nodes == first(cases).prepared_nodes, cases)
end
end
