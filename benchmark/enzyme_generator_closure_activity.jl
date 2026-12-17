# Backend-only reproducer for a nested generator sum over a closure: the
# reference gradient of test/test_indexed_invariants.jl. Registered Enzyme
# 0.13.224 on Julia 1.10.12 returns the gradient. Enzyme dogfood 875a279fa
# (libEnzyme 3f8006c8) throws EnzymeRuntimeActivityError in `foldl_impl` of the
# closure's `MappingRF`, at a select of two boxed `Float64` results (Enzyme
# snag `dogfood-runtime-d7aa5f73`). No RK package is needed here.
using Enzyme, Test

@testset "nested generator sum over a closure" begin
    events = [Bool[true, false, true], Bool[false, true, true], Bool[true, true, false]]
    p = [-0.4 0.3; 0.2 -0.7; 0.8 0.1]
    exp_ref(mat) = sum(sum(sum(ev[j] ? exp(mat[j, k]) : exp(-mat[j, k]) for j in eachindex(ev))
                           for k in axes(mat, 2)) for ev in events)
    expected = sum(ev -> [ev[j] ? exp(p[j, k]) : -exp(-p[j, k]) for j in axes(p, 1), k in axes(p, 2)],
                   events)
    g = zero(p)
    autodiff(Reverse, exp_ref, Active, Duplicated(copy(p), g))
    @test g ≈ expected
end
