# Backend-only reproduction for Enzyme/snags/enzyme-load-floa-94d16dc1.
# Run in a fresh Julia process with an environment providing Enzyme:
#   julia --startup-file=no --project=<env> benchmark/cpp_logexp_domain_error_repro.jl
# Julia 1.10 + GPUCompiler 2.27.0 installs a device throw(nothing) specialization
# when Enzyme loads. Do not warm these Base methods before importing Enzyme:
# that can hide the problem. No ReactiveKernels or generated C++ is involved.
# The tracked GPUCompiler repair is Enzyme/todos/2026-12-07T12-49-46-576-1ixoxdx.
using Enzyme, Test

@testset "Native domain errors after loading Enzyme" begin
    for f in (log, sqrt), T in (Float16, Float32, Float64)
        @test_throws DomainError f(-one(T))
    end
    @test_throws DomainError throw(DomainError(-1f0, "negative"))
end
