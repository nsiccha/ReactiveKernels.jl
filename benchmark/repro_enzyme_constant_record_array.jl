# Backend-only reproducer for the integer-Normal marginal sampler's activity
# failure: an active scalar and an unchanged constant array share one record
# written to reusable storage. No ReactiveKernels or PPL code is involved.
# Observed with Julia 1.10.12 and Enzyme 0.13.221.
# Run in an environment containing Enzyme. Static ordinary Reverse must pass
# these assertions; an unsupported backend fails loudly rather than changing
# activity settings or substituting a derivative.
module EnzymeConstantRecordArrayReproducer
using Enzyme, Test

function record_sum!(position, frozen, records)
    for i in eachindex(frozen)
        records[i] = (value = only(position) * i, pointwise = frozen[i])
    end
    sum(record.value for record in records)
end

@testset "ordinary Reverse of constant-array records in reused storage" begin
    for n in (2, 6)
        @testset "records=$n" begin
            frozen = [[Float64(i), -0.5] for i in 1:n]
            saved = deepcopy(frozen)
            records = [(value = 0.0, pointwise = zeros(length(v))) for v in frozen]
            shadow = Enzyme.make_zero(records)
            position, gradient = [0.25], zeros(1)
            @test record_sum!(position, frozen, copy(records)) == 0.25 * sum(1:n)
            Enzyme.autodiff(Enzyme.Reverse, record_sum!, Enzyme.Active,
                Enzyme.Duplicated(position, gradient), Enzyme.Const(frozen),
                Enzyme.Duplicated(records, shadow))
            @test gradient == [Float64(sum(1:n))]
            @test frozen == saved && position == [0.25]
        end
    end
end
end
