module StableLogisticBroadcastTests

using Test, ReactiveKernels, MutatingFunctions
using LogExpFunctions: logistic, loglogistic
using Base.Broadcast: Broadcasted, DefaultArrayStyle

@kernel log_probability(x) = y = log.(logistic.(x))

struct Own{Mode} <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(x::Own) = size(x.data)
Base.getindex(x::Own, i::Int) = x.data[i]

Base.broadcasted(::typeof(logistic), x::Own{:absolute}) = Base.broadcasted(abs, x.data)
Base.broadcasted(::typeof(logistic), x::Own{:eager}) = abs.(x.data)
# Same function, different operand.
Base.broadcasted(::typeof(logistic), x::Own{:half}) =
    Base.broadcasted(logistic, Base.broadcasted(*, 0.5, x.data))
# Even the operand type can stay the same.
Base.broadcasted(::typeof(logistic), x::Own{:same}) =
    Broadcasted(DefaultArrayStyle{1}(), logistic, (Own{:same}(0.5 .* x.data),))
# Only the outer call has a method of its own.
Base.broadcasted(::typeof(log), bc::Broadcasted{DefaultArrayStyle{1},A,typeof(logistic),Tuple{Own{:outer}}}) where {A} =
    Base.broadcasted(abs, only(bc.args).data)

@testset "log of a dotted logistic uses the array's broadcast methods" begin
    k = prepare(log_probability)
    for T in (Own{:absolute}, Own{:eager}, Own{:half}, Own{:same}, Own{:outer})
        reused = prepare_nonallocating(log_probability, T(fill(-2.0, 8)))
        for data in (fill(-2.0, 8), [1.0, -4.0, 0.5], Float64[], [-0.5])
            x = T(copy(data))
            expected = log.(logistic.(x))
            @test k(x) ≈ expected
            @test reused(x) ≈ expected
            @test x.data == data
        end
    end

    # The same untyped kernel still gives finite answers in the tail.
    x = [-1000.0, -2.0, 0.5, 40.0]
    @test k(x) ≈ loglogistic.(x)
    @test prepare_nonallocating(log_probability, x)(x) ≈ loglogistic.(x)
    t = Tuple(x)
    @test k(t) == loglogistic.(t)
    @test prepare_nonallocating(log_probability, t)(t) == loglogistic.(t)
end

end
