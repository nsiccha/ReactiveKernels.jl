# A generated program may hold a module as a literal value: the core writes a
# power whose exponent is a variable as a call of `Core.getglobal(<module>, :^)`.
# `prepare_nonallocating` copies the program of a block before it reads which
# arrays the block keeps, and `deepcopy` refuses a `Module`.
module NonallocatingModuleLiterals
using MutatingFunctions, ReactiveKernels, Test

@kernel ml_power(q::Vector{Float64}, n::Int) = begin
    (lp::Float64, g::Vector{Float64}) = begin
        g = zeros(length(q))
        p = q[1]^n
        g[1] += p
        (p, g)
    end
end
ml_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))

@testset "a block whose generated program holds a module" begin
    plain = prepare(ml_power; want = (:lp, :g))
    kept = prepare_nonallocating(ml_power, [0.3, 0.2], 3; want = (:lp, :g))
    # The first input twice and once more at the end: a buffer that was not
    # written again would show the values of the call before.
    for (q, n) in (([0.3, 0.2], 3), ([0.3, 0.2], 3), ([1.5, -2.0, 0.25], 2), ([0.3, 0.2], 3))
        @test isequal(kept(q, n), plain(q, n))
        @test ml_bytes(kept, q, n) == 0
    end
end

end
