# Backend-only reproducer for loops of test/test_nonallocating_wrapped_arrays.jl:
# a pass fills a buffer from the array of the pass before, or makes a new array
# where that array is the buffer itself. Registered Enzyme 0.13.233 and 0.13.234
# on Julia 1.12.7 give a wrong value and gradient from the second pass on, without
# an error (5.5 for 8.5 after two passes). Another form ended in a segmentation fault
# there: the buffer passed as it is and not in a `Ref`, the loop `for i in 1:3`
# without `@simd`, and no comparison of the `axes`. Registered 0.13.233 on Julia 1.10.12
# is right, and so is Enzyme dogfood 0.13.234 (libEnzyme 9ed4dae4) on Julia 1.12.7.
# No RK package is needed here.
using Enzyme, Test

@inline function next(cache, v)
    turned = view(v, length(v):-1:1)
    if axes(cache) == axes(turned) && parent(turned) !== cache
        @inbounds @simd for i in eachindex(cache)
            cache[i] = turned[i] + 1.0
        end
        return cache
    end
    @noinline Base.Broadcast.materialize(Base.broadcasted(+, turned, 1.0))
end
function loss(x, w, n, slot)
    v = x
    for _ in 1:n
        v = next(slot[], v)
    end
    w[1] * v[1] + w[2] * v[2] + w[3] * v[3]
end

@testset "a loop that fills an array or makes a new one, $n passes" for n in 1:3
    x, w, gradient = [1.0, 2.0, 3.5], [0.5, -1.0, 2.0], zeros(3)
    after = foldl((v, _) -> reverse(v) .+ 1.0, 1:n; init = x)
    @test loss(x, w, n, Ref(zeros(3))) ≈ sum(w .* after)
    _, value = autodiff(ReverseWithPrimal, Const(loss), Active, Duplicated(copy(x), gradient),
                        Const(w), Const(n), Duplicated(Ref(zeros(3)), Ref(zeros(3))))
    @test value ≈ sum(w .* after)
    @test gradient ≈ (isodd(n) ? reverse(w) : w)
end
