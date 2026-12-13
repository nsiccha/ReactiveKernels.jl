# julia --check-bounds=yes --project=<Enzyme environment> benchmark/repro_enzyme_checked_store.jl
#
# Reduced from test_nonallocating_sweep_order.jl. Both stores execute the
# same product for every valid index. The only other path throws. On Julia
# 1.10.12 with libEnzyme 80686675, spelling out the bounds check changes
# whether ordinary Reverse suppresses a zero adjoint times infinity.
using Enzyme, Test

@inline function checked!(v, x, b, i)
    t = x * b
    @boundscheck checkbounds(v, i)
    @inbounds v[i] = t
end

@inline function expanded!(v, x, b, i)
    t = x * b
    @boundscheck if !(1 <= i <= length(v))
        throw(BoundsError(v, i))
    end
    @inbounds v[i] = t
end

function score!(store!, v, x, b, i, j, weight)
    @inbounds store!(v, x, b, i)
    @inbounds weight * v[j] - x
end

function run_store(store!, b, j, weight)
    v = [0.0, 1.0]
    grads, value = autodiff(ReverseWithPrimal, score!, Active, Const(store!),
        Duplicated(v, zero(v)), Active(1.0), Const(b), Const(1), Const(j), Const(weight))
    (; v, value, dx = grads[3])
end

@testset "bounds checks on a store with a zero adjoint" begin
    # When the stored value is read, the multiply and add in dx can
    # contract. Print the two roundings for diagnosis only.
    for store! in (checked!, expanded!)
        @show store! run_store(store!, 1 + 2.0^-27, 1, 1 - 2.0^-27)
    end
    # Reading only the other entry leaves the product's adjoint zero.
    a = run_store(checked!, Inf, 2, 1.0)
    b = run_store(expanded!, Inf, 2, 1.0)
    @test a.v == b.v == [Inf, 1.0]
    @test a.value == b.value == 0.0
    @test isequal(a.dx, b.dx)
end
