# A kept program of a bound least-squares sum takes data whose equal index
# entries stand together in runs, and data where they do not, in either order.
# Where the statistics of the later data are refused, its rows are read one by
# one. Before, the program kept from runs then looped over none of them.
module BoundStatisticsRebindingTests
using ReactiveKernels, MutatingFunctions, Test
import Enzyme
using DifferentiationInterface: AutoEnzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal

@kernel keyed(idx, y::Vector{Float64}, a::Vector{Float64}) = begin
    mu = ReactiveKernels._readonly_gather(a, idx)
    terms = plate(y, mu) do yi, mi
        normal(mi, 1.0).logpdf(yi)
    end
    total::Float64 = sum(terms)
    return total
end
# The cell adds a value that no row changes, so the sum starts at zero.
@kernel offset(idx, y::Vector{Float64}, a::Vector{Float64}, s::Float64) = begin
    mu = ReactiveKernels._readonly_gather(a, idx)
    terms = plate(y, mu) do yi, mi
        s + (yi - mi)^2
    end
    total::Float64 = sum(terms)
    return total
end

const A = [0.8 - 0.1i for i in 1:40]
response(idx) = sin.(eachindex(idx)) .+ 0.25
# The index of each row, and the total of `keyed` computed outside Julia.
const ROWS = (
    runs = (repeat([1, 3]; inner = 8), -19.018915996136407),
    mixed = (repeat([1, 3], 8), -19.094886900989888),
    distinct = (collect(16:-1:1), -21.853681958529556),
    distinct40 = (collect(40:-1:1), -121.35184729255126))
const ORDERS = ((:runs, :distinct), (:runs, :distinct40), (:distinct, :runs), (:runs, :mixed), (:mixed, :runs))

function keyed_gradient(idx, y)
    g = zero(A)
    for (i, yi) in zip(idx, y)
        g[i] += yi - A[i]
    end
    g
end
function check(kernel, idx, y, total)
    @test kernel(A) ≈ total rtol = 1e-12
    ad = prepare_ad(kernel, AutoEnzyme(; mode = Enzyme.Reverse), A; active = :a)
    g = zero(A)
    value, _ = ad_value_and_gradient!(ad, g, A)
    @test value ≈ total rtol = 1e-12
    @test g ≈ keyed_gradient(idx, y) rtol = 1e-12
end

@testset "$T, $(first(order)) then $(last(order)), $form" for T in (Int32, Int), order in ORDERS,
                                                               form in ("ordinary", "nonallocating")
    function bind(cache, name)
        idx, total = ROWS[name]
        y = response(idx)
        k = prepare!(cache, keyed; bound = (; idx = T.(idx), y))
        kernel = form == "ordinary" ? k : prepare_nonallocating(k, A)
        check(kernel, idx, y, total)
        (; k, kernel, total)
    end
    cache = PreparationCache()
    first_kernel, kept = bind(cache, first(order)), bind(cache, last(order))
    @test first_kernel.k.f === kept.k.f
    # The first kernel stays right after the second is prepared, and a cache of
    # its own gives the second the same total.
    @test first_kernel.kernel(A) ≈ first_kernel.total rtol = 1e-12
    fresh = bind(PreparationCache(), last(order))
    @test fresh.kernel(A) ≈ kept.kernel(A) rtol = 1e-12
end

@testset "a sum that starts at zero, $T, $name" for T in (Int32, Int), name in (:distinct, :distinct40)
    cache = PreparationCache()
    for idx in (ROWS.runs[1], ROWS[name][1])
        y = collect(1.0:length(idx))
        k = prepare!(cache, offset; bound = (; idx = T.(idx), y))
        # Each cell is 1 + i^2, so 16 rows make 1512. Taken from the statistics of
        # the runs the sum rounds: Julia 1.12 gives 1512.0000000000002.
        total = sum(i -> 1 + i^2, eachindex(idx))
        @test k(zeros(40), 1.0) ≈ total rtol = 1e-12
        @test prepare_nonallocating(k, zeros(40), 1.0)(zeros(40), 1.0) ≈ total rtol = 1e-12
    end
end

end # module
