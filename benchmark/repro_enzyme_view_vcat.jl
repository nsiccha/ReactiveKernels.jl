# Enzyme-only reduction of the ordered-vector sampler's buffered vcat.
# Julia 1.13.1 on Enzyme dogfood 216b57fe and bf31819e with matching libEnzyme
# allocates two 16-byte named tuples per gradient even when dest fits. Neither
# fallback runs in the measured calls. The target is zero for both calls.
# Enzyme snag julia-1-13-1-com-39762d8a.
#
# julia +1.13 --startup-file=no --check-bounds=yes --project=<env> benchmark/repro_enzyme_view_vcat.jl
using Enzyme: Enzyme, Active, Duplicated, ReverseWithPrimal, autodiff
using Profile

# Keep the call boundary and the two separate splats of the view and vector.
@noinline function concatenate!(dest, parts::Vararg{Any,N}) where {N}
    head, tail = parts
    n = length(head)
    length(dest) == n + length(tail) || return vcat(parts...)
    (Base.mightalias(dest, head) || Base.mightalias(dest, tail)) && return vcat(parts...)
    @inbounds for i in eachindex(head)
        dest[i] = head[i]
    end
    @inbounds for i in eachindex(tail)
        dest[n + i] = tail[i]
    end
    return dest
end

function loss(dest, x, tail)
    y = concatenate!(dest, view(x, 1:1), tail)
    return sum(abs2, y)
end

function gradient!(dest, ddest, x, dx, tail, dtail)
    fill!(ddest, 0)
    fill!(dx, 0)
    fill!(dtail, 0)
    return autodiff(ReverseWithPrimal, loss, Active, Duplicated(dest, ddest),
                    Duplicated(x, dx), Duplicated(tail, dtail))[2]
end

function check()
    x = [2.0, -3.0]
    dx = zero(x)
    # A fitting destination that aliases the view must also take a fresh result.
    @assert gradient!(x, dx, x, dx, [3.0], zeros(1)) == 13.0
    @assert x == [2.0, -3.0] && dx == [4.0, 0.0]

    for tail in ([3.0], [1.0, 3.0, 5.0], Float64[])
        dtail = zero(tail)
        dest = zeros(1 + length(tail))
        ddest = zero(dest)
        for a in (2.0, -4.0, 2.0)
            x[1] = a
            expected = vcat(a, tail)
            for cache in (Float64[], dest)
                @assert gradient!(cache, zero(cache), x, dx, tail, dtail) == sum(abs2, expected)
                @assert dx == [2a, 0.0] && dtail == 2tail
            end
            @assert dest == expected
            @assert loss(dest, x, tail) == sum(abs2, expected)
        end
        primal = @allocated loss(dest, x, tail)
        bytes = @allocated gradient!(dest, ddest, x, dx, tail, dtail)
        count = @allocations gradient!(dest, ddest, x, dx, tail, dtail)
        println((length = length(dest), primal, bytes, count))
        if length(dest) == 2
            Profile.Allocs.clear()
            Profile.Allocs.@profile sample_rate=1.0 gradient!(dest, ddest, x, dx, tail, dtail)
            for entry in Profile.Allocs.fetch().allocs
                println((entry.type, entry.size))
            end
        end
    end
end

println((VERSION, pkgversion(Enzyme), Enzyme.dogfood_libenzyme()))
@assert Enzyme.dogfood_libenzyme().matches
check()
