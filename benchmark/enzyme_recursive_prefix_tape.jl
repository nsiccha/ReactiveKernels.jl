# Backend-only companion to the vector `cumsum` tests in
# test_nonallocating.jl and test_nonallocating_ad.jl. No RK code is loaded.
#
# Base's `cumsum!` of a float vector is a pairwise recursion
# (`Base._accumulate_pairwise!`) whose second self call receives `s + s_`, the
# running prefix. On Julia 1.10.12 with Enzyme dogfood 323466c2, Enzyme keeps
# that value for the reverse call, which never reads it. The tape of a
# recursive function is a heap object, so every node of the recursion costs an
# allocation. `unshifted!`, which passes the prefix on unchanged, has no tape.
# Reported as Enzyme snag recursive-active-e359487c.
#
# Run with an environment containing Enzyme:
# julia --project=<env> benchmark/enzyme_recursive_prefix_tape.jl
import Enzyme
using Enzyme: Reverse, ReverseSplitWithPrimal, Const, Duplicated, Active, autodiff

# c[i] = s + (running sum of v from lo to i); returns the sum of v[lo:hi].
@noinline function prefix!(c, v, s, lo, hi)
    if hi - lo < 8
        t = 0.0
        for i in lo:hi
            t += @inbounds v[i]
            @inbounds c[i] = s + t
        end
        return t
    end
    mid = (lo + hi) >> 1
    a = prefix!(c, v, s, lo, mid)
    b = prefix!(c, v, s + a, mid + 1, hi)
    return a + b
end
@noinline function unshifted!(c, v, s, lo, hi)
    if hi - lo < 8
        t = 0.0
        for i in lo:hi
            t += @inbounds v[i]
            @inbounds c[i] = s + t
        end
        return t
    end
    mid = (lo + hi) >> 1
    a = unshifted!(c, v, s, lo, mid)
    b = unshifted!(c, v, s, mid + 1, hi)
    return a + b
end

const V = Vector{Float64}
tape(f, args...) = Enzyme.EnzymeRules.tape_type(first(
    Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)}, Active, args...)))
const SIGNATURE = (Duplicated{V}, Duplicated{V}, Active{Float64}, Const{Int}, Const{Int})

println((julia = VERSION, enzyme = pkgversion(Enzyme)))
println("tape of prefix!:                     ", tape(prefix!, SIGNATURE...))
println("tape of unshifted!:                  ", tape(unshifted!, SIGNATURE...))
println("tape of Base._accumulate_pairwise!:  ", tape(Base._accumulate_pairwise!,
    Const{typeof(Base.add_sum)}, SIGNATURE...))

# Each loss reads the result, as a model does. With no read after the recursion,
# one node fewer per recursion level allocates, so short vectors show 0 bytes.
prefix_loss(c, v) = (prefix!(c, v, 0.0, 1, length(v)); sum(abs2, c))
unshifted_loss(c, v) = (unshifted!(c, v, 0.0, 1, length(v)); sum(abs2, c))
cumsum_loss(c, v) = (cumsum!(c, v); sum(abs2, c))
reverse!(f::F, c, dc, v, dv) where {F} =
    (autodiff(Reverse, Const(f), Active, Duplicated(c, dc), Duplicated(v, dv)); nothing)
bytes(f::F, c, dc, v, dv) where {F} = @allocated reverse!(f, c, dc, v, dv)
for f in (prefix_loss, unshifted_loss, cumsum_loss)
    measured = map((5, 50, 300, 1000, 10000)) do n
        v = [0.2 * sin(i) for i in 1:n]
        c, dv, dc = zero(v), zero(v), zero(v)
        reverse!(f, c, dc, v, dv)
        dc .= 0
        dv .= 0
        n => bytes(f, c, dc, v, dv)
    end
    println(f, " bytes per gradient: ", measured)
end
