module FunctionFactsTests
# The table of what Julia's functions write and give back, against Julia itself.
using ReactiveKernels, LinearAlgebra, Random, Statistics, Test
import LinearAlgebra.BLAS
const RK = ReactiveKernels
const M, S, U = [4.0 1.0; 2.0 5.0], [4.0 1.0; 1.0 3.0], UpperTriangular([4.0 1.0; 2.0 5.0])
const u, v, w, z, N = [1.0, 2.0], [3.0, 1.0, 2.0], [1.0, 1.0], zeros(2), zeros(2, 2)

# The arguments that the call changes, each compared with what it was.
function changed(f, arguments)
    given = deepcopy(arguments)
    f(given...)
    data(x) = x isa Cholesky ? x.factors : x
    [k for k in eachindex(given) if data(given[k]) isa Union{Array,Dict} && !isequal(data(given[k]), data(arguments[k]))]
end
@testset "$f with $(length(arguments)) arguments" for (f, arguments...) in (
        (sum!, z, M), (sum!, abs2, z, M), (Base.extrema!, fill((0.0, 0.0), 2), M), (findmax!, zeros(1, 2), fill(CartesianIndex(1, 1), 1, 2), M),
        (Base.mapreducedim!, identity, +, zeros(1, 2), M), (Base.reducedim!, +, zeros(1, 2), M), (map!, abs2, z, u), (asyncmap!, abs2, z, u), (accumulate!, +, z, u),
        (filter!, >(1.5), u), (unique!, w), (unique!, abs, [1.0, -1.0]), (replace!, u, 1.0 => 9.0), (replace!, x -> 2x, u),
        (cumsum!, z, u), (copyto!, z, u), (push!, u, 1.0), (permutedims!, N, M, (2, 1)), (sort!, v), (permute!, v, [2, 3, 1]),
        (read!, IOBuffer(zeros(UInt8, 8)), [1.0]), (readbytes!, IOBuffer([0x1]), [0x0]), (get!, Dict(1 => 2.0), 2, 3.0),
        (get!, () -> 3.0, Dict(1 => 2.0), 2), (axpy!, 2.0, u, w), (axpby!, 2.0, u, 3.0, w), (lmul!, 2.0, u), (lmul!, U, S),
        (rmul!, u, 2.0), (ldiv!, U, u), (ldiv!, z, U, u), (rdiv!, S, U), (mul!, z, M, u), (kron!, zeros(4, 4), M, S), (triu!, M),
        (rotate!, u, v[1:2], 0.6, 0.8), (reflect!, u, v[1:2], 0.6, 0.8), (eigen!, M, S), (svd!, M, S), (schur!, M, S), (lu!, M),
        (lowrankupdate!, cholesky(S), u), (quantile!, z, v, [0.2, 0.5]), (quantile!, v, 0.5), (median!, v), (rand!, z),
        (rand!, Xoshiro(1), z), (rand!, z, 5:9), (rand!, z, [7.0, 8.0]), (rand!, Xoshiro(1), z, 5:9), (randn!, Xoshiro(1), z),
        (shuffle!, Xoshiro(3), collect(1.0:9)), (randsubseq!, Xoshiro(1), Float64[], collect(1.0:20), 0.5),
        (BLAS.gemv!, 'N', 1.0, M, u, 0.0, z), (BLAS.trsm!, 'L', 'U', 'N', 'N', 1.0, M, S), (BLAS.syrk!, 'U', 'N', 1.0, M, 0.0, N),
        (BLAS.scal!, 2.0, u), (BLAS.scal!, 2, 2.0, u, 1), (BLAS.axpy!, 1.0, u, w), (BLAS.axpy!, 2, 1.0, u, 1, w, 1),
        (LinearAlgebra.LAPACK.getrf!, M))
    written = changed(f, arguments)
    for types in (Any[typeof(x) for x in arguments], Any[x isa Function ? Function : Any for x in arguments])
        positions, known = RK._written_positions(f, types)
        @test known ? written == positions : written ⊆ positions
    end
end

# Two arguments in one splat, after the function.
@test RK._written_positions(sum!, Any[typeof(abs2), Tuple{Vector{Float64},Matrix{Float64}}]) == ([2], true)

# The further arguments of a function that needs them, for an array `x`.
further(f, x) = f in (repeat, circshift) ? ((), (1,)) : f === permutedims ? ((), ((2, 1),)) : f in (+, *) ? ((), (x,), (2.0,), (I,)) : ((), (x,))
@testset "the result of $f" for (f, kind) in RK._RESULTS
    kind in (:new, :copies) || continue
    for x in (copy(v), copy(M), view(copy(v), :), Diagonal(copy(v)), Symmetric(copy(S))), more in further(f, x)
        y = try f(x, more...) catch; continue end
        y === x || y isa AbstractArray && Base.mightalias(x, y) || continue
        # It is the argument or shares its memory, and is not said to be new, with the types and without.
        @test !RK._gives_new(f, Any[typeof(a) for a in (x, more...)]) && !RK._gives_new(f, Any[Any for _ in (x, more...)])
    end
end
end
