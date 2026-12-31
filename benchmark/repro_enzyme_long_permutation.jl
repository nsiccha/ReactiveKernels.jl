# Julia 1.12.7. Run with only Enzyme and default bounds.
# Reverse of an upper triangular product with an exact dyadic reference.
import Enzyme

struct Triangle
    k::Int
    R::Array{Float64,3}
    p::Matrix{Int}
    hi::Matrix{Float64}
    lo::Matrix{Float64}
end

function triangle(t, x::NTuple{N}) where {N}
    length(x) == t.k || throw(DimensionMismatch())
    d = ntuple(j -> (x[j] - t.hi[1,j]) - t.lo[1,j], Val(N))
    sorted = ntuple(j -> @inbounds(d[t.p[1,j]]), Val(N))
    u = ntuple(Val(N)) do r
        v = 0.0
        for c in r:N
            v += @inbounds(t.R[1,r,c]) * sorted[c]
        end
        v
    end
    foldl((a,b) -> a + b*b, u; init=0.0)
end

function check(k, reversed)
    R = [Float64(i<=j) for _ in 1:1, i in 1:k, j in 1:k]
    p = reversed ? collect(k:-1:1) : collect(1:k)
    t = Triangle(k, R, reshape(p,1,k), zeros(1,k), zeros(1,k))
    x = ntuple(j -> j / 128, k)
    u = [sum(x[p[c]] for c in r:k) for r in 1:k]
    want = zeros(k)
    for c in 1:k
        want[p[c]] = 2 * sum(u[1:c])
    end
    @assert triangle(t,x) == sum(abs2,u)
    println("BEGIN k=", k, " reversed=", reversed)
    flush(stdout)
    g = only(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(triangle), Enzyme.Active,
        Enzyme.Const(t), Enzyme.Active(x)))[2]
    bad = [(j, g[j], want[j]) for j in 1:k if g[j] != want[j]]
    println("RESULT k=", k, " reversed=", reversed, " differences=", bad)
    flush(stdout)
    isempty(bad)
end

println("Enzyme ", pkgversion(Enzyme), " from ", pkgdir(Enzyme), " Julia ", VERSION)
if isdefined(Enzyme,:dogfood_libenzyme)
    path = pkgdir(Enzyme)
    sha = readchomp(`git -C $path rev-parse HEAD`)
    library = Enzyme.dogfood_libenzyme()
    println("ENZYME ", sha, " LIBRARY ", library)
    @assert sha == "ec4822d266ce34d0cac33e64916d8286618f826f"
    @assert library.matches && library.declared == "566631ff68892bd6babbf927573b4de8d6cd1698"
else
    println("LIBRARY ", only(m for (id,m) in Base.loaded_modules if id.name == "Enzyme_jll").libEnzyme_path)
end
good = [check(k, reversed) for (k,reversed) in ((80,true),(80,false),(79,true),(101,true))]
@assert all(good)
