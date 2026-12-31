# Does plain Reverse lose a permuted tuple entry without a triangle?
# One runtime permutation, all distances Float64 even for Float32 inputs.
import Enzyme

struct ReadOrder
    p::Matrix{Int}
    hi::Matrix{Float64}
    lo::Matrix{Float64}
end

function permuted_sum(a, x::NTuple{N}) where {N}
    d = ntuple(i -> (x[i] - a.hi[1,i]) - a.lo[1,i], Val(N))
    sorted = ntuple(c -> @inbounds(d[a.p[1,c]]), Val(N))
    result = 0.0
    for c in 1:N
        result += sorted[c]*sorted[c]
    end
    result
end

function read_order(n, reverse_order, T)
    p = reverse_order ? collect(n:-1:1) : collect(1:n)
    a = ReadOrder(reshape(p,1,n),zeros(1,n),zeros(1,n))
    x = ntuple(i -> T(i/128), n)
    @assert permuted_sum(a,x) == n*(n+1)*(2n+1)/(6*128^2)
    println("BEGIN ", n, " ", T, " reversed=", reverse_order)
    flush(stdout)
    g = only(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(permuted_sum),
        Enzyme.Active, Enzyme.Const(a), Enzyme.Active(x)))[2]
    bad = [(i, g[i], 2*x[i]) for i in eachindex(x) if g[i] != 2*x[i]]
    println("RESULT ", n, " ", T, " reversed=", reverse_order, " differences=",bad)
    flush(stdout)
    isempty(bad)
end

@assert VERSION == v"1.12.7" && pkgversion(Enzyme) == v"0.13.240"
println("ENZYME ", pkgversion(Enzyme), " JULIA ", VERSION, " LIBRARY ",
    only(m for (id,m) in Base.loaded_modules if id.name == "Enzyme_jll").libEnzyme_path)
ptr = cglobal((:MaxTypeOffset, Enzyme.API.libEnzyme))
println("OFFSET ",ccall((:EnzymeGetCLInteger, Enzyme.API.libEnzyme),Int64,(Ptr{Cvoid},),ptr))
cases = [(63,true,Float64),(64,true,Float64),(64,false,Float64),
         (79,true,Float64),(80,true,Float64),(80,false,Float64),
         (101,true,Float64),(101,false,Float64),(64,true,Float32),(101,true,Float32)]
results = [read_order(test...) for test in cases]
@assert all(results)
