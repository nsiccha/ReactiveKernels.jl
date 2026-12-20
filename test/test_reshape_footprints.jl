module ReshapeFootprintTests
using ReactiveKernels, Test

struct Tracked <: AbstractVector{Float64}
    data::Vector{Float64}
    reads::Vector{Int}
end
Base.size(x::Tracked) = size(x.data)
Base.IndexStyle(::Type{Tracked}) = IndexLinear()
Base.getindex(x::Tracked, i::Int) = (push!(x.reads, i); x.data[i])

@kernel packed(u::AbstractVector{Float64}, lo::Int, hi::Int, n::Int, k::Int) = begin
    block::AbstractVector{Float64} = view(u, lo:hi)
    z::AbstractMatrix{Float64} = reshape(block, n, k)
    firstcol = u[1] .* z[:, 1]
    secondcol = z[:, 2]
    mixed = z[:, 1] .+ view(z, :, 3) .+ z[:, 1]
    return firstcol, secondcol, mixed
end

@kernel dense(u::Vector{Float64}, n::Int, k::Int) = begin
    z = reshape(u, n, k)
    row = z[2, :]
    return row
end

nodes(x::Expr) = 1 + sum(nodes, x.args; init = 0)
nodes(x) = 0

@testset "fixed slices follow the runtime shape and packed offset" begin
    sizes = Int[]
    for (lo, n, k) in ((4, 3, 3), (2, 0, 3), (7, 101, 4))
        hi = lo + n*k - 1
        have = (:u, :lo, :hi, :n, :k)
        bound = (; lo, hi, n, k)
        col = lo:lo+n-1
        for (want, expected) in ((:firstcol, [1; col]), (:secondcol, col .+ n),
                                 (:mixed, [col; col .+ 2n]))
            q = prepare(packed; have, want, bound)
            fp = partition_footprint_kernel(q)
            want === :firstcol && push!(sizes, nodes(code_expr(fp)))
            for u in (zeros(hi + 1), collect(1.0:hi+1))
                tracked = Tracked(u, Int[])
                @test q(tracked) == q(u)
                @test sort!(unique(tracked.reads)) == expected
                @test partition_footprint(q, u).u == expected
                @test Base.invokelatest(fp, u).u == expected
            end
        end
    end
    @test all(==(first(sizes)), sizes)
    q = prepare(dense)
    for n in (2, 5)
        @test partition_footprint(q, zeros(3n), n, 3).u == [2, 2+n, 2+2n]
    end
end

@kernel uncertain(u::AbstractVector{Float64}, j::Int) = begin
    block = view(u, 4:9)
    z = reshape(block, 3, 2)
    dynamic = z[:, j]
    both = j == 1 ? z[:, 1] : z[:, 2]
    guarded = j == 1 ? z[:, 1] : z[:, 99]
    whole = z[:, 1] .+ sum(z)
    eager = copy(z)
    copied = eager[:, 1]
    return dynamic, both, guarded, whole, copied
end

# The plate makes the lowering declare the matrix local. Its conversion
# copies the reshaped view before the consumer reads the first column.
@kernel converted(u::AbstractVector{Float64}, c::Vector{Float64}) = begin
    block = view(u, 4:9)
    z::Matrix{Float64} = reshape(block, 3, 2)
    w = plate(c) do x
        2x
    end
    result = z[:, 1] .+ sum(w)
    return result
end

@testset "uncertain indices, both arms and eager copies stay conservative" begin
    u = collect(1.0:9)
    for want in (:dynamic, :both, :guarded, :whole, :copied)
        q = prepare(uncertain; have = (:u, :j), want)
        for j in (want === :guarded ? (1,) : (1, 2))
            tracked = Tracked(u, Int[])
            @test q(tracked, j) == q(u, j)
            reads = partition_footprint(q, u, j).u
            @test reads == 4:9
            @test all(in(reads), tracked.reads)
        end
    end
    q = prepare(converted)
    tracked = Tracked(u, Int[])
    @test q(tracked, [1.0]) == u[4:6] .+ 2
    @test sort!(unique(tracked.reads)) == 4:9
    @test partition_footprint(q, u, [1.0]).u == 4:9
end
end
