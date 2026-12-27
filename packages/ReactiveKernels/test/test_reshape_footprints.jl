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

# The binding fixes which method handles a block. Only the matrix method
# forwards its arguments straight to reshape.
asblock(x, dims::Tuple{}) = x[1]
asblock(x, dims::Tuple{Int}) = x
asblock(x, dims::Tuple) = reshape(x, dims)
eagerblock(x, dims) = (sum(x); reshape(x, dims))

@kernel ragged(u::AbstractVector{Float64}, spans::Vector{UnitRange{Int}},
               dims::Vector{Tuple{Int,Int}}, j::Int) = begin
    raw = view(u, 2:length(u))
    rows = eachindex(spans)
    blocks = plate(rows) do i
        block = view(raw, spans[i])
        asblock(block, dims[i])
    end
    a = u[1]
    firstcol = plate(blocks) do m
        a .* m[:, 1]
    end
    mixed = plate(blocks) do m
        a .* m[:, 2] .+ m[:, 1]
    end
    dynamic = plate(blocks) do m
        m[:, j]
    end
    guarded = plate(blocks) do m
        j == 1 ? m[:, 1] : m[:, 99]
    end
    whole = plate(blocks) do m
        m[:, 1] .+ sum(m)
    end
    copied = plate(rows) do i
        block = view(raw, spans[i])
        m = reshape(copy(block), dims[i])
        m[:, 1]
    end
    eager = plate(rows) do i
        block = view(raw, spans[i])
        m = eagerblock(block, dims[i])
        m[:, 1]
    end
    direct = plate(rows) do i
        block = view(raw, spans[i])
        m = reshape(block, dims[i])
        m[:, 2]
    end
    return firstcol, mixed, dynamic, guarded, whole, copied, eager, direct
end

@testset "fixed slices inside a plate of reshaped views" begin
    have = (:u, :spans, :dims, :j)
    sizes = Int[]
    for ns in ([2, 4, 1], [1], [0], repeat([0, 3, 1, 0], 20))
        offsets = cumsum([0; 3 .* ns])
        spans = [offsets[i]+1:offsets[i+1] for i in eachindex(ns)]
        bound = (; spans, dims = [(n, 3) for n in ns])
        for (want, cols) in ((:firstcol, 1:1), (:mixed, 1:2), (:direct, 2:2))
            q = prepare(ragged; have, want, bound)
            fp = partition_footprint_kernel(q)
            want === :mixed && push!(sizes, nodes(code_expr(fp)))
            expected = want === :direct ? Int[] : [1]
            for (span, n) in zip(spans, ns)
                append!(expected, vec(reshape(span, n, 3)[:, cols]) .+ 1)
            end
            len = last(offsets) + 1
            for u in (zeros(len), collect(1.0:len))
                tracked = Tracked(u, Int[])
                @test q(tracked, 1) == q(u, 1)
                @test sort!(unique(tracked.reads)) == expected
                @test partition_footprint(q, u, 1).u == expected
                shifted = view([0.0; u], 2:len+1)
                @test Base.invokelatest(fp, shifted, 1).u == expected
            end
        end
    end
    @test all(==(first(sizes)), sizes)
    bound = (; spans = [1:6, 7:9], dims = [(2, 3), (1, 3)])
    for want in (:dynamic, :guarded, :whole, :copied, :eager)
        q = prepare(ragged; have, want, bound)
        u = Tracked(collect(1.0:10), Int[])
        @test q(u, 1) == q(u.data, 1)
        @test partition_footprint(q, u.data, 1).u == 2:10
        want in (:eager, :copied, :whole) && @test sort!(unique(u.reads)) == 2:10
    end
end

# A cell's own array decides which method runs, and only one of them reads the
# block. Reading an entry of `ys` could throw, whatever `--check-bounds` says,
# but its type is known.
block_score(block, y::Vector{Float64}) = sum(y)
block_score(block, y::Float64) = sum(block) + y

@kernel scored(u::AbstractVector{Float64}, spans::Vector{UnitRange{Int}},
               ys::AbstractVector) = begin
    terms = plate(spans, ys) do span, y
        block = view(u, span)
        block_score(block, y)
    end
    return terms
end

@testset "the type of a cell's array selects the method that is followed" begin
    spec = plate_cell(scored, :terms; index = :t)
    have, spans, u = (:u, :spans, :ys, :t), [1:3, 4:5], collect(1.0:6)
    for (ys, expected) in (([[1.0, 2.0], [3.0]], [Int[], Int[]]), ([1.0, 2.0], [1:3, 4:5]))
        q = prepare(spec; have, want = :terms_cell, bound = (; spans, ys))
        for t in eachindex(spans)
            tracked = Tracked(u, Int[])
            @test q(tracked, t) == q(u, t)
            @test sort!(unique(tracked.reads)) == expected[t]
            @test partition_footprint(q, u, t).u == expected[t]
        end
    end
end
end
