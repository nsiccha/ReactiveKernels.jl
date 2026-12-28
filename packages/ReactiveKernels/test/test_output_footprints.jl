module OutputFootprintTests
using ReactiveKernels, Test

# `partition_footprints`: the reads of each output of a many-WANT kernel, from
# one lowering.
joined(reads...) = :whole in reads ? :whole : sort!(union(reads...))
nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 1
within(reads, whole) = whole === :whole || reads !== :whole && issubset(reads, whole)

# Each output's entry, checked against `partition_footprint`: each equals that
# of a kernel prepared for the output alone (`alone` names the outputs this
# holds for), and the entries' union is the kernel's own footprint, or lies
# within it when outputs share a plate of views (`exact = false`).
function footprints(spec, have, want, args...; alone = want, exact = true, bound = (;), options...)
    q = prepare(spec; have, want, bound, options...)
    reads = partition_footprints(q, args...)
    @test reads isa Vector && isconcretetype(eltype(reads))
    @test length(reads) == length(want)
    whole = partition_footprint(q, args...)
    @test all(row -> keys(row) === keys(whole), reads)
    together = map(joined, (values(row) for row in reads)...)
    @test all(map(within, together, values(whole)))
    exact && @test together == values(whole)
    for (name, row) in zip(want, reads)
        name in alone || continue
        single = prepare(spec; have, want = name, bound, options...)
        @test row == partition_footprint(single, args...)
        @test only(partition_footprints(single, args...)) == row
    end
    @test Base.invokelatest(partition_footprints_kernel(q), args...) == reads
    reads
end

@kernel chain(u::AbstractVector{Float64}, scale::Float64, k::Int) = begin
    s1 = exp(u[1])
    z1 = view(u, 3:5)
    w1 = scale + sum(s1 .* z1)
    s2 = exp(u[2])
    w2 = w1 + s2
    w3 = z1[2] + u[k]
    data = scale + 1
    return s1, z1, w1, s2, w2, w3, data
end

@testset "each output has its own reads, in the requested order" begin
    u = collect(0.1:0.1:0.8)
    have = (:u, :scale, :k)
    reads = footprints(chain, have, (:w2, :s1, :w3, :data, :w1), u, 2.0, 7; alone = (:s1, :data, :w1, :w2))
    @test [row.u for row in reads] == [[1, 2, 3, 4, 5], [1], :whole, Int[], [1, 3, 4, 5]]
    @test [row.scale for row in reads] == [:whole, Int[], Int[], :whole, :whole]
    @test [row.k for row in reads] == [Int[], Int[], :whole, Int[], Int[]]
    # The order of the request, not of the program.
    q = prepare(chain; have, want = (:s1, :w1))
    @test [row.u for row in partition_footprints(q, u, 2.0, 7)] == [[1], [1, 3, 4, 5]]
    # A port asked for as an output is read whole by that output alone.
    q = prepare(chain; have, want = (:u, :s1))
    @test [row.u for row in partition_footprints(q, u, 2.0, 7)] == [:whole, [1]]
end

@kernel shared_view(u::AbstractVector{Float64}, lo::Int, hi::Int, n::Int) = begin
    block::AbstractVector{Float64} = view(u, lo:hi)
    z::AbstractMatrix{Float64} = reshape(block, n, 2)
    a = z[:, 1] .+ 1
    b = 2 .* z[:, 2]
    c = z[2, 1]
    d = view(block, 1:1)[1] + c
    return a, b, c, d, z
end

@testset "outputs reading one view keep their own positions" begin
    u = collect(1.0:10)
    have = (:u, :lo, :hi, :n)
    reads = footprints(shared_view, have, (:a, :b, :c), u, 3, 8, 3)
    @test [row.u for row in reads] == [[3, 4, 5], [6, 7, 8], [4]]
    @test all(row -> (row.lo, row.hi, row.n) == (:whole, :whole, :whole), reads)
    # A view that is itself an output is whole there, not for its readers.
    reads = footprints(shared_view, have, (:z, :b, :c), u, 3, 8, 3)
    @test [row.u for row in reads] == [collect(3:8), [6, 7, 8], [4]]
    # The same kernel at another shape and offset.
    q = prepare(shared_view; have, want = (:a, :b, :c))
    @test [row.u for row in partition_footprints(q, u, 5, 8, 2)] == [[5, 6], [7, 8], [6]]
    @test [row.u for row in partition_footprints(q, u, 3, 8, 3)] == [[3, 4, 5], [6, 7, 8], [4]]
    # A copy reads every viewed position, for each of its readers.
    dense = footprints(shared_view, have, (:d, :c), u, 3, 8, 3)
    @test dense[2].u == [4]
    @test dense[1].u == [3, 4]
end

@kernel indexed(u::AbstractVector{Float64}, group::Vector{Int}, cut::Int, x::Vector{Float64}) = begin
    level = u[group]
    slope = tanh.(view(u, 2:3:8))
    either = cut > 1 ? u[9] : u[10]
    mean = level .* x
    terms = plate(mean, x) do m, xi
        m * xi
    end
    total = sum(terms)
    return level, slope, either, mean, terms, total
end

# Whether two programs are the same code, an array written into it (the positions
# `2:3:8` below) compared by its contents. From Julia 1.13 on, `==` of two
# expressions asks for the very same array there.
same_code(a, b) = isequal(a, b)
same_code(a::QuoteNode, b::QuoteNode) = same_code(a.value, b.value)
same_code(a::Expr, b::Expr) =
    a.head === b.head && length(a.args) == length(b.args) && all(map(same_code, a.args, b.args))

@testset "bound indices, literal reads, branches and plates" begin
    u = collect(1.0:10)
    have = (:u, :group, :cut, :x)
    want = (:level, :slope, :either, :mean, :total)
    kernels = map(((; group = [2, 5, 2], x = [1.0, 2, 3]),
                   (; group = repeat([7, 5], 50), x = fill(0.5, 100)))) do bound
        reads = footprints(indexed, have, want, u, 1; bound)
        gathered = sort(unique(bound.group))
        @test [row.u for row in reads] == [gathered, [2, 5, 8], :whole, gathered, gathered]
        prepare(indexed; have, want, bound)
    end
    # Bound positions are read from the constants table, so another binding of
    # the program runs the same body, whatever its size.
    small, large = map(partition_footprints_kernel, kernels)
    @test same_code(code_expr(small), code_expr(large))
    @test typeof(small.f) === typeof(large.f)
end

# Each member's block of `u`, a matrix of its own height, built once for all of
# its readers. `asblock` is resolved by the bound shapes.
asblock(x, dims::Tuple) = reshape(x, dims)
@kernel members(u::AbstractVector{Float64}, spans::Vector{UnitRange{Int}},
                dims::Vector{Tuple{Int,Int}}) = begin
    packed = view(u, 2:length(u))
    rows = eachindex(spans)
    parts = plate(rows) do i
        view(packed, spans[i])
    end
    blocks = plate(parts, dims) do part, shape
        asblock(part, shape)
    end
    scale = exp(u[1])
    firsts = plate(blocks) do m
        scale .* m[:, 1]
    end
    seconds = plate(blocks) do m
        m[:, 2] .+ 1
    end
    edges = plate(blocks) do m
        m[:, 1] .+ m[:, 3]
    end
    totals = plate(blocks) do m
        sum(m)
    end
    front = blocks[1]
    return blocks, firsts, seconds, edges, totals, front
end

@testset "outputs sharing a plate of views keep their own positions" begin
    have = (:u, :spans, :dims)
    kernels = map(([2, 1], [1, 3, 2, 2, 0, 1])) do heights
        ends = cumsum(3 .* heights)
        spans = [last-3n+1:last for (last, n) in zip(ends, heights)]
        bound = (; spans, dims = [(n, 3) for n in heights])
        u = collect(1.0:1+last(ends))
        columns(ks) = sort!(reduce(vcat, [vec(reshape(span, n, 3)[:, ks]) .+ 1
                                          for (span, n) in zip(spans, heights)]))
        expected = (; firsts = [1; columns(1:1)], seconds = columns(2:2), edges = columns([1, 3]))
        for want in (keys(expected), (:blocks, keys(expected)...), (:seconds, :front, :parts, :firsts))
            reads = footprints(members, have, want, u; exact = false, bound)
            for (name, row) in zip(want, reads)
                haskey(expected, name) && @test row.u == expected[name]
            end
        end
        # A reader of every entry reads the whole view, as it does alone.
        reads = footprints(members, have, (:totals, :seconds), u; exact = false, bound)
        @test reads[2].u == expected.seconds
        @test issubset(2:length(u), reads[1].u)
        prepare(members; have, want = keys(expected), bound)
    end
    small, large = map(partition_footprints_kernel, kernels)
    @test nodes(code_expr(small)) == nodes(code_expr(large))
    @test typeof(small.f) === typeof(large.f)
end

@kernel cells(u::AbstractVector{Float64}, row::Vector{Int}, y::Vector{Float64}, key::Vector{Int}) = begin
    location = u[1]
    effects = u[3:6]
    terms = plate(row, y) do i, yi
        effects[i] * yi + location
    end
    other = plate(row) do i
        effects[i]
    end
    prior = u[1] + u[2]
    return terms, other, prior, location
end

@testset "outputs through plate cells and partitions" begin
    u = collect(1.0:7)
    bound = (; row = [4, 1, 4, 2], y = [1.0, 2, 3, 4])
    have = (:u, :row, :y, :t)
    spec = plate_cell(cells, :terms; index = :t)
    for t in 1:4
        reads = footprints(spec, have, (:prior, :terms_cell, :location), u, t; bound)
        @test [row.u for row in reads] == [[1, 2], sort([1, bound.row[t] + 2]), [1]]
        @test [row.t for row in reads] == [Int[], :whole, Int[]]
    end
    # Every output a cell.
    @test [row.u for row in footprints(spec, have, (:terms_cell,), u, 2; bound)] == [[1, 3]]
    spec = plate_partition(cells, (:terms, :other); by = :key, index = :label, name = :part)
    bound = (; bound..., key = [1, 2, 1, 2])
    reads = footprints(spec, (:u, :row, :y, :key, :label), (:part, :prior), u, 2; bound)
    @test [row.u for row in reads] == [[1, 3, 4], [1, 2]]
end

@testset "kernels prepared from exemplars answer other argument types" begin
    u = collect(1.0:10)
    q = prepare(shared_view; have = (:u, :lo, :hi, :n), want = (:a, :c), exemplars = (u, 3, 8, 3))
    expected = [[3, 4, 5], [4]]
    @test [row.u for row in partition_footprints(q, u, 3, 8, 3)] == expected
    @test [row.u for row in partition_footprints(q, view(u, 1:9), 3, 8, 3)] == expected
    @test [row.u for row in partition_footprints(q, view(u, 1:9), 5, 8, 2)] == [[5, 6], [6]]
    @test [row.u for row in partition_footprints(q, u, 3, 8, 3)] == expected
    @test_throws Exception Base.invokelatest(partition_footprints_kernel(q), view(u, 1:9), 3, 8, 3)
end

# `n` outputs, each built on the one before.
function output_chain(n)
    body, outputs = Any[], Symbol[]
    for i in 1:n
        s, z, w = Symbol(:s, i), Symbol(:z, i), Symbol(:w, i)
        push!(body, :($s = exp(u[$(4i - 3)])), :($z = view(u, $(4i - 2):$(4i))),
              :($w = $(i == 1 ? 0.0 : Symbol(:w, i - 1)) + sum($s .* $z)))
        push!(outputs, w)
    end
    push!(body, Expr(:return, Expr(:tuple, outputs...)))
    definition = Expr(:(=), :($(Symbol(:chain_, n))(u::AbstractVector{Float64})), Expr(:block, body...))
    Core.eval(@__MODULE__, :(@kernel $definition)), Tuple(outputs)
end

@testset "the footprint grows with the program, not with outputs times reads" begin
    sizes = map((8, 16, 32)) do n
        spec, want = Base.invokelatest(output_chain, n)
        q = prepare(spec; have = (:u,), want)
        reads = partition_footprints(q, randn(4n))
        @test [row.u for row in reads] == [collect(1:4i) for i in 1:n]
        nodes(code_expr(partition_footprints_kernel(q)))
    end
    @test sizes[3] - sizes[2] == 2 * (sizes[2] - sizes[1])
end

function repeated_outputs(n)
    body = quote
        left = u[1]
        right = u[2]
        chosen = flag ? left : right
        block = view(u, lo:hi)
        alias = block
    end
    want = Symbol[:block, :alias]
    terms = (:(exp(u[1])), :(block .+ left), :(block[2]), :(chosen - left))
    for i in 1:n
        name = Symbol(:term, i)
        push!(body.args, :($name = $(terms[mod1(i, 4)])))
        push!(want, name)
    end
    push!(body.args, Expr(:return, Expr(:tuple, want...)))
    signature = :(wide(u::Vector{Float64}, lo::Int, hi::Int, flag::Bool))
    spec = kernel_from_expr(Expr(:(=), signature, body); mod = @__MODULE__)
    prepare(spec; have = (:u, :lo, :hi, :flag), want = Tuple(want))
end

@testset "repeated outputs share read calculations and keep separate results" begin
    sizes = map((8, 128)) do n
        q = repeated_outputs(n)
        fp = partition_footprints_kernel(q)
        for (lo, hi, flag) in ((3, 5, true), (5, 9, false))
            u = collect(1.0:10)
            rows = partition_footprints(q, u, lo, hi, flag)
            block = collect(lo:hi)
            expected = ([1], [1; block], [lo + 1], [1, 2])
            @test length(rows) == n + 2
            @test rows[1].u == rows[2].u == block
            @test rows[1].u !== rows[2].u
            @test rows[3].u !== rows[7].u
            @test all(rows[i + 2].u == expected[mod1(i, 4)] for i in 1:n)
            @test all(rows[i + 2].flag == (i % 4 == 0 ? :whole : Int[]) for i in 1:n)
            @test all(eachindex(rows)) do j
                uses_view = j <= 2 || mod1(j - 2, 4) in (2, 3)
                rows[j].lo == rows[j].hi == (uses_view ? :whole : Int[])
            end
            @test Base.invokelatest(fp, u, lo, hi, flag) == rows
        end
        nodes(code_expr(fp))
    end
    @test first(sizes) == last(sizes)
end

@testset "groups of recipes" begin
    q = prepare(chain; have = (:u, :scale, :k), want = (:w2, :w1, :w3))
    p = q.plan
    (; owner, needs, count) = ReactiveKernels._footprint_groups(p)
    @test all(>(0), owner) && maximum(owner) <= count
    @test all(((group, needed),) -> needed > max(group, length(p.want)), needs)
    @test length(needs) <= sum(r -> length(r.inputs), p.recipes) + length(p.want)
    # Runs merge when they touch, and a whole read absorbs its port's others.
    merge! = ReactiveKernels._footprint_merge_runs!
    whole = ReactiveKernels._FOOTPRINT_WHOLE_RUN
    @test merge!([(1, 5, 6), (1, 1, 2), (1, 3, 3), (2, 4, 4)]) == [(1, 1, 3), (1, 5, 6), (2, 4, 4)]
    @test merge!([(1, 5, 6), (1, whole...), (1, whole...), (2, 1, 1), (2, 1, 1)]) ==
        [(1, whole...), (2, 1, 1)]
end
end
