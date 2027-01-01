module SharedStorageTests
# An array can be stored in a `Diagonal`, a `Symmetric` or an array type of the user.
# `Base.mightalias` does not find it there, for some of them on every Julia release.
# RK then took a buffer for free that a result still held.
using ReactiveKernels, DifferentiationInterface, LinearAlgebra, Test
import Enzyme
const RK = ReactiveKernels
const REV = AutoEnzyme(; mode = Enzyme.Reverse)

# An array type without a `Base.dataids` method, which Julia does not ask for.
struct Reversed{T,V<:AbstractVector{T}} <: AbstractVector{T}
    data::V
end
Base.size(r::Reversed) = size(r.data)
Base.getindex(r::Reversed, i::Int) = r.data[length(r.data) + 1 - i]
mutable struct Held{T} <: AbstractVector{T}
    data::Vector{T}
    label::String
end
Base.size(h::Held) = size(h.data)
Base.getindex(h::Held, i::Int) = h.data[i]
struct Loose <: AbstractVector{Float64}
    data::Any
end
Base.size(l::Loose) = size(l.data)
Base.getindex(l::Loose, i::Int) = l.data[i]

@testset "arrays inside array types" begin
    x, m = collect(1.0:6.0), rand(3, 3)
    wrap = (Diagonal, Reversed, v -> Held(v, "x"), Loose, v -> Reversed(view(v, 2:3)),
            v -> view(Reversed(v), 1:2), v -> transpose(Reversed(v)), v -> Reversed(Reversed(v)),
            v -> reshape(Reversed(v), 2, 3), v -> PermutedDimsArray(reshape(v, 2, 3), (2, 1)))
    for f in wrap
        @test RK._shares_storage(x, f(x)) && RK._shares_storage(f(x), x)
        @test RK._shares_storage(f(x), Diagonal(x)) && RK._shares_storage(Reversed(x), f(x))
        @test !RK._shares_storage(x, f(copy(x))) && !RK._shares_storage(f(copy(x)), f(x))
    end
    for f in (Symmetric, Hermitian, LowerTriangular, UnitUpperTriangular, m -> Symmetric(transpose(m)), m -> Diagonal(view(m, :, 1)))
        @test RK._shares_storage(m, f(m)) && RK._shares_storage(f(m), m)
        @test !RK._shares_storage(m, f(copy(m)))
    end
    # Julia compares the indices of two views, and so does RK, also inside a type.
    @test RK._shares_storage(view(x, 1:3), view(x, 3:6))
    @test !RK._shares_storage(view(x, 1:3), view(x, 4:6))
    @test !RK._shares_storage(view(x, 1:3), Reversed(view(x, 4:6)))
    # An empty array can grow. From Julia 1.11 on, `Base.mightalias` says no even of itself.
    empty = Float64[]
    @test RK._shares_storage(empty, empty) && RK._shares_storage(empty, Diagonal(empty))
    @test !RK._keeps_result(identity, empty, (empty,)) && RK._keeps_result(copy, Float64[], (empty,))
    # Beside each other in containers, two empty arrays share nothing, and one does with
    # itself, also through a view, a transpose or a reshape of it.
    ids = Dict{UInt,Nothing}()
    for make in (() -> Float64[], () -> zeros(0, 3), () -> falses(0), () -> falses(0, 3), () -> Vector{Float64}[])
        one, other = make(), make()
        @test RK._any_storage_shared([one], [one]) && RK._ad_shares_memory([one], [one], ids)
        @test !RK._any_storage_shared([one], [other]) && !RK._ad_shares_memory([one], [other], ids)
        # An empty matrix cannot grow, and its `vec` is an array of its own.
        one isa Matrix && continue
        for f in (a -> view(a, :), vec, a -> reshape(view(a, :), 1, :), a -> transpose(vec(a)))
            @test RK._any_storage_shared([f(one)], [one]) && RK._any_storage_shared([one], [f(one)])
            @test RK._ad_shares_memory([f(one)], [one], ids) && RK._ad_shares_memory([one], [f(one)], ids)
            @test RK._ad_shares_memory([f(one)], [f(one)], ids)
            @test !RK._ad_shares_memory([f(one)], [other], ids) && !RK._ad_shares_memory([f(one)], [f(other)], ids)
        end
    end
    # A view shares its indices too, and a `BitArray` its bits with a reshape.
    indices, bits = [1, 2], trues(2, 2)
    @test RK._ad_shares_memory([view(x, indices)], [indices], ids) && !RK._ad_shares_memory([view(x, indices)], [copy(indices)], ids)
    @test RK._ad_shares_memory([vec(bits)], [bits], ids) && !RK._ad_shares_memory([vec(bits)], [copy(bits)], ids)
    # An empty `Dict` or `Set` can grow, and is then shared by all who hold it.
    for held in (Dict{Int,Float64}(), Dict{Int,Vector{Float64}}(), Set{Int}(), Base.IdSet{Any}())
        @test RK._any_storage_shared([held], [held]) && RK._any_storage_shared((; held), Any[held])
    end
    @test !RK._ad_shares_memory([[1.0], Float64[]], ([[1.0], Float64[]], [Float64[]]), ids)
    if isdefined(Core, :Memory)
        # An array that was emptied keeps its memory, and a reshape can still read it.
        entries = [1.0, 2.0]
        reshaped = reshape(entries, 1, 2)
        empty!(entries)
        @test RK._ad_shares_memory([reshaped], [entries], ids) && RK._any_storage_shared([entries], [reshaped])
    end
    # Arrays in the containers of Julia, among them the `Memory` of a `Dict`.
    for hold in (v -> Dict(:a => v), v -> Any[1, v], v -> Ref(v), v -> [[v]], v -> Dict(1 => (; v)), v -> (1, [v]))
        @test RK._any_storage_shared(x, hold(x)) && RK._any_storage_shared(hold(x), x)
        @test RK._any_storage_shared(hold(x), [x]) && RK._any_storage_shared([Diagonal(x)], hold(x))
        @test !RK._any_storage_shared(x, hold(copy(x))) && !RK._any_storage_shared(hold(x), hold(copy(x)))
        @test !RK._keeps_result(identity, x, (hold(x),)) && RK._keeps_result(identity, x, (hold(copy(x)),))
    end
    if isdefined(Base, :Memory)
        slots = getfield(Base, :Memory){Vector{Float64}}(undef, 2)
        slots[2] = x
        @test RK._any_storage_shared(x, slots) && RK._any_storage_shared([x], slots) && !RK._any_storage_shared([copy(x)], slots)
        @test !RK._keeps_result(identity, x, (slots,))
    end
    # The types that Julia names correctly take its test alone, and no memory.
    for A in (Vector{Float64}, Matrix{Int}, BitVector, UnitRange{Int}, typeof(view(x, 1:3)), typeof(view(m, :, 1)),
              typeof(transpose(m)), typeof(reshape(view(x, 1:4), 2, 2)), Vector{Vector{Float64}})
        @test !RK._hides_storage(A)
    end
    bytes(a, b) = @allocated RK._shares_storage(a, b)
    for b in (m, Diagonal(x), Reversed(x), Symmetric(m))
        bytes(x, b)
        @test bytes(x, b) == 0
    end
end

totals(cells) = [sum(c) for c in cells]
@kernel diagonal_cells(position, data) = begin
    cells = plate(data) do item
        scaled = position .* item
        Diagonal(scaled)
    end
    entries = totals(cells)
end
@kernel symmetric_cells(position, data) = begin
    cells = plate(data) do item
        scaled = position .* item
        Symmetric(scaled)
    end
    entries = totals(cells)
end
@kernel reversed_cells(position, data) = begin
    cells = plate(data) do item
        scaled = position .* item
        Reversed(scaled)
    end
    entries = totals(cells)
end
@kernel lazy_cells(position, data) = begin
    cells = plate(data) do item
        scaled = position .* item
        Held(scaled, "cell")
    end
    entries = totals(cells)
end

@testset "cells of a batched kernel: $(name)" for (name, spec, data) in (
        ("Diagonal", diagonal_cells, [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]),
        ("Symmetric", symmetric_cells, [[1.0 2.0; 2.0 3.0], [10.0 20.0; 20.0 30.0]]),
        ("a type of the user", reversed_cells, [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]),
        ("a mutable type", lazy_cells, [[1.0, 2.0], [10.0, 20.0]]))
    positions = [1.0, 2.0, 5.0]
    expected = [p * sum(item) for item in data, p in positions]
    @test vectorize(spec; batched = :position)(positions, data) == expected
    reader = copy(vectorize(spec; batched = :position, reuse = true))
    @test all(_ -> reader(positions, data) == expected, 1:3)
end

@kernel scaled_total(position, shared) = begin
    scaled = position .* shared
    out = sum(scaled)
    return out
end
@testset "a result handed back inside $(wrap)" for wrap in (identity, Diagonal, Reversed)
    positions = [1.0, 2.0, 3.0]
    reader = copy(vectorize(scaled_total; batched = :position, reuse = true))
    borrowed = reader(positions, wrap([1.0, 1.0, 1.0]))
    before = copy(borrowed)
    @test reader(positions, wrap(borrowed)) == positions .* sum(before)
    @test borrowed == before
end

@kernel shifted(x, offset) = begin
    y = x .+ offset
end
@kernel times(A, x) = begin
    y = A * x
end
# An array of plain bits. It holds a pointer and says itself what it overlaps.
struct Borrowed <: AbstractVector{Float64}
    start::Ptr{Float64}
    length::Int
end
Borrowed(a::Vector{Float64}) = Borrowed(pointer(a), length(a))
Base.size(b::Borrowed) = (b.length,)
Base.getindex(b::Borrowed, i::Int) = unsafe_load(b.start, i)
Base.mightalias(a::Array, b::Borrowed) =
    pointer(a) < b.start + 8 * b.length && b.start < pointer(a) + sizeof(a)
Base.mightalias(b::Borrowed, a::Array) = Base.mightalias(a, b)
@testset "a destination inside an input or bound data" begin
    x = [1.0, 10.0, 100.0]
    for wrap in (identity, Reversed, v -> Held(v, "offset"), Loose)
        d = [2.0, 3.0, 5.0]
        @test_throws "overlaps an input" prepare_into(shifted)(d, x, wrap(d))
        @test_throws "overlaps an input" prepare_into(shifted; bound = (; offset = wrap(d)))(d, x)
        @test d == [2.0, 3.0, 5.0]
        @test prepare_into(shifted)(zeros(3), x, wrap(d)) == x .+ wrap([2.0, 3.0, 5.0])
    end
    d = [2.0, 3.0, 5.0]
    @test_throws "overlaps an input" prepare_into(times)(d, Diagonal(d), x)
    GC.@preserve d begin
        @test_throws "overlaps an input" prepare_into(shifted)(d, x, Borrowed(d))
        @test d == [2.0, 3.0, 5.0]
        @test prepare_into(shifted)(zeros(3), x, Borrowed(d)) == x .+ d
    end
    # Two parts of one array do not overlap.
    v = collect(1.0:6.0)
    @test prepare_into(shifted)(view(v, 4:6), x, Reversed(view(v, 1:3))) == [4.0, 12.0, 101.0]
end

# The source of a program names globals. From Julia 1.12 on, the binding of a global lists
# the compiled code of other modules that reads it, and a search that went on from there
# into the tables of the compiler crashed.
module Named
used_elsewhere(x) = x + 1
varied = [1.0, 2.0]
const kept = [3.0]
end
reads_named(x) = Named.used_elsewhere(x) + sum(Named.varied) + sum(Named.kept)
@testset "the globals that code names" begin
    @test reads_named(1.0) == 8.0
    code(name) = Expr(:call, GlobalRef(Named, name), :x)
    for name in (:used_elsewhere, :never_defined)
        @test !RK._into_aliases(zeros(2), code(name)) && !RK._any_storage_shared([zeros(2)], [code(name)])
        @test isempty(RK._storage_ids!(Set{UInt}(), code(name).args[1], Base.IdSet{Any}()))
    end
    # The array of a global is still found, and code itself holds none.
    for (name, array) in ((:varied, Named.varied), (:kept, Named.kept))
        @test RK._into_aliases(array, code(name)) && !RK._into_aliases(copy(array), code(name))
        @test RK._any_storage_shared([array], [code(name)]) && !RK._any_storage_shared([copy(array)], [code(name)])
    end
    method = only(methods(reads_named))
    @test !RK._into_aliases(zeros(2), Any[method]) && !RK._any_storage_shared([zeros(2)], Any[method])
end

# The search for the destination in nested data notes what it has seen, in a table, unless
# the type of the entries bounds what it can find there.
struct Tree
    data::Vector{Float64}
    kids::Vector{Tree}
end
struct SparseTree
    data::Vector{Float64}
    kids::Vector{Union{Nothing,SparseTree}}
end
mutable struct Link
    data::Vector{Float64}
    next::Union{Nothing,Link}
end
mutable struct Labelled
    rows::Vector{Vector{Float64}}
    label::String
end
struct Subject
    table::Vector{Vector{Float64}}
end
const Record = @NamedTuple{h::Float64, density::Float64}
# Two array types of the same fields. No other test may ask about one before its view here.
for Table in (:Table, :WholeTable)
    @eval struct $Table <: AbstractMatrix{Float64}
        starts::Vector{Int}
        data::Vector{Float64}
    end
    @eval Base.size(::$Table) = (2, 2)
    @eval Base.getindex(t::$Table, i::Int, j::Int) = t.data[t.starts[j] + i]
end
walk(d, x) = RK._into_aliases(d, x)
walk_bytes(d, x) = (walk(d, x); walk(d, x); @allocated walk(d, x))
walk_findings(d, x) = RK._level_code_findings(:all, walk, (typeof(d), typeof(x)))
# A destination that counts the arrays it is compared with.
struct Compared
    n::Base.RefValue{Int}
end
RK._into_storage_overlap(c::Compared, ::AbstractArray) = (c.n[] += 1; false)
# A destination that keeps the table the search holds at each vector of vectors.
struct Handed
    tables::Vector{Any}
end
RK._into_storage_overlap(::Handed, ::AbstractArray) = false
RK._into_aliases(h::Handed, ::Vector{Vector{Float64}}, seen) = (push!(h.tables, seen); false)
@testset "the search in nested data" begin
    @test all(RK._type_bounds_walk, (Vector{Float64}, Vector{Record}, Base.RefValue{Float64},
        Tuple{Vector{Float64},Vector{Float64},String}, Union{Nothing,Vector{Int}}))
    @test !any(RK._type_bounds_walk, (Vector{Vector{Float64}}, Labelled, Subject, Tree, SparseTree,
        Link, Any, Vector{Any}, Function, Base.RefValue{Any}, Base.RefValue{Vector{Float64}},
        Tuple{Vector{Float64},Link}))

    d = [1.0, 2.0]
    rows = ([[3.0], d], (; a = [[3.0]], b = [[4.0], d]), [(; row = [3.0]), (; row = d)])
    deeper = ([[[3.0]], [[4.0], d]], Labelled([[3.0], d], "a"),
              [Labelled([[3.0]], "a"), Labelled([d], "b")], [Subject([[3.0]]), Subject([d])])
    # Whether a view of a table or the table itself comes first, as with a sparse matrix.
    viewed, whole = Table([0, 2], [3.0, 4.0, 5.0, 6.0]), WholeTable([0, 2], [3.0, 4.0, 5.0, 6.0])
    for value in (view(viewed, :, 1:2), viewed, whole, view(whole, :, 1:2))
        kept = RK._ComparedArray(d)
        @test isempty(walk_findings(kept, value))
        @test !walk(kept, value) && walk(RK._ComparedArray(value isa SubArray ? parent(value).data : value.data), value)
    end
    for value in (rows..., deeper...)
        apart = deepcopy(value)
        @test walk(d, value) && !walk(d, apart)
        @test isempty(walk_findings(d, value))
    end
    for value in (rows..., [[Record((0.1, 0.0))], Record[]])
        @test walk_bytes(d, deepcopy(value)) == 0
    end
    # An array of plain bits is asked wherever it stands.
    other = [3.0, 4.0]
    GC.@preserve d other for hold in (identity, b -> (b, [5.0]), Ref, b -> Ref((b, [5.0])), b -> (; b, name = "b"))
        @test walk(d, hold(Borrowed(d))) && !walk(d, hold(Borrowed(other)))
        @test isempty(walk_findings(d, hold(Borrowed(d))))
    end
    # Mutable entries are noted in one table, not in one each.
    handed = Handed([])
    @test !walk(handed, [Ref([[Float64(i)]]) for i in 1:8])
    @test length(handed.tables) == 8 && first(handed.tables) isa Base.IdSet
    @test all(t -> t === first(handed.tables), handed.tables)
    # An entry that was never set holds no array.
    partial = Vector{Vector{Float64}}(undef, 3)
    @test !walk(d, partial)
    partial[3] = d
    @test walk(d, partial)

    # Five entries share a table of ten rows, which is searched once.
    table = [[Float64(i)] for i in 1:10]
    compared = Compared(Ref(0))
    @test !walk(compared, [Subject(table) for _ in 1:5])
    @test compared.n[] == 1 + 5 + 10

    tree = Tree([3.0], [Tree([4.0], Tree[])])
    push!(tree.kids[1].kids, tree)
    sparse = SparseTree([3.0], [nothing])
    push!(sparse.kids, sparse)
    link = Link([3.0], Link([4.0], nothing))
    link.next.next = link
    anything = Any[[3.0], 1]
    push!(anything, anything)
    for (value, held) in ((tree, tree.kids[1].data), (sparse, sparse.data), (link, link.next.data),
                          (anything, anything[1]))
        @test !walk(d, value) && walk(held, value)
    end
    # These types are concrete, so the table of what was seen is no fault of theirs.
    @test isempty(walk_findings(d, tree)) && isempty(walk_findings(d, sparse)) &&
          isempty(walk_findings(d, link))
    # What a caller leaves untyped is still reported.
    @test any(f -> f.kind === :dynamic, walk_findings(d, anything))
    @test any(f -> f.kind === :dynamic, walk_findings(d, Loose(d)))
end

@kernel weighted(x::AbstractVector{Float64}, D::AbstractMatrix{Float64}) = begin
    total::Float64 = sum(D * x)
    return total
end
@kernel weighted_record(r) = begin
    total = sum(r.b * r.a)
    return total
end
@testset "two active inputs that share memory" begin
    # total = sum(D[i, i] * x[i]) has the partial derivatives D[i, i] and x[i].
    x = [1.0, 2.0, 5.0]
    for D in (Diagonal(x), Diagonal(copy(x)))
        dx, dD = values(ad_gradient(weighted, REV, x, D; active = (:x, :D), want = :total))
        @test dx == x && diag(dD) == x
        p = prepare_ad(weighted, REV, copy(x), Diagonal(copy(x)); active = (:x, :D), want = :total)
        dx, dD = values(last(ad_value_and_gradient(p, x, D)))
        @test dx == x && diag(dD) == x
        da, db = values(ad_gradient(weighted_record, REV, (; a = x, b = D); active = :r, want = :total))
        @test da == x && diag(db) == x
    end
    @test x == [1.0, 2.0, 5.0]
end
end
