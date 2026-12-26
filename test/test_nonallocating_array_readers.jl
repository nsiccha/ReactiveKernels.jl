module NonallocatingArrayReaders

using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

@kernel selection(q::Vector{Float64}, x::Vector{Vector{Float64}}, ids::Vector{Vector{Int}}) = begin
    cells = plate(x, ids) do row, I
        y = q[1] .+ q[2] .* row
        selected = y[I]
        2.0 .* selected
    end
    total = sum(sum, cells; init = 0.0)
end

# The two reads belong to one broadcast, so both can read through I.
@kernel shared_selection(q::Vector{Float64}, x::Vector{Vector{Float64}},
                         ids::Vector{Vector{Int}}) = begin
    cells = plate(x, ids) do row, I
        y = q[1] .+ q[2] .* row
        selected = y[I]
        selected .* selected
    end
    total = sum(sum, cells; init = 0.0)
end

# Separate consumers keep a buffer. Its length can change without
# changing the number of cells in the plate.
@kernel stored_selection(q::Vector{Float64}, x::Vector{Vector{Float64}},
                         ids::Vector{Vector{Int}}) = begin
    cells = plate(x, ids) do row, I
        y = q[1] .+ q[2] .* row
        selected = y[I]
        squares = selected .* selected
        squares .+ selected
    end
    total = sum(sum, cells; init = 0.0)
end

@kernel slices(q::Vector{Float64}, grid::Matrix{Int}, ids::Vector{Int}) = begin
    products = q .* transpose(q)
    a = products[grid]
    b = products[ids]
    shifted = a .+ 0.1
    centered = b .- 0.1
    total = sum(abs2, shifted) + sum(centered)
end

@kernel slice_rows(q::Vector{Float64}, ids::Vector{Int}) = begin
    products = q .* transpose(q)
    a = products[ids, :]
    b = products[ids]
    shifted = a .+ 0.1
    centered = b .- 0.1
    total = sum(abs2, shifted) + sum(centered)
end

@kernel differences(q::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    cells = plate(rows) do row
        row .* (q[2:4] .- q[1:3])
    end
    total = sum(sum, cells; init = 0.0)
end

@kernel weights(q::Vector{Float64}, w::Vector{Float64}, n::Int) = begin
    squares = q .* q
    a = reshape(squares, n, :)
    weighted = a .* w
    entries = vec(weighted)
    total = sum(abs2, entries)
end

@kernel flatten(q::Vector{Float64}, rows::Vector{Vector{Int}}) = begin
    cells = plate(rows) do row
        q[1] .* row
    end
    flat = reduce(vcat, cells)
    total = sum(abs2, flat)
end

# One row of a dotted call repeated over the rows of a matrix, in the spellings
# a model can use for it: beside the matrix, inside nested broadcasts, under a
# name, and as a reshape of the input itself.
@kernel repeated_row(q::Vector{Float64}, z::Matrix{Float64}) = begin
    a = z .- reshape(exp.(q), 1, :)
    b = log1p.(z .* z .+ 2.0 .* abs2.(reshape(q .* q, 1, :)))
    r = reshape(sin.(q), 1, :)
    c = 0.5 .* (z .+ r)
    d = z .+ reshape(q, 1, :)
    total = sum(abs2, a) + sum(b) + sum(abs2, c) + sum(abs2, d)
end

@kernel row_products(q::Vector{Float64}, z::Matrix{Float64}, A::Matrix{Float64}) = begin
    a = z * reshape(cos.(q), 1, :)
    r = reshape(exp.(q), 1, :)
    b = z * r
    c = A * reshape(q .* q, :, 1)
    d = z * transpose(sin.(q))
    total = sum(abs2, a) + sum(abs2, b) + sum(abs2, c) + sum(abs2, d)
end

# A generated program declares its values' types. The declarations change no
# value here, so each flattened matrix is read in place: by a broadcast, inside
# a nested broadcast, by a concatenation of rows or of columns, and by a product.
@kernel declared_columns(q::Vector{Float64}, z::Matrix{Float64}) = begin
    w::Matrix{Float64} = exp.(q[1] .* z)
    s::Vector{Float64} = vec(sum(w; dims = 2))
    a::Vector{Float64} = q[2] .+ s
    v::Matrix{Float64} = q[1] .+ z
    t::Vector{Float64} = vec(v)
    b::Vector{Float64} = 2.0 .* log1p.(t .* t)
    h::Matrix{Float64} = sum(v; dims = 2)
    u::Vector{Float64} = vec(h)
    c::Matrix{Float64} = hcat(a, u)
    p::Matrix{Float64} = reshape(q, :, 1) .* q[2]
    e::Vector{Float64} = vec(p)
    f::Vector{Float64} = vcat(e, a)
    r::Vector{Float64} = q .* q
    m::Matrix{Float64} = reshape(r, 1, :)
    d::Matrix{Float64} = z .+ m
    total::Float64 = sum(abs2, a) + sum(b) + sum(abs2, c) + sum(abs2, d) + sum(abs2, f)
end

@kernel declared_product(q::Vector{Float64}, z::Matrix{Float64}) = begin
    w::Matrix{Float64} = exp.(reshape(q .* q, :, 1))
    s::Vector{Float64} = vec(w)
    a::Vector{Float64} = z * s
    b::Vector{Float64} = z * vec(w)
    total::Float64 = sum(abs2, a) + sum(b)
end

# The other operand of each sum is the result of a step without a name.
@kernel beside_steps(q::Vector{Float64}, z::Matrix{Float64}, A::Matrix{Float64}) = begin
    w = exp.(q[1] .* z)
    a::Vector{Float64} = z * q .+ vec(sum(w; dims = 2))
    b = reshape(cos.(q), 1, :) .+ A * reshape(exp.(q), 1, :)
    c = hcat(z * sin.(q), vec(sum(w .* w; dims = 2)))
    total = sum(abs2, a) + sum(abs2, b) + sum(abs2, c)
end

# `permutedims` of a computed vector: beside a matrix, inside a nested broadcast,
# read twice, in a product and as a result. `transpose` and `adjoint` of one are
# wrappers, which cost nothing.
@kernel turned(q::Vector{Float64}, z::Matrix{Float64}) = begin
    s = exp.(q)
    a = z .+ permutedims(s)
    b = z .* sin.(permutedims(q .* 2.0))
    d = z .- transpose(s) .+ s'
    total = sum(abs2, a) + sum(b) + sum(abs2, d)
end
@kernel turned_twice(q::Vector{Float64}, z::Matrix{Float64}) = begin
    row = permutedims(exp.(q))
    a = z .+ row
    total = sum(a) + sum(abs2, row)
end
@kernel turned_product(q::Vector{Float64}, z::Matrix{Float64}) = begin
    row = permutedims(cos.(q))
    c = q * row
    e = row * permutedims(row)
    total = sum(abs2, c) + e[1, 1]
end
@kernel turned_result(q::Vector{Float64}) = begin
    s = 2.0 .* q
    row = permutedims(s)
end
# Integers and bits, in a helper: the row of a `BitVector` shares its bits.
@traceable function turned_weights(q, limit)
    place = eachindex(q)
    valid = place .<= limit
    row = permutedims(valid)
    low = div.(place .* 2, 3)
    inside = ifelse.((place .> permutedims(low)) .& row, 1.0, 0.0)
    ifelse.(row, inside .* q, -1.0)
end
@kernel turned_bits(q::Vector{Float64}, limit::Int) = begin
    w = turned_weights(q, limit)
    total = sum(w) + sum(abs2, w)
end
# A name that holds a vector or, after the branch, a matrix.
@kernel turned_either(x::Vector{Float64}, A::Matrix{Float64}, flag::Bool) = begin
    out = begin
        v = x .> 0
        w = 2 .* x
        if flag
            v = A .> 0
            w = 2 .* A
        end
        u = v
        (size(permutedims(v)), size(permutedims(w)), size(permutedims(u)))
    end
end
# The same read in place, by a sum and by a dotted call.
@kernel turned_either_read(x::Vector{Float64}, A::Matrix{Float64}, z::Matrix{Float64}, flag::Bool) = begin
    out = begin
        v = 2 .* A
        w = 2 .* x
        if flag
            v = 2 .* x
            w = 2 .* A
        end
        (sum(vec(v)), sum(z .+ reshape(w, 2, 3)))
    end
end
# The caller's own array.
@kernel turned_input(q::Vector{Float64}, z::Matrix{Float64}) = begin
    row = permutedims(q)
    a = row .* 3.0
    total = sum(z .+ a) + sum(row)
end

# A row or a column of an input that several statements read: dotted calls, also twice in
# one, and products. The statements read the caller's vector itself.
@kernel shared_rows(q::Vector{Float64}, z::Matrix{Float64}) = begin
    row = permutedims(q)
    a = z .- row
    b = a .* row .+ exp.(row .* 0.5)
    column = reshape(q, :, 1)
    c = z * column
    d = sin.(column) .* 2.0
    total = sum(abs2, a) + sum(b) + sum(abs2, c) + sum(d)
end
# The row is also a result.
@kernel shared_result(q::Vector{Float64}, z::Matrix{Float64}) = begin
    row = permutedims(q)
    a = z .+ row
    b = z .* row
    out = (row, a, b)
end

# W and V are constant and stand beside a read of an active vector.
@kernel weighted_reads(q::Vector{Float64}, z::Matrix{Float64}, W::Matrix{Float64},
                       V::Matrix{Float64}, J::Matrix{Int}) = begin
    g::Vector{Float64} = exp.(q)
    a::Vector{Float64} = z * q .+ vec(sum(W .* g[J]; dims = 2))
    b::Vector{Float64} = q[1] .+ vec(sum(V .* g[J]; dims = 2))
    return a, b
end

# This declaration converts, so the assignment has to run.
@kernel converted_column(q::Vector{Float64}, z::Matrix{Float64}) = begin
    w = q[1] .* z
    s::Vector{Float32} = vec(w)
    a = 2.0 .* s
    total = sum(a)
end

const backend = AutoEnzyme(mode = Enzyme.Reverse)
const audit = (; type_stability = :error, type_stability_level = :all)
# Without this repair Enzyme copies the constant matrix of a product on every
# reverse call.
const PRODUCTS_REUSED = isdefined(Enzyme, :has_dogfood_repair) &&
    Enzyme.has_dogfood_repair(:constant_shared_callees)

# A derivative call has its own buffers. Exercise changed data and returning
# to the original sizes with the same preparation, including primal calls
# between gradients. Check the first result at each size as well as steady use.
function check_calls(native, cached, ordinary, buffered, args, reused)
    saved = deepcopy(args)
    q = first(args)
    g, ref = similar(q), similar(q)
    expected = native(args...)
    @test first(ad_value_and_gradient!(ordinary, ref, args...)) ≈ expected
    for rep in 1:4
        value = cached(args...)
        y, dest = ad_value_and_gradient!(buffered, g, args...)
        rep in (1, 4) || continue
        @test value ≈ expected
        @test dest === g
        @test y ≈ expected
        @test g ≈ ref
    end
    @test (@allocated cached(args...)) == 0
    @test (@allocated ad_value_and_gradient!(buffered, g, args...)) == 0 skip = !reused
    @test g ≈ ref
    @test args == saved
end

nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 0
function check_bound(ad, ordinary, args, reused)
    q = first(args)
    g, ref = similar(q), similar(q)
    expected = first(ad_value_and_gradient!(ordinary, ref, args...))
    @test first(ad_value_and_gradient!(ad, g, q)) ≈ expected
    @test g ≈ ref
    @test (@allocated ad_value_and_gradient!(ad, g, q)) == 0 skip = !reused
    @test g ≈ ref
end

# `products`: the kernel multiplies by a constant matrix, so its gradient reuses
# all its buffers only with `PRODUCTS_REUSED`.
function check(spec, have, examples; products = false)
    reused = !products || PRODUCTS_REUSED
    args = first(examples)
    native = prepare(spec; have, want = :total, audit...)
    cached = prepare_nonallocating(spec, args...; have, want = :total, audit...)
    ordinary = prepare_ad(native, backend, args...; active = :q, audit...)
    buffered = prepare_ad(cached, backend, args...; active = :q, audit...)
    for values in examples
        check_calls(native, cached, ordinary, buffered, values, reused)
    end
    check_calls(native, cached, ordinary, buffered, args, reused)

    # Bound sizes can change independently of the emitted body.
    function at(values)
        bound = NamedTuple{Base.tail(have)}(Base.tail(values))
        prepare_nonallocating(spec, first(values); have, want = :total, bound, audit...)
    end
    small, large = at(args), at(last(examples))
    @test nodes(code_expr(small)) == nodes(code_expr(large))
    @test small(first(args)) ≈ native(args...)
    @test large(first(last(examples))) ≈ native(last(examples)...)
    ad = prepare_ad(small, backend, first(args); active = :q, audit...)
    check_bound(ad, ordinary, args, reused)
end

@testset "selections, nested broadcasts, reshape readers and ragged concatenation" begin
    q = [0.61, -0.23, 1.2, 2.4]
    x = collect(0.3:0.1:0.8)
    ids = [[1, 4], [5, 4, 1], Int[], [1, 2, 3, 2]]
    changed = [[4, 1, 1], Int[], [4, 5, 4, 6], [1]]
    rows = [x[1:3], x[2:4], x[3:5]]
    for spec in (selection, shared_selection, stored_selection)
        check(spec, (:q, :x, :ids),
              [(q, fill(x, 4), ids), (-q, fill(reverse(x), 4), changed),
               (q, Vector{Float64}[], Vector{Int}[]),
               (q, fill(x, 32), repeat(ids, 8))])
    end
    grid = [1 3; 3 4]
    check(slices, (:q, :grid, :ids),
          [(q, grid, [1, 1, 2]), (x, zeros(Int, 2, 0), Int[]),
           (x, repeat(grid, 4, 3), repeat([3, 1], 9))])
    check(slice_rows, (:q, :ids), [(q, [1, 1, 3]), (q, Int[]), (repeat(q, 2), [2, 2, 4, 7])])
    check(differences, (:q, :rows),
          [(q, rows), (x, Vector{Float64}[]), (-q, repeat(rows, 10))])
    check(weights, (:q, :w, :n),
          [(q, x[1:2], 2), (x, q[1:3], 3), (Float64[], q, 4), (repeat(x, 20), q, 4)])
    check(flatten, (:q, :rows),
          [(q, ids), (-q, changed), (x, [Int[], Int[]]), (q, repeat(ids, 8))])
end

calls(x, f) = x isa Expr ?
    Int(Meta.isexpr(x, :call) && first(x.args) == GlobalRef(ReactiveKernels, f)) +
    sum(y -> calls(y, f), x.args; init = 0) : 0

@testset "a reshaped vector beside a matrix and in a product" begin
    q = [0.61, -0.23, 1.2, 2.4]
    x = collect(0.3:0.1:0.8)
    z = [0.3 -0.2 1.1 0.4; 0.7 0.5 -0.6 0.9; -1.0 0.2 0.1 0.8]
    check(repeated_row, (:q, :z),
          [(q, z), (-q, z[1:1, :]), (q[1:1], z[:, 1:1]), (q, zeros(0, 4)),
           (repeat(x, 20), repeat(z, 10, 30))])
    k = prepare_nonallocating(repeated_row, q, z; have = (:q, :z), want = :total)
    @test calls(code_expr(k), :_matrix_reader) == 4
    @test calls(code_expr(k), :_array_header!) == 0
    # The dimensions of the broadcast are still checked, and an earlier result
    # can be the next input.
    @test_throws DimensionMismatch k(q, z[:, 1:3])
    m = prepare_nonallocating(repeated_row, q, z; have = (:q, :z), want = :a)
    first_result = m(q, z)
    saved = copy(first_result)
    @test m(q, first_result) == saved .- transpose(exp.(q))

    column = z[:, 1:1]
    have = (:q, :z, :A)
    p = prepare_nonallocating(row_products, q, column, z; have, want = :total)
    @test calls(code_expr(p), :_matrix_reader) == 3
    @test calls(code_expr(p), :_array_header!) == 0
    @test_throws DimensionMismatch p(q, z, z)
    check(row_products, have,
          [(q, column, z), (-q, z[1:1, 1:1], z[1:2, :]), (q[1:1], column, column),
           (q, zeros(0, 1), zeros(0, 4)), (repeat(x, 20), repeat(column, 10), repeat(z, 10, 30))];
          products = true)
end

@testset "permutedims of a vector" begin
    q = [0.61, -0.23, 1.2, 2.4]
    x = collect(0.3:0.1:0.8)
    z = [0.3 -0.2 1.1 0.4; 0.7 0.5 -0.6 0.9; -1.0 0.2 0.1 0.8]
    check(turned, (:q, :z),
          [(q, z), (-q, z[1:1, :]), (q[1:1], z[:, 1:1]), (repeat(x, 20), repeat(z, 10, 30))])
    bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))
    # A row that is read twice has a header of its own, which a call keeps. A
    # gradient makes it anew, as for `reshape`.
    for spec in (turned_twice, turned_product)
        plain = prepare(spec; have = (:q, :z), want = :total)
        kept = prepare_nonallocating(spec; have = (:q, :z), want = :total)
        # Another length, and back.
        for (v, m) in ((q, z), (q[1:2], z[:, 1:2]), (q, z))
            @test kept(v, m) ≈ plain(v, m)
            @test bytes(kept, v, m) == 0
        end
        g, ref = similar(q), similar(q)
        ad_value_and_gradient!(prepare_ad(kept, backend, q, z; active = :q), g, q, z)
        ad_value_and_gradient!(prepare_ad(plain, backend, q, z; active = :q), ref, q, z)
        @test g ≈ ref
    end
    plain, kept = prepare(turned_result; want = :row), prepare_nonallocating(turned_result; want = :row)
    for v in (q, x, -q, x)
        @test kept(v)::Matrix{Float64} == plain(v)
        @test bytes(kept, v) == 0
        @test !Base.mightalias(kept(v), v)
    end
    plain, kept = prepare(turned_bits; want = :total), prepare_nonallocating(turned_bits; want = :total)
    # 70 entries need two words of bits.
    for v in (q, collect(1.0:70.0), q), limit in (2, 0, 60)
        @test kept(v, limit) ≈ plain(v, limit)
        @test bytes(kept, v, limit) == 0
    end
    either, x2, A2 = prepare_nonallocating(turned_either; want = :out), [1.0, -1.0], [1.0 2.0 3.0; 4.0 5.0 6.0]
    @test either(x2, A2, true) == ((3, 2), (3, 2), (3, 2))
    @test either(x2, A2, false) == ((1, 2), (1, 2), (1, 2))
    plain, kept = prepare(turned_either_read; want = :out), prepare_nonallocating(turned_either_read; want = :out)
    for flag in (true, false)
        @test kept(collect(1.0:6.0), A2, -A2, flag) == plain(collect(1.0:6.0), A2, -A2, flag)
    end
    # A row of an input that several statements read has no header at all, in the
    # gradient neither.
    check(shared_rows, (:q, :z),
          [(q, z), (-q, z[1:1, :]), (q[1:1], z[:, 1:1]), (repeat(x, 20), repeat(z, 10, 30))])
    # One that is a result stays a `Matrix` over the caller's array, as Julia's is.
    kept = prepare_nonallocating(shared_result; want = :out)
    @test kept(q, z) == prepare(shared_result; want = :out)(q, z)
    @test first(kept(q, z)) isa Matrix{Float64} && Base.mightalias(first(kept(q, z)), q)
    # The row of an input is the caller's array: read, and never written.
    given = copy(q)
    plain, kept = prepare(turned_input; want = :total), prepare_nonallocating(turned_input; want = :total)
    for scale in (1.0, -2.0)
        @test kept(q, scale .* z) ≈ plain(q, scale .* z)
    end
    @test q == given
end

# Measured in a function of its own: the call is inferred there, so the returned
# tuples are not boxed.
pullback_bytes(p, g, seed, x) = @allocated ad_value_and_pullback!(p, g, seed, x)

# The gradient of one result does not show the copies; a pullback of both does.
function check_weighted_reads(q, z, W, V, J)
    have = (:q, :z, :W, :V, :J)
    kernel = prepare_nonallocating(weighted_reads, q; have, want = (:a, :b),
                                   bound = (; z, W, V, J), audit...)
    seed = (cos.(axes(z, 1)), sin.(axes(z, 1)))
    pullback = prepare_ad_pullback(kernel, backend, seed, q; active = :q, audit...)
    g = similar(q)
    for x in (q, reverse(q), q)
        reads = [sum((W .* seed[1] .+ V .* seed[2]) .* (J .== k)) for k in eachindex(x)]
        expected = z' * seed[1] .+ exp.(x) .* reads
        expected[1] += sum(seed[2])
        (a, b), dest = ad_value_and_pullback!(pullback, g, seed, x)
        @test a ≈ z * x .+ vec(W) .* exp.(x)[vec(J)]
        @test b ≈ x[1] .+ vec(V) .* exp.(x)[vec(J)]
        @test dest === g
        @test g ≈ expected
        @test pullback_bytes(pullback, g, seed, x) == 0
        @test g ≈ expected
    end
end

@testset "a constant matrix beside a read of an active vector" begin
    # Enzyme without this repair copies W and V on every reverse call.
    if isdefined(Enzyme, :has_dogfood_repair) &&
            Enzyme.has_dogfood_repair(:constant_inactive_reads)
        q = [0.61, -0.23, 1.2, 2.4]
        z = [0.3 -0.2 1.1 0.4; 0.7 0.5 -0.6 0.9; -1.0 0.2 0.1 0.8]
        W, V, J = z[:, 1:1], z[:, 2:2], reshape([4, 1, 4], 3, 1)
        check_weighted_reads(q, z, W, V, J)
        check_weighted_reads(q, repeat(z, 10), repeat(W, 10), repeat(V, 10), repeat(J, 10))
    else
        @test_skip "warm pullbacks without a copy of the constant matrices"
    end
end

@testset "declared types keep the in-place readers" begin
    q = [0.61, -0.23, 1.2, 2.4]
    x = collect(0.3:0.1:0.8)
    z = [0.3 -0.2 1.1 0.4; 0.7 0.5 -0.6 0.9; -1.0 0.2 0.1 0.8]
    examples = [(q, z), (-q, z[1:1, :]), (q, zeros(0, 4)), (repeat(x, 20), repeat(z, 10, 30))]
    k = prepare_nonallocating(declared_columns, q, z; have = (:q, :z), want = :total)
    @test calls(code_expr(k), :_array_header!) == 0
    @test calls(code_expr(k), :_LinearColumn) == 4
    check(declared_columns, (:q, :z), examples)
    p = prepare_nonallocating(declared_product, q, z; have = (:q, :z), want = :total)
    @test calls(code_expr(p), :_array_header!) == 0
    @test calls(code_expr(p), :_vector_reader) == 2
    check(declared_product, (:q, :z), examples; products = true)

    # A step's result without a name has the type of its buffer.
    b = prepare_nonallocating(beside_steps, q, z, z[:, 1:1]; have = (:q, :z, :A), want = :total)
    @test calls(code_expr(b), :_array_header!) == 0
    @test calls(code_expr(b), :_LinearColumn) == 2
    @test calls(code_expr(b), :_matrix_reader) == 2
    check(beside_steps, (:q, :z, :A), [(q, z, z[:, 1:1]), (-q, z[1:1, :], z[1:1, 1:1]),
          (q, zeros(0, 4), zeros(0, 1)), (repeat(x, 20), repeat(z, 10, 30), repeat(z[:, 1:1], 10))];
          products = true)

    # A value the caller asks for is still the declared array.
    a, s = prepare_nonallocating(declared_columns, q, z; have = (:q, :z), want = (:a, :s))(q, z)
    @test s isa Vector{Float64} && s ≈ vec(sum(exp.(q[1] .* z); dims = 2)) && a ≈ q[2] .+ s

    c = prepare_nonallocating(converted_column, q, z; have = (:q, :z), want = :total)
    @test c(q, z) === sum(2.0 .* Float32.(vec(q[1] .* z)))
    @test calls(code_expr(c), :_LinearColumn) == 0
end

struct CountedShift end
(::CountedShift)(v) = v + 1.0
const whole_arrays = Ref(0)
Base.Broadcast.broadcasted(f::CountedShift, m::Matrix) =
    (whole_arrays[] += 1; Base.Broadcast.broadcasted(identity, m .+ 1.0))
const shift = CountedShift()

@kernel dispatched(q::Vector{Float64}, z::Matrix{Float64}) = begin
    a = z .+ shift.(reshape(exp.(q), 1, :))
end

@testset "a function with its own broadcast still receives the matrix" begin
    q, z = [0.61, -0.23], ones(3, 2)
    k = prepare_nonallocating(dispatched, q, z; have = (:q, :z), want = :a)
    @test calls(code_expr(k), :_matrix_reader) == 0
    whole_arrays[] = 0
    @test k(q, z) ≈ z .+ transpose(exp.(q)) .+ 1.0
    @test whole_arrays[] == 1
end

const RK = ReactiveKernels
const BC = Base.Broadcast

@kernel returned(q::Vector{Float64}, x::Vector{Vector{Float64}}, ids::Vector{Vector{Int}}) = begin
    cells = plate(x, ids) do row, I
        y = q[1] .+ q[2] .* row
        y[I]
    end
end

@testset "readers preserve ownership, bounds and escaping headers" begin
    q = [0.61, -0.23, 1.2, 2.4]
    x = [[0.1, 0.3], [0.5, 0.6]]
    ids = [[2, 1], [1, 1]]
    rows = prepare_nonallocating(returned, q, x, ids; have = (:q, :x, :ids), want = :cells)
    first_rows = rows(q, x, ids)
    @test !Base.mightalias(first_rows[1], first_rows[2])
    @test first_rows == [q[1] .+ q[2] .* v[I] for (v, I) in zip(x, ids)]
    # An earlier result may be a later input, even in a different cell.
    input = reverse(first_rows)
    saved = deepcopy(input)
    next_rows = rows(q, input, ids)
    @test next_rows == [q[1] .+ q[2] .* v[I] for (v, I) in zip(saved, ids)]
    @test input == saved
    @test_throws BoundsError rows(q, input, [[3], Int[]])

    grid = [1 3; 3 4]
    picks = prepare_nonallocating(slices; have = (:q, :grid, :ids), want = (:a, :b))
    a, b = picks(q, grid, [1, 2])
    @test a == (q .* transpose(q))[grid] && b == (q .* transpose(q))[[1, 2]]
    @test !Base.mightalias(a, b) && !Base.mightalias(a, q) && !Base.mightalias(b, q)
    @test_throws BoundsError picks(q, fill(17, 1, 2), [1])
    @test_throws BoundsError picks(q, grid, [0])

    # The gather reads the destination at shifted positions. Base must
    # snapshot those entries before the first write.
    src = copy(q)
    dst = view(src, 2:4)
    bc = BC.broadcasted(-, RK._IndexGather(src, 1:3), RK._IndexGather(src, 2:4))
    @test !RK._direct_broadcast(dst, BC.instantiate(bc))
    @test MutatingFunctions.apply!!(dst, RK._MaterializeStep(), bc) == q[1:3] - q[2:4]

    # Equal lengths alone do not make an input row a valid destination.
    row = copy(q)
    op = RK._ConcatenateStep(reduce)
    result = MutatingFunctions.apply!!(row, op, vcat, [Float64[], row])
    @test result == q && !Base.mightalias(row, result)
    @test row == q

    escaped = prepare_nonallocating(weights; have = (:q, :w, :n),
                                     want = (:squares, :a, :weighted, :entries))
    squares, m, w, v = escaped(q, q[1:2], 2)
    @test m isa Matrix && v isa Vector
    @test Base.mightalias(squares, m) && Base.mightalias(w, v)
    @test !Base.mightalias(w, m)
    scalar = prepare_nonallocating(weights; have = (:q, :w, :n), want = :total)
    @test_throws DimensionMismatch scalar(q, q, 3)
    @test_throws DimensionMismatch scalar(q, q, 2)
end

@kernel guarded(q::Vector{Float64}, x::Vector{Vector{Float64}}, ids::Vector{Vector{Int}},
                enabled::Bool) = begin
    total = enabled ? selection(q, x, ids) : q[1]
end

@testset "an inactive selection does not read invalid indices" begin
    q = [0.61, -0.23]
    x = [[0.1, 0.3], [0.5]]
    ids = [[2, 1], [1]]
    have = (:q, :x, :ids, :enabled)
    k = prepare_nonallocating(guarded, q, x, ids, true; have, want = :total, audit...)
    ad = prepare_ad(k, backend, q, x, ids, true; active = :q, audit...)
    g = similar(q)
    bad = [[3], [1]]
    @test k(q, x, bad, false) == q[1]
    @test first(ad_value_and_gradient!(ad, g, q, x, bad, false)) == q[1]
    @test g == [1, 0]
    @test_throws BoundsError k(q, x, bad, true)
    @test first(ad_value_and_gradient!(ad, g, q, x, ids, true)) ≈ 6q[1] + 1.8q[2]
    @test g ≈ [6, 1.8]
end

end
