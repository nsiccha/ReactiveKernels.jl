module JAXPaddedVcatTests
using ReactiveKernels, Test
include("jax_python.jl")

# `vcat` of padded vectors in any position (snag jax-source-refus-7517b40c): a
# plate cell's rows are stored at one width, so a row joined before another
# value left its padding between valid entries. The translation refused every
# padded argument but the last.
const Rows = Vector{Vector{Float64}}
@kernel vcat_two_rows(s::Float64, a::Rows, b::Rows) = begin
    lp = plate(a, b, Ref(s)) do x, y, t
        sum(abs2, t .* vcat(x, exp.(t .* y)))
    end
    total = sum(lp)
    return total
end
# Numbers and a fixed vector between the rows, read by position, length and
# reductions over the entries and over a range.
@kernel vcat_mixed_parts(s::Float64, w::Vector{Float64}, a::Rows, b::Rows) = begin
    lp = plate(a, b, Ref(s), Ref(w)) do x, y, t, v
        z = [x; t; v .* t; y .* t; 2.0]
        sum(z .* (1:length(z))) + z[end] * z[1] + z[end - 1] + maximum(z) - prod(z[2:end])
    end
    total = sum(lp)
    return total
end
# The joined vector leaves its plate, weighted as it is joined, and the next
# plate reads positions of each cell's.
@kernel vcat_stored(s::Float64, a::Rows, b::Rows, idx::Vector{Vector{Int}}, w::Rows,
                    at::Vector{Vector{Int}}) = begin
    stacked = plate(a, b, idx, w, Ref(s)) do x, y, i, v, t
        vcat(t .* x, y[i] .* v)
    end
    lp = plate(stacked, at, Ref(s)) do z, i, t
        sum(abs2, z[i] .- t) + length(z)
    end
    total = sum(lp)
    return total
end
# A loop over the joined vector, one row in it twice, integers joined to floats.
@traceable function vcat_decay(z)
    acc = 0.0
    for i in eachindex(z)
        acc = 0.5 * acc + z[i]
    end
    return acc
end
@kernel vcat_loop(s::Float64, k::Vector{Vector{Int}}, b::Rows) = begin
    lp = plate(k, b, Ref(s)) do i, y, t
        z = vcat(i, t .* y, i)
        vcat_decay(z) + sum(z[j] * j for j in 1:length(z))
    end
    total = sum(lp)
    return total
end
# Matrices padded along the axis `vcat` joins.
@kernel vcat_matrix_rows(s::Float64, X::Matrix{Float64}, i::Vector{Vector{Int}},
                         j::Vector{Vector{Int}}) = begin
    lp = plate(i, j, Ref(X), Ref(s)) do p, q, M, t
        z = vcat(M[p, :], t .* M[q, :])
        sum(abs2, z) + size(z, 1) + 10 * size(z, 2)
    end
    total = sum(lp)
    return total
end
# The cells' joined vectors flattened: every row, number and fixed vector
# counts, whatever its position and also from a helper.
@traceable vcat_join(x, v, y, t) = vcat(x, t, v, t .* y)
@kernel vcat_flattened(s::Float64, w::Vector{Float64}, a::Rows, b::Rows) = begin
    z = plate(a, b, Ref(s), Ref(w)) do x, y, t, v
        vcat(vcat_join(x, v, y, t), x)
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
    return total
end
# A fixed vector before a row: its length was left out of the flat length.
@kernel vcat_flattened_seeds(s::Vector{Float64}, b::Rows) = begin
    z = plate(b, Ref(s)) do y, t
        vcat(t, y)
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
    return total
end
# A row a prepared index selects, and a broadcast of two rows.
@kernel vcat_flattened_rows(s::Float64, a::Rows, b::Rows, c::Rows, k::Vector{Int}) = begin
    z = plate(a, b, k, Ref(c), Ref(s)) do x, y, i, ys, t
        vcat(t .* x .* y, ys[i], 1.0)
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
    return total
end
# A cell computes the vector beside its row from one that the cells share, from a number of
# its own too, under a name, or reads it from a shared record. Every cell's has one length.
@kernel vcat_doubled(s::Vector{Float64}, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, Ref(s)) do y, t
        vcat(2 .* t, y)
    end
    flat = reduce(vcat, z)
    total = w[1] * sum(flat .* (1:length(flat)))
end
@kernel vcat_weighted(s::Vector{Float64}, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, w, Ref(s)) do y, v, t
        vcat(v .* t, y)
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
end
@kernel vcat_weighted_last(s::Vector{Float64}, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, w, Ref(s)) do y, v, t
        vcat(y, v .* t, v)
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
end
@kernel vcat_named(s::Vector{Float64}, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, w, Ref(s)) do y, v, t
        doubled = 2 .* t
        u = v .* doubled
        vcat(u, y, u)
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
end
@kernel vcat_fields(s::Vector{Float64}, b::Rows, w::Vector{Float64}) = begin
    shared = (p = s, q = w)
    z = plate(b, Ref(shared)) do y, o
        vcat(o.p, y, o.q)
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
end
@kernel vcat_part(s::Vector{Float64}, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, w, Ref(s)) do y, v, t
        vcat(t[1:1], y, v .* t[1:1])
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
end
@kernel vcat_made(s::Vector{Float64}, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, w, Ref(s)) do y, v, t
        vcat(zeros(2), y, t[1] .* ones(2), fill(v, 3))
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
end
# The logarithm has no value at zero, which a cell's width must not be computed from.
@kernel vcat_logs(s::Vector{Float64}, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, w, Ref(s)) do y, v, t
        vcat(y, log.(v .* v .+ 0.0) .* t)
    end
    flat = reduce(vcat, z)
    total = sum(flat .* (1:length(flat)))
end
# Data only: `prepare_data` joins the rows.
@kernel vcat_prepared(s::Float64, a::Rows, b::Rows) = begin
    z = plate(a, b) do x, y
        vcat(x, y)
    end
    flat = reduce(vcat, z)
    total = s * sum(flat .* (1:length(flat))) + s^2 * sum(length.(z))
    return total
end
# `end` is the row's own last position, in a row shorter than the stored width and
# in a joined one whose last part is empty.
@kernel vcat_row_end(s::Float64, b::Rows) = begin
    lp = plate(b, Ref(s)) do y, t
        t * y[end - 1]
    end
    total = sum(lp)
    return total
end
@kernel vcat_joined_end(s::Float64, b::Rows, c::Float64) = begin
    lp = plate(b, Ref(s), Ref(c)) do y, t, v
        x = vcat(v, t .* y)
        x[end] + 10.0 * t * x[end]
    end
    total = sum(lp)
    return total
end
const Point = @NamedTuple{u::Float64, v::Float64}
@kernel vcat_records(s::Float64, a::Vector{Vector{Point}}, b::Vector{Vector{Point}}) = begin
    lp = plate(a, b, Ref(s)) do x, y, t
        z = vcat(x, y)
        t * z[end].u
    end
    total = sum(lp)
    return total
end

# The value and the gradient in the first argument against native Julia's, in
# each layout of the prepared data; one module serves every dataset.
function check(kernel, have, datasets; data = Base.tail(have), layouts = (:padded, :groups, :chains))
    native = prepare(kernel; have, want = :total)
    sources = Any[jax_source(kernel; have, want = :total, data, plate_layout) for plate_layout in layouts]
    for src in sources, args in datasets
        r = rk_jax_evaluate(src, "kernel", args; prepare = true, grad = true)
        u, rest = first(args), Base.tail(args)
        @test r.value ≈ native(args...) rtol = 1e-12
        @test collect(r.grad) ≈ rk_fd_gradient(v -> native(u isa Number ? only(v) : v, rest...),
                                               u isa Number ? [u] : u) rtol = 1e-6 atol = 1e-8
    end
end

# Cells with rows of every relation in length, and with empty rows on either
# side and on both.
const A, B = [[1.0, 2.0, 3.0], [4.0], [0.5, -1.0]], [[0.5], [0.6, 0.7], [0.2, 0.1, -0.3, 0.4]]
const EMPTY = ([Float64[], [4.0], Float64[]], [[0.5], Float64[], Float64[]])

@testset "jax_source: vcat of padded vectors in any position" begin
    src = jax_source(vcat_two_rows; have = (:s, :a, :b), want = :total)
    @test length(collect(eachmatch(r"def _rk_vcat_padded\(", string(src)))) == 1
    # A row after fixed values is in place already.
    @test !occursin("_rk_vcat_padded", string(jax_source(vcat_flattened_seeds; have = (:s, :b),
                                                         want = :total, data = (:b,))))
    @test_throws "rows of records" jax_source(vcat_records; have = (:s, :a, :b), want = :total)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(vcat_two_rows; have = (:s, :a, :b), want = :total)
        for (a, b) in ((A, B), EMPTY)
            @test rk_jax_evaluate(src, "kernel", (0.7, a, b)).value ≈ native(0.7, a, b) rtol = 1e-12
        end
        check(vcat_two_rows, (:s, :a, :b), ((0.7, A, B), (0.7, EMPTY...)))
        check(vcat_mixed_parts, (:s, :w, :a, :b), ((0.7, [1.5, 2.5], A, B), (0.7, [1.5], EMPTY...)))
        check(vcat_stored, (:s, :a, :b, :idx, :w, :at),
              ((0.7, A, B, [[1, 1], [2], [4, 1, 3]], [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]],
                [[5, 1], [2], [1, 5, 3, 2]]),))
        check(vcat_loop, (:s, :k, :b), ((0.7, [[1, 2], [3], Int[]], B),))
        # A cell's row gather from a matrix has no `:chains` translation.
        check(vcat_matrix_rows, (:s, :X, :i, :j),
              ((0.7, [1.0 2.0; 3.0 4.0; 5.0 6.0], [[1, 3], [2], Int[]], [[2], Int[], [3, 1, 2]]),);
              layouts = (:padded, :groups))
    end
end

@testset "jax_source: the end of a short or joined row" begin
    if !rk_jax_available()
        @test_skip false
    else
        ends = ((vcat_row_end, (:s, :b), (0.7, [[0.5, 1.0, 3.0], [2.0, 7.0]])),
                (vcat_joined_end, (:s, :b, :c), (0.7, [[0.5, 1.0], Float64[]], 0.2)))
        for (kernel, have, args) in ends
            check(kernel, have, (args,))
            r = rk_jax_evaluate(jax_source(kernel; have, want = :total), "kernel", args; grad = true)
            native = prepare(kernel; have, want = :total)
            @test r.value ≈ native(args...) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(v -> native(only(v), Base.tail(args)...), [0.7])) rtol = 1e-6
        end
    end
end

@testset "jax_source: flattened cells of joined rows" begin
    if !rk_jax_available()
        @test_skip false
    else
        check(vcat_flattened, (:s, :w, :a, :b), ((0.7, [1.5, 2.5], A, B), (0.7, [1.5], EMPTY...)))
        check(vcat_flattened_seeds, (:s, :b), (([0.5, 0.25], B),))
        check(vcat_flattened_rows, (:s, :a, :b, :c, :k),
              ((0.7, A, [[2.0], [1.5, 3.0], [4.0, 5.0]], B, [3, 3, 1]),))
        check(vcat_prepared, (:s, :a, :b), ((0.7, A, B), (0.7, EMPTY...)))
    end
end

# Shared vectors shorter than, as long as and longer than the plate.
@testset "jax_source: flattened cells that compute a vector beside their row" begin
    if !rk_jax_available()
        @test_skip false
    else
        kernels = (; vcat_doubled, vcat_weighted, vcat_weighted_last, vcat_named, vcat_fields, vcat_part, vcat_made, vcat_logs)
        cases = [(; name, kernel, layout, args = (s, B[1:n], [1.5, -2.0, 0.75][1:n])) for (name, kernel) in pairs(kernels)
                 for layout in (:padded, :groups, :chains) for s in ([0.5], [0.5, 0.25], [0.5, 0.25, -1.0]) for n in (1, 2, 3)]
        got = rk_jax_evaluate_cases([(; src = jax_source(c.kernel; have = (:s, :b, :w), want = :total, data = (:b, :w),
            plate_layout = c.layout), c.args, grad = true, prepare = true) for c in cases])
        @testset "$(c.name), $(c.layout), $(length(c.args[1])) beside $(length(c.args[2])) cells" for (c, g) in zip(cases, got)
            native = prepare(c.kernel; have = (:s, :b, :w), want = :total)
            @test haskey(g, :value) && isapprox(g.value, native(c.args...); rtol = 1e-12)
            @test haskey(g, :grad) && isapprox(collect(g.grad), rk_fd_gradient(v -> native(v, Base.tail(c.args)...), c.args[1]);
                                               rtol = 1e-6, atol = 1e-8)
        end
    end
end
end
