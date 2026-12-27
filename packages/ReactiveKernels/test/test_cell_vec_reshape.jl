module CellVecReshapeTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# `vec(reshape(v, n, k))` of a vector `v` is `v`, position by position. A cell
# reading `vec(eta)` at positions reads those positions of `v`, not every entry
# of the rows they lie in: a state per (series, week) read as
# `vec(eta)[index]` costs one state per cell, however many weeks there are
# (snag observed-scan-en-20041955; RKPPL declares a matrix parameter as such a
# reshape of its packed block).
@kernel literal_states(u::AbstractVector{Float64}, s::Float64, index::Vector{Int},
                       pos::Vector{Int}, y::Vector{Float64}) = begin
    flat = view(u, 1:12)
    eta = reshape(flat, 3, 4)
    state = s .* vec(eta)[index]
    mu = state[pos]
    terms = plate(mu, y) do m, yi
        -(m - yi)^2 / 2
    end
    return terms
end

# The same with the block's length and the dimensions as data.
@kernel data_states(u::AbstractVector{Float64}, m::Int, n::Int, k::Int, s::Float64,
                    index::Vector{Int}, pos::Vector{Int}, y::Vector{Float64}) = begin
    flat = view(u, 1:m)
    eta = reshape(flat, n, k)
    state = s .* vec(eta)[index]
    mu = state[pos]
    terms = plate(mu, y) do m, yi
        -(m - yi)^2 / 2
    end
    return terms
end

# Three series of four weeks; the weekly table lists series 1's weeks first.
# Its row (g, w) reads `eta[g, w]`, linear position `g + 3 (w - 1)`; each of
# a series' two hours per week reads its week's row.
const INDEX = [g + 3 * (w - 1) for g in 1:3 for w in 1:4]
const POS = [(g - 1) * 4 + w for g in 1:3 for w in 1:4 for _ in 1:2]
const Y = [0.1 * sin(i) for i in eachindex(POS)]
const U = [0.2 * sin(1.3j) for j in 1:14]

authored(u, s) = s .* vec(reshape(u[1:12], 3, 4))[INDEX][POS]

function literal_query()
    prepare(plate_cell(literal_states, :terms; index = :i, locality = :error);
        have = (:u, :s, :index, :pos, :y, :i), want = :terms_cell,
        bound = (; s = 1.5, index = INDEX, pos = POS, y = Y), exemplars = (U, 1))
end
function data_query(n, k; m = n * k, index = INDEX, pos = POS, y = Y, u = U)
    prepare(plate_cell(data_states, :terms; index = :i, locality = :error);
        have = (:u, :m, :n, :k, :s, :index, :pos, :y, :i), want = :terms_cell,
        bound = (; m, n, k, s = 1.5, index, pos, y), exemplars = (u, 1))
end

@testset "a cell reads vec(reshape(v, n, k)) at the positions of v" begin
    literal, data = literal_query(), data_query(3, 4)
    mu = authored(U, 1.5)
    @testset "values equal the authored program exactly" begin
        for i in eachindex(Y)
            @test literal(U, i) == -(mu[i] - Y[i])^2 / 2
            @test data(U, i) == -(mu[i] - Y[i])^2 / 2
        end
    end
    @testset "a cell reads one state: its own position of v" begin
        for i in eachindex(Y)
            @test partition_footprint(literal, U, i).u == [INDEX[POS[i]]]
            @test partition_footprint(data, U, i).u == [INDEX[POS[i]]]
        end
    end
    @testset "gradient: ordinary Reverse, within the footprint" begin
        ad = prepare_ad(literal, AutoEnzyme(; mode = Enzyme.Reverse), U, 1; active = :u)
        for i in (1, 6, 19)
            v, g = ad_value_and_gradient(ad, U, i)
            @test v == literal(U, i)
            read = partition_footprint(literal, U, i).u
            @test all(j -> j in read || iszero(g[j]), eachindex(g))
            expected = zeros(length(U))
            expected[INDEX[POS[i]]] = -(mu[i] - Y[i]) * 1.5
            @test g ≈ expected rtol = 1e-14
        end
    end
    @testset "a mismatched reshape throws as the authored reshape does" begin
        # 12 coordinates as 5 × 3: the reshape's own DimensionMismatch, which the
        # whole program raises too.
        whole = prepare(data_states; have = (:u, :m, :n, :k, :s, :index, :pos, :y),
            want = :terms, bound = (; m = 12, n = 5, k = 3, s = 1.5, index = [1], pos = [1],
            y = [0.0]), exemplars = (U,))
        @test_throws DimensionMismatch whole(U)
        @test_throws DimensionMismatch begin
            bad = data_query(5, 3; m = 12, index = [1], pos = [1], y = [0.0])
            bad(U, 1)
        end
    end
    @testset "a cell's reads do not grow with the weeks" begin
        for k in (4, 40)
            index = [g + 3 * (w - 1) for g in 1:3 for w in 1:k]
            pos = [(g - 1) * k + w for g in 1:3 for w in 1:k]
            u = [0.2 * sin(1.3j) for j in 1:(3k)]
            query = data_query(3, k; index, pos, y = zeros(length(pos)), u)
            @test partition_footprint(query, u, length(pos)).u == [3k]
            @test query(u, length(pos)) == -(1.5 * u[3k])^2 / 2
        end
    end
end

end
