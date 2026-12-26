module JAXSharedLengthTests
# A plate inside a cell whose own cells return rows as long as a row of the outer cell
# (`k .* t`, a scan over `t`). Every row has that one length, but the rows are read back
# by index, joined or passed to another plate, which takes one length per row. The plate
# passed the one length on, so such a read failed while JAX traced it (`IndexError:
# tuple index out of range`; snag emitted-a-kernel-1590c9a5).

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const Rows = Vector{V}
const Indices = Vector{Vector{Int}}
const CASES = NamedTuple[]

@kernel scan_rows(ks::V, ts::Rows, slots::Indices, outputs::Indices) = begin
    totals = plate(ts, slots, outputs) do t, slot, output
        walk = scan(t; init = 0.0) do a, x
            (a + x, a + x)
        end
        sites = plate(ks) do k
            amounts = scan(t; init = 0.0) do a, x
                (k * a + x, k * a + x)
            end
            amounts
        end
        reads = plate(slot, output) do j, q
            q == 1 ? walk[j] : sites[q - 1][j]
        end
        sum(reads)
    end
    total = sum(totals)
end
@kernel whole_rows(ks::V, ts::Rows) = begin
    totals = plate(ts) do t
        sites = plate(ks) do k
            k .* t
        end
        sums = plate(sites) do s
            sum(s)
        end
        sum(sites[1]) * sum(sums)
    end
    total = sum(totals)
end
@kernel joined_rows(ks::V, ts::Rows) = begin
    totals = plate(ts) do t
        sites = plate(ks) do k
            k .* t
        end
        sum(abs2, reduce(vcat, sites))
    end
    total = sum(totals)
end
@kernel record_rows(ks::V, ts::Rows, slots::Indices, outputs::Indices) = begin
    totals = plate(ts, slots, outputs) do t, slot, output
        sites = plate(ks) do k
            (k .* t, k, t .+ k)
        end
        reads = plate(slot, output) do j, q
            sites[q][1][j] * sites[q][2] + sites[q][3][j]
        end
        sum(reads)
    end
    total = sum(totals)
end
# `fixed` has the length of `b` in every cell and records none, beside a row that has one.
@kernel mixed_rows(ks::V, ts::Rows, b::V) = begin
    totals = plate(ts) do t
        sites = plate(ks) do k
            (; row = k .* t, fixed = k .* b)
        end
        reads = plate(sites) do s
            sum(s.row) * s.fixed[4] + sum(abs2, s.fixed)
        end
        sum(sites[1].row) * sum(reads)
    end
    total = sum(totals)
end
@kernel shared_row(ks::V, ts::Rows, slot::Vector{Int}) = begin
    sites = plate(ks) do k
        k .* ts[1]
    end
    reads = plate(slot) do j
        sites[1][j]
    end
    total = sum(reads)
end

let ks = [0.5, -2.0], ts = [[1.0, 2.0, 3.0], [4.0, 5.0]], slots = [[1, 3, 1, 3], [2, 2]]
    three = (; have = (:ks, :ts, :slots, :outputs), data = (:ts, :slots, :outputs), want = :total)
    one = (; have = (:ks, :ts), data = (:ts,), want = :total)
    add(name, kernel, args, given; grad = true) = push!(CASES, (; name, kernel, args, given..., grad))
    add("the rows of scans", scan_rows, (ks, ts, slots, [[1, 1, 2, 3], [1, 3]]), three)
    add("one row", scan_rows, ([0.5], ts, slots, [[1, 1, 2, 2], [1, 2]]), three)
    add("outer rows of one length", scan_rows,
        (ks, [[1.0, 2.0], [4.0, 5.0]], [[1, 2], [2, 2]], [[2, 3], [1, 3]]), three)
    # The padded storage holds a third entry of the second outer row.
    add("an entry past the row", scan_rows, (ks, ts, [[1, 3, 1, 3], [2, 3]], [[1, 1, 2, 3], [1, 3]]),
        three; grad = false)
    add("whole rows", whole_rows, (ks, ts), one)
    add("joined rows", joined_rows, (ks, ts), one)
    add("records of rows", record_rows, (ks, ts, slots, [[1, 2, 2, 1], [1, 2]]), three)
    add("a row that no plate maps", shared_row, (ks, ts, [1, 3]),
        (; have = (:ks, :ts, :slot), data = (:ts, :slot), want = :total))
end

@testset "rows that share the length of the cell around them" begin
    rk_jax_test_cases(CASES)
end
# A record with a field that has no lengths is not read by position yet. `jax_source`
# says so; it does not write a module that fails when it is called. A version that
# supports the read moves this program to `CASES`.
@testset "a record of a row and a fixed-length vector, read by position" begin
    @test_throws JAXEmissionError jax_source(mixed_rows; have = (:ks, :ts, :b), data = (:ts, :b), want = :total)
end

end
