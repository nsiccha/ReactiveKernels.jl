module GatheredViewTests

using ReactiveKernels, Enzyme, Test

const gathered = ReactiveKernels._lane_gathered

borrowed_total(x, selector, rows) = sum(abs2, gathered(view(x, selector), rows))
literal_total(x, selector, rows) = sum(abs2, view(x, selector)[rows])
function borrowed_bytes(x, selector, rows)
    borrowed_total(x, selector, rows)
    @allocated borrowed_total(x, selector, rows)
end

@testset "gathered views preserve indexing and ordinary reverse" begin
    x = collect(0.1:0.1:1.0)
    original = copy(x)
    for selector in (2:8, 2:2:8, [8, 2, 8, 4], 2:1)
        v = view(x, selector)
        choices = isempty(v) ? (Int[],) :
            ([lastindex(v), 1, lastindex(v)], Int[], collect(eachindex(v)))
        for rows in choices
            actual = gathered(v, rows)
            expected = v[rows]
            @test actual == expected
            @test axes(actual) == axes(expected)
            @test eltype(actual) === eltype(expected)
            @test borrowed_total(x, selector, rows) ≈ literal_total(x, selector, rows)
            gradient, reference = zero(x), zero(x)
            Enzyme.autodiff(Enzyme.Reverse, borrowed_total, Enzyme.Active,
                Enzyme.Duplicated(x, gradient), Enzyme.Const(selector), Enzyme.Const(rows))
            Enzyme.autodiff(Enzyme.Reverse, literal_total, Enzyme.Active,
                Enzyme.Duplicated(x, reference), Enzyme.Const(selector), Enzyme.Const(rows))
            @test gradient ≈ reference
            @test x == original
        end
        @test_throws BoundsError gathered(v, [length(v) + 1])
        @test_throws BoundsError gathered(v, [0])
    end

    # The gather's result keeps Julia's axes for ranges, masks, columns and
    # linear indexing. A scalar still returns the scalar element.
    matrix = reshape(collect(1.0:30.0), 5, 6)
    v = view(matrix, 2:4, 2:5)
    for indices in (([3, 1, 3], :), (:, [4, 2]), (2:3, 1:2),
                    ([true, false, true], 2), (Int[], :), ([12, 1, 12],),
                    (:,), (:, :, 1), (2, 3))
        @test gathered(v, indices...) == v[indices...]
        @test axes(gathered(v, indices...)) == axes(v[indices...])
    end
    @test_throws BoundsError gathered(v, [4], :)
    @test_throws BoundsError gathered(v, :, [5])

    # Broadcast must protect a gathered read when its output reuses the
    # parent storage, including when integer indices alias that storage.
    for storage in ([1.0, 2.0, 3.0, 4.0], [4, 3, 2, 1])
        source = view(storage, :)
        rows = eltype(storage) === Int ? storage : [4, 3, 2, 1]
        expected = source[rows] .+ 1
        operand = gathered(source, rows)
        slot = Base.RefValue{Any}(storage)
        actual = ReactiveKernels._lane_broadcast(slot,
            ReactiveKernels._native_broadcasted(+, operand, 1))
        @test actual == expected
        @test actual === storage
    end
end

# RKPPL's matrix latent is a reshape of a view of the packed vector,
# `z = reshape(view(u, r), n, k)`. A slice a dotted call reads, `a .* z[:, 1]`,
# is read in place as an `Array`'s is, at every row count (snag
# fixed-matrix-col-e6c5dca3: it was copied, 80 bytes at 3 rows and 576 at 64).
fill_column!(out, z, a, j) = (out .= a .* gathered(z, :, j); out)
function column_bytes(out, z, a, j)
    fill_column!(out, z, a, j)
    @allocated fill_column!(out, z, a, j)
end
reshaped_total(u, n, j) =
    sum(abs2, gathered(reshape(view(u, 4:(3 + 2n)), n, 2), :, j))
copied_total(u, n, j) = sum(abs2, reshape(view(u, 4:(3 + 2n)), n, 2)[:, j])

@testset "a slice of a reshaped dense view is read in place" begin
    for n in (0, 3, 64)
        u = collect(range(-1.0, 1.0; length = 3 + 2n))
        original = copy(u)
        z = reshape(view(u, 4:(3 + 2n)), n, 2)
        @test z isa Base.ReshapedArray
        for indices in ((:, 1), (:, 2), (:, :), (:,), (1:n, 2),
                        (collect(n:-1:1), 1), (fill(true, n), 2), (Int[], 1),
                        (Int[], :))
            actual = gathered(z, indices...)
            expected = z[indices...]
            @test actual == expected
            @test axes(actual) == axes(expected)
            @test eltype(actual) === eltype(expected)
        end
        n > 0 && @test gathered(z, n, 2) === z[n, 2]
        @test_throws BoundsError gathered(z, :, 3)
        @test_throws BoundsError gathered(z, [n + 1], 1)
        @test column_bytes(zeros(n), z, 0.5, 1) == 0
        @test fill_column!(zeros(n), z, 0.5, 2) == 0.5 .* z[:, 2]
        for j in (1, 2)
            gradient, reference = zero(u), zero(u)
            Enzyme.autodiff(Enzyme.Reverse, reshaped_total, Enzyme.Active,
                Enzyme.Duplicated(u, gradient), Enzyme.Const(n), Enzyme.Const(j))
            Enzyme.autodiff(Enzyme.Reverse, copied_total, Enzyme.Active,
                Enzyme.Duplicated(u, reference), Enzyme.Const(n), Enzyme.Const(j))
            @test gradient == reference
        end
        @test u == original
    end

    # A broadcast that fills the reshaped storage itself reads the gathered
    # values from before its writes.
    storage = [1.0, 2.0, 3.0]
    z = reshape(view(storage, 1:3), 3, 1)
    expected = storage[[3, 2, 1]] .+ 1
    slot = Base.RefValue{Any}(storage)
    actual = ReactiveKernels._lane_broadcast(slot,
        ReactiveKernels._native_broadcasted(+, gathered(z, [3, 2, 1], 1), 1))
    @test actual == expected
    @test actual === storage
end

@testset "nested gathered reads do not copy indices as rows grow" begin
    x = collect(0.1:0.1:1.0)
    short, long = [3, 1, 3, 2], repeat([3, 1, 3, 2], 1000)
    for selector in (2:8, 2:2:8, [8, 2, 8, 4])
        small = borrowed_bytes(x, selector, short)
        large = borrowed_bytes(x, selector, long)
        @test large <= small + 256
        @test borrowed_total(x, selector, long) ≈ literal_total(x, selector, long)
    end
end

end
