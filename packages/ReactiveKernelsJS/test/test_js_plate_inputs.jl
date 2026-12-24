module TestJSPlateInputs

using ReactiveKernels
import ReactiveKernelsJS
using Test

const RK = ReactiveKernels

# A summed plate over a gather: binding the indices gives the gather their
# runs (`_readonly_gather_runs`), which only a native sum reads.
@kernel gather_sum(values::Vector{Float64}, groups::Vector{Int}) = begin
    xs = RK._readonly_gather(values, groups)
    p = plate(xs) do x
        c::Float64 = log(x)
        c
    end
    total::Float64 = sum(p)
end
# With a live value per row, rows sharing an index stay separate cells.
@kernel gather_rows_sum(values::Vector{Float64}, groups::Vector{Int}, y::Vector{Float64}) = begin
    xs = RK._readonly_gather(values, groups)
    p = plate(xs, y) do x, yi
        c::Float64 = (yi - x)^2
        c
    end
    total::Float64 = sum(p)
end
@kernel gather_column_sum(m::Matrix{Float64}, groups::Vector{Int}, y::Vector{Float64}) = begin
    xs = RK._readonly_gather(view(m, :, 2), groups)
    p = plate(xs, y) do x, yi
        c::Float64 = (yi - x)^2
        c
    end
    total::Float64 = sum(p)
end

# A plate over one column or one row of a matrix.
@kernel column_plate(m::Matrix{Float64}, j::Int) = begin
    xs = view(m, :, j)
    p = plate(xs) do x
        c::Float64 = 2x
        c
    end
    total::Float64 = sum(p)
end
@kernel row_plate(m::Matrix{Float64}, i::Int) = begin
    xs = view(m, i, :)
    p = plate(xs) do x
        c::Float64 = 2x
        c
    end
end
@kernel integer_column(m::Matrix{Int}, q::Matrix{Bool}) = begin
    a = view(m, :, 1)
    b = view(q, :, 2)
    p = plate(a, b) do x, y
        c::Int = y ? x : -x
        c
    end
end
# Two slices, a vector and a scalar: each axis of length one is repeated.
@kernel mixed_plate(m::Matrix{Float64}, x::Vector{Float64}, s::Float64) = begin
    column = view(m, :, 1)
    row = view(m, 1, :)
    p = plate(column, row, x, s) do c, r, xi, si
        v::Float64 = c + 10r + 100xi + si
        v
    end
end
# An invariant of the plate is computed once, before its loop.
@kernel shared_plate(m::Matrix{Float64}, s::Float64) = begin
    xs = view(m, :, 1)
    p = plate(xs, s) do x, si
        c::Float64 = x * exp(si) + log(si)
        c
    end
end
# The view reads its matrix, so a condition on bound data splits this plate too.
@kernel split_slices(m::Matrix{Float64}, y::Vector{Float64}) = begin
    column = view(m, :, 2)
    pointwise = plate(column, y) do x, yi
        cell::Float64 = yi > 0 ? log(x * yi) : x - 1.0
        cell
    end
    total::Float64 = sum(pointwise)
end
@kernel split_row(m::Matrix{Float64}, y::Vector{Float64}) = begin
    row = view(m, 2, :)
    pointwise = plate(row, y) do x, yi
        cell::Float64 = yi > 0 ? log(x * yi) : x - 1.0
        cell
    end
end

const NODE = ReactiveKernelsJS.default_node() !== nothing

agree(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-14)
agree(a::AbstractVector, b::AbstractVector) = length(a) == length(b) && all(map(agree, a, b))

# The module agrees with native Julia on every case: its value, or its error.
function check(native, source, cases)
    NODE || return (@test_skip "no node on the PATH")
    for vectors in (:array, :float64array)
        for (args, outcome) in zip(cases, RK.js_run(source, :f, cases; vectors))
            expected = try
                native(args...)
            catch err
                err
            end
            @test !outcome.inputs_mutated
            if expected isa Exception
                @test outcome.error == string(nameof(typeof(expected)))
            else
                @test outcome.error === nothing
                @test agree(outcome.value, expected)
            end
        end
    end
end

body(source) = replace(source, r"(?m)^const _rk_bound_.*\n\n?" => "")
bound_constants(k) = [r.op.value for r in k.plan.recipes if r isa RK.Recipe && r.op isa RK._BoundConstant]
is_split(k) = any(op -> op isa RK._LaneGather, k.callables)

@testset "JavaScript plates over gathers and matrix slices" begin
    bindings = ([3, 1, 2], repeat(1:3; inner = 40), [2], [1, 1, 1, 1], Int[], [4, 1])

    @testset "a summed gather with $(length(groups)) bound indices" for groups in bindings
        for want in (:total, :p)
            native = prepare(gather_sum; want, bound = (; groups))
            check(native, RK.js_source(native; name = :f),
                  [([1.0, 2.0, 3.0],), ([0.5, 0.25, 4.0, 8.0],), ([1.0, -2.0, 3.0],), (Float64[],)])
        end
        n = length(groups)
        native = prepare(gather_rows_sum; want = :total, bound = (; groups))
        check(native, RK.js_source(native; name = :f),
              [(collect(1.0:4.0), collect(1.0:n)), (ones(4), [0.5]), (ones(4), ones(n + 2))])
        native = prepare(gather_column_sum; want = :total, bound = (; groups))
        check(native, RK.js_source(native; name = :f),
              [(reshape(collect(1.0:8.0), 4, 2), collect(1.0:n)), (ones(4, 2), [0.5]),
               (ones(4, 1), collect(1.0:n)), (ones(4, 2), ones(n + 2))])
    end

    @testset "the gather carries its runs, and the indices stay data" begin
        # A binding decides between two programs: a plate over the rows, or one
        # over distinct cells with their counts where rows repeat. Neither
        # depends on the number of rows, and neither holds the runs.
        runs(k) = any(r -> r isa RK.Recipe && r.op === RK._readonly_gather_runs, k.plan.recipes)
        prepared(spec, bindings) = [prepare(spec; want = :total, bound = (; groups)) for groups in bindings]
        distinct = prepared(gather_sum, ([3, 1, 2], collect(1:300), Int[]))
        repeated = prepared(gather_sum, (repeat(1:3; inner = 40), repeat(1:5; inner = 100)))
        rows = prepared(gather_rows_sum, (repeat(1:3; inner = 40), repeat(1:3; outer = 40), [3, 1, 2], Int[]))
        @test all(runs, distinct) && all(runs, rows)
        # The sorted rows have runs: their metadata is not the empty default.
        @test any(op -> op isa RK._IndexRunData && op[4], bound_constants(first(rows)))
        for kernels in (distinct, repeated, rows)
            sources = RK.js_source.(kernels)
            @test all(==(body(first(sources))), body.(sources))
            @test count("for (let i", first(sources)[findfirst("export function", first(sources))[1]:end]) == 1
            @test !any(contains("index_runs"), sources)
        end
    end

    @testset "a plate over a column or a row" begin
        m = reshape(collect(1.0:6.0), 3, 2)
        for want in (:p, :total)
            native = prepare(column_plate; want)
            check(native, RK.js_source(native; name = :f),
                  [(m, 1), (m, 2), (m, 0), (m, 3), (zeros(0, 2), 2), (zeros(0, 2), 3), (zeros(3, 0), 1)])
        end
        native = prepare(row_plate; want = :p)
        check(native, RK.js_source(native; name = :f),
              [(m, 1), (m, 3), (m, 0), (m, 4), (zeros(3, 0), 2), (zeros(0, 2), 1)])
        native = prepare(integer_column; want = :p)
        check(native, RK.js_source(native; name = :f),
              [([1 2; 3 4], [true false; false true]), (zeros(Int, 0, 1), zeros(Bool, 0, 2))])
        native = prepare(shared_plate; want = :p)
        check(native, RK.js_source(native; name = :f), [(m, 2.0), (m, -1.0), (zeros(0, 1), -1.0)])
    end

    @testset "slices broadcast against the plate's other inputs" begin
        native = prepare(mixed_plate; want = :p)
        check(native, RK.js_source(native; name = :f),
              [([1.0 2.0; 3.0 4.0], [5.0, 6.0], 0.5), (reshape([1.0, 2.0, 3.0], 3, 1), [5.0], 0.5),
               ([1.0 2.0 3.0], [5.0, 6.0, 7.0], 0.5), ([1.0 2.0 3.0], [5.0], 0.5), (ones(1, 1), Float64[], 0.5),
               (ones(2, 3), [1.0], 0.5), (ones(2, 2), ones(3), 0.5)])
    end

    @testset "a slice's plate split by bound data: $y, branch_arms = $arms" for
            arms in (:taken, :all),
            y in ([1.0, -2.0, 3.0], [1.0, 2.0], [-1.0, -2.0], [1.0, -2.0], [2.0], Float64[])
        n = length(y)
        columns = [(reshape(collect(1.0:2n), n, 2),), ([7.0 4.0],), (fill(-1.0, n, 2),), (ones(n + 2, 2),),
                   (ones(n, 1),)]
        for want in (:total, :pointwise)
            native = prepare(split_slices; want, bound = (; y), branch_arms = arms)
            y == [1.0, -2.0] && @test is_split(native)
            check(native, RK.js_source(native; name = :f), columns)
        end
        native = prepare(split_row; want = :pointwise, bound = (; y), branch_arms = arms)
        check(native, RK.js_source(native; name = :f),
              [(reshape(collect(1.0:2n), 2, n),), (reshape([7.0, 4.0], 2, 1),), (ones(2, n + 2),), (ones(1, n),)])
    end
end

end # module
