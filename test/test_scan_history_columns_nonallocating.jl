module ScanHistoryColumnsNonallocatingTests
# A scan whose history has named columns, `history = (a = ..., b = ...)`, keeps
# the named tuple of its column vectors in one lane slot of a non-allocating
# program (`_scan_history_columns`, src/core.jl), and its differentiated program
# reads an owned copy of them. Runs through
# `test/run_nonallocating_integration.jl` (MutatingFunctions).
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

# Two columns, each read by later steps; the result reads both columns' last
# entries.
@kernel two_columns(x) = begin
    n = length(x)
    columns = scan(1:n; init = 0.0, history = (a = 0.0, b = 0.0)) do carry, j, earlier
        a = 0.5 * (j == 1 ? 1.0 : earlier.a[j - 1]) + x[j]
        b = (j == 1 ? 0.0 : earlier.b[j - 1]) + a * a
        (carry + a, (a = a, b = b))
    end
    return n == 0 ? 0.0 : columns.a[n] + columns.b[n]
end

# The columns in one arm of a lazy branch, as the hidden Markov probability laws
# select their forward pass by the number of states. The branch region splices
# the child's scan into the program (`_BranchRegion`), so its columns take a
# lane slot of the enclosing program, whichever arm the call takes.
@kernel columns_or_sum(x, k) = begin
    return k > 2 ? two_columns(x) : sum(x)
end

# A column with leading entries, from an input, beside a plain one.
@kernel leading_columns(x, seed) = begin
    n = length(x)
    columns = scan(1:n; init = 0.0, history = (a = seed, b = 0.0)) do carry, j, earlier
        a = 0.5 * earlier.a[j] + x[j]
        b = (j == 1 ? 0.0 : earlier.b[j - 1]) + a * a
        (carry, (a = a, b = b))
    end
    return n == 0 ? 0.0 : columns.a[n + 1] + columns.b[n]
end

# The same columns in every cell of a plate, each cell returning its history.
@kernel cell_columns(r::Vector{Float64}, X::Matrix{Float64}) = begin
    histories = plate(eachcol(X)) do xs
        h = scan(eachindex(xs); init = 0.0, history = (a = 0.0, b = 0.0)) do carry, j, earlier
            a = carry + r[1] * xs[j]
            (a, (a = a, b = r[2] + a))
        end
        h
    end
    return histories
end

function reference(x)
    a, b = 1.0, 0.0
    for j in eachindex(x)
        a = 0.5 * a + x[j]
        b += a * a
    end
    isempty(x) ? 0.0 : a + b
end
function dreference(f, x; h = 1e-6)
    map(eachindex(x)) do i
        up, down = copy(x), copy(x)
        up[i] += h; down[i] -= h
        (f(up) - f(down)) / 2h
    end
end
function bytes(f, args...)
    for _ in 1:3
        f(args...)
    end
    @allocated f(args...)
end
gradient!(prep, g, args...) = ad_value_and_gradient!(prep, g, args...)

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Prepared with `type_stability = :error`, as the four-PPL harness prepares
# every model: the columns' lane slot is read concretely. Typed only for an
# `Array` value, the slot was a `Ref{Any}` and its read inferred `Any`, so the
# strict preparation of every hidden Markov probability law was refused.
const STRICT = (; type_stability = :error)

@testset "named history columns keep their buffers" begin
    for n in (1, 5, 40)
        x = collect(range(-0.6; step = 0.13, length = n))
        saved = copy(x)
        run = prepare_nonallocating(two_columns, x; STRICT...)
        @test run(x) ≈ reference(x)
        @test bytes(run, x) == 0
        other = reverse(x)
        @test run(other) ≈ reference(other)
        prep = prepare_ad(run, BACKEND, x; active = :x)
        g = zero(x)
        for point in (x, other)
            value, _ = ad_value_and_gradient!(prep, g, point)
            @test value ≈ reference(point)
            @test isapprox(g, dreference(reference, point); rtol = 1e-6, atol = 1e-8)
        end
        # The differentiated program reads its own copy of the columns.
        @test bytes(gradient!, prep, g, x) == 0
        @test x == saved
        # Another length than the exemplar's is refused, not misread.
        @test_throws ArgumentError ad_value_and_gradient!(prep, zeros(n + 1), [x; 0.1])
    end
end

@testset "columns in a branch arm prepare type stable and keep their buffers" begin
    x = collect(range(-0.6; step = 0.13, length = 40))
    other = reverse(x)
    for k in (2, 3)
        value_of(point) = k > 2 ? reference(point) : sum(point)
        run = prepare_nonallocating(columns_or_sum, x, k; STRICT...)
        @test run(x, k) ≈ value_of(x)
        @test run(other, k) ≈ value_of(other)
        @test bytes(run, x, k) == 0
        prep = prepare_ad(run, BACKEND, x, k; active = :x)
        g = zero(x)
        value, _ = ad_value_and_gradient!(prep, g, x, k)
        @test value ≈ value_of(x)
        @test isapprox(g, dreference(value_of, x); rtol = 1e-6, atol = 1e-8)
    end
end

@testset "a column with leading entries keeps its buffer" begin
    seed = [1.0]
    for n in (1, 40)
        x = collect(range(-0.6; step = 0.13, length = n))
        run = prepare_nonallocating(leading_columns, x, seed; STRICT...)
        @test run(x, seed) ≈ reference(x)
        @test bytes(run, x, seed) == 0
        @test run(x, [2.0]) ≈ reference([x[1] + 0.5; x[2:end]])
        prep = prepare_ad(run, BACKEND, x, seed; active = :x)
        g = zero(x)
        value, _ = ad_value_and_gradient!(prep, g, x, seed)
        @test value ≈ reference(x)
        @test isapprox(g, dreference(reference, x); rtol = 1e-6, atol = 1e-8)
    end
end

@testset "a plate's cells keep their own history columns" begin
    r = [0.7, -0.2]
    X = reshape(sin.(1:12), 4, 3)
    run = prepare_nonallocating(prepare(cell_columns; bound = (; X)))
    histories = run(r)
    for (k, xs) in enumerate(eachcol(X))
        a = cumsum(r[1] .* xs)
        @test histories[k].a ≈ a
        @test histories[k].b ≈ r[2] .+ a
    end
    @test histories[1].a !== histories[2].a
    @test histories[1].b !== histories[2].b
end
end
