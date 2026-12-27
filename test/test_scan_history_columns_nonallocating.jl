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

# Columns named like values of the kernel (`total` is also its result), beside an
# array carry that each step builds with a plate. A column's name is a label of
# the step's named tuple, not an assignment of the value it shares a name with.
@kernel labelled_columns(x, w) = begin
    P = length(w)
    start = plate(1:P) do g
        w[g]
    end
    columns = scan(eachindex(x); init = start, history = (total = 0.0, b = 0.0)) do state, j, earlier
        y = x[j] * state[(j - 1) % P + 1] + (j == 1 ? 0.0 : 0.5 * earlier.total[j - 1])
        next = plate(1:P) do g
            0.9 * state[g] + 0.1 * y
        end
        (next, (total = y, b = y * y))
    end
    total = sum(columns.total) + sum(columns.b)
    return total
end

# One history vector, each step summing over all entries before its own.
@kernel renewal(q, w, seed) = begin
    p = scan(eachindex(w); init = 0.0, history = seed) do carry, t, earlier
        (carry, q[1] * sum(earlier[s] * w[t + 1 - s] for s in 1:t))
    end
    return sum(abs2, p)
end

function reference(x)
    a, b = 1.0, 0.0
    for j in eachindex(x)
        a = 0.5 * a + x[j]
        b += a * a
    end
    isempty(x) ? 0.0 : a + b
end
function labelled_reference(x, w)
    state, last, total = copy(w), 0.0, 0.0
    for j in eachindex(x)
        last = x[j] * state[(j - 1) % length(w) + 1] + 0.5 * last
        state = 0.9 .* state .+ 0.1 * last
        total += last + last * last
    end
    total
end
function renewal_reference(q, w)
    p = [1.0]
    for t in eachindex(w)
        push!(p, q[1] * sum(p[s] * w[t + 1 - s] for s in 1:t))
    end
    sum(abs2, p)
end
function dreference(f, x; h = 1e-6)
    map(eachindex(x)) do i
        up, down = copy(x), copy(x)
        up[i] += h; down[i] -= h
        (f(up) - f(down)) / 2h
    end
end
# `F` and `N` make Julia compile this for the call, whose result is then not boxed.
function bytes(f::F, args::Vararg{Any,N}) where {F,N}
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

@testset "columns named like the kernel's values keep an array carry's buffers" begin
    w = [0.3, -0.2, 0.7]
    value_bytes, gradient_bytes = Int[], Int[]
    for n in (0, 1, 5, 40, 80)
        x = collect(range(-0.6; step = 0.03, length = n))
        run = prepare_nonallocating(labelled_columns, x, w; STRICT...)
        @test run(x, w) ≈ labelled_reference(x, w)
        n == 0 && continue
        n >= 40 && push!(value_bytes, bytes(run, x, w))
        other = reverse(x)
        @test run(other, w) ≈ labelled_reference(other, w)
        prep = prepare_ad(run, BACKEND, x, w; active = (:x, :w))
        g = (zero(x), zero(w))
        for point in (x, other)
            value, _ = ad_value_and_gradient!(prep, g, point, w)
            @test value ≈ labelled_reference(point, w)
            @test isapprox(g[1], dreference(p -> labelled_reference(p, w), point);
                           rtol = 1e-6, atol = 1e-8)
            @test isapprox(g[2], dreference(p -> labelled_reference(point, p), w);
                           rtol = 1e-6, atol = 1e-8)
        end
        n >= 40 && push!(gradient_bytes, bytes(gradient!, prep, g, x, w))
    end
    # The carry alternates between two buffers: 40 more steps allocate nothing
    # more, in the value and in the gradient.
    @test value_bytes[1] == value_bytes[2]
    @test gradient_bytes[1] == gradient_bytes[2]
end

# Bound data reaches the differentiated program as one `Const` named tuple beside
# the program's own buffers. On Julia 1.10 an Enzyme `dogfood` with the check
# `const_storage_error` but without `constant_record_neighbours` takes the
# history's buffer for part of that tuple and raises `EnzymeRuntimeActivityError`.
# Registered Enzyme (0.13.233) raises it there with another message, "Constant
# memory is stored (or returned) to a differentiable variable". Its rejection is
# pinned broken; on the dogfood line, a rejection fails.
const REGISTERED_REJECTS = VERSION < v"1.11-" && !isdefined(Enzyme, :require_dogfood_repairs)
function renewal_gradient_or_rejected(run, q)
    try
        prep = prepare_ad(run, BACKEND, q; active = :q)
        ad_value_and_gradient(prep, q)
        prep
    catch err
        REGISTERED_REJECTS && err isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
        nothing
    end
end
@testset "a history scan over bound data has its gradient" begin
    for n in (1, 5, 40)
        w = [0.5 * 0.8^k for k in 1:n]
        run = prepare_nonallocating(renewal; bound = (; w, seed = [1.0]))
        points = ([0.2], [0.9])
        for q in points
            @test run(q) ≈ renewal_reference(q, w)
        end
        @test bytes(run, [0.2]) == 0
        prep = renewal_gradient_or_rejected(run, [0.2])
        @test prep !== nothing broken = REGISTERED_REJECTS
        prep === nothing && continue
        g = zeros(1)
        for q in points
            value, _ = ad_value_and_gradient!(prep, g, q)
            @test value ≈ renewal_reference(q, w)
            @test isapprox(g, dreference(p -> renewal_reference(p, w), q); rtol = 1e-6)
        end
        @test bytes(gradient!, prep, g, [0.2]) == 0
    end
end
end
