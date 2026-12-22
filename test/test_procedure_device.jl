module ProcedureDeviceTests

# The device form of a method on the CPU: every shared case gives the results
# and failure numbers of `interpret`, and allocates nothing.

using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Test

const D = ProceduresDevice
include("procedure_cases.jl")

# The case functions, with the one that makes an array of a given size taking
# its storage from its argument.
const DEVICE_FUNCTIONS = merge(CASE_FUNCTIONS, (; zero_columns = (col, n) -> fill!(similar(col, length(col), n), 0.0)))

stacked(x::AbstractArray, slots, slot) = (out = fill(eltype(x)(7), size(x)..., slots); selectdim(out, ndims(x) + 1, slot) .= x; out)
stacked(x, slots, slot) = x
destination(x::AbstractArray, slots) = zeros(eltype(x), size(x)..., slots)
destination(x::Number, slots) = zeros(typeof(x), slots)
destination(::Reserved, slots) = zeros(0, slots)
part(x::AbstractArray, slot) = Array(selectdim(x, ndims(x), slot))
part(x::AbstractVector, slot) = x[slot]

@noinline counted(f::F, callees, buffers, shadows, slot, slots, results, inputs) where {F} =
    @allocated run_slot!(f, callees, buffers, shadows, slot, slots, results, inputs)

# One run in slot 2 of 3: the number, the results and what was allocated.
function device_run(p, arguments, expected; entries = 400)
    f, slots, slot = D.compiled(device_function(p)), 3, 2
    fs = device_callees(p; externals = DEVICE_FUNCTIONS)
    buffers = (zeros(entries * slots), zeros(Int, 40 * slots), zeros(Bool, 40 * slots))
    shadows = (Float64[], Int[], Bool[])
    results = map(x -> destination(x, slots), results_of(expected))
    inputs = map(x -> stacked(x, slots, slot), arguments)
    number = run_slot!(f, fs, buffers, shadows, slot, slots, results, inputs)
    bytes = counted(f, fs, buffers, shadows, slot, slots, results, inputs)
    (; number, results = map(x -> part(x, slot), results), bytes)
end

@testset "the shared cases on the device form" begin
    for case in PROCEDURE_CASES, p in (case.procedure, update_in_place(case.procedure))
        for arguments in case.arguments
            expected = interpret(p, arguments...; externals = CASE_FUNCTIONS)
            run = device_run(p, arguments, expected)
            @test run.number == 0
            @test all(((r, e),) -> e isa Reserved || r ≈ e, zip(run.results, results_of(expected)))
            @test run.bytes == 0
        end
        expected = interpret(p, first(case.arguments)...; externals = CASE_FUNCTIONS)
        for (arguments, site) in case.failures
            @test error_sites(p)[device_run(p, arguments, expected).number] == site
        end
    end
end

# One callee as a method of its own, against the same function on ordinary arrays.
@noinline bytes_of(f::F, x, y) where {F} = @allocated f(x, y)
@testset "expressions over arrays" begin
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(200), zeros(Int, 20), zeros(Bool, 20)), D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    into(x) = D.store_all!(D.allocate(arena, eltype(x), size(x)), x)
    a, b = [0.5, -1.0, 2.0], [1.5, 0.25, 3.0]
    x, y = into(a), into(b)
    for f in ((x, y) -> sum(-0.5 .* x .^ 2), (x, y) -> sum(exp.(-(x .- y) .^ 2 ./ 2) .+ abs.(x) .^ 3 .* y),
            (x, y) -> (x .- y) .^ 2 ./ (1.0 .+ exp.(-x)), (x, y) -> sum(ifelse.(x .> 0.0, x .* y, 0.0)),
            (x, y) -> -x + 2 * y - x / 4 - y * 0.5, (x, y) -> (sum(-0.5 .* x .^ 2), -y)[1],
            # Far deeper than one line of a model.
            (x, y) -> sum(((((((((x .^ 2 .+ y) .^ 2 .- x) .* y .+ 1) .^ 2 .+ x) ./ (1 .+ y .^ 2) .- 2) .^ 2 .+ y) .* x .- y) .^ 2 .+ 1) .^ 2),
            (x, y) -> prod(x) * prod(abs, y) - minimum(x) + maximum(abs2, y),
            (x, y) -> maximum(x .* y .- 1) + minimum(abs2, x), (x, y) -> x .* (2, 3, 4) .+ y)
        @test f(x, y) ≈ f(a, b)
        bytes_of(f, x, y)
        @test bytes_of(f, x, y) == 0
    end
    @test status(arena) == 0 && numbers[1] == 0
end

@testset "arrays all slots share" begin
    V = Vector{Float64}
    # `x` is only read; `y` is read and then assigned, so each slot needs its own.
    p = Procedure(:shared; inputs = [:x => V, :y => V, :a => Float64, :n => Int], outputs = (:y, :s, :x),
        body = [Repeat(:n, [Call(:y, FunctionCallee(:step, (y, x, a) -> y .+ a .* x), (:y, :x, :a))]),
            Call(:s, FunctionCallee(:total, (x, y) -> sum(2 .* x) + x[2] * y[1]), (:x, :y))])
    x, y, a = [1.0, -2.0, 0.5], [0.0, 1.0, 2.0], [0.5, 2.0]
    results = (zeros(3, 2), zeros(2), zeros(3, 2))
    m = prepare_device(p, 2; storage = storage_needed(p, x, y, 0.5, 3))
    @test launch!(m, fill(-1, 2), results, (Shared(x), Shared(y), a, 3)) == [0, 0]
    for s in 1:2
        e = interpret(p, x, y, a[s], 3)
        @test results[1][:, s] ≈ e.y && results[2][s] ≈ e.s && results[3][:, s] == x
    end
    @test x == [1.0, -2.0, 0.5] && y == [0.0, 1.0, 2.0]
end

@testset "giving storage back" begin
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(60), zeros(Int, 20), zeros(Bool, 4)), D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    into(x) = D.store_all!(D.allocate(arena, eltype(x), size(x)), x)
    old = into([9.0, 8.0])
    top = D.mark(arena)
    into([0.0, 0.0]); a = into([1.0, 2.0, 3.0]); into([0.0]); k = into([4, 5]); b = into([6.0 7.0; 8.0 9.0]); e = into(Float64[])
    # Out of order, one array under two names, one from before the mark, one empty, and inside a named tuple.
    kept = D.compact(arena, top, (b, (first = a, n = 3, again = a), old, k, e, 1.5))
    @test kept[1] == [6.0 7.0; 8.0 9.0] && kept[2].first == [1.0, 2.0, 3.0] && kept[2].n == 3
    @test kept[3] == [9.0, 8.0] && kept[4] == [4, 5] && isempty(kept[5]) && kept[6] == 1.5
    @test kept[2].first.before == kept[2].again.before == 2 && kept[1].before == 5 && kept[3].before == 0
    @test D.mark(arena) == (9, 2, 0)
    # A second time nothing moves.
    @test D.compact(arena, top, kept) === kept
    @test status(arena) == 0 && numbers[1] == 0
end

@testset "storage" begin
    leapfrog = PROCEDURE_CASES[findfirst(c -> c.procedure.name === :leapfrog, PROCEDURE_CASES)].procedure
    arguments(steps) = ([0.3, -1.2, 0.7], [1.0, 0.5, -0.25], 0.1, steps)
    needed(steps) = storage_needed(leapfrog, arguments(steps)...; externals = DEVICE_FUNCTIONS)
    # A loop's storage does not grow with its passes. The first pass needs less:
    # it still reads the values from before the loop.
    @test last(first(needed(1))) < last(first(needed(2)))
    @test needed(2) == needed(7) == needed(50)
    entries = last(only(filter(n -> first(n) === Float64, needed(7))))
    run(entries) = device_run(leapfrog, arguments(7), interpret(leapfrog, arguments(7)...; externals = CASE_FUNCTIONS); entries)
    @test run(entries).number == 0
    # With one entry less a call finds no storage, and its number says which.
    @test run(entries - 1).number > 0
    # More than the first guess of the measurement.
    long = (ones(3000), ones(3000), 0.1, 2)
    @test storage_needed(leapfrog, long...; externals = DEVICE_FUNCTIONS)[1][2] > 9000
end

@testset "many slots at once" begin
    leapfrog = PROCEDURE_CASES[findfirst(c -> c.procedure.name === :leapfrog, PROCEDURE_CASES)].procedure
    slots = 5
    q, p, steps = [sin(i * s) for i in 1:3, s in 1:slots], [cos(i + s) for i in 1:3, s in 1:slots], [3, 0, -1, 7, 1]
    m = prepare_device(leapfrog, slots; externals = DEVICE_FUNCTIONS,
        storage = storage_needed(leapfrog, q[:, 1], p[:, 1], 0.1, 7; externals = DEVICE_FUNCTIONS))
    results = (fill(NaN, 3, slots), fill(NaN, 3, slots), fill(NaN, slots))
    numbers = launch!(m, fill(-99, slots), results, (q, p, 0.1, steps))
    for s in 1:slots
        steps[s] < 0 && continue
        e = interpret(leapfrog, q[:, s], p[:, s], 0.1, steps[s]; externals = CASE_FUNCTIONS)
        @test numbers[s] == 0 && results[1][:, s] ≈ e.q && results[2][:, s] ≈ e.p && results[3][s] ≈ e.value
    end
    # The slot with a negative count fails alone and writes nothing.
    @test error_sites(leapfrog)[numbers[3]] == Procedures.REPEAT_COUNT
    @test all(isnan, results[1][:, 3]) && isnan(results[3][3])
end

@testset "calls between the kernels" begin
    slope = External(:slope; inputs = (Vector{Float64},), outputs = (Float64, Vector{Float64}))
    step(x, g, rate) = x .+ rate .* g
    p = Procedure(:descent; inputs = [:x => Vector{Float64}, :rate => Float64, :steps => Int, :ok => Bool], outputs = (:x, :value, :far),
        types = (; far = Bool),
        body = [Call((:value, :g), slope, :x), Literal(:far, false),
            Repeat(:steps, [Call(:x, FunctionCallee(:step, step), (:x, :g, :rate)), Check(:ok, ErrorSite(:argument, "not allowed")),
                Call((:value, :g), slope, :x), Call(:far, FunctionCallee(:beyond, v -> v > 1.0), :value)])])
    downhill(x) = (sum(abs2, x) / 2, -x)
    slots = 5
    x = [0.3 * sin(i * s) for i in 1:3, s in 1:slots]
    x[:, 4] .*= 9
    steps, allowed = [4, 1, 0, 7, 3], [true, true, true, true, false]
    cut = cut_at(p, :slope)
    asked = Int[]
    function supply!((values, gradients), (positions,), waiting)
        push!(asked, count(waiting))
        values .= vec(sum(abs2, positions; dims = 1)) ./ 2
        gradients .= .-positions
    end
    for c in (cut, Cut(update_in_place(cut.procedure), cut.callee, cut.phase, cut.request, cut.supplied, cut.carried, cut.inputs, cut.results, cut.result_names, cut.sites, cut.finished))
        empty!(asked)
        m = prepare_device(c, slots, downhill, x[:, 1], 0.5, 3, true)
        numbers, results, before = fill(-9, slots), (zero(x), zeros(slots), fill(false, slots)), copy(x)
        launch!(m, supply!, numbers, results, (x, 0.5, steps, allowed))
        @test x == before
        @test numbers[1:4] == zeros(4) && error_sites(c.procedure)[numbers[5]].message == "not allowed"
        for s in 1:4
            e = interpret(p, x[:, s], 0.5, steps[s], true; externals = (; slope = downhill))
            @test results[1][:, s] ≈ e.x && results[2][s] ≈ e.value && results[3][s] == e.far
        end
        # As many calls as the slot with the most needs, and fewer slots at each.
        @test issorted(asked; rev = true) && asked[1] == slots && length(asked) == 8
        # Used again, it starts afresh.
        again = map(zero, results)
        @test launch!(m, supply!, numbers, again, (x, 0.5, steps, allowed))[1:4] == zeros(4) && all(s -> again[1][:, s] == results[1][:, s], 1:4)
    end
end


# The leaves of one subtree of a NUTS trajectory: a loop that is left early, with
# an inner loop over the subtrees a leaf closes, whose left ends are stored in
# the columns of two matrices. Leaf `n`, counted from zero, is stored in column
# `count_ones(n >> 1) + 1` when even and closes `trailing_ones(n)` subtrees when odd.
module Subtree
using ReactiveKernels.Procedures
const V = Vector{Float64}
moved(x, v, h) = x .+ h .* v
halved(h) = h / 2
added(a, b) = a .+ b
columns(x, n) = fill!(similar(x, length(x), n), 0.0)
places(n) = (m = n - 1; even = m & 1 == 0; (even, count_ones(m >> 1) + 1, even ? 0 : trailing_ones(m)))
above(place, k) = place - k + 1
function turned(left, before, p, total)
    middle = total .- before .+ left .- (left .+ p) ./ 2
    (sum(left .* middle) <= 0) | (sum(p .* middle) <= 0)
end
f(g; outputs = 1) = FunctionCallee(nameof(g), g; outputs)
step(k) = [Call(:p, f(moved), (:p, :g, :half)), Call(:q, f(moved), (:q, :p, :h)), Call((:value, :g), slope, :q), Call(:p, f(moved), (:p, :g, :half))]
const slope = External(:slope; inputs = (V,), outputs = (Float64, V))
const subtree = Procedure(:subtree; inputs = [:q => V, :p => V, :h => Float64, :leaves => Int, :depth => Int],
    outputs = (:q, :total, :count, :turning), types = (; turning = Bool, count = Int),
    body = [Call((:value, :g), slope, :q), Call(:half, f(halved), :h), Call(:total, FunctionCallee(:none, zero), :p),
        Call(:lefts, f(columns), (:p, :depth)), Call(:sums, f(columns), (:p, :depth)), Literal(:count, 0), Literal(:turning, false),
        Repeat(:leaves, [step(1); Assign(:count, :n); Call(:total, f(added), (:total, :p));
            Call((:even, :place, :closes), f(places; outputs = 3), :n);
            If(:even, [ReplaceSlice(:lefts, :lefts, :place, :p; dimension = 2), ReplaceSlice(:sums, :sums, :place, :total; dimension = 2)],
                [Repeat(:closes, [Call(:at, f(above), (:place, :k)), ReadSlice(:left, :lefts, :at; dimension = 2),
                    ReadSlice(:before, :sums, :at; dimension = 2), Call(:turning, f(turned), (:left, :before, :p, :total))]; index = :k, until = :turning)])];
            index = :n, until = :turning)])
gradient(q) = (-sum([1.0, 4.0, 0.25] .* q .^ 2) / 2, -[1.0, 4.0, 0.25] .* q)
# Every leaf stored, and every block of a power of two that ends at the last one tested.
function direct(q, p, h, leaves)
    g, ps, total = gradient(q)[2], V[], zero(q)
    for n in 1:leaves
        p = p .+ h / 2 .* g; q = q .+ h .* p; g = gradient(q)[2]; p = p .+ h / 2 .* g
        push!(ps, p); total = total .+ p
        for k in 1:10
            n % 2^k == 0 || break
            block = ps[n-2^k+1:n]
            middle = sum(block) .- (block[1] .+ p) ./ 2
            (sum(block[1] .* middle) <= 0 || sum(p .* middle) <= 0) && return (q, total, n, true)
        end
    end
    (q, total, leaves, false)
end
end

@testset "a NUTS subtree for many slots" begin
    slots = 12
    q, p = [sin(i * s) for i in 1:3, s in 1:slots], [cos(i + 5s) for i in 1:3, s in 1:slots]
    h, leaves = [s % 3 == 0 ? 0.35 : 0.08 for s in 1:slots], [1 << (s % 6) for s in 1:slots]
    expected = [Subtree.direct(q[:, s], p[:, s], h[s], leaves[s]) for s in 1:slots]
    @test 0 < count(last, expected) < slots
    same(results) = all(s -> results[1][:, s] ≈ expected[s][1] && results[2][:, s] ≈ expected[s][2] &&
        (results[3][s], results[4][s]) == expected[s][3:4], 1:slots)
    blank() = (zero(q), zero(p), zeros(Int, slots), fill(false, slots))
    externals = (; slope = Subtree.gradient)
    @test all(s -> all(Tuple(interpret(Subtree.subtree, q[:, s], p[:, s], h[s], leaves[s], 6; externals)) .≈ expected[s]), 1:slots)
    form = update_in_place(Subtree.subtree)
    inside(x) = (d = (1.0, 4.0, 0.25); y = similar(x); v = 0.0; for i in 1:3; y[i] = -d[i] * x[i]; v += x[i] * y[i] / 2; end; (v, y))
    m = prepare_device(form, slots; storage = storage_needed(form, q[:, 1], p[:, 1], 0.01, 32, 6; externals = (; slope = inside)), externals = (; slope = inside))
    results = blank()
    @test all(iszero, launch!(m, fill(-1, slots), results, (q, p, h, leaves, 6))) && same(results)
    # The same with the gradients between the kernels.
    d = prepare_device(cut_at(Subtree.subtree, :slope), slots, Subtree.gradient, q[:, 1], p[:, 1], 0.01, 32, 6)
    results, rounds = blank(), Ref(0)
    supply!((values, gradients), (positions,), waiting) = for s in findall(waiting)
        rounds[] += s == 1
        values[s], gradients[:, s] = Subtree.gradient(positions[:, s])
    end
    @test all(iszero, launch!(d, supply!, fill(-1, slots), results, (q, p, h, leaves, 6))) && same(results)
    @test rounds[] == expected[1][3] + 1
end

end
