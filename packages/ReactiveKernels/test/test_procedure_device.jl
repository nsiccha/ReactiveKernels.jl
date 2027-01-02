module ProcedureDeviceTests

# The device form of a method on the CPU: every shared case gives the results
# and failure numbers of `interpret`, and allocates nothing.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Test

const D = ProceduresDevice
include("procedure_cases.jl")

# The case functions, with the one that makes an array of a given size taking
# its storage from its argument.
const DEVICE_FUNCTIONS = merge(CASE_FUNCTIONS, (; zero_columns = (col, n) -> fill!(similar(col, length(col), n), 0.0)))

stacked(x::AbstractArray, slots, slot) = (out = fill(eltype(x) === Bool ? true : eltype(x)(7), size(x)..., slots); selectdim(out, ndims(x) + 1, slot) .= x; out)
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

@testset "shared nested lists and ranges" begin
    numbers = zeros(Int, 1)
    GC.@preserve numbers begin
        arena = D.Arena((), D.OwnCounters{false}(pointer(numbers), 1), 1, 1)
        rows = [[[1], Int[]], Vector{Int}[], [[3, 4]]]
        for data in (rows, empty(rows))
            lists = D.load(arena, Shared(data))
            @test ReactiveKernels._takes_device(typeof(data), typeof(lists))
            @test D._ordinary(lists)::typeof(data) == data
        end
        ranges = D.load(arena, Shared([2:4, 7:6]))
        @test ranges[2] isa UnitRange{Int}
        @test (first(ranges[2]), last(ranges[2])) == (7, 6)
        @test D.status(arena) == 0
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

# What reads an array through a wrapper, or writes what it reads.
@testset "views, other wrappers and other integers" begin
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(400), zeros(Int, 40), zeros(Bool, 20)), D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    into(x) = D.store_all!(D.allocate(arena, eltype(x), size(x)), x)
    symmetric(s) = (s .= (s .+ s') ./ 2; s)
    shifted(x) = (view(x, 2:3) .= view(x, 1:2) .+ 1; x)
    @test symmetric(into([1.0 2.0; 4.0 1.0])) == [1.0 3.0; 3.0 1.0]
    m = into([1.0 2.0; 3.0 4.0])
    @test view(m, :, 1) .+ 1 == [2.0, 4.0] && view(m, :, 1) .+ 1 isa D.DeviceArray
    @test sum(view(m, 2, :) .* m[1, :]) == 11.0
    x = into([5.0, 6.0, 7.0])
    @test x[Int32(2)] == 6.0 && D.read_slice(m, Int32(2), Val(2)) == [2.0, 4.0]
    @test status(arena) == 0
    # A view kept over the passes of a loop, whose arrays move.
    V = Vector{Float64}
    seen = SubArray{Float64,1,V,Tuple{UnitRange{Int}},true}
    f(g; outputs = 1) = FunctionCallee(nameof(g), g; outputs)
    head(x) = view(x, 1:2)
    grown(x, h) = x .+ sum(h)
    p = Procedure(:kept; inputs = [:x => V, :n => Int], outputs = (:x, :total),
        body = [Call(:h, f(head), :x), Repeat(:n, [Call(:x, f(grown), (:x, :h)), Call(:h, f(head), :x)]), Call(:total, FunctionCallee(:total, sum), :h)])
    @test type_of(p, :h) <: SubArray
    e = interpret(p, ones(3), 3)
    run = device_run(p, (ones(3), 3), e)
    @test run.number == 0 && run.results == (e.x, e.total) && run.bytes == 0
end

# A function that a procedure calls writes into a copy of its argument: later steps
# and slices read the value as it was. A kernel passes the copy itself.
@traceable raised(x, by) = (x[1] = x[1] + by; sum(x))
@traceable raised_by_first(v, w) = raised(w, v[1])
@kernel raised_cells(x::Vector{Float64}) = begin
    y::Vector{Float64} = plate(x, Ref(x)) do xi, xs
        raised(copy(xs), xi)
    end
    s::Float64 = sum(y)
end
@testset "a callee that writes into its argument" begin
    V, M = Vector{Float64}, Matrix{Float64}
    x, m, w = [3.0, 1.0, 2.0], [1.0 3.0; 2.0 4.0], [1.0, 10.0]
    total, plus = FunctionCallee(:sum, sum), FunctionCallee(:plus, +)
    called = Procedure(:called; inputs = [:x => V, :by => Float64], outputs = :u,
        body = [Call(:s, FunctionCallee(:raised, raised), (:x, :by)), Call(:t, total, :x), Call(:u, plus, (:s, :t))])
    mapped = Procedure(:mapped; inputs = [:m => M, :w => V], outputs = :t,
        body = [Call(:r, Mapped(FunctionCallee(:raised_by_first, raised_by_first); mapped = (true, false)), (:m, :w)), Call(:t, total, :r)])
    cells = Procedure(:cells; inputs = [:x => V], outputs = :s, body = [Call(:s, KernelCallee(raised_cells), :x)])
    for (p, arguments, expected) in ((called, (x, 100.0), 112.0), (mapped, (m, w), 26.0), (cells, (x,), 24.0))
        run = device_run(p, arguments, interpret(p, arguments...))
        @test interpret(p, arguments...) == expected && run.results == (expected,)
        @test run.number == 0 && run.bytes == 0
    end
end

# The same where the device form does not call the function as it is: with code for the
# arena, on Julia's own arrays, on arrays kept for it, and for a list of arrays.
@traceable raised_and_doubled(x, by) = (x[1] = x[1] + by; y = [2v for v in x]; sum(y))
raised_vector!(x::Vector{Float64}, by) = (x[1] += by; sum(x))
@traceable raised_first_row(rows, by) = (rows[1][1] = rows[1][1] + by; sum(rows[1]))
@kernel raised_in_kernel(x::Vector{Float64}, by::Float64) = begin
    a::Float64 = raised_and_doubled(copy(x), by)
    b::Float64 = sum(x)
    s::Float64 = a + b
end
@testset "a callee that writes into its argument, called in another way" begin
    V = Vector{Float64}
    total, plus, x = FunctionCallee(:sum, sum), FunctionCallee(:plus, +), [3.0, 1.0, 2.0]
    after(c) = Procedure(:after; inputs = [:x => V, :by => Float64], outputs = :u,
        body = [Call(:s, c, (:x, :by)), Call(:t, total, :x), Call(:u, plus, (:s, :t))])
    open = External(:raised; inputs = (V, Float64), outputs = (Float64,))
    for (name, c, externals, expected) in (
            ("code for the arena", FunctionCallee(:raised_and_doubled, raised_and_doubled), (;), 218.0),
            ("a kernel that calls it", KernelCallee(raised_in_kernel), (;), 224.0),
            ("a function of an `Array`", FunctionCallee(:raised_vector!, raised_vector!), (;), 112.0),
            ("an open call of one", open, (; raised = raised_vector!), 112.0),
            ("`OnArrays`", open, (; raised = OnArrays(raised_vector!, [0.0], 0.0)), 112.0))
        @testset "$name" begin
            given = copy(x)
            @test interpret(after(c), given, 100.0; externals = map(f -> f isa OnArrays ? f.f : f, externals)) == expected && given == x
            single = prepare_single(after(c); externals)
            @test (single(given, 100.0), single(given, 100.0)) == (expected, expected) && given == x
            # An array that all slots share is given to such a function as it is.
            sums, m = zeros(2), prepare_device(after(c), 2; externals, storage = Dict(Float64 => 100, Int => 20, Bool => 20))
            @test launch!(m, fill(-1, 2), (sums,), (Shared(given), [100.0, 100.0])) == [0, 0]
            @test sums == [expected, expected] && given == x
            # With its arrays kept for it, a method for one item does not need Julia's own.
            c === open && @test endswith(sprint(show, single), "copies the arrays for `raised_vector!`")
        end
    end
    rows = [[3.0, 1.0], [2.0]]
    lists = Procedure(:lists; inputs = [:x => V, :by => Float64], outputs = :u, body = [
        Call(:rows, FunctionCallee(:halves, x -> [[x[1], x[2]], [x[3]]]; outputs = 1), :x),
        Call(:s, FunctionCallee(:raised_first_row, raised_first_row), (:rows, :by)),
        Call(:t, FunctionCallee(:first_row, rows -> sum(rows[1])), :rows), Call(:u, plus, (:s, :t))])
    @test interpret(lists, x, 100.0) == 108.0 && prepare_single(lists)(x, 100.0) == 108.0
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(200), zeros(Int, 20), zeros(Bool, 20)), D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    list = D._stored_list(arena, Float64, rows)
    own = GC.@preserve numbers ReactiveKernels._owned_copy(list)
    @test typeof(own) === typeof(list) && own.arena === list.arena && own.entries.before != list.entries.before
    own[1][1] = 7.0
    @test [collect(own[k]) for k in 1:2] == [[7.0, 1.0], [2.0]] && [collect(list[k]) for k in 1:2] == rows
end

@testset "a mapped callee, a tuple of arrays and an assignment" begin
    V, M = Vector{Float64}, Matrix{Float64}
    f(g; outputs = 1) = FunctionCallee(nameof(g), g; outputs)
    scaled(x, k) = x .* k
    both(x) = (2 .* x, x .+ 1)
    swapped(ab) = (ab[2], ab[1])
    first_of(ab) = ab[1]
    start(x, k) = x[1:k]
    p = Procedure(:each; inputs = [:m => M, :k => V], outputs = (:scaled, :sums),
        body = [Call(:scaled, Mapped(f(scaled); mapped = (true, true)), (:m, :k)), Call(:sums, Mapped(FunctionCallee(:sum, sum); mapped = (true,)), :scaled)])
    m, k = [1.0 2.0 3.0; 4.0 5.0 6.0], [1.0, 10.0, 100.0]
    e = interpret(p, m, k)
    run = device_run(p, (m, k), e)
    @test run.number == 0 && run.results == (e.scaled, e.sums) && run.bytes == 0
    # Its own three failures, each by its number.
    number(arguments...) = (r = device_run(p, arguments, e); r.number == 0 ? nothing : error_sites(p)[r.number])
    @test number(m, [1.0, 2.0]) == MAPPED_LENGTHS && number(zeros(2, 0), Float64[]) == MAPPED_EMPTY
    uneven = Procedure(:uneven; inputs = [:m => M, :k => Vector{Int}], outputs = :part, body = [Call(:part, Mapped(f(start); mapped = (true, true)), (:m, :k))])
    @test device_run(uneven, (m, [2, 2, 2]), m).results == (m,)
    @test error_sites(uneven)[device_run(uneven, (m, [2, 1, 2]), m).number] == MAPPED_RESULTS

    q = Procedure(:tuples; inputs = [:x => V, :n => Int], outputs = (:y, :x), body = [Call(:ab, f(both), :x), Copy(:kept, :ab),
        Repeat(:n, [Call(:ab, f(swapped), :ab), Copy(:ab, :ab)]), Call(:a, f(first_of), :ab), Call(:b, f(first_of), :kept), Call(:y, FunctionCallee(:add, (a, b) -> a .+ b), (:a, :b))])
    for n in (0, 1, 4)
        e = interpret(q, [1.0, 2.0], n)
        run = device_run(q, ([1.0, 2.0], n), e)
        @test run.number == 0 && run.results == (e.y, e.x) && run.bytes == 0
    end
end

@noinline launched_bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)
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
    # Given another name, and handed back by a callee in one branch only.
    chosen = Procedure(:chosen; inputs = [:x => V, :go => Bool], outputs = (:z, :w),
        body = [Assign(:z, :x), If(:go, [Call(:w, FunctionCallee(:same, identity), :x)], [Call(:w, FunctionCallee(:double, x -> 2 .* x), :x)])])
    m = prepare_device(chosen, 2; storage = storage_needed(chosen, x, false))
    z, w = zeros(3, 2), zeros(3, 2)
    @test launch!(m, fill(-1, 2), (z, w), (Shared(x), [true, false])) == [0, 0]
    @test z == [x x] && w == [x 2x]
end

# A tape that all slots read, in a tuple that callees make and hand on.
@testset "a shared array inside a tuple" begin
    V, M = Vector{Float64}, Matrix{Float64}
    f(g; outputs = 1) = FunctionCallee(nameof(g), g; outputs)
    pack(tape, n) = (tape, n)
    after(key) = (key[1], key[2] + 1)
    draw(key) = key[1][:, key[2]]
    added(a, b) = a .+ b
    p = Procedure(:draws; inputs = [:tape => M, :steps => Int], outputs = (:total, :first_of),
        body = [Call(:total, FunctionCallee(:none, a -> fill!(similar(a, size(a, 1)), 0.0)), :tape), Call(:own, f(pack), (:tape, :steps)),
            Call(:first_of, f(draw), :own),
            Repeat(:steps, [Call(:key, f(pack), (:tape, :k)), Call(:later, f(after), :key), Call(:d, f(draw), :later), Call(:total, f(added), (:total, :d))]; index = :k)])
    tape = [Float64(i * j) for i in 1:3, j in 1:200]
    entries(x) = last(only(filter(n -> first(n) === Float64, storage_needed(p, x, 5))))
    # The arena holds vectors of three entries, and never the tape.
    @test entries(Shared(tape)) <= 18 && entries(tape) >= length(tape)
    m = prepare_device(p, 3; storage = storage_needed(p, Shared(tape), 5))
    results = (zeros(3, 3), zeros(3, 3))
    @test launch!(m, fill(-1, 3), results, (Shared(tape), [5, 1, 2])) == [0, 0, 0]
    @test all(s -> (results[1][:, s], results[2][:, s]) == Tuple(interpret(p, tape, [5, 1, 2][s])), 1:3)
end

# Values that stay in the slots' storage from one launch to the next.
@testset "kept values" begin
    V, M = Vector{Float64}, Matrix{Float64}
    f(g; outputs = 1) = FunctionCallee(nameof(g), g; outputs)
    column(x, n) = x .+ n
    added(a, b) = a .+ b
    # A table that gets one column, two arrays that trade places, a number and a tuple.
    p = Procedure(:step; inputs = [:x => V, :y => V, :table => M, :n => Int, :w => Float64, :pair => Tuple{V,Int}],
        outputs = (:x, :y, :table, :w, :pair, :shown),
        body = [Call(:c, f(column), (:x, :n)), ReplaceSlice(:table, :table, :n, :c; dimension = 2), Assign((:x, :y), (:y, :x)),
            Call(:shown, f(added), (:x, :c)), Call(:w, FunctionCallee(:more, +), (:w, :n)), Call(:pair, FunctionCallee(:turned, (t, n) -> (2 .* t[1], n)), (:pair, :n))])
    slots = 3
    x, y, t = [i + 10.0s for i in 1:2, s in 1:slots], [-1.0i * s for i in 1:2, s in 1:slots], zeros(2, 4, slots)
    pairs = ([1.0i * s for i in 1:3, s in 1:slots], fill(7, slots))
    keep = (; x = x[:, 1], y = y[:, 1], table = t[:, :, 1], w = 0.0, pair = (pairs[1][:, 1], 7))
    for (form, most) in ((p, 21), (update_in_place(p), 13))
        first_run = (x[:, 1], y[:, 1], t[:, :, 1], 2, 0.5, (pairs[1][:, 1], 7))
        storage = storage_needed(form, first_run...; keep = keys(keep))
        # A table updated in place is not copied at all.
        @test last(only(filter(n -> first(n) === Float64, storage))) <= most
        m = prepare_device(form, slots; storage, keep)
        foreach((n, v) -> keep!(m, n, v), keys(keep), (x, y, t, 0.5, pairs))
        @test kept(m, :x) == x && kept(m, :table) == t && kept(m, :w) == fill(0.5, slots) && kept(m, :pair) == pairs
        k, shown, numbers = m.kept, zeros(2, slots), fill(-1, slots)
        states = Any[(x[:, s], y[:, s], t[:, :, s], 0.5, (pairs[1][:, s], 7)) for s in 1:slots]
        for n in 1:4
            @test launch!(m, numbers, (k.x, k.y, k.table, k.w, k.pair, shown), (k.x, k.y, k.table, n, k.w, k.pair)) == zeros(slots)
            for s in 1:slots
                e = interpret(form, states[s][1:3]..., n, states[s][4:5]...)
                states[s] = Tuple(e)[1:5]
                @test all(((name, value),) -> value isa Tuple ? map(a -> part(a, s), kept(m, name)) == value : part(kept(m, name), s) == value, zip(keys(keep), states[s]))
                @test shown[:, s] == e.shown
            end
        end
        # The same value for all slots, and what does not fit.
        keep!(m, :x, Shared([1.0, 2.0])); keep!(m, :w, 3)
        @test kept(m, :x) == [1.0 1.0 1.0; 2.0 2.0 2.0] && kept(m, :w) == fill(3.0, slots)
        @test_throws DimensionMismatch keep!(m, :x, x[:, 1:2])
        @test_throws ArgumentError launch!(m, numbers, (k.x, k.y, k.table, k.w, k.pair, shown), (k.x, k.x, k.table, 1, k.w, k.pair))
        @test launched_bytes(m, numbers, (k.x, k.y, k.table, k.w, k.pair, shown), (k.x, k.y, k.table, 1, k.w, k.pair)) == 0
    end
    @test_throws ProcedureError prepare_device(p, slots; storage = storage_needed(p, x[:, 1], y[:, 1], t[:, :, 1], 2, 0.5, (pairs[1][:, 1], 7)), keep = (; other = 1.0))
end

@testset "what is kept and given back elsewhere" begin
    V, M, R = Vector{Float64}, Matrix{Float64}, @NamedTuple{a::Vector{Float64}, b::Vector{Float64}}
    f(name, g; outputs = 1) = FunctionCallee(name, g; outputs)
    run!(m, results, inputs) = (n = fill(-1, m.slots); launch!(m, n, results, inputs); n)
    # An input that the method updates in place, but does not return, stays as it was.
    p = Procedure(:tabled; inputs = [:x => V, :table => M, :n => Int], outputs = (:s,),
        body = [Call(:c, f(:column, (x, n) -> x .+ n), (:x, :n)), ReplaceSlice(:table, :table, :n, :c; dimension = 2), Call(:s, f(:total, sum), :table)])
    x, zero_table = [1.0, 2.0], zeros(2, 3)
    for form in (p, update_in_place(p))
        storage = storage_needed(form, x, zero_table, 2; keep = (:table,))
        @test all(last.(storage_bound(form, x, zero_table, 2; keep = (:table,))) .>= last.(storage))
        m, s = prepare_device(form, 2; storage, keep = (; table = zero_table)), zeros(2)
        for n in (1, 2)
            @test run!(m, (s,), ([1.0 1.0; 2.0 2.0], m.kept.table, n)) == [0, 0] && s == fill(3.0 + 2n, 2) && all(iszero, kept(m, :table))
        end
    end
    # Named tuples by their names, in the example, in `keep!` and in a launch.
    turned = Procedure(:turned; inputs = [:r => R], outputs = (:r,), body = [Call(:r, f(:turn, r -> (; a = 2 .* r.a, b = r.b)), :r)])
    given = (; b = [20.0 30.0], a = [1.0 2.0])
    for example in ((; a = zeros(1), b = zeros(1)), (; b = [0], a = [0]))
        m = prepare_device(turned, 2; storage = storage_needed(turned, (; a = [1.0], b = [1.0]); keep = (; r = example)), keep = (; r = example))
        keep!(m, :r, given)
        @test kept(m, :r) == (; a = [1.0 2.0], b = [20.0 30.0]) && run!(m, (m.kept.r,), (m.kept.r,)) == [0, 0] && kept(m, :r).a == [2.0 4.0]
        out = (; b = zeros(1, 2), a = zeros(1, 2))
        @test run!(m, (out,), (m.kept.r,)) == [0, 0] && out == (; b = [20.0 30.0], a = [4.0 8.0])
        @test_throws "1 parts for one with the names" keep!(m, :r, ([1.0 2.0],))
        @test_throws "the names (:a, :c)" keep!(m, :r, (; a = [1.0 2.0], c = [1.0 2.0]))
    end
    # A value that is only a result, and one whose example is another kind of number.
    last_one = Procedure(:last_one; inputs = [:q => V, :e => Float64], outputs = (:q, :e, :last),
        body = [Assign(:last, :q), Call(:q, f(:twice, q -> 2 .* q), :q), Call(:e, f(:total, sum), :q)])
    keep = (; q = zeros(2), e = 0, last = zeros(2))
    storage = storage_needed(last_one, x, 0.0; keep)
    @test storage == storage_needed(last_one, x, 0.0; keep = keys(keep)) && all(last.(storage_bound(last_one, x, 0.0; keep)) .>= last.(storage))
    m = prepare_device(last_one, 2; storage, keep)
    keep!(m, :q, [1.0 2.0; 0.5 0.25])
    @test run!(m, (m.kept.q, m.kept.e, m.kept.last), (m.kept.q, m.kept.e)) == [0, 0]
    @test kept(m, :last) == [1.0 2.0; 0.5 0.25] && kept(m, :q) == 2 .* kept(m, :last) && kept(m, :e) == [3.0, 4.5]
    @test_throws "cannot keep `q`" prepare_device(last_one, 2; storage, keep = (; q = 1.0))
    @test_throws "no input and no result `other`" storage_needed(last_one, x, 0.0; keep = (:other,))
end

@testset "a callee that gives one of two arrays" begin
    V = Vector{Float64}
    # One of them is shared by all slots, the other one is the slot's own.
    pick, pair = FunctionCallee(:pick, (b, x, y) -> b ? x : y), FunctionCallee(:pair, (b, x, y) -> (b ? x : y, b ? y : x); outputs = 2)
    p = Procedure(:picked; inputs = [:x => V, :b => Bool], outputs = (:w, :u, :v),
        body = [Call(:y, FunctionCallee(:twice, x -> 2 .* x), :x), Call(:w, pick, (:b, :x, :y)), Call((:u, :v), pair, (:b, :x, :y))])
    x, b, slots = [1.0, 2.0], [true, false, true], 3
    # The slot copies the shared one, so it needs more where that is the one given.
    @test_throws "`pick` takes depends on" storage_bound(p, Shared(x), false)
    m = prepare_device(p, slots; storage = storage_needed(p, Shared(x), true))
    numbers, results = fill(-1, slots), ntuple(_ -> zeros(2, slots), 3)
    @test launch!(m, numbers, results, (Shared(x), b)) == zeros(slots)
    @test all(s -> map(r -> r[:, s], results) == Tuple(interpret(p, x, b[s])), 1:slots)
    @test launched_bytes(m, numbers, results, (Shared(x), b)) == 0
end

# The bound from the steps against what the runs of a case need: runs whose arrays
# have the same sizes share one bound, and one of them comes near it.
@testset "a bound on the storage from the form" begin
    refused = Symbol[]
    for case in PROCEDURE_CASES, p in (case.procedure, update_in_place(case.procedure))
        # The integer of `filled` is the number of columns it makes.
        sizes(arguments) = map(x -> x isa AbstractArray ? size(x) : p.name === :filled ? x : (), arguments)
        needs = Dict{Any,Vector{Int}}()
        measured(arguments) = last.(storage_needed(p, arguments...; externals = DEVICE_FUNCTIONS))
        foreach(a -> mergewith!((x, y) -> max.(x, y), needs, Dict(sizes(a) => measured(a))), case.arguments)
        for arguments in case.arguments
            bound = try
                last.(storage_bound(p, arguments...; externals = DEVICE_FUNCTIONS))
            catch e
                e isa ProcedureError || rethrow()
                push!(refused, p.name)
                continue
            end
            need = needs[sizes(arguments)]
            @test all(bound .>= need) && all(bound .<= 2 .* need)
        end
    end
    # A table without columns, on a path that writes one.
    @test all(==(:filled), refused) && length(refused) <= 2

    V = Vector{Float64}
    f(g) = FunctionCallee(nameof(g), g)
    longer(x) = vcat(x, x)
    first_ones(x, n) = x[1:n]
    whole(x) = round(Int, sum(x))
    total(x) = sum(x)
    twice(x) = 2 .* x
    # The branch that takes more is not the one these inputs take, nor the longer loop.
    p = Procedure(:either; inputs = [:x => V, :b => Bool, :n => Int], outputs = (:x,),
        body = [If(:b, [Call(:y, f(longer), :x), Call(:s, f(total), :y), Call(:x, f(twice), :x)], []), Repeat(:n, [Call(:x, f(twice), :x)])],
        types = (; y = V, s = Float64))
    entries(found) = last(first(found))
    x = [1.0, 2.0, 3.0]
    for (b, n) in Iterators.product((false, true), 0:3)
        @test entries(storage_needed(p, x, b, n)) <= entries(storage_bound(p, x, false, 0))
    end
    @test entries(storage_bound(p, x, false, 0)) == entries(storage_needed(p, x, true, 3))
    # Refused: a size from a value, and a loop whose array grows.
    from_value = Procedure(:from_value; inputs = [:x => V], outputs = (:y,), body = [Call(:n, f(whole), :x), Call(:y, f(first_ones), (:x, :n))])
    @test_throws "`first_ones` takes depends on the values" storage_bound(from_value, [1.0, 1.0, 0.0, 0.0])
    grows = Procedure(:grows; inputs = [:x => V, :n => Int], outputs = (:x,), body = [Repeat(:n, [Call(:x, f(longer), :x)])])
    @test_throws "`x` has another size" storage_bound(grows, x, 3)
    # An integer among the inputs has the size it sets.
    taken = Procedure(:taken; inputs = [:x => V, :n => Int], outputs = (:y,), body = [Call(:y, f(first_ones), (:x, :n))])
    @test storage_bound(taken, x, 2) == storage_needed(taken, x, 2)
    # Refused as well: what a callee takes depends on a value that these inputs hide.
    both(x) = copy(x) .* copy(x)
    heavy(x, b) = b ? sum(both(x)) : sum(x)
    beyond(x, h) = h > 1 ? sum(both(x)) : sum(x)
    segment(x, at, k) = sum(copy(x[at[k]:at[k+1]-1]))
    between(x, a, b) = x[a:b]
    powers(x, n) = (n in (2, 4, 8) || throw(ArgumentError("a power of two")); sum(copy(x[1:n])))
    rounded(k) = x -> round(Int, x[k])
    called(name, inputs, g, names = first.(inputs); before = []) = Procedure(name; inputs, outputs = (:s,), body = [before; Call(:s, FunctionCallee(name, g), Tuple(names))])
    @test_throws "`heavy` takes depends on" storage_bound(called(:heavy, [:x => V, :b => Bool], heavy), x, false)
    @test_throws "`heavy` takes depends on" storage_bound(called(:heavy, [:x => V], heavy, (:x, :b); before = [Call(:b, FunctionCallee(:large, x -> sum(x) > 100), :x)]), x)
    @test_throws "`beyond` takes depends on" storage_bound(called(:beyond, [:x => V, :h => Float64], beyond), x, 0.1)
    @test_throws "`segment` takes depends on" storage_bound(called(:segment, [:x => V, :at => Vector{Int}, :k => Int], segment), x, [1, 2, 3, 4], 1)
    @test_throws "`between` takes depends on" storage_bound(Procedure(:between; inputs = [:x => V], outputs = (:y,),
        body = [Call(:a, FunctionCallee(:first, rounded(1)), :x), Call(:b, FunctionCallee(:second, rounded(2)), :x), Call(:y, f(between), (:x, :a, :b))]), [2.0, 3.0, 0.0, 0.0])
    @test_throws "`powers`" storage_bound(called(:powers, [:x => V, :levels => Vector{Int}], powers, (:x, :n);
        before = [Literal(:i, 1), ReadSlice(:n, :levels, :i; dimension = 1)]), collect(1.0:8), [4])
    # A name that nothing reads after two paths meet may differ between them.
    scratch = Procedure(:scratch; inputs = [:x => V, :b => Bool], outputs = (:s,),
        body = [If(:b, [Call(:y, f(longer), :x), Call(:s, f(total), :y)], [Call(:y, f(twice), :x), Call(:s, f(total), :y)])])
    @test storage_bound(scratch, x, false) == storage_needed(scratch, x, true)
    # Two kept arrays that trade places are moved out of each other's way.
    trade = Procedure(:trade; inputs = [:pair => Tuple{V,V}], outputs = (:pair,), body = [Call(:pair, FunctionCallee(:turned, reverse), :pair)])
    @test entries(storage_bound(trade, (x, 2 .* x); keep = (:pair,))) >= entries(storage_needed(trade, (x, 2 .* x); keep = (:pair,))) == 6
end

# Julia compiles a method once, however often it is prepared.
@testset "a method printed twice is one function" begin
    for case in PROCEDURE_CASES
        p = case.procedure
        @test device_function(p) == device_function(p)
        @test typeof(D.compiled(device_function(p))) === typeof(D.compiled(device_function(p)))
    end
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
    # Inputs that fail measure nothing.
    @test_throws ArgumentError needed(-1)
    # A matrix product that finds no storage writes nowhere.
    M, V = Matrix{Float64}, Vector{Float64}
    product = Procedure(:product; inputs = [:a => M, :x => V], outputs = (:y,), body = [Call(:y, FunctionCallee(:product, (a, x) -> a * (a * x)), (:a, :x))])
    a, x = [1.0 2.0; 3.0 4.0], [1.0, -1.0]
    enough = last(only(filter(n -> first(n) === Float64, storage_needed(product, a, x))))
    for entries in 0:enough
        r = device_run(product, (a, x), a * (a * x); entries)
        @test entries == enough ? (r.number == 0 && r.results[1] == a * (a * x)) : (r.number != 0 && iszero(r.results[1]))
    end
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
    # A result of another size is a failure, and no result of the slot is written.
    wrong = (fill(NaN, 3, slots), fill(NaN, 2, slots), fill(NaN, slots))
    @test all(!iszero, launch!(m, fill(0, slots), wrong, (q, p, 0.1, 1))) && all(r -> all(isnan, r), wrong)
    # Nothing in a slot checks an index, so arrays of other slots are refused before.
    @test_throws DimensionMismatch launch!(m, zeros(Int, slots), results, (q[:, 1:4], p, 0.1, 1))
    @test_throws DimensionMismatch launch!(m, zeros(Int, slots - 1), results, (q, p, 0.1, 1))
    @test_throws DimensionMismatch launch!(m, zeros(Int, slots), (results[1], results[2], zeros(slots + 1)), (q, p, 0.1, 1))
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
    for c in (cut, Cut(cut, update_in_place(cut.procedure)))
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

@testset "slots that wait for different calls between the kernels" begin
    V = Vector{Float64}
    slope, scale = External(:slope; inputs = (V,), outputs = (Float64, V)), External(:scale; inputs = (Float64,), outputs = (Float64,))
    p = Procedure(:scaled; inputs = [:x => V, :h => Float64, :limit => Float64, :n => Int], outputs = (:x, :value, :h), types = (; far = Bool),
        body = [Call((:value, :g), slope, :x), Repeat(:n, [Call(:far, FunctionCallee(:beyond, >), (:value, :limit)),
            If(:far, [Call(:h, scale, :h)], Step[]), Call(:x, FunctionCallee(:moved, (x, g, h) -> x .- h .* g), (:x, :g, :h)),
            Call((:value, :g), slope, :x)])])
    given = (; slope = x -> (sum(abs2, x) / 2, 1x), scale = h -> h / 2)
    slots = 5
    x = [s * sin(i + s) for i in 1:3, s in 1:slots]
    h, n = [0.5, 0.4, 0.3, 0.2, 0.1], [3, 0, 5, 1, 4]
    c = cut_at(p, :slope, :scale)
    masks = Pair{Symbol,Vector{Bool}}[]
    supply = (; slope = ((values, gradients), (positions,), waiting) -> (push!(masks, :slope => copy(waiting));
            values .= vec(sum(abs2, positions; dims = 1)) ./ 2; gradients .= positions),
        scale = ((halves,), (steps,), waiting) -> (push!(masks, :scale => copy(waiting)); halves .= steps ./ 2))
    for c in (c, Cut(c, update_in_place(c.procedure)))
        empty!(masks)
        m = prepare_device(c, slots, given, 4 .* x[:, 1], 0.5, 1.0, 2)
        numbers, results = fill(-9, slots), (zero(x), zeros(slots), zeros(slots))
        @test launch!(m, supply, numbers, results, (x, h, 1.0, n)) == zeros(slots)
        for s in 1:slots
            e = interpret(p, x[:, s], h[s], 1.0, n[s]; externals = given)
            @test results[1][:, s] ≈ e.x && results[2][s] ≈ e.value && results[3][s] ≈ e.h
        end
        # No function is called without a slot that waits for it, and some calls serve a part of the slots.
        @test all(any ∘ last, masks) && any(!all ∘ last, masks) && Set(first.(masks)) == Set([:slope, :scale])
    end
    @test_throws "pass one function for each" prepare_device(c, slots, given.slope, x[:, 1], 0.5, 1.0, 2)
end

@noinline bytes_of(m::M, inputs::I) where {M,I} = @allocated m(inputs...)
# A tuple that is made before a call and read after it, with a tuple inside it.
@testset "a method that takes, keeps and returns tuples" begin
    V = Vector{Float64}
    slope = External(:slope; inputs = (V,), outputs = (V,))
    pack(x, h) = (2 .* x, (; h, sizes = (length(x), x .+ h)))
    use(pair, g) = pair[1] .* pair[2].h .+ pair[2].sizes[2] .- g
    p = Procedure(:packed; inputs = [:x => V, :h => Float64, :n => Int], outputs = (:x, :pair),
        body = [Call(:pair, FunctionCallee(:pack, pack), (:x, :h)), Repeat(:n, [Call(:g, slope, :x),
            Call(:x, FunctionCallee(:use, use), (:pair, :g)), Call(:pair, FunctionCallee(:pack, pack), (:x, :h))])])
    given = (; slope = x -> x ./ 4)
    slots = 3
    x, h, n = [sin(i + 2s) for i in 1:4, s in 1:slots], [0.1, 0.2, 0.3], [2, 0, 3]
    fields(t) = (t[1], t[2].h, t[2].sizes...)
    room() = (zeros(4, slots), (; h = zeros(slots), sizes = (zeros(Int, slots), zeros(4, slots))))
    right((states, pairs), items = 1:slots) = all(items) do s
        e = interpret(p, x[:, s], h[s], n[s]; externals = given)
        states[:, s] ≈ e.x && all(map((r, v) -> part(r, s) ≈ v, fields(pairs), fields(e.pair)))
    end
    c = cut_at(p, :slope)
    @test :pair in c.carried
    supply!((gradients,), (positions,), waiting) = gradients .= positions ./ 4
    for c in (c, Cut(c, update_in_place(c.procedure)))
        m, results = prepare_device(c, slots, given.slope, x[:, 1], 0.1, 2), (zero(x), room())
        @test launch!(m, supply!, fill(-1, slots), results, (x, h, n)) == zeros(slots) && right(results)
    end
    # Whole, for a batch and for one item, and as an input.
    m = prepare_device(p, slots; storage = storage_needed(p, x[:, 1], 0.1, 3; externals = given), externals = given)
    results = (zero(x), room())
    @test launch!(m, fill(-1, slots), results, (x, h, n)) == zeros(slots) && right(results)
    one, arguments = prepare_single(p; externals = given), (x[:, 1], 0.1, 2)
    @test one(arguments...) == interpret(p, arguments...; externals = given)
    bytes_of(one, arguments)
    @test bytes_of(one, arguments) == 0
    q = Procedure(:unpacked; inputs = [:pair => typeof(pack(x[:, 1], 0.1)), :g => V], outputs = :y,
        body = [Call(:y, FunctionCallee(:use, use), (:pair, :g))])
    m, y = prepare_device(q, slots; storage = storage_needed(q, pack(x[:, 1], 0.1), x[:, 1])), zero(x)
    @test launch!(m, fill(-1, slots), (y,), (results[2], x)) == zeros(slots)
    @test all(s -> y[:, s] ≈ use(pack(results[1][:, s], h[s]), x[:, s]), 1:slots)
    # A part with another number of slots is refused like any other array.
    @test_throws DimensionMismatch launch!(m, fill(-1, slots), (y,), ((results[2][1][:, 1:2], results[2][2]), x))
end

# An input that the method assigns before it reads it is not kept.
@testset "a cut method that overwrites an input first" begin
    V = Vector{Float64}
    slope, half = External(:slope; inputs = (V,), outputs = (Float64, V)), FunctionCallee(:half, (p, g) -> p .+ 0.5 .* g)
    p = Procedure(:step; inputs = [:q => V, :p => V, :g => V, :value => Float64], outputs = (:q, :p, :value),
        body = [Call((:value, :g), slope, :q), Call(:p, half, (:p, :g)), Call(:q, half, (:q, :p)), Call((:value, :g), slope, :q), Call(:p, half, (:p, :g))])
    down(q) = (-sum(abs2, q) / 2, -q)
    down!((v, g), (q,), waiting) = foreach(s -> waiting[s] && ((v[s], g[:, s]) = down(q[:, s])), axes(q, 2))
    q, v, g = [1.0 2.0; 3.0 4.0], [0.5 0.1; -0.5 0.2], fill(NaN, 2, 2)
    m = prepare_device(cut_at(p, :slope), 2, down, q[:, 1], v[:, 1], g[:, 1], 0.0)
    results = (zero(q), zero(q), zeros(2))
    @test launch!(m, down!, fill(-1, 2), results, (q, v, g, zeros(2))) == [0, 0]
    @test all(s -> map(r -> part(r, s), results) == Tuple(interpret(p, q[:, s], v[:, s], g[:, s], 0.0; externals = (; slope = down))), 1:2)
end

# Arrays that are reserved before the call and written after it.
@testset "a cut method that reserves" begin
    case = PROCEDURE_CASES[findfirst(c -> c.procedure.name === :reserved, PROCEDURE_CASES)]
    p, arguments = case.procedure, last(case.arguments)
    c, scale = cut_at(p, :scale), DEVICE_FUNCTIONS.scale
    m = prepare_device(c, 2, scale, arguments...; externals = DEVICE_FUNCTIONS)
    expected = results_of(interpret(p, arguments...; externals = CASE_FUNCTIONS))
    results = map(x -> destination(x, 2), expected)
    supply!(supplied, requests, waiting) = for s in findall(waiting)
        only(supplied)[:, s] .= scale(map(r -> part(r, s), requests)...)
    end
    @test launch!(m, supply!, fill(-1, 2), results, map(x -> x isa AbstractArray ? cat(x, x; dims = ndims(x) + 1) : x, arguments)) == [0, 0]
    @test all(s -> all(((r, e),) -> e isa Reserved || part(r, s) ≈ e, zip(results, expected)), 1:2)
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
    # The same with the gradients between the kernels. A slot holds between two
    # entries neither the gradient, which is used up, nor what it asked for.
    held = D.needed_between(cut_at(Subtree.subtree, :slope))
    @test issubset((:q, :p, :lefts, :sums, :total, :count, :turning), held) && isdisjoint((:g, :slope_argument_1, :left, :before), held)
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
