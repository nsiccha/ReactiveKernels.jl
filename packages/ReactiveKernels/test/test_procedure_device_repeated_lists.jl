module ProcedureDeviceRepeatedListTests

# A helper that collects parts of several vectors needs Julia's own arrays. Beside a step
# that can keep state the method takes them from the start, and one list given twice stays
# one list there.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Test

const VV = Vector{Vector{Float64}}

@noinline unknown(x) = Base.inferencebarrier(x)
@traceable function identified(a, b, shared, i)
    parts = [x[1] for x in (a, shared ? a : b)]
    length(parts[1]) + length(parts[2]) + i + (a === b ? 100 : 0)
end
# The outer comprehension only passes on what the helper in the inner one gives.
@traceable function relayed(a, b, shared, i)
    ys = [y for y in (identified(a, b, shared, k) for k in 1:2)]
    ys[1] + ys[2] + i
end
# So does this one, and Julia's code for it asks for no type.
@traceable function picked(t)
    parts = [x[1] for x in t]
    length(parts[1]) + length(parts[2])
end
@traceable function handed_on(a, b, i)
    ys = [y for y in (picked(t) for t in ((a, b), (b, a)))]
    ys[1] + ys[2] + i
end
@traceable listed(a, b, shared, i) = [x[1] for x in (a, shared ? a : b)]
# The index stands beside the list: for `x[i]` Julia's code asks for the type of `i`.
@traceable chosen(a, b, shared, i) = [x[k] for (x, k) in ((a, i), (shared ? a : b, i))]
@traceable function copied(a, b, shared, i)
    parts = [x[1] for x in (a, shared ? a : b)]
    own = copy(parts[1])
    sum(own) + length(parts[2]) + i
end
# This one has state of its own.
const own_visits = Ref(0)
@noinline tallied(i) = (own_visits[] += 1; i)
@traceable function tallying(a, b, shared, i)
    parts = [x[1] for x in (a, shared ? a : b)]
    length(parts[1]) + length(parts[2]) + tallied(i)
end
@traceable function scaled(xs, i)
    ys = [2x for x in xs]
    ys[1] + ys[end] + i
end
@traceable function opened(xs, i)
    ys = [unknown(x) for x in xs]
    y = ys[1]::Float64
    y + i
end
@traceable function paired(a, i)
    ys = [(k, x) for (k, x) in enumerate(a)]
    length(last(ys[1])) + first(ys[1]) + i
end
@kernel lists(a::Vector{Vector{Float64}}, b::Vector{Vector{Float64}}, shared::Bool, i::Int) = begin
    observed = identified(a, b, shared, i)
    passed_on = relayed(a, b, shared, i)
    turned = handed_on(a, b, i)
    list = listed(a, b, shared, i)
    with_copy = copied(a, b, shared, i)
end
@kernel with_state(a::Vector{Vector{Float64}}, b::Vector{Vector{Float64}}, shared::Bool, i::Int) = begin
    tally = tallying(a, b, shared, i)
end
@kernel at_index(a::Vector{Vector{Float64}}, b::Vector{Vector{Float64}}, shared::Bool, i::Int) = begin
    those = chosen(a, b, shared, i)
end
@kernel summed(p::Vector{Vector{Float64}}, q::Vector{Vector{Float64}}, i::Int) = begin
    total = sum(p[1]) + sum(p[2]) + sum(q[1]) + sum(q[2]) + i
end
@kernel grown(a::Vector{Vector{Float64}}, k::Int) = begin
    longer = [k .* x for x in a]
end
@traceable reads_type(x) = x[1:end] isa eltype(x) ? 0.0 : 2 * sum(x)
@kernel asks_itself(a::AbstractVector{Float64}, b::AbstractVector{Float64}, shared::Bool, i::Int) = begin
    told::Float64 = reads_type(a) + (a === b ? 100.0 : 0.0)
end
@traceable longer_as_one(a, b) = fill(1.0, a === b ? 2 * length(a) : length(a))
@traceable longer_if_unequal(a, b) = fill(1.0, a == b ? length(a) : 2 * length(a))
@traceable function refuses_one(a, b)
    if a === b
        throw(ArgumentError("one array"))
    end
    a .+ b
end
@traceable function refuses_two(a, b)
    if !(a === b)
        throw(ArgumentError("two arrays"))
    end
    a .+ b
end
@kernel sized(a::AbstractVector{Float64}, b::AbstractVector{Float64}, shared::Bool, i::Int) = begin
    by_place = longer_as_one(a, b)
    by_entries = longer_if_unequal(a, b)
    same_size = a .+ b
    only_two = refuses_one(a, b)
    only_one = refuses_two(a, b)
end
@kernel numbers(xs::Vector{Float64}, i::Int) = begin
    scale = scaled(xs, i)
    open = opened(xs, i)
end
@kernel written_out(xs::Vector{Float64}, i::Int) = begin
    ys = [2x for x in xs]
    scale = ys[1] + ys[end] + i
    drawn = sum([sum(random_normals(i, 10 * j, length(xs))) for j in 1:3])
end
@kernel rows_written_out(rows::Vector{Vector{Float64}}, i::Int) = begin
    of_rows = sum([sum([v * i for v in r]) for r in rows])
    same_rows = sum([r for r in rows][1]) + i
    rows_inside = sum([(ys = [r for r in rows]; ys[1][1] + j) for j in 1:i])
end
@kernel holding(a::Vector{Vector{Float64}}, i::Int) = begin
    pair = paired(a, i)
end

const visits = Ref(0)
@noinline counted(i) = (visits[] += 1; i)

const PARTS = "a comprehension can keep parts of different vectors beside a step that can keep state"
form(m) = (f = last(m.callees); f isa Procedures.MappedFunction ? f.f : f)
on_julias(m) = form(m) isa ProceduresDevice.OnJulias
why(m) = ProceduresDevice._whys(m.callees, m.later)
beside_a_step(inputs, c, names) = Procedure(:parts; inputs, outputs = (:answer,),
    body = [Call(:i, FunctionCallee(:front, counted), :item), Call(:answer, c, names)])
two_lists(n) = ([ones(n)], [ones(n)])
@noinline bytes(m::F, inputs::I) where {F,I} = @allocated m(inputs...)

@testset "one list given twice is one list to the helper" begin
    c = KernelCallee(lists; want = :observed)
    for (second, more) in ((:a, 100), (:b, 0))
        p = beside_a_step([:a => VV, :b => VV, :shared => Bool, :item => Int], c, (:a, second, :shared, :i))
        m = prepare_nonallocating(p)
        @test on_julias(m) && why(m) == [PARTS]
        for n in (3, 2), shared in (false, true)
            inputs = (two_lists(n)..., shared, 7)
            @test interpret(p, inputs...) == 2n + 7 + more
            visits[] = 0
            @test m(inputs...) == 2n + 7 + more
            @test visits[] == 1
        end
    end
end

@testset "so is an argument that a mapped call gives to each slice" begin
    c = Mapped(KernelCallee(lists; want = :observed); mapped = (false, false, false, true))
    for (second, more) in ((:a, 100), (:b, 0))
        p = beside_a_step([:a => VV, :b => VV, :shared => Bool, :item => Vector{Int}], c, (:a, second, :shared, :i))
        m = prepare_nonallocating(p)
        @test on_julias(m)
        inputs = (two_lists(3)..., false, [7, 8])
        @test interpret(p, inputs...) == [13, 14] .+ more
        @test m(inputs...) == [13, 14] .+ more
    end
end

# After `If(:shared, [Assign(:b, :a)])` two names are one array on one path only.
one_path(c, T, out) = Procedure(:one_path; inputs = [:a => T, :b => T, :shared => Bool, :item => Int], outputs = (:answer,), types = (; answer = out),
    body = [Call(:i, FunctionCallee(:front, counted), :item), If(:shared, [Assign(:b, :a)]), Call(:answer, c, (:a, :b, :shared, :i))])

@testset "two names that are one list on one path only" begin
    p = one_path(KernelCallee(lists; want = :observed), VV, Int)
    m = prepare_nonallocating(p)
    @test on_julias(m) && why(m) == [PARTS] && form(m).by_place
    for n in (3, 2), shared in (true, false)
        inputs = (two_lists(n)..., shared, 7)
        @test interpret(p, inputs...) == 2n + 7 + (shared ? 100 : 0)
        visits[] = 0
        @test m(inputs...) == 2n + 7 + (shared ? 100 : 0)
        @test visits[] == 1
    end
end

# Two empty arrays can have one place in the slot, and so can an array and a reshaped one.
@testset "different arrays in one place stay two where the kernel asks for a type" begin
    c = KernelCallee(asks_itself; want = :told)
    m = prepare_nonallocating(one_path(c, Vector{Float64}, Float64))
    @test on_julias(m) && !form(m).by_place
    @test m(Float64[], Float64[], false, 7) == 0.0
    p = Procedure(:reshaped; inputs = [:a => Vector{Float64}, :b => Vector{Float64}, :shared => Bool, :item => Int], outputs = (:answer,),
        types = (; answer = Float64), body = [Call(:i, FunctionCallee(:front, counted), :item),
            If(:shared, [Assign(:b, :a)], [Call(:b, FunctionCallee(:flat, x -> vec(reshape(x, :, 1))), :a)]), Call(:answer, c, (:a, :b, :shared, :i))])
    inputs = ([1.0, 2.0], [1.0, 2.0], false, 7)
    @test interpret(p, inputs...) == prepare_nonallocating(p)(inputs...) == 6.0
end

@testset "storage_bound tries both ways where that sets a size" begin
    x = [1.0, 2.0]
    bounded(want) = one_path(KernelCallee(sized; want), Vector{Float64}, Vector{Float64})
    for shared in (true, false)
        @test_throws "`by_place` returns or leaves in use depends on whether `a` and `b` are one array" storage_bound(bounded(:by_place), x, copy(x), shared, 7)
        # The entries are equal on both paths of these examples, but need not be.
        @test_throws "does not follow from the sizes" storage_bound(bounded(:by_entries), x, copy(x), shared, 7)
        p = bounded(:same_size)
        @test all(last.(storage_bound(p, x, copy(x), shared, 7)) .>= last.(storage_needed(p, x, copy(x), shared, 7)))
    end
    # A callee that fails on the path that the examples do not take.
    @test_throws "`only_two` fails if `a` and `b` are one array" storage_bound(bounded(:only_two), x, copy(x), false, 7)
    @test_throws "`only_one` fails if `a` and `b` are two arrays" storage_bound(bounded(:only_one), x, copy(x), true, 7)
end

@testset "a helper within the iterator of a comprehension collects rows too" begin
    p = beside_a_step([:a => VV, :b => VV, :shared => Bool, :item => Int], KernelCallee(lists; want = :passed_on), (:a, :b, :shared, :i))
    m = prepare_nonallocating(p)
    @test on_julias(m)
    inputs = (two_lists(3)..., false, 7)
    @test interpret(p, inputs...) == 22
    visits[] = 0
    @test m(inputs...) == 22
    @test visits[] == 1
    # Only what the inner comprehension runs says so here.
    p = beside_a_step([:a => VV, :b => VV, :shared => Bool, :item => Int], KernelCallee(lists; want = :turned), (:a, :b, :shared, :i))
    m = prepare_nonallocating(p)
    @test on_julias(m) && why(m) == [PARTS]
    @test interpret(p, two_lists(3)..., false, 7) == 19
    visits[] = 0
    @test m(two_lists(3)..., false, 7) == 19
    @test visits[] == 1
end

# --- storage --------------------------------------------------------------------------

# What `prepare_device` takes for a graphics card: it gives no `Array`.
a_card(x) = view(x, axes(x)...)
const given_lists = [:a => VV, :b => VV, :shared => Bool, :item => Int]
floats(storage) = Dict(storage)[Float64]
integers(storage) = Dict(storage)[Int]
covers(bound, needed) = all(last.(bound) .>= last.(needed))
const two_parts = Procedure(:two_parts; inputs = given_lists, outputs = (:answer,), body = [Call(:i, FunctionCallee(:front, counted), :item),
    Call(:p, KernelCallee(lists; want = :list), (:a, :b, :shared, :i)), Call(:q, KernelCallee(lists; want = :list), (:b, :a, :shared, :i)),
    Call(:answer, KernelCallee(summed; want = :total), (:p, :q, :i))])
function launched(p, storage, shared, out)
    lists_of(n) = SlotLists([[ones(n)], [ones(n)]])
    visits[] = 0
    failures = launch!(prepare_device(p, 2; storage), fill(-1, 2), (out,), (lists_of(50), lists_of(50), fill(shared, 2), [7, 8]))
    (failures, out, visits[])
end

@testset "the measured storage is enough for a launch on a processor" begin
    number = beside_a_step(given_lists, KernelCallee(lists; want = :observed), (:a, :b, :shared, :i))
    for shared in (true, false), (p, out, answers) in ((number, zeros(Int, 2), [107, 108]), (two_parts, zeros(2), [207.0, 208.0]))
        inputs = (two_lists(50)..., shared, 7)
        visits[] = 0
        needed = storage_needed(p, inputs...)
        @test visits[] == 1
        @test interpret(p, inputs...) == first(answers)
        @test launched(p, needed, shared, out) == ([0, 0], answers, 2)
    end
    # The lists of a card are parts of the inputs, with two integers for each part. Those of
    # a processor are copies. So each device needs more than the other of one type.
    inputs = (two_lists(50)..., true, 7)
    on_card, on_processor = storage_needed(two_parts, inputs...; to = a_card), storage_needed(two_parts, inputs...)
    @test (floats(on_card), floats(on_processor)) == (100, 300)
    @test (integers(on_card), integers(on_processor)) == (10, 6)
    @test all(!=(0), first(launched(two_parts, on_card, true, zeros(2))))
    # What a kernel makes on its way is in the storage of a card only.
    p = beside_a_step(given_lists, KernelCallee(lists; want = :with_copy), (:a, :b, :shared, :i))
    @test interpret(p, inputs...) == 107
    on_card, on_processor = storage_needed(p, inputs...; to = a_card), storage_needed(p, inputs...)
    @test (floats(on_card), floats(on_processor)) == (150, 100)
    @test (integers(on_card), integers(on_processor)) == (6, 2)
end

# Helpers that fill a new array, each in a kernel that makes a list of vectors.
@traceable own_squares(x) = (r::Vector{Float64} = x .^ 2; r[1] = 0.0; r)
@traceable own_positive(x) = (r::Vector{Float64} = max.(x, 0.0); r[1] = 1.0; r)
@kernel filled(q::Vector{Float64}) = begin
    square_rows::VV = [s .* own_squares(q) for s in 1:3]
    squares::Float64 = sum(sum, square_rows)
    positive_rows::VV = [s .* own_positive(q) for s in 1:3]
    positive::Float64 = sum(sum, positive_rows)
end

@testset "a helper that fills a new array of powers or maxima allocates nothing" begin
    q = [0.5, -1.0, 2.0]
    for (want, value) in ((:squares, 30.0), (:positive, 18.0))
        p = Procedure(:evaluate; inputs = [:q => Vector{Float64}], outputs = (:out,), types = (; out = Float64),
            body = [Call(:out, KernelCallee(filled; want), (:q,))])
        m = prepare_nonallocating(p)
        @test m(q) == interpret(p, q) == value
        bytes(m, (q,))
        @test (want => bytes(m, (q,))) == (want => 0)
    end
end

@testset "a loop counts the same for any number of passes, for either device" begin
    p = Procedure(:passes; inputs = [given_lists; :count => Int], outputs = (:answer,), body = [Call(:p, KernelCallee(lists; want = :list), (:a, :b, :shared, :item)),
        Repeat(:count, [Call(:i, FunctionCallee(:front, counted), :k), Call(:c, KernelCallee(grown; want = :longer), (:a, :i)),
            Call(:p, KernelCallee(lists; want = :list), (:c, :c, :shared, :i))]; index = :k), Call(:answer, KernelCallee(summed; want = :total), (:p, :p, :item))])
    ten() = [ones(8) for _ in 1:10]
    measured(passes; to...) = (visits[] = 0; needed = storage_needed(p, ten(), ten(), true, 7, passes; to...); (needed, visits[]))
    for to in ((;), (; to = a_card))
        (few, twice), (many, often) = measured(2; to...), measured(5; to...)
        @test few == many && (twice, often) == (2, 5)
    end
end

@testset "storage_bound is for the same device" begin
    p = beside_a_step([:a => VV, :shared => Bool, :item => Int], KernelCallee(lists; want = :list), (:a, :a, :shared, :i))
    inputs = ([ones(50)], true, 7)
    for (to, entries) in ((identity, 150), (a_card, 50))
        needed = storage_needed(p, inputs...; to)
        @test floats(needed) == entries
        @test covers(storage_bound(p, inputs...; to), needed)
    end
    # How much a processor copies depends on which vector it is, and so on a number.
    p = Procedure(:which; inputs = [:a => VV, :shared => Bool, :x => Float64], outputs = (:answer,), body = [
        Call(:i, FunctionCallee(:front, x -> x > 10 ? 2 : 1), :x), Call(:p, KernelCallee(at_index; want = :those), (:a, :a, :shared, :i)),
        Call(:answer, KernelCallee(summed; want = :total), (:p, :p, :i))])
    inputs = ([ones(2), ones(3)], true, 1.0)
    @test floats(storage_needed(p, inputs...; to = a_card)) == 5
    @test covers(storage_bound(p, inputs...; to = a_card), storage_needed(p, inputs...; to = a_card))
    @test_throws "`those` takes depends on the values it gets. Measure it with `storage_needed`" storage_bound(p, inputs...)
    @test floats(storage_needed(p, inputs...)) == 9
end

@testset "a kernel with state of its own is measured in one run" begin
    p = beside_a_step(given_lists, KernelCallee(with_state; want = :tally), (:a, :b, :shared, :i))
    own_visits[] = visits[] = 0
    needed = storage_needed(p, two_lists(50)..., true, 7)
    @test own_visits[] == visits[] == 1
    @test launched(p, needed, true, zeros(Int, 2)) == ([0, 0], [107, 108], 2)
    @test own_visits[] == 3
end

@testset "only entries that are proven to hold no array stay in the storage" begin
    xs = [1.0, 2.0, 3.0]
    prepared(k, want, x) = (p = beside_a_step([:x => typeof(x), :item => Int], KernelCallee(k; want), (:x, :i)); (p, prepare_nonallocating(p)))
    p, m = prepared(numbers, :scale, xs)
    @test !on_julias(m) && isempty(why(m))
    @test m(xs, 7) == interpret(p, xs, 7) == 15.0
    bytes(m, (xs, 7))
    @test bytes(m, (xs, 7)) == 0
    # Neither an entry of unknown type nor one that holds a row is proven.
    for (k, want, x, value) in ((numbers, :open, xs, 8.0), (holding, :pair, [ones(3)], 11))
        p, m = prepared(k, want, x)
        @test on_julias(m) && why(m) == [PARTS]
        @test m(x, 7) == interpret(p, x, 7) == value
    end
    # The same holds for a comprehension in the kernel's own code.
    rows = [[1.0, 2.0], [3.0, 4.0, 5.0]]
    for (k, want, x) in ((written_out, :scale, xs), (written_out, :drawn, xs), (rows_written_out, :of_rows, rows))
        p, m = prepared(k, want, x)
        @test !on_julias(m) && isempty(why(m))
        @test m(x, 7) == interpret(p, x, 7)
        bytes(m, (x, 7))
        @test (want => bytes(m, (x, 7))) == (want => 0)
    end
    for want in (:same_rows, :rows_inside)
        p, m = prepared(rows_written_out, want, rows)
        @test on_julias(m) && why(m) == ["a kernel can keep the same vector under several names"]
        @test m(rows, 7) == interpret(p, rows, 7)
    end
end

end
