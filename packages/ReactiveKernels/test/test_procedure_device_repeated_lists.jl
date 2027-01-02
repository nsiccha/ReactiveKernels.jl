module ProcedureDeviceRepeatedListTests

# Helpers that collect parts of several vectors in a list, and what storage that takes.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Test

const VV = Vector{Vector{Float64}}

@traceable function identified(a, b, shared, i)
    parts = [x[1] for x in (a, shared ? a : b)]
    length(parts[1]) + length(parts[2]) + i
end
# The outer comprehension only passes on what the helper in the inner one gives.
@traceable function relayed(a, b, shared, i)
    ys = [y for y in (identified(a, b, shared, k) for k in 1:2)]
    ys[1] + ys[2] + i
end
# So does this one.
@traceable function picked(t)
    parts = [x[1] for x in t]
    length(parts[1]) + length(parts[2])
end
@traceable function handed_on(a, b, i)
    ys = [y for y in (picked(t) for t in ((a, b), (b, a)))]
    ys[1] + ys[2] + i
end
@traceable listed(a, b, shared, i) = [x[1] for x in (a, shared ? a : b)]
@traceable chosen(a, b, shared, i) = [x[k] for (x, k) in ((a, i), (shared ? a : b, i))]
@traceable function copied(a, b, shared, i)
    parts = [x[1] for x in (a, shared ? a : b)]
    own = copy(parts[1])
    sum(own) + length(parts[2]) + i
end
@traceable function scaled(xs, i)
    ys = [2x for x in xs]
    ys[1] + ys[end] + i
end
@kernel lists(a::Vector{Vector{Float64}}, b::Vector{Vector{Float64}}, shared::Bool, i::Int) = begin
    observed = identified(a, b, shared, i)
    passed_on = relayed(a, b, shared, i)
    turned = handed_on(a, b, i)
    list = listed(a, b, shared, i)
    with_copy = copied(a, b, shared, i)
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
const visits = Ref(0)
@noinline counted(i) = (visits[] += 1; i)

why(m) = ProceduresDevice._whys(m.callees, m.later)
beside_a_step(inputs, c, names) = Procedure(:parts; inputs, outputs = (:answer,),
    body = [Call(:i, FunctionCallee(:front, counted), :item), Call(:answer, c, names)])
two_lists(n) = ([ones(n)], [ones(n)])
@noinline bytes(m::F, inputs::I) where {F,I} = @allocated m(inputs...)

@testset "parts of several vectors stay in the storage: $want" for want in (:observed, :passed_on, :turned, :with_copy)
    p = beside_a_step([:a => VV, :b => VV, :shared => Bool, :item => Int], KernelCallee(lists; want), (:a, :b, :shared, :i))
    m = prepare_nonallocating(p)
    for n in (3, 2), shared in (false, true)
        inputs = (two_lists(n)..., shared, 7)
        @test m(inputs...) == interpret(p, inputs...)
        bytes(m, inputs)
        @test bytes(m, inputs) == 0
    end
    @test isempty(why(m))
end

# After `If(:shared, [Assign(:b, :a)])` two names are one array on one path only.
one_path(c, T, out) = Procedure(:one_path; inputs = [:a => T, :b => T, :shared => Bool, :item => Int], outputs = (:answer,), types = (; answer = out),
    body = [Call(:i, FunctionCallee(:front, counted), :item), If(:shared, [Assign(:b, :a)]), Call(:answer, c, (:a, :b, :shared, :i))])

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
    # Each list has copies of its two parts, and an integer for each.
    inputs = (two_lists(50)..., true, 7)
    with_copy = beside_a_step(given_lists, KernelCallee(lists; want = :with_copy), (:a, :b, :shared, :i))
    @test interpret(with_copy, inputs...) == 107
    for (p, entries, places) in ((two_parts, 300, 6), (with_copy, 250, 4)), to in (identity, a_card)
        needed = storage_needed(p, inputs...; to)
        @test (floats(needed), integers(needed)) == (entries, places)
    end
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
    for to in (identity, a_card)
        needed = storage_needed(p, inputs...; to)
        @test floats(needed) == 150
        @test covers(storage_bound(p, inputs...; to), needed)
    end
    # How much a list copies depends on which vector it is, and so on a number.
    p = Procedure(:which; inputs = [:a => VV, :shared => Bool, :x => Float64], outputs = (:answer,), body = [
        Call(:i, FunctionCallee(:front, x -> x > 10 ? 2 : 1), :x), Call(:p, KernelCallee(at_index; want = :those), (:a, :a, :shared, :i)),
        Call(:answer, KernelCallee(summed; want = :total), (:p, :p, :i))])
    inputs = ([ones(2), ones(3)], true, 1.0)
    for to in (identity, a_card)
        @test_throws "`those` takes depends on the values it gets. Measure it with `storage_needed`" storage_bound(p, inputs...; to)
        @test floats(storage_needed(p, inputs...; to)) == 9
    end
end

@testset "comprehensions beside a step that can keep state allocate nothing: $want" for (k, want) in (
        (numbers, :scale), (written_out, :scale), (written_out, :drawn), (rows_written_out, :of_rows), (rows_written_out, :same_rows), (rows_written_out, :rows_inside))
    x = k === rows_written_out ? [[1.0, 2.0], [3.0, 4.0, 5.0]] : [1.0, 2.0, 3.0]
    p = beside_a_step([:x => typeof(x), :item => Int], KernelCallee(k; want), (:x, :i))
    m = prepare_nonallocating(p)
    @test m(x, 7) == interpret(p, x, 7)
    bytes(m, (x, 7))
    @test bytes(m, (x, 7)) == 0
    @test isempty(why(m))
end

end
