module ProcedureDeviceOneArrayTests

# A method copies each ordinary input. Code that asks whether two arrays are one array, or
# share memory, still gets Julia's answer, or the call is refused before its first step.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
import Enzyme
using Test

const PD = ProceduresDevice
const V = Vector{Float64}
const VV = Vector{V}

@traceable reads_type(x) = x[1] isa eltype(x) ? 1.0 : 0.0
same(q, d, y) = (d === y ? 2.0 : 3.0) * sum(q .* q)
other(q, d, y) = (d !== y ? 2.0 : 3.0) * sum(q .* q)
shares(q, d, y) = (Base.mightalias(d, y) ? 2.0 : 3.0) * sum(q .* q)
@kernel same_graph(q::V, d::V, y::V) = begin
    r::Float64 = (d === y ? 2.0 : 3.0) * sum(q .* q)
end
@kernel shares_graph(q::V, d::V, y::V) = begin
    r::Float64 = (Base.mightalias(d, y) ? 2.0 : 3.0) * sum(q .* q)
end
# This one needs Julia's own arrays.
@kernel typed_graph(q::V, d::V, y::V) = begin
    r::Float64 = (d === y ? 2.0 : 3.0) * sum(q .* q) * reads_type(d)
end
asks_nothing(q, d, y) = 3.0 * sum(q .* q) + 0.0 * sum(d .* y)
compares_others(q, d, y) = (typeof(d) === typeof(y) && y !== nothing && size(d) === size(y) ? 2.0 : 3.0) * sum(q .* q)

const steps = Ref(0)
count_step(x) = (steps[] += 1; first(x))
types_of(args) = map(x -> x isa Shared ? (x.array isa PD.FlatLists ? VV : typeof(x.array)) : typeof(x), args)
const NAMES = (:q, :d, :y, :z)
function procedure(types...; gradient = false, body = nothing)
    names = NAMES[1:length(types)]
    outputs = gradient ? (:value, :g) : (:value,)
    callee = External(:f; inputs = types, outputs = gradient ? (Float64, first(types)) : (Float64,))
    first_step = Call(:first, External(:step; inputs = (first(types),), outputs = (Float64,)), :q)
    Procedure(:asks; inputs = collect(Pair{Symbol,Any}, map(=>, names, types)), outputs,
        types = body === nothing || !any(s -> :u in Procedures.writes(s), body) ? (;) : (; u = V),
        body = something(body, [first_step, Call(outputs, callee, names)]))
end
bound(f) = (; step = count_step, f)
value(r) = r isa NamedTuple ? r.value : r
single(f, args...; gradient = f isa DeviceGradient) = prepare_nonallocating(procedure(types_of(args)...; gradient); externals = bound(f))
native(f::KernelCallee) = f.prepared
native(f::DeviceGradient) = (args...) -> f.density(args..., f.data...)
native(f) = f
plain(x) = x isa Shared ? PD._before_packing(x.array) : x
@noinline launched(m::M, numbers, results::R, inputs::I) where {M,R,I} = @allocated launch!(m, numbers, results, inputs)
# At the first call as at the next, and then without an allocation where `free`.
@noinline bytes(m::F, args::A) where {F,A} = @allocated m(args...)
function gives(m, f, args...; free = false)
    want = native(f)(map(plain, args)...)
    @test value(m(args...)) == want
    @test value(m(args...)) == want
    free && (bytes(m, args); @test bytes(m, args) == 0)
end
function refused(m, args...)
    for call in 1:2
        steps[] = 0
        @test_throws "another answer than Julia" m(args...)
        @test steps[] == 0
    end
end
function launched(f, slots, args...; example = args, gradient = f isa DeviceGradient, types = types_of(example))
    p = procedure(types...; gradient)
    storage = storage_needed(p, example...; externals = bound(f))
    @test all(last.(storage_bound(p, example...; externals = bound(f))) .>= last.(storage)) || gradient
    m = prepare_device(p, slots; storage, externals = bound(f))
    numbers, out = fill(-1, slots), fill(NaN, slots)
    results = gradient ? (out, fill(NaN, length(plain(first(example))), slots)) : (out,)
    launch!(m, numbers, results, args)
    @test numbers == zeros(slots)
    out
end

const q, d = [1.0, 0.5, 2.0], [1.0, 2.0, 3.0, 4.0]
const callees = (KernelCallee(same_graph), KernelCallee(shares_graph), KernelCallee(typed_graph), same, other, shares,
    DeviceGradient(same), DeviceGradient(other), DeviceGradient(shares))

@testset "one array for two inputs, and two arrays" begin
    for f in callees
        m = single(f, q, d, d)
        # The same method, in both orders.
        for y in (d, copy(d), d, d, copy(d))
            gives(m, f, q, d, y; free = !(f isa KernelCallee && f.prepared === callees[3].prepared))
        end
        gives(m, f, q, Shared(d), Shared(d))
        gives(m, f, q, Shared(d), Shared(copy(d)))
        whole = map(PD._whole, (q, d, d))
        want = native(f)(q, d, d)
        @test launched(f, 1, whole...; example = (q, d, d)) == [want]
        # The storage measured with one array is enough for two, and the other way round.
        two = map(PD._whole, (q, d, copy(d)))
        @test launched(f, 1, two...; example = (q, d, d)) == [native(f)(q, d, copy(d))]
        @test launched(f, 1, whole...; example = (q, d, copy(d))) == [want]
        @test launched(f, 3, Shared(q), Shared(d), Shared(d); example = (q, d, d)) == fill(want, 3)
        # One of the two shared and the other one not: two arrays in the slot.
        refused(m, q, d, Shared(d))
    end
end

@testset "three inputs" begin
    which(q, a, b, c) = ((a === b) + 2 * (b === c) + 4 * (a === c) + 1.0) * sum(q)
    for f in (which, DeviceGradient(which))
        m, e = single(f, q, d, d, d), copy(d)
        for args in ((d, d, d), (d, d, e), (d, e, e), (d, e, d), (d, e, copy(d)), (d, d, d))
            gives(m, f, q, args...; free = true)
        end
    end
end

@testset "another object in the same memory" begin
    # `===` says that these are two, `mightalias` that they share memory.
    y = vec(reshape(d, :, 1))
    @test y !== d && Base.mightalias(y, d)
    for f in callees
        m = single(f, q, d, y)
        asks_memory = any(g -> f === g, (callees[2], shares, callees[9]))
        asks_memory ? refused(m, q, d, y) : gives(m, f, q, d, y)
        gives(m, f, q, Shared(d), Shared(y))
    end
    for (f, x, y) in ((shares, d, reshape(d, 2, 2)), (shares, d, view(d, 2:3)), (shares, view(d, 1:3), view(d, 2:4)))
        refused(single(f, q, x, y), q, x, y)
        refused(single(DeviceGradient(f), q, x, y), q, x, y)
        gives(single(same, q, x, y), same, q, x, y)
    end
    gives(single(shares, q, view(d, 1:2), view(d, 3:4)), shares, q, view(d, 1:2), view(d, 3:4))
end

# What asks for the type of an array runs with Julia's own arrays, which takes a heap.
asks_types(f) = (f isa DeviceGradient ? f.density : f) === compares_others
@testset "code that compares no arrays is as before" begin
    for f in (asks_nothing, compares_others, DeviceGradient(asks_nothing), DeviceGradient(compares_others))
        p = procedure(V, V, V; gradient = f isa DeviceGradient)
        @test PD._compared(p, bound(f), (count_step, f)) === nothing
        @test prepare_nonallocating(p; externals = bound(f)).checks === ()
        @test !occursin(r"_check_copy|_is_one_input|_loaded_before", string(device_function(p)))
        gives(single(f, q, d, d), f, q, d, d; free = !asks_types(f))
    end
    sums(q, d, y) = sum(q .* q) * sum(d) * sum(y)
    for f in (sums, compares_others, DeviceGradient(sums), DeviceGradient(compares_others)), y in (reshape(d, 2, 2), view(d, 2:3))
        gives(single(f, q, d, y), f, q, d, y; free = !asks_types(f))
    end
end

const named = copy(d)
names_one(q, d, y) = (d === named ? 2.0 : 3.0) * (Base.mightalias(y, named) ? 5.0 : 7.0) * sum(q)
@testset "an array that the code holds or names" begin
    captures = let held = named; (q, d, y) -> (d === held ? 2.0 : 3.0) * sum(q); end
    for f in (names_one, captures, DeviceGradient(names_one), DeviceGradient(captures))
        m = single(f, q, d, d)
        refused(m, q, named, d)
        gives(m, f, q, d, copy(d); free = true)
        # Julia's code gets a `Shared` one as it is, so this runs on Julia's own arrays from the start.
        steps[] = 0
        @test value(m(q, Shared(named), d)) == native(f)(q, named, d)
        @test steps[] == 1
        @test occursin("gets it as `Shared`", string(m))
        for args in ((q, Shared(named), d), (q, Shared(d), d .+ 1), (q, d, d))
            gives(m, f, args...)
        end
        refused(m, q, named, d)
        p, inputs = procedure(V, V, V; gradient = f isa DeviceGradient), (q, Shared(named), d)
        @test_throws "needs Julia's own arrays (code that holds" storage_bound(p, inputs...; externals = bound(f))
        storage = storage_needed(p, inputs...; externals = bound(f))
        numbers, out, slopes = fill(-1, 2), fill(NaN, 2), fill(NaN, 3, 2)
        launch!(prepare_device(p, 2; storage, externals = bound(f)), numbers, f isa DeviceGradient ? (out, slopes) : (out,), ([q q], Shared(named), [d d]))
        @test numbers == [0, 0] && out == fill(native(f)(q, named, d), 2)
    end
    for f in (names_one, DeviceGradient(names_one))
        refused(single(f, q, d, d), q, d, named)
    end
    # Also for several slots, a later launch checks the inputs without an allocation. A kernel has its data in
    # a list like this one, which does not say what its arrays are.
    from_list = let held = AbstractArray[named, [1, 2]]; (q, d, y) -> (d === held[1] ? 2.0 : 3.0) * sum(q); end
    for f in (names_one, captures, from_list)
        m = single(f, q, d, d)
        gives(m, f, q, d, d; free = true)
        refused(m, q, named, d)
        p, inputs = procedure(V, V, V), ([q q], [d d], [d 2d])
        m = prepare_device(p, 2; storage = storage_needed(p, q, d, d; externals = bound(f)), externals = bound(f))
        numbers, results = fill(-1, 2), (fill(NaN, 2),)
        launch!(m, numbers, results, inputs)
        launched(m, numbers, results, inputs)
        @test launched(m, numbers, results, inputs) == 0
        @test numbers == [0, 0] && only(results) == fill(native(f)(q, d, d), 2)
    end
end

const named_range, named_view = 1:4, view(named, 2:3)
@testset "ranges, and views that the code holds" begin
    of_range(q, d, y) = (d === named_range ? 2.0 : 3.0) * sum(q)
    of_view(q, d, y) = (d === named_view ? 2.0 : 3.0) * sum(q)
    for wrap in (identity, DeviceGradient)
        m = single(wrap(same), q, 1:4, 1:4)
        # Two equal ranges are one in Julia, wherever they come from.
        gives(m, wrap(same), q, 1:4, 1:4)
        gives(m, wrap(same), q, 1:4, 1:5)
        refused(single(wrap(of_range), q, 1:4, d), q, 1:4, d)
        gives(single(wrap(of_range), q, 1:4, d), wrap(of_range), q, 1:3, d)
        refused(single(wrap(of_view), q, named_view, d), q, view(named, 2:3), d)
        gives(single(wrap(of_view), q, named_view, d), wrap(of_view), q, view(named, 1:3), d)
    end
end

@testset "arrays that the code makes itself" begin
    its_view(q, d, y) = (Base.mightalias(d, view(d, 1:2)) ? 2.0 : 3.0) * sum(q)
    two_views(q, d, y) = (Base.mightalias(view(d, 1:2), view(d, 3:4)) ? 2.0 : 3.0) * (Base.mightalias(view(d, 1:2), view(d, 2:4)) ? 5.0 : 7.0) * sum(q)
    its_copy(q, d, y) = (d === copy(d) ? 2.0 : 3.0) * (d === d ? 5.0 : 7.0) * sum(q)
    for f in (its_view, two_views, its_copy), wrap in (identity, DeviceGradient)
        m = single(wrap(f), q, d, d .+ 1)
        gives(m, wrap(f), q, d, d .+ 1)
        gives(m, wrap(f), q, Shared(d), Shared(d .+ 1))
    end
end

# A `Shared` array can be another object in the slot, and still says which memory it reads.
@testset "a shared array that the code names" begin
    shares_it(q, d, y) = (Base.mightalias(d, named) ? 2.0 : 3.0) * sum(q)
    for wrap in (identity, DeviceGradient)
        m = single(wrap(shares_it), q, d, d)
        gives(m, wrap(shares_it), q, Shared(named), Shared(d))
        gives(m, wrap(shares_it), q, Shared(d), Shared(named))
        refused(m, q, named, d)
    end
end

@testset "the array that a derivative is taken in" begin
    asks(q, d, y) = (q === d ? 2.0 : 3.0) * sum(q .* q)
    f = DeviceGradient(asks)
    m = single(f, q, q, d)
    refused(m, q, q, d)
    refused(m, q, Shared(q), d)
    gives(m, f, q, copy(q), d)
end

@testset "a list" begin
    twice(q, rows) = (rows[1] === rows[2] ? 2.0 : 3.0) * sum(q)
    within(q, rows, y) = (any(x -> x === y, rows) ? 2.0 : 3.0) * sum(q)
    overlap(q, rows) = (Base.mightalias(rows[1], rows[2]) ? 2.0 : 3.0) * sum(q)
    for wrap in (identity, DeviceGradient), given in (identity, Shared)
        f = wrap(twice)
        m = single(f, q, [d, copy(d)])
        refused(m, q, given([d, d]))
        gives(m, f, q, given([d, copy(d)]))
        g = wrap(within)
        n = single(g, q, [d, d .+ 1], d)
        refused(n, q, given([d, d .+ 1]), d)
        gives(n, g, q, given([d, d .+ 1]), copy(d))
        # Nothing asks here.
        h = wrap((q, rows) -> sum(q) * sum(rows[1]) * sum(rows[2]))
        gives(single(h, q, [d, d]), h, q, given([d, d]))
    end
    pair = (q, k) -> (k[1] === k[2] ? 2.0 : 3.0) * sum(q)
    refused(single(pair, q, (d, d)), q, (d, d))
    gives(single(pair, q, (d, d)), pair, q, (d, copy(d)))
    rows = [view(d, 1:2), view(d, 2:3)]
    @test PD._has_twice(rows, Val(true)) && !PD._has_twice(rows, Val(false))
    @test !PD._has_twice([view(d, 1:2), view(d, 3:4)], Val(true))
    @test !PD._has_twice([1:3, 1:3], Val(true))
end

# Slots that differ in what they are given.
@testset "one slot of several" begin
    twice(q, rows) = (rows[1] === rows[2] ? 2.0 : 3.0) * sum(q)
    e = copy(d)
    run(lists, f = twice) = launched(f, 2, Shared(q), SlotLists(lists); example = (q, [d, e]))
    # An array that two slots share is in each of them only once.
    @test run([[d, e], [d, e]]) == fill(twice(q, [d, e]), 2)
    @test_throws "another answer than Julia" run([[d, e], [d, d]])
    @test run([[d, e], [d, d]], (q, rows) -> sum(q) + sum(rows[1] .* rows[2])) == fill(sum(q) + sum(d .* d), 2)
    M = [1.0 2.0 3.0; 4.0 5.0 6.0]
    columns(f, D, Y) = launched(f, 2, Shared(q), D, Y; example = (q, M[:, 1], M[:, 2]))
    @test columns(same, M[:, 1:2], M[:, 1:2]) == fill(same(q, 1, 2), 2)
    @test columns(shares, view(M, :, 1:2), view(M, :, 2:3)) == fill(same(q, 1, 2), 2)
    @test_throws "another answer than Julia" columns(shares, view(M, :, [1, 2]), view(M, :, [1, 3]))
    @test columns(same, view(M, :, [1, 2]), view(M, :, [1, 3])) == fill(same(q, 1, 2), 2)
end

# The write is seen in the other argument, as in Julia, and not in the caller's array.
@testset "a callee that writes into one of the two" begin
    writes(q, d, y) = (d[1] = 10.0; (d === y ? 2.0 : 3.0) * sum(y) * sum(q))
    for y in (d, copy(d))
        p = procedure(V, V, V)
        m = prepare_nonallocating(p; externals = bound(writes))
        want = (x = copy(d); writes(q, x, y === d ? x : copy(y)))
        for call in 1:2
            @test m(q, d, y) == want && d == y == [1.0, 2.0, 3.0, 4.0]
        end
    end
end

@testset "through the steps of the method" begin
    call(names...) = Call((:value,), External(:f; inputs = (V, V, V), outputs = (Float64,)), names)
    for body in ([Assign(:u, :d), call(:q, :u, :y)], [Assign((:d, :y), (:y, :d)), call(:q, :d, :y)], [Copy(:u, :d), call(:q, :u, :y)])
        p = procedure(V, V, V; body)
        for f in (same, KernelCallee(same_graph), KernelCallee(typed_graph)), y in (d, copy(d))
            want = interpret(p, q, d, y; externals = bound(native(f)))
            got = try prepare_nonallocating(p; externals = bound(f))(q, d, y) catch e; e end
            @test got == want || y === d && got isa ProcedureError && occursin("another answer than Julia", sprint(showerror, got))
        end
    end
end

# Where a branch or a loop can assign an input, the slot has a copy of a `Shared` one, too.
@testset "through a branch or a loop" begin
    asks(a, b) = Call((:value,), External(:f; inputs = (V, V, V), outputs = (Float64,)), (:q, a, b))
    makes(out, f = x -> 2 .* x, from = :d) = Call((out,), FunctionCallee(:makes, f), (from,))
    positive = Call((:ok,), FunctionCallee(:positive, q -> q[1] > 0), (:q,))
    method(body...) = Procedure(:joins; inputs = [:q => V, :d => V, :y => V, :n => Int], outputs = (:value,),
        types = NamedTuple(n => V for n in (:u, :w) if any(s -> n in Procedures.writes(s), body)), body = collect(Step, body))
    y = copy(d)
    for body in ((positive, If(:ok, [Assign(:u, :d)], [Assign(:u, :y)]), asks(:d, :u)),
                 (makes(:u), Repeat(:n, [Assign(:u, :d)]), asks(:d, :u)),
                 (makes(:u), Repeat(:n, [makes(:u, identity)]), asks(:d, :u)),
                 (makes(:u), Assign(:w, :u), Repeat(:n, [makes(:u), Assign((:u, :w), (:w, :u))]), asks(:u, :w)),
                 (Repeat(:n, [Assign(:y, :d)]), asks(:d, :y)))
        for f in (same, shares, KernelCallee(same_graph), KernelCallee(typed_graph)), p in (method(body...), update_in_place(method(body...))), n in (0, 2)
            want = interpret(p, q, d, y, n; externals = (; f = native(f)))
            m = prepare_nonallocating(p; externals = (; f))
            inputs = (q, Shared(d), y, n)
            @test m(q, d, y, n) == m(inputs...) == want
            storage = storage_needed(p, inputs...; externals = (; f))
            @test all(last.(storage_bound(p, inputs...; externals = (; f))) .>= last.(storage))
            numbers, out = fill(-1, 2), fill(NaN, 2)
            launch!(prepare_device(p, 2; storage, externals = (; f)), numbers, (out,), ([q q], Shared(d), [y y], n))
            @test numbers == [0, 0] && out == [want, want]
        end
    end
    # Two `Shared` inputs that are one array no longer are for the slot.
    p = method(makes(:u), Repeat(:n, [Assign(:u, :y)]), asks(:d, :u))
    m = prepare_nonallocating(p; externals = (; f = same))
    @test m(q, d, d, 2) == 2sum(abs2, q)
    @test m(q, Shared(d), Shared(y), 2) == 3sum(abs2, q)
    @test_throws "another answer than Julia" m(q, Shared(d), Shared(d), 2)
end

# A cut method keeps what it assigns between two entries, each in a place of its own.
const H = [1.0, 2.0]
gives_named(x) = H
is_named(q, a, b) = (a === H ? 2.0 : 3.0) * sum(q .* q)
twice(x) = 2 .* x
@testset "arrays that a cut method keeps over a call" begin
    slope = External(:slope; inputs = (V,), outputs = (V,))
    call(out) = Call((out,), slope, (:q,))
    asks(a, b) = Call((:r,), External(:f; inputs = (V, V, V), outputs = (Float64,)), (:q, a, b))
    makes(out, f = twice, from = :d) = Call((out,), FunctionCallee(nameof(f), f), (from,))
    cut(body...) = cut_at(Procedure(:cuts; inputs = [:q => V, :d => V, :y => V], outputs = (:r,),
        types = NamedTuple(n => V for n in (:u, :w) if any(s -> n in Procedures.writes(s), body)), body = collect(Step, body)), :slope)
    supply!((to,), (at,), waiting) = (to .= .-at)
    at = [1.0, 2.0]
    prepared(c, f, d, y) = prepare_device(c, 2, x -> -x, at, d, y; externals = (; f))
    function launched(m, d, y)
        slots = IdDict(x => [x x] for x in (d, y))
        numbers, out = fill(-1, 2), fill(NaN, 2)
        launch!(m, supply!, numbers, (out,), ([at at], slots[d], slots[y]))
        @test numbers == [0, 0]
        @test out[1] == out[2]
        out[1]
    end
    d, y = [1.0, 2.0], [1.0, 2.0]
    @testset "$f" for f in (same, shares)
        # Julia's answer, as far as the method is not cut between the two.
        for (body, one) in ((makes(:u), makes(:w), call(:g), asks(:u, :w)) => false,
                            (Assign(:u, :d), asks(:d, :u), call(:g)) => true,
                            (call(:g), Assign(:u, :g), asks(:g, :u)) => true,
                            (call(:g), asks(:d, :g)) => false)
            @test launched(prepared(cut(body...), f, d, y), d, y) == (one ? 10.0 : 15.0)
        end
        m = prepared(cut(call(:g), asks(:d, :y)), f, d, y)
        @test launched(m, d, y) == 15.0
        @test launched(m, d, d) == 10.0
        for body in ((Assign(:u, :d), call(:g), asks(:d, :u)), (makes(:u), Assign(:w, :u), call(:g), asks(:u, :w)),
                     (call(:g), Assign(:u, :g), call(:w), asks(:g, :u)))
            @test_throws "A cut method keeps" prepared(cut(body...), f, d, y)
        end
        # An input that a later step assigns has such a place from the start.
        later = cut(call(:g), asks(:d, :y), makes(:y), call(:w), makes(:t, sum, :y))
        @test_throws "another answer than Julia" prepared(later, f, d, d)
        m = prepared(later, f, d, y)
        @test launched(m, d, y) == 15.0
        @test_throws "another answer than Julia" launched(m, d, d)
        # Only the slot in which they are one fails.
        c = cut(makes(:u), makes(:ok, x -> x[1] > 1.5, :q), If(:ok, [Assign(:u, :d)], Step[]), call(:g), asks(:d, :u))
        m = prepared(c, f, d, y)
        numbers, out = fill(-1, 2), fill(NaN, 2)
        launch!(m, supply!, numbers, (out,), ([1.0 2.0; 2.0 2.0], [d d], [y y]))
        @test numbers[1] == 0 && out[1] == 15.0
        @test occursin("A cut method keeps", error_sites(m.cut.procedure)[numbers[2]].message) && isnan(out[2])
    end
    named = (makes(:u, gives_named), call(:g), asks(:u, :d))
    @test_throws "A cut method keeps" prepared(cut(named...), is_named, d, y)
    @test launched(prepared(cut(makes(:u), call(:g), asks(:u, :d)), is_named, d, y), d, y) == 15.0
end

end
