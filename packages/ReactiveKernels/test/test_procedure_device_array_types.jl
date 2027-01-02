module ProcedureDeviceArrayTypeTests

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using LinearAlgebra: Symmetric, ldiv!, lmul!, mul!, transpose!
using SparseArrays: sparse
using Statistics
using Test

const V = Vector{Float64}
const Q = [1.0 2.0 3.0; 4.0 5.0 6.0]
const columns = [(collect(q),) for q in eachcol(Q)]

@noinline bytes(m::F, inputs::I) where {F,I} = @allocated m(inputs...)
@noinline launch_bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)

function check(k, want, items = columns, batch = (Q,); bound = (;), in_storage = false, on_julias = false)
    first_item = first(items)
    names = ntuple(i -> Symbol(:arg, i), length(first_item))
    callee = KernelCallee(k; want, bound)
    p = Procedure(:evaluate; inputs = [n => typeof(x) for (n, x) in zip(names, first_item)],
        outputs = (:out,), types = (; out = Float64), body = [Call(:out, callee, names)])
    expected = [interpret(p, item...) for item in items]
    one = prepare_nonallocating(p)
    for (item, value) in zip(items, expected)
        @test one(item...) ≈ value
    end
    on_julias && @test occursin("Julia's own arrays", string(one))
    if in_storage
        bytes(one, first_item)
        @test bytes(one, first_item) == 0
    end
    n = length(items)
    many = prepare_device(p, n; storage = storage_needed(p, first_item...))
    numbers, results = fill(-1, n), (fill(NaN, n),)
    launch!(many, numbers, results, batch)
    on_julias && @test !isempty(ProceduresDevice._whys(many.callees, many.later))
    @test all(iszero, numbers)
    @test only(results) ≈ expected
    if in_storage
        launch_bytes(many, numbers, results, batch)
        @test launch_bytes(many, numbers, results, batch) == 0
    end
    expected
end

function ordered(v::V)
    s = 0.0
    for e in v
        s = 2s + e
    end
    s
end
ordered(v::AbstractVector) = -sum(v)
inspects(v::V) = typeof(v) === V ? sum(v) : -1.0
inspects(v::AbstractVector) = -sum(v)
low_rank(v) = v isa AbstractVecOrMat ? 1.0 : -1.0
@kernel specialized(q) = begin
    given::Float64 = ordered(q)
    made::Float64 = ordered(2 .* q)
    inspected::Float64 = inspects(q)
    rank::Float64 = low_rank(q)
end
@kernel choose_array(q, on) = begin
    out::Float64 = on ? ordered(2 .* q) : ordered(q)
end

@testset "A concrete method sees the array Julia would pass" begin
    @test check(specialized, :given; in_storage = true) == [6, 9, 12]
    @test check(specialized, :made; in_storage = true) == [12, 18, 24]
    @test check(specialized, :inspected; on_julias = true) == [5, 7, 9]
    v = view(Q, :, 1)
    for batch in (fill(v, 3), Shared(v)), want in (:given, :inspected)
        @test check(specialized, want, fill((v,), 3), (batch,)) == fill(-5, 3)
    end
    @test check(choose_array, :out, [(v, true), (v, false)], (Shared(v), [true, false])) == [12, -5]
    @test check(choose_array, :out, [(v, false), (v, true)], (Shared(v), [false, true])) == [-5, 12]
    for a in (Q[:, 1], Q, reshape(Q, 2, 1, 3))
        @test check(specialized, :rank, fill((a,), 3), (Shared(a),); in_storage = true) ==
            fill(ndims(a) == 3 ? -1 : 1, 3)
    end
end

isvec(x) = typeof(x) == Vector{Float64}
isvec2(x) = isvec(x)
kind(x::Vector) = 1.0
kind(x) = -1.0
what(x) = typeof(x)
scalar(x::T) where T = T === Float64 ? x : -x
typed(x::AbstractVector{T}) where T = sum(x; init = zero(T))
entries(x::T) where T = sum(x) + zero(eltype(T))
@traceable asks(x) = x isa Vector ? sum(x) : -1.0
@traceable positional(x, k = 2.0) = x isa Vector ? k : -1.0
@traceable keyword(x; k = 1.0) = x isa Vector ? k : -1.0
@traceable default(x, s = x isa Vector ? 1.0 : 2.0) = s + sum(x)
@traceable same(x::A, y::B) where {A,B} = A == B ? 1.0 : -1.0
@traceable accepts(x::A, y) where {A<:AbstractVector} = y isa A ? 1.0 : -1.0
macro isvector(x)
    :($(esc(x)) isa Vector)
end
@traceable expanded(x) = @isvector(x) ? sum(x) : -1.0
@kernel calls_asks(q::V) = begin; out::Float64 = asks(q); end
const kernels = (KernelCallee(calls_asks).prepared,)
@kernel calls(q::V) = begin
    plain::Float64 = isvec(q) ? 1.0 : -1.0
    nested::Float64 = isvec2(q) ? 1.0 : -1.0
    dispatch::Float64 = kind(q)
    made::Float64 = kind(2 .* q)
    mapped::Float64 = sum(map(x -> isvec(q) ? x : -x, q))
    held::Float64 = kernels[1](q)
    by_position::Float64 = positional(q)
    by_keyword::Float64 = keyword(q)
    in_default::Float64 = default(q)
    pipe::Float64 = q |> asks
    composed::Float64 = (asks ∘ identity)(q)
    named::Float64 = (; f = asks).f(q)
    latest::Float64 = Base.invokelatest(asks, q)
    in_macro::Float64 = @isvector(q) ? sum(q) : -1.0
    in_function::Float64 = expanded(q)
    numeric::Float64 = scalar(q[1]) + sum(map(scalar, q)) + typed(q) + entries(q)
end
@kernel compares(q::V, data::V) = begin
    types::Float64 = what(q) == what(data) ? 1.0 : -1.0
    parameters::Float64 = same(q, data)
    test::Float64 = accepts(q, data)
end

struct Holder
    field::Any
end
const held = Holder(isvec)
const closed = let f = isvec; x -> f(x) end
const reassigned = let
    f = nothing
    call = x -> f(x)
    f = isvec
    call
end
const closed_field = let data = held; x -> data.field(x) end
const closed_sum = let f = x -> sum(abs2, x); x -> f(x) end
@kernel captured_function(q::V) = begin
    field::Float64 = held.field(q) ? 1.0 : -1.0
    captured::Float64 = closed(q) ? 1.0 : -1.0
    boxed::Float64 = reassigned(q) ? 1.0 : -1.0
    record::Float64 = closed_field(q) ? 1.0 : -1.0
    total::Float64 = closed_sum(q)
end
@kernel with_function(q::V, f) = begin; out::Float64 = f(q) ? 1.0 : -1.0; end
@kernel with_field(q::V, f) = begin; out::Float64 = f.field(q) ? 1.0 : -1.0; end
@kernel reduction(q::V, f) = begin; out::Float64 = f(q); end

# `@deprecate` writes `Core.Typeof(spread)` for its warning: the type of a function, not of an array.
spread(v::AbstractArray{<:Number}) = maximum(v) - minimum(v)
@deprecate spread(a::Real, b::Real) abs(a - b) false
named_type(v) = typeof(spread) === typeof(sum) ? -1.0 : sum(v)
both_types(v) = typeof(spread) === typeof(v) ? -1.0 : sum(v)
# This global can hold an array by the time the code runs.
exchanged = spread
changing_type(v) = typeof(exchanged) === typeof(sum) ? -1.0 : sum(v)
@kernel deprecated_method(q) = begin
    spreads::Float64 = spread(2 .* q)
    named::Float64 = named_type(2 .* q)
    both::Float64 = both_types(2 .* q)
end

@testset "The type of a function by its name is no question about an array" begin
    asks(f) = ReactiveKernels._lowered_asks(f, IdDict{Any,Any}())
    @test !asks(spread) && !asks(named_type) && asks(both_types) && asks(changing_type)
    # Such a test keeps its answer where Julia names the type in a statement of its own.
    @test !asks(low_rank) && asks(inspects)
    @test check(deprecated_method, :spreads; in_storage = true) == [6, 6, 6]
    @test check(deprecated_method, :named; in_storage = true) == [10, 14, 18]
    @test check(deprecated_method, :both; on_julias = true) == [10, 14, 18]
end

# What a function does in a closure or a callable struct that it makes is part of what it does.
struct CallsType{A}; held::A; end
(f::CallsType)(v) = f.held isa Vector ? v * f.held[1] : -1.0
struct CallsEntry{A}; held::A; end
(f::CallsEntry)(v) = v * f.held[1]
struct CallsGiven <: Function end
(::CallsGiven)(a) = a isa Vector ? a[1] : -1.0
by_type(a) = a isa Vector ? 1.0 : -1.0
type_in_map(x, a) = sum(map(v -> typeof(a) === V ? v * a[1] : -1.0, x))
isa_in_map(x, a) = sum(map(v -> a isa Vector ? v * a[1] : -1.0, x))
in_comprehension(x, a) = sum([a isa Vector ? v * a[1] : -1.0 for v in x])
in_generator(x, a) = sum(a isa Vector ? v * a[1] : -1.0 for v in x)
in_closure_of_closure(x, a) = sum(map(v -> sum(map(w -> a isa Vector ? w * a[1] : -1.0, x)), x))
in_helper_of_closure(x, a) = sum(map(v -> v * by_type(a), x))
in_struct(x, a) = sum(map(CallsType(a), x))
of_argument(x, a) = sum(map(b -> b isa Vector ? b[1] : -1.0, (a, x)))
of_struct_argument(x, a) = sum(map(CallsGiven(), (a, x)))
entry_in_closure(x, a) = sum(v -> v * a[1], x)
entry_in_struct(x, a) = sum(CallsEntry(a), x)
two_entries_in_closure(x, a) = sum(v -> v * a[1] + x[2], x)
@kernel asks_in_closures(q) = begin
    twice = 2 .* q
    typed::Float64 = type_in_map(q, twice)
    tested::Float64 = isa_in_map(q, twice)
    listed::Float64 = in_comprehension(q, twice)
    generated::Float64 = in_generator(q, twice)
    nested::Float64 = in_closure_of_closure(q, twice)
    helped::Float64 = in_helper_of_closure(q, twice)
    struck::Float64 = in_struct(q, twice)
    given::Float64 = of_argument(q, twice)
    given_struct::Float64 = of_struct_argument(q, twice)
end
@kernel reads_in_closures(q) = begin
    twice = 2 .* q
    entry::Float64 = entry_in_closure(q, twice)
    struck::Float64 = entry_in_struct(q, twice)
    two::Float64 = two_entries_in_closure(q, twice)
end
# A struct of someone's own holds the array, and what it does with it depends on the array's type: by a
# type parameter, by the method that is called, or in a method on a function of Julia.
struct ByParameter{A}; held::A; end
(f::ByParameter{A})(v) where {A} = A === V ? v * f.held[1] : -1.0
struct ByMethod{A}; held::A; end
(f::ByMethod{<:Vector})(v) = v * f.held[1]
(f::ByMethod)(v) = -1.0
struct OfJulia{A}; held::A; end
first_held(k::OfJulia) = k.held isa Vector ? k.held[1] : -1.0
Base.:*(x::Float64, k::OfJulia) = k.held isa Vector ? x * k.held[1] : -1.0
Base.sum(k::OfJulia) = k.held isa Vector ? sum(k.held) : -1.0
Base.getindex(k::OfJulia, i) = k.held isa Vector ? k.held[i] : -1.0
Base.iterate(k::OfJulia, state = 1) = state > 1 ? nothing : (first_held(k), 2)
Base.length(k::OfJulia) = 1
Base.length(k::OfJulia{V}) = 7
parameter_of(k::OfJulia{A}, v) where {A} = A === V ? v * k.held[1] : -1.0
module Other
struct AddsHeld{A} <: Number; c::A; end
Base.:+(x::Float64, n::AddsHeld) = n.c isa Vector ? x + n.c[1] : -1.0
Base.:+(n::AddsHeld, x::Float64) = x + n
end
by_parameter(x, a) = sum(v -> ByParameter(a)(v), x)
by_method(x, a) = sum(v -> ByMethod(a)(v), x)
by_operator(x, a) = sum(v -> v * OfJulia(a), x)
by_sum(x, a) = sum(v -> v * sum(OfJulia(a)), x)
by_index(x, a) = sum(v -> v * OfJulia(a)[1], x)
by_iteration(x, a) = sum(v -> v * first(OfJulia(a)), x)
by_given_parameter(x, a) = sum(v -> parameter_of(OfJulia(a), v), x)
by_number(x, a) = sum(v -> v + Other.AddsHeld(a), x)
by_forwarding(x, a) = sum(v -> Other.AddsHeld(a) + v, x)
by_captured(x, a) = (k = OfJulia(a); sum(v -> v * k, x))
by_captured_parameter(x, a) = (k = ByParameter(a); sum(v -> k(v), x))
@kernel holds_in_closures(q) = begin
    twice = 2 .* q
    parameter::Float64 = by_parameter(q, twice)
    method::Float64 = by_method(q, twice)
    operator::Float64 = by_operator(q, twice)
    summed::Float64 = by_sum(q, twice)
    indexed::Float64 = by_index(q, twice)
    iterated::Float64 = by_iteration(q, twice)
    given_parameter::Float64 = by_given_parameter(q, twice)
    number::Float64 = by_number(q, twice)
    forwarded::Float64 = by_forwarding(q, twice)
    captured::Float64 = by_captured(q, twice)
    captured_parameter::Float64 = by_captured_parameter(q, twice)
end
escaping(x, a) = v -> v * a[1]
explicit_type(x, a) = sum(v -> v * a[1], x) + (Core.typeof(a) === V ? 0.0 : -1.0)
captures_twice(x, a) = (f = v -> v * a[1]; (sum(f, x), f))
captures_count(x, a) = sum(v -> (a[] += 1; v), x)
recursive_read(x, a, n) = n == 0 ? x[1] : sum(v -> v * recursive_read(x, a, n - 1), a)
struct Counted{A}; held::A; end
const counted_reads = Ref(0)
Base.:*(v::Float64, h::Counted) = (counted_reads[] += 1; v * h.held[1])
counts_held(x, a) = sum(v -> v * Counted(a), x)
@testset "A question in a closure or a callable struct that a function makes" begin
    asks(f) = ReactiveKernels._lowered_asks(f, IdDict{Any,Any}())
    for f in (type_in_map, isa_in_map, in_comprehension, in_generator, in_closure_of_closure, in_helper_of_closure, in_struct, of_argument, of_struct_argument)
        @test asks(f)
    end
    for want in asks_in_closures.want_names
        want === :twice || @test all(>(0), check(asks_in_closures, want; on_julias = true))
    end
    @test !any(asks, (entry_in_struct, entry_in_closure, two_entries_in_closure, recursive_read))
    @test asks(explicit_type)
    VERSION < v"1.11" && @test all(asks, (escaping, captures_twice, captures_count, counts_held))
    for want in reads_in_closures.want_names
        want === :twice || check(reads_in_closures, want; in_storage = true)
    end
end
@testset "Statistics is Julia's own library, also from the registry" begin
    @test ReactiveKernels._julia_own_module(Statistics) && ReactiveKernels._record_julia_module(Statistics)
    @test !any(ReactiveKernels._user_function, (quantile, median, mean))
    @test !ReactiveKernels._julia_own_module(@__MODULE__) && !ReactiveKernels._julia_own_module(ReactiveKernels)
end

@testset "Plain functions, defaults and functions passed as values" begin
    for want in calls.want_names
        check(calls, want; in_storage = want === :numeric)
    end
    data = [0.5, 1.5]
    for want in compares.want_names
        check(compares, want, [(q, data) for (q,) in columns], (Q, Shared(data)); in_storage = want === :parameters)
    end
    for want in captured_function.want_names
        check(captured_function, want; in_storage = want === :total)
    end
    for f in (reassigned, closed_field)
        check(with_function, :out, [(q, f) for (q,) in columns], (Q, f))
    end
    for f in (isvec, x -> typeof(x) == Vector{Float64}, let T = V; x -> typeof(x) == T end)
        check(with_function, :out; bound = (; f))
        check(with_function, :out, [(q, f) for (q,) in columns], (Q, f))
        for held in ((; field = f), Holder(f))
            check(with_field, :out; bound = (; f = held))
        end
    end
    for f in (x -> sum(abs2, x), x -> sum(map(exp, x)), let a = 2.0; x -> a * sum(abs2, x) end)
        check(reduction, :out; bound = (; f), in_storage = true)
        check(reduction, :out, [(q, f) for (q,) in columns], (Q, f); in_storage = true)
    end
end

safe(f, q) = try f(q) catch; NaN end
function boxed(x)
    q = nothing
    f = () -> q
    q = x
    f
end
@kernel field_type(x) = begin; out::Float64 = x.field isa Vector ? sum(x.field) : -1.0; end
@kernel captured_type(x) = begin; out::Float64 = x() isa Vector ? sum(x()) : -1.0; end
@kernel vector_type(x) = begin; out::Float64 = x isa Vector ? sum(x) : -1.0; end
const children = map(k -> Ref{Any}(KernelCallee(k).prepared), (field_type, captured_type, vector_type, calls_asks))
@kernel indirect(q) = begin
    caught::Float64 = safe(children[3][], q)
    field::Float64 = children[1][](Holder(q))
    captured::Float64 = children[2][](boxed(q))
    marked::Float64 = children[4][](q)
    hidden::Float64 = children[3][](q)
end

view_kind(x::SubArray) = sum(x)
view_kind(x) = -sum(x)
@kernel array_type(x) = begin; out = x isa Array ? sum(x) : -sum(x); end
@kernel direct(q) = begin
    child::Float64 = array_type(q)
    vector::Float64 = vector_type(q)
    dispatch::Float64 = view_kind(q)
    total::Float64 = sum(abs2, q)
end
@testset "Indirect calls and the caller's array" begin
    for want in indirect.want_names
        @test check(indirect, want) == [5.0, 7.0, 9.0]
    end
    v = view([1.0, 2.0, 3.0, 4.0], 1:3)
    check(indirect, :hidden, fill((v,), 3), (fill(v, 3),))
    check(direct, :vector, fill((v,), 3), (fill(v, 3),))
    check(direct, :dispatch, fill((v,), 3), (fill(v, 3),))
    for a in (v, Symmetric([1.0 2.0; 2.0 4.0]), 1.0:3.0, sparse([1.0 2.0; 0.0 4.0]))
        for want in (:child, :total)
            check(direct, want, fill((a,), 3), (fill(a, 3),); in_storage = want === :total)
        end
    end
end

const ticks = Ref(0)
@noinline tick_once(x) = (ticks[] += 1; x)
const captured_ticks, tick_closure = let n = Ref(0)
    n, x -> (n[] += 1; x)
end
global_ticks::Int = 0
@noinline tick_global(x) = (global global_ticks += 1; x)
@kernel counted(q::V) = begin
    global_count::Float64 = begin
        z = tick_once(2.0) .* q
        isvec(z) ? sum(z) : -1.0
    end
    closure_count::Float64 = begin
        z = tick_closure(2.0) .* q
        children[3][](z)
    end
    assigned_count::Float64 = begin
        z = tick_global(2.0) .* q
        isvec(z) ? sum(z) : -1.0
    end
end

@testset "A step that keeps state runs once per item in either order" begin
    # A global that the function assigns to.
    p = Procedure(:state; inputs = [:q => V], outputs = (:out,), types = (; out = Float64),
        body = [Call(:out, KernelCallee(counted; want = :assigned_count), (:q,))])
    one, before = prepare_nonallocating(p), global_ticks
    for i in 1:2
        @test one(Q[:, 1]) == 10.0 && global_ticks == before + i
    end
    for (want, count) in ((:global_count, ticks), (:closure_count, captured_ticks))
        p = Procedure(:state; inputs = [:q => V], outputs = (:out,), types = (; out = Float64),
            body = [Call(:out, KernelCallee(counted; want), (:q,))])
        one = prepare_nonallocating(p)
        count[] = 0
        for i in 1:2
            @test one(Q[:, 1]) == 10.0 && count[] == i
        end
        many = prepare_device(p, 3; storage = storage_needed(p, Q[:, 1]))
        numbers, results = fill(-1, 3), (zeros(3),)
        count[] = 0
        for i in 1:2
            launch!(many, numbers, results, (Q,))
            @test all(iszero, numbers) && count[] == 3i
            @test only(results) == [10, 14, 18]
        end
    end
    for (k, want) in ((calls, :plain), (indirect, :caught), (indirect, :marked),
            (specialized, :given), (specialized, :inspected)), before in (true, false)
        count = Ref(0)
        tick = FunctionCallee(:tick, x -> (count[] += 1; x + count[]))
        steps = [Call(:n, tick, (:x,)), Call(:value, KernelCallee(k; want), (:q,))]
        p = Procedure(:state; inputs = [:q => V, :x => Float64], outputs = (:n, :value),
            types = (; n = Float64, value = Float64), body = before ? steps : reverse(steps))
        q = Q[:, 1]
        expected = want === :plain ? ones(3) : want === :given ? [6.0, 9.0, 12.0] : [5.0, 7.0, 9.0]
        one = prepare_nonallocating(p)
        count[] = 0
        for i in 1:2
            result = one(q, 0.0)
            @test result.n == count[] == i
            @test result.value == first(expected)
        end
        many = prepare_device(p, 3; storage = storage_needed(p, q, 0.0))
        numbers, results = fill(-1, 3), (zeros(3), zeros(3))
        count[] = 0
        for i in 1:2
            launch!(many, numbers, results, (Q, 0.0))
            @test all(iszero, numbers) && count[] == 3i
            @test first(results) == (3i-2):3i
            @test last(results) == expected
        end
    end
end

@testset "An owned input whose type a kernel inspects" begin
    v, w = view(Q, :, 1), view(Q, :, 2)
    p = Procedure(:joined; inputs = [:q => typeof(v), :other => typeof(w), :on => Bool],
        outputs = (:out,), types = (; out = Float64),
        body = [If(:on, [Assign(:q, :other)]), Call(:out, KernelCallee(direct; want = :child), (:q,))])
    @test interpret(p, v, w, false) == -5.0
    @test_throws "input `q`" prepare_nonallocating(p)(v, w, false)
    @test_throws "input `q`" storage_needed(p, v, w, false)
    m = prepare_device(p, 2; storage = [T => 64 for T in ProceduresDevice.storage_types(p)])
    numbers, out, flags = fill(-1, 2), fill(NaN, 2), [false, true]
    @test_throws "input `q`" launch!(m, numbers, (out,), (Shared(v), Shared(w), flags))
    @test_throws "input `q`" launch!(m, numbers, (out,), (Shared(v), fill(w, 2), flags))
    @test_throws "input `other`" launch!(m, numbers, (out,), (fill(v, 2), Shared(w), flags))
    @test all(isnan, out)
    launch!(m, numbers, (out,), (fill(v, 2), fill(w, 2), flags))
    @test all(iszero, numbers) && out == [-5, -7]
    # A call can pass a shared view through to the same assignment. Check
    # before the first step, even when the first slot skips that branch.
    count = Ref(0)
    tick = FunctionCallee(:tick, x -> (count[] += 1; x))
    function through(f, T)
        next = Procedure(:through; inputs = [:q => T, :other => typeof(w), :on => Bool],
            outputs = (:out,), types = (; out = Float64, flag = Bool),
            body = [Call(:flag, tick, (:on,)), If(:flag, [Call(:q, FunctionCallee(:f, f), (:other,))]),
                Call(:out, KernelCallee(direct; want = :child), (:q,))])
        prepare_device(next, 2; storage = [T => 64 for T in ProceduresDevice.storage_types(next)])
    end
    m = through(identity, typeof(v))
    @test_throws "input `other`" launch!(m, numbers, (out,), (fill(v, 2), Shared(w), flags))
    @test count[] == 0
    m = through(copy, V)
    launch!(m, numbers, (out,), (Shared(Q[:, 1]), Shared(w), flags))
    @test all(iszero, numbers) && out == [5, 7] && count[] == 2
    # This time the question is about a separate array.
    separate = Procedure(:separate; inputs = [:q => typeof(v), :other => typeof(w), :r => V, :on => Bool],
        outputs = (:total, :out), types = (; total = Float64, out = Float64),
        body = [If(:on, [Assign(:q, :other)]), Call(:total, KernelCallee(direct; want = :total), (:q,)),
            Call(:out, KernelCallee(direct; want = :child), (:r,))])
    one = prepare_nonallocating(separate)
    for on in (false, true)
        args = (v, w, Q[:, 1], on)
        @test one(args...) == interpret(separate, args...)
        @test bytes(one, args) == 0
    end
    inputs = (Shared(v), Shared(w), Shared(Q[:, 1]), flags)
    m = prepare_device(separate, 2; storage = storage_needed(separate, v, w, Q[:, 1], true))
    results = (zeros(2), zeros(2))
    launch!(m, numbers, results, inputs)
    @test all(iszero, numbers) && results == ([17, 29], [5, 5])
    @test launch_bytes(m, numbers, results, inputs) == 0
end

# A declaration and a comprehension name mutable type objects even though
# the only writes go to a new array. The return still converts the entries.
@traceable function converted_entries(x::AbstractVector{T})::Vector{Float64} where {T}
    y::Vector{T} = zeros(T, length(x))
    for k in eachindex(x)
        y[k] = x[k]
    end
    y
end
@traceable function maybe_borrowed(x, use_x)
    y = zeros(Float64, length(x))
    use_x && (y = x)
    y[1] += 1
    y
end
@traceable function supplied_constructor(zeros, n)
    y = zeros(Float64, n)
    y[1] += 1
    y
end
@traceable function separate_declaration(storage, n)
    local y::storage
    y = zeros(Float64, n)
    y[1] += 1
    y
end
@traceable function counted_entries(x)
    y = [2v for v in x]
    y[1] += 1
    ticks[] += 1
    y
end
# These write to nothing but what they make, in Julia's lowered code also a `Core.Box` for `s`.
function chosen_entries(x, k)
    if k == 1
        s = 2.0
    else
        throw(ArgumentError("no such case"))
    end
    y = zeros(2)
    for j in 1:2
        y[j] = sum([v * s * j for v in x])
    end
    y
end
function stacked_entries(x::Vector{T}, n) where {T}
    w = [T(2) * v for v in x]
    @inbounds for k in 1:n
        w[k] += k
    end
    y = stack([v, v * n] for v in w)
    y[1, 1] = sum([begin z = zeros(T, 2); z[1] = v; sum(z) end for v in w])
    y .*= 2
    y
end
# Dotted arithmetic makes a new array, and `reshape` and `vec` give its entries another shape.
function dotted_entries(x)
    r = 2 .* x
    y::Matrix{Float64} = reshape(r, 1, length(r))
    r[1] = 0.0
    y[2] = 5.0
    r
end
function dotted_columns(x)
    total = 0.0
    for k in 1:3
        A = k .* [x x] .+ 1
        y::Vector{Float64} = vec(A)
        A[1] = 0.0
        total += y[1]
    end
    total
end
# The mark gives the dotted calls of a function other names.
@traceable marked_entries(x) = (y::V = x .* 2; z = vec(y .+ 1); y[1] = 7.0; z[1] = y[2]; z)
@traceable marked_identity(x) = (y::V = identity.(Ref(x)); y[1] = 7.0; y)
# Any other dotted call can give back what a `Ref` holds, and a `reshape` the entries of the argument.
dotted_identity(x) = (y = identity.(Ref(x)); y[1] = Float64(2); y)
dotted_product(x) = (y = (*).(Ref(x)); y[1] = Float64(2); y)
dotted_row(rows) = (r = getindex.(Ref(rows), 1); r[1] = Float64(0); r)
dotted_larger(a, b) = (r = max.(Ref(a), Ref(b)); r[1] = Float64(0); r)
dotted_bounded(a, b) = (r::V = clamp.(Ref(a), 0, Ref(b)); r[1] = 0.0; r)
dotted_exp(x) = (r = exp.(x); r[1] = Float64(0); r)
# These never give back an array, or not beside a number.
dotted_square(x) = (r::V = x .^ 2; r[1] = 0.0; r)
dotted_power(x, p) = (r::V = x .^ p; r[1] = 0.0; r)
dotted_positive(x) = (r::V = max.(x, 0.0); r[1] = 1.0; r)
dotted_clamped(x) = (r::V = clamp.(x, 0.0, 1.0); r[1] = 1.0; r)
dotted_inverse(x) = (r::V = inv.(x); r[1] = 0.0; r)
dotted_negative(x) = (r::V = .-x; r[1] = 0.0; r)
transposed(A) = (B = zeros(Float64, 2, 2); transpose!(B, A); B)
reshaped_argument(x) = (y = reshape(x, 1, :); y[1] = Float64(2); y)
vec_of_argument(x) = (y = vec(x); y[1] = Float64(2); y)
# `mul!` writes to its first argument alone. `lmul!` and `ldiv!` of two write to the second one.
multiplied(A, x) = (y = zeros(Float64, 2); mul!(y, A, x); y[1] = Float64(3); y)
scaled_second(D, b) = (W = 2 .* D; W[1, 1] = Float64(3); lmul!(W, b); W)
solved_second(U, b) = (W = 2 .* U; W[1, 1] = Float64(3); ldiv!(W, b); W)
# What a helper writes into its argument counts, also where the caller has made that array: the
# helper can reach more than it is given, here a row by the default of its second argument.
first_zero!(x) = (y::V = x; y[1] = 0.0; nothing)
zeroed_entries(x) = (y = [2v for v in x]; first_zero!(y); y)
zero_row!(ys, z = first(ys)) = (z[1] = Float64(0); nothing)
zeroed_row(rows) = (y = [r for r in rows]; zero_row!(y); y)
@generated generated_sum(x) = :(x + 1)
calls_generated(x) = generated_sum(x)
# And these to something else: in the function of a comprehension, to the argument or a row of
# it, to what a function gives back, and to a global. The last one draws.
counted_inside(x) = (y = [(ticks[] += 1; 2v) for v in x]; y[1] += 1; y)
counted_deeper(x) = (y = [sum([tick_once(v) for _ in 1:2]) for v in x]; y[1] += 1; y)
in_argument(x) = (y = zeros(Float64, 2); x .+= 1; y[1] = 1.0; y)
first_row(rows, n) = (y = zeros(Float64, n); rows[1][1] = 2.0; y[1] = 1.0; y)
same_array(x) = (y = identity(x); y[1] = Float64(2); y)
draws(n) = (y = zeros(Float64, n); y[1] = rand(); y)
# Each way to make a new array, beside a type that the function names.
const made_new = (x -> (y = zeros(2); y[1] = floor(Int, x[1]); y), x -> (y = ones(2); y[1] = floor(Int, x[1]); y),
    x -> (y = fill(0.0, 2); y[1] = floor(Int, x[1]); y), x -> (y = similar(x, 2); y[1] = floor(Int, x[1]); y),
    x -> (y = copy(x); y[1] = floor(Int, x[1]); y), x -> (y = Vector{Float64}(undef, 2); y[1] = floor(Int, x[1]); y),
    x -> (y = V(undef, 2); y[1] = floor(Int, x[1]); y), x -> (y = Vector{eltype(x)}(undef, 2); y[1] = floor(Int, x[1]); y),
    x -> (y = Array{Float64,2}(undef, 2, 1); y[1, 1] = floor(Int, x[1]); y),
    x -> (y = 2 .* x; y[1] = floor(Int, x[1]); y .+= 1; y))
function new_of_type(x::Vector{T}) where {T}
    y = Vector{T}(undef, length(x))
    y[1] = floor(Int, x[1])
    y
end
# `@traceable` writes a dotted expression with calls of its own.
@traceable new_by_dots(x) = (y = 2 .* x .+ 1; y[1] = floor(Int, x[1]); y)
# An entry of a new array can be an old one, and the second of two ways can give the argument.
# `materialize` gives an array back as it is.
entry_of_new(x) = (y = fill(x, 2); y[1][1] = floor(Int, x[1]); y)
entry_of_copy(rows) = (y = copy(rows); y[1][1] = Float64(2); y)
new_or_given(x) = (y = V(undef, 2); length(x) > 2 && (y = x); y[1] = floor(Int, x[1]); y)
made_by_argument(make, x) = (y = make(undef, 2); y[1] = floor(Int, x[1]); y)
beside_global(x) = (y = V(undef, 2); y[1] = floor(Int, x[1]); ticks[] += 1; y)
given_back(x) = (y = Base.materialize(x); y[1] = floor(Int, x[1]); y)
const type_query = Core.Typeof
real_query(x) = type_query(x) === V
only_vector(x::V) = real_query(x)
@kernel checks_helpers(x::Vector{Float32}) = begin
    made::Float64 = applicable(only_vector, converted_entries(x)) ? 1.0 : -1.0
    original::Float64 = applicable(only_vector, x) ? 1.0 : -1.0
    counted::Float64 = real_query(counted_entries(converted_entries(x))) ? 1.0 : -1.0
end
@testset "A method lookup, a real type query and writes in a helper" begin
    R = ReactiveKernels
    writes(f) = R._in_methods(R._writes_state, typeof(f), IdDict{Any,Any}())
    @test !writes(converted_entries)
    @test writes(maybe_borrowed)
    @test writes(supplied_constructor)
    @test writes(separate_declaration)
    @test writes(counted_entries)
    @test !writes(chosen_entries) && !writes(stacked_entries)
    @test !writes(dotted_entries) && !writes(dotted_columns) && !writes(marked_entries)
    @test !writes(multiplied) && !writes(transposed) && !writes(calls_generated)
    for f in (dotted_exp, dotted_square, dotted_power, dotted_positive, dotted_clamped, dotted_inverse, dotted_negative)
        @test !writes(f)
    end
    for f in (scaled_second, solved_second, zeroed_entries, zeroed_row, marked_identity, dotted_identity, dotted_product,
        dotted_row, dotted_larger, dotted_bounded, reshaped_argument, vec_of_argument)
        @test writes(f)
    end
    for f in (made_new..., new_of_type, new_by_dots)
        @test !writes(f)
    end
    for f in (counted_inside, counted_deeper, in_argument, first_row, same_array, tick_once, tick_closure, tick_global, draws, () -> rand(),
        entry_of_new, entry_of_copy, new_or_given, made_by_argument, beside_global, given_back)
        @test writes(f)
    end
    @test R._lowered_asks(real_query, IdDict{Any,Any}())
    @test R._lowered_asks(only_vector, IdDict{Any,Any}())
    for (want, expected) in ((:made, 1.0), (:original, -1.0), (:counted, 1.0))
        c = KernelCallee(checks_helpers; want)
        p = Procedure(:helpers; inputs = [:x => Vector{Float32}], outputs = (:out,),
            types = (; out = Float64), body = [Call(:out, c, (:x,))])
        one = prepare_nonallocating(p)
        ticks[] = 0
        for (i, x) in enumerate((Float32[1, 2], Float32[-2, 4, 3]))
            before = copy(x)
            @test one(x) == expected
            @test x == before
            @test ticks[] == (want === :counted ? i : 0)
        end
    end
end

# A function that a call hands on can ask about an array only where one comes to it. An array is
# never stored inline, so none comes to a call that is given plain numbers alone. A number can
# hold one, however the kernel came by it.
struct Poly{T<:AbstractVector} <: Real; c::T end
struct Bag{T}; c::T end
Base.abs(b::Bag) = Poly(b.c)
struct Maker end
Maker(x) = Poly(x)
struct KeepsOne{F} <: Function; f::F end
struct HidesOne; f::Function end
total_of(x::Number) = typeof(x.c) == V ? sum(x.c) : -1.0
sign_of(x::Number) = typeof(x) === Float64 ? x : -x
hand_on(f, x) = f(x)
hand_by_name(f, y = 0.0; x = 1.0) = f(x) + y
open_up(h, x) = h.f(x)
sum_of(x) = typeof(x) == V ? sum(x) : -1.0
# These have code for the slot, so that an array that they make is the slot's own.
@traceable fills_beside(f, a) = f(a) + sum(fill(a, 2))
@traceable fills_for(f, a) = f(fill(a, 3))
@traceable fills_within(f, a) = fills_for(f, 2a) + sum(fill(a, 2))
@traceable fills_in_turn(f, a) = sum(1:3) do n
    f(fill(a, n))
end
@traceable passes_on(args...) = fills_for(args...)
@traceable to_itself(f, a::Float64) = f(f, fill(a, 3))
to_itself(f, x::AbstractVector) = typeof(x) == V ? sum(x) : -1.0
hand_two(g, f, x) = g(f, x)
@traceable writes_one(f, a) = hand_two((h, b) -> fills_for(h, b), f, a)
@traceable calls_one(f, a) = (g = (h, b) -> fills_for(h, b); g(f, a))
@traceable folds(f, a) = foldl(fills_for, (f, a))
@kernel handed_on(q::V) = begin
    numbers::Float64 = hand_on(sign_of, q[1]) + hand_on(sign_of, q[2])
    direct::Float64 = total_of(Poly(2 .* q))
    handed::Float64 = hand_on(total_of, Poly(2 .* q))
    constructed::Float64 = hand_on(total_of, Maker(2 .* q))
    of_julias::Float64 = hand_on(total_of, abs(Bag(2 .* q)))
    mapped::Float64 = sum(map(total_of, (Poly(2 .* q), Poly(3 .* q))))
    both::Float64 = hand_on(sign_of, q[1]) + hand_on(total_of, Poly(2 .* q))
    by_name::Float64 = hand_by_name(sign_of, q[1]) + hand_by_name(total_of; x = Poly(2 .* q))
    splat::Float64 = hand_on(sign_of, q[1]) + hand_on(total_of, (Poly(2 .* q),)...)
    kept::Float64 = open_up(KeepsOne(total_of), Poly(2 .* q))
    hidden::Float64 = open_up(HidesOne(total_of), Poly(2 .* q))
    beside::Float64 = fills_beside(sign_of, q[2])
    made::Float64 = fills_for(sum_of, q[2])
    within::Float64 = fills_within(sum_of, q[2])
    in_turn::Float64 = fills_in_turn(sum_of, q[2])
    passed::Float64 = passes_on(sum_of, q[2])
    itself::Float64 = to_itself(to_itself, q[2])
    written::Float64 = writes_one(sum_of, q[2])
    called::Float64 = calls_one(sum_of, q[2])
    folded::Float64 = folds(sum_of, q[2])
end
@testset "A function that a call hands on: $want" for want in handed_on.want_names
    # The first column is [1, 4].
    value = (; numbers = 5.0, direct = 10.0, handed = 10.0, constructed = 10.0, of_julias = 10.0, mapped = 25.0,
        both = 11.0, by_name = 12.0, splat = 11.0, kept = 10.0, hidden = 10.0,
        beside = 12.0, made = 12.0, within = 32.0, in_turn = 24.0,
        passed = 12.0, itself = 12.0, written = 12.0, called = 12.0, folded = 12.0)[want]
    @test first(check(handed_on, want; in_storage = want in (:numbers, :beside))) == value
    # A step that keeps state runs once.
    count = Ref(0)
    tick = FunctionCallee(:tick, x -> (count[] += 1; x))
    p = Procedure(:state; inputs = [:q => V, :x => Float64], outputs = (:n, :value), types = (; n = Float64, value = Float64),
        body = [Call(:n, tick, (:x,)), Call(:value, KernelCallee(handed_on; want), (:q,))])
    one = prepare_nonallocating(p)
    @test one(Q[:, 1], 0.0).value == value
    @test count[] == 1
end

# A number can hold an array that its type does not name. A question about that array has Julia's
# answer too, and the slot does not hand on the storage of an array that such a number still holds.
struct Untyped <: Real; c::Any end
struct Optional <: Real; c::Union{Nothing,AbstractVector{Float64}} end
struct Around <: Real; n::Real end
struct Entries <: Real; c::Vector{Any} end
mutable struct Changing <: Real; c::Any end
struct TwoParts{T,N} <: Real; value::T; parts::NTuple{N,T} end
of_inner(x::Number) = total_of(x.n)
of_entry(x::Number) = typeof(x.c[1]) == V ? sum(x.c[1]) : -1.0
of_first(x) = total_of(first(x))
untyped(x) = Untyped(x)
@traceable of_marked(x::Number) = typeof(x.c) == V ? sum(x.c) : -1.0
@traceable marked_makes(x) = hand_on(total_of, Untyped(2 .* x))
@kernel of_child(x) = begin; out::Float64 = total_of(x); end
const child_of_number = KernelCallee(of_child).prepared
# These ask for no type, so they stay in the slot's storage.
@traceable makes_untyped(x) = Untyped(2 .* x)
reads_first(x, later) = sum(x.c) + 0 * sum(later)
@traceable puts!(x, q) = (x.c = 2 .* q; nothing)
@traceable function changed(q)
    x = Changing(q)
    puts!(x, q)
    later = 3 .* q
    sum(x.c) + 0 * sum(later)
end
@traceable function each_pass(q)
    x = Untyped(1 .* q)
    for _ in 1:3
        x = Untyped(x.c .+ 1)
        later = 3 .* q
        x = later[1] > 1e9 ? Untyped(later) : x
    end
    sum(x.c)
end
of_big(x::Number) = Float64(typeof(x) === BigFloat ? x : -x)
of_complex(x::Number) = typeof(x) === ComplexF64 ? real(x) : -1.0
of_parts(x::Number) = typeof(x) === TwoParts{Float64,2} ? x.value : -1.0
@kernel numbers_with_arrays(q::V) = begin
    made::Float64 = total_of(Untyped(2 .* q))
    given::Float64 = total_of(Untyped(q))
    optional::Float64 = total_of(Optional(2 .* q))
    inner::Float64 = of_inner(Around(Untyped(2 .* q)))
    inner_named::Float64 = of_inner(Around(Poly(2 .* q)))
    entry::Float64 = of_entry(Entries(Any[2 .* q]))
    in_list::Float64 = of_first(Real[Untyped(2 .* q), 1.0])
    in_tuple::Float64 = of_first((Untyped(2 .* q), 1.0))
    from_function::Float64 = total_of(untyped(2 .* q))
    handed::Float64 = hand_on(total_of, Untyped(2 .* q))
    marked::Float64 = of_marked(Untyped(2 .* q))
    within_marked::Float64 = marked_makes(q)
    child::Float64 = child_of_number(Untyped(2 .* q))
    changing::Float64 = total_of(Changing(2 .* q))
    kept::Float64 = reads_first(makes_untyped(q), 3 .* q)
    put::Float64 = changed(q)
    passes::Float64 = each_pass(q)
    plain::Float64 = sign_of(q[1]) + sum(2 .* q)
    big_number::Float64 = of_big(big(q[1])) + sum(2 .* q)
    complex_number::Float64 = of_complex(complex(q[1], 1.0)) + sum(2 .* q)
    parts::Float64 = of_parts(TwoParts(q[1], (1.0, 0.0))) + sum(2 .* q)
end
@testset "A number that holds an array its type does not name: $want" for want in numbers_with_arrays.want_names
    # The first column is [1, 4].
    value = get((; given = 5.0, passes = 11.0, plain = 11.0, big_number = 11.0, complex_number = 11.0, parts = 11.0), want, 10.0)
    @test first(check(numbers_with_arrays, want; in_storage = want in (:plain, :complex_number, :parts))) == value
    count = Ref(0)
    tick = FunctionCallee(:tick, x -> (count[] += 1; x))
    p = Procedure(:state; inputs = [:q => V, :x => Float64], outputs = (:n, :value), types = (; n = Float64, value = Float64),
        body = [Call(:n, tick, (:x,)), Call(:value, KernelCallee(numbers_with_arrays; want), (:q,))])
    @test prepare_nonallocating(p)(Q[:, 1], 0.0).value == value
    @test count[] == 1
end
# Such a number leaves the kernel: as a result, for a later step, or kept from one launch to the next.
@kernel gives_number(q::V) = begin; out::Untyped = Untyped(2 .* q); end
@kernel gives_plain_number(q::V) = begin; out::Untyped = Untyped(q[1]); end
@kernel gives_several(q::V) = begin; out::Vector{Untyped} = [Untyped(k .* q) for k in 1:2]; end
@kernel gives_reals(q::V) = begin; out::Vector{Real} = Real[Untyped(2 .* q), 1.0]; end
@kernel gives_missing(q::V) = begin; out::Vector{Union{Missing,Untyped}} = Union{Missing,Untyped}[Untyped(2 .* q), missing]; end
@kernel gives_big(q::V) = begin; out::BigFloat = big(q[1]); end
@kernel makes_another(q::V) = begin; out::V = 3 .* q; end
@kernel asks_given(x, later::V) = begin; out::Float64 = total_of(x) + 0 * sum(later); end
@kernel adds_to(kept::Untyped, q::V) = begin; out::Untyped = Untyped(kept.c .+ q); end
function crossed(kept, q)
    made = similar(q)
    for i in eachindex(q); made[i] = kept.c[length(q) + 1 - i] + q[i]; end
    Untyped(made)
end
@kernel adds_crossed(kept::Untyped, q::V) = begin; out::Untyped = crossed(kept, q); end
@kernel first_and_last(x::Untyped) = begin; out::Float64 = x.c[1] + 10 * x.c[2]; end
within(x) = x isa Untyped ? within(x.c) : x isa Array{<:Union{Missing,Real,V}} && !(x isa V) ? map(within, x) : x
in_julia(x) = x isa Untyped ? !(x.c isa AbstractArray) || x.c isa V : !(x isa Array) || all(in_julia, x)
# Each with and without a step that keeps state, which has to run once for an item.
function with_state(run, steps, outputs, types)
    count = Ref(0)
    tick = Call(:n, FunctionCallee(:tick, x -> (count[] += 1; x)), (:x,))
    run(Procedure(:alone; inputs = [:q => V], outputs, types, body = steps), (), () -> nothing)
    run(Procedure(:beside; inputs = [:q => V, :x => Float64], outputs, types = (; n = Float64, types...), body = [tick, steps...]), (0.0,),
        (times = nothing) -> (times === nothing || @test count[] == times; count[] = 0))
end
struct ByBound{A<:AbstractVector}; held::A; end
(f::ByBound{V})(v) = v * f.held[1]
(f::ByBound)(v) = -1.0
struct ByRange{A} <: Function; held::A; end
(f::ByRange{<:Vector})(r::UnitRange) = first(r) * f.held[1]
(f::ByRange)(r::UnitRange) = -1.0
method_of(k::OfJulia{<:Vector}, v) = v * k.held[1]
method_of(k::OfJulia, v) = -1.0
direct_parameter(x, a) = ByParameter(a)(x[1])
direct_method(x, a) = ByMethod(a)(x[1])
direct_bound(x, a) = ByBound(a)(x[1])
direct_operator(x, a) = x[1] * OfJulia(a)
typed_operator(x::V, a::V) = x[1] * OfJulia(a)
direct_length(x, a) = 1.0 * length(OfJulia(a))
direct_given(x, a) = parameter_of(OfJulia(a), x[1])
direct_dispatch(x, a) = method_of(OfJulia(a), x[1])
@kernel holds_directly(q) = begin
    twice = 2 .* q
    parameter::Float64 = direct_parameter(q, twice)
    method::Float64 = direct_method(q, twice)
    bound::Float64 = direct_bound(q, twice)
    operator::Float64 = direct_operator(q, twice)
    typed::Float64 = typed_operator(q, twice)
    measured::Float64 = direct_length(q, twice)
    given::Float64 = direct_given(q, twice)
    dispatched::Float64 = direct_dispatch(q, twice)
    recipe_method::Float64 = ByMethod(twice)(q[1])
    recipe_range::Float64 = ByRange(twice)(1:2)
    recipe_sum::Float64 = sum(ByMethod(twice), q)
    recipe_operator::Float64 = q[1] * OfJulia(twice)
end
struct HoldsParameter{T}; c::T; end
const PV = Poly{V}
static_number(x::T) where {T<:Number} = T === Poly{V} ? sum(x.c) : -1.0
named_number(x::Number) = x isa PV ? sum(x.c) : -1.0
number_parameter(x::Poly{T}) where {T} = T === V ? sum(x.c) : -1.0
held_parameter(x::HoldsParameter{T}) where {T} = T === V ? sum(x.c) : -1.0
held_subtype(x::HoldsParameter{T}) where {T} = T <: Vector ? sum(x.c) : -1.0
held_alias(x::HoldsParameter{T}) where {T} = (target = V; T === target ? sum(x.c) : -1.0)
held_same(x::HoldsParameter{T}, y::HoldsParameter{U}) where {T,U} = T === U ? sum(x.c) : -1.0
@kernel holds_parameter(q) = begin
    twice = 2 .* q
    static::Float64 = static_number(Poly(twice))
    named::Float64 = named_number(Poly(twice))
    number::Float64 = number_parameter(Poly(twice))
    held::Float64 = held_parameter(HoldsParameter(twice))
    subtype::Float64 = held_subtype(HoldsParameter(twice))
    alias::Float64 = held_alias(HoldsParameter(twice))
    same::Float64 = held_same(HoldsParameter(twice), HoldsParameter(q))
end
struct Times{T}; n::T; end
(f::Times{T})(x) where {T} = T === Float64 && x isa Real ? T(2) * x + zero(T) : -1.0
times_entry(x, a) = Times(x[1])(a[1])
numeric_pair(x::A, y::B) where {A<:Union{Float32,Float64},B<:Union{Float32,Float64}} = A === B ? x : -x
read_held(x, a) = x[1] * OfJulia(a).held[1]
@kernel keeps_storage(q) = begin
    twice = 2 .* q
    numeric::Float64 = times_entry(q, twice)
    pair::Float64 = numeric_pair(q[1], twice[1])
    read::Float64 = read_held(q, twice)
end
@testset "An array inside a struct" for k in (holds_directly, holds_in_closures, holds_parameter, keeps_storage)
    for want in k.want_names
        want === :twice && continue
        callee = KernelCallee(k; want)
        @test callee.prepared.asks == (k !== keeps_storage)
        with_state([Call(:out, callee, (:q,))], (:out,), (; out = Float64)) do p, rest, ran
            expected = [interpret(p, q, rest...) for (q,) in columns]
            @test all(>(0), expected)
            one = prepare_nonallocating(p)
            many = prepare_device(p, 3; storage = storage_needed(p, Q[:, 1], rest...))
            ran()
            @test [one(q, rest...) for (q,) in columns] == expected
            isempty(rest) || ran(3)
            numbers, results = fill(-1, 3), (fill(NaN, 3),)
            launch!(many, numbers, results, (Q, rest...))
            isempty(rest) || ran(3)
            @test all(iszero, numbers)
            @test only(results) == expected
            if k === keeps_storage
                args = (Q[:, 1], rest...)
                bytes(one, args)
                @test bytes(one, args) == 0
                launch_bytes(many, numbers, results, (Q, rest...))
                @test launch_bytes(many, numbers, results, (Q, rest...)) == 0
            end
        end
    end
end
@testset "A result with a number that holds an array: $T" for (k, T, value) in (
        (gives_number, Untyped, q -> 2 .* q), (gives_plain_number, Untyped, first), (gives_big, BigFloat, q -> big(q[1])),
        (gives_several, Vector{Untyped}, q -> [q, 2 .* q]), (gives_reals, Vector{Real}, q -> [2 .* q, 1.0]),
        (gives_missing, Vector{Union{Missing,Untyped}}, q -> [2 .* q, missing]))
    with_state([Call(:out, KernelCallee(k), (:q,))], (:out,), (; out = T)) do p, rest, ran
        many = prepare_device(p, 3; storage = storage_needed(p, Q[:, 1], rest...))
        numbers, results = fill(-1, 3), T <: Vector ? Matrix{eltype(T)}(undef, 2, 3) : Vector{T}(undef, 3)
        isempty(rest) || ran()
        launch!(many, numbers, (results,), (Q, rest...))
        isempty(rest) || ran(3)
        @test all(iszero, numbers)
        @test isequal([within(T <: Vector ? results[:, j] : results[j]) for j in 1:3], [value(q) for q in eachcol(Q)])
        @test in_julia(results)
        if T <: Vector
            one = prepare_nonallocating(p)
            isempty(rest) || ran()
            for (runs, q) in enumerate(eachcol(Q))
                result = one(collect(q), rest...)
                @test isequal(within(result), value(q))
                @test in_julia(result)
                isempty(rest) || ran(1)
            end
        else
            @test_throws "is neither an `Array`, nor plain data" prepare_nonallocating(p)
        end
    end
end
# Within a list of lists: only a method for one item gives one. Each result is looked at before the next
# call, which writes over it.
@kernel gives_lists(q::V) = begin; out::Vector{Vector{Untyped}} = [[Untyped((j * k) .* q) for k in 1:2] for j in 1:2]; end
@kernel gives_plain_lists(q::V) = begin; out::Vector{V} = [k .* q for k in 1:2]; end
@kernel gives_matrix(q::V) = begin; out::Matrix{Untyped} = [Untyped((j * k) .* q) for k in 1:2, j in 1:2]; end
inner(x) = x isa Untyped ? copy(x.c) : x isa V ? copy(x) : map(inner, x)
@testset "A list of lists with numbers that hold an array: $T" for (k, T, value) in (
        (gives_lists, Vector{Vector{Untyped}}, q -> [[q, 2 .* q], [2 .* q, 4 .* q]]), (gives_plain_lists, Vector{V}, q -> [q, 2 .* q]),
        (gives_matrix, Matrix{Untyped}, q -> [(j * k) .* q for k in 1:2, j in 1:2]))
    with_state([Call(:out, KernelCallee(k), (:q,))], (:out,), (; out = T)) do p, rest, ran
        one = prepare_nonallocating(p)
        isempty(rest) || ran()
        for q in eachcol(Q)
            result = one(collect(q), rest...)
            @test inner(result) == value(q)
            @test in_julia(result)
            isempty(rest) || ran(1)
        end
        # Without such a number the arrays stay in the method's storage.
        T === Vector{V} && isempty(rest) && @test !occursin("Julia's own arrays", sprint(show, one))
    end
end
@testset "A later step asks for the type of an array in a number" begin
    steps = [Call(:made, KernelCallee(gives_number), (:q,)), Call(:later, KernelCallee(makes_another), (:q,)), Call(:out, KernelCallee(asks_given), (:made, :later))]
    with_state(steps, (:out,), (; made = Untyped, later = V, out = Float64)) do p, rest, ran
        one = prepare_nonallocating(p)
        isempty(rest) || ran()
        @test one(Q[:, 1], rest...) == 10.0
        isempty(rest) || ran(1)
    end
end
# Where the callees get Julia's own arrays from the start, one array that a call is given twice stays one.
@kernel asks_twice(x, a::V, b::V) = begin; out::Float64 = a === b ? total_of(x) : -1.0; end
@testset "One array given twice beside a number that holds an array" begin
    steps = [Call(:made, KernelCallee(gives_number), (:q,)), Call(:later, KernelCallee(makes_another), (:q,)), Call(:out, KernelCallee(asks_twice), (:made, :later, :later))]
    with_state(steps, (:out,), (; made = Untyped, later = V, out = Float64)) do p, rest, ran
        many = prepare_device(p, 3; storage = storage_needed(p, Q[:, 1], rest...))
        one, numbers, results = prepare_nonallocating(p), fill(-1, 3), (zeros(3),)
        isempty(rest) || ran()
        @test [one(collect(q), rest...) for q in eachcol(Q)] == [2 * sum(q) for q in eachcol(Q)]
        isempty(rest) || ran(3)
        launch!(many, numbers, results, (Q, rest...))
        @test all(iszero, numbers) && only(results) == [2 * sum(q) for q in eachcol(Q)]
        isempty(rest) || ran(3)
    end
end
@testset "A kept number that holds an array: $name" for (name, kernel, next) in (
        ("read in the order in which it is written", adds_to, (c, q) -> c .+ q),
        ("read in another order", adds_crossed, (c, q) -> reverse(c) .+ q))
    p = Procedure(:keeps; inputs = [:from => Untyped, :q => V], outputs = (:to, :out), types = (; to = Untyped, out = Float64),
        body = [Call(:to, KernelCallee(kernel), (:from, :q)), Call(:out, KernelCallee(first_and_last), (:to,))])
    none = Untyped(zeros(2))
    m = prepare_device(p, 3; storage = storage_needed(p, none, Q[:, 1]), keep = (; from = none, to = none))
    # The start value differs between the slots and between the entries.
    expected = [[0.25k, 100.0k] for k in 1:3]
    keep!(m, :from, [Untyped(copy(c)) for c in expected])
    out, from, to, name_of_to = zeros(3), m.kept.from, m.kept.to, :to
    for launch in 1:4
        numbers = fill(-1, 3)
        launch!(m, numbers, (to, out), (from, Q))
        expected = [next(expected[k], Q[:, k]) for k in 1:3]
        @test all(iszero, numbers)
        @test out == [c[1] + 10 * c[2] for c in expected]
        @test in_julia(kept(m, name_of_to))
        @test [x.c for x in kept(m, name_of_to)] == expected
        from, to, name_of_to = to, from, name_of_to === :to ? :from : :to
    end
end
@testset "Which numbers are looked into" begin
    looked_into(T) = (!ReactiveKernels._holds_none(T), ProceduresDevice._of_a_slot(T, :x) !== false,
        ProceduresDevice._may_hide(T), ProceduresDevice._takes_arrays(T))
    for T in (Float64, Float32, Int, Bool, BigInt, BigFloat, ComplexF64, Rational{Int}, Rational{BigInt}, Complex{BigFloat},
            TwoParts{Float64,2}, TwoParts{TwoParts{Float64,2},2}, Union{Float64,Int}, Union{Float64,TwoParts{Float64,2}})
        @test looked_into(T) === (false, false, false, false)
    end
    for T in (Untyped, Optional, Around, Entries, Changing, Real)
        @test looked_into(T) === (true, true, true, true)
    end
    may_hold = ProceduresDevice._may_hold_in_number
    @test all(may_hold, (Untyped, Vector{Untyped}, Vector{Union{Missing,Untyped}}, Vector{Vector{Untyped}}, Tuple{Untyped,Float64}))
    @test !any(may_hold, (Float64, V, Vector{Union{Missing,Float64}}, Vector{V}, Vector{Tuple{Float64,Int}}, Tuple{V,Float64}))
end

end
