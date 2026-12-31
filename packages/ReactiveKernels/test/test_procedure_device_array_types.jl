module ProcedureDeviceArrayTypeTests

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using LinearAlgebra: Symmetric
using SparseArrays: sparse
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
# And these to something else: in the function of a comprehension, to the argument or a row of
# it, to what a function gives back, and to a global. The last one draws.
counted_inside(x) = (y = [(ticks[] += 1; 2v) for v in x]; y[1] += 1; y)
counted_deeper(x) = (y = [sum([tick_once(v) for _ in 1:2]) for v in x]; y[1] += 1; y)
in_argument(x) = (y = zeros(Float64, 2); x .+= 1; y[1] = 1.0; y)
first_row(rows, n) = (y = zeros(Float64, n); rows[1][1] = 2.0; y[1] = 1.0; y)
same_array(x) = (y = identity(x); y[1] = Float64(2); y)
draws(n) = (y = zeros(Float64, n); y[1] = rand(); y)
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
    for f in (counted_inside, counted_deeper, in_argument, first_row, same_array, tick_once, tick_closure, tick_global, draws, () -> rand())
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

end
