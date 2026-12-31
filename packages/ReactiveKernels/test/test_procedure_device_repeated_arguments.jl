module ProcedureDeviceRepeatedArgumentTests

# A callee that needs Julia's own arrays gets a converted copy of each argument. Arguments
# that the steps of the method prove to be one array are one there too, as for `===`.
# An input that a kernel can see as a view is not replaced by a copy without an error.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Test

const PD = ProceduresDevice
const V = Vector{Float64}

@traceable reads_type(x) = x[1] isa eltype(x) ? sum(2 .* x) : 0.0
@kernel child(q::AbstractVector{Float64}, T) = begin
    out = reads_type(q)
end
@kernel holds_a_kernel(q::AbstractVector{Float64}, r::AbstractVector{Float64}, f) = begin
    out::Float64 = f.a(q, Float64) + (q === r ? 100.0 : 0.0)
end
@kernel asks_itself(q::AbstractVector{Float64}, r::AbstractVector{Float64}) = begin
    out::Float64 = reads_type(q) + (q === r ? 100.0 : 0.0)
end
@kernel keeps_vectors(q::V, r::V) = begin
    rows = [x for x in (q, r)]
    out::Float64 = 2 * sum(rows[1]) + (q === r ? 100.0 : 0.0)
end
only_arrays(x::V, y::V) = 2 * sum(x) + (x === y ? 100.0 : 0.0)

const holding = KernelCallee(holds_a_kernel; have = (:q, :r), want = :out,
    bound = (; f = (; a = KernelCallee(child).prepared)), results = (Float64,))
const asking = KernelCallee(asks_itself; have = (:q, :r), want = :out, results = (Float64,))
const keeping = KernelCallee(keeps_vectors; have = (:q, :r), want = :out, results = (Float64,))

# The first step can keep state, so what needs Julia's arrays gets them before it runs.
stepped(steps; types...) = Procedure(:repeated; inputs = [:q => V, :r => V, :on => Bool, :n => Int], outputs = (:a, :b),
    types = (; a = Float64, b = Float64, flag = Bool, types...), body = [Call(:flag, FunctionCallee(:front, identity), :on), steps...])
@noinline bytes(m::F, inputs::I) where {F,I} = @allocated m(inputs...)
@noinline launch_bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)

function in_a_slot(p, inputs, want)
    @test Tuple(interpret(p, inputs...)) == want
    @test Tuple(prepare_nonallocating(p)(inputs...)) == want
    m = prepare_device(p, 1; storage = storage_needed(p, inputs...))
    numbers, results = [-1], map(_ -> [NaN], want)
    launch!(m, numbers, results, map(PD._whole, inputs))
    @test numbers == [0] && map(only, results) == want
    m
end
# Equal numbers in two arrays, so that only `===` tells them apart.
inputs(on = true) = ([3.0, 3.0], [3.0, 3.0], on, 3)

@testset "whatever made the callee need Julia's own arrays" begin
    for c in (holding, asking, keeping, FunctionCallee(:only_arrays, only_arrays))
        p = stepped([Assign(:u, :q), Call(:a, c, (:q, :u)), Call(:b, c, (:q, :r))]; u = V)
        m = in_a_slot(p, inputs(), (112.0, 12.0))
        @test !isempty(PD._whys(m.callees, m.later))
    end
end

@testset "as the moves of the method say" begin
    c = asking
    copied = [Copy(:u, :q), Assign(:v, :u), Call(:a, c, (:u, :v)), Call(:b, c, (:q, :u))]
    in_a_slot(stepped(copied; u = V, v = V), inputs(), (112.0, 12.0))
    swapped = [Assign(:u, :q), Assign((:q, :r), (:r, :q)), Call(:a, c, (:q, :u)), Call(:b, c, (:r, :u))]
    in_a_slot(stepped(swapped; u = V), inputs(), (12.0, 112.0))
    looped = [Repeat(:n, [Copy(:u, :q), Assign(:v, :u), Call(:a, c, (:u, :v))]; at_least_once = true), Call(:b, c, (:u, :r))]
    in_a_slot(stepped(looped; u = V, v = V), inputs(), (112.0, 12.0))
    # Each arm calls the callee with other arguments the same.
    arms = [If(:flag, [Call(:a, c, (:q, :q))], [Call(:a, c, (:q, :r))]), Call(:b, c, (:r, :r))]
    for on in (true, false)
        in_a_slot(stepped(arms), inputs(on), (on ? 112.0 : 12.0, 112.0))
    end
end

joined(q, r, s) = q === r ? vcat(q, r) : collect(q)
@kernel longer_for_one(q::AbstractVector{Float64}, r::AbstractVector{Float64}) = begin
    s::Float64 = reads_type(q)
    out::V = joined(q, r, s)
end
@testset "storage_bound gives the callee the arguments that a run does" begin
    c = KernelCallee(longer_for_one; have = (:q, :r), want = :out, results = (V,))
    for (step, n) in ((Assign(:u, :q), 4), (Copy(:u, :q), 2))
        p = Procedure(:sized; inputs = [:q => V, :on => Bool], outputs = (:a,), types = (; a = V, u = V, flag = Bool),
            body = [Call(:flag, FunctionCallee(:front, identity), :on), step, Call(:a, c, (:q, :u))])
        args = ([3.0, 4.0], true)
        want, bound = interpret(p, args...), storage_bound(p, args...)
        @test length(want) == n
        @test all(last.(bound) .>= last.(storage_needed(p, args...)))
        numbers, out = [-1], fill(NaN, n, 1)
        launch!(prepare_device(p, 1; storage = bound), numbers, (out,), map(PD._whole, args))
        @test numbers == [0] && vec(out) == want
    end
end

@traceable by_type(x) = x isa SubArray ? x[1:end] : vcat(x, x)
@kernel longer_by_type(q::AbstractVector{Float64}, T) = begin
    out = by_type(q)
end
@kernel asks_for_the_second(q::AbstractVector{Float64}, r::AbstractVector{Float64}, f) = begin
    out::V = vcat(f.a(r, Float64), q)
end
@testset "storage_bound keeps the type that a callee sees at a later place" begin
    c = KernelCallee(asks_for_the_second; have = (:q, :r), want = :out,
        bound = (; f = (; a = KernelCallee(longer_by_type).prepared)), results = (V,))
    seen = PD._observed_positions(c)
    @test seen !== nothing && collect(seen) == [2]
    p = Procedure(:seen_later; inputs = [:q => V, :on => Bool], outputs = (:a,), types = (; a = V, u = V, flag = Bool),
        body = [Call(:flag, FunctionCallee(:front, identity), :on), Assign(:u, :q), Call(:a, c, (:q, :u))])
    args = (Shared(view([3.0, 4.0, 9.0], 1:2)), true)
    @test all(last.(storage_bound(p, args...)) .>= last.(storage_needed(p, args...)))
end

# A kernel bound to several kernels sees what the one that it calls sees. `by_kind` gives
# another number for an `Array` than for a view, so a copy in place of the view would show.
@traceable by_kind(x) = x isa SubArray ? sum(x) : -sum(x)
@kernel total(q::AbstractVector{Float64}) = begin
    out = sum(q)
end
@kernel kind_of(q::AbstractVector{Float64}) = begin
    out = by_kind(q)
end
@kernel by_name(q::AbstractVector{Float64}, f) = begin
    out::Float64 = f.a(q)
end
@kernel by_index(q::AbstractVector{Float64}, f) = begin
    out::Float64 = f[1](q)
end
@kernel by_ref(q::AbstractVector{Float64}, f) = begin
    out::Float64 = f[](q)
end
adds_up(x) = sum(x)
call_it(k, q) = k(q)
@kernel by_helper(q::AbstractVector{Float64}, f) = begin
    out::Float64 = call_it(f.a, q)
end
@kernel beside_numbers(q::AbstractVector{Float64}, y::AbstractVector{Float64}, k::Int, f) = begin
    out::Float64 = f.a(q) + k * sum(y)
end
struct NoGetter end
struct LaterGetter end
const visits = Ref(0)
const counted = FunctionCallee(:counted, x -> (visits[] += 1; x))
const v, w = view([3.0, 3.0, 7.0], 1:2), view([5.0, 4.0, 8.0], 1:2)
const plain = KernelCallee(total).prepared
const asker = prepare(kind_of; have = (:q,), want = :out, exemplars = (v,))
bound_to(spec, f) = KernelCallee(spec; have = (:q,), want = :out, bound = (; f), results = (Float64,))
# The branch can replace the view, so the method needs an array of its own for `q`.
replaced(c) = Procedure(:replaced; inputs = [:q => typeof(v), :other => typeof(w), :on => Bool], outputs = (:a,),
    types = (; a = Float64, flag = Bool), body = [Call(:flag, counted, :on), If(:flag, [Assign(:q, :other)]), Call(:a, c, :q)])
# This one needs no copy.
as_given(c) = Procedure(:as_given; inputs = [:q => typeof(v), :on => Bool], outputs = (:a,),
    types = (; a = Float64, flag = Bool), body = [Call(:flag, counted, :on), Call(:a, c, :q)])
# What `prepare_device` takes for a graphics card: it gives no `Array`.
a_card(x) = view(x, axes(x)...)
on_julias(p) = any(f -> f isa PD.OnJulias, PD.device_callees(p))
refused(f) = (visits[] = 0; try f(); "" catch e; e isa ProcedureError ? sprint(showerror, e) : rethrow() end)
const NEEDS_A_COPY = "needs its own copy of input `q`"

@testset "a kernel that is bound and not called does not count" begin
    inner = bound_to(by_name, (; a = plain, spare = asker)).prepared
    # These numbers add nothing.
    numbers_too = KernelCallee(beside_numbers; have = (:q,), want = :out, bound = (; y = [0.5, -0.5], k = 2, f = (; a = plain, spare = asker)), results = (Float64,))
    for c in (bound_to(by_name, (; a = plain, spare = asker)), bound_to(by_index, (plain, asker)), bound_to(by_name, (; a = inner)), numbers_too)
        p = replaced(c)
        # The kernel stays in the slot's storage, so it takes nothing from the heap and runs on a card.
        @test !on_julias(p) && !on_julias(as_given(c))
        one = prepare_nonallocating(p)
        m = prepare_device(p, 1; storage = storage_bound(p, v, w, true))
        for (on, want) in ((true, 9.0), (false, 6.0))
            args = (v, w, on)
            @test interpret(p, args...) == want
            visits[] = 0
            @test one(args...) == want && visits[] == 1
            numbers, out = [-1], [NaN]
            visits[] = 0
            launch!(m, numbers, (out,), (Shared(v), Shared(w), on))
            @test numbers == [0] && out == [want] && visits[] == 1
            given = (Shared(v), Shared(w), on)
            bytes(one, args), launch_bytes(m, numbers, (out,), given)
            @test bytes(one, args) == 0 && launch_bytes(m, numbers, (out,), given) == 0
            # With `derivatives`, both sets of buffers are views.
            card = prepare_device(p, 1; storage = storage_bound(p, v, w, true), derivatives = true, to = a_card)
            numbers, out = [-1], [NaN]
            launch!(card, numbers, (out,), given)
            @test numbers == [0] && out == [want]
        end
        @test all(last.(storage_bound(p, v, w, true)) .>= last.(storage_needed(p, v, w, true)))
        # The check is settled when the method is compiled.
        copied = last(PD._observed_inputs(p, PD._own_names(p), PD._updated_inputs(p)))
        @test haskey(copied, :q) && all(!isempty, values(copied))
        code = string(only(code_typed(PD._as_prepared, Tuple{typeof(only(copied[:q]))})))
        @test !occursin("return_type", code) && occursin("return true", code)
    end
end

# Where `asker` is called, `interpret` gives 9.0 and a copy would give -9.0.
@testset "a kernel that can be called still counts" begin
    inner = bound_to(by_name, (; a = asker)).prepared
    called = (bound_to(by_name, (; a = asker)), bound_to(by_index, (asker, plain)), bound_to(by_name, (; a = inner)))
    # Neither a field without a concrete type nor a helper that gets the kernel settles which one it is.
    loose = NamedTuple{(:a, :spare),Tuple{Any,Any}}((plain, asker))
    # The type does not say which of these two asks, so a later getter could swap them unnoticed.
    quiet, loud = bound_to(by_ref, Ref{Any}(adds_up)).prepared, bound_to(by_ref, Ref{Any}(by_kind)).prepared
    @test typeof(quiet) === typeof(loud) && !quiet.asks && loud.asks
    unsettled = (bound_to(by_name, loose), bound_to(by_helper, (; a = plain, spare = asker)), bound_to(by_name, (; a = quiet, spare = loud)))
    for c in (called..., unsettled...)
        @test on_julias(as_given(c))
        p = replaced(c)
        @test interpret(p, v, w, true) == 9.0
        m = prepare_device(p, 1; storage = [T => 64 for T in PD.storage_types(p)])
        for run in (() -> prepare_nonallocating(p)(v, w, true), () -> launch!(m, [-1], ([NaN],), (Shared(v), Shared(w), true)))
            @test occursin(NEEDS_A_COPY, refused(run)) && visits[] == 0
        end
        @test occursin(NEEDS_A_COPY, refused(() -> storage_bound(p, v, w, true)))
    end
end

@testset "a getter that is defined later is noticed" begin
    f = (; a = plain, spare = asker, mark = LaterGetter())
    p, other = replaced(bound_to(by_name, f)), replaced(bound_to(by_name, (; a = plain, spare = asker, mark = NoGetter())))
    one, held = prepare_nonallocating(p), prepare_nonallocating(as_given(bound_to(by_name, f)))
    @test held(v, true) == 6.0
    m = prepare_device(p, 1; storage = storage_needed(p, v, w, true))
    launched(out = [NaN]) = (launch!(m, [-1], (out,), (Shared(v), Shared(w), true)); only(out))
    @test one(v, w, true) == launched() == 9.0
    # A card has no arrays of Julia's to start again with.
    cards = map(((replaced(bound_to(by_name, f)), (Shared(v), Shared(w), true), 9.0), (as_given(bound_to(by_name, f)), (Shared(v), true), 6.0))) do (p, given, want)
        card = prepare_device(p, 1; storage = [T => 64 for T in PD.storage_types(p)], derivatives = true, to = a_card)
        run(numbers, out) = launch!(card, numbers, (out,), given)
        numbers, out = [-1], [NaN]
        run(numbers, out)
        @test numbers == [0] && out == [want]
        run
    end
    @eval Base.getproperty(x::$(typeof(f)), n::Symbol) = getfield(x, n === :a ? :spare : n)
    Base.invokelatest() do
        for run in (() -> one(v, w, true), launched, () -> prepare_nonallocating(p)(v, w, true))
            @test occursin(NEEDS_A_COPY, refused(run)) && visits[] == 0
        end
        # Where nothing is copied, the kernel that is called now gets the caller's own array.
        visits[] = 0
        @test held(v, true) == 6.0 && visits[] == 1
        for run in cards
            numbers, out = [-1], [NaN]
            visits[] = 0
            @test_throws PD.NeedsJulias run(numbers, out)
            @test numbers == [-1] && isnan(only(out)) && visits[] == 0
        end
        @test prepare_nonallocating(other)(v, w, true) == 9.0
    end
end

@kernel dots(q::V, r::V) = begin
    out::Float64 = sum(q .* r)
end
@testset "a callee that stays in the storage is called as before" begin
    c = KernelCallee(dots; want = :out)
    p = Procedure(:plain; inputs = [:q => V, :r => V], outputs = (:a, :b), types = (; u = V, a = Float64, b = Float64),
        body = [Assign(:u, :q), Call(:a, c, (:q, :u)), Call(:b, c, (:q, :r))])
    args = ([3.0, 4.0], [1.0, 2.0])
    @test occursin("_with_repetitions", string(device_function(p)))
    @test all(f -> PD._with_repetitions(f, Val((1, 1))) === f, PD.device_callees(p))
    one = prepare_nonallocating(p)
    @test Tuple(one(args...)) == (25.0, 11.0)
    bytes(one, args)
    @test bytes(one, args) == 0
    m = prepare_device(p, 2; storage = storage_needed(p, args...))
    numbers, results = [-1, -1], (zeros(2), zeros(2))
    launch_bytes(m, numbers, results, map(Shared, args))
    @test launch_bytes(m, numbers, results, map(Shared, args)) == 0
    @test numbers == [0, 0] && results == ([25.0, 25.0], [11.0, 11.0])
end

end
