module ProcedureDeviceRepeatedArgumentTests

# A callee that needs Julia's own arrays gets a converted copy of each argument. Arguments
# that the steps of the method prove to be one array are one there too, as for `===`.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
import Enzyme
using Test

const PD = ProceduresDevice
const V = Vector{Float64}

@kernel asks_itself(q::AbstractVector{Float64}, r::AbstractVector{Float64}) = begin
    out::Float64 = (q isa Vector ? 2 * sum(q) : 0.0) + (q === r ? 100.0 : 0.0)
end
@kernel keeps_vectors(q::V, r::V) = begin
    rows = [x for x in (q, r)]
    out::Float64 = 2 * sum(rows[1]) + (q === r ? 100.0 : 0.0)
end
only_arrays(x::V, y::V) = 2 * sum(x) + (x === y ? 100.0 : 0.0)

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
    for c in (asking, keeping, FunctionCallee(:only_arrays, only_arrays))
        p = stepped([Assign(:u, :q), Call(:a, c, (:q, :u)), Call(:b, c, (:q, :r))]; u = V)
        m = in_a_slot(p, inputs(), (112.0, 12.0))
        @test !isempty(PD._whys(m.callees, m.later))
    end
end

product(q, r) = sum(q .* r)
# In Julia a write into one of them is in the other. A callee that only takes an `Array` has
# copies, so no later step sees what it writes.
@testset "one array given for two inputs" begin
    into(x, y) = (x[1] = 10.0; sum(y))
    into_arrays(x::V, y::V) = into(x, y)
    total = Call(:b, FunctionCallee(:total, sum), :r)
    for (f, after) in ((into, 13.0), (into_arrays, 6.0))
        c = FunctionCallee(:into, f)
        for (types, steps) in ((;) => [Call(:a, c, (:q, :r))], (; u = V) => [Assign(:u, :q), Call(:a, c, (:u, :r))],
                               (;) => [If(:flag, [Copy(:r, :r)]), Call(:a, c, (:q, :r))])
            m = prepare_nonallocating(stepped([steps; total]; types...))
            x = [3.0, 3.0]
            for _ in 1:2
                @test Tuple(m(x, x, false, 3)) == (13.0, after)
                @test Tuple(m(x, copy(x), false, 3)) == (6.0, 6.0)
                @test x == [3.0, 3.0]
            end
            f === into && @test bytes(m, (x, x, false, 3)) == 0
        end
    end
    # A step gives its name a new array.
    replaced = [Call(:a, FunctionCallee(:number, float), :n), ReplaceSlice(:q, :q, :n, :a; dimension = 1), total]
    for p in (stepped(replaced), update_in_place(stepped(replaced)))
        @test Tuple(prepare_nonallocating(p)(fill([3.0, 3.0], 2)..., true, 1)) == (1.0, 6.0)
    end
    # The derivative is that in `q` alone.
    p = Procedure(:slope; inputs = [:q => V, :r => V], outputs = (:value, :g),
        body = [Call((:value, :g), External(:f; inputs = (V, V), outputs = (Float64, V)), (:q, :r))])
    x = [3.0, 4.0]
    @test Tuple(prepare_nonallocating(p; externals = (; f = DeviceGradient(product)))(x, x)) == (25.0, x)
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
    s::Float64 = q isa Vector ? sum(q) : 0.0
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
