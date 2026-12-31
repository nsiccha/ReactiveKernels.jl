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
@traceable function scaled(xs, i)
    ys = [2x for x in xs]
    ys[1] + ys[end] + i
end
@traceable function opened(xs, i)
    ys = [unknown(x) for x in xs]
    ys[1] + i
end
@traceable function paired(a, i)
    ys = [(k, x) for (k, x) in enumerate(a)]
    length(last(ys[1])) + first(ys[1]) + i
end
@kernel lists(a::Vector{Vector{Float64}}, b::Vector{Vector{Float64}}, shared::Bool, i::Int) = begin
    observed = identified(a, b, shared, i)
    passed_on = relayed(a, b, shared, i)
end
@kernel numbers(xs::Vector{Float64}, i::Int) = begin
    scale = scaled(xs, i)
    open = opened(xs, i)
end
@kernel written_out(xs::Vector{Float64}, i::Int) = begin
    ys = [2x for x in xs]
    scale = ys[1] + ys[end] + i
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

@testset "a helper within the iterator of a comprehension collects rows too" begin
    p = beside_a_step([:a => VV, :b => VV, :shared => Bool, :item => Int], KernelCallee(lists; want = :passed_on), (:a, :b, :shared, :i))
    m = prepare_nonallocating(p)
    @test on_julias(m)
    inputs = (two_lists(3)..., false, 7)
    @test interpret(p, inputs...) == 22
    visits[] = 0
    @test m(inputs...) == 22
    @test visits[] == 1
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
    # In the kernel's own code any comprehension beside such a step takes Julia's own arrays.
    p, m = prepared(written_out, :scale, xs)
    @test on_julias(m) && why(m) == ["a kernel can keep the same vector under several names"]
    @test m(xs, 7) == interpret(p, xs, 7) == 15.0
end

end
