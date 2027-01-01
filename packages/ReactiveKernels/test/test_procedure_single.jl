module ProcedureSingleTests

# A method for one item in storage it keeps: the results and the exceptions of
# `interpret`, no allocation once the storage is there, one preparation for every size.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Test

include("procedure_cases.jl")
const SINGLE_FUNCTIONS = merge(CASE_FUNCTIONS, (; zero_columns = (col, n) -> fill!(similar(col, length(col), n), 0.0)))
const V = Vector{Float64}
f(g; outputs = 1) = FunctionCallee(nameof(g), g; outputs)

same(r, e) = e isa Reserved || (size(r) == size(e) && r ≈ e)
same(r::NamedTuple, e::NamedTuple) = keys(r) == keys(e) && all(map(same, values(r), values(e)))
thrown(f) = try f(); nothing catch e; e end
@noinline bytes(m::M, inputs::I) where {M,I} = @allocated m(inputs...)
# With little storage at first, so that a test sees whether a call needs more.
with_little(m) = (foreach(b -> resize!(b, 256), m.buffers); m)

@kernel add_row(row::Vector{Float64}, x::Vector{Float64}) = begin
    result = row .+ x
end
@testset "a loop that reads only slices of an input" begin
    p = Procedure(:rows; inputs = [:a => Matrix{Float64}, :x => V, :n => Int], outputs = :x,
        body = [Repeat(:n, [ReadSlice(:row, :a, :i; dimension = 1),
            Call(:x, KernelCallee(add_row), (:row, :x))]; index = :i)])
    m = with_little(prepare_nonallocating(update_in_place(p)))
    @test m.status_inputs === Tuple{Matrix{Float64},V,Int}
    @test only(m.by_status.calls) isa ProceduresDevice.IntoOperand{2}
    @test m.by_status.rows === Val(1)
    @test m.by_status.accumulate === Val((1, 3, 2))
    # No pass needs working storage, even if the input is larger than it.
    space = map(length, m.buffers)
    original = collect(1.0:1024)
    result = m(zeros(0, 0), original, 0)
    @test result == original && result !== original
    @test m(zeros(0, 0), result, 0) === result && result == original
    @test map(length, m.buffers) == space
    for (n, width) in ((6, 10), (100, 10), (0, 3), (3, 0), (4, 321))
        a = reshape(collect(1.0:n*width), n, width)
        x = collect(1.0:width)
        before = copy(a), copy(x)
        # A longer source needs no more space when the slices stay the same size.
        space = map(length, m.buffers)
        for k in (min(3, n), 0, n, 0)
            expected = interpret(p, a, x, k)
            got = m(a, x, k)
            @test got == expected && got !== x
            @test bytes(m, (a, x, k)) == 0
        end
        n == 100 && @test map(length, m.buffers) == space
        width == 321 && @test map(length, m.buffers) != space
        for k in (-1, n + 1)
            @test thrown(() -> m(a, x, k)) == thrown(() -> interpret(p, a, x, k))
        end
        @test m(a, x, 0) == x
        @test (a, x) == before
    end
    # A zero trip never reaches the broadcast. A singleton input can grow.
    a = [1.0 2.0 3.0; 4.0 5.0 6.0]
    @test m(a, zeros(2), 0) == zeros(2)
    @test_throws DimensionMismatch m(a, zeros(2), 1)
    @test_throws DimensionMismatch m(a, zeros(2), 3)
    @test_throws ArgumentError m(zeros(0, 3), zeros(2), 1)
    @test m(a, [1.0], 2) == interpret(p, a, [1.0], 2)
    @test m(Shared(a), ones(3), 2) == interpret(p, a, ones(3), 2)

    # Both inputs may share storage, even with the result of the previous call.
    x = m(zeros(0, 4), [2.0, 3.0, 5.0, 7.0], 0)
    a = reshape(x, 1, :)
    expected = interpret(p, a, x, 1)
    @test m(a, x, 1) == expected

    # The running vector fits the existing space. A second vector for the
    # row would require more. Exercise both choices with the same method.
    space = map(length, m.buffers)
    a = reshape(collect(1.0:6144), 6, :)
    x = ones(1024)
    before = copy(a)
    @test (@inferred m(a, x, 3)) == interpret(p, a, x, 3)
    @test bytes(m, (a, x, 3)) == 0
    @test map(length, m.buffers) == space
    @test_throws DimensionMismatch m(a, zeros(2), 7)
    @test_throws ArgumentError m(a, x, 7)
    @test m(a, [1.0], 3) == interpret(p, a, [1.0], 3)
    @test a == before && x == ones(1024)
    previous = m(a, collect(1.0:6144), 0)
    overlap = reshape(previous, 6, :)
    expected = interpret(p, overlap, x, 3)
    @test m(overlap, x, 3) == expected
    @test m(ones(2, 10), ones(10), 2) == fill(3.0, 10)

    q = Procedure(:plane; inputs = [:a => Array{Float64,3}, :i => Int], outputs = :plane,
        body = [ReadSlice(:plane, :a, :i; dimension = 1, origin = 0)])
    plane = prepare_single(q)
    a = reshape(collect(1.0:24), 2, 3, 4)
    @test plane(a, 1) == a[2, :, :]
    @test plane(Shared(a), 0) == a[1, :, :]
    @test_throws ArgumentError plane(a, 2)
end

@kernel subtract_row(x::Vector{Float32}, row::Vector{Float32}) = begin
    result = x .- row
end
@testset "a checked row loop can fill its result directly" begin
    function subtract(origin)
        p = Procedure(:subtract; inputs = [:x => Vector{Float32}, :n => Int, :a => Matrix{Float32}],
            outputs = :x, body = [Repeat(:n, [ReadSlice(:row, :a, :i; dimension = 1, origin),
                Call(:x, KernelCallee(subtract_row), (:x, :row))]; index = :i)])
        p, with_little(prepare_single(p))
    end
    p, m = subtract(1)
    # The result already fits. A packed row fits too, but a second
    # vector of the same size would require the arena to grow.
    space = map(length, m.buffers)
    a, x = reshape(collect(1f0:576f0), 3, 192), fill(-1f0, 192)
    before = copy(a), copy(x)
    r = m(x, 0, a)
    for k in (3, 1, 2)
        fill!(r, NaN32)
        @test (@inferred m(x, k, a)) === r
        @test r == interpret(p, x, k, a)
        @test bytes(m, (x, k, a)) == 0
    end
    @test map(length, m.buffers) == space
    @test (a, x) == before
    # A later invalid read must not leave the previous result half filled.
    saved = copy(r)
    @test_throws ArgumentError m(x, 4, a)
    @test r == saved
    @test_throws DimensionMismatch m(ones(Float32, 2), 4, a)
    @test r == saved
    # A previous result can be the source. Reading it into private
    # storage can require growth and a retry.
    @test m(r, 2, a) == interpret(p, saved, 2, a)
    @test m(x, 3, a) == interpret(p, x, 3, a)
    # A different origin can fail even with a count within the row extent.
    q, shifted = subtract(0)
    @test shifted.by_status.accumulate === nothing
    keep = shifted(x, 2, a)
    @test keep == interpret(q, x, 2, a)
    saved = copy(keep)
    @test_throws ArgumentError shifted(x, 3, a)
    @test keep == saved
end

@testset "a returned or overwritten row needs its own storage" begin
    a, x = ones(6, 1024), fill(2.0, 1024)
    for (out, result) in ((:row, :row), (:row, :x), (:x, :row))
        p = Procedure(:keep_row; inputs = [:x => V, :a => Matrix{Float64}, :i => Int],
            outputs = result, body = [ReadSlice(:row, :a, :i; dimension = 1),
                Call(out, KernelCallee(add_row), (:row, :x))])
        m = prepare_single(p)
        @test m.by_status.rows === nothing
        @test m(x, a, 1) == interpret(p, x, a, 1)
        @test a == ones(6, 1024) && x == fill(2.0, 1024)
    end
end

@testset "only a private argument can hold a broadcast result" begin
    c = KernelCallee(add_row)
    inputs = [:x => V, :y => V]
    x = collect(1.0:100)
    before = copy(x)
    p = Procedure(:twice; inputs, outputs = (:x, :y),
        body = [Call(:x, c, (:x, :x))])
    m = prepare_single(p)
    @test only(m.by_status.calls) isa ProceduresDevice.IntoOperand{1}
    @test m(x, x) == (x = 2 .* before, y = before)
    @test x == before

    p = Procedure(:shared; inputs, outputs = (:x, :y),
        body = [Assign(:y, :x), Call(:x, c, (:x, :y))])
    m = prepare_single(p)
    @test m.by_status.calls === m.callees
    @test m(x, zeros(1)) == (x = 2 .* before, y = before)

    p = Procedure(:different; inputs, outputs = (:x, :y),
        body = [Call(:x, c, (:x, :y)), Call(:y, c, (:x, :y))])
    m = prepare_single(p)
    @test m.by_status.calls === m.callees
    @test m(x, x) == (x = 2 .* before, y = 3 .* before)
    @test x == before

    p = Procedure(:required; inputs = [:x => V, :n => Int], outputs = :x,
        body = [Repeat(:n, [Call(:x, c, (:x, :x))]; at_least_once = true)])
    m = prepare_single(p)
    @test_throws ArgumentError m(x, 0)
    @test m(x, 2) == 4 .* before
end

@kernel two_steps(a::Vector{Float32}, b::Vector{Float32}) = begin
    c = a .* b
    result = c .- a
end
@testset "a temporary runs out of storage before a second broadcast" begin
    p = Procedure(:two_steps; inputs = [:a => Vector{Float32}, :b => Vector{Float32}], outputs = :x,
        body = [Call(:x, KernelCallee(two_steps), (:a, :b))])
    m = prepare_single(p)
    @test m.status_inputs === Tuple{Vector{Float32},Vector{Float32}}
    # The inputs fit, but the product does not. Its empty stand-in must
    # not turn the storage failure into a shape error at the subtraction.
    a, b = collect(1f0:100f0), fill(3f0, 100)
    space = map(length, m.buffers)
    @test m(a, b) == interpret(p, a, b)
    @test map(length, m.buffers) != space
    @test bytes(m, (a, b)) == 0
    @test_throws DimensionMismatch m(a, b[1:end-1])
    @test m(a, b) == interpret(p, a, b)
end

# A product of an author's own matrix type, whose source is registered for kernels.
struct ScaledRows <: AbstractMatrix{Float64}
    scale::Float64
    rows::Matrix{Float64}
end
Base.size(A::ScaledRows) = size(A.rows)
Base.getindex(A::ScaledRows, i::Int, j::Int) = A.scale * A.rows[i, j]
@traceable Base.:*(A::ScaledRows, b::AbstractVector{Float64}) = A.scale .* (A.rows * b)
@kernel multiply_row(row::Vector{Float64}, x::Vector{Float64}) = begin
    result = row .* x
end
@testset "a registered product of another type leaves numbers to Julia's" begin
    F = Vector{Float32}
    p = Procedure(:two_steps; inputs = [:a => F, :b => F], outputs = :x,
        body = [Call(:x, KernelCallee(two_steps), (:a, :b))])
    m = prepare_single(p)
    # The product is bound to the slot's storage now, and the path without a handler takes its plain name.
    @test any(!isnothing, only(m.callees).callables)
    @test m.status_inputs === Tuple{F,F}
    @test all(isnothing, only(m.by_status.calls).callables)
    a, b = collect(1f0:100f0), fill(3f0, 100)
    space = map(length, m.buffers)
    @test m(a, b) == interpret(p, a, b)
    @test map(length, m.buffers) != space
    @test bytes(m, (a, b)) == 0
    @test_throws DimensionMismatch m(a, b[1:end-1])
    @test m(a, b) == interpret(p, a, b)

    # A loop over rows still collects its product in the result.
    p = Procedure(:rows; inputs = [:a => Matrix{Float64}, :x => V, :n => Int], outputs = :x,
        body = [Repeat(:n, [ReadSlice(:row, :a, :i; dimension = 1),
            Call(:x, KernelCallee(multiply_row), (:row, :x))]; index = :i)])
    m = prepare_single(p)
    @test only(m.by_status.calls) isa ProceduresDevice.IntoOperand{2}
    @test m.by_status.accumulate === Val((1, 3, 2))
    a, x = 1 .+ reshape(collect(1.0:60), 6, 10) ./ 60, collect(1.0:10)
    for n in (6, 0, 3)
        @test m(a, x, n) == interpret(p, a, x, n)
        @test bytes(m, (a, x, n)) == 0
    end

    # A registered method that takes these numbers itself keeps the handler.
    marked(S) = ReactiveKernels._TracedFunction(min, (ReactiveKernels._TracedMethod{S,2}(nothing),), Any[])
    leaves(S, op = :min) = ReactiveKernels._leaves_floats(marked(S), GlobalRef(Base, op))
    @test leaves(Tuple{typeof(min),ScaledRows,Vector{Float64}})
    @test leaves(Tuple{typeof(min),Int,Float64})
    @test !leaves(Tuple{typeof(min),ScaledRows,Vector{Float64}}, :max)
    @test !leaves(Tuple{typeof(min),Float32,Float32})
    @test !leaves(Tuple{typeof(min),T,T} where {T<:Real})
    @test !leaves(Tuple{typeof(min),Vararg{Any}})
end

only_arrays(v::Vector{Float64}) = sum(v)
@kernel later_array(v::Vector{Float64}) = begin
    result = v[1] < 0 ? only_arrays(v) : sum(v)
end
@testset "a later branch needs Julia's arrays" begin
    p = Procedure(:on_branch; inputs = [:a => V], outputs = :result,
        body = [Call(:result, KernelCallee(later_array), :a)])
    m = prepare_single(p)
    x = [1.0, 2.0, 3.0]
    @test m.status_inputs === Union{}
    @test m(x) == sum(x)
    @test !occursin("Julia's own arrays", string(m))
    @test m(-x) == sum(-x)
    @test occursin("only_arrays", string(m))
    @test m(x) == sum(x)
end

@testset "the shared cases for one item" begin
    for case in PROCEDURE_CASES, p in (case.procedure, update_in_place(case.procedure))
        m = prepare_single(p; externals = SINGLE_FUNCTIONS)
        for arguments in case.arguments
            expected = interpret(p, arguments...; externals = CASE_FUNCTIONS)
            kept = deepcopy(arguments)
            @test same(m(arguments...), expected)
            bytes(m, arguments)
            @test bytes(m, arguments) == 0
            @test isequal(arguments, kept)
        end
        for (arguments, site) in case.failures
            e = thrown(() -> interpret(p, arguments...; externals = CASE_FUNCTIONS))
            @test thrown(() -> m(arguments...)) == e
        end
    end
end

# The column `no allocation` of `procedure_table.txt`: a run counts as different
# also when it allocates or writes into an input. Each case is compiled for
# itself, so the two orders here are those that use every transform. All orders
# were run for 0.2.342, with the same result.
single_check(cases) = map(cases) do d
    m = prepare_single(d.procedure; externals = SINGLE_FUNCTIONS)
    count(eachindex(d.arguments)) do k
        arguments, expected = d.arguments[k], d.expected[k]
        kept = deepcopy(arguments)
        right = Base.invokelatest(same, Base.invokelatest(m, arguments...), expected)
        Base.invokelatest(bytes, m, arguments)
        !(right && Base.invokelatest(bytes, m, arguments) == 0 && isequal(arguments, kept))
    end
end

@testset "methods after every transform, for one item" begin
    @test same_table(["no allocation" => single_check];
        orders = [[:cut, :together, :in_place], [:cut, :together, :batched, :in_place]])
end

# One HMC transition: leapfrog steps, then the choice between two points.
moved(x, v, h) = x .+ h .* v
halved(h) = h / 2
halves(x) = x ./ 2
total(value, v) = value - sum(abs2, v) / 2
slope(q) = (-sum(abs2, q) / 2, .-q)
accepts(u, new, old) = log(u) < new - old
const HMC = let S = External(:slope; inputs = (V,), outputs = (Float64, V))
    Procedure(:hmc; inputs = [:q => V, :v => V, :u => Float64, :h => Float64, :steps => Int], outputs = (:q, :value, :accepted), types = (; accepted = Bool),
        body = [Call((:value, :g), S, :q), Call(:old, f(total), (:value, :v)), Call(:half, f(halved), :h), Copy(:x, :q), Copy(:logp, :value),
            Repeat(:steps, [Call(:v, f(moved), (:v, :g, :half)), Call(:x, f(moved), (:x, :v, :h)), Call((:logp, :g), S, :x), Call(:v, f(moved), (:v, :g, :half))]),
            Call(:new, f(total), (:logp, :v)), Call(:accepted, f(accepts), (:u, :new, :old)),
            If(:accepted, [Copy(:q, :x), Copy(:value, :logp)], Step[])])
end

@testset "one HMC transition of any size" begin
    wants_arrays(q::V) = slope(q)
    # It keeps its result, as a gradient prepared elsewhere does.
    own = zeros(0)
    keeps_own(q::V) = (length(own) == length(q) || resize!(own, length(q)); own .= .-q; (-sum(abs2, q) / 2, own))
    for (name, given) in ("array code" => slope, "a function of an `Array`" => OnArrays(wants_arrays, [0.0]), "one without `OnArrays`" => keeps_own)
        m = prepare_single(HMC; externals = (; slope = given))
        for n in (3, 100, 1000, 7), u in (0.3, 1.0)
            q, v = [sin(i) for i in 1:n], [cos(3i) for i in 1:n]
            expected = interpret(HMC, q, v, u, 0.9, 5; externals = (; slope))
            @test same(m(q, v, u, 0.9, 5), expected)
            name == "a function of an `Array`" || @test bytes(m, (q, v, u, 0.9, 5)) == 0
            # What it returned, as its next input: a chain.
            state, reference = q, q
            for _ in 1:3
                state, reference = m(state, v, u, 0.9, 5).q, interpret(HMC, reference, v, u, 0.9, 5; externals = (; slope)).q
            end
            @test state ≈ reference
        end
    end
    # The method says which function gets copies; one that takes any array gets none.
    m = prepare_single(HMC; externals = (; slope = wants_arrays))
    @test string(m) == "SingleMethod(hmc), which copies the arrays for `wants_arrays`"
    @test string(prepare_single(HMC; externals = (; slope))) == "SingleMethod(hmc)"
    # Also one of two arrays of the same type, whichever that is.
    S = External(:joined; inputs = (V, V), outputs = (V,))
    p = Procedure(:joins; inputs = [:x => V], outputs = (:y,), body = [Call(:z, f(halves), :x), Call(:y, S, (:x, :z))])
    joined(a::T, b::T) where {T} = a .+ b
    m = prepare_single(p; externals = (; joined))
    @test m([1.0, 3.0]) == [1.5, 4.5] && (bytes(m, ([1.0, 3.0],)); bytes(m, ([1.0, 3.0],))) == 0 && string(m) == "SingleMethod(joins)"
end

# Forty arrays that every pass exchanges, a hundred inputs that are written before
# they are read. Base's `map`, `min` and splatting of so many box their values.
@generated direct(f, t::Tuple) = :(f($((:(getfield(t, $k)) for k in 1:fieldcount(t))...)))
@noinline direct_bytes(m::M, inputs::I) where {M,I} = @allocated direct(m, inputs)
plus(x, y) = x .+ y
@testset "a method with many inputs and many arrays in its loop" begin
    kept, unread = [Symbol(:a, k) for k in 1:40], [Symbol(:b, k) for k in 1:100]
    p = Procedure(:many; inputs = [[n => V for n in kept]; [n => V for n in unread]; :steps => Int], outputs = (:a1, :a40, :last),
        body = [Assign(unread, fill(:a1, 100)), Assign([:last], [:a2]),
            Repeat(:steps, [Call(:sum, f(plus), (:a1, :b7)), Assign(kept, [kept[2:end]; :sum]), Assign([:last], [:sum])])])
    m = prepare_single(p)
    for n in (3, 200), steps in (0, 1, 50)
        given = ((fill(Float64(k), n) for k in 1:40)..., (fill(NaN, k % 3) for k in 1:100)..., steps)
        @test same(m(given...), interpret(p, given...))
        direct_bytes(m, given)
        @test direct_bytes(m, given) == 0
    end
end

@testset "a callee that throws when the storage has run out" begin
    # The array without entries that it then gets is too short for the view.
    leading(x) = (y = 2 .* x; sum(view(y, 1:3)))
    p = Procedure(:leading; inputs = [:x => V], outputs = :s, body = [Call(:s, f(leading), :x)])
    m = prepare_single(p)
    for n in (200, 3000, 10)
        @test m(ones(n)) == 6.0
        @test bytes(m, (ones(n),)) == 0
    end
    @test_throws BoundsError m(ones(2))
    @test m(ones(4)) == 6.0
    @test Dict(storage_needed(p, ones(3000)))[Float64] >= 6000
    # A slot without room reports it, and the others run.
    many = prepare_device(p, 2; storage = [Float64 => 8, Int => 0, Bool => 0])
    numbers, sums = zeros(Int, 2), zeros(2)
    launch!(many, numbers, (sums,), (ones(5, 2),))
    @test all(==(ProceduresDevice.OUT_OF_STORAGE), numbers)
    launch!(many, numbers, (sums,), (ones(4, 2),))
    @test numbers == [0, 0] && sums == [6.0, 6.0]
end

# `failed` has what the first run found. The second one, with Julia's own arrays, starts anew.
@testset "an error of the second run, after storage ran out in the first" begin
    whole(y::Vector{Float64}) = length(y) > 400 ? error("too many entries") : sum(y)
    p = Procedure(:whole; inputs = [:x => V], outputs = :s, body = [Call(:s, f(x -> whole(2 .* x)), :x)])
    m = prepare_single(p)
    @test thrown(() -> m(ones(500))) == ErrorException("too many entries")
    @test m(ones(400)) == 800.0
    many = prepare_device(p, 2; storage = [Float64 => 600, Int => 0, Bool => 0])
    @test thrown(() -> launch!(many, zeros(Int, 2), (zeros(2),), (ones(500, 2),))) == ErrorException("too many entries")
end

@testset "a loop moves what stays when its storage gets short" begin
    D = ProceduresDevice
    n, counts = D.WAITS_FOR, zeros(Int, D._own_numbers(3))
    # The entries in use after a pass that keeps two names of one array and gives back `gone`
    # entries, of a loop that starts after `before` others.
    function after_pass(length, before, gone, slots = OneSlot())
        fill!(counts, 0)
        GC.@preserve counts begin
            arena = Arena((zeros(length), zeros(Int, 8)), D.OwnCounters{false}(pointer(counts), 3), 1, slots)
            allocate(arena, Float64, (before,))
            top = D.mark(arena)
            allocate(arena, Float64, (gone,))
            a = copyto!(allocate(arena, Float64, (2,)), D.SharedArray(arena, [3.0, 4.0]))
            x, (y, k) = D.compact(arena, top, (a, (a, 7)))
            @test x === y && k == 7 && x == [3.0, 4.0]
            @test status(arena) == 0
            D.used(arena, Float64)
        end
    end
    @test after_pass(8n, 0, 10) == 12
    @test after_pass(8n, 0, n - 2) == n
    @test after_pass(8n, 0, n - 1) == 2
    @test after_pass(8n, 3n, 10) == 3n + 12
    @test after_pass(8n, 4n, 10) == 4n + 2
    @test after_pass(32, 0, 14) == 16
    @test after_pass(32, 0, 15) == 2
    # A slot among several has only the storage that it was given.
    @test after_pass(8n, 0, 10, 1) == after_pass(8n, 0, 10, D.InTurn(1)) == 2
end

@testset "the arrays that a pass keeps name one arena" begin
    D = ProceduresDevice
    counts = zeros(Int, D._own_numbers(3))
    GC.@preserve counts begin
        arena = Arena((zeros(8), zeros(Int, 8)), D.OwnCounters{false}(pointer(counts), 3), 1, OneSlot())
        a, b = allocate(arena, Float64, (2,)), allocate(arena, Int, (2, 1))
        kept = (a, (b, 1.0), (rows = a,))
        # Otherwise each brings its own copy, and a loop carries all of them from pass to pass.
        for (g, others) in ((D._in_arena, ()), (D._compact, (typeof(D.mark(arena)),)))
            types = Tuple{typeof(arena),others...,typeof(kept),(isempty(others) ? () : (typeof(D._move_down!),))...}
            made = filter(x -> Meta.isexpr(x, :new) && x.args[1] <: ArenaArray, first(only(code_typed(g, types))).code)
            @test length(made) == 3 && all(x -> x.args[2] === Core.Argument(2), made)
        end
    end
end

# Passes that take storage, inside others, on few and on many entries. Each length runs on
# with the storage of its first call, however many passes there are.
@testset "loops in loops, with more passes than their storage holds" begin
    p = Procedure(:nested; inputs = [:x => V, :outer => Int, :inner => Int], outputs = (:x, :best, :first),
        body = [Assign([:best, :first], [:x, :x]),
            Repeat(:outer, [Call(:y, f(plus), (:x, :best)),
                Repeat(:inner, [Call(:z, f(plus), (:y, :x)), Call(:low, f(z -> sum(z) < 0), :z),
                    If(:low, [Assign([:y, :best], [:z, :y])], [Call(:y, f(z -> .-z ./ 3), :z)])]),
                Assign([:x, :best], [:y, :x])])])
    m = prepare_single(p)
    for n in (3, 40, 1500)
        x = [sin(k) for k in 1.0:n]
        m(x, 2, 2)
        space = map(length, m.buffers)
        for (outer, inner) in ((0, 3), (1, 0), (2, 3), (40, 30))
            @test same(m(x, outer, inner), interpret(p, x, outer, inner))
            @test bytes(m, (x, outer, inner)) == 0
        end
        @test map(length, m.buffers) == space
    end
end

# A slice along the first axis has its entries one first extent apart, at every rank.
@testset "slices written along the first axis" begin
    for (whole, part) in ((zeros(3, 4), [1.0, 2.0, 3.0, 4.0]), (ones(Float32, 3, 2, 4), reshape(collect(1f0:8f0), 2, 4)),
            (zeros(3, 0), Float64[])), add in (false, true)
        p = Procedure(:rows; inputs = [:a => typeof(whole), :v => typeof(part), :n => Int, :first => Int], outputs = :a,
            body = [Repeat(:n, [Call(:at, f(+), (:i, :first)), Call(:w, f((v, i) -> v .* i), (:v, :i)),
                ReplaceSlice(:a, :a, :at, :w; dimension = 1, add)]; index = :i)])
        m = prepare_nonallocating(update_in_place(p))
        before = copy(whole)
        for (n, first) in ((3, 0), (2, 1), (0, 0))
            @test same(m(whole, part, n, first), interpret(p, whole, part, n, first))
            @test bytes(m, (whole, part, n, first)) == 0
        end
        @test whole == before
        # A position outside the array is an error, and nothing outside it is written.
        @test_throws ArgumentError m(whole, part, 3, 1)
        @test_throws ArgumentError m(whole, part, 1, -1)
        @test same(m(whole, part, 3, 0), interpret(p, whole, part, 3, 0))
        isempty(part) || @test_throws DimensionMismatch m(whole, similar(part, map(n -> n - 1, size(part))), 1, 0)
    end
end

@testset "a callee over the slices of an array without slices" begin
    entered = Ref(0)
    first_entry(x) = (entered[] += 1; x[1])
    p = Procedure(:mapped; inputs = [:x => Matrix{Float64}], outputs = :s, body = [Call(:s, Mapped(f(first_entry), (true,)), :x)])
    m = prepare_single(p)
    @test_throws ArgumentError m(zeros(2, 0))
    @test entered[] == 0
    @test m([1.0 2.0; 3.0 4.0]) == [1.0, 2.0]
end

# Julia compiles a generated function once for each text, so a method prepared
# twice must give the same one, its loops included.
@testset "a method prepared again is compiled already" begin
    first, second = (prepare_single(HMC; externals = (; slope)) for _ in 1:2)
    @test typeof(first) === typeof(second)
end

@testset "arrays of its own for every method" begin
    slopes = OnArrays(q::V -> slope(q), [0.0])
    a, b = (prepare_single(HMC; externals = (; slope = slopes)) for _ in 1:2)
    kept(m) = only(c for c in m.callees if c isa OnArrays).kept[1]
    a([1.0, 2.0], [0.0, 0.0], 0.5, 0.1, 1); b(ones(3), zeros(3), 0.5, 0.1, 1)
    @test length(kept(a).value) == 2 && length(kept(b).value) == 3
end

@testset "the number of inputs, and an input nobody reads" begin
    double(x) = 2 .* x
    p = Procedure(:double; inputs = [:z => ComplexF64, :r => UnitRange{Int}, :x => V], outputs = :y, body = [Call(:y, f(double), :x)])
    m = prepare_single(p)
    @test m(1.0im, 1:2, [1.0, 2.0]) == [2.0, 4.0]
    @test_throws "takes 3 arguments, not 4" m(1.0im, 1:2, [1.0, 2.0], 99)
    @test_throws "takes 3 arguments, not 2" m(1.0im, 1:2)
end

@testset "what goes wrong inside a callee, and shared data" begin
    beyond(x, n) = x[n]
    joined(x, y) = x .+ y
    largest(x) = maximum(x)
    p(g, second) = prepare_single(Procedure(:one; inputs = [:x => V, :y => second], outputs = (:z,), body = [Call(:z, f(g), g === largest ? :x : (:x, :y))]))
    @test_throws ArgumentError p(beyond, Int)([1.0], 2)
    @test p(beyond, Int)([1.0, 5.0], 2) == 5.0
    @test_throws DimensionMismatch p(joined, V)([1.0, 2.0], [1.0, 2.0, 3.0])
    @test p(joined, V)([1.0, 2.0], [3.0]) == [4.0, 5.0]
    @test_throws ArgumentError p(largest, Int)(Float64[], 1)
    m, x, y = p(joined, V), collect(1.0:2000.0), ones(2000)
    @test m(Shared(x), Shared(y)) == x .+ 1
    bytes(m, (Shared(x), Shared(y)))
    @test bytes(m, (Shared(x), Shared(y))) == 0 && x == 1.0:2000.0
end

end
