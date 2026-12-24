module ProcedureDeviceKernelTests

# Kernels as `ReactiveKernels` generates them, called by a method in its device
# form: the same results as the interpreter and no allocation.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using KernelAbstractions: KernelAbstractions
using Test

const V, M = Vector{Float64}, Matrix{Float64}

@kernel spring(q::Vector{Float64}, stiffness::Vector{Float64}) = begin
    force = -stiffness .* q
    energy = -sum(q .* force) / 2
end
@kernel moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y = x .+ h .* v
end
@kernel halved(h::Float64) = begin
    half = h / 2
end
@kernel regression(beta::Vector{Float64}, X::Matrix{Float64}, y::Vector{Float64}, s::Float64) = begin
    eta = X * beta
    r = (y .- eta) ./ s
    lp = -sum(abs2, r) / 2 - length(y) * log(s)
end
@kernel plated(x::Vector{Float64}, m::Float64) = begin
    cells::Vector{Float64} = plate(x) do xi
        -(xi - m)^2 / 2
    end
    lp = sum(cells)
end
# Locals the author gave an array type: in the arena too, converted as declared.
@kernel declared(x::Vector{Float64}, counts::Vector{Int}, h::Float64) = begin
    y::Vector{Float64} = x .+ h
    z::Vector{Float64} = counts .* 1
    total = sum(y .* z)
end
# Comprehensions: in the kernel's own code, in an expression with a function of
# its own, over two ranges, converted to a stated type, and one in another.
@kernel comprehended(a::Float64, xs::Vector{Float64}) = begin
    y = [a * x + sum(exp.(-x .* xs)) for x in xs]
    table = [a * x + k for x in xs, k in 1:2]
    whole = Float64[k for k in eachindex(xs)]
    nested = [sum([x * z for z in xs]) for x in xs]
    total = sum(y) + sum(table) + sum([x^2 for x in xs])
end
# Pairs of values; entries that the arena has no room for, and a number of them
# that only a run tells, which stay Julia's own arrays.
@kernel listed(xs::Vector{Float64}, both::Tuple{Vector{Float64},Vector{Float64}}) = begin
    paired = [a * k + b for (k, (a, b)) in enumerate(zip(xs, 1:3))]
    summed = sum(both[1]) - 2 * sum(both[2])
    large = [x for x in Iterators.filter(>(1), xs)]
    pairs_of = sum(first, [(x, 2x) for x in xs])
    small = sum([Int32(2) for x in xs])
end
# Kernels that call one with comprehensions, whose code has names of its own: other
# names than the caller's, the same ones in another order, and called twice.
@kernel reads_at(steps::Vector{Float64}, k::Float64) = begin
    lengths = [2.0 * s for s in steps]
    reads = [exp(-k * l) for l in lengths]
    return reads
end
@kernel steps_down(p::Float64, q::Float64) = begin
    out = [p - q * i for i in 1:3]
    return out
end
@kernel calls_reads(x::Vector{Float64}, rate::Float64) = begin
    out = reads_at(x, rate) .* 1.5
end
@kernel calls_swapped(q::Float64, p::Float64) = begin
    out = steps_down(q, p) .* 1.0
end
@kernel calls_twice(k::Float64, steps::Vector{Float64}) = begin
    once = reads_at(steps, k)
    out = once .+ reads_at(once, 2.0 * k)
end
# A division by an exponential is rewritten to a call that takes the exponential
# as an argument.
@kernel log_scale(x::Vector{Float64}, s::Float64) = begin
    z = (x .- 1) ./ exp(s)
    lp = -sum(abs2, z) / 2 - length(x) * s
end
@noinline bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)
@noinline bytes_of(m::F, inputs::I) where {F,I} = @allocated m(inputs...)

destination(x::Number, slots) = zeros(typeof(x), slots)
destination(x::AbstractArray, slots) = zeros(eltype(x), size(x)..., slots)
part(x, s) = ndims(x) == 1 ? x[s] : Array(selectdim(x, ndims(x), s))
values_of(x) = x isa NamedTuple ? Tuple(x) : (x,)

# Every slot against the interpreter; a vector of numbers is one per slot.
function check(p, slots, inputs; externals = (;))
    at(s) = map(x -> x isa Shared ? x.array : x isa AbstractArray ? part(x, s) : x, inputs)
    expected = [values_of(interpret(p, at(s)...; externals)) for s in 1:slots]
    storage = storage_needed(p, at(1)...; externals)
    m = prepare_device(p, slots; storage, externals)
    results = map(x -> destination(x, slots), expected[1])
    numbers = launch!(m, fill(-1, slots), results, inputs)
    @test all(iszero, numbers)
    @test all(s -> all(((r, e),) -> part(r, s) ≈ e, zip(results, expected[s])), 1:slots)
    bytes(m, numbers, results, inputs)
    @test bytes(m, numbers, results, inputs) == 0
    m
end

@testset "a trajectory made of kernels" begin
    move, target = KernelCallee(moved), KernelCallee(spring; want = (:energy, :force))
    p = Procedure(:trajectory; inputs = [:q => V, :p => V, :stiffness => V, :h => Float64, :steps => Int], outputs = (:q, :p, :energy),
        body = [Call(:half, KernelCallee(halved), :h), Call((:energy, :force), target, (:q, :stiffness)),
            Repeat(:steps, [Call(:p, move, (:p, :force, :half)), Call(:q, move, (:q, :p, :h)),
                Call((:energy, :force), target, (:q, :stiffness)), Call(:p, move, (:p, :force, :half))])])
    slots = 4
    q, v = [sin(i * s) for i in 1:3, s in 1:slots], [cos(i + s) for i in 1:3, s in 1:slots]
    for form in (p, update_in_place(p))
        check(form, slots, (q, v, Shared([1.0, 4.0, 0.5]), 0.1, [5, 2, 0, 9]))
    end
end

# On a processor the slots run one after another in the storage of one. A slot has the same
# room as on a GPU, one that fails leaves the next ones alone, and a kernel moves whole.
@testset "slots that run in turn" begin
    p = Procedure(:step; inputs = [:x => V, :v => V, :h => Float64], outputs = (:y,), body = [Call(:y, KernelCallee(moved), (:x, :v, :h))])
    x, v = [sin(i * s) for i in 1:5, s in 1:3], [cos(i + s) for i in 1:5, s in 1:3]
    storage = storage_needed(p, x[:, 1], v[:, 1], 0.1)
    # The launches of a method that keeps nothing need no more than one slot's part.
    m = prepare_device(p, 3; storage)
    foreach(b -> b isa Vector{Float64} && fill!(view(b, length(b)÷3+1:length(b)), NaN), m.buffers)
    y = zeros(5, 3)
    @test all(iszero, launch!(m, fill(-1, 3), (y,), (x, v, 0.1))) && y ≈ x .+ 0.1 .* v
    @test all(b -> !(b isa Vector{Float64}) || all(isnan, view(b, length(b)÷3+1:length(b))), m.buffers)
    short = prepare_device(p, 3; storage = [T => T === Float64 ? n - 1 : n for (T, n) in storage])
    @test !any(iszero, launch!(short, fill(0, 3), (y,), (x, v, 0.1)))
    kernel = ReactiveKernels._device_binding(KernelCallee(moved))
    @test KernelAbstractions.Adapt.adapt(Array, kernel) isa typeof(kernel)
end

# From 32 entries on Base's `map` over the inputs would allocate at every launch.
@testset "a method with many inputs, most of them written before they are read" begin
    unread = [Symbol(:b, k) for k in 1:40]
    p = Procedure(:many; inputs = [:q => V; [n => V for n in unread]; :h => Float64], outputs = (:q, :b40),
        body = [Assign(unread, fill(:q, 40)), Call(:q, KernelCallee(moved), (:q, :b7, :h))])
    check(p, 3, ([1.0 2.0 3.0; 4.0 5.0 6.0], (fill(NaN, 2, 3) for _ in unread)..., 0.5))
end

@testset "a matrix product, a plate and bound data" begin
    X, y = [1.0 2.0; 0.5 -1.0; 3.0 0.25], [0.5, -1.0, 2.0]
    p = Procedure(:densities; inputs = [:beta => V, :m => Float64], outputs = (:a, :b, :c),
        body = [Call(:a, KernelCallee(regression; bound = (; X, y, s = 1.3)), :beta),
            Call(:b, KernelCallee(plated), (:beta, :m)),
            Call(:c, External(:cells; inputs = (Float64,), outputs = (Float64,)), :m)])
    check(p, 3, ([0.5 1.0 -1.0; -0.2 0.3 0.4], [0.4, 0.0, -2.0]);
        externals = (; cells = prepare(plated; bound = (; x = y), want = :lp)))
end

@testset "a division by an exponential" begin
    p = Procedure(:scaled; inputs = [:x => V, :s => Float64], outputs = :lp,
        body = [Call(:lp, KernelCallee(log_scale; want = :lp), (:x, :s))])
    check(p, 2, ([1.0 2.0; 3.0 -1.0], [0.5, -0.2]))
end

@testset "locals declared as arrays" begin
    p = Procedure(:typed; inputs = [:x => V, :counts => Vector{Int}, :h => Float64], outputs = (:y, :z, :total),
        body = [Call((:y, :z, :total), KernelCallee(declared; want = (:y, :z, :total)), (:x, :counts, :h))])
    @test type_of(p, :z) === V
    check(p, 3, ([1.0 2.0 3.0; 4.0 5.0 6.0], [1 2 3; 4 5 6], [0.5, 1.0, 2.0]))
end

# Arrays that plates and scans fill, and arrays of records: numbers, tuples and records
# in records, one array per field in a slot's storage.
@kernel filled(x::Vector{Float64}, at::Vector{Int}) = begin
    cells = plate(eachindex(x)) do s
        cell::Float64 = 2.0 * x[s]
    end
    table = plate(x, reshape(x, 1, :)) do a, b
        difference::Float64 = a - 2.0 * b
    end
    records = plate(eachindex(x)) do s
        r = (low = x[s] - 1.0, more = (s, x[s] > 0.2, nothing), pair = (x[s], cells[s]))
    end
    walk = scan(at; init = (0.0, 1.0)) do carry, i
        next = (carry[1] + records[i].pair[2], carry[2] * records[i].low)
        (next, (next[2],))
    end
    lows::Vector{Float64} = [r.more[2] ? r.low : 1.0 * r.more[1] for r in records]
    ends = [w[1] for w in walk]
    total = sum(r -> r.pair[1], records)
end
@kernel turning(z::Vector{ComplexF64}) = begin
    y::Vector{ComplexF64} = [im * v for v in z]
end
@testset "arrays that plates and scans fill, and records in them" begin
    want = (:cells, :table, :lows, :ends, :total)
    p = Procedure(:filled; inputs = [:x => V, :at => Vector{Int}], outputs = want,
        body = [Call(want, KernelCallee(filled; want), (:x, :at))])
    check(p, 3, ([0.3 0.1 0.2; 0.5 0.25 -1.0], [1 2 2; 2 2 1; 1 1 1]))
    # An array of records that the method returns.
    returned = Procedure(:returned; inputs = [:x => V, :at => Vector{Int}], outputs = (:records,),
        body = [Call(:records, KernelCallee(filled; want = :records), (:x, :at))])
    # More cells than the storage has room for at first: the plate must not write past it.
    x = collect(range(-1.0, 1.0; length = 1000))
    for (q, inputs) in ((p, (x[1:40], [3, 40, 7])), (returned, (x, [1])), (returned, (Float64[], Int[])))
        alone, native = prepare_nonallocating(q), interpret(q, inputs...)
        @test isequal(alone(inputs...), native)
        @test bytes_of(alone, inputs) == 0
    end
    # A complex number is a number: its array has a buffer of its own.
    turned = Procedure(:turned; inputs = [:z => Vector{ComplexF64}], outputs = (:y,),
        body = [Call(:y, KernelCallee(turning), :z)])
    alone, z = prepare_nonallocating(turned), [1.0 + 2.0im, -0.5im]
    @test alone(z) == [im * v for v in z] && bytes_of(alone, (z,)) == 0
end

# Cells that make arrays: one for each cell, one that is kept along the first of two axes,
# in a plate that only goes into a sum, in a plate within a plate, and in a branch.
@kernel storing(x::Vector{Float64}, z::Vector{Float64}, m::Matrix{Float64}) = begin
    single = plate(eachindex(x)) do s
        v = x .* x[s]
        cell::Float64 = sum(v) + maximum(cumsum(v))
    end
    kept = plate(eachindex(x), reshape(z, 1, :)) do i, b
        v = x .* b
        w = [a + v[i] for a in x]
        entry::Float64 = v[i] + sum(w)
    end
    parts = plate(eachindex(x)) do s
        u = x .* x[s]
        part::Float64 = maximum(u)
    end
    total = sum(parts)
    within = plate(eachindex(x)) do s
        column = m[:, s] .+ x[s]
        inner = plate(eachindex(column)) do i
            v = column .* i
            c::Float64 = v[i] + sum(v)
        end
        r = (low = minimum(inner), at = argmax(inner))
    end
    lows = [r.low * r.at for r in within]
    either = plate(eachindex(x)) do s
        v = x[s] > z[1] ? x .* 2.0 : x .+ 1.0
        e::Float64 = z[2] > 0.0 ? sum(v) : v[s]
    end
    alike = plate(eachindex(x)) do _
        f::Float64 = sum(z .* 2.0)
    end
    added = sum(plate(x) do a
        v = x .* a
        g::Float64 = maximum(v)
    end)
    paired = [a * b + i for (i, (a, b)) in enumerate(zip(x, m[1, :]))]
end
# A plate in the step of a scan: its code stands there more than once, with the same names.
@kernel stepping(x::Vector{Float64}, z::Vector{Float64}) = begin
    path = scan(z; init = 0.0) do carry, b
        highest = plate(x) do a
            inner = plate(x) do c
                e::Float64 = a * c + b
            end
            v = x .* (a + b)
            f::Float64 = maximum(inner) + maximum(v)
        end
        next::Float64 = carry + maximum(highest)
        (next, next)
    end
end
# An array that is reached through a `Vector{Any}`, kept along the first axis.
@kernel hiding(x::Vector{Float64}, z::Vector{Float64}) = begin
    kept = plate(eachindex(x), reshape(z, 1, :)) do i, b
        held = Any[x .* b]
        w = x .+ held[1][i]
        entry::Float64 = held[1][i] + sum(w)
    end
end
# A plate over two axes whose first axis keeps a scan's result, with helper names that a
# cell which reuses it does not have; and field names that are also names of the kernel.
@kernel walking(x::Vector{Float64}, z::Vector{Float64}) = begin
    kept = plate(eachindex(x), reshape(z, 1, :)) do i, b
        path = scan(x; init = 0.0) do carry, a
            next::Float64 = carry + a * b
            (next, next)
        end
        entry::Float64 = path[i]
    end
end
@kernel choosing(x::Vector{Float64}, z::Vector{Float64}) = begin
    kept = plate(eachindex(x), reshape(z, 1, :)) do i, b
        v = b > 0.0 ? x : 2.0 .* x
        entry::Float64 = v[i] * b
    end
end
@kernel naming(x::Vector{Float64}, z::Vector{Float64}) = begin
    start = (low = 0.5, high = 1.0)
    found = plate(eachindex(x)) do s
        v = x .* x[s]
        r = (low = minimum(v), high = maximum(v))
    end
    again = plate(eachindex(x)) do s
        w = x .+ x[s]
        q = (low = sum(w), high = w[1])
    end
    widths = [r.high - r.low * start.low + q.high * start.high - q.low for (r, q) in zip(found, again)]
end
@testset "what a later cell or step reads stays" begin
    x, z = [sin(3.0k) for k in 1:20], [0.3, 2.0, -1.0]
    for (name, kernel, T) in ((:path, stepping, V), (:kept, hiding, Matrix{Float64}),
            (:kept, walking, Matrix{Float64}), (:kept, choosing, Matrix{Float64}), (:widths, naming, V))
        p = Procedure(name; inputs = [:x => V, :z => V], outputs = (name,), types = NamedTuple{(name,)}((T,)),
            body = [Call(name, KernelCallee(kernel; want = name), (:x, :z))])
        alone = prepare_nonallocating(p)
        @test alone(x, z) ≈ interpret(p, x, z)
        @test alone(x, z) ≈ interpret(p, x, z)
    end
end
@testset "a cell gives its storage back" begin
    x, z, m = [sin(3.0k) for k in 1:20], [0.3, 2.0, -1.0], [cos(i * j) for i in 1:15, j in 1:20]
    # The inputs, the result, and four arrays of a cell. All cells together take many more.
    given = sum(length, (x, z, m))
    for (name, most) in ((:single, 20 + 4 * 20), (:kept, 60 + 4 * 20), (:total, 4 * 20), (:lows, 40 + 4 * 15), (:either, 20 + 4 * 20), (:alike, 20 + 4 * 3),
            (:added, 4 * 20), (:paired, 4 * 20))
        p = Procedure(:storing; inputs = [:x => V, :z => V, :m => Matrix{Float64}], outputs = (name,),
            body = [Call(name, KernelCallee(storing; want = name), (:x, :z, :m))])
        alone, inputs = prepare_nonallocating(p), (x, z, m)
        @test alone(inputs...) ≈ interpret(p, inputs...)
        @test bytes_of(alone, inputs) == 0
        @test Dict(ProceduresDevice.storage_needed(p, inputs...))[Float64] <= given + most
    end
end

# The passes of a loop that the kernel's author wrote. What is still read stays, also through
# another name, a tuple, a view or the iterator, after a `continue` and after a `break`.
spread(x, i) = sum(abs2, x .- i)
@kernel passes(x::Vector{Float64}, n::Int) = begin
    named = let y = x, before = x
        for i in 1:n
            before, y = y, (y .+ i) ./ 2
        end
        y .- before
    end
    tupled = let s = (q = x, v = 2 .* x, k = 1)
        for i in 1:n
            s = (q = s.q .+ 0.1 .* s.v, v = s.v .- 0.1 .* s.q, k = s.k + 1)
        end
        s.q .+ s.v .* s.k
    end
    viewed = let ends = view(x, 2:3), y = x
        for i in 1:n
            z = y .+ sum(ends) ./ i
            ends = view(z, 1:2)
            y = z ./ (2 + sum(abs2, z))
        end
        ends .+ y[1]
    end
    jumps = let y = x, best = x, i = 0
        while true
            i += 1
            z = y .* 0.9 .+ i
            i > n && break
            i % 3 == 0 && continue
            w = z .- 1
            sum(w) > 2 && (best = w)
            i % 5 == 1 && continue
            y = w ./ (1 + maximum(w))
        end
        best .+ y
    end
    condition = let y = x, i = 0
        while i < n && maximum(abs.(y .- 0.5)) > 0.0
            i += 1
            y = y .+ 0.01 .* (1 .- y)
        end
        y
    end
    nested = let y = x, total = 0.0
        for i in 1:n
            z = y
            for j in 1:3
                z = (z .+ y) ./ (j + 1)
                for k in 1:2, l in 1:2
                    z = z .+ (k * l) .* y
                end
            end
            y = z ./ (1 + sum(abs, z))
            total += sum(y)
        end
        y .+ total
    end
    clauses = let y = x
        for i in 1:n, v in y .* i
            v > 2 && break
            y = y .+ v / (1 + v^2)
        end
        y
    end
    macros = let y = x, z = copy(x), s = 0.0
        @inbounds for i in 1:n
            w = x .* i
            @. z = w / (1 + i)
            @simd for k in eachindex(z)
                z[k] += 1
            end
            @views s += sum(z[1:2]) + sum(w)
            y, z = z, copy(y)
        end
        y .+ z .+ s
    end
    unnamed = let s = 0.0, m = x * x'
        for i in 1:n
            s += sum(m * x) + spread(x, i) + sum(x[1:2])
        end
        s
    end
    other_types = let y = x .* 1, on = [false, true, false], at = [1, 2, 3]
        for i in 1:n
            y = y ./ 2 .+ at
            on = .!on
            at = at .+ on
        end
        y .+ at
    end
    # A loop in the condition.
    looks = let y = x .* (n + 0.5)
        while begin
                worst = 0.0
                for v in y
                    worst = max(worst, abs(v))
                end
                worst > 1.0
            end
            y = y ./ 2
        end
        y
    end
    # Two names of one spelling, the inner one without a value after `continue`.
    hidden = let a = x, s = 0.0
        for i in 1:n
            i % 2 == 0 && continue
            local a = x .* i
            s += sum(a .+ 1)
        end
        s + sum(a)
    end
    # Names that hold no array in the first pass.
    at_first = let y = x, last = nothing, best = nothing, sum_of = 0.0
        for i in 1:n
            if last !== nothing && best !== nothing
                y = y .+ (last .- best) ./ i
            end
            sum_of = sum_of .+ y ./ i
            last = y .* 0.5
            if i % 4 != 2
                best = (y .+ last) ./ 3
            end
        end
        y .+ sum_of
    end
    in_plate::Vector{Float64} = plate(x) do a
        c::Float64 = let y = a .* x
            for i in 1:n
                y = y .- 0.01 .* a .* y
            end
            sum(y)
        end
    end
end
# Here all that the passes made is read later, or may be, and stays. A loop with a function
# written inside it stays as it is.
remember!(seen, y) = (push!(seen, y); nothing)
halve(a, k) = a ./ 2 .+ k
module Kept
const SEEN = Any[]
end
# Its first value is a number and those after it are arrays.
struct Mixing{V}
    x::V
end
(m::Mixing)(a, k) = m.x .* k .+ sum(a)
@kernel keeping(x::Vector{Float64}, n::Int) = begin
    pushed = let seen = Any[x], y = x
        for i in 1:n
            y = y ./ 2 .+ i
            push!(seen, y)
        end
        s = 0.0
        for z in seen
            s += sum(z .* z)::Float64
        end
        s
    end
    by_function = let seen = AbstractVector{Float64}[x], y = x
        for i in 1:n
            y = y ./ 2 .+ i
            remember!(seen, y)
        end
        sum(sum, seen)::Float64
    end
    referred = let last = Ref{Any}(x), y = x
        for i in 1:n
            z = y .+ sum(last[]::AbstractVector{Float64})::Float64
            last[] = y .* i
            y = z ./ (1 + sum(abs, z))
        end
        sum(y) + sum(last[]::AbstractVector{Float64})::Float64
    end
    iterated = let y = x
        for z in Iterators.accumulate(halve, 1:n; init = x)
            y = y .* 0.5 .+ z
        end
        y
    end
    # The condition gives a value to a name that only later passes read.
    in_condition = let y = x, i = 0
        while (i += 1; i == 1 && (scale = x .* 2); i <= n)
            y = (y .+ scale) ./ 2
        end
        y
    end
    iterated_late = let y = x, s = 0.0
        for z in Iterators.accumulate(Mixing(x), 1:n)
            y = y .* 0.5 .+ sum(z)
            s += sum(z)
        end
        y .+ s
    end
    of_module = let y = x
        empty!(Kept.SEEN)
        for i in 1:n
            y = y ./ 2 .+ i
            push!(Kept.SEEN, y)
        end
        sum(sum, Kept.SEEN)::Float64
    end
    late = let s = 0.0
        local y
        for i in 1:n
            z = x .* i
            i % 2 == 0 && continue
            i > 1 && (s += sum(y))
            y = z .+ s / 1000
        end
        y .+ s
    end
    own_function = let y = x
        for i in 1:n
            y = map(a -> a * i, y) ./ (1 + i)
        end
        y
    end
end
@kernel turning_pair(x::Vector{Float64}, z::Vector{Float64}, n::Int) = begin
    t = let pair = [x, z], t = 0.0, y = x
        for i in 1:n
            y = y .* 0.5 .+ i
            t += i * sum(pair[1]) + sum(y)
            pair = reverse(pair)
        end
        t
    end
end
@testset "a pass of a loop gives its storage back" begin
    method(k, want) = Procedure(:passing; inputs = [:x => V, :n => Int], outputs = want, body = [Call(want, KernelCallee(k; want), (:x, :n))])
    x = [0.3, 0.9, 0.7]
    for (k, want) in ((passes, (:named, :tupled, :viewed, :jumps, :condition, :nested, :clauses, :macros, :unnamed, :other_types, :looks, :hidden, :at_first, :in_plate)),
            (keeping, (:pushed, :by_function, :referred, :iterated, :in_condition, :iterated_late, :of_module, :late, :own_function)))
        p, native = method(k, want), prepare(k; want)
        alone = prepare_nonallocating(p)
        for n in (1, 2, 3, 7, 200)
            got, expected = alone(x, n), native(x, n)
            @test all(((name, e),) -> getfield(got, name) ≈ e, zip(want, expected))
        end
        k === passes || continue
        @test bytes_of(alone, (x, 200)) == 0
        @test storage_needed(p, x, 200) == storage_needed(p, x, 15)
        # Many items, each with a number of passes of its own.
        xs, ns = [x[i] + s for i in 1:3, s in 1:4], [15, 1, 400, 8]
        m = check(p, 4, (xs, ns))
        # KernelAbstractions 0.10 compiles this for the processor as for a graphics card.
        numbers, results = fill(-1, 4), map(e -> destination(e, 4), native(x, 1))
        launch!(KernelAbstractions.CPU(), m, numbers, results, (xs, ns))
        @test all(iszero, numbers) && all(s -> all(((r, e),) -> part(r, s) ≈ e, zip(results, native(xs[:, s], ns[s]))), 1:4)
    end
    # Arrays that all slots share, in one of Julia's own that the loop gives a new value.
    p = Procedure(:turned; inputs = [:x => V, :z => V, :n => Int], outputs = (:y,), body = [Call(:y, KernelCallee(turning_pair), (:x, :z, :n))])
    @test prepare_nonallocating(p)(Shared(x), Shared(2x), 7) ≈ prepare(turning_pair)(x, 2x, 7)
    # One pass of a time step takes the new vector, a product and what stays.
    stepped = Procedure(:stepped; inputs = [:x => V, :n => Int], outputs = (:y,), body = [Call(:y, KernelCallee(passes; want = :named), (:x, :n))])
    @test Dict(storage_needed(stepped, x, 1000))[Float64] == Dict(storage_needed(stepped, x, 10))[Float64] <= 4length(x)
end

# Views, reshaped arrays and `x'`, of inputs and of arrays that the kernel made. Only a run
# tells how long the views are.
@kernel reducing(x::Vector{Float64}, m::Matrix{Float64}, n::Int) = begin
    own = x .* 2
    table = m .+ 1
    sums::Vector{Float64} = [sum(view(x, 1:n)), sum(view(own, 1:n)), sum(abs2, view(own, 1:n)), sum(view(own, 1:n); init = 2.0),
        sum(view(table, 1:2, 1:n)), sum(view(own, 1:0)), mapreduce(v -> v / 2, +, view(own, 1:n))]
    others::Vector{Float64} = [prod(view(own, 1:n)), maximum(view(own, 1:n)), minimum(abs, view(own, 1:n)), prod(view(table, n, :)),
        maximum(view(table, :, n)), reduce(max, view(own, 1:n); init = 0.3), extrema(view(own, 1:n))[2]]
    tests::Vector{Bool} = [any(v -> v > 1.5, view(own, 1:n)), all(v -> v > 0.5, view(own, 1:n))]
    # The order of the entries counts for the last ones.
    turned::Vector{Float64} = [sum(reshape(own, 2, 2)), maximum(reshape(view(own, 1:4), 2, 2)), sum(table'), minimum(own'), sum(abs2, transpose(table)),
        mapreduce(identity, (a, b) -> a / 2 + b, table'), mapreduce(identity, (a, b) -> a / 2 + b, reshape(table, 2, 8))]
    along::Vector{Float64} = [sum(abs2, sum(view(table, 1:2, 1:n); dims = 1)), sum(abs2, sum(view(table, 1:2, 1:n); dims = 2))]
    # Entries of other types, and none.
    kinds::Vector{Float64} = [1.0 * sum(view(x .> 0.7, 1:n)), 1.0 * sum(v -> v > 0.7 ? Int32(1) : Int32(2), view(x, 1:n)), maximum(abs, view(own, 1:0)),
        1.0 * reduce(|, view(x .> 0.7, 1:0)), 1.0 * reduce(&, view(x .> 0.7, 1:0))]
    # A processor takes Base's way for these views, which allocates.
    both::Vector{Float64} = [sum(view(table, 1:2, 1:n); dims = (1, 2))[1], sum(abs2, view(table, 1:2, 1:n); dims = (2, 1), init = 3.0)[1],
        maximum(view(table, 1:2, 1:n); dims = (1, 2))[1], sum(table; dims = (1, 2), init = 3.0)[1], prod(table; dims = (2, 1), init = 2.0)[1],
        minimum(abs, table; dims = (2, 1))[1]]
    lanes::Vector{Float64} = [1.0 * sum(abs2, mapreduce(v -> v > 0.5, +, view(table, 1:3, 1:n); dims = 1)),
        1.0 * sum(any(v -> v > 0.5, view(table, 1:n, :); dims = 1)), 1.0 * sum(all(v -> v > 0.5, view(table, 1:0, :); dims = 1))]
end
# Values whose product depends on the order.
struct Rescale
    by::Float64
    then::Float64
end
Base.:*(a::Rescale, b::Rescale) = Rescale(a.by * b.by, a.by * b.then + a.then)
Base.one(::Type{Rescale}) = Rescale(1.0, 0.0)
@kernel in_order(m::Matrix{Float64}) = begin
    table = m .+ 1
    y::Float64 = prod(v -> Rescale(v, 1.0), table').then
end
# The type of an array does not tell the size of a sum of arrays. A processor takes Base's way.
@kernel sum_of_columns(m::Matrix{Float64}, n::Int) = begin
    table = m .+ 1
    order = [2, 1, 2, 3]
    y::Vector{Float64} = sum(i -> table[:, i], view(order, 1:n))
end
# Base's `maximum` along an axis allocates on a processor.
@kernel highest_of(x::Vector{Float64}, n::Int) = begin
    z::Float64 = sum(abs2, maximum(view(x .* [1.0 2.0], 1:2, :); dims = 2))
    y::Float64 = maximum(view(x .* 2, 1:n)) + 0 * z
end
@testset "reductions of views" begin
    want = (:sums, :others, :tests, :turned, :along, :kinds)
    p = Procedure(:reducing; inputs = [:x => V, :m => Matrix{Float64}, :n => Int], outputs = want,
        body = [Call(want, KernelCallee(reducing; want), (:x, :m, :n))])
    xs, ms, ns = [0.2i + 0.3s for i in 1:4, s in 1:4], [cos(i * j + s) for i in 1:4, j in 1:4, s in 1:4], [4, 1, 2, 3]
    m = check(p, 4, (xs, ms, ns))
    alone = prepare_nonallocating(p)
    @test all(s -> all(map(isapprox, values(alone(xs[:, s], ms[:, :, s], ns[s])), values(interpret(p, xs[:, s], ms[:, :, s], ns[s])))), 1:4)
    @test bytes_of(alone, (xs[:, 1], ms[:, :, 1], 4)) == 0
    want = (want..., :both, :lanes)
    p = Procedure(:reducing; inputs = [:x => V, :m => Matrix{Float64}, :n => Int], outputs = want,
        body = [Call(want, KernelCallee(reducing; want), (:x, :m, :n))])
    m = prepare_device(p, 4; storage = storage_needed(p, xs[:, 1], ms[:, :, 1], 4))
    numbers, results = fill(-1, 4), map(e -> destination(e, 4), values(interpret(p, xs[:, 1], ms[:, :, 1], 4)))
    launch!(m, numbers, results, (xs, ms, ns))
    @test all(iszero, numbers) && all(s -> all(((r, e),) -> part(r, s) ≈ e, zip(results, values(interpret(p, xs[:, s], ms[:, :, s], ns[s])))), 1:4)
    numbers, results = fill(-1, 4), map(e -> destination(e, 4), values(interpret(p, xs[:, 1], ms[:, :, 1], 4)))
    launch!(KernelAbstractions.CPU(), m, numbers, results, (xs, ms, ns))
    @test all(iszero, numbers) && all(s -> all(((r, e),) -> part(r, s) ≈ e, zip(results, values(interpret(p, xs[:, s], ms[:, :, s], ns[s])))), 1:4)
    p = Procedure(:in_order; inputs = [:m => Matrix{Float64}], outputs = :y, body = [Call(:y, KernelCallee(in_order), :m)])
    m = check(p, 4, (ms,))
    y = zeros(4)
    launch!(KernelAbstractions.CPU(), m, numbers, (y,), (ms,))
    @test all(iszero, numbers) && all(s -> y[s] ≈ interpret(p, ms[:, :, s]), 1:4)
    p = Procedure(:columns; inputs = [:m => Matrix{Float64}, :n => Int], outputs = :y, body = [Call(:y, KernelCallee(sum_of_columns), (:m, :n))])
    alone = prepare_nonallocating(p)
    @test all(s -> alone(ms[:, :, s], ns[s]) ≈ interpret(p, ms[:, :, s], ns[s]), 1:4)
    # The largest of none ends its item, and no other one.
    p = Procedure(:highest; inputs = [:x => V, :n => Int], outputs = (:y, :z), body = [Call((:y, :z), KernelCallee(highest_of; want = (:y, :z)), (:x, :n))])
    m = prepare_device(p, 3; storage = storage_needed(p, xs[:, 1], 4))
    for launch in (launch!, (a...) -> launch!(KernelAbstractions.CPU(), a...))
        numbers, y, z = fill(-1, 3), zeros(3), zeros(3)
        launch(m, numbers, (y, z), (xs[:, 1:3], [4, 0, 2]))
        @test map(!iszero, numbers) == [false, true, false] && y[[1, 3]] ≈ [2xs[4, 1], 2xs[2, 3]]
        @test z[[1, 3]] ≈ [4sum(abs2, xs[1:2, s]) for s in (1, 3)]
    end
end

@kernel running(x::Vector{Float64}, counts::Vector{Int}, m::Matrix{Float64}) = begin
    sums = cumsum(x)
    seen = cumsum(counts)
    down = cumsum(m; dims = 1)
    across = cumsum(m; dims = 2)
    products = cumprod(x)
    highest = accumulate(max, x)
    started = accumulate(+, x; init = 2.0)
    through = accumulate(+, m)
end
@testset "running sums" begin
    want = (:sums, :seen, :down, :across, :products, :highest, :started, :through)
    p = Procedure(:running; inputs = [:x => V, :counts => Vector{Int}, :m => Matrix{Float64}], outputs = want,
        body = [Call(want, KernelCallee(running; want), (:x, :counts, :m))])
    alone = prepare_nonallocating(p)
    # Base adds in blocks from 128 entries on.
    for n in (0, 1, 3, 127, 128, 129, 1000)
        inputs = ([sin(k) / 3 for k in 1:n], [k % 5 for k in 1:n], [cos(i * k) for i in 1:2, k in 1:n])
        native = interpret(p, inputs...)
        @test all(k -> isapprox(alone(inputs...)[k], native[k]; atol = 1e-14, rtol = 1e-14), want)
        @test bytes_of(alone, inputs) == 0
    end
end

@testset "comprehensions" begin
    want = (:y, :table, :whole, :nested, :total)
    p = Procedure(:listed; inputs = [:a => Float64, :xs => V], outputs = want,
        body = [Call(want, KernelCallee(comprehended; want), (:a, :xs))])
    a, xs = [2.0, -1.0, 0.5], [0.5 1.0 2.0; 1.5 0.0 -1.0; 3.0 4.0 0.25]
    m = check(p, 3, (a, xs))
    @test interpret(p, a[1], xs[:, 1]).whole == [1.0, 2.0, 3.0]
    alone = prepare_nonallocating(p)
    inputs = (a[2], xs[:, 2])
    @test all(map(isapprox, values(alone(inputs...)), values(interpret(p, inputs...))))
    @test bytes_of(alone, inputs) == 0
    numbers = fill(-1, 3)
    results = map(x -> destination(x, 3), values(interpret(p, a[1], xs[:, 1])))
    launch!(KernelAbstractions.CPU(), m, numbers, results, (a, xs))
    @test all(iszero, numbers) && results[5] ≈ [interpret(p, a[s], xs[:, s]).total for s in 1:3]
end

@testset "a kernel with comprehensions, called by a kernel" begin
    x = [1.0 2.0; 0.5 1.5]
    for (kernel, inputs, types) in ((calls_reads, (x, [0.3, 0.7]), (V, Float64)),
                                    (calls_swapped, ([10.0, 4.0], [1.0, 0.5]), (Float64, Float64)),
                                    (calls_twice, ([0.3, 0.7], x), (Float64, V)))
        p = Procedure(:outer; inputs = [:a => types[1], :b => types[2]], outputs = :out,
            body = [Call(:out, KernelCallee(kernel; want = :out), (:a, :b))])
        check(p, 2, inputs)
        first_item = map(i -> i isa Matrix ? i[:, 1] : i[1], inputs)
        @test only(values_of(interpret(p, first_item...))) ≈ prepare(kernel; want = :out)(first_item...)
        @test occursin("fn ", string(wgsl_source(kernel, first_item...; want = :out)))
    end
end

@testset "comprehensions over pairs, and those the arena leaves to Julia" begin
    want = (:paired, :summed, :large, :pairs_of, :small)
    call(want) = Procedure(:pairs; inputs = [:xs => V, :both => Tuple{V,V}], outputs = want,
        body = [Call(length(want) == 1 ? only(want) : want, KernelCallee(listed; want), (:xs, :both))])
    inputs = ([1.0, 2.0, 3.0], ([1.0, 2.0], [0.5, 0.25]))
    got = prepare_nonallocating(call(want))(inputs...)
    @test got == interpret(call(want), inputs...)
    @test got.paired == [2.0, 6.0, 12.0] && got.large == [2.0, 3.0] && got.pairs_of == 6.0 && got.small == 6
    alone = prepare_nonallocating(call((:paired, :summed)))
    alone(inputs...)
    @test bytes_of(alone, inputs) == 0
end

@testset "one item in storage the method keeps" begin
    target = KernelCallee(spring; want = (:energy, :force))
    p = Procedure(:descent; inputs = [:q => V, :stiffness => V, :h => Float64, :steps => Int], outputs = (:q, :energy),
        body = [Call((:energy, :force), target, (:q, :stiffness)),
            Repeat(:steps, [Call(:q, KernelCallee(moved), (:q, :force, :h)), Call((:energy, :force), target, (:q, :stiffness))])])
    m = prepare_nonallocating(p)
    for n in (3, 500, 4)
        inputs = ([sin(i) for i in 1:n], [1.0 + i % 3 for i in 1:n], 0.1, 7)
        result, expected = m(inputs...), interpret(p, inputs...)
        @test keys(result) == keys(expected) && all(map(isapprox, values(result), values(expected)))
        @test bytes_of(m, inputs) == 0
    end
end

@testset "names that hold arrays of earlier passes" begin
    # As in NUTS: a candidate and an end keep what the next pass computes anew.
    target, move = KernelCallee(spring; want = (:energy, :force)), KernelCallee(moved)
    p = Procedure(:keeps; inputs = [:q => V, :stiffness => V, :h => Float64, :steps => Int],
        outputs = (:candidate, :candidate_force, :last_end, :q),
        body = [Call((:energy, :force), target, (:q, :stiffness)),
            Assign((:candidate, :candidate_force, :last_end), (:q, :force, :q)),
            Repeat(:steps, [Call(:q, move, (:q, :force, :h)), Call((:energy, :force), target, (:q, :stiffness)),
                Call(:odd, FunctionCallee(:isodd, isodd), :k),
                If(:odd, [Assign((:candidate, :candidate_force), (:q, :force))], [Assign(:last_end, :q)])]; index = :k)])
    inputs = ([sin(i) for i in 1:10], [1.0 + i % 3 for i in 1:10], 0.1, 7)
    for method in (p, update_in_place(p))
        m = prepare_nonallocating(method)
        result, expected = m(inputs...), interpret(p, inputs...)
        @test all(map(isapprox, values(result), values(expected)))
        @test bytes_of(m, inputs) == 0
    end
end

# The package's functions that make a vector take it from the slot's storage: as a
# callee of a method, in a kernel's own text, and in an expression with a function
# of its own.
@kernel nudged(key::Int64, step::Int64, q::Vector{Float64}) = begin
    p = random_normals(random_fold(key, step), 3, length(q))
    q_new = q .+ 0.5 .* p .+ random_uniforms(key, 0, length(q))
    parts = [sum(random_normals(key, 10 * j, 2)) for j in 1:3]
    e = sum(abs2, p) / 2 + sum(parts)
end
@kernel jittered(key::Int64, q::Vector{Float64}) = begin
    q_new = q .+ ReactiveKernels.random_normals(key, 3, length(q))
end
@kernel positives(key::Int64, n::Int64) = begin
    above = count(>(0.0), random_normals(key, 0, n))
end
@testset "draws in a slot's storage" begin
    draw(f) = FunctionCallee(nameof(f), f)
    p = Procedure(:drawn; inputs = [:key => Int, :step => Int, :q => V, :n => Int, :shape => Float64, :e => Float64], outputs = (:q, :e, :z, :u, :g),
        body = [Repeat(:step, [Call((:q, :e), KernelCallee(nudged; want = (:q_new, :e)), (:key, :k, :q))]; index = :k),
            Call(:z, draw(random_normals), (:key, :step, :n)), Call(:u, draw(random_uniforms), (:key, :step, :n)),
            Call(:g, draw(random_gammas), (:key, :step, :n, :shape))])
    # The numbers of ordinary Julia for the same key and counter, one key per slot.
    check(p, 3, ([7, -8, 2^40 + 9], [2, 1, 3], [0.1 0.2 0.3; 1.0 2.0 3.0; 0.0 0.5 -0.5], 4, 1.5, 0.0))
    # Called with the module, and in a method that holds no number of their type.
    named = Procedure(:named; inputs = [:key => Int, :q => V], outputs = (:q,), body = [Call(:q, KernelCallee(jittered; want = :q_new), (:key, :q))])
    check(named, 3, ([7, -8, 9], [0.1 0.2 0.3; 1.0 2.0 3.0]))
    counting = Procedure(:counting; inputs = [:key => Int, :n => Int], outputs = (:above,), body = [Call(:above, KernelCallee(positives; want = :above), (:key, :n))])
    numbers, above = fill(-1, 3), zeros(Int, 3)
    launch!(prepare_device(counting, 3; storage = storage_needed(counting, 7, 4)), numbers, (above,), ([7, -8, 9], 4))
    @test all(iszero, numbers) && above == [interpret(counting, key, 4) for key in (7, -8, 9)]
end

@testset "on a backend of KernelAbstractions that the caller names" begin
    # The kernel over the slots on the CPU: what a GPU runs, with ordinary arrays.
    on, slots = KernelAbstractions.CPU(), 5
    target = KernelCallee(spring; want = (:energy, :force))
    p = Procedure(:once; inputs = [:q => V, :k => V], outputs = (:energy, :force), body = [Call((:energy, :force), target, (:q, :k))])
    q, k = [sin(i * s) for i in 1:3, s in 1:slots], [1.0, 4.0, 0.5]
    m = prepare_device(p, slots; storage = storage_needed(p, q[:, 1], k))
    numbers, results = fill(-1, slots), (zeros(slots), zeros(3, slots))
    launch!(on, m, numbers, results, (q, Shared(k)))
    @test all(iszero, numbers) && results[2] ≈ -k .* q && results[1] ≈ vec(sum(k .* q .^ 2; dims = 1)) ./ 2
    @test_throws DimensionMismatch launch!(on, m, numbers, results, (q[:, 1:4], Shared(k)))
end

# Arrays made from numbers and reductions along a dimension, in the kernel a GPU
# runs, for a state that stays, with the storage worked out from the steps.
@kernel centred(q::Vector{Float64}, a::Float64, n::Int64) = begin
    table = q .* [1.0 a] .+ zeros(n, 2)
    q_new = q .- vec(sum(table; dims = 2)) ./ 4 .+ vcat(a, ones(n - 1))
    low = sum(table[argmin(table; dims = 2)])
end
@testset "arrays made from numbers, in a state that stays" begin
    p = Procedure(:centring; inputs = [:q => V, :low => Float64, :a => Float64, :n => Int, :steps => Int], outputs = (:q, :low),
        body = [Repeat(:steps, [Call((:q, :low), KernelCallee(centred; want = (:q_new, :low)), (:q, :a, :n))])])
    q, a, steps, keep = [sin(i * s) for i in 1:3, s in 1:4], [0.5, -1.0, 2.0, 0.0], [2, 0, 1, 3], (; q = zeros(3))
    storage = storage_bound(p, q[:, 1], 0.0, a[1], 3, 1; keep)
    @test all(last.(storage) .>= last.(storage_needed(p, q[:, 1], 0.0, a[1], 3, 3; keep)))
    m = prepare_device(p, 4; storage, keep)
    keep!(m, :q, q)
    numbers, low, expected = fill(-1, 4), zeros(4), [(; q = q[:, s], low = 0.0) for s in 1:4]
    for _ in 1:2
        launch!(KernelAbstractions.CPU(), m, numbers, (m.kept.q, low), (m.kept.q, copy(low), a, 3, steps))
        expected = [interpret(p, x.q, x.low, a[s], 3, steps[s]) for (s, x) in enumerate(expected)]
        @test all(iszero, numbers)
        @test kept(m, :q) ≈ stack(x.q for x in expected) && low ≈ [x.low for x in expected]
    end
end

# Lists of vectors of different lengths: given, and made by a comprehension whose
# vectors stand one after the other, so that joining them copies nothing.
@kernel ragged(x::Vector{Float64}, rows::Vector{Vector{Int64}}) = begin
    total::Vector{Float64} = [sum(x[r]) for r in rows]
end
@kernel vector_cells(x::Vector{Float64}, n::Int64) = begin
    cells::Vector{Vector{Float64}} = [[x[s] * k for k in 1:n+s] for s in eachindex(x)]
    joined::Vector{Float64} = reduce(vcat, cells)
end
@kernel list_uses(x::Vector{Float64}, rows::Vector{Vector{Int64}}, w::Vector{Vector{Float64}}) = begin
    cells = [x[r] .* 2 for r in rows]
    joined = reduce(vcat, cells)
    # Written to, unlike the one above.
    changed = let j = reduce(vcat, cells)
        length(j) > 0 && (j[1] = 100.0)
        sum(j)
    end
    after = sum(joined) + sum(sum, cells)
    nested = (sum(sum, rows), maximum(sum, w), maximum(r -> maximum(r; init = 0.0), w), prod(length, w; init = 2), mapreduce(sum, +, w), sum(isempty, rows))
    same = [r for r in w]
    ends = [isempty(r) ? 0.0 : r[end] for r in w]
    most = maximum(length, rows)
    dotted = sum.(w) .+ length.(rows)
    direct = reduce(vcat, [x .* k for k in 1:2])
    kept_empty = reduce(vcat, cells; init = Float64[])
end
@kernel no_vectors(rows::Vector{Vector{Int64}}) = begin
    y = sum(sum, rows)
end
# A plate with a vector per cell: some steps that make an array each, a value that all
# cells read, two ways with vectors of different kinds, a plate in the cell, a cell
# without declared types, and a vector that was there before the plate.
@kernel plated(x::Vector{Float64}, rows::Vector{Vector{Int64}}, k::Vector{Float64}) = begin
    shares::Vector{Vector{Float64}} = plate(rows, k) do r, a
        seen = x[r]
        part = seen .* exp(a)
        part ./ (1 + sum(part))
    end
    scaled::Vector{Vector{Float64}} = plate(eachindex(rows)) do s
        w = x .* 2
        v = w[rows[s]]
        v .+ length(w)
    end
    either::Vector{Vector{Float64}} = plate(rows) do r
        length(r) > 1 ? x[r] .* 2 : x[r]
    end
    nested::Vector{Vector{Float64}} = plate(eachindex(rows)) do s
        r = rows[s]
        squares = plate(r) do i
            x[i] * x[i]
        end
        squares ./ (1 + sum(squares))
    end
    untyped = plate(rows) do r
        2 .* x[r]
    end
    given::Vector{Vector{Int64}} = plate(rows) do r
        r
    end
    joined::Vector{Float64} = reduce(vcat, shares)
    scaled_joined::Vector{Float64} = reduce(vcat, scaled)
    either_joined::Vector{Float64} = reduce(vcat, either)
    nested_joined::Vector{Float64} = reduce(vcat, nested)
    untyped_joined = reduce(vcat, untyped)
    given_joined::Vector{Int64} = reduce(vcat, given)
end
# What later cells read has to stay: an array made once in a way that not every cell
# takes, one made once for all cells, and the total beside the cells. A plate in a cell
# gives back what it took.
@kernel plated_once(x::Vector{Float64}, rows::Vector{Vector{Int64}}, k::Vector{Float64}) = begin
    sometimes::Vector{Vector{Float64}} = plate(eachindex(rows)) do s
        if length(rows[s]) > 1
            w = x .* 2
            w[rows[s]]
        else
            x[rows[s]]
        end
    end
    always::Vector{Vector{Float64}} = plate(eachindex(rows)) do s
        w = x .* 2
        part = x[rows[s]] .* k[s]
        part .+ (w .+ 1)[rows[s]] .* sum(w)
    end
    both::Vector{Vector{Float64}} = plate(k) do a
        part = x .* a
        part .+ 1
    end
    inside::Vector{Vector{Float64}} = plate(k) do a
        squares = plate(eachindex(x)) do i
            x[i] * a
        end
        scaled = squares .* 2
        scaled ./ (1 + sum(squares))
    end
    sometimes_joined::Vector{Float64} = reduce(vcat, sometimes)
    always_joined::Vector{Float64} = reduce(vcat, always)
    both_joined::Vector{Float64} = reduce(vcat, both)
    both_total::Vector{Float64} = sum(both)
    inside_joined::Vector{Float64} = reduce(vcat, inside)
end
# A plate of numbers with such a way, whose first cells do not take it.
@kernel plated_numbers(x::Vector{Float64}, M::Matrix{Float64}) = begin
    y = plate(M) do m
        if m > 0
            w = x .* 2
            sum(w) * m
        else
            m
        end
    end
    total::Float64 = sum(y)
end
plated_method(k, want, inputs) = Procedure(:plated; inputs = [n => typeof(a) for (n, a) in zip(k.have_names, inputs)], outputs = want,
    body = [Call(length(want) == 1 ? only(want) : want, KernelCallee(k; want), k.have_names)])
@testset "what the cells of a plate share" begin
    x, k = [0.3, 0.1, 0.2, 0.4], [0.5, 0.7, 0.9, 1.1, 1.3]
    for want in ((:sometimes_joined,), (:always_joined,), (:both_total, :both_joined), (:both_joined,), (:both, :both_total), (:inside_joined,)),
            rows in ([[1, 2, 4], Int[], [3], [4, 4], [2, 1]], [[3], [1, 2], [4], [2, 3], [1, 1, 1]])
        p, inputs = plated_method(plated_once, want, (x, rows, k)), (x, rows, k)
        alone = prepare_nonallocating(p)
        @test all(map(isapprox, Tuple(length(want) == 1 ? (alone(inputs...),) : alone(inputs...)), Tuple(length(want) == 1 ? (interpret(p, inputs...),) : interpret(p, inputs...))))
        # The values are right where the cells are also summed, but that still allocates.
        :both_total in want || @test bytes_of(alone, inputs) == 0
    end
    # A cell more takes a vector more, also with a plate in the cell.
    for want in (:both_joined, :inside_joined)
        few, many = [Dict(storage_needed(plated_method(plated_once, (want,), (x, [[1]], ones(n))), x, [[1]], ones(n))) for n in (10, 20)]
        @test many[Float64] - few[Float64] == 10 * (length(x) + 1)
    end
    for M in ([-1.0 -2.0; 3.0 4.0], [1.0 -2.0; -3.0 4.0], fill(-1.0, 2, 2))
        p = plated_method(plated_numbers, (:total,), (x, M))
        @test prepare_nonallocating(p)(x, M) ≈ interpret(p, x, M)
    end
    # Storage that runs out in a cell is a failure and leaves the slots beside it alone.
    p = plated_method(plated_once, (:both_joined,), (x, [[1]], k))
    needed = Dict(storage_needed(p, x, [[1]], k))
    for less in 0:needed[Float64]
        numbers, joined = fill(-1, 2), zeros(20, 2)
        m = prepare_device(p, 2; storage = [Float64 => less, Int => needed[Int], Bool => needed[Bool]])
        launch!(m, numbers, (joined,), (Shared(x), Shared([[1]]), Shared(k)))
        # What the slots share takes nothing of their storage, so somewhat less is enough.
        less == 0 && @test all(!iszero, numbers)
        less == needed[Float64] && @test all(iszero, numbers)
        @test all(iszero, numbers) ? all(s -> joined[:, s] ≈ interpret(p, x, [[1]], k), 1:2) : all(!iszero, numbers) && all(iszero, joined)
    end
end

@testset "a vector for each cell of a plate" begin
    x, k = [0.3, 0.1, 0.2, 0.4], [0.1, 0.2, 0.3, 0.4]
    wants = [(cells, Symbol(cells === :shares ? "" : cells, cells === :shares ? "joined" : "_joined")) for cells in (:shares, :scaled, :either, :nested, :untyped, :given)]
    for want in wants, rows in ([[1, 2, 4], Int[], [3], [4, 4]], [[2, 3]], [Int[]])
        inputs = (x, rows, k[1:length(rows)])
        for names in ((last(want),), want)
            p = Procedure(:plated; inputs = [n => typeof(a) for (n, a) in zip(plated.have_names, inputs)], outputs = names,
                body = [Call(length(names) == 1 ? only(names) : names, KernelCallee(plated; want = names), plated.have_names)])
            alone, expected = prepare_nonallocating(p), interpret(p, inputs...)
            @test alone(inputs...) == expected
            @test bytes_of(alone, inputs) == 0
        end
    end
    # The storage is that of the vectors, of where they begin and end, and of one cell's steps.
    p = Procedure(:plated; inputs = [:x => Vector{Float64}, :rows => Vector{Vector{Int64}}, :k => Vector{Float64}], outputs = (:joined,),
        body = [Call(:joined, KernelCallee(plated; want = :joined), plated.have_names)])
    few, many = [Dict(storage_needed(p, x, fill([1, 2], n), ones(n))) for n in (10, 20)]
    @test many[Float64] - few[Float64] == 10 + 20 && many[Int] - few[Int] <= 10 * (3 + 2)
end

# Declared with an abstract type, as native Julia takes them.
@kernel loosely(x::AbstractVector{Float64}, rows::AbstractVector{Vector{Int64}}, w::AbstractVector{<:AbstractVector{Float64}}, r::NamedTuple) = begin
    total::Vector{Float64} = [sum(x[r]) for r in rows]
    weight::Float64 = sum(sum, w) + sum(r.a)
end
# Cells that are neither numbers nor vectors, and values that take storage between cells.
@kernel in_cells(x::Vector{Float64}, rows::Vector{Vector{Int64}}) = begin
    groups = [[x[r] .* k for r in rows] for k in 1:2]
    pairs = [(x[r], sum(x[r])) for r in rows]
    tables = [x .* x' .* k for k in 1:3]
    y::Float64 = sum(sum, groups[1]) + sum(pairs[1][1]) + sum(tables[1])
    z::Vector{Float64} = reduce(vcat, [x .* (k::Float64) for k in (sum(x[r]) for r in rows)])
end
@kernel first_of(y0::Vector{Float64}) = begin
    y::Float64 = y0[1]
end
const D = ReactiveKernels.ProceduresDevice
struct PlainBuffer <: AbstractVector{Float64} end
@testset "lists of vectors" begin
    method(k, want, inputs) = Procedure(:lists; inputs = [n => typeof(a) for (n, a) in zip(k.have_names, inputs)], outputs = want,
        body = [Call(length(want) == 1 ? only(want) : want, KernelCallee(k; want), Tuple(k.have_names))])
    x = [0.3, 0.1, 0.2, 0.4]
    uses = (:cells, :joined, :changed, :after, :nested, :same, :ends, :most, :dotted, :direct, :kept_empty)
    for (k, want, inputs) in ((ragged, (:total,), (x, [[1, 2], [3, 4]])), (ragged, (:total,), (x, [[1, 2, 4], Int[], [3]])),
            (ragged, (:total,), (x, [[2]])), (ragged, (:total,), (x, Vector{Int}[])), (vector_cells, (:cells, :joined), (x, 2)),
            (list_uses, uses, (x, [[1, 2], Int[], [3, 4, 1]], [[1.0], [2.0, 3.0], Float64[]])))
        p = method(k, want, inputs)
        alone, expected = prepare_nonallocating(p), interpret(p, inputs...)
        @test alone(inputs...) == expected
        @test bytes_of(alone, inputs) == 0
    end
    # The vectors joined need the storage of the vectors and of their ends alone.
    p = method(vector_cells, (:joined,), (x, 2))
    @test Dict(storage_needed(p, x, 2)) == Dict(Float64 => length(x) + 18 , Int => 4, Bool => 0)
    # For many slots: one list for all, and a list for each, of other lengths and numbers.
    p, xs = method(ragged, (:total,), (x, [[1]])), [i / 10 + s for i in 1:4, s in 1:3]
    own = [[[1, 2], [4]], [Int[], [3, 1, 2]], [[4], [1, 4]]]
    m = prepare_device(p, 3; storage = storage_needed(p, x, [[1, 2, 3], [4, 4, 4]]))
    for (rows, at) in ((Shared(own[1]), s -> own[1]), (SlotLists(own), s -> own[s])), launch in (launch!, (a...) -> launch!(KernelAbstractions.CPU(), a...))
        numbers, total = fill(-1, 3), zeros(2, 3)
        launch(m, numbers, (total,), (xs, rows))
        @test all(iszero, numbers) && total == stack(interpret(p, xs[:, s], at(s)) for s in 1:3)
    end
    # Julia has no sum of no vectors.
    p = method(no_vectors, (:y,), ([[1]],))
    @test prepare_nonallocating(p)([[1, 2], [3]]) == 6
    @test_throws "the call of `y` failed" prepare_nonallocating(p)(Vector{Int}[])
    p = method(ragged, (:total,), (x, [[1]]))
    @test_throws "cannot keep `rows`" prepare_device(p, 3; storage = [Float64 => 9, Int => 9, Bool => 0], keep = (; rows = own[1]))
    # Declared with abstract types.
    inputs = (x, [[1, 2], [3]], [[0.5], [1.0, 2.0]], (; a = [1.0, 2.0]))
    p = method(loosely, (:total, :weight), inputs)
    @test prepare_nonallocating(p)(inputs...) == interpret(p, inputs...)
    # A record is not a place for an array, and the entries of a cell stay while they are read.
    rows = [[1, 2, 4], [3], [4, 4]]
    p = method(in_cells, (:y, :z), (x, rows))
    @test all(map(≈, prepare_nonallocating(p)(x, rows), interpret(p, x, rows)))
    # That holds where buffers are plain data as well, as on a GPU.
    A = D.Arena{Tuple{PlainBuffer},PlainBuffer,Int}
    takes(T) = ReactiveKernels._takes_device(T, D.ArenaArray{Float64,1,A})
    @test takes(Vector{Float64}) && takes(AbstractVector{<:Real}) && !takes(AbstractVector{Int64}) && !takes(AbstractMatrix{Float64}) && !takes(Float64)
    @test isbitstype(A) && !D._is_record(D.ArenaArray{Float64,1,A}) && !D._is_record(Tuple{Int,D.ArenaArray{Float64,1,A}}) && D._is_record(Tuple{Int,Float64})
    # A step written in place changes the joined vector and not the list it came from.
    p = Procedure(:in_place; inputs = [:x => Vector{Float64}, :n => Int64, :v => Float64], outputs = (:cells, :joined, :first), types = (; i = Int64),
        body = [Literal(:i, 1), Call((:cells, :joined), KernelCallee(vector_cells; want = (:cells, :joined)), (:x, :n)),
            Call(:first, KernelCallee(first_of; want = :y), (:joined,)), ReplaceSlice(:joined, :joined, :i, :v; dimension = 1, in_place = true)])
    @test prepare_nonallocating(p)(x, 2, 9.0) == interpret(p, x, 2, 9.0)
    @test prepare_nonallocating(p)(x, 2, 9.0).cells[1][1] != 9.0
    # An open call keeps vectors of its own, not those of the example.
    example = [[1.0, 2.0], [3.0]]
    p = Procedure(:open; inputs = [:w => Vector{Vector{Float64}}], outputs = (:y,), body = [Call(:y, External(:f; inputs = (Vector{Vector{Float64}},), outputs = (Float64,)), (:w,))])
    alone = prepare_nonallocating(p; externals = (; f = D.OnArrays(w -> sum(sum, w), example)))
    @test alone([[5.0, 6.0], [7.0]]) == 18 && example == [[1.0, 2.0], [3.0]]
    @test D.FlatLists(Vector{Float64}[]).entries == Float64[] && SlotLists([Vector{Int}[], [[1], [2, 3]]])[2] == [[1], [2, 3]]
end

end
