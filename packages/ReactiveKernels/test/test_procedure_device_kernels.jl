module ProcedureDeviceKernelTests

# Kernels as `ReactiveKernels` generates them, called by a method in its device
# form: the same results as the interpreter and no allocation.

using ReactiveKernels
using ReactiveKernels.LogExpFunctions: logistic
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using ReactiveKernelsWGSL
using KernelAbstractions: KernelAbstractions
using LinearAlgebra: LinearAlgebra, Cholesky, Diagonal, Hermitian, LU, LowerTriangular, Symmetric, UnitUpperTriangular, cholesky, logdet, lu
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
# its own, over two ranges, converted to a stated type, one in another, and one in the
# brackets of an array, where `end` is that array's.
@kernel comprehended(a::Float64, xs::Vector{Float64}) = begin
    y = [a * x + sum(exp.(-x .* xs)) for x in xs]
    table = [a * x + k for x in xs, k in 1:2]
    whole = Float64[k for k in eachindex(xs)]
    nested = [sum([x * z for z in xs]) for x in xs]
    total = sum(y) + sum(table) + sum([x^2 for x in xs])
    backwards = sum(xs[[end - k for k in 0:1]] .* [1.0, 2.0])
end
# Reductions inside of reductions, of an expression and with the names of the outer one.
@traceable device_three(x) = sum(v -> sum(w -> sum(x .* (v * w)), x), x)
@traceable device_three_rows(rows) = sum(r -> sum(q -> sum(q .* r[1]), rows), rows)
@traceable device_inner(v) = sum([v, 2v])
@traceable device_outer(v) = sum(device_inner, [v, 3v])
device_logsumexp(f, x) = (m = maximum(f, x); m + log(sum(v -> exp(f(v) - m), x)))
@kernel nested_reductions(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    summed = sum(v -> sum(x .* v), x)
    with_do = sum(x) do v
        sum(x .* v)
    end
    largest = maximum(v -> sum(x .* v), x)
    of_largest = sum(v -> maximum(x .* v), x)
    three::Float64 = sum(v -> sum(w -> sum(x .* (v * w)), x), x)
    along = vec(sum(v -> sum(x .* v), reshape(x, 1, :); dims = 1))
    traced::Float64 = device_three(2 .* x)
    traced_rows::Float64 = device_three_rows(rows)
    by_name::Float64 = sum(device_outer, x)
    makes::Float64 = sum(v -> sum(w -> sum([v * w * u for u in x]), x), x)
    same_helper::Float64 = device_logsumexp(v -> device_logsumexp(w -> v * w, x), x)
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
# So is the log of a logistic, which is finite where the logistic is zero.
@kernel log_shares(x::Vector{Float64}) = begin
    nested = sum(log.(logistic.(x)))
    p = logistic.(x)
    stored = sum(log.(p))
    q = logistic.(2 .* x)
    scaled = sum(log.(q))
end
# The storage that a name for an exponential or a logistic takes, against none.
@kernel log_in_one(x::Vector{Float64}, w::Vector{Float64}) = y = sum(log.(logistic.(x .+ w)))
@kernel log_in_two(x::Vector{Float64}, w::Vector{Float64}) = begin
    p = logistic.(x .+ w)
    y = sum(log.(p))
end
@kernel scaled_in_one(x::Vector{Float64}, w::Vector{Float64}) = y = sum(x ./ exp.(w))
@kernel scaled_in_two(x::Vector{Float64}, w::Vector{Float64}) = begin
    e = exp.(w)
    y = sum(x ./ e)
end
@kernel unread_share(x::Vector{Float64}, w::Vector{Float64}) = y = begin
    p = logistic.(x .+ w)
    w[1]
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

# KernelAbstractions rebuilds a method's kernels with the arrays that a device reads.
struct Elsewhere end
KernelAbstractions.Adapt.adapt_storage(::Elsewhere, x::Array) = 1:length(x)
bound_in(k::ReactiveKernels._DeviceKernel) = k.constants
bound_in(k::ReactiveKernels._OwnResults) = bound_in(k.kernel)
@kernel stored_and_live(q::V, y0::V) = begin; w = exp.(y0); head = view(w, 1:1); x = q .* w; total = sum(x); end
@testset "bound data moves to a device with its kernel" begin
    p = Procedure(:density; inputs = [:beta => V], outputs = :a,
        body = [Call(:a, KernelCallee(regression; bound = (; X = [1.0 2.0; 0.5 -1.0], y = [0.5, -1.0], s = 1.3), want = :lp), :beta)])
    kernel = only(prepare_device(p, 2; storage = [Float64 => 64, Int => 0, Bool => 0]).callees)
    for k in (kernel, ReactiveKernels._OwnResults(kernel))
        there = KernelAbstractions.Adapt.adapt(Elsewhere(), k)
        @test count(x -> x isa Array, bound_in(k)) == count(x -> x isa UnitRange, bound_in(there)) == 2
        @test nameof(typeof(there)) === nameof(typeof(k))
    end
    # What an ordinary return needs to copy a stored array is no plain data, and stays behind.
    y0, q = [0.5, 1.5], [1.0 2.0; 3.0 4.0]
    for want in ((:x, :w), (:w,), (:total,))
        callee = KernelCallee(stored_and_live; have = (:q,), want, bound = (; y0))
        there = KernelAbstractions.Adapt.adapt(Elsewhere(), ReactiveKernels._device_binding(callee))
        @test isbits(bound_in(there))
    end
    callee = KernelCallee(stored_and_live; have = (:q,), want = (:x, :w), bound = (; y0))
    check(Procedure(:both; inputs = [:q => V], outputs = (:x, :w), types = (; x = V, w = V), body = [Call((:x, :w), callee, :q)]), 2, (q,))
end

# The same kernel inside another one, which runs it in place.
stored_part(want) = prepare(stored_and_live; want, bound = (; y0 = [0.5, 1.5]))
const STORED_AND_LIVE, STORED_ALONE, STORED_HEAD = stored_part((:x, :w)), stored_part(:w), stored_part((:w, :head))
@noinline alike(a, b) = a === b ? 1.0 : 0.0
@noinline overlap(a, b) = Base.mightalias(a, b) ? 1.0 : 0.0
@kernel around_stored(q::V) = begin; (x, w) = STORED_AND_LIVE(q); lp = sum(x .* w) + sum(q); end
@kernel gives_stored(q::V) = begin; r = STORED_ALONE(q); return r; end
# Interpolated, or called through its module, it is the kernel that its name gives.
@eval @kernel gives_spliced(q::V) = begin; r = $STORED_ALONE(q); return r; end
module KeptKernels; import ..STORED_ALONE; end
@kernel gives_of_module(q::V) = begin; r = KeptKernels.STORED_ALONE(q); return r; end
@kernel two_stored(q::V) = begin; a = STORED_ALONE(q); b = STORED_ALONE(q); s::Float64 = alike(a, b) + sum(a .* b); end
@kernel head_stays(q::V) = begin; (w, h) = STORED_HEAD(q); s::Float64 = sum(w) + 10 * h[1]; end
@kernel gives_head(q::V) = begin; (w, h) = STORED_HEAD(q); return w, h; end
outside_julia(x) = x / 2
@kernel own_results(q::V, y0::V) = begin; w = exp.(y0); own = outside_julia.(q .* w); typed::V = outside_julia.(q .* w); copied = copy(typed); end
own_part(want) = prepare(own_results; want, bound = (; y0 = [0.5, 1.5]))
const OWN_RESULT, OWN_COPY, OWN_INSIDE = own_part(:own), own_part(:copied), own_part(:own)
@kernel gives_own(q::V) = begin; r = OWN_RESULT(q); return r; end
@kernel gives_copy(q::V) = begin; r = OWN_COPY(q); return r; end
@kernel own_stays(q::V) = begin; r = OWN_INSIDE(q); s::Float64 = sum(r); end
@kernel plate_and_range(q::V, y0::V) = begin
    w = exp.(y0)
    split = plate(q, w) do a, b
        b > 2 ? a * b : 2.0 * a + 1.0
    end
    ranged = [w[i] * q[i] for i in 1:length(q)]
end
new_part(want) = prepare(plate_and_range; want, bound = (; y0 = [0.5, 1.5]))
const SPLIT_PART, RANGED_PART = new_part(:split), new_part(:ranged)
@kernel stored_at(q::V, y0::V, rows::Vector{Int}) = begin; picked = y0[rows]; doubled = 2.0 .* y0[rows]; end
@kernel gives_split(q::V) = begin; r = SPLIT_PART(q); return r; end
@kernel gives_ranged(q::V) = begin; r = RANGED_PART(q); return r; end
@testset "a kernel with bound data inside another kernel" begin
    q = [1.0 2.0; 3.0 4.0]
    callee = KernelCallee(around_stored; want = :lp)
    @test isbits(bound_in(KernelAbstractions.Adapt.adapt(Elsewhere(), ReactiveKernels._device_binding(callee))))
    for kernel in (around_stored, two_stored, head_stays)
        want = kernel === around_stored ? :lp : :s
        check(Procedure(:around; inputs = [:q => V], outputs = :t, body = [Call(:t, KernelCallee(kernel; want), :q)]), 2, (q,))
    end
    # Separate steps have separate arrays, and a step sees one result as one array. `check`
    # compares with the interpreter, which makes ordinary calls.
    asked(f, first, second) = Procedure(:asked; inputs = [:q => V], outputs = :t, types = (; t = Float64),
        body = [Call(:a, first, :q), Call(:b, second, :q), Call(:s, FunctionCallee(:ask, f), (:a, :b)), Call(:same, FunctionCallee(:ask, f), (:a, :a)),
                Call(:t, FunctionCallee(:both, (s, same) -> s + 10 * same), (:s, :same))])
    bound = KernelCallee(stored_and_live; have = (:q,), want = :w, bound = (; y0 = [0.5, 1.5]))
    # Also where the binding reads the array at positions.
    picked, doubled = (KernelCallee(stored_at; have = (:q,), want, bound = (; y0 = [0.5, 1.5], rows = [2, 1])) for want in (:picked, :doubled))
    for (first, second) in ((KernelCallee(gives_stored), KernelCallee(gives_stored)), (bound, bound), (KernelCallee(gives_stored), bound), (picked, picked), (doubled, doubled))
        m = check(asked(alike, first, second), 2, (q,))
        results, inputs = (zeros(2),), (q,)
        launch!(m, fill(-1, 2), results, inputs)
        @test only(results) == [10.0, 10.0]
    end
    # A step that writes to the result leaves the stored array as it was, also for the next launch.
    for first in (KernelCallee(gives_stored), KernelCallee(gives_spliced), KernelCallee(gives_of_module), bound)
        p = Procedure(:writes; inputs = [:q => V, :z => Float64], outputs = (:t, :u), types = (; t = Float64, u = Float64),
            body = [Literal(:i, 1), Call(:a, first, :q), Call(:t, FunctionCallee(:head_of, a -> a[1]), (:a,)),
                    ReplaceSlice(:a, :a, :i, :z; dimension = 1, in_place = true), Call(:u, FunctionCallee(:head_of, a -> a[1]), (:a,))])
        m, results = check(p, 2, (q, [-1.0, -2.0])), (zeros(2), zeros(2))
        for z in ([-3.0, -4.0], [-5.0, -6.0])
            launch!(m, fill(-1, 2), results, (q, z))
            @test results[1] ≈ fill(exp(0.5), 2) && results[2] == z
        end
    end
    # Only the table of an ordinary call tells a view of a stored array from another array. A slot
    # would give two arrays where Julia gives one, so it refuses, before any step has run.
    ran = Ref(0)
    refused = Procedure(:refused; inputs = [:q => V], outputs = :t, types = (; t = Float64),
        body = [Call(:n, FunctionCallee(:count, q -> (ran[] += 1; q[1])), (:q,)), Call((:w, :h), KernelCallee(gives_head), :q),
                Call(:t, FunctionCallee(:ask, overlap), (:w, :h))])
    @test_throws "stored at binding" prepare_device(refused, 2; storage = [Float64 => 64, Int => 0, Bool => 0])
    @test ran[] == 0
    # A function outside Julia can give the stored array itself. The error names what works.
    gives(k) = Procedure(:gives; inputs = [:q => V], outputs = :r, types = (; r = V), body = [Call(:r, KernelCallee(k), :q)])
    @test_throws "`copy(x)` of an `x` with a declared type" prepare_device(gives(gives_own), 2; storage = [Float64 => 64, Int => 0, Bool => 0])
    for k in (gives_copy, gives_split, gives_ranged)
        check(gives(k), 2, (q,))
    end
    check(Procedure(:stays; inputs = [:q => V], outputs = :s, body = [Call(:s, KernelCallee(own_stays; want = :s), :q)]), 2, (q,))
end

# In Julia the array of such a step and its view are one storage. The interpreter keeps every value
# apart, and so does a slot, where a step replaces a slice and where a helper writes.
@kernel stored_and_part(q::V, y0::V) = begin; w::V = exp.(y0); part = view(w, 2:4); return w, part; end
@traceable function shift!(part, whole)
    part .= view(whole, 1:length(part))
    sum(part)
end
@testset "writing to the array of a step with bound data, or to a view of it" begin
    step(want) = KernelCallee(stored_and_part; have = (:q,), want, bound = (; y0 = [0.1, 0.2, 0.3, 0.4]))
    both, array, part = step((:w, :part)), step(:w), step(:part)
    replace_first(x) = ReplaceSlice(x, x, :i, :z; dimension = 1)
    cases = (([:a, :c], [Call((:a, :c), both, :q), replace_first(:a)]),
        ([:a, :c], [Call((:a, :c), both, :q), replace_first(:c)]),
        ([:c, :d, :e], [Call((:a, :c), both, :q), replace_first(:c), Call((:d, :e), both, :q)]),
        ([:a, :b], [Call(:a, part, :q), Call(:b, part, :q), replace_first(:a)]),
        ([:a, :b], [Call(:a, array, :q), Call(:b, array, :q), replace_first(:a)]),
        ([:moved, :c], [Call((:a, :c), both, :q), Call(:moved, FunctionCallee(:shift!, shift!), (:c, :a))]))
    for (read, body) in cases
        sums = Tuple(Symbol(:sum_, name) for name in read)
        p = Procedure(:writes; inputs = [:q => V, :z => Float64], outputs = sums, types = NamedTuple{sums}(map(_ -> Float64, sums)),
            body = [Literal(:i, 1); body; [Call(s, FunctionCallee(:sum, sum), (name,)) for (s, name) in zip(sums, read)]])
        for form in (p, update_in_place(p))
            check(form, 2, ([1.0 2.0; 3.0 4.0], [-1.0, -2.0]))
        end
    end
end

# One array twice in a tuple is one array in Julia, so a helper that writes into one entry reads
# the new values in the other. The step's own value stays as it was.
@kernel one_twice(q::V) = begin; n::V = q .* 3.0; pair = (n, n); return pair; end
@kernel one_twice_named(q::V) = begin; n::V = q .* 3.0; pair = (; a = n, b = n); return pair; end
@kernel one_twice_stored(q::V, y0::V) = begin
    w::V = exp.(y0)
    yes::Tuple{Bool,Bool} = (q[1] > 0, q[2] > 0)
    pair = ifelse.(yes, (w, w), (w, w))
end
@kernel two_alike(q::V) = begin; n::V = q .* 3.0; m::V = q .* 3.0; pair = (n, m); return pair; end
@kernel one_view_twice(q::V) = begin; n::V = q .* 3.0; part = view(n, 1:2); pair = (part, part); return pair; end
@kernel one_reshaped(q::V) = begin; n::V = q .* 3.0; pair = (n, reshape(n, length(q))); return pair; end
@kernel none_twice(q::V) = begin; n::V = q[q .> 1e9]; pair = (n, n); return pair; end
@kernel one_alone(q::V) = begin; n::V = q .* 3.0; return n; end
@traceable pair_of(n) = (n, n)
@traceable function write_first!(pair); pair[1][1] = 7.0; pair[2][1]; end
@traceable function fill_first!(pair); pair[1] .= 7.0; sum(pair[2]); end
@testset "a helper writes into a tuple that holds one array twice" begin
    q = [1.0 2.0; 0.5 4.0; 2.0 8.0]
    stored = KernelCallee(one_twice_stored; have = (:q,), want = :pair, bound = (; y0 = [0.5, 1.5, 0.25]))
    helped = [Call(:n, KernelCallee(one_alone), :q), Call(:pair, FunctionCallee(:pair_of, pair_of), (:n,))]
    from(k) = [Call(:pair, k isa KernelCallee ? k : KernelCallee(k), :q)]
    for (body, written, filled) in ((from(one_twice), 7.0, 21.0), (from(one_twice_named), 7.0, 21.0), (helped, 7.0, 21.0), (from(stored), 7.0, 21.0),
                                    (from(one_view_twice), 7.0, 14.0), (from(two_alike), nothing, nothing), (from(none_twice), nothing, 0.0))
        for (helper, value) in ((write_first!, written), (fill_first!, filled))
            # No first entry to write where there are none.
            helper === write_first! && filled === 0.0 && continue
            p = Procedure(:twice; inputs = [:q => V], outputs = (:s, :kept), types = (; s = Float64, kept = Float64),
                body = [body; Call(:s, FunctionCallee(:helper, helper), (:pair,)); Call(:kept, FunctionCallee(:total, pair -> sum(pair[1]) + sum(pair[2])), (:pair,))])
            check(p, 2, (q,))
            value === nothing || @test interpret(p, q[:, 1]).s == value
        end
    end
    # A reshape to the size that the array has is the same entries. Compared with Julia: the
    # interpreter copies the two arrays apart.
    p = Procedure(:reshaped; inputs = [:q => V], outputs = (:s,), types = (; s = Float64),
        body = [Call(:pair, KernelCallee(one_reshaped), :q), Call(:s, FunctionCallee(:write_first!, write_first!), (:pair,))])
    n = 3.0 .* q[:, 1]
    @test only(Tuple(prepare_nonallocating(p)(q[:, 1]))) == write_first!((n, reshape(n, length(n)))) == 7.0
end

@testset "a division by an exponential" begin
    p = Procedure(:scaled; inputs = [:x => V, :s => Float64], outputs = :lp,
        body = [Call(:lp, KernelCallee(log_scale; want = :lp), (:x, :s))])
    check(p, 2, ([1.0 2.0; 3.0 -1.0], [0.5, -0.2]))
end

@testset "the log of a logistic" begin
    names = (:nested, :stored, :scaled)
    p = Procedure(:shares; inputs = [:x => V], outputs = names, body = [Call(names, KernelCallee(log_shares; want = names), (:x,))])
    x = [-800.0 1.0; 2.0 -1000.0]
    @test all(isfinite, interpret(p, x[:, 1]))
    check(p, 2, (x,))

    x, w = [-800.0 1.0; 2.0 -1000.0], [0.5 -1.0; 1.0 2.0]
    of(k) = Procedure(:total; inputs = [:x => V, :w => V], outputs = :y, body = [Call(:y, KernelCallee(k), (:x, :w))])
    numbers(k) = Dict(storage_needed(of(k), x[:, 1], w[:, 1]))[Float64]
    @test numbers(log_in_two) == numbers(log_in_one)
    @test numbers(scaled_in_two) == numbers(scaled_in_one)
    foreach(k -> check(of(k), 2, (x, w)), (log_in_one, log_in_two, scaled_in_one, scaled_in_two, unread_share))
    # Lengths that do not meet still fail the item, also where nothing reads the result.
    for k in (log_in_two, unread_share)
        m = prepare_device(of(k), 2; storage = [Float64 => 24, Int => 0, Bool => 0])
        @test all(!iszero, launch!(m, fill(-1, 2), (zeros(2),), (x, ones(3, 2))))
    end
end

@testset "locals declared as arrays" begin
    p = Procedure(:typed; inputs = [:x => V, :counts => Vector{Int}, :h => Float64], outputs = (:y, :z, :total),
        body = [Call((:y, :z, :total), KernelCallee(declared; want = (:y, :z, :total)), (:x, :counts, :h))])
    @test type_of(p, :z) === V
    check(p, 3, ([1.0 2.0 3.0; 4.0 5.0 6.0], [1 2 3; 4 5 6], [0.5, 1.0, 2.0]))
end

# Declared as a value of the kernel, and in the lines of a step, an arm, a loop and a plate's cell.
@kernel declares_locals(q::Vector{Float64}, A::Matrix{Float64}, n::Int) = begin
    open_top::Vector = 2 .* q
    a = sum(open_top) + (open_top isa Vector ? 1.0 : 2.0)
    union_top::Union{Nothing,Vector{Float64}} = 3 .* q
    b = union_top === nothing ? 0.0 : union_top[1]
    ints::Vector{Float64} = [1, 2, 3]
    c = ints[2] + sum(q)
    row::Vector{Float64} = view(A, 1, :)
    d = row[1] + row[2]
    shaped::Matrix{Float64} = reshape(2 .* q, 1, :)
    e = shaped[1, 2]
    listed::Vector{Vector{Float64}} = [k .* q for k in 1:2]
    f = listed[2][1]
    pair::Tuple{Vector{Float64},Int} = (2 .* q, n)
    g = pair[1][2] + pair[2]
    h = begin; y::Vector{Float64} = 2 .* q; y[1] = 7.0; y[1] + y[2]; end
    i = begin; y::Vector{Float64} = 2 .* q; z = y; z[1] = 7.0; y[1] + y[2]; end
    j = begin; y::Matrix{Float64} = reshape(2 .* q, 1, :); y[1, 1] = 7.0; sum(y); end
    k = begin; y::Vector = view(A, :, 1); sum(y) + A[1, 1] + (y isa Vector ? 1.0 : 2.0); end
    l = begin; local y::Vector{Float64}; if n > 1; y = 2 .* q; else; y = 3 .* q; end; sum(y); end
    m = begin; s = 0.0; for t in 1:n; y::Vector{Float64} = t .* q; s += y[1]; end; s; end
    o = n > 1 ? begin; y::Vector{Float64} = 2 .* q; sum(y); end : 0.0
    r = sum(plate(q) do v; y::Vector{Float64} = v .* q; sum(y); end)
    s = sum(plate(q) do v; w::Vector{Float64} = v .* q; u = w[1] + w[2]; end)
    wide::Vector{Float64} = 2 .* q .+ 1
    t = sum(wide) + sum(abs2, wide)
    narrow::Vector{Int} = [k for k in 1:n]
    u = 1.0 * narrow[n] + sum(narrow)
end
@testset "declared locals take no memory" begin
    q, A = [1.0, 2.0, 3.0], [1.0 2.0; 3.0 4.0]
    for want in (:a, :b, :c, :d, :e, :f, :g, :h, :i, :j, :k, :l, :m, :o, :r, :s, :t, :u)
        value = prepare(declares_locals; want)(q, A, 2)
        p = Procedure(:evaluate; inputs = [:q => V, :A => Matrix{Float64}, :n => Int], outputs = (:out,), types = (; out = Float64),
            body = [Call(:out, KernelCallee(declares_locals; want), (:q, :A, :n))])
        m = prepare_device(p, 2; storage = [Float64 => 60, Bool => 20, Int => 20])
        numbers, out, inputs = fill(-1, 2), zeros(2), (Shared(q), Shared(A), 2)
        launch!(m, numbers, (out,), inputs)
        @test (want, prepare_nonallocating(p)(q, A, 2), numbers, out) == (want, value, [0, 0], [value, value])
        # Of a view, `Vector` without its entries has Julia make the array.
        want === :k || @test (want, bytes(m, numbers, (out,), inputs)) == (want, 0)
    end
end

# `reshape` and `vec` of an array are the same entries under two names, also where one is declared.
@traceable function declared_shape(q)
    r = 2 .* q
    y::Matrix{Float64} = reshape(r, 1, length(r))
    r[1] = 0.0
    y[2] = 5.0
    y[1] + 10 * r[2]
end
@traceable function declared_vec(q)
    total = 0.0
    for k in 1:3
        A = k .* [q q]
        y::Vector{Float64} = vec(A)
        A[1] = 0.0
        total += sum(y) + y[1]
    end
    total
end
const TwoNumbers = @NamedTuple{a::Float64,b::Float64}
@traceable function declared_records(q)
    r = [(a = x, b = 2x) for x in q]
    y::Matrix{TwoNumbers} = reshape(r, 1, length(r))
    r[1] = (a = 0.0, b = 7.0)
    y[1].b + y[2].b
end
@kernel declares_shapes(q::Vector{Float64}) = begin
    shape = declared_shape(q)
    entries = declared_vec(q)
    records = declared_records(q)
    in_an_arm = length(q) > 1 ? declared_shape(q) : 0.0
end
@testset "a declared local that is another shape of an array" begin
    for want in declares_shapes.want_names
        p = Procedure(:evaluate; inputs = [:q => V], outputs = (:out,), types = (; out = Float64), body = [Call(:out, KernelCallee(declares_shapes; want), :q)])
        @test interpret(p, [1.0, 2.0, 3.0]) == (; shape = 50.0, entries = 66.0, records = 11.0, in_an_arm = 50.0)[want]
        check(p, 3, ([1.0 2.0 3.0; 4.0 5.0 6.0; 0.5 0.25 1.0],))
    end
end

# Data that all slots share and that are no `Array`, under a declared name: Julia makes one.
@kernel declares_shared(q::Vector{Float64}, data, bits) = begin
    copied::Vector{Float64} = data
    step = copied isa Vector ? 1.0 : 2.0
    inside = begin
        y::Vector = data
        y isa Vector ? 1.0 : 2.0
    end
    left = begin
        y::AbstractVector{Float64} = data
        y isa Vector ? 1.0 : 2.0
    end
    of_bits = begin
        y::Vector{Bool} = bits
        y isa Vector{Bool} ? sum(y) + 1.0 : 2.0
    end
    are_bits = bits isa Vector{Bool} ? 1.0 : 2.0
end
@testset "shared data under a declared name" begin
    q = [1.0, 2.0]
    for data in ([1.0, 2.0], view([1.0, 2.0, 3.0], 1:2)), bits in ([true, false], BitVector([1, 0])), want in (:step, :inside, :left, :of_bits, :are_bits)
        value = prepare(declares_shared; want)(q, data, bits)
        p = Procedure(:evaluate; inputs = [:q => V, :data => typeof(data), :bits => typeof(bits)], outputs = (:out,), types = (; out = Float64),
            body = [Call(:out, KernelCallee(declares_shared; want), (:q, :data, :bits))])
        numbers, out = fill(-1, 2), zeros(2)
        m = prepare_device(p, 2; storage = [Float64 => 20, Bool => 20, Int => 20])
        launch!(m, numbers, (out,), (Shared(q), Shared(data), Shared(bits)))
        @test (want, typeof(data), typeof(bits), numbers, out) == (want, typeof(data), typeof(bits), [0, 0], [value, value])
        taken = bytes(m, numbers, (out,), (Shared(q), Shared(data), Shared(bits)))
        # A type for numbers that are true or false can be a `BitArray` in Julia, which decides itself.
        want === :of_bits && bits isa BitVector || @test (want, taken) == (want, 0)
    end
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
@traceable relaxed(y, by) = [v + by * (sum(y) / length(y) - v) for v in y]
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
    # A pass whose arrays a `@traceable` function makes, and a loop in one way of a branch.
    traced = let y = x
        for i in 1:n
            y = relaxed(y, 1 / (i + 1)) .+ 0.1
        end
        y
    end
    one_way = n > 2 ? let y = x
            for i in 1:n
                y = y .* 0.9 .+ i / n
            end
            y
        end : x .+ 1
    shared_way::Vector{Float64} = plate(x) do a
        c::Float64 = n > 2 ? let y = a .* x
                i = 0
                while i < n
                    i += 1
                    y = relaxed(y, 0.1) .+ a
                end
                sum(y)
            end : a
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
    for (k, want) in ((passes, (:named, :tupled, :viewed, :jumps, :condition, :nested, :clauses, :macros, :unnamed, :other_types, :looks, :hidden, :at_first, :in_plate, :traced, :one_way, :shared_way)),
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
    want = (:y, :table, :whole, :nested, :total, :backwards)
    p = Procedure(:listed; inputs = [:a => Float64, :xs => V], outputs = want,
        body = [Call(want, KernelCallee(comprehended; want), (:a, :xs))])
    a, xs = [2.0, -1.0, 0.5], [0.5 1.0 2.0; 1.5 0.0 -1.0; 3.0 4.0 0.25]
    m = check(p, 3, (a, xs))
    @test interpret(p, a[1], xs[:, 1]).whole == [1.0, 2.0, 3.0]
    @test interpret(p, a[1], xs[:, 1]).backwards == 3.0 + 2 * 1.5
    alone = prepare_nonallocating(p)
    inputs = (a[2], xs[:, 2])
    @test all(map(isapprox, values(alone(inputs...)), values(interpret(p, inputs...))))
    @test bytes_of(alone, inputs) == 0
    numbers = fill(-1, 3)
    results = map(x -> destination(x, 3), values(interpret(p, a[1], xs[:, 1])))
    launch!(KernelAbstractions.CPU(), m, numbers, results, (a, xs))
    @test all(iszero, numbers) && results[5] ≈ [interpret(p, a[s], xs[:, s]).total for s in 1:3]
    @test results[6] ≈ [xs[3, s] + 2xs[2, s] for s in 1:3]
end

# The read of a joined column used to stay a call that a shader could not make.
@kernel joined_scalars(a::Float64, b::Float64, j::Int) = begin
    table = [a b]
    total = table[1, j]
end
@kernel joined_ranges(n::Int, i::Int, j::Int) = begin
    table = hcat(1:n, 3:(n + 2))
    total = table[i, j]
end
@kernel joined_ones(n::Int, i::Int, j::Int) = begin
    table = hcat(Base.OneTo(n), 3:(n + 2))
    total = table[i, j]
end
@testset "a shader reads either column of joined numbers or ranges" begin
    for (kernel, inputs, expected) in (
            (joined_scalars, ((0.25, -0.5, 1), (0.25, -0.5, 2)), (0.25, -0.5)),
            (joined_ranges, ((3, 2, 1), (3, 2, 2), (1024, 1024, 2)), (2, 4, 1026)),
            (joined_ones, ((3, 2, 1), (3, 2, 2), (1024, 1024, 2)), (2, 4, 1026)))
        f = prepare(kernel; want = :total)
        @test map(args -> f(args...), inputs) == expected
        shader = wgsl_source(kernel, first(inputs)...; want = :total).shader
        @test occursin("@compute", shader)
        @test wgsl_source(kernel, last(inputs)...; want = :total).shader == shader
    end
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

# Adapt makes the callee anew from its type's parameters.
@testset "a callee that writes into its argument, moved to a device" begin
    by = [1.0, 10.0]
    raised!(x) = (x .+= by; sum(x))
    p = Procedure(:p; inputs = [:x => V], outputs = :s, body = [Call(:s, FunctionCallee(:raised!, raised!), :x)])
    callee, x = only(callables(p)), [3.0, 1.0]
    there = KernelAbstractions.Adapt.adapt(Array, callee)
    @test typeof(there) === typeof(callee) && there(x) == 15.0 && x == [3.0, 1.0]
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
# cells read, three ways with vectors of different kinds, a plate in the cell, a cell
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
        length(r) > 2 ? x[r] .* 2 : length(r) > 1 ? x[r] .+ 1 : x[r]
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
        @test bytes_of(alone, inputs) == 0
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
    # For many slots. KernelAbstractions 0.10 compiles for the processor as for a graphics
    # card: what goes there is plain data, and lengths that may not fit need no message.
    names, rows, xs = Tuple(last.(wants)), [[1, 2, 4], Int[], [3]], x .+ (0:2)'
    p = Procedure(:plated; inputs = [:x => Vector{Float64}, :rows => Vector{Vector{Int64}}, :k => Vector{Float64}], outputs = names,
        body = [Call(names, KernelCallee(plated; want = names), plated.have_names)])
    @test all(f -> isbitstype(typeof(f)), ReactiveKernels._device_binding(KernelCallee(plated; want = names)).callables)
    m = prepare_device(p, 3; storage = storage_needed(p, x, rows, k[1:3]))
    expected = [values(interpret(p, xs[:, s], rows, k[1:3])) for s in 1:3]
    for launch in (launch!, (a...) -> launch!(KernelAbstractions.CPU(), a...))
        numbers, results = fill(-1, 3), map(r -> zeros(eltype(r), length(r), 3), expected[1])
        launch(m, numbers, results, (xs, Shared(rows), Shared(k[1:3])))
        @test all(iszero, numbers) && all(s -> all(((r, e),) -> r[:, s] ≈ e, zip(results, expected[s])), 1:3)
    end
    numbers = fill(-1, 3)
    launch!(m, numbers, map(r -> zeros(eltype(r), length(r), 3), expected[1]), (xs, Shared(rows), Shared(k[1:2])))
    @test all(==(ProceduresDevice.WRONG_SHAPE), numbers)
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
@traceable adds_first(x, y) = (x[1] += y[1]; x[1])
@traceable joined_vectors(vectors) = reduce(vcat, vectors)
@kernel joins_on_copies(q::Vector{Float64}) = begin
    cells::Vector{Vector{Float64}} = [q .* k for k in 1:2]
    joined::Vector{Float64} = begin
        adds_first(q, q) + sum([k * q[1] for k in 1:2])
        reduce(vcat, cells)
    end
end
@kernel joins_on_copies_in_let(q::Vector{Float64}) = begin
    cells::Vector{Vector{Float64}} = [q .* k for k in 1:2]
    joined::Vector{Float64} = let s = adds_first(q, q) + sum([k * q[1] for k in 1:2])
        reduce(vcat, cells)
    end
end
@kernel joins_by_function(q::Vector{Float64}) = begin
    cells::Vector{Vector{Float64}} = [q .* k for k in 1:2]
    joined::Vector{Float64} = begin
        adds_first(q, q) + sum([k * q[1] for k in 1:2])
        joined_vectors(cells)
    end
end
@kernel joined_by_child(cells::Vector{Vector{Float64}}, q::Vector{Float64}) = begin
    joined::Vector{Float64} = begin
        adds_first(q, q) + sum([k * q[1] for k in 1:2])
        reduce(vcat, cells)
    end
end
@kernel joins_through_child(q::Vector{Float64}) = begin
    cells::Vector{Vector{Float64}} = [q .* k for k in 1:2]
    joined = joined_by_child(cells, q)
end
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
    # A slot whose storage runs out at `x[r]` reports the number of its step, as for any other array.
    small, long = prepare_device(p, 3; storage = [Float64 => 7, Int => 8, Bool => 0]), [[[1], [2]], [[1, 2, 3, 4], [4, 3, 2, 1]], [[3], [4]]]
    for launch in (launch!, (a...) -> launch!(KernelAbstractions.CPU(), a...))
        numbers, total = fill(-9, 3), zeros(2, 3)
        launch(small, numbers, (total,), (xs, SlotLists(long)))
        @test numbers == [0, 1, 0] && total[:, 1] == xs[1:2, 1] && total[:, 3] == xs[3:4, 3]
    end
    @test_throws BoundsError prepare_nonallocating(p)(x, [[1, 5]])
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
    # The same where the step that joins also writes, and so runs on copies.
    for joins in (joins_on_copies, joins_on_copies_in_let, joins_by_function, joins_through_child)
        p = Procedure(:in_place; inputs = [:x => Vector{Float64}, :v => Float64], outputs = (:cells, :joined), types = (; i = Int64),
            body = [Literal(:i, 1), Call((:cells, :joined), KernelCallee(joins; want = (:cells, :joined)), (:x,)), ReplaceSlice(:joined, :joined, :i, :v; dimension = 1, in_place = true)])
        got = prepare_nonallocating(p)(x, 9.0)
        @test got == interpret(p, x, 9.0) && got.joined[1] == 9.0 && got.cells[1] == x
    end
    # An open call keeps vectors of its own, not those of the example.
    example = [[1.0, 2.0], [3.0]]
    p = Procedure(:open; inputs = [:w => Vector{Vector{Float64}}], outputs = (:y,), body = [Call(:y, External(:f; inputs = (Vector{Vector{Float64}},), outputs = (Float64,)), (:w,))])
    alone = prepare_nonallocating(p; externals = (; f = D.OnArrays(w -> sum(sum, w), example)))
    @test alone([[5.0, 6.0], [7.0]]) == 18 && example == [[1.0, 2.0], [3.0]]
    @test D.FlatLists(Vector{Float64}[]).entries == Float64[] && SlotLists([Vector{Int}[], [[1], [2, 3]]])[2] == [[1], [2, 3]]
end
# A cell calls the condition and the arms of a branch each for itself.
@kernel branches_of_cells(x::Vector{Float64}, y::Vector{Float64}) = begin
    summed = plate(x) do v
        v > 0.15 ? sum([v, 2v]) : 0.0
    end
    vectors = plate(x, y) do v, w
        v > 0.15 ? [v, w] : [w, 0.0]
    end
    within = plate(x, y) do v, w
        v > 0.15 && w < 9 ? (w > 0.6 ? sum([v, w, 1.0]) : v) : sum(zeros(2)) + w
    end
    # A branch without arrays in one that makes some.
    beside = plate(x) do v
        v < 0.15 ? sum([v, 2v]) : v < 0.25 ? 1.0 : 2.0
    end
    by_a_list = plate(x) do v
        sum([v, 0.2]) > 0.35 || v < 0.15 ? 1.0 : 0.0
    end
    k = length(y)
    shared = sum(plate(x) do v
        k > 2 ? sum([v, 1.0]) : 0.0
    end)
end
@testset "branches of cells that make arrays" begin
    x, y = [0.3, 0.1, 0.2, 0.4], [0.5, 0.7, 0.9, 1.1]
    for want in branches_of_cells.want_names
        alone = prepare_nonallocating(plated_method(branches_of_cells, (want,), (x, y)))
        @test alone(x, y) == prepare(branches_of_cells; want)(x, y)
        @test (bytes_of(alone, (x, y)); bytes_of(alone, (x, y))) == 0
    end
end

# Ways that are branches themselves, a condition that all cells share, and draws.
@kernel branching(w::Vector{Float64}, a::Float64, key::UInt64, x::Vector{Float64}, rows::Vector{Vector{Int64}}) = begin
    nested::Vector{Float64} = plate(w) do v
        v > 2 ? sum([v * i for i in 1:3]) : v > 1 ? maximum([v - i for i in 1:2]) * 3 : (u = zeros(2) .+ v; sum(u))
    end
    # Asked once, before the cells. Its first way does not read `a`.
    shared::Vector{Float64} = plate(w) do v
        a > 2 ? sum([v * i for i in 1:3]) : v * a
    end
    guarded::Vector{Bool} = plate(w) do v
        v > 1 && sum([v * i for i in 1:3]) > 10
    end
    drawn::Vector{Float64} = plate(w) do v
        v > 1 ? sum(random_normals(key, 1, 2)) * v : v
    end
    chosen::Vector{Vector{Float64}} = plate(rows) do r
        length(r) > 1 ? [x[i] * 2 for i in r] : x[r]
    end
    joined::Vector{Float64} = reduce(vcat, chosen)
end
@testset "branches in branches of cells, also for many slots" begin
    x, rows, w, key = [0.3, 0.1, 0.2, 0.4], [[1, 2, 4], Int[], [3]], [0.5, 1.5, 2.5], UInt64(7)
    ws, as = w .+ (0:2)', [2.5, 1.0, 3.0]
    for want in (:nested, :shared, :guarded, :drawn, :joined)
        p = plated_method(branching, (want,), (w, 1.0, key, x, rows))
        alone = prepare_nonallocating(p)
        for a in as
            @test alone(w, a, key, x, rows) == interpret(p, w, a, key, x, rows)
            @test bytes_of(alone, (w, a, key, x, rows)) == 0
        end
        m = prepare_device(p, 3; storage = storage_needed(p, w, 2.5, key, x, rows))
        expected = [interpret(p, ws[:, s], as[s], key, x, rows) for s in 1:3]
        for launch in (launch!, (a...) -> launch!(KernelAbstractions.CPU(), a...))
            numbers, result = fill(-1, 3), destination(expected[1], 3)
            launch(m, numbers, (result,), (ws, as, fill(key, 3), Shared(x), Shared(rows)))
            @test all(iszero, numbers) && all(s -> result[:, s] ≈ expected[s], 1:3)
        end
    end
    # Each cell gives back what its way took: a cell more takes an input and a result more.
    for v in (0.5, 1.5, 2.5)
        few, many = [Dict(storage_needed(plated_method(branching, (:nested,), (w, 1.0, key, x, rows)), fill(v, n), 1.0, key, x, rows)) for n in (10, 20)]
        @test many[Float64] - few[Float64] == 20
    end
end

# An error that one slot throws, on a device: KernelAbstractions 0.10 compiles for the processor as for one.
@kernel reading(x::Vector{Float64}, r::Vector{Int64}, n::Int64) = begin
    taken::Float64 = sum(x[r])
    seen::Float64 = (s = view(x, 1:n); s[1] + s[n])
    late::Float64 = (w = zeros(n) .+ x[1]; s = view(w, 1:2); s[1] + s[2])
    after::Float64 = (top = maximum(x[1:n]); view(x .* 3, 1:2)[1] + top)
end
@testset "an error ends only its own slot on a device" begin
    xs, on = [i / 10 + s for i in 1:3, s in 1:4], KernelAbstractions.CPU()
    good, inputs = (xs, [1 2 3 1; 3 2 1 1], [2, 3, 2, 3]), [:x => V, :r => Vector{Int64}, :n => Int64]
    for (want, bad, storage) in ((:taken, (xs, [1 2 9 1; 3 2 1 1], good[3]), nothing), (:seen, (xs, good[2], [2, 3, 7, 3]), nothing),
            # The slot fails before the error, which hides that: the storage runs out, or a maximum has no entry.
            (:late, (xs, good[2], [2, 3, 4000, 3]), [Float64 => 16, Int => 8, Bool => 0]), (:after, (xs, good[2], [2, 3, 0, 3]), nothing))
        p = Procedure(:reading; inputs, outputs = (want,), body = [Call(want, KernelCallee(reading; want), (:x, :r, :n))])
        at(inputs, s) = map(a -> part(a, s), inputs)
        m = prepare_device(p, 4; storage = something(storage, storage_needed(p, at(good, 2)...)))
        # The numbers of an earlier launch are no answer of this one.
        numbers, y = fill(D.THREW, 4), zeros(4)
        right(inputs, slots) = all(s -> y[s] ≈ interpret(p, at(inputs, s)...), slots)
        if pkgversion(KernelAbstractions) >= v"0.10"
            @test launch!(on, m, numbers, (y,), bad) === numbers == [0, 0, D.THREW, 0]
            @test right(bad, (1, 2, 4))
        end
        launch!(on, m, numbers, (y,), good)
        @test all(iszero, numbers) && right(good, 1:4)
        # One slot after another on ordinary arrays: the error is the caller's, unless the slot had failed before.
        want in (:late, :after) ? (@test launch!(m, numbers, (y,), bad) == [0, 0, want === :late ? D.OUT_OF_STORAGE : D.EMPTY, 0]) :
            @test_throws BoundsError launch!(m, numbers, (y,), bad)
    end
end

struct DeviceHolder
    held::Vector{Float64}
end
const DeviceEntries = Vector{Float64}
# Each puts an array into something for a `Vector`, changes it, and reads it there.
device_holds(r) = (h = DeviceHolder(r); r[1] = 7.0; h.held[1])
device_lists(r) = (l = Vector{Vector{Float64}}(undef, 1); l[1] = r; r[1] = 7.0; l[1][1])
device_pushes(r) = (l = Vector{Float64}[]; push!(l, r); r[1] = 7.0; l[1][1])
device_declares(r) = (y::Vector{Float64} = r; r[1] = 7.0; y[1])
device_returns(r)::Vector{Float64} = r
device_keeps_returned(r) = (y = device_returns(r); r[1] = 7.0; y[1])
device_keeps_shaped(r) = (l = Vector{Matrix{Float64}}(undef, 1); l[1] = reshape(r, 2, 2); r[1] = 7.0; l[1][1])
struct DeviceRows
    rows::Vector{Vector{Float64}}
end
device_keeps_rows(l) = (h = DeviceRows(l); l[1][1] = 7.0; h.rows[1][1])
struct DevicePairs
    pairs::Vector{Tuple{Float64,Int}}
end
device_keeps_pairs(l) = (h = DevicePairs(l); l[1] = (7.0, 7); h.pairs[1][1])
# Two methods that compute the same, as is usual for speed, and one for numbers.
device_total(v::Vector{Float64}) = (s = 0.0; for e in v; s += e; end; s)
device_total(v::AbstractVector) = sum(v)
device_total(v::Real) = v
device_matrixy(v) = v isa AbstractVecOrMat ? sum(v) : v
device_twice(v::Float64) = 2v
device_twice(v::Vector{Float64}) = 2 .* v
@kernel needs_arrays(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    r = 2 .* x
    stored::Float64 = let l = Vector{Vector{Float64}}(undef, 1), r = 2 .* x
        l[1] = r
        r[1] = 0.0
        l[1][1]
    end
    typed::Float64 = let r = 2 .* x, l = Vector{Float64}[r]
        r[1] = 0.0
        l[1][1]
    end
    named::Float64 = let r = 2 .* x, l = DeviceEntries[r]
        r[1] = 0.0
        l[1][1]
    end
    keyed::Float64 = let r = 2 .* x, d = Dict{Int,Vector{Float64}}()
        d[1] = r
        r[1] = 0.0
        d[1][1]
    end
    field::Float64 = let r = 2 .* x, h = DeviceHolder(r)
        r[1] = 0.0
        h.held[1]
    end
    declared::Float64 = let r = 2 .* x
        y::Vector{Float64} = r
        r[1] = 0.0
        y[1]
    end
    # Of a view Julia makes an array of its own there, as storage does.
    declared_copy::Float64 = let r = 2 .* x
        y::Vector{Float64} = view(r, 1:1)
        r[1] = 0.0
        y[1] + (y isa Vector ? 10.0 : 20.0)
    end
    converted::Float64 = let r = 2 .* x, y = convert(Vector{Float64}, r)
        r[1] = 0.0
        y[1]
    end
    asked = r isa Vector{Float64}
    asked_bits = (x .> 0.2) isa BitVector
    compared = typeof(r) == typeof(x)
    asked_any = (r isa Vector{<:Real}) + (r isa Vector{T} where {T}) + (Any[r, 1][1] isa Union{Nothing,DeviceEntries}) + (r isa typeof(x))
    in_cells = plate(x) do v
        let w = v .* x, l = Vector{Float64}[w]
            w[1] = 9.0
            l[1][1]
        end
    end
    # Cells whose type Julia does not know, as each of them stops in the first run.
    cell_vectors = plate(x) do v
        DeviceHolder([v, 2v]).held
    end
    scanned = scan(x; init = 0.0) do c, v
        w = c + sum(DeviceHolder([v, 2v]).held)
        (w, w)
    end
    list = let r = 2 .* x
        l = Vector{Float64}[r, x]
        r[1] = 0.0
        l
    end
end
# Stands in for the arrays of a graphics card: a type of its own, which `similar` keeps.
struct DeviceCard{T,N} <: AbstractArray{T,N}
    held::Array{T,N}
end
Base.size(x::DeviceCard) = size(x.held)
Base.IndexStyle(::Type{<:DeviceCard}) = IndexLinear()
Base.getindex(x::DeviceCard, i::Int) = x.held[i]
Base.setindex!(x::DeviceCard, v, i::Int) = (x.held[i] = v)
Base.similar(::DeviceCard, ::Type{T}, dims::Dims) where {T} = DeviceCard(Array{T}(undef, dims))
@kernel asks_in_a_try(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    asked = try
        x isa Vector ? sum(x) : -1.0
    catch
        -2.0
    end
end
@kernel calls_for_arrays(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    in_field::Float64 = let r = 2 .* x
        device_holds(r)
    end
    in_list::Float64 = let r = 2 .* x
        device_lists(r)
    end
    pushed::Float64 = let r = 2 .* x
        device_pushes(r)
    end
    declares::Float64 = let r = 2 .* x
        device_declares(r)
    end
    returned::Float64 = let r = 2 .* x
        device_keeps_returned(r)
    end
    kept_shaped::Float64 = let r = 2 .* x
        device_keeps_shaped(r)
    end
    kept_rows::Float64 = let l = [v .* x for v in x]
        device_keeps_rows(l)
    end
    kept_pairs::Float64 = let l = [(v, 1) for v in x]
        device_keeps_pairs(l)
    end
    # Results without a place in the storage.
    matrices = Matrix{Float64}[v .* reshape(x, 2, 2) for v in x]
    grid = [v .* x for v in x, w in x]
end
@kernel needs_none(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    asked = (x isa AbstractVector) + (x[1] isa Float64) + (typeof(x[1]) == Float64)
    asked_more = (x isa AbstractVector{<:Real}) + (x isa AbstractArray{T} where {T}) + (x isa Union{Nothing,AbstractVector{<:Real}}) + (typeof(x[1]) == typeof(x[2]))
    total = sum([sum(2 .* w) for w in rows])
    two_methods = device_total(2 .* x) + sum(device_total, x)
    matrixy = device_matrixy(2 .* x)
    cells = sum(plate(x) do v
        v > 0.15 && v < 9 ? (v > 0.25 ? device_twice(v) : device_total(v)) : 0.0
    end)
end
# Questions about how an array is made. Julia's own arrays answer all but the first two.
@kernel asks_how_made(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    size_given = Float64(sizeof(x))
    size_made = Float64(sizeof(2 .* view(x, 2:3)) + sizeof(x[1]) + sizeof(Float32))
    size_tests = Float64(sizeof(x .> 0.2))
    told = Float64(length(summary(x)))
    told_to = Float64(length(sprint(summary, 2 .* x)))
    shown = Float64(length(repr(MIME"text/plain"(), x)))
    shown_to = Float64(length(sprint((io, y) -> show(io, MIME"text/plain"(), y), x)))
    written = Float64(length(repr(x)))
    fields = Float64(nfields(2 .* x) + length(propertynames(x)))
end
# Local functions that ask for the type of an argument by a name that `where` binds.
@kernel asks_by_where(x::Vector{Float64}) = begin
    plain = begin
        kind(v::T) where {T} = T === Vector{Float64} ? 1.0 : 2.0
        kind(2 .* x)
    end
    above = begin
        kind(v::T) where {T<:AbstractArray} = T === Vector{Float64} ? 1.0 : 2.0
        kind(2 .* x)
    end
    below = begin
        kind(v::T) where {T>:Vector{Float64}} = T === Vector{Float64} ? 1.0 : 2.0
        kind(2 .* x)
    end
    between = begin
        kind(v::T) where {Union{}<:T<:AbstractArray} = T === Vector{Float64} ? 1.0 : 2.0
        kind(2 .* x)
    end
end
# Functions that are only for Julia's own arrays.
device_vector_only(v::Vector{Float64}) = sum(v)
device_scaled_only(v::Vector{Float64}; by = 1.0) = sum(v) * by
device_masked_only(v, keep::BitVector) = sum(v[keep])
device_typed_only(::Type{T}, v::Vector{T}) where {T} = sum(v)
device_matrix_only(m::Matrix{Float64}) = sum(m)
device_rows_only(l::Vector{Vector{Float64}}) = sum(sum, l)
@kernel calls_vectors_only(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    vector = device_vector_only(2 .* x)
    keyword = device_scaled_only(2 .* x; by = 3.0)
    tests = device_masked_only(x, x .> 0.2)
    of_type = device_typed_only(Float64, 2 .* x)
    matrix = device_matrix_only(x .* x')
    of_rows = device_rows_only([2 .* r for r in rows])
    in_cells = plate(x) do v
        device_vector_only([v, 2v])
    end
end
# The same for what holds an array of Julia's own inside.
device_factor_only(C::Cholesky{Float64,M}) = logdet(C)
device_lu_only(F::LU{Float64,M}) = sum(F.factors) + F.p[1]
device_lower_only(L::LowerTriangular{Float64,M}) = sum(L)
device_unit_only(U::UnitUpperTriangular{Float64,M}) = sum(U)
device_symmetric_only(S::Union{Symmetric{Float64,M},Hermitian{Float64,M}}) = S[2, 1] + 2 * S[1, 2] + 3 * parent(S)[2, 1]
device_diagonal_only(d::Diagonal{Float64,V}) = sum(d)
device_pair_only((C, x)::Tuple{Cholesky{Float64,M},V}) = logdet(C) + sum(x)
@kernel calls_holders_only(x::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    m = x .* x' .+ (eachindex(x) .== eachindex(x)') .+ 0.01 .* eachindex(x)
    spd = x .* x' .+ (eachindex(x) .== eachindex(x)')
    factor = device_factor_only(cholesky(Symmetric(spd)))
    pivoted = device_lu_only(lu(m))
    lower = device_lower_only(LowerTriangular(2 .* m))
    unit = device_unit_only(UnitUpperTriangular(2 .* m))
    upper_read = device_symmetric_only(Symmetric(2 .* m, :U))
    lower_read = device_symmetric_only(Hermitian(2 .* m, :L))
    diagonal = device_diagonal_only(Diagonal(2 .* x))
    of_pair = device_pair_only((cholesky(Symmetric(spd)), 2 .* x))
end
@testset "reductions inside of reductions" begin
    x, rows = [0.3, 0.1, 0.25], [[1.0, 2.0], [3.0, 4.0, 5.0]]
    for want in nested_reductions.want_names
        alone = prepare_nonallocating(plated_method(nested_reductions, (want,), (x, rows)))
        @test alone(x, rows) ≈ prepare(nested_reductions; want)(x, rows)
        if want === :same_helper && VERSION < v"1.11"
            # Julia 1.10 asks for the type of what a closure captures, here in a function without
            # a mark, which then gets Julia's own arrays.
            @test occursin("a plain function asks for a type of an array", string(alone))
        else
            @test (bytes_of(alone, (x, rows)); bytes_of(alone, (x, rows))) == 0
        end
    end
end

@testset "what needs Julia's own arrays" begin
    x, rows = [0.3, 0.1, 0.2, 0.4], [[1.0, 2.0], [3.0, 4.0, 5.0]]
    for k in (needs_arrays, asks_in_a_try, calls_for_arrays, calls_vectors_only, calls_holders_only, needs_none), want in k.want_names
        alone = prepare_nonallocating(plated_method(k, (want,), (x, rows)))
        # The second call keeps to what the first has found out.
        @test alone(x, rows) == prepare(k; want)(x, rows)
        @test alone(x, rows) == prepare(k; want)(x, rows)
        k === needs_none && @test (bytes_of(alone, (x, rows)); bytes_of(alone, (x, rows))) == 0
    end
    # A method says that it allocates for this, and why; one that needs none does not.
    shown(k, want) = (alone = prepare_nonallocating(plated_method(k, (want,), (x, rows))); alone(x, rows); string(alone))
    @test occursin("something for a `Vector{Float64}`", shown(calls_for_arrays, :in_list))
    # A question for a type has Julia's answer without them, except where Julia has two.
    @test shown(needs_arrays, :asked) == shown(needs_arrays, :compared) == "SingleMethod(plated)"
    @test occursin("another one in Julia", shown(needs_arrays, :asked_bits))
    @test occursin("`device_scaled_only` takes no others", shown(calls_vectors_only, :keyword))
    @test shown(needs_none, :total) == "SingleMethod(plated)"
    for want in asks_by_where.want_names
        alone = prepare_nonallocating(plated_method(asks_by_where, (want,), (x,)))
        @test alone(x) == alone(x) == prepare(asks_by_where; want)(x) == 1.0
    end
    for want in asks_how_made.want_names
        p = plated_method(asks_how_made, (want,), (x, rows))
        alone, value = prepare_nonallocating(p), prepare(asks_how_made; want)(x, rows)
        @test alone(x, rows) == value && alone(x, rows) == value
        @test (string(alone) == "SingleMethod(plated)") == (want in (:size_given, :size_made))
        numbers, out = fill(-1, 2), zeros(2)
        launch!(prepare_device(p, 2; storage = storage_needed(p, x, rows)), numbers, (out,), ([x x], Shared(rows)))
        @test numbers == [0, 0] && out == [value, value]
    end
    # An input of another type is an error, after which the method goes on as before.
    alone = prepare_nonallocating(plated_method(needs_none, (:total,), (x, rows)))
    @test_throws MethodError alone([1, 2, 3], rows)
    @test alone(x, rows) == prepare(needs_none; want = :total)(x, rows) && string(alone) == "SingleMethod(plated)"
    # So does a method for many items on a processor.
    p = plated_method(calls_for_arrays, (:in_field,), (x, rows))
    storage = storage_needed(p, x, rows)
    numbers, out = zeros(Int, 2), zeros(2)
    launch!(prepare_device(p, 2; storage), numbers, (out,), ([x 2x], Shared(rows)))
    @test numbers == [0, 0] && out == [7.0, 7.0]
    # An array that the slots keep and that the first run has changed where it is.
    holds = FunctionCallee(:holds, t -> (l = Matrix{Float64}[t .+ 0]; l[1][1]))
    q = update_in_place(Procedure(:kept; inputs = [:t => M, :k => Int], outputs = (:t, :a), types = (; a = Float64, c = V),
        body = [Call(:c, FunctionCallee(:next, (t, k) -> t[:, k] .+ 1), (:t, :k)), ReplaceSlice(:t, :t, :k, :c; dimension = 2), Call(:a, holds, :t)]))
    keep = (; t = zeros(2, 2))
    m = prepare_device(q, 2; storage = storage_needed(q, zeros(2, 2), 1; keep), keep)
    launch() = (numbers = fill(-1, 2); a = zeros(2); launch!(m, numbers, (m.kept.t, a), (m.kept.t, 1)); (numbers, a))
    keep!(m, :t, zeros(2, 2, 2))
    @test_throws "Set those again" launch()
    keep!(m, :t, zeros(2, 2, 2))
    @test launch() == ([0, 0], [1.0, 1.0]) && kept(m, :t)[:, :, 2] == [1.0 0.0; 1.0 0.0]
    @test launch() == ([0, 0], [2.0, 2.0]) && kept(m, :t)[:, :, 2] == [2.0 0.0; 2.0 0.0]
    # Storage for the run that finds the need as well, where a kept result is measured first.
    q = Procedure(:kept; inputs = [:x => V], outputs = (:r, :a), types = (; a = Float64, r = V),
        body = [Call(:r, FunctionCallee(:many, v -> sum([v .* k for k in 1:9])), :x), Call(:a, FunctionCallee(:holds, r -> DeviceHolder(r).held[1]), :r)])
    keep = (; r = zeros(4))
    m = prepare_device(q, 2; storage = storage_needed(q, x; keep = (:r,)), keep)
    numbers, a = fill(-1, 2), zeros(2)
    launch!(m, numbers, (m.kept.r, a), ([x 2x],))
    @test numbers == [0, 0] && a ≈ [13.5, 27.0] && kept(m, :r) ≈ [45x 90x]
    # Such a method reads data that all slots share where they are, without a copy.
    data = [5.0, 6.0]
    q = Procedure(:reads_data; inputs = [:x => V, :d => V], outputs = (:a, :same), types = (; a = Float64, same = Float64),
        body = [Call(:a, FunctionCallee(:holds, device_holds), :x), Call(:same, FunctionCallee(:is_data, d -> d === data ? 1.0 : 0.0), :d)])
    storage = storage_needed(q, copy(x), Shared(data))
    numbers, a, same = fill(-1, 2), zeros(2), zeros(2)
    launch!(prepare_device(q, 2; storage), numbers, (a, same), ([x 2x], Shared(data)))
    @test numbers == [0, 0] && a == [7.0, 7.0] && same == [1.0, 1.0]
    # A bound of the storage says why there is none.
    @test_throws "needs Julia's own arrays (something for a `Vector{Float64}`" storage_bound(q, copy(x), Shared(data))
    # A device need not have 64 bits.
    q = Procedure(:doubles; inputs = [:x => Vector{Float32}], outputs = (:a,), types = (; a = Float32),
        body = [Call(:a, FunctionCallee(:doubled, x -> sum(2 .* x)), :x)])
    to(b) = eltype(b) === Float64 ? error("no 64 bits") : b
    numbers, a = fill(-1, 2), zeros(Float32, 2)
    launch!(prepare_device(q, 2; storage = storage_needed(q, Float32[1, 2]), to), numbers, (a,), (Float32[1 3; 2 4],))
    @test numbers == [0, 0] && a == [6, 14]
    # A graphics card has no such arrays. What it can run there gives Julia's values, and the
    # rest is refused, when the method is prepared or at its launch.
    on_a_card(k, want) = prepare_device(plated_method(k, (want,), (x, rows)), 2; storage = [Float64 => 60, Int => 60, Bool => 60], to = DeviceCard)
    launched(m) = (numbers = fill(-1, 2); out = zeros(2); launch!(m, numbers, (out,), ([x 2x], Shared(rows))); (numbers, out))
    for (k, want) in ((asks_in_a_try, :asked), (needs_arrays, :asked), (needs_arrays, :compared), (needs_arrays, :asked_any),
                      (needs_arrays, :declared))
        @test launched(on_a_card(k, want)) == ([0, 0], [prepare(k; want)(y, rows) for y in (x, 2x)])
    end
    @test_throws "another one in Julia" launched(on_a_card(needs_arrays, :asked_bits))
    @test_throws "something for a `Vector{Float64}`" launched(on_a_card(needs_arrays, :stored))
end

# A child kernel that asks for the type of an array, called in a branch, a loop or a
# function, with keywords, and by a child of its own. One with a plate or with several
# results is prepared for such a place, and one may ask by a name of the type it captures.
@kernel child_asks(x::AbstractVector) = begin
    out = x isa Vector ? sum(x) : -1.0
end
@kernel child_asks_scaled(x::AbstractVector; scale::Float64 = 1.0) = begin
    out = x isa Vector ? scale * sum(x) : -1.0
end
@kernel child_of_asking(x::AbstractVector, on::Bool) = begin
    out = on ? child_asks(x) + 1.0 : 0.0
end
@kernel child_asks_nothing(x::Vector{Float64}) = begin
    out = sum(x)
end
@kernel asks_in_arm(x::Vector{Float64}, on::Bool) = begin
    y = on ? child_asks(x) : 0.0
end
@kernel asks_in_loop(x::Vector{Float64}, on::Bool) = begin
    y = begin
        total = 0.0
        for i in 1:3
            total += child_asks(x) + child_asks_scaled(x; scale = 1.0 * i)
        end
        total
    end
end
@kernel asks_in_function(x::Vector{Float64}, on::Bool) = begin
    y = sum(i -> child_asks(x), 1:3)
end
@kernel asks_with_keyword(x::Vector{Float64}, on::Bool) = begin
    y = on ? child_asks_scaled(x; scale = 2.0) : 0.0
end
@kernel asks_two_deep(x::Vector{Float64}, on::Bool) = begin
    y = on ? child_of_asking(x, on) : 0.0
end
@kernel asks_of_view(x::Vector{Float64}, on::Bool) = begin
    y = on ? child_asks(view(x, 1:2)) - 1.0 : 0.0
end
@kernel asks_nowhere(x::Vector{Float64}, on::Bool) = begin
    y = on ? child_asks_nothing(x) : 0.0
end
@kernel plated_child_asks(x::AbstractVector) = begin
    cells = plate(x) do v; 2v; end
    out = x isa Vector ? sum(cells) : -1.0
end
@kernel asks_beside_total(x::AbstractVector) = begin
    total = sum(x)
    asked = x isa Vector ? 1.0 : -1.0
end
const (asks_by_alias, alias_child) = let Held = Vector{Float64}
    @kernel direct(x::Vector{Float64}, on::Bool) = begin
        y = x isa Held ? sum(x) : -1.0
    end
    @kernel child(x::Vector{Float64}) = begin
        out = x isa Held ? sum(x) : -1.0
    end
    direct, child
end
@kernel plated_in_function(x::Vector{Float64}, on::Bool) = begin
    y = sum(i -> plated_child_asks(x), 1:3)
end
@kernel plated_in_loop(x::Vector{Float64}, on::Bool) = begin
    y = begin
        total = 0.0
        for i in 1:3
            total += plated_child_asks(x)
        end
        total
    end
end
@kernel several_in_function(x::Vector{Float64}, on::Bool) = begin
    y = sum(i -> asks_beside_total(x).asked, 1:3)
end
@kernel alias_in_function(x::Vector{Float64}, on::Bool) = begin
    y = sum(i -> alias_child(x), 1:3)
end
@testset "a child kernel in a branch, a loop or a function that asks for a type" begin
    x = [1.0, 2.0]
    method(k) = Procedure(:evaluate; inputs = [:x => Vector{Float64}, :on => Bool], outputs = (:y,), types = (; y = Float64),
        body = [Call(:y, KernelCallee(k; want = :y), (:x, :on))])
    for (k, value) in ((asks_in_arm, 3.0), (asks_in_loop, 27.0), (asks_in_function, 9.0), (asks_with_keyword, 6.0),
                       (asks_two_deep, 4.0), (asks_of_view, -2.0), (asks_nowhere, 3.0), (plated_in_function, 18.0),
                       (plated_in_loop, 18.0), (several_in_function, 3.0), (alias_in_function, 9.0), (asks_by_alias, 3.0))
        p = method(k)
        @test prepare(k; want = :y)(x, true) === value
        alone = prepare_nonallocating(p)
        @test alone(x, true) === value && alone(x, true) === value
        # The code gets Julia's answer from the arrays of the slot.
        @test string(alone) == "SingleMethod(evaluate)" && (bytes_of(alone, (x, true)); bytes_of(alone, (x, true))) == 0
        numbers, y = fill(-1, 2), zeros(2)
        launch!(prepare_device(p, 2; storage = storage_needed(p, x, true)), numbers, (y,), ([x 2x], [true, false]))
        @test numbers == [0, 0] && y == [value, prepare(k; want = :y)(2x, false)]
        # So a graphics card can run it.
        fill!(numbers, -1); fill!(y, 0)
        launch!(prepare_device(p, 2; storage = storage_needed(p, x, true), to = DeviceCard), numbers, (y,), ([x 2x], [true, false]))
        @test numbers == [0, 0] && y == [value, prepare(k; want = :y)(2x, false)]
    end
end

# What Julia has is often no `Array`: a view, a `reshape` of one, what a kernel is bound to, and
# what it makes from that. Each result is one question.
@kernel asks_of_parts(q::Vector{Float64}, A::Matrix{Float64}) = begin
    reshaped = reshape(q, 1, length(q)) isa Matrix ? 1.0 : 2.0
    in_one = vec(A) isa Vector ? 1.0 : 2.0
    in_one_type = typeof(vec(A)) == typeof(q) ? 1.0 : 2.0
    behind = parent(view(q, 1:2)') isa Vector ? 1.0 : 2.0
    behind_shape = parent(reshape(view(q, 1:4), 2, 2)) isa Vector ? 1.0 : 2.0
    shape = reshape(view(q, 1:4), 2, 2) isa Matrix ? 1.0 : 2.0
    shape_of_gaps = typeof(reshape(view(A, 1:2, 1:2), 4)) <: Base.ReshapedArray{Float64,1,<:SubArray,<:Tuple{Any}} ? 1.0 : 2.0
    shape_of_flipped = typeof(vec(A')) <: Base.ReshapedArray{Float64,1,<:Any,<:Tuple{Any}} ? 1.0 : 2.0
    bits = reshape(q .> 0.2, 2, 2) isa BitMatrix ? 1.0 : 2.0
    of_shape = parent(view(reshape(q, 2, 2), :, 1)) isa Matrix ? 1.0 : 2.0
    in_order = view(A, 1:3) isa SubArray{Float64,1,Vector{Float64},Tuple{UnitRange{Int}},true} ? 1.0 : 2.0
    twice = view(view(q, 1:3), 1:2) isa SubArray{Float64,1,Vector{Float64},Tuple{UnitRange{Int}},true} ? 1.0 : 2.0
    own_bytes = Float64(sizeof(q') + sizeof(A') + sizeof(view(q, 1:2)))
    can_change = (ismutable(vec(A)) ? 1.0 : 2.0) + (ismutable(view(q, 1:2)) ? 10.0 : 20.0) + (isimmutable(q) ? 100.0 : 200.0)
    how_made = Float64(Core.sizeof(q) + Base.summarysize(q) + 10 * hasproperty(q, :arena) + 100 * isdefined(q, 1))
    text = Float64(length(string(2 .* A[1:0, :])) + length("$(A[1:0, :])") + length(string(A)))
    text_of_row = Float64(length(string(q')) + length(string(transpose(2 .* q))))
    text_of_ref = Float64(length(string(Ref(2 .* q))))
    text_of_list = Float64(length(string([view(q, 1:k) for k in 1:2])))
    by_types = invoke(sum, Tuple{Vector{Float64}}, 2 .* q)
    by_types_caught = try
        invoke(sum, Tuple{Vector{Float64}}, 2 .* q)
    catch
        -5.0
    end
end
@kernel asks_of_data(q::Vector{Float64}, data) = begin
    kind = (data isa Vector ? 1.0 : 2.0) + (data isa Matrix ? 10.0 : 20.0) + (data isa SubArray ? 100.0 : 200.0) + (typeof(data) == typeof(q) ? 1e3 : 2e3)
    twice = 2 .* data isa Array ? sum(q) : -sum(q)
    turned = typeof(data') <: LinearAlgebra.Adjoint{Float64,<:Array} ? sum(q) : -sum(q)
end
# The cells of a plate, the default of an argument, a marked function that has a value only with
# Julia's arrays or that calls one for a `Vector`, and functions that never return in a slot.
@kernel default_asks(x; T = typeof(x), bytes = sizeof(x)) = begin; out = (T == Vector{Float64} ? 1.0 : 2.0) + bytes; end
@traceable only_with_julias(x) = Float64(length(summary(x)))
kind_of(x) = 2.0
kind_of(x::Vector) = 1.0
@traceable kind_after(x, k) = k == 0 ? kind_of(x) : kind_after(x, k - 1)
@traceable kind_through(x) = kind_of(x)
# Defaults that ask by the entries of a list, by a marked function and by a comparison.
@traceable kind_said(x) = x isa Vector ? 1.0 : 2.0
@kernel entry_default(xs; T = eltype(xs)) = begin; out = T == Vector{Float64} ? 1.0 : 2.0; end
@kernel marked_default(x; kind = kind_said(x)) = begin; out = kind + sum(x); end
@kernel compared_default(xs, kind = eltype(xs) == Vector{Float64} ? 1.0 : 2.0) = begin; out = 1.0 * kind; end
@kernel asks_elsewhere(q::Vector{Float64}, A::Matrix{Float64}) = begin
    of_entries = size(A, 1) > 1 ? entry_default([k .* q for k in 1:2]) : 0.0
    of_marked = size(A, 1) > 1 ? marked_default(2 .* q) : 0.0
    of_compared = size(A, 1) > 1 ? compared_default([k .* q for k in 1:2]) : 0.0
    # Along an axis, with a function that has a value only with Julia's arrays.
    along = sum(sum(x -> (q .> 1.5) isa BitVector ? x : -x, A; dims = 1))
    along_two = sum(prod(x -> (q .> 1.5) isa BitVector ? x : -x, A; dims = (1, 2)))
    along_from = sum(maximum(x -> (q .> 1.5) isa BitVector ? x : -x, A; dims = 2, init = -1.0))
    # `sizeof` as a value, where the code of a function stays as it is.
    either = Float64(sum(k -> (k == 1 ? sizeof : length)(q), 1:2))
    # The names of a tuple, and a method for types that arrays of a slot have too.
    named = begin
        p = (; a = 2 .* q, b = 1.0)
        (hasproperty(p, :c) ? 1.0 : 2.0) + (isdefined(p, :a) ? 10.0 : 20.0) + 100 * nfields(p) + length(propertynames(p))
    end
    by_abstract = Float64(invoke(length, Tuple{AbstractVector{Float64}}, 2 .* q))
    views = sum(c -> c isa Vector ? 1.0 : 2.0, plate(q) do v; view(q, 1:2); end)
    defaults = length(q) > 1 ? default_asks(q) : 0.0
    only_julias = only_with_julias(q)
    after = kind_after(q, 2)
    through = kind_through(q)
    summed = sum(x -> (q .> 1.5) isa BitVector ? x : -x, q)
    multiplied = prod(x -> (q .> 1.5) isa BitVector ? x : -x, q)
    mapped = sum(map(x -> (q .> 1.5) isa BitVector ? x : -x, q))
    listed = sum([(q .> 1.5) isa BitVector ? x : -x for x in q])
    dotted = sum((x -> x * length(summary(q))).(q))
    # Functions of the kernel itself, with the name of a question.
    own_size = begin
        sizeof(x) = 3.0
        sizeof(q)
    end
    own_type = begin
        function typeof(x)
            x isa Vector ? 5.0 : 6.0
        end
        typeof(q)
    end
    given_size = begin
        f(sizeof, x) = sizeof(x)
        f(sum, q)
    end
    # The name of a field or of a keyword is none, and all have the same `sizeof` of a type.
    names = (; summary = sum(q), sizeof = 2.0).summary + Float64(sizeof(Float64))
end
@testset "questions about arrays that are no `Array` in Julia" begin
    q, A = [0.1, 0.2, 0.3, 0.4], [1.0 2.0; 3.0 4.0; 5.0 6.0]
    # In a slot of its own twice, and in two slots.
    function values_of(k, inputs, want; bound = (;))
        names = [Symbol(:x, i) for i in eachindex(inputs)]
        p = Procedure(:evaluate; inputs = [n => typeof(x) for (n, x) in zip(names, inputs)], outputs = (:out,), types = (; out = Float64),
            body = [Call(:out, KernelCallee(k; want, bound), Tuple(names))])
        alone = prepare_nonallocating(p)
        numbers, out = fill(-1, 2), zeros(2)
        launch!(prepare_device(p, 2; storage = storage_needed(p, inputs...)), numbers, (out,), map(Shared, inputs))
        (alone(inputs...), alone(inputs...), (numbers == [0, 0] ? out : numbers)...), string(alone), (bytes_of(alone, inputs); bytes_of(alone, inputs))
    end
    for k in (asks_of_parts, asks_elsewhere), want in k.want_names
        value = prepare(k; want)(q, A)
        got, shown, bytes = values_of(k, (q, A), want)
        @test (want => got) == (want => (value, value, value, value))
        # Of no entries as well, where Julia has no value for the sum of a function's.
        if want in (:views, :summed, :multiplied)
            empty_q = Float64[]
            base_error = try
                if want === :views
                    sum(c -> c isa Vector ? 1.0 : 2.0, [view(empty_q, 1:2) for _ in empty_q])
                else
                    reduce_with = want === :summed ? sum : prod
                    reduce_with(x -> (empty_q .> 1.5) isa BitVector ? x : -x, empty_q)
                end
            catch err
                err
            end
            @test base_error isa Union{MethodError,ArgumentError}
            # Match the message too on Julia 1.11+. The MethodError on 1.10 contains the mapper itself.
            expected = base_error isa ArgumentError ? base_error : typeof(base_error)
            @test_throws expected prepare(k; want)(empty_q, A)
            @test_throws expected values_of(k, (empty_q, A), want)
        elseif k === asks_elsewhere
            @test values_of(k, (Float64[], A), want)[1] == ntuple(_ -> prepare(k; want)(Float64[], A), 4)
        end
        # What has one answer in every slot takes no heap.
        want in (:reshaped, :in_one, :behind, :shape, :in_order, :own_size, :own_type, :given_size, :names, :of_entries, :named, :by_abstract) &&
            @test (want, shown, bytes) == (want, "SingleMethod(evaluate)", 0)
    end
    datas = (; view = view([1.0, 2.0, 3.0], 1:2), bits = BitVector([1, 0, 1]), symmetric = LinearAlgebra.Symmetric([1.0 2.0; 2.0 3.0]),
        shaped = reshape(view([1.0, 2.0, 3.0, 4.0], 1:4), 2, 2), range = 1.0:3.0, vector = [1.0, 2.0])
    for (kind, data) in pairs(datas), want in asks_of_data.want_names
        value = prepare(asks_of_data; want)(q, data)
        got, shown, _ = values_of(asks_of_data, (q,), want; bound = (; data))
        @test (kind, want, got) == (kind, want, (value, value, value, value))
        # Only what Julia makes around a view can be another type.
        (kind === :vector || kind in (:view, :shaped) && want !== :turned) && @test (kind, want, shown) == (kind, want, "SingleMethod(evaluate)")
        # What every slot reads is no copy either.
        kind in (:view, :symmetric) || continue
        p = Procedure(:evaluate; inputs = [:q => Vector{Float64}, :data => typeof(data)], outputs = (:out,), types = (; out = Float64),
            body = [Call(:out, KernelCallee(asks_of_data; want), (:q, :data))])
        numbers, out = fill(-1, 2), zeros(2)
        launch!(prepare_device(p, 2; storage = storage_needed(p, q, data)), numbers, (out,), (Shared(q), Shared(data)))
        @test (kind, want, numbers, out) == (kind, want, [0, 0], [value, value])
    end
end

# A child kernel that asks for nothing, prepared for an arm, a loop, a function or a
# comprehension: its arrays stand in the item's storage, and the next pass takes it again.
@kernel child_steps(x::Vector{Float64}, a::Float64) = begin
    y = scan(x, Ref(a); init = 0.0) do carry, v, a
        n = carry + a * v
        (n, n)
    end
end
@kernel child_joins(x::Vector{Float64}, a::Float64) = begin
    out = reduce(vcat, plate(x, Ref(x), Ref(a)) do v, x, a
        (a * v) .* x
    end)
end
@kernel steps_or_none(x::Vector{Float64}, a::Float64) = begin
    y::Vector{Float64} = a > 1.0 ? child_steps(x, a) : a .* x
end
@kernel storing_children(x::Vector{Float64}, as::Vector{Float64}) = begin
    in_arm = plate(as, Ref(x)) do a, x
        a > 1.0 ? sum(child_steps(x, a)) : sum(child_joins(x, a))
    end
    in_loop = begin
        total = 0.0
        for a in as
            total += sum(steps_or_none(x, a)) + maximum(child_joins(x, a))
        end
        total
    end
    in_function = map(a -> sum(steps_or_none(x, a)), as)
    in_list = [sum(child_steps(x, a)) + sum(steps_or_none(x, a)) for a in as]
end
@testset "a child kernel in a branch, a loop or a function that makes arrays: $want" for want in (:in_arm, :in_loop, :in_function, :in_list)
    T = want === :in_loop ? Float64 : V
    p = Procedure(:evaluate; inputs = [:x => V, :as => V], outputs = (:y,), types = (; y = T),
        body = [Call(:y, KernelCallee(storing_children; want), (:x, :as))])
    native, x, as = prepare(storing_children; want), [1.0, 2.0, 3.0], [0.5 1.5; 2.0 0.75]
    alone = prepare_nonallocating(p)
    for a in eachcol(as)
        @test alone(x, a[:]) == native(x, a[:])
        bytes_of(alone, (x, a[:]))
        @test bytes_of(alone, (x, a[:])) == 0
    end
    y = want === :in_loop ? zeros(2) : zeros(2, 2)
    expected = want === :in_loop ? [native(x, a[:]) for a in eachcol(as)] : reduce(hcat, [native(x, a[:]) for a in eachcol(as)])
    storage = mergewith(max, (Dict{Type,Int}(storage_needed(p, x, a[:])) for a in eachcol(as))...)
    m, numbers = prepare_device(p, 2; storage), fill(-1, 2)
    for launch in (() -> launch!(m, numbers, (y,), (Shared(x), as)), () -> launch!(KernelAbstractions.CPU(), m, numbers, (y,), (Shared(x), as)))
        fill!(numbers, -1), fill!(y, NaN)
        launch()
        @test numbers == [0, 0] && y ≈ expected
    end
    # A loop needs the storage of one pass, however many there are: only `as` is longer.
    floats(n) = Dict{Type,Int}(storage_needed(p, x, fill(2.0, n)))[Float64]
    @test want !== :in_loop || floats(20) - floats(2) == 18
end

# Arrays that a function with a source makes: with a loop after `zeros`, in a comprehension,
# by broadcasting, in a function it calls, and as its result. Some have a declared type, a
# type of the call, any number of arguments, or the name of another function in the kernel.
@traceable function device_largest(x, a, b)
    y = zeros(b - a + 1)
    for k in 1:length(y)
        y[k] = x[a+k-1]
    end
    m = y[1]
    for k in 2:length(y)
        m = max(m, y[k])
    end
    m
end
@traceable device_squares(x, n) = [x[k]^2 for k in 1:n]
@traceable device_squared(x, n) = sum(device_squares(x, n)) + sum(x .* 2)
@traceable device_mean(x::V, others::Vararg{Int}) where {V<:Vector{Float64}} = sum(x) / length(x)
@traceable function device_reversed(x::Vector{Float64})
    y = Vector{Float64}(undef, length(x))
    for k in 1:length(x)
        y[k] = x[end-k+1] - device_mean(x)
    end
    y
end
@traceable function device_picked(x::AbstractVector{T}, at::Int...)::Vector{Float64} where {T}
    length(at) == 0 && return zeros(1)
    y::Vector{T} = zeros(T, length(at))
    for k in 1:length(at)
        y[k] = x[at[k]]
    end
    y .*= 2
    y
end
@traceable device_picked(x::Vector{Int}, at::Int...) = [x[1], length(at)]
# Comprehensions beside loops: some in a loop, one within another, a loop and a name of its
# own in an entry, a `where` type, and loops without checks.
@traceable function device_mixed(x::Vector{T}, n) where {T}
    shift = T(2)
    w = [shift * v for v in x]
    total = zero(T)
    @inbounds for k in 1:n
        w[k] += k
        parts = [(low = v - k, high = convert(T, v * shift)) for v in w]
        total += sum(p.high - p.low for p in parts)
    end
    table = [sum([v * k for v in w]) + i for i in 1:2, k in 1:n]
    sums = [begin
        s = zero(T)
        @simd for k in 1:i
            s += w[k]
        end
        s
    end for i in 1:n]
    y = stack([v, v * n] for v in w)
    y[1, 1] = total
    y[2, 1] = sum(table)
    y[1, 2] = sum(sums)
    y
end
# Of two methods the one without the mark is what Julia calls for a `Float64`.
@traceable device_either(x, y) = sum([v + y for v in x])
device_either(x, y::Float64) = y
@traceable device_factorial(n) = n <= 1 ? sum(ones(1)) : n * device_factorial(n - 1)
@kernel calls_makers(x::Vector{Float64}, a::Vector{Int}, b::Vector{Int}) = begin
    largest::Float64 = device_largest(x, a[1], b[1])
    in_cells = plate(a, b) do i, j
        c::Float64 = device_largest(x, i, j) - device_squared(x, j)
    end
    picked::Vector{Float64} = device_picked(x, a[1], b[1], 2)
    in_lists::Vector{Vector{Float64}} = plate(a) do i
        device_picked(x, i, 2)
    end
    joined::Vector{Float64} = reduce(vcat, in_lists)
    of_none::Float64 = sum(device_picked(x)) + sum(device_picked(a, 1, 2))
    mixed::Matrix{Float64} = device_mixed(x, 3)
    in_entries::Vector{Float64} = [device_squared(x, n) for n in b]
    turned::Vector{Float64} = device_reversed(x)
    mean::Float64 = device_mean(x)
    named::Float64 = let device_squares = (y, n) -> y[n]
        device_squares(x, 2) + device_squared(x, 1)
    end
    either::Float64 = device_either(x, 2.0) + device_either(x, 2)
end
# What a call may do with the arrays it gets and makes: put one into a list, write what it
# declares, use a name again for something else, and take functions.
@traceable device_replaces!(xs, k, a) = (xs[k] = a .* xs[k]; nothing)
@traceable function device_declared_local(x)
    counts::Vector{Int} = [1, 2, 3]
    counts *= 2.0
    y::Vector{Float64} = x .* 2
    y[1] = 7.0
    summary = (y = sum(y), n = length(y))
    for k in 1:2
        z::Vector{Float64} = y .+ k
        y[k] = sum(z)
    end
    for k in 1:2
        z = y[k]
        y[k] = z + 1
    end
    sum(y) + summary.y * summary.n + (eltype(counts) === Int ? 1 : 1000)
end
@traceable device_applies(f, x) = sum([f(v) for v in x])
@traceable device_scaled(x::AbstractVector{T}, a) where {T} = [T(a) * v for v in x]
@traceable device_made(v) = (y = [v, 2v, 3v]; y[2] = y[1] + y[3]; sum(y))
# An array that grows is Julia's, and one of a type that the storage has no room for.
@traceable function device_grown(x)
    y = Float64[]
    for v in x
        v > 0.15 && push!(y, v)
    end
    sum(y)
end
@traceable function device_narrow(x)
    y::Vector{Float32} = [1.0, 2.0, 3.0, 4.0]
    y += x
    sum(y)
end
# Two numbers of different types are not for the method with one `T`, and the most specific
# method is meant also if its code cannot be taken.
device_pick(x::Real, y::Real) = x + 2y
@traceable device_pick(x::T, y::T) where {T<:Real} = sum([x, y])
@traceable device_chosen(x::AbstractVector) = sum([v for v in x])
@traceable device_chosen(x::Vector{Float64}) = (y = Float64[]; append!(y, x); -sum(y))
@kernel calls_with_arrays(x::Vector{Float64}) = begin
    replaced::Float64 = let xs = [x .* 1.0, x .* 2.0]
        device_replaces!(xs, 1, 3.0)
        y = x .+ 100.0
        sum(xs[1]) + sum(y)
    end
    declared::Float64 = device_declared_local(x)
    applied::Float64 = let s = x[2]
        device_applies(x) do v
            v * s
        end + device_applies(sin, x) + device_applies(v -> v - s, x)
    end
    scaled::Vector{Float64} = device_scaled(x, 2) .+ x
    fused::Vector{Float64} = (v -> device_made(v)).(x) .+ device_made.(x)
    picked::Float64 = device_pick(1, x[1]) + 10 * device_pick(x[1], x[2])
    path = scan(x; init = 0.0) do c, a
        n::Float64 = c + a
        (n, n)
    end
    # A total of vectors that a scan gives, and one of vectors that Julia allocates.
    of_path::Vector{Float64} = sum(plate(path) do c
        x .* c
    end)
    grown::Float64 = device_grown(x)
    narrow::Float64 = device_narrow(x)
    filtered::Vector{Float64} = sum(plate(x) do a
        [a * v for v in x if v > 0.15]
    end)
end
# What only Julia's own arrays can do, so that the function is Julia's: places that hold a
# `Vector`, a type that is compared, and functions that take a `Vector` or make one longer.
device_only(y::AbstractVector) = 1.0
device_only(y::Vector{Float64}) = 2.0
@traceable device_extended!(y, x) = (push!(y, sum(x)); nothing)
@traceable function device_rows(x, n)
    rows = Vector{Vector{Float64}}(undef, n)
    for k in 1:n
        r = zeros(k)
        rows[k] = r
        for j in 1:k
            r[j] = x[j]
        end
    end
    sum(rows[n])
end
@traceable device_asks(x) = (y = [v for v in x]; y isa Vector{Float64} ? 1.0 : 2.0)
@traceable device_compares(x) = (y = [v for v in x]; typeof(y) <: DenseVector ? 1.0 : 2.0)
@traceable device_gives(x) = device_only([v for v in x])
@traceable device_passes(x) = (y = [v for v in x]; sum(map(device_only, (y, y))))
@traceable device_same_type(x::V) where {V<:AbstractVector} = (y = [v for v in x]; (y isa V ? 1.0 : 2.0) + (typeof(y) == typeof(x) ? 10.0 : 20.0))
@traceable device_same_types(x) = device_same_type([v for v in x])
@traceable device_named_type(x) = (T = Vector{Float64}; y = [v for v in x]; y isa T ? 1.0 : 2.0)
@traceable device_type_of(x) = (T = typeof(x); y = [v for v in x]; y isa T ? 1.0 : 2.0)
@traceable device_types_of(x) = device_type_of([v for v in x])
# A place for a `Vector`, where another array would go as a copy.
@traceable device_place(x::V) where {V<:AbstractVector} = (z = [2v for v in x]; y::V = z; y[1] = 0.0; sum(z))
@traceable device_places(x) = device_place([v for v in x])
const DeviceTable = Dict{Int,Vector{Float64}}
@traceable device_table(x) = (z = [v for v in x]; d = DeviceTable(); d[1] = z; z[1] = 5.0; d[1][1])
# A function that is not called where it stands.
const DEVICE_RULES = (device_only, sum)
@traceable device_rule(x) = DEVICE_RULES[1]([v for v in x])
@traceable device_on_made(g, x) = g([v for v in x])
@traceable device_folds(x) = sum(foldl(push!, x; init = Float64[]))
device_both(p) = 1.0
device_both(p::Tuple{Vector{T},Vector{T}}) where {T} = 2.0
@traceable device_pairs(x) = (y = [v for v in x]; device_both((y, y)))
const DevicePair = Tuple{Vector,Vector}
@traceable device_tests_pair(x) = (y = [v for v in x]; typeof((y, y)) <: DevicePair ? 1.0 : 2.0)
@traceable function device_list(rows::V) where {V<:AbstractVector}
    out = Vector{eltype(V)}(undef, length(rows))
    for k in eachindex(rows)
        r = 2 .* rows[k]
        out[k] = r
        r[1] = 0.0
    end
    out[1][1]
end
const DeviceRowsOf = Vector{Vector{Float64}}
@traceable device_aliased(x) = (l = DeviceRowsOf(undef, 1); l[1] = [2v for v in x]; sum(l[1]))
@traceable device_lists_made(x) = device_list([[v, v] for v in x])
@traceable device_copies(x) = (y = Float64[]; copy!(y, x); sum(y))
# Functions that call themselves or each other, also with methods for other arguments: a
# test in the first is the test of all that calls it.
@traceable device_kind(y) = y isa Vector ? 1.0 : 2.0
@traceable device_kind(x, n) = device_kind([v for v in x])
@traceable device_held(y) = 2.0
@traceable device_held(y::Vector{Float64}) = 1.0
@traceable device_holds_after(x, n) = n == 0 ? device_held(x) : device_holds_after([v for v in x], n - 1)
@traceable device_each(v::Real) = v^2
@traceable device_each(x::Vector{Float64}) = sum([device_each(v) for v in x])
@traceable device_each_made(x) = device_each([v for v in x])
@traceable device_parted(y) = -1.0
@traceable device_parted(y::Vector{Float64}) = sum([v for v in y])
@traceable device_parted(t::Tuple) = device_parted(t[1]) + device_parted(t[2])
@traceable device_parts(x) = device_parted(([v for v in x], [2v for v in x]))
@traceable function device_applied(g, x, n)
    if n == 0
        sum([g(v) for v in x])
    else
        device_applied(x, n - 1) do v
            v / 2
        end
    end
end
@traceable device_even(y, n) = -1.0
@traceable device_even(y::Vector{Float64}, n) = n == 0 ? sum(y) : device_odd([v / 2 for v in y], n)
@traceable device_odd(y, n) = device_even(y, n - 1)
@traceable device_halves(x, n) = device_even([v for v in x], n)
@traceable device_extends(x) = (y = Float64[]; device_extended!(y, x); y[1])
@kernel calls_julias(x::Vector{Float64}) = begin
    rows::Float64 = device_rows(x, 3)
    asks::Float64 = device_asks(x)
    compares::Float64 = device_compares(x)
    gives::Float64 = device_gives(x)
    passes::Float64 = device_passes(x)
    halves::Float64 = device_halves(x, 3)
    halves_once::Float64 = device_halves(x, 1)
    kind::Float64 = device_kind(x, 1)
    holds::Float64 = device_holds_after(x, 1)
    each::Float64 = device_each_made(x)
    parts::Float64 = device_parts(x)
    applied::Float64 = device_applied(sin, x, 2)
    same_type::Float64 = device_same_types(x)
    named_type::Float64 = device_named_type(x)
    copies::Float64 = device_copies(x)
    types_of::Float64 = device_types_of(x)
    tests_pair::Float64 = device_tests_pair(x)
    lists::Float64 = device_lists_made(x)
    aliased::Float64 = device_aliased(x)
    places::Float64 = device_places(x)
    table::Float64 = device_table(x)
    rule::Float64 = device_rule(x)
    on_made::Float64 = device_on_made(device_only, x)
    acts::Float64 = device_spreads_all(device_act, x)
    of_kind::Float64 = device_of_kind(DeviceRow, x)
    folds::Float64 = device_folds(x)
    pairs::Float64 = device_pairs(x)
    extends::Float64 = device_extends(x)
end
# Functions that run later than where they stand, or read what may have no value; a pair as
# the last value, an assertion, a search, and entries of a type without storage.
@traceable function device_late(x)
    s = 1.0
    later = Iterators.map(v -> v * s, x)
    s = 2.0
    t = zeros(1)
    for v in later
        t[1] += v
    end
    t[1]
end
@traceable function device_some(x, on)
    if on
        s = x[1]
    end
    sum([on ? v - s : v for v in x])
end
@traceable function device_local(x, on)
    local s
    if on
        s = x[1]
    end
    sum([on ? v - s : v for v in x])
end
# A variable that gets another value in a scope of its own or in a loop, and one of a `let`
# with the name of one outside that may have no value.
@traceable function device_later(x)
    let s = 1.0
        fs = [u -> u * s for v in x]
        s = 2.0
        fs[1](1.0)
    end
end
@traceable function device_passes_on(x)
    local s, f
    for k in 1:2
        s = 1.0 * k
        k == 1 && (f = [u -> u * s for v in x])
    end
    f[1](1.0)
end
@traceable function device_hides(x, on)
    if on
        s = x[1]
    end
    t = let
        local s = 0.5
        2s
    end
    t + sum([on ? v - s : v for v in x])
end
@traceable device_within(x) = sum([let (a, b) = minmax(v, 0.25)
    b - a
end for v in x])
@traceable function device_pair(x)
    y::Vector{Float64} = x .* 2
    (y, s) = (y .+ 1, 3.0)
end
@traceable function device_typed_pair(x)
    (y::Vector{Float64}, s) = (x .* 2, 3.0)
    y[1] = s
    sum(y)
end
# A declared name for an argument, and an assertion, in functions that make no array; an
# argument with the name of a function that takes a `Vector` only.
@traceable device_zeroed!(x) = (y::Vector{Float64} = x; y[1] = 0.0; nothing)
@traceable device_asserted(x) = sum(x::Vector{Float64})
@traceable device_zeroes(x) = (y = [v for v in x]; device_zeroed!(y); device_asserted(y))
device_weights(y::Vector{Float64}) = y ./ sum(y)
@traceable device_spread(x, device_weights) = sum([v for v in x] .* device_weights)
# A declared result; and types and names that say nothing about arrays.
@traceable function device_same(x)::Vector{Float64}
    x
end
@traceable device_written(x) = (y = [v for v in x]; z = device_same(y); z[1] = 0.0; sum(y))
@traceable function device_of_entries(x::V, shift::T) where {V<:AbstractVector,T}
    y, total = zeros(eltype(V), 2), 0.0
    for v in x
        device_weights = v - (T === Float64 ? shift : 0.0)
        total += device_weights^2
    end
    y[1] = total
    typeof(total) == Float64 ? sum(y) : 0.0
end
const DEVICE_ROWS = Vector{Vector{Float64}}(undef, 4)
@traceable device_unset(x) = (y = [v for v in x]; isassigned(DEVICE_ROWS, 1) ? 0.0 : sum(y))
@traceable device_sized(x, ::Val{N}) where {N} = (y = zeros(N); y[1] = 2.0; N == 1 ? x[1] : sum(y))
@traceable function device_summed(::Type{T}, x) where {T}
    s::T = zero(T)
    for v in [2v for v in x]
        s += v
    end
    T <: Union{Float32,Float64} ? s : zero(T)
end
# A function with a method for a `Vector` that a kernel gives another one, which may give it
# an array: that one is Julia's then.
device_act(v::Float64) = 2v
device_act(v::Vector{Float64}) = device_act.(v)
@traceable device_spreads(g, x::Vector{Float64}) = sum([g(v) for v in x])
@traceable device_spreads_all(g, x) = sum(g([v for v in x])) + sum([g(v) for v in x])
const DeviceRow = Vector{Float64}
@traceable device_of_kind(::Type{V}, x) where {V} = (y = [2v for v in x]; y isa V ? 1.0 : 2.0)
@traceable function device_local_pair(x)
    local (y::Vector{Float64}, s) = (x .* 2, 3.0)
    sum(y) + s
end
# A variable that has a value on each way that goes on, and a function in an entry that
# reads the entry's own number.
@traceable function device_chooses(x, k)
    if k == 1
        s = 2.0
    else
        throw(ArgumentError("no such case"))
    end
    y = zeros(2)
    for j in 1:2
        y[j] = sum([v * s * j for v in x])
    end
    sum(y)
end
device_midpoint(f, a, b) = (b - a) * f((a + b) / 2)
@traceable function device_integrates(x)
    y = [device_midpoint(u -> u * v, 0.0, 1.0) for v in x]
    for k in 1:2
        y[k] += 1
    end
    sum(y)
end
@traceable device_asserted(x) = (y = zeros(length(x))::Vector{Float64}; y .+= x; sum(y))
@traceable device_large(v) = sum([v, v]) > 0.5
@traceable device_turns(x) = (y = [v for v in x]; abs(sum(y .* cis(0.5))))
# The loop ends also when the storage was too small to fill `c`.
@traceable function device_first_above(x, u)
    c = [v * k for k in 1:300, v in x]
    k = 1
    while c[k] < u
        k += 1
    end
    k
end
@kernel calls_more(x::Vector{Float64}) = begin
    late::Float64 = device_late(x)
    some::Float64 = device_some(x, true) + device_some(x, false)
    inside::Float64 = device_within(x)
    pair::Float64 = let p = device_pair(x)
        sum(p[1]) + p[2]
    end
    asserted::Float64 = device_asserted(x)
    found::Int = something(findfirst(device_large, x), 0)
    typed_pair::Float64 = device_typed_pair(x)
    local_pair::Float64 = device_local_pair(x)
    zeroes::Float64 = device_zeroes(x)
    spread::Float64 = device_spread(x, x)
    written::Float64 = device_written(x)
    of_entries::Float64 = device_of_entries(x, 0.5)
    unset::Float64 = device_unset(x)
    sized::Float64 = device_sized(x, Val(3)) + device_sized(x, Val(1))
    summed::Float64 = device_summed(Float64, x)
    chooses::Float64 = device_chooses(x, 1)
    integrates::Float64 = device_integrates(x)
    later::Float64 = device_later(x)
    passes_on::Float64 = device_passes_on(x)
    hides::Float64 = device_hides(x, true) + device_hides(x, false)
    without::Float64 = device_local(x, true) + device_local(x, false)
    turns::Float64 = device_turns(x)
    # Without storage for the first array, the second has no entries to read.
    large::Float64 = let y = [v * k for k in 1:300, v in x]
        abs(sum((y .+ y) .* cis(0.5)))
    end
    above::Int = device_first_above(x, 20.0)
end
@kernel calls_chosen(x::Vector{Float64}) = begin
    out::Float64 = device_chosen(x)
end
@traceable device_changes(x) = sum([v for v in x])
@kernel calls_changed(x::Vector{Float64}) = begin
    out::Float64 = device_changes(x)
end
# The one without the mark takes no array but Julia's own.
@traceable device_unmarked(x::AbstractVector) = sum([v for v in x])
device_unmarked(x::Vector{Float64}) = -sum(x)
@kernel calls_unmarked(x::Vector{Float64}) = begin
    out::Float64 = device_unmarked(x)
end
@traceable device_first(y) = -1.0
@traceable device_first(y::Vector{Float64}) = throw(DomainError(y[1]))
@traceable device_first_made(x) = device_first([v for v in x])
@kernel calls_first(x::Vector{Float64}) = begin
    out::Float64 = device_first_made(x)
end
@kernel calls_act(x::Vector{Float64}) = begin
    out::Float64 = device_spreads(device_act, x)
end
@kernel calls_each(x::Vector{Float64}) = begin
    out::Float64 = device_each(x)
end
@kernel calls_itself(n::Int) = begin
    out::Float64 = device_factorial(n)
end
# The condition and the arms of a branch in a cell, each of which may call such a function.
@traceable device_doubles(v) = sum([v, 2v])
@traceable device_deeper(v) = device_doubles(v) + sum(zeros(2))
@kernel calls_in_branches(x::Vector{Float64}) = begin
    condition = plate(x) do v
        device_doubles(v) > 0.7 ? v : -v
    end
    nested = plate(x) do v
        v > 0.15 && v < 9 ? (v > 0.25 ? device_deeper(v) : v) : (v < 0.15 ? device_doubles(v) : 0.0)
    end
    mixed = plate(x) do v
        v > 0.25 ? device_doubles(v) : sum([v, 1.0])
    end
    beside = plate(x) do v
        w = v .* x
        v < 0.15 ? device_held(w) : v < 0.25 ? 3.0 : 4.0
    end
end
@testset "arrays made in a function" begin
    x, a, b = [0.3, 0.1, 0.2, 0.4], [1, 3], [2, 4]
    for want in calls_in_branches.want_names
        alone = prepare_nonallocating(plated_method(calls_in_branches, (want,), (x,)))
        @test alone(x) == prepare(calls_in_branches; want)(x) && alone(x) == prepare(calls_in_branches; want)(x)
        @test bytes_of(alone, (x,)) == 0
    end
    for want in (calls_makers.want_names..., :in_lists)
        p = plated_method(calls_makers, (want,), (x, a, b))
        alone, expected = prepare_nonallocating(p), interpret(p, x, a, b)
        # Nothing is allocated from the second call on.
        @test alone(x, a, b) == expected
        @test bytes_of(alone, (x, a, b)) == 0 && alone(x, a, b) == expected
    end
    for want in calls_with_arrays.want_names
        p = plated_method(calls_with_arrays, (want,), (x,))
        alone, expected = prepare_nonallocating(p), interpret(p, x)
        @test alone(x) ≈ expected && alone(x) ≈ expected
        # On Julia's heap are a list of arrays, one that grows, one that a filter fills, and `Float32`.
        want in (:replaced, :grown, :narrow, :filtered) || @test (want => bytes_of(alone, (x,))) == (want => 0)
    end
    for want in calls_julias.want_names
        @test prepare_nonallocating(plated_method(calls_julias, (want,), (x,)))(x) == prepare(calls_julias; want)(x)
    end
    # Only that function is Julia's, not the whole method.
    alone = prepare_nonallocating(plated_method(calls_julias, (:aliased,), (x,)))
    @test (alone(x); string(alone)) == "SingleMethod(plated)"
    for want in calls_more.want_names
        alone = prepare_nonallocating(plated_method(calls_more, (want,), (x,)))
        @test alone(x) ≈ prepare(calls_more; want)(x) && alone(x) ≈ prepare(calls_more; want)(x)
        if want === :zeroes
            # A helper writes into an array that it is given, under a declared name. That counts as
            # a write to outside state, so the kernel takes Julia's own arrays from the start.
            @test occursin("beside a step that can keep state", string(alone))
            continue
        end
        # These make arrays of Julia's own.
        want in (:late, :some, :inside, :turns, :later, :passes_on, :hides, :without, :large) ||
            @test (want => bytes_of(alone, (x,))) == (want => 0)
    end
    # What a call takes goes back: ten cells need no more than one, but for their results.
    entries(want, n) = Dict(storage_needed(plated_method(calls_makers, (want,), (x, a, b)), x, fill(1, n), fill(4, n)))[Float64]
    @test entries(:in_cells, 10) - entries(:in_cells, 1) == 9
    @test entries(:joined, 10) - entries(:joined, 1) == 9 * 2
    # A step of the method itself calls the function.
    p = Procedure(:steps; inputs = [:x => V, :n => Int], outputs = (:y,), types = (; y = V),
        body = [Call(:y, External(:squares; inputs = (V, Int), outputs = (V,)), (:x, :n))])
    alone = prepare_nonallocating(p; externals = (; squares = device_squares))
    @test alone(x, 3) == x[1:3] .^ 2 && alone(x, 3) == x[1:3] .^ 2 && bytes_of(alone, (x, 3)) == 0
    # A method that can only take a `Vector` gets one, and the shown method says which it is.
    for (k, why) in ((calls_unmarked, "mark it `@traceable`"), (calls_chosen, "mark it `@traceable`"), (calls_act, VERSION < v"1.11" ? "`device_spreads` asks for a type" : "as `AbstractVector`"), (calls_each, "calls of itself"))
        alone = prepare_nonallocating(plated_method(k, (:out,), (x,)))
        @test alone(x) == prepare(k; want = :out)(x) && alone(x) == prepare(k; want = :out)(x)
        @test occursin(why, string(alone))
    end
    # A method that always throws does so, also beside one that does not.
    @test_throws ReactiveKernels.Procedures.ProcedureError prepare_nonallocating(plated_method(calls_first, (:out,), (x,)))(x)
    # The code is that of the method that Julia has when the method is prepared.
    now() = Base.invokelatest() do
        alone = prepare_nonallocating(plated_method(calls_changed, (:out,), (x,)))
        Base.invokelatest(alone, x)
    end
    @test now() == sum(x)
    @eval @traceable device_changes(x) = sum([2v for v in x])
    @test now() == sum(2 .* x)
    @eval device_changes(x) = sum([3v for v in x])
    @test now() == sum(3 .* x)
    # A function that calls itself is Julia's own.
    @test prepare_nonallocating(plated_method(calls_itself, (:out,), (4,)))(4) == 24
end

# Reductions of no entries that have a result in Julia, and one that has none.
@kernel of_no_entries(x::Vector{Float64}, m::Matrix{Float64}) = begin
    furthest::Int = maximum(abs, Int[])
    distance::Float64 = maximum(abs, x)
    squared::Float64 = maximum(abs2, x .- 1)
    columns::Matrix{Float64} = maximum(abs, m; dims = 1)
    every::Bool = reduce(&, x .> 0)
    some::Bool = reduce(|, x .> 0)
    # Not where there is an entry: Julia has a negative number here.
    least::Int = maximum(abs, [typemin(Int)])
end
@kernel largest_of(x::Vector{Float64}) = begin
    top::Float64 = maximum(x)
end
@testset "reductions of no entries" begin
    for inputs in ((Float64[], zeros(0, 3)), ([-3.0, 2.0], [1.0 -2.0; -3.0 0.5])), want in of_no_entries.want_names
        p = plated_method(of_no_entries, (want,), inputs)
        alone = prepare_nonallocating(p)
        @test alone(inputs...) === interpret(p, inputs...) || alone(inputs...) == interpret(p, inputs...)
        @test bytes_of(alone, inputs) == 0
    end
    @test_throws "the call of `top` failed" prepare_nonallocating(plated_method(largest_of, (:top,), ([1.0],)))(Float64[])
end

# A marked method of `Base.size` for a type of its own leaves `size` of another array a plain call.
struct HalfOf <: AbstractMatrix{Float64}
    values::Matrix{Float64}
end
@traceable Base.size(h::HalfOf) = (size(h.values, 1), size(h.values, 2) ÷ 2)
@traceable Base.getindex(h::HalfOf, i::Int, j::Int) = h.values[i, j]
@kernel by_size(q::Vector{Float64}, m::Matrix{Float64}) = begin
    r::Float64 = size(m, 1) > 1 ? 2 * sum(q) : 0.0
    s::Float64 = size(m .* 2, 2) + length(q)
end
# Of a function with such a method, one that is not marked is never passed over for Julia's.
struct Doubled <: Real
    value::Float64
end
Base.Float64(d::Doubled) = d.value
@traceable Base.count(h::HalfOf) = 0
Base.count(x::Vector{Doubled}) = -1
Base.count(x::AbstractVector{Doubled}) = -2
@traceable Base.prod(h::HalfOf) = 1.0
@eval Base prod(x::Vector{$Doubled}) = 9.0
@eval Base prod(x::AbstractVector{$Doubled}) = 8.0
@kernel by_count(q::Vector{Float64}) = begin
    n::Int = count(map(Doubled, q))
    p::Float64 = prod(map(Doubled, q))
end
@testset "a marked method of one of Julia's functions" begin
    inputs = ([1.0, 2.0], [1.0 2.0 3.0; 4.0 5.0 6.0])
    for (want, value) in ((:r, 6.0), (:s, 5.0))
        alone = prepare_nonallocating(plated_method(by_size, (want,), inputs))
        @test alone(inputs...) === value
        @test !occursin("Julia's own arrays", string(alone)) && bytes_of(alone, inputs) == 0
    end
    @test prepare_nonallocating(plated_method(by_count, (:n, :p), ([1.0, 2.0],)))([1.0, 2.0]) === (n = -1, p = 9.0)
end

end
