# A child kernel's declared arguments are checked at every call, whichever of its
# results are read and wherever the call stands (todo `1wsebma`).
module CallArgumentCheckTests

using ReactiveKernels, Test
using LinearAlgebra: dot
using MutatingFunctions: MutatingFunctions

const V = Vector{Float64}

@kernel two_results(v::V) = begin
    total = sum(v)
    kind = typeof(v)
    return (total, kind)
end
@kernel calls_two(u::V) = begin
    part = view(u, 2:3)
    (t, k) = two_results(part)
end
@kernel calls_two_typed(u::V) = begin
    part::V = view(u, 2:3)
    (t, k) = two_results(part)
end

@kernel twice(s::Float64) = begin
    return s + s
end
@kernel twice_beside(u::V, s::Float64) = begin
    return s + s
end
@kernel twice_after(s::Float64, u::V) = begin
    return s + s
end
@kernel equal_calls(k) = begin
    a = twice(k)
    b = twice(k)
    return (a, b)
end
@kernel through(s::Float64) = begin
    r = twice(s)
    return r + 1.0
end
@kernel nested_beside(k) = begin
    a = through(k)
    b = twice(k)
    return (a, b)
end
@kernel beside_nested(k) = begin
    b = twice(k)
    a = through(k)
    return (a, b)
end

@kernel cells_beside(u::V, ks) = begin
    out = plate(ks, Ref(u)) do k, u
        twice_beside(u, k)
    end
end
@kernel cells_after(u::V, ks) = begin
    out = plate(ks, Ref(u)) do k, u
        twice_after(k, u)
    end
end
@kernel cells_open(u, ks) = begin
    out = plate(ks, Ref(u)) do k, u
        twice_beside(u, k)
    end
end
@kernel cells_view(u::V, ks) = begin
    part = view(u, 1:2)
    out = plate(ks, Ref(part)) do k, part
        twice_beside(part, k)
    end
end
@kernel cells_summed(u::V, ks) = begin
    part = view(u, 1:2)
    points = plate(ks, Ref(part)) do k, part
        twice_beside(part, k)
    end
    return sum(points)
end

const u = [1.0, 2.0, 3.0, 4.0]

@testset "a kernel with two results checks its argument for any of them" begin
    for ready in (prepare, prepare_nonallocating)
        for want in (:t, :k, (:t, :k))
            @test_throws MethodError ready(calls_two; want)(u)
        end
        @test ready(calls_two_typed; want = (:t, :k))(u) == (5.0, V)
    end
end

@testset "equal and nested calls check their argument once at least" begin
    # The largest `Int` whose double is no `Int`: an unchecked call gives a negative number.
    for kernel in (equal_calls, nested_beside, beside_nested)
        @test_throws MethodError prepare(kernel)(2^62)
    end
    @test prepare(equal_calls)(1.5) == (3.0, 3.0)
    @test prepare(nested_beside)(1.5) == prepare(beside_nested)(1.5) == (4.0, 3.0)
end

@kernel left(k) = begin
    a = twice(k)
end
@kernel right(k) = begin
    b = twice(k)
end
@kernel deeper(k) = begin
    c = through(k)
end

@testset "merged kernels check the argument of a call they share" begin
    merged = merge(merge(left, right), deeper)
    for want in (:a, :b, :c, (:a, :b, :c))
        @test_throws MethodError prepare(merged; want)(2^62)
    end
    @test prepare(merged; want = (:a, :b, :c))(1.5) == (3.0, 3.0, 4.0)
end

@testset "a cell checks a call's arguments beside one that nothing reads" begin
    for kernel in (cells_beside, cells_after), ready in (prepare, prepare_nonallocating)
        # An unchecked call gives a wrong number: the sum of two `Int`s overflows.
        @test_throws MethodError ready(kernel)(u, [2^62, 1])
        @test_throws MethodError ready(kernel; bound = (; u))([2^62, 1])
        @test ready(kernel)(u, [1.5, 2.0]) == [3.0, 4.0]
        # An empty plate makes no cell call.
        @test isempty(ready(kernel)(u, Int[]))
    end
    # The declared type of `u` proves its part of the check. The rest reads bound data alone.
    for kernel in (cells_beside, cells_after)
        @test_throws MethodError prepare(kernel; bound = (; ks = [2^62, 1]))(u)
        @test prepare(kernel; bound = (; ks = [1.5, 2.0]))(u) == [3.0, 4.0]
    end
    @test_throws MethodError prepare(cells_open; bound = (; ks = [2^62, 1]))(u)
    # The argument that nothing reads is checked itself.
    for kernel in (cells_view, cells_summed)
        @test_throws MethodError prepare(kernel)(u, [1.5, 2.0])
    end
end

const made = Ref(0)
doubled(w) = (made[] += 1; 2 .* w)
@kernel cells_made(w, ks) = begin
    v::V = doubled(w)
    out = plate(ks, Ref(v)) do s, v; twice_beside(v, s); end
end
@kernel cells_made_untyped(w, ks) = begin
    v = doubled(w)
    out = plate(ks, Ref(v)) do s, v; twice_beside(v, s); end
end

@testset "nothing is computed for a check that its declared type proves" begin
    for (kernel, runs) in ((cells_made, 0), (cells_made_untyped, 1))
        k = prepare(kernel)
        made[] = 0
        @test k(u, [1.5, 2.0]) == [3.0, 4.0]
        @test made[] == runs
        # The other argument is still checked.
        @test_throws MethodError k(u, [2^62, 1])
    end
    @test_throws MethodError prepare(cells_made_untyped)(1:4, [1.5])
end

# An array whose `copy` is the array itself. A cell that takes one for a `Vector` writes into
# the caller's array.
struct NoCopy <: AbstractVector{Float64}
    x::V
end
Base.size(a::NoCopy) = size(a.x)
Base.getindex(a::NoCopy, i::Int) = a.x[i]
Base.setindex!(a::NoCopy, value, i::Int) = (a.x[i] = value)
Base.copy(a::NoCopy) = a
@kernel sum_beside_copy(u::V, a::V) = begin
    r = begin
        c = copy(a)
        c[1] = 7.0
        sum(a)
    end
end
@kernel sums_beside(u::V, xs) = begin
    out = plate(xs, Ref(u)) do a, u; sum_beside_copy(u, a); end
end
@kernel sums_beside_open(u, xs) = begin
    out = plate(xs, Ref(u)) do a, u; sum_beside_copy(u, a); end
end
refused(f) = try
    f()
    false
catch e
    e isa MethodError && e.f isa ReactiveKernels._AuthoredInputCheck
end

@testset "a cell checks an array before it writes into its copy" begin
    ways(k, w, xs) = (() -> prepare(k)(w, xs), () -> prepare(k; bound = (; u = w))(xs),
                      () -> prepare(k; bound = (; xs))(w), () -> prepare(k; bound = (; u = w, xs))())
    w = [1.0]
    for kernel in (sums_beside, sums_beside_open), way in 1:4
        @test ways(kernel, w, [[2.0], [3.0]])[way]() == [2.0, 3.0]
        @test isempty(ways(kernel, w, NoCopy[])[way]())
        xs = [NoCopy([2.0])]
        @test refused(ways(kernel, w, xs)[way])
        @test xs[1].x == [2.0]
    end
    # An empty plate makes no cell call. The enclosing kernel still checks its declared inputs.
    @test refused(() -> prepare(sums_beside)([1], NoCopy[]))
    @test isempty(prepare(sums_beside_open)([1], NoCopy[]))
end

# A law of a mean or of its logarithm, and one around it that calls it either way. Each call
# computes the other's argument, and two results of the outer law make both calls.
const means = Ref(0)
mean_of(l) = (means[] += 1; exp(l))
@kernel inner_law(y::Real, mu::Float64, phi::Float64) = begin
    log_mu::Float64 = mu >= 0 ? log(mu) : NaN
    @recipe mu::Float64 = mean_of(log_mu)
    value::Float64 = y * log_mu - phi
    @recipe value::Float64 = y * log(mu) - phi
end
const inner_by_log = extract(inner_law; have = (:y, :log_mu, :phi), want = :value)
@kernel outer_law(mu::Float64, phi::Float64) = begin
    log_mu::Float64 = mu >= 0 ? log(mu) : NaN
    @recipe mu::Float64 = mean_of(log_mu)
    logpdf(y::Real)::Float64 = begin
        lp::Float64 = inner_by_log(y, log_mu, phi)
        @recipe lp::Float64 = inner_law(y, mu, phi)
        lp + 1.0
    end
    logkernel(y::Real)::Float64 = begin
        lk::Float64 = inner_by_log(y, log_mu, phi)
        @recipe lk::Float64 = inner_law(y, mu, phi)
        lk
    end
end
@kernel by_log(q, y) = outer_law(; log_mu = q[1], phi = q[2]).logpdf(y)
@kernel kernel_by_log(q, y) = outer_law(; log_mu = q[1], phi = q[2]).logkernel(y)
@kernel by_mean(q, y) = outer_law(q[1], q[2]).logpdf(y)
@kernel cells_by_log(q, ys) = begin
    total = sum(plate(ys, Ref(q)) do y, q; outer_law(; log_mu = q[1], phi = q[2]).logpdf(y); end)
end

@testset "of two calls that compute each other's arguments, one is made" begin
    for (kernel, q, y, expected) in ((by_log, [0.5, 2.0], 3.0, 0.5), (kernel_by_log, [0.5, 2.0], 3.0, -0.5),
                                     (by_mean, [exp(0.5), 2.0], 3.0, 0.5), (cells_by_log, [0.5, 2.0], [3.0, 1.0], 0.0))
        k = prepare(kernel)
        means[] = 0
        @test k(q, y) ≈ expected
        # The mean is an argument of the call that is not made.
        @test means[] == 0
        @test_throws MethodError k(Float32.(q), y)
        @test_throws MethodError k(q, complex(y))
    end
end

# Two calls whose results are equal are two calls: each is checked where it is made, and
# only there.
plus_one(x) = x + 1
plus_two(x) = x + 2
together(x, y) = x + y
tripled(y) = 3.0 * y
@kernel sine_and_next(x, m::Int) = begin; s = sin(x); c = m + 1; return (s, c); end
@kernel sine_with(x, n::Int) = begin; s = sin(x); return s; end
@kernel sines(x, m, n) = begin; (a, c) = sine_and_next(x, m); b = sine_with(x, n); return a + b + c; end
@kernel around_sines(x, m, n) = begin; r = sines(x, m, n); return r; end
@kernel sum_of_sines(x, m, n) = begin; r = sine_with(x, m) + sine_with(x, n); return r; end
@kernel around_sum_of_sines(x, m, n) = begin; r = sum_of_sines(x, m, n); return r; end
@kernel counts(mu::Float64) = begin
    log_mu = log(mu)
    lognorm(y::Real) = begin; ln = tripled(y); return ln; end
    logpdf(y::Real) = begin; ln = tripled(y); lp = y * log_mu - mu - ln; return lp; end
end
@kernel two_norms(y, m1, m2) = begin; a = counts(m1).lognorm(y); b = counts(m2).lognorm(y); return a + b; end
@kernel around_norms(y, m1, m2) = begin; r = two_norms(y, m1, m2); return r; end
@kernel pair_of_sines(x, m, n) = begin; a = sine_with(x, m); b = sine_with(x, n); return (a, b); end
@kernel around_pair(x, m, n) = begin; (o1, o2) = pair_of_sines(x, m, n); end

@kernel same_pair(x, m) = begin; (a, b) = pair_of_sines(x, m, m); return a + b; end
@kernel around_same_pair(x, m) = begin; r = same_pair(x, m); return r; end

@testset "two calls with equal results are both checked" begin
    @test prepare(around_sines)(1.0, 2, 3) == 2sin(1.0) + 3
    @test_throws MethodError prepare(around_sines)(1.0, 2, 3.5)
    @test_throws MethodError prepare(around_sines)(1.0, 2.5, 3)
    @test prepare(around_sum_of_sines)(1.0, 2, 3) == 2sin(1.0)
    @test_throws MethodError prepare(around_sum_of_sines)(1.0, 2, 3.5)
    @test_throws MethodError prepare(around_sum_of_sines)(1.0, 2.5, 3)
    @test prepare(around_norms)(2.0, 1.5, 2.5) == 12.0
    @test_throws MethodError prepare(around_norms)(2.0im, 1.5, 2.5)
    @test_throws MethodError prepare(around_norms)(2.0, 1, 2.5)
    @test_throws MethodError prepare(around_norms)(2.0, 1.5, "a")
    # A cut asks only for the arguments of the call it makes.
    @test prepare(around_pair; want = :o1)(1.0, 2, 3.5) == sin(1.0)
    @test prepare(around_pair; want = :o1, have = (:x, :m))(1.0, 2) == sin(1.0)
    @test prepare(around_pair; want = :o2)(1.0, 3.5, 2) == sin(1.0)
    @test_throws MethodError prepare(around_pair; want = :o2)(1.0, 2, 3.5)
    @test_throws MethodError prepare(around_pair)(1.0, 2, 3.5)
    # Share the sine even across distinct checks. With the same actual
    # arguments after a splice one check suffices as well.
    @test count(r -> ReactiveKernels._kernel_operation_identity(r) === sin,
                prepare(around_pair).plan.recipes) == 1
    same = prepare(around_same_pair)
    @test length(same.plan.checks) == 1
    @test same(1.0, 2) == 2sin(1.0)
    @test_throws MethodError same(1.0, 2.0)
end

# The same sine has different checks when its arguments trade places.
@kernel with_pair(x, i::Int, j::Real) = begin; z = sin(x); return z; end
@kernel flipped(x, m, n) = begin
    p = plus_one(m)
    q = plus_one(n)
    a = with_pair(x, p, q)
    b = with_pair(x, q, p)
    return (a, b)
end
@kernel apart(x, m, n) = begin; (u, v) = flipped(x, m, n); end
@kernel coincide(x, m) = begin; (u, v) = flipped(x, m, m); end

@testset "the order of arguments follows aliases in the caller" begin
    @test prepare(apart; want = :u)(1.0, 2, 3.0) == sin(1.0)
    @test prepare(apart; want = :v)(1.0, 2.0, 3) == sin(1.0)
    @test_throws MethodError prepare(apart; want = :u)(1.0, 2.0, 3)
    @test_throws MethodError prepare(apart; want = :v)(1.0, 2, 3.0)
    @test length(prepare(coincide).plan.checks) == 1
end

# Calls whose bodies compute again what the code around them computed for another call.
@kernel given_p(x, p::Float64) = begin; q::Float64 = plus_two(x); r = q * p; s = q + p; return (r, s); end
@kernel given_q(x, q::Float64) = begin; p::Float64 = plus_one(x); r = q - p; s = q / p; return (r, s); end
@kernel crossed(x) = begin
    p = plus_one(x); q = plus_two(x)
    (a, a2) = given_p(x, p); (b, b2) = given_q(x, q)
    return a + a2 + b + b2
end
@kernel around_crossed(x) = begin; r = crossed(x); return r; end
@kernel first_given(x, k::Float64) = begin; r = together(x, x); s = plus_one(r); return (r, s); end
@kernel then_given(x, a::Float64) = begin; k::Float64 = plus_one(x); t = together(k, x); return (k, t); end
@kernel in_sequence(x) = begin
    k = plus_one(x)
    (a, s) = first_given(x, k)
    (b, t) = then_given(x, a)
    return a + s + b + t
end
@kernel around_sequence(x) = begin; r = in_sequence(x); return r; end

@testset "calls that compute each other's arguments again keep their order" begin
    for kernel in (crossed, around_crossed)
        @test prepare(kernel)(1.0) == 13.5
        @test_throws MethodError prepare(kernel)(1)
    end
    for kernel in (in_sequence, around_sequence)
        @test prepare(kernel)(1.5) == 13.5
        @test_throws MethodError prepare(kernel)(1)
    end
end

# Passing a kernel as an input scopes its endpoints under the input name.
# The copy has to keep both the call inside logpdf and the local in inc.
@kernel guarded_increment(z::Float64, k::Int) = begin; r = plus_one(z); return r; end
@kernel standard_law() = begin
    logpdf(z, k) = begin; r = guarded_increment(z, k); return r; end
    inc(x)::Any = begin; l::Float64 = plus_one(x); l; end
end
@kernel wrap_law(standard, loc) = begin
    logpdf(x, k) = begin; z = x + loc; a = standard.logpdf(z, k); return a; end
    inc(x)::Any = standard.inc(x)
end
const wrapped_law = wrap_law(standard_law)
@kernel use_wrapped(x, l, k) = begin; r = wrapped_law(l).logpdf(x, k); return r; end

@testset "a kernel passed as an input keeps checks and typed locals" begin
    @test_throws MethodError prepare(standard_law().logpdf)(3.0, 1.5)
    @test_throws MethodError prepare(use_wrapped)(1.0, 2.0, 1.5)
    @test prepare(use_wrapped)(1.0, 2.0, 1) == 4.0
    @test prepare(wrapped_law.inc)(1.0, 1) === 2.0
end

# The lifted result is already the typed local of the inner endpoint.
@kernel scoring_law() = begin
    score(x)::Float64 = plus_one(x)
end
@kernel shift_score(child, offset) = begin
    score(x) = begin; z = child.score(x); return z + offset; end
end
const shifted_score = shift_score(scoring_law)
@kernel use_score(x, offset) = begin; y = shifted_score(offset).score(x); return y; end

@kernel translated(loc::Float64) = begin
    standardized(x::Float64)::Float64 = x - loc
    inv(standardized, z::Float64)::Float64 = loc + z
    quantile(p::Float64)::Float64 = begin
        z::Float64 = plus_one(p)
        inv(standardized, z)
    end
end
@kernel translated_quantile(p, l) = begin; v = translated(l).quantile(p); return v; end

@testset "a copied endpoint keeps its conversion on the producing recipe" begin
    p = prepare(use_score)
    @test p(1, 1) === 3.0
    @test_throws InexactError p(1 + im, 1)
    @test length(p.plan.recipes) == 2  # plus_one and the shift

    # Supplying the result skips plus_one. Its type is checked, not converted.
    for (f, name) in ((shifted_score.score, Symbol("child.score")),
                      (use_score, Symbol("y.child.score")))
        g = f.graph
        lifted = [v for v in values(g.values) if v.name === name]
        @test !isempty(lifted)
        for v in lifted
            supplied = prepare(g; have = (v, f.ports[:offset]), want = ReactiveKernels.outputs(f))
            @test supplied(4.0, 1) === 5.0
            @test_throws MethodError supplied(4, 1)
        end
    end
end

@testset "an inverse retains the recovered input's check" begin
    f = translated_quantile
    p = prepare(f)
    @test p(2.0, 0.5) === 3.5
    @test any(c -> c.f isa ReactiveKernels._AuthoredInputCheck{Float64,Symbol("v.x")}, p.plan.checks)
    name = Symbol("v.quantile__inv(standardized)")
    result = only(v for v in values(f.graph.values) if v.name === name)
    supplied = prepare(f.graph; have = (result, ReactiveKernels.inputs(f)...),
                       want = ReactiveKernels.outputs(f))
    @test supplied(4.0, 2.0, 0.5) === 4.0
    @test_throws MethodError supplied(4, 2.0, 0.5)
    @test_throws MethodError supplied(4.0, 2, 0.5)
end

# A typed local converts the result of plus_one. The other call must
# receive the unconverted value unless its caller also declares the local.
@kernel takes_p(x, p::Float64) = begin; q::Float64 = plus_two(x); r = q * p; return r; end
@kernel makes_p(x, q::Float64) = begin; p::Float64 = plus_one(x); r = q - p; return r; end
@kernel typed_first(x) = begin
    q = 1.0 * x
    b = makes_p(x, q)
    p = plus_one(x)
    a = takes_p(x, p)
    return a + b
end
@kernel typed_last(x) = begin
    q = 1.0 * x
    p = plus_one(x)
    a = takes_p(x, p)
    b = makes_p(x, q)
    return a + b
end
@kernel typed_both(x) = begin
    q = 1.0 * x
    b = makes_p(x, q)
    p::Float64 = plus_one(x)
    a = takes_p(x, p)
    return a + b
end
@kernel around_first(x) = begin; r = typed_first(x); return r; end
@kernel around_last(x) = begin; r = typed_last(x); return r; end
@kernel around_both(x) = begin; r = typed_both(x); return r; end

@testset "only matching assignments share a converted value" begin
    for kernel in (typed_first, typed_last, around_first, around_last)
        @test_throws MethodError prepare(kernel)(1)
        @test prepare(kernel)(1.0) == 5.0
    end
    shared = prepare(around_both)
    @test shared(1) == 5.0
    @test count(r -> ReactiveKernels._kernel_operation_identity(r) === plus_one,
                shared.plan.recipes) == 1
end

# A consumer can narrow the type recorded for an untyped result. Asking
# for the result itself still gives the value before any conversion.
const increments = Ref(0)
incremented(x) = (increments[] += 1; x + 1)
@kernel raw_increment(x) = begin; b = incremented(x); t = twice(b); end
@kernel float_increment(x) = begin; a::Float64 = incremented(x); end
@testset "a common expression retains both assignments" begin
    for k in (merge(raw_increment, float_increment), merge(float_increment, raw_increment))
        for (want, expected) in (((:a, :b), (2.0, 2)), ((:b, :a), (2, 2.0)))
            p = prepare(k; want)
            increments[] = 0
            @test p(1) === expected
            @test increments[] == 1
        end
        @test prepare(k; want = :a, have = (:x, :b))(1, 70) === 2.0
        @test prepare(k; want = :b, have = (:x, :a))(1, 70.0) === 2
        @test_throws MethodError prepare(k; want = (:a, :t))(1)
    end
end

# Two equal calls to a function that reuses its result storage, with
# another call in between. Each sum must read the preceding result.
const scratch = zeros(2)
buffered(x) = (scratch .= x; scratch)
@kernel read_buffer(y::V) = begin; t = sum(y); end
@kernel raw_sum(x) = begin; b = buffered(x); t = read_buffer(b); return t; end
@kernel typed_sum(x) = begin; b::V = buffered(x); t = sum(b); return t; end
@kernel sum_twice(x, y) = begin
    s = typed_sum(x)
    c = buffered(y)
    t = sum(c)
    z = raw_sum(x)
    return (s, t, z)
end
@testset "a shared buffer can change between calls" begin
    for mode in (prepare, prepare_nonallocating)
        p = mode(sum_twice)
        @test p([1.0, 2.0], [5.0, 7.0]) == (3.0, 12.0, 3.0)
    end
end

# Two calls that make one value and differ only in what they are given.
const logs = Ref(0)
log_of(x) = (logs[] += 1; log(x))
@kernel normed(y::Real, mu::Float64, phi::Float64) = begin
    log_mu::Float64 = log_of(mu)
    @recipe mu::Float64 = exp(log_mu)
    norm::Float64 = tripled(y)
    value::Float64 = y * log_mu - phi - norm
end
const norm_by_log = extract(normed; have = (:y, :log_mu, :phi), want = :norm)
const norm_by_mean = extract(normed; have = (:y, :mu, :phi), want = :norm)
@kernel normed_law(mu::Float64, phi) = begin
    log_mu::Float64 = log_of(mu)
    @recipe mu::Float64 = exp(log_mu)
    mean_first(y::Real)::Float64 = begin
        n::Float64 = norm_by_mean(y, mu, phi)
        @recipe n::Float64 = norm_by_log(y, log_mu, phi)
        n
    end
    log_first(y::Real)::Float64 = begin
        n::Float64 = norm_by_log(y, log_mu, phi)
        @recipe n::Float64 = norm_by_mean(y, mu, phi)
        n
    end
end

@testset "of two calls that make one value, the one whose arguments are there is made" begin
    for kernel in (normed_law.mean_first, normed_law.log_first)
        k = prepare(kernel)
        logs[] = 0
        @test k(-1.0, 2.0, 3.0) == 9.0
        @test logs[] == 0
        @test_throws MethodError k(-1.0, 2, 3.0)
    end
end

# A plan pays for the arguments of the call it makes, and for none of a check that the call
# around it proves.
dear(x) = 10.0 * x
@kernel takes_dear(y, d::Float64) = begin; r = y + 1; return r; end
@kernel takes_none(y) = begin; r = y + 1; return r; end
@kernel cheap_or_dear(x, y) = begin
    d = dear(x)
    r = takes_dear(y, d)
    @recipe r = takes_none(y)
    return r
end
@kernel inner_of_two(z::Float64, s::Float64) = begin; v::Float64 = z + 1.0; return v; end
@kernel outer_of_two(z::Float64, log_s::Float64) = begin
    s::Float64 = exp(log_s)
    v = inner_of_two(z, s)
    return v
end
@kernel calls_outer_of_two(z, log_s) = begin; v = outer_of_two(z, log_s); return v; end

@testset "a plan counts the arguments of the checks it runs" begin
    names(k) = [string(k.graph.values[v.id].name) for r in k.recipes for v in r.outputs]
    planned(k) = plan(getfield(k, :graph); have = ReactiveKernels.inputs(k), want = ReactiveKernels.outputs(k))
    @test !("d" in names(planned(cheap_or_dear)))
    @test prepare(cheap_or_dear)("a", 2.0) == 3.0      # `dear("a")` would raise
    @test !any(endswith(".s"), names(planned(calls_outer_of_two)))
    @test prepare(calls_outer_of_two)(1.0, 0.5) == 2.0
    @test_throws MethodError prepare(calls_outer_of_two)(1, 0.5)
    @test_throws MethodError prepare(calls_outer_of_two)(1.0, 1)
end

# The check of the call around it proves a check only in a plan that makes that other call.
@kernel norm_given_mean(y::Real, mu::Float64) = begin; n = tripled(y); return n; end
@kernel norm_given_log(y::Real, log_mu::Float64) = begin; a = plus_one(y); b = tripled(a); n = b - 3.0; return n; end
@kernel law_with_norm(mu::Float64) = begin
    logpdf(y::Real) = begin; n = norm_given_mean(y, mu); lp = y * mu - n; return lp; end
end
@kernel law_and_norm(y, mu, log_mu) = begin
    lp = law_with_norm(mu).logpdf(y)
    n = norm_given_mean(y, mu)
    @recipe n = norm_given_log(y, log_mu)
    return (lp, n)
end
@kernel around_law_and_norm(y, mu, log_mu) = begin; (lp, n) = law_and_norm(y, mu, log_mu); return (lp, n); end
@kernel law_and_dear_norm(y, l) = begin
    h = dear(l)
    k = dear(h)
    mu = dear(k)
    lp = law_with_norm(mu).logpdf(y)
    n = norm_given_mean(y, mu)
    @recipe n = norm_given_log(y, y)
    return (n, lp)
end
@kernel around_law_and_dear_norm(y, l) = begin; (n, lp) = law_and_dear_norm(y, l); return (n, lp); end

@kernel norm_with_feedback(y, mu, log_mu) = begin
    n = norm_given_mean(y, mu)
    @recipe mu = n + 1.0
    @recipe n = norm_given_log(y, log_mu)
    return (n, mu)
end

@testset "a plan without the call around it takes the other call" begin
    for kernel in (law_and_norm, around_law_and_norm)
        by_log = prepare(kernel; want = :n, have = (:y, :log_mu))
        @test by_log(2.0, 0.5) == 6.0
        @test_throws MethodError by_log(2.0, 1)
        @test_throws PlanningError prepare(kernel; want = :n, have = (:y,))
        @test prepare(kernel; want = :n, have = (:y, :mu))(2.0, 0.5) == 6.0
        @test_throws MethodError prepare(kernel; want = :n, have = (:y, :mu))(2.0, 1)
        @test prepare(kernel)(2.0, 0.5, 0.1) == (-5.0, 6.0)
        @test_throws MethodError prepare(kernel)(2.0, 1, 0.1)
    end
    for kernel in (law_and_dear_norm, around_law_and_dear_norm)
        # With only n requested, the three steps that make mu would serve
        # just the check. The alternative checks y as its second argument.
        by_log = prepare(kernel; want = :n)
        @test by_log.plan.cost == 3
        @test by_log(2.0, "x") == 6.0
        @test_throws MethodError by_log(2, "x")
        @test prepare(kernel)(2.0, 0.5) == (6.0, 994.0)
    end
end

@testset "a checked call cannot supply its own argument" begin
    have = (:y, :log_mu)
    for (want, expected) in ((:n, 6.0), (:mu, 7.0), ((:mu, :n), (7.0, 6.0)))
        p = prepare(norm_with_feedback; have, want)
        @test p(2.0, 0.5) == expected
        @test_throws MethodError p(2.0, 1)
    end
    @test_throws PlanningError prepare(norm_with_feedback; have = (:y,), want = :n)
    @test prepare(norm_with_feedback; have = (:y, :mu), want = :n)(2.0, 0.5) == 6.0
end

# Nothing in the outer call reads n except the check of d.
@kernel checked_norm(y, l, log_mu) = begin
    h = dear(l)
    k = dear(h)
    mu = dear(k)
    n = norm_given_mean(y, mu)
    @recipe n = norm_given_log(y, log_mu)
    r = takes_dear(y, n)
    return r
end
@kernel checked_feedback(y, mu, log_mu) = begin
    n = norm_given_mean(y, mu)
    @recipe mu = n + 1.0
    @recipe n = norm_given_log(y, log_mu)
    r = takes_dear(y, n)
    return r
end

@testset "a check discovers another call with alternative producers" begin
    for kernel in (checked_norm, checked_feedback)
        p = prepare(kernel; have = (:y, :log_mu), want = :r)
        @test p(2.0, 0.5) == 3.0
        @test_throws MethodError p(2.0, 1)
        @test_throws PlanningError prepare(kernel; have = (:y,), want = :r)
        direct = prepare(kernel; have = (:y, :n), want = :r)
        @test direct(2.0, 6.0) == 3.0
        @test_throws MethodError direct(2.0, 6)
        @test prepare(kernel; have = :r, want = :r)(12) === 12
    end
    # Even though mu can be made, the alternative must leave no work from
    # the abandoned check in the plan. Evaluating dear("x") would throw.
    p = prepare(checked_norm; have = (:y, :l, :log_mu), want = :r)
    @test p.plan.cost == 4
    @test p(2.0, "x", 0.5) == 3.0
    err = try
        p(2.0, "x", 1)
    catch e
        e
    end
    @test err isa MethodError && err.f isa ReactiveKernels._AuthoredInputCheck{Float64,:log_mu}
end

# The compiler keeps the array of an ordinary step (`2 .* w`, `x[index]`) unevaluated where
# only cells and checks read it. The plate asks once per call whether the types are the
# declared ones, and then runs the loop without the check of each cell.
@kernel made_shared(w, ks) = begin
    v = 2 .* w
    out = plate(ks, Ref(v)) do s, v; twice_beside(v, s); end
    r = sum(out)
end
@kernel first_plus(u::V, s::Float64) = begin
    return u[1] + s
end
@kernel made_shared_read(w, ks) = begin
    v = 2 .* w
    out = plate(ks, Ref(v)) do s, v; first_plus(v, s); end
    r = sum(out)
end
@kernel made_rows(w, ks) = begin
    v = 2 .* ks
    out = plate(v, Ref(w)) do s, w; twice_beside(w, s); end
    r = sum(out)
end
@kernel made_rows_read(w, ks) = begin
    v = 2 .* ks
    out = plate(v, Ref(w)) do s, w; first_plus(w, s); end
    r = sum(out)
end
@kernel made_rows_inside(w, ks) = begin
    v = 2 .* ks
    out = plate(v, Ref(w)) do s, w
        y = s + 1.0
        twice_beside(w, y)
    end
    r = sum(out)
end
@kernel view_plus(u::SubArray, s::Float64) = begin
    return u[1] + s
end
@kernel chosen(x, index, ks) = begin
    v = x[index]
    squares = plate(v) do e; e * e; end
    out = plate(ks, Ref(v)) do s, v; first_plus(v, s); end
    r = sum(out) + sum(squares)
end
@kernel chosen_as_view(x, index, ks) = begin
    v = x[index]
    squares = plate(v) do e; e * e; end
    out = plate(ks, Ref(v)) do s, v; view_plus(v, s); end
    r = sum(out) + sum(squares)
end
# What the prepared `f` answers for `args` where its plate asks for the types: whether the
# loop without the cells' checks runs. The test itself is evaluated, as it stands in the code.
function without_cell_checks(f, args...)
    signature, body = code_expr(f).args
    asks(ex) = Meta.isexpr(ex, :if, 3) && ReactiveKernels._pr_type_guard(ex.args[1])
    at = only(findall(asks, body.args))
    # The loops of earlier plates are left out: no type depends on them.
    before = filter(ex -> !Meta.isexpr(ex, :if), body.args[1:at-1])
    question = Expr(:function, signature, Expr(:block, before..., body.args[at].args[1]))
    Base.invokelatest(Core.eval(ReactiveKernels, question), f.constants, f.callables, args...)
end
refuses(f, T) = try
    f()
    false
catch e
    e isa MethodError && e.f isa ReactiveKernels._AuthoredInputCheck && typeof(only(e.args)) === T
end
# When the body depends only on the rows it should still run once per
# binding. A live argument check survives both a whole and a split plate.
const visits = Ref(0)
counted_twice(k) = (visits[] += 1; k + k)
@kernel count_beside(u::V, k::Float64) = begin; x = counted_twice(k); end
@kernel all_cached(ks, u) = begin
    out = plate(ks, Ref(u)) do k, w; count_beside(w, k); end
    total = sum(out)
end
@kernel some_cached(ks, u, z) = begin
    out = plate(ks, Ref(u), Ref(z)) do k, w, z; count_beside(w, k) * z; end
end
@kernel weighted_twice(ks, z) = begin
    out = plate(ks, Ref(z)) do k, z; twice(k) * z; end
end
@kernel log_beside(u::V, k::Float64) = begin; x = log(k); end
@kernel checked_logs(ks, u) = begin
    out = plate(ks, Ref(u)) do k, w; log_beside(w, k); end
end

@testset "a bound cell checks its live argument and keeps its cached work" begin
    for (kernel, want, args, expected) in ((all_cached, :out, (), [2.0, 4.0]),
                                           (all_cached, :total, (), 6.0),
                                           (some_cached, :out, (2.0,), [4.0, 8.0]))
        cache = PreparationCache()
        visits[] = 0
        f = prepare!(cache, kernel; want, bound = (; ks = [1.0, 2.0]))
        @test visits[] == 2
        @test f(u, args...) == expected
        if kernel === some_cached
            # The live check and the multiplication use the same cached column.
            @test count(r -> r.op isa ReactiveKernels._BoundConstant &&
                             r.op.value == [2.0, 4.0], f.plan.recipes) == 1
            live = prepare_nonallocating(f)
            @test live(u, 3.0) == [6.0, 12.0]
            @test refuses(() -> live([1], 3.0), Vector{Int})
        end
        @test refuses(() -> f([1], args...), Vector{Int})
        @test visits[] == 2
        empty = prepare!(cache, kernel; want, bound = (; ks = Float64[]))
        @test empty([1], args...) == (want === :total ? 0.0 : Float64[])
        @test typeof(empty) === typeof(f)
        @test refuses(() -> prepare!(cache, kernel; want, bound = (; ks = [1]))(u, args...), Int)
        @test visits[] == 2
    end
    @test refuses(() -> prepare(weighted_twice; bound = (; ks = [1]))(2.0), Int)
    @test refuses(() -> prepare(cells_open; bound = (; ks = [1]))([1]), Vector{Int})
    @test refuses(() -> prepare(checked_logs; bound = (; ks = [-1.0]))([1]), Vector{Int})
    @test_throws DomainError prepare(checked_logs; bound = (; ks = [-1.0]))(u)
end

@kernel grouped_logs(groups, u, z) = begin
    out = plate(groups, Ref(u), Ref(z)) do g, w, z
        rows = plate(g, Ref(w), Ref(z)) do k, w, z
            log_beside(w, k) * z
        end
        sum(rows)
    end
end
@testset "a cached inner result keeps its check in the inner domain" begin
    cache = PreparationCache()
    for groups in ([[1.0], [2.0, 3.0]], [Float64[], Float64[]],
                   Vector{Float64}[], [Float64[], [3.0]])
        p = prepare!(cache, grouped_logs; bound = (; groups))
        @test p(u, 2.0) ≈ [sum(2log(k) for k in g; init = 0.0) for g in groups]
        if all(isempty, groups)
            @test p([1], 2.0) == zeros(length(groups))
        else
            @test refuses(() -> p([1], 2.0), Vector{Int})
        end
    end
    bad = prepare(grouped_logs; bound = (; groups = [[-1.0]]))
    @test refuses(() -> bad([1], 2.0), Vector{Int})
    @test_throws DomainError bad(u, 2.0)
end

told(f) = try f(); "" catch e; sprint(showerror, e) end
const W, W32, KS, KS32 = [1.5, 2.5], Float32[1.5, 2.5], [0.5, 1.5, 2.5], Float32[0.5, 1.5]
@testset "one question per call for an array that a step makes: $name" for (name, kernel, value, w, ks, T) in (
        ("an argument only the check reads", made_shared, 9.0, W32, KS, Vector{Float32}),
        ("an argument the cell reads", made_shared_read, 13.5, W32, KS, Vector{Float32}),
        ("the rows", made_rows, 18.0, W, KS32, Float32), ("the rows, and an argument the cell reads", made_rows_read, 13.5, W, KS32, Float32),
        ("a value of the rows", made_rows_inside, 24.0, W32, KS, Vector{Float32}))
    f = prepare(kernel; want = :r)
    @test f(W, KS) == value
    @test without_cell_checks(f, W, KS)
    # Another type is refused by the first cell, and by none if there is no row.
    @test !without_cell_checks(f, w, ks)
    @test refuses(() -> f(w, ks), T)
    @test f(w, empty(ks)) == 0.0
    @test without_cell_checks(f, W, Float64[])
end
@kernel square_beside(w::V, x::Float64) = begin; return x * x + 1.0; end
@kernel nested_columns(w, m) = begin
    totals = plate(eachcol(m), Ref(w)) do col, v
        cells = plate(col, Ref(v)) do x, a; square_beside(a, x); end
        sum(cells)
    end
    total = sum(totals)
end

# The type guard surrounds the fast inner loop and the checked fallback.
function nested_checks(f)
    branches = Tuple{Int,Int}[]
    function checks(ex)
        ex isa ReactiveKernels._PlateProgram && return checks(ex.ast)
        ex isa Expr || return 0
        if Meta.isexpr(ex, :if, 3) && ReactiveKernels._pr_type_guard(ex.args[1])
            fast, slow = checks(ex.args[2]), checks(ex.args[3])
            push!(branches, (fast, slow))
            return fast + slow
        end
        Meta.isexpr(ex, :call) && ex.args[1] === GlobalRef(ReactiveKernels, :_input_check) && return 1
        sum(checks, ex.args; init = 0)
    end
    total = checks(code_expr(f))
    (total, branches)
end

@testset "a nested plate has an unchecked inner loop for known argument types" begin
    f = prepare_nonallocating(nested_columns; want = :total)
    @test nested_checks(f) == (1, [(0, 1)])
    @test f([2.0], ones(3, 2)) == 12.0
    @test_throws MethodError f([2], ones(3, 2))
    @test_throws MethodError f([2.0], ones(Int, 3, 2))
    @test f([2], zeros(Int, 0, 2)) == 0.0
    @test f([2], zeros(Int, 2, 0)) == 0.0
end

# Where the type of an argument that only the check reads follows from the declared inputs,
# the check is decided at preparation and nothing computes that argument.
const doublings = Ref(0)
doubled(w) = (doublings[] += 1; 2 .* w)
doubled32(w) = (doublings[] += 1; Float32.(2 .* w))
@kernel made_by_author(w::V, ks) = begin
    v = doubled(w)
    out = plate(ks, Ref(v)) do s, v; twice_beside(v, s); end
    r = sum(out)
end
@kernel made_open(w, ks) = begin
    v = doubled(w)
    out = plate(ks, Ref(v)) do s, v; twice_beside(v, s); end
    r = sum(out)
end
@kernel made_of_32_bits(w::V, ks) = begin
    v = doubled32(w)
    out = plate(ks, Ref(v)) do s, v; twice_beside(v, s); end
    r = sum(out)
end
calls_of(f, args...) = (doublings[] = 0; value = f(args...); (value, doublings[]))
@testset "an argument whose type is known at preparation is not computed for its check" begin
    f = prepare(made_by_author; want = :r)
    @test calls_of(f, W, KS) == (9.0, 0)
    # The check still asks for the type of the rows,
    @test refuses(() -> f(W, KS32), Float32)
    @test f(W, Float32[]) == 0.0
    # and an argument of an unknown or another type is computed, once per call.
    @test calls_of(prepare(made_open; want = :r), W, KS) == (9.0, 1)
    @test refuses(() -> prepare(made_open; want = :r)(W32, KS), Vector{Float32})
    @test refuses(() -> prepare(made_of_32_bits; want = :r)(W, KS), Vector{Float32})
end
# A chosen part `x[index]` can stand for a view, but its type is the copy's.
@testset "one question per call for a part that is chosen" begin
    copied, viewed = prepare(chosen; want = :r), prepare(chosen_as_view; want = :r)
    @test occursin("_cell_array_gathered", string(code_expr(copied)))
    x, index = [1.0, 2.0, 3.0], [1, 3]
    @test copied(x, index, KS) == 17.5
    @test without_cell_checks(copied, x, index, KS)
    @test !without_cell_checks(viewed, x, index, KS)
    @test refuses(() -> viewed(x, index, KS), V)
    @test occursin("Write `view(x, index)` for a view.", told(() -> viewed(x, index, KS)))
    # An element that is a view itself is one, and no copy.
    columns = collect(eachcol([1.0 2.0; 3.0 4.0]))
    @test viewed(columns, 2, KS) == 30.5
    @test refuses(() -> copied(columns, 2, KS), eltype(columns))
    @test !occursin("view(x, index)", told(() -> copied(columns, 2, KS)))
    @test !without_cell_checks(copied, columns, 2, KS)
end

# A program is used again for data bound later (`prepare!` with one cache, and `prepare`
# with the kernel's own). Data of another type are refused as by a program of their own,
# in every order, whatever was bound before.
turned(w, s) = s > 0 ? w : reverse(w)
@kernel read_beside(u::V, s::Float64) = begin
    return u[1] * s + 1.0
end
@kernel again_open(w, s::Float64, ks) = begin
    v = turned(w, s)
    out = plate(ks, Ref(v)) do t, v; twice_beside(v, t); end
    r = sum(out) + sum(v)
end
@kernel again_only(w, s::Float64, ks::V) = begin
    v = turned(w, s)
    out = plate(ks, Ref(v)) do t, v; twice_beside(v, t); end
    r = sum(out) + s
end
@kernel again_given(w, s::Float64, ks::V) = begin
    out = plate(ks, Ref(w)) do t, w; twice_beside(w, t); end
    r = sum(out) + s
end
@kernel again_read(w, s::Float64, ks::V) = begin
    v = turned(w, s)
    out = plate(ks, Ref(v)) do t, v; read_beside(v, t); end
    r = sum(out) + s
end
@kernel again_rows(w, s::Float64, ks::V) = begin
    v = turned(w, s)
    out = plate(v, Ref(ks)) do t, ks; read_beside(ks, t); end
    r = sum(out) + s
end
@kernel again_nested(w, s::Float64, ks::V) = begin
    v = turned(w, s)
    out = plate(ks, Ref(v), Ref(ks)) do t, v, ks
        u = reverse(v)
        q = plate(ks, Ref(u)) do e, u; twice_beside(u, e); end
        sum(q) + t
    end
    r = sum(out) + s
end
@kernel again_in_an_arm(w, s::Float64, ks::V) = begin
    v = turned(w, s)
    r = if s > 0
        out = plate(ks, Ref(v)) do t, v; read_beside(v, t); end
        sum(out) + s
    else
        s
    end
end
@kernel again_one(w, s::Float64, ks) = begin
    v = turned(w, s)
    a = twice_beside(v, s)
    r = a + sum(v) + sum(ks)
end
@kernel two_beside(u::V, s::Float64) = begin
    a = s + s
    b = s + 1.0
end
@kernel again_two(w, s::Float64, ks) = begin
    v = turned(w, s)
    (a, b) = two_beside(v, s)
    r = a + b + sum(v) + sum(ks)
end
@kernel again_flag(flag, s::Float64, ks::V) = begin
    w = flag ? [1.0, 2.0] : Float32[1, 2]
    v = turned(w, s)
    out = plate(ks, Ref(v)) do t, v; twice_beside(v, t); end
    r = sum(out) + s
end
# How a second preparation reaches the program of the first.
again(f, args...) = Base.invokelatest(f, args...)
const LIVE = (2.0, [1.0, 2.0])
const WAYS = (
    ("ordinary", (cache, k, bound) -> prepare!(cache, k; want = :r, bound)),
    ("non-allocating", (cache, k, bound) -> prepare_nonallocating(prepare!(cache, k; want = :r, bound), LIVE...)),
    ("without exemplars", (cache, k, bound) -> prepare_nonallocating(prepare!(cache, k; want = :r, bound))))
@testset "data of another type are checked in a kept program: $name, $way" for (name, kernel, first, other, value, T) in (
        ("an array that only the check reads", again_only, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 8.0, Vector{Float32}),
        ("and that is read outside the plate", again_open, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 9.0, Vector{Float32}),
        ("the bound array itself", again_given, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 8.0, Vector{Float32}),
        ("an array the cell reads", again_read, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 7.0, Vector{Float32}),
        ("the rows", again_rows, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 7.0, Float32),
        ("a plate in a plate", again_nested, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 17.0, Vector{Float32}),
        ("a plate in an arm", again_in_an_arm, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 7.0, Vector{Float32}),
        ("a call with one result", again_one, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 10.0, Vector{Float32}),
        ("a call with two results", again_two, (; w = [1.0, 2.0]), (; w = Float32[1, 2]), 13.0, Vector{Float32}),
        ("an array made from a bound flag", again_flag, (; flag = true), (; flag = false), 8.0, Vector{Float32})),
        (way, ready) in WAYS
    for order in ((first, other, first, other), (other, first, other, first))
        cache = PreparationCache()
        for bound in order
            f = ready(cache, kernel, bound)
            if bound === first
                @test again(f, LIVE...) == value
            else
                @test refuses(() -> again(f, LIVE...), T)
            end
        end
    end
end

# Preparation decides more than checks from the types of the bound data. The arm that a
# cell takes for the type of an array is picked for the data at hand.
@kernel arm_of_shared(w, s::Float64, ks::V) = begin
    out = plate(ks, Ref(w)) do t, w; eltype(w) <: Integer ? t * s : t - s; end
    r = sum(out)
end
@kernel arm_of_rows(w, s::Float64, ks::V) = begin
    out = plate(w, Ref(s)) do x, s; x isa Integer ? s + x : s - x; end
    r = sum(out) + sum(ks)
end
@kernel arm_in_a_plate(w, s::Float64, ks::V) = begin
    out = plate(ks, Ref(w), Ref(ks), Ref(s)) do t, w, ks, s
        q = plate(ks, Ref(w), Ref(s)) do e, w, s; eltype(w) <: Integer ? e * s : e - s; end
        sum(q) + t
    end
    r = sum(out)
end
@kernel arm_alone(w, s::Float64, ks::V) = begin
    r = (eltype(w) <: Integer ? s + sum(w) : s - sum(w)) + sum(ks)
end
@testset "an arm is picked for the type of the data bound last: $name, $way" for (name, kernel, floats, ints) in (
        ("a shared array", arm_of_shared, -1.0, 6.0), ("the rows", arm_of_rows, 4.0, 10.0),
        ("a plate in a plate", arm_in_a_plate, 1.0, 15.0), ("outside a plate", arm_alone, 2.0, 8.0)),
        (way, ready) in (WAYS..., ("the kernel's own cache", (_, k, bound) ->
            prepare(k; want = :r, bound, exemplars = LIVE)))
    F, I = (; w = [1.0, 2.0]), (; w = [1, 2])
    for order in ((F, I, F, I), (I, F, I, F))
        cache = PreparationCache()
        @test [again(ready(cache, kernel, bound), LIVE...) for bound in order] ==
            [bound === F ? floats : ints for bound in order]
    end
end

# So does whether a declared output converts its cells, and how a weighted sum adds.
@kernel converted_rows(w, s::Int, ks::Vector{Int}) = begin
    out::Vector{Int} = plate(w, Ref(s)) do x, s; x + s; end
    r = sum(out) + sum(ks)
end
@kernel converted_cells(w, s::Float32, ks::Vector{Int}) = begin
    out::Vector{Float32} = plate(ks, Ref(w), Ref(s)) do t, w, s; w[1] * s + t; end
    r = sum(out)
end
@kernel weighted_cells(w, s::Float64, ks::V) = begin
    out = plate(ks, Ref(s)) do t, s; t * s; end
    r = dot(w, out)
end
answer(f) = try again(f) catch e; typeof(e) end
programs(ks) = length(unique(objectid(getfield(k, :ast)) for k in ks))
@testset "another type of the bound data is prepared for itself: $name, $way" for (name, kernel, live, data, right) in (
        ("a declared output of whole numbers", converted_rows, (1, [1, 2]), ([1], [1.5]), (5, InexactError)),
        ("a declared output of short numbers", converted_cells, (1f0, [1, 2, 3]), (Float32[0.1], [0.1]), (sum(Float32[1.1, 2.1, 3.1]), sum(Float32[1.1, 2.1, 3.1]))),
        ("a weighted sum", weighted_cells, (2.0, [1.0, 2.0, 3.0]), ([1.0, 2.0, 3.0], [1.0 + 1im, 2im, 3.0]), (28.0, 20.0 - 10.0im))),
        way in ("ordinary", "non-allocating")
    for order in ((1, 2, 1, 2), (2, 1, 2, 1))
        cache = PreparationCache()
        for i in order
            f = prepare!(cache, kernel; want = :r, bound = (; w = data[i]))
            way == "ordinary" || (f = again(prepare_nonallocating, f, live...))
            @test answer(() -> f(live...)) === right[i]
        end
    end
end

# A selecting caller prepares the non-allocating program and never the ordinary one.
@kernel check_selected(w, s::Float64, ks::V) = begin
    v = turned(w, s)
    out = plate(ks, Ref(v)) do t, v; twice_beside(v, t); end
    r = sum(out) + s
end
@kernel arm_selected(w, s::Float64, ks::V) = begin
    out = plate(ks, Ref(w)) do t, w; eltype(w) <: Integer ? t * s : t - s; end
    r = sum(out)
end
@testset "a non-allocating program alone is kept per type as well: $name" for (name, kernel, bounds, right) in (
        ("a check", check_selected, ([1.0, 2.0], Float32[1, 2]), (8.0, MethodError)),
        ("an arm", arm_selected, ([1.0, 2.0], [1, 2]), (-1.0, 6.0)))
    select = ReactiveKernels._NonallocatingSelection(Returns(true))
    for i in (1, 2, 1, 2)
        f = prepare(kernel; have = (:w, :s, :ks), want = :r, bound = (; w = bounds[i]), exemplars = LIVE,
                    _nonallocating = select)
        @test f isa ReactiveKernels.NonAllocatingKernel
        @test answer(() -> f(LIVE...)) === right[i]
    end
    entry = only(values(ReactiveKernels._graph_preparations(kernel.graph).bound))
    @test length(entry.selected) == 2 && isempty(entry.templates)
end

# A `Vector{Any}` has one type for any entries. A check asks the entries at the call. An
# arm that preparation picks for each entry is part of the plan, which has its own program.
@testset "entries of another type in a container of type Any: $way" for (way, ready) in WAYS
    anys(xs...) = (; w = Any[xs...])
    cache = PreparationCache()
    arms = [ready(cache, arm_of_rows, bound) for bound in (anys(1.0, 2.0), anys(1, 2), anys(1.0, 2.0))]
    @test [again(f, LIVE...) for f in arms] == [4.0, 10.0, 4.0]
    @test arms[3].ast === arms[1].ast !== arms[2].ast
    cache = PreparationCache()
    checked = [ready(cache, again_rows, bound) for bound in (anys(1.0, 2.0), anys(1f0, 2f0), anys(1.0, 2.0))]
    @test again(checked[1], LIVE...) == again(checked[3], LIVE...) == 7.0
    @test refuses(() -> again(checked[2], LIVE...), Float32)
end

# A procedure and its device form call a kernel that was prepared when the callee was
# made, in the kernel's own cache if the bound inputs stand last.
@kernel converted_last(s::Int, ks::Vector{Int}, w) = begin
    out::Vector{Int} = plate(w, Ref(s)) do x, s; x + s; end
    r = sum(out) + sum(ks)
end
@testset "a procedure calls a kernel with bound data of another type" begin
    callees = [ReactiveKernels.KernelCallee(converted_last; want = :r, bound = (; w))
               for w in ([1], [1.5], [2])]
    @test all(c -> c.spec === converted_last, callees)
    @test [answer(() -> c.prepared(1, [1, 2])) for c in callees] == [5, InexactError, 6]
    @test programs([callees[1].prepared, callees[3].prepared]) == 1
end

# Two types keep two programs, and neither is prepared twice. The length of a vector
# alone does not count, that of a tuple does.
@kernel declared_sum(w::AbstractVector, s::Float64, ks::V) = begin
    r = s + sum(w) + sum(ks)
end
@kernel over_a_tuple(w, s::Float64, ks::V) = begin
    out = plate(ks, Ref(w)) do t, w; t * w[1]; end
    r = sum(out) + s
end
@testset "a program is kept per type of the bound data: $name" for (name, kernel, bounds, n) in (
        ("a vector's length", declared_sum, ([1.0], [1.0, 2.0], [1.0, 2.0, 3.0]), 1),
        ("a vector's length, in a plate", again_only, ([1.0], [1.0, 2.0]), 1),
        ("two types by turns", arm_of_shared, ([1.0], [1], [1.0, 2.0], [1, 2], [3.0], [3]), 2),
        ("three types", declared_sum, ([1.0], Float32[1, 2], 1:3, [2.0], Float32[2], 1:2), 3),
        ("a tuple's length", over_a_tuple, ((1.0,), (1.0, 2.0), (3.0,)), 2),
        ("many lengths of a tuple", over_a_tuple, Tuple(ntuple(float, n) for _ in 1:2 for n in 1:12), 12))
    cache = PreparationCache()
    ready = [prepare!(cache, kernel; want = :r, bound = (; w)) for w in bounds]
    @test programs(ready) == n
    @test length(only(values(cache.bound)).templates) == n
    @test programs([again(prepare_nonallocating, f, LIVE...) for f in ready]) == n
end

end
