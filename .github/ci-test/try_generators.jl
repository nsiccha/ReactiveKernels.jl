# A copy without Enzyme and without the memory of a call.
# Generators, comprehensions, `map`, and functions written in place. The value is held against the same
# expression in plain Julia, the slopes against differences, then Enzyme's.
module Generators
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using MutatingFunctions
import LinearAlgebra
isdefined(@__MODULE__, :difference) || include("differences.jl")
no_enzyme(xs...; ks...) = nothing
const V, M = Vector{Float64}, Matrix{Float64}
const X = [0.5 1.0 -0.3; 0.2 0.1 2.0]
twice(x) = 2x + 1
half(x, y) = x * y^2
puts(w, x) = (w[1] = x; x)
# In a function that the kernel calls: with the mark the author's code is read, without it the compiler's.
@traceable marked(z, k) = sum(x^2 * k for x in z) + sum([x * k for x in z])
@traceable marked_map(z) = sum(map(x -> x^2 * z[1], z))
unmarked(z) = sum(x^2 for x in z)
@traceable puts_marked(w, x) = (w[1] = x; x)
macro sets_w(x); esc(:(w = $x)); end

# Methods of the author's for Julia's functions. Each names a type or a function of this file, so that it changes
# nothing for others. More of them, which Julia goes through on its way, are in `own_ways.jl`.
struct Mine <: Real; v::Float64; end
const OWN = Mine[Mine(1.0), Mine(-2.0), Mine(4.0)]
Base.count(f, ::Vector{Mine}) = 40
Base.any(f::Function, ::Vector{Mine}) = false
Base.all(f::Function, ::Vector{Mine}) = true
Base.sum(::Vector{Mine}) = 70.0
Base.map(f, ::Vector{Mine}) = [100.0, 1.0]
own_half(x) = x / 2
Base.map(::typeof(own_half), v::Vector{Float64}) = 10 .* v
half_reduced(x) = x / 2
half_folded(x) = x / 2
half_lazy(x) = x / 2
Base.mapreduce(::typeof(half_reduced), ::typeof(Base.add_sum), ::Base.Generator) = 77.0
Base.mapreduce(::typeof(half_reduced), ::typeof(max), ::Base.Generator) = 77.0
Base.mapfoldl(::typeof(half_folded), ::typeof(Base.mul_prod), ::Base.Generator) = 77.0
Base.Iterators.map(::typeof(half_lazy), v::V) = (3x for x in v)
Base.enumerate(m::Matrix{Mine}) = enumerate(reverse(vec(m)))
Base.zip(m::Matrix{Mine}, v::V) = zip(reverse(vec(m)), v)
const OWN_M = reshape(Mine.([1.0, 2.0, 3.0, 4.0]), 2, 2)
by_its_type(s) = s
by_its_type(::Int) = 7.0
pick(t::Tuple) = t[1]
pick(t::NamedTuple) = t[2]
pick(t::AbstractVector) = t[2]

four(a, b, c, d) = a * b^2 - c * d
first_of(x, rest...) = x[1] * length(rest)
const SIZES, NONE, GAPS = (3, 2), Float64[], Union{Missing,Float64}[1.0, missing, -3.0]

plain(call) = eval(:((q, X) -> $call))
kernel_of(call) = eval(:(@kernel $(gensym(:made))(q::V, X::M) = begin; lp::Float64 = $call; end))
theirs(kernel, args...) = Base.invokelatest(no_enzyme(kernel, nothing; active = :q, want = :lp), args...)
# While it compiles the gradient of one of these, also of the plain function, Enzyme ends the whole process: an assertion
# of its own in `invertPointerM` fails (0.13.228 of `dogfood` and 0.13.233). No `try` helps there, so it is not asked.
const ENDS_THE_PROCESS = (:(sum(x * y^2 for x in q for y in q if x > y)), :(sum(x * y for x in q for y in q if (y = -y; y < 0))))
bare(x) = x
bare(x::Expr) = Expr(x.head, (bare(a) for a in x.args if !(a isa LineNumberNode))...)
is_asked(call) = !any(c -> bare(c) == bare(call), ENDS_THE_PROCESS)
function check(call, points)
    f, kernel = plain(call), kernel_of(call)
    g = prepare(gradient_kernel(kernel; active = :q, want = :lp))
    for q in points
        value = try Base.invokelatest(f, q, X) catch e; e end
        # Julia has no sum, product or largest entry of nothing where it does not know what that is.
        value isa Exception && (@test_throws Exception Base.invokelatest(g, q, X); continue)
        ours, slopes = Base.invokelatest(g, q, X)
        @test ours ≈ value rtol = 8eps()
        right = Base.invokelatest(difference, f, (q, X), 1)
        enzyme = is_asked(call) ? no_enzyme(theirs, kernel, q, X) : nothing
        enzyme === nothing ? (@test close_to(slopes, right; tolerance = 1e-7)) :
            like_enzyme((slopes,), (last(enzyme),), (right,); tolerance = 1e-10, known = 1e-7)
        is_asked(call) || @test_broken false
    end
end

# Of three entries, of one and of none.
const OF_ANY_LENGTH = [
    # One term after the other.
    :(sum(x^2 for x in q)), :(sum(x for x in q)), :(prod(x^2 for x in q)), :(maximum(x^2 for x in q)), :(minimum(sin(x) for x in q)),
    :(sum(twice(x) for x in q)), :(sum(q[i]^2 for i in eachindex(q))), :(sum(x > 0 ? x^2 : 3x for x in q)), :(sum(abs2, sin(x) for x in q)),
    :(sum(x -> x^3, (sin(x) for x in q))), :(sum(i * x^2 for (i, x) in enumerate(q))), :(sum(x * y for (x, y) in zip(q, 2q))),
    :(sum(Iterators.map(abs2, q))), :(sum(Iterators.map((x, y) -> x * y, q, 2q))),
    # With a condition, over two at once, and one in another.
    :(sum(x^2 for x in q if x > 0)), :(prod(x + 2 for x in q if x > 0)), :(sum(x for x in q if x > 0)), :(prod(x for x in q if x > 0)),
    :(sum(sin(x) for x in q if x > 9) + sum(q)), :(sum(x for x in q if x > 9) + sum(q)),
    :(sum(x * y^2 for x in q, y in q)), :(sum(x * y^2 for x in q for y in q)), :(sum(x * y^2 for x in q for y in q if x > y)),
    # From a value given.
    :(sum(x^2 for x in q; init = 1.5)), :(sum(x -> x^2, q; init = q[end])), :(prod(x -> x^2, q; init = 2.0)), :(sum(x^2 for x in q; init = 0)),
    # Of nothing Julia knows the sum and the product where only `abs2`, `abs` or `identity` stands beside it.
    :(sum(abs2, x for x in q if x > 9) + sum(q)), :(sum(abs, x for x in q if x > 9) + sum(q)), :(sum(identity, x for x in q if x > 9) + sum(q)), :(prod(abs2, x for x in q if x > 9) + sum(q)),
    :(sum(sin, x for x in q if x > 9) + sum(q)), :(sum(abs2(x) for x in q if x > 9) + sum(q)), :(sum(abs2, x for x in q)), :(sum(sin, x for x in q)), :(prod(exp, x for x in q)), :(sum(twice, x for x in q)), :(maximum(abs, x for x in q)), :(maximum(x for x in q)), :(prod(abs, x for x in q if x > 0)),
    :(sum(Base.abs2, x for x in q if x > 9) + sum(q)), :(sum(identity, Iterators.map(abs2, q))), :(sum(abs2, Iterators.map(identity, q))), :(sum(abs2, Iterators.map(abs, q))), :(prod(abs2, Iterators.map(identity, q))),
    :(sum(abs2, Iterators.map(sin, q))), :(sum(identity, (abs2(x) for x in q))), :(sum(Iterators.map(sin, q))),
    # The start of another type goes on into steps that only compute.
    :(let s = sum(x for x in q if x > 9; init = 0); s * sum(q) + exp(s) + s / 2 + sum(q .+ s); end), :(let p = prod(x for x in q if x > 9; init = 1); log(p) + p * sum(q) + abs2(p); end),
    :(prod(x -> x^2, q; init = 1)), :(sum(x^2 for x in q; init = 0.0f0)), :(sum(x^2 for x in q if x > 9; init = 0) + sum(q)),
    # Small whole numbers add up to an `Int`.
    :(sum(x for x in Int8[100, 100]) * sum(q)), :(prod(x for x in Int8[100, 2]) * sum(q)), :(sum(x for x in Int8[100, 100]; init = 0) * sum(q)),
    # What the `if` sets stays in it.
    :(sum(x^3 for x in q if (x = -x; x < 0); init = 0.0)), :(sum(x for x in q if (x += 1; x > 0); init = 1.0)), :(count(x > 0 for x in q if (x = -x; x < 0)) * sum(q)),
    # An `if` behind the answer is not asked: the logarithm of a negative number throws.
    :(any(x > 0 for x in q if log(x) > -1) ? sum(q) : 2sum(q)), :(all(x > 3 for x in q if log(x) > -1) ? sum(q) : 2sum(q)), :(any(x -> x > 0, x for x in q if log(x) > -1) ? sum(q) : 2sum(q)),
    # What only looks at the entries.
    :(any(x > 1 for x in q) * sum(q)), :(any(x -> x > 1, q) * sum(q)), :(all(x > -1 for x in q) * sum(q)), :(count(x > 0 for x in q) * sum(q)),
    :(count(x -> x > 0, q) * sum(q)),
    # Arrays.
    :(sum([x^2 for x in q])), :(sum([sin(x) * q[end] for x in q])), :(sum([i * x for (i, x) in enumerate(q)] .* q)), :(sum([x * y^2 for x in q, y in q])),
    :(sum([x^2 * j for x in q, j in 1:2])), :(sum(Float64[x^2 for x in q])), :(sum(Float64[i for i in eachindex(q)] .* q)),
    :(sum(map(abs2, q))), :(sum(map(*, q, q))), :(sum(map(half, q, 2q))), :(sum(map(x -> x^2 * sum(q), q))), :(sum(map(x -> x > 0 ? x^2 : 3x, q))),
    :(sum(map(q) do x; y = x^2; y * x; end)), :(sum(broadcast(x -> x * 3, q))),
    # `map` gives a `Vector{Bool}`, where the dots give a `BitVector`.
    :(map(iszero, q) isa BitVector ? 3sum(q) : sum(q)), :(map(x -> x > 0, q) isa BitVector ? 3sum(q) : sum(q)),
    # Functions written in place.
    :(sum(x -> x^2, q)), :(maximum(x -> x^2, q)), :(minimum(x -> x * 2, q)), :(sum(((i, x),) -> i * x^2, enumerate(q))),
    :(sum((x -> x * k)(y) for (k, y) in enumerate(q))), :(sum(p -> p[1] * p[2], zip(q, 2q))),
    # A function beside a generator does not see the generator's variables, nor does the type in front of it.
    :(let x = 3.0; sum(y -> y * x, x^2 for x in q); end), :(let x = 3.0; prod(y -> y * x, x^2 for x in q); end), :(let x = 3.0; maximum(y -> y * x, x^2 for x in q); end),
    :(let x = 3.0; minimum(y -> y * x, x^2 for x in q); end), :(let x = 1.0; count(y -> y > x, x^2 for x in q) * sum(q); end), :(let x = 1.0; any(y -> y > x, x^2 for x in q) * sum(q); end),
    :(let x = 0.4; all(y -> y > x, x^2 for x in q) * sum(q); end), :(let x = 3.0; sum(y -> y * x, x^2 for x in q; init = 1.0); end), :(let x = 3.0; sum(y -> y * x, x^2 for x in q if x > 0); end),
    :(let f = 3.0; sum(y -> y * f, f^2 for f in q); end), :(let x = 3.0; sum(y -> y * x, x * z for x in q for z in q); end), :(sum(Float64[Float64^2 for Float64 in q])),
    # Names that the gradient could take for its own are the author's.
    :(let k = 3; sum(((i, x),) -> i * x * k, enumerate(q)); end), :(let k = 3, entry = 2.0; sum(x -> x * k * entry, q); end),
    :(let k = 3, entry = 2.0; sum(map((a, b) -> a * b * k * entry, q, q)); end), :(let k = 3, over = 2, made = 4; sum([x * k * over * made for x in q]); end),
    :(let total = 2, passed = 3; sum(x * total for x in q if x > passed - 3; init = 0.0) + total; end),
]
@testset "of any length: $call" for call in OF_ANY_LENGTH
    check(call, ([0.5, -0.8, 1.5], [0.7], Float64[]))
end

const OF_THREE = [
    # What the `if` of a later `for` sets anew is its own, and `T[…]` converts what may be an `Int`.
    :(sum(x * y for x in q for y in q if (t = x + y; t > 0.5))), :(sum(x * y for x in q for y in q if (y = -y; y < 0))),
    :(let s = sum(x for x in q if x > 9; init = 0), t = Float64[s for x in q]; t[1] isa Int ? 3sum(q) : sum(q); end),
    :(sum([q[i] * i for i in 1:3])), :(sum([q[i] * q[j] for i in 1:3, j in 1:2])), :(sum(abs2, X * [q[i]^2 for i in 1:3])),
    :(sum(q[i]^2 for i in 1:3 if q[i] > 0)), :(sum(map(1:3) do i; q[i] * i; end)), :(sum(ntuple(i -> q[i]^2, 3))), :(sum(map(x -> x^2, (q[1], q[2])))),
    # The entry `[i, j]` stands where Julia puts it.
    :(sum([X[i, j] * q[j] for i in 1:2, j in 1:3] .* X)), :(sum([q[j] * i for j in 1:3, i in 1:2] * X)),
    :(sum(q[j] * i for i in 1:3 for j in 1:i)), :(sum(map((x, y) -> x * y, q, 1:2))),
    # One inside another, in a loop and in an arm.
    :(sum(sum(X[i, j] * q[j] for j in 1:3)^2 for i in 1:2)), :(sum([sum(X[i, j] * q[j] for j in 1:3) for i in 1:2])),
    :(begin; s = 0.0; for i in 1:2; s += sum(x^i for x in q) * i; end; s; end), :(q[1] > 0 ? sum(x^2 for x in q) : q[2]), :(q[1] < 0 ? sum(x^2 for x in q) : q[2]),
    # Whole numbers, and columns and rows.
    :(sum(i for i in 1:3) * q[1]), :(sum(x > 0 for x in q) * q[1]), :(sum(sum(c) * q[1] for c in eachcol(X))), :(sum(sum(r) for r in eachrow(X .* q[1]))),
    # Over a matrix, column by column, and in its shape.
    :(sum(x * q[2] for x in X)), :(sum([x * q[2] for x in X] .* X)), :(sum(map(x -> x * q[2], X) .* X)), :(sum(map((x, y) -> x * y * q[1], X, X))),
    :(sum(map((x, y) -> x * y * q[1], X, X) .* X)), :(sum([x * y * q[1] for (x, y) in zip(X, X)] .* X)), :(sum([k * x * q[1] for (k, x) in enumerate(X)] .* X)),
    :(sum([x * y * z for ((x, y), z) in zip(zip(X, X .* q[1]), X)] .* X)), :(sum([k * x * y for (k, (x, y)) in enumerate(zip(X, X .* q[1]))] .* X)),
    :(let Y = X[1:1, :]; sum(map((x, y) -> x * y * q[1], Y, Y) .* Y); end),
    # Two sizes are no matrix, but have a sum and a largest entry.
    :(sum(x * y * q[1] for (x, y) in zip(X, X[:, 1:2]))), :(maximum(x * y * q[1] for (x, y) in zip(X, X[:, 1:2]))), :(minimum(x * y * q[1] for (x, y) in zip(X, X[:, 1:2]))),
    :(any(x > y for x in q for y in q) * q[1]), :(all(x * y > 0 for x in q for y in 1:length(q)) * q[1] + q[2]),
    # Beside a vector the entries are in a row.
    :(sum(x.v for x in OWN) * q[1]), :(sum([x.v for x in OWN]) * q[1]), :(sum(map(own_half, [2.0, 4.0])) * q[1]), :(sum(map(x -> own_half(x), q))),
    :(sum(map((x, y) -> x * y * q[1], X, 1:6) .* (1:6))), :(sum([x * y for (x, y) in zip(X, q)] .* q)), :(sum([x * z for ((x, y), z) in zip(zip(X, q), X)] .* q)),
    :(sum(x -> x^2, X .* q[1])), :(maximum(x -> x^2, X .* q[1])),
    # In a function of the author's, and an array that is read twice.
    :(marked(q, q[1])), :(marked_map(q)), :(let w = [exp(x) for x in q]; sum(X[1, i] * log(w[i] / sum(w)) for i in 1:3); end),
]
@testset "of three entries: $call" for call in OF_THREE
    check(call, ([0.5, -0.8, 1.5], [1.1, 0.3, -0.4]))
end

# Lists of arrays that are written out.
const LISTS = [
    :(sum(reduce(vcat, [q, 2q]) .* (1:6))), :(sum(abs2, reduce(hcat, [q, 2q]))), :(sum(abs2, stack([q, q .* q[1]]))), :(sum(stack([q, q]) * [1.0, q[2]])), :(sum(X * reduce(vcat, [q[1:2], q[2:2]]))),
    :(sum(reduce(vcat, [q]))), :(sum(abs2, reduce(hcat, [X .* q[1], X]))), :(sum(abs2, reduce(vcat, [X .* q[1], X]))),
    :(sum(sum([q, 2q, q .^ 2]) .* q)), :(sum(sum([X .* q[1], X]) .* X)), :(sum(sum, [q, 2q])), :(sum(x -> sum(abs2, x), [q, 2q])), :(sum(sum(abs2, x) for x in [q, 2q])), :(sum(sum(x -> x .* q, [q, 2q]))),
    :(sum(map(sum, [q, q .^ 2]) .* [1.0, q[1]])), :(sum(sum.([q, 2q]) .* [1.0, q[1]])), :(maximum(maximum.([q, 2q]))), :(sum([x[1] * k for x in [q, 2q]][2] for k in 1:2)), :(sum(x[1] for x in [q, [1.0, 2.0]])),
    :([q, 2q][2][1]), :([q, 2q][end][1]), :(first([q, 2q])[2] * last([q, 2q])[1]), :(length([q, 2q]) * q[1]), :(let l = [q, 2q]; sum(l[1] .* l[2]) + sum(reduce(vcat, l)); end),
    :(sum(reduce(vcat, map(x -> x .* q[1], [q, 2q])))), :(sum(abs2, reduce(hcat, [x .* q[1] for x in [q, 2q]]))), :(let l = [q, 2q]; q[1] > 0 ? sum(l[1]) : sum(l[2]); end),
    :(let l = [q, 2q], s = 0.0; for i in 1:3; s += l[2][i] * i; end; s; end),
    # What is written into an array shows in the list, and the other way round.
    :(begin; v = zeros(3); l = [v, q .+ 0]; v[1] = q[2]; sum(l[1]) * 2; end), :(begin; v = 2 .* q; l = [v, v]; for i in 1:3; v[i] = i * q[i]; end; sum(l[2]); end),
    # Splats, whose arguments are computed in the order they stand in.
    :(let t = (q[1], q[2]); hypot(t...); end), :(let t = (q[1], q[2]); four(1.5, t..., q[3]); end), :(let t = (q[1], q[2]), u = (q[3], 2.0); four(t..., u...); end), :(max((q[1], q[2], 0.1)...)), :(sum(vcat([q, 2q]...) .* (1:6))),
    :(sum(zeros(size(X)...) .+ q[1])), :(sum(zeros(SIZES...) .+ q[1])), :(sum(hypot.((q, 2q)...))), :(four((; a = q[1], b = q[2])..., 1.0, q[3])), :(four((q[1] => q[2])..., 1.0, q[3])),
    :(sum((q[1], (q[2], q[3])...))), :(sum([q[1], (q[2], q[3])...])), :(sum(sum, [q, (2q, 3q)...])), :(((x, y) -> x * y)((q[1], q[2])...)), :(first_of(q, (q[1], q[2])...)),
    :(begin; w = 2 .* q; r = four(w[1], ((w[1] = 9.0; w[1]), 1.0)..., 1.0); r + w[1]; end), :(begin; w = 2 .* q; four((w[1] = 9.0; w[1]), (w[1], 1.0)..., 1.0); end),
    # `skipmissing`, `Iterators.take` and `Iterators.drop` where they are run over.
    :(sum(Iterators.take(q, 2))), :(sum(Iterators.take(q, 9))), :(sum(abs2, Iterators.take(q, 2))), :(sum(x -> x^2, Iterators.take(q, 2))), :(sum([x^2 for x in Iterators.take(q, 2)])), :(sum(map(abs2, Iterators.take(q, 2)))),
    :(maximum(Iterators.take(q, 2))), :(sum(Iterators.drop(q, 1))), :(sum(Iterators.take(Iterators.drop(q, 1), 1))), :(sum(collect(Iterators.take(q, 2)) .* [1.0, 2.0])), :(sum(x * y for (x, y) in zip(Iterators.drop(q, 1), q))),
    :(sum([x * y for x in Iterators.take(q, 2), y in q] * q)), :(sum(Iterators.take(q, length(q) - 1))), :(sum(skipmissing(q))), :(sum(x^2 for x in skipmissing(q))), :(maximum(abs, skipmissing(q))), :(sum([x * q[1] for x in skipmissing(X)] .* (1:6))),
    :(let s = 0.0; for x in Iterators.take(q, 2); s += x^2; end; s; end), :(let s = 0.0; for (k, x) in enumerate(Iterators.drop(q, 1)); s += k * x^2; end; s; end), :(sum(collect(x^2 for x in q) .* q)),
    # Of data, also with gaps, they are calls of data.
    :(sum(skipmissing(GAPS)) * q[1]), :(sum(abs2, skipmissing(GAPS)) * q[1]), :(maximum(skipmissing(GAPS)) * q[1]), :(sum(collect(skipmissing(GAPS))) * q[1]), :(sum(map(abs, skipmissing(GAPS))) * q[1]), :(count(>(0), skipmissing(GAPS)) * q[1]),
    :(sum(Iterators.take(X, 4)) * q[1]), :(sum(Iterators.take((1.0, 2.0, 3.0), 2)) * q[1]),
    # Of nothing.
    :(sum(Iterators.take(q, 0)) + q[1]), :(sum(Iterators.drop(q, 9)) + q[1]), :(sum(skipmissing(NONE)) + q[1]), :(maximum(abs, skipmissing(NONE)) + q[1]), :(maximum(abs, Iterators.take(q, 0)) + q[1]), :(sum(sin, Iterators.take(q, 0)) + q[1]),
    :(sum(Iterators.take(q, -1)) + q[1]), :(sum(Iterators.take(q, typemax(UInt)))), :(sum(Iterators.drop(q, typemax(UInt)))), :(sum(Iterators.take(Int8[100, 100, 1], 2)) * q[1]),
]
@testset "of a list, a splat or a lazy iterator: $call" for call in LISTS
    check(call, ([0.5, -0.8, 1.5], [1.1, 0.3, -0.4]))
end
@testset "refused, of lists, splats and lazy iterators" begin
    refused(call, words) = @test_throws words gradient_kernel(kernel_of(call); active = :q, want = :lp)
    for call in (:(begin; l = [2 .* q, q]; l[1] = 3 .* q; sum(l[1]); end), :(begin; v = 2 .* q; l = [v, q]; v .= 0.5 .* q; sum(l[1]) * 2; end), :(begin; v = 2 .* q; l = [v, q]; l[1] .= 3 .* q; sum(v); end),
            :(begin; v = 2 .* q; push!([v], q); sum(v); end), :(begin; v = 2 .* q; sum((x[1] = 3.0; sum(x)) for x in [v, q .+ 0]) + v[1]; end), :(let l = [q, 2q]; for i in 1:2; l = [q, l[1]]; end; sum(l[2]); end),
            :(let l = q[1] > 0 ? [q, 2q] : [q, 3q]; sum(l[2]); end), :(let l = [q, 2q], s = 0.0; for k in 1:2; s += sum(l[k]); end; s; end), :(sum(reverse([q, 2q])[1])), :([q, 2q] == [q, 2q] ? q[1] : q[2]))
        refused(call, GradientError)
    end
    refused(:([q, 2q][3][1]), "part 3 of a tuple of 2")
    refused(:(hypot(q...)), "a splat of what has no number of parts known from its type")
    refused(:(sum((q...,))), "a splat of what has no number of parts known from its type")
    refused(:(begin; y = q[1]; t = (q[2], q[3]); r = four((y = 2.0; y), t..., 1.0); r + y; end), "or in a call with a splat; set it in a line before")
    # As values these are no arrays. Julia throws for the first two.
    for call in (:(length(skipmissing(q)) * q[1]), :(Iterators.take(q, 2)[1]), :(sum(skipmissing(q) .* 2)), :(sum(Iterators.take(q, 2.0))), :(let it = Iterators.take(q, 2); sum(it); end))
        refused(call, GradientError)
    end
    # A vector of 9 entries in Julia, not a matrix.
    refused(:(sum([x * y for x in skipmissing(q), y in q])), "a comprehension over a `skipmissing` and something else")
end

@testset "matrices of two sizes in a step: $call" for call in (:(sum(map((x, y) -> x * y * q[1], X, X[:, 1:2]))), :(sum([x * y * q[1] for (x, y) in zip(X, X[:, 1:2])])))
    @test_throws DimensionMismatch Base.invokelatest(plain(call), [0.5, -0.8, 1.5], X)
    @test_throws DimensionMismatch Base.invokelatest(prepare(gradient_kernel(kernel_of(call); active = :q, want = :lp)), [0.5, -0.8, 1.5], X)
end

@testset "without allocations: $call" for call in (:(sum(x^2 for x in q)), :(sum(x^2 for x in q if x > 0)), :(sum([x^2 for x in q])), :(sum(x -> x^2 * q[1], q)),
        :(sum(map((x, y) -> x * y, q, q))))
    g = Base.invokelatest(prepare_nonallocating, gradient_kernel(kernel_of(call); active = :q, want = :lp), [0.5, -0.8, 1.5], X)
    for q in ([0.5, -0.8, 1.5], [1.1, 0.3, -0.4])
        value, slopes = Base.invokelatest(g, q, X)
        @test value ≈ Base.invokelatest(plain(call), q, X) rtol = 8eps()
        @test slopes ≈ Base.invokelatest(difference, plain(call), (q, X), 1) rtol = 1e-7
    end
    @test Base.invokelatest(allocated, g, ([0.5, -0.8, 1.5], X)) == 0
end

# In the cell of a plate, where no loop is taken.
@kernel in_a_plate(q::V, X::M) = begin
    cells = plate(q) do x
        sum(x * j for j in 1:3)
    end
    lp::Float64 = sum(cells)
end
@testset "refused" begin
    @test_throws "a loop in the cell of a plate" gradient_kernel(in_a_plate; active = :q, want = :lp)
    refused(call, words) = @test_throws words gradient_kernel(kernel_of(call); active = :q, want = :lp)
    refused(:(unmarked(q)), "no derivative is known for `unmarked`")
    refused(:(sum(Real[x for x in q])), "an array of the type `Real`, which is not that of its entries")
    refused(:(sum([x for x in q if x > 0])), "whose length its passes decide")
    refused(:(sum([x * y for x in q for y in q])), "whose length its passes decide")
    refused(:(begin; y = 0.0; z = sum(begin; y = x; y^2; end for x in q); z + y; end), "a generator that sets `y`, a name from outside of it")
    refused(:(begin; y = 0.0; z = sum(x -> (y = x; y^2), q); z + y; end), "that sets `y`, a name from outside of it")
    refused(:(q[1] < 0 ? q[2] : sum([x^2 for x in q])), "a write into an array inside a branch")
    refused(:(sum([[x, 1.0] for x in q][1])), "a comprehension that gives a Vector{Float64} for each entry")
    refused(:(maximum(x for x in q if x > 0)), "whose length its passes decide")
    refused(:(broadcast(x -> x > 0, q) isa BitVector ? 3sum(q) : sum(q)), "gives a `BitVector` here")
    # Julia gives a matrix with three axes, and a vector.
    refused(:(sum([x * y * z for (x, y) in zip(X, X), z in q])), "a comprehension over a matrix and something else")
    refused(:(sum([x * y * z for (x, y) in zip(X, 1:6), z in q])), "a comprehension over a matrix and something else")
    # Asked with the types that Julia sees, of the generator and of a matrix that is not yet in a row.
    for call in (:(sum(half_reduced, x^2 for x in q)), :(maximum(half_reduced, x^2 for x in q)), :(prod(half_folded, x^2 for x in q)), :(sum(Iterators.map(half_lazy, q))))
        refused(call, "runs a method of yours here, which the gradient does not take")
    end
    refused(:(sum(i * x.v * q[1] for (i, x) in enumerate(OWN_M))), "a method of yours for `enumerate`")
    refused(:(sum([i * x.v * q[1] for (i, x) in enumerate(OWN_M)])), "a method of yours for `enumerate`")
    refused(:(sum(x.v * y for (x, y) in zip(OWN_M, q))), "a method of yours for `zip`")
    # The `if` of a later `for` keeps what it sets, for the body and for later passes. The body gets a copy.
    for call in (:(sum(x * y for x in q for y in q if (x = -x; true); init = 0.0)), :(sum(x * y * z for x in q for y in q for z in q if (y = -y; true))))
        refused(call, "the `if` of a generator that sets")
    end
    # Of nothing the sum is an `Int8` in Julia, and wraps around in what is done with it.
    for call in (:((sum(Int8(1) for x in q if x > 9; init = Int8(100)) + Int8(100)) * sum(q)), :((prod(Int8(1) for x in q if x > 9; init = Int8(100)) + Int8(100)) * sum(q)), :(sum(x for x in Int8[100, 100]; init = Int8(0)) * sum(q)),
            :(sum(x -> x, Int8[100, 100]; init = Int8(0)) * sum(q)), :(sum(x for x in UInt8[200, 100]; init = 0x00) * sum(q)), :(sum(x^2 for x in q; init = Int8(1))), :(sum(x > 0 for x in q; init = true) * sum(q)), :(sum(x^2 for x in q; init = 0.5f0)),
            :((sum(x -> Int8(1), q[1:0]; init = Int8(100)) + Int8(100)) * sum(q)), :(sum(x -> x * q[1], q[1:0]; init = 0x05)), :(sum(k -> k, 1:0; init = 0x05) * q[1]))
        refused(call, "after the first term. Without a term it stays a ")
    end
    # Julia has the type of an array, a sum, a product or a maximum from what a pass gives, here an `Int`.
    for made in (:([s for x in q]), :(map(x -> s, q)), :(sum(s for x in q)), :(prod(s for x in q)), :(maximum(x -> s, q)))
        refused(:(let s = sum(x for x in q if x > 9; init = 0), t = $made; eltype(t) === Int ? 3sum(q) : sum(q); end), "a step that goes by the type of `sum`")
    end
    # Of nothing the sum is still the `Int` or the `Float32` that it starts from.
    for call in (:(let s = sum(x for x in q if x > 9; init = 0); s isa Int ? 3sum(q) : sum(q); end), :(let p = prod(x for x in q if x > 9; init = 1); p isa Int ? 3sum(q) : p * sum(q); end),
            :(let s = sum(x -> x^2, q; init = 0); by_its_type(s) * sum(q); end), :(let s = sum(x for x in q if x > 9; init = 0.0f0); s isa Float32 ? 3sum(q) : sum(q); end))
        refused(call, "a step that goes by the type of `")
    end
    # Julia computes the second iterator only until the answer is known: here it throws.
    refused(:(any(x > 0 for x in X for y in 1:Int(sqrt(x) > 0)) ? q[1] : q[2]), "Julia computes that only until the answer is known")
    # A named tuple keeps its names, and a pair becomes a vector.
    for call in (:(pick(map(x -> x, (x = q[1], y = q[2])))), :(pick(map(x -> x, q[1] => q[2]))), :(sum(map(+, (x = q[1], y = q[2]), (y = q[1], x = q[2])))))
        refused(call, "`map` over a named tuple or a pair")
    end
    refused(:(length(ntuple(i -> q[i], -1)) * q[1]), GradientError)
    # Where Julia runs a method of the author's, also below the function that is called.
    for call in (:(count(x -> x.v > 0, OWN) * q[1]), :(any(x -> x.v > 0, OWN) ? q[1] : q[2]), :(all(x -> x.v > 0, OWN) ? q[1] : q[2]), :(sum(map(x -> x.v, OWN)) * q[1]), :(sum(map(own_half, q))))
        refused(call, "runs a method of yours here, which the gradient does not take")
    end
    # Julia adds up the entries here, and does not run the method above for `sum(OWN)`.
    refused(:(sum(x for x in OWN) * q[1]), "`sum` of a generator that gives a ")
    # A name that is set in the head or in `init`, which Julia sets for what stands behind, too.
    for call in (:(sum(x for x in (y = 2q))), :(sum(x^2 for x in (y = 2q))), :(sum([x^2 for x in (y = 2q)])), :(sum(x * z for x in q for z in (y = 2q))),
            :(sum(x * z for (x, z) in zip(q, (y = 2q; y)))), :(sum(x -> x^2, (y = 2q; y))),
            :(sum(map(x -> x^2, (y = 2q; y)))), :(sum([x * z for x in q, z in (y = 2q)])), :(maximum(x -> x^2, (y = 2q; y))), :(sum(Iterators.map(abs2, (y = 2q; y)))))
        refused(:(begin; y = q; t = $call; t + y[1]; end), "`y` is set where a generator, `map` or a function written in place takes its values from")
    end
    refused(:(begin; w = q; t = sum(x for x in (@sets_w(2q); w)); t + w[1]; end), "`w` is set where a generator")
    refused(:(begin; y = q; t = sum(x^2 for x in q; init = (y = 2q; 1.0)); t + y[1]; end), "where an operand by position or by keyword sets or writes into what the other kind reads")
    # A write into an array from outside, by the generator itself or by what it calls.
    for call in (:(sum(puts(w, x) for x in q)), :(sum(x -> puts(w, x), q)), :(sum(map(x -> puts(w, x), q))), :(sum([puts(w, x) for x in q])))
        refused(:(begin; w = 2q; t = $call; t + w[1]; end), "`puts` writes into an array it is given")
    end
    for call in (:(sum((w[1] = x; x) for x in q)), :(sum(x -> (w[1] = x; x), q)), :(sum([(w[1] = x; x) for x in q])), :(sum(map(x -> (w[1] = x; x), q))),
            :(sum((w[1] += x; x) for x in q)), :(count((@inbounds w[1] = x; x > 0) for x in q)), :(sum(((k, x),) -> (w[k] *= x; w[k]), enumerate(q))),
            :(sum(ntuple(i -> (w[1] += q[i]; w[1] * i), 3))), :(sum(map(x -> (w[1] = x; x), (q[1], q[2])))), :((x -> (w[1] = x; x))(q[2])),
            :(maximum(x -> (w[1] += x; w[1]), q)), :(sum((w[1:2] .= x; x) for x in q)))
        refused(:(begin; w = 2q; t = $call; t + w[1]; end), "that writes into `w`, an array from outside of it")
    end
    # Without the author's name in the write, and by names that only a macro or a dot sets.
    for call in (:(sum((v = w; v[1] = x; x) for x in q)), :(sum((v = view(w, 1:2); v[1] = x; x) for x in q)), :(sum(x -> (v = w; v[1] = x; x), q)),
            :(sum([(v = w; v[1] = x; x) for x in q])), :((x -> (v = w; v[1] = x; x))(q[2])), :(sum(puts_marked(w, x) for x in q)),
            :(sum((w .= x; x) for x in q)), :(sum((@sets_w([x]); x) for x in q)), :(sum(x for x in q if (w[1] = x; x > 0))))
        @test_throws GradientError gradient_kernel(kernel_of(:(begin; w = 2q; t = $call; t + w[1]; end)); active = :q, want = :lp)
    end
    refused(:(sum(Float64(reinterpret(Int64, x)) for x in q)), "reads the bits of a number")
end

# A dot over one array, or over the columns or rows of a matrix, that takes what is in a `Ref` whole.
part(x, y) = x * sum(y)
dotted_own(x, y) = x * sum(y)
Base.broadcasted(::typeof(dotted_own), x::V, ::Base.RefValue{V}) = 10 .* x
styled_own(x, y) = x * sum(y)
Base.broadcasted(::Base.Broadcast.DefaultArrayStyle{1}, ::typeof(styled_own), x::V, ::Base.RefValue{V}) = 10 .* x
@testset "a dot as a comprehension: $call" for call in (:(sum((x -> x^2 * 2).(q))), :(sum((x -> x * sum(q)).(q) .* q)), :(sum(((x, y) -> x * y).(q, 2.0))),
        :(sum(part.(q, Ref(q)))), :(sum(part.(q, Ref(2q)) .* q)), :(sum(part.(X[1, :], Ref(q)))), :(sum(getindex.(Ref(q .* 2), eachindex(q)))))
    check(call, ([0.7, -1.2, 2.1], [0.4], V()))
end
@testset "a dot over columns or rows: $call" for call in (:(sum(sum.(eachrow(X .* q[1])))), :(sum(sum.(eachcol(X .* q[1])) .* q)), :(sum(part.(q[1:2], Ref(q)) .* sum.(eachrow(X .* q[1])))),
        :(sum(sum.(eachrow(X .* q')) .* q[1:2])), :(sum(LinearAlgebra.dot.(eachrow(X), Ref(q)))), :(sum(LinearAlgebra.dot.(Ref(q), eachrow(X .* q[2])) .^ 2)),
        :(sum((c -> c[1] * q[2]).(eachcol(X .* q')))), :(sum(broadcast(sum, eachcol(X .* q')))), :(sum(maximum, eachcol(X .* q'))), :(maximum(sum, eachrow(X .* q[1]))),
        :(minimum(c -> c[1] * c[2], eachcol(X .* q'))), :(let m = X .* q[1], c = eachcol(m); sum(sum.(c) .* q); end), :(sum(sum.(eachcol(X[:, 1:0] .* q[1]))) + q[2]))
    check(call, ([0.7, -1.2, 2.1], [2.0, 0.3, -0.4]))
end
# The sizes of `X .* q'` were checked twice where a block stores into an array.
@testset "a sum over columns is written once" begin
    call = :(begin; w = zeros(2); w[1] = q[1]; w[2] = sum(c -> sum(c), eachcol(X .* q')); w[1] * w[2]; end)
    source = string([r.source for r in gradient_kernel(kernel_of(call); active = :q, want = :lp).graph.recipes])
    @test count("with_columns_of(", source) == 1
    @test count("for ", source) == 2
    check(call, ([0.7, -1.2, 2.1], [2.0, 0.3, -0.4]))
end
# Julia writes into `v` entry by entry, so each entry reads those before it: with `q = [2, 4]` the first gives 140, and 60 where all
# are computed from the old `v`.
@testset "a dot that reads what is written: $line" for line in (:(v .= part.(v, Ref(v))), :(v .+= part.(q, Ref(v))), :(v .= (x -> x * sum(v)).(q)), :(v .= 2 .* part.(v, Ref(v)) .+ 1))
    @test_throws "each reads those before it" gradient_kernel(kernel_of(:(begin; v = copy(q); $line; sum(v .* (1:length(q))); end)); active = :q, want = :lp)
end
@testset "rows of what is written" begin
    @test_throws "each reads those before it" gradient_kernel(kernel_of(:(begin; M = copy(X .* q'); M .= M .+ sum.(eachrow(M)); sum(M .* q'); end)); active = :q, want = :lp)
end
@testset "a dot computed before it is written: $line" for line in (:(v .= [part(x, v) for x in v]), :(v = part.(v, Ref(v))), :(v .= part.(v, Ref(.-v))), :(v .= part.(v, Ref(q))), :(v .= part.(v, Ref(2 .* v))),
        :(v .= (v -> v * 2.0).(q)), :(v .= sum.(eachcol(X .* v'))))
    check(:(begin; v = copy(q); $line; sum(v .* (1:length(q))); end), ([0.7, -1.2, 2.1], [2.0, 0.3, -0.4]))
end
@testset "a dot with a `Ref`, refused or throwing as Julia does" begin
    # Julia does not go entry by entry there.
    for call in (:(sum(dotted_own.(q, Ref(q)))), :(sum(styled_own.(q, Ref(q)))))
        @test Base.invokelatest(plain(call), [2.0, 4.0], X) == 60.0
        @test_throws "a method for `broadcasted` that is not Julia's" gradient_kernel(kernel_of(call); active = :q, want = :lp)
    end
    @test_throws "one at a time" gradient_kernel(kernel_of(:(sum(eachcol(X .* q[1]))[1])); active = :q, want = :lp)
    g = Base.invokelatest(prepare, gradient_kernel(kernel_of(:(sum(sum, eachcol(X[:, 1:0] .* q[1])))); active = :q, want = :lp))
    @test_throws Exception Base.invokelatest(plain(:(sum(sum, eachcol(X[:, 1:0] .* q[1])))), [1.0], X)
    @test_throws ArgumentError Base.invokelatest(g, [1.0], X)
end
end
