# A function that stands in the call: `sum(t -> t^2 * q[1], q)`, `map(1:3) do i ... end`, `ntuple(i -> q[i]^2, 3)`.
# Each line stands against the same text run by Julia, its slopes against differences, then against Enzyme's.
module InPlaceCalls
using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

"What the lines can name. The methods of an author stand in modules of their own below."
module Named
using ReactiveKernels
const V = Vector{Float64}
const WEIGHTS = [0.5, -1.5, 2.0]
no_constant = sum
once(t) = 1.0 * t
end
plain_in(m, line) = (f = Core.eval(m, :((q, x) -> $(deepcopy(line)))); (args...) -> Base.invokelatest(f, args...))
kernel_in(m, line) = Core.eval(m, :(@kernel $(gensym(:in_place))(q::Vector{Float64}, x::Vector{Float64}) = begin; lp::Float64 = $line; end))
gradient_in(m, line) = Base.invokelatest(gradient_kernel, kernel_in(m, line); active = :q, want = :lp)
allocated(f, args...) = kept_bytes(f, args...)

# The five calls that this began with.
const FIVE = [:(sum(map(t -> t^2 * q[1], q))), :(sum(map(1:3) do i; q[i] * i; end)), :(sum(ntuple(i -> q[i]^2, 3))),
    :(sum(t -> t^2 * q[1], q)), :(maximum(t -> t^2, q))]
const OTHERS = [
    # The name of the argument hides that of the code around it.
    :(sum(q -> q^2, q) * q[1]), :(sum(q -> q^2 * x[1], q)), :(sum(x -> x * q[2], x)),
    # A number from around it that moves, in a branch: its slope is that of each entry together.
    :(begin; s = q[2]; sum(t -> t > 0.2 ? t * s : t - s^2, x); end), :(begin; s = q[2]; sum(t -> t > s ? t * s : t^2, q); end),
    :(begin; s = q[1] * q[2]; r = q[3]; sum(t -> t * s + r, x) * r; end), :(begin; p = (q[1], x[2]); sum(t -> t * p[1] + p[2], q); end),
    # Julia takes the value that a name has when the call runs.
    :(begin; c = 2.0 * q[1]; a = sum(t -> t * c, x); c = 3.0; a * c; end), :(begin; c = q[1]; c = c * q[2]; sum(t -> t * c, x); end),
    # Names of its own.
    :(sum(t -> (u = t^2; u * x[1]), q)), :(sum(t -> (t = 2.0 * t; t * q[1]), q)), :(sum(t -> let u = t * q[2]; u^2; end, q)),
    :(sum((t::Float64) -> t * q[1], q)), :(sum(i::Int -> q[i] * x[i], 1:3)), :(sum(_ -> q[1], x)),
    # A side that throws for the entries that do not take it.
    :(sum(t -> t > 0 ? log(t) * q[1] : t, x)), :(sum(t -> t > 0 ? log(t) : t, q)),
    :(sum(i -> q[i] * WEIGHTS[i], eachindex(q))), :(sum(i -> q[4 - i] * q[i], 1:3)), :(sum(i -> q[i] * x[i], 2:3)), :(sum(t -> t * q[1], view(q, 2:3))),
    :(minimum(t -> t * q[1], q)), :(maximum(i -> q[i] * x[i], 1:3)), :(minimum(t -> -abs(t), q)),
    :(sum(map(t -> t, q) .* x)), :(sum(map(t -> t * q[2], x) .* q)), :(sum(abs2, map(t -> t * q[2], q))), :(sum(map(t -> exp(t) / x[1], q))),
    :(begin; v = map(t -> t * q[3], q); sum(v) * v[2]; end), :(sum(q) do t; t * q[1]; end),
    :(sum(ntuple(i -> q[i] * x[i], Val(3)))), :(sum(ntuple(3) do i; q[i]^i; end)), :(sum(ntuple(i -> i == 2 ? q[i] * x[1] : q[1], 3))), :(sum(t -> sum(ntuple(i -> t^i, 3)), q)),
    :(sum(t -> t * q[1], q) + sum(t -> t * q[2], q) * sum(t -> t^2, q)), :(x[1] > 0 ? sum(t -> t^2, q) : q[1]),
]
const POINTS = (([0.5, -0.8, 1.5], [0.3, 0.7, -0.2]), ([-2.0, 0.25, 0.5], [0.4, -0.1, 1.1]), ([0.5, -0.8, 1.5], [0.3, 0.7, -0.2]))

@testset "with a function written in place: $line" for line in [FIVE; OTHERS]
    f, kernel = plain_in(Named, line), kernel_in(Named, line)
    g = Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)
    fresh, reusing = prepare(g), prepare_nonallocating(g, first(POINTS)...)
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    for args in POINTS
        before = deepcopy(args)
        value, slopes = Base.invokelatest(fresh, args...)
        @test value ≈ f(args...) rtol = 4eps()
        true_ones = difference(f, args, 1)
        @test close_to(slopes, true_ones; tolerance = 1e-8)
        @test same_with_reused(Base.invokelatest(reusing, args...), (value, slopes))
        @test Base.invokelatest(allocated, reusing, args...) == 0
        @test args == before
        theirs = Base.invokelatest(ask_enzyme, enzyme, args...)
        theirs === nothing || (@test first(theirs) ≈ value rtol = 4eps(); like_enzyme((slopes,), (last(theirs),), (true_ones,); known = 1e-8))
    end
end

@testset "a kept program with arrays of other lengths: $line" for line in (:(sum(t -> t^2 * q[1], q)), :(sum(map(t -> t * x[1], q))),
        :(maximum(t -> t^2, q)), :(sum(t -> t > 0.2 ? t * x[1] : t, q)))
    f, g = plain_in(Named, line), gradient_in(Named, line)
    reusing, x = prepare_nonallocating(g, [0.5, -0.8, 1.5], [0.3]), [0.3]
    for n in (3, 40, 2, 1, 3)
        q = [sin(k) + 0.01k for k in 1:n]
        value, slopes = Base.invokelatest(reusing, q, x)
        @test value ≈ f(q, x) rtol = 8eps()
        @test close_to(slopes, difference(f, (q, x), 1); tolerance = 1e-7)
    end
end

# One after the other, each 1 is lost beside `2^53` and the sum is 0. Julia adds in pairs of blocks, where the ones come together first.
@testset "the order in which Julia adds: $line" for line in (:(sum(t -> t * x[1], q)), :(sum(map(t -> t * x[1], q))), :(sum(t -> 1.0 * t, q)),
        :(sum(t -> t < -1e9 ? log(-t) * 0.0 + t : t, q)), :(begin; v = map(t -> t * x[1], q); sum(v); end))
    q, x = zeros(4096), [1.0]
    q[1], q[2049:3072], q[4000] = 2.0^53, ones(1024), -2.0^53
    f, g = plain_in(Named, line), gradient_in(Named, line)
    @test f(q, x) === 1024.0 && foldl(+, q) === 0.0
    for run in (prepare(g), prepare_nonallocating(g, q, x))
        value, slopes = Base.invokelatest(run, q, x)
        @test value === 1024.0
        @test slopes == ones(4096)
    end
end
# A kept program runs a dotted step and its sum in one loop of the core, which adds blocks of 1,024 one after the other
# (`joined_loops.jl`). A single 1 is lost there, for a function in place as for one with a name.
@testset "a function in place adds as one with a name" begin
    q, x = zeros(4096), [1.0]
    q[1], q[3000], q[4000] = 2.0^53, 1.0, -2.0^53
    in_place, by_name = gradient_in(Named, :(sum(t -> 1.0 * t, q))), gradient_in(Named, :(sum(once, q)))
    @test plain_in(Named, :(sum(once, q)))(q, x) === 1.0
    @test Base.invokelatest(prepare(in_place), q, x) == (1.0, ones(4096)) == Base.invokelatest(prepare(by_name), q, x)
    @test Base.invokelatest(prepare_nonallocating(in_place, q, x), q, x) == Base.invokelatest(prepare_nonallocating(by_name, q, x), q, x)
end

@testset "without an entry" begin
    none, one_ = Float64[], [2.0]
    # Julia has no sum of nothing for such a function, also where that reads an array without an entry. It throws a `MethodError`
    # on 1.10 and an `ArgumentError` on 1.12, with one text. The gradient of a `sum` has an `ArgumentError` on both, as for a function with a name.
    thrown(run, args...) = try; Base.invokelatest(run, args...); nothing; catch e; typeof(e); end
    for line in (:(sum(t -> t^2, q)), :(sum(t -> t^2 * q[1], q)), :(maximum(t -> t^2, q))), run in (prepare(gradient_in(Named, line)), prepare_nonallocating(gradient_in(Named, line), one_, one_))
        @test_throws "reducing over an empty collection" plain_in(Named, line)(none, one_)
        @test_throws "reducing over an empty collection" Base.invokelatest(run, none, one_)
        @test thrown(run, none, one_) === (line.args[1] === :sum ? ArgumentError : thrown(plain_in(Named, line), none, one_))
        @test isfinite(first(Base.invokelatest(run, one_, one_)))
    end
    # `map` gives an array without an entry, and reads nothing.
    line = :(sum(map(t -> t * q[1], x)))
    for run in (prepare(gradient_in(Named, line)), prepare_nonallocating(gradient_in(Named, line), one_, one_))
        @test Base.invokelatest(run, none, none) == (0.0, none) && Base.invokelatest(run, one_, none) == (0.0, [0.0]) && Base.invokelatest(run, one_, one_) == (4.0, [2.0])
    end
    # A read behind the end throws in both.
    @test_throws BoundsError Base.invokelatest(prepare(gradient_in(Named, FIVE[2])), one_, one_)
end

# What Julia works out before it calls, or beside what is read, can throw. A gradient that drops the step gives a number there.
@testset "an error that Julia throws is not lost: $line" for (line, good, bad, E) in (
        (:(begin; y = x[1] > 0 ? x : error("op"); sum(_ -> q[1], y); end), ([0.5, 2.0], [1.0, 3.0]), ([0.5, 2.0], [-1.0, 3.0]), ErrorException),
        (:(begin; y = x[1] > 0 ? x : error("op"); maximum(_ -> q[1], y); end), ([0.5, 2.0], [1.0, 3.0]), ([0.5, 2.0], [-1.0, 3.0]), ErrorException),
        (:(begin; x[1] > 0 || error("op"); f = sum; f(t -> t^2, q); end), ([0.5, 2.0], [1.0]), ([0.5, 2.0], [-1.0]), ErrorException),
        (:(length(map(t -> log(t), q)) * q[1]), ([0.5, 2.0], [1.0]), ([0.5, -2.0], [1.0]), DomainError),
        (:(length(map(t -> log(t) * q[2], x)) * q[1]), ([0.5, 2.0], [1.0]), ([0.5, 2.0], [-1.0]), DomainError),
        # On a line of its own a call throws, though nobody reads it.
        (:(begin; map(t -> log(t), q); q[1]; end), ([0.5, 2.0], [1.0]), ([0.5, -2.0], [1.0]), DomainError),
        (:(begin; map(q) do t; log(t); end; q[1]; end), ([0.5, 2.0], [1.0]), ([0.5, -2.0], [1.0]), DomainError),
        (:(begin; sum(ntuple(i -> q[i], 3)); q[1]; end), ([0.5, 2.0, 1.0], [1.0]), ([0.5, 2.0], [1.0]), BoundsError),
        (:(sum(ntuple(i -> q[i], 3))), ([0.5, 2.0, 1.0], [1.0]), ([0.5, 2.0], [1.0]), BoundsError))
    f, g = plain_in(Named, line), gradient_in(Named, line)
    @test_throws E f(bad...)
    for run in (prepare(g), prepare_nonallocating(g, good...))
        value, slopes = Base.invokelatest(run, good...)
        kept = (value, copy(slopes))
        @test value ≈ f(good...) && close_to(slopes, difference(f, good, 1); tolerance = 1e-8)
        @test_throws E Base.invokelatest(run, bad...)
        @test isequal(Base.invokelatest(run, good...), kept)
    end
    @test_throws E Base.invokelatest(prepare(g; want = :q_bar), bad...)
end

@testset "what stays refused: $line" for (line, words) in (
        :(sum(broadcast(q) do t; t^2; end)) => "the call of `broadcast` with a function written in place",
        :(sum(t -> t[1] * t[2], zip(x, q))) => "a function written in place", :(foldl((a, t) -> a + t, q)) => "a function written in place",
        :(begin; y = x[1] > 0 ? q : error("op"); sum(_ -> q[1], y); end) => "number of passes depends on an input",
        # The value of `f` has the type of `sum`, and Julia throws before it calls it.
        :(begin; f = x[1] > 0 ? sum : error("op"); f(t -> t^2, q); end) => "a call of `f`, which is not a function known",
        :(no_constant(t -> t^2, q)) => "is a global variable and no constant", :(no_constant(ntuple(i -> q[i], 3))) => "it is taken inside `sum(...)` alone",
        :(sum(t -> t^2, q; init = 0.0)) => "a function written in place", :(sum(map((a, t) -> a * t, q, x))) => "a function written in place",
        :(begin; c = q[1]; a = sum(t -> (c = t; c), q); a * c; end) => "that sets `c` of the code around it",
        :(begin; a = sum(t -> (c = t; c), q); c = 2.0; a * c; end) => "that sets `c` of the code around it",
        :(begin; v = zeros(3); sum(t -> (v[1] = t; t), q) + v[1]; end) => "writes into an array",
        :(sum(t -> (s = 0.0; for k in 1:2; s += t; end; s), q)) => "has a loop",
        # How many parts there are would be data.
        :(sum(ntuple(i -> q[i]^2, length(q)))) => "it is taken for a number that stands there", :(sum(ntuple(i -> q[i]^2, 0))) => "it is taken for a number that stands there",
        :(sum((t::Int) -> t * 1.0, q)) => "it takes a Int64 and gets a Float64", :(sum(((a, b),) -> a, q)) => "it is read where it takes one name",
        # A part that nobody reads can throw, and Julia works it out.
        :(begin; p = ntuple(i -> q[i], 3); p[1]; end) => "it is taken inside `sum(...)` alone", :(length(ntuple(i -> q[i], 3)) * q[1]) => "it is taken inside `sum(...)` alone",
        :(begin; p = ntuple(i -> q[i], 3); q[1]; end) => "it is taken inside `sum(...)` alone", :(sum(abs2, ntuple(i -> q[i], 3))) => "it is taken inside `sum(...)` alone",
        # The same inside the function.
        :(sum(t -> (u = log(t); 2.0 * t), q)) => "can throw and that nobody reads", :(sum(t -> t > 0 ? (u = log(t); t) : 2.0 * t, q)) => "can throw and that nobody reads",
        :(sum(t -> (u = log(t); t * q[1]), x)) => "can throw and that nobody reads", :(sum(ntuple(i -> (u = log(x[i]); i == 1 ? u * q[1] : q[2]), 2))) => "can throw and that nobody reads",
        # One that was worked out before too, or that the function names and does not need.
        :(begin; u = log(x[1]); a = sum(ntuple(i -> (v = log(x[1]); q[i]), 2)); a * u; end) => "can throw and that nobody reads",
        :(begin; u = log(x[1]); a = sum(t -> (v = log(x[1]); t * q[1]), q); a * u; end) => "can throw and that nobody reads",
        :(begin; u = log(x[1]); sum(ntuple(i -> (v = log(x[1]); q[i]), 2)); end) => "can throw and that nobody reads",
        :(begin; c = log(x[1]); sum(t -> (v = c; t), q); end) => "it names `c` and does not need it",
        :(begin; c = log(x[1]); sum(ntuple(i -> i == 3 ? c : q[i], 2)); end) => "it names `c` and does not need it",
        :(q[1] * sum(t -> t^2, x)) => "put it on a line of its own", :(sum(t -> 2.0, x) * q[1]) => "put it on a line of its own", :(sum(t -> t * q[1], q * q')) => "for the entries of a Matrix",
        :(begin; s = 0.0; for k in 1:2; s += sum(t -> t * q[k], q); end; s; end) => "inside a loop", :(x[1] > 0 ? sum(t -> t * q[1], q) : q[1]) => "in a branch")
    @test_throws words gradient_in(Named, line)
end
# On its own line nothing moves, and the call stays the one that the author wrote.
@kernel of_data(q::Vector{Float64}, x::Vector{Float64}) = begin
    w = map(t -> t^2, x)
    lp::Float64 = sum(w .* q)
end
@testset "a line of data alone" begin
    q, x = first(POINTS)
    @test prepare(gradient_kernel(of_data; active = :q, want = :lp))(q, x) == (of_data(q, x), x .^ 2)
end

# Julia runs a method of the author's for any function, and one for `identity` alone never.
@testset "a method of yours: $method" for (line, method) in (
        FIVE[4] => :(Base.sum(f::Function, q::Vector{Float64}) = 7.0), FIVE[4] => :(Base.mapreduce(f::Function, op, q::Vector{Float64}) = 7.0),
        FIVE[4] => :(Base.mapreduce_impl(f, op, q::Vector{Float64}, i::Integer, j::Integer) = 7.0), FIVE[5] => :(Base.maximum(f::Function, q::Vector{Float64}) = 7.0),
        FIVE[1] => :(Base.map(f::Function, q::Vector{Float64}) = [7.0]), FIVE[2] => :(Base.map(f::Function, r::UnitRange{Int}) = [7.0]),
        # Not one for an `Int`: Julia itself and the package run through that.
        :(sum(ntuple(i -> q[1] * i, Val(7)))) => :(Base.ntuple(f::Function, ::Val{7}) = (7.0,)))
    m = Module()
    Core.eval(m, :(using ReactiveKernels))
    before = Set(methods(Core.eval(m, method.args[1].args[1])))
    Core.eval(m, method)
    added = setdiff(Set(methods(Core.eval(m, method.args[1].args[1]))), before)
    try
        @test length(added) == 1
        @test_throws GradientError gradient_in(m, line)
    finally
        foreach(Base.delete_method, added)
    end
    @test gradient_in(m, line) isa ReactiveKernels.KernelSpec
end
# The sum of what `map` gives is a call of its own. A method of yours for it is taken apart.
@testset "a method of yours for the sum of a map" begin
    m, (q, x) = Module(), first(POINTS)
    Core.eval(m, :(using ReactiveKernels))
    before = Set(methods(sum))
    Core.eval(m, :(Base.sum(q::Vector{Float64}) = 7.0 * q[1]))
    added = setdiff(Set(methods(sum)), before)
    try
        @test length(added) == 1
        value, slopes = Base.invokelatest(prepare(gradient_in(m, FIVE[1])), q, x)
        @test value ≈ plain_in(m, FIVE[1])(q, x) && close_to(slopes, difference(plain_in(m, FIVE[1]), (q, x), 1); tolerance = 1e-8)
    finally
        foreach(Base.delete_method, added)
    end
end
end
