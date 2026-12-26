# A copy without Enzyme and without the memory of a call.
# Calls over a whole array that Julia computes in a function of their own for the keywords, such as `mean(x)` and
# `sort(x)`. The value is held against the same call in plain Julia, the slopes against differences, then Enzyme's.
module WholeVectors
using ReactiveKernels, ReactiveKernelsDerivatives, LinearAlgebra, Statistics, Test
using MutatingFunctions
isdefined(@__MODULE__, :difference) || include("differences.jl")
no_enzyme(xs...; ks...) = nothing
const V, M = Vector{Float64}, Matrix{Float64}
const X = [0.5 1.0 -0.3; 0.2 0.1 2.0]
half(x) = x / 2
own_mean_of(x) = x / 2
by_type(x::Float64) = x
by_type(x::Int) = 10x
own_sum_of(x) = x / 2
# Each names a function of this file, so that it changes nothing for others.
Statistics.mean(::typeof(own_mean_of), ::V) = 70.0
Base.sum(::typeof(own_sum_of), ::V) = 70.0
# `mean(f, x)` calls it on its way.
own_inside(x) = x / 2
Statistics._mean(::typeof(own_inside), ::V, ::Colon) = 70.0

plain(call) = eval(:((q, X) -> $call))
kernel_of(call) = eval(:(@kernel $(gensym(:made))(q::V, X::M) = begin; lp::Float64 = $call; end))
gradient_of(call) = gradient_kernel(kernel_of(call); active = :q, want = :lp)
theirs(kernel, args...) = Base.invokelatest(no_enzyme(kernel, nothing; active = :q, want = :lp), args...)
allocated(f, args) = (f(args...); (f(args...); 0))

# One entry, two and several, none of them equal: `sort` has no slope where two are.
const POINTS = ([0.7], [2.0, 0.4], [0.9, -0.4, 1.7, 0.2, -1.3])
function check(call; points = POINTS)
    f, kernel = plain(call), kernel_of(call)
    g = Base.invokelatest(prepare, gradient_of(call))
    for q in points
        value = Base.invokelatest(f, q, X)
        ours, slopes = Base.invokelatest(g, q, X)
        @test isapprox(ours, value; rtol = 8eps(), nans = true)
        # Of one number `var` is a `NaN`, and `varm` divides by 0. Differences say nothing there.
        isfinite(value) || continue
        right = Base.invokelatest(difference, f, (q, X), 1)
        enzyme = no_enzyme(theirs, kernel, q, X)
        enzyme === nothing ? (@test close_to(slopes, right; tolerance = 1e-7)) :
            like_enzyme((slopes,), (last(enzyme),), (right,); tolerance = 1e-10, known = 1e-7)
    end
end

@testset "over a whole array: $call" for call in (:(mean(q)), :(mean(abs2, q)), :(mean(half, q)), :(mean(x -> x^2 * q[1], q)),
        :(mean(exp.(q))), :(var(q)), :(std(q)), :(varm(q, 0.5)), :(varm(q, q[1])), :(stdm(q, 0.5)), :(mean(q) * std(q)), :(std(log.(abs.(q)))),
        :(sum(reverse(q) .* q)), :(sum(sort(q) .* (1:length(q)))), :(sort(q)[1]), :(sum(abs2, diff(q)) + q[1]),
        :(sum(abs2, first(q, 2))), :(sum(abs2, last(q, 2))), :(sum(first(q, 9)) * q[1]), :(mean(view(q, 1:1)) + var(view(q, :))))
    check(call)
end

@testset "entries in another order: $call" for call in (:(sum(circshift(q, 2) .* q)), :(sum(circshift(q, -9) .* q)), :(sum(repeat(q, 2) .* (1:2length(q)))),
        :(sum(unique([q; q[1]]) .* q)), :(partialsort(q, 1) * q[1]), :(sum(circshift(q, UInt(5)) .* (1:length(q)) .^ 2)), :(sort(q; rev = true)[1] * q[1]),
        :(sum(sort(q; by = abs, rev = true) .* q)), :(sum(sort([q; 5; -5]; by = abs) .* (1:length(q)+2))), :(median(q)), :(median([q; 0.5])),
        :(extrema(q)[1] * extrema(q)[2]), :((t = extrema(q); t[2] - t[1]^2)), :(sum(Vector(q) .* q)), :(sum(abs2, Array(view(q, 1:1)))), :(norm(q, 1)))
    check(call)
end
@testset "with keywords, and of two vectors: $call" for call in (:(var(q; corrected = false)), :(var(q; mean = 0.5)), :(std(q; corrected = false, mean = q[1] - 1)),
        :(stdm(q, 0.5; corrected = false)), :(cov(q, q .^ 2)), :(cov(q, sqrt.(1:length(q)))), :(cov(sqrt.(1:length(q)), q)), :(cor(q, q .^ 2)), :(cor(q, sqrt.(1:length(q)))))
    check(call; points = POINTS[3:3])
end
@testset "throws as Julia does: $call" for (call, E) in (:(median(q[1:0])) => ArgumentError, :(cov(q, q[1:1])) => DimensionMismatch, :(cor(q, q[1:1])) => DimensionMismatch,
        :(cov(q[1:0], q)) => ArgumentError, :(cor(q[1:0], q)) => DimensionMismatch)
    @test_throws E Base.invokelatest(plain(call), [1.0, 2.0], X)
    @test_throws E Base.invokelatest(prepare(gradient_of(call)), [1.0, 2.0], X)
end

@testset "between two bounds: $call" for call in (:(sum(clamp.(q, 0.0, 1.0))), :(sum(clamp.(q, 0, 1) .* q)), :(sum(clamp.(q, 0.3, Inf) .^ 2)),
        :(sum(clamp.(q, q[1] - 1, 1.5) .* q)), :(sum(clamp.(q, fill(0.3, length(q)), 1.5) .* q)), :(clamp(q[1], 0, 1)^2), :(sum(clamp(x, 0, 1) * q[1] for x in q)))
    check(call)
end

@testset "over a matrix: $call" for call in (:(mean(X .* 2) * q[1]), :(mean(q * q')), :(var(q * q') + q[1]), :(std(X) * q[1]))
    check(call; points = POINTS[2:3])
end

@testset "of no entry: $call" for (call, slopes) in (:(sum(diff(q)) + 1.0) => V(), :(sum(reverse(q)) + 1.0) => V(), :(sum(sort(q)) + 1.0) => V(),
        :(sum(first(q, 2)) + 1.0) => V(), :(sum(last(q, 2)) + 1.0) => V(), :(sum(circshift(q, 2)) + 1.0) => V())
    @test Base.invokelatest(prepare(gradient_of(call)), V(), X) == (1.0, slopes)
end
@testset "a `NaN` as Julia's, of no entry and of one" begin
    @test isnan(first(Base.invokelatest(prepare(gradient_of(:(mean(q)))), V(), X)))
    @test isnan(first(Base.invokelatest(prepare(gradient_of(:(var(q)))), V(), X)))
    @test isnan(first(Base.invokelatest(prepare(gradient_of(:(var(q)))), [2.0], X)))
end
@testset "a negative number of entries throws, as in Julia" begin
    g = prepare(gradient_of(:(sum(first(q, length(q) - 3)))))
    @test_throws ArgumentError Base.invokelatest(plain(:(sum(first(q, length(q) - 3)))), [1.0, 2.0], X)
    @test_throws ArgumentError Base.invokelatest(g, [1.0, 2.0], X)
end

# `gradient_kernel` does not know the slope that goes with a method of the author's, and a wrong gradient is worse than a refusal.
@testset "beside a method of the author's: $call" for call in (:(mean(own_mean_of, q)), :(mean(own_sum_of, q)))
    @test Base.invokelatest(plain(:(mean(own_mean_of, q))), [1.0, 2.0], X) == 70.0
    g = try gradient_of(call) catch e; e end
    if g isa GradientError
        @test true
    else
        q = [0.7, 0.4]
        ours, slopes = Base.invokelatest(prepare(g), q, X)
        @test ours ≈ Base.invokelatest(plain(call), q, X)
        @test close_to(slopes, Base.invokelatest(difference, plain(call), (q, X), 1); tolerance = 1e-7)
    end
end

@testset "a method of the author's that `mean` calls on its way" begin
    @test Base.invokelatest(plain(:(mean(own_inside, q))), [1.0, 2.0], X) == 70.0
    @test_throws "a method of yours for `_mean`" gradient_of(:(mean(own_inside, q)))
end

# The core keeps no module for a line that is one bare call. The kernels and the methods stand in a module at the top, as a package does.
const AT_THE_TOP = Core.eval(Base.__toplevel__, :(module OwnInsideStatistics
    using ReactiveKernels, Statistics
    @kernel of_mean(q::Vector{Float64}) = begin; lp::Float64 = mean(q); end
    @kernel of_var(q::Vector{Float64}) = begin; lp::Float64 = var(q); end
    @kernel of_std(q::Vector{Float64}) = begin; lp::Float64 = std(q); end
    @kernel of_median(q::Vector{Float64}) = begin; lp::Float64 = median(q); end
end))
@testset "a method of the author's inside a line that is one bare call: $name" for (name, f, method) in (
        (:of_mean, Statistics._mean, :(Statistics._mean(::typeof(identity), ::Vector{Float64}, ::Colon) = 70.0)),
        (:of_var, Statistics._var, :(Statistics._var(::Vector{Float64}, ::Bool, ::Nothing, ::Colon) = 70.0)),
        (:of_std, Statistics._std, :(Statistics._std(::Vector{Float64}, ::Bool, ::Nothing, ::Colon) = 70.0)),
        (:of_median, Statistics._median, :(Statistics._median(::Vector{Float64}, ::Colon) = 70.0)))
    kernel, q = getglobal(AT_THE_TOP, name), [3.0, 4.0]
    value, slopes = Base.invokelatest(prepare, gradient_kernel(kernel; active = :q, want = :lp))(q)
    @test value ≈ prepare(kernel)(q)
    @test close_to(slopes, difference(prepare(kernel), (q,), 1); tolerance = 1e-7)
    before = Set(methods(f))
    Core.eval(AT_THE_TOP, method)
    try
        @test Base.invokelatest(prepare(kernel), q) == 70.0
        @test_throws "a method of yours for `$(nameof(f))`" Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)
    finally
        foreach(Base.delete_method, setdiff(Base.invokelatest(methods, f), before))
    end
end

# The scope of a function written in place is a copy of the author's, so what the operand sets there would be lost behind the call.
@testset "a name set in what `mean` runs over is refused: $name" for (name, block) in (
        :r => :(begin; r = q; a = mean(x -> x^2, (r = 2 .* q; r)); lp::Float64 = a + sum(r); end),
        :k => :(begin; k = 1; a = mean(x -> x^2, q[(k += 1; 1:2)]); lp::Float64 = a * q[k]; end))
    kernel = eval(:(@kernel $(gensym(:made))(q::V) = begin; $(block.args...); end))
    @test_throws "`$name` is set where" gradient_kernel(kernel; active = :q, want = :lp)
end

@testset "of no entry `mean` is as Julia's: $call" for call in (:(mean(half, q)), :(mean(exp, q)), :(mean(abs2, q)), :(mean(abs, q)), :(mean(x -> x^2, q)))
    value = try Base.invokelatest(plain(call), V(), X) catch e; e end
    g = Base.invokelatest(prepare, gradient_of(call))
    value isa Exception ? (@test_throws ArgumentError Base.invokelatest(g, V(), X)) : (@test isnan(value) && isnan(first(Base.invokelatest(g, V(), X))))
end
# Each of these is for a plain `Vector{Float64}`, so it is gone again before the next row.
@testset "beside a method of the author's for a call that the gradient writes: $call" for (f, method, call, value, says) in (
        (mean, :(Statistics.mean(f::Function, ::V) = 77.0), :(mean(x -> x^2, q)), 77.0, "a method of yours for `mean`"),
        (sortperm, :(Base.sortperm(::V) = [2, 1]), :(sum(sort(q) .* [1, 2])), 10.0, "a call of `sortperm`"),
        (sortperm, :(Base.sortperm(::V; kw...) = [2, 1]), :(sum(sort(q; by = abs) .* [1, 2])), 10.0, "a call of `sortperm`"),
        (dot, :(LinearAlgebra.dot(::V, ::V) = 77.0), :(cov(q, [1.0, 5.0])), 77.0, "a method of yours for `dot`"),
        (getindex, :(Base.getindex(::V, ::StepRange{Int,Int}) = [5.0, 5.0]), :(sum(reverse(q) .* [1, 2])), 8.0, "a call of `getindex`"))
    # One with keywords is a method of `Core.kwcall` too.
    those() = [collect(methods(f)); collect(methods(Core.kwcall, Tuple{NamedTuple,typeof(f),Vararg{Any}}))]
    before = those()
    eval(method)
    added = filter(m -> !(m in before), Base.invokelatest(those))
    try
        @test Base.invokelatest(plain(call), [2.0, 4.0], X) == value
        @test_throws says Base.invokelatest(gradient_of, call)
    finally
        foreach(Base.delete_method, added)
    end
end
# A range gives a `view` in Julia, in an order that need not be that of `sortperm`. Entries of `Float16` are added up as `Float64` there.
@testset "another type or another value than Julia's is refused" begin
    @test_throws GradientError gradient_of(:(sum(partialsort(q, 1:2))))
    @test_throws GradientError gradient_kernel(eval(:(@kernel of_small(q::Vector{Float16}) = begin; lp::Float64 = norm(q, 1); end)); active = :q, want = :lp)
end
@testset "a number that a loop leaves, made a `Float64`: $term" for term in (:(X[i, 1]), :(X[i, 1] * q[1]))
    check(:(begin s = 1; for i in axes(X, 1); s += $term; end; by_type(convert(Float64, s)) * q[1] end); points = POINTS[2:2])
end
@testset "more entries than there are" begin
    @test Base.invokelatest(prepare(gradient_of(:(sum(first(q, typemax(UInt))) * q[1]))), [2.0, 4.0], X) == (12.0, [8.0, 2.0])
end

@testset "no memory per call: $call" for call in (:(mean(q)), :(mean(abs2, q)), :(var(q)), :(std(q)), :(varm(q, 0.5)), :(sum(abs2, diff(q))), :(sum(reverse(q) .* q)))
    q = [0.9, -0.4, 1.7, 0.2, -1.3]
    reusing = Base.invokelatest(prepare_nonallocating, gradient_of(call), q, X)
    @test Base.invokelatest(allocated, reusing, (q, X)) == 0
end
end
