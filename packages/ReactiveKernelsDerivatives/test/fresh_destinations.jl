using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import MutatingFunctions
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module FreshDestinations
using ReactiveKernels, LinearAlgebra
using LogExpFunctions: softmax
const V = Vector{Float64}
const X = [0.5 1.0 -0.3; 0.2 0.1 2.0]
const CASES = (
    product = :(sum(mul!(zeros(2), X, q))),
    copied = :(sum(copyto!(zeros(3), q) .* q)),
    filled = :(sum(fill!(zeros(3), q[1]))),
    mapped = :(sum(map!(abs2, zeros(3), q))),
    normalized = :(sum(softmax(q) .* q)),
    rotated = :(sum(circshift(q, 1) .* q)),
    left = :(sum(lmul!(2.0, copy(q)))),
    added = :(sum(axpy!(2.0, q, copy(q)))),
    right = :(sum(rmul!(copy(q), q[1]))),
    appended = :(sum(append!([1.0], q))),
    pushed = :(sum(push!([1.0], q[1]))),
)
first_times_sum(x) = x[1] * sum(x)
# The array goes on to another of these calls, or to a function of the author's.
const HANDED_ON = (
    rotated_first = :(sum(softmax(circshift(q, 1)) .* q)),
    normalized_first = :(sum(mul!(zeros(2), X, softmax(q)))),
    product_first = :(sum(abs2, softmax(mul!(zeros(2), X, q)))),
    copied_first = :(sum(lmul!(2.0, copy(copyto!(zeros(4), q))) .^ 2)),
    to_a_function = :(first_times_sum(circshift(q, 1))),
    product_to_a_function = :(first_times_sum(mul!(zeros(2), X, q))),
    scaled_then_added = :(first_times_sum(axpy!(2.0, lmul!(2.0, copy(q)), copy(q)))),
    scaled_on_the_right = :(sum(mul!(zeros(2), X, rmul!(copy(q), q[1])))),
    mapped_first = :(sum(mul!(zeros(2), X, map!(abs2, zeros(3), q)))),
)
for (name, expression) in pairs(merge(CASES, HANDED_ON))
    @eval @kernel $name(q::V) = begin
        lp::Float64 = $expression
    end
end

@kernel mapped_prefix(q::V, n::Int) = begin
    lp::Float64 = sum(sin.(map!(abs2, zeros(n), q)))
end
@kernel copied_prefix(q::V, n::Int) = begin
    lp::Float64 = sum(exp.(copyto!(zeros(n), q)))
end
@kernel product_size(q::V, A::Matrix{Float64}, n::Int) = begin
    lp::Float64 = sum(mul!(zeros(n), A, q))
end
@kernel unused(q::V, n::Int) = begin
    lp::Float64 = begin
        copyto!(zeros(n), q)
        q[1]
    end
end
@kernel guarded(q::V, n::Int) = begin
    lp::Float64 = n > 0 ? sum(copyto!(zeros(n), q)) : sum(q)
end
@kernel scaled(q::V) = begin
    lp::Float64 = sum(abs2, axpy!(q[1], q, copy(q)))
end
@kernel shifted(q::V, k::Int) = begin
    lp::Float64 = sum(sin.(circshift(q, k)) .* q)
end
@kernel shared(q::V) = begin
    lp::Float64 = begin
        x = copy(q)
        y = x
        sum(fill!(x, q[1])) + sum(y)
    end
end
overwrite(x) = sum(fill!(x, 1.0))
@kernel supplied(q::V) = begin
    lp::Float64 = overwrite(q)
end
# The array is new, but `overwrite` writes into what it is given.
@kernel handed_over(q::V) = begin
    lp::Float64 = overwrite(circshift(q, 1))
end
struct Count
    data::V
end
Base.zeros(n::Count) = n.data
@kernel borrowed(q::V, n::Count) = begin
    lp::Float64 = sum(copyto!(zeros(n), q))
end
twice(x) = 2x
@kernel different_map(q::V) = begin
    lp::Float64 = sum(map!(twice, zeros(3), q))
end
import ..kept_bytes
bytes(f, q) = kept_bytes(f, q)
end

@testset "an array made at the call" begin
    F = FreshDestinations
    for (name, expression) in pairs(merge(F.CASES, F.HANDED_ON))
        @testset "$name" begin
            f = Core.eval(F, :(q -> $expression))
            kernel = getfield(F, name)
            g = gradient_kernel(kernel; active = :q)
            q = [0.5, -0.8, 1.5]
            ordinary = prepare(g)
            reused = prepare_nonallocating(g, q)
            @test F.bytes(reused, q) == 0
            for x in (q, reverse(q), q)
                original = copy(x)
                exact = Base.invokelatest(f, x)
                slope = difference(z -> Base.invokelatest(f, z), (x,), 1)
                for run in (ordinary, reused)
                    value, dx = run(x)
                    @test value ≈ exact
                    @test close_to(dx, slope; tolerance = 1e-8)
                    @test x == original
                end
            end
        end
    end
end

@testset "lengths at the time of the call" begin
    F = FreshDestinations
    q = [0.5, -0.8, 1.5]
    for (kernel, primal, lengths) in (
            (F.mapped_prefix, (x, n) -> sum(sin.(map!(abs2, zeros(n), x))), (5, 1, 0, 3, 5)),
            (F.copied_prefix, (x, n) -> sum(exp.(copyto!(zeros(n), x))), (5, 3, 4, 5)),
            (F.shifted, (x, k) -> sum(sin.(circshift(x, k)) .* x), (-8, 0, 1, typemin(Int))))
        g = gradient_kernel(kernel; active = :q)
        ordinary = prepare(g)
        reused = prepare_nonallocating(g, q, first(lengths))
        for n in lengths
            for run in (ordinary, reused)
                value, slope = run(q, n)
                @test value ≈ primal(q, n)
                @test close_to(slope, difference(primal, (q, n), 1); tolerance = 1e-8)
            end
        end
        # An entry covered by the first call now belongs to the zero tail.
        if kernel !== F.shifted
            for x in (q[1:1], q)
                value, slope = reused(x, 5)
                @test value ≈ primal(x, 5)
                @test close_to(slope, difference(primal, (x, 5), 1); tolerance = 1e-8)
            end
        end
    end
    product = gradient_kernel(F.product_size; active = (:q, :A))
    args = (q, F.X, 2)
    primal(x, A, n) = sum(mul!(zeros(n), A, x))
    for run in (prepare(product), prepare_nonallocating(product, args...))
        value, xbar, Abar = run(args...)
        @test value ≈ primal(args...)
        @test close_to(xbar, difference(primal, args, 1); tolerance = 1e-8)
        @test close_to(Abar, difference(primal, args, 2); tolerance = 1e-8)
    end
    @test_throws DimensionMismatch prepare(product)(q, F.X, 1)
    @test_throws DimensionMismatch prepare(product; want = :q_bar)(q, F.X, 1)
    @test_throws ArgumentError prepare(gradient_kernel(F.copied_prefix; active = :q))(q, -1)
    @test prepare(gradient_kernel(F.guarded; active = :q))(q, -1) == (sum(q), ones(3))
    scaled = gradient_kernel(F.scaled; active = :q)
    value, slope = prepare(scaled)(q)
    @test value ≈ sum(abs2, (1 + q[1]) .* q)
    @test close_to(slope, difference(x -> sum(abs2, (1 + x[1]) .* x), (q,), 1); tolerance = 1e-8)
end

@testset "a short copy still throws with the slope alone" begin
    F = FreshDestinations
    q = [0.5, -0.8, 1.5]
    original = copy(q)
    @test_throws BoundsError copyto!(zeros(1), q)
    for kernel in (F.copied_prefix, F.unused)
        # Julia may not prove a call that fills its own array effect-free. In that case
        # the check on a standalone call refuses to discard it before preparation.
        g = try
            gradient_kernel(kernel; active = :q)
        catch err
            kernel === F.unused && err isa GradientError || rethrow()
            println("Unused copy at gradient construction: ", sprint(showerror, err))
            @test occursin("the result of `copied_into_zeros` is not used", err.message)
            continue
        end
        expected = kernel === F.unused ? (q[1], [1.0, 0.0, 0.0]) : (sum(exp.(q)), exp.(q))
        for (run, target) in ((prepare(g), expected), (prepare_nonallocating(g, q, 3), expected),
                              (prepare(g; want = :q_bar), last(expected)),
                              (prepare_nonallocating(g, q, 3; want = :q_bar), last(expected)))
            before = deepcopy(run(q, 3))
            if target isa Tuple
                @test first(before) ≈ first(target)
                @test last(before) ≈ last(target)
            else
                @test before ≈ target
            end
            @test_throws BoundsError run(q, 1)
            @test run(q, 3) == before
            @test q == original
        end
    end
end

@testset "the destination must belong to this call" begin
    for kernel in (FreshDestinations.shared, FreshDestinations.supplied, FreshDestinations.borrowed,
                   FreshDestinations.different_map, FreshDestinations.handed_over)
        @test_throws GradientError gradient_kernel(kernel; active = :q)
    end
end

@testset "a later broadcast method cannot change a scale or a copy" begin
    F = FreshDestinations
    V = Vector{Float64}
    for (kernel, signature, method, dotted) in (
            (F.added, Tuple{typeof(identity), V},
             :(Base.broadcasted(::typeof(identity), x::V) = Base.broadcasted(-, x)), x -> identity.(x)),
            (F.left, Tuple{typeof(*), Float64, V},
             :(Base.broadcasted(::typeof(*), a::Float64, x::V) = Base.broadcasted(-, x)), x -> 2.0 .* x),
            (F.right, Tuple{typeof(*), V, Float64},
             :(Base.broadcasted(::typeof(*), x::V, a::Float64) = Base.broadcasted(-, x)), x -> x .* x[1]))
        q = [0.5, -0.8, 1.5]
        original = copy(q)
        g = gradient_kernel(kernel; active = :q)
        ordinary, reused = prepare(g), prepare_nonallocating(g, q)
        expected = deepcopy(ordinary(q))
        @test reused(q) == expected
        previous = which(Base.broadcasted, signature)
        Core.eval(F, method)
        added = Base.invokelatest(which, Base.broadcasted, signature)
        try
            @test added.module === F
            Base.invokelatest() do
                @test dotted(q) == -q
                @test ordinary(q) == expected
                @test reused(q) == expected
                @test q == original
                # The reverse may need a broadcast even where the forward call has none.
                new = try
                    gradient_kernel(kernel; active = :q)
                catch err
                    err isa GradientError || rethrow()
                    @test occursin("method", err.message)
                    nothing
                end
                if new !== nothing
                    @test prepare(new)(q) == expected
                    @test prepare_nonallocating(new, q)(q) == expected
                end
            end
        finally
            added.module === F && Base.delete_method(added)
        end
        @test Base.invokelatest(which, Base.broadcasted, signature) === previous
    end
end
