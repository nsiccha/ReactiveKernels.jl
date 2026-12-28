module ProcedureDeviceOrderTests

# Sorting, quantiles, products of matrices and a function chosen by its position in
# the device form of a method: the values Julia gives for ordinary arrays, and no
# allocation.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using LinearAlgebra, Statistics, Test

const D = ProceduresDevice
@noinline bytes_of(f::F, inputs::I) where {F,I<:Tuple} = @allocated f(inputs...)
plain(x::Tuple) = map(plain, x)
plain(x::AbstractArray) = collect(x)
plain(x) = x

# `f` of arrays in one slot's storage, against `f` of Julia's own.
function agrees(f, inputs...; exact = true, allocates = false)
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(2000), zeros(Int, 600), zeros(Bool, 10)), D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    GC.@preserve numbers begin
        given = map(x -> x isa AbstractArray ? D.store_all!(D.allocate(arena, eltype(x), size(x)), x) : x, inputs)
        found, expected = plain(f(given...)), f(inputs...)
        bytes_of(f, given)
        status(arena) == 0 && (allocates || bytes_of(f, given) == 0) &&
            (isequal(found, expected) || !exact && all(isapprox.(found, expected; rtol = 1e-14, atol = 1e-15)))
    end
end
function status_of(f, inputs...)
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(500), zeros(Int, 100), zeros(Bool, 10)), D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    GC.@preserve numbers begin
        f(map(x -> x isa AbstractArray ? D.store_all!(D.allocate(arena, eltype(x), size(x)), x) : x, inputs)...)
        status(arena)
    end
end

@testset "sort, sort! and sortperm" begin
    for n in (0, 1, 2, 3, 5, 8, 9, 17, 33)
        x = [mod(7k * k, 11) / 2 - 2 for k in 1:n]
        for f in (sort, x -> sort(x; rev = true), x -> sort(x; by = abs), sortperm, x -> sortperm(x; rev = true),
                x -> sortperm(x; by = abs), x -> sort!(copy(x)), x -> sort(view(x, 1:length(x))), issorted ∘ sort)
            @test agrees(f, x)
        end
        @test agrees(sort, round.(Int, 2 .* x))
        @test agrees(x -> sort(x; alg = QuickSort), x) && agrees(x -> sortperm(x; alg = MergeSort), x)
    end
    for f in (sort, x -> sort(x; rev = true), sortperm, x -> sortperm(x; rev = true))
        @test agrees(f, [0.0, NaN, -0.0, 1.0, -Inf, NaN, 0.0, -0.0])
    end
    # The second array is given back: only the result takes storage.
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(24), zeros(Int, 1), zeros(Bool, 1)), D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    GC.@preserve numbers begin
        x = D.store_all!(D.allocate(arena, Float64, (8,)), 8.0:-1:1)
        @test sort(x) == 1:8 && D.used(arena, Float64) == 16 && status(arena) == 0
        sort(x)
        @test status(arena) == D.OUT_OF_STORAGE
    end
end

@testset "median and quantile" begin
    # Not to the last digit: Statistics itself has changed how it rounds the position.
    for x in ([0.3, -1.0, 2.0, -1.0, 0.0], [4.0, 1.0, 1.0, 3.0], [2.5], [sin(7.3k) for k in 1:40], [5, 1, 9, 2])
        @test agrees(median, x)
        for p in (0.0, 0.05, 0.5, 0.95, 1.0)
            @test agrees((x, p) -> quantile(x, p), x, p; exact = false)
            @test agrees((x, p) -> quantile(x, p; alpha = 0.5, beta = 0.3), x, p; exact = false)
        end
        @test agrees(x -> quantile(x, (0.05, 0.5, 0.95)), x; exact = false)
        @test agrees((x, p) -> quantile(x, p), x, [0.05, 0.5, 0.95]; exact = false)
        @test agrees(x -> quantile(sort(x), 0.3; sorted = true), x; exact = false)
    end
    @test agrees(median, [3.0 1.0; 2.0 7.0])
    @test agrees(median, [1.0, NaN, 0.0])
    # Along a dimension it is still Statistics' own, which allocates.
    @test agrees(x -> median(x; dims = 1), [3.0 1.0; 2.0 7.0]; allocates = true)
    # In an order that is the author's word, a NaN can stand anywhere.
    @test status_of(x -> quantile(x, 0.5; sorted = true), [NaN, 1.0, 2.0]) == D.UNORDERED
    @test status_of(x -> quantile(x, 0.5), [1.0, NaN, 0.0]) == D.UNORDERED
    @test status_of(x -> quantile(x, 1.5), [1.0, 0.0]) == D.OUT_OF_RANGE
    @test status_of(x -> quantile(x, 0.5), Float64[]) == status_of(median, Float64[]) == D.EMPTY
end

triangular(::Type{T}, q, a, b, x) where {T} = agrees((q, x) -> T(q) * x, q, x; exact = false) &&
    agrees((q, b) -> T(q) * b, q, b; exact = false) && agrees((q, a) -> a * T(q), q, a; exact = false) &&
    agrees(q -> T(q) * T(q), q; exact = false) && agrees((q, x) -> T(q') * x, q, x; exact = false)
@testset "products" begin
    a, b, x = [sin(3.0i + j) for i in 1:4, j in 1:3], [cos(2.0i - j) for i in 1:3, j in 1:5], [0.5, -2.0, 3.0]
    q, y = a[1:3, 1:3], [1.0, 0.25, -1.0, 2.0]
    for f in (*, (a, b) -> a * LowerTriangular(view(b, :, 1:3)[:, 1:3]), (a, b) -> (b' * a')', (a, b) -> a * reshape(vec(b), 3, 5),
            (a, b) -> view(a, 2:4, :) * view(b, :, 2:3), (a, b) -> transpose(b) * transpose(a))
        @test agrees((a, b) -> copy(f(a, b)), a, b; exact = false)
    end
    @test all(T -> triangular(T, q, a, b, x), (LowerTriangular, UpperTriangular, UnitLowerTriangular, UnitUpperTriangular))
    @test agrees((a, y) -> a' * y, a, y; exact = false)
    @test agrees((a, b) -> a * view(b, :, 2), a, b; exact = false)
    @test agrees((a, b) -> a * b, zeros(2, 0), zeros(0, 3))
    @test status_of(*, a, a) == D.WRONG_SHAPE
    # A view, a reshaped array and `x'` around each other, on either side.
    left = (a -> reshape(view(a, 1:6), 2, 3), a -> view(a', 1:3, 2:3)', a -> reshape(view(reshape(view(a, 1:12), 2, 6), :, 2:4), 2, 3),
        a -> LowerTriangular(view(a, 1:3, :)))
    right = (b -> reshape(view(b, 2:3, 1:3), 3, 2), b -> view(b', 1:3, 1:3), b -> view(reshape(view(b, 4:9), 3, 2), :, 2), b -> vec(view(b, 1:1, 2:4)))
    @test all(f -> agrees((a, b) -> f(a) * b, a, b; exact = false), left) && all(g -> agrees((a, b) -> a * g(b), a, b; exact = false), right)
    @test all(((f, g),) -> agrees((a, b) -> f(a) * g(b), a, b; exact = false), zip(left, right))
    @test agrees(b -> 2 .* reshape(view(b, 2:3, 1:3), 3, 2) .+ view(b', 1:3, 1:2), b) && agrees(b -> sort(vec(view(b, 2:3, 1:4))), b)
    # Entry by entry, written through, and shapes that do not fit.
    @test agrees(a -> (r = reshape(view(a, 2:3, :), 3, 2); r[2, 1] + r[5] + reshape(a', :)[4] + reshape(view(a, :, 2), 4)[3]), a)
    @test agrees(a -> (own = copy(a); reshape(view(own, 2:3, :), 3, 2)[2, 2] = 7.0; view(own', 2:3, :)[1, 4] = 5.0; own), a)
    @test agrees(a -> (own = copy(a); r = reshape(own, 3, :); r[2, 2] = 7.0; vec(r)[1] = 5.0; own .+ reshape(r, size(own))), a)
    @test_throws DimensionMismatch status_of(a -> reshape(view(a, 2:3, :), 5), a)
    @test_throws DimensionMismatch status_of(a -> reshape(copy(a), 5), a)
    # A whole-number matrix with one of floats, and the conjugates of an adjoint.
    @test agrees((a, k) -> a * k, a, [1 2; 3 4; 5 6]; exact = false) && agrees((k, x) -> LowerTriangular(k) * x, [1 2 3; 3 4 5; 5 6 7], x; exact = false)
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(ComplexF64, 60),), D.OwnCounters{false}(pointer(numbers), 2), 1, 1)
    GC.@preserve numbers begin
        c, d = [complex(i, j) for i in 1.0:2, j in 1.0:3], [complex(j, -i) for i in 1.0:2, j in 1.0:2]
        held = map(x -> D.store_all!(D.allocate(arena, ComplexF64, size(x)), x), (c, d))
        @test held[1]' * held[2] == c' * d && transpose(held[1]) * held[2] == transpose(c) * d &&
            LowerTriangular(held[2]') * held[1] == LowerTriangular(d') * c && status(arena) == 0
    end
end

@kernel chosen(x::Float64, k::Int) = begin
    # Of more than three functions Julia does not infer the result.
    y::Float64 = (sin, cos, exp, abs, v -> v / 3)[k](x)
    z = sum([(+, *)[1 + isodd(i)](x, i) for i in 1:4])
    last_one = (sin, cos)[end](x) + (sin, cos)[end - 1](x) + (sin, cos)[k > 1 ? end : 1](x) + (sin, cos)[2](x)
    of_block = (sum, prod)[isodd(k) ? 1 : 2]((x, 2.0)) do v
        v + 1
    end
end
@kernel summary(x::Vector{Float64}, L::Matrix{Float64}) = begin
    spread = quantile(x, (0.05, 0.5, 0.95))
    moved = LowerTriangular(L) * reshape(sort(x), 2, :)
    product = L * moved
    bands = stack(quantile(product[i, :], (0.1, 0.9)) for i in axes(product, 1))
    rows = stack(x .* k for k in 1:3)
    singles = stack(sum(product[:, j]) for j in 1:3)
end
# Records in the order of one of their fields, which stand in an array per field.
@kernel by_time(dose::Vector{Float64}, time::Vector{Float64}) = begin
    given = [(; dose = dose[i], time = time[i], number = i) for i in eachindex(dose)]
    ordered = sort(given; by = d -> d.time)
    doses = [d.dose for d in ordered]
    numbers = [d.number for d in ordered]
end
# The author's own function of that name, and columns of different sizes or types.
module OwnStack
    using ReactiveKernels
    stack(xs) = 2 * sum(xs)
    @kernel own(n::Int) = begin
        y = stack(1.0 * i for i in 1:n)
    end
end
@kernel uneven(n::Int) = begin
    y = stack(ones(i) for i in 1:n)
end
@kernel mixed(n::Int) = begin
    y = 10 * size(stack((i, 0.5) for i in 1:n), 1) + n
end
@kernel nothing_stacked(n::Int) = begin
    y = stack((1.0 * i, 2.0) for i in 1:n)
end
@testset "in a method that allocates nothing" begin
    method(name, kernel, given, want) = Procedure(name; inputs = [Symbol(:x, k) => typeof(x) for (k, x) in enumerate(given)], outputs = want,
        body = [Call(length(want) == 1 ? only(want) : want, KernelCallee(kernel; want), Tuple(Symbol(:x, k) for k in eachindex(given)))])
    held, native = prepare_nonallocating(method(:chosen, chosen, (1.0, 1), (:y, :z, :last_one, :of_block))), prepare(chosen; want = (:y, :z, :last_one, :of_block))
    for k in 1:5
        @test all(isapprox.(Tuple(held(-0.7, k)), native(-0.7, k); rtol = 1e-14))
        bytes_of(held, (-0.7, k))
        @test bytes_of(held, (-0.7, k)) == 0
    end
    @test_throws Exception held(-0.7, 6)
    given, want = ([3.0, -1.0, 2.0, 0.5, 7.0, 1.0], [1.0 9.0; 0.5 2.0]), (:spread, :moved, :product, :bands, :rows, :singles)
    p = method(:summary, summary, given, want)
    bound, needed = Dict(storage_bound(p, given...)), Dict(storage_needed(p, given...))
    @test all(bound[T] >= needed[T] > 0 for T in (Float64,))
    held = prepare_nonallocating(p)
    @test all(isapprox.(collect.(Tuple(held(given...))), collect.(prepare(summary; want)(given...))))
    bytes_of(held, given)
    @test bytes_of(held, given) == 0
    given, want = ([10.0, 20.0, 30.0, 40.0, 50.0], [3.0, 1.0, 3.0, 0.0, 1.0]), (:doses, :numbers)
    held = prepare_nonallocating(method(:by_time, by_time, given, want))
    @test Tuple(held(given...)) == ([40.0, 20.0, 50.0, 10.0, 30.0], [4, 2, 5, 1, 3])
    bytes_of(held, given)
    @test bytes_of(held, given) == 0
    held = prepare_nonallocating(method(:nothing_stacked, nothing_stacked, (2,), (:y,)))
    @test held(3) == [1.0 2.0 3.0; 2.0 2.0 2.0]
    @test_throws "the call of `y` failed" held(0)
    @test prepare_nonallocating(method(:own, OwnStack.own, (2,), (:y,)))(3) == 12.0
    @test prepare_nonallocating(method(:mixed, mixed, (2,), (:y,)))(3) == 23
    @test_throws "the call of `y` failed" prepare_nonallocating(method(:uneven, uneven, (2,), (:y,)))(3)
end
end
