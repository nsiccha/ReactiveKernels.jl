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
function agrees(f, inputs...; exact = true)
    numbers = zeros(Int, 16)
    arena = D.Arena((zeros(2000), zeros(Int, 600), zeros(Bool, 10)), D.OwnCounters{false}(pointer(numbers), 4), 1, 1)
    GC.@preserve numbers begin
        given = map(x -> x isa AbstractArray ? D.store_all!(D.allocate(arena, eltype(x), size(x)), x) : x, inputs)
        found, expected = plain(f(given...)), f(inputs...)
        bytes_of(f, given)
        status(arena) == 0 && bytes_of(f, given) == 0 &&
            (isequal(found, expected) || !exact && all(isapprox.(found, expected; rtol = 1e-14)))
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
    end
    @test agrees(sort, [0.0, NaN, -0.0, 1.0, -Inf, NaN, 0.0, -0.0])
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
    for x in ([0.3, -1.0, 2.0, -1.0, 0.0], [4.0, 1.0, 1.0, 3.0], [2.5], [sin(7.3k) for k in 1:40], [5, 1, 9, 2])
        @test agrees(median, x)
        for p in (0.0, 0.05, 0.5, 0.95, 1.0)
            @test agrees((x, p) -> quantile(x, p), x, p)
            @test agrees((x, p) -> quantile(x, p; alpha = 0.5, beta = 0.3), x, p)
        end
        @test agrees(x -> quantile(x, (0.05, 0.5, 0.95)), x)
        @test agrees((x, p) -> quantile(x, p), x, [0.05, 0.5, 0.95])
        @test agrees(x -> quantile(sort(x), 0.3; sorted = true), x)
    end
    @test agrees(median, [3.0 1.0; 2.0 7.0])
    @test agrees(median, [1.0, NaN, 0.0])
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
end

@kernel chosen(x::Float64, k::Int) = begin
    # Of more than three functions Julia does not infer the result.
    y::Float64 = (sin, cos, exp, abs, v -> v / 3)[k](x)
    z = sum([(+, *)[1 + isodd(i)](x, i) for i in 1:4])
    last_one = (sin, cos)[end](x) + (sin, cos)[end - 1](x)
end
@kernel summary(x::Vector{Float64}, L::Matrix{Float64}) = begin
    spread = quantile(x, (0.05, 0.5, 0.95))
    moved = LowerTriangular(L) * reshape(sort(x), 2, :)
    product = L * moved
    bands = stack(quantile(product[i, :], (0.1, 0.9)) for i in axes(product, 1))
    rows = stack(x .* k for k in 1:3)
    singles = stack(sum(product[:, j]) for j in 1:3)
end
@kernel nothing_stacked(n::Int) = begin
    y = stack((1.0 * i, 2.0) for i in 1:n)
end
@testset "in a method that allocates nothing" begin
    method(name, kernel, given, want) = Procedure(name; inputs = [Symbol(:x, k) => typeof(x) for (k, x) in enumerate(given)], outputs = want,
        body = [Call(length(want) == 1 ? only(want) : want, KernelCallee(kernel; want), Tuple(Symbol(:x, k) for k in eachindex(given)))])
    held, native = prepare_nonallocating(method(:chosen, chosen, (1.0, 1), (:y, :z, :last_one))), prepare(chosen; want = (:y, :z, :last_one))
    for k in 1:5
        @test all(isapprox.(Tuple(held(-0.7, k)), native(-0.7, k); rtol = 1e-14))
        bytes_of(held, (-0.7, k))
        @test bytes_of(held, (-0.7, k)) == 0
    end
    @test_throws Exception held(-0.7, 6)
    given, want = ([3.0, -1.0, 2.0, 0.5, 7.0, 1.0], [1.0 9.0; 0.5 2.0]), (:spread, :moved, :product, :bands, :rows, :singles)
    held = prepare_nonallocating(method(:summary, summary, given, want))
    @test all(isapprox.(collect.(Tuple(held(given...))), collect.(prepare(summary; want)(given...))))
    bytes_of(held, given)
    @test bytes_of(held, given) == 0
    held = prepare_nonallocating(method(:nothing_stacked, nothing_stacked, (2,), (:y,)))
    @test held(3) == [1.0 2.0 3.0; 2.0 2.0 2.0]
    @test_throws Exception held(0)
end
end
