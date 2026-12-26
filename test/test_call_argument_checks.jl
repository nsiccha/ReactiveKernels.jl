# A child kernel's declared arguments are checked at every call, whichever of its
# results are read and wherever the call stands (todo `1wsebma`).
module CallArgumentCheckTests

using ReactiveKernels, Test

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

raises_method_error(f) =
    try
        f()
        false
    catch err
        err isa MethodError
    end

@testset "a kernel with two results checks its argument for any of them" begin
    for want in (:t, :k, (:t, :k))
        @test_throws MethodError prepare(calls_two; want)(u)
    end
    @test prepare(calls_two_typed; want = (:t, :k))(u) == (5.0, V)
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
    for kernel in (cells_beside, cells_after)
        @test_throws MethodError prepare(kernel)(u, [2^62, 1])
        @test_throws MethodError prepare(kernel; bound = (; u))([2^62, 1])
        @test prepare(kernel)(u, [1.5, 2.0]) == [3.0, 4.0]
        # An empty plate calls nothing.
        @test isempty(prepare(kernel)(u, Int[]))
    end
    # The declared type of `u` proves its part of the check. The rest reads bound data alone.
    for kernel in (cells_beside, cells_after)
        @test_throws MethodError prepare(kernel; bound = (; ks = [2^62, 1]))(u)
        @test prepare(kernel; bound = (; ks = [1.5, 2.0]))(u) == [3.0, 4.0]
    end
    # Where the check still reads an open argument and preparation computes the cells, it does
    # not run yet (todo `0gyg370`).
    @test_broken raises_method_error(() -> prepare(cells_open; bound = (; ks = [2^62, 1]))(u))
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

end
