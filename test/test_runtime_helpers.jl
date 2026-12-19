module RuntimeHelperTests
using ReactiveKernels, Statistics, Test

module Provider
transform(x) = x + 3
mean(x) = first(x)
end
transform(x) = x + 100
scale(a) = x -> a .* x

# Supply both the definition and the callable at run time, then call before
# returning to top level. Neither name may leak into the provider.
function build_and_call(shift_def, center_def, leaf, bound, xs)
    shift = compile_helper(shift_def; mod = Provider, bindings = (; leaf))
    center = compile_helper(center_def; mod = Provider, bindings = (; bound))
    (shift, center, shift(xs; offset = 1.0), map(center, (xs, reverse(xs))))
end
const SHIFT = :(function shift(x; offset) return leaf(x) .+ offset end)
const CENTER = :(function center(x) let f = bound; sum(v -> f(v), x) end end)

@testset "runtime helpers in the builder's world" begin
    xs = [-2.0, 3.0]
    shift, center, ys, totals = build_and_call(SHIFT, CENTER, identity, abs, xs)
    @test ys == [-1.0, 4.0]
    @test totals == (5.0, 5.0)
    @test !isdefined(Provider, :shift) && !isdefined(Provider, :center)
    @test !isdefined(Provider, :leaf) && !isdefined(Provider, :bound)
    @test (@inferred shift(xs; offset = -2.0)) == [-4.0, 1.0]
    @test (@inferred center(xs)) == 5.0
    @test isbits(shift) && isbits(center)
    @test isempty(shift(Float64[]; offset = 1.0))
    @test_throws UndefKeywordError shift(xs)
    @test_throws MethodError shift(xs; offset = 0, other = false)
    @test_throws MethodError center(xs, xs)

    a, b = map((2.0, -3.0)) do k
        build_and_call(copy(SHIFT), copy(CENTER), scale(k), scale(k), xs)
    end
    @test typeof(a[1]) === typeof(b[1])
    @test typeof(a[2]) === typeof(b[2])
    for (helpers, k) in ((a, 2.0), (b, -3.0), (a, 2.0))
        f, g = helpers
        @test (@inferred f(xs; offset = k)) == k .* xs .+ k
        @test (@inferred g(xs)) == sum(k .* xs)
        @test map(g, [xs, xs[1:1]]) == [k, -2k]
    end
end

@testset "module and type bindings retain each build's identity" begin
    xs = [1., 3., 5.]
    def = :(select(x) = T(scope.mean(x)) + offset)
    build(scope, T, offset) = compile_helper(def; mod = Provider, bindings = (; scope, T, offset))
    a = build(Statistics, Float64, 1)
    b = build(Provider, Float64, 1)
    c = build(Statistics, Float32, 1)
    d = build(Statistics, Float64, 2)
    @test (@inferred a(xs)) === 4.0
    @test (@inferred b(xs)) === 2.0
    @test (@inferred c(xs)) === 4.0f0
    @test (@inferred d(xs)) === 5.0
    @test typeof(a) === typeof(d)
    @test a(xs) === 4.0

    # The default sees the supplied type. The argument and inner let take
    # precedence in the body, even when the definition is read back as text.
    source = :(pick(x, y = T(scope.mean(x)); T = Float32) =
        let scope = first
            (y, T(scope(x)), :T)
        end)
    pick = compile_helper(Meta.parse(string(source)); mod = Provider,
                          bindings = (; T = Float64, scope = Statistics))
    @test (@inferred pick(xs)) === (3., 1.f0, :T)
    @test (@inferred pick(xs, 7; T = identity)) === (7, 1., :T)

    left, right = Module(:Source), Module(:Source)
    pair(l, r) = compile_helper(:(pair() = (l, r)); mod = Provider, bindings = (; l, r))
    forward, backward = pair(left, right), pair(right, left)
    @test forward() === (left, right)
    @test backward() === (right, left)
    @test forward() === (left, right)

    # A callback keeps its bindings after the helper returns. Locals and
    # arguments that shadow those names still hold ordinary runtime values.
    bindings = (; scope = Statistics, T = Float32)
    make = compile_helper(:(make() = x -> T(scope.mean(x))); mod = Provider, bindings)
    callback = @inferred make()
    @test (@inferred callback(xs)) === 3.f0
    shadow = compile_helper(:(make(f) = let scope = f
                                  T -> scope(T)
                              end); mod = Provider, bindings)
    @test (@inferred shadow(first)(xs)) === 1.
end

@testset "a do block is the call with its function first" begin
    xs = [1.0, 2.0]
    build(def; bindings...) = compile_helper(def; mod = Provider, bindings = (; bindings...))
    f = build(:(f(x) = sum(map(x) do v; v^2 + 1; end)))
    @test (@inferred f(xs)) === 7.0
    @test f(Float64[]) === 0.0

    # Keywords stay keywords, and the block reads arguments and bindings.
    total = build(:(total(x, k; start) = sum(x; init = start) do v
        leaf(v) * k
    end); leaf = abs)
    @test (@inferred total([-1.0, 2.0], 3.0; start = 0.5)) === 9.5
    @test (@inferred total(Float64[], 3.0; start = 0.5)) === 0.5
    both = build(:(both(x, y) = map(x, y) do a, b; a - b; end))
    @test (@inferred both(xs, [5.0, 7.0])) == [-4.0, -5.0]
    call = build(:(call(x) = let g = (h -> h()); g() do; x + 1; end end))
    @test call(2.0) === 3.0

    # An inner parameter hides the outer one only inside its own block.
    nested = build(:(nested(x) = map(x) do v
        sum(x) do v; v * offset; end + v
    end); offset = 10.0)
    @test (@inferred nested(xs)) == [31.0, 32.0]
    make = build(:(make(T, k) = map(T) do v; w -> scope.mean(w) * v + k; end);
                 scope = Statistics)
    @test [g(xs) for g in make([1.0, 2.0], 0.5)] == [2.0, 3.5]

    # What a lambda may not do, a block may not do either.
    for def in (:(bad(x) = map(x) do y; x += y; end),
                :(bad(x) = map(x) do (a, b); a; end),
                :(bad(x) = map(x) do a, a; a; end))
        @test_throws ArgumentError build(def)
    end
end

@testset "lexical values, defaults and unsupported definitions" begin
    def = :(f(x::Real = 2; y = z + x, z::Int = transform(y)) = (x, y, z))
    f = compile_helper(def; mod = Provider, bindings = (; x = -1, z = 7))
    @test (@inferred f()) == (2, 9, 12)
    @test (@inferred f(1; z = 0, y = 4)) == (1, 4, 0)
    @test_throws MethodError f("x")
    @test_throws TypeError f(1; z = 1.1)
    leaf = gensym(:leaf)
    affine = compile_helper(:(function affine(x::Vector{Base.Float64}; scale, shift)
        return $leaf(x, scale) .+ shift
    end); mod = Provider, bindings = NamedTuple{(leaf,)}(((x, k) -> x .* k,)))
    @test (@inferred affine([1., 2.]; shift = 1., scale = 3.)) == [4., 7.]
    @test_throws MethodError affine([1, 2]; shift = 1., scale = 3.)
    @test_throws ArgumentError compile_helper(:(bad(x::error("unused")) = x); mod = Provider)
    g = compile_helper(:(g(x; y = error("unused")) = y > 0 ? x[y] : 0);
                       mod = Provider)
    @test g(Int[]; y = 0) == 0
    @test_throws BoundsError g(Int[]; y = 1)
    @test_throws ErrorException g(Int[])
    h = compile_helper(:(h(xs) = let bound = abs
        sum(v -> bound(v), xs; init = 0.0)
    end); mod = Provider, bindings = (; bound = identity))
    @test h([-2.0, 3.0]) == 5.0
    @test h(Float64[]) == 0.0
    nested = compile_helper(:(nested(x) = let a = x, b = a + 1
        sum((b * v for v in x:x+1); init = 0)
    end); mod = Provider)
    @test (@inferred nested(3)) == 28
    @test_throws ArgumentError compile_helper(:(1 + 1); mod = Provider)
    @test_throws ArgumentError compile_helper(:(bad(x, x) = x); mod = Provider)
    @test_throws ArgumentError compile_helper(:(bad(x) = map(y -> (x += y), x)); mod = Provider)
end

end
