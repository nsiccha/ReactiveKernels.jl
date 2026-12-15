module RuntimeHelperTests
using ReactiveKernels, Test

module Provider
transform(x) = x + 3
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
