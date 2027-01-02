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

    # A module embedded by the source builder keeps its own bindings.
    for owner in (Base, QuoteNode(Base))
        f = compile_helper(:(typed(x::$owner.Float64) = x); mod = Provider)
        @test f(2.0) === 2.0
        @test_throws MethodError f(2)
    end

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

# `def` built as a helper, and the same source compiled by Julia in the module
# that supplies its globals. In that module a binding would be a global too.
function helper_and_julia(def; mod = Provider, bindings...)
    signature, body = def.args
    plain = Module()
    Core.eval(plain, :(using Statistics))
    for (name, value) in pairs(bindings)
        Core.eval(plain, Expr(:(=), name, QuoteNode(value)))
    end
    arguments = Expr(:tuple, signature.args[2:end]...)
    compile_helper(def; mod, bindings = (; bindings...)), Core.eval(plain, Expr(:->, arguments, body))
end

@testset "a nested function assigns its own locals" begin
    evaluations = ReactiveKernels._construction_evaluations()
    xs = [1.0, 2.0]
    for def in (:(f(x) = sum(map(v -> begin y = v^2; y + 1 end, x))),
                :(f(x) = sum(map(x) do v; y = v^2; y + 1; end)),
                :(f(x) = sum(begin y = v^2; y + 1 end for v in x)),
                :(f(x) = sum([begin y = v^2; y += 1; y end for v in x if (c = v; c > 0)])))
        f = compile_helper(def; mod = Provider)
        @test (@inferred f(xs)) === 7.0
    end

    # Each body follows Julia's scopes: the same source as a plain function
    # returns the same value, of the same type.
    for def in (
            # Locals of nested functions, at several levels.
            :(f(x) = map(x) do v
                y = v + 1
                inner = sum(x) do w
                    z = y * w
                    z - v
                end
                inner + y
            end),
            # A parameter, an updating operator, a chain, a branch, a pattern.
            :(f(x) = map(x) do v; v = 2v; v += 1; v; end),
            :(f(x) = map(x) do v; a = b = v; a ÷= 2; a + b; end),
            :(f(x) = map(x) do v; if v > 1; y = v else y = -v end; y; end),
            :(f(x) = map(x) do v; y = 0.0; v > 1 && (y = v); y; end),
            :(f(x) = map(x) do v; (a, b) = (v, 2v); (b, a) = (a, b); a - b; end),
            :(f(x) = map(x) do v; (; re, im) = complex(v, 2v); re * im; end),
            :(f(x) = begin (_, s) = (0, sum(x)); map(v -> begin (_, b) = (v, v * s); b end, x) end),
            # A `let` assigns a local around it, or adds one of its own.
            :(f(x) = map(x) do v
                y = v
                let k = 2
                    y = k * y
                    t = y + k
                    t * y
                end + y
            end),
            :(f(x) = map(x) do v; let a = begin t = v; t + 1 end, b = a + t; a * b end; end),
            # Siblings share names, not variables.
            :(f(x) = sum(v -> begin y = v; y end, x) - sum(begin y = 2v; y end for v in x)),
            # A named tuple's fields are no assignments.
            :(f(x) = map(x) do v; (y = v, z = 2v); end),
            # Locals next to a nested function, captured with their final value.
            :(f(x) = begin s = sum(x); map(v -> v - s, x) end),
            :(f(x) = begin
                s = sum(x)
                s /= length(x)
                centered = map(v -> v - s, x)
                t = sum(abs2, centered)
                map(v -> begin s1 = v * s; s1 + t end, centered)
            end),
            :(f(x) = begin
                if length(x) > 1; s = 1.0 else s = 2.0 end
                map(v -> v - s, x)
            end),
            :(f(x) = begin g = v -> (y = 2v; y); map(w -> g(w) + 1, x) end))
        f, reference = helper_and_julia(def)
        for x in (xs, [3.0], [-1.0, 0.5, 4.0])
            @test (@inferred f(x)) == Base.invokelatest(reference, x)
        end
        @test typeof(f(xs)) === typeof(Base.invokelatest(reference, xs))
    end
    @test ReactiveKernels._construction_evaluations() == evaluations
end

@testset "typed comprehensions, arguments and locals keep Julia's conversions" begin
    before = ReactiveKernels._construction_evaluations()
    build(def; bindings...) = compile_helper(def; mod = Provider, bindings = (; bindings...))
    for T in (Float32, Float64)
        squares = build(:(f(xs) = T[x^2 for x in xs]); T)
        @test (@inferred squares(Int[])) isa Vector{T}
        @test (@inferred squares([1 2; 3 4])) == T[1 4; 9 16]
        grid = build(:(f(xs) = T[i+j for i in xs, j in 1:3]); T)
        @test (@inferred grid(1:2)) == T[2 3 4; 3 4 5]
        @test size(grid(1:0)) == (0, 3)
        filtered = build(:(f(xs) = T[x^2 for x in xs if x > 0]); T)
        @test (@inferred filtered([-1, 2])) == T[4]
        @test eltype(filtered([-1])) === T
        ragged = build(:(f(xs) = T[x for row in xs for x in row]); T)
        @test ragged([[1], Int[], [2, 3]]) == T[1, 2, 3]
        # A declaration shadows the enclosing variable. A write returns its
        # original right-hand side, while each subsequent read sees a T.
        mapped = build(:(f(t, xs) = (map(xs) do i
            local t::T
            a = (t = i)
            b = t
            t = i + 1
            (a, b, t)
        end, t)); T)
        @test (@inferred mapped(42, [3])) == ([(3, T(3), T(4))], 42)
        @test eltype(first(mapped(42, [3]))) === Tuple{Int,T,T}
        scoped = build(:(f(t, xs) = (let
            local t::T = 2
            t += 1
            map(v -> t * v, xs)
        end, t)); T)
        @test (@inferred scoped(42, [3])) == (T[9], 42)
    end
    for (def, expected) in ((:(f(t, xs) = t()[x for x in xs()]), [:xs, :t]),
                            (:(f(t, xs) = t()[x for x in xs() if x > 0]), [:t, :xs]))
        order = Symbol[]
        @test build(def)(() -> (push!(order, :t); Float64),
                         () -> (push!(order, :xs); 1:2)) == [1., 2.]
        @test order == expected
    end
    @test build(:(f(xs) = map(v -> (local y = v; y), xs)))([2]) == [2]
    guarded = build(:(f(xs) = map(v -> (local t::Int; v < 0 ? 0 : (t = v; t)), xs)))
    @test guarded([-0.5, 1.0]) == [0, 1]
    @test_throws InexactError build(:(f(xs) = Int[x for x in xs]))([0.5])
    @test_throws InexactError build(:(f(xs) = map(x -> (local t::Int; t = 0; t = x; t), xs)))([0.5])
    select = build(:(f(w, xs) = map((i::Base.Int) -> w[i], xs)))
    @test (@inferred select([3., 4.], [2, 1])) == [4., 3.]
    @test_throws MethodError select([3., 4.], [1.0])
    callback = build(:(f(w) = (i::Int) -> w[i]))([3., 4.])
    @test applicable(callback, 1) && !applicable(callback, 1.0)
    @test_throws MethodError callback(1.0)
    real = build(:(f(k) = (x::Real) -> k * x))(2)
    @test (@inferred real(3.5)) == 7.0
    @test_throws MethodError real("3")
    @test_throws ArgumentError build(:(f(k) = (x::Real, y) -> k * x + y))
    @test ReactiveKernels._construction_evaluations() == before
end

@testset "a local hides a binding of its name" begin
    xs = [1.0, 2.0]
    for def in (
            # In the nested function that assigns it, and only there.
            :(f(x) = sum(map(v -> (s = 2v; s), x)) + s),
            :(f(x) = map(x) do v; s = v; sum(w -> w * s, x); end),
            :(f(x) = begin y = s; map(v -> begin s = v + y; s end, x) end),
            # In the helper's own body.
            :(f(x) = begin s = sum(x); map(v -> v - s, x) end),
            # In a `let` block, which the binding is not read outside.
            :(f(x) = map(v -> let; s = 2v; s + 1 end, x)))
        f, reference = helper_and_julia(def; s = 10.0)
        @test (@inferred f(xs)) == Base.invokelatest(reference, xs)
    end
    # As for a global, a read before the assignment finds no value.
    f, reference = helper_and_julia(:(f(x) = map(v -> begin t = s; s = v; t end, x)); s = 10.0)
    @test_throws UndefVarError f(xs)
    @test_throws UndefVarError Base.invokelatest(reference, xs)
    # A bound module or type hides like any value.
    f = compile_helper(:(f(x) = map(v -> begin T = v; T + 1 end, x) .+ T(scope.mean(x)));
                       mod = Provider, bindings = (; T = Float32, scope = Statistics))
    @test (@inferred f(xs)) == [3.5, 4.5]
end

module Globals
using ReactiveKernels
g = 11.0
h = 5.0
end

# Julia's macro hygiene alone reads a name that any `let` or loop of a function
# binds as a local of the whole function.
@testset "a `let` or loop that binds a global's name leaves other reads of it alone" begin
    for (i, body) in enumerate((
            :((let g = x; g end) + g),
            :(g + (let g = x; g end)),
            :((let g = g + x; g end) + g),
            :((let; g = x; g + 1 end) + g),
            :((let g = x, h = g; g + h end) + (let h = 2x; h end) + g * h),
            :((let g = x; let g = g + 1; g end + g end) + g),
            :((let (g, h) = (x, 2x); g * h end) + g - h),
            :((let g = (; g = x); g.g end) + (; g).g),
            :((let g = x; round(g; digits = 1) end) + g),
            :((let x = 2x; x end) + x),
            :(begin s = 0.0; for g in 1:3; s += g * x; end; s + g end),
            :(begin s = 0.0; while s < x; g = 1.0; s += g; end; s + g end),
            # A name the function itself assigns is its local everywhere.
            :(begin y = (let g = x; g end); g = 2.0; y + g end),
            # In and around a nested function.
            :(sum(map(v -> (let g = v; g end) + g, [x, 2x]))),
            :(sum(map(v -> (let; g = v; g end) + g, [x, 2x]))),
            :((let g = x; sum(map(v -> v + g, [x, 2x])) end) + g),
            :((let g = x; sum(map(g -> g + 1, [x, g])) end) + g)))
        expected = Base.invokelatest(Core.eval(Globals, :(x -> $body)), 1.5)
        @test compile_helper(:(f(x) = $body); mod = Globals)(1.5) === expected
        runtime = KernelSpec(:(r(x::Float64) = begin y::Float64 = $body; return y end); mod = Globals)
        @test prepare(runtime)(1.5) === expected
        authored = Core.eval(Globals,
            :(@kernel $(Symbol(:authored_, i))(x::Float64) = begin y::Float64 = $body; return y end))
        @test Base.invokelatest(prepare(authored), 1.5) === expected
    end
end

@testset "a nested function that shares a changing variable is refused" begin
    refusal(def; bindings...) = try
        compile_helper(def; mod = Provider, bindings = (; bindings...))
        nothing
    catch e
        e isa ArgumentError || rethrow()
        e.msg
    end
    for (def, reason) in (
            # It assigns a variable of the scope around it, also one that is
            # assigned only later, in a branch, or through several levels.
            :(f(x) = map(y -> (x += y), x)) => "assigns `x`",
            :(f(x) = let t = 0.0; map(v -> (t = t + v), x) end) => "assigns `t`",
            :(f(x) = begin g = map(v -> (y = v; y), x); y = 1; (g, y) end) => "assigns `y`",
            :(f(x) = begin x[1] > 0 && (y = 1); map(v -> (y = v; y), x) end) => "assigns `y`",
            :(f(x) = map(v -> sum(w -> (v = w; v), x), x)) => "assigns `v`",
            :(f(x) = begin y = 0.0; [begin y = v; y end for v in x] end) => "assigns `y`",
            :(f(x) = map(v -> begin (x, b) = (v, v); b end, x)) => "assigns `x`",
            # It reads one that changes after it is created. `g` would keep the
            # first value of `s`, where Julia's closure returns the second.
            :(f(x) = begin s = 1.0; g = v -> v + s; s = 2.0; map(g, x) end) => "`s` is assigned again",
            :(f(x) = begin s = 1.0; g = v -> v + s; x[1] > 0 && (s = 2.0); map(g, x) end) =>
                "`s` is assigned again",
            :(f(x) = begin x = map(v -> v / sum(x), x); x end) => "`x` is assigned again",
            :(f(x) = map(begin s = 1.0; v -> v + s end, begin s = 2.0; x end)) => "another operand",
            # Or one that may have no value there.
            :(f(x) = begin x[1] > 0 && (s = 1.0); map(v -> v + s, x) end) => "`s`, which may not",
            :(f(x) = begin g = v -> v > 0 ? g(v - 1) : v; map(g, x) end) => "`g`, which may not",
            # It writes into a value, or leaves Julia's plain scopes.
            :(f(x) = map(v -> (x[1] = v), x)) => "plain names",
            :(f(x) = map(v -> (y = [v]; y .= 1; y), x)) => "plain names",
            :(f(x) = map(v -> begin y::Int = v; y end, x)) => "plain names",
            :(f(x) = map(v -> begin (a, b...) = (v, v); a end, x)) => "plain names",
            :(f(x) = map(v -> begin global y = v; y end, x)) => "`global`",
            :(f(x) = begin local t::Float64; g = v -> v + t; t = 1; map(g, x) end) =>
                "`t`, which may not",
            :(f(x) = begin local t::Float64; t = 1; g = v -> v + t; t = 2; map(g, x) end) =>
                "`t` is assigned again",
            :(f(x) = map(v -> begin y = v; for i in 1:2; y += i end; y end, x)) => "`for`",
            :(f(x) = map(v -> begin y = v; return y end, x)) => "`return`",
            :(f(x) = map((a, (b, c)) -> a, x)) => "not plain names")
        message = refusal(def)
        @test message !== nothing && occursin(reason, message)
    end
    # One name for a `let` block's own local and for a binding next to it, or for
    # a global that a nested function reads.
    @test occursin("`s` is a local of one `let`",
                   refusal(:(f(x) = map(v -> (let; s = v; s end) + s, x)); s = 1.0))
    @test occursin("`s` is a local of one `let`",
                   refusal(:(f(x) = map(v -> (let; s = v; s end) + sum(w -> w + s, x), x))))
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

# A consumer asks for the types of both sides of `===` while it builds a kernel (snag `infer-the-type-o-07d9806e`).
@testset "the type that Julia infers for an expression" begin
    number, vector = Float64, Vector{Float64}
    part = Union{number,vector}
    @test expression_type(:(p[1]), (; p = Tuple{part,part}); mod = Provider) === part
    late = :(let s = u, t = u
        late = () -> (s = a; t = w; nothing)
        late()
        s === t
    end)
    @test expression_type(late, (; u = number, a = vector, w = vector); mod = Provider) === Bool
    @test expression_type(:(mean(x)), (; x = vector); mod = Provider) === number     # the module's own, and not `Statistics.mean`
    ran = Ref(false)
    @test expression_type(:(ran[] = true), (; ran = typeof(ran)); mod = Provider) === Bool
    @test !ran[]
end

end
