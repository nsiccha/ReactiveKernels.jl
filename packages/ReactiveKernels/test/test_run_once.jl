# A program that is called once is interpreted (`_call_once`, run_once.jl): the
# value and the errors of an ordinary call, and no code compiled for the body.
# The operations the body calls are compiled as always. A loop is a function of
# its own, interpreted for few cells and compiled for many.
module RunOnceTests
using ReactiveKernels, Test
const RK = ReactiveKernels

# Many different steps, none of them conditional: the shape of a model's values.
const STEPS = 60
const FUNCTIONS = (:sin, :cos, :tanh, :exp, :abs2)
let body = Expr(:block)
    for i in 1:STEPS
        f, g = FUNCTIONS[mod1(i, 5)], FUNCTIONS[mod1(i ÷ 5, 5)]
        before = i == 1 ? :x : Symbol(:v, i - 1)
        push!(body.args, :($(Symbol(:v, i)) = $f.($before) .+ $(i / 10) .* $g.(x)))
    end
    push!(body.args, :(total::Float64 = sum($(Symbol(:v, STEPS)))))
    eval(:(@kernel $(Expr(:(=), :(many_steps(x::Vector{Float64})), body))))
end
@kernel with_plates(x::Vector{Float64}, y::Vector{Float64}, s::Float64) = begin
    m = x .* s
    q = plate(m, y) do a, b
        cell::Float64 = -0.5 * abs2(a - b) - log(s)
        cell
    end
    total::Float64 = sum(q)
end
@kernel with_scan(x::Vector{Float64}, rho::Float64) = begin
    e = scan(x; init = 0.0) do last, xi
        next = rho * last + xi
        (next, next)
    end
    total::Float64 = sum(abs2.(e))
end
@kernel with_loops(x::Vector{Float64}) = begin
    a::Float64 = begin
        acc = 0.0
        for k in eachindex(x)
            acc += x[k]^2
        end
        acc
    end
    b::Float64 = begin
        most = x[1]
        for k in eachindex(x)
            most = max(most, x[k])
        end
        most
    end
    total::Float64 = a + b
end
# Loops that stand in an expression: a generator's `sum` over a range is one, and
# so is every loop of a recipe, whose source stands in a `let`.
@kernel with_sums(x::Vector{Float64}, w::Vector{Float64}, n::Int) = begin
    alone::Float64 = sum(x[t] * w[n - t + 1] for t in 1:n)
    inside::Float64 = 2.0 * exp(-sum(x[t] for t in 1:n)) + n
    guarded::Float64 = sum(x[t]^2 for t in 1:n if x[t] > 0.5; init = 1.0)
    nested::Float64 = sum(sum(x[i] * w[j] for j in 1:i) for i in 1:n)
    named::Float64 = sum(x[n] for n in 1:n)          # the parameter's name
    chosen::Float64 = n > 3 && sum(w[t] for t in 1:n) > 0 ? sum(abs(w[t]) for t in 1:n) : 0.0
    parts = (n = sum(x[t] for t in 1:n), more = [sum(w[t] for t in 1:n), alone])
    total::Float64 = alone + inside + guarded + nested + named + chosen + parts.n + sum(parts.more)
end
@kernel with_statements(x::Vector{Float64}, n::Int) = begin
    narrow = begin
        acc::Float32 = 0
        for k in eachindex(x)
            acc += x[k] / 3
        end
        acc
    end
    counted::Float64 = begin
        i = 0
        acc = 1.0
        while i < n
            i += 1
            acc *= x[i]
        end
        acc + i
    end
    scoped::Float64 = let acc = 0.0, m = 2
        last = 1.0
        for i in 1:n
            last *= 0.5
            acc += m * x[i] * last
        end
        acc + last
    end
    total::Float64 = narrow + counted + scoped
end
@kernel with_end(x::Vector{Float64}) = begin
    last::Float64 = x[sum(1 for t in 1:end)]
end
@kernel with_closure(x::Vector{Float64}, s::Float64) = begin
    v = map(t -> t > s ? t : s, x)
    total::Float64 = sum(v)
end
@kernel with_choice(x::Vector{Float64}, flag::Bool) = begin
    v = flag ? sqrt.(x) : abs.(x)
    total::Float64 = sum(v)
end
@kernel first_pair(x) = begin
    value::Int = begin
        s = 0
        for t in x
            s = t[1] + t[2]
            break
        end
        s
    end
    return value
end

# HasLength promises a length, but reading it can have an effect.
struct OnePair
    queries::Base.RefValue{Int}
end
Base.length(it::OnePair) = (it.queries[] += 1; 1)
Base.iterate(::OnePair) = ((1, 1), nothing)
Base.iterate(::OnePair, ::Nothing) = nothing

X = collect(range(0.1, 2.0; length = 17))
Y = cos.(X)
# Whether Julia compiled code for the body of `k`, a kernel or a plate's call: it
# is inlined into the call. Inference alone leaves an entry without code.
function compiled(k)
    for m in (methods(k)..., methods(RK._prepared_call)...), mi in Base.specializations(m)
        mi === nothing && continue
        T = Base.unwrap_unionall(mi.specTypes)
        any(P -> P === typeof(k), T.parameters) && isdefined(mi, :cache) || continue
        code = mi.cache
        while true
            code.invoke == C_NULL || return true
            isdefined(code, :next) || break
            code = code.next
        end
    end
    false
end
once(k, args...) = Base.invokelatest(RK._call_once, k, args...)
interpreted(k) = RK._once_program(k.ast) !== nothing

@testset "the value of an ordinary call, without compiling the body: $name" for
        (name, kernel, want, args) in (
            ("many steps", many_steps, :total, (X,)),
            ("every step's value", many_steps, Tuple(Symbol(:v, i) for i in 1:STEPS), (X,)),
            ("plates", with_plates, (:m, :q, :total), (X, Y, 0.7)),
            ("a scan", with_scan, (:e, :total), (X, 0.4)),
            ("a choice", with_choice, (:v, :total), (X, true)),
            ("two loops", with_loops, (:a, :b, :total), (X,)),
            ("generated sums", with_sums, (:alone, :inside, :guarded, :nested, :named, :chosen,
                                           :parts, :total), (X, Y, 9)),
            ("sums without a term", with_sums, (:guarded, :chosen), (X, Y, 0)),
            ("typed and updated names", with_statements,
             (:narrow, :counted, :scoped, :total), (X, 9)))
    k = prepare(kernel; want)
    @test interpreted(k)
    value = once(k, args...)
    @test !compiled(k)
    expected = k(args...)
    @test compiled(k)          # the check itself sees a compiled body
    @test isequal(value, expected)
    @test typeof(value) === typeof(expected)
    @test isequal(once(k, args...), expected)
end

@testset "a loop is compiled as a function of its own" begin
    k = prepare(with_closure; want = :total)
    @test isequal(once(k, X, 0.5), k(X, 0.5))
    f, block, sym = :function, :block, Symbol
    loop(name) = :(for i in 1:n; t = i * x; $name = $name + t; end)
    apart(body, params...) = RK._loops_apart(Expr(f, Expr(:tuple, params...), body))
    programs(node) = node isa RK._PlateProgram ? 1 : node isa Expr ? sum(programs, node.args; init = 0) : 0
    left(ast) = RK._repeats(ast.args[2])
    # The names a loop reads and assigns are assigned before it.
    ast = apart(:(begin s = 0.0; $(loop(:s)); return s; end), :n, :x)
    @test programs(ast) == 1 && !left(ast)
    @test RK._run_once(RK._once_program(ast), 10, 2.0) === 110.0
    # `s` is assigned in one arm only, `t` is assigned after the loop.
    @test left(apart(:(begin if x > 0; s = 0.0; end; $(loop(:s)); return s; end), :n, :x))
    @test left(apart(:(begin s = 0.0; $(loop(:s)); t = s; return t; end), :n, :x))
    # A loop that returns from the body, and one that rebinds a parameter.
    @test left(apart(:(begin for i in 1:n; i > x && return i; end; return 0; end), :n, :x))
    @test left(apart(:(begin for i in 1:n; x = x + i; end; return x; end), :n, :x))
    @test RK._once_program(Expr(f, Expr(:tuple, :n), :(begin return map(i -> i + n, 1:n); end))) === nothing

    # The program with its loops apart computes what the whole one does, errors
    # included.
    function agrees(body, params, args...)
        ast = Expr(f, Expr(:tuple, params...), body)
        attempt(call) = try call() catch err; typeof(err) end
        @test !left(RK._loops_apart(ast))
        value = attempt(() -> RK._run_once(RK._once_program(ast), args...))
        @test isequal(value, attempt(() -> Base.invokelatest(RK.compile(ast), args...)))
        value
    end
    # Two loops with names of their own in common, one that runs over a name of
    # the body, and one whose name a later statement assigns.
    @test agrees(:(begin a = 0; $(loop(:a)); b = 0; $(loop(:b)); return (a, b); end), (:n, :x), 3, 2) == (12, 12)
    @test agrees(:(begin a = 0; for x in 1:x; a = a + x; end; return (a, x); end), (:x,), 3) == (6, 3)
    @test agrees(:(begin a = 0; for i in 1:n; a = a + i; end; i = 5; return (a, i); end), (:n,), 3) == (6, 5)
    # A loop is worth `nothing`.
    @test agrees(:(begin s = 0; v = begin $(loop(:s)); end; return (v, s); end), (:n, :x), 3, 2) == (nothing, 12)
    # A variable keeps its declared type in the loop.
    halves(s) = :(begin $s; for i in 1:n; s += 0.5; end; return s; end)
    @test agrees(halves(:(s::Float32 = 0)), (:n,), 3) === 1.5f0
    for declared in (:(s::Int = 0), :(local s::Int = 0))
        @test agrees(halves(declared), (:n,), 2) === InexactError
    end
    @test agrees(halves(:(local s = 0)), (:n,), 2) === 1.0
    @test agrees(:(begin return let s::Int = 0; for i in 1:n; s += 0.5; end; s; end; end), (:n,), 2) === InexactError
    # What a declaration's value reads and assigns belongs to the body.
    @test agrees(:(begin s = 0; $(loop(:s)); local v = s; return v; end), (:n, :x), 3, 2) == 12
    @test agrees(:(begin s = 0; local v::Float64 = begin; $(loop(:s)); 1; end; return (s, v); end), (:n, :x), 3, 2) == (12, 1.0)
    # A `let` hides the names it binds and shares the others.
    @test agrees(:(begin s = 1; r = 0
        v = let s = s + 1, t = s; for i in 1:n; s = s + t; r = r + i; end; u = s; u; end
        return (s, r, v); end), (:n,), 3) == (1, 6, 8)
    # A name that a binding's value introduces may be the `let`'s: it stays.
    ast = Expr(f, Expr(:tuple, :n), :(begin c = 1; s = 0
        v = let m = 2, k = begin; local c = 5; c; end; for i in 1:n; s = s + k * m; end; s; end
        return (c, s, v); end))
    @test left(RK._loops_apart(ast))
    @test Base.invokelatest(RK.compile(ast), 3) == (1, 30, 30)
    # A loop that may not run.
    @test agrees(:(begin return n > 2 && begin; s = 0; $(loop(:s)); s > 3; end; end), (:n, :x), 1, 2) === false
    # A loop over a variable of the body stays, and so does one in an index that
    # reads the index's `end`.
    @test left(apart(:(begin i = 0; for outer i in 1:n; end; return i; end), :n))
    k = prepare(with_end; want = :last)
    @test !interpreted(k)
    @test once(k, X) === X[end]
end

@testset "a loop is interpreted for few cells and compiled for many" begin
    k = prepare(with_plates; want = (:m, :q))
    for n in (3, 100_000)
        x, y = fill(0.5, n), fill(0.25, n)
        @test isequal(once(k, x, y, 0.7), k(x, y, 0.7))
    end
    # A factor of its own, so that no other loop has compiled this one. (`rand`
    # starts from the same seed in every test set.)
    factor = Float64(time_ns())
    plate = RK._once_plate(RK._PlateProgram(
        :(function (x, out) for i in eachindex(x); out[i] = $factor * x[i]; end; nothing end)))
    for (x, many) in ((ones(10), false), (ones(100_000), true))
        out = similar(x)
        @test Base.invokelatest(plate, x, out) === nothing
        @test out == factor .* x
        @test compiled(plate.compiled) == many
    end
    # An iterator without a length, and one that a condition guards.
    plates = [RK._once_plate(RK._PlateProgram(f)) for f in (
        :(function (x) s = 0.0; for v in $(xs -> Iterators.filter(>(1), xs))(x); s += v; end; return s; end),
        :(function (x) s = 0.0; if x !== nothing; for i in eachindex(x); s += x[i]; end; end; return s; end))]
    @test Base.invokelatest(plates[1], [1.0, 2.0, 3.0]) === 5.0
    @test Base.invokelatest(plates[2], [1.0, 2.0]) === 3.0
    @test Base.invokelatest(plates[2], nothing) === 0.0
    # A range whose length is no `Int`.
    total = RK._once_plate(RK._PlateProgram(
        :(function (n) s = 0; for i in 1:n; s += 1; end; return s; end)))
    for n in (3, UInt(3), big(3), Int128(3))
        @test Base.invokelatest(total, n) === 3
    end
    # What an author's function gives a loop to run over is computed once.
    asked = Ref(0)
    given = x -> (asked[] += 1; x)
    drawn = RK._once_plate(RK._PlateProgram(
        :(function (x) s = 0.0; for v in $given(x); s += v; end; return s; end)))
    @test Base.invokelatest(drawn, [1.0, 2.0]) === 3.0
    @test asked[] == 1
    # A loop in a loop, or over what the function computes, is compiled.
    @test RK._loop_operations(:(function (x) for i in x, j in x; f(i, j); end end)) === nothing
    @test RK._loop_operations(:(function (x) for i in x; for j in x; f(i, j); end; end end)) === nothing
    @test RK._loop_operations(:(function (x) y = g(x); for i in y; f(i); end end)) === nothing
end

@testset "a loop can stop before its iterator's length matters" begin
    small = Iterators.product(1:3, 1:2)
    huge = Iterators.product(1:typemax(Int), 1:2)
    @test typeof(small) === typeof(huge)
    k = prepare(first_pair)
    @test interpreted(k)
    pair = OnePair(Ref(0))
    for (it, expected) in ((small, 2), (huge, 2), (pair, 2), (Iterators.product(1:0, 1:2), 0))
        @test once(k, it) === k(it) === expected
    end
    @test pair.queries[] == 0

    plate = RK._once_plate(RK._PlateProgram(:(function (x, f)
        for t in x
            f(t)
            break
        end
        nothing
    end)))
    @test Base.invokelatest(plate, small, identity) === nothing
    @test !compiled(plate.compiled)
    @test Base.invokelatest(plate, huge, identity) === nothing
    @test compiled(plate.compiled)
    # Even a representable length can overflow when weighted by the body cost.
    @test RK._run_once(plate.operations, 1:typemax(Int), identity) > RK._ONCE_OPERATIONS

    # An overflow in the body itself must reach the caller without a retry.
    calls = Ref(0)
    fail = t -> (calls[] += 1; throw(OverflowError("body")))
    for it in (small, huge)
        calls[] = 0
        @test_throws OverflowError("body") Base.invokelatest(plate, it, fail)
        @test calls[] == 1
    end
end

@testset "the errors of an ordinary call" begin
    k = prepare(with_choice; want = :total)
    typed = prepare(with_choice; want = :total, exemplars = (X, true))
    # Base has no value for a sum without a term.
    empty = prepare(with_sums; want = :alone)
    for (kernel, args) in ((k, (X,)), (k, (X, true, 1)), (k, (-X, true)), (typed, (Float32.(X), true)),
                           (empty, (X, Y, 0)))
        expected = try Base.invokelatest(kernel, args...) catch err; err end
        @test expected isa Exception
        @test_throws typeof(expected) once(kernel, args...)
    end
end

@testset "footprints compile their kernel on the second call" begin
    q = prepare(with_plates; want = (:m, :q))
    expected = partition_footprints_kernel(q)
    first_time = partition_footprints(q, X, Y, 0.7)
    kept = RK._FOOTPRINTS_KERNELS.typed[q].kernel
    @test !compiled(kept)
    @test partition_footprints(q, X, Y, 0.7) == first_time ==
          Base.invokelatest(expected, X, Y, 0.7)
    @test compiled(kept)
    total = prepare(with_plates; want = :total)
    reads = partition_footprint(total, X, Y, 0.7)
    @test !compiled(RK._FOOTPRINT_KERNELS.typed[total].kernel)
    @test partition_footprint(total, X, Y, 0.7) == reads
end
end
