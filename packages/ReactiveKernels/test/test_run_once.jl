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
@kernel with_closure(x::Vector{Float64}, s::Float64) = begin
    v = map(t -> t > s ? t : s, x)
    total::Float64 = sum(v)
end
@kernel with_choice(x::Vector{Float64}, flag::Bool) = begin
    v = flag ? sqrt.(x) : abs.(x)
    total::Float64 = sum(v)
end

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
            ("a choice", with_choice, (:v, :total), (X, true)))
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
    # Two loops with a name of their own in common stay in the body.
    for (kernel, args) in ((with_loops, (X,)), (with_closure, (X, 0.5)))
        k = prepare(kernel; want = :total)
        @test isequal(once(k, args...), k(args...))
    end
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

@testset "the errors of an ordinary call" begin
    k = prepare(with_choice; want = :total)
    typed = prepare(with_choice; want = :total, exemplars = (X, true))
    for (kernel, args) in ((k, (X,)), (k, (X, true, 1)), (k, (-X, true)), (typed, (Float32.(X), true)))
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
