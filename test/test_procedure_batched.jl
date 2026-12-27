module ProcedureBatchedTests

# `batched(procedure; at_once)`: a call made once for all items of a batch.

using ReactiveKernels
using ReactiveKernels.Procedures
using Test
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

const P = ReactiveKernels.Procedures
const V, M = Vector{Float64}, Matrix{Float64}

function compiled(p; externals = (;))
    f = Core.eval(Module(:ProcedureBatchedScope), julia_function(p))
    fs = callables(p; externals)
    (arguments...) -> Base.invokelatest(f, fs, arguments...)
end
# What a batch takes: `given` by name, and for every array that is written, one
# that shows when an entry is read before that.
unwritten(T, height, items) = T <: Matrix ? fill(NaN, height, items) : T <: Vector{Float64} ? fill(NaN, items) : zeros(eltype(T), items)
batch_inputs(b, given, height, items) = [get(() -> unwritten(type_of(b, n), height, items), given, n) for n in b.inputs]
occurrences(text, part) = count(part, text)
# Whether a loop over the items of a batch calls `callee`.
in_item_loop(callee, block, inside = false) = any(block) do s
    s isa Call && return inside && s.callee === callee
    any(inner -> in_item_loop(callee, inner, inside || s isa Repeat && s.count === :items), P.blocks(s))
end

# A regression with its data: the value and the slope for one vector of
# coefficients, and for one in each column.
const X, Y = [1.0 0.2; 0.5 -1.0; -0.3 0.8; 2.0 0.1], [0.7, -0.2, 0.4, 1.5]
@kernel fit(q::Vector{Float64}, X::Matrix{Float64}, y::Vector{Float64}) = begin
    rest = y .- X * q
    value = -sum(rest .* rest) / 2
    slope = transpose(X) * rest
end
@kernel fits(Q::Matrix{Float64}, X::Matrix{Float64}, y::Vector{Float64}) = begin
    rests = y .- X * Q
    values = vec(sum(rests .* rests; dims = 1)) ./ -2
    slopes = transpose(X) * rests
end
@kernel moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y = x .+ h .* v
end
@kernel halved(h::Float64) = begin
    half = h / 2
end
@kernel energy(value::Float64, p::Vector{Float64}) = begin
    total = value - sum(p .* p) / 2
end
@kernel larger(a::Float64, b::Float64) = begin
    above = a > b
end
# A trajectory and its decision: the start and its energy are kept across the calls.
function trajectory(fit, data, inputs)
    move, sum_up = KernelCallee(moved), KernelCallee(energy)
    ask = Call((:value, :g), fit, (:q, data...))
    Procedure(:trajectory; inputs = [:q => V, :p => V, :h => Float64, :steps => Int, :level => Float64, inputs...], outputs = (:q, :value, :accepted), body = [
        Call(:half, KernelCallee(halved), :h), Assign(:start, :q), ask, Call(:before, sum_up, (:value, :p)), Assign(:first, :value),
        Repeat(:steps, [Call(:p, move, (:p, :g, :half)), Call(:q, move, (:q, :p, :h)), ask, Call(:p, move, (:p, :g, :half))]),
        Call(:after, sum_up, (:value, :p)), Call(:after, KernelCallee(@kernel(plus(a::Float64, b::Float64) = begin c = a + b end)), (:after, :level)),
        Call(:accepted, KernelCallee(larger), (:after, :before)), If(:accepted, P.Step[], Assign((:q, :value), (:start, :first)))])
end
const DATA = (; X, y = Y)
const BOUND = trajectory(KernelCallee(fit; want = (:value, :slope), bound = DATA, name = :fit), (), ())
const TAKEN = trajectory(KernelCallee(fit; want = (:value, :slope), name = :fit), (:X, :y), (:X => M, :y => V))
const Q, MOMENTA, LEVELS = [0.1 -0.4 1.2; 0.3 0.6 -0.9], [1.0 -0.5 0.2; 0.4 0.9 -1.1], [0.0, 1.0, -30.0]

@testset "a model with its data is called once for all items" begin
    all_bound = KernelCallee(fits; want = (:values, :slopes), bound = DATA, name = :fits)
    all_taken = KernelCallee(fits; want = (:values, :slopes), name = :fits)
    one_by_one = Mapped(KernelCallee(fit; want = (:value, :slope), bound = DATA, name = :fit); mapped = (true,))
    for (p, whole, callee, data) in ((BOUND, (:h, :steps), all_bound, ()), (BOUND, (:h, :steps), one_by_one, ()),
            (TAKEN, (:h, :steps, :X, :y), all_taken, (X, Y)))
        b = batched(p; whole, at_once = (; fit = callee))
        # The text has the one call where the method has it, outside the loops over the items.
        k = findfirst(c -> c === callee, callees(b))
        text = string(Base.remove_linenums!(julia_function(b)))
        @test occurrences(text, "(callees[$k])(") == 2 && !in_item_loop(callee, b.body)
        @test !any(c -> callee_name(c) === :fit, callees(b))
        # What is the same for all items is computed once.
        @test first(b.body) isa Call && callee_name(first(b.body).callee) === :half
        for steps in (0, 1, 4)
            each = [interpret(p, Q[:, k], MOMENTA[:, k], 0.3, steps, LEVELS[k], data...) for k in 1:3]
            given = Dict{Symbol,Any}(:items => 3, :q_all => Q, :p_all => MOMENTA, :h => 0.3, :steps => steps, :level_all => LEVELS, :X => X, :y => Y)
            for q in (b, update_in_place(b)), run in ((a...) -> interpret(q, a...), compiled(q), prepare(KernelSpec(q)))
                r = run(deepcopy(batch_inputs(q, given, 2, 3))...)
                @test r.q ≈ reduce(hcat, (e.q for e in each)) && r.value ≈ [e.value for e in each] && r.accepted == [e.accepted for e in each]
            end
            steps == 4 && @test any(e -> e.accepted, each) && !all(e -> e.accepted, each)
        end
    end
end

@testset "in JAX the model is one call beside the maps over the items" begin
    whole = (:h, :steps, :X, :y)
    b = batched(TAKEN; whole, at_once = (; fit = KernelCallee(fits; want = (:values, :slopes), name = :fits)))
    source = jax_source(b)
    text = source.text[findfirst("def trajectory_batched(", source.text)[1]:end]
    @test occurrences(text, "= fits(q_all, X, y)") == 2 && occurrences(text, "jax.vmap(") == 5
    if rk_jax_available()
        each = [interpret(TAKEN, Q[:, k], MOMENTA[:, k], 0.3, 4, LEVELS[k], X, Y) for k in 1:3]
        given = Dict{Symbol,Any}(:items => 3, :q_all => Q, :p_all => MOMENTA, :h => 0.3, :steps => 4, :level_all => LEVELS, :X => X, :y => Y)
        path = joinpath(mktempdir(), "batched.py")
        arguments = join((n === :items ? "3" : _rk_py_input(a) for (n, a) in zip(b.inputs, batch_inputs(b, given, 2, 3))), ", ")
        write(path, source.text, "\n\nf = jax.jit(trajectory_batched, static_argnames=('items',))\n",
            "error, (q, value, accepted) = checkify.checkify(f)(", arguments, ")\nerror.throw()\n",
            "assert np.allclose(q, ", _rk_py(reduce(hcat, (e.q for e in each))), ", rtol=1e-12)\n",
            "assert np.allclose(value, ", _rk_py([e.value for e in each]), ", rtol=1e-12)\n",
            "assert accepted.tolist() == ", _rk_py([e.accepted for e in each]), "\n")
        @test success(pipeline(`$RK_JAX_PYTHON $path`; stdout, stderr))
    else
        @test_skip "no Python with JAX"
    end
end

@testset "what cannot be called at once is refused" begin
    fits_all = External(:fits; inputs = (M,), outputs = (V, M))
    refused(message, p; arguments...) = @test_throws message batched(p; arguments...)
    refused("`steps` differs between items. Name the inputs it comes from in `whole`, or cut at the call", BOUND; whole = :h, at_once = (; fit = fits_all))
    refused("`at_once` names `model`, and no callee has that name; it calls `half`, `fit`", BOUND; whole = :steps, at_once = (; model = fits_all))
    refused("`at_once` gives `fit` a Int64, which is no callee", BOUND; whole = :steps, at_once = (; fit = 3))
    refused("the open call `fits` takes", TAKEN; whole = (:steps, :X, :y), at_once = (; fit = fits_all))
    # The items that go on differ, but the calls outside of that branch do not.
    ask = External(:ask; inputs = (Float64,), outputs = (Float64,))
    asks = External(:asks; inputs = (V,), outputs = (V,))
    p = Procedure(:some; inputs = [:x => Float64, :go => Bool], outputs = :x, body = [Call(:x, ask, :x), If(:go, [Call(:x, ask, :x)])])
    refused("`if go` is around a call made for all items at once, and `go` differs", p; at_once = (; ask = asks))
    @test interpret(batched(p; whole = :go, at_once = (; ask = asks)), 2, [1.0, 2.0], true; externals = (; asks = x -> 2x)) == [4.0, 8.0]
    # A call for all items can be cut, after the batch as before it.
    c = cut_at(batched(p; whole = :go, at_once = (; ask = asks)), :asks)
    shapes = Ref(Any[])
    @test run_cut((a...) -> interpret(c.procedure, a...), c, x -> (push!(shapes[], size(x)); 2x), 2, [1.0, 2.0], true) == [4.0, 8.0]
    @test shapes[] == [(2,), (2,)]
end

@testset "one name for a value of each item and for one of all" begin
    F, step = Float64, P.Step
    ask, asks = External(:ask; inputs = (F,), outputs = (F,)), External(:asks; inputs = (V,), outputs = (V,))
    f(name, g; outputs = 1) = FunctionCallee(name, g; outputs)
    inc, mix, both = f(:inc, h -> h + 1), f(:mix, (a, b) -> a + 2b), f(:both, h -> (h, 100h); outputs = 2)
    more, rounds = f(:more, (a, b) -> a > b), f(:rounds, h -> ceil(Int, 1 / h))
    externals = (; ask = x -> 10x, asks = x -> 10x)
    # Runs both, and the batch after it was cut at the call.
    function same(body; outputs = :x, extra = ())
        p = Procedure(:shared; inputs = [:x => F, :m => Int, :h => F, :n => Int, :fast => Bool], outputs, body)
        b = batched(p; whole = (:h, :n, :fast), at_once = (; ask = asks))
        c = cut_at(b, :asks)
        all(Iterators.product((0, 2), (false, true))) do (n, fast)
            each = [interpret(p, x, m, 0.4, n, fast; externals) for (x, m) in ((1.0, 1), (2.0, 3))]
            expected = each[1] isa NamedTuple ? NamedTuple{keys(each[1])}(Tuple([e[k] for e in each] for k in keys(each[1]))) : each
            given = (2, [1.0, 2.0], [1, 3], 0.4, n, fast, extra...)
            interpret(b, given...; externals) == expected && interpret(update_in_place(b), given...; externals) == expected &&
                run_cut((a...) -> interpret(c.procedure, a...), c, externals.asks, given...) == expected
        end
    end
    # A second result that nobody reads, in a branch, under the name of a later value.
    @test same([If(:fast, [Call((:rate, :info), both, :h), Call(:x, mix, (:x, :rate))], [Call((:rate, :info), both, :h), Call(:x, mix, (:x, :h))]),
        Call(:info, inc, :h), Call(:x, mix, (:x, :info)), Call(:x, ask, :x)])
    # A value of all items, then one inside a loop that every item runs.
    @test same([Call(:x, ask, :x), Call(:r, inc, :h), Call(:x, mix, (:x, :r)),
        Repeat(:n, [Call(:r, mix, (:h, :h)), Call(:x, mix, (:x, :r))]), Call(:x, ask, :x)])
    # The index of a loop around the call and of a loop that differs; a test likewise.
    @test same([Repeat(:n, [Call(:x, ask, :x)]; index = :k), Repeat(:m, [Call(:x, inc, :x)]; index = :k)])
    @test same([Call(:up, more, (:h, :h)), If(:up, step[], [Call(:x, ask, :x)]), Call(:up, more, (:x, :h)), If(:up, [Call(:x, inc, :x)])])
    # A count that is the same for all, and a result.
    @test same([Call(:k, rounds, :h), Repeat(:k, [Call(:x, ask, :x)])]; outputs = (:x, :k), extra = ([0, 0],))
    # A count of each item, then under the same name one of all that is returned.
    @test same([Call(:x, f(:add, (a, b) -> a + b), (:x, :m)), Call(:m, rounds, :h), Repeat(:m, [Call(:x, ask, :x)])]; outputs = (:x, :m))
end

@testset "a value that is only reserved may be handed on" begin
    step = P.Step
    plus = FunctionCallee(:plus, (a, b) -> a .+ 2 .* b)
    for (T, Ts, xs, blank) in ((Float64, V, [1.0, 2.0], [NaN, NaN]), (V, M, [1.0 2; 3 4], fill(NaN, 2, 2)))
        ask, asks = External(:ask; inputs = (T,), outputs = (T,)), External(:asks; inputs = (Ts,), outputs = (Ts,))
        externals = (; ask = x -> 10x, asks = x -> 10x)
        item(a, k) = T === V ? a[:, k] : a[k]
        handed = Dict(
            "by an assignment" => step[Assign(:last, :k)],
            "by two assignments" => step[Assign(:mid, :k), Assign(:last, :mid)],
            "by a loop" => step[Reserve(:last; like = :x), Repeat(:n, [Assign((:last, :mid), (:mid, :k))])],
            "by one arm of a branch" => step[If(:go, [Assign(:last, :k)], [Assign(:last, :x)])])
        @testset "$T, $how" for (how, steps) in handed
            mid = how == "by a loop" ? step[Reserve(:mid; like = :x)] : step[]
            # Only an item that has written `last` reads it.
            p = Procedure(:handed; inputs = [:x => T, :up => Bool, :n => Int, :go => Bool], outputs = :x, body = step[
                Reserve(:k; like = :x); mid; steps; If(:up, [Assign(:last, :x)]); Call(:x, ask, :x); If(:up, [Call(:x, plus, (:x, :last))])])
            b = batched(p; whole = (:n, :go), at_once = (; ask = asks))
            for q in (b, update_in_place(b)), n in 0:3, go in (false, true)
                given = Dict{Symbol,Any}(:items => 2, :x_all => copy(xs), :up_all => [false, true], :n => n, :go => go)
                r = interpret(q, (get(() -> copy(blank), given, name) for name in q.inputs)...; externals)
                @test all(k -> item(r, k) == interpret(p, item(xs, k), k == 2, n, go; externals), 1:2)
                f = Core.eval(Module(:Printed), julia_function(q))
                printed = Base.invokelatest(f, callables(q; externals), (get(() -> copy(blank), given, name) for name in q.inputs)...)
                @test isequal(printed, r)
            end
        end
        # The same for all items, and a result that may have no value.
        p = Procedure(:returned; inputs = [:x => T, :h => T, :go => Bool], outputs = (:x, :last), body = [
            Reserve(:k; like = :h), If(:go, [Assign(:k, :h)]), Assign(:last, :k), Call(:x, ask, :x)])
        b = batched(p; whole = (:h, :go), at_once = (; ask = asks))
        @test interpret(b, 2, xs, item(xs, 1), true, copy(blank); externals).last == (T === V ? [1.0 1; 3 3] : [1.0, 1.0])
        @test interpret(b, 2, xs, item(xs, 1), false, copy(blank); externals).x == 10xs
    end
end

@testset "without calls made at once an item runs all steps itself" begin
    zeros_of = FunctionCallee(:zeros_of, (h, n) -> zeros(h, n))
    p = Procedure(:table; inputs = [:x => V, :h => Int, :n => Int], outputs = :path, body = [Call(:path, zeros_of, (:h, :n)),
        Repeat(:n, [ReplaceSlice(:path, :path, :k, :x; dimension = 2)]; index = :k)])
    b = batched(p; whole = (:h, :n))
    @test only(b.body) isa Repeat && isempty(slice_copies(update_in_place(b)))
    @test interpret(b, 2, [1.0 2; 3 4], 2, 3, zeros(2, 3, 2)) == cat(repeat([1.0, 3], 1, 3), repeat([2.0, 4], 1, 3); dims = 3)
end

# Random methods whose calls of `ask` stand in branches and loops that are the
# same for all items, among others that are not.
module RandomBatches
using ReactiveKernels.Procedures
const S = Procedures.Step
next(state) = (state[] = (state[] * 6364136223846793005 + 1442695040888963407) % UInt64; Int(state[] >> 33))
pick(state, choices) = choices[next(state) % length(choices) + 1]
const ask = External(:ask; inputs = (Float64,), outputs = (Float64,))
const asks = External(:asks; inputs = (Vector{Float64},), outputs = (Vector{Float64},))
call(out, f, args...) = Call(out, FunctionCallee(nameof(f), f), args)
mix(a, b) = sin(a + 2b) + 0.1
above(a, b) = a > b
next_count(n) = mod(n, 3)
const OWN, SAME = (:a, :b, :c), (:u, :v)
block(s, depth, asking) = S[t for _ in 1:next(s) % 3 + 1 for t in step(s, depth, asking)]
# A value that some items reserve only, handed on over a call, and read by the others.
handed_on(s, x, y, asking) = S[call(:has, above, x, y), Reserve(:kept; like = x), If(:has, [call(:kept, mix, x, y)]),
    Assign(:held, :kept), (asking ? [Call(y, ask, y)] : S[])..., If(:has, [Assign(x, :held)])]
function step(s, depth, asking)
    kind, x, y, u = next(s) % (depth > 0 ? 14 : 8), pick(s, OWN), pick(s, OWN), pick(s, SAME)
    kind <= 1 ? (asking ? [Call(x, ask, pick(s, (y, y, y, u)))] : [call(x, mix, y, x)]) :
    kind == 2 ? [call(x, mix, x, pick(s, (y, u)))] :
    kind == 3 ? [Assign([x, y == x ? :d : y], [y, x])] :
    kind == 4 ? (asking ? [call(:u, mix, u, u)] : [Literal(x, 0.25)]) :
    kind == 5 ? handed_on(s, x, y, asking) :
    kind == 6 ? [Assign(x, u)] :
    kind == 7 ? (asking ? [call(:n, next_count, :n)] : [call(x, mix, x, x)]) :
    # The same for all items, as long as nothing around it differs.
    kind <= 9 && asking ? [If(:go, block(s, depth - 1, true), next(s) % 2 == 0 ? S[] : block(s, depth - 1, true))] :
    kind <= 11 && asking ? [Repeat(:n, block(s, depth - 1, true); index = pick(s, (nothing, :k)))] :
    # Another number of passes or another arm for every item.
    kind == 12 ? [Repeat(:m, block(s, depth - 1, false))] :
    [call(:up, above, x, y), If(:up, block(s, depth - 1, false), block(s, depth - 1, false))]
end
function program(seed)
    s = Ref(UInt64(seed))
    foreach(_ -> next(s), 1:3)
    Procedure(Symbol(:random_, seed); inputs = [:a => Float64, :b => Float64, :m => Int, :u0 => Float64, :v => Float64, :n0 => Int, :go => Bool],
        outputs = isodd(seed) ? (:a, :b, :c, :u) : (:a, :b, :c), types = (; d = Float64),
        body = S[Assign((:u, :n, :c, :d), (:u0, :n0, :a, :b)); block(s, 3, true); block(s, 3, true); Call(:c, ask, :c)])
end
end

@testset "random methods called at once give what each item gives" begin
    ran, calls = 0, Ref(0)
    a, b, m = [0.3, -1.1, 0.8, 0.0], [-0.7, 0.2, 0.9, 1.5], [2, 0, 1, 3]
    one(x) = cos(3x) + 0.1
    asks(x::Vector) = (calls[] += 1; one.(x))
    # The one call that is the same for all items is `ask` itself.
    ask(x) = (calls[] += 1; one(x))
    for seed in 1:300
        p = RandomBatches.program(seed)
        batch = batched(p; whole = (:u0, :v, :n0, :go), at_once = (; ask = RandomBatches.asks))
        ran += all(Iterators.product((0, 1, 2), (false, true))) do (n, go)
            calls[] = 0
            each = [interpret(p, a[k], b[k], m[k], 0.4, 0.6, n, go; externals = (; ask)) for k in 1:4]
            expected = calls[]
            given = Dict{Symbol,Any}(:items => 4, :a_all => a, :b_all => b, :m_all => m, :u0 => 0.4, :v => 0.6, :n0 => n, :go => go)
            all((batch, update_in_place(batch))) do q
                calls[] = 0
                r = interpret(q, batch_inputs(q, given, 0, 4)...; externals = (; ask, asks))
                4calls[] == expected && all(name -> isequal(r[name], [e[name] for e in each]), keys(r))
            end
        end
    end
    @test ran == 300
end

end
