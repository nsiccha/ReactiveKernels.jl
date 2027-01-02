module ProcedureJAXSourceTests

# A method made of kernels as one Python module: `jax_source(procedure)`.

using ReactiveKernels
using ReactiveKernels.Procedures
using Test
include("jax_python.jl")

const V, M = Vector{Float64}, Matrix{Float64}
@kernel target(q::Vector{Float64}, precision::Vector{Float64}) = begin
    gradient = -precision .* q
    value = sum(q .* gradient) / 2
end
@kernel moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y = x .+ h .* v
end
# A table with a given number of columns: a size from an integer input.
@kernel table(x::Vector{Float64}, n::Int) = begin
    columns = zeros(length(x), n)
end
@kernel logarithm(x::Float64) = begin
    y = log(x)
end

const GRADIENT = KernelCallee(target; want = (:value, :gradient), name = :target)
method(gradient, name) = Procedure(name; inputs = [:q => V, :precision => V, :h => Float64, :steps => Int, :room => Int],
    outputs = (:q, :value, :path), body = [
        Call(:path, KernelCallee(table), (:q, :room)), Call((:value, :g), gradient, (:q, :precision)),
        Repeat(:steps, [Call(:q, KernelCallee(moved), (:q, :g, :h)), Call((:value, :g), gradient, (:q, :precision)),
            ReplaceSlice(:path, :path, :k, :q; dimension = 2)]; index = :k)])
const CLOSED = method(GRADIENT, :climb)
const OPEN = method(External(:target; inputs = (V, V), outputs = (Float64, V)), :climb_open)
const CHECKED = Procedure(:checked; inputs = [:x => Float64], outputs = :y, body = [Call(:y, KernelCallee(logarithm), :x)])
const COLUMNS = Procedure(:columns; inputs = [:q => M, :precision => V], outputs = (:values, :gradients),
    body = [Call((:values, :gradients), Mapped(GRADIENT; mapped = (true, false)), (:q, :precision))])

# One running mean per group. A batch observes one value for some groups, and a
# slot that is not selected is padding.
@kernel one_more(count::Int) = begin
    next = count + 1
end
@kernel moved_mean(mean::Vector{Float64}, value::Vector{Float64}, count::Int) = begin
    next = mean .+ (value .- mean) ./ count
end
group_means(independent, name) = Procedure(name;
    inputs = [:mean => M, :count => Vector{Int}, :group => Vector{Int}, :selected => Vector{Bool}, :value => M, :slots => Int],
    outputs = (:mean, :count), body = [Repeat(:slots, [ReadSlice(:go, :selected, :k; dimension = 1), If(:go, [
        ReadSlice(:g, :group, :k; dimension = 1), ReadSlice(:c, :count, :g; dimension = 1), Call(:c, KernelCallee(one_more), :c),
        ReplaceSlice(:count, :count, :g, :c; dimension = 1), ReadSlice(:m, :mean, :g; dimension = 2), ReadSlice(:v, :value, :k; dimension = 2),
        Call(:m, KernelCallee(moved_mean), (:m, :v, :c)), ReplaceSlice(:mean, :mean, :g, :m; dimension = 2)])]; index = :k, independent)])

# Whether a trajectory goes on: `s && turning(…)`, and the same with a kernel
# that checks its argument, and a branch that gives a number.
@kernel apart(p::Vector{Float64}, q::Vector{Float64}) = begin
    onward = sum(p .* q) > 0
end
@kernel rooted(p::Vector{Float64}, q::Vector{Float64}) = begin
    onward = log(sum(p .* q)) > 0
end
@kernel product(p::Vector{Float64}, q::Vector{Float64}) = begin
    total = sum(p .* q)
end
goes_on(name, body, T) = Procedure(name; inputs = [:p => V, :q => V, :first => Bool, :second => Bool, :start => T], outputs = :go,
    body = [Assign(:go, :start); body])
const ONWARD = goes_on(:onward, [If(:first, [Call(:go, KernelCallee(apart), (:p, :q)),
        If(:go, [Assign(:go, :second)])], [Literal(:go, false)])], Bool)
const ROOTED = goes_on(:rooted, [If(:first, [Call(:go, KernelCallee(rooted), (:p, :q))], [Literal(:go, false)])], Bool)
const NUMBER = goes_on(:number, [If(:first, [Call(:go, KernelCallee(product), (:p, :q))])], Float64)

const IN_ORDER, TOGETHER = group_means(false, :in_order), group_means(true, :together)
const BATCHES = (distinct = ([3, 1, 4], [true, true, false]) =>
        ([7.333333333333333 2.0 4.0 4.0; -0.33333333333333337 0.0 -0.75 -1.0], [3, 0, 6, 1]),
    repeated = ([3, 3, 1], [true, true, true]) =>
        ([10.666666666666666 2.0 6.285714285714286 4.0; -0.6666666666666667 0.0 -0.9285714285714286 -1.0], [3, 0, 7, 1]))

# A callee built from an expression has its comprehensions and functions as calls of records. Only
# a kernel made from that callee splices them, and `jax_source` refused those records there, with
# "a derivative region's argument count differs from its source plan" or "constructing a generator
# over this iterator", while the callee alone had its module (snag `jax-procedure-ke-abe4de82`).
@kernel function halves(x)
    result = if x >= 0
        inv(1 + exp(-x))
    else
        e = exp(x)
        e / (1 + e)
    end
    return result
end
@kernel function halves_graph(x::Float64)
    control::Float64 = halves(x)
    slope::Float64 = control * (1 - control)
    return control, slope
end
const halves_rule = scalar_derivative_rule(halves_graph; primal = :control, partials = (; x = :slope), name = :halves_rule)
@kernel ruled(x) = begin
    result = halves_rule(x)
end
const CELLS = [
    :rule_by_index => :([ruled(xs[j]) for j in eachindex(xs)]),
    :rule_by_element => :([ruled(x) for x in xs]),
    :kernel_by_index => :([halves(xs[j]) for j in eachindex(xs)]),
    :kernel_by_element => :([halves(x) for x in xs]),
    :number_by_element => :([2 * x for x in xs]),
    :captured => :([ruled(x) * s + length(xs) for x in xs]),
    :nested => :([sum([ruled(x * v) for v in xs]) + x for x in xs]),
    :mapped => :(map(x -> ruled(x) * s, xs)),
    :in_an_arm => :(s > 0 ? [ruled(x) * s for x in xs] : [2 * x for x in xs])]
# The same of a `@kernel`, whose closures are Julia's own. In a procedure's kernel, a part of a branch
# that holds one was translated as the whole branch. An arm that does not read `s` was refused, with
# "`s` is not defined in module". A condition had the value of the branch: the module took a number
# but zero as true, and gave the wrong arm of `branch_number`.
const BRANCHES = [
    :branch_arms => :(s > 0 ? [ruled(x) * s for x in xs] : [2 * x for x in xs]),
    :branch_one_arm => :(s > 0 ? [ruled(x) for x in xs] : xs),
    :branch_nested => :(s > 1 ? [x * s for x in xs] : s > 0 ? xs .+ s : [halves(x) for x in xs]),
    :branch_mapped => :(s > 0 ? map(x -> ruled(x) * s, xs) : xs),
    :branch_condition => :(sum(x * x for x in xs; init = 0.0) > s ? xs .* s : xs)]
definition(name, body) = :($name(xs::Vector{Float64}, s::Float64) = begin
    out = $body
    total = sum(out .* out) + 0.5 * sum(out)
    return total
end)
function spliced(name, callee)
    (callee, :total), (KernelSpec(Procedure(name; inputs = [:xs => V, :s => Float64], outputs = :total,
        body = [Call(:total, KernelCallee(callee; want = :total), (:xs, :s))])), :result)
end
@kernel branch_number(xs::Vector{Float64}, s::Float64) = begin
    k = sum(x * x for x in xs; init = 0.0) > 4 * s ? s : 2 * s + 1
    total = sum(k .* xs) + k
    return total
end
const CALLEES = [[name => KernelSpec(definition(name, body); mod = @__MODULE__) for (name, body) in CELLS];
                 [name => Core.eval(@__MODULE__, :(@kernel $(definition(name, body)))) for (name, body) in BRANCHES];
                 [:branch_number => branch_number]]
@testset "a callee with comprehensions: $part" for (part, data) in (("plain", ()), ("prepared", (:s,)))
    cases = [(; name = "$name, $form, $(length(xs)) entries, s = $s", kernel, args = (xs, s), have = (:xs, :s), data, want, grad = !isempty(xs))
             for (name, callee) in CALLEES for (form, (kernel, want)) in zip(("callee", "procedure"), spliced(name, callee))
             for (xs, s) in (([0.3, -1.2, 2.0], 1.5), ([-0.4], -0.5), (Float64[], 1.5))]
    rk_jax_test_cases(cases)
end

@testset "slots of a batch, some of them padding" begin
    start = ([1.0 2.0 3.0 4.0; 0.5 0.0 -0.5 -1.0], [2, 0, 5, 1])
    value = [9.0 20.0 30.0; -2.0 -2.0 -3.0]
    for ((group, selected), expected) in BATCHES
        @test all(values(interpret(IN_ORDER, start..., group, selected, value, 3)) .≈ expected)
    end
    (group, selected), expected = BATCHES.distinct
    @test all(values(interpret(TOGETHER, start..., group, selected, value, 3)) .≈ expected)
    # Together they are one map, and one write for each array.
    ordered, together = string(jax_source(IN_ORDER; static = :slots)), string(jax_source(TOGETHER; static = :slots))
    @test occursin("fori_loop", ordered) && !occursin("jax.vmap(", ordered)
    @test !occursin("fori_loop", together) && count("jax.vmap(", together) == 1
    @test count("= _replace_some_slices(", together) == 2
end

@testset "a truth value is selected, not branched on" begin
    onward, rooted, number = jax_source(ONWARD), jax_source(ROOTED), jax_source(NUMBER)
    @test count("jnp.where(first, when_first(", onward.text) == 1 && !occursin("jax.lax.cond(first", onward.text)
    # A kernel that may fail, and a result a gradient passes through, stay branches.
    @test occursin("jax.lax.cond(first", rooted.text) && occursin("jax.lax.cond(first", number.text)
    @test !jax_has_checks(onward) && jax_has_checks(rooted) && !jax_has_checks(number)
    # So does an open call: nothing is known of it.
    open = goes_on(:open, [If(:first, [Call(:go, External(:ask; inputs = (V,), outputs = (Bool,)), :p)])], Bool)
    @test occursin("jax.lax.cond(first", jax_source(open).text)
end

# A length that one kernel reads from an array and a later step takes a size from.
@kernel count_of(x::Vector{Float64}) = begin
    n = length(x)
end
@kernel none_yet(n::Int) = begin
    mask = fill(false, n)
end
@kernel halved(n::Int) = begin
    half = div(n, 2)
end
@kernel shape_of(x::Matrix{Float64}, extra::Int) = begin
    rows = size(x, 1)
    cells = rows * size(x, 2) + extra
    total = sum(x)
end
@kernel positive(x::Vector{Float64}) = begin
    n = count(x .> 0)
end
@kernel scaled(x::Vector{Float64}, n::Int) = begin
    y = x ./ n
end
const COUNT_OF, NONE_YET, HALVED = KernelCallee(count_of), KernelCallee(none_yet), KernelCallee(halved)
const SHAPE_OF = KernelCallee(shape_of; want = (:rows, :cells, :total))
sized(name, body; inputs = [:x => V], outputs = [:mask], types...) = Procedure(name; inputs, outputs, body, types = (; types...))
const LENGTHS = (
    call = sized(:call, [Call(:n, COUNT_OF, :x), Call(:mask, NONE_YET, :n)]; outputs = [:mask, :n]),
    reserve = sized(:reserve, [Call(:n, COUNT_OF, :x), Reserve(:y; size = [:n]), Call(:z, KernelCallee(scaled), (:x, :n))]; outputs = [:y, :z], y = V),
    # One kernel called with its own result, and several results of which two are known.
    chain = sized(:chain, [Call(:n, COUNT_OF, :x), Call(:n, HALVED, :n), Call(:n, HALVED, :n), Call(:mask, NONE_YET, :n)]),
    several = sized(:several, [Call((:rows, :cells, :total), SHAPE_OF, (:x, :extra)), Call(:mask, NONE_YET, :cells), Reserve(:y; size = [:rows])];
        inputs = [:x => M, :extra => Int], outputs = [:mask, :y, :total], y = V),
    # Inside a branch and a loop, where JAX traces every value.
    inside = sized(:inside, [Literal(:hits, 0), Repeat(:steps, [Call(:n, COUNT_OF, :x), Reserve(:y; size = [:n]), Call(:hits, KernelCallee(shape_of; want = :rows), (:whole, :hits))])];
        inputs = [:x => V, :whole => M, :steps => Int], outputs = [:hits], y = V))

@testset "a length read from an array is known while JAX traces" begin
    x = [1.0, 2.0, 3.0, -4.0, 5.0]
    @test interpret(LENGTHS.call, x) == (mask = falses(5), n = 5)
    @test interpret(LENGTHS.chain, x) == [false]
    # A number of entries that depends on their values, also when it is computed from a length, and a
    # size computed from a number that `static` does not name.
    @test_throws "length depends on data" jax_source(sized(:hits, [Call(:n, KernelCallee(positive), :x), Call(:mask, NONE_YET, :n)]))
    @test_throws "takes a size from `n`, which JAX does not know" jax_source(
        sized(:hits, [Call(:n, KernelCallee(positive), :x), Reserve(:y; size = [:n])]; outputs = [:y], y = V))
    @test_throws "length depends on data" jax_source(LENGTHS.several)
    # A kernel is one module, so it takes an argument as known only where every call does.
    @test_throws "length depends on data" jax_source(sized(:mixed, [Call(:n, COUNT_OF, :x), Call(:k, KernelCallee(positive), :x),
        Call(:k, HALVED, :k), Call(:n, HALVED, :n), Call(:mask, NONE_YET, :n)]))
    # After a branch or a loop that assigns it, a length is a value of the run.
    @test_throws "length depends on data" jax_source(sized(:joined, [Call(:n, COUNT_OF, :x), If(:go, [Call(:n, HALVED, :n)]), Call(:mask, NONE_YET, :n)];
        inputs = [:x => V, :go => Bool]))
    # The function that takes its callees from the caller knows nothing of them.
    @test_throws "takes a size from `n`, which JAX does not know" ReactiveKernelsJAX.ProceduresJAX.jax_function(LENGTHS.reserve)
    supplied = sized(:supplied, [Call(:n, External(:lengths; inputs = (V,), outputs = (Int,)), :x), Call(:mask, NONE_YET, :n)])
    @test_throws "length depends on data" jax_source(supplied)
    # Such a length does not make a loop a map: its checks would need `checkify` around the function.
    picks = sized(:picks, [Call(:n, COUNT_OF, :x), Copy(:y, :x), Repeat(:n, [ReadSlice(:i, :at, :k; dimension = 1),
        ReadSlice(:v, :x, :i; dimension = 1), ReplaceSlice(:y, :y, :k, :v; dimension = 1)]; index = :k, independent = true)];
        inputs = [:x => V, :at => Vector{Int}], outputs = [:y])
    @test occursin("fori_loop", jax_source(picks).text) && !occursin("jax.vmap(", jax_source(picks).text)
    sources = map(p -> jax_source(p), Base.structdiff(LENGTHS, (; several = 0)))
    sources = (; sources..., several = jax_source(LENGTHS.several; static = :extra),
        supplied = jax_source(supplied; externals = (; lengths = count_of)), picks = jax_source(picks))
    if rk_jax_available()
        mktempdir() do dir
            for (name, source) in pairs(sources)
                write(joinpath(dir, "length_$name.py"), source)
            end
            write(joinpath(dir, "check.py"), """
import jax, jax.numpy as jnp
from length_call import call
from length_reserve import reserve
from length_chain import chain
from length_several import several
from length_inside import inside
from length_supplied import supplied
from length_picks import picks

traces = []
def traced(x):
    traces.append(x.shape)
    return call(x)
run = jax.jit(traced)
for n in (3, 3, 5, 0):
    mask, length = run(jnp.arange(n, dtype=float))
    assert mask.tolist() == [False] * n and int(length) == n and length.dtype == jnp.int64
assert traces == [(3,), (5,), (0,)], traces
mask, length = call(jnp.ones(4))
assert mask.shape == (4,) and length == 4
# A batch has one length for all its rows.
mask, length = jax.jit(jax.vmap(call))(jnp.ones((7, 2)))
assert mask.shape == (7, 2) and length.tolist() == [2] * 7
y, z = jax.jit(reserve)(jnp.array([2.0, 4.0]))
assert y.tolist() == [0.0, 0.0] and z.tolist() == [1.0, 2.0]
assert jax.jit(chain)(jnp.ones(13)).shape == (3,)
mask, y, total = jax.jit(several, static_argnames=("extra",))(jnp.ones((2, 3)), 4)
assert mask.shape == (10,) and y.shape == (2,) and float(total) == 6.0
assert int(jax.jit(inside)(jnp.ones(3), jnp.ones((6, 2)), 2)) == 6
assert int(jax.jit(inside)(jnp.ones(3), jnp.ones((6, 2)), 0)) == 0
assert jax.jit(supplied)(jnp.ones(3)).tolist() == [False] * 3
x, at = jnp.array([1.0, 2.0, 3.0]), jnp.array([3, 1, 3])
assert jax.jit(picks)(x, at).tolist() == [3.0, 1.0, 3.0]
assert jax.grad(lambda x: reserve(x)[1].sum())(x).tolist() == [1 / 3] * 3
assert jax.grad(lambda x: picks(x, at) @ jnp.array([1.0, 10.0, 100.0]))(x).tolist() == [10.0, 0.0, 101.0]
""")
            @test rk_jax_passes(`$(joinpath(dir, "check.py"))`)
        end
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end

@testset "a method and its kernels in one module" begin
    closed = jax_source(CLOSED; static = :room, doc = "Steps along a gradient.")
    @test first(closed.functions).name == "climb" && occursin("Steps along a gradient.", closed.text)
    @test occursin("def climb(q, precision, h, steps, room):", closed.text)
    # The number of columns is an integer JAX has to know: the kernel's error says so.
    @test_throws "in `static`" jax_source(CLOSED)
    open = jax_source(OPEN; static = :room)
    @test occursin("def climb_open(callees, q, precision, h, steps, room):", open.text)
    @test occursin("`callees` holds `target`", open.text)
    supplied = jax_source(OPEN; static = :room, externals = (; target = extract(target; want = (:value, :gradient))))
    @test occursin("def climb_open(q, precision, h, steps, room):", supplied.text)
    @test_throws "a Python module takes a `KernelSpec`" jax_source(OPEN; static = :room, externals = (; target = sin))
    bound = Procedure(:bound; inputs = [:q => V], outputs = (:v, :g),
        body = [Call((:v, :g), KernelCallee(target; want = (:value, :gradient), bound = (; precision = ones(3))), :q)])
    @test_throws "has bound data" jax_source(bound)
    # A batch whose map is all that can fail returns the error value first, and says so.
    batch = jax_source(batched(CHECKED))
    @test first.(only(batch.functions).outputs) == ["error", "y"]
    @test first.(only(jax_source(CHECKED).functions).outputs) == ["y"]
    if rk_jax_available()
        mktempdir() do dir
            for (name, source) in ("closed" => closed, "opened" => open, "supplied" => supplied,
                    "checked" => jax_source(CHECKED), "batch" => batch, "columns" => jax_source(COLUMNS),
                    "onward" => jax_source(ONWARD),
                    "in_order" => jax_source(IN_ORDER; static = :slots), "together" => jax_source(TOGETHER; static = :slots))
                write(joinpath(dir, name * ".py"), source)
            end
            write(joinpath(dir, "check.py"), """
import jax, jax.numpy as jnp
from jax.experimental import checkify
from closed import climb
from opened import climb_open
from supplied import climb_open as climb_supplied
from checked import checked
from columns import columns
from batch import checked_batched as batch
from in_order import in_order
from together import together
from onward import onward

def target(q, precision):
    gradient = -precision * q
    return jnp.sum(q * gradient) / 2, gradient

q, precision = jnp.array([1.0, -2.0, 0.5]), jnp.array([1.0, 0.5, 2.0])
def flat(results):
    return [x for r in results for x in jnp.ravel(jnp.asarray(r).T).tolist()]
runs = [jax.jit(climb, static_argnames=("room",))(q, precision, 0.1, 3, 4),
        climb_open((target,), q, precision, 0.1, 3, 4),
        jax.jit(lambda q: climb_supplied(q, precision, 0.1, 3, 4))(q)]
for r in runs:
    print(repr(flat(r)))
many = jax.vmap(lambda q, steps: climb(q, precision, 0.1, steps, 4))(jnp.stack([q, q]), jnp.array([0, 3]))
batched, alone = jnp.array(flat([x[1] for x in many])), jnp.array(flat(runs[0]))
assert jnp.allclose(batched, alone, rtol=1e-12, atol=1e-12), (batched, alone)
assert (many[0][0] == q).all()
lanes = [(s, f, t) for s in (1.0, -1.0) for f in (True, False) for t in (True, False)]
answers = [s > 0 and f and t for s, f, t in lanes]
sign, first, second = (jnp.array(x) for x in zip(*lanes))
one = lambda s, f, t: onward(q, s * q, f, t, True)
assert jax.jit(jax.vmap(one))(sign, first, second).tolist() == answers
assert [bool(one(*lane)) for lane in lanes] == answers
error, y = jax.jit(checkify.checkify(checked))(2.0)
error.throw()
error, _ = jax.jit(checkify.checkify(checked))(-1.0)
assert error.get() is not None
error, y = jax.jit(batch, static_argnames=("items",))(3, jnp.array([1.0, -1.0, 2.0]), jnp.zeros(3))
assert error.has_error().tolist() == [False, True, False] and float(y[0]) == 0.0
values, gradients = jax.jit(columns)(jnp.stack([q, 2 * q], axis=1), precision)
assert jnp.allclose(gradients[:, 1], -precision * 2 * q) and values.shape == (2,)
start = jnp.array([[1.0, 2.0, 3.0, 4.0], [0.5, 0.0, -0.5, -1.0]]), jnp.array([2, 0, 5, 1])
value = jnp.array([[9.0, 20.0, 30.0], [-2.0, -2.0, -3.0]])
def batches(f):
    f = jax.jit(f, static_argnames=("slots",))
    return lambda group, selected: f(*start, jnp.array(group), jnp.array(selected), value, 3)
def same(got, mean, count):
    assert jnp.allclose(got[0], jnp.array(mean), rtol=1e-15) and got[1].tolist() == count, got
distinct = [[7.333333333333333, 2.0, 4.0, 4.0], [-0.33333333333333337, 0.0, -0.75, -1.0]], [3, 0, 6, 1]
same(batches(in_order)([3, 1, 4], [True, True, False]), *distinct)
same(batches(in_order)([3, 3, 1], [True, True, True]),
     [[10.666666666666666, 2.0, 6.285714285714286, 4.0], [-0.6666666666666667, 0.0, -0.9285714285714286, -1.0]], [3, 0, 7, 1])
error, got = batches(together)([3, 1, 4], [True, True, False])
same(got, *distinct)
# An index outside the array fails, but not that of a slot that is not selected.
assert not batches(together)([3, 1, 9], [True, True, False])[0].has_error().any()
assert batches(together)([3, 9, 1], [True, True, False])[0].has_error().tolist() == [False, True, False]
""")
            expected = interpret(CLOSED, [1.0, -2.0, 0.5], [1.0, 0.5, 2.0], 0.1, 3, 4)
            for line in readlines(Cmd(`$RK_JAX_PYTHON check.py`; dir))
                @test parse.(Float64, split(strip(line, ['[', ']']), ",")) ≈ [expected.q; expected.value; vec(expected.path)]
            end
        end
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end

end
